import weakref
from abc import ABC, abstractmethod
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import override

from accelerate import Accelerator
from accelerate.data_loader import BatchSamplerShard
from accelerate.utils import broadcast_object_list
from filelock import FileLock
from rich.console import Console
from torch import distributed, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from ..data import iter_dataloader
from ..data.dataloader import check_global_sampler, check_replayable_sampler
from ..models.classifiers import build_classifier_for_restore
from ..optim import LambdaMomentum
from ..utils import (
    DIR_B,
    DIR_E,
    KEY_B,
    KEY_E,
    LOSSES,
    MODELS,
    OPTIMIZERS,
    SCHEDULERS,
    URL_B,
    URL_E,
    ModelEMA,
    load_config,
    load_weights_for_model,
    seed_all_rng,
)
from ..utils.config import (
    experiment_config,
    resolved_settings,
    save_experiment_config,
)
from .checkpoint import TrainingCheckpoint, checkpoint_phase


class TrainerBase(ABC):
    SCOPE: str | None = None

    def __init__(self, cfg_file: Path, run_dir: Path, *, resume: Path | None = None) -> None:
        super().__init__()

        # config
        self.cfg_file = cfg_file.absolute()
        self.cfg = load_config(self.cfg_file)
        original_config = resolved_settings(self.cfg)

        # resume
        self.checkpoint_interval = self.cfg.train.get("checkpoint_interval", 0)
        if type(self.checkpoint_interval) is not int or self.checkpoint_interval < 0:
            raise ValueError("train.checkpoint_interval must be a non-negative integer")
        self.resume = resume

        # train
        self.clip_grad = self.cfg.train.get("clip_grad")
        if self.clip_grad:
            self.max_norm = self.clip_grad.max_norm
            self.norm_type = self.clip_grad.get("norm_type", 2)

        # TODO: split_batch取值问题：
        # 如果是默认的False，在多卡时总batch_size会和配置文件不一致
        # 如果是True，有batch_sampler的情况下需要重设为False
        # 考虑到DDP模式下训练结果有别于单卡，batch_size可以不一致
        split_batch = False
        mixed_precision = self.cfg.train.get("mixed_precision", "no")
        gradient_accumulation_steps = self.cfg.train.get("gradient_accumulation_steps", 1)
        self.accelerator = Accelerator(
            split_batches=split_batch,
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=gradient_accumulation_steps,
            step_scheduler_with_optimizer=False,
            # Built-in samplers share an epoch seed. Custom generators may belong to NumPy.
            rng_types=[],
        )
        if mixed_precision != "no":
            self.print(f"Using mixed precision: {KEY_B}{mixed_precision}{KEY_E}")
        self.device = self.accelerator.device

        # 需放在accelerate初始化之后
        self.data_seed = original_config["train"]["seed"]
        deterministic = self.cfg.train.get("deterministic", False)
        seed_all_rng(self.data_seed + self.accelerator.process_index, deterministic)

        self.print(f"Configuration file: {URL_B}{self.cfg_file}{URL_E}")
        if self.resume is None:
            paths = [None]
            with checkpoint_phase(self.accelerator):
                if self.accelerator.is_main_process:
                    group = run_dir.absolute() / self.cfg_file.stem
                    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                    paths[0] = save_experiment_config(
                        original_config, group / timestamp, unique=True
                    )
            self.exp_dir = broadcast_object_list(paths)[0]
        else:
            with checkpoint_phase(self.accelerator):
                self.resume = self.resume.resolve()
                TrainingCheckpoint.require_file(self.resume)
                if not self.checkpoint_interval:
                    raise ValueError("--resume requires a positive train.checkpoint_interval")
                if self.accelerator.is_main_process:
                    experiment_config(self.resume, self.cfg_file)
            self.exp_dir = self.resume
        self.print(f"Experimental directory: {DIR_B}{self.exp_dir}{DIR_E}")

        self.model = self.build_model()

        self.loss_fn = self.build_loss_fn()

        self.optimizer = self.build_optimizer()

        self.lr_scheduler = self.build_lr_scheduler()

        self.train_dataloader = self.build_train_dataloader()
        if self.SCOPE == "detection" and self.checkpoint_interval:
            with checkpoint_phase(self.accelerator):
                check_replayable_sampler(self.train_dataloader)

        self.val_dataloader = self.build_val_dataloader()

        self.prepare()

        with checkpoint_phase(self.accelerator):
            if not len(self.train_dataloader):
                raise ValueError("The training dataloader has no batches on this rank")

        self.momentum_scheduler = self.build_momentum_scheduler()

        self.ema = self.build_ema()
        self.checkpoint = (
            TrainingCheckpoint(self, original_config) if self.checkpoint_interval else None
        )

    def build_model(self) -> nn.Module:
        if "scope" not in self.cfg.model:
            self.cfg.model.scope = self.SCOPE

        weights = self.cfg.model.pop("_weights_", None)
        if self.resume is not None and self.SCOPE == "classification":
            model = build_classifier_for_restore(self.cfg.model)
        else:
            model = MODELS.create(self.cfg.model)
        if weights and self.resume is None:
            load_weights_for_model(model, weights, self.accelerator.is_main_process)

        if self.accelerator.num_processes > 1 and self.cfg.train.get("sync_bn", False):
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
            self.print("Using SyncBatchNorm")

        return model

    def build_loss_fn(self) -> nn.Module:
        if "scope" not in self.cfg.loss:
            self.cfg.loss.scope = self.SCOPE

        return LOSSES.create(self.cfg.loss)

    def build_optimizer(self) -> Optimizer:
        if "scope" not in self.cfg.optimizer:
            self.cfg.optimizer.scope = self.SCOPE

        loss_params = {p for p in self.loss_fn.parameters() if p.requires_grad}
        loss_params.difference_update(self.model.parameters())
        if not loss_params:
            return OPTIMIZERS.create(self.cfg.optimizer, self.model)

        modules = nn.ModuleList([self.model, self.loss_fn])
        optimizer = OPTIMIZERS.create(self.cfg.optimizer, modules)
        optimized = {p for group in optimizer.param_groups for p in group["params"]}
        if loss_params - optimized:
            raise ValueError("The optimizer must include the trainable loss parameters")
        return optimizer

    def clip_grad_norm(self) -> None:
        params = (p for group in self.optimizer.param_groups for p in group["params"])
        self.accelerator.clip_grad_norm_(params, self.max_norm, self.norm_type)

    def build_lr_scheduler(self) -> LRScheduler | None:
        if "lr_scheduler" in self.cfg:
            if "scope" not in self.cfg.lr_scheduler:
                self.cfg.lr_scheduler.scope = self.SCOPE

            return SCHEDULERS.create(self.cfg.lr_scheduler, self.optimizer)

    @abstractmethod
    def build_train_dataloader(self) -> DataLoader: ...

    @abstractmethod
    def build_val_dataloader(self) -> DataLoader | None: ...

    def prepare(self) -> None:
        if self.accelerator.num_processes > 1:
            with checkpoint_phase(self.accelerator):
                check_global_sampler(self.train_dataloader)
                if self.val_dataloader is not None:
                    check_global_sampler(self.val_dataloader)
        if self.val_dataloader is not None:
            self.val_dataloader = self.prepare_val_dataloader(self.val_dataloader)
        self.model, self.optimizer, self.train_dataloader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_dataloader
        )
        self.loss_fn = self.accelerator.prepare_model(
            self.loss_fn,
            evaluation_mode=not any(p.requires_grad for p in self.loss_fn.parameters()),
        )

    def prepare_val_dataloader(self, loader: DataLoader) -> DataLoader:
        return self.accelerator.prepare(loader)

    def _prepare_uneven_val_dataloader(self, loader: DataLoader) -> DataLoader:
        even_batches = self.accelerator.even_batches
        try:
            self.accelerator.even_batches = False
            prepared = self.accelerator.prepare(loader)
        finally:
            self.accelerator.even_batches = even_batches
        if isinstance(prepared.batch_sampler, BatchSamplerShard):
            # The source sampler owns drop_last and batch sizes. Shard every batch it emits.
            prepared.batch_sampler.drop_last = False
            prepared.batch_sampler.batch_size = None
        return prepared

    def validation_model(self, *, keep_wrapper: bool = False) -> nn.Module:
        if self.ema is not None:
            return self.ema.ema
        if keep_wrapper:
            return self.model
        if self.accelerator.num_processes > 1 and TrainingCheckpoint.supports(self.accelerator):
            # Uneven shards cannot run DDP's per-forward buffer broadcasts in lockstep.
            model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
            for buffer in model.buffers():
                distributed.broadcast(buffer, src=0)
            return model
        return self.accelerator.unwrap_model(self.model)

    def build_momentum_scheduler(self) -> LambdaMomentum | None:
        if "momentum_scheduler" in self.cfg:
            if "scope" not in self.cfg.momentum_scheduler:
                self.cfg.momentum_scheduler.scope = self.SCOPE

            return SCHEDULERS.create(self.cfg.momentum_scheduler, self.optimizer)

    def build_ema(self) -> ModelEMA | None:
        if "ema" in self.cfg:
            return ModelEMA(
                self.accelerator.unwrap_model(self.model),
                self.cfg.ema.decay,
                self.cfg.ema.tau,
                updates=0,
            )

    @abstractmethod
    def train(self) -> None: ...

    def iter_train_batches(self, epoch: int, start_batch: int = 0) -> Iterator:
        return iter_dataloader(self.train_dataloader, epoch, start_batch, seed=self.data_seed)

    def iter_val_batches(self, epoch: int) -> Iterator:
        assert self.val_dataloader is not None
        return iter_dataloader(self.val_dataloader, epoch, seed=self.data_seed + 1)

    def before_train(self) -> None:
        pass

    def checkpoint_metrics(self) -> dict:
        return {}

    def restore_checkpoint_metrics(self, state: dict) -> None:
        pass

    def _retire_best(self, step: int) -> None:
        if self.checkpoint is not None:
            self.checkpoint.retire_best(step)
        else:
            for suffix in (".pth", "-loss.pth"):
                (self.exp_dir / f"best-{step}{suffix}").unlink(missing_ok=True)

    @contextmanager
    def _training_session(self) -> Generator[dict]:
        if self.checkpoint is None:
            yield {}
            return

        lock = FileLock(self.exp_dir / ".training.lock")
        try:
            with checkpoint_phase(self.accelerator):
                if self.accelerator.is_main_process:
                    lock.acquire(timeout=0)
            state = {}
            if self.resume is not None:
                state = self.checkpoint.load()
                with checkpoint_phase(self.accelerator):
                    if self.accelerator.is_main_process:
                        self.restore_checkpoint_metrics(state["metrics"])
            yield state
        finally:
            if lock.is_locked:
                lock.release()

    def _save_checkpoint(self, **cursor: int) -> None:
        assert self.checkpoint is not None
        state: dict = dict(cursor)
        with checkpoint_phase(self.accelerator):
            if self.accelerator.is_main_process:
                state["metrics"] = self.checkpoint_metrics()
        self.checkpoint.save(state)
        if "next_epoch" in cursor:
            self.print(f"Training checkpoint saved after {cursor['next_epoch']} epochs")
        else:
            self.print(f"Training checkpoint saved after {cursor['next_iter']} training batches")

    def after_train(self) -> None:
        self.accelerator.wait_for_everyone()
        if distributed.is_available() and distributed.is_initialized():
            distributed.destroy_process_group()

    def print(self, msg: str) -> None:
        if not self.accelerator.is_main_process:
            return

        if not hasattr(self, "console"):
            self.console = Console(highlight=False)

        self.console.print(msg)


class EpochBasedHook:
    trainer: EpochBasedTrainer

    def before_train(self) -> None:
        pass

    def before_epoch(self) -> None:
        pass

    def after_epoch(self) -> None:
        pass

    def after_train(self) -> None:
        pass


class EpochBasedTrainer(TrainerBase):
    """For epoch-based training, one 'step' is one epoch."""

    def __init__(self, cfg_file: Path, run_dir: Path, *, resume: Path | None = None) -> None:
        super().__init__(cfg_file, run_dir, resume=resume)

        self.epoch: int = 0

        self.num_epochs: int = self.cfg.train.num_epochs

        self._hooks: list[EpochBasedHook] = []

    def register_hooks(self, hooks: list[EpochBasedHook]) -> None:
        for h in hooks:
            h.trainer = weakref.proxy(self)
        self._hooks.extend(hooks)

    @override
    def train(self) -> None:
        with self._training_session() as state:
            start = state["next_epoch"] if state else 0
            if state:
                self.print(f"Resuming at epoch {start} of {self.num_epochs}")
            self.epoch = max(0, start - 1)
            if state and start == self.num_epochs:
                super().after_train()
                return
            self.before_train()
            for epoch in range(start, self.num_epochs):
                self.epoch = epoch
                self.before_epoch()
                self.run_epoch()
                self.after_epoch()
                completed = self.epoch + 1
                if self.checkpoint_interval and (
                    completed % self.checkpoint_interval == 0 or completed == self.num_epochs
                ):
                    self._save_checkpoint(next_epoch=completed)
            self.after_train()

    def before_train(self) -> None:
        for h in self._hooks:
            h.before_train()

    def before_epoch(self) -> None:
        for h in self._hooks:
            h.before_epoch()

    @abstractmethod
    def run_epoch(self) -> None: ...

    def after_epoch(self) -> None:
        for h in self._hooks:
            h.after_epoch()

    def after_train(self) -> None:
        for h in self._hooks:
            h.after_train()

        super().after_train()


class IterBasedHook:
    trainer: TrainerBase

    def before_train(self) -> None:
        pass

    def before_iter(self) -> None:
        pass

    def after_iter(self) -> None:
        pass

    def after_train(self) -> None:
        pass


class IterBasedTrainer(TrainerBase):
    """For iter-based training, one 'step' is one iteration."""

    def __init__(self, cfg_file: Path, run_dir: Path, *, resume: Path | None = None) -> None:
        super().__init__(cfg_file, run_dir, resume=resume)

        self.iter = 0
        self.next_iter = 0
        self.num_iters = self.cfg.train.num_iters

        self._hooks: list[IterBasedHook] = []

    def register_hooks(self, hooks: list[IterBasedHook]) -> None:
        for h in hooks:
            h.trainer = weakref.proxy(self)
        self._hooks.extend(hooks)

    @override
    def train(self) -> None:
        with self._training_session() as state:
            self.next_iter = state["next_iter"] if state else 0
            self.iter = max(0, self.next_iter - 1)
            if state and self.next_iter == self.num_iters:
                self.print(f"All {self.num_iters} training iterations are complete")
                super().after_train()
                return
            self.batches_per_pass = len(self.train_dataloader)
            epoch, batch = divmod(self.next_iter, self.batches_per_pass)
            if state:
                self.print(
                    f"Resuming at iteration {self.next_iter}, data epoch {epoch}, batch {batch}"
                )

            self.train_iter = self._training_batches(epoch, batch)
            self.before_train()
            save_pending = False
            try:
                for iteration in range(self.next_iter, self.num_iters):
                    self.iter = iteration
                    self.before_iter()
                    self.run_iter()
                    synchronized = self.accelerator.sync_gradients
                    self.after_iter()
                    self.next_iter = self.iter + 1
                    if not self.checkpoint_interval:
                        continue
                    save_pending |= (
                        self.next_iter % self.checkpoint_interval == 0
                        or self.next_iter == self.num_iters
                    )
                    if save_pending and synchronized:
                        self._save_checkpoint(next_iter=self.next_iter)
                        save_pending = False
            finally:
                self.train_iter.close()
            self.after_train()

    def _training_batches(self, epoch: int, start_batch: int) -> Iterator:
        while True:
            # The checkpoint cursor uses the declared length to locate the next data pass.
            positions = range(start_batch, self.batches_per_pass)
            batches = self.iter_train_batches(epoch, start_batch)
            for _, batch in zip(positions, batches, strict=True):
                yield batch
            epoch += 1
            start_batch = 0

    def before_train(self) -> None:
        for h in self._hooks:
            h.before_train()

    def before_iter(self) -> None:
        for h in self._hooks:
            h.before_iter()

    @abstractmethod
    def run_iter(self) -> None: ...

    def after_iter(self) -> None:
        for h in self._hooks:
            h.after_iter()

    def after_train(self) -> None:
        for h in self._hooks:
            h.after_train()

        super().after_train()
