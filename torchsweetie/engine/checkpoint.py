"""Training state shared by single-process and distributed data-parallel runs."""

import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedType
from torch import distributed

from ..utils.config import check_config

if TYPE_CHECKING:
    from .trainer import TrainerBase


_VERSION = 1
_WEIGHT_FILE = re.compile(r"(best|last|epoch)-(\d+)(?:-loss)?\.pth")


def atomic_torch_save(obj: Any, path: Path) -> None:
    # The main process is the sole writer in an experiment. Reuse the staging file
    # so a killed process cannot strand an extra model-sized file on every retry.
    tmp = path.with_name(".training-write.tmp")
    try:
        with tmp.open("wb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        if hasattr(os, "O_DIRECTORY"):
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def checkpoint_phase(accelerator: Accelerator):
    """Propagate rank-local disk or compatibility failures before the next collective."""
    if accelerator.num_processes == 1 or not distributed.is_initialized():
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - every rank must reach the failure collective
        error = f"Rank {accelerator.process_index}: {type(exc).__name__}: {exc}"
    except KeyboardInterrupt as exc:
        error = KeyboardInterrupt(str(exc))
    except SystemExit as exc:
        # SystemExit accepts arbitrary objects, including ones that cannot be pickled.
        code = exc.code
        if isinstance(code, int):
            code = int(code)
        elif code is not None:
            code = str(code)
        error = SystemExit(code)
    errors = [None] * accelerator.num_processes
    distributed.all_gather_object(errors, error)
    for rank, cause in enumerate(errors):
        if isinstance(cause, (KeyboardInterrupt, SystemExit)):
            cause.add_note(f"Raised on rank {rank} during a checkpoint phase")
            raise cause
    failures = [message for message in errors if isinstance(message, str)]
    if failures:
        raise RuntimeError("\n".join(failures))


class TrainingCheckpoint:
    def __init__(self, trainer: TrainerBase, config: dict) -> None:
        self.trainer = trainer
        self.acc = trainer.accelerator
        if not self.supports(self.acc):
            raise ValueError(
                "Training checkpoints support single-process and CPU/CUDA DDP training"
            )
        self.path = trainer.exp_dir / "resume.pt"
        self.config = config
        self.committed_best: int | None = None

    @staticmethod
    def supports(accelerator: Accelerator) -> bool:
        backends = (DistributedType.NO, DistributedType.MULTI_CPU, DistributedType.MULTI_GPU)
        return accelerator.distributed_type in backends and accelerator.device.type in (
            "cpu",
            "cuda",
        )

    @staticmethod
    def require_file(exp_dir: Path) -> Path:
        if not exp_dir.is_dir():
            raise ValueError(f"--resume requires an experiment directory: {exp_dir}")
        path = exp_dir / "resume.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"No training checkpoint at {path}. Start a run with a positive "
                "train.checkpoint_interval and wait for the first save."
            )
        return path

    def _components(self) -> dict:
        trainer = self.trainer
        return {
            "model": self.acc.unwrap_model(trainer.model),
            "loss": self.acc.unwrap_model(trainer.loss_fn),
            "optimizer": trainer.optimizer,
            "lr_scheduler": trainer.lr_scheduler,
            "momentum_scheduler": trainer.momentum_scheduler,
            "ema": trainer.ema,
            "scaler": self.acc.scaler,
        }

    def _class_names(self) -> dict:
        names = {}
        for key, loader in (
            ("train_dataloader", self.trainer.train_dataloader),
            ("val_dataloader", self.trainer.val_dataloader),
        ):
            if loader is None:
                continue
            classes = getattr(loader.dataset, "classes", None)
            if classes is not None:
                names[key] = list(classes)
        return names

    def retire_best(self, step: int) -> None:
        """Keep the committed best available for rollback until resume.pt advances."""
        if step < 0:
            return
        for suffix in (".pth", "-loss.pth"):
            path = self.path.parent / f"best-{step}{suffix}"
            if path.exists():
                if step == self.committed_best:
                    path.replace(path.with_name(f".{path.name}"))
                else:
                    path.unlink()

    def _reconcile_weights(self, progress: dict, *, resuming: bool) -> None:
        unit = "epoch" if "next_epoch" in progress else "iter"
        self.committed_best = progress["metrics"].get(f"best_{unit}")
        next_step = progress[f"next_{unit}"]
        for path in self.path.parent.glob("*.pth"):
            hidden = path.name.startswith(".best-")
            match = _WEIGHT_FILE.fullmatch(path.name[1:] if hidden else path.name)
            if match is None:
                continue
            kind, index = match[1], int(match[2])
            old_best = (
                kind == "best" and self.committed_best is not None and index != self.committed_best
            )
            if old_best or (resuming and index >= next_step):
                path.unlink()
            elif hidden:
                path.replace(path.with_name(path.name[1:]))

    def save(self, progress: dict) -> None:
        with checkpoint_phase(self.acc):
            if self.acc.is_main_process:
                state = {
                    "version": _VERSION,
                    "task": self.trainer.SCOPE,
                    "config": self.config,
                    "world_size": self.acc.num_processes,
                    "loader_length": len(self.trainer.train_dataloader),
                    "gradient_accumulation_steps": self.acc.gradient_accumulation_steps,
                    "class_names": self._class_names(),
                    "progress": progress,
                    "components": {
                        name: obj.state_dict()
                        for name, obj in self._components().items()
                        if obj is not None
                    },
                }
                atomic_torch_save(state, self.path)
                self._reconcile_weights(progress, resuming=False)

    def load(self) -> dict:
        with checkpoint_phase(self.acc):
            path = self.require_file(self.path.parent)
            state = torch.load(path, map_location="cpu", weights_only=True)
            version = state["version"]
            if version != _VERSION:
                raise ValueError(f"Unsupported resume.pt version {version} (expected {_VERSION})")
            if state["task"] != self.trainer.SCOPE:
                raise ValueError(
                    f"Checkpoint task {state['task']} differs from {self.trainer.SCOPE}"
                )
            check_config(
                state["config"], self.config, "Configuration changed since checkpoint", resume=True
            )
            if state["world_size"] != self.acc.num_processes:
                raise ValueError(
                    f"Checkpoint world size {state['world_size']} differs from "
                    f"the current launch ({self.acc.num_processes})"
                )
            length = len(self.trainer.train_dataloader)
            if state["loader_length"] != length:
                raise ValueError(
                    f"Checkpoint dataloader length {state['loader_length']} differs from "
                    f"the current per-rank length ({length})"
                )
            saved_accumulation = state["gradient_accumulation_steps"]
            accumulation = self.acc.gradient_accumulation_steps
            if saved_accumulation != accumulation:
                raise ValueError(
                    f"Checkpoint gradient_accumulation_steps={saved_accumulation}"
                    f" differs from the effective launch value ({accumulation})"
                )
            saved_names = state["class_names"]
            current_names = self._class_names()
            for key in sorted(saved_names.keys() | current_names.keys()):
                if saved_names.get(key) != current_names.get(key):
                    raise ValueError(f"Class names or their order changed in {key}")
            components = {name: obj for name, obj in self._components().items() if obj is not None}
            saved = state["components"]
            if components.keys() != saved.keys():
                changed = sorted(components.keys() ^ saved.keys())
                raise ValueError(
                    f"Training components changed since checkpoint: {', '.join(changed)}"
                )
            for name, obj in components.items():
                obj.load_state_dict(saved[name])
            progress = state["progress"]
        with checkpoint_phase(self.acc):
            if self.acc.is_main_process:
                self._reconcile_weights(progress, resuming=True)
        return progress
