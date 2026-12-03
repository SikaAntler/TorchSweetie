from pathlib import Path
from typing import Literal, override

import torch
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch import Tensor
from torch.utils.data import DataLoader

from ..data import ClsDataPack, ClsModelOutput, create_cls_dataloader
from ..utils import KEY_B, KEY_E, URL_B, URL_E
from .checkpoint import TrainingCheckpoint, atomic_torch_save, checkpoint_phase
from .trainer import EpochBasedTrainer


class ClsTrainer(EpochBasedTrainer):
    SCOPE = "classification"

    def __init__(self, cfg_file: Path, run_dir: Path, *, resume: Path | None = None) -> None:
        super().__init__(cfg_file, run_dir, resume=resume)

        accumulation = self.accelerator.gradient_accumulation_steps
        if accumulation != 1:
            raise ValueError(
                "Classification requires gradient_accumulation_steps=1, "
                f"but the effective launch value is {accumulation}"
            )

        # val
        if self.cfg.get("val") is None:
            self.val_interval = 1
        else:
            self.val_interval = self.cfg.val.get("interval", 1)

        # Useful Parameters
        if self.accelerator.is_main_process:
            self.avg_loss: dict[str, float] = {}
            self.accuracy = 0.0
            self.best_acc = 0.0
            self.best_epoch = -1
            self.results: list[tuple[int, dict[str, float], float]] = []

        # Save
        if self.cfg.get("save") is None:
            self.save_interval = 999
            self.save_last = True
            self.save_best = False
        else:
            self.save_interval = self.cfg.save.get("interval", 999)
            self.save_last = self.cfg.save.get("last", True)
            self.save_best = self.cfg.save.get("best", False)

    @override
    def build_train_dataloader(self) -> DataLoader:
        return create_cls_dataloader(self.cfg.train_dataloader)

    @override
    def build_val_dataloader(self) -> DataLoader | None:
        if self.cfg.get("val_dataloader") is None:
            val_dataloader = None
        else:
            val_dataloader = create_cls_dataloader(self.cfg.val_dataloader)

        return val_dataloader

    @property
    def _validate_in_lockstep(self) -> bool:
        # Outside single-process and CPU/CUDA DDP, the prepared model may require
        # every rank to participate in each forward (e.g. fully sharded training).
        return self.accelerator.num_processes > 1 and not TrainingCheckpoint.supports(
            self.accelerator
        )

    @override
    def prepare_val_dataloader(self, loader: DataLoader) -> DataLoader:
        if self._validate_in_lockstep:
            return super().prepare_val_dataloader(loader)
        return self._prepare_uneven_val_dataloader(loader)

    @override
    def run_epoch(self) -> None:
        self.model.train()
        self.loss_fn.train()

        total_loss: dict[str, list[float]] = {}

        with Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("{task.fields[losses]}"),
            transient=True,
            disable=not self.accelerator.is_main_process,
        ) as progress:
            task = progress.add_task(
                f"Epoch {self.epoch}/{self.num_epochs - 1} train",
                total=len(self.train_dataloader),
                losses="",
            )

            for data in self.iter_train_batches(self.epoch):
                data: ClsDataPack
                data.inputs = data.inputs.to(self.device)
                data.targets = data.targets.to(self.device)
                data.ori_sizes = data.ori_sizes.to(self.device)

                losses: list[str] = []

                with self.accelerator.autocast():
                    output: ClsModelOutput = self.model(data)
                    loss_dict: Tensor | dict[str, Tensor] = self.loss_fn(output, data)

                if isinstance(loss_dict, Tensor):
                    loss = loss_dict
                    loss_item = loss_dict.detach().cpu().item()
                    losses.append(f"loss={loss_item:.4f}")
                    if "loss" not in total_loss:
                        total_loss["loss"] = []
                    total_loss["loss"].append(loss_item)
                else:
                    loss = sum(loss_dict.values())
                    for key, value in loss_dict.items():
                        loss_item = value.detach().cpu().item()
                        losses.append(f"{key}={loss_item:.4f}")
                        if key not in total_loss:
                            total_loss[key] = []
                        total_loss[key].append(loss_item)

                self.accelerator.backward(loss)

                if self.clip_grad:
                    self.clip_grad_norm()

                self.optimizer.step()

                if self.ema is not None:
                    self.ema.update(self.accelerator.unwrap_model(self.model))

                # TODO total_loss reduce

                self.optimizer.zero_grad()

                progress.update(task, advance=1, losses=" ".join(losses))

        if not total_loss:
            raise ValueError("The training dataloader yielded no batches on this rank")
        if self.lr_scheduler:
            self.lr_scheduler.step()

        if self.momentum_scheduler:
            self.momentum_scheduler.step()

        if self.accelerator.is_main_process:
            self.avg_loss = {key: sum(values) / len(values) for key, values in total_loss.items()}

    @override
    def after_epoch(self) -> None:
        validate = self.val_dataloader is not None and (self.epoch + 1) % self.val_interval == 0
        if validate:
            self._val()

        with checkpoint_phase(self.accelerator):
            if self.accelerator.is_main_process:
                msg = f"Epoch {self.epoch}: "
                msg += " | ".join([f"(avg){k}={v:.3f}" for k, v in self.avg_loss.items()])
                if validate:
                    msg += f" | accuracy={KEY_B}{self.accuracy:.3f}{KEY_E}"
                self.print(msg)
                self._record(validated=validate)

        super().after_epoch()

    @torch.no_grad()
    def _val(self) -> None:
        if self.val_dataloader is None:
            return

        lockstep = self._validate_in_lockstep
        model = self.validation_model(keep_wrapper=lockstep)
        model.eval()
        self.loss_fn.eval()

        counts = torch.zeros(2, dtype=torch.int64, device=self.device)

        with Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            transient=True,
            disable=not self.accelerator.is_main_process,
        ) as progress:
            task = progress.add_task(f"Epoch {self.epoch} val", total=len(self.val_dataloader))

            for data in self.iter_val_batches(self.epoch):
                data: ClsDataPack
                data.inputs = data.inputs.to(self.device)
                data.targets = data.targets.to(self.device)
                data.ori_sizes = data.ori_sizes.to(self.device)

                with torch.inference_mode(), self.accelerator.autocast():
                    output: ClsModelOutput = model(data)

                predicts = torch.argmax(output.logits, dim=1)
                matches = predicts == data.targets
                if lockstep:
                    matches = self.accelerator.gather_for_metrics(matches)
                counts[0] += matches.sum()
                counts[1] += matches.numel()

                progress.update(task, advance=1)

        if not lockstep:
            counts = self.accelerator.reduce(counts, reduction="sum")
        correct, total = counts.tolist()
        if not total:
            raise ValueError("The validation dataloader yielded no samples")
        if self.accelerator.is_main_process:
            self.accuracy = correct / total

    @override
    def checkpoint_metrics(self) -> dict:
        return {
            "results": self.results,
            "best_acc": self.best_acc,
            "best_epoch": self.best_epoch,
        }

    @override
    def restore_checkpoint_metrics(self, state: dict) -> None:
        self.results = state["results"]
        if self.results:
            _, self.avg_loss, self.accuracy = self.results[-1]
            self._write_record()
        else:
            (self.exp_dir / "record.csv").unlink(missing_ok=True)
        self.best_acc = state["best_acc"]
        self.best_epoch = state["best_epoch"]

    def _record(self, *, validated: bool) -> None:
        self.results.append((self.epoch, self.avg_loss, self.accuracy))
        self._write_record()

        # Save the interval(epoch)
        if (self.epoch + 1) % self.save_interval == 0:
            self._save("epoch")

        # Save the last epoch
        if self.save_last and (self.epoch == self.num_epochs - 1):
            self._save("last")

        # Save the best epoch
        if validated and self.accuracy >= self.best_acc:
            if self.save_best:
                self._save("best")
                self._retire_best(self.best_epoch)
            self.best_acc = self.accuracy
            self.best_epoch = self.epoch

    def _write_record(self) -> None:
        with open(self.exp_dir / "record.csv", "w", encoding="utf-8") as fw:
            loss_header = ",".join(self.avg_loss)
            fw.write(f"epoch,{loss_header},accuracy\n")
            for epoch, avg_loss, accuracy in self.results:
                losses = ",".join(str(v) for v in avg_loss.values())
                fw.write(f"{epoch},{losses},{accuracy}\n")

    def _save(self, prefix: Literal["epoch", "last", "best"]) -> None:
        # Model
        if self.ema:
            model = self.ema.ema
        else:
            model = self.accelerator.unwrap_model(self.model)
        model_file = self.exp_dir / f"{prefix}-{self.epoch}.pth"
        atomic_torch_save(model.state_dict(), model_file)
        self.print(f"Saved the {prefix} model: {URL_B}{model_file}{URL_E}")
