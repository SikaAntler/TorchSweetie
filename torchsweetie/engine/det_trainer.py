import math
from contextlib import nullcontext
from itertools import chain, repeat
from pathlib import Path
from typing import Literal, override

import torch
from accelerate.utils import send_to_device
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch import Tensor, distributed
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

from ..data import DetDataPack, DetResult, convert_to_preds_and_target, create_det_dataloader
from ..utils import URL_B, URL_E, BoxFormat
from .checkpoint import atomic_torch_save, checkpoint_phase
from .trainer import IterBasedTrainer


class DetTrainer(IterBasedTrainer):
    SCOPE = "detection"

    def __init__(self, cfg_file: Path, run_dir: Path, *, resume: Path | None = None) -> None:
        super().__init__(cfg_file, run_dir, resume=resume)

        # val
        self.val_interval = self.cfg.val.interval
        self.save_best = self.cfg.val.get("save_best", False)
        self.save_last = self.cfg.val.get("save_last", True)
        self.iou_threshold = self.cfg.val.get("iou_threshold", 0.6)
        self.max_detection = self.cfg.val.get("max_detection", 300)

        # val.metric
        if "metric" not in self.cfg.val:
            self.cfg.val.metric = {}
        self.metric = MeanAveragePrecision(
            iou_thresholds=self.cfg.val.metric.get("iou_thresholds"),
            max_detection_thresholds=[1, round(math.sqrt(self.max_detection)), self.max_detection],
            backend="faster_coco_eval",
            sync_on_compute=False,
        )

        if self.accelerator.is_main_process:
            self.results: list[tuple[int, float, float, float]] = []
            self.best_map = 0.0
            self.best_iter = -1

    @override
    def build_train_dataloader(self) -> DataLoader:
        dataloader_cfg = self.cfg.train_dataloader
        if "box_format" not in dataloader_cfg.dataset:
            dataloader_cfg.dataset.box_format = BoxFormat.cxcywh
        return create_det_dataloader(dataloader_cfg)

    @override
    def build_val_dataloader(self) -> DataLoader | None:
        if self.cfg.get("val_dataloader") is None:
            val_dataloader = None
        else:
            dataloader_cfg = self.cfg.val_dataloader
            if "box_format" not in dataloader_cfg.dataset:
                dataloader_cfg.dataset.box_format = BoxFormat.cxcywh
            val_dataloader = create_det_dataloader(dataloader_cfg)

        return val_dataloader

    @override
    def prepare_val_dataloader(self, loader: DataLoader) -> DataLoader:
        return self._prepare_uneven_val_dataloader(loader)

    @override
    def before_train(self) -> None:
        self.progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("{task.fields[losses]}"),
            console=self.console if self.accelerator.is_main_process else None,
            transient=True,
            disable=not self.accelerator.is_main_process,
        )
        self.progress.start()

        self.task = self.progress.add_task(
            "Train", total=self.num_iters, completed=self.next_iter, losses=""
        )

        super().before_train()

    @override
    def run_iter(self) -> None:
        self.model.train()
        self.loss_fn.train()

        data: DetDataPack = next(self.train_iter)
        data = data.to(self.device, non_blocking=True)

        losses: list[str] = []

        accumulation_steps = self.accelerator.gradient_accumulation_steps
        batch_in_pass = self.iter % self.batches_per_pass
        window_start = self.iter - batch_in_pass % accumulation_steps
        pass_end = self.iter - batch_in_pass + self.batches_per_pass
        window_end = min(window_start + accumulation_steps, pass_end, self.num_iters)
        window_size = window_end - window_start
        if self.iter + 1 == self.num_iters:
            # Treat the iteration limit as the end of this pass before DDP's forward.
            self.accelerator.step = 0
            self.accelerator.sync_gradients = True
            accumulation = nullcontext()
        else:
            accumulation = self.accelerator.accumulate(self.model, self.loss_fn)
        with accumulation:
            with self.accelerator.autocast():
                outputs = self.model(data)
                loss_dict: Tensor | dict[str, Tensor] = self.loss_fn(outputs, data)

            if isinstance(loss_dict, Tensor):
                loss = loss_dict
                loss_item = loss_dict.detach().cpu().item()
                losses.append(f"loss={loss_item:.4f}")
            else:
                loss = sum(loss_dict.values())
                for key, value in loss_dict.items():
                    loss_item = value.detach().cpu().item()
                    losses.append(f"{key}={loss_item:.4f}")

            if window_size != accumulation_steps:
                # Accelerator.backward divides by the configured accumulation size.
                loss = loss * (accumulation_steps / window_size)
            self.accelerator.backward(loss)

            if self.accelerator.sync_gradients and self.clip_grad:
                self.clip_grad_norm()

            self.optimizer.step()

            if self.accelerator.sync_gradients and not self.accelerator.optimizer_step_was_skipped:
                if self.lr_scheduler:
                    self.lr_scheduler.step()
                if self.momentum_scheduler:
                    self.momentum_scheduler.step()
                if self.ema:
                    self.ema.update(self.accelerator.unwrap_model(self.model))

            self.optimizer.zero_grad()

        self.progress.update(self.task, completed=self.iter + 1, losses=" ".join(losses))

    @override
    def after_iter(self) -> None:
        if (self.iter + 1) % self.val_interval == 0:
            self._val()

        if self.save_last and self.iter + 1 == self.num_iters:
            with checkpoint_phase(self.accelerator):
                if self.accelerator.is_main_process:
                    self._save("last")

        super().after_iter()

    @override
    def after_train(self) -> None:
        self.progress.stop()
        super().after_train()

    @torch.no_grad()
    def _val(self) -> None:
        if self.val_dataloader is None:
            return

        model = self.validation_model()
        training = model.training
        model.eval()

        self.metric.reset()

        with Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self.console if self.accelerator.is_main_process else None,
            transient=True,
            disable=not self.accelerator.is_main_process,
        ) as progress:
            batches = self.iter_val_batches(self.iter)
            local_steps = len(self.val_dataloader)
            steps = local_steps
            if self.accelerator.num_processes > 1:
                world_size = self.accelerator.num_processes
                global_batches = self.val_dataloader.batch_sampler.total_length
                steps = (global_batches + world_size - 1) // world_size
            task = progress.add_task("Val", total=steps)
            # Short shards still join the gather for the last group of batches.
            for data in chain(batches, repeat(None, steps - local_steps)):
                samples = ([], [])
                if data is not None:
                    data = data.to(self.device, non_blocking=True)
                    with torch.inference_mode(), self.accelerator.autocast():
                        predictions: list[DetResult] = model(data)
                    samples = convert_to_preds_and_target(
                        data,
                        predictions,
                        self.iou_threshold,
                        self.max_detection,
                        self.cfg.val_dataloader.dataset.box_format,
                    )
                self._update_val_metric(samples)
                progress.update(task, advance=1)

        model.train(training)
        with checkpoint_phase(self.accelerator):
            if self.accelerator.is_main_process:
                self._record_validation()

    def _record_validation(self) -> None:
        result = self.metric.compute()  # ty: ignore
        self.print(
            f"Iteration {self.iter}: mAP = {result['map']:.4f}"
            f" | mAP50 = {result['map_50']:.4f}"
            f" | mAP75 = {result['map_75']:.4f}"
        )

        self.results.append(
            (self.iter, result["map"].item(), result["map_50"].item(), result["map_75"].item())
        )
        self._record()
        current_map = result["map"].item()
        if current_map >= self.best_map:
            self.best_map = current_map
            if self.save_best:
                self._save("best")
                self._retire_best(self.best_iter)
            self.best_iter = self.iter

    def _update_val_metric(self, samples: tuple[list[dict], list[dict]]) -> None:
        # COCO evaluates on CPU. Gather bounded batches in their original order
        # so equal confidence scores have the same tie-break as single-rank validation.
        samples = send_to_device(samples, "cpu")
        if self.accelerator.num_processes == 1:
            self.metric.update(*samples)
            return
        gathered = (
            [None] * self.accelerator.num_processes if self.accelerator.is_main_process else None
        )
        distributed.gather_object(samples, gathered, dst=0)
        if gathered is not None:
            for preds, target in gathered:
                if preds:
                    self.metric.update(preds, target)

    @override
    def checkpoint_metrics(self) -> dict:
        return {"results": self.results, "best_map": self.best_map, "best_iter": self.best_iter}

    @override
    def restore_checkpoint_metrics(self, state: dict) -> None:
        self.results = state["results"]
        self.best_map = state["best_map"]
        self.best_iter = state["best_iter"]
        if self.results:
            self._record()
        else:
            (self.exp_dir / "record.csv").unlink(missing_ok=True)

    def _record(self) -> None:
        with open(self.exp_dir / "record.csv", "w", encoding="utf-8") as fw:
            fw.write("Iteration,mAP,mAP50,mAP75\n")
            for result in self.results:
                record = ",".join([str(v) for v in result])
                fw.write(f"{record}\n")

    def _save(self, prefix: Literal["last", "best"]) -> None:
        if self.ema:
            model = self.ema.ema
        else:
            model = self.accelerator.unwrap_model(self.model)

        model_file = self.exp_dir / f"{prefix}-{self.iter}.pth"
        atomic_torch_save(model.state_dict(), model_file)
        self.print(f"Saved the {prefix} model: {URL_B}{model_file}{URL_E}")
