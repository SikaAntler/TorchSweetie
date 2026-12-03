import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, default_collate
from torchmetrics.detection import MeanAveragePrecision

from torchsweetie.data import DetDataset, DetDataTensor, DetResult, convert_to_preds_and_target
from torchsweetie.data.dataloader import build_dataloader, iter_dataloader
from torchsweetie.engine import DetTrainer
from torchsweetie.utils import BoxFormat, experiment_config, load_config, save_config


class FiveSamples(Dataset):
    collate_fn = staticmethod(default_collate)

    def __len__(self):
        return 5

    def __getitem__(self, index):
        return torch.tensor([float(index)])


class ValidationImages(FiveSamples):
    collate_fn = staticmethod(DetDataset.collate_fn)

    def __getitem__(self, index):
        return DetDataTensor(
            torch.full((1, 8, 8), float(index)),
            (8, 8),
            torch.tensor([0]),
            torch.tensor([[0.0, 0.0, 0.5, 0.5]]),
        )


class FixedDetections(nn.Module):
    def forward(self, data):
        return [
            DetResult(
                image.new_tensor([[0.0, 0.0, 4.0, 4.0]]) + 4 * (image[0, 0, 0] != 0),
                image.new_tensor([0.5]),
                image.new_zeros(1, dtype=torch.long),
            )
            for image in data.images
        ]


class NumpyPermutationSampler(Sampler):
    def __init__(self, size, seed):
        self.size = size
        self.generator = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(self.generator.permutation(self.size).tolist())


class TinyDetector(DetTrainer):
    def build_model(self):
        return nn.Linear(1, 1)

    def build_loss_fn(self):
        return nn.MSELoss()

    def build_train_dataloader(self):
        return build_dataloader(FiveSamples(), self.cfg.train_dataloader)

    def before_train(self):
        super().before_train()
        self.samples = []
        self.saves = []
        self.model.register_forward_pre_hook(lambda _, args: self.samples.append(args[0].item()))

    def _save_checkpoint(self, **cursor):
        super()._save_checkpoint(**cursor)
        self.saves.append((cursor["next_iter"], self.accelerator.sync_gradients))


def write_config(path, iterations, accumulation=3):
    # Keep LR and momentum constant so the reference SGD isolates gradient accumulation.
    path.write_text(
        f"train: {{num_iters: {iterations}, gradient_accumulation_steps: {accumulation}, "
        "checkpoint_interval: 2}\n"
        "optimizer: {name: SGD, lr: 0.01, momentum: 0.9, weight_decay: 0}\n"
        "lr_scheduler: {name: LinearWarmUpLR, num_steps: 10, end_factor: 1.0}\n"
        "momentum_scheduler: {name: YOLOv5Momentum, warmup: 0, "
        "warmup_momentum: 0.8, momentum: 0.9}\n"
        "ema: {tau: 2, decay: 0.9}\nval: {interval: 10}\ntrain_dataloader: {batch_size: 1}\n"
    )


def check_updates(trainer, windows):
    # Compute each reference update in one backward pass over the global batch.
    reference = deepcopy(trainer.accelerator.unwrap_model(trainer.model))
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.01, momentum=0.9)
    for inputs, divisor in windows:
        x = torch.tensor(inputs, dtype=torch.float32).view(-1, 1)
        loss = (reference(x) - x).square().sum() / divisor
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    trainer.train()
    torch.testing.assert_close(
        trainer.accelerator.unwrap_model(trainer.model).state_dict(), reference.state_dict()
    )
    counters = (
        trainer.lr_scheduler.last_epoch,
        trainer.momentum_scheduler.last_epoch,
        trainer.ema.updates,
    )
    assert counters == (len(windows),) * 3, counters
    assert trainer.saves[-1][-1]
    torch.testing.assert_close(
        torch.load(trainer.exp_dir / f"last-{trainer.num_iters - 1}.pth"),
        trainer.ema.ema.state_dict(),
    )


class DetectionResumeTest(unittest.TestCase):
    def test_declared_length_must_match_the_batches_yielded(self):
        trainer = TinyDetector.__new__(TinyDetector)
        trainer.batches_per_pass = 2
        with (
            patch.object(trainer, "iter_train_batches", return_value=iter(())),
            self.assertRaises(ValueError),
        ):
            next(trainer._training_batches(1, 0))

    @patch.dict(os.environ, ACCELERATE_USE_CPU="true")
    def test_final_updates_match_reference_gradients(self):
        for iterations, accumulation, windows in (
            (2, 3, [([0, 1], 2)]),
            (3, 3, [([0, 1, 2], 3)]),
            (5, 3, [([0, 1, 2], 3), ([3, 4], 2)]),
            (7, 3, [([0, 1, 2], 3), ([3, 4], 2), ([0, 1], 2)]),
            (5, 8, [([0, 1, 2, 3, 4], 5)]),
        ):
            with (
                self.subTest(iterations=iterations, accumulation=accumulation),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                cfg = root / "tiny.yaml"
                write_config(cfg, iterations, accumulation)
                check_updates(TinyDetector(cfg, root), windows)

    def test_two_ranks_resume_and_average_final_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_config(root / "tiny.yaml", 4, accumulation=2)
            for action in ("interrupt", "resume"):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node=2",
                        __file__,
                        action,
                        tmp,
                    ],
                    env={**os.environ, "ACCELERATE_USE_CPU": "true", "OMP_NUM_THREADS": "1"},
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @patch.dict(os.environ, ACCELERATE_USE_CPU="true")
    def test_accumulation_boundaries_and_terminal_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = root / "tiny.yaml"
            write_config(cfg, 6)
            baseline = TinyDetector(cfg, root / "baseline")
            baseline.train()
            # Interval 2 commits at the third batch. Interval 4 commits at the
            # end of the data pass. Batch 6 flushes the terminal accumulation.
            self.assertEqual(baseline.saves, [(3, True), (5, True), (6, True)])

            interrupted = TinyDetector(cfg, root)

            def interrupt():
                if interrupted.iter == 4:
                    raise KeyboardInterrupt

            with (
                patch.object(interrupted, "before_iter", interrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                interrupted.train()
            interrupted.progress.stop()
            self.assertEqual(interrupted.saves, baseline.saves[:1])

            state = torch.load(interrupted.exp_dir / "resume.pt", weights_only=True)
            self.assertEqual(state["progress"]["next_iter"], 3)
            self.assertEqual(state["loader_length"], 5)
            self.assertEqual(state["components"]["ema"]["updates"], 1)

            resumed = TinyDetector(cfg, root, resume=interrupted.exp_dir)
            resumed.train()
            self.assertEqual(resumed.samples, [3, 4, 0])
            self.assertEqual(resumed.saves, baseline.saves[1:])
            completed = TinyDetector(cfg, root, resume=interrupted.exp_dir)
            with patch.object(
                completed, "before_train", side_effect=AssertionError("training already finished")
            ):
                completed.train()
            self.assertEqual(completed.next_iter, 6)
            group_config = interrupted.exp_dir.parent / "config.yaml"
            self.assertEqual(experiment_config(completed.exp_dir), group_config)
            for trainer in (resumed, completed):
                torch.testing.assert_close(
                    trainer.model.state_dict(), baseline.model.state_dict(), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    trainer.optimizer.state_dict(), baseline.optimizer.state_dict(), atol=0, rtol=0
                )

                self.assertEqual(trainer.ema.updates, 3)
                self.assertEqual(trainer.lr_scheduler.last_epoch, 3)
                self.assertEqual(trainer.momentum_scheduler.last_epoch, 3)

            changed = load_config(cfg)
            changed.train.seed = 99
            save_config(changed, cfg)
            with self.assertRaisesRegex(ValueError, r"train\.seed"):
                TinyDetector(cfg, root, resume=interrupted.exp_dir).train()


def check_distributed_validation(trainer):
    dataset = ValidationImages()
    model = FixedDetections()
    trainer.cfg.val_dataloader = {"dataset": {"box_format": BoxFormat.xyxy}}
    for options in (
        {"batch_size": 1},
        {"sampler": [2, 0], "batch_size": 3},  # Only rank 0 receives a batch.
        {"sampler": [0, 1, 0, 2, 3, 4, 0], "batch_size": 2, "drop_last": True},
        {"batch_sampler": [[0, 1], [0], [2, 3, 4], [0]]},
    ):
        loader = DataLoader(dataset, collate_fn=dataset.collate_fn, **options)
        reference = MeanAveragePrecision(backend="faster_coco_eval", sync_on_compute=False)
        for data in loader:
            preds, target = convert_to_preds_and_target(data, model(data), 0.6, 300, BoxFormat.xyxy)
            reference.update(preds, target)
        trainer.val_dataloader = trainer.prepare_val_dataloader(loader)
        with patch.object(trainer.ema, "ema", model):
            trainer._val()
        assert model.training
        if trainer.accelerator.is_main_process:
            assert len(trainer.metric.groundtruth_box) == len(reference.groundtruth_box)
            assert trainer.results[-1][1] == reference.compute()["map"].item()


def two_rank_process(action, root):
    cfg = root / "tiny.yaml"
    if action == "interrupt":
        trainer = TinyDetector(cfg, root)
        seed = trainer.data_seed
        sampler = NumpyPermutationSampler(8, seed)
        loader = trainer.accelerator.prepare(DataLoader(range(8), batch_size=1, sampler=sampler))
        samples = [batch.item() for batch in iter_dataloader(loader, 0, seed=seed)]
        global_order = np.random.default_rng(seed).permutation(8).tolist()
        rank = trainer.accelerator.process_index
        assert samples == global_order[rank::2], (rank, samples, global_order)

        def interrupt():
            if trainer.iter == 2:
                raise KeyboardInterrupt

        with patch.object(trainer, "before_iter", interrupt):
            try:
                trainer.train()
            except KeyboardInterrupt:
                trainer.progress.stop()
        assert trainer.saves == [(2, True)]
        check_distributed_validation(trainer)
    else:
        (path,) = (root / "tiny").glob("*/resume.pt")
        failed = TinyDetector(cfg, root, resume=path.parent)
        with (
            patch(
                "torchsweetie.engine.det_trainer.atomic_torch_save",
                side_effect=OSError("disk full"),
            ) as write_last,
            unittest.TestCase().assertRaisesRegex(RuntimeError, "Rank 0: OSError: disk full"),
        ):
            failed.train()
        failed.progress.stop()
        if failed.accelerator.is_main_process:
            assert write_last.call_args.args[1] == path.parent / "last-3.pth"
        assert torch.load(path)["progress"]["next_iter"] == 2

        trainer = TinyDetector(cfg, root, resume=path.parent)
        # Batches 3 and 4 each end separate one-microbatch windows.
        check_updates(trainer, [([0, 1, 2, 3], 4), ([4, 0], 2), ([0, 1], 2)])
        rank = trainer.accelerator.process_index
        assert trainer.samples == ([4, 0] if rank == 0 else [0, 1]), (rank, trainer.samples)
        assert trainer.saves == [(4, True)], trainer.saves


if __name__ == "__main__":
    if sys.argv[1:2] in (["interrupt"], ["resume"]):
        two_rank_process(sys.argv[1], Path(sys.argv[2]))
    else:
        unittest.main()
