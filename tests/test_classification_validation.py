import os
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

from torchsweetie.data import ClsDataPack, ClsModelOutput
from torchsweetie.engine import ClsTrainer
from torchsweetie.engine.checkpoint import TrainingCheckpoint


def collate_samples(indices):
    targets = torch.tensor(indices) % 2
    return ClsDataPack(torch.ones(len(indices), 1), targets, torch.ones(len(indices), 2))


class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.offset = nn.Buffer(torch.tensor(0.0))

    def forward(self, data):
        score = (self.weight + self.offset) * data.inputs[:, 0]
        return ClsModelOutput(torch.stack((score, -score), dim=1), data.inputs)


class TinyClassifier(ClsTrainer):
    def build_model(self):
        return BinaryClassifier()

    def build_train_dataloader(self):
        return DataLoader(range(5), batch_size=2, collate_fn=collate_samples)

    def build_val_dataloader(self):
        return DataLoader(range(5), batch_size=2, collate_fn=collate_samples)


class ClassificationValidationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, ACCELERATE_USE_CPU="true"))
        self.cfg = self.root / "tiny.yaml"
        self.cfg.write_text(
            "train: {num_epochs: 2, checkpoint_interval: 1}\n"
            "loss: {name: CrossEntropyLoss}\n"
            "optimizer: {name: SGD, lr: 0.01, momentum: 0, weight_decay: 0}\n"
            "save: {interval: 1, best: true, last: true}\n"
        )

    def test_accuracy_counts_samples_emitted_by_sampler(self):
        trainer = TinyClassifier(self.cfg, self.root)
        for options in (
            {"batch_size": 2},
            {"batch_size": 3, "sampler": [4, 0]},  # Only one rank gets a batch.
            {"batch_size": 2, "drop_last": True},
            {"batch_size": 2, "sampler": [0, 0, 2, 1, 1, 4, 3], "drop_last": True},
            {"batch_sampler": [[0, 1], [3], [2, 4, 4]]},
        ):
            with self.subTest(options=options):
                source = DataLoader(range(5), collate_fn=collate_samples, **options)
                targets = torch.cat([data.targets for data in source])
                # Rank 0's model predicts class 0. A stale buffer on rank 1 predicts class 1.
                if not trainer.accelerator.is_main_process:
                    trainer.accelerator.unwrap_model(trainer.model).offset.fill_(-5)
                trainer.val_dataloader = trainer.prepare_val_dataloader(source)
                trainer._val()
                if trainer.accelerator.is_main_process:
                    self.assertEqual(trainer.accuracy, (targets == 0).sum().item() / len(targets))

        source = DataLoader(range(5), sampler=[], batch_size=2, collate_fn=collate_samples)
        trainer.val_dataloader = trainer.prepare_val_dataloader(source)
        with self.assertRaisesRegex(ValueError, "validation dataloader yielded no samples"):
            trainer._val()

    def test_record_write_error_reaches_every_rank(self):
        trainer = TinyClassifier(self.cfg, self.root)
        expected = OSError if trainer.accelerator.num_processes == 1 else RuntimeError
        with (
            patch.object(trainer, "_write_record", side_effect=OSError("cannot write record.csv")),
            self.assertRaisesRegex(expected, r"cannot write record\.csv"),
        ):
            trainer.train()

    def test_resume_between_final_weights_and_checkpoint(self):
        with self.cfg.open("a") as config:
            config.write("ema: {tau: 2, decay: 0.9}\n")
        trainer = TinyClassifier(self.cfg, self.root)
        directory = trainer.exp_dir
        checkpoint = directory / "resume.pt"
        replace = os.replace

        def interrupt_at_replace(src, dst):
            if dst == checkpoint and trainer.epoch == 1:
                raise KeyboardInterrupt("interrupted before replace")
            return replace(src, dst)

        with (
            patch("torchsweetie.engine.checkpoint.os.replace", side_effect=interrupt_at_replace),
            self.assertRaisesRegex(KeyboardInterrupt, "interrupted before replace"),
        ):
            trainer.train()
        committed = torch.load(checkpoint)
        self.assertEqual(committed["progress"]["next_epoch"], 1)
        self.assertEqual(committed["progress"]["metrics"]["best_epoch"], 0)
        for name in (".best-0.pth", "epoch-1.pth", "last-1.pth", "best-1.pth"):
            self.assertTrue((directory / name).is_file(), name)
        self.assertEqual(len((directory / "record.csv").read_text().splitlines()), 3)

        # A single rank cannot open the experiment during the next launch.
        require_file = TrainingCheckpoint.require_file
        last_rank = trainer.accelerator.num_processes - 1

        def stop_on_last_rank(path):
            if trainer.accelerator.process_index == last_rank:
                raise SystemExit(23)
            return require_file(path)

        with (
            patch.object(TrainingCheckpoint, "require_file", side_effect=stop_on_last_rank),
            self.assertRaises(SystemExit) as stopped,
        ):
            TinyClassifier(self.cfg, self.root, resume=directory)
        self.assertEqual(stopped.exception.code, 23)

        resumed = TinyClassifier(self.cfg, self.root, resume=directory)
        epochs = []

        def check_rollback():
            if resumed.accelerator.is_main_process:
                self.assertEqual(resumed.results, committed["progress"]["metrics"]["results"])
                epoch, loss, accuracy = resumed.results[0]
                self.assertEqual(
                    (directory / "record.csv").read_text().splitlines(),
                    ["epoch,loss,accuracy", f"{epoch},{loss['loss']},{accuracy}"],
                )
                self.assertEqual(
                    sorted(p.name for p in directory.glob("*.pth")), ["best-0.pth", "epoch-0.pth"]
                )
                torch.testing.assert_close(
                    torch.load(directory / "best-0.pth"), committed["components"]["ema"]["ema"]
                )

        with (
            patch.object(resumed, "before_train", side_effect=check_rollback),
            patch.object(resumed, "before_epoch", side_effect=lambda: epochs.append(resumed.epoch)),
        ):
            resumed.train()
        self.assertEqual(epochs, [1])
        if resumed.accelerator.is_main_process:
            self.assertEqual(torch.load(checkpoint)["progress"]["next_epoch"], 2)
            self.assertEqual([p.name for p in directory.glob("last-*.pth")], ["last-1.pth"])
            torch.testing.assert_close(
                torch.load(directory / "last-1.pth"), resumed.ema.ema.state_dict(), rtol=0, atol=0
            )

    def test_two_ranks_validate_and_recover(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                __file__,
                "ddp",
            ],
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            check=False,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    if sys.argv[1:] == ["ddp"]:
        torch.distributed.init_process_group("gloo", timeout=timedelta(seconds=15))
        sys.argv[1:] = [
            "ClassificationValidationTest.test_accuracy_counts_samples_emitted_by_sampler",
            "ClassificationValidationTest.test_record_write_error_reaches_every_rank",
            "ClassificationValidationTest.test_resume_between_final_weights_and_checkpoint",
        ]
    unittest.main()
