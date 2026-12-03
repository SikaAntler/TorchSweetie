import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from accelerate import Accelerator
from torch import nn
from torch.utils.data import DataLoader

from torchsweetie.engine import checkpoint
from torchsweetie.utils import ModelEMA


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        accelerator = Accelerator(cpu=True)
        self.addCleanup(accelerator.free_memory)
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        model, optimizer = accelerator.prepare(model, optimizer)
        self.trainer = SimpleNamespace(
            exp_dir=self.directory,
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            loss_fn=nn.BatchNorm1d(2),
            train_dataloader=DataLoader(range(10)),
            val_dataloader=None,
            lr_scheduler=scheduler,
            momentum_scheduler=None,
            ema=ModelEMA(model, decay=0.9, tau=2, updates=0),
            SCOPE="classification",
        )
        self.config = {"train": {"seed": 12}}
        self.store = checkpoint.TrainingCheckpoint(self.trainer, self.config)

    def test_failed_save_preserves_previous_state_and_best(self):
        t = self.trainer
        t.loss_fn(torch.randn(4, 2))
        t.model(torch.ones(1, 2)).sum().backward()
        t.optimizer.step()
        t.lr_scheduler.step()
        t.ema.update(t.model)
        self.directory.joinpath("best-1.pth").write_bytes(b"committed best")
        self.directory.joinpath("best-1-loss.pth").touch()
        progress = {"next_epoch": 2, "metrics": {"best_epoch": 1}}
        self.store.save(progress)
        model = deepcopy(t.model.state_dict())
        loss = deepcopy(t.loss_fn.state_dict())
        optimizer = deepcopy(t.optimizer.state_dict())
        ema = deepcopy(t.ema.state_dict())

        with torch.no_grad():
            t.model.weight.add_(1)
            t.loss_fn.running_mean.zero_()
            t.optimizer.param_groups[0]["lr"] = 10
            t.ema.update(t.model)
            t.lr_scheduler.step()
        for name in ("best-2.pth", "epoch-2.pth", "last-2.pth", "my-model.pth"):
            (self.directory / name).touch()
        self.store.retire_best(1)
        self.assertEqual([p.name for p in self.directory.glob("best-*.pth")], ["best-2.pth"])
        (self.directory / "best-3.pth").touch()
        self.store.retire_best(2)
        self.assertFalse((self.directory / "best-2.pth").exists())

        with (
            patch.object(checkpoint.os, "replace", side_effect=OSError("out of space")),
            self.assertRaisesRegex(OSError, "out of space"),
        ):
            self.store.save({"next_epoch": 4, "metrics": {"best_epoch": 3}})
        self.assertFalse(list(self.directory.glob("*.tmp")))

        self.assertEqual(self.store.load(), progress)
        self.assertEqual((self.directory / "best-1.pth").read_bytes(), b"committed best")
        self.assertTrue((self.directory / "best-1-loss.pth").exists())
        self.assertTrue((self.directory / "my-model.pth").exists())
        self.assertFalse((self.directory / "best-3.pth").exists())
        self.assertFalse((self.directory / "last-2.pth").exists())
        self.assertFalse((self.directory / "epoch-2.pth").exists())
        torch.testing.assert_close(t.model.state_dict(), model)
        torch.testing.assert_close(t.loss_fn.state_dict(), loss)
        torch.testing.assert_close(t.optimizer.state_dict(), optimizer)
        torch.testing.assert_close(t.ema.state_dict(), ema)
        self.assertEqual(t.lr_scheduler.last_epoch, 1)

        (self.directory / "best-2.pth").touch()
        self.store.retire_best(1)
        self.store.save({"next_epoch": 3, "metrics": {"best_epoch": 2}})
        self.assertEqual(self.store.committed_best, 2)
        self.assertFalse((self.directory / ".best-1.pth").exists())

    def test_reject_incompatible_training_state(self):
        self.trainer.SCOPE = "detection"
        self.store.save({"next_iter": 10, "metrics": {"best_iter": -1}})
        self.trainer.train_dataloader = DataLoader(range(5))
        with self.assertRaisesRegex(ValueError, "10.*per-rank length.*5"):
            self.store.load()
        self.trainer.train_dataloader = DataLoader(range(10))
        self.config["train"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, r"train\.seed"):
            self.store.load()
        self.config["train"]["seed"] -= 1

        state = torch.load(self.store.path, weights_only=True)
        state["world_size"] = 2
        torch.save(state, self.store.path)
        with self.assertRaisesRegex(ValueError, "world size 2.*1"):
            self.store.load()

    def test_effective_accumulation_must_match_the_original_launch(self):
        self.config["train"]["gradient_accumulation_steps"] = 3
        with patch.dict(os.environ, ACCELERATE_GRADIENT_ACCUMULATION_STEPS="3"):
            self.trainer.accelerator = Accelerator(cpu=True, gradient_accumulation_steps=3)
            original = checkpoint.TrainingCheckpoint(self.trainer, self.config)
            original.save({"next_epoch": 1, "metrics": {}})
        with patch.dict(os.environ, ACCELERATE_GRADIENT_ACCUMULATION_STEPS="1"):
            self.trainer.accelerator = Accelerator(cpu=True, gradient_accumulation_steps=3)
            resumed = checkpoint.TrainingCheckpoint(self.trainer, self.config)
            with self.assertRaisesRegex(ValueError, r"gradient_accumulation_steps=3.*\(1\)"):
                resumed.load()

    def test_checkpoint_format_version(self):
        progress = {"next_epoch": 1, "metrics": {}}
        self.store.save(progress)
        state = torch.load(self.store.path, weights_only=True)
        self.assertEqual(state["version"], 1)
        self.assertEqual(self.store.load(), progress)

        state["version"] = 2
        torch.save(state, self.store.path)
        with self.assertRaisesRegex(ValueError, r"Unsupported resume\.pt version 2 \(expected 1\)"):
            self.store.load()

    def test_require_checkpoint_in_experiment_directory(self):
        with self.assertRaisesRegex(FileNotFoundError, r"resume\.pt"):
            self.store.require_file(self.directory)
        self.store.path.touch()
        self.assertEqual(self.store.require_file(self.directory), self.store.path)
        with self.assertRaisesRegex(ValueError, "experiment directory"):
            self.store.require_file(self.store.path)


if __name__ == "__main__":
    unittest.main()
