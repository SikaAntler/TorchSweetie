import os
import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf
from PIL import Image
from torch import nn
from torchvision.models import WeightsEnum

from torchsweetie.data import ClsTransform
from torchsweetie.engine import ClsTrainer
from torchsweetie.models.classifiers import ClsModel, build_classifier_for_restore
from torchsweetie.utils import MODELS, TRANSFORMS


@TRANSFORMS.register(scope="classification")
class PrivateRandomFlip(ClsTransform):
    def __init__(self, seed):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def __call__(self, data):
        if self.rng.random() < 0.5:
            data.image = np.flip(data.image, axis=1).copy()
        return data


@MODELS.register("ResumeTestModel", scope="classification")
def build_test_model(pretrained=False):
    return ClsModel(
        nn.Sequential(nn.Flatten(), nn.Dropout(0.35 if pretrained else 0)), nn.Linear(48, 2)
    )


def training_state(trainer):
    return deepcopy(
        {
            "model": trainer.model.state_dict(),
            "loss": trainer.loss_fn.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.lr_scheduler.state_dict(),
            "ema": trainer.ema.state_dict(),
            "metrics": trainer.checkpoint_metrics(),
        }
    )


class ClassificationResumeTest(unittest.TestCase):
    def test_pretrained_presets_build_the_same_model_offline(self):
        for name in ("vit_h_14", "inception_v3", "swin_v2_t"):
            with self.subTest(name=name), torch.device("meta"):
                cfg = OmegaConf.create(
                    {
                        "scope": "classification",
                        "name": name,
                        "weights": "torchvision",
                        "num_classes": 0,
                    }
                )
                # Build torchvision's real preset on meta tensors, without downloading its values.
                with (
                    patch.object(WeightsEnum, "get_state_dict", return_value={}),
                    patch.object(nn.Module, "load_state_dict"),
                    patch("torchsweetie.models.classifiers.initialization.print_main"),
                ):
                    original = MODELS.create(cfg)
                with patch.object(
                    WeightsEnum, "get_state_dict", side_effect=AssertionError("download")
                ):
                    restored = build_classifier_for_restore(cfg)
                restored.load_state_dict(original.state_dict(), strict=True)
                if name == "vit_h_14":
                    self.assertEqual((original.image_size, restored.image_size), (518, 518))
                if name == "inception_v3":
                    self.assertTrue(original.transform_input and restored.transform_input)
                    self.assertTrue(original.aux_logits and restored.aux_logits)

        with torch.device("meta"):
            cfg = OmegaConf.create(
                {
                    "scope": "classification",
                    "name": "convnext_tiny",
                    "weights": "missing.pth",
                    "num_classes": 3,
                }
            )
            self.assertEqual(build_classifier_for_restore(cfg).classifier[-1].out_features, 3)

    @patch.dict(os.environ, ACCELERATE_USE_CPU="true")
    def test_research_repeats_and_portable_engineering_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "dataset"
            data.mkdir()
            generator = np.random.default_rng(83)
            rows = []
            for index in range(12):
                path = data / f"{index}.png"
                Image.fromarray(generator.integers(256, size=(4, 4, 3), dtype="uint8")).save(path)
                rows.append(f"{path.name},{'cat' if index % 2 else 'dog'}\n")
            (data / "samples.csv").write_text("".join(rows))
            (data / "classes.csv").write_text("cat\ndog\n")
            dataset = {
                "dataset_file": str(data / "samples.csv"),
                "classes_file": str(data / "classes.csv"),
                "transforms": [{"name": "PrivateRandomFlip", "seed": "${train.seed}"}],
            }
            initial = root / "initial.pth"
            torch.save(build_test_model().state_dict(), initial)
            config = {
                "model": {"name": "ResumeTestModel", "_weights_": str(initial), "pretrained": True},
                "loss": {"name": "CenterLoss", "in_features": 48, "num_classes": 2, "lambda_": 0.1},
                "optimizer": {"name": "SGD", "lr": 0.1, "momentum": 0.85, "weight_decay": 0.01},
                "lr_scheduler": {"name": "LinearWarmUpLR", "num_steps": 3},
                "ema": {"tau": 2, "decay": 0.9},
                "train": {"num_epochs": 3, "seed": 42, "deterministic": True},
                "save": {"interval": 1, "best": True},
                "val": {"interval": 2},
                "train_dataloader": {
                    "dataset": dataset,
                    "shuffle": True,
                    "batch_size": 3,
                    "drop_last": True,
                    "num_workers": 1,
                    "persistent_workers": True,
                },
                "val_dataloader": {"dataset": dataset, "batch_size": 2},
            }
            cfg = root / "tiny.yaml"
            cfg.write_text(yaml.safe_dump(config))
            research = root / "research"
            first = ClsTrainer(cfg, research)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            scheduler_step = first.lr_scheduler.last_epoch
            with (
                patch.object(first, "iter_train_batches", return_value=iter(())),
                self.assertRaisesRegex(ValueError, "yielded no batches"),
            ):
                first.run_epoch()
            self.assertEqual(first.lr_scheduler.last_epoch, scheduler_step)
            initial_centers = first.loss_fn.centers.detach().clone()
            first.train()
            self.assertFalse(torch.equal(initial_centers, first.loss_fn.centers))
            self.assertIsNone(first.loss_fn.centers.grad)
            repeated = ClsTrainer(cfg, research)
            repeated.train()
            self.assertNotEqual(first.exp_dir, repeated.exp_dir)
            self.assertEqual(list(research.rglob("resume.pt")), [])
            torch.testing.assert_close(
                training_state(first), training_state(repeated), rtol=0, atol=0
            )

            config["train"]["checkpoint_interval"] = 1
            cfg.write_text(yaml.safe_dump(config))
            trainer = ClsTrainer(cfg, root / "engineering")
            committed = {}

            def interrupt_during_second_epoch():
                if trainer.epoch == 1:
                    committed.update(training_state(trainer))
                    trainer.optimizer.optimizer.register_step_post_hook(stop)

            def stop(*_):
                raise KeyboardInterrupt

            with (
                patch.object(trainer, "before_epoch", interrupt_during_second_epoch),
                self.assertRaises(KeyboardInterrupt),
            ):
                trainer.train()

            # Copy only the experiment directory. The snapshot names the original host.
            migrated = root / "migrated" / trainer.exp_dir.name
            shutil.copytree(trainer.exp_dir, migrated)
            (migrated / "record.csv").write_text("unfinished epoch")
            initial.unlink()
            relocated = data.rename(root / "relocated")
            dataset.update(
                dataset_file=str(relocated / "samples.csv"),
                classes_file=str(relocated / "classes.csv"),
            )
            cfg.write_text(yaml.safe_dump(config))
            saved_bytes = (migrated / "resume.pt").read_bytes()
            (relocated / "samples.csv").write_text(rows[0])
            with self.assertRaisesRegex(ValueError, "no batches"):
                ClsTrainer(cfg, root, resume=migrated).train()
            (relocated / "samples.csv").write_text("".join(rows))
            (relocated / "classes.csv").write_text("dog\ncat\n")
            with self.assertRaisesRegex(ValueError, "Class names or their order"):
                ClsTrainer(cfg, root, resume=migrated).train()
            (relocated / "classes.csv").write_text("cat\ndog\n")
            self.assertEqual((migrated / "resume.pt").read_bytes(), saved_bytes)
            self.assertEqual((migrated / "record.csv").read_text(), "unfinished epoch")

            resumed = ClsTrainer(cfg, root, resume=migrated)
            epochs = []

            def verify_restore():
                torch.testing.assert_close(training_state(resumed), committed, rtol=0, atol=0)
                self.assertEqual(len((migrated / "record.csv").read_text().splitlines()), 2)

            with (
                patch.object(resumed, "before_train", verify_restore),
                patch.object(resumed, "before_epoch", lambda: epochs.append(resumed.epoch)),
            ):
                resumed.train()

            self.assertEqual(epochs, [1, 2])
            self.assertEqual([row[0] for row in resumed.results], [0, 1, 2])
            self.assertEqual([p.name for p in migrated.glob("best-*.pth")], ["best-1.pth"])
            torch.testing.assert_close(
                torch.load(migrated / "last-2.pth"), resumed.ema.ema.state_dict()
            )


if __name__ == "__main__":
    unittest.main()
