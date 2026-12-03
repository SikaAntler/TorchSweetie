import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from omegaconf import OmegaConf

from torchsweetie.utils.config import (
    experiment_config,
    load_config,
    resolved_settings,
    save_experiment_config,
)


class ExperimentConfigTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.group = self.root / "runs" / "variant"

    def test_train_seed_is_available_while_resolving_inherited_config(self):
        base = self.root / "base.yaml"
        base.write_text("train: {num_epochs: 3}\ntransform: {seed: 0}\n")
        variant = self.root / "variant.yaml"
        variant.write_text("_base_: base.yaml\ntransform: {seed: '${train.seed}'}\n")
        cfg = load_config(variant)
        self.assertEqual(cfg.transform.seed, 1997)
        self.assertEqual(resolved_settings(cfg)["transform"]["seed"], 1997)
        base.write_text("train: {num_epochs: 3, seed: 71}\ntransform: {seed: 0}\n")
        self.assertEqual(load_config(variant).transform.seed, 71)

    def test_nested_delete_replaces_only_the_selected_parent_block(self):
        (self.root / "baseline.yaml").write_text(
            "model: {backbone: resnet, head: {name: Linear, bias: true}}\naugmentation: 0\n"
        )
        variant = self.root / "variant.yaml"
        variant.write_text(
            "_base_: baseline.yaml\n"
            "model: {_delete_: false, head: {_delete_: true, name: MLP}}\n"
            "augmentation: {prob: 0.5}\n"
        )
        self.assertEqual(
            load_config(variant),
            {
                "model": {"backbone": "resnet", "head": {"name": "MLP"}},
                "augmentation": {"prob": 0.5},
            },
        )

    def test_repeated_runs_share_resolved_config_and_seed(self):
        (self.root / "baseline.yaml").write_text("train: {seed: 42}\noptimizer: {lr: 0.1}\n")
        variant = self.root / "variant.yaml"
        variant.write_text("_base_: baseline.yaml\noptimizer: {lr: 0.05}\n")
        cfg = load_config(variant)
        first, second = self.group / "first", self.group / "second"
        save_experiment_config(cfg, first)
        shared = self.group / "config.yaml"
        self.assertEqual(load_config(shared), {"train": {"seed": 42}, "optimizer": {"lr": 0.05}})
        self.assertEqual(load_config(first / "config.yaml"), cfg)

        # A repeat must leave even the original formatting of the group file intact.
        original = "# recorded baseline\n" + shared.read_text()
        shared.write_text(original)
        save_experiment_config(cfg, second)
        self.assertEqual(shared.read_text(), original)
        self.assertEqual(load_config(second / "config.yaml"), cfg)
        self.assertEqual(experiment_config(second), shared)

        cfg.train.seed = 99
        with self.assertRaisesRegex(ValueError, r"train\.seed"):
            save_experiment_config(cfg, self.group / "different-seed")
        self.assertFalse((self.group / "different-seed").exists())
        self.assertEqual(shared.read_text(), original)
        shared.write_text(OmegaConf.to_yaml(cfg))
        self.assertEqual(load_config(first / "config.yaml").train.seed, 42)
        with self.assertRaisesRegex(ValueError, r"train\.seed"):
            experiment_config(first)

    def test_lookup_checks_snapshot_and_supports_both_historical_layouts(self):
        run = self.group / "first"
        run.mkdir(parents=True)
        shared, snapshot = self.group / "config.yaml", run / "config.yaml"
        fallback = self.root / "original.yaml"
        fallback.write_text("train: {seed: 1}\n")
        self.assertEqual(experiment_config(run, str(fallback)), fallback)
        with self.assertRaises(FileNotFoundError):
            experiment_config(run)
        snapshot.write_text("train: {seed: 42}\n")
        self.assertEqual(experiment_config(run), snapshot)
        with self.assertRaisesRegex(ValueError, r"train\.seed"):
            experiment_config(run, str(fallback))
        shared.write_text("train: {seed: 99}\n")
        with self.assertRaisesRegex(ValueError, r"train\.seed"):
            experiment_config(run, str(fallback))
        snapshot.unlink()
        self.assertEqual(experiment_config(run), shared)

    def test_runtime_config_uses_local_paths_and_preserves_the_recipe(self):
        run = self.group / "first"
        original = self.root / "source.yaml"
        original.write_text(
            "CLASSES_FILE: &classes /old/classes.csv\n"
            "train: {checkpoint_interval: 50}\n"
            "model: {name: Example, _weights_: /old/pretrained.pth}\n"
            "optimizer: {lr: 0.1}\n"
            "loss: {dist_file: /old/dist.csv}\n"
            "train_dataloader: &loader\n"
            "  batch_size: 4\n"
            "  num_workers: 2\n"
            "  dataset:\n"
            "    dataset_file: /old/set.csv\n"
            "    classes_file: *classes\n"
            "    transforms: [{name: Example, csv_file: /old/filter.csv, threshold: 0.5}]\n"
            "test_dataloader: *loader\n"
        )
        save_experiment_config(load_config(original), run)
        snapshot = run / "config.yaml"
        shared = self.group / "config.yaml"
        archived = shared.read_text()

        local = self.root / "local.yaml"
        relocated = (
            original.read_text()
            .replace("/old/", "/new/")
            .replace("num_workers: 2", "num_workers: 6\n  pin_memory: true")
            .replace("checkpoint_interval: 50", "checkpoint_interval: 100")
        )
        local.write_text(relocated)
        selected = experiment_config(run, local)
        self.assertEqual(selected, local)
        self.assertEqual(
            load_config(selected).test_dataloader.dataset.classes_file, "/new/classes.csv"
        )
        self.assertEqual(snapshot.read_text(), archived)
        self.assertEqual(shared.read_text(), archived)

        for key, changed, path in (
            ("batch_size: 4", "batch_size: 8", "train_dataloader.batch_size"),
            ("lr: 0.1", "lr: 0.01", "optimizer.lr"),
            ("threshold: 0.5", "threshold: 0.8", "train_dataloader.dataset.transforms"),
        ):
            with self.subTest(setting=key):
                local.write_text(relocated.replace(key, changed))
                with self.assertRaisesRegex(ValueError, path):
                    experiment_config(run, local)

    def test_first_run_ignores_an_abandoned_staging_directory(self):
        abandoned = self.group / ".new-run-abandoned"
        abandoned.mkdir(parents=True)
        (abandoned / "config.yaml").write_text("train: {seed: 99}\n")

        cfg = OmegaConf.create({"train": {"seed": 42}})
        run = self.group / "first"
        save_experiment_config(cfg, run)
        self.assertEqual(load_config(self.group / "config.yaml"), cfg)
        self.assertEqual(load_config(run / "config.yaml"), cfg)

    def test_mixed_legacy_group_preserves_its_historical_runs(self):
        shared = self.group / "config.yaml"
        for seed in (42, 99):
            run = self.group / str(seed)
            run.mkdir(parents=True)
            (run / "config.yaml").write_text(f"train: {{seed: {seed}}}\n")
        with self.assertRaisesRegex(ValueError, r"train\.seed"):
            save_experiment_config(load_config(self.group / "42/config.yaml"), self.group / "new")
        self.assertFalse(shared.exists())
        self.assertFalse((self.group / "new").exists())
        for seed in (42, 99):
            path = experiment_config(self.group / str(seed))
            self.assertEqual(load_config(path).train.seed, seed)

    def test_default_seed_in_new_and_historical_runs(self):
        old, fresh = self.group / "old", self.group / "fresh"
        old.mkdir(parents=True)
        (old / "config.yaml").write_text("train: {num_epochs: 3}\n")
        save_experiment_config(load_config(old / "config.yaml"), fresh)
        shared = self.group / "config.yaml"
        for path in (shared, fresh / "config.yaml"):
            self.assertEqual(load_config(path).train.seed, 1997)
        self.assertEqual(experiment_config(old), shared)
        cfg = OmegaConf.create({"train": {"num_epochs": 3, "seed": 1997}})
        save_experiment_config(cfg, self.group / "repeat")
        self.assertEqual(experiment_config(self.group / "repeat"), shared)

    def test_concurrent_first_runs_cannot_publish_conflicting_group_configs(self):
        start = Barrier(2)

        def launch(seed):
            cfg = OmegaConf.create({"train": {"seed": seed}})
            start.wait(timeout=10)
            try:
                save_experiment_config(cfg, self.group / str(seed))
            except ValueError as exc:
                self.assertIn("train.seed", str(exc))
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = dict(zip((42, 99), pool.map(launch, (42, 99)), strict=True))
        self.assertEqual(sum(results.values()), 1)
        winner = load_config(self.group / "config.yaml").train.seed
        self.assertTrue(results[winner])
        for seed, succeeded in results.items():
            self.assertEqual((self.group / str(seed)).exists(), succeeded)
        self.assertEqual(experiment_config(self.group / str(winner)), self.group / "config.yaml")

    def test_concurrent_runs_reserve_distinct_timestamp_directories(self):
        timestamp = self.group / "20261120-083000"
        start = Barrier(2)

        def launch(_):
            start.wait(timeout=10)
            return save_experiment_config({"train": {}}, timestamp, unique=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = set(pool.map(launch, range(2)))
        self.assertEqual(paths, {timestamp, self.group / f"{timestamp.name}(1)"})
        for path in paths:
            self.assertEqual(load_config(path / "config.yaml").train.seed, 1997)
        with self.assertRaises(FileExistsError):
            save_experiment_config({"train": {}}, timestamp)


if __name__ == "__main__":
    unittest.main()
