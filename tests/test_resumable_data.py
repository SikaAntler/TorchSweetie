import random
import tempfile
import unittest
from contextlib import redirect_stdout
from csv import reader
from io import BytesIO, StringIO
from json import loads
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from accelerate.data_loader import prepare_data_loader
from omegaconf import OmegaConf
from PIL import Image
from rich.console import Console
from torch.utils.data import (
    BatchSampler,
    Dataset,
    DistributedSampler,
    Sampler,
    SequentialSampler,
    SubsetRandomSampler,
    WeightedRandomSampler,
)

from torchsweetie.data import (
    Annotation,
    BBox,
    create_cls_dataloader,
    create_det_dataloader,
    iter_dataloader,
)
from torchsweetie.data.cls_samplers import ClassBalancedBatchSampler
from torchsweetie.data.dataloader import (
    build_dataloader,
    check_global_sampler,
    check_replayable_sampler,
)
from torchsweetie.engine import ClsExporter, ClsTester, DetExporter, DetTester
from torchsweetie.tasks import SimilarSamplesFinder
from torchsweetie.utils.print_report import get_report


class RandomSamples(Dataset):
    collate_fn = staticmethod(torch.stack)
    labels = [0, 1] * 9 + [0]

    def __init__(self):
        self.visits = []

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        self.visits.append(index)
        return torch.tensor([index, random.random(), np.random.random(), torch.rand(()).item()])


class PermutationSampler(Sampler):
    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(self.generator.permutation(self.size).tolist())


class EpochPermutationSampler(PermutationSampler):
    def set_epoch(self, epoch):
        self.generator = np.random.default_rng(self.seed + epoch)


class DataLoaderTest(unittest.TestCase):
    def loader(self, dataset, rank=None, workers=0, kind="shuffle"):
        cfg = OmegaConf.create(
            {
                "batch_size": 3,
                "shuffle": kind == "shuffle",
                "num_workers": workers,
                "persistent_workers": workers > 0,
            }
        )
        sampler = None
        batch_sampler = None
        if kind == "weighted":
            sampler = WeightedRandomSampler(range(1, 20), num_samples=19)
        if kind == "subset":
            sampler = SubsetRandomSampler(range(0, len(dataset), 2))
        if kind == "custom":
            sampler = EpochPermutationSampler(len(dataset), 937)
        if kind == "balanced":
            batch_sampler = ClassBalancedBatchSampler(dataset, 2, 2, 1)
        loader = build_dataloader(dataset, cfg, sampler, batch_sampler)
        if rank is None:
            return loader
        return prepare_data_loader(loader, num_processes=2, process_index=rank)

    def test_all_ranks_shard_one_global_order(self):
        for kind in ("shuffle", "weighted", "balanced"):
            with self.subTest(kind=kind):
                loader = self.loader(RandomSamples(), kind=kind)
                batches = list(iter_dataloader(loader, 3, seed=937))
                indices = [batch[:, 0].tolist() for batch in batches]
                for rank in (0, 1):
                    sharded = self.loader(RandomSamples(), rank, kind=kind)
                    local = list(iter_dataloader(sharded, 3, seed=937))
                    for actual, expected in zip(local, indices[rank::2]):
                        # Accelerate pads the last incomplete batch.
                        self.assertEqual(actual[: len(expected), 0].tolist(), expected)
                following = list(iter_dataloader(loader, 4, seed=937))
                self.assertNotEqual(indices, [batch[:, 0].tolist() for batch in following])

    def test_resume_skips_indices_without_reading_consumed_samples(self):
        fresh = RandomSamples()
        sharded = self.loader(fresh, rank=1)
        actual = torch.cat(list(iter_dataloader(sharded, 3, 2, seed=937)))
        full = self.loader(RandomSamples(), rank=1)
        expected = torch.cat(list(iter_dataloader(full, 3, seed=937))[2:])
        self.assertEqual(actual[:, 0].tolist(), expected[:, 0].tolist())
        self.assertEqual(fresh.visits, actual[:, 0].int().tolist())

    def test_custom_sampler_without_generator_can_train_and_skip(self):
        dataset = RandomSamples()
        cfg = OmegaConf.create({"batch_size": 2})
        loader = build_dataloader(dataset, cfg, range(8))
        check_replayable_sampler(loader)
        data = torch.cat(list(iter_dataloader(loader, 4, 1, seed=99)))
        self.assertEqual(data[:, 0].tolist(), list(range(2, 8)))

    def test_later_pass_resume_replays_each_rank_after_skipped_batches(self):
        for kind in ("shuffle", "weighted", "subset", "balanced", "custom"):
            for rank in (0, 1):
                with self.subTest(kind=kind, rank=rank):
                    full = self.loader(RandomSamples(), rank, kind=kind)
                    check_replayable_sampler(full)
                    list(iter_dataloader(full, 0, seed=937))
                    expected = list(iter_dataloader(full, 1, seed=937))[1:]
                    fresh = self.loader(RandomSamples(), rank, kind=kind)
                    actual = list(iter_dataloader(fresh, 1, 1, seed=937))
                    self.assertEqual(
                        [b[:, 0].tolist() for b in actual],
                        [b[:, 0].tolist() for b in expected],
                    )

    def test_stateful_sampler_without_epoch_support_requires_fresh_training(self):
        dataset = RandomSamples()
        cfg = OmegaConf.create({"batch_size": 2})
        loader = build_dataloader(dataset, cfg, PermutationSampler(len(dataset), 937))
        with self.assertRaisesRegex(ValueError, r"PermutationSampler.*set_epoch"):
            check_replayable_sampler(loader)
        self.assertEqual(len(torch.cat(list(iter_dataloader(loader, 0, seed=937)))), len(dataset))

    def test_reject_prepartitioned_samplers(self):
        dataset = RandomSamples()
        cfg = OmegaConf.create({"batch_size": 2})
        sampler = DistributedSampler(dataset, num_replicas=2, rank=1)
        for loader in (
            build_dataloader(dataset, cfg, sampler=sampler),
            build_dataloader(dataset, cfg, batch_sampler=BatchSampler(sampler, 2, False)),
        ):
            with self.assertRaisesRegex(ValueError, "DistributedSampler"):
                check_global_sampler(loader)

    def test_same_seed_full_runs_with_persistent_workers(self):
        def full_run():
            torch.manual_seed(39)
            loader = self.loader(RandomSamples(), workers=2)
            return torch.cat(
                [torch.cat(list(iter_dataloader(loader, epoch, seed=937))) for epoch in range(2)]
            )

        self.assertTrue(torch.equal(full_run(), full_run()))

    def test_detection_class_names_survive_training_report_and_export(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        Image.new("RGB", (4, 4)).save(root / "sample.png")
        (root / "classes.csv").write_text("01\n1\nNA\n2.50\n")
        (root / "samples.csv").write_text("sample.png,boxes.json\n")
        cfg = OmegaConf.create(
            {
                "batch_size": 1,
                "dataset": {
                    "dataset_file": str(root / "samples.csv"),
                    "classes_file": str(root / "classes.csv"),
                    "box_format": "xyxy",
                },
            }
        )
        labels = ["01", "1", "NA", "2.50"]
        boxes = [BBox(False, label, 1.0, 0.0, 0.0, 2.0, 2.0, 1) for label in labels]
        annotation = Annotation("", "sample.png", 4, 4, boxes)
        annotation.to_json(root / "boxes.json")
        loader = create_det_dataloader(cfg)
        self.assertEqual(loader.dataset.classes, ("01", "1", "NA", "2.50"))
        self.assertEqual(next(iter(loader)).cls_idxs.tolist(), [0, 1, 2, 3])
        saved = BytesIO()
        torch.save(loader.dataset.classes, saved)
        saved.seek(0)
        self.assertEqual(torch.load(saved), create_det_dataloader(cfg).dataset.classes)

        tester = DetTester.__new__(DetTester)
        tester.dataloader, tester.exp_dir, tester.console = loader, root, Console()
        tester.result = {
            "classes": torch.tensor([0, 2]),
            "map_per_class": torch.tensor([0.25, 0.75]),
            "map": torch.tensor(0.5),
            "map_50": torch.tensor(0.5),
            "map_75": torch.tensor(0.5),
        }
        tester.report(3)
        with (root / "report.csv").open() as report:
            self.assertEqual(list(reader(report))[:2], [["01", "0.25"], ["NA", "0.75"]])

        config = root / "model.yaml"
        OmegaConf.save(OmegaConf.create({"train_dataloader": cfg}), config)
        with patch.object(DetExporter, "build_model", return_value=torch.nn.Identity()):
            exporter = DetExporter(config, root, "last.pth")
        self.assertEqual(loads(exporter.metadata["names"]), list(loader.dataset.classes))

    def test_classification_sampler_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (3, 3)).save(root / "sample.png")
            (root / "classes.csv").write_text("a\nb\nc\n", encoding="utf-8")
            (root / "counts.csv").write_text("a,10\nb,0\nc,5\n", encoding="utf-8")
            (root / "set.csv").write_text("sample.png,a\nsample.png,c\n" * 5, encoding="utf-8")
            for key, settings in (
                ("sampler", {"name": "ClassBalancedSampler"}),
                (
                    "batch_sampler",
                    {"name": "SquareRootSampler", "dist_file": str(root / "counts.csv")},
                ),
                (
                    "batch_sampler",
                    {
                        "name": "ClassBalancedBatchSampler",
                        "num_classes": 3,
                        "num_sample_classes": 2,
                        "samples_per_class": 1,
                    },
                ),
            ):
                with self.subTest(settings=settings):
                    cfg = OmegaConf.create(
                        {
                            "batch_size": 2,
                            key: settings,
                            "dataset": {
                                "dataset_file": str(root / "set.csv"),
                                "classes_file": str(root / "classes.csv"),
                                "transforms": [],
                            },
                        }
                    )
                    full = create_cls_dataloader(cfg)
                    fresh = create_cls_dataloader(cfg)
                    self.assertEqual(full.dataset.classes, ("a", "b", "c"))
                    self.assertEqual(full.dataset.labels[:2], (0, 2))
                    self.assertEqual(full.dataset[1].label, 2)
                    self.assertEqual(
                        full.dataset.dataset[:2],
                        [(root / "sample.png", "a"), (root / "sample.png", "c")],
                    )
                    expected = [
                        batch.targets.tolist() for batch in iter_dataloader(full, 1, seed=12)
                    ]
                    actual = [
                        batch.targets.tolist() for batch in iter_dataloader(fresh, 1, 2, seed=12)
                    ]
                    self.assertEqual(actual, expected[2:])

    def test_class_names_records_reports_and_export_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (3, 3)).save(root / "sample.png")
            (root / "classes.csv").write_text("01\n1\nNA\n")
            (root / "samples.csv").write_text("sample.png,1\nmissing.png,other\nsample.png,01\n")
            cfg = OmegaConf.create(
                {
                    "batch_size": 2,
                    "dataset": {
                        "dataset_file": str(root / "samples.csv"),
                        "classes_file": str(root / "classes.csv"),
                        "transforms": [{"name": "RandomHorizontalFlip"}],
                    },
                }
            )
            output = StringIO()
            with redirect_stdout(output):
                loader = create_cls_dataloader(cfg)
            self.assertIn("missing.png of other is ignored", output.getvalue())
            dataset = loader.dataset
            self.assertEqual(dataset.classes, ("01", "1", "NA"))
            self.assertIs(dataset.transforms[0].dataset, dataset.dataset)
            self.assertEqual(
                dataset.dataset, [(root / "sample.png", "1"), (root / "sample.png", "01")]
            )
            dataset.dataset.reverse()
            self.assertEqual(dataset.labels, (0, 1))
            self.assertEqual([item.label for item in dataset], [0, 1])

            tester = ClsTester.__new__(ClsTester)
            tester.dataloader, tester.exp_dir = loader, root
            tester.y_true = tester.y_pred = list(dataset.labels)
            tester.report(3)
            self.assertEqual(
                get_report(root / "report.csv").index[:3].tolist(), list(dataset.classes)
            )

            config = root / "model.yaml"
            OmegaConf.save(OmegaConf.create({"train_dataloader": cfg}), config)
            with patch.object(ClsExporter, "build_model", return_value=torch.nn.Identity()):
                exporter = ClsExporter(config, root, "last.pth")
            self.assertEqual(loads(exporter.metadata["names"]), list(dataset.classes))

            # Feature rows follow the filtered records even when the training loader shuffles.
            cfg.shuffle = True
            OmegaConf.save(
                OmegaConf.create({"model": {"name": "identity"}, "train_dataloader": cfg}), config
            )
            torch.save({}, root / "last.pth")
            supplement = root / "supplement.csv"
            supplement.write_text("missing.png,other\nsample.png,01\n")
            with patch(
                "torchsweetie.tasks.similar_samples_finder.build_classifier_for_restore",
                return_value=torch.nn.Identity(),
            ):
                finder = SimilarSamplesFinder(config, root, "last.pth", supplement)
            self.assertIsInstance(finder.dataloader.sampler, SequentialSampler)
            finder.features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
            finder.sup_features = torch.tensor([[0.0, 1.0]])
            result = finder.find_similar_samples(0.5)
            self.assertEqual([label for _, label in result], ["01", "01", "1"])
