from collections.abc import Iterator, Sequence, Sized
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy import ndarray
from torch import FloatTensor
from torch.utils.data import Sampler

from ..utils import BATCH_SAMPLERS, SAMPLERS

SCOPE = "classification"


def divide_labels_into_classes(labels: Sequence[int], num_classes: int):
    label_array = np.asarray(labels)
    classes_labels = []
    for cls in range(num_classes):
        cls_labels = np.argwhere(label_array == cls)[:, 0]
        classes_labels.append(cls_labels)

    return classes_labels


class ReSamplerBase(Sampler[int]):
    def __init__(self, data_source: Sized) -> None:
        self.labels = np.asarray(data_source.labels, dtype=np.int64)
        self.generator: torch.Generator | None = None

    def _prob_to_weights(self, prob: ndarray):
        counts = np.bincount(self.labels)
        weights = prob[self.labels] / counts[self.labels]
        self.weights = FloatTensor(weights)

    def __len__(self) -> int:
        return len(self.labels)

    def __iter__(self) -> Iterator[int]:
        samplers = torch.multinomial(
            self.weights, len(self), replacement=True, generator=self.generator
        )
        yield from iter(samplers.tolist())


@SAMPLERS.register(scope=SCOPE)
@BATCH_SAMPLERS.register(scope=SCOPE)
class ClassBalancedSampler(ReSamplerBase):
    def __init__(self, data_source: Sized) -> None:
        super().__init__(data_source)

        prob = np.ones(len(np.bincount(self.labels)))

        self._prob_to_weights(prob)


@SAMPLERS.register(scope=SCOPE)
@BATCH_SAMPLERS.register(scope=SCOPE)
class SquareRootSampler(ReSamplerBase):
    def __init__(self, data_source: Sized, dist_file: Path | str) -> None:
        super().__init__(data_source)

        dist = pd.read_csv(dist_file, header=None, index_col=None)[1].to_numpy()

        dist_sqrt = np.sqrt(dist)
        prob = dist_sqrt / dist_sqrt.sum()

        self._prob_to_weights(prob)


@BATCH_SAMPLERS.register(scope=SCOPE)
class ClassBalancedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        data_source: Sized,
        num_classes: int,
        num_sample_classes: int,
        samples_per_class: int,
    ) -> None:
        self.num_labels = len(data_source)
        self.num_classes = num_classes
        self.num_sample_classes = num_sample_classes
        self.samples_per_class = samples_per_class
        self.batch_size = num_sample_classes * samples_per_class
        self.generator: torch.Generator | None = None
        self.labels = divide_labels_into_classes(data_source.labels, num_classes)
        self.present_classes = [cls for cls, indices in enumerate(self.labels) if len(indices)]
        if not 0 < num_sample_classes <= len(self.present_classes) or samples_per_class < 1:
            raise ValueError("Invalid number of classes or samples per class")

    def __len__(self):
        return self.num_labels // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(len(self)):
            yield self._sample_batch()

    def _sample_batch(self):
        sampled_classes = torch.randperm(len(self.present_classes), generator=self.generator)[
            : self.num_sample_classes
        ]
        sampled_indices = []
        for cls in sampled_classes:
            candidates = self.labels[self.present_classes[cls]]
            draws = torch.randint(
                len(candidates), (self.samples_per_class,), generator=self.generator
            )
            sampled_indices.extend(candidates[draws.tolist()])
        return sampled_indices
