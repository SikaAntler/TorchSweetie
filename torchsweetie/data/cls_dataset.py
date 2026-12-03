from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy import ndarray
from omegaconf import DictConfig
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset
from tqdm import tqdm

from ..utils import TRANSFORMS, resolve_dataset_path
from .cls_datastructs import ClsDataImage, ClsDataPack, ClsDataTensor


def read_class_names(classes_file: str | Path) -> tuple[str, ...]:
    classes = pd.read_csv(classes_file, header=None, dtype={0: str}, keep_default_na=False)
    return tuple(classes[0])


class ClsTransform(nn.Module, ABC):
    dataset: list[tuple[Path, str]]

    @abstractmethod
    def __call__(self, data: ClsDataImage) -> ClsDataImage: ...


class ClsDataset(Dataset):
    SCOPE = "classification"

    def __init__(self, dataset_file: str, classes_file: str, transforms: list[DictConfig]) -> None:
        super().__init__()

        self.classes = read_class_names(classes_file)
        self._class_indices: dict[str, int] = {}
        for cls_idx, label in enumerate(self.classes):
            self._class_indices.setdefault(label, cls_idx)

        self.dataset: list[tuple[Path, str]] = []
        dataset = pd.read_csv(dataset_file, header=None, dtype=str, keep_default_na=False)
        for img_file, label in dataset.itertuples(False, None):
            if label in self._class_indices:
                self.dataset.append((resolve_dataset_path(img_file, dataset_file), label))
            else:
                tqdm.write(f"HINT: {img_file} of {label} is ignored")

        self.transforms: list[ClsTransform] = []
        for cfg in transforms:
            if "scope" not in cfg:
                cfg.scope = self.SCOPE
            transform = TRANSFORMS.create(cfg)
            assert isinstance(transform, ClsTransform)
            transform.dataset = self.dataset
            self.transforms.append(transform)

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(self._class_indices[label] for _, label in self.dataset)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> ClsDataTensor:  # ty: ignore
        img_file, label = self.dataset[idx]

        image = np.array(Image.open(img_file))
        H, W = image.shape[:2]
        if len(image.shape) == 2:
            image = image.reshape(H, W, 1).repeat(2)

        data = ClsDataImage(image, self._class_indices[label], (W, H))

        for t in self.transforms:
            data = t(data)

        return ClsDataTensor(self.to_tensor(data.image), data.label, data.ori_size)

    @staticmethod
    def collate_fn(batch_list: list[ClsDataTensor]) -> ClsDataPack:
        images = torch.stack([b.image for b in batch_list])
        labels = torch.tensor([b.label for b in batch_list], dtype=torch.long)
        ori_shapes = torch.tensor([b.ori_size for b in batch_list], dtype=torch.float)

        return ClsDataPack(images, labels, ori_shapes)

    @staticmethod
    def to_tensor(image: ndarray) -> Tensor:
        tensor = torch.from_numpy(image).type(torch.float32)
        tensor /= 255

        # (H, W, 3) -> (3, H, W)
        tensor = tensor.permute(2, 0, 1)
        tensor = tensor.contiguous()

        return tensor
