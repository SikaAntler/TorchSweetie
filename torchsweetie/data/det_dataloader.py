from omegaconf import DictConfig
from torch.utils.data import DataLoader

from ..utils import BATCH_SAMPLERS, SAMPLERS
from .dataloader import build_dataloader
from .det_dataset import DetDataset


def create_det_dataloader(cfg: DictConfig) -> DataLoader:
    dataset = DetDataset(**cfg.dataset)
    sampler_cfg = cfg.get("sampler")
    batch_cfg = cfg.get("batch_sampler")
    if sampler_cfg and batch_cfg:
        raise ValueError("Specify either sampler or batch_sampler")

    sampler = None
    batch_sampler = None
    if sampler_cfg:
        if "scope" not in sampler_cfg:
            sampler_cfg.scope = "detection"
        sampler = SAMPLERS.create(sampler_cfg)
    if batch_cfg:
        if "scope" not in batch_cfg:
            batch_cfg.scope = "detection"
        batch_sampler = BATCH_SAMPLERS.create(batch_cfg)

    return build_dataloader(dataset, cfg, sampler, batch_sampler)
