from omegaconf import DictConfig
from torch.utils.data import DataLoader

from ..utils import BATCH_SAMPLERS, SAMPLERS
from .cls_dataset import ClsDataset
from .dataloader import build_dataloader

SCOPE = "classification"


def create_cls_dataloader(cfg: DictConfig) -> DataLoader:
    dataset = ClsDataset(**cfg.dataset)
    sampler_cfg = cfg.get("sampler")
    batch_cfg = cfg.get("batch_sampler")
    if sampler_cfg and batch_cfg:
        raise ValueError("Specify either sampler or batch_sampler")

    if batch_cfg and batch_cfg.name in {"ClassBalancedSampler", "SquareRootSampler"}:
        sampler_cfg, batch_cfg = batch_cfg, None

    sampler = None
    batch_sampler = None
    if sampler_cfg:
        if "scope" not in sampler_cfg:
            sampler_cfg.scope = SCOPE
        sampler = SAMPLERS.create(sampler_cfg, data_source=dataset)
    if batch_cfg:
        if "scope" not in batch_cfg:
            batch_cfg.scope = SCOPE
        args = {"data_source": dataset} if batch_cfg.name == "ClassBalancedBatchSampler" else {}
        batch_sampler = BATCH_SAMPLERS.create(batch_cfg, **args)

    return build_dataloader(dataset, cfg, sampler, batch_sampler)
