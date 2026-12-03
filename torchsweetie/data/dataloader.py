from collections.abc import Iterator

import torch
from accelerate import skip_first_batches
from accelerate.data_loader import BatchSamplerShard
from omegaconf import DictConfig
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    Dataset,
    DistributedSampler,
    RandomSampler,
    SequentialSampler,
    SubsetRandomSampler,
    WeightedRandomSampler,
)

from .cls_samplers import (
    ClassBalancedBatchSampler,
    ClassBalancedSampler,
    ReSamplerBase,
    SquareRootSampler,
)

_EPOCH_SEEDED_SAMPLERS = (
    RandomSampler,
    SubsetRandomSampler,
    WeightedRandomSampler,
    ClassBalancedSampler,
    SquareRootSampler,
    ClassBalancedBatchSampler,
)


def build_dataloader(
    dataset: Dataset, cfg: DictConfig, sampler=None, batch_sampler=None
) -> DataLoader:
    collate_fn = getattr(dataset, "collate_fn", None)
    kwargs = {
        "num_workers": cfg.get("num_workers", 0),
        "pin_memory": cfg.get("pin_memory", False),
        "persistent_workers": cfg.get("persistent_workers", False),
    }
    if batch_sampler is not None:
        if sampler is not None or cfg.get("shuffle", False):
            raise ValueError("A batch sampler controls sampling and shuffle")
        return DataLoader(dataset, batch_sampler=batch_sampler, collate_fn=collate_fn, **kwargs)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=cfg.get("shuffle", False),
        sampler=sampler,
        collate_fn=collate_fn,
        drop_last=cfg.get("drop_last", False),
        **kwargs,
    )


def check_global_sampler(loader: DataLoader) -> None:
    """Accelerate partitions one global sequence across ranks."""
    pending = [loader.sampler, loader.batch_sampler]
    seen = set()
    while pending:
        sampler = pending.pop()
        if sampler is None or id(sampler) in seen:
            continue
        seen.add(id(sampler))
        if isinstance(sampler, DistributedSampler) and sampler.num_replicas > 1:
            raise ValueError(
                "DistributedSampler already partitions the dataset across ranks. "
                "Provide a global sampler for Accelerate to shard."
            )
        pending.extend((getattr(sampler, "sampler", None), getattr(sampler, "batch_sampler", None)))


def _sampling_source(loader: DataLoader):
    batches = loader.batch_sampler
    if isinstance(batches, BatchSamplerShard):
        batches = batches.batch_sampler
    return batches.sampler if type(batches) is BatchSampler else batches


def check_replayable_sampler(loader: DataLoader) -> None:
    """Check that an engineering detection run can reconstruct any pass from its start."""
    source = _sampling_source(loader)
    if type(source) in (SequentialSampler, range, list, tuple, *_EPOCH_SEEDED_SAMPLERS):
        return
    if callable(getattr(source, "set_epoch", None)):
        return
    raise ValueError(
        f"Detection checkpoints require {type(source).__name__} to implement set_epoch(epoch) "
        "and reproduce the same index order for that epoch. A fixed-order sampler can implement "
        "set_epoch as a no-op."
    )


def iter_dataloader(
    loader: DataLoader, epoch: int, start_batch: int = 0, *, seed: int | None = None
) -> Iterator:
    """Start a loader pass, optionally skipping rank-local batches before image decoding."""
    source = _sampling_source(loader)
    if seed is not None and isinstance(source, (*_EPOCH_SEEDED_SAMPLERS, ReSamplerBase)):
        # The ranks must draw the same global order before Accelerate partitions it.
        # The model and each loader worker keep their own random streams.
        if source.generator is None:
            source.generator = torch.Generator()
        if isinstance(source.generator, torch.Generator):
            source.generator.manual_seed(seed + epoch)

    set_sampler_epoch = getattr(source, "set_epoch", None)
    if callable(set_sampler_epoch):
        set_sampler_epoch(epoch)
    if start_batch:
        loader = skip_first_batches(loader, start_batch)
    set_loader_epoch = getattr(loader, "set_epoch", None)
    if callable(set_loader_epoch):
        set_loader_epoch(epoch)
    return iter(loader)
