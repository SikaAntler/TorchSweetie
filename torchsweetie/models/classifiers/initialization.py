from collections.abc import Callable
from contextvars import ContextVar

from omegaconf import DictConfig
from torch import nn
from torchvision.models import WeightsEnum

from ...utils import KEY_B, KEY_E, MODELS, URL_B, URL_E, load_weights, print_main

restoring_classifier = ContextVar("restoring_classifier", default=False)


def build_classifier_for_restore(cfg: DictConfig) -> nn.Module:
    """Keep the configured architecture while constructing it for a saved state dict."""
    with restoring_classifier.set(True):
        return MODELS.create(cfg)


def build_with_preset[M: nn.Module](
    factory: Callable[..., M], preset: WeightsEnum, **settings
) -> M:
    if restoring_classifier.get():
        return factory(weights=None, num_classes=len(preset.meta["categories"]), **settings)
    print_main(
        f"Using {KEY_B}pretrained{KEY_E} weights",
        f"from {KEY_B}torchvision{KEY_E}({URL_B}{preset.url}{URL_E})",
    )
    return factory(weights=preset)


def load_initial_weights(model: nn.Module, weights: str | None) -> None:
    if weights is not None and weights != "torchvision" and not restoring_classifier.get():
        load_weights(model, weights)
