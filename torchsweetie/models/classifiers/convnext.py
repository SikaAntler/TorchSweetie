from torch import nn
from torchvision.models import ConvNeXt, convnext

from ...utils import MODELS
from .initialization import build_with_preset, load_initial_weights

SCOPE = "classification"

_pretrained_weights = {
    "tiny": convnext.ConvNeXt_Tiny_Weights.DEFAULT,
    "small": convnext.ConvNeXt_Small_Weights.DEFAULT,
    "base": convnext.ConvNeXt_Base_Weights.DEFAULT,
    "large": convnext.ConvNeXt_Large_Weights.DEFAULT,
}

_convnext_model = {
    "tiny": convnext.convnext_tiny,
    "small": convnext.convnext_small,
    "base": convnext.convnext_base,
    "large": convnext.convnext_large,
}

_num_features = {
    "tiny": 768,
    "small": 768,
    "base": 1024,
    "large": 1536,
}


def _init_model(model_name: str, num_classes: int, weights: str | None = None) -> ConvNeXt:
    if weights == "torchvision":
        preset = _pretrained_weights[model_name]
        model = build_with_preset(_convnext_model[model_name], preset)
    else:
        model = _convnext_model[model_name]()

    if num_classes == 0:
        model.classifier = nn.Sequential(model.classifier[0], model.classifier[1])
    else:
        model.classifier[2] = nn.Linear(_num_features[model_name], num_classes)

    load_initial_weights(model, weights)

    return model


@MODELS.register(scope=SCOPE)
def convnext_tiny(num_classes: int, weights: str | None = None) -> ConvNeXt:
    return _init_model("tiny", num_classes, weights)


@MODELS.register(scope=SCOPE)
def convnext_small(num_classes: int, weights: str | None = None) -> ConvNeXt:
    return _init_model("small", num_classes, weights)


@MODELS.register(scope=SCOPE)
def convnext_base(num_classes: int, weights: str | None = None) -> ConvNeXt:
    return _init_model("base", num_classes, weights)


@MODELS.register(scope=SCOPE)
def convnext_large(num_classes: int, weights: str | None = None) -> ConvNeXt:
    return _init_model("large", num_classes, weights)
