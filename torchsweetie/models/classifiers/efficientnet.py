from torch import nn
from torchvision.models import EfficientNet, efficientnet

from ...utils import MODELS
from .initialization import build_with_preset, load_initial_weights

SCOPE = "classification"

_pretrained_weights = {
    "s": efficientnet.EfficientNet_V2_S_Weights.DEFAULT,
    "m": efficientnet.EfficientNet_V2_M_Weights.DEFAULT,
    "l": efficientnet.EfficientNet_V2_L_Weights.DEFAULT,
}

_efficientnet_models = {
    "s": efficientnet.efficientnet_v2_s,
    "m": efficientnet.efficientnet_v2_m,
    "l": efficientnet.efficientnet_v2_l,
}


def _init_model(
    model_name: str, num_classes: int, dropout: float, weights: str | None = None
) -> EfficientNet:
    if weights == "torchvision":
        preset = _pretrained_weights[model_name]
        model = build_with_preset(_efficientnet_models[model_name], preset)
    else:
        model = _efficientnet_models[model_name]()

    if num_classes == 0:
        model.classifier = nn.Sequential(nn.Dropout(dropout, True))
    else:
        model.classifier = nn.Sequential(nn.Dropout(dropout, True), nn.Linear(1280, num_classes))

    load_initial_weights(model, weights)

    return model


@MODELS.register(scope=SCOPE)
def efficientnet_v2_s(num_classes: int, weights: str | None = None) -> EfficientNet:
    return _init_model("s", num_classes, 0.2, weights)


@MODELS.register(scope=SCOPE)
def efficientnet_v2_m(num_classes: int, weights: str | None = None) -> EfficientNet:
    return _init_model("m", num_classes, 0.3, weights)


@MODELS.register(scope=SCOPE)
def efficientnet_v2_l(num_classes: int, weights: str | None = None) -> EfficientNet:
    return _init_model("l", num_classes, 0.4, weights)
