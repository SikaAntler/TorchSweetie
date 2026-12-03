from torch import nn
from torchvision.models import VGG, vgg

from ...utils import MODELS
from .initialization import build_with_preset, load_initial_weights

SCOPE = "classification"

_pretrained_weights = {
    "vgg16": vgg.VGG16_Weights.DEFAULT,
    "vgg19": vgg.VGG19_Weights.DEFAULT,
}

_vgg_models = {
    "vgg16": vgg.vgg16,
    "vgg19": vgg.vgg19,
}


def _init_model(model_name: str, num_classes: int, dropout, weights: str | None = None) -> VGG:
    if weights == "torchvision":
        preset = _pretrained_weights[model_name]
        model = build_with_preset(_vgg_models[model_name], preset, init_weights=False)
    else:
        model = _vgg_models[model_name]()

    model.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 4096),
        nn.ReLU(True),
        nn.Dropout(dropout),
        nn.Linear(4096, 4096),
        nn.ReLU(True),
        nn.Dropout(dropout),
    )
    if num_classes != 0:
        model.classifier.append(nn.Linear(4096, num_classes))

    load_initial_weights(model, weights)

    return model


@MODELS.register(scope=SCOPE)
def vgg16(num_classes: int, dropout: float = 0.5, weights: str | None = None) -> VGG:
    return _init_model("vgg16", num_classes, dropout, weights)


@MODELS.register(scope=SCOPE)
def vgg19(num_classes: int, dropout: float = 0.5, weights: str | None = None) -> VGG:
    return _init_model("vgg19", num_classes, dropout, weights)
