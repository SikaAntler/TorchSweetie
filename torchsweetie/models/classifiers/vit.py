from collections import OrderedDict

from torch import nn
from torchvision.models import VisionTransformer, vision_transformer

from ...utils import MODELS
from .initialization import build_with_preset, load_initial_weights

SCOPE = "classification"

_pretrained_weights = {
    "vit_b_16": vision_transformer.ViT_B_16_Weights.DEFAULT,
    "vit_b_32": vision_transformer.ViT_B_32_Weights.DEFAULT,
    "vit_l_16": vision_transformer.ViT_L_16_Weights.DEFAULT,
    "vit_l_32": vision_transformer.ViT_L_32_Weights.DEFAULT,
    "vit_h_14": vision_transformer.ViT_H_14_Weights.DEFAULT,
}

_vit_models = {
    "vit_b_16": vision_transformer.vit_b_16,
    "vit_b_32": vision_transformer.vit_b_32,
    "vit_l_16": vision_transformer.vit_l_16,
    "vit_l_32": vision_transformer.vit_l_32,
    "vit_h_14": vision_transformer.vit_h_14,
}

_hidden_dims = {
    "vit_b_16": 768,
    "vit_b_32": 768,
    "vit_l_16": 1024,
    "vit_l_32": 1024,
    "vit_h_14": 1280,
}


def _init_model(model_name: str, num_classes: int, weights: str | None = None) -> VisionTransformer:
    if weights == "torchvision":
        preset = _pretrained_weights[model_name]
        model = build_with_preset(
            _vit_models[model_name], preset, image_size=preset.meta["min_size"][0]
        )
    else:
        model = _vit_models[model_name]()

    if num_classes == 0:
        model.heads = nn.Identity()
    else:
        heads_layers: OrderedDict[str, nn.Module] = OrderedDict()
        heads_layers["head"] = nn.Linear(_hidden_dims[model_name], num_classes)
        model.heads = nn.Sequential(heads_layers)

    load_initial_weights(model, weights)

    return model


@MODELS.register(scope=SCOPE)
def vit_b_16(num_classes: int, weights: str | None = None) -> VisionTransformer:
    return _init_model("vit_b_16", num_classes, weights)


@MODELS.register(scope=SCOPE)
def vit_b_32(num_classes: int, weights: str | None = None) -> VisionTransformer:
    return _init_model("vit_b_32", num_classes, weights)


@MODELS.register(scope=SCOPE)
def vit_l_16(num_classes: int, weights: str | None = None) -> VisionTransformer:
    return _init_model("vit_l_16", num_classes, weights)


@MODELS.register(scope=SCOPE)
def vit_l_32(num_classes: int, weights: str | None = None) -> VisionTransformer:
    return _init_model("vit_l_32", num_classes, weights)


@MODELS.register(scope=SCOPE)
def vit_h_14(num_classes: int, weights: str | None = None) -> VisionTransformer:
    return _init_model("vit_h_14", num_classes, weights)
