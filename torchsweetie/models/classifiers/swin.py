from torch import nn
from torchvision.models import SwinTransformer, swin_transformer

from ...utils import MODELS
from .initialization import build_with_preset, load_initial_weights

SCOPE = "classification"

_pretrained_weights = {
    "swin_v2_t": swin_transformer.Swin_V2_T_Weights.DEFAULT,
    "swin_v2_s": swin_transformer.Swin_V2_S_Weights.DEFAULT,
    "swin_v2_b": swin_transformer.Swin_V2_B_Weights.DEFAULT,
}

_swin_models = {
    "swin_v2_t": swin_transformer.swin_v2_t,
    "swin_v2_s": swin_transformer.swin_v2_s,
    "swin_v2_b": swin_transformer.swin_v2_b,
}

_num_features = {  # embed_dim * 2 ** (len(depths) - 1)
    "swin_v2_t": 768,  # 96 * 2^3
    "swin_v2_s": 768,  # 96 * 2^3
    "swin_v2_b": 1024,  # 128 * 2^3
}


def _init_model(model_name: str, num_classes: int, weights: str | None = None) -> SwinTransformer:
    if weights == "torchvision":
        model = build_with_preset(_swin_models[model_name], _pretrained_weights[model_name])
        if num_classes not in [0, 1000]:
            model.head = nn.Linear(_num_features[model_name], num_classes)
    else:
        model = _swin_models[model_name](num_classes=num_classes)
        load_initial_weights(model, weights)

    return model


@MODELS.register(scope=SCOPE)
def swin_v2_t(num_classes: int, weights: str | None = None) -> SwinTransformer:
    return _init_model("swin_v2_t", num_classes, weights)


@MODELS.register(scope=SCOPE)
def swin_v2_s(num_classes: int, weights: str | None = None) -> SwinTransformer:
    return _init_model("swin_v2_s", num_classes, weights)


@MODELS.register(scope=SCOPE)
def swin_v2_b(num_classes: int, weights: str | None = None) -> SwinTransformer:
    return _init_model("swin_v2_b", num_classes, weights)
