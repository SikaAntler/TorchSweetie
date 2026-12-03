import json
from datetime import datetime
from pathlib import Path
from typing import override
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from rich import print
from torch import Tensor, nn

from ..data import DetDataPack, DetResult
from ..data.cls_dataset import read_class_names
from ..utils import KEY_B, KEY_E, MODELS, URL_B, URL_E, load_weights_for_model, resolve_dataset_path
from .runner import RunnerBase


def _validate_resize_and_sliding(
    input_size: tuple[int, int, int, int],
    resize: list[int] | tuple[int, int],
    sliding: list[int] | tuple[int, int],
) -> None:
    for name, pair in (("resize", resize), ("sliding", sliding)):
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(value) is not int or value < 0 for value in pair)
        ):
            raise ValueError(f"{name} must contain two non-negative integers, got {pair!r}")

    _, _, height, width = input_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Model input width and height must be positive, got {(width, height)}")

    if any(resize):
        if 0 in resize:
            raise ValueError(f"resize must be [0, 0] or two positive dimensions, got {resize!r}")
        for axis, length, window, stride in (
            ("width", resize[0], width, sliding[0]),
            ("height", resize[1], height, sliding[1]),
        ):
            if length == window:
                continue
            if length < window or not 0 < stride <= window or (length - window) % stride != 0:
                raise ValueError(
                    f"Cannot fully cover resized {axis} {length} with window {window} "
                    f"and sliding stride {stride}"
                )


class ONNXExportWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()

        self.model = model

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        data = DetDataPack(torch.tensor([]), x, [], torch.tensor([]), torch.tensor([]))
        output: DetResult = self.model(data)

        return output.boxes, output.scores, output.cls_idxs


class DetExporter(RunnerBase):
    SCOPE = "detection"

    def __init__(self, cfg_file: Path, exp_dir: Path, weights: str) -> None:
        super().__init__(cfg_file, exp_dir, weights)

        classes_file = self.cfg.train_dataloader.dataset.classes_file
        classes = read_class_names(classes_file)
        names = json.dumps(classes, ensure_ascii=False, indent=2)
        self.metadata = {
            "date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "names": names,
            "task": "detection",
        }

    @override
    def build_model(self) -> nn.Module:
        if "scope" not in self.cfg.model:
            self.cfg.model.scope = self.SCOPE
            self.cfg.loss.scope = self.SCOPE

        self.cfg.model.pop("_weights_", None)
        model = MODELS.create(self.cfg.model)
        load_weights_for_model(model, str(self.weights), True)

        model.export = True

        return model

    @override
    def build_dataloader(self) -> None:
        return

    @override
    @torch.inference_mode()
    def run(self) -> None:
        pass

    @torch.no_grad()
    def export_onnx(
        self,
        input_size: tuple[int, int, int, int],
        *,
        resize: list[int] | tuple[int, int] = (0, 0),
        sliding: list[int] | tuple[int, int] = (0, 0),
        simplify: bool = False,
        half: bool = False,
        calibration_batches: int = 64,
    ) -> None:
        _validate_resize_and_sliding(input_size, resize, sliding)
        export_metadata = self.metadata | {
            "resize": json.dumps(resize, separators=(",", ":")),
            "sliding": json.dumps(sliding, separators=(",", ":")),
        }

        import onnx
        import onnxscript  # noqa: F401

        if simplify:
            import onnxslim

        if half:
            import modelopt
            from modelopt.onnx.autocast import convert_to_mixed_precision

        model = ONNXExportWrapper(self.model).eval().cuda()

        x = torch.randn(input_size, dtype=torch.float32).cuda()

        f = self.weights.with_suffix(".onnx")

        torch.onnx.export(
            model,
            x,  # ty: ignore
            f,
            input_names=["input"],
            output_names=["boxes", "scores", "cls_idxs"],
            dynamo=True,
            external_data=False,
        )
        onnx_model = onnx.load(f)
        metadata = {p.key: p.value for p in onnx_model.metadata_props}

        if simplify:
            print(f"Simplifying the ONNX model with onnxslim {onnxslim.__version__}...")
            onnx_model = onnxslim.slim(onnx_model)
            metadata.update((p.key, p.value) for p in onnx_model.metadata_props)

        metadata.update(export_metadata)
        onnx.helper.set_model_props(onnx_model, metadata)
        onnx.save(onnx_model, f)
        print(f"Exported the {KEY_B}ONNX{KEY_E} model: {URL_B}{f}{URL_E}")

        if half:
            print(
                f"Converting ONNX to FP16 mixed precision with modelopt {modelopt.__version__}..."
            )

            if calibration_batches != 0:
                calibration_data = self._create_calibration_data(
                    input_size, calibration_batches, self.exp_dir / "calibration.npz"
                )
            else:
                calibration_data = None

            onnx_model = convert_to_mixed_precision(
                str(f),
                keep_io_types=True,
                calibration_data=calibration_data,
                providers=["cpu"],
            )

            f = f.with_stem(f"{f.stem}-fp16")
            fp16_metadata = {p.key: p.value for p in onnx_model.metadata_props}
            onnx.helper.set_model_props(onnx_model, fp16_metadata | metadata)
            onnx.save(onnx_model, f)
            print(f"Saved the {KEY_B}FP16{KEY_E} mixed precision model: {URL_B}{f}{URL_E}")

    def _create_calibration_data(
        self, input_size: tuple[int, int, int, int], calibration_batches: int, output_file: Path
    ) -> str:
        batch_size, channels, height, width = input_size
        assert channels == 3, "Training-image calibration requires RGB input (C=3)"

        dataset_file = self.cfg.train_dataloader.dataset.dataset_file
        image_paths = pd.read_csv(dataset_file, header=None)[0].to_list()
        assert len(image_paths) // batch_size >= calibration_batches

        num_images = calibration_batches * batch_size
        indices = np.random.default_rng(0).choice(len(image_paths), num_images, replace=False)
        images = np.empty((num_images, channels, height, width), dtype=np.float32)

        for i, idx in enumerate(indices):
            image = np.array(Image.open(resolve_dataset_path(image_paths[idx], dataset_file)))
            assert image is not None
            image = cv2.resize(image, (width, height))
            images[i] = image.transpose(2, 0, 1)  # (H, W, 3) -> (3, H, W)

        images /= 255.0

        np.savez(output_file, input=images)

        return str(output_file)
