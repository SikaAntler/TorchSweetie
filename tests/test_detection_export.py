import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from torchsweetie.data import DetResult
from torchsweetie.engine.det_exporter import (
    DetExporter,
    ONNXExportWrapper,
    _validate_resize_and_sliding,
)


class DetectionPreprocessTest(unittest.TestCase):
    def test_resize_and_sliding_are_independent_and_use_width_height_order(self):
        for resize, sliding in (
            ((0, 0), (0, 0)),
            ([1280, 640], (0, 0)),
            ((0, 0), [1280, 0]),
            ([2560, 640], [1280, 0]),
            ([1280, 1280], [0, 320]),
            ([2560, 1280], [640, 320]),
        ):
            with self.subTest(resize=resize, sliding=sliding):
                _validate_resize_and_sliding((1, 3, 640, 1280), resize, sliding)

    def test_invalid_geometry_and_malformed_pairs_fail_before_export(self):
        exporter = DetExporter.__new__(DetExporter)
        for resize, sliding, error in (
            ([3000, 640], [1280, 0], "width 3000.*window 1280.*stride 1280"),
            ([3840, 640], [2560, 0], "width"),
            ([2560, 640], [0, 0], "width"),
            ([1280, 320], [0, 320], "height"),
            ([1280, 1280], [0, 0], "height"),
            ([1280, 0], [0, 0], "resize"),
            ([0, 640], [0, 0], "resize"),
            ([-1, 640], [0, 0], "resize"),
            ([0, 0], [-1, 0], "sliding"),
            ([1280], [0, 0], "resize"),
            ([0, 0], [1, 2, 3], "sliding"),
            ([0, 0], [1.5, 0], "sliding"),
            ([False, False], [0, 0], "resize"),
        ):
            with (
                self.subTest(resize=resize, sliding=sliding),
                self.assertRaisesRegex(ValueError, error),
            ):
                exporter.export_onnx((1, 3, 640, 1280), resize=resize, sliding=sliding)

    @unittest.skipUnless(find_spec("onnx") and find_spec("onnxscript"), "requires ONNX export")
    def test_exported_files_store_resize_and_sliding_alongside_class_metadata(self):
        import onnx

        class Detector(nn.Module):
            def forward(self, data):
                boxes = data.images.mean(dim=2)[:, :, :4]
                scores, classes = boxes.max(dim=-1)
                return DetResult(boxes, scores, classes)

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        exporter = DetExporter.__new__(DetExporter)
        exporter.model = Detector()
        exporter.weights = root / "model.pth"
        exporter.metadata = {"task": "detection", "names": '["甲"]', "date": "2026-01-01"}
        if not torch.cuda.is_available():
            self.enterContext(patch.object(ONNXExportWrapper, "cuda", nn.Module.cpu))
            self.enterContext(patch.object(torch.Tensor, "cuda", torch.Tensor.cpu))

        for simplify, half in ((False, False), (True, False), (True, True)):
            with self.subTest(simplify=simplify, half=half):
                if simplify and find_spec("onnxslim") is None:
                    self.skipTest("requires onnxslim")
                if half and find_spec("modelopt") is None:
                    self.skipTest("requires ModelOpt")
                options = {"resize": [32, 8], "sliding": [8, 0]} if simplify else {}
                exporter.export_onnx(
                    (1, 3, 8, 16), simplify=simplify, half=half, calibration_batches=0, **options
                )
                outputs = ("model.onnx", "model-fp16.onnx") if half else ("model.onnx",)
                for name in outputs:
                    model = onnx.load(root / name)
                    metadata = {p.key: p.value for p in model.metadata_props}
                    self.assertNotIn("preprocess", metadata)
                    for key in ("resize", "sliding"):
                        self.assertEqual(json.loads(metadata[key]), options.get(key, [0, 0]))
                    for key, value in exporter.metadata.items():
                        self.assertEqual(metadata[key], value)
