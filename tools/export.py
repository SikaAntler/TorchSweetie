from argparse import ArgumentParser
from pathlib import Path

from torchsweetie.engine import ClsExporter, DetExporter
from torchsweetie.utils import experiment_config


def main(cfg) -> None:
    exp_dir = Path(cfg.exp_dir)

    cfg_file = experiment_config(exp_dir, cfg.cfg_file)

    if cfg.best:
        weights = "best-*[0-9].pth"
    elif cfg.last:
        weights = "last-*[0-9].pth"
    else:
        weights = f"epoch-{cfg.epoch}.pth"
    weights = list(exp_dir.glob(weights))
    assert len(weights) == 1
    weights = weights[0].name

    input_size = tuple(cfg.input_size)

    match cfg.task:
        case "classification":
            exporter = ClsExporter(cfg_file, exp_dir, weights)
            exporter.export_onnx(
                cfg.input_size,
                requires_softmax=cfg.softmax,
                device=cfg.device if cfg.device == "cpu" else int(cfg.device),
                simplify=cfg.simplify,
                half=cfg.half,
                calibration_batches=cfg.calibration_batches,
            )
        case "detection":
            exporter = DetExporter(cfg_file, exp_dir, weights)
            exporter.export_onnx(
                input_size,
                resize=cfg.resize,
                sliding=cfg.sliding,
                simplify=cfg.simplify,
                half=cfg.half,
                calibration_batches=cfg.calibration_batches,
            )


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument(
        "--task",
        choices=["classification", "detection"],
        default="classification",
        help="type of the training task",
    )

    parser.add_argument(
        "--exp-dir",
        "--exp",
        type=str,
        required=True,
        help="path of the experimental directory (relative e.g. YYYYmmdd-HHMMSS)",
    )

    # optional
    parser.add_argument(
        "--cfg-file",
        "--cfg",
        type=str,
        help="local copy of the experiment configuration with paths for this machine",
    )

    group_weights = parser.add_mutually_exclusive_group(required=True)
    group_weights.add_argument(
        "--best", action="store_true", help="whether to load the best weights"
    )
    group_weights.add_argument(
        "--last", action="store_true", help="whether to load the last weights"
    )
    group_weights.add_argument("--epoch", type=int, help="which epoch of weights want to load")

    parser.add_argument(
        "--input-size",
        "--size",
        nargs="+",
        type=int,
        required=True,
        help="the input size for dummy input (B, C, H, W)",
    )

    parser.add_argument(
        "--resize",
        type=int,
        nargs=2,
        metavar=("W", "H"),
        default=(0, 0),
        help="full-image size in detection metadata (default: 0 0 keeps the original size)",
    )

    parser.add_argument(
        "--sliding",
        type=int,
        nargs=2,
        metavar=("DX", "DY"),
        default=(0, 0),
        help="window strides in pixels in detection metadata (0 disables that axis, default: 0 0)",
    )

    parser.add_argument(
        "--softmax",
        action="store_true",
        help="add softmax after the output of classification model",
    )

    parser.add_argument(
        "--simplify",
        action="store_true",
        help="whether to simplify the onnx model",
    )

    parser.add_argument(
        "--half",
        action="store_true",
        help=(
            "detection: FP16/FP32 mixed precision with FP32 input/output; "
            "classification: FP16 input and model"
        ),
    )

    parser.add_argument(
        "--calibration-batches",
        type=int,
        default=8,
        help="maximum training-image batches for detection --half (default: 8)",
    )

    parser.add_argument(
        "--device",
        type=str,
        required=True,
        help="running device, e.g. cpu or integer for cuda",
    )

    main(parser.parse_args())
