from argparse import ArgumentParser
from pathlib import Path

from torchsweetie.engine import ClsTester, DetTester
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

    match cfg.task:
        case "classification":
            tester = ClsTester(cfg_file, exp_dir, weights)
        case "detection":
            tester = DetTester(
                cfg_file, exp_dir, weights, cfg.conf_threshold, cfg.iou_threshold, cfg.max_detection
            )

    tester.run()
    tester.report(cfg.digits)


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
        "--conf-threshold",
        "--conf",
        default=0.25,
        type=float,
        help="conf threshold for post processing (detection only)",
    )

    parser.add_argument(
        "--iou-threshold",
        "--iou",
        default=0.45,
        type=float,
        help="iou threshold for post processing (detection only)",
    )

    parser.add_argument(
        "--max-detection",
        "--max-det",
        default=300,
        type=int,
        help="max detection for post processing (detection only)",
    )

    parser.add_argument("--digits", default=3, type=int, help="digits remain for accuracy")

    main(parser.parse_args())
