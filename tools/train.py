from argparse import ArgumentParser
from pathlib import Path

from torchsweetie.engine import ClsTester, ClsTrainer, DetTester, DetTrainer
from torchsweetie.exporter import RetrievalExporter
from torchsweetie.tester import RetrievalTester
from torchsweetie.utils import experiment_config


def main(cfg) -> None:
    cfg_file = Path(cfg.cfg_file)
    run_dir = Path(cfg.run_dir)

    match cfg.task:
        case "classification":
            trainer = ClsTrainer(cfg_file, run_dir, resume=cfg.resume)
        case "detection":
            trainer = DetTrainer(cfg_file, run_dir, resume=cfg.resume)

    trainer.train()

    if not trainer.accelerator.is_main_process:
        return

    print("\n==================Train Finished==================\n")

    if (not cfg.test) and (not cfg.retrieval):
        return

    cfg_file = experiment_config(trainer.exp_dir, cfg_file if cfg.resume is not None else None)

    if cfg.best:
        weights = "best-*[0-9].pth"
    elif cfg.last:
        weights = "last-*[0-9].pth"
    else:
        weights = f"epoch-{cfg.epoch}.pth"

    weights = list(trainer.exp_dir.glob(weights))
    assert len(weights) == 1
    weights = weights[0].name

    if cfg.test:
        print("\n==================Starting Test==================\n")

        match cfg.task:
            case "classification":
                tester = ClsTester(cfg_file, trainer.exp_dir, weights)
            case "detection":
                tester = DetTester(cfg_file, trainer.exp_dir, weights, 0.25, 0.45, 300)
        tester.run()
        tester.report(cfg.digits)

    elif cfg.retrieval:
        print("\n==================Starting Retrieval==================\n")

        exporter = RetrievalExporter(cfg_file, trainer.exp_dir, weights)
        exporter.export()
        tester = RetrievalTester(cfg_file, trainer.exp_dir, weights)
        tester.test()
        tester.report(exporter.embeddings, exporter.labels, cfg.topk_list, cfg.digits)


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument(
        "--task",
        choices=["classification", "detection"],
        default="classification",
        help="type of the training task",
    )

    parser.add_argument(
        "--cfg-file",
        "--cfg",
        type=str,
        required=True,
        help="path of the config file (relative)",
    )

    parser.add_argument(
        "--resume",
        type=Path,
        metavar="EXP_DIR",
        help="continue from EXP_DIR/resume.pt using a positive train.checkpoint_interval",
    )

    parser.add_argument(
        "--run-dir",
        "--run",
        default="runs",
        type=str,
        help="path of the running directory (relative)",
    )

    group_test_type = parser.add_mutually_exclusive_group()
    group_test_type.add_argument("--test", action="store_true", help="whether to test")
    group_test_type.add_argument("--retrieval", action="store_true", help="whether to retrieval")

    group_test_weights = parser.add_mutually_exclusive_group()
    group_test_weights.add_argument(
        "--best",
        action="store_true",
        help="whether to load the best weights when test or retrieval",
    )
    group_test_weights.add_argument(
        "--last",
        action="store_true",
        help="whether to load the last weights when test or retrieval",
    )
    group_test_weights.add_argument(
        "--epoch", type=int, help="which epoch of weights want to load when test or retrieval"
    )

    parser.add_argument(
        "--digits",
        default=3,
        type=int,
        help="digits remain for accuracy when print report after test or retrieval",
    )

    parser.add_argument(
        "--topk-list", "--topk", nargs="+", type=int, help="the list of k in topk when retrieval"
    )

    main(parser.parse_args())
