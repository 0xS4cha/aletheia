from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from .config import default_config_path, load_config, with_overrides
from .log import setup_logging

logger = logging.getLogger("aletheia")


def positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {raw!r}")
    return value


def non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {raw!r}")
    return value


def positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {raw!r}") from None
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {raw!r}")
    return value


def probability(raw: str) -> float:
    value = positive_float(raw)
    if value >= 1:
        raise argparse.ArgumentTypeError(f"must be in ]0, 1[, got {raw!r}")
    return value


def _config(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    if getattr(args, "device", None):
        config["device"] = args.device
    return config


def run_download(args: argparse.Namespace) -> None:
    from .io.dataset import download

    config = with_overrides(_config(args), "dataset", root=args.data_root)
    logger.info("dataset ready in %s", download(config))


def run_train(args: argparse.Namespace) -> None:
    from .training.trainer import train_model

    config = with_overrides(_config(args), "dataset", root=args.data_root)
    config = with_overrides(
        config,
        "train",
        output_dir=args.output_dir,
        resume=args.resume,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        val_count=args.val_count,
        val_every=args.val_every,
        seed=args.seed,
    )
    logger.info("best model: %s", train_model(config))


def run_predict(args: argparse.Namespace) -> None:
    from .inference.predict import predict

    config = with_overrides(
        _config(args),
        "predict",
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        threshold=args.threshold,
        roi_size=args.roi_size,
        sw_batch_size=args.sw_batch_size,
        num_workers=args.num_workers,
    )
    logger.info("predictions written in %s", predict(config, args.input))


def run_view(args: argparse.Namespace) -> None:
    from .visualization.slices import view_slices

    view_slices(args.path)


def run_view_3d(args: argparse.Namespace) -> None:
    from .visualization.volume import view_volume

    view_volume(args.path, _config(args))


def run_view_pred(args: argparse.Namespace) -> None:
    from .visualization.prediction import view_prediction

    config = _config(args)
    pred_dir = args.pred_dir or Path(config["predict"]["output_dir"])
    view_prediction(args.image, pred_dir, args.label_dir, config)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=None, help=f"YAML config (default: {default_config_path()})")
    verbosity = common.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="only show warnings and errors")

    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"))

    parser = argparse.ArgumentParser(
        prog="aletheia", description="Aletheia: brain tumour MRI segmentation and 3D visualization"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download", parents=[common], help="download the MSD Task01 Brain Tumour dataset")
    download.add_argument("--data-root", help="dataset root directory")
    download.set_defaults(func=run_download)

    train = sub.add_parser("train", parents=[common, device], help="train the 3D UNet")
    train.add_argument("--data-root", help="dataset root directory")
    train.add_argument("--output-dir", help="checkpoint directory")
    train.add_argument("--resume", help="checkpoint to resume from")
    train.add_argument("--epochs", type=positive_int)
    train.add_argument("--batch-size", type=positive_int)
    train.add_argument("--learning-rate", type=positive_float)
    train.add_argument("--num-workers", type=non_negative_int)
    train.add_argument("--val-count", type=positive_int, help="number of validation cases")
    train.add_argument("--val-every", type=positive_int, help="validate every N epochs")
    train.add_argument("--seed", type=non_negative_int)
    train.set_defaults(func=run_train)

    predict = sub.add_parser("predict", parents=[common, device], help="segment a case or a folder of cases")
    predict.add_argument("input", type=Path, help="NIfTI file or folder")
    predict.add_argument("--checkpoint", help="trained model")
    predict.add_argument("--output-dir", help="where to write the masks")
    predict.add_argument("--threshold", type=probability)
    predict.add_argument("--roi-size", type=positive_int, nargs=3, metavar=("X", "Y", "Z"))
    predict.add_argument("--sw-batch-size", type=positive_int)
    predict.add_argument("--num-workers", type=non_negative_int)
    predict.set_defaults(func=run_predict)

    view = sub.add_parser("view", parents=[common], help="browse axial slices of NIfTI volumes")
    view.add_argument("path", type=Path, help="NIfTI file or folder")
    view.set_defaults(func=run_view)

    view_3d = sub.add_parser("view-3d", parents=[common], help="3D volume rendering of NIfTI volumes")
    view_3d.add_argument("path", type=Path, help="NIfTI file or folder")
    view_3d.set_defaults(func=run_view_3d)

    view_pred = sub.add_parser("view-pred", parents=[common], help="3D overlay of a prediction on its image")
    view_pred.add_argument("image", type=Path, help="source NIfTI image")
    view_pred.add_argument("--pred-dir", type=Path, help="prediction directory")
    view_pred.add_argument("--label-dir", type=Path, help="ground truth directory")
    view_pred.set_defaults(func=run_view_pred)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    setup_logging(level)
    try:
        args.func(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        logger.error("%s", error)
        logger.debug("traceback:", exc_info=True)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
