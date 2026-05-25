import fire
import sys
import inspect
from .utils.type import type_check
from .dataset import DatasetManager
from .predict import PredictConfig, predict
from .train import TrainConfig, train_model
from typing import Any


class CLI:
    def __init__(self) -> None:
        pass

    def validate_args(self, cli_map: Any) -> None:
        argv = sys.argv[1:]
        if not argv:
            return
        command = argv[0]
        if command not in cli_map:
            return
        func = cli_map[command]
        sig = inspect.signature(func)
        valid_params = set(sig.parameters.keys())
        passed_flags = {
            arg.split("=")[0].lstrip("-")
            for arg in argv[1:]
            if arg.startswith("--")
        }

        unknown = passed_flags - valid_params

        if unknown:
            raise Exception(f"Unknown arguments for '{command}': \
{unknown}")

    @type_check
    def download(self, data_root: str = "data") -> None:
        path = DatasetManager.download(data_root=data_root)
        print(f"Dataset pret dans: {path}")

    def dimension(self, path: str = ""):
        from .dimensions import Dimensions
        Dimensions().view(path)

    def dimension_pyvista(self, path: str = ""):
        from .dimensions import Dimensions
        Dimensions().view_pyvista(path)

    def dimension_pred(
        self,
        image_path: str,
        pred_dir: str = "outputs/preds",
        label_dir: str = "",
    ):
        from .dimensions import Dimensions
        Dimensions().view_prediction_pyvista(image_path, pred_dir, label_dir)

    def train(
        self,
        data_root: str = "data",
        output_dir: str = "outputs",
        epochs: int = 10,
        batch_size: int = 1,
        learning_rate: float = 1e-4,
        num_workers: int = 2,
        val_count: int = 8,
        val_every: int = 1,
        seed: int = 42,
        resume_from: str = "",
        in_channels: int = 4,
        out_channels: int = 3,
    ) -> None:
        config = TrainConfig(
            data_root=data_root,
            output_dir=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            num_workers=num_workers,
            val_count=val_count,
            val_every=val_every,
            seed=seed,
            resume_from=resume_from,
            in_channels=in_channels,
            out_channels=out_channels,
        )
        best_path = train_model(config)
        print(f"Best model: {best_path}")

    def predict(
        self,
        checkpoint: str,
        input_path: str,
        output_dir: str = "outputs/preds",
        threshold: float = 0.5,
        roi_x: int = 96,
        roi_y: int = 96,
        roi_z: int = 96,
        sw_batch_size: int = 1,
        num_workers: int = 0,
    ) -> None:
        config = PredictConfig(
            checkpoint=checkpoint,
            input_path=input_path,
            output_dir=output_dir,
            threshold=threshold,
            roi_x=roi_x,
            roi_y=roi_y,
            roi_z=roi_z,
            sw_batch_size=sw_batch_size,
            num_workers=num_workers,
        )
        pred_dir = predict(config)
        print(f"Predictions writes in: {pred_dir}")


if __name__ == "__main__":
    try:
        cli = CLI()
        commands = {
            "download": cli.download,
            "dimension": cli.dimension,
            "dimension_pyvista": cli.dimension_pyvista,
            "dimension_pred": cli.dimension_pred,
            "train": cli.train,
            "predict": cli.predict,
        }

        cli.validate_args(commands)
        fire.Fire(commands)
    except Exception as e:
        print(f"\033[31mERROR\033[0m: {e}", file=sys.stderr)
