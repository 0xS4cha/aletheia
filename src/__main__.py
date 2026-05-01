import fire
import sys
import inspect
from .utils.type import type_check
from .dataset import dataset
from .dimensions import Dimensions
from .train import train_model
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
    def download(self) -> None:
        dataset().download()
    
    def dimension(self, path: str = ""):
        Dimensions().view(path)

    def dimension_pyvista(self, path: str = ""):
        Dimensions().view_pyvista(path)
    
    def train(self, path: str = ""):
        train_model(path)

if __name__ == "__main__":
    try:
        cli = CLI()
        commands = {
            "download": cli.download,
            "dimension": cli.dimension,
            "dimension_pyvista": cli.dimension_pyvista,
            "train": cli.train
        }

        cli.validate_args(commands)
        fire.Fire(commands)
    except Exception as e:
        print(f"\033[31mERROR\033[0m: {e}", file=sys.stderr)