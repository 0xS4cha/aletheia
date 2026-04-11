import fire
import sys
import inspect
from typing import Any
from functools import wraps


def type_check(func: Any) -> Any:
    @wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        sig = inspect.signature(func)
        try:
            bound = sig.bind(self, *args, **kwargs)
        except TypeError as e:
            return print(f"\033[91mTypeError: {e}\033[0m")
        bound.apply_defaults()
        for name, value in bound.arguments.items():
            if name == "self":
                continue

            expected_type = sig.parameters[name].annotation
            if expected_type != inspect.Parameter.empty:
                if hasattr(expected_type, '__origin__'
                           ) and expected_type.__origin__ is getattr(
                     type(int | str), '__origin__', type(int | str)):
                    pass
                elif str(expected_type).startswith('str | None'):
                    if value is not None and not isinstance(value, str):
                        return print(f"\033[91mx {name} must be a string\033[0m")
                elif isinstance(expected_type, type) and not isinstance(
                     value, expected_type):
                    return print(f"\033[91mx {name} must be of type {expected_type.__name__}\033[0m")

        return func(self, *args, **kwargs)
    return wrapper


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
    def index(self) -> None:
        print("test")

if __name__ == "__main__":
    try:
        cli = CLI()
        commands = {
            "index": cli.index,
        }

        cli.validate_args(commands)
        fire.Fire(commands)
    except Exception as e:
        print(f"\033[31mERROR\033[0m: {e}", file=sys.stderr)