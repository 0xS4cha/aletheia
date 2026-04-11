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