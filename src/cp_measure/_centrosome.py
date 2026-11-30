"""Load remaining centrosome dependencies only for measurements that use them."""

from importlib import import_module
from types import ModuleType


def require_centrosome(submodule: str, feature: str) -> ModuleType:
    name = f"centrosome.{submodule}" if submodule else "centrosome"
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name not in ("centrosome", name):
            raise
        raise ImportError(
            f"{feature} requires centrosome; install centrosome to use this measurement"
        ) from error
