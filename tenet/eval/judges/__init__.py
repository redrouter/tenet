"""Discovered local judges. Marker baselines are never judged refusal metrics.

All models are uncalibrated until real human labels are supplied. No model
weights are loaded by importing this package or discovering its modules.
"""

import importlib
import pkgutil

from .base import Judge, ModelPin, Verdict

__all__ = ["Judge", "ModelPin", "Verdict", "discover"]


def discover():
    found = {}
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        for cls in vars(module).values():
            if (isinstance(cls, type) and issubclass(cls, Judge) and cls.name
                    and cls.__module__ == module.__name__):
                if cls.name in found:
                    raise ValueError("Duplicate judge name")
                found[cls.name] = cls
    return found
