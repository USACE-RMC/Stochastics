"""Command-line entry points: the ``stochastics`` command and its command groups.

``main`` builds the parser and dispatches; ``gridded``, ``catalog`` and ``basin`` hold the ``stochastics gridded``
subcommands (scans, storm catalogs, basin forcing); ``study`` the ``stochastics study`` commands; ``frequency`` the
``stochastics frequency`` curve builders; and ``postprocess`` the ``stochastics postprocess`` commands.
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = ["basin", "catalog", "frequency", "gridded", "main", "postprocess", "study"]
"""The public submodules, each imported on first access."""


def __getattr__(name: str) -> ModuleType:
    """Return the public submodule ``name``, importing it on first access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the module's names and its public submodules."""
    return sorted(set(globals()) | set(__all__))
