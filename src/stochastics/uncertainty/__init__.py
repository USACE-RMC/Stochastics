"""Forcing uncertainty: exact rainfall curves, complete-year resampling, Beta intervals, fitted parents, products.

The rainfall-uncertainty classes:
``exact_curve`` (the exact rainfall measure and curve), ``bootstrap`` (the complete-year bootstrap),
``jackknife`` (the circular jackknife and its intervals), ``smaller_sample`` (m-year resampling, normalized
roots and size selection), ``beta_intervals`` (catalog exposure and Beta intervals at an explicit effective
event count) and ``fitted_parent`` (the fixed-threshold parent refits). ``uq`` is their dictionary surface and
``products`` the portable rainfall products; ``laws`` holds each complete-year replicate's count and seasonal
storm laws, ``batched`` the batched replicate reads of the resamplers, and ``parent_band`` the parametric curve's
simulate-and-refit band. ``erl`` holds the arithmetic of the SST pre-process's effective record length, the one
estimator of a record length in the package; everywhere else the record length is an input.
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = ["batched", "beta_intervals", "bootstrap", "erl", "exact_curve", "fitted_parent", "jackknife", "laws",
           "parent_band", "products", "smaller_sample", "uq"]
"""The public submodules, each imported on first access."""


def __getattr__(name: str) -> ModuleType:
    """Return the public submodule ``name``, importing it on first access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the module's names and its public submodules."""
    return sorted(set(globals()) | set(__all__))
