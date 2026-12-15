"""The post-processor's uncertainty products.

- ``stochastics.postprocess.uncertainty.ensemble``: realization ensembles (full uncertainty), with the
  expected-probability curve of RMC.Numerics ``UncertaintyAnalysisResults``.
- ``stochastics.postprocess.uncertainty.bootstrap``: the year-block bootstrap by reweighting.
- ``stochastics.postprocess.uncertainty.beta``: Beta intervals at an equivalent record length given as an input.
- ``stochastics.postprocess.uncertainty.enforce``: monotone enforcement of pointwise limits.
- ``stochastics.postprocess.uncertainty.jackknife``: the circular delete-d jackknife and the delete-one influence.

Submodules load on first access.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["beta", "bootstrap", "enforce", "ensemble", "jackknife"]


def __getattr__(name: str) -> Any:
    """Import a submodule on first access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
