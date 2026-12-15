"""Event sampling: rainfall parents, IID SST events, parent strata, products, the Poisson consumer, stratification.

Every module is pure Python. ``parent`` (the rainfall parent definitions and their resolved event laws),
``events`` (the IID event sampler with its records and functional surface), ``pattern_pairing`` (kNN pattern
pairing: the severity axis, donor sets and donor law), ``parent_strata`` (the
parent-strata sampler) and ``stratify`` (the magnitude stratification) are the event samplers,
``products`` writes and reads the portable
``stochastics.sst.*`` products in their published byte layout, ``annual`` is the
independent NumPy consumer of complete Poisson years, and ``cells`` is the water-year cell estimator
(annual exceedance from events sampled inside enumerated record water years). ``site_mixture`` holds the
site-mixture importance design, ``inspection`` bounded diagnostic projections of the SST sampler's joint event
law, and ``plan`` and ``jobs`` the persisted sampling plan and the job assignments drawn from it.
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = ["annual", "cells", "events", "inspection", "jobs", "parent", "parent_strata", "pattern_pairing", "plan",
           "products", "site_mixture", "stratify"]
"""The public submodules, each imported on first access."""


def __getattr__(name: str) -> ModuleType:
    """Return the public submodule ``name``, importing it on first access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the module's names and its public submodules."""
    return sorted(set(globals()) | set(__all__))
