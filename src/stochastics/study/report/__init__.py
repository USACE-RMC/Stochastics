"""Repeatable report pages, which read a set of report tables and a basin setup.

``charts``, ``tables``, ``checks`` and ``page`` are the page primitives: the SVG charts, the HTML tables, the rule-graded checks and
the page's frame. They need only the standard library, so other report programs can draw their pages with them too. The templates here report rainfall-only runs from tables that meet their contract:
``nonparametric_sst`` (the Nonparametric SST Report, rules in ``nonparametric_sst_rules``), drawn by the ``report`` step of a study
(``stochastics.study.sst_steps.report``), with ``early_exit`` for a run a gate stopped, and ``pot_catalog`` (the POT Storm Catalog
Report, rules in ``pot_catalog_rules``). ``basin_map``, ``navigator``, ``pot_panels`` and ``sst_gates`` are their shared parts.
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = ["basin_map", "charts", "checks", "early_exit", "navigator", "nonparametric_sst", "nonparametric_sst_rules",
           "page", "pot_catalog", "pot_catalog_rules", "pot_panels", "sst_gates", "tables"]
"""The public submodules, each imported on first access."""


def __getattr__(name: str) -> ModuleType:
    """Return the public submodule ``name``, importing it on first access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the module's names and its public submodules."""
    return sorted(set(globals()) | set(__all__))
