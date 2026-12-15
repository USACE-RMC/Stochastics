"""The model-agnostic frequency-curve post-processor.

Weighted per-event responses from any model (HEC-HMS, HEC-RAS, SWMM, academic code and others) become annual
frequency curves with Monte Carlo errors and uncertainty products. The input is a recipe joined with the
responses a model routed from it (``stochastics.recipe`` and ``stochastics.responses``, joined on the
positional ``event_index``); the output is the frequency-curve results contract
(``stochastics.results.frequency-curves`` 1.4).

- ``stochastics.postprocess.table``: the event table (``EventTable.from_recipe``), the synthetic-year and
  catalog-year side tables, and the adapter for an exported event log.
- ``stochastics.postprocess.survival``: the weighted stratified survival kernel (the reference
  ``TotalProbabilityAssembler`` arithmetic) and its encodings as RMC.Numerics ``OrderedPairedData`` and
  ``EmpiricalDistribution`` objects.
- ``stochastics.postprocess.grids``: the level and AEP grids of the simulations and the assembler.
- ``stochastics.postprocess.measures``: the sampling measures and the Poisson annualization.
- ``stochastics.postprocess.errors``: Monte Carlo standard errors, effective sample sizes and flags.
- ``stochastics.postprocess.assemble``: one call from an event table and a measure to curves.
- ``stochastics.postprocess.uncertainty``: realization ensembles and the other uncertainty products.
- ``stochastics.postprocess.distribution``: the response distribution of a single-quantile recipe.
- ``stochastics.postprocess.compare``: one run's curves against another's (an importance run against its naive run),
  with Monte Carlo standard errors.
- ``stochastics.postprocess.results``: the results contract 1.3 writer, reader and fingerprints (needs pyarrow).

Submodules load on first access, so importing the package (or the storm-transposition modules that reuse the
survival kernel) does not import the recipe and response tables. Every function is pure: no file IO except the
results writer and reader, no global state, seeds passed in. RMC.Numerics objects never leak into return
values, which are NumPy arrays and frozen dataclasses.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["assemble", "compare", "distribution", "errors", "grids", "measures", "overlay", "results", "survival", "table", "traces", "uncertainty"]


def __getattr__(name: str) -> Any:
    """Import a submodule on first access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module 'stochastics.postprocess' has no attribute {name!r}")
