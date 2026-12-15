"""A storm-transposition study's rainfall analyses, from a study file to its report tables and its page.

A study file (``sst_study.SstStudy``) names a basin's inputs, its folders and its recipe (``sst``: the options schema
``stochastics.recipe.options.SstOptions`` with what the rainfall path refuses of it and what it resolves to). ``sst_run``
runs the ordered steps of ``sst_steps.STEPS`` in order, stamping a digest of each step's inputs so a rerun computes only
what changed, and reports progress as a host's worker does: the catalog, the transposition domain, the masks, the AORC
annual-maximum stack and normal grids, QA/QC, the period-of-record tables, the exact rainfall measure, the effective record
length, the frequency, conformance and structure tables, Atlas 14, the GHCN gage reference, the meteorology and the page.
``setup`` holds the basin's facts.

Every step reads rainfall only and calls no runoff model. The last step, ``report``, draws the Nonparametric SST page from the
tables through the report family in ``report``. The POT catalog stages (``sst_steps.hour_pass``, ``pot_score``,
``pot_build``) build catalogs by peaks over threshold from a complete hourly record.

Importing this package loads none of its steps; a step's module loads when it runs.
"""

from importlib import import_module

__all__ = ["setup", "sst", "sst_run", "sst_steps", "sst_study"]


def __getattr__(name: str):
    """Return a submodule of the package, imported at first use."""
    if name in __all__:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
