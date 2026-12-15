"""The choices of a storm-transposition recipe, what the rainfall path refuses of them, and what they resolve to.

``SstRecipe`` is ``stochastics.recipe.options.SstOptions``, the one schema of a study's options: its sections, defaults, checks and
descriptions are defined there, and the flat keys of earlier study files (``arrival``, ``arrival_rate``, ``normal_grid``,
``storm_law``, ``temperature``, ``initial_conditions``, ``state_pool``, ``uncertainty``, ``erl``, ``critical_duration_hours``) still
read. It is imported at first use, so importing the steps package loads no Stochastics module.

The rainfall path, the exact run behind the Nonparametric SST report, uses every option it can: a user, SLAM or grown domain (the
``domain`` step calls ``stochastics.recipe.study.resolve_domain``; a grown domain's catalog is measured on its valid placements); a
count law of ``resolve_arrivals``, through which every curve is read (``sst_steps.links``); a parent of ``resolve_parent`` beside the
curve (``sst_steps.parent``); and the uncertainty settings, ``experimental`` included, passed to ``resolve_uncertainty``, whose
bootstrap and jackknife limits read Stochastics' exact curve (``sst_steps.limits``). It refuses the synthetic-year layouts and the
parametric design, whose curves are the parent's rather than the catalog's (``refused_options``, ``rainfall_refusals``). Initial
conditions, the Monte Carlo, stratified and importance designs (which sample the law the exact measure reads), the routed run's draws,
the calibrator and the tie convention are read by routed runs only; the report says so.

- ``default`` names the Atlas 14 grid where it covers the catalog (``atlas14-<years>``, ``PREFERRED_GRID`` at 100 years), otherwise
  ``FALLBACK_GRID``, the AORC grid more stable across the record's years.
- ``normal_statistic`` gives what a grid records: a ``quantile`` and its AEP (``atlas14-<years>``, ``aorc-<years>``), or the
  ``mean-annual-maximum`` (``aorc-mean``), the index of the index-flood method (Hosking and Wallis 1997, section 1.3: the at-site
  mean annual maximum, the first L-moment), which assumes no AEP. ``NORMAL_AEP`` and ``normal_aep`` give a quantile grid's AEP.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from stochastics.recipe.options import SstOptions as SstRecipe

__all__ = [  # noqa: F822 - the flat-key values and SstRecipe are read from the schema at first use (__getattr__)
    "ARRIVALS", "FALLBACK_GRID", "INDEX_GRID", "INITIAL_CONDITIONS", "NORMAL_AEP", "NORMAL_CHOICES", "PREFERRED_GRID", "STATE_POOLS", "STORM_LAWS", "TEMPERATURES",
    "UNCERTAINTY_METHODS", "YEAR_LAYOUTS", "ResolvedRecipe", "SstRecipe", "grid_label", "normal_aep", "normal_statistic", "rainfall_refusals", "recipe_record",
    "refused_options",
]

PREFERRED_GRID = "atlas14-100"
"""The grid ``default`` takes where it covers the catalog, at the default return period."""

FALLBACK_GRID = "aorc-mean"
"""The grid ``default`` takes where Atlas 14 does not cover the catalog: of the AORC grids, the one more stable across the record's years."""

NORMAL_AEP = {"atlas14-100": 0.01, "aorc-2": 0.5, "aorc-10": 0.1}
"""The AEP each quantile grid of the named return periods records. ``aorc-mean`` is not a quantile and has none."""

INDEX_GRID = "aorc-mean"
"""The grid of each cell's mean annual maximum, the index-flood index: it records ``mean-annual-maximum`` and no AEP."""

_FLAT = {"ARRIVALS": "arrival", "NORMAL_CHOICES": "normal_grid", "STORM_LAWS": "storm_law", "TEMPERATURES": "temperature",
         "INITIAL_CONDITIONS": "initial_conditions", "STATE_POOLS": "state_pool", "UNCERTAINTY_METHODS": "uncertainty"}
"""The flat-key values earlier study files and command lines use, read from the schema's ``FLAT_TOKENS``."""


def __getattr__(name: str) -> Any:
    """Return ``SstRecipe`` and the flat-key values from the Stochastics schema, imported at first use."""
    if name == "SstRecipe":
        from stochastics.recipe.options import SstOptions

        return SstOptions
    if name in _FLAT:
        from stochastics.recipe.options import FLAT_TOKENS

        return FLAT_TOKENS[_FLAT[name]]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def normal_aep(grid: str) -> float | None:
    """Return the AEP a normal grid records.

    Parameters
    ----------
    grid : str
        A grid's name: ``atlas14-<years>``, ``aorc-<years>`` or ``aorc-mean``.

    Returns
    -------
    float or None
        1 over the return period of a quantile grid; None for ``aorc-mean``, the mean annual maximum, which has no AEP.
    """
    if grid == INDEX_GRID:
        return None
    if grid in NORMAL_AEP:
        return NORMAL_AEP[grid]
    return 1.0 / float(grid.rsplit("-", 1)[1])


def normal_statistic(grid: str) -> str:
    """Return what a normal grid holds, as ``stochastics.normalization.STATISTICS`` names it.

    Parameters
    ----------
    grid : str
        A grid's name: ``atlas14-<years>``, ``aorc-<years>`` or ``aorc-mean``.

    Returns
    -------
    str
        ``mean-annual-maximum`` for ``aorc-mean``, otherwise ``quantile``.
    """
    return "mean-annual-maximum" if grid == INDEX_GRID else "quantile"


def grid_label(grid: str) -> str:
    """Return how a page names a normal grid.

    Parameters
    ----------
    grid : str
        ``none``, ``aorc-mean``, ``atlas14-<years>`` or ``aorc-<years>``.

    Returns
    -------
    str
        The name, such as ``Atlas 14 100-yr``.
    """
    if grid == "none":
        return "no normalization"
    if grid == "aorc-mean":
        return "AORC mean"
    source, years = grid.rsplit("-", 1)
    return f"{'Atlas 14' if source == 'atlas14' else 'AORC'} {years}-yr"


YEAR_LAYOUTS = ("block", "whole")
"""The arrival processes that are layouts of events into record water years rather than count laws: refused with their own reason."""


def refused_options(recipe: SstRecipe) -> dict[str, str]:
    """Return what the rainfall path cannot run of a recipe, by option key, each in a sentence that says what to choose instead.

    Two refusals are left: the synthetic-year layouts ``block`` and ``whole`` are not count laws, and the rainfall path's exact curves
    lay no years; and ``sampling.design`` ``parametric`` on a parent other than ``catalog-pooled-gpd`` or ``regional``: the study's
    ``parametric`` step (``sst_steps.parametric``) draws the pooled parent of the catalog's own (storm, placement) pairs, at their
    exceedance rate, on the patterns that reached its threshold, or, in the annual scope, the grown domain's regional annual law on
    every pattern; a user parent has no catalog of its own to read and is drawn beside the curve instead. A count law (``links.AnnualLink``), a parent beside the curve (``sst_steps.parent``) and the bootstrap and jackknife
    limits (``sst_steps.limits``) all run, the limits under every count law and both storm laws (each replicate refits or holds them,
    ``uncertainty.count_law`` and ``uncertainty.selection_weights``), as does a SLAM or grown domain (the ``domain`` step resolves it
    with ``resolve_domain``). The experimental gate is not here: the study passes ``experimental`` to the Stochastics resolvers, which
    refuse an experimental method without it.

    Parameters
    ----------
    recipe : SstRecipe
        The recipe.

    Returns
    -------
    dict of str to str
        The refused option's key (``arrivals.process``, ``sampling.design``) and its sentence; empty for a recipe the rainfall
        path runs.
    """
    refused = {}
    process = recipe.arrivals.process
    if process in YEAR_LAYOUTS:
        refused["arrivals.process"] = (
            f"arrivals.process {process}: a synthetic-year layout, not a count law (stochastics.recipe.study.resolve_arrivals gives "
            f"its year counts as {'Poisson' if process == 'block' else 'the record years, unthinned'}); it ties each synthetic year's "
            "events to one record water year (stochastics.recipe.sst.lay_block_years, lay_whole_years), and the rainfall path's exact "
            "curves lay no synthetic years: they are the annual law of independent storms, which no layout of events into years can "
            "change, so the choice would not act on them. Routed runs lay it. Choose arrivals.process poisson, or a count law "
            "(negative-binomial, binomial, empirical or water-year-coupled).")
    if recipe.sampling.design == "parametric" and recipe.parent.kind not in ("catalog-pooled-gpd", "regional"):
        refused["sampling.design"] = (
            f"sampling.design parametric with parent.kind {recipe.parent.kind}: the study's parametric step draws the pooled GPD of "
            "the catalog's (storm, placement) pairs above its threshold, at the rate those pairs exceed it, on the patterns that "
            "reached it (stochastics.transposition.basin_parent.fit_basin_parent), or the grown domain's regional annual law; "
            "another parent does not carry that rate. Set parent.kind catalog-pooled-gpd or regional, or sampling.design exact "
            "with the parent drawn beside the nonparametric curve.")
    return refused


def rainfall_refusals(recipe: SstRecipe) -> list[str]:
    """Return the sentences of ``refused_options``, in its order.

    Parameters
    ----------
    recipe : SstRecipe
        The recipe.

    Returns
    -------
    list of str
        None for a recipe the rainfall path runs.
    """
    return list(refused_options(recipe).values())


def recipe_record(recipe: SstRecipe) -> dict:
    """Return the record of a recipe's choices: the flat choices earlier records held, with ``options`` for anything beyond them.

    The Hamon coefficient and the temperature's lapse rate and elevation are left out: earlier study files held the coefficient
    outside the recipe, and the meteorology step, the one step of the rainfall path that reads them, records them in its own
    digest, so setting a lapse rate reruns that step alone.

    Parameters
    ----------
    recipe : SstRecipe
        The recipe.

    Returns
    -------
    dict
        A default recipe's record keeps its earlier form.
    """
    beyond = recipe.changes_beyond_flat()
    for name in ("hamon_coefficient", "lapse_rate", "elevation"):
        beyond.get("temperature", {}).pop(name, None)
    beyond = {section: values for section, values in beyond.items() if values}
    return recipe.flat_choices() | ({"options": beyond} if beyond else {})


@dataclass(frozen=True)
class ResolvedRecipe:
    """What a recipe means for a run.

    Parameters
    ----------
    recipe : SstRecipe
        The recipe.
    normal_grid : str
        The grid it resolves to.
    catalog : pathlib.Path
        The storm catalog of the run.
    normalization_record : pathlib.Path or None
        The record of the catalog's normalization, or None for a catalog as found.
    storm_weights : pathlib.Path or None
        The storm selection weights, or None under the exposure law.
    arrival_rate : float
        The rate of the run, storms a year.
    per_year : bool
        True for one state per synthetic year.
    """

    recipe: SstRecipe
    normal_grid: str
    catalog: Path
    normalization_record: Path | None
    storm_weights: Path | None
    arrival_rate: float
    per_year: bool

    def to_dict(self) -> dict:
        """Return the record of the resolution.

        Returns
        -------
        dict
            The recipe's choices (``recipe_record``) and the resolved values, with each path reduced to its file name.
        """
        return {"recipe": recipe_record(self.recipe), "normal_grid": self.normal_grid, "catalog": self.catalog.name,
                "normalization_record": self.normalization_record.name if self.normalization_record else "",
                "storm_weights": self.storm_weights.name if self.storm_weights else "", "arrival_rate": self.arrival_rate,
                "per_year": self.per_year}
