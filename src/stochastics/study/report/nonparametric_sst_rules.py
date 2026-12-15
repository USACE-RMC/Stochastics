"""The rules of the Nonparametric SST Report: what is graded, the thresholds, and what to do about a flag.

``evaluate`` turns one run's metrics and its recipe into ``Check`` results. A check is ``pass``, ``warn`` or ``fail``, and a flagged
check carries a fix that reads the recipe: a poor seasonal cycle on an exposure run says to turn seasonal sampling on, and on a
seasonal run it points at the catalog's domain. ``CheckSettings`` holds every threshold; a JSON file overrides any of them, so
another basin or a stricter review changes the rules without touching the report. The module reads no data, so each rule can be
tested on its own.

A metric missing from a run gives ``na``: the report says the check could not be made and does not count it as passed. The checks of
``OPTIONAL`` belong to a choice the run may not have made, so without their metric they are left out. A recipe with temperature off
leaves out the temperature and PET checks, and one with PET off the PET checks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from stochastics.study.report import checks
from stochastics.study.report.checks import (
    FAIL,
    INFO,
    NOT_AVAILABLE,
    ORDER,
    PASS,
    WARN,
    Check,
    Rule,
    summary,
    verdict,
)

if TYPE_CHECKING:
    from stochastics.study.sst import SstRecipe

__all__ = [
    "FAIL",
    "INFO",
    "NOT_AVAILABLE",
    "OPTIONAL",
    "ORDER",
    "PASS",
    "POOR_PERCENT",
    "RULES",
    "WARN",
    "Check",
    "DISPERSION_LEVEL",
    "NOT_INDEPENDENT",
    "CheckSettings",
    "Rule",
    "dispersion_fix",
    "domain_fix",
    "evaluate",
    "gage_fix",
    "grid_fix",
    "rate_fix",
    "season_fix",
    "slope_fix",
    "summary",
    "verdict",
]

def __getattr__(name: str):
    """Return ``SstRecipe``, the recipe the fixes read, imported at first use."""
    if name == "SstRecipe":
        from stochastics.study.sst import SstRecipe

        return SstRecipe
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


OPTIONAL = ("grid-stability", "fixed-rate", "scales", "arf-nureg")
"""Checks that apply only to an AORC grid, a fixed rate, or a run whose rate table holds scales beside the basin."""


@dataclass(frozen=True)
class CheckSettings:
    """The thresholds of the checks, as (warn, fail) pairs; a JSON file overrides any of them with a two-item list.

    Parameters
    ----------
    frequency_slope_percent, subbasin_bias_percent, subbasin_spread_percent : tuple of float, optional
        The basin curve's and the sub-basins' percent differences from the record.
    field_p : tuple of float, optional
        The field test's p-value; low is bad.
    inside_range : tuple of float, optional
        The share of the record inside the 90 % range. Read from older check files but no longer graded: the range is the SST's at the
        regional effective record length, far narrower than the scatter of the record itself, so only an effective record as short as
        the record would make 90 % of it fall inside.
    storm_rain_percent, temperature_difference_f, pet_difference_percent, same_date_pet_percent : tuple of float, optional
        Storm rain, temperature and potential ET against the record.
    season_rate_ratio : tuple of float, optional
        The worst season's storm rate as a factor of the record's.
    rain_per_inch_percent, correlation_length_ratio, arf_difference, arf_nureg_difference : tuple of float, optional
        Storm structure against the record; the last is the record's ARF against NUREG/CR-7271, information only.
    timing_difference : tuple of float, optional
        Storm timing against the record.
    anchor_rate_ratio, rate_method_ratio : tuple of float, optional
        Agreement among rates, as factors.
    shape_p : tuple of float, optional
        The depth-shape test's smallest p over the scales, Bonferroni–Holm adjusted for their number, min(1, m p_min); low is bad.
    gev_share : tuple of float, optional
        How far the basin's SST L-moment point lies from the GEV line toward the GLO line, 0 on GEV and 1 on GLO; below the GEV
        line passes. Poisson storms over a threshold below the annual maxima give GEV annual maxima; a catalog cut off inside them
        drifts toward GLO (one test basin: +0.57 at 10 storms a year, +0.06 at 20, −0.18 at 30).
    scales_off_rate : tuple of float, optional
        The scales whose rate interval excludes the basin's.
    dispersion : tuple of float, optional
        The storm-count dispersion.
    t_cap_years : tuple of float, optional
        The basin's return-period cap; low is bad.
    homogeneity_h1 : tuple of float, optional
        The largest H1 of the domain's bands.
    grid_spread_percent : tuple of float, optional
        The spread between the odd and even years' grids.
    fixed_rate_ratio : tuple of float, optional
        A fixed rate as a factor of the calibrated rate.
    percent_chip : tuple of float, optional
        The percent differences at which a table's chip warns and turns bad.
    atlas14_median_percent, atlas14_worst_percent : tuple of float, optional
        The median and the largest of |SST − Atlas 14| / Atlas 14 over every scale at AEP 0.1, 0.02 and 0.01. The defaults follow the
        runoff conformance report's median and worst node: 10 and 20 % for the median, 20 and 35 % for the worst.
    atlas14_inside, atlas14_overlap : tuple of float, optional
        Over the graded scales and every AEP Atlas 14 publishes, each AEP weighted by its span on the normal-score axis: the share
        where Atlas 14's mean depth lies inside the SST's limits, and the share where Atlas 14's 90 % limits overlap the SST's; low is
        bad. Graded on every run type: a naive Monte Carlo band is only the noise of the simulated years, and these checks show it.
        The defaults, 0.8 and 0.6, are the runoff report's share of ungauged sub-basins inside the regression interval.
    ghcn_median_percent, ghcn_worst_percent, ghcn_inside, ghcn_overlap : tuple of float, optional
        The same four against the GHCN gage reference, over the scales it covers, at the same defaults.
    record_envelope_share : tuple of float, optional
        The share of the record's annual maxima, over every graded scale, whose SST non-exceedance lies between the 5 % and 95 %
        quantiles of their order statistic's Beta(i, N + 1 − i); low is bad. A correct curve keeps about 90 %.
    scales_poor_share : tuple of float, optional
        The share of scales whose SST curve sits more than 20 % from their own record, rated Poor; the runoff report's poor-node limits.
    shape_null_p : tuple of float, optional
        The rate-and-depth-shape check's p at the basin: the record's share of years above its own AEP 0.5, 0.2 and 0.1 depths against the SST's exceedance there, against
        draws of as many of the SST's own years (``null_checks.csv``); low is bad.
    subbasin_null_p : tuple of float, optional
        The sub-basin conformance check's p: the Anderson–Darling distance at the basin and every sub-basin, as one family by min-p over
        the same draws; low is bad.
    season_share_p : tuple of float, optional
        The season check's p: the record's seasonal counts of storms deeper than 2 in against the SST's seasonal shares, the overall rate
        divided out and Pearson's X² divided by the record's count dispersion; low is bad.
    scales_off_p : tuple of float, optional
        The binomial p of the scales whose 90 % rate-ratio interval excludes the basin's rate, each missing with chance 0.1 when one
        rate fits; low is bad. Shown for information: scales that share storms are not independent.

    Notes
    -----
    ``frequency_slope_percent``, ``subbasin_bias_percent``, ``subbasin_spread_percent``, ``field_p``, ``storm_rain_percent``,
    ``rain_per_inch_percent``, ``correlation_length_ratio``, ``rate_method_ratio`` and ``shape_p`` set the bars of checks now shown for
    information only. Their fixed limits sat near one standard error of a record of a few decades, and the rate-and-depth-shape and
    sub-basin conformance checks grade the same evidence against the SST's own draws. ``season_rate_ratio`` and ``scales_off_rate`` are
    read from older files and no longer graded.
    """

    frequency_slope_percent: tuple[float, float] = (5.0, 10.0)
    subbasin_bias_percent: tuple[float, float] = (5.0, 10.0)
    subbasin_spread_percent: tuple[float, float] = (10.0, 15.0)
    field_p: tuple[float, float] = (0.10, 0.05)
    inside_range: tuple[float, float] = (0.85, 0.75)
    storm_rain_percent: tuple[float, float] = (10.0, 20.0)
    temperature_difference_f: tuple[float, float] = (3.0, 6.0)
    pet_difference_percent: tuple[float, float] = (10.0, 20.0)
    same_date_pet_percent: tuple[float, float] = (15.0, 30.0)
    season_rate_ratio: tuple[float, float] = (1.25, 1.5)
    rain_per_inch_percent: tuple[float, float] = (3.0, 6.0)
    correlation_length_ratio: tuple[float, float] = (1.15, 1.3)
    arf_difference: tuple[float, float] = (0.03, 0.06)
    arf_nureg_difference: tuple[float, float] = (0.05, 0.10)
    timing_difference: tuple[float, float] = (0.05, 0.15)
    anchor_rate_ratio: tuple[float, float] = (1.3, 1.6)
    rate_method_ratio: tuple[float, float] = (1.15, 1.3)
    shape_p: tuple[float, float] = (0.05, 0.01)
    gev_share: tuple[float, float] = (0.25, 0.5)
    scales_off_rate: tuple[float, float] = (1.0, 3.0)
    dispersion: tuple[float, float] = (1.5, 2.5)
    t_cap_years: tuple[float, float] = (1000.0, 200.0)
    homogeneity_h1: tuple[float, float] = (2.0, 10.0)
    grid_spread_percent: tuple[float, float] = (5.0, 10.0)
    fixed_rate_ratio: tuple[float, float] = (1.15, 1.3)
    percent_chip: tuple[float, float] = (5.0, 10.0)
    atlas14_median_percent: tuple[float, float] = (10.0, 20.0)
    atlas14_worst_percent: tuple[float, float] = (20.0, 35.0)
    atlas14_inside: tuple[float, float] = (0.8, 0.6)
    atlas14_overlap: tuple[float, float] = (0.8, 0.6)
    ghcn_median_percent: tuple[float, float] = (10.0, 20.0)
    ghcn_worst_percent: tuple[float, float] = (20.0, 35.0)
    ghcn_inside: tuple[float, float] = (0.8, 0.6)
    ghcn_overlap: tuple[float, float] = (0.8, 0.6)
    record_envelope_share: tuple[float, float] = (0.85, 0.75)
    scales_poor_share: tuple[float, float] = (0.10, 0.25)
    shape_null_p: tuple[float, float] = (0.10, 0.05)
    subbasin_null_p: tuple[float, float] = (0.10, 0.05)
    season_share_p: tuple[float, float] = (0.10, 0.05)
    scales_off_p: tuple[float, float] = (0.10, 0.05)

    @classmethod
    def from_file(cls, path: str | Path | None) -> CheckSettings:
        """Return the defaults overridden by a JSON file.

        Parameters
        ----------
        path : str or pathlib.Path or None
            A JSON object of threshold names and two-item lists. None returns the defaults.

        Returns
        -------
        CheckSettings
            The thresholds.

        Raises
        ------
        ValueError
            If a name is unknown or a value is not a pair of numbers.
        """
        return checks.load_settings(cls, path)

    @classmethod
    def from_dict(cls, document: dict) -> CheckSettings:
        """Return the defaults overridden by a mapping, a study file's ``checks`` block.

        Parameters
        ----------
        document : dict
            Threshold names and two-item lists.

        Returns
        -------
        CheckSettings
            The thresholds.

        Raises
        ------
        ValueError
            If a name is unknown or a value is not a pair of numbers.
        """
        return checks.settings_from_dict(cls, document)


def grid_fix(recipe: SstRecipe) -> str:
    """Return the next normal grid to try.

    Parameters
    ----------
    recipe : SstRecipe
        The run's recipe.

    Returns
    -------
    str
        The fix, the setting to change first.
    """
    if recipe.normal_grid.source == "none":
        return "Rerun with normal_grid default (the Atlas 14 100-year grid) and compare this check."
    if recipe.normal_grid.source == "aorc-mean":
        return "Rerun with normal_grid aorc-2, or default where Atlas 14 covers the catalog, and compare this check."
    return "Rerun with normal_grid aorc-mean (the record's own mean annual maximum) and compare this check."


def season_fix(recipe: SstRecipe) -> str:
    """Return what to do about the storm season.

    Parameters
    ----------
    recipe : SstRecipe
        The run's recipe.

    Returns
    -------
    str
        The fix, the setting to change first.
    """
    if recipe.storm_law == "exposure":
        return "Rerun with storm_law seasonal (storm_sampling.law in a study file), which favours storms from the basin's own season."
    return ("Rebuild the transposition domain with season as a criterion: seasonal sampling is already on, so the catalog holds too few "
            "storms from the basin's season.")


def slope_fix(recipe: SstRecipe) -> str:
    """Return what to do about the frequency curve's slope or level against the record.

    Parameters
    ----------
    recipe : SstRecipe
        The run's recipe.

    Returns
    -------
    str
        The fix, the setting to change first.
    """
    if recipe.arrival_rate:
        return (f"Rerun with arrivals.rate calibrated and compare: this run fixes the rate at {recipe.arrival_rate:g} storms a year, which sets "
                "the curve's level, so part of this difference is the rate.")
    if recipe.normal_grid.source != "none":
        return ("Rerun with normal_grid none and compare: normalization shrinks transposed storms and the rate rises to compensate, which "
                "lowers the rare end; the storm-rate chart shows the depth where the two part.")
    return grid_fix(recipe) + " The catalog's depths have another shape than the record's here."


def rate_fix(recipe: SstRecipe) -> str:
    """Return what to do about the rate.

    Parameters
    ----------
    recipe : SstRecipe
        The run's recipe.

    Returns
    -------
    str
        The fix, the setting to change first.
    """
    return (grid_fix(recipe) + " If the gap stays, rebuild the transposition domain: one rate does not fit every depth or scale, so the "
            "catalog's depths have another shape than the record's.")


def depth_fix(recipe: SstRecipe) -> str:
    """Return what to do about a catalog cut off inside the annual maxima.

    Parameters
    ----------
    recipe : SstRecipe
        The run's recipe, which this fix does not read.

    Returns
    -------
    str
        The fix.
    """
    return ("Rebuild the catalog with more storms a year, until its shallowest storm lies below the basin's 1.25-year depth: its shallowest "
            "storm now lies inside the annual maxima, so the rate there is too small.")


def domain_fix(recipe: SstRecipe) -> str:
    """Return what to do about the domain.

    Parameters
    ----------
    recipe : SstRecipe
        The run's recipe, which this fix does not read.

    Returns
    -------
    str
        The fix.
    """
    return ("Rebuild the transposition domain closer to the basin. Normalization rescales depth and cannot change storm width, "
            "season or clustering.")


def dispersion_fix(recipe: SstRecipe) -> str:
    """Return what to do about clustered storm years.

    Parameters
    ----------
    recipe : SstRecipe
        The run's recipe.

    Returns
    -------
    str
        The fix.
    """
    if recipe.arrivals.process == "poisson":
        return ("If AEPs above 0.5 matter, rerun the routed runs with arrivals.process water-year-coupled; until then expect the frequent end "
                "of the flow curves to run high.")
    return f"Check that the routed runs' {recipe.arrivals.process} years reproduce the record's clustering; this page's curves are not affected."


def _cap_fix(recipe: SstRecipe) -> str:
    """Return what to do about a frequent return-period cap."""
    return "Do not read the curve past the cap. A longer record or a wider transposition domain raises it."


def _stability_fix(recipe: SstRecipe) -> str:
    """Return what to do about a noisy normal grid."""
    return ("Rerun with normal_grid default (Atlas 14) and compare. An AORC grid's smoothing is already the split-year test's trade between "
            "this noise and the sub-basins' gradient.")


def _fixed_rate_fix(recipe: SstRecipe) -> str:
    """Return what to do about a fixed rate the calibration does not support."""
    return ("Set arrivals.rate calibrated to use the rate fitted to this catalog, or keep the fixed rate knowing it, not the record, sets "
            "the curve's level.")


def gage_fix(recipe: SstRecipe) -> str:
    """Return what to do when the SST leaves the GHCN gage reference.

    Parameters
    ----------
    recipe : SstRecipe
        The run's recipe, which this fix does not read.

    Returns
    -------
    str
        The fix.
    """
    return ("Read the conformance by scale table, worst first, beside each scale's record and Atlas 14. A small scale's gage curve rests on few "
            "gages and wide limits, so agreement with the record and Atlas 14 outweighs the gages there.")


POOR_PERCENT = 20.0
"""The percent difference from the record beyond which a scale is rated Poor, as on the basin map."""

RULES = (
    Rule("subbasin-conformance", "conformance", "Basin and sub-basins follow their records", "subbasin_null_p", "p {:.3f}",
         "At least one of the basin and its sub-basins sits farther from its own record than draws of as many of the SST's own years allow "
         "({value}, the Anderson–Darling distance of each, one family by min-p over the shared draws).", slope_fix, True),
    Rule("basin-slope", "conformance", "Basin curve follows the record", "frequency_slope_percent", "{:.1f} %",
         "The basin curve is up to {value} away from the record at AEP 0.2 to 0.04 (frequency slope).", slope_fix, informational=True),
    Rule("subbasin-bias", "conformance", "Sub-basins centred on the record", "subbasin_bias_percent", "{:.1f} %",
         "The typical sub-basin's curve is {value} away from its own record at AEP 0.5 or 0.1 (median sub-basin difference).", slope_fix,
         informational=True),
    Rule("subbasin-spread", "conformance", "Sub-basin spread", "subbasin_spread_percent", "±{:.1f} %",
         "Sub-basins scatter {value} around their records at AEP 0.5 (half the 10th to 90th percentile range).", grid_fix, informational=True),
    Rule("fit", "conformance", "Fit test across sub-basins", "field_p", "field p {:.2f}",
         "More sub-basins fail the fit test than chance allows ({value}; the field test accounts for nearby sub-basins sharing storms).", grid_fix, True,
         informational=True),
    Rule("scales-poor", "conformance", "Scales rated poor against their record", "scales_poor_share", "{:.0%}",
         f"{{value}} of scales have an SST curve more than {POOR_PERCENT:g} % from their own record at AEP 0.5 and rarer (rated poor).", grid_fix,
         informational=True),
    Rule("atlas14-median", "conformance", "Atlas 14 by scale, median", "atlas14_median_percent", "{:.1f} %",
         "Across every scale, the SST's median difference from the area-reduced Atlas 14 depth at AEP 0.1, 0.02 and 0.01 is {value}.", slope_fix),
    Rule("atlas14-worst", "conformance", "Atlas 14 by scale, worst", "atlas14_worst_percent", "{:.1f} %",
         "At its worst scale and AEP (0.1, 0.02 or 0.01), the SST differs from the area-reduced Atlas 14 depth by {value}.", slope_fix),
    Rule("atlas14-overlap", "conformance", "Atlas 14 and SST limits overlap", "atlas14_overlap", "{:.0%}",
         "Atlas 14's 90 % limits overlap the SST's at only {value} of its AEPs (0.5 to 0.001, weighted on the normal-score axis) over the scales.",
         slope_fix, True),
    Rule("atlas14-inside", "conformance", "Atlas 14 inside the SST's limits", "atlas14_inside", "{:.0%}",
         "Atlas 14's mean depth lies inside the SST's own 90 % limits at only {value} of its AEPs (0.5 to 0.001, weighted on the normal-score "
         "axis) over the scales.", slope_fix, True),
    Rule("ghcn-median", "conformance", "GHCN gages by scale, median", "ghcn_median_percent", "{:.1f} %",
         "Across the scales the gages cover, the SST's median difference from the GHCN gage reference at AEP 0.1, 0.02 and 0.01 is {value}.",
         gage_fix),
    Rule("ghcn-worst", "conformance", "GHCN gages by scale, worst", "ghcn_worst_percent", "{:.1f} %",
         "At its worst covered scale and AEP (0.1, 0.02 or 0.01), the SST differs from the GHCN gage reference by {value}.", gage_fix),
    Rule("ghcn-overlap", "conformance", "GHCN gages and SST limits overlap", "ghcn_overlap", "{:.0%}",
         "The gage reference's 90 % limits overlap the SST's at only {value} of its AEPs (0.5 to 0.001, weighted on the normal-score axis) "
         "over the covered scales.", gage_fix, True),
    Rule("ghcn-inside", "conformance", "GHCN gages inside the SST's limits", "ghcn_inside", "{:.0%}",
         "The gage reference's mean depth lies inside the SST's own 90 % limits at only {value} of its AEPs (0.5 to 0.001, weighted on the "
         "normal-score axis) over the covered scales.", gage_fix, True),
    Rule("record-envelope", "conformance", "SST inside the record's sampling envelope", "record_envelope_share", "{:.0%}",
         "Only {value} of the record's annual maxima, over every graded scale, sit at an SST non-exceedance inside their order statistic's "
         "90 % Beta envelope, where a correct curve keeps about 90 %.", slope_fix, True),
    Rule("t-cap", "catalog", "Return-period cap", "t_cap_years", "{:,.0f} yr",
         "The catalog stops informing the basin curve at a return period of {value} (the return-period cap), so rarer depths are extrapolation.",
         _cap_fix, True),
    Rule("storm-rain", "conformance", "Storm rain per year", "storm_rain_percent", "{:.1f} %",
         "The SST delivers {value} more or less rain a year in storms deeper than 2 in than the record does.", rate_fix, informational=True),
    Rule("temperature", "conformance", "Temperature after storms", "temperature_difference_f", "{:.1f} °F",
         "Temperature in the weeks after storms deeper than 2 in is {value} off the record's.", season_fix),
    Rule("pet", "conformance", "Hamon PET after storms", "pet_difference_percent", "{:.1f} %",
         "Potential evapotranspiration after storms is {value} off the record's, which changes how wet the soils are before runoff (Hamon PET).",
         season_fix, informational=True),
    Rule("pet-dates", "conformance", "PET on the same dates", "same_date_pet_percent", "{:.1f} %",
         "On the same calendar dates, transposed temperature gives potential ET {value} off the basin's own, so the storms bring another climate's "
         "weather.", domain_fix),
    Rule("season", "conformance", "Storm season", "season_share_p", "p {:.3f}",
         "The record's storms deeper than 2 in fall in the seasons differently from the SST's shares ({value}, Pearson's X² over the record's "
         "count dispersion, the overall rate divided out).", season_fix, True),
    Rule("timing", "conformance", "Storm timing", "timing_difference", "{:.2f}",
         "Storms pack their rain into their wettest 24 hours differently from the record's (median share differs by {value}), which changes peak flows.",
         domain_fix),
    Rule("homogeneity", "catalog", "Domain homogeneity", "homogeneity_h1", "H1 {:.1f}",
         "Part of the transposition domain behaves differently from the rest ({value}, heterogeneity). This is a risk to read with the other checks, "
         "not a poor curve by itself.", domain_fix, informational=True),
    Rule("rain-per-inch", "conformance", "Rain per basin inch", "rain_per_inch_percent", "{:.1f} %",
         "Transposed storms spread a basin inch over the sub-basins {value} differently from the record's storms (spatial pattern).", grid_fix,
         informational=True),
    Rule("correlation", "conformance", "Intersite correlation length", "correlation_length_ratio", "×{:.2f}",
         "Transposed storms are broader or narrower than the record's by a factor of {value} (intersite correlation length).", domain_fix,
         informational=True),
    Rule("arf", "conformance", "Areal reduction", "arf_difference", "{:.2f}",
         "At a gage area the areal reduction factor differs from the record's by {value}, so storms are too broad or too narrow there.", domain_fix),
    Rule("arf-nureg", "conformance", "Areal reduction against NUREG/CR-7271", "arf_nureg_difference", "{:.2f}",
         "At the basin or a gage area the record's areal reduction factor differs from the NUREG/CR-7271 factor the screening analysis "
         "reduces with by up to {value}. Information only: the published table is a regional estimate, not this basin's record.", domain_fix,
         informational=True),
    Rule("grid-stability", "catalog", "Normal grid stability", "grid_spread_percent", "{:.1f} %",
         "Curves from normal grids fitted to the odd and to the even years differ by up to {value}, so the grid carries sampling noise.",
         _stability_fix),
    Rule("fixed-rate", "arrival", "Fixed rate against the calibration", "fixed_rate_ratio", "×{:.2f}",
         "The run's fixed storm rate is off the rate fitted to this catalog by a factor of {value}.", _fixed_rate_fix),
    Rule("anchors", "arrival", "Rate across anchors", "anchor_rate_ratio", "×{:.2f}",
         "The rate fitted at each anchor return period varies by a factor of {value}, so one rate does not fit every depth.", rate_fix,
         informational=True),
    Rule("rate-depth-shape", "arrival", "Rate and depth shape at the basin", "shape_null_p", "p {:.3f}",
         "At the record's own AEP 0.5, 0.2 and 0.1 depths the SST's exceedance differs from the record's more than draws of as many of the "
         "SST's own years allow ({value}), so the rate or the shape of the catalog's depths near the frequent end is off.", depth_fix, True),
    Rule("rate-methods", "arrival", "Calibrated rate against storm counts", "rate_method_ratio", "×{:.2f}",
         "The rate fitted to the annual maxima and the rate from counting storms differ by a factor of {value}.", rate_fix, informational=True),
    Rule("shape", "arrival", "Depth shape by scale", "shape_p", "p {:.3f}",
         "At some scale the catalog's depths do not match the record's storm counts ({value}, the depth-shape test's smallest p adjusted for "
         "the number of scales, Bonferroni–Holm).", rate_fix, True, informational=True),
    Rule("gev-line", "arrival", "Basin on the GEV line", "gev_share", "{:+.2f}",
         "The basin's SST annual maxima sit {value} of the way from the GEV line toward GLO (L-moment diagram), a sign the catalog is cut off "
         "inside the annual maxima.", depth_fix, informational=True),
    Rule("scales", "arrival", "One rate across scales", "scales_off_p", "p {:.3f}",
         "More scales' 90 % intervals on the rate ratio exclude the basin's rate than the one in ten that chance allows ({value}, binomial).",
         rate_fix, True, informational=True),
    Rule("dispersion", "arrival", "Storm clustering", "dispersion", "{:.2f}",
         "Large storms cluster in some years: the count dispersion is {value}, where independent (Poisson) years give 1.", dispersion_fix),
)
"""Every metric check, in report order."""


DISPERSION_LEVEL = 0.05
"""The level the record's count-dispersion test must reach before a large dispersion is flagged."""

NOT_INDEPENDENT = " (not independent: the SST is normalized to Atlas 14)"
"""Added to the Atlas 14 checks' titles when the run's normal grid is Atlas 14's."""


def _qualified(check: Check, metrics: dict[str, float]) -> Check:
    """Return a check with what its grade alone does not say: a dispersion that is not significant passes, and an Atlas 14 check of a run
    normalized to Atlas 14 is named as not independent."""
    if check.key == "dispersion" and check.status in (WARN, FAIL) and metrics.get("dispersion_p", 0.0) >= DISPERSION_LEVEL:
        return replace(check, status=PASS, fix="",
                       meaning=f"The count dispersion is not significant (p {metrics['dispersion_p']:.2f}), so the record's years are read as Poisson.")
    if check.key.startswith("atlas14-") and metrics.get("atlas14_normalized"):
        return replace(check, title=check.title + NOT_INDEPENDENT)
    return check


def evaluate(metrics: dict[str, float], recipe: SstRecipe, settings: CheckSettings | None = None) -> list[Check]:
    """Return every check of a run, with the fix of each flag.

    Parameters
    ----------
    metrics : dict
        The run's metric values; a metric that is absent gives ``na``.
    recipe : SstRecipe
        The run's recipe.
    settings : CheckSettings, optional
        The thresholds. Default the defaults.

    Returns
    -------
    list of Check
        The checks.
    """
    results = checks.evaluate(RULES, metrics, recipe, settings or CheckSettings(), OPTIONAL)
    results = [_qualified(check, metrics) for check in results]
    off ={"temperature", "pet", "pet-dates"} if recipe.temperature.mode == "none" else {"pet", "pet-dates"} if recipe.temperature.pet == "none" else set()
    results = [check for check in results if check.key not in off]
    if recipe.initial_conditions.mode == "per-event":
        results.append(Check("initial-conditions", "setup", "One state per synthetic year", FAIL, "per-event", "per-year expected",
                             "The run draws a new soil state for every storm (per-event), so a year's largest flood picks the wettest of many states "
                             "and the frequent end runs high.",
                             "Rerun with initial_conditions per-year."))
    if metrics.get("speckled_storms", 0) > 0:
        count = f"{metrics['speckled_storms']:.0f}"
        results.append(Check("data", "catalog", "Catalog data errors", WARN, f"{count} storm{'' if count == '1' else 's'}", "any speckled storm",
                             f"{count} storm{'s are' if count != '1' else ' is'} speckled with bad values throughout; this page corrects them, but a "
                             "routed run still reads the catalog as found.",
                             "Review the storm in the data QA/QC section, then apply the corrections before routing or leave the storm out of the catalog."))
    return results
