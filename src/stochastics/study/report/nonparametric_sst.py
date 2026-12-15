"""The Nonparametric SST Report of one storm-transposition run, as one HTML page, from a set of report tables.

The report answers one question for the run the user chose: does it reproduce the observed rainfall and meteorology? It reads top to bottom: setup and scorecard, how the
transposition domain was built (from ``domain_build.json``, when the tables folder holds one), catalog diagnostics (data QA/QC, depths and ceilings, homogeneity, effective
record length), arrival rate, statistical conformance (frequency against the record and Atlas 14, space, meteorology and season), method. ``nonparametric_sst_rules`` grades
each diagnostic pass, warn or fail, and every flag names a fix that reads the run's recipe. The page holds no study comparison and no basin fact of its own: basin facts come
from ``basin_setup.json`` beside the tables, the run's input files and the catalog's own record of its selection from ``run_inputs.json`` beside them, and everything else
from the tables.

**Run setup** lists every setting of the recipe in force (``stochastics.recipe.options.SstOptions.describe``), each with its value,
``(default)`` where it is the default, and ``routed runs only`` where the rainfall path behind this page does not read it, so no setting
reads as if it changed these numbers when it did not; then the basin inputs, the critical duration beside the catalog's block length, and
the QA/QC properties and check thresholds, each marked where it is not the default.

The template reads tables and does not make them. Any basin can use it once its tables meet the contract in the package documentation (``reference/recipes.md``), which names
each table, its columns and what it means; ``stochastics.study.sst_steps`` holds the recipe that produces them. ``curves.csv`` is required, and a table, row or season that is absent leaves its metric and
its section out. ``load`` is the data layer, reading the tables with no model run and no network. The same tables give a byte-identical page: inline SVG, one column at phone width,
web fonts with system fallbacks, and one script that marks the section in view, which the page works without.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from itertools import pairwise
from pathlib import Path

from stochastics.study import sst as sst_recipe
from stochastics.study.setup import BasinSetup
from stochastics.study.sst_study import CALIBRATION_ANCHORS, SUBBASIN_MEAN

from stochastics.study.report import basin_map
from stochastics.study.report import charts as R
from stochastics.study.report import nonparametric_sst_rules as F
from stochastics.study.report import page as P
from stochastics.study.report import pot_panels as U
from stochastics.study.report import tables as T
from stochastics.study.report.navigator import (
    NAV_STYLE,
    NavItem,
    navigator,
    with_navigator,
)
from stochastics.study.report.sst_gates import (
    GATE_SECTION,
    gate_checks,
    gates_table,
    read_gates,
)

__all__ = [
    "AEP_MAX", "AEP_MIN", "AEP_TICKS", "BASIN", "CONFORMANCE_AEPS", "DEPTH_CLASSES", "GRID_LABELS", "L_CURVES", "PARTS", "RATING_CHIPS", "SEASONS",
    "SCALE_INTERVAL_MISS", "STYLE", "TCAP_MARK_YEARS", "Rain", "band_kind", "build_report", "curve_method", "field_table", "frequency_chart", "graded_scales", "load",
    "null_check_p", "nureg_reason", "scales_binomial_p", "season_share_test",
    "metrics", "not_checked_reasons", "percent_at", "rate_kind", "rating_chip", "record_envelope", "record_error", "record_key", "record_label", "reference_agreement", "reference_errors", "aep_weights",
    "run_variant", "simulated_years",
]

BASIN = "BA"
"""The scale label of the basin average in the tables."""

GRID_LABELS = {"none": "no normalization", "atlas14-100": "Atlas 14 100-yr", "aorc-mean": "AORC mean", "aorc-2": "AORC 2-yr", "aorc-10": "AORC 10-yr"}
"""How the page names a normal grid."""

PARTS = (("setup", "Run setup"), ("catalog", "Catalog diagnostics"), ("arrival", "Arrival rate"), ("conformance", "Statistical conformance"), ("method", "Method and limits"))
"""The report's parts, in order: anchor and title."""

AEP_TICKS = (0.99, 0.9, 0.5, 0.1, 0.01, 0.001, 0.0001)
"""The labelled ticks of a frequency chart, RMC-BestFit's decades (``charts.aep_ticks``); its minor ticks are unlabelled."""

CONFORMANCE_AEPS = (0.1, 0.02, 0.01)
"""The AEPs the Conformance tables report: the record's reach, its edge, and past it."""

AEP_MAX = 0.99
"""The frequent end of a frequency chart."""

AEP_MIN = 1e-4
"""The rare end of a frequency chart."""

TCAP_MARK_YEARS = 1000.0
"""A frequency chart marks the weighted return-period cap only below this."""

SEASONS = (("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)), ("JJA", (6, 7, 8)), ("SON", (9, 10, 11)))
"""The seasons and their months."""

DEPTH_CLASSES = (2.0, 3.0)
"""The basin storm depths, in, the tables report at: storms, and large storms."""

GEV_T4 = (0.10701, 0.11090, 0.84838, -0.06669, 0.00567, -0.04208, 0.03763)
"""The polynomial tau-4 of tau-3 of the generalized extreme value law."""

L_CURVES = (("GEV", GEV_T4), ("GLO", (0.16667, 0.0, 0.83333)), ("GPA", (0.0, 0.20196, 0.95924, -0.20096, 0.04061)),
            ("GNO", (0.12282, 0.0, 0.77518, 0.0, 0.12279, 0.0, -0.13638, 0.0, 0.11368)),
            ("PE3", (0.12240, 0.0, 0.30115, 0.0, 0.95812, 0.0, -0.57488, 0.0, 0.19383)))
"""The polynomial tau-4 of tau-3 of each three-parameter law (Hosking and Wallis 1997, Table A.3)."""

_BAR_CAP = 3.0
"""The half-width of an error bar's cap on a frequency chart, in chart units; a cap stops at the frame."""

def _discordant_above(sites: int) -> float:
    """Return the Hosking-Wallis critical discordancy for ``sites`` sites (Table 3.1, ``stochastics.domain.grow.homogeneity``), 3 at 15 and more."""
    from stochastics.domain.grow.homogeneity import discordancy_critical

    return discordancy_critical(max(int(sites), 1))

_Z_ACCEPTED = 1.64
"""The |Z| below which Hosking and Wallis accept a distribution for a region, at the 90 % level."""

_EARTH_KM = 6371.0088
"""The Earth's mean radius, km, for the area of an outline the domain build does not state."""

_MAP_ASPECT = 1.25
"""The tallest a domain map is drawn, as height over width; a taller map is centred with room either side."""

_DEFAULT = "(default)"
"""The mark of a setting at its default."""

_ROUTED = "routed runs only"
"""The mark of a setting the rainfall path does not read."""

_PARAMETRIC_KEYS = frozenset(("sampling.design", "sampling.scope", "sampling.bins", "sampling.count", "sampling.seed",
                              "sampling.pattern_pairing", "sampling.pattern_neighbours"))
"""The settings the ``parametric`` study step reads, which a parametric recipe's page marks as read by this run."""

_LMOMENT_X = (-0.05, 0.45)
"""The L-skewness range a ratio diagram shows at least."""

_LMOMENT_Y = (0.0, 0.4)
"""The L-kurtosis range a ratio diagram shows at least."""

_STORMS = f"{DEPTH_CLASSES[0]:g} in"
"""The storm depth as the page writes it."""

_LARGE = f"{DEPTH_CLASSES[1]:g} in"
"""The large-storm depth as the page writes it."""

_RESULT_CHIPS = {"pass": "good", "corrected": "warn", "warning": "warn", "fail": "bad"}
"""The chip class of a QA/QC check's result."""

_RULE_TEXT = {"hard_limit": "Hourly depth above the hard limit", "isolated": "Hourly depth its neighbours do not support",
              "high_supported": "High hourly depth with neighbouring support", "speckled_storm": "Storm speckled throughout",
              "close_storms": "Storms closer than the separation", "dry_storm": "Storm with no real rain",
              "source_outside": "Source cell off the grid", "total_isolated": "Isolated storm total after repair",
              "record_spike": "Sub-basin hour its neighbours do not support"}
"""How the page names a QA/QC rule."""


@dataclass
class Rain:
    """The data layer: every table of ``sst/rainfall`` with the curves indexed, for one run.

    Parameters
    ----------
    tables : dict
        A table's name to its ``Table``.
    variant : str
        The run's measure, as the tables name it.
    label : str
        The run's name on the page.
    curves : dict
        (variant, law, scale) to the (AEP, depth) points of a frequency curve.
    bands : dict
        (variant, law, scale) to the (AEP, lower, upper) points of its 90 % range.
    por : dict
        A scale to the record's (Weibull AEP, depth) points.
    scales : dict
        A gage scale, and the basin, to its name on the page.
    subbasins : list of str
        The sub-basins.
    areas : dict
        A scale to its area, mi².
    checks : list of Check
        The run's checks.
    grids : dict
        The ``normal_grids.json`` document.
    qaqc : dict
        The ``qaqc_settings.json`` document.
    recipe : SstRecipe
        The run's recipe.
    law : str
        The run's storm law.
    setup : BasinSetup
        The basin's facts.
    settings : CheckSettings
        The thresholds.
    caps : dict
        A scale to its weighted return-period cap, years.
    map_data : dict
        The ``gis/map.json`` document; empty without one.
    anchors : dict
        (variant, law, scale, AEP) to the (SST, record) depths.
    duration_hours : float
        The storm duration; NaN without ``run_settings.csv``.
    atlas14 : dict
        A scale to the (AEP, mean, lower, upper) points of its reduced Atlas 14 curve.
    erl : dict
        The row of ``erl.csv``; empty without one.
    gage : dict, optional
        A scale to the (AEP, mean, lower, upper) points of its GHCN gage reference.
    domain_build : dict, optional
        The ``domain_build.json`` document: how the transposition domain was built and its tests; empty without one.
    inputs : dict, optional
        The ``run_inputs.json`` document: the run's input files and the catalog's record of its selection; empty without one.
    run_gates : dict, optional
        The runner's gates (``sst_gates.read_gates``): ``stopped_at`` and the graded rows; None for a run graded before gates existed.
    selection : dict, optional
        The ``catalog_selection.json`` document of a catalog the study built: its rule, storms, threshold, ladder reach and parity.
    threshold_choice : dict, optional
        The ``pot_threshold_choice.json`` document: the POT threshold chosen and why.
    """

    tables: dict[str, T.Table]
    variant: str
    label: str
    curves: dict[tuple[str, str, str], list[tuple[float, float]]]
    bands: dict[tuple[str, str, str], list[tuple[float, float, float]]]
    por: dict[str, list[tuple[float, float]]]
    scales: dict[str, str]
    subbasins: list[str]
    areas: dict[str, float]
    checks: list
    grids: dict
    qaqc: dict
    recipe: sst_recipe.SstRecipe
    law: str
    setup: BasinSetup
    settings: F.CheckSettings
    caps: dict[str, float]
    map_data: dict
    anchors: dict[tuple[str, str, str, float], tuple[float, float]]
    duration_hours: float
    atlas14: dict[str, list[tuple[float, float, float, float]]]
    erl: dict[str, str]
    gage: dict[str, list[tuple[float, float, float, float]]] = field(default_factory=dict)
    domain_build: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    run_gates: dict | None = None
    selection: dict = field(default_factory=dict)
    threshold_choice: dict = field(default_factory=dict)

    def rows(self, name: str) -> list[dict[str, str]]:
        """Return a table's rows.

        Parameters
        ----------
        name : str
            The table's name, without its extension.

        Returns
        -------
        list of dict
            The rows; none for a table that is absent.
        """
        return self.tables[name].rows if name in self.tables else []


def run_variant(recipe: sst_recipe.SstRecipe, available: set[str]) -> tuple[str, str]:
    """Return a recipe's measure and the grid it names.

    Parameters
    ----------
    recipe : SstRecipe
        The recipe.
    available : set of str
        The measures ``curves.csv`` holds.

    Returns
    -------
    tuple of str
        The measure and the grid; ``default`` takes the preferred grid when its measure exists.

    Raises
    ------
    FileNotFoundError
        If the tables hold no such measure.
    """
    suffix = f"-l{recipe.arrival_rate:g}" if recipe.arrival_rate else "-counted" if recipe.arrivals.rate == "counted" else ""
    grid = recipe.normal_grid.name
    if grid == "default":
        preferred = recipe.normal_grid.preferred
        grid = preferred if f"{preferred}-qc{suffix}" in available else sst_recipe.FALLBACK_GRID
    variant = ("source-qc" if grid == "none" else f"{grid}-qc") + suffix
    if variant not in available:
        raise FileNotFoundError(f"The report tables hold no measure {variant}: curves.csv holds {sorted(available)}.")
    return variant, grid


MET_TABLES = ("met_quantiles", "met_density", "met_monthly", "rain_volume")
"""The meteorology step's tables, one per measure."""


def _alias_meteorology(tables: dict[str, T.Table], variant: str, base: str, law: str) -> None:
    """Give a run on a set or counted rate the meteorology tables of its base measure, where the step wrote only those.

    Temperature and potential ET do not depend on the storm rate, so they are the base measure's. The SST's storm rain per year is the
    rate times a rate-free mean, so its rows are scaled by the run's rate over the base rate, read from ``rate_curves.csv`` at the basin
    (the same ratio at every depth). A table already written for the run is kept.
    """
    if variant == base:
        return
    rates = {}
    for row in tables["rate_curves"].rows if "rate_curves" in tables else []:
        if row["scale"] == BASIN and row["law"] == law and row["variant"] in (variant, base):
            rates.setdefault(row["depth_in"], {})[row["variant"]] = T.num(row["per_year"])
    ratios = [r[variant] / r[base] for r in rates.values() if r.get(base) and variant in r and math.isfinite(r[variant] / r[base])]
    ratio = statistics.median(ratios) if ratios else math.nan
    for name in MET_TABLES:
        own, source = f"{name}_{variant}", tables.get(f"{name}_{base}")
        if own in tables or source is None:
            continue
        if name != "rain_volume":
            tables[own] = T.Table(own, [*source.header, f"read from the base measure {base}: the storm rate does not enter it"], source.rows)
        elif math.isfinite(ratio):
            rows = [row if not row["source"].startswith("sst") else row | {key: f"{T.num(row[key]) * ratio:.6g}" for key in ("storms_per_year", "inches_per_year")}
                    for row in source.rows]
            tables[own] = T.Table(own, [*source.header, f"read from the base measure {base}, the SST rows scaled by this run's rate over its "
                                                         f"rate, {ratio:.4f} (rate_curves.csv at the basin)"], rows)


def _json_file(path: Path) -> dict:
    """Return a JSON document; an empty one for a file that is absent."""
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def _plotted(tables: dict[str, T.Table]) -> dict[str, list[tuple[float, float]]]:
    """Return the record's annual maxima of each scale at their Weibull positions."""
    values: dict[str, list[float]] = {}
    for row in tables["por_ams"].rows if "por_ams" in tables else []:
        values.setdefault(row["scale"], []).append(T.num(row["ams_in"]))
    plotted = {}
    for name, maxima in values.items():
        ordered = sorted(maxima, reverse=True)
        plotted[name] = [((i + 1) / (len(ordered) + 1), v) for i, v in enumerate(ordered)]
    return plotted


def load(data_dir: Path, recipe: sst_recipe.SstRecipe | None = None, setup: BasinSetup | None = None, settings: F.CheckSettings | None = None) -> Rain:
    """Read the tables of ``sst/rainfall`` for one run, and grade it.

    Parameters
    ----------
    data_dir : pathlib.Path
        The folder holding ``basin_setup.json``, ``sst/rainfall`` or ``rainfall`` and, optionally, ``gis/map.json``.
    recipe : SstRecipe, optional
        The run's recipe. Default the default recipe.
    setup : BasinSetup, optional
        The basin's facts. Default read from ``basin_setup.json``.
    settings : CheckSettings, optional
        The thresholds. Default the defaults.

    Returns
    -------
    Rain
        The run's data and checks.

    Raises
    ------
    FileNotFoundError
        If the tables hold no measure of the recipe.
    """
    recipe = recipe or sst_recipe.SstRecipe()
    setup = setup or BasinSetup.from_file(data_dir / "basin_setup.json")
    settings = settings or F.CheckSettings()
    folder = data_dir / "sst" / "rainfall"
    if not folder.exists():
        folder = data_dir / "rainfall"
    tables = {path.stem: T.read_table(path) for path in sorted(folder.glob("*.csv"))}

    def table(name: str) -> list[dict[str, str]]:
        return tables[name].rows if name in tables else []

    curves: dict = {}
    for row in table("curves"):
        curves.setdefault((row["variant"], row["law"], row["scale"]), []).append((T.num(row["aep"]), T.num(row["depth_in"])))
    bands: dict = {}
    for row in table("bands"):
        bands.setdefault((row["variant"], row["law"], row["scale"]), []).append((T.num(row["aep"]), T.num(row["lower_in"]), T.num(row["upper_in"])))
    atlas14: dict = {}
    for row in table("atlas14"):
        atlas14.setdefault(row["scale"], []).append((T.num(row["aep"]), T.num(row["mean_in"]), T.num(row["lower_in"]), T.num(row["upper_in"])))
    gage: dict = {}
    for row in table("gage_reference"):
        gage.setdefault(row["scale"], []).append((T.num(row["aep"]), T.num(row["mean_in"]), T.num(row["lower_in"]), T.num(row["upper_in"])))
    plotted = _plotted(tables)
    map_data = _json_file(data_dir / "gis" / "map.json")
    gage_names = {str(g["site"]): str(g["label"]) for g in map_data.get("gages", [])}
    scales, areas = {}, {}
    for row in table("scales"):
        scales[row["scale"]] = "Basin average" if row["scale"] == BASIN else gage_names.get(row["gage"], row["gage"])
        areas[row["scale"]] = areas.get(row["scale"], 0.0) + T.num(row["area_mi2"])
        areas[row["subbasin"]] = T.num(row["area_mi2"])
    basin_area = next((T.num(r["area_mi2"]) for r in table("summary") if r["scale"] == BASIN), None)
    if BASIN in areas and basin_area is not None:
        areas[BASIN] = basin_area  # the watershed's own area, not its sub-basins' sum
    subbasins = sorted(n for n in plotted if n in areas and n not in scales)
    variant, grid = run_variant(recipe, {row["variant"] for row in table("curves")})
    _alias_meteorology(tables, variant, "source-qc" if grid == "none" else f"{grid}-qc", recipe.storm_law)
    label = f"SST, {sst_recipe.grid_label(grid)}" + (f", fixed λ {recipe.arrival_rate:g}" if recipe.arrival_rate else ", counted λ" if recipe.arrivals.rate == "counted" else "")
    caps = {r["scale"]: T.num(r["t_cap_point_years"]) for r in table("tcap") if r["variant"] == variant and r["law"] == recipe.storm_law}
    anchors = {(r["variant"], r["law"], r["scale"], T.num(r["aep"])): (T.num(r["sst_in"]), T.num(r["por_in"])) for r in table("anchors")}
    durations = [T.num(r["duration_hours"]) for r in table("run_settings") if r["variant"] == variant and r["law"] == recipe.storm_law]
    data = Rain(tables, variant, label, curves, bands, plotted, scales, subbasins, areas, [],
                _json_file(folder / "normal_grids.json"), _json_file(folder / "qaqc_settings.json"),
                recipe, recipe.storm_law, setup, settings, caps, map_data, anchors, durations[0] if durations else math.nan, atlas14, table("erl")[0] if table("erl") else {}, gage,
                _json_file(folder / "domain_build.json"), _json_file(data_dir / "run_inputs.json"))
    data.run_gates = read_gates(data_dir)
    data.selection = _json_file(folder / "catalog_selection.json")
    data.threshold_choice = _json_file(folder / "pot_threshold_choice.json")
    data.checks = gate_checks(data.run_gates) + F.evaluate(metrics(data), recipe, settings)
    if curve_method(data) == "monte-carlo":
        data.label += ", Monte Carlo"
    return data


class _Missing(Exception):
    """A table, row or season a metric or a section needs is absent."""


_NO_KEY = object()


def _need(found, key=_NO_KEY):
    """Return ``found[key]``, or ``found`` when no key is given: the one access to what a table may not hold, which raises ``_Missing`` when it is absent or empty."""
    if key is _NO_KEY:
        if not found:
            raise _Missing
        return found
    try:
        return found[key]
    except (KeyError, IndexError):
        raise _Missing from None


def nureg_reason(data: Rain) -> str:
    """Return why ``arf_nureg.csv`` holds no comparison (its ``na:`` line), empty when it holds one or is absent.

    Parameters
    ----------
    data : Rain
        The run's tables.

    Returns
    -------
    str
        The reason.
    """
    table = data.tables.get("arf_nureg")
    return next((line[3:].strip() for line in (table.header if table else []) if line.startswith("na:")), "")


def _measure(out: dict[str, float], name: str, compute: Callable[[], float]) -> None:
    """Set one metric; what is missing, or a divisor of zero in the tables, leaves it out."""
    try:
        out[name] = compute()
    except (_Missing, ZeroDivisionError):
        pass


def _section(draw: Callable[..., str]) -> Callable[..., str]:
    """Return a section that is left out when what it needs is missing."""
    @wraps(draw)
    def guarded(data: Rain, *args) -> str:
        try:
            return draw(data, *args)
        except (_Missing, ZeroDivisionError):
            return ""

    return guarded


def _finite(values) -> list[float]:
    """Return the finite values, or raise ``_Missing`` when there are none."""
    return _need([v for v in values if math.isfinite(v)])


def _fold(value: float) -> float:
    """Return a ratio as a factor of at least 1."""
    return max(value, 1.0 / value)


def _median(values: list[float]) -> float:
    """Return the median of a list (the mean of the two middle values for an even count), or NaN for an empty one."""
    return statistics.median(values) if values else math.nan


def _div(top: float, bottom: float) -> float:
    """Return a ratio; NaN over zero."""
    return top / bottom if bottom else math.nan


def _cell(value: float, spec: str) -> str:
    """Format a table cell; a value that is missing is a dash."""
    return format(value, spec) if math.isfinite(value) else "–"


def percent_at(data: Rain, variant: str, law: str, scale: str, aep: float) -> float:
    """Return the SST's percent difference from the record at an anchor AEP.

    Parameters
    ----------
    data : Rain
        The run's data.
    variant : str
        The measure.
    law : str
        The storm law.
    scale : str
        The scale.
    aep : float
        The anchor AEP.

    Returns
    -------
    float
        The difference; NaN when the tables do not hold the anchor.
    """
    pair = data.anchors.get((variant, law, scale, aep))
    return 100.0 * (pair[0] / pair[1] - 1.0) if pair else math.nan


def field_table(data: Rain) -> dict:
    """Return the field test results from the header of ``gof.csv``.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    dict
        ``variant/law`` to its field test; empty without one.
    """
    table = data.tables.get("gof")
    if table is None:
        return {}
    text = T.header_value(table, "field")
    return json.loads(text) if text else {}


def _met_medians(data: Rain) -> dict[tuple[str, str, str], float]:
    """Return the median of each meteorologic statistic at the basin, by source, season and field."""
    out = {}
    for r in data.rows(f"met_quantiles_{data.variant}"):
        if r["region"] == BASIN and r["percent"] == "50":
            out[(r["source"], r["season"], r["field"])] = T.num(r["value"])
    return out


def _frequency_metrics(data: Rain, out: dict[str, float]) -> None:
    """Set the metrics of the frequency curves against the record."""
    variant, law, subs = data.variant, data.law, data.subbasins

    def percents(aep: float) -> list[float]:
        return sorted(_finite(percent_at(data, variant, law, n, aep) for n in subs))

    def spread() -> float:
        values = percents(0.5)
        return (values[int(0.9 * (len(values) - 1))] - values[int(0.1 * (len(values) - 1))]) / 2.0

    _measure(out, "frequency_slope_percent", lambda: max(_finite(abs(percent_at(data, variant, law, BASIN, a)) for a in (0.2, 0.1, 0.04))))
    _measure(out, "subbasin_bias_percent", lambda: max(abs(_median(percents(0.5))), abs(_median(percents(0.1)))))
    _measure(out, "subbasin_spread_percent", spread)
    _measure(out, "field_p", lambda: _need(_need(field_table(data), f"{variant}/{law}"), "field_p"))

    def inside() -> float:
        shares = _need([T.num(r["inside_band"]) for r in data.rows("gof") if r["variant"] == variant and r["law"] == law and r["scale"] in subs])
        return sum(shares) / len(shares)

    _measure(out, "inside_range", inside)
    _measure(out, "t_cap_years", lambda: _need(data.caps, BASIN))


def _meteorology_metrics(data: Rain, out: dict[str, float]) -> None:
    """Set the metrics of storm rain, temperature and ET, from the meteorology step's tables (temperature on)."""
    variant, law = data.variant, data.law
    volume = {(r["source"], T.num(r["depth_above_in"])): T.num(r["inches_per_year"]) for r in data.rows(f"rain_volume_{variant}")}
    depth = DEPTH_CLASSES[0]
    _measure(out, "storm_rain_percent", lambda: abs(100.0 * (_need(volume, (f"sst_{law}", depth)) / _need(volume, ("por", depth)) - 1.0)))
    median = _met_medians(data)
    _measure(out, "temperature_difference_f", lambda: abs(_need(median, (f"sst_deep_{law}", "All", "t7")) - _need(median, ("por_storms", "All", "t7"))))
    _measure(out, "pet_difference_percent", lambda: abs(100.0 * (_need(median, (f"sst_deep_{law}", "All", "pet28")) / _need(median, ("por_storms", "All", "pet28")) - 1.0)))
    def same_dates() -> float:
        # Each season's difference as a percent of the year's mean PET, so a small winter PET does not blow a small difference up.
        own = [_need(median, ("same_dates", season, "pet28")) for season, _ in SEASONS]
        moved = [_need(median, (f"sst_all_{law}", season, "pet28")) for season, _ in SEASONS]
        return max(abs(a - b) for a, b in zip(moved, own, strict=True)) / (sum(own) / len(own)) * 100.0

    _measure(out, "same_date_pet_percent", same_dates)


def _season_timing_metrics(data: Rain, out: dict[str, float]) -> None:
    """Set the metrics of storm season and timing, from tables every run writes, temperature or not."""
    variant, law = data.variant, data.law
    depth = DEPTH_CLASSES[0]
    season = {(r["variant"], T.num(r["depth_above_in"]), int(r["month"])): T.num(r["per_year"]) for r in data.rows("season") if r["law"] in ("", law)}

    def season_ratio() -> float:
        ratios = []
        for _, months in SEASONS:
            sst, por = (sum(season.get((v, depth, m), 0.0) for m in months) for v in (variant, "por"))
            if sst > 0 and por > 0:
                ratios.append(_fold(sst / por))
        return max(_need(ratios))

    _measure(out, "season_rate_ratio", season_ratio)
    _measure(out, "season_share_p", lambda: season_share_test(data)[1])
    timing = {r["source"]: T.num(r["peak_24h_share_p50"]) for r in data.rows("timing")}
    _measure(out, "timing_difference", lambda: abs(_need(timing, "catalog, median placement") - _need(timing, "por")))


def _structure_metrics(data: Rain, out: dict[str, float]) -> None:
    """Set the metrics of storm structure and the domain."""
    variant, law = data.variant, data.law
    _measure(out, "homogeneity_h1", lambda: max(T.num(r["h1"]) for r in _need(data.rows("homogeneity"))))
    structure: dict[tuple[str, str], dict[str, float]] = {}
    for r in data.rows("structure"):
        structure.setdefault((r["variant"], r["law"]), {})[r["subbasin"]] = T.num(r["ratio"])

    def rain_per_inch() -> float:
        por, own = _need(structure, ("por", "")), _need(structure, (variant, law))
        return math.sqrt(sum((100.0 * (_need(own, n) / por[n] - 1.0)) ** 2 for n in por) / len(por))

    _measure(out, "rain_per_inch_percent", rain_per_inch)
    fits = {(r["variant"], r["law"], r["kind"]): T.num(r["length_km"]) for r in data.rows("correlation_fits")}
    _measure(out, "correlation_length_ratio", lambda: _fold(_need(fits, (variant, law, "ams")) / _need(fits, ("por", "", "ams"))))
    arf = {(r["variant"], r["scale"]): T.num(r["arf"]) for r in data.rows("arf") if T.num(r["aep"]) == 0.5}
    gages = [s for s in data.scales if s != BASIN]
    _measure(out, "arf_difference", lambda: max(abs(_need(arf, (variant, s)) - _need(arf, ("por", s))) for s in _need(gages)))
    if "arf_nureg" in data.tables:
        shown = [abs(T.num(r["difference"])) for r in data.rows("arf_nureg") if r["scale"] in data.scales]
        out["arf_nureg_difference"] = max(shown) if shown and not nureg_reason(data) else math.nan
    for r in data.rows("grid_stability"):
        if variant.split("-qc")[0] == r["grid"]:
            # The spread is |odd - even| of two half-record grids: its variance is twice a half record's, four times the full record's,
            # so halving it reads the full record's noise.
            out["grid_spread_percent"] = T.num(r["curve_spread_max"]) / 2.0


def _arrival_metrics(data: Rain, out: dict[str, float]) -> None:
    """Set the metrics of the arrival rate and the catalog's data."""
    variant, law = data.variant, data.law
    rates = [T.num(r["lambda_t_per_year"]) for r in data.rows("lambda_anchors") if r["variant"] == variant and r["law"] == law and r["in_set"] == "True"]
    _measure(out, "anchor_rate_ratio", lambda: max(_need(rates)) / min(rates))
    scales = [r for r in data.rows("lambda_scales") if r["variant"] == variant and r["law"] == law]
    basin = next((r for r in scales if r["scale"] == BASIN), {})
    _measure(out, "rate_method_ratio", lambda: _fold(T.num(_need(basin, "g6")) / T.num(_need(basin, "mle"))))
    if data.recipe.arrival_rate:
        _measure(out, "fixed_rate_ratio", lambda: _fold(data.recipe.arrival_rate / T.num(_need(basin, "g6"))))
    _measure(out, "shape_p", lambda: _holm_minimum([T.num(r["shape_p"]) for r in scales]))
    _measure(out, "gev_share", lambda: _finite([basin_gev_share(data)])[0])
    _measure(out, "scales_off_rate", lambda: float(sum(T.num(r["ratio_p05"]) > 1.0 or T.num(r["ratio_p95"]) < 1.0 for r in _need(scales))))
    _measure(out, "scales_off_p", lambda: scales_binomial_p(scales))
    for r in data.rows("dispersion"):
        if r["scale"] == BASIN and T.num(r["depth_above_in"]) == DEPTH_CLASSES[1]:
            out["dispersion"] = T.num(r["dispersion"])
            out["dispersion_p"] = T.num(r["p"])
    for r in data.rows("qaqc_rules"):
        if r["rule"] == "speckled_storm":
            out["speckled_storms"] = T.num(r["identified"])
            break


SCALE_INTERVAL_MISS = 0.10
"""The chance a scale's 90 % rate-ratio interval excludes 1 when one rate fits every scale."""


def scales_binomial_p(scales: list[dict[str, str]]) -> float:
    """Return the binomial p of the scales whose 90 % rate-ratio interval excludes the basin's rate.

    The basin's own row (a ratio to itself) is no test. With one rate fitting every scale, each of K scales misses with chance
    ``SCALE_INTERVAL_MISS``, so the p is the chance of at least the counted misses in K draws. The scales share storms, so the binomial,
    which takes them as independent, is a screen and not an exact test.

    Parameters
    ----------
    scales : list of dict
        The ``lambda_scales.csv`` rows of the run's measure and law.

    Returns
    -------
    float
        The p. Raises ``_Missing`` when only the basin, or no scale, is present.
    """
    rows = _need([r for r in scales if r["scale"] != BASIN])
    k = len(rows)
    misses = sum(T.num(r["ratio_p05"]) > 1.0 or T.num(r["ratio_p95"]) < 1.0 for r in rows)
    q = SCALE_INTERVAL_MISS
    return sum(math.comb(k, j) * q**j * (1.0 - q) ** (k - j) for j in range(misses, k + 1))


def season_share_test(data: Rain) -> tuple[float, float]:
    """Return the season check's statistic and p: the record's seasonal storm counts against the SST's seasonal shares.

    The record's storms deeper than the first depth class, counted by season (``season.csv`` per year times the record's years), are
    compared with the counts the SST's seasonal shares give for the same total, so the overall rate, which the anchors set, is divided
    out. Pearson's X² is divided by the record's count dispersion at the basin (``dispersion.csv``, at least 1), since clustered years
    make counts vary more than Poisson, and read against χ² with one fewer degree of freedom than the seasons the SST visits.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    tuple of float
        (X² over the dispersion, its p); infinite and 0 when the record has storms in a season the SST never visits. Raises
        ``_Missing`` when the table or the record is missing, or the SST visits fewer than two seasons.
    """
    from pynumerics.distributions import ChiSquared

    depth = DEPTH_CLASSES[0]
    season = {(r["variant"], T.num(r["depth_above_in"]), int(r["month"])): T.num(r["per_year"]) for r in data.rows("season") if r["law"] in ("", data.law)}
    sst = [sum(season.get((data.variant, depth, m), 0.0) for m in months) for _, months in SEASONS]
    observed = [sum(season.get(("por", depth, m), 0.0) for m in months) * data.setup.record_years for _, months in SEASONS]
    total, rate = sum(observed), sum(sst)
    if not (total > 0 and rate > 0):
        raise _Missing
    if any(o > 0 and s <= 0 for o, s in zip(observed, sst, strict=True)):
        return math.inf, 0.0  # the record has storms in a season the SST never visits: the farthest the shares can be
    visited = [(o, s / rate * total) for o, s in zip(observed, sst, strict=True) if s > 0]
    if len(visited) < 2:
        raise _Missing
    dispersion = next((T.num(r["dispersion"]) for r in data.rows("dispersion") if r["scale"] == BASIN and T.num(r["depth_above_in"]) == depth), 1.0)
    scaled = sum((o - e) ** 2 / e for o, e in visited) / max(dispersion if math.isfinite(dispersion) else 1.0, 1.0)
    return scaled, 1.0 - ChiSquared(len(visited) - 1).cdf(scaled)


def null_check_p(data: Rain, check: str) -> float:
    """Return a check's family p from ``null_checks.csv`` for the run's measure and law.

    Parameters
    ----------
    data : Rain
        The run's data.
    check : str
        ``shape`` or ``subbasins``.

    Returns
    -------
    float
        The p. Raises ``_Missing`` when the table holds no row of the check.
    """
    rows = _need([r for r in data.rows("null_checks") if r["variant"] == data.variant and r["law"] == data.law and r["check"] == check])
    return T.num(rows[0]["p_family"])


def _null_metrics(data: Rain, out: dict[str, float]) -> None:
    """Set the metrics graded against draws of the record's years from the SST's own years."""
    _measure(out, "shape_null_p", lambda: null_check_p(data, "shape"))
    _measure(out, "subbasin_null_p", lambda: null_check_p(data, "subbasins"))
    if data.variant.startswith("atlas14"):
        out["atlas14_normalized"] = 1.0


def _holm_minimum(p_values: list[float]) -> float:
    """Return the Bonferroni–Holm adjusted smallest p of a family of tests, min(1, m p_min), the one Holm's step-down procedure compares
    with the level first; a non-finite p is no test and does not count toward m, and no finite p raises ``_Missing``."""
    finite = _need([p for p in p_values if math.isfinite(p)])
    return min(1.0, len(finite) * min(finite))


def graded_scales(data: Rain) -> list[str]:
    """Return every scale the conformance by scale grades: the basin, the gage scales and the sub-basins, each with an SST curve.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    list of str
        The scales, basin first, then gage scales and sub-basins largest first.
    """
    return [n for n in _gage_ordered(data) + _subbasins_by_area(data) if data.curves.get((data.variant, data.law, n))]


def reference_errors(data: Rain, reference: dict[str, list[tuple[float, float, float, float]]]) -> list[tuple[str, float, float, bool | None]]:
    """Return the SST's difference from a reference curve at each graded scale the reference has, at ``CONFORMANCE_AEPS``.

    Parameters
    ----------
    data : Rain
        The run's data.
    reference : dict
        A scale to its (AEP, mean, lower, upper) points: ``data.atlas14`` or ``data.gage``.

    Returns
    -------
    list of tuple
        (scale, AEP, percent, inside): the SST depth over the reference's mean, less one, in percent, and whether the reference's mean
        depth lies inside the SST's own 90 % limits, the band the page draws (None without them). A scale or AEP either curve lacks
        gives no entry. The test is made on every run type: on a naive Monte Carlo run the band is only the noise of the simulated
        years, and the check shows how little such a band covers.
    """
    out = []
    for name in graded_scales(data):
        points = reference.get(name)
        if not points:
            continue
        curve, limits, _ = _conformance_curves(data, name)
        for aep in CONFORMANCE_AEPS:
            depth, mean, lower, upper = _at(curve, aep), _at(points, aep), _at(limits, aep), _at(limits, aep, 2)
            if math.isfinite(depth) and math.isfinite(mean) and mean > 0:
                inside = lower <= mean <= upper if math.isfinite(lower) and math.isfinite(upper) else None
                out.append((name, aep, 100.0 * (depth / mean - 1.0), inside))
    return out


def aep_weights(aeps: list[float]) -> list[float]:
    """Return each AEP's weight, its span on the normal-score axis: half the gap to each neighbour, an end taking its one gap twice.

    Parameters
    ----------
    aeps : list of float
        The AEPs, any order.

    Returns
    -------
    list of float
        The weights, in the order given; equal spacing in normal score gives equal weights.
    """
    z = [R.z_of_aep(a) for a in aeps]
    order = sorted(range(len(z)), key=z.__getitem__)
    out = [0.0] * len(z)
    for rank, k in enumerate(order):
        left = z[k] - z[order[rank - 1]] if rank > 0 else None
        right = z[order[rank + 1]] - z[k] if rank + 1 < len(order) else None
        gaps = [g for g in (left, right) if g is not None]
        out[k] = sum(gaps) / 2.0 if len(gaps) == 2 else (gaps[0] if gaps else 1.0)
    return out


def reference_agreement(data: Rain, reference: dict[str, list[tuple[float, float, float, float]]]) -> tuple[float, float] | None:
    """Return the weighted shares of a reference's AEPs, over the graded scales, where its 90 % limits overlap the SST's and where its mean lies inside them.

    Every AEP the reference publishes is graded (Atlas 14 and the GHCN step give 0.5 to 0.001), each weighted by its span on the normal-score
    axis (``aep_weights``), so the rare end counts as much as the frequent. An AEP where the SST's band or the reference's limits are missing is
    left out.

    Parameters
    ----------
    data : Rain
        The run's data.
    reference : dict
        A scale to its (AEP, mean, lower, upper) points: ``data.atlas14`` or ``data.gage``.

    Returns
    -------
    tuple of float or None
        (overlap share, inside share), or None when no scale and AEP has both.
    """
    total = overlap = inside = 0.0
    for name in graded_scales(data):
        points = [p for p in reference.get(name, []) if all(math.isfinite(v) for v in p[:4])]
        if not points:
            continue
        _, limits, _ = _conformance_curves(data, name)
        for (aep, mean, lower, upper), weight in zip(points, aep_weights([p[0] for p in points]), strict=True):
            low, high = _at(limits, aep), _at(limits, aep, 2)
            if not (math.isfinite(low) and math.isfinite(high)):
                continue
            total += weight
            overlap += weight * (low <= upper and lower <= high)
            inside += weight * (low <= mean <= high)
    return None if total == 0.0 else (overlap / total, inside / total)


def _scale_metrics(data: Rain, out: dict[str, float]) -> None:
    """Set the metrics of every scale against Atlas 14, the GHCN gages and its own record."""
    for prefix, reference in (("atlas14", data.atlas14), ("ghcn", data.gage)):
        found = reference_errors(data, reference)
        if not found:
            continue
        sizes = [abs(percent) for _, _, percent, _ in found]
        out[f"{prefix}_median_percent"] = _median(sizes)
        out[f"{prefix}_worst_percent"] = max(sizes)
        agreement = reference_agreement(data, reference)
        if agreement is not None:
            out[f"{prefix}_overlap"], out[f"{prefix}_inside"] = agreement
    rated = [e for e in (record_error(data, n) for n in graded_scales(data)) if math.isfinite(e)]
    if rated:
        out["scales_poor_share"] = sum(basin_map.rating_class(e)[0] == "p" for e in rated) / len(rated)
    enveloped = [v for n in graded_scales(data) for v in record_envelope(data, n)]
    if enveloped:
        out["record_envelope_share"] = sum(enveloped) / len(enveloped)


def _aep_at_depth(curve: list[tuple[float, float]], depth: float) -> float:
    """Return a curve's AEP at a depth, the inverse of ``_at``: linear in log depth on the normal-probability axis; NaN outside the curve
    or where a bracketing depth is not positive."""
    ordered = sorted((p[1], R.z_of_aep(p[0])) for p in curve if p[1] > 0.0)
    if not (depth > 0.0):
        return math.nan
    for (v0, z0), (v1, z1) in pairwise(ordered):
        if v0 <= depth <= v1:
            share = (math.log(depth) - math.log(v0)) / (math.log(v1) - math.log(v0)) if v1 > v0 else 0.0
            return 1.0 - statistics.NormalDist().cdf(z0 + share * (z1 - z0))
    return math.nan


def record_envelope(data: Rain, scale: str) -> list[bool]:
    """Return whether the SST's non-exceedance at each record maximum lies inside its order statistic's 90 % envelope.

    Only the record maxima the SST curve spans are read.

    The i-th smallest of N annual maxima has a true non-exceedance probability distributed Beta(i, N + 1 − i), so under a correct curve
    F_SST(x₍ᵢ₎) falls between that Beta's 5 % and 95 % quantiles at about nine points in ten.

    Parameters
    ----------
    data : Rain
        The run's data.
    scale : str
        The scale.

    Returns
    -------
    list of bool
        One entry per record maximum inside the curve's range of depths, smallest first.
    """
    from pynumerics.distributions import Beta

    curve = data.curves.get((data.variant, data.law, scale), [])
    maxima = sorted(v for _, v in data.por.get(scale, []) if math.isfinite(v))
    count, out = len(maxima), []
    for i, x in enumerate(maxima, start=1):
        aep = _aep_at_depth(curve, x)
        if not math.isfinite(aep):
            continue
        order = Beta(i, count + 1 - i)
        out.append(order.inverse_cdf(0.05) <= 1.0 - aep <= order.inverse_cdf(0.95))
    return out


def metrics(data: Rain) -> dict[str, float]:
    """Return the run's values of the checks.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    dict
        A metric's name to its value; a table, row or season that is absent leaves its metric out.
    """
    out: dict[str, float] = {}
    _frequency_metrics(data, out)
    _scale_metrics(data, out)
    if data.recipe.temperature.mode != "none":
        _meteorology_metrics(data, out)
    _season_timing_metrics(data, out)
    _structure_metrics(data, out)
    _arrival_metrics(data, out)
    _null_metrics(data, out)
    return out


def _duration(data: Rain) -> str:
    """Return the duration every depth on the page is measured over, as an adjective: a storm's whole block, or the critical duration
    where the catalog's blocks are longer."""
    if not math.isfinite(data.duration_hours):
        return "storm"
    return f"{min(data.duration_hours, data.recipe.critical_duration_hours):g}-hour"


def _depth_axis(data: Rain) -> str:
    """Return the title of a depth axis."""
    text = f"{_duration(data)} depth (in)"
    return text[0].upper() + text[1:]


def _cell_name(data: Rain) -> str:
    """Return a catalog cell's name, with its size when the setup gives it."""
    return f"{data.setup.cell_km:g}-km cell" if data.setup.cell_km else "cell"


def _scales_by_area(data: Rain) -> list[str]:
    """Return the gage scales, largest first."""
    return sorted((s for s in data.scales if s != BASIN), key=lambda s: -data.areas[s])


def _subbasins_by_area(data: Rain) -> list[str]:
    """Return the sub-basins, largest first."""
    return sorted(data.subbasins, key=lambda s: -data.areas[s])


def _calibration_years(data: Rain) -> list[float]:
    """Return the return periods the rate is calibrated at."""
    return sorted({T.num(r["anchor_t_years"]) for r in data.rows("lambda_anchors")
                   if r["variant"] == data.variant and r["law"] == data.law and r["in_set"] == "True"})


def _calibration_text(data: Rain) -> str:
    """Return the return periods of the calibration, in words."""
    years = [f"{t:g}" for t in _calibration_years(data)]
    if not years:
        return "its anchor return periods"
    return "T = " + (f"{', '.join(years[:-1])} and {years[-1]}" if len(years) > 1 else years[0]) + " years"


def _order_statistics(data: Rain) -> str:
    """Return how many order statistics the calibration reads, in words."""
    count = len(_calibration_years(data))
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(count, str(count) if count else "several")


def _header_match(data: Rain, table: str, pattern: str) -> str:
    """Return the first group of a pattern in a table's provenance lines, or an empty string."""
    found = getattr(data, "tables", {}).get(table)  # a bare recipe holder, as a test may pass, has no tables
    match = next(filter(None, (re.search(pattern, line) for line in found.header)), None) if found else None
    return match.group(1) if match else ""


def record_label(data: Rain) -> str:
    """Return the record's name for legends.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    str
        The name.
    """
    return f"{data.setup.record} record"


def band_years(data: Rain) -> int:
    """Return the n of the SST's range: the effective record length, or the record's years without one.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    int
        The years.
    """
    if data.recipe.erl != "computed":
        return round(float(data.recipe.erl))
    value = T.num(data.erl["erl_years"]) if data.erl else math.nan
    return round(value) if math.isfinite(value) else data.setup.record_years


def record_key(data: Rain) -> str:
    """Return the legend entries of the record's positions and the order-statistic band.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    str
        The list items.
    """
    return (f'<li><svg viewBox="0 0 12 12" class="key"><circle class="m-obs" cx="6" cy="6" r="3"/></svg>{R.esc(data.setup.record)} {R.esc(data.setup.record_period)}, '
            'Weibull positions</li><li><svg viewBox="0 0 18 12" class="key wide"><rect class="band-os" x="1" y="2" '
            f'width="16" height="8"/></svg>SST 90 % range, {_band_text(data)}</li>')


LIMIT_NAMES = {"bootstrap": "complete-year bootstrap of the catalog", "jackknife": "circular delete-5 jackknife of the catalog (experimental)"}
"""How the legend names the catalog limits of ``uncertainty.method``."""


def curve_method(data: Rain) -> str:
    """Return how the run's curves were made: ``monte-carlo`` (the ranked annual maxima of simulated years) or ``exact``.

    Read from the ``curves.csv`` header, which states the method; a table without the line reads the recipe's ``sampling.design``.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    str
        ``monte-carlo`` or ``exact``.
    """
    line = _header_match(data, "curves", r"curve: (.*)")
    if line:
        return "monte-carlo" if "monte carlo" in line.lower() else "exact"
    return "monte-carlo" if data.recipe.sampling.design == "monte-carlo" else "exact"


def simulated_years(data: Rain) -> int:
    """Return the number of simulated years of a Monte Carlo run's curves, from the tables' header or else the recipe.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    int
        The years.
    """
    found = _header_match(data, "curves", r"of ([\d,]+) simulated") or _header_match(data, "bands", r"of the run's ([\d,]+) simulated")
    return int(found.replace(",", "")) if found else int(data.recipe.sampling.rainfall.years)


def band_kind(data: Rain) -> str:
    """Return what the SST's 90 % range is: Monte Carlo noise, a storm-rate or annual-Beta interval, or catalog limits.

    ``monte-carlo`` is the simulated years' sampling noise; ``bootstrap`` and ``jackknife`` are the catalog-limit methods.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    str
        The kind, read from the ``bands.csv`` header where it states one, else from the curve method and the recipe.
    """
    line = _header_match(data, "bands", r"band: (.*)")
    if "monte carlo" in line.lower() or (not line and curve_method(data) == "monte-carlo"):
        return "monte-carlo"
    return interval_name(data)


def rate_kind(data: Rain) -> str:
    """Return how the run's storm rate was set: ``fixed``, ``counted`` or ``calibrated``.

    Fixed by the recipe, counted from the record's storms, or calibrated to the basin's annual maxima.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    str
        The kind.
    """
    if data.recipe.arrival_rate:
        return "fixed"
    return "counted" if data.recipe.arrivals.rate == "counted" else "calibrated"


def _curve_sentence(data: Rain) -> str:
    """Return how the curves were made, in plain words."""
    if curve_method(data) == "monte-carlo":
        years = simulated_years(data)
        return (f"The curves are naive Monte Carlo: {years:,} years were simulated, each with a random (Poisson) number of storms placed at "
                "random over the domain, and each curve is the ranked largest depth of each simulated year. A curve stops near "
                f"AEP 1/{years + 1:,}, where the simulated years run out.")
    return ("The curves are exact: every pairing of a catalog storm with a place in the domain is counted with its weight, so nothing on "
            "a curve is simulated. A curve ends at the catalog's deepest pairing.")


def _rate_sentence(data: Rain) -> str:
    """Return how the storm rate was set, in plain words."""
    kind = rate_kind(data)
    if kind == "fixed":
        return (f"The storm rate is fixed by the recipe at {data.recipe.arrival_rate:g} storms a year; it is not fitted to the record, so the "
                "curves' level comes from that choice.")
    if kind == "counted":
        return (f"The storm rate is counted: the record's basin storms deeper than {_STORMS} a year, over the catalog's share of placements "
                "that deep. It is not fitted to the annual maxima, so agreement with them is a real test.")
    return (f"The storm rate is calibrated so the basin curve matches the record's annual maxima at {_calibration_text(data)}; agreement "
            "there is built in, so the test is in the slope and at the other scales.")


def _band_sentence(data: Rain) -> str:
    """Return what the shaded 90 % range means, in plain words: knowledge uncertainty, or for a Monte Carlo run its sampling noise alone."""
    kind = band_kind(data)
    record = f"{data.setup.record_years}-year {data.setup.record} record"
    if kind == "monte-carlo":
        years = simulated_years(data)
        return (f"The shaded 90 % range shows only the Monte Carlo sampling noise of the {years:,} simulated years: it narrows as more years "
                f"are simulated and widens only where the years run out. It is not the uncertainty that comes from the {record} or the "
                "effective record length, so it understates the curve's real uncertainty.")
    if kind in LIMIT_NAMES:
        return f"The shaded 90 % range is the catalog's own sampling uncertainty, from a {LIMIT_NAMES[kind]}."
    what = "the storm-rate interval" if kind == "storm-rate" else "the annual order-statistic range"
    return (f"The shaded 90 % range is what the catalog knows of the curve: {what} at an effective record of {band_years(data)} years. "
            f"It is narrower than the scatter of one {record}, so record points outside it are not a failure by themselves.")


def _lead(*paragraphs: str) -> str:
    """Return a section's plain-language opening: one or two short paragraphs that say what the section is for, how to read it and what
    this run shows; empty paragraphs are dropped."""
    return '<div class="lead">' + "".join(f"<p>{text}</p>" for text in paragraphs if text) + "</div>"


def _more(body: str, label: str = "Details") -> str:
    """Return expert detail folded under a summary line; empty for no detail."""
    return f'<details class="sub more"><summary>{R.esc(label)}</summary>{body}</details>' if body else ""


def _band_text(data: Rain) -> str:
    """Return what the SST range is: the order statistics of a record of n years, or the catalog limits the recipe names and their policies,
    or a Monte Carlo run's sampling noise."""
    if band_kind(data) == "monte-carlo":
        return f"Monte Carlo sampling noise of {simulated_years(data):,} simulated years (not the record's uncertainty)"
    method = data.recipe.uncertainty.method
    if method in LIMIT_NAMES:
        settings = data.recipe.uncertainty
        count_law = "refit" if settings.count_law_policy == "refit" else "shape held"
        weights = "refit" if settings.selection_weights_policy == "refit" else "held"
        return f"{LIMIT_NAMES[method]}; count law {count_law}, seasonal weights {weights} in each replicate"
    if interval_name(data) == "storm-rate":
        overlap = ", with the overlap curve" if data.recipe.uncertainty.overlap_policy else ""
        return f"storm-count rate interval, {_band_source(data)} {band_years(data)} years{overlap}"
    return f"{_band_source(data)} {band_years(data)} years"


def interval_name(data: Rain) -> str:
    """Return the interval the recipe's method names: ``storm-rate``, ``annual-beta`` (``order-statistics`` its earlier name), or the
    catalog limits' method.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    str
        The interval.
    """
    method = data.recipe.uncertainty.method
    return "annual-beta" if method in ("annual-beta", "order-statistics") else method


def _band_source(data: Rain) -> str:
    """Return what the range's n is: an effective record length, given or computed, or the record's years when none exists."""
    if data.recipe.erl != "computed":
        return "effective record"
    value = T.num(data.erl["erl_years"]) if data.erl else math.nan
    return "effective record" if math.isfinite(value) else "record"


def _legend(data: Rain) -> str:
    """Return the frequency charts' legend."""
    atlas14 = '<li><svg viewBox="0 0 12 12" class="key"><path class="err-a14" d="M6 1L6 11M3 1L9 1M3 11L9 11"/><circle class="pt-a14" cx="6" cy="6" r="2.4"/></svg>Atlas 14, averaged and reduced, with 90 % limits</li>'
    gage = '<li><svg viewBox="0 0 12 12" class="key"><path class="err-gage" d="M6 1L6 11M3 1L9 1M3 11L9 11"/><circle class="pt-gage" cx="6" cy="6" r="2.4"/></svg>GHCN gages, with 90 % limits</li>'
    return '<ul class="legend">' + R.key("src", data.label) + (atlas14 if data.atlas14 else "") + (gage if data.gage else "") + record_key(data) + "</ul>"


def _chip(data: Rain, value: float) -> str:
    """Return a chip for a percent difference from the record, at the run's limits."""
    return P.chip(value, limits=data.settings.percent_chip)


def _part(data: Rain, anchor: str, intro: str = "") -> str:
    """Return a part's heading, its introduction and its flags."""
    return P.part(data.checks, anchor, dict(PARTS)[anchor], intro, reasons=not_checked_reasons(data))


def _sst_limits(data: Rain, scale: str, law: str | None = None) -> list[tuple[float, float, float]]:
    """Return a curve's (AEP, lower, upper) limits, the one source of every SST limit on the page: one uncertainty driver."""
    return data.bands.get((data.variant, law or data.law, scale), [])


def frequency_chart(data: Rain, scale: str, label: str, *, law: str | None = None, lines: list | None = None, fills: list | None = None, bars: list | None = None,
                    marks: list | None = None) -> str:
    """Draw one scale's depth against AEP on the normal-probability axis, with the record's positions.

    Parameters
    ----------
    data : Rain
        The run's data.
    scale : str
        The scale.
    label : str
        The accessible label.
    law : str, optional
        The storm law of the curve and its band. Default the run's.
    lines : list of tuple, optional
        (css, [(AEP, depth)]) per curve. Default the run's curve.
    fills : list of tuple, optional
        (css, [(AEP, lower, upper)]) per shaded range. Default the run's SST limits.
    bars : list of tuple, optional
        (css, [(AEP, value, lower, upper)]) per set of points with error bars. Default none.
    marks : list of tuple, optional
        (css, [(AEP, depth)]) per set of points beside the record's. Default none.

    Returns
    -------
    str
        The SVG element; an empty frame with a message when the tables hold no value.
    """
    law = law or data.law
    lines = lines if lines is not None else [("src", data.curves.get((data.variant, law, scale), []))]
    fills = fills if fills is not None else [("band-os", _sst_limits(data, scale, law))]

    def inside(p: float, v: float) -> bool:
        return AEP_MIN <= p <= AEP_MAX and math.isfinite(v) and v > 0

    drawn = [(css, [(p, v) for p, v in pts if inside(p, v)]) for css, pts in lines]
    record = [(p, v) for p, v in data.por.get(scale, []) if inside(p, v)]
    areas = [(css, [(p, a, b) for p, a, b in sorted(band, reverse=True) if inside(p, a) and inside(p, b)]) for css, band in fills]
    whiskers = [(css, [(p, v, a, b) for p, v, a, b in sets if inside(p, a) and inside(p, b)]) for css, sets in bars or []]
    others = [(css, [(p, v) for p, v in pts if inside(p, v)]) for css, pts in marks or []]
    values = ([v for _, pts in drawn for _, v in pts] + [v for _, v in record] + [x for _, area in areas for _, a, b in area for x in (a, b)]
              + [x for _, sets in whiskers for _, v, a, b in sets for x in (v, a, b)] + [v for _, pts in others for _, v in pts])
    if not values:
        return R.empty_chart(label, "freq-rain", scale, "No values in the tables")
    xaxis = R.Axis(R.z_of_aep(AEP_MAX), R.z_of_aep(AEP_MIN), R.ML, R.W - R.MR, False)
    lo, hi = R.log_bounds(values)
    yaxis = R.Axis(lo, hi, R.H - R.MB, R.MT, True)
    yticks = [(v, R.compact(v) if text else "") for v, text in R.log_ticks(lo, hi)]
    xticks = R.aep_ticks(AEP_MIN, AEP_MAX)
    parts = R.frame(xaxis, yaxis, xticks, yticks, "Annual exceedance probability", _depth_axis(data), stagger=False)

    def xy(p: float, v: float) -> str:
        return f"{R.c(xaxis(R.z_of_aep(p)))} {R.c(yaxis(v))}"

    for css, area in areas:
        if len(area) >= 2:
            d = "M" + "L".join(xy(p, b) for p, _, b in area) + "L" + "L".join(xy(p, a) for p, a, _ in reversed(area)) + "Z"
            parts.append(f'<path class="{css}" d="{d}"/>')
    for css, pts in drawn:
        if len(pts) >= 2:
            parts.append(f'<path class="ln-{css}" fill="none" d="M' + "L".join(xy(p, v) for p, v in pts) + '"/>')
    parts.extend(R.marker("obs", xaxis(R.z_of_aep(p)), yaxis(v)) for p, v in record)
    parts.extend(f'<circle class="pt-{css}" cx="{R.c(xaxis(R.z_of_aep(p)))}" cy="{R.c(yaxis(v))}" r="2.4"/>' for css, pts in others for p, v in pts)
    for css, sets in whiskers:
        for p, v, a, b in sets:
            x = xaxis(R.z_of_aep(p)) + (_BAR_CAP + 1.0 if css == "gage" and len(whiskers) > 1 else 0.0)
            left, right = max(x - _BAR_CAP, R.ML), min(x + _BAR_CAP, R.W - R.MR)
            d = "".join(f"M{R.c(left)} {R.c(yaxis(end))}L{R.c(right)} {R.c(yaxis(end))}" for end in (a, b))
            parts.append(f'<path class="err-{css}" d="M{R.c(x)} {R.c(yaxis(a))}L{R.c(x)} {R.c(yaxis(b))}{d}"/><circle class="pt-{css}" cx="{R.c(x)}" cy="{R.c(yaxis(v))}" r="2.4"/>')
    ranged = any(css == "band-os" and area for css, area in areas)
    top = next((T.num(r["sst_max_in"]) for r in data.rows("summary") if r["variant"] == data.variant and r["law"] == law and r["scale"] == scale), math.nan)
    if ranged and lo <= top <= hi:
        y = yaxis(top)
        parts.append(f'<path class="ln-ref" fill="none" d="M{R.c(R.ML)} {R.c(y)}L{R.c(R.W - R.MR)} {R.c(y)}"/>'
                     f'<text class="tick" x="{R.c(R.ML + 6)}" y="{R.c(max(y - 4, R.MT + 10))}">Catalog maximum {top:.1f} in</text>')
    cap = data.caps.get(scale, math.inf)
    if (scale == BASIN or cap < TCAP_MARK_YEARS) and math.isfinite(cap) and AEP_MIN <= 1.0 / cap <= AEP_MAX:
        x = xaxis(R.z_of_aep(1.0 / cap))
        parts.append(f'<path class="ln-ref" fill="none" d="M{R.c(x)} {R.c(R.MT)}L{R.c(x)} {R.c(R.H - R.MB)}"/>'
                     f'<text class="tick" x="{R.c(x - 3)}" y="{R.c(R.MT + 22)}" text-anchor="end">T cap {cap:,.0f} yr</text>')
    return R.svg(parts, label, "freq-rain", scale)


def _scale_card(data: Rain, scale: str, title: str, sub: str) -> str:
    """Return one scale's frequency card: the SST, Atlas 14 and the record on one chart, with the differences from the record and Atlas 14's depths."""
    curve, limits, atlas14 = _conformance_curves(data, scale)
    gage = data.gage.get(scale, [])
    chart = frequency_chart(data, scale, _frequency_label(data, title), bars=([("a14", atlas14)] if atlas14 else []) + ([("gage", gage)] if gage else []))
    gof = {r["variant"]: r for r in data.rows("gof") if r["scale"] == scale and r["law"] == data.law}
    cells = "".join(f'<td class="n">{_chip(data, percent_at(data, data.variant, data.law, scale, a))}</td>' for a in (0.5, 0.1))
    p = T.num(gof[data.variant]["ad_p"]) if data.variant in gof else math.nan
    table = ('<div class="scroll"><table class="anchors"><thead><tr><th>Curve</th><th class="n">AEP 0.5</th>'
             f'<th class="n">AEP 0.1</th><th class="n">AD p</th></tr></thead><tbody><tr><th>{R.esc(data.label)}</th>{cells}<td class="n">{_cell(p, ".2f")}</td></tr></tbody></table></div>')
    if atlas14 or gage:
        heads = "".join(f'<th class="n">AEP {a:g}</th>' for a in CONFORMANCE_AEPS)
        sst = "".join(f'<td class="n">{_pair(_at(curve, a), _at(limits, a), _at(limits, a, 2))}</td>' for a in CONFORMANCE_AEPS)
        references = [(name, points) for name, points in (("Atlas 14, reduced", atlas14), ("GHCN gages", gage)) if points]
        rows = "".join(f"<tr><th>{name}</th>" + "".join(f'<td class="n">{_pair(_at(points, a), _at(points, a, 2), _at(points, a, 3))}</td>' for a in CONFORMANCE_AEPS) + "</tr>" for name, points in references)
        table += (f'<div class="scroll"><table class="anchors"><thead><tr><th>Depth, in</th>{heads}</tr></thead><tbody><tr><th>{R.esc(data.label)}</th>{sst}</tr>'
                  f"{rows}</tbody></table></div>")
    return (f'<article class="card" id="{R.slug(scale)}"><h3>{R.esc(title)}</h3><p class="sub">{R.esc(sub)}</p>'
            f"<figure>{chart}</figure>{table}</article>")


def _frequency_label(data: Rain, title: str) -> str:
    """Return the accessible label of a scale's frequency chart."""
    text = f"{_duration(data)} rainfall frequency at {title}"
    return text[0].upper() + text[1:]


_SUBBASIN_CHECKS = ("subbasin-bias", "subbasin-spread", "fit", "rain-per-inch", "correlation")
"""The checks that read the sub-basins."""

_MET_CHECKS = ("storm-rain",)
"""The checks graded with the meteorology step's rain-volume table, so only when temperature is on; storm season and timing read
tables every run writes."""


def not_checked_reasons(data: Rain) -> dict[str, str]:
    """Return why each check that could not be made was not made, in plain words, for the page's flags and scorecard.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    dict
        A check's key to the reason; a check not named reads that the run wrote no table for it.
    """
    reasons = {}
    if data.recipe.temperature.mode == "none":
        reasons |= dict.fromkeys(_MET_CHECKS, "graded only when temperature is on, and this run has temperature none")
    sources = {r["source"] for r in data.rows(f"met_quantiles_{data.variant}")}
    if sources and not sources & {"por_storms", "same_dates"}:
        reasons |= dict.fromkeys(("temperature", "pet", "pet-dates"), "the study names no observed record series (record_series), so the "
                                 "meteorology step computed the SST's side only")
    if not data.subbasins:
        reasons |= dict.fromkeys(_SUBBASIN_CHECKS, "the run has no sub-basins")
    if not [s for s in data.scales if s != BASIN]:
        reasons["arf"] = "the run has no gage contributing areas"
    if nureg_reason(data):
        reasons["arf-nureg"] = nureg_reason(data)
    return reasons


def _run_summary(data: Rain) -> str:
    """Return the plain-language summary of the page and of what this run did."""
    grid = data.variant.split("-qc")[0]
    grid_text = ("no normalization, so storms keep the depths they had where they fell" if grid == "source" else
                 f"each transposed storm is rescaled by the {R.esc(sst_recipe.grid_label(grid))} grid (normalization), so it takes the depth climate "
                 "of where it lands")
    law = ("storms are drawn toward the basin's own season (seasonal sampling)" if data.law == "seasonal" else
           "storms are drawn by how often they could reach the basin, with no regard to season (non-seasonal sampling)")
    temperature = ("temperature travels with each storm" if data.recipe.temperature.mode != "none" else "temperature is off, so no meteorology is compared")
    intro = ("This page asks whether the storm-transposition run reproduces what was observed. Stochastic storm transposition (SST) moves "
             "storms seen anywhere in a region (the transposition domain) onto this basin, many times over, to estimate how deep rare rainfall "
             f"can be. The page compares the run's rainfall-frequency curves with {_references(data)}, and checks the catalog, the storm rate, "
             "the storms' shape in space and their season. The banner gives the overall verdict and the scorecard lists every check, the most "
             "serious first, with what to do about it; each part below opens with a short summary, then its flags and charts, with expert "
             "detail folded under Details.")
    run = f"{_curve_sentence(data)} {_rate_sentence(data)} {_band_sentence(data)} Also, {grid_text}; {law}; {temperature}."
    return _lead(intro, run)


def _section_header(data: Rain) -> str:
    """Return the title block, the verdict, the page's plain-language summary, the run's settings and the scorecard."""
    counts = F.summary(data.checks)
    middle = _median([v for v in (percent_at(data, data.variant, data.law, n, 0.5) for n in data.subbasins) if math.isfinite(v)])
    median = f", median sub-basin {middle:+.1f} % at AEP 0.5" if math.isfinite(middle) else ""
    return (R.banner(*F.verdict(data.checks)) + f'<p class="eyebrow">{R.esc(data.setup.basin)}</p><h1>Nonparametric SST Report</h1>'
            f'<p class="lede">Does this storm-transposition run reproduce the observed rainfall and meteorology? {R.esc(data.label)} against the '
            f'{data.setup.record_years}-year {R.esc(data.setup.record)} record.</p>' + _run_summary(data)
            + _section_settings(data) +
            f'<div class="hero"><div><span class="big">{counts[F.FAIL]}</span><span>checks failed</span></div>'
            f'<div><span class="big">{counts[F.WARN]}</span><span>warnings</span></div>'
            f'<div><span class="big">{counts[F.PASS]}</span><span>checks passed{median}</span></div></div>' + P.scorecard(data.checks, not_checked_reasons(data)))


def _marked(value: str, default: bool = False, routed: bool = False, note: str = "") -> str:
    """Return a setting's value as markup with its marks: at its default, read by routed runs only, and any remark."""
    marks = [mark for mark, on in ((_DEFAULT, default), (_ROUTED, routed), (note, bool(note))) if on]
    return R.esc(value) + "".join(f" <small>{R.esc(mark)}</small>" for mark in marks)


def _options_table(title: str, groups: list[tuple[str, list[tuple[str, str]]]]) -> str:
    """Return one table of settings in titled groups; each row (name, value) as markup."""
    body = "".join(f'<tr><th colspan="2" class="group">{R.esc(section)}</th></tr>' + "".join(f'<tr><th>{name}</th><td class="n">{value}</td></tr>' for name, value in rows)
                   for section, rows in groups if rows)
    return f'<div class="scroll"><table class="anchors options"><thead><tr><th colspan="2">{R.esc(title)}</th></tr></thead><tbody>{body}</tbody></table></div>'


def _basin_inputs(data: Rain) -> list[tuple[str, str]]:
    """Return the basin inputs as rows: the watershed, the sub-basins and the field that labels them, and the domain's polygon."""
    inputs = data.inputs
    if not inputs:
        return []
    rows = [("Watershed", _marked(str(inputs["watershed"]), note="required"))]
    subbasins, field_name = inputs.get("subbasins"), inputs.get("subbasin_field")
    if subbasins is None:
        rows.append(("Sub-basins", _marked("None, the basin alone", default=True)))
    elif field_name is None:
        rows.append(("Sub-basins", _marked(f"{subbasins}, one GeoJSON file per sub-basin, named by its file")))
    else:
        rows += [("Sub-basins", _marked(str(subbasins))), ("Sub-basin field", _marked(f"each sub-basin is labelled by its {field_name}", default=field_name == "name"))]
    method = data.recipe.domain.method
    if method == "user":
        rows.append(("Domain polygon", _marked(str(inputs["domain"]))))
    else:
        built = inputs.get("domain_build") or {}
        qualification = built.get("qualification") or data.domain_build.get("qualification")
        label = ("SLAM" if method == "slam" else "GROW") + (f", {qualification}" if qualification else "")
        dropped = built.get("placements_dropped")
        note = f"; {dropped:,} of its placements dropped off the catalog's data" if dropped else ""
        rows.append(("Domain polygon", _marked(f"{inputs['domain']}, built by the domain step ({label}){note}")))
    return rows


def _refused_note(data: Rain, key: str) -> str:
    """Return the remark on a setting the rainfall path cannot run (``sst.refused_options``), which these curves therefore did not use;
    empty for any other."""
    return "not run: the rainfall path cannot run it yet" if key in sst_recipe.refused_options(data.recipe) else ""


def _recipe_groups(data: Rain) -> list[tuple[str, list[tuple[str, str]]]]:
    """Return every recipe setting in force, by section, marked at its default and where routed runs alone read it."""
    groups: dict[str, list[tuple[str, str]]] = {}
    selection = (data.inputs.get("catalog") or {}).get("selection", "")
    monte_carlo = curve_method(data) == "monte-carlo"
    parametric = data.recipe.sampling.design == "parametric" and "sampling.design" not in sst_recipe.refused_options(data.recipe)
    for row in data.recipe.describe():
        value, label, routed, note = row.value, row.label, row.path == "routed", row.note or _refused_note(data, row.key)
        if row.key == "catalog.selection" and data.recipe.catalog.selection is None and selection:
            value = f"As the catalog was built: {selection}"
        if monte_carlo and row.key == "sampling.design":
            routed, note = False, "these curves are its simulated years"
        elif parametric and row.key in _PARAMETRIC_KEYS:
            routed = False
            note = "the parametric curve, drawn beside the nonparametric one" if row.key == "sampling.design" else note
        elif monte_carlo and row.key == "sampling.rainfall.years":
            label = "Simulated years (the curves, their range and the annual-maximum correlation)"
        elif monte_carlo and (row.key.startswith("uncertainty.") or row.key == "sampling.rainfall.rate_resamples"):
            note = "not used by this run's range, which is the simulated years' own"
        groups.setdefault(row.section, []).append((R.esc(label), _marked(value, row.default, routed, note)))
    return list(groups.items())


def _properties(data: Rain) -> list[tuple[str, str]]:
    """Return the QA/QC properties and the check thresholds in force, each marked where it is the default."""
    from dataclasses import asdict

    from stochastics.study.sst_steps.qaqc import QaqcSettings

    rows = []
    found = (data.qaqc or {}).get("settings") or {}
    for name, value in asdict(QaqcSettings()).items():
        if name in found:
            rows.append((f"QA/QC {R.esc(name)}", _marked(f"{found[name]}", default=found[name] == value)))
    for name, value in asdict(F.CheckSettings()).items():
        stated = tuple(getattr(data.settings, name))
        rows.append((f"Check {R.esc(name)}", _marked(f"warn {stated[0]:g}, fail {stated[1]:g}", default=stated == tuple(value))))
    return rows


def _section_settings(data: Rain) -> str:
    """Return the run's settings: every setting of the run, marked at its default and where only routed runs read it, and what was calibrated."""
    recipe, law, variant = data.recipe, data.law, data.variant
    setting = next((r for r in data.rows("run_settings") if r["variant"] == variant and r["law"] == law), None)
    basin = next((r for r in data.rows("lambda_scales") if r["variant"] == variant and r["law"] == law and r["scale"] == BASIN), None)
    groups = [("Basin inputs", _basin_inputs(data)), *_recipe_groups(data)]
    properties = _properties(data)
    changed = [name for name, value in properties if _DEFAULT not in value]
    summary = ("QA/QC and checks", [("Properties and thresholds", _marked("all at their defaults" if not changed else f"{len(changed)} changed: "
                                                                          + ", ".join(re.sub(r"<[^>]+>", "", name) for name in changed)))])
    calibrated = []
    if setting:
        rate = T.num(setting["lambda_per_year"])
        used = "Rate used" if recipe.arrival_rate else "Rate (counted)" if recipe.arrivals.rate == "counted" else "Rate (calibrated)"
        calibrated.append((used, f"{rate:.1f} storms a year"))
    if basin:
        if recipe.arrival_rate or recipe.arrivals.rate == "counted":
            calibrated.append(("Rate calibration", f"{T.num(basin['g6']):.1f} storms a year <small>for comparison, not used</small>"))
        calibrated.append(("Rate from storm counts", f"{T.num(basin['mle']):.1f} [{T.num(basin['mle_p05']):.1f}, {T.num(basin['mle_p95']):.1f}]"))
    if setting:
        if law == "seasonal":
            calibrated.append(("Seasonal storm weight", f"{T.num(setting['weight_min']):.2f} to {T.num(setting['weight_max']):.2f}"))
        calibrated.append(("Catalog", f"{int(T.num(setting['storms'])):,} storms"))
        block, critical = T.num(setting["duration_hours"]), recipe.critical_duration_hours
        measured = "each storm's whole block" if block <= critical else f"each pair's deepest {critical:g}-hour window"
        calibrated.append(("Catalog block length", f"{block:g} hours"))
        calibrated.append(("Critical duration", f"{critical:g} hours, {measured}"))
        calibrated.append(("Placements", f"{int(T.num(setting['placements'])):,}"))
    if BASIN in data.caps:
        calibrated.append(("Basin T<sub>cap</sub>", f"{data.caps[BASIN]:,.0f} yr"))
    unused = " <small>not used by this run's range</small>" if band_kind(data) == "monte-carlo" else ""
    if recipe.erl != "computed":
        calibrated.append(("Effective record length", f"{band_years(data)} years <small>stated</small>{unused}"))
    elif data.erl:
        calibrated.append(("Effective record length", f"{band_years(data)} years{unused}"))
    if curve_method(data) == "monte-carlo":
        calibrated.append(("Curves", f"naive Monte Carlo, {simulated_years(data):,} simulated years"))
    basin_only = "" if data.subbasins else ('<p class="note">Basin average only: the study names no sub-basins, so the sub-basin and gage sections are left out, and the checks that need them or '
                                            "temperature read not available.</p>")
    temperature = ""
    if recipe.temperature.mode == "none":
        temperature = ('<p class="note">Temperature is off in this run (temperature none), so the meteorology step did not run: the temperature and PET checks are '
                       "left out and storm rain is not graded; storm season and storm timing are graded from tables every run writes.</p>")
    elif recipe.temperature.pet == "none":
        temperature = '<p class="note">PET is off in this run (temperature.pet none), so the meteorology step computed no PET and the PET checks are left out.</p>'
    every = (f'<details class="sub"><summary>Every QA/QC property and check threshold</summary>{P.settings_table("Properties and thresholds", properties)}</details>'
             if properties else "")
    return ('<h2 class="branch-title" id="setup">Run setup</h2>' + P.flags(data.checks, "setup", reasons=not_checked_reasons(data))
            + _lead("Everything needed to reproduce this run: the choices it was made with on the left, and what it derived from its data on "
                    f'the right. "{_DEFAULT}" marks a setting left at its default; "{_ROUTED}" marks one the rainfall path behind this page does '
                    "not read, so it did not change these numbers; any other small note says how this run used the setting.")
            + f'<div class="pair settings">{_options_table("User defined", [*groups, summary])}{P.settings_table("Calibrated and derived", calibrated)}</div>'
            + every + temperature + basin_only)


def _listed(items: list[str], last: str = "and") -> str:
    """Return items in words: ``a``, ``a and b``, ``a, b and c``."""
    return f"{', '.join(items[:-1])} {last} {items[-1]}" if len(items) > 1 else "".join(items)


def _polygons(geometry: dict | None) -> list[list[list[tuple[float, float]]]]:
    """Return a GeoJSON Polygon's or MultiPolygon's polygons, each its rings of (longitude, latitude) points with the outer ring first; none for another geometry."""
    if not geometry:
        return []
    kind, coordinates = geometry.get("type"), geometry.get("coordinates") or []
    polygons = [coordinates] if kind == "Polygon" else coordinates if kind == "MultiPolygon" else []
    return [[[(float(p[0]), float(p[1])) for p in ring] for ring in polygon] for polygon in polygons]


def _outline_km2(geometry: dict | None) -> float:
    """Return an outline's area on the sphere, km²: each outer ring less its holes (Chamberlain and Duquette 2007)."""
    total = 0.0
    for polygon in _polygons(geometry):
        for k, ring in enumerate(polygon):
            points = [(math.radians(x), math.radians(y)) for x, y in ring]
            twice = sum((points[(i + 1) % len(points)][0] - points[i - 1][0]) * math.sin(points[i][1]) for i in range(len(points)))
            area = abs(twice) * _EARTH_KM ** 2 / 2.0
            total += -area if k else area
    return total


def _domain_map(layers: list[tuple[str, dict | None, str]], label: str) -> str:
    """Draw outlines on one map fitted to their union, longitude scaled by the cosine of the middle latitude so areas look true.

    ``layers`` holds (class, GeoJSON geometry, title) per layer, in drawing order. A map taller than ``_MAP_ASPECT`` is centred with room either side.
    """
    shapes = [(css, [ring for polygon in _polygons(geometry) for ring in polygon], title) for css, geometry, title in layers]
    points = _need([p for _, rings, _ in shapes for ring in rings for p in ring])
    lats = [y for _, y in points]
    shrink = math.cos(math.radians((min(lats) + max(lats)) / 2.0))
    xs = [x * shrink for x, _ in points]
    room = max(0.0, (max(lats) - min(lats)) / _MAP_ASPECT - (max(xs) - min(xs))) / 2.0
    frame = R.MapFrame([[(min(xs) - room, min(lats)), (max(xs) + room, max(lats))]])
    parts = []
    for css, rings, title in shapes:
        d = R.ring_path(frame, [[(x * shrink, y) for x, y in ring] for ring in rings])
        if d:
            parts.append(f'<path class="{css}" fill-rule="evenodd" d="{d}"><title>{R.esc(title)}</title></path>')
    width = R.MAP_W - R.MAP_PAD_RIGHT + R.MAP_PAD  # no labels, so the right margin matches the left
    return (f'<svg class="chart" data-role="domain-map" viewBox="0 0 {R.c(width)} {R.c(frame.height)}" role="img" aria-label="{R.esc(label)}">'
            + "".join(parts) + "</svg>")


_SET_BY = {"wall": "Hard barrier", "ratio cap": "Normalization ratio cap", "tolerance: season": "Storm season", "tolerance: width": "Storm width",
           "tolerance: day_share": "One-day share", "tolerance: level": "Storm level", "tolerance: elevation": "Elevation", "H1 at the soft barrier": "Homogeneity test (H1), at the soft barrier",
           "unreachable": "Cut off from the basin", "H1": "Homogeneity test (H1)", "data edge": "Edge of the search grid", "no sites": "No placements"}
"""What set each direction's edge, as the edge table words it."""


def _barrier_words(barrier: dict) -> str:
    """Return a barrier's units in words: each layer's field and codes, and how it was opened for the basin."""
    parts = []
    for unit in barrier.get("units") or [barrier]:
        codes = _listed([R.esc(str(code)) for code in unit["codes"]], "or")
        opened = ""
        if unit.get("buffer_km") is not None:
            opened = (f", opened only where the basin crosses it (the basin's outline grown {float(unit['buffer_km']):g} km)" if unit.get("scope", "local") == "local"
                      else f", buffered by {float(unit['buffer_km']):g} km so that the basin's own outline lies inside it")
        parts.append(f"the units of <code>{R.esc(unit['layer'])}</code> whose <code>{R.esc(unit['field'])}</code> is {codes}{opened}")
    return "; ".join(parts)


def _h(value) -> str:
    """Return a homogeneity measure to two decimals, or a dash where it was not read."""
    return "–" if value is None else f"{float(value):.2f}"


def _transposition_grow(build: dict) -> str:
    """Return the domain section of a GROW record: the barriers, the similarity surface, the ladder of regions and each direction's edge."""
    basin, domain, settings = build["basin"], build["domain"], build["settings"]
    previous, barrier, soft = build.get("previous"), build.get("barrier"), build.get("soft_barrier")
    envelope, candidates = build.get("envelope") or {}, build["candidates"]
    area = float(domain["area_km2"])
    layers = []
    if envelope and int(envelope["placements"]) > int(domain["placements"]):
        layers.append(("dm-envelope", envelope["outline"], f"Envelope, {float(envelope['area_km2']):,.0f} km²"))
    layers.append(("dm-domain", domain["outline"], f"Transposition domain, {area:,.0f} km²"))
    if previous:
        layers.append(("dm-previous", previous["outline"], f"{previous['label']} domain (reference only), {float(previous['area_km2']):,.0f} km²"))
    if soft:
        layers.append(("dm-soft", soft["outline"], f"Soft barrier, {_outline_km2(soft['outline']):,.0f} km²"))
    if barrier:
        layers.append(("dm-barrier", barrier["outline"], f"Hard barrier, {_outline_km2(barrier['outline']):,.0f} km²"))
    layers.append(("dm-basin", basin["outline"], f"Basin, {float(basin['area_km2']):,.0f} km²"))
    caption = f"{basin.get('name') or 'The basin'} and its transposition domain"
    order = ("dm-basin", "dm-domain", "dm-envelope", "dm-previous", "dm-barrier", "dm-soft")
    legend = "".join(f'<li><svg viewBox="0 0 12 12" class="key"><rect class="{css}" x="1.5" y="1.5" width="9" height="9"/></svg>{R.esc(title)}</li>'
                     for css, _, title in sorted(layers, key=lambda layer: order.index(layer[0])))
    share = 100.0 * float(settings["share"])
    h_accept, h_envelope = float(settings["h_accept"]), float(settings["h_envelope"])
    normalized, cap = bool(settings["normalized"]), settings.get("ratio_cap")
    walls, similar = bool(settings.get("walls", True)), bool(settings.get("similarity", True))
    hard_text = ""
    if barrier and walls:
        hard_text = (f" A hard barrier is a wall: a placement with more than {share:g} % of its footprint across it is never a candidate, and the domain cannot "
                     f"grow through it. Here it is {_barrier_words(barrier)}; it is dashed on the map.")
    soft_text = ""
    if soft and similar:
        soft_text = (f" A soft barrier does not exclude a placement: one across it joins later than one inside it at the same distance, so the test reaches it "
                     f"last. Here it is {_barrier_words(soft)}.")
    read = (build.get("similarity") or {}).get("level")
    normal = build.get("normal_grid") or {}
    if read == "normal grid ratio":
        on = f"the {R.esc(normal['statistic'])}" if normal.get("statistic") else "the catalog's normal grid"
        level = (f"its normalization ratio (the basin's value of {on} over the placement's, by footprint) inside "
                 f"{1.0 / float(cap):.2f} to {float(cap):g}")
    elif read == "mean annual maximum":
        level = f"its mean annual maximum within {100.0 * (float(settings['tolerance_level']) - 1.0):g} % of the basin's (depths are not normalized)"
    else:
        level = "no limit on its level (the ratio cap is read only on a normal grid, and " + ("the cap is off)" if cap is None else "none was given)")
    surface_text = ("" if not similar else
                    " A placement inside the walls is a candidate when its storms are the basin's kind of storm, read on its own record and smoothed over "
                    f"{float(settings['smoothing_areas']):g} basin areas: the months its storms fall in within {100.0 * float(settings['tolerance_season']):g} % "
                    f"of the storms, its storm width within a factor of {float(settings['tolerance_width']):g}, the share of a storm's depth that falls in its wettest "
                    f"day within {100.0 * float(settings['tolerance_day_share']):g} points, and {level}.")
    record_years = int(build["years"][1]) - int(build["years"][0]) + 1
    intro = ("<p>The domain was grown outward from the basin over its placements, each the basin's outline moved to another spot on the grid."
             + hard_text + surface_text + soft_text +
             " Candidates join in order of their distance from the basin, a distance that is longer through placements less like the basin, so each region "
             "is connected, holds the basin and need not be centred on it. Regions of growing size along that order are tested with Hosking and Wallis's "
             f"heterogeneity measure H1 on the annual maxima of their sites, against {int(settings['homogeneity_simulations'])} simulated homogeneous regions "
             f"that carry the sites' correlation. The domain is the largest region with H1 below {h_accept:g}; the envelope is the largest with H1 below "
             f"{h_envelope:g}. The sites are the placements of a {float(settings['lattice_km']):g}-km lattice; each site's record is "
             f"{R.esc(build.get('series') or '')}, water years {build['years'][0]} to {build['years'][1]} ({record_years} years).</p>")
    beyond = candidates.get("beyond_tolerance") or {}
    names = {"season": "season", "width": "width", "day_share": "one-day share", "level": "ratio cap" if normalized else "level", "elevation": "elevation"}
    outside = _listed([f"{int(count):,} on {names.get(name, name)}" for name, count in beyond.items() if count])
    counts = (f"<p>Of {int(candidates['sites']):,} lattice sites, {int(candidates['within_walls']):,} lie inside the walls, {int(candidates['candidates']):,} of "
              f"those are candidates" + (f" (beyond a limit: {outside})" if outside else "") + f", and {int(candidates['reachable']):,} can be reached from "
              "the basin through candidates.</p>")
    rows = []
    for e in build["edges"]:
        km = "" if e["edge_km"] is None else f"{float(e['edge_km']):,.0f}"
        frontier = ", ".join(f"{_SET_BY.get(name, R.esc(name)).lower()} {int(count)}" for name, count in (e.get("frontier") or {}).items())
        rows.append(f"<tr><th>{R.esc(e['sector'])}</th><td>{_SET_BY.get(e['set_by'], R.esc(e['set_by']))}</td>"
                    f'<td class="n">{km}</td><td>{frontier}</td></tr>')
    edges = ('<div class="scroll"><table class="anchors"><thead><tr><th>Direction</th><th>Edge set by</th><th>Edge, km</th>'
             f'<th>Lattice sites along the edge, by what holds them out</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
    steps = []
    for rung in build.get("ladder") or []:
        verdict = ("not read" if rung.get("h1") is None else "accepted" if float(rung["h1"]) < h_accept
                   else "envelope" if float(rung["h1"]) < h_envelope else "refused")
        steps.append(f'<tr><th>{int(rung["sites"]):,}</th><td class="n">{100.0 * float(rung["share"]):.0f} %</td><td class="n">{int(rung["tested"])}</td>'
                     f'<td class="n">{_h(rung.get("h1"))}</td><td class="n">{_h(rung.get("h2"))}</td><td class="n">{_h(rung.get("h3"))}</td>'
                     f'<td class="n">{"" if rung.get("discordant") is None else int(rung["discordant"])}</td><td>{verdict}</td></tr>')
    ladder = ("" if not steps else
              "<p>Each region tested, from the largest. The test reads a thinned set of the region's sites, so that neighbouring sites are not counted "
              "as independent records:</p>"
              '<div class="scroll"><table class="anchors"><thead><tr><th>Sites in the region</th><th>Share of the reachable candidates</th><th>Sites tested</th>'
              f'<th>H1</th><th>H2</th><th>H3</th><th>Discordant</th><th>Result</th></tr></thead><tbody>{"".join(steps)}</tbody></table></div>')
    spill = build.get("spill") or {}
    spill_text = ""
    if spill:
        d = spill["domain"]
        storms = spill.get("storms") or {}
        spill_text = (f"<p>{float(d['across_percent']):.1f} % of the domain's area lies across the barrier ({float(d['across_km2']):,.0f} km²); placements carry on "
                      f"average {100.0 * float(d['mean_share']):.1f} % of their footprint across it, at most {100.0 * float(d['max_share']):.0f} %, and the farthest "
                      f"footprint cell lies {float(spill['largest_reach_km']):,.0f} km past it."
                      + (f" {int(storms['over_half']):,} of {int(storms['events']):,} storms at the domain's sites had more than half their rain across it." if storms else "")
                      + "</p>")
    parent = build.get("parent") or {}
    parent_text = ""
    if parent.get("growth"):
        low, high = parent.get("lower_90") or [None] * len(parent["growth"]), parent.get("upper_90") or [None] * len(parent["growth"])
        cells = "".join(f"<td>{g:.3f}" + (f" ({lo:.3f} to {hi:.3f})" if lo is not None and hi is not None else "") + "</td>"
                        for g, lo, hi in zip(parent["growth"], low, high, strict=True))
        heads = "".join(f"<th>AEP {a:g}</th>" for a in parent["aeps"])
        copula = parent.get("copula")
        if not copula or not parent.get("simulated_sites") or not parent.get("lower_90"):
            joined = ""
        elif copula == "none":
            joined = (f" The domain holds no second site {float(parent['spacing_km']):g} km (one basin side) from the basin's own, so the bounds are "
                      "simulated on that site alone: the accuracy of one footprint's record.")
        else:
            joined = (f" The bounds are simulated on {int(parent['simulated_sites'])} of those sites, {float(parent['spacing_km']):g} km apart so that "
                      "their footprints do not overlap, joined by "
                      + ("a Gaussian copula." if copula == "gaussian" else f"a t copula with {float(parent['freedom']):g} degrees of freedom."))
        parent_text = (f"<p>The regional growth factors on the domain's {int(parent['sites']):,} sites (quantile over the mean annual maximum), a "
                       f"{R.esc(parent.get('family') or 'GEV')} fitted to the regional L-moments, with 90 % bounds from simulated regions that carry the sites' "
                       f"dependence.{joined}</p>"
                       f'<div class="scroll"><table class="anchors"><thead><tr><th></th>{heads}</tr></thead><tbody><tr><th>Growth factor</th>{cells}</tr></tbody></table></div>')
    homogeneity = build.get("homogeneity")
    tests_text = ""
    if homogeneity:
        z = (homogeneity.get("z") or {}).get("GEV")
        tests_text = (f"<p>On {int(homogeneity['sites'])} of the domain's sites: H1 {_h(homogeneity.get('h1'))}, H2 {_h(homogeneity.get('h2'))}, "
                      f"H3 {_h(homogeneity.get('h3'))}" + ("" if z is None else f", Z of the GEV {float(z):+.2f}")
                      + f", {int(homogeneity['discordant'])} discordant. H1 decides the domain; H2, H3, Z and the discordancy are reported.</p>")
    read = build.get("selection") or {}
    if read.get("h1_selected") is not None:
        tests_text += (f"<p>H1 chose the domain, so the domain's own H1 is below {h_accept:g} by construction. Read against {int(read['worlds'])} simulated "
                       f"homogeneous worlds run through the same search, it is {_h(read['h1_selected'])} on the same scale (below 1 acceptably homogeneous, "
                       f"from 2 definitely heterogeneous). In those worlds the largest region is kept in {100.0 * float(read['whole_kept']):.0f} %, and the "
                       f"domain is no larger than this one in {100.0 * float(read['cut_p']):.0f} %.</p>")
    membership = build.get("membership")
    member_text = ""
    if membership:
        member_text = (f"<p>Rebuilt on {int(membership['subsamples'])} subsamples of {100.0 * float(settings['subsample']):g} % of the water years, "
                       f"{int(membership['always']):,} placements were kept every time and {int(membership['ever']):,} at least once; "
                       f"{int(membership['between_0.1_and_0.9']):,} were kept in between a tenth and nine tenths of them.</p>")
    versus = f", against {float(previous['area_km2']):,.0f} km² for {R.esc(previous['label'])}" if previous else ""
    accepted = ("" if domain.get("accepted", True) else
                f" No tested region read H1 below {h_accept:g}, so the domain is the basin's reference disc and is not shown homogeneous.")
    close = f"<p>The domain holds {int(domain['placements']):,} placements over {area:,.0f} km²{versus}.{accepted}</p>"
    lead = _lead("The transposition domain is the region whose storms may be moved onto the basin. This one was grown outward from the basin "
                 f"(GROW) and holds {int(domain['placements']):,} placements over {area:,.0f} km². The map shows the basin inside it. "
                 "In the table, each direction's edge is set by a hard barrier (terrain that changes storms), by a limit on how unlike the "
                 "basin's storms a place may be, or by the homogeneity test of the region's annual maxima.")
    return ('<h3 id="transposition-domain">Transposition domain</h3>' + lead
            + f'<ul class="legend">{legend}</ul><div class="pair"><figure><figcaption>{R.esc(caption)}</figcaption>{_domain_map(layers, caption)}</figure></div>'
            + edges + close + _more(intro + counts + ladder + spill_text + parent_text + tests_text + member_text, "Details: the growth rule and every region tested"))


@_section
def _section_transposition(data: Rain) -> str:
    """Return how the transposition domain was built: a map of the basin and its domain, the method in words, and each direction's edge.

    The record is the GROW record (``stochastics.domain.grow.build.record``, its ``edges`` by direction); a record without them, or one of an
    earlier major version, is left out.
    """
    build = _need(data.domain_build)
    if "edges" not in build or "ladder" not in build:
        raise _Missing
    try:
        return _transposition_grow(build)
    except KeyError as error:  # a key the contract names is absent: the section is left out, as for a missing table
        raise _Missing from error


@_section
def _section_basin(data: Rain) -> str:
    """Return the basin-average curve."""
    card = _scale_card(data, BASIN, "Basin average", f"{_need(data.areas, BASIN):,.0f} mi²")
    process = data.recipe.arrivals.process
    link = ("AEP = 1 − exp(−λ S(x))" if process == "poisson" else
            f"AEP = 1 − G(1 − S(x)), G the {process} count law of the record's storms at mean λ"
            + (", read through each pair's basin depth class" if process == "water-year-coupled" else ""))
    rate = {"fixed": f"the rate fixed by the recipe, {data.recipe.arrival_rate or 0:g} storms a year",
            "counted": "the counted rate (the record's storms over the catalog's share of placements that deep)",
            "calibrated": f"the rate calibrated to this basin's annual maxima at {_calibration_text(data)}"}[rate_kind(data)]
    survival = ("S is the exact survival of every (storm, placement) pair, from an FFT correlation of the storm's total field with the "
                "scale's kernel")
    if curve_method(data) == "monte-carlo":
        detail = (f"The exact law would be {link}, {survival}, and λ {rate}. This run instead simulates {simulated_years(data):,} years from that "
                  "law (a Poisson count of storms a year, each placed at random) and draws the Weibull quantiles of their annual maxima, so the "
                  "curve carries Monte Carlo noise and stops where the simulated years run out. Its range is the 90 % order-statistic range of "
                  "each quantile over those years.")
    else:
        detail = f"Each curve is {link}: {survival}, and λ is {rate}. Nothing on the curve is sampled."
    lead = _lead("This is the run's main result: how deep the basin-average rainfall gets at each annual exceedance probability (AEP; 0.01 is "
                 f"the 100-year depth). The line is the SST, the dots are the {data.setup.record_years} years of the record at their plotting "
                 "positions, and the shaded band is the SST's 90 % range. A good run follows the dots where they are dense (AEP 0.5 to 0.1) "
                 "without bending away from them. Below the chart are the percent difference from the record at AEP 0.5 and 0.1, the fit "
                 "test's p-value (AD p, from the Anderson-Darling test; below 0.1 is poor) and, where a reference exists, its depths beside "
                 "the SST's.",
                 f"{_curve_sentence(data)} {_rate_sentence(data)} {_band_sentence(data)}")
    return f'<h3 id="basin">Basin average</h3>{lead}' + _more(f"<p>{detail}</p>") + _legend(data) + card


PARENT_LABELS = {"user": "the stated parent", "regional": "the grown domain's regional growth curve", "catalog-poisson-gpd": "the catalog's Poisson-GPD parent"}
"""How the page names each parent kind."""


@_section
def _section_parent(data: Rain) -> str:
    """Return the parent distribution beside the basin's SST curve: drawn and tabled, never graded."""
    rows = _need(data.rows("parent"))
    kind = rows[0]["kind"]
    parent = sorted(((T.num(r["aep"]), T.num(r["depth_in"])) for r in rows), reverse=True)
    band = [(T.num(r["aep"]), T.num(r["lower_in"]), T.num(r["upper_in"])) for r in rows]
    sst = data.curves.get((data.variant, data.law, BASIN), [])
    name = PARENT_LABELS.get(kind, kind)
    chart = frequency_chart(data, BASIN, _frequency_label(data, f"the basin and {name}"), lines=[("src", sst), ("srcs", parent)],
                            fills=[("band-os", _sst_limits(data, BASIN))])
    legend = '<ul class="legend">' + R.key("src", f"{data.label}, nonparametric") + R.key("srcs", f"Parent: {name} ({kind})") + "</ul>"
    aeps = (0.5, *CONFORMANCE_AEPS)
    heads = "".join(f'<th class="n">AEP {a:g}</th>' for a in aeps)
    body = (_values_row(R.esc(data.label), [_at(sst, a) for a in aeps], ".2f") + _values_row(f"Parent ({R.esc(kind)})", [_at(parent, a) for a in aeps], ".2f")
            + _values_row("Parent, 5 %", [_at(band, a, 1) for a in aeps], ".2f") + _values_row("Parent, 95 %", [_at(band, a, 2) for a in aeps], ".2f"))
    table = f'<div class="scroll"><table class="anchors"><thead><tr><th>Depth, in</th>{heads}</tr></thead><tbody>{body}</tbody></table></div>'
    return (f'<h3 id="parent">Parent distribution</h3><p>For comparison only. The recipe names a parent, {R.esc(name)}: its annual law is drawn beside the '
            "nonparametric curve, with its own 90 % range of the effective record. It does not enter the SST curve, its rate or any "
            "check; every check reads the nonparametric curve.</p>" + legend + f"<figure>{chart}</figure>" + table)


@_section
def _section_parametric(data: Rain) -> str:
    """Return the parametric curve beside the basin's nonparametric curve, with every scale's depths: drawn and tabled, never graded."""
    rows = _need(data.rows("parametric_curves"))

    def curve(scale: str, column: str = "depth_in") -> list[tuple[float, float]]:
        return sorted(((T.num(r["aep"]), T.num(r[column])) for r in rows if r["scale"] == scale), reverse=True)

    parametric = _need(curve(BASIN))
    sst = data.curves.get((data.variant, data.law, BASIN), [])
    chart = frequency_chart(data, BASIN, _frequency_label(data, "the basin, nonparametric and parametric"),
                            lines=[("src", sst), ("srcs", parametric)], fills=[("band-os", _sst_limits(data, BASIN))])
    legend = ('<ul class="legend">' + R.key("src", f"{data.label}, nonparametric")
              + R.key("srcs", "Parametric: the pooled GPD on the catalog's patterns") + "</ul>")
    aeps = (0.5, *CONFORMANCE_AEPS)
    heads = "".join(f'<th class="n">AEP {a:g}</th>' for a in aeps)
    scales = [BASIN] + sorted({r["scale"] for r in rows} - {BASIN})
    body = _values_row(f"{R.esc(data.label)}, nonparametric", [_at(sst, a) for a in aeps], ".2f")
    for scale in scales:
        points = curve(scale)
        errors = curve(scale, "standard_error_in")
        body += _values_row(f"Parametric, {R.esc(scale)}", [_at(points, a) for a in aeps], ".2f")
        body += _values_row(f"Standard error, {R.esc(scale)}", [_at(errors, a) for a in aeps], ".3f")
    table = f'<div class="scroll"><table class="anchors"><thead><tr><th>Depth, in</th>{heads}</tr></thead><tbody>{body}</tbody></table></div>'
    line = next((h[len("curve: "):] for h in data.tables["parametric_curves"].header if h.startswith("curve: ")), "")
    return ('<h3 id="parametric">Parametric curve</h3>' "<p>The recipe sets sampling.design parametric. Its curve is the pooled parent's "
            "magnitudes on the catalog's patterns (" + R.esc(line) + "), read on the basin and every sub-basin with its Monte Carlo "
            "standard error. It is drawn beside the nonparametric curve for comparison; every check on this page reads the "
            "nonparametric curve.</p>" + legend + f"<figure>{chart}</figure>" + table)


@_section
def _section_litmus(data: Rain) -> str:
    """Return the litmus: the basin, measured on its own watershed, beside the sub-basins' area-weighted mean, for the SST and the record."""
    rows = [r for r in data.rows("litmus") if r["variant"] == data.variant and r["law"] == data.law]
    years = data.rows("por_litmus")
    if not rows or not years:
        return ""

    def curve(scale: str) -> list[tuple[float, float]]:
        return sorted(((T.num(r["aep"]), T.num(r["depth_in"])) for r in rows if r["scale"] == scale), reverse=True)

    direct, mean = curve(BASIN), curve(SUBBASIN_MEAN)
    ordered = sorted((T.num(r["subbasin_mean_in"]) for r in years), reverse=True)
    positions = [((i + 1) / (len(ordered) + 1), v) for i, v in enumerate(ordered)]
    ratios = [T.num(r["subbasin_mean_in"]) / T.num(r["basin_in"]) for r in years]
    chart = frequency_chart(data, BASIN, _frequency_label(data, "the basin and the sub-basins' mean"), lines=[("src", direct), ("srcs", mean)], fills=[],
                            marks=[("aom", positions)])
    legend = ('<ul class="legend">' + R.key("src", f"{data.label}, basin on its own watershed") + R.key("srcs", f"{data.label}, sub-basins' mean")
              + f'<li><svg viewBox="0 0 12 12" class="key"><circle class="m-obs" cx="6" cy="6" r="3"/></svg>{R.esc(data.setup.record)}, basin on its own watershed</li>'
              + R.key("aom", f"{data.setup.record}, sub-basins' mean", wide=False) + "</ul>")
    heads = "".join(f'<th class="n">AEP {a:g}</th>' for a in (0.5, *CONFORMANCE_AEPS))
    cells = "".join(f'<td class="n">{_cell(100.0 * (_at(mean, a) / _at(direct, a) - 1.0), "+.1f")}</td>' for a in (0.5, *CONFORMANCE_AEPS))
    table = (f'<div class="scroll"><table class="anchors"><thead><tr><th>Sub-basins\' mean over the basin, %</th>{heads}</tr></thead>'
             f"<tbody><tr><th>{R.esc(data.label)}</th>{cells}</tr></tbody></table></div>")
    return ('<h3 id="litmus">Basin and sub-basins\' mean</h3>'
            + _lead("This is a consistency picture, not a check. It sets the basin curve measured on the watershed itself beside the same "
                    "storms averaged over the sub-basins. The two lines should nearly coincide, and the table gives their percent difference; "
                    "a gap means the sub-basins do not tile the watershed exactly, not that the catalog is wrong.")
            + '<p>A litmus test, not a check. The catalog is built for the basin average, so the '
            "basin is measured on its own watershed, and every check reads it. Here the same storms and the same record are averaged over the "
            "sub-basins instead, weighted by area. The two agree where the sub-basins tile the watershed; a gap is the area they add or leave "
            "out, not a property of the catalog. Whether the basin's catalog carries to the sub-basins is tested by their own curves below. The "
            f"record's annual maxima as the sub-basins' mean run ×{sum(ratios) / len(ratios):.3f} of the basin's on average, from ×{min(ratios):.3f} to ×{max(ratios):.3f}.</p>"
            + legend + f"<figure>{chart}</figure>" + table)


def _gage_ordered(data: Rain) -> list[str]:
    """Return the basin, when the tables name it, and the gage scales, largest first."""
    return ([BASIN] if BASIN in data.scales else []) + _scales_by_area(data)


@_section
def _section_summary(data: Rain) -> str:
    """Return the maxima and ceilings table."""
    by = {r["scale"]: r for r in _need([r for r in data.rows("summary") if r["law"] == data.law and r["variant"] == data.variant])}

    def body(names: list[str]) -> str:
        lines = []
        for name in names:
            r = by.get(name)
            if r is None:
                continue
            ceiling = f'<td class="n">{R.fmt_fixed(T.num(r["sst_max_in"]), 1)}</td>'
            point = T.num(r["por_point_max_in"]) if r["por_point_max_in"] else math.nan
            point_cell = R.fmt_fixed(point, 1) if math.isfinite(point) else "–"
            lines.append(f'<tr><th>{R.esc(name.replace("_", " "))}<small>{T.num(r["area_mi2"]):,.0f} mi²</small></th>'
                         f'<td class="n">{R.fmt_fixed(T.num(r["por_max_in"]), 1)}<small>{r["por_max_year"]}</small></td>{ceiling}'
                         f'<td class="n">{point_cell}</td><td class="n">{R.fmt_fixed(T.num(r["sst_point_max_in"]), 1)}</td></tr>')
        return "".join(lines)

    head = (f'<thead><tr><th>Scale</th><th class="n">Record max (in)</th><th class="n">SST max, {R.esc(data.label)}</th>'
            '<th class="n">Point max, record</th><th class="n">Point max, SST</th></tr></thead>')
    subs = _subbasins_by_area(data)
    drawer = f'<details class="sub"><summary>All {len(subs)} sub-basins</summary><div class="scroll"><table>{head}<tbody>{body(subs)}</tbody></table></div></details>' if subs else ""
    return ('<h3 id="summary">Maximum depths and ceilings</h3>'
            + _lead("The table sets the deepest rainfall in the record beside the deepest the catalog can put on each area. An SST maximum "
                    "well above the record's is expected, since transposition brings in storms that missed the basin; one far above it, "
                    "especially at the point scale, is worth a look in the data QA/QC section. No SST curve goes deeper than its maximum.")
            + f'<p>The record maximum is the deepest annual maximum in {data.setup.record_years} years. '
            "The SST maximum is the catalog's deepest (storm, placement) pair at the scale. The point maximum is the deepest "
            f"{_duration(data)} depth on any {_cell_name(data)} in the scale.</p>"
            f'<div class="scroll"><table>{head}<tbody>{body(_gage_ordered(data))}</tbody></table></div>' + drawer + _tcap_table(data))


@_section
def _tcap_table(data: Rain) -> str:
    """Return the return-period caps of one cell, the gage scales and the basin."""
    by = {r["scale"]: r for r in _need([r for r in data.rows("tcap") if r["law"] == data.law and r["variant"] == data.variant])}
    names = sorted(by, key=lambda s: (-T.num(by[s]["area_mi2"]), s))
    body = []
    for name in names:
        r = by[name]
        label = f"One {_cell_name(data)}" if name == "Point" else data.scales.get(name, name)
        body.append(f'<tr><th>{R.esc(label)}</th><td class="n">{T.num(r["area_mi2"]):,.0f}</td><td class="n">{T.num(r["p_hit"]):.4f}</td>'
                    f'<td class="n">{T.num(r["t_cap_point_years"]):,.0f}</td><td class="n">{T.num(r["t_cap_weighted_years"]):,.0f}</td></tr>')
    return ("<h3>Return-period caps</h3><p>The return period past which this catalog no longer informs the curve; read rarer depths as "
            "extrapolation. Larger is better.</p><p>T<sub>cap</sub> marks where a catalog of this length stops informing the curve. The point cap is Y / p and the "
            "weighted cap is 1 / (λ p q<sub>max</sub>), with p the scale's area over the domain's. Sub-basins sit far past any AEP used here, so only the "
            f"large scales are listed. The basin chart always marks its pointwise cap; another scale's chart marks it only when it falls under {TCAP_MARK_YEARS:,.0f} years.</p>"
            '<div class="scroll"><table><thead><tr><th>Scale</th><th class="n">Area (mi²)</th><th class="n">p</th><th class="n">T<sub>cap</sub> point (yr)</th>'
            f'<th class="n">T<sub>cap</sub> weighted, {R.esc(data.label)} (yr)</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>')


@_section
def _section_gof(data: Rain) -> str:
    """Return the run's goodness of fit: the field test and each sub-basin's p-value against its area."""
    variant, law = data.variant, data.law
    field = _need(field_table(data), f"{variant}/{law}")
    rows = _need([r for r in data.rows("gof") if r["variant"] == variant and r["law"] == law and r["scale"] in data.subbasins])
    inside = sum(T.num(r["inside_band"]) for r in rows) / len(rows)
    worst = min(rows, key=lambda r: T.num(r["ad_p"]))
    sizes = [(math.log10(data.areas[r["scale"]]), T.num(r["ad_p"])) for r in rows]
    lo, hi, _ = R.linear_bounds([x for x, _ in sizes])
    chart = R.plot_chart([("ref", [(lo, 0.1), (hi, 0.1)])], "Fit p-value of each sub-basin by area", "fit", "log10 area (mi²)", "Anderson-Darling p",
                         points=[("src", sizes)], yrange=(0.0, 1.0))
    if band_kind(data) == "monte-carlo":
        why = (f"The range is the Monte Carlo sampling noise of {simulated_years(data):,} simulated years, not the uncertainty of the "
               f"{data.setup.record_years}-year record, so it is far narrower than one record's scatter and few record points are expected inside it.")
    elif band_kind(data) in LIMIT_NAMES:
        why = "The range is the catalog's own sampling limits, not the scatter of one record, so it is not a coverage test."
    else:
        why = (f"The range is the SST's at the regional effective record length, far narrower than the scatter of one {data.setup.record_years}-year "
               f"record, so 90 % of the record would fall inside it only if the effective record length were {data.setup.record_years} years.")
    exact = (" The test reads the exact distribution at the run's rate, which the simulated years sample." if curve_method(data) == "monte-carlo" else "")
    lead = _lead("This goodness-of-fit test asks whether each sub-basin's record looks like a sample from its SST curve, and whether more "
                 "sub-basins fail than chance allows. Each dot is one sub-basin's p-value; dots below the dashed line at 0.10 fail at that "
                 "level. A few failures are expected by chance, and a field p below 0.10 says there are too many.")
    return ('<h3 id="gof">Goodness of fit</h3>' + lead + _more('<p>If the SST is right, its CDF turns each sub-basin\'s annual maxima into uniform values. The Anderson-Darling distance from uniform is judged '
            "against draws of the SST's own synthetic years, the same years at every site, so the test carries the sites' dependence. The field test asks whether more sites fail than "
            f"that dependence allows.{exact}</p>")
            + '<div class="scroll"><table class="anchors"><tbody>'
            f'<tr><th>Sub-basins failing at 10 %</th><td class="n">{field["sites_below"]} of {field["sites"]}</td></tr>'
            f'<tr><th>Median failing by chance</th><td class="n">{field["null_median"]:.0f}</td></tr>'
            f'<tr><th>Field p</th><td class="n">{field["field_p"]:.2f}</td></tr>'
            f'<tr><th>Record inside the 90 % range <small>not graded</small></th><td class="n">{inside:.0%}</td></tr>'
            f'<tr><th>Weakest sub-basin</th><td class="n">{R.esc(worst["scale"].replace("_", " "))}, p {T.num(worst["ad_p"]):.2f}</td></tr>'
            f"</tbody></table></div><p class=\"note\">The share of the record inside the 90 % range is not graded. {why}</p>"
            f"<figure><figcaption>Fit p-value by sub-basin, dashed at 0.10</figcaption>{chart}</figure>")


def record_error(data: Rain, scale: str) -> float:
    """Return how far a scale's SST curve sits from its own record, as a percent.

    The mean log ratio of the curve to the record's order statistics at Weibull AEP 0.5 and rarer: the conformance measure of the
    period-of-record report. NaN without a record or a curve.

    Parameters
    ----------
    data : Rain
        The run's data.
    scale : str
        The scale.

    Returns
    -------
    float
        The percent error, positive where the SST runs deep.
    """
    curve = data.curves.get((data.variant, data.law, scale), [])
    logs = [math.log(depth / value) for p, value in data.por.get(scale, []) if p <= 0.5 and value > 0
            for depth in (_at(curve, p),) if math.isfinite(depth) and depth > 0]
    return 100.0 * (math.exp(statistics.fmean(logs)) - 1.0) if logs else math.nan


_SELECTION_RULES = {"top": "the top storms by overall rank of the stormhub-style ranking", "pot": "every storm group whose deepest basin depth over the domain reaches the threshold"}
"""How each selection keeps storms, in words."""


def _number(value) -> float:
    """Return a JSON document's value as a float: a number as it is, text read as a table cell, NaN for anything else."""
    if isinstance(value, bool):
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)
    return T.num(value) if isinstance(value, str) else math.nan


def _section_selection(data: Rain) -> str:
    """Return how the catalog was built and the runner's gates: the rule, its numbers, the threshold diagnostics, the ladder, the parity and every gate."""
    chosen, gates = data.selection, (data.run_gates or {}).get("gates", [])
    if not chosen and not gates:
        return ""
    parts = []
    rule = str(chosen.get("selection", ""))
    how = {"top": ("The catalog keeps a fixed number of the largest storms a year (top-N, the stormhub-style ranking), so its shallowest storm "
                   "depends on that number rather than on a depth."),
           "pot": ("The catalog keeps every storm group whose deepest basin depth over the domain reaches a threshold (peaks over threshold); the "
                   "threshold diagnostics below show why that threshold was chosen.")}.get(rule, "The catalog was supplied as built; its own record of its selection is in Run setup.")
    parts.append(_lead("This part records how the storm catalog was chosen and the checks (gates) the runner made before the work that "
                       "depends on them. A gate that fails stops the run at that step, so a finished page means every gate passed or only "
                       "warned." + (f" {how}" if chosen else "")))
    if chosen:
        facts = [("Catalog", R.esc(str(chosen.get("label", chosen.get("method", ""))))),
                 ("Storms kept", R.esc(_SELECTION_RULES.get(str(chosen.get("selection")), str(chosen.get("selection", ""))))),
                 ("Storms", f"{int(chosen.get('storms', 0)):,}, {_number(chosen.get('storms_per_year')):.1f} a record year")]
        if chosen.get("u_in") is not None:
            facts.append(("Threshold u", f"{_number(chosen['u_in']):g} in on the normal grid"))
        if chosen.get("ladder_reach_pairs_per_year") is not None:
            facts.append(("Complete down to", f"{_number(chosen['ladder_reach_pairs_per_year']):g} placed pairs a year (GPA ladder)"))
        if chosen.get("parity_share") is not None:
            facts.append(("Stormhub parity", f"{100 * _number(chosen['parity_share']):.1f} % of the stormhub build's top storms"))
        parts.append('<div class="scroll"><table class="summary"><tbody>' + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in facts) + "</tbody></table></div>")
    threshold = data.rows("pot_threshold")
    if threshold:
        choice = data.threshold_choice
        parts.append("<h4>Threshold diagnostics</h4><p>The threshold is the lowest line whose GPD shape and modified scale sit inside the 90 % bands "
                     "of every higher line, with the block score test's p at least 0.05." + (f" {R.esc(choice['reason'])}" if choice.get("reason") else "") + "</p>"
                     + U.threshold_panels(threshold) + U.poisson_table(data.rows("pot_sites")))
    if data.rows("gpa_ladder"):
        parts.append("<h4>Completeness</h4>" + U.ladder_table(data.rows("gpa_ladder"), {"catalog": "This catalog"}))
    if gates:
        parts.append("<h4>Run gates</h4><p>Checks the run made before the work that depends on them; a failed gate stops the run there. A flagged gate's "
                     "next step is under its finding.</p>" + gates_table(gates))
    return f'<h3 id="{GATE_SECTION}">Catalog selection</h3>' + "".join(parts)


@_section
def _section_scales(data: Rain) -> str:
    """Return every gage area's and sub-basin's card, in the navigator: two at a time, a list to jump with, and a strip of rated bars."""
    gages = [NavItem("Gage contributing areas", R.slug(s), data.scales[s], record_error(data, s),
                     _scale_card(data, s, data.scales[s], f"{s.replace('_', ' ')}, {data.areas[s]:,.0f} mi²")) for s in _scales_by_area(data)]
    subs = [NavItem("Sub-basins", R.slug(s), s.replace("_", " "), record_error(data, s),
                    _scale_card(data, s, s.replace("_", " "), f"{data.areas[s]:,.1f} mi²")) for s in _subbasins_by_area(data)]
    items = _need(gages + subs)
    groups = " and ".join(name for name, part in (("gage contributing areas", gages), ("sub-basins", subs)) if part)
    lead = _lead("These cards are the out-of-sample test. The catalog was built and its rate set for the basin, so a good run should also "
                 "follow the record of each smaller area inside it. Each card reads like the basin's, and the coloured strip ranks every area "
                 f"by how far its curve sits from its own record. {_band_sentence(data)}")
    return (f'<h3 id="scales">{groups[0].upper() + groups[1:]}</h3>{lead}<p>Two scales at a time, largest first within each group. Step with the arrows, '
            "jump with the list, or pick a bar in the strip, where each bar is one scale coloured by how far its SST curve sits from its own "
            "record at AEP 0.5 and rarer. Each scale reads the same transposed storms the SST routes: the basin's placements, not its own.</p>"
            + _legend(data) + navigator(items, label=groups))


def _at(points: list[tuple], aep: float, column: int = 1) -> float:
    """Return a curve's value at an AEP, linear in log depth on the normal-probability axis; NaN outside the curve or where a bracketing value is not positive."""
    ordered = sorted((R.z_of_aep(p[0]), p[column]) for p in points)
    z = R.z_of_aep(aep)
    for (z0, v0), (z1, v1) in pairwise(ordered):
        if z0 <= z <= z1:
            if not (v0 > 0.0 and v1 > 0.0):
                return math.nan
            share = (z - z0) / (z1 - z0) if z1 > z0 else 0.0
            return math.exp(math.log(v0) + share * (math.log(v1) - math.log(v0)))
    return math.nan


def _conformance_curves(data: Rain, scale: str) -> tuple[list, list, list]:
    """Return a scale's SST curve, its limits and its Atlas 14 points, for the run."""
    key = (data.variant, data.law, scale)
    return data.curves.get(key, []), _sst_limits(data, scale), data.atlas14.get(scale, [])


def _overlap(data: Rain, scale: str, aep: float) -> bool | None:
    """Return whether the SST's limits and Atlas 14's overlap at an AEP; None when either is missing."""
    _, limits, atlas14 = _conformance_curves(data, scale)
    lower, upper = _at(limits, aep), _at(limits, aep, 2)
    below, above = _at(atlas14, aep, 2), _at(atlas14, aep, 3)
    if not all(math.isfinite(v) for v in (lower, upper, below, above)):
        return None
    return lower <= above and below <= upper


def _pair(mean: float, lower: float, upper: float) -> str:
    """Return a depth with its limits."""
    return f"{_cell(mean, '.1f')}<small>{_cell(lower, '.1f')} to {_cell(upper, '.1f')}</small>"


@_section
def _section_conformance_summary(data: Rain) -> str:
    """Return the share of scales whose limits overlap, and the depths of the basin and gages at the report's AEPs."""
    names = _need([n for n in _gage_ordered(data) + _subbasins_by_area(data) if n in data.atlas14])
    lines = []
    for aep in CONFORMANCE_AEPS:
        found = [v for v in (_overlap(data, n, aep) for n in names) if v is not None]
        lines.append(f'<tr><th>AEP {aep:g}</th><td class="n">{sum(found)} of {len(found)}</td></tr>')

    def body(chosen: list[str]) -> str:
        out = []
        for name in chosen:
            curve, _, atlas14 = _conformance_curves(data, name)
            cells = "".join(f'<td class="n">{_cell(_div(_at(curve, a), _at(atlas14, a)), ".2f")}</td>' for a in CONFORMANCE_AEPS)
            out.append(f'<tr><th>{R.esc(data.scales.get(name, name.replace("_", " ")))}<small>{data.areas[name]:,.0f} mi²</small></th>{cells}</tr>')
        return "".join(out)

    head = "<thead><tr><th>Scale</th>" + "".join(f'<th class="n">AEP {a:g}</th>' for a in CONFORMANCE_AEPS) + "</tr></thead>"
    gages = [n for n in _gage_ordered(data) if n in data.atlas14]
    subs = [n for n in _subbasins_by_area(data) if n in data.atlas14]
    drawer = f'<details class="sub"><summary>All {len(subs)} sub-basins</summary><div class="scroll"><table>{head}<tbody>{body(subs)}</tbody></table></div></details>' if subs else ""
    return ('<h3 id="conformance-summary">Agreement by scale</h3>'
            + _lead("This compares the SST with Atlas 14, NOAA's published rainfall-frequency estimates, area by area. A ratio near 1.00 "
                    "means the two give the same depth, and above 1 the SST is deeper. Overlapping 90 % ranges mean the two do not clearly "
                    "disagree; the ranges answer different questions, so this is a comparison, not a check.")
            + '<p>How many scales have SST and Atlas 14 limits that overlap:</p>'
            f'<div class="scroll"><table class="anchors"><tbody>{"".join(lines)}</tbody></table></div>'
            f'<p>The SST depth over the reduced Atlas 14 depth:</p><div class="scroll"><table>{head}<tbody>{body(gages)}</tbody></table></div>' + drawer)


RATING_CHIPS = {"e": "good", "g": "good", "f": "warn", "p": "bad", "n": "none"}
"""The chip state of each rating class of the basin map."""


def rating_chip(value: float) -> str:
    """Return a percent difference as a chip with its rating letter, a dash when it is missing.

    Parameters
    ----------
    value : float
        The percent difference; its sign is shown and not rated.

    Returns
    -------
    str
        The chip element.
    """
    key, letter, name = basin_map.rating_class(value)
    text = "–" if not math.isfinite(value) else f"{value:+.0f} % {letter}".replace("-", "−")
    return f'<span class="chip {RATING_CHIPS[key]}" title="{R.esc(name)}">{R.esc(text)}</span>'


@_section
def _section_scale_grades(data: Rain) -> str:
    """Return the conformance by scale: one row per scale, rated against its record, Atlas 14 and the GHCN gages."""
    names = _need(graded_scales(data))
    coverage = {r["scale"]: r for r in data.rows("gage_coverage")}

    def against(curve: list, points: list) -> str:
        return "".join(f'<td class="n">{rating_chip(100.0 * (_div(_at(curve, a), _at(points, a)) - 1.0) if points else math.nan)}</td>' for a in CONFORMANCE_AEPS)

    references = [(title, table) for title, table in (("SST vs Atlas 14, reduced", data.atlas14), ("SST vs GHCN gages", data.gage)) if table]
    rows = []
    for name in names:
        curve = data.curves[(data.variant, data.law, name)]
        reason = coverage.get(name, {}).get("reason", "")
        note = f"<small>GHCN: {R.esc(reason)}</small>" if data.gage and not data.gage.get(name) and reason else ""
        area = data.areas.get(name, math.nan)
        size = f"<small>{area:,.0f} mi²</small>" if math.isfinite(area) else ""
        rows.append(f'<tr><th scope="row">{R.esc(data.scales.get(name, name.replace("_", " ")))}{size}{note}</th><td class="n">{rating_chip(record_error(data, name))}</td>'
                    + "".join(against(curve, table.get(name, [])) for _, table in references) + "</tr>")
    aeps = "".join(f'<th class="n">AEP {a:g}</th>' for a in CONFORMANCE_AEPS)
    head = ('<thead><tr><th rowspan="2">Scale</th><th rowspan="2" class="n">SST vs record</th>'
            + "".join(f'<th colspan="{len(CONFORMANCE_AEPS)}">{title}</th>' for title, _ in references) + f"</tr><tr>{aeps * len(references)}</tr></thead>")
    covered = sum(1 for n in names if data.gage.get(n))
    gages = f" The GHCN gages cover {covered} of {len(names)} scales; a scale they do not cover says why." if data.gage else ""
    return ('<h3 id="scale-grades">Conformance by scale</h3>'
            + _lead("This shows how closely the SST's frequency curve matches what was observed, scale by scale and across the basin. Each "
                    "sub-basin on the map, and each row of the table, is coloured by its percent error: E (excellent) within 5 %, G (good) "
                    "within 10 %, F (fair) within 20 %, P (poor) beyond. Pick the reference and the AEP above the map.")
            + _scale_map(data, references)
            + "<p>One row per scale. SST vs record is the mean log ratio of the SST curve to the record's order statistics at Weibull AEP 0.5 and rarer "
            "(the 2-year event and rarer), as a percent, the runoff conformance report's measure; the other columns are the SST depth over the "
            f"reference's mean depth at each AEP, less one.{gages}</p>"
            f'<div class="scroll"><table class="summary grades">{head}<tbody>{"".join(rows)}</tbody></table></div>'
            "<p class=\"note\">The inside checks ask whether each reference's mean depth lies inside the SST's own 90 % limits. The record-envelope "
            "check reads the SST curve's non-exceedance at each of a scale's record maxima and asks whether it lies within the 90 % Beta "
            "envelope of that order statistic; a correct curve keeps about nine in ten inside.</p>")


SCALE_MAP_REFERENCES = (("rec", "Record"), ("a14", "Atlas 14"), ("gh", "GHCN gages"))
"""The rated sub-basin map's reference tabs: class code and label."""


def _scale_map(data: Rain, references: list[tuple[str, dict]]) -> str:
    """Return the sub-basin map coloured by each sub-basin's rating against its record, Atlas 14 and the GHCN gages, or nothing without a map.

    The tabs pick the reference and the AEP; the record view is the mean error at AEP 0.5 and rarer, so it is the same at every AEP. A
    basin-only study's map is the watershed alone, rated as the basin.
    """
    subbasins = data.map_data.get("subbasins")
    if not subbasins:
        return ""
    tables = {"a14": data.atlas14, "gh": data.gage}
    shown = [(code, label) for code, label in SCALE_MAP_REFERENCES if code == "rec" or (code == "a14" and data.atlas14) or (code == "gh" and data.gage)]
    phases = [(f"a{i + 1}", f"AEP {a:g}") for i, a in enumerate(CONFORMANCE_AEPS)]
    rated: dict[str, dict[str, dict[str, float | None]]] = {}
    for name in subbasins:
        scale = name if name in data.subbasins or len(subbasins) > 1 else BASIN
        curve = data.curves.get((data.variant, data.law, scale), [])
        if not curve:
            continue
        record = record_error(data, scale)
        views: dict[str, dict[str, float | None]] = {"rec": {code: record if math.isfinite(record) else None for code, _ in phases}}
        for code, _ in shown[1:]:
            points = tables[code].get(scale, [])
            values = [100.0 * (_div(_at(curve, a), _at(points, a)) - 1.0) if points else math.nan for a in CONFORMANCE_AEPS]
            views[code] = {p: v if math.isfinite(v) else None for (p, _), v in zip(phases, values, strict=True)}
        rated[name] = views
    if not rated:
        return ""
    boundary = data.map_data.get("boundary") or [ring for rings in subbasins.values() for ring in rings]
    drawn = {"boundary": boundary, "subbasins": subbasins, "lakes": data.map_data.get("lakes", []), "elements": {}, "gages": []}  # sub-basins only
    note = ("A sub-basin's colour is its rating against the chosen reference: the record at AEP 0.5 and rarer, or Atlas 14 or the GHCN gages at the "
            "chosen AEP. A sub-basin a reference does not cover is drawn as no reference.")
    return basin_map.basin_map_svg(drawn, ratings={}, subbasin_ratings=rated, metrics=shown, phases=phases, tab_titles=("Reference", "AEP"),
                                   id_prefix="sg", title=f"{data.setup.basin}: sub-basins rated against the record, Atlas 14 and the GHCN gages",
                                   note=note, show_domain=False)


def _values_row(name: str, values: list[float], form: str) -> str:
    """Return a table row of one value per AEP."""
    return f"<tr><th>{name}</th>" + "".join(f'<td class="n">{_cell(v, form)}</td>' for v in values) + "</tr>"


def _gage_network(data: Rain) -> str:
    """Return the drawer of the pooled gauges, the largest share of the basin's index first."""
    gages = sorted(data.rows("gage_network"), key=lambda r: (-(T.num(r["basin_share"]) if r["basin_share"] else 0.0), r["name"]))
    rows = "".join(f'<tr><th>{R.esc(r["name"].title())}<small>{R.esc(r["id"])}</small></th><td class="n">{T.num(r["elevation_m"]):,.0f}</td>'
                   f'<td class="n">{r["years"]}</td><td class="n">{T.num(r["mean_in"]):.2f}</td><td class="n">{T.num(r["l_cv"]):.3f}</td>'
                   f'<td class="n">{_cell(T.num(r["discordancy"]) if r["discordancy"] else math.nan, ".2f")}</td>'
                   f'<td class="n">{_cell(100.0 * T.num(r["basin_share"]) if r["basin_share"] else math.nan, ".1f")}</td></tr>' for r in gages)
    return (f'<details class="sub"><summary>All {len(gages)} gages</summary><div class="scroll"><table><thead><tr><th>Gage</th><th class="n">Elevation (m)</th>'
            f'<th class="n">Years</th><th class="n">Mean max (in)</th><th class="n">L-CV</th><th class="n">Discordancy</th><th class="n">Inverse-distance weight at the basin (%)</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div></details>')


@_section
def _section_gage_reference(data: Rain) -> str:
    """Return the GHCN gage reference at Atlas 14's AEPs: the regional curve times the record's ARF, how it is built and what it can show."""
    gage = _need(data.gage.get(BASIN, []))
    pool = _need(data.rows("gage_pool"))[0]
    _need("mean_rho" in pool)  # tables from the retired reductions: the section waits for the step's rerun
    aeps = [p[0] for p in gage]
    curve, limits, atlas14 = _conformance_curves(data, BASIN)
    head = "<thead><tr><th>Depth, in</th>" + "".join(f'<th class="n">AEP {a:g}</th>' for a in aeps) + "</tr></thead>"

    def limited(name: str, points: list, low: int, high: int) -> str:
        return f"<tr><th>{name}</th>" + "".join(f'<td class="n">{_pair(_at(curve if points is limits else points, a), _at(points, a, low), _at(points, a, high))}</td>' for a in aeps) + "</tr>"

    body = (limited(R.esc(data.label), limits, 1, 2) + limited("GHCN gages, reduced", gage, 2, 3) + (limited("Atlas 14, reduced", atlas14, 2, 3) if atlas14 else "")
            + _values_row("SST over gages", [_div(_at(curve, a), _at(gage, a)) for a in aeps], ".2f")
            + (_values_row("Gages over Atlas 14", [_div(_at(gage, a), _at(atlas14, a)) for a in aeps], ".2f") if atlas14 else ""))
    h1 = T.num(pool["h1"])
    heterogeneous = " Above 2 the pool is heterogeneous, so these limits are too narrow." if h1 > 2.0 else ""
    factor = T.num(pool["fixed_interval_factor"])
    window = (f"Gages report fixed-clock days, so each 3-day maximum is multiplied by {factor:g}, the factor Atlas 14 uses for a sliding 72 hours. "
              if factor != 1.0 else "Gages report fixed-clock days and no factor is applied, so the gage depths run about 3 % below a sliding 72 hours. ")
    if pool["index"] == "prism":
        index = (f"The basin's index, {T.num(pool['basin_index_in']):.2f} in, is the gages' mean annual maxima carried over the basin by PRISM mean annual "
                 f"precipitation (ln m = a + b ln MAP, weighted by record length, b = {T.num(pool['index_b']):.2f}), with each gage's departure spread by inverse distance.")
    else:
        index = f"The basin's index, {T.num(pool['basin_index_in']):.2f} in, is the gages' mean annual maxima weighted by inverse distance."
    record = R.esc(data.setup.record)
    if rate_kind(data) == "calibrated":
        level_text = (f"At AEP 0.5 to 0.1 the SST's level is the {record} record's, since its rate is calibrated there, so a difference there compares "
                      f"{record} with the gages and not the SST.")
    else:
        level_text = (f"This run's rate is {rate_kind(data)}, not calibrated to the record, so at AEP 0.5 to 0.1 a difference mixes the rate's "
                      f"choice with the gap between {record} and the gages.")
    lead = _lead("Rain gages give an independent check. A regional rainfall-frequency curve is built from the "
                 f"{pool['count']} NOAA GHCN daily gage records nearest each area inside the transposition domain, then reduced to the area "
                 "the same way Atlas 14 is. Because the gages and Atlas 14 share that areal reduction, a gap between them lies in the point "
                 "data. The gages have little power at the rare end, so a difference from the SST prompts a look rather than proving a fault.")
    return (f"<h3 id=\"gage-reference\">GHCN gage reference</h3>{lead}<p>A rainfall-frequency curve built from daily gages, at Atlas 14's return periods. "
            f"The {pool['sites']} gages nearest the basin inside the transposition domain (out to {T.num(pool['farthest_km']):.0f} km), each with at least {pool['min_years']} complete "
            f"{pool['year']} years ({int(T.num(pool['gage_years'])):,} gage-years), set one regional {R.esc(pool['distribution'])} growth curve by L-moments "
            f"(Hosking and Wallis, 1997). {window}{index} "
            "The point curve is then multiplied by the record's areal reduction factor, the same factor that reduces Atlas 14 below. "
            "Each sub-basin and gage area is built the same way from its own nearest gages, so its curve does not borrow the basin's growth. "
            f"The limits are the 5 and 95 % points of {int(T.num(pool['realizations'])):,} bootstrap regions. Each draws as many years as the longest record "
            f"from a multivariate normal with the gages' full correlation matrix in normal scores (mean {T.num(pool['mean_rho']):.2f}), carries them through the fitted "
            f"{R.esc(pool['distribution'])} times each gage's own mean, keeps each gage's last years up to its own record length, and refits the curve, the index and the "
            + ("reduction; they hold sampling alone. With that correlation the " if not _ghcn_carries_arf(data) else
               "reduction. Each region's quantiles are then multiplied by the ARF of one whole-year bootstrap draw of the record (see Areal reduction), so "
               "the limits hold the gages' sampling and the areal reduction's together. With that correlation the ")
            + f"{int(T.num(pool['gage_years'])):,} gage-years count as about {T.num(pool['effective_years']):,.0f} independent years. "
            f"The pool's H1 is {h1:.1f}, with {pool['discordant']} discordant gages.{heterogeneous}</p>"
            f'<div class="scroll"><table>{head}<tbody>{body}</tbody></table></div>'
            f"<p>Three things bound what this means. {level_text} {record}, PRISM and Atlas 14 all draw on gage data, so the comparison is not wholly independent. "
            f"And the gages cannot say which level is right, and they say nothing of storms the network never sampled.</p>{_gage_network(data)}")


def _nureg_figures(data: Rain, fits: dict[float, tuple[float, float, float]]) -> list[str]:
    """Return a figure per NUREG/CR-7271 family: its factors at the scales over the record's curve at the family's AEP (information)."""
    by: dict[tuple[str, float], list[tuple[float, float]]] = {}
    for r in data.rows("arf_nureg"):
        by.setdefault((r["family"], T.num(r["aep"])), []).append((math.log10(T.num(r["area_mi2"])), T.num(r["nureg_arf"])))
    figures = []
    trend = _arf_settings(data)[0] == "trend"
    for (family, aep), points in by.items():
        c, a0, _ = fits.get(aep, fits[min(fits)])
        lo, hi = min(x for x, _ in points), max(x for x, _ in points)
        lo, hi = (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)
        line = [(lo + i * (hi - lo) / 40, min(1.0, 1.0 - c * (lo + i * (hi - lo) / 40 - math.log10(a0)))) for i in range(41)]
        name = family.replace("_", " ").replace("hundred year", "100-year").replace("ten year", "10-year")
        ticks = [("ao2", [(x, y - NUREG_RESOLUTION), (x, y + NUREG_RESOLUTION)]) for x, y in points] if trend else []
        figures.append(f"<figure><figcaption>NUREG/CR-7271 {R.esc(name)}, AEP {aep:g}</figcaption>"
                       + R.plot_chart([("a14", line), *ticks], f"Record ARF curve and the NUREG/CR-7271 {name} factors", "arf-nureg", "log10 area (mi²)", "ARF",
                                      points=[("ao2", points)], bands=_arf_band(data, aep, lo, hi)) + "</figure>")
    return figures


NUREG_RESOLUTION = 0.01
"""The NUREG/CR-7271 factors' resolution: half the 0.02 width of the report figure's colour bins they were digitized from."""


def _arf_settings(data: Rain, name: str = "arf_fit") -> tuple[str, str]:
    """Return the ARF model and uncertainty a table's ``arf settings`` line states; a table without the line was written under the defaults."""
    table = data.tables.get(name)
    for line in table.header if table else []:
        if line.startswith("arf settings:"):
            found = dict(part.strip().split(" ", 1) for part in line.split(":", 1)[1].split(","))
            return found.get("model", "per-aep"), found.get("uncertainty", "none")
    return "per-aep", "none"


def _ghcn_carries_arf(data: Rain) -> bool:
    """Return whether this run's GHCN limits carry the ARF's bootstrap, as ``gage_reference.csv``'s header states."""
    table = data.tables.get("gage_reference")
    return _arf_settings(data, "gage_reference")[1] == "bootstrap" and not any("draw failed" in line for line in (table.header if table else []))


def _arf_draws(data: Rain) -> list[tuple[float, float, float]]:
    """Return the ``(c0, c1, A0)`` of every whole-year bootstrap draw of the ARF trend whose fit succeeded; empty unless this run's
    ``arf_fit.csv`` states the bootstrap, so the draws an earlier run left are never read."""
    out = []
    for r in (data.rows("arf_bootstrap") if _arf_settings(data) == ("trend", "bootstrap") else []):
        if r["c0"] and r["c1"] and r["a0_mi2"]:
            out.append((T.num(r["c0"]), T.num(r["c1"]), T.num(r["a0_mi2"])))
    return out


def _held_z(aep: float) -> float:
    """Return the trend's normal score of ``1 - aep`` minus that of AEP 0.1, held to AEP 0.5 to 0.1."""
    normal = statistics.NormalDist()
    return normal.inv_cdf(1.0 - min(max(aep, 0.1), 0.5)) - normal.inv_cdf(0.9)


def _arf_band(data: Rain, aep: float, lo: float, hi: float) -> list:
    """Return the 90 % band of the bootstrap draws' ARF at an AEP over log10 area ``lo`` to ``hi``, as ``plot_chart`` bands; empty without them."""
    draws = _arf_draws(data)
    if not draws:
        return []
    z = _held_z(aep)
    band = []
    for i in range(41):
        x = lo + i * (hi - lo) / 40
        values = sorted(min(1.0, 1.0 - (c0 + c1 * z) * (x - math.log10(a0))) for c0, c1, a0 in draws)
        band.append((x, values[int(0.05 * (len(values) - 1))], values[int(0.95 * (len(values) - 1))]))
    return [("a14", band)]


def _arf_trend_table(data: Rain) -> str:
    """Return the trend's slope ``c1`` with its bootstrap interval and the share of draws above 0, or nothing without the trend."""
    rows = data.rows("arf_trend")
    if not rows or _arf_settings(data)[0] != "trend":
        return ""
    r = rows[0]
    spread = (f'<td class="n">{T.num(r["c1_p05"]):.4f} to {T.num(r["c1_p95"]):.4f}</td><td class="n">{T.num(r["c1_positive_share"]):.0%}</td>'
              if r.get("c1_p05") else '<td class="n">–</td><td class="n">–</td>')
    return ("<p>The fall per decade of area, c, is one smooth line in the normal score z of 1 − AEP: c = c<sub>0</sub> + c<sub>1</sub>(z − z<sub>0.1</sub>), "
            "fitted over AEP 0.5, 0.2 and 0.1 together with one A<sub>0</sub>; AEPs rarer than 0.1 hold its value there. A positive c<sub>1</sub> "
            "means the ARF falls faster with area at rarer AEPs. The band is the 5 to 95 % range of the curve over whole-year bootstrap draws of "
            "the record, the same years for every cell and scale.</p>"
            '<div class="scroll"><table class="anchors"><thead><tr><th>Trend</th><th class="n">c<sub>0</sub></th><th class="n">c<sub>1</sub></th>'
            '<th class="n">c<sub>1</sub>, 5 to 95 %</th><th class="n">Draws with c<sub>1</sub> &gt; 0</th></tr></thead><tbody>'
            f'<tr><th>Record</th><td class="n">{T.num(r["c0"]):.4f}</td><td class="n">{T.num(r["c1"]):.4f}</td>{spread}</tr></tbody></table></div>')


@_section
def _section_conformance_arf(data: Rain) -> str:
    """Return the record's ARF against the curve that reduces Atlas 14."""
    fitted = _need(data.rows("arf_fit"))
    trend = _arf_settings(data)[0] == "trend" and any(r.get("model") == "trend" for r in fitted)
    own = {T.num(r["aep"]): (T.num(r["c"]), T.num(r["a0_mi2"]), T.num(r["rmse"])) for r in fitted if r.get("model", "per-aep") == "per-aep"}
    fits = {T.num(r["aep"]): (T.num(r["c"]), T.num(r["a0_mi2"]), T.num(r["rmse"])) for r in fitted if r.get("model") == "trend"} if trend else own
    record: dict[float, list[tuple[float, float]]] = {}
    for r in data.rows("arf"):
        if r["variant"] == "por" and r["scale"] in data.areas:
            record.setdefault(T.num(r["aep"]), []).append((math.log10(data.areas[r["scale"]]), T.num(r["arf"])))
    figures = []
    for aep in sorted(fits, reverse=True):
        points = _need(record, aep)
        c, a0, _ = fits[aep]
        lo, hi = min(x for x, _ in points), max(x for x, _ in points)
        line = [(lo + i * (hi - lo) / 40, min(1.0, 1.0 - c * (lo + i * (hi - lo) / 40 - math.log10(a0)))) for i in range(41)]
        figures.append(f"<figure><figcaption>AEP {aep:g}</figcaption>" + R.plot_chart([("a14", line)], f"Record ARF and the fitted curve at AEP {aep:g}", "arf-fit", "log10 area (mi²)", "ARF",
                                                                                     points=[("por", points)], bands=_arf_band(data, aep, lo, hi)) + "</figure>")
    figures += _nureg_figures(data, fits)
    if trend:
        rows = "".join(f'<tr><th>{a:g}</th><td class="n">{own[a][0]:.3f}</td><td class="n">{fits[a][0]:.3f}</td><td class="n">{fits[a][1]:,.0f}</td>'
                       f'<td class="n">{fits[a][2]:.3f}</td></tr>' for a in sorted(fits, reverse=True))
        head = ('<th>AEP</th><th class="n">c, that AEP alone</th><th class="n">c, trend (used)</th><th class="n">A<sub>0</sub> (mi²)</th>'
                '<th class="n">RMSE</th>')
    else:
        rows = "".join(f'<tr><th>{a:g}</th><td class="n">{fits[a][0]:.3f}</td><td class="n">{fits[a][1]:,.0f}</td><td class="n">{fits[a][2]:.3f}</td></tr>' for a in sorted(fits, reverse=True))
        head = '<th>AEP</th><th class="n">c</th><th class="n">A<sub>0</sub> (mi²)</th><th class="n">RMSE</th>'
    nureg = data.rows("arf_nureg")
    items = (R.key("por", record_label(data), False) + R.key("a14", "Fitted curve" + (", with the 90 % bootstrap band" if _arf_draws(data) else ""))
             + (R.key("ao2", "NUREG/CR-7271 factor" + (", ±0.01 resolution" if trend else ""), False) if nureg else ""))
    return ("<h3>Areal reduction</h3><p>How Atlas 14's point depths are turned into area depths for the comparison above: the record's own "
            "areal reduction factor (ARF), fitted as one curve in area. The dots are the record's ratios; the line is the curve used.</p>"
            f"<p>Atlas 14 is a point product, so its average over a scale is still a point depth. Each average is reduced by an ARF from the {R.esc(data.setup.record)} record: "
            f"the scale's depth over the mean depth of its {_cell_name(data)}s at the same AEP. Those ratios scatter from scale to scale on a {data.setup.record_years}-year record, some above 1, so "
            f"one curve in area is fitted through every scale: 1 up to A<sub>0</sub>, then 1 − c log<sub>10</sub>(A / A<sub>0</sub>). AEPs rarer than {min(fits):g} hold that AEP's curve, because the record says nothing rarer.</p>"
            f'<ul class="legend">{items}</ul><div class="pair">{"".join(figures)}</div>'
            f'<div class="scroll"><table class="anchors"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
            + _arf_trend_table(data) + _nureg_note(data))


def _nureg_note(data: Rain) -> str:
    """Return the basin's AORC ARF against NUREG/CR-7271 with the bootstrap's limits, or nothing without them (information only)."""
    rows = [r for r in data.rows("arf_nureg") if r["scale"] == BASIN and r.get("aorc_lower")]
    if not rows:
        return ""
    r = rows[0]
    return (f"<p>At the basin, AEP {T.num(r['aep']):g}, the record's ARF is {T.num(r['aorc_arf']):.3f} (bootstrap 5 to 95 %: {T.num(r['aorc_lower']):.3f} to "
            f"{T.num(r['aorc_upper']):.3f}) against NUREG/CR-7271's {T.num(r['nureg_arf']):.3f}. NUREG/CR-7271 publishes point values only, read here "
            f"to ±{NUREG_RESOLUTION:g} from its figure; it states no sampling interval. This is information, never graded.</p>")


@_section
def _section_atlas14(data: Rain) -> str:
    """Return how the frequency charts read Atlas 14 and what agreement with it means."""
    _need(data.atlas14)
    source = _header_match(data, "atlas14", r"source: ([^,]+)")
    named = f" ({R.esc(source)})" if source else ""
    return (f"<p>The SST curve is read against the Atlas 14 annual-maximum curve at the storm duration{named}. Each Atlas 14 curve is the area-weighted mean of the point estimates over the scale, with both "
            f"published 90 % limits averaged the same way, then reduced to an areal depth. The SST's 90 % limits are the {R.esc(_band_text(data))}, the one driver of every SST "
            "limit in this report.</p>"
            "<p>Two things bound what agreement means. Where Atlas 14 sets the normal grid, it shapes the storms' spatial pattern, so agreement is not fully independent evidence. And the "
            f"limits answer different questions: Atlas 14's describe its own regional analysis, the SST's {_band_meaning(data)}, and neither has been checked for coverage here.</p>")


def _band_meaning(data: Rain) -> str:
    """Return what the SST's range describes, for the middle of a sentence."""
    kind = band_kind(data)
    if kind == "monte-carlo":
        return f"only the Monte Carlo noise of {simulated_years(data):,} simulated years"
    if kind in LIMIT_NAMES:
        return "the catalog's own sampling limits"
    return f"the knowledge of {band_years(data)} effective years"


def _erl_standing(data: Rain) -> str:
    """Return what is and is not known of the measure, with this basin's held-out test when one was graded."""
    graded = next((r for r in data.rows("erl_test_c") if r["graded"] == "yes"), None)
    if graded is None:
        return "The form is derived, but the size of the penalty is weakly estimated, it rests on judgements, and it has not been tested on a second basin. "
    if graded["mix_beats_both"] == "yes":
        return "The form is derived and it passed test C on this basin, the frozen hold-out of the mix against the at-site record and the pool, but the size of the penalty is weakly estimated and it rests on judgements. "
    reason = "the first third of the years read no spread of law, so the mix was the pool and did not beat it" if T.num(graded["h"]) == 0.0 else "the mix did not beat both"
    return ("The form is derived, but the size of the penalty is weakly estimated and it rests on judgements. It failed test C on this basin, the frozen hold-out of the mix against the at-site record "
            f"and the pool: {reason}. The frozen test withdraws the penalty form on any failure, with no re-tuning, so read this number as the frozen measure, withdrawn until it is reviewed. ")


def _erl_pooled(data: Rain, erl: dict) -> str:
    """Return the effective record length of the pooled-exceedance measure: both record lengths, their terms, c and the overlap curve."""
    years = int(T.num(erl["years"]))
    rho, h = T.num(erl["rho_eff"]), T.num(erl["h"])
    choice = erl.get("erl_value") or "h-zero"
    reads = {"h-zero": "the record at H = 0", "with-h": "the form with H"}[choice]
    clamp = " (ρ̄_eff ≥ 1, so Y)" if erl.get("clamped") == "true" else ""
    basin = " The domain is the basin, so both record lengths are Y by rule." if erl.get("basin") == "true" else ""
    rows = [("Record years, Y", f"{years}"), ("Pooled-exceedance dispersion, ρ̄_eff", f"{rho:.3f}{clamp}"),
            ("At H = 0, max(Y, Y / ρ̄_eff)", f"{T.num(erl['erl_h0_years']):.0f} years"),
            ("Heterogeneity of the storm law, H", f"{h:.2f} <small>on {erl['h_placements']} placements; the guard removed {erl['guard_removed']}</small>"),
            ("With H, Y (1 − ρ + H) / (ρ (1 − ρ) + H)", (f"{T.num(erl['erl_with_h_years']):.0f} years <small>range with the uncertainty in H "
                                                         f"{T.num(erl['lower_years']):.0f} to {T.num(erl['upper_years']):.0f}</small>")),
            ("<b>The bands read</b>", f"<b>{band_years(data)} years</b>, {reads}"),
            ("Storm-rate factor, c", f"{T.num(erl['c']):.3f}")]
    table = "".join(f'<tr><th>{name}</th><td class="n">{value}</td></tr>' for name, value in rows)
    terms = data.rows("erl_terms")
    term_table = ""
    if terms:
        head = "".join(f'<th class="n">{T.num(r["aep"]):g}</th>' for r in terms)

        def line(key: str, digits: int) -> str:
            return "".join(f'<td class="n">{T.num(r[key]):.{digits}f}</td>' for r in terms)

        term_table = ('<div class="scroll"><table class="anchors"><thead><tr><th>AEP</th>' + head + '</tr></thead><tbody>'
                      f'<tr><th>ρ_eff</th>{line("rho_eff", 3)}</tr>'
                      + (f'<tr><th>Capable storms, n_cap</th>{line("capable", 0)}</tr><tr><th>κ read at depth, in</th>{line("kappa_level_in", 2)}</tr>'
                         if "capable" in terms[0] else "")
                      + f'<tr><th>Overlap κ</th>{line("kappa", 3)}</tr>'
                      f'<tr><th>Record factor κ̄ / κ</th>{line("factor", 3)}</tr></tbody></table></div>')
    interval = interval_name(data)
    if band_kind(data) == "monte-carlo":
        band = (f"<p>This run's bands do not read this length: they are the 90 % order-statistic range of {simulated_years(data):,} simulated "
                "years (naive Monte Carlo), which shows only that simulation's sampling noise. The length is computed and reported so it can be "
                "compared with an exact run, whose storm-rate interval reads it.</p>")
    elif interval == "storm-rate":
        band = ("<p>The bands are the storm-count rate interval: at each AEP the curve's rate is read as Gamma((n + 1) Λ / c, rate (n + 1) / c), "
                f"n the record length{' times the overlap factor κ̄ / κ' if data.recipe.uncertainty.overlap_policy else ''}, and read back "
                "through the curve. c counts the catalog's actual storms against the curve's rate.</p>")
    elif interval == "annual-beta":
        band = ("<p>The bands are the annual order-statistic Beta of a record of n years read back through the curve. An SST curve estimates "
                "its rate from every storm, so this Beta is wider than the rate interval at the frequent AEPs.</p>")
    else:
        band = f"<p>The bands are the {R.esc(LIMIT_NAMES.get(interval, interval))}; the record length is reported here only.</p>"
    graded = ("<p><b>What is graded.</b> The record at H = 0, with the storm-count rate interval and its overlap curve, covered 87 to 93 % on "
              "average over AEP 0.95 to 0.05 on synthetic parents and on three study basins (the coverage cards). The form with H, "
              "the measure read on each world's own catalog, c and κ out of sample, and every AEP outside 0.95 to 0.05 are not graded. "
              "The measure is provisional.</p>")
    return ('<h3 id="erl">Effective record length</h3>' + _erl_lead(data)
            + _more("<p>It starts at the record's years and grows as the catalog's placements spread the storms' exceedances across years. ρ̄_eff is the weighted "
                    "mean, over AEP 0.95 to 0.05, of the variance over the mean of each record year's summed share of placements deeper than the "
                    "curve's level. One number per domain: every scale in this report shares it." + basin + "</p>" + term_table + graded)
            + f'<div class="scroll"><table class="anchors"><tbody>{table}</tbody></table></div>{band}')


def _erl_lead(data: Rain) -> str:
    """Return the effective record length's plain-language summary, saying whether this run's range reads it."""
    record = f"{data.setup.record_years}-year {data.setup.record} record"
    if band_kind(data) == "monte-carlo":
        use = (f"Here it is computed and shown for comparison only: this run's 90 % range is the Monte Carlo noise of {simulated_years(data):,} "
               "simulated years and does not read it.")
    elif band_kind(data) in LIMIT_NAMES:
        use = "Here it is reported only, since this run's range is the catalog's own sampling limits."
    else:
        use = f"In this run it sets the width of the 90 % range on every frequency chart: {band_years(data)} years."
    return _lead("The effective record length (ERL) is how many years of independent record the whole catalog is worth. Moving storms across "
                 f"a region adds information beyond the {record}, but storms shared across the region and differences between its parts limit "
                 f"how much. A larger ERL means narrower uncertainty ranges, and it never falls below the record's own years. {use}")


@_section
def _section_erl(data: Rain) -> str:
    """Return the effective record length: the measure, its terms and how it reads outward from the basin."""
    erl = _need(data.erl)
    if "rho_eff" in erl:
        if not all(math.isfinite(T.num(erl.get(key))) for key in ("years", "rho_eff", "erl_years")):
            raise _Missing
        return _erl_pooled(data, erl)
    if not all(math.isfinite(T.num(erl.get(key))) for key in ("years", "rho", "h", "erl_years")):
        raise _Missing
    years, rho, h = int(T.num(erl["years"])), T.num(erl["rho"]), T.num(erl["h"])
    rows = [("Record years, Y", f"{years}"), ("Mean correlation of annual maxima over the domain, ρ̄", f"{rho:.3f}"), ("Heterogeneity of the storm law, H", f"{h:.2f}"),
            ("With dependence alone, Y / ρ̄", f"{T.num(erl['dependence_years']):.0f} years"), ("Ceiling at this heterogeneity, Y + Y / H", f"{T.num(erl['ceiling_years']):.0f} years" if erl["ceiling_years"] else "None, H is 0"),
            ("<b>Effective record length</b>", f"<b>{band_years(data)} years</b>"), ("Range with the uncertainty in H", f"{T.num(erl['lower_years']):.0f} to {T.num(erl['upper_years']):.0f} years"),
            ("With each placement's trend removed", f"{T.num(erl['detrended_years']):.0f} years")]
    table = "".join(f'<tr><th>{name}</th><td class="n">{value}</td></tr>' for name, value in rows)
    radial = [r for r in data.rows("erl_radial") if r["radius_km"]]
    chart = ""
    if radial:
        pure = [(T.num(r["radius_km"]), T.num(r["dependence_years"])) for r in radial]
        penalized = [(T.num(r["radius_km"]), T.num(r["erl_years"])) for r in radial]
        figure = R.plot_chart([("ref", pure), ("src", penalized)], "Effective record length by domain radius", "erl", "Domain radius from the basin, km", "Years", yrange=(0.0, max(v for _, v in pure)))
        chart = (f'<figure><figcaption>Effective record length as the domain widens from the basin; dashed, dependence alone. The whole domain reads {band_years(data)} years.</figcaption>{figure}</figure>')
    return ('<h3 id="erl">Effective record length</h3>' + _erl_lead(data) + '<p>How many years of independent annual maxima this catalog is worth. It starts at the record\'s years, since the catalog holds the record. '
            "Pooling storms over the domain trades space for time and adds to that, up to the limit set by two things: storms and weather years shared across the domain, which is dependence, and "
            "storm laws that differ across it, which is heterogeneity.</p>"
            "<p>ERL = Y (1 − ρ̄ + H) / (ρ̄ (1 − ρ̄) + H). This is the error of the best mix of the at-site record and the pool. ρ̄ is the mean correlation of annual maxima at the basin's support, across every "
            "placement. H is the true spread of L-CV between placements over its at-site sampling variance. The measure equals Y when the domain is the basin, never falls below Y, and reaches Y / ρ̄ only for a "
            "homogeneous domain. No target, depth, footprint or return period enters, so every scale in this report shares one number.</p>"
            f'<div class="scroll"><table class="anchors"><tbody>{table}</tbody></table></div>{chart}'
            f"<p>{'It sets the n of the 90 % range on every frequency chart. ' if band_kind(data) not in ('monte-carlo', *LIMIT_NAMES) else ''}{_erl_standing(data)}"
            "A record point outside this range is not a failure by itself: the range describes what the catalog knows of the curve, and a single record scatters around that curve more widely.</p>")


@_section
def _section_inputs(data: Rain) -> str:
    """Return the storm rain per year, then the temperature and ET sections; with temperature off, a note that the meteorology step did not run."""
    variant = data.variant
    if data.recipe.temperature.mode == "none":
        return ('<h3 id="temperature">Temperature</h3><p>Temperature is off in this run (temperature none), so the meteorology step did not run: no storm rain '
                "volume, temperature or potential ET is compared here. To compare them, rerun with temperature co-transposed.</p>")
    volume = {(r["source"], T.num(r["depth_above_in"])): r for r in data.rows(f"rain_volume_{variant}")}
    monthly: dict[tuple[str, str, int], dict[str, str]] = {}
    for r in data.rows(f"met_monthly_{variant}"):
        monthly[(r["source"], r["region"], int(r["month"]))] = r
    rows = []
    for depth in sorted({d for _, d in volume}):
        por, own = volume.get(("por", depth)), volume.get((f"sst_{data.law}", depth))
        if por is None or own is None:
            continue
        ratio = 100.0 * (_div(T.num(own["inches_per_year"]), T.num(por["inches_per_year"])) - 1.0)
        rows.append(f'<tr><th>Above {depth:g} in</th><td class="n">{T.num(por["storms_per_year"]):.1f}</td><td class="n">{T.num(own["storms_per_year"]):.1f}</td>'
                    f'<td class="n">{T.num(por["inches_per_year"]):.1f}</td><td class="n">{T.num(own["inches_per_year"]):.1f}</td><td class="n">{_chip(data, ratio)}</td></tr>')
    rain = ('<h3 id="storm-rain">Storm rain</h3>'
            + _lead("This compares how much rain the basin gets in storms each year, SST against record. The difference column should be "
                    "small; a large one means the SST brings too many or too few storms, or storms of the wrong size.")
            + '<p>Rain in basin storms each year, at the basin scale. The SST has no continuous precipitation, so this is a total of events.</p>'
            '<div class="scroll"><table class="anchors"><thead><tr><th>Basin storms</th><th class="n">Record, storms</th><th class="n">SST, storms</th><th class="n">Record, in</th><th class="n">SST, in</th>'
            f'<th class="n">Difference</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>') if rows else ""
    temperature = _section_met(data, monthly, "temperature", "Temperature", "t", "°F", "t7", "t28")
    if data.recipe.temperature.pet == "none":
        return rain + temperature + '<h3 id="et">Potential ET</h3><p>PET is off in this run (temperature.pet none), so no potential ET is compared here.</p>'
    return rain + temperature + _section_met(data, monthly, "et", "Hamon potential ET", "pet", "in", "pet7", "pet28")


def _smoothed(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return a small sample's density under a 1-2-3-2-1 kernel, keeping its area, for display."""
    if len(points) < 2:
        return points
    step = points[1][0] - points[0][0]
    pad = [(points[0][0] - k * step, 0.0) for k in (2, 1)] + points + [(points[-1][0] + k * step, 0.0) for k in (1, 2)]
    values = [v for _, v in pad]
    out = []
    for i, (x, _) in enumerate(pad):
        near = [(w, values[i + d]) for d, w in ((-2, 1), (-1, 2), (0, 3), (1, 2), (2, 1)) if 0 <= i + d < len(values)]
        out.append((x, sum(w * v for w, v in near) / 9.0))
    return out


@_section
def _section_met(data: Rain, monthly: dict, anchor: str, title: str, kind: str, unit: str, short: str, long: str) -> str:
    """Return one meteorologic variable's summary table, seasonal cycle, densities and QQ plots, for the run."""
    _need(monthly)
    variant = data.variant
    deep, every = f"sst_deep_{data.law}", f"sst_all_{data.law}"
    quantile: dict[tuple[str, str, str], list[float]] = {}
    for r in data.rows(f"met_quantiles_{variant}"):
        if r["region"] == BASIN:
            quantile.setdefault((r["source"], r["season"], r["field"]), []).append(T.num(r["value"]))
    density: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for r in data.rows(f"met_density_{variant}"):
        if r["region"] == BASIN:
            density.setdefault((r["source"], r["season"], r["field"]), []).append((T.num(r["value"]), T.num(r["density"])))

    def cycle(source: str, column: str) -> list[tuple[float, float]]:
        return [(float(m), T.num(monthly[(source, BASIN, m)][column])) for m in range(1, 13) if (source, BASIN, m) in monthly]

    mean_column = "t28_f" if kind == "t" else "pet28_in"
    lines = [("por", cycle("por_storms", mean_column)), ("src", cycle(deep, mean_column)), ("ref", cycle("por_climate", mean_column))]
    bands = []
    if kind == "t":
        bands = [("por", [(float(m), T.num(monthly[("por_storms", BASIN, m)]["t28_f"]) - T.num(monthly[("por_storms", BASIN, m)]["t28_sd_f"]),
                           T.num(monthly[("por_storms", BASIN, m)]["t28_f"]) + T.num(monthly[("por_storms", BASIN, m)]["t28_sd_f"]))
                          for m in range(1, 13) if ("por_storms", BASIN, m) in monthly])]
    seasonal = R.plot_chart(lines, f"{title} by storm month", "met-cycle", "Storm month", f"28-day {'mean' if kind == 't' else 'total'} ({unit})",
                            bands=bands, xrange=(1, 12), xticks=R.month_ticks())
    panels = []
    for season, _ in SEASONS:
        panels.append(f"<figure><figcaption>{season}</figcaption>" + R.plot_chart(
            [("src", density.get((deep, season, short), []))], f"{title} density, {season}", "met-density",
            f"First 7 days ({unit})", "Density", areas=[("por", _smoothed(density.get(("por_storms", season, short), [])))]) + "</figure>")

    def qq(x_source: str, y_source: str, field: str, caption: str) -> str:
        groups = []
        limits = []
        for css, season in (("djf", "DJF"), ("mam", "MAM"), ("jja", "JJA"), ("son", "SON")):
            xs, ys = quantile.get((x_source, season, field), []), quantile.get((y_source, season, field), [])
            groups.append((css, list(zip(xs, ys, strict=False))))
            limits.extend(xs + ys)
        if not limits:
            return ""
        span = (min(limits), max(limits))
        return (f"<figure><figcaption>{caption}</figcaption>" + R.plot_chart(
            [("ref", [(span[0], span[0]), (span[1], span[1])])], f"{title} QQ plot, {caption}", "met-qq", f"Record ({unit})", f"SST ({unit})",
            points=groups, xrange=span, yrange=span) + "</figure>")

    def mid(source: str, season: str) -> float:
        values = quantile.get((source, season, long), [])
        return values[len(values) // 2] if values else math.nan

    qq_plots = qq("por_storms", deep, long, f"28 days, storms deeper than {_STORMS}") + qq("same_dates", every, long, "28 days, same dates")
    rows = []
    for season in ("All", *[s for s, _ in SEASONS]):
        por, sst, same, paired = mid("por_storms", season), mid(deep, season), mid("same_dates", season), mid(every, season)
        if kind == "t":
            dates = "–" if season == "All" else _cell(paired - same, "+.1f")
            cells = (_cell(por, ".1f"), _cell(sst, ".1f"), _cell(sst - por, "+.1f"), dates)
        else:
            dates = "–" if season == "All" else _cell(_div(paired, same), ".2f")
            cells = (_cell(por, ".2f"), _cell(sst, ".2f"), _cell(_div(sst, por), ".2f"), dates)
        rows.append(f"<tr><th>{season}</th>" + "".join(f'<td class="n">{c}</td>' for c in cells) + "</tr>")
    compare = ("Difference", "Same dates") if kind == "t" else ("Ratio", "Same dates")
    head = "".join(f'<th class="n">{R.esc(c)}</th>' for c in (f"Record ({unit})", f"SST ({unit})", *compare))
    items = R.key("por", f"{record_label(data)}, basin storms") + R.key("src", data.label) + R.key("ref", f"{data.setup.record} climate, all days")
    seasons_key = "".join(R.key(c, n, False) for c, n in (("djf", "DJF"), ("mam", "MAM"), ("jja", "JJA"), ("son", "SON")))
    lapse = (" Temperature is adjusted for elevation with a lapse rate as each storm moves." if data.rows("met_lapse_rate") or
             getattr(data.recipe.temperature, "lapse_rate", "none") not in ("none", None, "") else "")
    lead = _lead(f"Transposed storms carry their weather with them, and that weather sets how wet the basin is before the next storm. This "
                 f"compares {title.lower() if title == 'Temperature' else title} in the weeks after storms, SST against record. The table's SST and record columns should "
                 "be close in every season; in the charts the SST line should follow the record's storms, and the points of the QQ plots "
                 "(quantile against quantile) should lie on the diagonal. "
                 f"Temperature is {R.esc(data.recipe.temperature.mode)} in this run.{lapse}")
    return (f'<h3 id="{anchor}">{title}</h3>{lead}<p>Median of the 28 days from the storm, for storms deeper than {_STORMS}. Same dates pairs every transposed storm with the basin\'s own weather on that '
            "storm's dates, which removes the storm season, so it reads season by season. The record's densities are smoothed for display.</p>"
            f'<div class="scroll"><table class="anchors"><thead><tr><th>Season</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<ul class="legend">{items}</ul><figure class="solo"><figcaption>Seasonal cycle</figcaption>{seasonal}</figure>'
            f'<figure class="quad">{"".join(panels)}</figure><ul class="legend">{seasons_key}</ul><div class="pair">{qq_plots}</div>')


@_section
def _section_season(data: Rain) -> str:
    """Return the run's monthly storm rates against the record."""
    variant = data.variant
    rates: dict[tuple[str, float], dict[int, float]] = {}
    for r in _need(data.rows("season")):
        if r["variant"] == "por" or (r["variant"] == variant and r["law"] == data.law):
            rates.setdefault((r["variant"], T.num(r["depth_above_in"])), {})[int(r["month"])] = T.num(r["per_year"])
    charts = []
    for depth in DEPTH_CLASSES:
        series = [("por", sorted(rates.get(("por", depth), {}).items())), ("src", sorted(rates.get((variant, depth), {}).items()))]
        charts.append(f"<figure><figcaption>Basin storms deeper than {depth:g} in</figcaption>" + R.plot_chart(
            [(c, [(float(m), v) for m, v in pts]) for c, pts in series], f"Monthly rate of basin storms deeper than {depth:g} in",
            "season", "Month", "Storms per year", xrange=(1, 12), xticks=R.month_ticks()) + "</figure>")
    cells = []
    for _, months in SEASONS:
        sst = sum(rates.get((variant, DEPTH_CLASSES[0]), {}).get(m, 0.0) for m in months)
        por = sum(rates.get(("por", DEPTH_CLASSES[0]), {}).get(m, 0.0) for m in months)
        cells.append(f'<td class="n">{sst / por:.2f}</td>' if por else '<td class="n">–</td>')
    head = "".join(f'<th class="n">{name}</th>' for name, _ in SEASONS)
    items = R.key("por", record_label(data)) + R.key("src", data.label)
    sampling = ("This run draws storms toward the basin's season (seasonal sampling)." if data.law == "seasonal" else
                "This run draws storms with no regard to season (non-seasonal sampling), so a season the domain over-represents shows here.")
    return ('<h3 id="season">Storm season</h3>'
            + _lead("This checks that the SST's storms come in the same months as the record's. The two lines should follow each other "
                    f"month by month, and the ratio table should read near 1.00 in every season. {sampling}")
            + '<p>The annual rate of basin storms by the month of the storm.</p>'
            f'<ul class="legend">{items}</ul><div class="pair">{"".join(charts)}</div>'
            f'<div class="scroll"><table class="anchors"><thead><tr><th>SST over record, storms deeper than {_STORMS}</th>{head}</tr></thead><tbody><tr><th>Ratio</th>{"".join(cells)}</tr></tbody></table></div>')


@_section
def _section_structure(data: Rain) -> str:
    """Return the rain per basin inch against the record."""
    by: dict[tuple[str, str], dict[str, float]] = {}
    for r in data.rows("structure"):
        by.setdefault((r["variant"], r["law"]), {})[r["subbasin"]] = T.num(r["ratio"])
    por = _need(by, ("por", ""))
    subbasins = _need(data.map_data, "subbasins")
    sst = by.get((data.variant, data.law), {})
    ratios = {n: _div(sst[n], por[n]) for n in por if n in sst}
    drawn = R.ratio_map(subbasins, ratios, f"SST over record rain per basin inch, {data.label}")
    swatches = "".join(f'<li><svg viewBox="0 0 12 12" class="key"><rect class="rm-{c}" x="1" y="1" width="10" height="10"/></svg>{t}</li>'
                       for c, t in (("lo3", "below −15 %"), ("lo2", "−15 to −10"), ("lo1", "−10 to −5"), ("lo0", "−5 to 0"), ("hi0", "0 to +5"),
                                    ("hi1", "+5 to +10"), ("hi2", "+10 to +15"), ("hi3", "above +15 %")))
    return ('<h3 id="structure">Rain per basin inch</h3>'
            + _lead("This checks that transposed storms spread their rain over the sub-basins the way the record's storms do. Each "
                    "sub-basin is coloured by how much more (red) or less (blue) rain it gets per inch over the basin than in the record; "
                    "pale colours mean a good match.")
            + '<p>The mean sub-basin depth per inch of basin average, over basin storms deeper '
            f"than {_STORMS}, as SST over record. It measures the storms' spatial structure with the basin depth held fixed, so frequency and "
            f'rate play no part.</p><ul class="legend">{swatches}</ul><div class="pair"><figure><figcaption>{R.esc(data.label)}</figcaption>{drawn}</figure></div>')


@_section
def _section_correlation(data: Rain) -> str:
    """Return the intersite correlation clouds and their exponential fits."""
    clouds: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for r in data.rows("correlation"):
        clouds.setdefault((r["variant"], r["law"], r["kind"]), []).append((T.num(r["distance_km"]), T.num(r["r"])))
    fits = {(r["variant"], r["law"], r["kind"]): r for r in data.rows("correlation_fits")}
    _need(clouds)
    reach = 50 * math.ceil(max(_finite(x for pts in clouds.values() for x, _ in pts)) / 50.0)
    lowest = min(0.0, *_finite(y for pts in clouds.values() for _, y in pts))

    def fit_line(k: tuple[str, str, str]) -> list[tuple[float, float]]:
        r = _need(fits, k)
        c, length = T.num(r["c"]), T.num(r["length_km"])
        return [(float(h), c * math.exp(-h / length)) for h in range(0, reach + 1, 10)]

    charts = []
    for kind, title in (("ams", "Annual maxima"), ("event", f"Basin storms deeper than {_STORMS}")):
        por, sst = ("por", "", kind), (data.variant, data.law, kind)
        chart = R.plot_chart([("por", fit_line(por)), ("src", fit_line(sst))], f"Intersite correlation of {title}", "correlation", "Centroid distance (km)", "Correlation",
                             points=[("por", _need(clouds, por)), ("src", _need(clouds, sst))], xrange=(0, reach), yrange=(lowest, 1), point_radius=1.3)
        charts.append(f"<figure><figcaption>{title}, {R.esc(data.label)}</figcaption>{chart}</figure>")
    rows = "".join(f'<tr><th>{"Record" if v == "por" else R.esc(data.label)}</th><td>{kind}</td><td class="n">{T.num(r["c"]):.2f}</td>'
                   f'<td class="n">{T.num(r["length_km"]):,.0f}</td><td class="n">{T.num(r["mean_r"]):.2f}</td>'
                   f'<td class="n">{T.num(r["rmse"]):.3f}</td></tr>' for (v, law, kind), r in sorted(fits.items()) if v in ("por", data.variant) and law in ("", data.law))
    legend_items = R.key("por", f"{record_label(data)}, fit") + R.key("src", "SST, fit") + R.key("por", "Record pairs", False) + R.key("src", "SST pairs", False)
    years = _header_match(data, "correlation", r"(\d+) seeded Poisson years")
    seeded = f"{int(years):,} seeded Poisson years" if years else "seeded Poisson years"
    return ('<h3 id="correlation">Intersite correlation</h3>'
            + _lead("Correlation with distance measures storm width: how alike rainfall is at two sub-basins as the distance between them "
                    "grows. The SST's fitted line should follow the record's. An SST line that stays high for longer means transposed storms "
                    "are broader than the record's; one that falls faster means they are narrower.")
            + f'<p>Every pair of the {len(data.subbasins)} sub-basins, with the fit ρ = c exp(−h / L). The '
            f"SST's annual maxima come from {seeded}, the one sampled product here, because joint maxima have "
            "no exact form. The event correlations are exact.</p>"
            f'<ul class="legend">{legend_items}</ul><div class="pair">{"".join(charts)}</div>'
            '<div class="scroll"><table><thead><tr><th>Source</th><th>Kind</th><th class="n">c</th><th class="n">L (km)</th>'
            f'<th class="n">Mean ρ</th><th class="n">RMSE</th></tr></thead><tbody>{rows}</tbody></table></div>')


@_section
def _section_depth_area(data: Rain) -> str:
    """Return the depth-area relation at fixed AEP."""
    figures = []
    _need(data.anchors)
    for aep in (0.5, 0.1):
        por, sst = [], []
        for s in data.subbasins + list(data.scales):
            pair = data.anchors.get((data.variant, data.law, s, aep))
            if pair:
                sst.append((data.areas[s], pair[0]))
                por.append((data.areas[s], pair[1]))
        figures.append(f"<figure><figcaption>AEP {aep:g}, {R.esc(data.label)}</figcaption>" + R.plot_chart(
            [], f"Depth against area at AEP {aep:g}", "depth-area", "Area (mi²)", _depth_axis(data), points=[("por", por), ("src", sst)], logx=True, point_radius=1.3) + "</figure>")
    items = R.key("por", record_label(data), False) + R.key("src", "SST", False)
    return ('<h3 id="depth-area">Depth and area</h3>'
            + _lead("Depth falls as the area grows; these charts compare how fast, at the 2-year and 10-year AEPs, for the SST and the "
                    "record. The two clouds of points should overlap; an SST cloud that falls faster with area means its storms are too narrow.")
            + '<p>Depth at fixed AEP against area, over every sub-basin and gage scale. The record\'s '
            "depth is the Weibull depth of that scale's own maxima, so the two clouds share one ruler.</p>"
            f'<ul class="legend">{items}</ul><div class="pair">{"".join(figures)}</div>' + _section_arf(data))


@_section
def _section_arf(data: Rain) -> str:
    """Return the areal reduction factors of the record and the SST."""
    by: dict[tuple[str, float], list[tuple[float, float]]] = {}
    value = {}
    for r in _need(data.rows("arf")):
        if r["scale"] in data.areas:
            by.setdefault((r["variant"], T.num(r["aep"])), []).append((data.areas[r["scale"]], T.num(r["arf"])))
            value[(r["variant"], r["scale"], T.num(r["aep"]))] = T.num(r["arf"])
    shown = (data.variant, 0.5) in by
    figures = []
    for aep in (0.5, 0.1):
        points = [("por", [(math.log10(a), f) for a, f in by.get(("por", aep), [])])]
        if shown:
            points.append(("src", [(math.log10(a), f) for a, f in by.get((data.variant, aep), [])]))
        figures.append(f"<figure><figcaption>AEP {aep:g}</figcaption>" + R.plot_chart([], f"Areal reduction factor at AEP {aep:g}", "arf", "log10 area (mi²)", "ARF", points=points) + "</figure>")
    head = f'<th class="n">{R.esc(data.label)}</th>' if shown else ""
    body = []
    for s in _gage_ordered(data):
        cells = f'<td class="n">{_cell(value.get((data.variant, s, 0.5), math.nan), ".3f")}</td>' if shown else ""
        body.append(f'<tr><th>{R.esc(data.scales.get(s, s))}<small>{data.areas[s]:,.0f} mi²</small></th><td class="n">{_cell(value.get(("por", s, 0.5), math.nan), ".3f")}</td>{cells}</tr>')
    items = R.key("por", record_label(data), False) + (R.key("src", data.label, False) if shown else "")
    return (f"<h3>Areal reduction factors</h3><p>The ARF is a scale's depth at an AEP over the mean depth of its {_cell_name(data)}s at the same AEP. A low ARF means storms "
            "are narrow compared with the area. It measures the storms' spatial extent at fixed frequency, independent of the rate.</p>"
            f'<ul class="legend">{items}</ul><div class="pair">{"".join(figures)}</div>'
            f'<p>ARF at AEP 0.5:</p><div class="scroll"><table class="anchors"><thead><tr><th>Scale</th><th class="n">Record</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def _an(text: str) -> str:
    """Return the article of a number-led phrase."""
    return "an" if text.startswith(("8", "11", "18")) else "a"


@_section
def _section_domain(data: Rain) -> str:
    """Return the domain homogeneity maps and bands."""
    bands = _need(data.rows("homogeneity"))
    rows = [r for r in data.rows("domain_map") if r["in_domain"] == "1"]
    stride = data.setup.lattice_stride or (R.lattice_step(rows) if rows else None)

    def scaled(column: str) -> Callable[[dict[str, str]], float]:
        values = sorted(_finite(T.num(r[column]) for r in rows))
        lo, hi = values[int(0.02 * len(values))], values[int(0.98 * len(values))]
        return lambda r: min(1.0, max(0.08, (T.num(r[column]) - lo) / (hi - lo))) if hi > lo else 0.5

    def season(r: dict[str, str]) -> str:
        day = T.num(r["mean_day"])
        return "ss-djf" if day < 59 or day >= 334 else "ss-mam" if day < 151 else "ss-jja" if day < 243 else "ss-son"

    maps, swatches, grids = "", "", ""
    if rows:
        figures = [f"<figure><figcaption>{t}</figcaption>{R.lattice_map(rows, scaled(c), lambda r: 'lat', t, stride=stride)}</figure>"
                   for c, t in (("mean_ams_in", f"Mean {_duration(data)} annual maximum"), ("l_cv", "L-CV"), ("l_skew", "L-skewness"))]
        figures.append("<figure><figcaption>Mean date of the annual maximum</figcaption>"
                       + R.lattice_map(rows, lambda r: max(0.25, T.num(r["concentration"]) * 1.4), season, "Mean date of the annual maximum", stride=stride)
                       + "</figure>")
        maps = f'<div class="pair">{"".join(figures)}</div>'
        swatches = "".join(f'<li><svg viewBox="0 0 12 12" class="key"><rect class="ss-{c}" x="1" y="1" width="10" height="10"/></svg>{c.upper()}</li>'
                           for c in ("djf", "mam", "jja", "son"))
        swatches = f'<ul class="legend">{swatches}</ul>'
        column = {"atlas14-100": "atlas14_100_in", "aorc-2": "aorc_2_in", "aorc-10": "aorc_10_in", "aorc-mean": "aorc_mean_in"}.get(data.variant.split("-qc")[0])
        if column and column in rows[0]:
            grids = f"<figure class=\"solo\"><figcaption>{R.esc(data.label)} normal grid</figcaption>{R.lattice_map(rows, scaled(column), lambda r: 'lat', 'Normal grid', stride=stride)}</figure>"
    body = "".join(f'<tr><th>{R.esc(r["band"])}</th><td class="n">{r["sites"]}</td><td class="n">{T.num(r["mean_ams_in"]):.2f}</td>'
                   f'<td class="n">{T.num(r["l_cv"]):.3f}</td><td class="n">{T.num(r["t3"]):.3f}</td><td class="n">{T.num(r["t4"]):.3f}</td>'
                   f'<td class="n">{T.num(r["mean_day"]):.0f}</td><td class="n">{100 * T.num(r["discordant_share"]):.0f} %</td>'
                   f'<td class="n">{T.num(r["h1"]):.1f}</td></tr>' for r in bands)
    spacing = f"{stride * data.setup.cell_km:g}-km lattice" if stride and data.setup.cell_km else "lattice"
    return ('<h3 id="domain">Domain homogeneity</h3>'
            + _lead("Moving storms between parts of the transposition domain assumes rainfall behaves alike across it; this section tests "
                    "that. The maps show the record's mean annual maximum, its variability (L-CV, the L-moment coefficient of variation), its "
                    "skew and its season over the domain. In the table, H1 (the Hosking-Wallis heterogeneity measure) below 2 reads as alike; "
                    "the bands run outward from the basin, so a high H1 far out says the edge reaches unlike rainfall.")
            + f'<p>Sites on {_an(spacing)} {spacing} of the transposition domain, each the {data.setup.record_years} annual maxima of one '
            f"{_cell_name(data)}. Darker means higher; in the date map, darker means a tighter season. H1 above 2 is the usual mark of a "
            "heterogeneous region, and neighbouring sites are correlated, so H1 understates it here.</p>"
            f"{maps}{swatches}{grids}"
            '<div class="scroll"><table><thead><tr><th>Distance from basin</th><th class="n">Sites</th><th class="n">Mean AMS (in)</th><th class="n">L-CV</th>'
            '<th class="n">τ3</th><th class="n">τ4</th><th class="n">Mean day</th><th class="n">Discordant</th><th class="n">H1</th></tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


@_section
def _section_lmoments(data: Rain) -> str:
    """Return the L-moment ratio diagram."""
    rows = _need(data.rows("lmoments"))
    sites = [r for r in rows if r["scale"] != BASIN]
    por = [(T.num(r["t3"]), T.num(r["t4"])) for r in sites if r["variant"] == "por"]
    sst = [(T.num(r["t3"]), T.num(r["t4"])) for r in sites if r["variant"] == data.variant and r["law"] == data.law]
    basin = {r["variant"]: (T.num(r["t3"]), T.num(r["t4"])) for r in rows if r["scale"] == BASIN and r["law"] in ("", data.law)}
    marks = [(kind, [basin[variant]]) for kind, variant in (("obs", "por"), ("mod", data.variant)) if variant in basin]
    lines = []
    for (_, coefficients), css in zip(L_CURVES, ("c1", "c2", "c3", "c4", "c5"), strict=True):
        lines.append((css, [(t / 100.0, sum(a * (t / 100.0) ** i for i, a in enumerate(coefficients))) for t in range(-5, 46, 2)]))
    every = por + sst + [p for _, pts in marks for p in pts]
    xs, ys = _finite(x for x, _ in every), _finite(y for _, y in every)
    chart = R.plot_chart(lines, "L-moment ratio diagram", "lmoment", "L-skewness", "L-kurtosis", points=[("por", por), ("src", sst)],
                         xrange=(min(_LMOMENT_X[0], *xs), max(_LMOMENT_X[1], *xs)), yrange=(min(_LMOMENT_Y[0], *ys), max(_LMOMENT_Y[1], *ys)), point_radius=1.3,
                         marks=marks)
    measured = [r for r in sites if r["variant"] == "por" and math.isfinite(T.num(r["discordancy"]) if r["discordancy"] else math.nan)]
    critical = _discordant_above(len(measured))
    discordant = [r for r in measured if T.num(r["discordancy"]) > critical]
    shown = f"{critical:.3f}".rstrip("0").rstrip(".")
    discordancy = (f"Record sub-basins with discordancy above {shown} (Hosking and Wallis's critical value for {len(measured)} sites): "
                   f"{', '.join(R.esc(r['scale'].replace('_', ' ')) for r in discordant) or 'none'}." if measured else
                   "No record sub-basin's discordancy could be measured.")
    items = ((R.key("por", "Record sub-basins", False) + R.key("src", data.label, False)) if sites else "") + (
        '<li><svg viewBox="0 0 12 12" class="key"><circle class="m-obs" cx="6" cy="6" r="3"/></svg>Record, basin</li>' if "por" in basin else "") + (
        f'<li><svg viewBox="0 0 12 12" class="key"><path class="m-mod" d="M6 2.4L9.2 8.2L2.8 8.2Z"/></svg>{R.esc(data.label)}, basin</li>' if data.variant in basin else "") + "".join(
        R.key(css, name) for (name, _), css in zip(L_CURVES, ("c1", "c2", "c3", "c4", "c5"), strict=True))
    share = basin_gev_share(data)
    reading = (f" The basin's SST point lies {share:+.2f} of the way from the GEV line toward GLO, where 0 is on the line and 1 on GLO: Poisson storms over a "
               "threshold below the annual maxima give GEV annual maxima, and a catalog cut off inside them drifts toward GLO.") if math.isfinite(share) else ""
    mc = ", for a Monte Carlo run too," if curve_method(data) == "monte-carlo" else ""
    lead = _lead("This diagram compares the shape of the annual-maximum distributions, SST against record, by plotting skewness against "
                 "kurtosis (as L-moment ratios). Points near each other mean similar shapes. The basin's SST point should sit on or below the "
                 "GEV line (generalized extreme value); drifting toward GLO (generalized logistic) means the catalog holds too few storms a year.")
    return ('<h3 id="lmoments">L-moment ratios</h3>' + lead + '<p>The sub-basins are nested and correlated, so their points are descriptive. SST points '
            f"come{mc} from the exact CDF, the record's from {data.setup.record_years} years, so the record's scatter is mostly sampling.{reading} "
            f"{discordancy}</p>"
            f'<ul class="legend">{items}</ul><figure class="solo">{chart}</figure>')


def basin_gev_share(data: Rain) -> float:
    """Return how far the basin's SST L-moment point lies from the GEV line toward the GLO line, at its own L-skewness.

    Parameters
    ----------
    data : Rain
        The run's data.

    Returns
    -------
    float
        0 on the GEV line, 1 on the GLO line, negative below the GEV line; NaN without the basin's row.
    """
    row = next((r for r in data.rows("lmoments") if r["scale"] == BASIN and r["variant"] == data.variant and r["law"] == data.law), None)
    if row is None:
        return math.nan
    t3, t4 = T.num(row["t3"]), T.num(row["t4"])
    gev, glo = (sum(a * t3 ** i for i, a in enumerate(dict(L_CURVES)[name])) for name in ("GEV", "GLO"))
    return (t4 - gev) / (glo - gev)


@_section
def _section_split(data: Rain) -> str:
    """Return the normal grid's stability, when the run's grid comes from the record."""
    grid = data.variant.split("-qc")[0]
    r = _need([r for r in data.rows("grid_stability") if grid == r["grid"]])[0]
    return ('<h3 id="split">Normal grid stability</h3><p>Whether the normal grid, which rescales each transposed storm, reflects climate rather than '
            "a few storms: the grid is fitted to the odd and to the even years alone and the curves compared. A small spread says it holds the climatology.</p>"
            '<div class="scroll"><table class="anchors"><thead><tr><th class="n">Grid odd/even RMS, domain</th><th class="n">Same, basin</th><th class="n">Curve spread at AEP 0.5, median</th><th class="n">Largest</th><th class="n">Rate spread</th></tr></thead><tbody>'
            f'<tr><td class="n">{T.num(r["grid_rms_percent"]):.1f} %</td><td class="n">{T.num(r["basin_rms_percent"]):.1f} %</td><td class="n">{T.num(r["curve_spread_median"]):.1f} %</td>'
            f'<td class="n">{T.num(r["curve_spread_max"]):.1f} %</td><td class="n">{T.num(r["lambda_spread"]):.1f} %</td></tr></tbody></table></div>' + _smoothing(data, grid))


def _smoothing(data: Rain, grid: str) -> str:
    """Return the grid's smoothing width and the split-year test that chose it; nothing for a grid that predates the test."""
    record = data.grids.get("grids", {}).get(grid, {})
    if "smooth_rule" not in record:
        return ""
    width, spreads = record["smooth_km"], record["smooth_spread"]
    if not spreads:
        rule = str(record.get("smooth_rule") or "")
        why = (f"its width is {R.esc(rule)}" if rule and not rule.startswith("split-year test") else
               "with no sub-basins there is no split-year test to choose the width")
        return f"<p>The grid is smoothed by a Gaussian of {width:g} km: {why}.</p>"
    head = "".join(f'<th class="n">{float(km):g} km</th>' for km in spreads)
    cells = "".join(f'<td class="n">{"<b>" if float(km) == width else ""}{100 * value:.1f} %{"</b>" if float(km) == width else ""}</td>' for km, value in spreads.items())
    return (f"<p>The grid is smoothed by a Gaussian of {width:g} km, the width the split-year test keeps: each half's grid, smoothed, is compared over every sub-basin "
            "with the other half's cells as they are. Too wide a filter flattens a gradient the sub-basins hold; too narrow a one keeps the halves' sampling noise. "
            "The spread of the ratio across the sub-basins:</p>"
            f'<div class="scroll"><table class="anchors"><thead><tr>{head}</tr></thead><tbody><tr>{cells}</tr></tbody></table></div>')


def _rate_tables(data: Rain, rows: list[dict[str, str]]) -> str:
    """Return the table of the calibrated rate by scale."""
    body = "".join(f'<tr><th>{R.esc(data.scales.get(r["scale"], r["scale"]))}</th><td class="n">{T.num(r["g6"]):.1f}</td>'
                   f'<td class="n">{T.num(r["g6_ratio"]):.2f} <small>[{T.num(r["ratio_p05"]):.2f}, {T.num(r["ratio_p95"]):.2f}]</small></td>'
                   f'<td class="n">{T.num(r["mle"]):.1f} <small>[{T.num(r["mle_p05"]):.1f}, {T.num(r["mle_p95"]):.1f}]</small></td>'
                   f'<td class="n">{T.num(r["shape_p"]):.2f}</td></tr>' for r in rows)
    return ('<h3>Rate by scale</h3><div class="scroll"><table><thead><tr><th>Scale</th><th class="n">Calibrated λ</th>'
            '<th class="n">Ratio to basin [90 %]</th><th class="n">Storm-count λ [90 %]</th><th class="n">Shape p</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>'
            '<p class="note">Shape p is each scale\'s own test. The check grades the smallest of them times the number of scales tested '
            "(Bonferroni–Holm, capped at 1), since across many scales a small p turns up by chance.</p>")


@_section
def _section_lambda(data: Rain) -> str:
    """Return the rate diagnostics under the Poisson arrival model."""
    anchor_rows = "".join(f'<tr><td class="n">{T.num(r["anchor_t_years"]):g}</td>'
                          f'<td class="n">{T.num(r["anchor_depth_in"]):.2f}</td><td class="n">{T.num(r["severity"]):.5f}</td>'
                          f'<td class="n">{T.num(r["lambda_t_per_year"]):.1f}{"" if r["in_set"] == "True" else " <small>diag</small>"}</td></tr>'
                          for r in data.rows("lambda_anchors") if r["variant"] == data.variant and r["law"] == data.law)
    rows = sorted((r for r in data.rows("lambda_scales") if r["variant"] == data.variant and r["law"] == data.law and r["scale"] in data.areas), key=lambda r: -data.areas[r["scale"]])
    rates = _section_rates(data)
    if not (anchor_rows or rows or rates):
        raise _Missing
    anchors = (f'<details class="sub"><summary>Calibration anchors</summary><div class="scroll"><table><thead><tr><th class="n">T (yr)</th><th class="n">Q (in)</th>'
               f'<th class="n">S(Q)</th><th class="n">λ<sub>T</sub></th></tr></thead><tbody>{anchor_rows}</tbody></table></div></details>') if anchor_rows else ""
    lead = _lead("The storm rate (λ, storms a year) scales the whole frequency curve, so one rate should fit the record at every depth and "
                 "every area. In the storm-rate charts the record's storms (dots or line) and the SST's rate should run together across depths; "
                 "a flat line in the rate-by-anchor chart and ratios near 1 in the rate-by-scale table mean one rate fits.",
                 _rate_sentence(data))
    return (f'<h3 id="lambda">Storm rate and its calibration</h3>{lead}<p>{_process_text(data)} The calibrated rate reads {_order_statistics(data)} order statistics of the basin\'s annual maxima; each curve '
            f"uses its own.{_rate_used_text(data)} The table below it asks whether one λ fits every scale: a ratio near 1 says yes. The storm-count λ uses "
            f"every storm deeper than {_STORMS}, and its shape test asks whether the catalog's depth distribution fits at that scale.</p>"
            + rates + anchors + _anchor_sets(data) + (_rate_tables(data, rows) if rows else ""))


def _process_text(data: Rain) -> str:
    """Return the arrival process of the curves in words, from the recipe; a process the rainfall path cannot run is named as not used."""
    process = data.recipe.arrivals.process
    if process == "poisson":
        return "Storms arrive as a Poisson process."
    if process in sst_recipe.YEAR_LAYOUTS:
        return (f"The recipe names the {process} layout of events into record water years, which the rainfall path's exact curves cannot "
                "lay, so these curves use Poisson arrivals and do not reflect it.")
    return (f"Storms arrive by the {process.replace('-', ' ')} count law of the record's basin storms, its shape fitted to the record "
            "and its mean calibrated; each curve reads it as AEP = 1 − G(1 − S(x))"
            + (", each pair by its basin depth class." if process == "water-year-coupled" else "."))


def _rate_used_text(data: Rain) -> str:
    """Return which rate the run's curve uses when it is not the calibrated one."""
    if data.recipe.arrival_rate:
        return f" This run fixes its rate at {data.recipe.arrival_rate:g} storms a year instead, so the calibration here is a diagnostic only."
    if data.recipe.arrivals.rate == "counted":
        return f" This run takes the counted rate instead: the record's basin storms deeper than {_STORMS} over its years and the catalog's exact share of pairs deeper than that."
    return ""


def _anchor_sets(data: Rain) -> str:
    """Return the rate and the curves' fit to the record under each anchor set the study names; nothing without sets."""
    rows = [r for r in data.rows("anchor_sets") if r["variant"] == data.variant and r["law"] == data.law]
    if not rows:
        return ""
    sets: dict[str, dict[float, dict[str, str]]] = {}
    for r in rows:
        sets.setdefault(r["set"], {})[T.num(r["aep"])] = r
    aeps = sorted({T.num(r["aep"]) for r in rows}, reverse=True)
    sub_aeps = [a for a in (0.5, 0.1) if a in aeps]

    def signed(value: str) -> str:
        number = T.num(value)
        return f"{number:+.1f} %" if math.isfinite(number) else "–"

    head = ("".join(f'<th class="n">Basin, AEP {a:g}</th>' for a in aeps)
            + "".join(f'<th class="n">Sub-basins, AEP {a:g}</th>' for a in sub_aeps if data.subbasins))
    body = ""
    for name, by_aep in sets.items():
        first = next(iter(by_aep.values()))
        label = f"{R.esc(name)}{' <small>run</small>' if name == CALIBRATION_ANCHORS else ''}"
        body += (f'<tr><th>{label}</th><td>{R.esc(first["anchors_t"])}</td><td class="n">{T.num(first["lambda_per_year"]):.1f}</td>'
                 f'<td class="n">×{T.num(first["lambda_ratio"]):.3f}</td>'
                 + "".join(f'<td class="n">{signed(by_aep[a]["basin_percent"])}</td>' for a in aeps)
                 + "".join(f'<td class="n">{signed(by_aep[a]["subbasin_median_percent"])}</td>' for a in sub_aeps if data.subbasins) + "</tr>")
    own = ("The rate is calibrated on the anchors of the row marked run." if rate_kind(data) == "calibrated" else
           f"This run's rate is {rate_kind(data)}, not calibrated; the row marked run is the calibration the study names, shown for comparison.")
    return (f'<h3 id="anchor-sets">Anchor sensitivity</h3><p>{own} Each other set gives its own '
            "rate, and the curves are read again at it: a rate scales the exact survival and leaves its shape, so this needs no new measure. "
            "The percent is the SST's depth over the record's at the AEP; for the sub-basins, their median. A rate moves the whole curve along the "
            "probability axis and cannot change its slope, so a set that mends the frequent end by breaking the rare end says the slope is off, "
            "not the rate. The other checks at a set need a run with it as the study file's anchors_t.</p>"
            f'<div class="scroll"><table><thead><tr><th>Set</th><th>T (yr)</th><th class="n">λ</th><th class="n">Rate over run</th>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def _storm_count_charts(data: Rain) -> tuple[list[str], list[str]]:
    """Return the charts of the record's yearly storm counts and of the counts by water year."""
    counts: dict[float, dict[int, int]] = {}
    for r in data.rows("por_storm_counts"):
        if r["scale"] == BASIN:
            counts.setdefault(T.num(r["depth_above_in"]), {}).setdefault(int(r["water_year"]), int(r["storms"]))
    pmf_charts, year_charts = [], []
    for depth in DEPTH_CLASSES:
        by_year = counts.get(depth, {})
        if not by_year:
            continue
        values = list(by_year.values())
        mean = sum(values) / len(values)
        top = max(values)
        observed = [(float(k), values.count(k) / len(values)) for k in range(top + 1)]
        poisson = [(float(k), math.exp(-mean) * mean ** k / math.factorial(k)) for k in range(top + 1)]
        pmf_charts.append(f"<figure><figcaption>Storms deeper than {depth:g} in per year</figcaption>"
                          + R.bar_chart([("por", observed), ("src", poisson)], f"Yearly count of storms deeper than {depth:g} in", "count-pmf", "Storms in a year", "Share of years") + "</figure>")
        years = sorted(by_year)
        ticks = [(float(y), str(y)) for y in years if y % 10 == 0]
        year_charts.append(f"<figure><figcaption>Storms deeper than {depth:g} in, by water year</figcaption>"
                           + R.bar_chart([("por", [(float(y), float(by_year[y])) for y in years])], f"Storms deeper than {depth:g} in by water year", "count-year", "Water year", "Storms",
                                         line=[(float(years[0]), mean), (float(years[-1]), mean)], ticks=ticks) + "</figure>")
    return pmf_charts, year_charts


@_section
def _section_rates(data: Rain) -> str:
    """Return the arrival-rate plots: rate curves, forest plots, anchors, count distribution and the yearly counts."""
    rates: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for r in _need(data.rows("rate_curves")):
        rates.setdefault((r["variant"], r["law"], r["scale"]), []).append((T.num(r["depth_in"]), T.num(r["per_year"])))
    depths = _finite(x for pts in rates.values() for x, _ in pts)

    def rate_chart(scale: str, title: str) -> str:
        lines = [("por", rates.get(("por", "", scale), [])), ("src", rates.get((data.variant, data.law, scale), []))]
        return f"<figure><figcaption>{R.esc(title)}</figcaption>" + R.plot_chart(lines, f"Storms per year above a depth at {title}", "rate-curve",
                                                                                 _depth_axis(data), "Storms per year", logy=True, xrange=(min(depths), max(depths))) + "</figure>"

    scales = _gage_ordered(data)[:4]
    curves = "".join(rate_chart(s, data.scales[s]) for s in scales)
    rows = sorted((r for r in data.rows("lambda_scales") if r["variant"] == data.variant and r["law"] == data.law and r["scale"] in data.areas), key=lambda r: -data.areas[r["scale"]])
    base = next((T.num(r["mle"]) for r in rows if r["scale"] == BASIN), math.nan)
    chart_rows = [(data.scales.get(r["scale"], r["scale"])[:22], [("nr", T.num(r["g6_ratio"]), T.num(r["ratio_p05"]), T.num(r["ratio_p95"])),
                                                                 ("fr", T.num(r["mle"]) / base, T.num(r["mle_p05"]) / base, T.num(r["mle_p95"]) / base)])
                  for r in rows if r["scale"] != BASIN]
    forests = ""
    if chart_rows and math.isfinite(base):
        forest = R.forest_chart(chart_rows, f"Rate ratio to the basin, {data.label}", "λ at the scale over λ at the basin")
        forest_key = '<ul class="legend">' + R.key("nr", "Calibrated ratio, 90 % interval") + R.key("fr", "Storm-count ratio, 90 % interval") + "</ul>"
        forests = ("<h3>One rate across scales</h3><p>A ratio of 1 means the basin's λ fits the scale.</p>" + forest_key
                   + f'<div class="pair"><figure><figcaption>{R.esc(data.label)}</figcaption>{forest}</figure></div>')
    anchors = sorted((T.num(r["anchor_t_years"]), T.num(r["lambda_t_per_year"])) for r in data.rows("lambda_anchors") if r["variant"] == data.variant and r["law"] == data.law)
    by_anchor = ""
    if anchors:
        anchor_chart = R.plot_chart([("src", anchors)], "λ implied at each anchor return period", "lambda-anchor", "Anchor T (yr)", "λ per year", points=[("src", anchors)])
        by_anchor = f"<h3>Rate by anchor</h3><p>A flat line means the catalog's depth distribution has the record's shape.</p><figure class=\"solo\">{anchor_chart}</figure>"
    pmf_charts, year_charts = _storm_count_charts(data)
    clustering = ""
    if pmf_charts:
        pmf_key = ('<ul class="legend"><li><svg viewBox="0 0 12 12" class="key"><rect class="bar-por" x="1" y="1" width="10" height="10"/></svg>Record</li>'
                   '<li><svg viewBox="0 0 12 12" class="key"><rect class="bar-src" x="1" y="1" width="10" height="10"/></svg>Poisson with the same mean</li></ul>')
        clustering = ("<h3>Clustering of storms</h3><p>The Poisson bars show what an independent-years model gives for the record's mean. The record has more empty and more busy years.</p>"
                      + pmf_key + f'<div class="pair">{"".join(pmf_charts)}</div><div class="pair">{"".join(year_charts)}</div>')
    curve_key = '<ul class="legend">' + R.key("por", record_label(data)) + R.key("src", data.label) + "</ul>"
    touches = (f"This is the whole rate curve that the calibration touches at {_order_statistics(data)} points on the annual maxima." if rate_kind(data) == "calibrated"
               else f"The SST line uses this run's {rate_kind(data)} rate.")
    return (f"<h3>Storm rate by depth</h3><p>Storms per year above each depth: the record's declustered storms at the scale against λ S(x). {touches}</p>" + curve_key + f'<div class="pair">{curves}</div>'
            + forests + by_anchor + clustering)


@_section
def _section_dispersion(data: Rain) -> str:
    """Return the storm-count dispersion and the temporal concentration."""
    rows = [r for r in data.rows("dispersion") if T.num(r["depth_above_in"]) >= DEPTH_CLASSES[1] and r["scale"] in data.areas]
    rows.sort(key=lambda r: (-data.areas[r["scale"]], T.num(r["depth_above_in"])))
    timing = data.rows("timing")
    if not (rows or timing):
        raise _Missing
    body = "".join(f'<tr><th>{R.esc(data.scales.get(r["scale"], r["scale"]))}<small>above {T.num(r["depth_above_in"]):g} in</small></th>'
                   f'<td class="n">{T.num(r["mean"]):.2f}</td><td class="n">{T.num(r["dispersion"]):.2f}</td><td class="n">{T.num(r["p"]):.3f}</td>'
                   f'<td class="n">{T.num(r["none_observed"]):.2f}</td><td class="n">{T.num(r["none_poisson"]):.2f}</td></tr>' for r in rows)
    shares = "".join(f'<tr><th>{R.esc(r["source"])}</th><td class="n">{r["storms"]}</td><td class="n">{T.num(r["peak_24h_share_p25"]):.2f}</td>'
                     f'<td class="n">{T.num(r["peak_24h_share_p50"]):.2f}</td><td class="n">{T.num(r["peak_24h_share_p75"]):.2f}</td>'
                     f'<td class="n">{T.num(r["peak_hour_share_p50"]):.3f}</td></tr>' for r in timing)
    counts = ('<p>A Poisson year has dispersion 1. Above 1, large storms cluster in wet years, '
              "so the record has more years with none than Poisson years do.</p>"
              '<div class="scroll"><table><thead><tr><th>Scale</th><th class="n">Storms per year</th><th class="n">Dispersion</th><th class="n">p</th>'
              f'<th class="n">Years with none</th><th class="n">Poisson</th></tr></thead><tbody>{body}</tbody></table></div>') if rows else ""
    concentration = (f"<p>Share of a storm's {_duration(data)} basin depth that falls in its wettest 24 hours, storms deeper than {_STORMS}:</p>"
                     '<div class="scroll"><table><thead><tr><th>Source</th><th class="n">Storms</th><th class="n">P25</th><th class="n">Median</th><th class="n">P75</th>'
                     f'<th class="n">Peak hour</th></tr></thead><tbody>{shares}</tbody></table></div>') if timing else ""
    lead = _lead("The SST assumes large storms come independently year to year (Poisson years); the counts test that, and the timing "
                 "shows how sharply storms peak. Dispersion (the variance of a year's storm count over its mean) near 1 means storms arrive "
                 "independently; well above 1 means wet years bunch them, which the rainfall curves here do not change but routed flood runs "
                 "may need." + (" The timing table compares how sharply storms peak." if timing else ""))
    return f'<h3 id="dispersion">Storm counts and timing</h3>{lead}{counts}{concentration}'


def _table_block(heading: str, body: str) -> str:
    """Return a table in its scroller; empty without rows."""
    return f'<div class="scroll"><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>' if body else ""


@_section
def _section_quality(data: Rain) -> str:
    """Return the QA/QC of the catalog and the record: what was checked, found and corrected."""
    lead = _lead("The catalog and the record are screened automatically for bad values (data QA/QC); this part says what the screening "
                 "found and what it corrected. A pass means nothing was found. Errors are corrected before any curve is drawn; warnings are "
                 "left as found for a reviewer, and the storms behind them are listed so they can be checked by eye.")
    return '<h3 id="quality">Data QA/QC</h3>' + lead + _quality_body(data)


def _quality_body(data: Rain) -> str:
    """Return the findings of the QA/QC."""
    rule_rows = _need(data.rows("qaqc_rules"))
    checks = "".join(f'<tr><th>{R.esc(r["check"])}</th><td><span class="chip {_RESULT_CHIPS.get(r["result"], "none")}">{R.esc(r["result"])}</span></td>'
                     f'<td class="wide">{R.esc(r["detail"])}</td></tr>' for r in data.rows("qaqc_checks"))
    rules = "".join(f'<tr><th>{R.esc(_RULE_TEXT.get(r["rule"], r["rule"]))}</th><td>{R.esc(r["severity"])}</td><td class="n">{r["identified"]}</td>'
                    f'<td class="n">{r["corrected"]}</td><td class="n">{r["storms"]}</td>'
                    f'<td class="n">{R.fmt_fixed(T.num(r["largest_in"]), 1) if r["largest_in"] else "–"}</td></tr>' for r in rule_rows)
    storms = "".join(f'<tr><th>{R.esc(r["storm_date"])}</th><td class="n">{r["storm"]}</td><td class="n">{r["errors"]}</td><td class="n">{r["warnings"]}</td>'
                     f'<td class="n">{T.num(r["largest_found_in"]):.1f}</td><td class="n">{T.num(r["largest_after_in"]):.1f}</td></tr>' for r in data.rows("qaqc_storms"))
    settings = data.qaqc.get("settings", {})
    props = "".join(f'<tr><th><code>{R.esc(k)}</code></th><td class="n">{R.esc(v)}</td></tr>' for k, v in sorted(settings.items()))
    record = "".join(f'<tr><th>{R.esc(r["stamp"])}</th><td>{R.esc(r["subbasin"].replace("_", " "))}</td><td class="n">{T.num(r["found_in"]):.2f}</td>'
                     f'<td class="n">{T.num(r["written_in"]):.2f}</td></tr>' for r in data.rows("record_patch"))
    ams = "".join(f'<tr><th>{R.esc(r["scale"].replace("_", " "))}</th><td class="n">{r["year"]}</td><td class="n">{T.num(r["ams_found_in"]):.2f}</td>'
                  f'<td class="n">{T.num(r["ams_in"]):.2f}</td></tr>' for r in data.rows("por_ams") if abs(T.num(r["ams_found_in"]) - T.num(r["ams_in"])) > 0.05)
    effect = sorted(data.rows("qaqc_effect"), key=lambda r: -abs(T.num(r["change_percent"])))
    effect_rows = "".join(f'<tr><th>{R.esc(data.scales.get(r["scale"], r["scale"]).replace("_", " "))}</th><td class="n">{"deepest pair" if T.num(r["aep"]) == 0 else r["aep"]}</td>'
                          f'<td class="n">{T.num(r["found_in"]):.2f}</td><td class="n">{T.num(r["corrected_in"]):.2f}</td><td class="n">{T.num(r["change_percent"]):+.1f} %</td></tr>'
                          for r in effect[:10])
    effect_table = ("<p>The largest changes the corrections made to any curve:</p>"
                    + _table_block('<th>Scale</th><th class="n">AEP</th><th class="n">As found (in)</th><th class="n">Corrected (in)</th><th class="n">Change</th>', effect_rows)) if effect_rows else ""
    spikes = data.grids.get("spikes_replaced", {})
    stack = (f"<p>The record's cell maxima had {sum(spikes.values()):,} cell-years replaced by their local median, "
             f"{max(spikes.values()):,} of them in {max(spikes, key=spikes.get)}.</p>") if spikes else ""
    corrections = ""
    if record or ams:
        corrections = ("<h3>Corrections to the record</h3><p>Sub-basin hours corrected in the forcing record. A period-of-record run on the uncorrected forcing carries these values.</p>"
                       + _table_block('<th>Hour</th><th>Sub-basin</th><th class="n">Found (in)</th><th class="n">Written (in)</th>', record)
                       + _table_block('<th>Annual maximum</th><th class="n">Year</th><th class="n">Found (in)</th><th class="n">Corrected (in)</th>', ams))
    totals = "".join(f'<tr><th>{R.esc(r["storm_date"])}</th><td class="n">{r["storm"]}</td><td class="n">{r["row"]}, {r["column"]}</td>'
                     f'<td class="n">{T.num(r["found_in"]):.2f}</td><td class="n">{T.num(r["written_in"]):.2f}</td>'
                     f'<td class="n">{T.num(r["neighbour_median_in"]):.2f}</td><td class="n">{R.esc(r["ratio"])}</td></tr>'
                     for r in data.rows("qaqc_totals"))
    rule = _header_match(data, "qaqc_totals", r"(rule total_isolated correct: .*)") if totals else ""
    isolated = ("<h3>Storm totals corrected</h3><p>Cells whose storm total stood far above their neighbours after the hourly repair, "
                f"a spike under the hourly floor every hour; each cell's hours took their neighbours' hourly median ({R.esc(rule)}).</p>"
                + _table_block('<th>Storm date</th><th class="n">Storm</th><th class="n">Row, column</th><th class="n">Found (in)</th>'
                               '<th class="n">Written (in)</th><th class="n">Neighbour median (in)</th><th class="n">Ratio</th>', totals)) if totals else ""
    found = ("<h3>Storms with a finding</h3>" + _table_block(
        '<th>Storm date</th><th class="n">Storm</th><th class="n">Errors</th><th class="n">Warnings</th><th class="n">Largest found (in/hr)</th><th class="n">Largest left</th>', storms)) if storms else ""
    properties = (f'<details class="sub"><summary>Properties of this run</summary><div class="scroll"><table><tbody>{props}</tbody></table></div></details>') if props else ""
    return ('<p>Every curve on this page reads the corrected catalog and the corrected record. Errors are corrected and '
            "logged value by value in a patch, so the repair can be audited or undone; warnings stay as found for a reviewer. The catalog blob "
            "keeps its bytes and fingerprints. The checks and their properties are settings of the QA/QC step, listed below.</p>"
            + _table_block("<th>Check</th><th>Result</th><th>Detail</th>", checks)
            + "<h3>Identified and corrected</h3>"
            + _table_block('<th>Rule</th><th>Severity</th><th class="n">Identified</th><th class="n">Corrected</th><th class="n">Storms or sites</th><th class="n">Largest (in)</th>', rules)
            + found + isolated + corrections + stack + effect_table + properties)


def _section_method(data: Rain) -> str:
    """Return the method and the limits."""
    width = _header_match(data, "curves", r"bin ([0-9.]+) in")
    edges = f"{width}-in bin edges" if width else "their bin edges"
    formed = _header_match(data, "por_ams", r"record: ([^;]* hourly store, [^;]*), fingerprint")
    gaps = _header_match(data, "por_ams", r"; (\d+ hours with a missing cell, read as zero)")
    record = (f"<li>The study has no record of its own, so its record is formed from the store the catalog was built from: {R.esc(formed)}. {R.esc(gaps)}. A basin average on the store's full "
              "1-km grid with its own mask differs slightly.</li>") if formed else ""
    if curve_method(data) == "monte-carlo":
        years = simulated_years(data)
        curves = (f"<li>Curves are naive Monte Carlo: the Weibull quantiles of the annual maxima of {years:,} simulated Poisson years, so they carry "
                  f"sampling noise and stop near AEP 1/{years + 1:,}. Curves also end at the catalog's deepest pair, a property of a finite catalog, not a "
                  "meteorological limit.</li>")
        driver = (f"<li>One uncertainty driver: every SST limit on this page is the 90 % order-statistic range of each quantile over the {years:,} "
                  "simulated years. It shows the simulation's sampling noise alone, not the uncertainty of the record or the effective record "
                  "length; the uncertainty method named in Run setup is not used.</li>")
        sampled = ("<li>Sampled products: the curves, their range and the annual-maximum correlations come from seeded simulated years. The fit "
                   "test, the L-moments, the storm rates and the storm structure read the exact distribution.</li>")
    else:
        curves = (f"<li>Curves are exact at {edges}: AEP = 1 − exp(−λ S(x)), S the survival of every (storm, placement) pair at the scale. Curves end "
                  "at the catalog's deepest pair, a property of a finite catalog, not a meteorological limit.</li>")
        driver = (f"<li>One uncertainty driver: every SST limit on this page, in every chart and table, is the {R.esc(_band_text(data))}, the method "
                  f"named in Run setup ({R.esc(data.recipe.uncertainty.flat_method)}). No other method's limits are mixed in.</li>")
        sampled = "<li>Sampled products: annual-maximum correlations come from seeded synthetic years. Everything else is exact.</li>"
    rate = {"calibrated": (f"<li>The rate is calibrated to the basin's annual maxima at {_calibration_text(data)}, so the basin match at those AEPs is "
                           "built in. The tests are the slope and the other scales.</li>"),
            "counted": (f"<li>The rate is counted from the record's basin storms deeper than {_STORMS}, not fitted to the annual maxima, so the basin "
                        "match at every AEP is a test.</li>"),
            "fixed": (f"<li>The rate is fixed by the recipe at {data.recipe.arrival_rate or 0:g} storms a year, not fitted to the record, so the "
                      "curves' level follows that choice and the basin match is a test of it.</li>")}[rate_kind(data)]
    return (_part(data, "method") + '<ul class="list">' + record + curves +
            f'<li>The {R.esc(data.setup.record)} record is taken as the truth. It has {data.setup.record_years} years, so ranges and p-values are pointwise or per site unless they say otherwise.</li>'
            + rate + driver + sampled +
            "<li>QA/QC screens hours and cells. It cannot see a spatially coherent error, and a screen can repair a real extreme core; the storm list is there for review.</li>"
            "<li>Thresholds are settings of the report (<code>CheckSettings</code>), so a study can tighten or loosen them.</li></ul>")


STYLE = P.STYLE + NAV_STYLE + U.PANEL_STYLE + """
:root{--c-src:#00877a;--c-a14:#2f6fd0;--c-ao2:#a0349e;--c-por:#b5650f;--c-g1:#7a8a90}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--c-src:#3fc0b6;--c-a14:#7fa0f5;--c-ao2:#e88cba;--c-por:#e09a3c;
--c-g1:#9bb0b6}}
:root[data-theme="dark"]{--c-src:#3fc0b6;--c-a14:#7fa0f5;--c-ao2:#e88cba;--c-por:#e09a3c;--c-g1:#9bb0b6}
.ln-src{stroke:var(--c-src);stroke-width:2.2}.ln-srcs{stroke:var(--c-src);stroke-width:1.5;stroke-dasharray:2 2.5}
.ln-a14{stroke:var(--c-a14);stroke-width:1.8;stroke-dasharray:6 3}.ln-ao2{stroke:var(--c-ao2);stroke-width:2}
.ln-aom{stroke:var(--c-ao2);stroke-width:1.6;stroke-dasharray:2 2.5;stroke-linecap:round}.pt-aom{fill:var(--c-ao2);opacity:.6}
.ln-por{stroke:var(--c-por);stroke-width:2}.ln-nr{stroke:var(--c-src);stroke-width:2}.ln-fr{stroke:var(--c-a14);stroke-width:1.8;stroke-dasharray:6 3}
.ln-c1,.ln-c2,.ln-c3,.ln-c4,.ln-c5{stroke:var(--c-g1);stroke-width:1}.ln-c2{stroke-dasharray:4 2}.ln-c3{stroke-dasharray:1.5 2}
.ln-c4{stroke-dasharray:7 2 1.5 2}.ln-c5{stroke-dasharray:2 4}
.pt-por{fill:var(--c-por);opacity:.55}.pt-src{fill:var(--c-src);opacity:.45}
.band-os{fill:var(--c-ao2);fill-opacity:.14;stroke:var(--c-ao2);stroke-opacity:.5;stroke-width:.8}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]) .band-os{fill-opacity:.32;stroke-opacity:.85}}
:root[data-theme="dark"] .band-os{fill-opacity:.32;stroke-opacity:.85}
.fill-por{fill:var(--c-por);opacity:.22;stroke:none}.err-a14{stroke:var(--c-a14);stroke-width:1.3;fill:none}
.pt-nr{fill:var(--c-src)}.fill-src{fill:var(--c-src);opacity:.2}.pt-fr{fill:var(--c-a14)}
.pt-a14{fill:var(--c-a14)}.pt-ao2{fill:var(--c-ao2)}
.pt-djf{fill:var(--c-a14)}.pt-mam{fill:var(--c-src)}.pt-jja{fill:var(--c-por)}.pt-son{fill:var(--c-ao2)}
.bar-por{fill:var(--c-por)}.bar-src{fill:var(--c-src)}
.lat{fill:var(--mod)}.ss-djf{fill:var(--c-a14)}.ss-mam{fill:var(--c-src)}.ss-jja{fill:var(--c-por)}.ss-son{fill:var(--c-ao2)}
table.options th.group{padding-top:10px;color:var(--muted);font-weight:600;text-align:left}
table.grades tbody th{white-space:normal;min-width:9rem;max-width:16rem;text-align:left}table.grades tbody th small{display:block}
table.grades thead th{white-space:normal}table.grades td{white-space:nowrap}
"""
"""The shared page style plus this template's curve and domain tokens (light and dark)."""

GAGE_STYLE = ".err-gage{stroke:var(--c-ao2);stroke-width:1.3;fill:none}.pt-gage{fill:var(--c-ao2)}\n"
"""The gage reference's marks, on a page that has it."""

DOMAIN_STYLE = (".dm-domain{fill:var(--c-src);fill-opacity:.16;stroke:var(--c-src);stroke-width:.8}.dm-basin{fill:var(--c-por);stroke:var(--c-por);stroke-width:.6}\n"
                ".dm-previous{fill:none;stroke:var(--c-a14);stroke-width:1.3}.dm-barrier{fill:none;stroke:var(--ink);stroke-width:1;stroke-dasharray:4 3;opacity:.75}\n"
                ".dm-envelope{fill:var(--c-src);fill-opacity:.06;stroke:var(--c-src);stroke-width:.6;stroke-dasharray:2 2}"
                ".dm-soft{fill:none;stroke:var(--ink);stroke-width:.8;stroke-dasharray:1 3;opacity:.6}\n")
"""The transposition domain's map, on a page that has it."""


def _references(data: Rain) -> str:
    """Return what the frequency curves are read against, in words."""
    others = (["Atlas 14"] if data.atlas14 else []) + (["the GHCN gages"] if data.gage else [])
    return "the record" + (f", {others[0]} and {others[1]}" if len(others) == 2 else f" and {others[0]}" if others else "")


def build_report(data_dir: Path, recipe: sst_recipe.SstRecipe | None = None, setup: BasinSetup | None = None, settings: F.CheckSettings | None = None, *, head: str = "") -> str:
    """Return the Nonparametric SST Report of one run.

    Parameters
    ----------
    data_dir : pathlib.Path
        The folder holding ``basin_setup.json``, ``sst/rainfall`` and, optionally, ``gis/map.json``.
    recipe : SstRecipe, optional
        The run's recipe. Default the default recipe.
    setup : BasinSetup, optional
        The basin's facts. Default read from ``basin_setup.json``.
    settings : CheckSettings, optional
        The thresholds. Default the defaults.
    head : str, optional
        Markup added to the page's head, for what a host needs.

    Returns
    -------
    str
        A complete HTML page.

    Raises
    ------
    FileNotFoundError
        If the tables hold no measure of the recipe.
    """
    data = load(data_dir, recipe, setup, settings)
    body = (_section_header(data) + _section_transposition(data) + _section_selection(data)
            + _part(data, "catalog", "Whether the storm catalog is fit to use and how much it knows: its data quality, its deepest storms and the return period "
                    "past which it stops informing the curve, whether the transposition domain is alike throughout, and the effective record length those lead to.")
            + _section_quality(data) + _section_summary(data) + _section_domain(data) + _section_lmoments(data) + _section_split(data) + _section_erl(data)
            + _part(data, "arrival", f"How often storms come. The storm rate turns the catalog's depths into frequency curves, so it comes before the tests that "
                    f"use those curves. {_rate_sentence(data)}")
            + _section_lambda(data) + _section_dispersion(data)
            + _part(data, "conformance", f"Whether the run reproduces what was observed: first the frequency curves against {_references(data)}, then the storms' "
                    f"structure in space, then meteorology and season. {_curve_sentence(data)}")
            + _section_atlas14(data) + _section_basin(data) + _section_parent(data) + _section_parametric(data) + _section_litmus(data) + _section_conformance_summary(data) + _section_scale_grades(data) + _section_gage_reference(data) + _section_gof(data) + _section_scales(data)
            + _section_depth_area(data) + _section_conformance_arf(data) + _section_correlation(data) + _section_structure(data)
            + _section_inputs(data) + _section_season(data) + _section_method(data))
    panel, linked = R.linked_contents(body, "scales")
    fixed = f" at Lambda {data.recipe.arrival_rate:g}" if data.recipe.arrival_rate else " at the counted rate" if data.recipe.arrivals.rate == "counted" else ""
    style = STYLE + (GAGE_STYLE if data.gage else "") + (DOMAIN_STYLE if data.domain_build else "")
    return P.document(f"{data.setup.short_name} Nonparametric SST{fixed}", style,
                      f'{panel}{linked}<p class="note">Built from the report tables by the Nonparametric SST recipe.</p>', script=with_navigator(R.CONTENTS_SCRIPT), head=head)
