"""View documents for an Atlas 14 frequency curve: chart, tables, parameter sets and cells.

Every number comes from the curve model (``FrequencyCurve``) or the wrapper's record; these
functions only arrange the numbers for display, so a viewer draws what the samplers sample. The
display grid, the label formats, the chart's draw order and its line geometry follow
the approved prototype. Colours are not part of any document: the chart names roles
and layers, and the Studio maps them to its tokens.
"""
from __future__ import annotations

import functools
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pynumerics.statistics import column_percentiles, percentile

from stochastics.frequency._equal_area import equal_area_polygon
from stochastics.frequency.curve import FrequencyCurve
from pynumerics.distributions import standard_cdf, standard_z

__all__ = [
    "CELLS_CONTRACT", "DDF_VIEW_CONTRACT", "PLOT_CONTRACT", "TABULAR_CONTRACT", "VIEW_VERSION",
    "cells_geojson", "ddf_view", "display_grid", "ensemble_parameters", "ensemble_quantiles", "format_aep",
    "format_return_period", "gev_quantiles", "plot_spec", "tabular_results", "write_parameter_sets_csv",
]

# Stable file-format identifiers (contracts Section 0.1).
PLOT_CONTRACT = "stochastics.frequency.frequency-plot"
"""Contract identifier of the chart document."""

TABULAR_CONTRACT = "stochastics.frequency.tabular-results"
"""Contract identifier of the tabular-results document."""

CELLS_CONTRACT = "stochastics.frequency.cells"
"""Contract identifier of the cell map document."""

DDF_VIEW_CONTRACT = "stochastics.frequency.ddf-view"
"""Contract identifier of the depth-duration-frequency view."""

VIEW_VERSION = "1.0"
"""Version of every view document this module writes."""

_PUBLISHED_LIMIT = 0.001
_GRID_FIRST, _GRID_LAST, _GRID_NODES = 0.995, 1e-8, 161
_FIT_VIEW_RARE = 1e-5
_TICKS = (0.99, 0.9, 0.5, 0.2, 0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
_NARROW_FIT = (0.99, 0.5, 0.1, 0.01, 1e-3, 1e-5)
_NARROW_FULL = (0.99, 0.5, 0.01, 1e-4, 1e-6, 1e-8)
_TAIL = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
_PREVIEW_SETS = 100
_METHOD_LABELS = {"LinkedAsymptoticNormal": "linked-MVN", "AsymptoticNormal": "MVN", "Bootstrap": "bootstrap"}
_PARAMETER_NAMES = ("location", "scale", "shape")
_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_DISPLAY_TOLERANCE_M = 120.0


def _z(aep: Any) -> Any:
    """Return the standard normal variate of non-exceedance, Φ⁻¹(1 − AEP), from the upper tail.

    The variate is ``Normal.StandardZ``; a float gives a float and an array gives an array (one call
    into Numerics).

    Adding 0.0 turns the negated zero at AEP 0.5 into +0.0, so the documents never write -0.0.
    """
    return -standard_z(aep) + 0.0


def _js_string(value: float) -> str:
    """Render a float as JavaScript's ``String(+x)`` does for the short values used here."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def _half_up(value: float, quantum: Decimal) -> float:
    """Round the exact binary value half up to a decimal quantum, as JavaScript does."""
    return float(Decimal(value).quantize(quantum, rounding=ROUND_HALF_UP))


def _to_precision(value: float, digits: int) -> float:
    """Return ``+value.toPrecision(digits)``: half-up rounding to significant digits."""
    exponent = Decimal(value).adjusted() - digits + 1
    return _half_up(value, Decimal(1).scaleb(exponent))


def format_aep(aep: float) -> str:
    """Format an AEP exactly as the prototype's ``fmtAep`` does.

    Parameters
    ----------
    aep : float
        An annual exceedance probability in (0, 1).

    Returns
    -------
    str
        Three significant digits at 0.001 and above (``"0.0631"``), otherwise ``mE-e``
        (``"6.31E-4"``, and ``"1E-8"`` for a unit mantissa).
    """
    if aep >= 0.001 - 1e-12:
        return _js_string(_to_precision(aep, 3))
    exponent = math.floor(math.log10(aep) + 1e-9)
    mantissa = aep / 10 ** exponent
    return ("1" if abs(mantissa - 1.0) < 1e-6 else _js_string(_to_precision(mantissa, 3))) + f"E{exponent}"


def format_return_period(aep: float) -> str:
    """Format the 1-in-T return period exactly as the prototype's ``fmtT`` does.

    Parameters
    ----------
    aep : float
        An annual exceedance probability in (0, 1).

    Returns
    -------
    str
        Two decimals below 10 years (``"1.01"``), whole years with thousands separators
        below 10⁵ (``"1,000"``), then powers of ten (``"10⁵"``, ``"3.2×10⁶"``).
    """
    t = 1.0 / aep
    if t < 10:
        return _js_string(_half_up(t, Decimal("0.01")))
    if t < 1e5 - 1:
        return f"{math.floor(t + 0.5):,}"
    exponent = math.floor(math.log10(t) + 0.5)
    if abs(t / 10 ** exponent - 1.0) < 1e-6:
        return "10" + str(exponent).translate(_SUPERSCRIPT)
    return _js_string(_to_precision(t / 10 ** exponent, 2)) + "×10" + str(exponent).translate(_SUPERSCRIPT)


def display_grid(published_aeps: Sequence[float]) -> list[float]:
    """Return the chart's AEP grid.

    Parameters
    ----------
    published_aeps : sequence of float
        The Atlas 14 AEPs of the fitted row.

    Returns
    -------
    list of float
        Strictly decreasing AEPs from 0.995 to 1E-8: 161 nodes uniform in the standard
        normal variate, the 39-node ladder and the published AEPs, de-duplicated at eight
        significant digits.

    Notes
    -----
    The prototype's generator converted z to AEP as 1 − Φ(z), which loses digits near
    1E-8; the upper tail Φ(−z) keeps them. Both give the same 204 nodes for Blakely.
    """
    uniform = standard_cdf(-np.linspace(_z(_GRID_FIRST), _z(_GRID_LAST), _GRID_NODES)).tolist()
    ladder = [float(a) for a in FrequencyCurve.default_probability_ordinates()]
    return sorted({float(f"{a:.8g}") for a in (*uniform, *ladder, *map(float, published_aeps))}, reverse=True)


def gev_quantiles(parameters: np.ndarray, aep: float) -> np.ndarray:
    """Return each parameter set's GEV quantile at an AEP.

    Parameters
    ----------
    parameters : numpy.ndarray
        Rows of (location ξ, scale α, shape κ), Hosking's parameterization.
    aep : float
        The annual exceedance probability.

    Returns
    -------
    numpy.ndarray
        The quantile ``InverseCDF(1 − AEP)`` of each row, NaN for a row that is not a valid GEV.

    Notes
    -----
    One RMC.Numerics ``GeneralizedExtremeValue.ParameterSetQuantiles`` call evaluates every row, bitwise the
    distribution's own ``InverseCDF`` (the sampled quantile): x = ξ − α·L·exprel(κL), with L = ln(−ln F),
    F = 1 − AEP and exprel(t) = (eᵗ − 1)/t, which stays exact through κ = 0, where the textbook form
    ξ + (α/κ)(1 − (−ln F)^κ) loses digits for the near-zero shapes ensembles contain.
    """
    rows = np.asarray(parameters, dtype=np.float64).reshape(-1, 3)
    if rows.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    quantiles, _ = _gev_probe().parameter_set_quantile_table(rows, [1.0 - float(aep)])
    return np.ascontiguousarray(quantiles[:, 0])


@functools.cache
def _gev_probe() -> Any:
    """Return the GEV instance whose ``ParameterSetQuantiles`` evaluates the parameter rows (its own are unused)."""
    from pynumerics.distributions import GeneralizedExtremeValue  # noqa: PLC0415  (starts .NET on first use)

    return GeneralizedExtremeValue(0.0, 1.0, 0.0)


def ensemble_parameters(curve: FrequencyCurve) -> np.ndarray:
    """Return the stored ensemble's valid parameter sets.

    Parameters
    ----------
    curve : FrequencyCurve
        An estimated curve on a GEV parent.

    Returns
    -------
    numpy.ndarray
        Shape (n, 3): location, scale and shape per stored set (``stored_ensemble``), invalid
        sets excluded; no rows when the curve stores none.
    """
    stored = curve.stored_ensemble
    if stored is None:
        return np.empty((0, 3))
    return np.array(stored.values, dtype=np.float64)


def ensemble_quantiles(curve: FrequencyCurve, aeps: Sequence[float], probabilities: Sequence[float], *,
                       parameters: np.ndarray | None = None) -> np.ndarray:
    """Return percentiles, across the stored parameter sets, of each set's quantile at each AEP.

    Parameters
    ----------
    curve : FrequencyCurve
        An estimated curve on a GEV parent.
    aeps : sequence of float
        The AEPs.
    probabilities : sequence of float
        The percentile levels in (0, 1), for example (0.05, 0.95).
    parameters : numpy.ndarray, optional
        The curve's ``ensemble_parameters``, when the caller already holds them.

    Returns
    -------
    numpy.ndarray
        Shape (len(aeps), len(probabilities)), Type-7 percentiles (numpy's default, the
        usual convention).

    Raises
    ------
    ValueError
        When the parent is not a GEV.
    """
    if curve.parent_distribution.type_name != "GeneralizedExtremeValue":
        raise ValueError("ensemble quantiles need a GEV parent")
    rows = ensemble_parameters(curve) if parameters is None else parameters
    levels = [float(p) for p in probabilities]
    matrix = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    nonexceedance = [1.0 - float(aep) for aep in aeps]
    if matrix.shape[0] == 0 or not nonexceedance:
        return np.array([percentile(gev_quantiles(rows, float(aep)), levels) for aep in aeps])
    # Every AEP in one ParameterSetQuantiles call: each (row, probability) is evaluated as gev_quantiles does.
    table, _ = _gev_probe().parameter_set_quantile_table(matrix, nonexceedance)
    percentiles, _ = column_percentiles(table, levels)
    return np.asarray(percentiles, dtype=np.float64).T


def _tick(aep: float) -> dict[str, Any]:
    """Describe one probability-axis tick."""
    return {"aep": aep, "z": _z(aep), "label": format_aep(aep), "return_period": format_return_period(aep)}


def _trace(role: str, layer: str, label: str, x: list[float], y: list[float], aeps: list[float], units: str,
           line: dict[str, Any] | None = None, meta: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    """Build one scatter trace carrying its role, layer, label, units and AEPs."""
    trace = {"type": "scatter", "mode": "lines", "x": x, "y": y, "name": label, "hoverinfo": "skip",
             "line": dict(line or {}),
             "meta": {"role": role, "layer": layer, "label": label, "units": units, "aeps": aeps, **(meta or {})}}
    trace.update(extra)
    return trace


def plot_spec(curve: Any) -> dict[str, Any]:
    """Build the frequency chart as a Plotly figure whose traces carry semantic roles.

    Parameters
    ----------
    curve : Atlas14Curve
        An estimated curve with its record.

    Returns
    -------
    dict
        ``{"contract", "version", "data", "layout", "meta"}``: scatter traces in the
        prototype's draw order, each with ``meta.role`` and ``meta.layer``; the probability
        axes and the published-limit shapes; and the arrays and scalars the Studio's
        readout, crosshair, y range, legend and footer read.
    """
    record, model = curve.record, curve.curve
    row = record["ddf_row"]
    units, hours = record["dataset"]["units"], float(row["duration_hours"])
    published = [float(a) for a in row["aeps"]]
    grid = display_grid(published)
    z = _z(np.asarray(grid)).tolist()
    summary = model.summarize_at(grid)
    mode = np.asarray(summary.mode_curve, dtype=np.float64).tolist()
    mean = np.asarray(summary.mean_curve, dtype=np.float64).tolist()
    bounds = np.asarray(summary.confidence_intervals, dtype=np.float64)
    lo, hi = bounds[:, 0].tolist(), bounds[:, 1].tolist()
    factor = record["areal_reduction"]["fitted_factor"]
    width, years = float(model.confidence_interval_width), float(model.effective_record_length)
    anchor_index = next(j for j, a in enumerate(published) if abs(a - record["erl"]["anchor_aep"]) <= a * 1e-9)
    a14 = {"aeps": published, "z": _z(np.asarray(published)).tolist(), "mean": row["mean"], "lower": row["lower"],
           "upper": row["upper"], "anchor_index": anchor_index}
    on_published = [i for i, a in enumerate(grid) if a >= _PUBLISHED_LIMIT * (1 - 1e-9)]
    on_extrapolated = [i for i, a in enumerate(grid) if a <= _PUBLISHED_LIMIT * (1 + 1e-9)]

    def part(values: list[float], indices: list[int]) -> list[float]:
        """Select the values at the given grid indices."""
        return [values[i] for i in indices]

    band = f"{width * 100:g}% confidence interval · {years:.1f} yr record"
    data = [
        _trace("ci_band", "band", band, z, lo, grid, units, line={"width": 1}, meta={"band_edge": "lower"},
               showlegend=False),
        _trace("ci_band", "band", band, z, hi, grid, units, line={"width": 1}, meta={"band_edge": "upper"},
               fill="tonexty"),
    ]
    if factor is not None:
        data.append(_trace("arf_preview", "arf", "× ARF preview", z, [m * factor for m in mean], grid, units,
                           line={"width": 1.6, "dash": "1.5px,3.5px"}, visible="legendonly"))
    data += [
        _trace("mean", "mean", "Expected (mean) curve", z, mean, grid, units, line={"width": 2.4},
               visible="legendonly"),
        _trace("fit", "fit", "GEV fit · method of percentiles", part(z, on_published), part(mode, on_published),
               part(grid, on_published), units, line={"width": 2.4}, meta={"segment": "published"}),
        _trace("fit", "fit", "GEV fit · method of percentiles", part(z, on_extrapolated),
               part(mode, on_extrapolated), part(grid, on_extrapolated), units,
               line={"width": 2.4, "dash": "7px,5px"}, meta={"segment": "extrapolated"}),
        _trace("a14_lower", "a14b", "Atlas 14 lower and upper (90%)", a14["z"], a14["lower"], published, units,
               line={"width": 1.3, "dash": "5px,3px"}),
        _trace("a14_upper", "a14b", "Atlas 14 lower and upper (90%)", a14["z"], a14["upper"], published, units,
               line={"width": 1.3, "dash": "5px,3px"}),
        _trace("a14_whiskers", "a14b", "Atlas 14 lower and upper (90%)", a14["z"], a14["mean"], published, units,
               mode="markers", marker={"opacity": 0},
               error_y={"type": "data", "symmetric": False,
                        "array": [u - m for u, m in zip(a14["upper"], a14["mean"])],
                        "arrayminus": [m - lower for m, lower in zip(a14["mean"], a14["lower"])],
                        "width": 5, "thickness": 1.3}),
        _trace("a14_mean", "a14", "Atlas 14 mean", a14["z"], a14["mean"], published, units,
               line={"width": 1.6}, meta={"anchor_index": anchor_index}, mode="lines+markers",
               marker={"symbol": "circle", "size": 9.2, "line": {"width": 1.8}}),
    ]

    fit_ticks = [a for a in _TICKS if a >= _FIT_VIEW_RARE * (1 - 1e-9)]
    ticks = {"fit": [_tick(a) for a in fit_ticks], "full": [_tick(a) for a in _TICKS],
             "narrow_fit": [_tick(a) for a in _NARROW_FIT], "narrow_full": [_tick(a) for a in _NARROW_FULL]}
    titles = {"wide": {"x": "Annual exceedance probability", "x2": "Return period (1-in-T years)",
                       "y": f"Depth ({units}) · {hours:g}-hour basin-average point"},
              "narrow": {"x": "Annual exceedance probability", "x2": "Return period (years)", "y": f"Depth ({units})"}}

    def y_range(rarest: float, with_mean: bool) -> list[float]:
        """Return a view's depth range: every drawn value down to the rarest AEP, min × 0.86 to max × 1.14."""
        indices = [i for i, a in enumerate(grid) if a >= rarest * (1 - 1e-9)]
        values = part(lo, indices) + part(hi, indices) + part(mode, indices) + list(row["lower"]) + list(row["upper"])
        if with_mean:
            values += part(mean, indices)
        return [min(values) * 0.86, max(values) * 1.14]

    edge = _z(_PUBLISHED_LIMIT)
    layout = {
        "xaxis": {"range": [z[0], _z(_FIT_VIEW_RARE)], "tickvals": [t["z"] for t in ticks["fit"]],
                  "ticktext": [t["label"] for t in ticks["fit"]], "title": {"text": titles["wide"]["x"]},
                  "zeroline": False},
        "xaxis2": {"overlaying": "x", "side": "top", "matches": "x", "tickvals": [t["z"] for t in ticks["fit"]],
                   "ticktext": [t["return_period"] for t in ticks["fit"]], "title": {"text": titles["wide"]["x2"]}},
        "yaxis": {"type": "log", "title": {"text": titles["wide"]["y"]}},
        "shapes": [
            {"type": "rect", "xref": "x", "yref": "paper", "x0": edge, "x1": z[-1], "y0": 0, "y1": 1,
             "layer": "below", "line": {"width": 0}, "meta": {"role": "extrapolated_zone"}},
            {"type": "line", "xref": "x", "yref": "paper", "x0": edge, "x1": edge, "y0": 0, "y1": 1,
             "line": {"width": 1, "dash": "5px,4px"}, "meta": {"role": "published_limit"}},
        ],
        "annotations": [
            {"xref": "x", "yref": "paper", "x": edge, "y": 1, "xshift": -8, "yshift": -16, "xanchor": "right",
             "showarrow": False, "text": "ATLAS 14 PUBLISHED RANGE", "meta": {"role": "published_label"}},
            {"xref": "x", "yref": "paper", "x": edge, "y": 1, "xshift": 8, "yshift": -16, "xanchor": "left",
             "showarrow": False, "text": "EXTRAPOLATED", "meta": {"role": "extrapolated_label"}},
        ],
        "showlegend": False,
    }
    meta = {
        "units": units, "duration_hours": hours, "arf_factor": factor, "ci_width": width, "record_length": years,
        "realizations": int(model.realizations), "method_label": _METHOD_LABELS[model.method.value],
        "cells_count": int(record["cells"]["count"]),
        "series": {"aeps": grid, "z": z, "mode": mode, "mean": mean, "lo": lo, "hi": hi},
        "a14": a14,
        "views": {"fit": {"x_range": [z[0], _z(_FIT_VIEW_RARE)], "y_range": y_range(_FIT_VIEW_RARE, False)},
                  "full": {"x_range": [z[0], z[-1]], "y_range": y_range(_GRID_LAST, True)}},
        "ticks": ticks, "titles": titles,
        "readout_rows": [i for i, a in enumerate(grid) if any(abs(a - p) <= p * 1e-9 for p in published)],
        "default_layers": {"fit": {"a14": True, "a14b": True, "fit": True, "band": True, "mean": False, "arf": False},
                           "full": {"a14": True, "a14b": True, "fit": True, "band": True, "mean": True, "arf": False}},
    }
    return {"contract": PLOT_CONTRACT, "version": VIEW_VERSION, "data": data, "layout": layout, "meta": meta}


def _ladder_row(aep: float, mode: float, lower: float, upper: float, mean: float,
                factor: float | None) -> dict[str, Any]:
    """Build one tabular row of the ladder or the tail."""
    return {"aep": float(aep), "return_period": format_return_period(aep), "mode": float(mode),
            "ci_lower": float(lower), "ci_upper": float(upper), "mean": float(mean),
            "arf_preview": None if factor is None else float(mean) * factor}


def _parameter_summary(parameters: np.ndarray) -> dict[str, dict[str, float]]:
    """Summarize each parameter column as the prototype does (sd with n − 1, skew with n)."""
    summary = {}
    for column, name in enumerate(_PARAMETER_NAMES):
        values = parameters[:, column]
        centered = values - values.mean()
        summary[name] = {"min": float(values.min()), "max": float(values.max()), "mean": float(values.mean()),
                         "sd": float(values.std(ddof=1)),
                         "skew": float(np.mean(np.fromiter((math.pow(float(value), 3.0) for value in centered), dtype=np.float64,
                                                  count=len(centered))) / values.std() ** 3)}
    return summary


def tabular_results(curve: Any) -> dict[str, Any]:
    """Build the tabular results: ladder rows, Atlas 14 comparison, tail and parameter summaries.

    Parameters
    ----------
    curve : Atlas14Curve
        An estimated curve with its record.

    Returns
    -------
    dict
        ``rows`` (the ladder: ``aep``, ``return_period``, ``mode``, ``ci_lower``, ``ci_upper``,
        ``mean``, ``arf_preview``), ``comparison`` (per published AEP: ``aep``,
        ``return_period``, ``a14_lower``, ``a14_mean``, ``a14_upper``, ``fit``, ``ci_lower``,
        ``ci_upper``, ``atlas14_width``, ``fitted_width``, ``ratio``, ``anchor``; always the
        90% interval), ``tail`` (AEP 1E-3 to 1E-8, with the ladder fields),
        ``parameter_summary``, ``parameter_preview``, and the scalars ``units``,
        ``ci_width``, ``arf_factor`` and ``realizations``.
    """
    record, model = curve.record, curve.curve
    row = record["ddf_row"]
    factor = record["areal_reduction"]["fitted_factor"]
    results = model.results
    ladder = [float(a) for a in model.probability_ordinates]
    mode, mean = np.asarray(results.mode_curve, dtype=np.float64), np.asarray(results.mean_curve, dtype=np.float64)
    bounds = np.asarray(results.confidence_intervals, dtype=np.float64)
    rows = [_ladder_row(a, mode[i], bounds[i, 0], bounds[i, 1], mean[i], factor) for i, a in enumerate(ladder)]

    parameters = ensemble_parameters(model)
    published = [float(a) for a in row["aeps"]]
    spread = ensemble_quantiles(model, published, (0.05, 0.95), parameters=parameters)
    parent = model.parent_distribution
    anchor = record["erl"]["anchor_aep"]
    comparison = []
    for j, aep in enumerate(published):
        atlas14_width = row["upper"][j] - row["lower"][j]
        fitted_width = float(spread[j, 1] - spread[j, 0])
        comparison.append({"aep": aep, "return_period": format_return_period(aep), "a14_lower": row["lower"][j],
                           "a14_mean": row["mean"][j], "a14_upper": row["upper"][j],
                           "fit": float(parent.inverse_cdf(1.0 - aep)), "ci_lower": float(spread[j, 0]),
                           "ci_upper": float(spread[j, 1]), "atlas14_width": atlas14_width,
                           "fitted_width": fitted_width, "ratio": fitted_width / atlas14_width,
                           "anchor": abs(aep - anchor) <= anchor * 1e-9})

    tail_summary = model.summarize_at(list(_TAIL))
    tail_mode = np.asarray(tail_summary.mode_curve, dtype=np.float64)
    tail_mean = np.asarray(tail_summary.mean_curve, dtype=np.float64)
    tail_bounds = np.asarray(tail_summary.confidence_intervals, dtype=np.float64)
    tail = [_ladder_row(a, tail_mode[i], tail_bounds[i, 0], tail_bounds[i, 1], tail_mean[i], factor)
            for i, a in enumerate(_TAIL)]
    preview = [[k + 1, *(float(v) for v in parameters[k])] for k in range(min(_PREVIEW_SETS, len(parameters)))]
    return {"contract": TABULAR_CONTRACT, "version": VIEW_VERSION, "units": record["dataset"]["units"],
            "ci_width": float(model.confidence_interval_width), "arf_factor": factor,
            "realizations": int(model.realizations), "rows": rows, "comparison": comparison, "tail": tail,
            "parameter_summary": _parameter_summary(parameters), "parameter_preview": preview}


def write_parameter_sets_csv(curve: Any, path: str | Path) -> Path:
    """Write the stored parameter sets as CSV.

    Parameters
    ----------
    curve : Atlas14Curve
        An estimated curve.
    path : str or Path
        The file to write.

    Returns
    -------
    Path
        The written file: a ``set,location,scale,shape`` header, then one row per valid
        stored set, numbered from 1, values in G17.
    """
    target = Path(path)
    lines = ["set,location,scale,shape"]
    for number, (location, scale, shape) in enumerate(ensemble_parameters(curve.curve).tolist(), start=1):
        lines.append(f"{number},{location:.17g},{scale:.17g},{shape:.17g}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return target


def _rounded(coordinates: Any, digits: int) -> Any:
    """Round nested GeoJSON coordinates, turning tuples into lists."""
    if isinstance(coordinates[0], (int, float)):
        return [round(float(coordinates[0]), digits), round(float(coordinates[1]), digits)]
    return [_rounded(part, digits) for part in coordinates]


def _display_boundary(rings: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Simplify the boundary at 120 m in EPSG:5070 and return it as a CRS84 GeoJSON geometry."""
    from pyproj import Transformer
    from shapely import transform
    from shapely.geometry import MultiPolygon, mapping
    from shapely.geometry.polygon import orient

    simple = equal_area_polygon(rings).simplify(_DISPLAY_TOLERANCE_M, preserve_topology=True)
    back = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    lonlat = transform(simple, lambda xy: np.column_stack(back.transform(xy[:, 0], xy[:, 1])))
    parts = [orient(polygon, 1.0) for polygon in (lonlat.geoms if isinstance(lonlat, MultiPolygon) else [lonlat])]
    geometry = mapping(parts[0] if len(parts) == 1 else MultiPolygon(parts))
    return {"type": geometry["type"], "coordinates": _rounded(geometry["coordinates"], 6)}


def cells_geojson(curve: Any) -> dict[str, Any]:
    """Build the cell map: one square per sampled cell, and the display outline.

    Parameters
    ----------
    curve : Atlas14Curve
        A curve with its cells and, when known, its boundary rings.

    Returns
    -------
    dict
        A GeoJSON FeatureCollection with ``contract`` and ``version``: cell squares with
        properties ``{"role": "cell", **cell}``, then the outline ``{"role": "boundary"}``.
    """
    half = curve.table.cell_size_degrees / 2.0
    features = []
    for cell in curve.cells:
        west, east = cell["longitude"] - half, cell["longitude"] + half
        south, north = cell["latitude"] - half, cell["latitude"] + half
        square = _rounded([[west, south], [east, south], [east, north], [west, north], [west, south]], 6)
        features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [square]},
                         "properties": {"role": "cell", **cell}})
    if curve.boundary is not None:
        features.append({"type": "Feature", "geometry": _display_boundary(curve.boundary),
                         "properties": {"role": "boundary"}})
    return {"type": "FeatureCollection", "contract": CELLS_CONTRACT, "version": VIEW_VERSION, "features": features}


def ddf_view(curve: Any) -> dict[str, Any]:
    """Build the depth-duration-frequency view the Source tab draws.

    Parameters
    ----------
    curve : Atlas14Curve
        A curve with its table and record.

    Returns
    -------
    dict
        The durations, AEPs and the mean, lower and upper tables (durations × AEPs), the
        units, the dataset vintage, the cell count, the weight fingerprint and the fitted
        duration.
    """
    table = curve.table
    return {"contract": DDF_VIEW_CONTRACT, "version": VIEW_VERSION,
            "durations_hours": [float(d) for d in table.durations_hours], "aeps": [float(a) for a in table.aeps],
            "mean": np.asarray(table.mean, dtype=np.float64).tolist(),
            "lower": np.asarray(table.lower, dtype=np.float64).tolist(),
            "upper": np.asarray(table.upper, dtype=np.float64).tolist(),
            "units": curve.record["dataset"]["units"], "dataset": dict(sorted(table.dataset.items())),
            "cell_count": len(table.weights), "weight_fingerprint": table.weight_fingerprint,
            "fitted_duration_hours": curve.record["ddf_row"]["duration_hours"]}
