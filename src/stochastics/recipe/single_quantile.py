"""Rainfall single-quantile recipes: one event at a fixed AEP per realization (design ``rainfall-single-quantile``).

The design samples a single quantile of an uncertain rainfall-frequency curve. For each realization i of R, the
parameter row theta*_i the curve serves (a bootstrap refit of N depths drawn from the parent at its effective record
length, or any other stored ensemble row) gives the depth q*_i = F^-1(1 - p | theta*_i); one storm template is drawn
by weight and scaled to q*_i at the critical duration; the model routes the event. The routed responses at the fixed
AEP p, one per realization, form the distribution of the response quantile.

The magnitudes come from ``stochastics.frequency.sampler.parameter_quantiles`` (one Numerics crossing for every row).
The month, pattern and scale factor are drawn as ``generate_rainfall_frequency`` draws them, from its stream names
(``Seasonality`` and ``Patterns``) in its stream layouts, through the template draw the two generators share; the
realization-to-row map is the knowledge-uncertainty draw ``FrequencyCurve.Uncertainty`` (the identity when R equals
the stored rows). No stream is new.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from datetime import datetime
from numbers import Real

import numpy as np

from pynumerics import numerics_identity
from pynumerics.multivariate import Multinomial
from stochastics._version import __version__
from stochastics.frequency.arf_table import ArealReductionFactor
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.enums import DepthBasis, FrequencyVariable
from stochastics.frequency.sampler import parameter_quantiles
from stochastics.identity import dotnet_ticks
from stochastics.knowledge.outer_loop import KnowledgeConfig, draw_knowledge
from stochastics.knowledge.outer_loop import realization_table as knowledge_realization_table
from stochastics.recipe._generator import (
    _checked_magnitudes, _cumulative, _draw_templates, _stream_uniforms, _ensemble_sha256, _template_pools,
)
from stochastics.recipe.model import (
    ForcingUnitTable, GridDeclaration, PatternSummaryTable, RealizationTable, Recipe, RecipeCounts, RecipeManifest,
    SeedDeclaration, StreamRecord,
)
from stochastics._magnitude_errors import UnrepresentableQuantileError
from stochastics.recipe.rainfall import RrftBoundsWarning, check_no_antecedent_offset, check_rain_units
from stochastics.transposition.scaling import compute_scale_factor

__all__ = ["DESIGN", "MODES", "RRFT_SINGLE_QUANTILE_REALIZATIONS", "WEIGHT_SCOPE", "generate_rainfall_single_quantile"]

RRFT_SINGLE_QUANTILE_REALIZATIONS = (100, 10000)
"""The realization range of RRFT's single-quantile sampling (Algorithm 1): an interface limit, not a statistical
one. ``generate_rainfall_single_quantile`` warns outside it (``rainfall.RrftBoundsWarning``) and still generates."""

DESIGN = "rainfall-single-quantile"
"""The manifest design of a single-quantile recipe."""

WEIGHT_SCOPE = "fixed-aep-realization"
"""The manifest weight scope of a single-quantile recipe: every event weighs ``1 / R``."""

MODES = ("PointEstimate", "FullUncertainty")
"""The modes ``generate_rainfall_single_quantile`` generates. ``Predictive`` is refused: with one event per
realization it is ``FullUncertainty``."""

_TEMPLATE_STREAMS = ("Seasonality", "Patterns")


def generate_rainfall_single_quantile(*, curve: FrequencyCurve, aep: float, realizations: int,
                                      patterns: PatternSummaryTable, grid: GridDeclaration, master_seed: int,
                                      mode: str = "FullUncertainty",
                                      areal_reduction: ArealReductionFactor | None = None,
                                      seasonality: Sequence[float] | None = None,
                                      units: ForcingUnitTable | None = None) -> Recipe:
    """Generate a rainfall single-quantile recipe: R events at one AEP, each at its realization's quantile.

    Parameters
    ----------
    curve : FrequencyCurve
        The precipitation-depth curve; its quantity, units and duration must match the grid. ``FullUncertainty``
        needs an uncertain curve with a served ensemble (``stored_ensemble``: estimated, for example by the
        bootstrap at the curve's effective record length, or imported).
    aep : float
        The fixed annual exceedance probability p. It must lie within the curve's probability ordinates, the
        range its ensemble is summarized over.
    realizations : int
        R, positive. ``FullUncertainty``: R realizations of one event each, realization i reading ensemble row
        ``curve_row[i]`` (row i when R equals the stored rows, otherwise the seeded weighted draw of the
        ``FrequencyCurve.Uncertainty`` stream). ``PointEstimate``: one realization of R events.
    patterns : PatternSummaryTable
        Holder-produced storm summaries on the grid, in declared order.
    grid : GridDeclaration
        Holder-declared prepared routing grid, with zero antecedent offset.
    master_seed : int
        The master seed in ``[0, 2**31)``.
    mode : str, default "FullUncertainty"
        ``FullUncertainty`` (stochastics-full-uncertainty-v1 layout) or ``PointEstimate`` (stochastics-single-pass-v1 layout).
    areal_reduction : ArealReductionFactor or None, optional
        Required for point depths (its factor at the critical duration multiplies every magnitude); absent for
        basin-average depths.
    seasonality : sequence of float or None, optional
        Twelve nonnegative month weights: the month is drawn from them (``Seasonality``) and the pattern by weight
        among the patterns eligible in that month (``Patterns``), as the rainfall-frequency generator draws them.
        None draws the pattern by weight among every pattern eligible in some month (``Patterns``) and its month
        with equal probability among that pattern's eligible months (``Seasonality``).
    units : ForcingUnitTable or None, optional
        Subbasin bindings of the prepared patterns, embedded and fingerprinted when given.

    Returns
    -------
    Recipe
        The validated recipe: design ``rainfall-single-quantile``, weight scope ``fixed-aep-realization``,
        normalization ``unnormalized``, no strata; every event routed with weight ``1 / R``, ``nonexceedance``
        ``1 - aep``, ``magnitude`` q*_i (``FullUncertainty``) or the point quantile (``PointEstimate``).

    Raises
    ------
    TypeError
        If ``curve``, ``patterns``, ``grid``, ``units`` or ``aep`` has the wrong type.
    ValueError
        If ``mode`` is ``Predictive`` or unknown; ``aep`` lies outside the curve's probability ordinates;
        ``FullUncertainty`` is asked of a curve without a served ensemble; ``realizations`` or ``master_seed``
        is out of range; the curve does not match the grid; ``areal_reduction`` is missing for point depths or
        given for basin-average depths; or the seasonality or patterns are invalid.
    RecipeValidationError
        Code ``antecedent-offset`` for a grid with an antecedent offset; code ``pool-rain`` for a reservoir-pool
        unit.

    Warns
    -----
    RrftBoundsWarning
        A realization count outside ``RRFT_SINGLE_QUANTILE_REALIZATIONS`` (the recipe is generated as asked).

    Notes
    -----
    The point quantile of ``PointEstimate`` is the parent distribution's (the fitted point estimate), for a
    certain or an uncertain curve alike; it is not the expected-probability mean curve.
    """
    if mode == "Predictive":
        raise ValueError("mode Predictive is refused: with one event per realization it equals FullUncertainty.")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")
    if not isinstance(curve, FrequencyCurve):
        raise TypeError("curve must be a FrequencyCurve.")
    if not isinstance(patterns, PatternSummaryTable):
        raise TypeError("patterns must be a PatternSummaryTable.")
    if not isinstance(grid, GridDeclaration):
        raise TypeError("grid must be a GridDeclaration.")
    if units is not None and (not isinstance(units, ForcingUnitTable)):
        raise TypeError("units must be a ForcingUnitTable or None.")
    if units is not None:
        check_rain_units(units)
    if isinstance(aep, (bool, np.bool_)) or not isinstance(aep, Real):
        raise TypeError(f"aep must be a real number; got {aep!r}.")
    aep = float(aep)
    ordinates = curve.probability_ordinates
    low, high = float(np.min(ordinates)), float(np.max(ordinates))
    if not (math.isfinite(aep) and 0.0 < aep < 1.0 and low <= aep <= high):
        raise ValueError(f"aep must lie within the curve's probability ordinates [{low!r}, {high!r}]; got {aep!r}.")
    if isinstance(realizations, (bool, np.bool_)):
        raise ValueError("realizations must be a positive integer.")
    try:
        realizations = operator.index(realizations)
    except TypeError:
        raise ValueError("realizations must be a positive integer.") from None
    if realizations < 1 or realizations > np.iinfo(np.int32).max:
        raise ValueError("realizations must be a positive integer that fits int32.")
    if isinstance(master_seed, (bool, np.bool_)) or not 0 <= operator.index(master_seed) < 2**31:
        raise ValueError(f"master_seed must be an integer in [0, 2**31); got {master_seed!r}.")
    master_seed = operator.index(master_seed)
    check_no_antecedent_offset(grid, DESIGN)
    if (curve.variable != FrequencyVariable.PRECIPITATION_DEPTH or
            curve.unit_system.value != grid.unit_system or curve.duration_hours != grid.critical_duration_hours):
        raise ValueError("curve quantity, units and duration must match the precipitation grid.")
    full = mode == "FullUncertainty"
    ensemble = curve.stored_ensemble if curve.is_uncertain and curve.is_estimated else None
    if full and ensemble is None:
        raise ValueError("FullUncertainty needs a curve with a served parameter ensemble; this curve is certain or "
                         "not estimated (estimate it, or import an ensemble).")
    valid, messages = curve.validate()
    if not valid:
        raise ValueError("curve is invalid: " + " ".join(messages))
    if (not patterns.rows or np.any(patterns["kind"] != "storm") or
            np.any(patterns["value_unit"] != grid.depth_unit) or np.any(patterns["peak_value"] <= 0) or
            np.any(patterns["peak_start_step"] + int(grid.critical_duration_hours / grid.time_step_hours)
                   > grid.window_steps)):
        raise ValueError("patterns must have positive storm peaks, matching depth units and supported grid windows.")
    arf = 1.0
    if curve.depth_basis == DepthBasis.POINT:
        if not isinstance(areal_reduction, ArealReductionFactor):
            raise ValueError("areal_reduction is required for a point-depth curve.")
        valid, messages = areal_reduction.validate()
        if not valid:
            raise ValueError("areal_reduction is invalid: " + " ".join(messages))
        arf = areal_reduction.get_factor(grid.critical_duration_hours)
        if not math.isfinite(arf) or arf <= 0:
            raise ValueError("areal_reduction must resolve to a finite positive factor.")
    elif areal_reduction is not None:
        raise ValueError("areal_reduction must be absent for a basin-average curve.")
    months = None
    if seasonality is not None:
        months = np.asarray(seasonality, dtype=np.float64)
        if months.shape != (12,) or np.any(~np.isfinite(months)) or np.any(months < 0):
            raise ValueError("seasonality must contain twelve finite nonnegative month weights.")

    count = realizations
    nonexceedance = 1.0 - aep
    # Layout: R realizations of one event (full uncertainty) or one realization of R events (single pass).
    layout = "stochastics-full-uncertainty-v1" if full else "stochastics-single-pass-v1"
    run_realizations, per_realization = (realizations, 1) if full else (1, realizations)
    uniforms = {name: _stream_uniforms(master_seed, name, layout, run_realizations, per_realization)
                for name in _TEMPLATE_STREAMS}

    # The template draw.
    if months is not None:
        pmf, month_cdf = _cumulative(months, "seasonality")
        pools = _template_pools(patterns, pmf)
        month_values = Multinomial.categorical_indices(month_cdf, uniforms["Seasonality"]) + 1
        pattern_ids = _draw_templates(month_values, pools, uniforms["Patterns"])
    else:
        pmf = None
        eligible_any = np.flatnonzero(np.any(patterns["eligible_months"], axis=1))
        if not len(eligible_any):
            raise ValueError("patterns have no entry eligible in any month.")
        cdf = _cumulative(patterns["weight"][eligible_any], "pattern weights")[1]
        pattern_ids = eligible_any[Multinomial.categorical_indices(cdf, uniforms["Patterns"])].astype(np.int32)
        month_values = np.empty(count, dtype=np.int64)
        for pattern in np.unique(pattern_ids).tolist():
            rows = np.flatnonzero(pattern_ids == pattern)
            allowed = np.flatnonzero(patterns["eligible_months"][pattern])
            equal = _cumulative(np.ones(len(allowed)), "eligible months")[1]
            month_values[rows] = allowed[Multinomial.categorical_indices(equal, uniforms["Seasonality"][rows])] + 1

    # The magnitudes: q*_i at each realization's row, or the parent's point quantile.
    streams = [StreamRecord(name, layout, "stochastics") for name in _TEMPLATE_STREAMS]
    probability = np.array([nonexceedance])
    if full:
        draws = draw_knowledge(KnowledgeConfig(curve_weights=ensemble.row_weights, fixed_areal_factor=arf,
                                               critical_duration_hours=grid.critical_duration_hours,
                                               fixed_seasonality=months), realizations, master_seed)
        quantiles = parameter_quantiles(curve.parent_distribution, ensemble.values, nonexceedance)
        if np.any(~np.isfinite(quantiles)) or np.any(quantiles < 0):
            raise UnrepresentableQuantileError("Every ensemble row's quantile at the aep must be finite and "
                                               "nonnegative.")
        magnitudes = quantiles[draws.curve_row]
        streams += [StreamRecord(name, layout, "knowledge-uncertainty") for name in draws.streams]
        realization_table = knowledge_realization_table(draws)
    else:
        magnitudes = np.full(count, _checked_magnitudes(curve.parent_distribution, probability)[0])
        realization_table = RealizationTable.single(areal_factor=arf, seasonality=pmf)
    targets = magnitudes * arf
    factors = np.array([compute_scale_factor(float(patterns["peak_value"][p]), float(target))
                        for p, target in zip(pattern_ids.tolist(), targets.tolist(), strict=True)])
    anchors = np.array([dotnet_ticks(datetime(grid.anchor_year, month, grid.anchor_day_of_month))
                        for month in range(1, 13)], dtype=np.int64)
    columns = {
        "event_index": np.arange(count, dtype=np.int64),
        "realization_id": (np.arange(count) if full else np.zeros(count)).astype(np.int32),
        "event_in_realization": (np.zeros(count) if full else np.arange(count)).astype(np.int32),
        "stratum_id": np.full(count, -1, dtype=np.int32),
        "weight": np.full(count, 1.0 / count), "log_weight": np.zeros(count),
        "status": np.zeros(count, dtype=np.int8),
        "month": month_values.astype(np.int8), "event_start": anchors[month_values - 1],
        "year_id": np.full(count, -1, dtype=np.int32), "block_id": np.full(count, -1, dtype=np.int32),
        "draw_id": [None] * count, "nonexceedance": np.full(count, nonexceedance), "magnitude": magnitudes,
        "areal_factor": np.full(count, arf), "target": targets, "pattern_id": pattern_ids.astype(np.int32),
        "scale_factor": factors,
    }
    configuration = {"aep": aep, "seasonality": None if months is None else months.tolist(),
                     "scaling_mode": "entire_pattern",
                     "areal_reduction": None if areal_reduction is None else areal_reduction.to_dict()}
    native = numerics_identity()
    inputs = {"grid_fingerprint": grid.fingerprint, "pattern_table_sha256": patterns.content_sha256,
              "frequency_curve_content_hash": curve.content_hash(), "numerics_assembly_sha256": native.sha256}
    if units is not None:
        inputs["unit_table_fingerprint"] = units.content_sha256
    if full:
        inputs["frequency_ensemble_sha256"] = _ensemble_sha256(curve)
    manifest = RecipeManifest(
        DESIGN, mode, WEIGHT_SCOPE, "unnormalized", RecipeCounts(run_realizations, per_realization), grid,
        SeedDeclaration(layout, master_seed=master_seed), "stochastics", __version__, streams=tuple(streams),
        numerics_version=native.version, configuration=configuration, inputs=inputs)
    # Warned once the recipe is decided: a refused call does not warn.
    if not RRFT_SINGLE_QUANTILE_REALIZATIONS[0] <= realizations <= RRFT_SINGLE_QUANTILE_REALIZATIONS[1]:
        import warnings  # noqa: PLC0415

        warnings.warn(f"{realizations} realizations lie outside RRFT single-quantile sampling's range of 100 to 10,000 "
                      "(RRFT Algorithm 1); the recipe is generated as asked.", RrftBoundsWarning, stacklevel=2)
    return Recipe.build(manifest, columns, realizations=realization_table, patterns=patterns, units=units)
