"""Volume-frequency (Mode 1) recipes: the flow-based stochastic simulation's sampling decisions, in all three modes.

The decisions are those a flow-based simulation draws before it routes: the stratified
non-exceedance probability and weight of each event (the four within-bin rules of the magnitude sampler), the
frequent-event skip, the month from the seasonality PMF and its calendar anchor, the hydrograph pattern from the
month-eligible weighted pool, the target mean flow over the critical duration (a volume curve's quantile divided
by ``D_c * k_unit``) and the scale factor ``target / peak-window mean flow``. ``PointEstimate`` and ``Predictive``
recipes use the stochastics-single-pass-v1 stream layout and ``FullUncertainty`` recipes the stochastics-full-uncertainty-v1
layout; the knowledge-uncertainty draws of the last two come from ``stochastics.knowledge``. Model-held slots:
event-cadence uniform and seed slots in every mode (starting-pool uniforms, reservoir aleatory seeds), and
realization-cadence percentile and row slots in the knowledge-uncertainty modes. Secondary sources (copula-linked
or resampled records) are not generated here.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from datetime import datetime

import numpy as np

from stochastics._version import __version__
from stochastics.contracts.random_slots import RandomSlotsDocument
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.enums import FrequencyVariable, UnitSystem
from stochastics.frequency.sampler import family_distribution
from stochastics.frequency.tabular import TabularFrequencyCurve
from stochastics.hydrograph_preparation import flow_unit
from stochastics.identity import dotnet_ticks
from stochastics.knowledge.epistemic import EPISTEMIC_SCHEMES
from stochastics.knowledge.outer_loop import (
    KnowledgeConfig,
    draw_knowledge,
    per_event_groups,
)
from stochastics.knowledge.outer_loop import realization_table as knowledge_realization_table
from stochastics.knowledge.sources import SeasonalitySource, sample_month
from pynumerics.multivariate import Multinomial
from pynumerics import numerics_identity
from stochastics.random import MersenneTwister, derive_seed, seed_vector
from stochastics.recipe._generator import (
    _check_frequency_curve_slot, _checked_magnitudes, _cumulative, _ensemble_sha256, _knowledge_slots, _normalized,
)
from stochastics.recipe.point_table import StoredPointMedian
from stochastics.recipe.rainfall import StoredPointMean, check_no_antecedent_offset, check_realizations_per_chunk
from stochastics.recipe.schema import RECORD_READ_KINDS
from stochastics.recipe.model import (
    ForcingUnitTable,
    GridDeclaration,
    PatternSummaryTable,
    RandomSlotTable,
    RealizationTable,
    Recipe,
    RecipeCounts,
    RecipeManifest,
    RecipeValidationError,
    SeedDeclaration,
    StrataTable,
    StreamRecord,
)
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.streams import is_knowledge_stream
from stochastics.transposition.scaling import PATTERN_SCALING_MODES, compute_scale_factor

__all__ = ["MODES", "SQUARE_FEET_PER_ACRE", "SECONDS_PER_HOUR", "generate_volume_frequency",
           "storage_per_flow_hour", "target_mean_flows"]

MODES = ("PointEstimate", "Predictive", "FullUncertainty")
"""The modes ``generate_volume_frequency`` generates, each in its stream layout."""

SECONDS_PER_HOUR = 3600.0
"""Seconds per hour (``UnitConstants.SecondsPerHour``)."""

SQUARE_FEET_PER_ACRE = 43560.0
"""Square feet per acre (``UnitConstants.SquareFeetPerAcre``)."""

_FORCING_STREAMS = ("Magnitude", "Seasonality", "Patterns")
_INT32_MAX = 2**31 - 1
"""The .NET ``double.NaN`` bit pattern, the fitness recorded on drawn parameter rows."""


def storage_per_flow_hour(unit_system: UnitSystem | str) -> float:
    """Return k_unit, the storage of one flow-hour (``UnitConstants.StoragePerFlowHour``).

    Parameters
    ----------
    unit_system : UnitSystem or str
        ``USCustomary`` or ``Metric``.

    Returns
    -------
    float
        ``3600 / 43560`` acre-feet per cfs-hour (US customary) or ``3600`` cubic metres per m3/s-hour (metric).

    Examples
    --------
    >>> storage_per_flow_hour("Metric")
    3600.0
    """
    return SECONDS_PER_HOUR if UnitSystem(unit_system) == UnitSystem.METRIC else SECONDS_PER_HOUR / SQUARE_FEET_PER_ACRE


def target_mean_flows(quantiles: Sequence[float] | np.ndarray, variable: FrequencyVariable | str,
                      critical_duration_hours: float, unit_system: UnitSystem | str) -> np.ndarray:
    """Map curve quantiles to scaling targets: the mean flow over the critical duration (``ToTargetMeanFlow``).

    Parameters
    ----------
    quantiles : array_like
        Curve quantiles: average flows (cfs or m3/s) or volumes (acre-feet or cubic metres).
    variable : FrequencyVariable or str
        ``AverageFlow`` (the quantile is the target) or ``Volume``.
    critical_duration_hours : float
        The critical duration ``D_c`` in hours.
    unit_system : UnitSystem or str
        The unit system of the quantiles.

    Returns
    -------
    numpy.ndarray
        The target mean flows: ``q`` for an average-flow curve, ``V / (D_c * k_unit)`` for a volume curve.

    Raises
    ------
    ValueError
        If the variable is not a flow variable.

    Examples
    --------
    >>> target_mean_flows([7200.0], "Volume", 2.0, "Metric").tolist()
    [1.0]
    """
    values = np.asarray(quantiles, dtype=np.float64)
    kind = FrequencyVariable(variable)
    if kind == FrequencyVariable.AVERAGE_FLOW:
        return values.copy()
    if kind != FrequencyVariable.VOLUME:
        raise ValueError(f"variable must be AverageFlow or Volume; got {kind.value!r}.")
    denominator = float(critical_duration_hours) * storage_per_flow_hour(unit_system)
    return np.array([value / denominator for value in values.tolist()], dtype=np.float64)


def _checked_identity(identity) -> dict[str, str]:
    """Return a holder-declared frequency-curve identity: the two SHA-256 inputs of an uncertain curve."""
    keys = {"frequency_curve_content_hash", "frequency_ensemble_sha256"}
    if not hasattr(identity, "items") or set(identity) != keys or any(
            not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v)
            for v in identity.values()):
        raise ValueError("frequency_curve_identity must hold exactly frequency_curve_content_hash and "
                         "frequency_ensemble_sha256 as lower-case SHA-256 digests.")
    return {key: str(identity[key]) for key in sorted(keys)}


def _positive_int(value, name: str) -> int:
    """Return a positive integer or raise naming the argument."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer.")
    try:
        number = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer.") from error
    if number <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return number


def generate_volume_frequency(*, curve: FrequencyCurve | TabularFrequencyCurve, magnitude: MagnitudeStratification, grid: GridDeclaration,
                              patterns: PatternSummaryTable, units: ForcingUnitTable, events_per_bin: int,
                              master_seed: int, seasonality: Sequence[float],
                              slots: RandomSlotTable | RandomSlotsDocument | None = None,
                              scaling_mode: str = "entire_pattern", mode: str = "PointEstimate",
                              model_configuration_hash: str | None = None, realizations: int | None = None,
                              epistemic_scheme: str = "LatinHypercube",
                              seasonality_uncertainty: SeasonalitySource | None = None,
                              per_event_seam: bool | None = None,
                              frequency_curve_identity: Mapping[str, str] | None = None,
                              realizations_per_chunk: int | None = None) -> Recipe:
    """Generate a complete Mode 1 (flow-based) event recipe without routing, in any of the three uncertainty modes.

    The decisions are drawn in the mode's stream layout:
    ``PointEstimate`` and ``Predictive`` in the ``stochastics-single-pass-v1`` layout (``SampleEventInputs``: one table of
    ``bins * events_per_bin`` uniforms per stream), ``FullUncertainty`` in the ``stochastics-full-uncertainty-v1`` layout
    (``ProcessRealization``: one generator per realization, seeded from the stream's seed vector). The
    knowledge-uncertainty draws come from ``stochastics.knowledge`` (``draw_knowledge``), one per realization in
    ``FullUncertainty`` and one per event in ``Predictive``.

    Parameters
    ----------
    curve : FrequencyCurve or TabularFrequencyCurve
        The inflow frequency curve: ``AverageFlow`` (mean flow over the critical duration) or ``Volume``, in the
        grid's unit system, at the grid's critical duration. Certain, or uncertain and estimated: in
        ``PointEstimate`` an uncertain curve contributes its tabulated mean curve (the point curve), in
        the other modes its served ensemble rows (the ``curve_row`` values). In ``Predictive`` and
        ``FullUncertainty`` also a tabular curve, realized co-monotonically at the model's declared
        ``FrequencyCurve`` percentile slot (the recipe carries ``pct__FrequencyCurve``, ``curve_row`` -1 and no
        ensemble digest); a ``PointEstimate`` recipe does not take a tabular curve.
    magnitude : MagnitudeStratification
        Bin and within-bin configuration; a private clone is initialized.
    grid : GridDeclaration
        The holder-declared routing grid, with zero antecedent offset.
    patterns : PatternSummaryTable
        The holder's hydrograph summaries on that grid, in its pattern order (kind ``hydrograph``, the grid's
        flow unit, ``peak_value`` the peak-window mean flow); see
        ``stochastics.hydrograph_preparation.PreparedHydrographPatterns``.
    units : ForcingUnitTable
        One ``source`` row: the primary source the hydrographs feed.
    events_per_bin : int
        Positive number of draws in each bin (per realization in ``FullUncertainty``).
    master_seed : int
        The master seed in ``[0, 2**31)``.
    seasonality : sequence of float
        Twelve nonnegative month weights, normalized in declared order.
    slots : RandomSlotTable, RandomSlotsDocument or None, optional
        Model-declared slots. Event-cadence uniform and seed slots in every mode (grouped uniform slots use the
        group as their stream name and keep one equal-valued column per slot); realization-cadence percentile and
        row slots in ``Predictive`` (per event) and ``FullUncertainty`` (per realization). A document also
        supplies ``per_event_seam``.
    scaling_mode : str, default "entire_pattern"
        ``entire_pattern`` or ``peak_duration_window`` (where the holder applies the factor; the decisions do not
        depend on it).
    mode : str, default "PointEstimate"
        ``PointEstimate``, ``Predictive`` or ``FullUncertainty``.
    model_configuration_hash : str or None, optional
        Holder-declared lower-case SHA-256 binding the recipe to its routing configuration.
    realizations : int or None, optional
        The realization count R, required in ``FullUncertainty`` (absent or 1 otherwise).
    epistemic_scheme : str, default "LatinHypercube"
        The epistemic design of the percentile consumers (``LatinHypercube`` or ``MonteCarlo``).
    seasonality_uncertainty : SeasonalitySource or None, optional
        The seasonality source (``WilsonScore`` or ``Dirichlet``); its realization's PMF draws the months.
    per_event_seam : bool or None, optional
        The model's random-slots declaration of ``per_event_seam`` (taken from a ``RandomSlotsDocument`` when
        None). Recorded as ``inputs.per_event_seam`` when true.
    frequency_curve_identity : collections.abc.Mapping or None, optional
        Holder-declared identity of an uncertain curve in ``Predictive`` or ``FullUncertainty``: exactly
        ``frequency_curve_content_hash`` and ``frequency_ensemble_sha256`` (lower-case SHA-256), recorded in place
        of the generator's own.
    realizations_per_chunk : int, optional
        Whole realizations per recipe chunk of a ``FullUncertainty`` recipe (default 64, ``Recipe.rechunk``); the
        decisions and the fingerprint do not depend on it.

    Returns
    -------
    Recipe
        The validated recipe (design ``volume-frequency``): ``magnitude`` is the curve quantile, ``areal_factor``
        one, ``target`` the critical-duration mean flow and ``scale_factor`` the target over the pattern's
        ``peak_value``.

    Raises
    ------
    TypeError
        If a typed input or integer is invalid, ``realizations_per_chunk`` included.
    ValueError
        For an unsupported curve, mode, slot or source; inconsistent units, duration or grid; invalid
        seasonality; a month a positive seasonality weight draws that no pattern serves; a nonrepresentable
        quantile or scale factor; a tabular curve without the declared ``FrequencyCurve`` percentile slot, or that
        slot without a tabular curve; a ``realizations_per_chunk`` that is not positive or is given for a single
        pass.
    RecipeValidationError
        Code ``point-estimate-curve`` for a tabular curve in ``PointEstimate`` (it is percentile-driven), code
        ``stored-point-curve`` for a stored point table (those documents hold precipitation depths only), code
        ``antecedent-offset`` for a grid with an antecedent offset, and code ``cadence-seam`` for a ``Predictive`` recipe of realization-cadence slots whose model does not declare
        ``per_event_seam``.
    KnowledgeError
        From ``draw_knowledge`` (for example ``pool-dual-use``).
    RuntimeError
        If a scale factor overflows or underflows.

    Notes
    -----
    The streams and their consumers:

    - ``Magnitude`` (bin-major), ``Seasonality``, ``Patterns``: the single-pass tables, or the per-realization
      generators seeded from ``CreateSeedVector``;
    - model slots such as ``StartingPool:{token}`` (or ``StartingPools`` when comonotonic) and
      ``ReservoirUncertainty:{token}``: the same, the seeds drawn as ``Next(1, int.MaxValue)`` at every event,
      skipped ones included;
    - ``Epistemic`` (or ``Epistemic:{consumer}``), ``FrequencyCurve.Uncertainty``, ``Seasonality.Uncertainty`` and
      the row-slot streams: ``InitializeUncertaintySources`` at the realization count (``FullUncertainty``) or
      the event count (``Predictive``).

    No new stream is introduced.

    Examples
    --------
    See the user guide *Volume-frequency recipes* for a complete run.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")
    if model_configuration_hash is not None and (
            not isinstance(model_configuration_hash, str) or len(model_configuration_hash) != 64 or
            any(character not in "0123456789abcdef" for character in model_configuration_hash)):
        raise ValueError("model_configuration_hash must be a lower-case SHA-256 or None.")
    knowledge = mode != "PointEstimate"
    if mode == "FullUncertainty":
        if realizations is None:
            raise ValueError("A FullUncertainty recipe needs a positive integer number of realizations.")
        realizations = _positive_int(realizations, "realizations")
    elif realizations not in (None, 1) or isinstance(realizations, (bool, np.bool_)):
        raise ValueError(f"A {mode} recipe holds one realization; realizations must be absent or 1.")
    else:
        realizations = 1
    realizations_per_chunk = check_realizations_per_chunk(realizations_per_chunk, mode)
    tabular_curve = isinstance(curve, TabularFrequencyCurve)
    if tabular_curve and not knowledge:
        raise RecipeValidationError(
            "point-estimate-curve", "A tabular curve is percentile-driven; the volume-frequency generator takes it in "
                                    "the Predictive and FullUncertainty modes only (a PointEstimate recipe takes a "
                                    "certain or an estimated uncertain FrequencyCurve).")
    if isinstance(curve, (StoredPointMean, StoredPointMedian)):
        raise RecipeValidationError(
            "stored-point-curve", "Stored point tables hold precipitation depths (contracts Section 30.9); the "
                                  "volume-frequency generator takes a FrequencyCurve of average flow or volume, or a "
                                  "TabularFrequencyCurve in Predictive and FullUncertainty.")
    if not isinstance(curve, FrequencyCurve) and not tabular_curve:
        raise TypeError("curve must be a FrequencyCurve (an average-flow or volume curve), or a "
                        "TabularFrequencyCurve in Predictive and FullUncertainty; stored point tables are not "
                        "supported by the volume-frequency generator.")
    if not isinstance(magnitude, MagnitudeStratification):
        raise TypeError("magnitude must be a MagnitudeStratification.")
    magnitude.require_recipe_rule()
    if not isinstance(grid, GridDeclaration) or not isinstance(patterns, PatternSummaryTable):
        raise TypeError("grid and patterns must be GridDeclaration and PatternSummaryTable.")
    if not isinstance(units, ForcingUnitTable) or units.rows != 1 or units["kind"][0] != "source":
        raise ValueError("units must hold exactly one source row: the primary source the hydrographs feed.")
    events_per_bin = _positive_int(events_per_bin, "events_per_bin")
    if isinstance(master_seed, (bool, np.bool_)):
        raise TypeError("master_seed must be an integer.")
    master_seed = operator.index(master_seed)
    if not 0 <= master_seed < 2**31:
        raise ValueError("master_seed must lie in [0, 2**31).")
    if scaling_mode not in PATTERN_SCALING_MODES:
        raise ValueError(f"scaling_mode must be one of {PATTERN_SCALING_MODES}.")
    check_no_antecedent_offset(grid, "volume-frequency")
    if curve.variable not in (FrequencyVariable.AVERAGE_FLOW, FrequencyVariable.VOLUME):
        raise ValueError("curve must describe an average flow or a volume; a precipitation-depth curve belongs to "
                         "the rainfall-frequency generator.")
    if curve.unit_system.value != grid.unit_system or curve.duration_hours != grid.critical_duration_hours:
        raise ValueError("curve units and duration must match the grid's unit system and critical duration.")
    valid, messages = curve.validate()
    if not valid:
        raise ValueError("curve is invalid: " + " ".join(messages))
    uncertain_curve = not tabular_curve and curve.is_uncertain
    if magnitude.tail_bin and not (knowledge and uncertain_curve):
        # PointEstimate reads an uncertain curve's tabulated mean; the knowledge modes read parametric rows. A
        # certain or tabular curve is read through its own table, which must reach the tail bin's draws.
        if uncertain_curve and not curve.is_estimated:
            raise ValueError("An uncertain curve must be estimated (or carry an imported ensemble) before its point "
                             "curve or realizations can be served.")
        from stochastics.apply.frequency import check_tail_bin_support
        check_tail_bin_support(curve.sample_function(), magnitude)
    ensemble = None
    if uncertain_curve:
        if not curve.is_estimated:
            raise ValueError("An uncertain curve must be estimated (or carry an imported ensemble) before its point "
                             "curve or realizations can be served.")
        if knowledge:
            ensemble = curve.stored_ensemble
            if ensemble is None:
                raise ValueError("The uncertain curve has no valid parameter sets to serve.")
    critical_steps = grid.critical_steps
    if (not patterns.rows or np.any(patterns["kind"] != "hydrograph") or
            np.any(patterns["value_unit"] != flow_unit(grid.unit_system)) or np.any(patterns["peak_value"] <= 0) or
            np.any(patterns["peak_start_step"] + critical_steps > grid.window_steps)):
        raise ValueError("patterns must be hydrograph summaries with positive peak-window mean flows in the grid's "
                         "flow unit and peak windows inside the event window.")
    if not knowledge and seasonality_uncertainty is not None:
        raise ValueError("Knowledge-uncertainty sources belong to Predictive and FullUncertainty recipes; a "
                         "PointEstimate recipe uses the fixed inputs.")
    if epistemic_scheme not in EPISTEMIC_SCHEMES:
        raise ValueError(f"epistemic_scheme must be one of {EPISTEMIC_SCHEMES}; got {epistemic_scheme!r}.")
    if seasonality_uncertainty is not None:
        if not isinstance(seasonality_uncertainty, SeasonalitySource):
            raise TypeError("seasonality_uncertainty must be a SeasonalitySource.")
        valid, messages = seasonality_uncertainty.validate()
        if not valid:
            raise ValueError("seasonality_uncertainty is invalid: " + " ".join(messages))
    months = np.asarray(seasonality, dtype=np.float64)
    if months.shape != (12,) or np.any(~np.isfinite(months)) or np.any(months < 0):
        raise ValueError("seasonality must contain twelve finite nonnegative month weights.")
    pmf, month_cdf = _cumulative(months, "seasonality")
    pools = []
    for month in range(12):
        eligible = np.flatnonzero(patterns["eligible_months"][:, month])
        if seasonality_uncertainty is None and pmf[month] > 0 and not len(eligible):
            raise ValueError(f"patterns have no positive-weight entry eligible for month {month + 1}.")
        cdf = _cumulative(patterns["weight"][eligible], "pattern weights")[1] if len(eligible) else np.empty(0)
        pools.append((eligible, cdf))

    if per_event_seam is not None and not isinstance(per_event_seam, bool):
        raise TypeError("per_event_seam must be a boolean or None.")
    declared_seam = bool(per_event_seam)
    if isinstance(slots, RandomSlotsDocument):
        if per_event_seam is not None and per_event_seam != slots.per_event_seam:
            raise ValueError("per_event_seam differs from the random-slots declaration's.")
        declared_seam = slots.per_event_seam
        slots = slots.slots
    slots = RandomSlotTable.empty() if slots is None else slots
    if not isinstance(slots, RandomSlotTable):
        raise TypeError("slots must be a RandomSlotTable or a RandomSlotsDocument.")
    slot_entries = slots.lookup()
    if slots.rows:
        row_weights = slots["row_weights"]
        for index, name in enumerate(slots["slot"].tolist()):
            slot_entries[name]["row_weights"] = row_weights[index]
    event_slots = {}
    for name, entry in slot_entries.items():
        if entry["cadence"] != "event" or entry["kind"] in RECORD_READ_KINDS:
            continue  # initial-condition and record slots are supplied from a state record, never drawn here
        if entry["kind"] not in ("uniform", "seed"):
            raise ValueError("slots support event-cadence uniform and seed inputs and realization-cadence "
                             f"percentile and row inputs; slot {name!r} is an event-cadence {entry['kind']} slot.")
        if entry["kind"] == "seed" and entry["group"]:
            raise ValueError("slots cannot group seed inputs.")
        if entry["group"] in slot_entries:
            raise ValueError("A slots group cannot have the same name as an independent slot.")
        event_slots[name] = entry
    percentile_consumers, row_slots = _knowledge_slots(slot_entries, mode)
    _check_frequency_curve_slot(tabular_curve, percentile_consumers)
    if mode == "Predictive" and (percentile_consumers or row_slots) and not declared_seam:
        raise RecipeValidationError(
            "cadence-seam", "A Predictive recipe supplies realization-cadence slots per event only to a model whose "
                            "random-slots declaration sets per_event_seam; this model declares none.")

    strata = magnitude.clone()
    strata.initialize()
    per_realization = strata.number_of_bins * events_per_bin
    count = realizations * per_realization
    if count > np.iinfo(np.int32).max:
        raise ValueError("events_per_bin times the bin count times the realizations must fit int32.")
    layout = "stochastics-full-uncertainty-v1" if mode == "FullUncertainty" else "stochastics-single-pass-v1"

    # Knowledge draws: one per realization (FullUncertainty) or per event (Predictive).
    draws = None
    if knowledge:
        config = KnowledgeConfig(
            scheme=epistemic_scheme, percentile_consumers=tuple(percentile_consumers), row_slots=tuple(row_slots),
            curve_weights=None if ensemble is None else ensemble.row_weights,
            seasonality=seasonality_uncertainty, fixed_seasonality=months)
        draws = draw_knowledge(config, realizations if mode == "FullUncertainty" else per_realization, master_seed)
    tabular = None
    if tabular_curve:
        # One co-monotonic table sample per knowledge draw, at the declared slot's epistemic percentile
        # (TabularFrequencyCurve.AssignPercentiles/Initialize; the seed is unused).
        tabular = curve.clone()
        tabular.assign_percentiles(draws.percentiles.column("FrequencyCurve"))
        tabular.initialize(draws.count, derive_seed(master_seed, "FrequencyCurve.Uncertainty"))
    ensemble_rows = None if ensemble is None else ensemble.values.tolist()
    row_curves: dict[int, object] = {}
    point_curve = curve.sample_function() if ensemble is None and tabular is None else None

    def skips(probabilities: np.ndarray) -> np.ndarray:
        """Return the skip flag of each probability: a skipped event is never routed and needs no table coverage."""
        return np.array([strata.should_skip(float(p)) for p in probabilities.tolist()], dtype=bool)

    def draw_magnitudes(draw: int | None, probabilities: np.ndarray) -> np.ndarray:
        """Invert probabilities through the curve of a knowledge draw (the point curve without an ensemble)."""
        if tabular is not None:
            return _checked_magnitudes(tabular.get_realization(int(draw)), probabilities, skips(probabilities))
        if ensemble_rows is not None:
            row = int(draws.curve_row[draw])
            if row not in row_curves:
                row_curves[row] = family_distribution(curve.parent_distribution, ensemble_rows[row])
            return _checked_magnitudes(row_curves[row], probabilities, skips(probabilities))
        return _checked_magnitudes(point_curve, probabilities, skips(probabilities))

    def draw_pmf(draw: int) -> np.ndarray:
        """Return the monthly PMF of a knowledge draw as the source stores it (the configured weights without one)."""
        return draws.seasonality[draw] if seasonality_uncertainty is not None else months

    def stream_uniforms(name: str) -> np.ndarray:
        """Return the stream's uniforms of every event, in event order."""
        if layout == "stochastics-single-pass-v1":
            return MersenneTwister(derive_seed(master_seed, name)).next_doubles(count)
        seeds = seed_vector(master_seed, name, realizations)
        return np.concatenate([MersenneTwister(int(seed)).next_doubles(per_realization) for seed in seeds.tolist()])

    def stream_seeds(name: str) -> np.ndarray:
        """Return the stream's event seeds of every event, in event order (``Next(1, int.MaxValue)``)."""
        if layout == "stochastics-single-pass-v1":
            return seed_vector(master_seed, name, count)
        seeds = seed_vector(master_seed, name, realizations)
        return np.concatenate([MersenneTwister(int(seed)).next_integers(1, _INT32_MAX, per_realization)
                               for seed in seeds.tolist()])

    streams = [StreamRecord(name, layout, "stochastics") for name in _FORCING_STREAMS]
    uniforms = {name: stream_uniforms(name) for name in _FORCING_STREAMS}
    probabilities, weights = np.empty(count), np.empty(count)
    for r in range(realizations):
        for index in range(strata.number_of_bins):
            start = r * per_realization + index * events_per_bin
            span = slice(start, start + events_per_bin)
            probabilities[span], weights[span] = strata.sample_bin(index, uniforms["Magnitude"][span])
    realization_of = np.repeat(np.arange(realizations), per_realization)
    if knowledge and seasonality_uncertainty is not None:
        month_values = np.empty(count, dtype=np.int64)
        if mode == "FullUncertainty":
            for r in range(realizations):
                span = slice(r * per_realization, (r + 1) * per_realization)
                month_values[span] = sample_month(draw_pmf(r), uniforms["Seasonality"][span])
        else:
            for e in range(count):
                month_values[e] = sample_month(draw_pmf(e), uniforms["Seasonality"][e:e + 1])[0]
    else:
        month_values = Multinomial.categorical_indices(month_cdf, uniforms["Seasonality"]) + 1
    pattern_ids = np.empty(count, dtype=np.int32)
    for month in range(1, 13):
        rows = np.flatnonzero(month_values == month)
        if rows.size:
            eligible, cdf = pools[month - 1]
            if not len(eligible):
                raise ValueError(f"patterns have no positive-weight entry eligible for month {month}, which a "
                                 "seasonality realization draws.")
            pattern_ids[rows] = eligible[Multinomial.categorical_indices(cdf, uniforms["Patterns"][rows])]
    if ensemble_rows is None and tabular is None:
        magnitudes = draw_magnitudes(None, probabilities)
    else:
        magnitudes = np.empty(count)
        if mode == "FullUncertainty":
            for r in range(realizations):
                span = slice(r * per_realization, (r + 1) * per_realization)
                magnitudes[span] = draw_magnitudes(r, probabilities[span])
        elif tabular is not None:
            for e in range(count):
                magnitudes[e:e + 1] = draw_magnitudes(e, probabilities[e:e + 1])
        else:
            for row in np.unique(draws.curve_row).tolist():
                events = np.flatnonzero(draws.curve_row == row)
                magnitudes[events] = draw_magnitudes(int(events[0]), probabilities[events])
    targets = target_mean_flows(magnitudes, curve.variable, grid.critical_duration_hours, grid.unit_system)
    factors = np.array([compute_scale_factor(float(patterns["peak_value"][p]), float(target))
                        for p, target in zip(pattern_ids.tolist(), targets.tolist(), strict=True)])
    anchors = np.array([dotnet_ticks(datetime(grid.anchor_year, month, grid.anchor_day_of_month))
                        for month in range(1, 13)], dtype=np.int64)
    columns = {
        "event_index": np.arange(count, dtype=np.int64), "realization_id": realization_of.astype(np.int32),
        "event_in_realization": np.tile(np.arange(per_realization, dtype=np.int32), realizations),
        "stratum_id": np.tile(np.repeat(np.arange(strata.number_of_bins, dtype=np.int32), events_per_bin),
                              realizations),
        "weight": weights, "log_weight": np.zeros(count),
        "status": np.array([int(strata.should_skip(p)) for p in probabilities.tolist()], dtype=np.int8),
        "month": month_values.astype(np.int8), "event_start": anchors[month_values - 1],
        "year_id": np.full(count, -1, dtype=np.int32), "block_id": np.full(count, -1, dtype=np.int32),
        "draw_id": [None] * count, "nonexceedance": probabilities, "magnitude": magnitudes,
        "areal_factor": np.ones(count), "target": targets, "pattern_id": pattern_ids,
        "scale_factor": factors,
    }
    drawn = {}
    reserved = {s.name for s in streams}
    for name, entry in event_slots.items():
        stream = entry["group"] or name
        if stream in reserved:
            raise ValueError(f"slots stream {stream!r} collides with a forcing stream.")
        if is_knowledge_stream(stream) or (draws is not None and stream in draws.streams):
            raise RecipeValidationError("slot-stream-collision", f"slots stream {stream!r} collides with a "
                                                                 "knowledge-uncertainty stream.")
        if stream not in drawn:
            drawn[stream] = stream_uniforms(stream) if entry["kind"] == "uniform" else stream_seeds(stream)
            streams.append(StreamRecord(stream, layout, "model-slot"))
        columns[("u__" if entry["kind"] == "uniform" else "seed__") + name] = drawn[stream]

    k_unit = storage_per_flow_hour(grid.unit_system)
    configuration = {"magnitude": strata.to_dict(), "seasonality": months.tolist(), "scaling_mode": scaling_mode,
                     "basis": curve.variable.value, "critical_duration_hours": grid.critical_duration_hours,
                     "storage_per_flow_hour": k_unit}
    curve_inputs = {"frequency_curve_content_hash": curve.content_hash()}
    knowledge_inputs = {}
    if knowledge:
        streams += [StreamRecord(name, layout, "knowledge-uncertainty") for name in draws.streams
                    if name not in reserved]
        record: dict = {"scheme": epistemic_scheme}
        if seasonality_uncertainty is not None:
            source = seasonality_uncertainty
            record["seasonality_uncertainty"] = (
                {"type": "Dirichlet", "alpha": source.alpha.tolist()} if source.type == "Dirichlet" else
                {"type": "WilsonScore", "month_counts": source.month_counts.tolist(),
                 "confidence_level": source.confidence_level})
        configuration["knowledge"] = record
        if ensemble is not None:
            curve_inputs["frequency_ensemble_sha256"] = _ensemble_sha256(curve)
            if frequency_curve_identity is not None:
                curve_inputs = _checked_identity(frequency_curve_identity)
        elif frequency_curve_identity is not None:
            raise ValueError("frequency_curve_identity identifies an uncertain curve's stored ensemble; this curve "
                             "has none.")
        if declared_seam:
            knowledge_inputs["per_event_seam"] = True
        seasonality_rows = (np.stack([_normalized(draw_pmf(d)) for d in range(draws.count)])
                            if seasonality_uncertainty is not None else draws.seasonality)
        if mode == "Predictive":
            # Every source resolves per event: event e is knowledge draw e (its own ku_group).
            ku_group = per_event_groups(count)
            gathered = draws.take(ku_group)
            if ensemble is not None:
                columns["curve_row"] = gathered["curve_row"]
            if seasonality_uncertainty is not None:
                columns["seasonality"] = seasonality_rows
            columns.update({name: values for name, values in gathered.items() if name.startswith(("pct__", "row__"))})
            columns["ku_group"] = ku_group
    elif frequency_curve_identity is not None:
        raise ValueError("frequency_curve_identity belongs to Predictive and FullUncertainty recipes.")
    elif declared_seam:
        knowledge_inputs["per_event_seam"] = True
    native = numerics_identity()
    manifest = RecipeManifest(
        "volume-frequency", mode, "fixed-quota-event", "self-normalized-within-stratum",
        RecipeCounts(realizations, per_realization, strata.number_of_bins, events_per_bin), grid,
        SeedDeclaration(layout, master_seed=master_seed), "stochastics", __version__,
        streams=tuple(streams), numerics_version=native.version, configuration=configuration,
        inputs={"grid_fingerprint": grid.fingerprint, "pattern_table_sha256": patterns.content_sha256,
                "unit_table_fingerprint": units.content_sha256, "slot_table_sha256": slots.content_sha256,
                **curve_inputs, "numerics_assembly_sha256": native.sha256,
                **({"model_configuration_hash": model_configuration_hash} if model_configuration_hash else {}),
                **knowledge_inputs},
    )
    if mode == "FullUncertainty":
        realization_table = knowledge_realization_table(draws)
        if seasonality_uncertainty is not None:
            realization_table = RealizationTable({**realization_table.columns, "seasonality": seasonality_rows})
    else:
        realization_table = RealizationTable.single(areal_factor=1.0, seasonality=pmf)
    masses = [b.weight for b in strata.stratification_bins]
    return Recipe.build(manifest, columns, realizations=realization_table,
                        realizations_per_chunk=realizations_per_chunk,
                        strata=StrataTable({"realization_id": np.repeat(np.arange(realizations, dtype=np.int32),
                                                                        strata.number_of_bins),
                                            "stratum_id": np.tile(np.arange(strata.number_of_bins, dtype=np.int32),
                                                                  realizations),
                                            "mass": masses * realizations,
                                            "events": [events_per_bin] * (strata.number_of_bins * realizations)}),
                        patterns=patterns, units=units, slots=slots)
