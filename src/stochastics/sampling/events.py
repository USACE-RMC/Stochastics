"""The IID SST event sampler: exposure-weighted storm and placement draws aligned with a parent magnitude law.

Python implementations of ``SstEventSampler``, ``SstSampledEvent``, ``SstSamplingBand`` and
``SstFixedQuotaEventMetadata`` of the ``StormTransposition``, and their functional
surface (``make_parent``, ``create_event_sampler``, ``sample_events``, ``scale_event``,
``sample_annual_maxima``). The portable JSON/NPZ products live in ``stochastics.sampling.products`` and are
re-exported here under their published names.

A sampler prepares the joint event law of a ``TranspositionDepthTable`` (whole-block depths for
plain SST, peak-duration depths for a parametric parent): each pair weighs its nominal probability
times its storm's multiplicity over the largest multiplicity; with a parent, only pairs deeper than
``minimum_pattern_depth`` (zero: every wet pair) are eligible, so dry patterns are conditioned out
without thinning the parent's rate. Eligible pairs sorted by ``(depth, pair)`` fill the requested
bands in order, a tie group staying together in the band holding its lower cumulative mass (so a
band may be empty and the actual masses differ from the requested cuts); the running sums are Kahan
sums, and each table is the compensated cumulative sum over its total, exactly 1 from the last
positive weight on (``SstEventSampler.cs`` lines 47-101). A band's matched parent interval is its
cumulative-mass interval. One event takes four caller-supplied uniforms: the band from the proposal
table (the IID band proposal; the nominal masses by default), the storm from the band's storm table,
the placement uniformly within the storm's pairs in the band, and the magnitude as the parent
quantile of the event survival ``(1 - upper) + nominal * (1 - u)``, which scales the pattern by
``target / depth``. The event ratio is ``nominal / proposal`` of the band; the conditional ratio is 1.

With ``pattern_pairing="knn"`` (``stochastics.sampling.pattern_pairing``) the band and the magnitude are drawn as
above, and the pattern is drawn from the magnitude's donor set ``N_K(d)``, the pairs nearest it on the severity axis
holding at least ``K`` storms, by the storm uniform (the placement uniform is drawn but not read). The conditional
pattern law is the target model's, so the conditional ratio is still 1; the conditional storm probability column
carries ``q(j | d)`` and the placement column 1. ``rank-band``, the reference rule, is the class default.

``sample_rows`` is the vectorized 18-column form of ``sample``: the table searches are the reference
binary search vectorized over the rows (the same answer for every table, monotone or not), the parent
quantiles evaluate one value at a time through ``math``, so every row equals the reference row bit for bit
on the same platform. The context fingerprint is the reference SHA-256 of the sampling identity
stream, byte for byte. Argument errors raise ``TypeError`` or ``ValueError``, an unrepresentable
sample ``RuntimeError``.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics._kernels import sampling as _compiled
from stochastics.catalog.catalog import _divide
from stochastics._dotnet.netmath import _log
from stochastics._dotnet import DOTNET_NAN
from stochastics.sampling._text import dotnet_double, dotnet_int32, dotnet_string
from stochastics.sampling.pattern_pairing import (
    DEFAULT_PATTERN_NEIGHBOURS,
    PatternPairing,
    check_pattern_pairing,
    donor_masses,
)
from stochastics.sampling.parent import (
    RainfallEventParent,
    RainfallParentDefinition,
    _multiplicity_list,
    resolve_arrival_rate,
)
from stochastics.sampling.products import (
    EVENT_COLUMNS,
    _BoundArrays,
    export_annual_maxima,
    export_events,
    export_preparation,
    iter_pair_chunks,
    read_product,
)
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.scaling import PATTERN_SCALING_MODES, SstStormScaler, compute_scale_factor

if TYPE_CHECKING:
    from stochastics.transposition.kernels import ResponseKernels

__all__ = [
    "EVENT_COLUMNS",
    "FINGERPRINT_VERSION",
    "SstEventSampler",
    "SstFixedQuotaEventMetadata",
    "SstSampledEvent",
    "SstSamplingBand",
    "create_event_sampler",
    "export_annual_maxima",
    "export_events",
    "export_preparation",
    "iter_pair_chunks",
    "make_parent",
    "read_product",
    "sample_annual_maxima",
    "sample_events",
    "scale_event",
]

FINGERPRINT_VERSION: str = "sst-iid-aligned-v1"
"""The version string that opens the sampler's context-fingerprint stream."""

_OUT_OF_RANGE = "Specified argument was out of the range of valid values."
"""The default ``ArgumentOutOfRangeException`` message."""


# -- the compensated tables -------------------------------------------------------------------------------

def _kahan_sum(values: Sequence[float]) -> float:
    """Return the Kahan-compensated sequential sum (``SstEventSampler.Sum``; the compiled ``kahan_sum``)."""
    return float(_compiled.kahan_sum(np.asarray(values, dtype=np.float64)))


def _cumulative(weights: Sequence[float]) -> np.ndarray:
    """Return normalized compensated cumulative probabilities, refusing lost positive support (``Cumulative``).

    The Kahan total, the Kahan running sum over it, and exactly 1 from the last positive weight on
    (the compiled ``compensated_cumulative``).
    """
    values = np.asarray(weights, dtype=np.float64)
    result = np.empty(values.size, dtype=np.float64)
    if not _compiled.compensated_cumulative(values, result):
        raise ValueError("Positive sampling mass is below cumulative double precision; combine bands or reconcile "
                         "extreme exposures/proposals explicitly.")
    return result


def _select(cumulative: np.ndarray, uniform: float) -> int:
    """Return the first index whose cumulative value exceeds the uniform, else the last (``Select``)."""
    return bisect.bisect_right(cumulative, uniform, 0, cumulative.size - 1)


def _select_many(cumulative: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Return ``_select`` of every uniform: the same binary search, compiled, one uniform at a time.

    The search stays local: a Kahan running table can step down by an ulp at a zero weight, which
    ``Multinomial.CategoricalIndices`` refuses as a decreasing table.
    """
    result = np.zeros(uniforms.size, dtype=np.int64)
    if cumulative.size:
        _compiled.select_many(np.asarray(cumulative, dtype=np.float64), np.asarray(uniforms, dtype=np.float64),
                              result)
    return result


def _require_uniform(uniform: float) -> float:
    """Return a uniform in ``[0, 1)`` or raise (``RequireUniform``)."""
    u = float(uniform)
    if not math.isfinite(u) or u < 0.0 or u >= 1.0:
        raise ValueError("uniform is out of the range of valid values.")
    return u


def _uniform_array(values: Sequence[float], name: str) -> np.ndarray:
    """Return a float64 copy of a uniform array, refusing ``None``."""
    if values is None:
        raise TypeError(f"{name} must not be None.")
    return np.array(values, dtype=np.float64).ravel()


def _check_uniforms(values: np.ndarray, name: str) -> None:
    """Raise unless every value is a uniform in ``[0, 1)``."""
    if not np.all(np.isfinite(values) & (values >= 0.0) & (values < 1.0)):
        raise ValueError(f"{name} is out of the range of valid values.")


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return the array marked read-only."""
    array.flags.writeable = False
    return array


# -- records -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SstSamplingBand:
    """One prepared band: actual tied-depth masses and the matched parent event quantile interval.

    Parameters
    ----------
    index : int
        The configured band index, empty bands included.
    nominal_probability : float
        The actual nominal mass after ties and the optional dry-shape conditioning.
    proposal_probability : float
        The IID proposal mass; exactly zero for an empty band.
    parent_cdf_lower : float
        The lower parent event non-exceedance boundary.
    parent_cdf_upper : float
        The upper parent event non-exceedance boundary.
    minimum_catalog_depth : float
        The minimum pattern depth, NaN when empty.
    maximum_catalog_depth : float
        The maximum pattern depth, NaN when empty.
    pair_count : int
        The number of eligible catalog/placement pairs.
    """

    index: int
    nominal_probability: float
    proposal_probability: float
    parent_cdf_lower: float
    parent_cdf_upper: float
    minimum_catalog_depth: float
    maximum_catalog_depth: float
    pair_count: int


@dataclass(frozen=True)
class SstSampledEvent:
    """One IID event draw with its complete likelihood components, independent of routing and chronology.

    Parameters
    ----------
    pair_index : int
        The depth-table row.
    storm_index : int
        The catalog storm.
    placement_index : int
        The native flat placement index.
    band_index : int
        The band.
    catalog_depth : float
        The unscaled basin-average depth of the table (peak critical-duration or whole-block).
    peak_start_hours : float
        The earliest source peak-window start.
    target_depth : float
        The sampled basin-average magnitude, or the catalog depth in plain SST.
    multiplier : float
        The whole-storm common scaling factor.
    parent_event_survival : float
        The magnitude's event survival; NaN in plain SST.
    nominal_band_probability : float
        The actual nominal band mass.
    proposal_band_probability : float
        The IID band proposal mass.
    conditional_storm_probability : float
        The storm's probability within the band (shared by target and proposal).
    conditional_placement_probability : float
        The placement's probability given the band and the storm.
    """

    pair_index: int
    storm_index: int
    placement_index: int
    band_index: int
    catalog_depth: float
    peak_start_hours: float
    target_depth: float
    multiplier: float
    parent_event_survival: float
    nominal_band_probability: float
    proposal_band_probability: float
    conditional_storm_probability: float
    conditional_placement_probability: float

    @property
    def conditional_likelihood_ratio(self) -> float:
        """The ratio conditional on the band, magnitude included: 1 for this nominal conditional design."""
        return 1.0

    @property
    def event_likelihood_ratio(self) -> float:
        """The full IID event likelihood ratio ``nominal / proposal`` (never a fixed-quota weight)."""
        return _divide(self.nominal_band_probability, self.proposal_band_probability)

    @property
    def log_event_likelihood_ratio(self) -> float:
        """``log(nominal) - log(proposal)``; a Poisson consumer sums it over every event of a year."""
        return _log(self.nominal_band_probability) - _log(self.proposal_band_probability)

    @property
    def nominal_pair_probability(self) -> float:
        """The nominal marginal probability of this pair, integrated over its magnitude interval."""
        return self.nominal_band_probability * self.conditional_storm_probability * self.conditional_placement_probability

    @property
    def proposal_pair_probability(self) -> float:
        """The proposal marginal probability of this pair."""
        return (self.proposal_band_probability * self.conditional_storm_probability
                * self.conditional_placement_probability)

    def integration_weight(self, sample_count: int) -> float:
        """Return the ordinary IID contribution ``w / N`` (no self-normalization).

        Parameters
        ----------
        sample_count : int
            The fixed positive total number of IID draws in the estimate.

        Returns
        -------
        float
            The event likelihood ratio divided by the draw count.

        Raises
        ------
        ValueError
            If the count is not positive.
        """
        count = operator.index(sample_count)
        if count <= 0:
            raise ValueError("sample_count is out of the range of valid values.")
        return self.event_likelihood_ratio / count


@dataclass(frozen=True)
class SstFixedQuotaEventMetadata:
    """The rainfall and weight semantics of an internally routed fixed-quota SST event.

    Parameters
    ----------
    pair_index : int
        The prepared peak-metric row.
    placement_index : int
        The native placement.
    source_storm_date : datetime.datetime
        The observed pattern date, not a simulated Poisson occurrence time.
    critical_duration_hours : float
        The magnitude duration.
    catalog_depth : float
        The unscaled full-basin peak at that duration.
    target_depth : float
        The sampled target for the original peak window.
    global_peak_depth : float
        The actual global peak after the selected scaling mode.
    source_peak_start_hours : float
        The original basin peak-window start in source hours.
    depth_units : str
        The catalog, parent and model depth units.
    scaling_mode : str
        Where the common multiplier applies (a scaling-mode token).
    nominal_band_probability : float
        The actual integration band mass.
    parent_event_survival : float
        The event-parent survival at the sampled target.
    integration_weight : float
        The fixed-quota contribution ``pi / E``, not an IID event likelihood.
    conditional_likelihood_ratio : float, default 1
        The nominal/proposal pattern likelihood conditional on the magnitude.
    """

    pair_index: int
    placement_index: int
    source_storm_date: datetime
    critical_duration_hours: float
    catalog_depth: float
    target_depth: float
    global_peak_depth: float
    source_peak_start_hours: float
    depth_units: str
    scaling_mode: str
    nominal_band_probability: float
    parent_event_survival: float
    integration_weight: float
    conditional_likelihood_ratio: float = 1.0

    @property
    def weight_scope(self) -> str:
        """The probability scope of this driver-owned record: ``"fixed-quota"``."""
        return "fixed-quota"

    @property
    def parent_integration_weight(self) -> float:
        """The parent stratification contribution before the conditional pattern ratio."""
        return _divide(self.integration_weight, self.conditional_likelihood_ratio)

    @property
    def event_likelihood_ratio(self) -> None:
        """None: no IID event ratio exists for a deterministically allocated stratum draw."""
        return None


# -- the sampler -------------------------------------------------------------------------------------

class SstEventSampler:
    """The prepared, routing-independent IID SST sampler with exposure-weighted magnitude/pattern alignment.

    Parameters
    ----------
    depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
        Whole-block plain-SST or peak-duration parametric pair metrics.
    depth_units : str
        The catalog's explicit depth units; must match the parent's.
    band_probability_ends : sequence of float
        Strictly increasing requested nominal quantile ends, ending at exactly 1.
    parent : stochastics.sampling.parent.RainfallParentDefinition, optional
        An annual or POT definition, resolved at the operative (multiset) rate; omitted for plain SST.
    proposal_probabilities : sequence of float, optional
        IID band probabilities summing to 1, positive exactly on the nonempty bands (default: the
        actual nominal masses).
    storm_multiplicities : sequence of int, optional
        Bootstrap counts indexed by catalog storm (default: one each).
    minimum_pattern_depth : float, default 0
        The strict lower bound of eligible parametric pattern depths (zero keeps every wet pair); never
        thins the parent rate. Must be 0 without a parent.
    pattern_pairing : {"rank-band", "knn"}, default "rank-band"
        How a parent magnitude is paired with a pattern (``stochastics.sampling.pattern_pairing``): the reference
        alignment bands, or the severity-nearest donor storms; ``knn`` needs a parent.
    pattern_neighbours : int, default 50
        ``K`` of kNN pairing, the distinct storms every donor set holds at least (read only under ``knn``).

    Raises
    ------
    TypeError
        If the table, the units or the ends are missing.
    ValueError
        If the ends, the parent binding, the cutoff, the multiplicities, the proposal or the
        representable support is invalid.

    Examples
    --------
    >>> from datetime import datetime
    >>> import numpy as np
    >>> from stochastics.catalog.catalog import make_catalog, make_grid, make_storm
    >>> from stochastics.geometry import CellWeightMask, valid_placements
    >>> from stochastics.transposition.kernels import ResponseKernels
    >>> grid = make_grid(0, 0, 1, 1, 1, 3, "TEST")
    >>> storm = make_storm(np.array([[[0, 2, 8]], [[0, 2, 8]]], dtype=np.float32), 0, 0, 1,
    ...                    datetime(2000, 1, 1), 0, 0, 16, 10)
    >>> catalog = make_catalog(grid, [storm], 10, 2, 1, arrival_rate=2, arrival_rate_source="user_specified")
    >>> basin = CellWeightMask(grid, [0], [1.0])
    >>> domain = CellWeightMask(grid, [0, 1, 2], [1.0, 1.0, 1.0])
    >>> kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()
    >>> table = TranspositionDepthTable.create(kernels, 2.0)
    >>> parent = RainfallParentDefinition.pot_gpd(10.0, 2.0, 0.0, 2.0, 2.0, "mm")
    >>> sampler = SstEventSampler(table, "mm", [1.0], parent)
    >>> event = sampler.sample(0.5, 0.5, 0.5, 0.5)
    >>> event.catalog_depth, round(event.target_depth, 6)
    (16.0, 11.386294)
    """

    def __init__(self, depth_table: TranspositionDepthTable, depth_units: str, band_probability_ends: Sequence[float],
                 parent: RainfallParentDefinition | None = None,
                 proposal_probabilities: Sequence[float] | None = None,
                 storm_multiplicities: Sequence[int] | None = None, minimum_pattern_depth: float = 0.0, *,
                 pattern_pairing: str = "rank-band", pattern_neighbours: int = DEFAULT_PATTERN_NEIGHBOURS) -> None:
        if depth_table is None:
            raise TypeError("depth_table must not be None.")
        if not isinstance(depth_table, TranspositionDepthTable):
            raise TypeError(f"depth_table must be a TranspositionDepthTable; got {type(depth_table).__name__}.")
        if depth_units is None:
            raise TypeError("depth_units must not be None.")
        if not isinstance(depth_units, str):
            raise TypeError(f"depth_units must be a string; got {type(depth_units).__name__}.")
        if not depth_units.strip():
            raise ValueError("depth_units: The value cannot be an empty string or composed entirely of whitespace.")
        if band_probability_ends is None:
            raise TypeError("band_probability_ends must not be None.")
        if parent is not None and not isinstance(parent, RainfallParentDefinition):
            raise TypeError(f"parent must be a RainfallParentDefinition; got {type(parent).__name__}.")
        ends = [float(x) for x in band_probability_ends]
        if (not ends or ends[-1] != 1.0
                or any(not math.isfinite(x) or x <= (0.0 if i == 0 else ends[i - 1]) for i, x in enumerate(ends))):
            raise ValueError("band_probability_ends: Band ends must increase strictly from above zero through exactly "
                             "one.")
        if parent is not None and (depth_units != parent.depth_units
                                   or depth_table.critical_duration_hours != parent.critical_duration_hours):
            raise ValueError("parent: Parametric sampling requires pair peak metrics at the parent's exact duration "
                             "and declared depth units.")
        self._table = depth_table
        self._depth_units = depth_units
        minimum = float(minimum_pattern_depth)
        if not math.isfinite(minimum) or minimum < 0.0 or (parent is None and minimum != 0.0):
            raise ValueError("minimum_pattern_depth is out of the range of valid values.")
        self._minimum_pattern_depth = minimum
        pairing, neighbours = check_pattern_pairing(pattern_pairing, pattern_neighbours)
        if pairing == "knn" and parent is None:
            raise ValueError("pattern_pairing: kNN pattern pairing pairs parent magnitudes with patterns; it needs a "
                             "parent.")
        self._pattern_pairing = pairing
        self._pattern_neighbours = neighbours
        catalog = depth_table.catalog
        multiplicities = ([1] * len(catalog.storms) if storm_multiplicities is None
                          else _multiplicity_list(storm_multiplicities))
        self._arrival_rate = resolve_arrival_rate(catalog, multiplicities)
        self._multiplicities = tuple(multiplicities)
        self._parent = None if parent is None else parent.resolve(catalog, multiplicities)

        storms = depth_table.storm_indices
        depths = depth_table.depths
        pair_counts = np.array(multiplicities, dtype=np.int64)[storms]
        weights = donor_masses(depth_table.nominal_probabilities, storms, multiplicities)
        if np.any((weights == 0.0) & (pair_counts > 0)):
            raise ValueError("storm_multiplicities: Positive pair support underflows at these exposures and "
                             "multiplicities; reconcile the numerical range explicitly.")
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        total = float(_compiled.kahan_sum(weights))
        if parent is None:
            eligible_mask = np.ones(weights.size, dtype=bool)
        else:
            eligible_mask = depths > minimum
        eligible = float(_compiled.kahan_sum_where(weights, eligible_mask))
        if not eligible > 0.0:
            raise ValueError("depth_table: No eligible positive-depth shape remains for the parent.")
        self._eligible_shape_probability = eligible / total
        if parent is None:
            self._excluded_dry_shape_probability = 0.0
        else:
            dry = float(_compiled.kahan_sum_where(weights, depths == 0.0)) / total
            self._excluded_dry_shape_probability = 0.0 if dry < 0.0 else 1.0 if dry > 1.0 else dry
        # kNN pairing indexes the eligible pairs once; the bands below still carry the IID band proposal.
        self._pairing = (PatternPairing(depths, storms, np.where(eligible_mask, weights, 0.0), neighbours)
                         if pairing == "knn" else None)
        candidates = np.flatnonzero((weights > 0.0) & eligible_mask)
        keys = depths[candidates]
        # double.CompareTo order: NaN first, then by value (-0 equals +0), ties by pair index.
        # A stable sort on the depth over candidates already in pair order is the (depth, pair) order;
        # NaN depths, which a stable NumPy sort would put last, go first in pair order.
        missing = np.isnan(keys)
        present = candidates[~missing]
        order = np.concatenate([candidates[missing], present[np.argsort(keys[~missing], kind="stable")]])
        band_of = np.empty(order.size, dtype=np.int64)
        _compiled.assign_bands(order, np.ascontiguousarray(depths, dtype=np.float64), weights,
                               np.array(ends, dtype=np.float64), eligible, band_of)
        # Each band's members in the walk's order (a stable filter of the depth order).
        members = [order[band_of == b] for b in range(len(ends))]
        masses = [float(_compiled.kahan_sum_indexed(weights, m, 0, m.size)) / eligible for m in members]
        nominal_cumulative = _cumulative(masses)
        for i in range(len(masses)):
            masses[i] = float(nominal_cumulative[i]) - (0.0 if i == 0 else float(nominal_cumulative[i - 1]))
        if proposal_probabilities is None:
            proposals = list(masses)
        else:
            proposals = [float(p) for p in proposal_probabilities]
        if (len(proposals) != len(masses)
                or any(not math.isfinite(p) or p < 0.0 or (p > 0.0) != (masses[i] > 0.0)
                       for i, p in enumerate(proposals))
                or abs(_kahan_sum(proposals) - 1.0) > 1e-12):
            raise ValueError("proposal_probabilities: Proposal probabilities must sum to one, cover every positive "
                             "band and be zero for empty bands.")
        self._proposal_cumulative = _read_only(_cumulative(proposals))
        self._groups: list[tuple[np.ndarray, ...]] = []
        self._group_storms: list[np.ndarray] = []
        self._group_offsets: list[np.ndarray] = []
        self._group_pairs: list[np.ndarray] = []
        self._storm_cumulative: list[np.ndarray] = []
        self._storm_probabilities: list[np.ndarray] = []
        # The concatenated tables of the compiled row sampler, built on first use by _flat_tables.
        self._flat: tuple[np.ndarray, ...] | None = None
        bands: list[SstSamplingBand] = []
        for s in range(len(ends)):
            proposals[s] = float(self._proposal_cumulative[s]) - (0.0 if s == 0 else
                                                                  float(self._proposal_cumulative[s - 1]))
            # Groups by ascending storm, each group's pairs ascending (a sort on (storm, pair)).
            band_pairs = members[s]
            by_pair = np.sort(band_pairs)
            grouped = by_pair[np.argsort(storms[by_pair], kind="stable")]
            grouped_storms = storms[grouped]
            starts = np.flatnonzero(np.diff(grouped_storms)) + 1 if grouped.size else np.zeros(0, dtype=np.int64)
            offsets = np.concatenate([[0], starts, [grouped.size]]).astype(np.int64) if grouped.size \
                else np.zeros(1, dtype=np.int64)
            group_count = offsets.size - 1
            group_mass = np.array([_compiled.kahan_sum_indexed(weights, grouped, int(offsets[j]), int(offsets[j + 1]))
                                   for j in range(group_count)], dtype=np.float64)
            storm_cumulative = _cumulative(group_mass) if group_count else np.zeros(0, dtype=np.float64)
            probabilities = np.diff(storm_cumulative, prepend=0.0) if group_count else np.zeros(0, dtype=np.float64)
            group_arrays = tuple(_read_only(grouped[int(offsets[j]):int(offsets[j + 1])].copy())
                                 for j in range(group_count))
            self._groups.append(group_arrays)
            self._group_storms.append(_read_only(grouped_storms[offsets[:-1]].astype(np.int64)))
            self._group_offsets.append(_read_only(offsets))
            self._group_pairs.append(_read_only(grouped.astype(np.int64)))
            self._storm_cumulative.append(_read_only(storm_cumulative))
            self._storm_probabilities.append(_read_only(probabilities))
            bands.append(SstSamplingBand(
                s, masses[s], proposals[s], 0.0 if s == 0 else float(nominal_cumulative[s - 1]),
                float(nominal_cumulative[s]),
                DOTNET_NAN if not band_pairs.size else float(depths[band_pairs[0]]),
                DOTNET_NAN if not band_pairs.size else float(depths[band_pairs[-1]]), int(band_pairs.size)))
        self._bands = tuple(bands)
        self._ends = tuple(ends)
        self._context_fingerprint = self._fingerprint()

    def _fingerprint(self) -> str:
        """Return the SHA-256 of the sampling identity stream (``Fingerprint``)."""
        parts = [dotnet_string(FINGERPRINT_VERSION), dotnet_string(self._table.context_fingerprint),
                 dotnet_string(self._depth_units),
                 dotnet_string("plain" if self._parent is None else self._parent.definition.to_xml(formatted=False)),
                 dotnet_double(self._arrival_rate)]
        if self._minimum_pattern_depth != 0.0:
            parts += [dotnet_string("minimum-pattern-depth"), dotnet_double(self._minimum_pattern_depth)]
        if self._pattern_pairing == "knn":
            parts += [dotnet_string("pattern-pairing"), dotnet_string("knn"), dotnet_int32(self._pattern_neighbours)]
        parts.append(dotnet_int32(len(self._ends)))
        for end, band in zip(self._ends, self._bands, strict=True):
            parts += [dotnet_double(end), dotnet_double(band.nominal_probability),
                      dotnet_double(band.proposal_probability)]
        parts.append(dotnet_int32(len(self._multiplicities)))
        parts += [dotnet_int32(c) for c in self._multiplicities]
        return hashlib.sha256(b"".join(parts)).hexdigest()

    # -- properties ----------------------------------------------------------------------------------

    @property
    def depth_table(self) -> TranspositionDepthTable:
        """The immutable pair metrics, shared between clones."""
        return self._table

    @property
    def depth_units(self) -> str:
        """The declared depth units."""
        return self._depth_units

    @property
    def minimum_pattern_depth(self) -> float:
        """The strict lower bound on eligible parametric pattern depths, in catalog units."""
        return self._minimum_pattern_depth

    @property
    def pattern_pairing(self) -> str:
        """How a parent magnitude is paired with a pattern: ``rank-band`` or ``knn``."""
        return self._pattern_pairing

    @property
    def pattern_neighbours(self) -> int:
        """``K`` of kNN pairing (configured under either pairing, read only under ``knn``)."""
        return self._pattern_neighbours

    @property
    def pairing(self) -> PatternPairing | None:
        """The kNN donor index (shared by clones), or None under ``rank-band``."""
        return self._pairing

    @property
    def parent(self) -> RainfallEventParent | None:
        """The resolved parametric event parent, or None for plain SST."""
        return self._parent

    @property
    def arrival_rate(self) -> float:
        """The common target/proposal Poisson rate in events per year."""
        return self._arrival_rate

    @property
    def storm_multiplicities(self) -> tuple[int, ...]:
        """The per-catalog-storm counts used in selection and rate resolution."""
        return self._multiplicities

    @property
    def excluded_dry_shape_probability(self) -> float:
        """The nominal dry-shape probability removed by parametric conditioning (the rate is not thinned)."""
        return self._excluded_dry_shape_probability

    @property
    def eligible_shape_probability(self) -> float:
        """The directly summed eligible shape probability (never one minus the dry mass)."""
        return self._eligible_shape_probability

    @property
    def bands(self) -> tuple[SstSamplingBand, ...]:
        """The actual bands, tie-induced empty bands included."""
        return self._bands

    @property
    def band_probability_ends(self) -> tuple[float, ...]:
        """The requested band ends."""
        return self._ends

    @property
    def context_fingerprint(self) -> str:
        """The identity of the metrics, units, multiset, parent, requested cuts and actual proposal."""
        return self._context_fingerprint

    @property
    def proposal_cumulative(self) -> np.ndarray:
        """The normalized compensated cumulative band proposal (read-only)."""
        return self._proposal_cumulative

    def storm_cumulative(self, band_index: int) -> np.ndarray:
        """Return a band's normalized compensated cumulative storm table (read-only).

        Parameters
        ----------
        band_index : int
            The band.

        Returns
        -------
        numpy.ndarray
            One value per storm group of the band.
        """
        return self._storm_cumulative[self._band(band_index)]

    def storm_probabilities(self, band_index: int) -> np.ndarray:
        """Return a band's conditional storm probabilities (the differences of its storm table; read-only).

        Parameters
        ----------
        band_index : int
            The band.

        Returns
        -------
        numpy.ndarray
            One probability per storm group.
        """
        return self._storm_probabilities[self._band(band_index)]

    def band_groups(self, band_index: int) -> tuple[np.ndarray, ...]:
        """Return a band's storm groups: per storm (ascending), its pairs in the band (ascending).

        Parameters
        ----------
        band_index : int
            The band.

        Returns
        -------
        tuple of numpy.ndarray
            The read-only int64 pair arrays.
        """
        return self._groups[self._band(band_index)]

    def _band(self, band_index: int) -> int:
        """Return a checked band index."""
        b = operator.index(band_index)
        if b < 0 or b >= len(self._bands):
            raise ValueError("band is out of the range of valid values.")
        return b

    # -- sampling ------------------------------------------------------------------------------------

    def sample(self, band_uniform: float, storm_uniform: float, placement_uniform: float,
               magnitude_uniform: float) -> SstSampledEvent:
        """Draw one IID joint event from four independent caller-supplied uniforms (``Sample``).

        Parameters
        ----------
        band_uniform : float
            The band uniform in ``[0, 1)``.
        storm_uniform : float
            The conditional storm uniform in ``[0, 1)``.
        placement_uniform : float
            The conditional placement uniform in ``[0, 1)``.
        magnitude_uniform : float
            The magnitude uniform in ``[0, 1)`` (validated but unused in plain SST).

        Returns
        -------
        SstSampledEvent
            The event and its full likelihood components.

        Raises
        ------
        ValueError
            If a uniform is outside ``[0, 1)``.
        RuntimeError
            If the parent magnitude is not representable.
        """
        ub = _require_uniform(band_uniform)
        us = _require_uniform(storm_uniform)
        up = _require_uniform(placement_uniform)
        um = _require_uniform(magnitude_uniform)
        s = _select(self._proposal_cumulative, ub)
        band = self._bands[s]
        if self._pairing is not None:
            return self._sample_paired(s, us, um)
        j = _select(self._storm_cumulative[s], us)
        pairs = self._groups[s][j]
        pair = int(pairs[min(pairs.size - 1, int(up * pairs.size))])
        if self._parent is None:
            survival = DOTNET_NAN
        else:
            survival = (1.0 - band.parent_cdf_upper) + band.nominal_probability * (1.0 - um)
        depth, start = self._table.pair_peak(pair)
        target = depth if self._parent is None else self._parent.quantile_from_survival(survival)
        multiplier = 1.0 if self._parent is None else compute_scale_factor(depth, target)
        return SstSampledEvent(pair, int(self._table.storm_indices[pair]), int(self._table.placement_indices[pair]), s,
                               depth, start, target, multiplier, survival,
                               band.nominal_probability, band.proposal_probability,
                               float(self._storm_probabilities[s][j]), 1.0 / pairs.size)

    def _sample_paired(self, band_index: int, storm_uniform: float, magnitude_uniform: float) -> SstSampledEvent:
        """Draw the magnitude in a band and its pattern from the magnitude's kNN donor set."""
        band = self._bands[band_index]
        assert self._parent is not None and self._pairing is not None
        survival = (1.0 - band.parent_cdf_upper) + band.nominal_probability * (1.0 - magnitude_uniform)
        target = self._parent.quantile_from_survival(survival)
        chosen = self._pairing.select([target], [storm_uniform])
        pair = int(chosen.pair_index[0])
        depth, start = self._table.pair_peak(pair)
        return SstSampledEvent(pair, int(self._table.storm_indices[pair]), int(self._table.placement_indices[pair]),
                               band_index, depth, start, target, compute_scale_factor(depth, target), survival,
                               band.nominal_probability, band.proposal_probability,
                               float(chosen.nominal_probability[0]), 1.0)

    def sample_rows(self, band_uniforms: Sequence[float], storm_uniforms: Sequence[float],
                    placement_uniforms: Sequence[float], magnitude_uniforms: Sequence[float]) -> np.ndarray:
        """Sample a batch into one 18-column float64 matrix (``SampleRows``, vectorized).

        Parameters
        ----------
        band_uniforms : sequence of float
            The IID band uniforms.
        storm_uniforms : sequence of float
            The conditional storm uniforms.
        placement_uniforms : sequence of float
            The conditional placement uniforms.
        magnitude_uniforms : sequence of float
            The conditional magnitude uniforms.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, 18)``, the ``EVENT_COLUMNS`` (integer columns exact as float64). No batch
            normalization is performed.

        Raises
        ------
        TypeError
            If an array is missing.
        ValueError
            If the lengths differ or a uniform is outside ``[0, 1)``.
        RuntimeError
            If a parent magnitude is not representable.
        """
        ub = _uniform_array(band_uniforms, "band_uniforms")
        us = _uniform_array(storm_uniforms, "storm_uniforms")
        up = _uniform_array(placement_uniforms, "placement_uniforms")
        um = _uniform_array(magnitude_uniforms, "magnitude_uniforms")
        count = ub.size
        if us.size != count or up.size != count or um.size != count:
            raise ValueError("All four uniform arrays must have equal lengths.")
        for values in (ub, us, up, um):
            _check_uniforms(values, "uniform")
        nominal = np.array([b.nominal_probability for b in self._bands], dtype=np.float64)
        proposal = np.array([b.proposal_probability for b in self._bands], dtype=np.float64)
        upper = np.array([b.parent_cdf_upper for b in self._bands], dtype=np.float64)
        log_ratio = np.array([_log(b.nominal_probability) - _log(b.proposal_probability) if b.pair_count else math.nan
                              for b in self._bands], dtype=np.float64)
        if self._pairing is not None:
            return self._paired_rows(ub, us, um, nominal, proposal, upper, log_ratio)
        # One compiled pass draws every row's band, storm group and pair with the binary searches of
        # _select (the proposal table, then the band's storm table) and writes the columns with the vectorized path's operations, element by element.
        tables = self._flat_tables()
        result = np.empty((count, 18), dtype=np.float64)
        empty = _compiled.sample_event_rows(self._proposal_cumulative, *tables, self._table.storm_indices,
                                            self._table.placement_indices, self._table.depths,
                                            self._table.peak_start_hours, nominal, proposal, log_ratio, ub, us, up,
                                            self._parent is None, DOTNET_NAN, result)
        if empty >= 0:
            raise IndexError(f"Row {empty} draws a band that holds no storm group.")
        if self._table.method != "exact":
            # The bands were drawn from round-off depths; the drawn pairs' columns take the exact-order values.
            result[:, 4], result[:, 5] = self._table.pair_peaks(result[:, 0].astype(np.int64))
            if self._parent is None:
                result[:, 6] = result[:, 4]
        if self._parent is not None:
            bands = result[:, 3].astype(np.int64)
            depths = result[:, 4]
            survivals = (1.0 - upper[bands]) + nominal[bands] * (1.0 - um)
            targets = self._parent.quantile_rows(survivals)
            result[:, 6] = targets
            result[:, 7] = [compute_scale_factor(d, t) for d, t in zip(depths.tolist(), targets.tolist(), strict=True)]
            result[:, 8] = survivals
        return result

    def _paired_rows(self, band_uniforms: np.ndarray, storm_uniforms: np.ndarray, magnitude_uniforms: np.ndarray,
                     nominal: np.ndarray, proposal: np.ndarray, upper: np.ndarray, log_ratio: np.ndarray) -> np.ndarray:
        """Return the 18 columns of kNN-paired rows: band and magnitude as ranked, the pattern from the donor set."""
        assert self._parent is not None and self._pairing is not None
        bands = _select_many(self._proposal_cumulative, band_uniforms)
        survivals = (1.0 - upper[bands]) + nominal[bands] * (1.0 - magnitude_uniforms)
        targets = self._parent.quantile_rows(survivals)
        chosen = self._pairing.select(targets, storm_uniforms)
        pairs = chosen.pair_index
        depths, starts = self._table.pair_peaks(pairs)
        result = np.empty((bands.size, 18), dtype=np.float64)
        result[:, 0] = pairs
        result[:, 1] = self._table.storm_indices[pairs]
        result[:, 2] = self._table.placement_indices[pairs]
        result[:, 3] = bands
        result[:, 4] = depths
        result[:, 5] = starts
        result[:, 6] = targets
        result[:, 7] = [compute_scale_factor(d, t) for d, t in zip(depths.tolist(), targets.tolist(), strict=True)]
        result[:, 8] = survivals
        result[:, 9] = nominal[bands]
        result[:, 10] = proposal[bands]
        result[:, 11] = chosen.nominal_probability
        result[:, 12] = 1.0
        result[:, 13] = 1.0
        result[:, 14] = nominal[bands] / proposal[bands]
        result[:, 15] = log_ratio[bands]
        result[:, 16] = nominal[bands] * chosen.nominal_probability
        result[:, 17] = proposal[bands] * chosen.nominal_probability
        return result

    def donor_counts(self, targets: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return the kNN donor-set sizes of magnitudes, in pairs and in distinct storms.

        Parameters
        ----------
        targets : sequence of float
            The magnitudes (the rows' ``target_depth``).

        Returns
        -------
        tuple of numpy.ndarray
            The donor pairs and donor storms of each magnitude (int64).

        Raises
        ------
        RuntimeError
            Under ``rank-band`` pairing.
        """
        if self._pairing is None:
            raise RuntimeError("Donor sets belong to kNN pattern pairing.")
        return self._pairing.donor_counts(targets)

    def _flat_tables(self) -> tuple[np.ndarray, ...]:
        """Return every band's storm and group tables back to back, built once, for the compiled row sampler.

        ``(storm_cumulative, storm_probabilities, band_group_starts, group_offsets, band_pair_starts,
        group_pairs)``: band ``s``'s groups start at ``band_group_starts[s]`` of the storm tables and
        at ``band_group_starts[s] + s`` of the offsets (each band keeps its closing offset), and its
        pairs at ``band_pair_starts[s]``.
        """
        tables = self._flat
        if tables is None:
            group_counts = np.array([c.size for c in self._storm_cumulative], dtype=np.int64)
            pair_counts = np.array([p.size for p in self._group_pairs], dtype=np.int64)
            band_group_starts = np.concatenate([[0], np.cumsum(group_counts)]).astype(np.int64)
            band_pair_starts = np.concatenate([[0], np.cumsum(pair_counts)]).astype(np.int64)
            tables = (np.concatenate(self._storm_cumulative).astype(np.float64),
                      np.concatenate(self._storm_probabilities).astype(np.float64), band_group_starts,
                      np.concatenate(self._group_offsets).astype(np.int64), band_pair_starts,
                      np.concatenate(self._group_pairs).astype(np.int64))
            self._flat = tables
        return tables

    def fill_batch(self, band_uniforms: Sequence[float], storm_uniforms: Sequence[float],
                   placement_uniforms: Sequence[float], magnitude_uniforms: Sequence[float],
                   destination: list[SstSampledEvent | None]) -> None:
        """Fill a caller-owned list with one event per row of four equal uniform arrays (``FillBatch``).

        A bad draw raises at its row; the earlier rows are already filled.

        Parameters
        ----------
        band_uniforms : sequence of float
            The IID band draws.
        storm_uniforms : sequence of float
            The conditional storm draws.
        placement_uniforms : sequence of float
            The conditional placement draws.
        magnitude_uniforms : sequence of float
            The conditional magnitude draws.
        destination : list
            The output list, as long as every input array.

        Raises
        ------
        TypeError
            If an argument is missing.
        ValueError
            If the lengths differ or a uniform is invalid.
        """
        arrays = [_uniform_array(values, name) for values, name in
                  ((band_uniforms, "band_uniforms"), (storm_uniforms, "storm_uniforms"),
                   (placement_uniforms, "placement_uniforms"), (magnitude_uniforms, "magnitude_uniforms"))]
        if destination is None:
            raise TypeError("destination must not be None.")
        if any(a.size != len(destination) for a in arrays):
            raise ValueError("All uniform arrays and destination must have equal lengths.")
        for i in range(len(destination)):
            destination[i] = self.sample(arrays[0][i], arrays[1][i], arrays[2][i], arrays[3][i])

    def clone(self) -> SstEventSampler:
        """Return a worker sampler sharing the read-only preparation, with its own parent (``Clone``).

        Returns
        -------
        SstEventSampler
            The clone.
        """
        clone = object.__new__(SstEventSampler)
        clone.__dict__.update(self.__dict__)
        clone._parent = None if self._parent is None else self._parent.clone()
        return clone

    def copy_support_rows(self, pair_indices: Sequence[int]) -> np.ndarray:
        """Copy authoritative selected pair support for independently checked exports (``CopySupportRows``).

        Parameters
        ----------
        pair_indices : sequence of int
            Eligible depth-table rows; an invalid or excluded pair raises.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, 8)``: pair, storm, placement, band, depth, peak start, nominal conditional
            pair probability and proposal conditional pair probability.

        Raises
        ------
        TypeError
            If the indices are missing.
        ValueError
            If a pair is out of range or outside the sampling support.
        """
        if pair_indices is None:
            raise TypeError("pair_indices must not be None.")
        pairs = [operator.index(p) for p in np.asarray(pair_indices).ravel().tolist()]
        result = np.zeros((len(pairs), 8), dtype=np.float64)
        if self._pairing is not None:
            return self._paired_support_rows(pairs, result)
        for pair in pairs:
            if pair < 0 or pair >= self._table.pair_count:
                raise ValueError("pair_indices is out of the range of valid values.")
        # Every pair's exact peak in one batch (each storm's catalog block read once).
        exacts, starts = self._table.pair_peaks(np.array(pairs, dtype=np.int64))
        for i, pair in enumerate(pairs):
            storm = int(self._table.storm_indices[pair])
            depth = float(self._table.depths[pair])
            band = -1
            for b, record in enumerate(self._bands):
                if (record.nominal_probability > 0.0 and depth >= record.minimum_catalog_depth
                        and depth <= record.maximum_catalog_depth):
                    band = b
                    break
            if band < 0 or self._multiplicities[storm] == 0:
                raise ValueError("pair_indices: Pair is excluded from this sampling support.")
            storms = self._group_storms[band]
            lo, hi = 0, storms.size - 1
            while lo < hi:
                mid = lo + (hi - lo) // 2
                if storms[mid] < storm:
                    lo = mid + 1
                else:
                    hi = mid
            group = self._groups[band][lo]
            position = int(np.searchsorted(group, pair))
            if position >= group.size or int(group[position]) != pair:
                raise ValueError("pair_indices is out of the range of valid values.")
            conditional = float(self._storm_probabilities[band][lo]) / group.size
            exact, start = float(exacts[i]), float(starts[i])
            result[i] = (pair, storm, int(self._table.placement_indices[pair]), band, exact, start, conditional,
                         conditional)
        return result

    def _paired_support_rows(self, pairs: list[int], result: np.ndarray) -> np.ndarray:
        """Fill the support rows of kNN pairs: no band (-1) and, in both probability columns, the pair's mass share.

        A pair's conditional probability under kNN pairing depends on the magnitude it carries, so the support row
        holds its unconditional donor-mass share ``m_j / sum m``; the event checks read the conditional one.
        """
        assert self._pairing is not None
        masses = donor_masses(self._table.nominal_probabilities, self._table.storm_indices, self._multiplicities)
        total = self._pairing.total_mass
        for pair in pairs:
            if (pair < 0 or pair >= self._table.pair_count
                    or not (masses[pair] > 0.0 and self._table.depths[pair] > self._minimum_pattern_depth)):
                raise ValueError("pair_indices: Pair is excluded from this sampling support.")
        exacts, starts = self._table.pair_peaks(np.array(pairs, dtype=np.int64))
        for i, pair in enumerate(pairs):
            exact, start = float(exacts[i]), float(starts[i])
            share = float(masses[pair]) / total
            result[i] = (pair, int(self._table.storm_indices[pair]), int(self._table.placement_indices[pair]), -1, exact,
                         start, share, share)
        return result

    def select_pattern_rows(self, parent_survivals: Sequence[float], storm_uniforms: Sequence[float],
                            placement_uniforms: Sequence[float], *,
                            target_depths: Sequence[float] | None = None) -> np.ndarray:
        """Select nominal conditional patterns for externally drawn parent magnitudes (``SelectPatternRows``).

        These are pattern selections, not IID event draws: no event or annual likelihood is assigned,
        and the band proposal does not enter.

        Parameters
        ----------
        parent_survivals : sequence of float
            Event-parent survivals in ``(0, 1]``, used only to identify the aligned bands.
        storm_uniforms : sequence of float
            Independent conditional storm uniforms.
        placement_uniforms : sequence of float
            Independent conditional placement uniforms (unread under kNN pairing).
        target_depths : sequence of float, optional
            Under kNN pairing, the magnitudes the patterns carry (default the parent's quantiles of the survivals);
            not read under ``rank-band``.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, 8)``: pair, storm, placement, band, depth, peak start, conditional storm
            probability and conditional placement probability (under kNN pairing ``q(j | d)`` and 1).

        Raises
        ------
        TypeError
            If an array is missing.
        RuntimeError
            Without a parametric parent.
        ValueError
            If the lengths differ, a survival is outside ``(0, 1]`` or a uniform outside ``[0, 1)``.
        """
        survivals = _uniform_array(parent_survivals, "parent_survivals")
        us = _uniform_array(storm_uniforms, "storm_uniforms")
        up = _uniform_array(placement_uniforms, "placement_uniforms")
        if self._parent is None:
            raise RuntimeError("Pattern alignment requires a parametric parent.")
        if survivals.size != us.size or survivals.size != up.size:
            raise ValueError("Survivals and conditional uniform arrays must have equal lengths.")
        if not np.all(np.isfinite(survivals) & (survivals > 0.0) & (survivals <= 1.0)):
            raise ValueError("parent_survivals is out of the range of valid values.")
        _check_uniforms(us, "uniform")
        _check_uniforms(up, "uniform")
        count = len(self._bands)
        bands = np.full(survivals.size, count - 1, dtype=np.int64)
        undecided = np.ones(survivals.size, dtype=bool)
        for b in range(count - 1):
            record = self._bands[b]
            stop = undecided & (record.nominal_probability != 0.0) & ~(survivals <= 1.0 - record.parent_cdf_upper)
            bands[stop] = b
            undecided &= ~stop
        rows = np.empty((survivals.size, 8), dtype=np.float64)
        if self._pairing is not None:
            targets = (self._parent.quantile_rows(survivals) if target_depths is None
                       else np.array(target_depths, dtype=np.float64).ravel())
            if targets.size != survivals.size:
                raise ValueError("target_depths must give one magnitude per survival.")
            chosen = self._pairing.select(targets, us)
            pair = chosen.pair_index
            rows[:, 0] = pair
            rows[:, 1] = self._table.storm_indices[pair]
            rows[:, 2] = self._table.placement_indices[pair]
            rows[:, 3] = bands
            rows[:, 4], rows[:, 5] = self._table.pair_peaks(pair)
            rows[:, 6] = chosen.nominal_probability
            rows[:, 7] = 1.0
            return rows
        for s in np.unique(bands).tolist():
            selected = np.flatnonzero(bands == s)
            j = _select_many(self._storm_cumulative[s], us[selected])
            offsets = self._group_offsets[s]
            start = offsets[j]
            length = offsets[j + 1] - start
            position = np.minimum(length - 1, (up[selected] * length).astype(np.int64))
            pair = self._group_pairs[s][start + position]
            rows[selected, 0] = pair
            rows[selected, 1] = self._table.storm_indices[pair]
            rows[selected, 2] = self._table.placement_indices[pair]
            rows[selected, 3] = s
            rows[selected, 4], rows[selected, 5] = self._table.pair_peaks(pair)
            rows[selected, 6] = self._storm_probabilities[s][j]
            rows[selected, 7] = 1.0 / length.astype(np.float64)
        return rows

    def select_storm_in_band(self, band_index: int, uniform: float) -> int:
        """Select a nominal conditional storm within a band (the fixed-quota adapter's ``SelectStormInBand``).

        Parameters
        ----------
        band_index : int
            The configured band.
        uniform : float
            An independent uniform.

        Returns
        -------
        int
            The catalog storm index.

        Raises
        ------
        ValueError
            If the uniform is invalid or the band is empty.
        """
        u = _require_uniform(uniform)
        b = self._band(band_index)
        if not self._groups[b]:
            raise ValueError("band: The band is empty.")
        return int(self._group_storms[b][_select(self._storm_cumulative[b], u)])

    def select_placement_in_band(self, band_index: int, storm_index: int, uniform: float) -> int:
        """Select a nominal conditional placement for a storm within a band (``SelectPlacementInBand``).

        Parameters
        ----------
        band_index : int
            The configured band.
        storm_index : int
            The previously selected catalog storm.
        uniform : float
            An independent uniform.

        Returns
        -------
        int
            The native placement index.

        Raises
        ------
        ValueError
            If the uniform is invalid or the storm is absent from the band.
        """
        u = _require_uniform(uniform)
        b = self._band(band_index)
        storm = operator.index(storm_index)
        storms = self._group_storms[b]
        lo, hi = 0, storms.size - 1
        while lo <= hi:
            mid = lo + (hi - lo) // 2
            member = int(storms[mid])
            if member == storm:
                group = self._groups[b][mid]
                return int(self._table.placement_indices[int(group[min(group.size - 1, int(u * group.size))])])
            if member < storm:
                lo = mid + 1
            else:
                hi = mid - 1
        raise ValueError("storm: The selected storm is absent from this band.")

    def quantile_in_band(self, band_index: int, uniform: float, worker_parent: RainfallEventParent | None = None) -> float:
        """Sample the band's aligned parent interval (``QuantileInBand``).

        Parameters
        ----------
        band_index : int
            The configured band.
        uniform : float
            An independent magnitude uniform.
        worker_parent : RainfallEventParent, optional
            A worker's parent clone (default: this sampler's parent).

        Returns
        -------
        float
            The critical-duration basin depth.

        Raises
        ------
        ValueError
            If the uniform is invalid.
        RuntimeError
            Without a parametric parent.
        """
        u = _require_uniform(uniform)
        interval = self._bands[self._band(band_index)]
        parent = worker_parent if worker_parent is not None else self._parent
        if parent is None:
            raise RuntimeError("A parametric parent is required.")
        return parent.quantile_from_survival((1.0 - interval.parent_cdf_upper)
                                             + interval.nominal_probability * (1.0 - u))

    def __repr__(self) -> str:
        return (f"SstEventSampler(pairs={self._table.pair_count}, bands={len(self._bands)}, "
                f"parent={'none' if self._parent is None else self._parent.definition.interpretation})")


# -- the functional surface -------------------------------------------------------------------------------------------

def make_parent(interpretation: str, *, scale: float, shape: float, critical_duration_hours: float, depth_units: str,
                location: float | None = None, threshold: float | None = None,
                arrival_rate: float | None = None) -> RainfallParentDefinition:
    """Create an annual GEV or event POT GPD basin-average parent definition.

    Parameters
    ----------
    interpretation : str
        ``"annual-gev"`` or ``"pot-gpd"``. Shapes use hydrologic xi.
    scale : float
        The positive scale.
    shape : float
        The hydrologic shape; a positive shape gives a heavy tail.
    critical_duration_hours : float
        The duration of the supplied basin-average depth distribution.
    depth_units : str
        Explicit depth units, normally ``"mm"`` or ``"in"``.
    location : float, optional
        The annual GEV location, required for annual input.
    threshold : float, optional
        The nonnegative POT event threshold, required for event input.
    arrival_rate : float, optional
        The POT reference events per year, required for event input and matched to the catalog.

    Returns
    -------
    stochastics.sampling.parent.RainfallParentDefinition
        The immutable rainfall parent definition.

    Raises
    ------
    ValueError
        If the interpretation and its parameters do not match.
    """
    common = (float(scale), float(shape), float(critical_duration_hours), str(depth_units))
    if interpretation == "annual-gev" and location is not None and threshold is None and arrival_rate is None:
        return RainfallParentDefinition.annual_gev(float(location), *common)
    if interpretation == "pot-gpd" and threshold is not None and arrival_rate is not None and location is None:
        return RainfallParentDefinition.pot_gpd(float(threshold), common[0], common[1], float(arrival_rate), common[2],
                                                common[3])
    raise ValueError("Use annual-gev with location, or pot-gpd with threshold and arrival_rate; do not mix "
                     "interpretations.")


def create_event_sampler(kernels: ResponseKernels, *, depth_units: str, critical_duration_hours: float | None,
                         band_probability_ends: Sequence[float], parent: RainfallParentDefinition | None = None,
                         proposal_probabilities: Sequence[float] | None = None,
                         storm_multiplicities: Sequence[int] | None = None,
                         depth_table: TranspositionDepthTable | None = None,
                         minimum_pattern_depth: float = 0.0, depth_method: str | None = None,
                         pattern_pairing: str | None = None,
                         pattern_neighbours: int = DEFAULT_PATTERN_NEIGHBOURS) -> SstEventSampler:
    """Prepare a routing-independent IID sampler from kernels or cached metrics.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        Storm response kernels with fixed basin/placement geometry.
    depth_units : str
        Declared catalog units, matched exactly to the parent.
    critical_duration_hours : float or None
        The peak duration, or None for plain-SST whole-block depths.
    band_probability_ends : array_like
        Strictly increasing requested quantile ends terminating at one.
    parent : stochastics.sampling.parent.RainfallParentDefinition, optional
        An annual or POT definition; omitted for unscaled SST.
    proposal_probabilities : array_like, optional
        Positive IID probabilities for every nonempty actual band.
    storm_multiplicities : array_like, optional
        Nonnegative counts indexed by base catalog storm.
    depth_table : stochastics.transposition.depth_table.TranspositionDepthTable, optional
        A reusable pair table; probability-only bindings (rate or exposure edits) reuse its depths.
    minimum_pattern_depth : float, default 0
        Explicit strict lower pattern depth cutoff in catalog units; does not truncate the parametric
        parent or thin its arrival rate.
    depth_method : {"exact", "fft"}, optional
        How a new pair table evaluates its depths (``stochastics.transposition.depth_table.DEPTH_METHODS``).
        Default ``fft`` with a parent (the parametric path: bands from FFT depths, every drawn pair's depth and
        start exact) and ``exact`` without one; ignored when ``depth_table`` is supplied.
    pattern_pairing : {"knn", "rank-band"}, optional
        How a parent magnitude is paired with a pattern (``stochastics.sampling.pattern_pairing``). Default ``knn``
        with a parent and ``rank-band`` (the only rule) without one.
    pattern_neighbours : int, default 50
        ``K`` of kNN pairing: the distinct storms every donor set holds at least.

    Returns
    -------
    SstEventSampler
        The prepared IID sampler; no random inputs are drawn here.

    Raises
    ------
    ValueError
        If a cached table's duration differs from the requested duration, or the depth method is unknown or ``fft``
        without a critical duration.
    """
    duration = None if critical_duration_hours is None else float(critical_duration_hours)
    if depth_table is None:
        method = depth_method if depth_method is not None else "exact" if parent is None else "fft"
        depth_table = TranspositionDepthTable.create(kernels, duration, method=method)
    else:
        if depth_table.critical_duration_hours != duration:
            raise ValueError("Cached metric duration differs from the requested duration.")
        depth_table = depth_table.rebind(kernels)
    pairing = pattern_pairing if pattern_pairing is not None else "knn" if parent is not None else "rank-band"
    return SstEventSampler(depth_table, str(depth_units), [float(x) for x in band_probability_ends], parent,
                           None if proposal_probabilities is None else [float(p) for p in proposal_probabilities],
                           None if storm_multiplicities is None else [int(c) for c in storm_multiplicities],
                           float(minimum_pattern_depth), pattern_pairing=pairing,
                           pattern_neighbours=pattern_neighbours)


def sample_events(sampler: SstEventSampler, uniforms: Any) -> dict[str, np.ndarray]:
    """Generate an IID event batch with external uniforms in one vectorized call.

    Parameters
    ----------
    sampler : SstEventSampler
        The prepared IID sampler.
    uniforms : array_like
        Finite array of shape ``(events, 4)``, all in ``[0, 1)``, ordered band, storm, placement and
        magnitude. The four columns must be independent.

    Returns
    -------
    dict
        NumPy columns (``EVENT_COLUMNS``) holding identities, depths and full likelihood components,
        carrying the sampler's identity, and under kNN pairing ``donor_pair_count`` and ``donor_storm_count``, the
        size of each magnitude's donor set. Ratios are never normalized over the batch or within a simulated year.

    Raises
    ------
    ValueError
        If the uniforms are not a finite ``(events, 4)`` array in ``[0, 1)``.
    """
    values = np.asarray(uniforms, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4 or not np.all(np.isfinite(values) & (values >= 0) & (values < 1)):
        raise ValueError("Uniforms must have shape (events, 4) with finite entries in [0,1).")
    rows = sampler.sample_rows(*(values[:, j] for j in range(4))).reshape(-1, len(EVENT_COLUMNS))
    arrays = {key: rows[:, j].astype(np.int32 if j < 4 else np.float64) for j, key in enumerate(EVENT_COLUMNS)}
    if sampler.pairing is not None:
        arrays["donor_pair_count"], arrays["donor_storm_count"] = sampler.donor_counts(rows[:, 6])
    return _BoundArrays(arrays, str(sampler.context_fingerprint))


def scale_event(kernels: ResponseKernels, depth_table: TranspositionDepthTable, pair_index: int, target_depth: float, *,
                scaling_mode: str = "entire-pattern") -> dict[str, Any]:
    """Convert a gridded pattern into specified sub-basin hyetographs at a target depth.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        Kernels with a complete sub-basin partition.
    depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
        Matching critical-duration metrics.
    pair_index : int
        The pair row selected by the event sampler.
    target_depth : float
        The basin-average critical-duration magnitude in catalog units.
    scaling_mode : str, default "entire-pattern"
        ``"entire-pattern"`` or ``"peak-duration-window"``. The latter reports the actual global peak
        separately and requires integral step boundaries.

    Returns
    -------
    dict
        Sub-basin incremental depths, the basin-average series, step and duration, target depth and
        actual global peak and start. Buffers are allocated for this convenience call; a routing loop
        reuses its own buffers through ``SstStormScaler.write_event``.

    Raises
    ------
    ValueError
        If the scaling mode is unknown.
    """
    choices = {"entire-pattern": PATTERN_SCALING_MODES[0], "peak-duration-window": PATTERN_SCALING_MODES[1]}
    if scaling_mode not in choices:
        raise ValueError("Unknown rainfall scaling mode.")
    scaler = SstStormScaler(kernels, depth_table, choices[scaling_mode])
    storm = kernels.catalog.storms[int(depth_table.storm_indices[int(pair_index)])]
    buffers = [np.zeros(storm.steps, dtype=np.float64) for _ in kernels.sub_basin_masks]
    scratch = np.zeros(storm.steps, dtype=np.float64)
    depth, start = scaler.write_event(int(pair_index), float(target_depth), buffers, scratch)
    return {"subbasin_depths": np.stack(buffers), "basin_average_depths": scratch,
            "step_hours": float(storm.step_hours), "critical_duration_hours": float(depth_table.critical_duration_hours),
            "target_depth": float(target_depth), "global_peak_depth": float(depth), "global_peak_start_hours": float(start)}


def sample_annual_maxima(sampler: SstEventSampler, uniforms: Any, *, below_threshold: str) -> dict[str, Any]:
    """Draw direct GEV annual magnitudes and nominal aligned catalog patterns.

    Parameters
    ----------
    sampler : SstEventSampler
        A prepared sampler with an analytic GPD event parent at the catalog rate. Its IID band
        proposal is irrelevant to these direct annual draws.
    uniforms : array_like
        Shape ``(years, 3)``: the annual CDF uniform strictly in ``(0, 1)``, then independent storm and
        placement uniforms in ``[0, 1)``.
    below_threshold : str
        Required explicit policy: ``"zero-event"`` maps GEV draws below the POT threshold to the
        Poisson empty-year atom with no pattern; ``"scale"`` keeps those annual depths and uses the
        lowest pattern band. Negative depths in scale mode fail; the parent is never silently
        clipped or redrawn.

    Returns
    -------
    dict
        The annual weight scope, the threshold policy and NumPy arrays with unit annual likelihoods.
        A missing pattern has index -1. These are not IID events.

    Raises
    ------
    ValueError
        If the parent is not analytic, the uniforms or the policy are invalid, or the annual parent
        produces nonphysical rainfall.
    """
    parent = sampler.parent
    if parent is None or not parent.is_generalized_pareto:
        raise ValueError("Direct annual GEV draws require an analytic GPD/GEV parent.")
    u = np.asarray(uniforms, dtype=float)
    if u.ndim != 2 or u.shape[1] != 3 or not np.all(np.isfinite(u) & (u >= 0) & (u < 1)) or np.any(u[:, 0] == 0):
        raise ValueError("Use (years,3) uniforms with annual probabilities strictly in (0,1).")
    if below_threshold not in ("zero-event", "scale"):
        raise ValueError("Choose zero-event or scale for the below-threshold annual law.")
    rate, threshold, scale, shape = (float(parent.arrival_rate), float(parent.threshold), float(parent.scale),
                                     float(parent.shape))
    intensity = -np.log(u[:, 0])
    logarithm = np.log(rate) - np.log(intensity)
    with np.errstate(over="raise", invalid="raise"):
        depths = threshold + scale * (logarithm if shape == 0 else np.expm1(shape * logarithm) / shape)
    active = intensity <= rate if below_threshold == "zero-event" else np.ones(len(u), dtype=bool)
    target = np.where(active, depths, 0.0)
    if not np.all(np.isfinite(target) & (target >= 0)):
        raise ValueError("The direct annual parent produced nonphysical rainfall; reconcile its lower support "
                         "explicitly.")
    names = ("pair_index", "storm_index", "placement_index", "band_index", "catalog_depth", "peak_start_hours",
             "conditional_storm_probability", "conditional_placement_probability")
    rows = sampler.select_pattern_rows(np.minimum(intensity[active] / rate, 1), u[active, 1], u[active, 2],
                                       target_depths=target[active])
    rows = rows.reshape(-1, 8)
    arrays = {}
    for j, name in enumerate(names):
        arrays[name] = np.full(len(u), -1 if j < 4 else 0, dtype=np.int32 if j < 4 else np.float64)
        arrays[name][active] = rows[:, j]
    arrays.update(annual_cdf_probability=u[:, 0].copy(), uncensored_gev_depth=depths,
                  target_depth=target, multiplier=np.divide(target, arrays["catalog_depth"], out=np.zeros(len(u)),
                                                            where=active),
                  annual_likelihood_ratio=np.ones(len(u)), log_annual_likelihood_ratio=np.zeros(len(u)))
    return {"weight_scope": "annual-maximum", "below_threshold": below_threshold, "arrays": arrays,
            "sampling_identity": str(sampler.context_fingerprint)}
