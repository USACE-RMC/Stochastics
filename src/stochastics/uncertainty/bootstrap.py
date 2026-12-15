"""The ordinary n-out-of-n rainfall bootstrap over explicitly complete original calendar years.

An implementation of ``CompleteYearRainfallBlocks``, ``CompleteYearRainfallBootstrap``,
``RainfallBootstrapReplicate`` and ``RainfallBootstrapResult``.
The resampling units are the history's complete observed years: observed empty years are units, missing years
are omitted, and every storm beginning in a selected year travels intact (blocks crossing into the next
complete year included). Uniform record and exposure years and a common observation source, footprint and
selection threshold are required; partial or mixed histories need a separate observation model. The prepared
physical depths are reused (no placement or rainfall is simulated), and the estimator has no established
coverage claim.

- ``CompleteYearRainfallBlocks`` is the eligibility and exact reweighting the bootstrap, the jackknife and the
  smaller-sample resampler share.
- ``CompleteYearRainfallBootstrap`` resamples one explicit draw (``resample``) or runs seeded replicates
  (``run``: one ``MersenneTwister(seed)`` stream, ``n`` ``Next(n)`` draws per replicate, the curves evaluated
  from the cached year contributions with compensated sums in a fixed order).
- ``RATE_POLICIES`` are the rate-policy tokens: ``"record_count"`` recomputes storms per sampled year
  (record-count provenance only); ``"scale_catalog_rate"`` fixes the original rate / count-rate ratio.

Every fingerprint is the reference SHA-256 of its ``BinaryWriter`` stream, byte for byte.

References: Efron, B. (1979), Bootstrap methods: another look at the jackknife, Annals of Statistics 7(1), 1-26,
doi:10.1214/aos/1176344552; Efron, B., Tibshirani, R.J. (1993), An Introduction to the Bootstrap, Chapman and Hall,
doi:10.1007/978-1-4899-4541-9.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any

import numpy as np

from stochastics._kernels import sampling as _compiled
from stochastics._dotnet import DOTNET_NAN, BinaryHash, argument_error, out_of_range, require_not_none
from stochastics.random import MersenneTwister
from stochastics.uncertainty.exact_curve import (
    ExactRainfallFrequencyCurve,
    ExactRainfallMeasure,
    LinkedRainfallMeasure,
    _grid,
    _ieee_divide,
    sort_permutation,
    sort_with_items,
)
from stochastics.uncertainty.laws import (
    COUNT_LAW_POLICIES,
    SELECTION_POLICIES,
    RecordStorms,
    ReplicateLaw,
    SeasonalRefit,
)

__all__ = [
    "METHOD_VERSION",
    "RATE_POLICIES",
    "RATE_POLICY_NAMES",
    "CompleteYearRainfallBlocks",
    "CompleteYearRainfallBootstrap",
    "RainfallBootstrapReplicate",
    "RainfallBootstrapResult",
    "binary_hash",
    "rate_policy_name",
]

METHOD_VERSION = "sst-complete-year-bootstrap-v1"
"""The complete-year resampling algorithm identifier (``CompleteYearRainfallBootstrap.MethodVersion``)."""

RATE_POLICIES = ("record_count", "scale_catalog_rate")
"""The rate-policy tokens; the index is the ``RainfallBootstrapRatePolicy`` value."""

RATE_POLICY_NAMES = ("RecordCount", "ScaleCatalogRate")
"""The ``RainfallBootstrapRatePolicy`` member names, aligned with ``RATE_POLICIES``."""

_INT32_MAX = 2**31 - 1

PARTIAL_YEAR_POLICIES = ("refuse", "fractional")
"""What the blocks do with a history's partial years: refuse them (the reference class), or resample them as blocks
weighing their observed share of a year."""

RECORD_YEARS_TOLERANCE = 5e-4
"""How far a catalog's stated record years may lie from its history's observed years under fractional blocks: the
rounding of a record stated to three decimals."""


def binary_hash(write: Callable[[BinaryHash], object]) -> str:
    """Return the lower-case SHA-256 of a ``BinaryWriter`` stream (the ``CompleteYearRainfallBootstrap.Hash``).

    Parameters
    ----------
    write : callable
        Called once with a ``BinaryHash`` to append the stream.

    Returns
    -------
    str
        Sixty-four lower-case hexadecimal characters.
    """
    writer = BinaryHash()
    write(writer)
    return writer.hexdigest()


def rate_policy_index(policy: object) -> int:
    """Return the ``RainfallBootstrapRatePolicy`` value of a token or member name, refusing unknown policies."""
    if isinstance(policy, str):
        if policy in RATE_POLICIES:
            return RATE_POLICIES.index(policy)
        if policy in RATE_POLICY_NAMES:
            return RATE_POLICY_NAMES.index(policy)
    raise out_of_range("rate_policy")


def _checked_add(a: int, b: int) -> int:
    """Add as ``checked`` Int32 arithmetic does (``OverflowException`` → ``OverflowError``)."""
    result = a + b
    if not -_INT32_MAX - 1 <= result <= _INT32_MAX:
        raise OverflowError("Arithmetic operation resulted in an overflow.")
    return result


def _matches_years(years: float, n: int) -> bool:
    """Allow only rounding-level differences from a declared integral complete-year count."""
    return math.isfinite(years) and abs(years - n) <= 1e-12 * n


def _matches_observed(years: float, observed: float) -> bool:
    """Allow a stated record within the rounding of three decimals of the history's observed years."""
    return math.isfinite(years) and abs(years - observed) <= RECORD_YEARS_TOLERANCE


def _placement_counts_and_year_maxima(storms: np.ndarray, depths: np.ndarray, storm_years: np.ndarray, storm_count: int,
                                      year_count: int) -> tuple[list[int], list[float]]:
    """Return each storm's placement count and each year's deepest pair, as the pair-by-pair walk leaves them.

    The walk started every year at zero and kept ``max(current, depth)`` (the current value unless the depth is greater),
    and a NaN depth made the year NaN for good (``DOTNET_NAN``): a year is NaN when any of its pairs is, else its largest
    depth when that exceeds zero, else zero (a signed zero never replaces the starting zero).
    """
    counts = np.bincount(storms, minlength=storm_count).tolist()
    years = storm_years[storms]
    missing = np.isnan(depths)
    nan_years = np.bincount(years[missing], minlength=year_count) > 0
    deepest = np.full(year_count, -np.inf)
    np.maximum.at(deepest, years[~missing], depths[~missing])
    maxima = [DOTNET_NAN if nan else (float(value) if value > 0.0 else 0.0)
              for nan, value in zip(nan_years.tolist(), deepest.tolist(), strict=True)]
    return counts, maxima


def _years_argument(sampled_years: object, name: str = "sampled_years") -> list[int]:
    """Return integer year labels from a sequence."""
    require_not_none(sampled_years, name)
    array = np.asarray(sampled_years)
    if array.ndim > 1:
        raise ValueError(f"{name} must be one-dimensional.")
    values = np.atleast_1d(array).tolist()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must hold integer year labels; got {value!r}.")
    return [int(value) for value in values]


def _positive_count(value: object, name: str) -> int:
    """Return a positive Int32 count (``ArgumentOutOfRangeException`` otherwise)."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    if not 0 < int(value) <= _INT32_MAX:
        raise out_of_range(name)
    return int(value)


def _int32(value: object, name: str) -> int:
    """Return an Int32 value."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    if not -_INT32_MAX - 1 <= int(value) <= _INT32_MAX:
        raise ValueError(f"{name} must be an Int32 value.")
    return int(value)


class CompleteYearRainfallBlocks:
    """The eligible original-year blocks and the exact physical-depth reweighting, shared by the resamplers.

    Observation eligibility and the fixed rate scale are identical for the bootstrap and the deletions;
    the retained observation count is explicit and never inferred from occupied years.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The exact prepared measure, with an explicit observation history; its count law (``curve.arrivals``) and its
        catalog's selection weights are the replicates' laws (``stochastics.uncertainty.laws``).
    rate_policy : {"record_count", "scale_catalog_rate"}
        The rate treatment (the reference member names are accepted too).
    count_law : {"refit", "fixed-shape"}, default "refit"
        Under a count law other than Poisson: re-estimate it on each replicate's record years, or hold its shape
        (conditional). Ignored under the Poisson law.
    selection_weights : {"fixed", "refit"}, optional
        Required for a selection-weighted catalog: hold the weights (conditional), or refit the seasonal tilt per
        replicate. Ignored for an unweighted catalog.
    record : stochastics.uncertainty.laws.RecordStorms, optional
        The record's basin storms by water year, label for label the complete years; required by a refit and by the
        water-year-coupled law.
    seasonal : stochastics.uncertainty.laws.SeasonalRefit, optional
        The seasonal refit's threshold, storm days and harmonics; required by ``selection_weights="refit"``.
    partial_years : {"refuse", "fractional"}, default "refuse"
        A history's partial years: refused (the reference class), or resampled as blocks weighing their observed share of
        a year (``year_fractions``), the record then the history's observed years (``RECORD_YEARS_TOLERANCE``).
    refit_cache : dict, optional
        A dict shared by the resamplers of several curves of one catalog and record (the scales of a study): each
        replicate's count-law and seasonal refit is computed once and read from it by every other curve whose law has the
        same identity, with the same held counts (``ReplicateLaw.cache``). Results are unchanged. Default None (no cache).

    Raises
    ------
    TypeError
        For a missing curve.
    ValueError
        For an unknown policy, a history, exposure or rate provenance the resampling refuses, a
        weighted catalog without a selection policy, or a refit without its record.
    """

    __slots__ = ("_curve", "_policy", "_years", "_rate_scale", "_year_indices", "_storm_years",
                 "_year_storm_counts", "_placement_counts", "_year_maximum", "_sorted_pairs", "_law",
                 "_selection_scale", "_fractions")

    def __init__(self, curve: ExactRainfallFrequencyCurve, rate_policy: str, *, count_law: str = "refit",
                 selection_weights: str | None = None, record: RecordStorms | None = None,
                 seasonal: SeasonalRefit | None = None, partial_years: str = "refuse",
                 refit_cache: dict | None = None) -> None:
        require_not_none(curve, "curve")
        policy = rate_policy_index(rate_policy)
        history = curve.history
        if history is None:
            raise argument_error("Explicit observation history is required.", "curve")
        catalog = curve.depth_table.catalog
        history.require_compatible(catalog)
        if partial_years not in PARTIAL_YEAR_POLICIES:
            raise ValueError(f"partial_years must be one of {PARTIAL_YEAR_POLICIES}; got {partial_years!r}.")
        fractional = partial_years == "fractional"
        partial = any(y.coverage == "partial" for y in history.years)
        n = len(history.complete_years)
        if n == 0 or (partial and not fractional):
            raise argument_error("Complete-year resampling refuses partial histories; use a separately specified "
                                 "mixed-observation model.", "curve")
        blocks = [y for y in history.years if y.coverage == "complete" or (fractional and y.coverage == "partial")]
        fractions = [y.observed_fraction for y in blocks] if fractional else None
        if fractional:
            # The blocks are every observed year, a partial one weighing its observed share: the record is their sum.
            n = len(blocks)
            observed = math.fsum(fractions)
            if (not catalog.has_uniform_exposure or not _matches_observed(catalog.record_years, observed)
                    or any(not _matches_observed(s.exposure_years, observed) for s in catalog.storms)):
                raise argument_error(f"All storms must have identical ExposureYears; RecordYears and that common exposure must "
                                     f"be the history's observed years, {observed!r} (a partial year counted by its observed "
                                     f"share), within {RECORD_YEARS_TOLERANCE!r} years.", "curve")
        elif (not catalog.has_uniform_exposure or not _matches_years(catalog.record_years, n)
                or any(not _matches_years(s.exposure_years, n) for s in catalog.storms)):
            raise argument_error("All storms must have identical ExposureYears; RecordYears and that common exposure "
                                 "must equal the number of complete observed years; missing years are excluded.",
                                 "curve")
        if count_law not in COUNT_LAW_POLICIES:
            raise ValueError(f"count_law must be one of {COUNT_LAW_POLICIES}; got {count_law!r}.")
        if selection_weights is not None and selection_weights not in SELECTION_POLICIES:
            raise ValueError(f"selection_weights must be one of {SELECTION_POLICIES} or None; got {selection_weights!r}.")
        weighted = catalog.has_selection_weights
        if weighted and selection_weights is None:
            raise argument_error("Complete-year resampling of a selection-weighted catalog needs a declared selection "
                                 "policy: selection_weights='refit' refits the weights per replicate (full UQ), 'fixed' "
                                 "holds them (conditional UQ).", "curve")
        model = curve.arrivals
        refit_weights = weighted and selection_weights == "refit"
        if refit_weights and seasonal is None:
            raise ValueError("selection_weights='refit' needs seasonal (stochastics.uncertainty.laws.SeasonalRefit): the "
                             "threshold, the catalog storms' days and the harmonics of the seasonal fit.")
        needs_record = refit_weights or (model is not None and (count_law == "refit"
                                                                 or model.family == "water-year-coupled"))
        if needs_record and record is None:
            raise ValueError("The replicates refit their law on the record's years: give record "
                             "(stochastics.uncertainty.laws.RecordStorms), the record's basin storms by water year"
                             + (", which the water-year-coupled law needs under either count_law" if model is not None
                                and model.family == "water-year-coupled" else "") + ".")
        if (model is not None and model.family == "water-year-coupled" and record is not None
                and record.class_boundaries is not None
                and tuple(record.class_boundaries) != tuple(float(b) for b in model.boundaries)):
            raise ValueError(f"record.class_boundaries {tuple(record.class_boundaries)} must be the water-year-coupled law's "
                             f"boundaries {tuple(float(b) for b in model.boundaries)}: the curve classes its pairs at them.")
        if refit_weights and record.storm_days is None:
            raise ValueError("selection_weights='refit' reads the record storms' dates: give record.storm_days.")
        first = blocks[0]
        if any(y.source_identity != first.source_identity
               or y.spatial_support_fingerprint != first.spatial_support_fingerprint
               or y.selection_threshold != first.selection_threshold for y in blocks):
            raise argument_error("Complete-year resampling requires common source, spatial support and selection "
                                 "threshold; mixed observation regimes are unsupported.", "curve")
        if policy == 0 and catalog.arrival_rate_source != "record_count":
            raise argument_error("A calibrated or user-specified rate requires the explicit ScaleCatalogRate policy; "
                                 "its estimation uncertainty is not propagated.", "rate_policy")
        self._curve = curve
        self._policy = policy
        self._years = tuple(y.year for y in blocks)
        self._fractions = None if fractions is None else tuple(fractions)
        record_length = float(n) if fractions is None else math.fsum(fractions)
        if policy == 0:
            scale = 1.0
        else:
            count_rate = len(catalog.storms) / record_length
            scale = curve.arrival_rate / count_rate if count_rate != 0 else math.inf
        if not math.isfinite(scale) or scale <= 0:
            raise argument_error("The catalog rate multiplier must be finite and positive.", "curve")
        self._rate_scale = scale
        self._year_indices = {year: i for i, year in enumerate(self._years)}
        # Each storm is in the history's year it starts in: its calendar year, or its water year.
        self._storm_years = [self._year_indices[history.year_of_ticks(s.storm_date_ticks)] for s in catalog.storms]
        self._year_storm_counts = [0] * n
        for year in self._storm_years:
            self._year_storm_counts[year] += 1
        table = curve.depth_table
        self._placement_counts, self._year_maximum = _placement_counts_and_year_maxima(
            np.asarray(table.storm_indices, dtype=np.int64), np.asarray(table.depths, dtype=np.float64),
            np.asarray(self._storm_years, dtype=np.int64), len(catalog.storms), n)
        self._sorted_pairs: list[int] | None = None
        self._law: ReplicateLaw | None = None
        self._selection_scale = math.nan
        if model is None and not weighted and not fractional:
            return
        record_blocks = None
        if record is not None:
            if record.start_month != history.start_month:
                raise ValueError(f"The record's years start in month {record.start_month} and the history's in "
                                 f"{history.start_month}: label both by the same start month.")
            if [int(y) for y in record.water_years.tolist()] != list(history.complete_years):
                raise ValueError("The record's water years must be the history's complete years, label for label (year y of "
                                 "the record with year y of the catalog; a partial year holds no record row).")
            record_blocks = np.array([self._year_indices[int(y)] for y in record.water_years.tolist()], dtype=np.int64)
        weights = np.asarray(catalog.selection_weights, dtype=np.float64) if weighted else None
        storm_years = np.asarray(self._storm_years, dtype=np.int64)
        exposure = np.array([_ieee_divide(1.0, s.exposure_years) for s in catalog.storms], dtype=np.float64)
        above = None
        if refit_weights:
            placements = np.asarray(self._placement_counts, dtype=np.float64)
            exceeding = np.bincount(table.storm_indices[curve.reference_depths > seasonal.threshold],
                                    minlength=len(catalog.storms)).astype(np.float64)
            above = np.divide(exceeding, placements, out=np.zeros_like(exceeding), where=placements > 0)
            if seasonal.storm_days.size != len(catalog.storms):
                raise ValueError(f"seasonal.storm_days must hold one day per catalog storm ({len(catalog.storms)}).")
        if weighted:
            selection = math.fsum(weights.tolist())
            self._selection_scale = 1.0 if policy == 0 else curve.arrival_rate / (selection / record_length)
            if not math.isfinite(self._selection_scale) or self._selection_scale <= 0:
                raise argument_error("The catalog rate multiplier must be finite and positive.", "curve")
        self._law = ReplicateLaw(model, count_law, selection_weights if weighted else None, weights, storm_years,
                                 record, seasonal if refit_weights else None, above, exposure, record_blocks=record_blocks,
                                 partial_years=partial_years, cache=refit_cache)

    @property
    def original_curve(self) -> ExactRainfallFrequencyCurve:
        """Return the original exact curve and its unchanged physical depth table and provenance."""
        return self._curve

    @property
    def years(self) -> tuple[int, ...]:
        """Return the chronological complete observed years, zero-storm years included and gaps excluded."""
        return self._years

    @property
    def observation_year_count(self) -> int:
        """Return n, the number of observation-year blocks in the original record."""
        return len(self._years)

    @property
    def rate_policy(self) -> str:
        """Return the rate-policy token."""
        return RATE_POLICIES[self._policy]

    @property
    def rate_policy_code(self) -> int:
        """Return the ``RainfallBootstrapRatePolicy`` value."""
        return self._policy

    @property
    def rate_scale(self) -> float:
        """Return the fixed multiplier ``lambda_original / (storm count / n)``, or one for ``record_count``."""
        return self._rate_scale

    @property
    def storm_years(self) -> tuple[int, ...]:
        """Return each storm's position in ``years``."""
        return tuple(self._storm_years)

    @property
    def placement_counts(self) -> tuple[int, ...]:
        """Return each storm's valid placement count."""
        return tuple(self._placement_counts)

    @property
    def year_fractions(self) -> tuple[float, ...] | None:
        """Return each block's observed share of a year under fractional blocks (1 for a complete year), or None."""
        return self._fractions

    @property
    def law(self) -> ReplicateLaw | None:
        """Return the replicates' count and selection law, or None under the Poisson law of an unweighted catalog."""
        return self._law

    @property
    def law_record(self) -> dict | None:
        """Return the policies and their provenance (``ReplicateLaw.record_dict``), or None without a law."""
        return None if self._law is None else self._law.record_dict()

    def extend_fingerprint(self, writer: BinaryHash) -> BinaryHash:
        """Append the law's identity to a resampler's fingerprint stream; nothing without a law.

        Parameters
        ----------
        writer : BinaryHash
            The stream.

        Returns
        -------
        BinaryHash
            The same stream.
        """
        if self._law is not None:
            writer.string("replicate-law").string(self._law.fingerprint_text())
        return writer

    def _pairs(self) -> list[int]:
        """Return the pair indices sorted by depth once, in the .NET ``Array.Sort(depths, pairs)`` order."""
        if self._sorted_pairs is None:
            table = self._curve.depth_table
            storms = table.storm_indices.tolist()
            # The masses depend on a pair only through its storm's year and placement count, so the tie
            # order matters only between pairs differing in those (sort_with_items checks it).
            classes = np.array([self._storm_years[s] * (2**31) + self._placement_counts[s] for s in storms],
                               dtype=np.float64)
            keys = table.depths
            order = np.argsort(keys, kind="stable")
            sorted_keys, sorted_classes = keys[order], classes[order]
            tied = sorted_keys[1:] == sorted_keys[:-1]
            if sorted_keys.size < 2 or not tied.any() or bool(np.all(sorted_classes[1:][tied] == sorted_classes[:-1][tied])):
                self._sorted_pairs = order.tolist()
            else:
                _, items = sort_with_items(keys, np.arange(keys.size, dtype=np.float64))
                self._sorted_pairs = [int(i) for i in items.tolist()]
        return self._sorted_pairs

    def reweight(self, sampled_years: Sequence[int]) -> tuple[list[int], list[int], int, float, float,
                                                                 ExactRainfallMeasure]:
        """Reweight selected original-year labels with their explicit exposure count.

        Parameters
        ----------
        sampled_years : sequence of int
            Complete original year labels, in draw order.

        Returns
        -------
        tuple
            ``(draws, multiplicities, storm count, exposure, rate, measure)``.

        Raises
        ------
        ValueError
            For an empty draw or a label that is not a complete observed year.
        """
        draws = _years_argument(sampled_years)
        if not draws:
            raise argument_error("At least one observed year must remain.", "sampled_years")
        multiplicities = [0] * self.observation_year_count
        for year in draws:
            index = self._year_indices.get(year)
            if index is None:
                raise argument_error(f"Year {year} is not a complete observed sampling unit.", "sampled_years")
            multiplicities[index] += 1
        if self._law is not None:
            return (draws, multiplicities) + self.reweight_multiplicities(multiplicities, len(draws))
        count, exposure, rate, _ = self.summarize(multiplicities, len(draws))
        pairs = [] if count == 0 else self._pairs()
        table = self._curve.depth_table
        storms = table.storm_indices.tolist()
        depths_all = table.depths.tolist()
        depths: list[float] = []
        masses: list[float] = []
        for pair in pairs:
            storm = storms[pair]
            m = multiplicities[self._storm_years[storm]]
            if m == 0:
                continue
            depths.append(depths_all[pair])
            masses.append((m / float(count)) / self._placement_counts[storm])
        return draws, multiplicities, count, exposure, rate, ExactRainfallMeasure(depths, masses, rate)

    def reweight_multiplicities(self, multiplicities: Sequence[int], retained_years: int
                                ) -> tuple[int, float, float, LinkedRainfallMeasure]:
        """Reweight a multiset of complete years under the replicate law (``law``): its weights, rate and count law.

        Each selected pair carries ``m_y s_i / (sum_j m_j s_j) / placements_i`` (``s`` the replicate's selection
        weights, one without them), and the measure reads the replicate's count law at the replicate's rate.

        Parameters
        ----------
        multiplicities : sequence of int
            ``m_y`` aligned with ``years``.
        retained_years : int
            The year count of the draw.

        Returns
        -------
        tuple
            ``(storm count, exposure, rate, measure)``.

        Raises
        ------
        RuntimeError
            Without a law (the Poisson reweighting is ``reweight``).
        """
        law = self._law
        if law is None:
            raise RuntimeError("The blocks carry no replicate law; reweight reads the Poisson law.")
        weights = law.selection_weights(multiplicities)
        count, exposure, rate, _ = self.summarize(multiplicities, retained_years, weights)
        table = self._curve.depth_table
        storms = table.storm_indices
        m_storm = np.asarray(multiplicities, dtype=np.float64)[law.storm_years]
        s_storm = np.ones(m_storm.size) if weights is None else weights
        selected = m_storm * s_storm
        total = math.fsum(selected.tolist())
        m_pair = m_storm[storms]
        keep = m_pair > 0
        placements = np.asarray(self._placement_counts, dtype=np.float64)
        masses = (selected[storms] / total if total > 0 else np.zeros(storms.size)) / placements[storms]
        depths = table.depths[keep]
        masses = masses[keep]
        classes = self._curve.pair_classes
        kept_classes = None if classes is None else classes[keep]
        order = sort_permutation(depths, masses, *(() if kept_classes is None else (kept_classes,)))
        # The count law at the replicate's mean (held at the law's bound when the rate exceeds it).
        model, rate = law.count_model(multiplicities, rate)
        measure = LinkedRainfallMeasure(depths[order], masses[order], rate, model,
                                        None if kept_classes is None else kept_classes[order], selection_weights=weights)
        return count, exposure, rate, measure

    def summarize(self, multiplicities: Sequence[int], retained_years: int,
                  weights: np.ndarray | None = None) -> tuple[int, float, float, float]:
        """Return the storm count, exposure, rate and retained ceiling of a multiset (the shared policy).

        With selection weights the exposure is the selection mass a year, ``sum_i m_y(i) s_i / Y``, and the rate its
        multiple by ``lambda / (sum_i s_i / n)`` (one under ``record_count``); without them both are the storm counts'.

        Parameters
        ----------
        multiplicities : sequence of int
            Counts aligned with ``years``.
        retained_years : int
            The year count of the draw (n, n - d or m).
        weights : numpy.ndarray, optional
            The replicate's storm selection weights (a selection-weighted catalog only).

        Returns
        -------
        tuple
            ``(count, exposure, rate, maximum)``.

        Raises
        ------
        RuntimeError
            When a positive resampled rate is not representable.

        Notes
        -----
        Under fractional blocks the retained years are the drawn blocks' observed years, ``sum_y m_y f_y``, whatever
        ``retained_years`` says.
        """
        if self._fractions is not None:
            retained_years = math.fsum(m * f for m, f in zip(multiplicities, self._fractions, strict=True))
        count = 0
        maximum = 0.0
        for i, m in enumerate(multiplicities):
            product = m * self._year_storm_counts[i]
            if not -_INT32_MAX - 1 <= product <= _INT32_MAX:
                raise OverflowError("Arithmetic operation resulted in an overflow.")
            count = _checked_add(count, product)
            if m > 0:
                value = self._year_maximum[i]
                maximum = DOTNET_NAN if math.isnan(value) or math.isnan(maximum) else max(maximum, value)
        if weights is None:
            exposure = count / float(retained_years)
            rate = self._rate_scale * exposure
        else:
            m_storm = np.asarray(multiplicities, dtype=np.float64)[np.asarray(self._storm_years, dtype=np.int64)]
            exposure = math.fsum((m_storm * np.asarray(weights, dtype=np.float64)).tolist()) / float(retained_years)
            rate = self._selection_scale * exposure
        if not math.isfinite(rate) or (count > 0 and rate == 0):
            raise RuntimeError("The positive resampled occurrence rate is outside representable numeric support.")
        return count, exposure, rate, maximum


def _clamp_unit(value: float) -> float:
    """``Math.Clamp(value, 0, 1)``."""
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value


class CompleteYearRainfallBootstrap:
    """The ordinary n-out-of-n rainfall bootstrap over explicitly complete original calendar years.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The exact prepared physical measure, with an explicit observation history.
    rate_policy : {"record_count", "scale_catalog_rate"}
        Record-count re-estimation or the explicitly fixed catalog rate multiplier.
    **laws
        ``count_law``, ``selection_weights``, ``record`` and ``seasonal``: the replicates' count and storm laws
        (``CompleteYearRainfallBlocks``).

    Raises
    ------
    ValueError
        When the history, exposure or rate provenance is ineligible, or a law's policy or record is missing.
    """

    METHOD_VERSION = METHOD_VERSION
    """The algorithm identifier."""

    QUALIFICATION_STATUS = "unqualified-rainfall-bootstrap"
    """Complete-year exchangeability and interval coverage remain unqualified."""

    __slots__ = ("_blocks", "_fingerprint")

    def __init__(self, curve: ExactRainfallFrequencyCurve, rate_policy: str, **laws: Any) -> None:
        self._blocks = CompleteYearRainfallBlocks(curve, rate_policy, **laws)
        blocks = self._blocks
        self._fingerprint = binary_hash(lambda w: blocks.extend_fingerprint(
            w.string(METHOD_VERSION).string(curve.fingerprint).int32(blocks.rate_policy_code).double(blocks.rate_scale)))

    @property
    def blocks(self) -> CompleteYearRainfallBlocks:
        """Return the shared year blocks."""
        return self._blocks

    @property
    def original_curve(self) -> ExactRainfallFrequencyCurve:
        """Return the original exact curve and its unchanged physical table and provenance."""
        return self._blocks.original_curve

    @property
    def years(self) -> tuple[int, ...]:
        """Return the chronological complete observed years, zero-storm years included and gaps excluded."""
        return self._blocks.years

    @property
    def observation_year_count(self) -> int:
        """Return n, the observation-year blocks every ordinary bootstrap replicate draws."""
        return self._blocks.observation_year_count

    @property
    def rate_policy(self) -> str:
        """Return the rate-policy token."""
        return self._blocks.rate_policy

    @property
    def rate_scale(self) -> float:
        """Return the fixed multiplier ``lambda_original / (storm count / n)``, or one for ``record_count``."""
        return self._blocks.rate_scale

    @property
    def fingerprint(self) -> str:
        """Return the source curve, history and resampling-policy identity."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the qualification status (``unqualified-rainfall-bootstrap``)."""
        return self.QUALIFICATION_STATUS

    def resample(self, sampled_years: Sequence[int]) -> RainfallBootstrapReplicate:
        """Reweight the full prepared atom support for one explicitly supplied n-year draw.

        Parameters
        ----------
        sampled_years : sequence of int
            Exactly n complete original year labels, with replacement, in draw order.

        Returns
        -------
        RainfallBootstrapReplicate
            An immutable replicate with exact inversion and zero-occurrence handling.

        Raises
        ------
        ValueError
            For a draw of another length or a label outside the complete years.
        """
        draws = _years_argument(sampled_years)
        if len(draws) != self.observation_year_count:
            raise argument_error("Ordinary bootstrap requires exactly n complete-year draws; smaller-sample methods "
                                 "are separate.", "sampled_years")
        selected = self._blocks.reweight(draws)
        return RainfallBootstrapReplicate(self, *selected)

    def replicate_fingerprint(self, multiplicities: Sequence[int]) -> str:
        """Return the multiset identity, independent of draw order (``ReplicateFingerprint``).

        Parameters
        ----------
        multiplicities : sequence of int
            The counts aligned with ``years``.

        Returns
        -------
        str
            The SHA-256 of the bootstrap fingerprint and the counts.
        """
        def write(w: BinaryHash) -> None:
            w.string(self._fingerprint)
            for m in multiplicities:
                w.int32(m)
        return binary_hash(write)

    def run(self, replicate_count: int, seed: int, depths: object, convention: str = "strict") -> RainfallBootstrapResult:
        """Draw seeded n-year replicates and evaluate a depth grid from the cached year contributions.

        Parameters
        ----------
        replicate_count : int
            Positive number of replicates; prefix-consistent for a fixed seed.
        seed : int
            The ``MersenneTwister`` seed of the year selection.
        depths : array_like
            Finite nonnegative thresholds, in caller order and the curve's units.
        convention : {"strict", "inclusive"}, optional
            Strict or inclusive exceedance (inclusive annual zero equals one).

        Returns
        -------
        RainfallBootstrapResult
            The draws, multiplicities, rate and support summaries and exact curve rows.
        """
        count = _positive_count(replicate_count, "replicate_count")
        stream_seed = _int32(seed, "seed")
        grid, _ = _grid(depths, convention)
        thresholds = grid.tolist()
        n = self.observation_year_count
        curve = self.original_curve
        # Numerators use the coherent exposure 1/n; the probabilities normalize separately.
        contributions = np.ascontiguousarray(curve.copy_year_contribution_rows(grid, convention), dtype=np.float64)
        positive = np.ascontiguousarray(curve.copy_year_contribution_rows([0.0]), dtype=np.float64)
        draws = np.empty((count, n), dtype=np.int32)
        summaries = np.empty((count, 5), dtype=np.float64)
        rows = np.empty((count, len(thresholds), 4), dtype=np.float64)
        years = self.years
        blocks = self._blocks
        # One draw stream in replicate-then-year order, exactly the per-draw next_int(n) calls.
        selected = MersenneTwister(stream_seed).next_ints(np.full(count * n, n, dtype=np.int64)).reshape(count, n)
        draws[:] = np.asarray(years, dtype=np.int32)[selected]
        all_multiplicities = np.zeros((count, n), dtype=np.int32)
        for r in range(count):
            all_multiplicities[r] = np.bincount(selected[r], minlength=n)
        if blocks.law is not None:
            # Under a count law or selection weights every replicate is read through its own law, one at a time.
            for r in range(count):
                storm_count, exposure, rate, measure = blocks.reweight_multiplicities(all_multiplicities[r].tolist(), n)
                summaries[r] = (storm_count, exposure, rate, measure.zero_annual_mass, measure.maximum_depth)
                rows[r] = measure.copy_depth_rows(grid, convention)
            return RainfallBootstrapResult(self, count, stream_seed, convention, grid, draws, all_multiplicities,
                                           summaries, rows)
        # The compensated year sums of every replicate (``SumContributions``), compiled: the source
        # mass (column 2) and each threshold's numerator, then the positive-depth numerator.
        sums = np.empty((count, len(thresholds) + 1), dtype=np.float64)
        _compiled.multiplicity_kahan_columns(contributions, np.arange(2, 3 + len(thresholds), dtype=np.int64),
                                             all_multiplicities, sums)
        positive_sums = np.empty((count, 1), dtype=np.float64)
        _compiled.multiplicity_kahan_columns(positive, np.array([3], dtype=np.int64), all_multiplicities,
                                             positive_sums)
        for r in range(count):
            multiplicities = all_multiplicities[r].tolist()
            storm_count, exposure, rate, maximum = blocks.summarize(multiplicities, n)
            # Divide the source numerators by their own resampled source mass, never the full-catalog one.
            denominator = float(sums[r, 0])
            survival_zero = 0.0 if denominator == 0 else _clamp_unit(float(positive_sums[r, 0]) / denominator)
            summaries[r] = (storm_count, exposure, rate, math.exp(-rate * survival_zero), maximum)
            for q, threshold in enumerate(thresholds):
                survival = 0.0 if denominator == 0 else _clamp_unit(float(sums[r, q + 1]) / denominator)
                rows[r, q] = (threshold, survival, rate * survival,
                              ExactRainfallMeasure.annual_tail(rate, survival, threshold, convention))
        return RainfallBootstrapResult(self, count, stream_seed, convention, grid, draws, all_multiplicities,
                                       summaries, rows)

    def run_quantiles(self, replicate_count: int, seed: int, aeps: object) -> tuple[np.ndarray, np.ndarray]:
        """Draw the seeded replicates of ``run`` and read their annual quantiles in one batch.

        The draws are ``run``'s, one ``MersenneTwister(seed)`` stream; the quantiles are
        ``stochastics.uncertainty.batched.BatchedRainfallReplicates``'s, equal atom for atom to ``resample(draw)
        .quantiles(aeps)`` of each draw, under the blocks' law.

        Parameters
        ----------
        replicate_count : int
            Positive number of replicates.
        seed : int
            The ``MersenneTwister`` seed of the year selection.
        aeps : array_like
            Annual exceedance probabilities in [0, 1].

        Returns
        -------
        draws : numpy.ndarray
            ``(replicates, n)`` int32 sampled year labels.
        quantiles : numpy.ndarray
            ``(replicates, len(aeps))`` depths.
        """
        from stochastics.uncertainty.batched import BatchedRainfallReplicates  # noqa: PLC0415  (imports this module)

        count = _positive_count(replicate_count, "replicate_count")
        stream_seed = _int32(seed, "seed")
        n = self.observation_year_count
        selected = MersenneTwister(stream_seed).next_ints(np.full(count * n, n, dtype=np.int64)).reshape(count, n)
        draws = np.asarray(self.years, dtype=np.int32)[selected]
        multiplicities = np.stack([np.bincount(row, minlength=n) for row in selected])
        return draws, BatchedRainfallReplicates(self._blocks).quantiles(multiplicities, n, aeps)

    def __repr__(self) -> str:
        """Return a short description."""
        return f"CompleteYearRainfallBootstrap(years={self.observation_year_count}, rate_policy={self.rate_policy!r})"


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return a read-only view."""
    view = array.view()
    view.flags.writeable = False
    return view


class RainfallBootstrapReplicate:
    """An immutable exact rainfall replicate keeping year multiplicities, rate provenance and the retained atoms.

    An all-empty draw has no conditional event distribution: the event survival is reported as zero, the
    occurrence rate is zero and the annual maximum is identically zero (not a synthetic zero-depth storm).
    Replicates are made by ``CompleteYearRainfallBootstrap.resample``.

    Parameters
    ----------
    bootstrap : CompleteYearRainfallBootstrap
        The prepared resampler.
    draws, multiplicities : sequence of int
        The sampled years in draw order and the counts aligned with ``bootstrap.years``.
    count : int
        The storm count after duplicating every selected year's storm group.
    exposure, rate : float
        The resampled exposure sum and operative rate.
    measure : ExactRainfallMeasure
        The reweighted measure.
    """

    __slots__ = ("_bootstrap", "_draws", "_multiplicities", "_count", "_exposure", "_rate", "_measure",
                 "_fingerprint")

    def __init__(self, bootstrap: CompleteYearRainfallBootstrap, draws: Sequence[int], multiplicities: Sequence[int],
                 count: int, exposure: float, rate: float, measure: ExactRainfallMeasure) -> None:
        self._bootstrap = bootstrap
        self._draws = _read_only(np.array(draws, dtype=np.int32))
        self._multiplicities = _read_only(np.array(multiplicities, dtype=np.int32))
        self._count = int(count)
        self._exposure = float(exposure)
        self._rate = float(rate)
        self._measure = measure
        self._fingerprint = bootstrap.replicate_fingerprint(list(multiplicities))

    @property
    def bootstrap(self) -> CompleteYearRainfallBootstrap:
        """Return the prepared resampler and its full provenance."""
        return self._bootstrap

    @property
    def sampled_years(self) -> np.ndarray:
        """Return the original year labels in sampled order (int32, read-only)."""
        return self._draws

    @property
    def year_multiplicities(self) -> np.ndarray:
        """Return the multiplicities aligned with the bootstrap's years (int32, read-only)."""
        return self._multiplicities

    @property
    def storm_count(self) -> int:
        """Return the storm count after duplicating every selected year's storm group."""
        return self._count

    @property
    def exposure_sum(self) -> float:
        """Return the resampled exposure sum ``N*/n`` in storms per observation year."""
        return self._exposure

    @property
    def arrival_rate(self) -> float:
        """Return the operative occurrence rate in storms per year, exactly zero for all-empty draws."""
        return self._rate

    @property
    def rate_source(self) -> str:
        """Return the original catalog's rate provenance token."""
        return self._bootstrap.original_curve.depth_table.catalog.arrival_rate_source

    @property
    def rate_policy(self) -> str:
        """Return the explicit rate-policy token."""
        return self._bootstrap.rate_policy

    @property
    def rate_scale(self) -> float:
        """Return the fixed original operative-rate / count-rate multiplier."""
        return self._bootstrap.rate_scale

    @property
    def is_empty(self) -> bool:
        """Return whether the draw holds no storms."""
        return self._count == 0

    @property
    def zero_annual_mass(self) -> float:
        """Return the annual probability at zero, dry placements and empty Poisson years included."""
        return self._measure.zero_annual_mass

    @property
    def support_depths(self) -> np.ndarray:
        """Return the retained positive-mass depth support, ascending; empty for all-empty draws."""
        return self._measure.support_depths

    @property
    def maximum_depth(self) -> float:
        """Return the selected finite ceiling, or zero for all-empty draws."""
        return self._measure.maximum_depth

    @property
    def fingerprint(self) -> str:
        """Return the source, policy and year-multiset identity, independent of sampled order."""
        return self._fingerprint

    @property
    def measure(self) -> ExactRainfallMeasure | LinkedRainfallMeasure:
        """Return the reweighted exact measure (linked through the replicate's count law under a law)."""
        return self._measure

    @property
    def count_model(self) -> Any:
        """Return the replicate's count law at its rate, or None for the Poisson law."""
        return getattr(self._measure, "count_model", None)

    @property
    def selection_weights(self) -> np.ndarray | None:
        """Return the replicate's storm selection weights (held or refit), or None for an unweighted catalog."""
        return getattr(self._measure, "selection_weights", None)

    def survival(self, depth: float, convention: str = "strict") -> float:
        """Return the strict or inclusive event survival at a finite nonnegative depth.

        Parameters
        ----------
        depth : float
            The depth.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        float
            The event survival.
        """
        return self._measure.survival(depth, convention)

    def annual_exceedance_probability(self, depth: float, convention: str = "strict") -> float:
        """Return the annual exceedance; inclusive zero equals one even for all-empty draws.

        Parameters
        ----------
        depth : float
            The depth.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        float
            The annual exceedance probability.
        """
        return self._measure.annual_exceedance_probability(depth, convention)

    def annual_quantile(self, aep: float) -> float:
        """Return the annual generalized inverse on the full retained atom support.

        Parameters
        ----------
        aep : float
            Annual exceedance probability in [0, 1].

        Returns
        -------
        float
            Zero or a support depth (every AEP maps to zero for empty draws).
        """
        return self._measure.annual_quantile(aep)

    def quantiles(self, aeps: object) -> np.ndarray:
        """Return the annual quantiles in caller order, with no interpolation across atoms.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities.

        Returns
        -------
        numpy.ndarray
            The quantiles.
        """
        return self._measure.quantiles(aeps)

    def copy_depth_rows(self, depths: object, convention: str = "strict") -> np.ndarray:
        """Return ``(depth, event survival, intensity, annual exceedance)`` rows in caller order.

        Parameters
        ----------
        depths : array_like
            The thresholds.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(len(depths), 4)``.
        """
        return self._measure.copy_depth_rows(depths, convention)

    def copy_support_rows(self, start: int, count: int, convention: str = "strict") -> np.ndarray:
        """Return the depth rows of a bounded slice of the retained support.

        Parameters
        ----------
        start, count : int
            The slice.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(count, 4)``.
        """
        return self._measure.copy_support_rows(start, count, convention)


class RainfallBootstrapResult:
    """Immutable seeded outer-bootstrap curves and replayable original-year selections.

    The depth ordinates report the exact finite-catalog exceedance: not a quantile-support substitute, an
    equivalent-record estimate, an interval coverage qualification or an uncertainty model for a calibrated
    rate multiplier. Results are made by ``CompleteYearRainfallBootstrap.run``.

    Parameters
    ----------
    bootstrap : CompleteYearRainfallBootstrap
        The prepared resampler.
    count, seed : int
        The replicate count and the seed.
    convention : {"strict", "inclusive"}
        The exceedance convention of every row.
    depths : numpy.ndarray
        The reporting thresholds.
    draws, multiplicities : numpy.ndarray
        ``(count, n)`` int32 year labels and multiplicities.
    summaries : numpy.ndarray
        ``(count, 5)`` storm count, exposure sum, rate, annual zero mass and retained maximum.
    rows : numpy.ndarray
        ``(count, Q, 4)`` depth rows.
    """

    __slots__ = ("_bootstrap", "_count", "_seed", "_convention", "_depths", "_draws", "_multiplicities",
                 "_summaries", "_rows", "_fingerprint")

    def __init__(self, bootstrap: CompleteYearRainfallBootstrap, count: int, seed: int, convention: str,
                 depths: np.ndarray, draws: np.ndarray, multiplicities: np.ndarray, summaries: np.ndarray,
                 rows: np.ndarray) -> None:
        self._bootstrap = bootstrap
        self._count = count
        self._seed = seed
        self._convention = convention
        self._depths = _read_only(np.array(depths, dtype=np.float64))
        self._draws = draws
        self._multiplicities = multiplicities
        self._summaries = summaries
        self._rows = rows
        code = 0 if convention == "strict" else 1

        def write(w: BinaryHash) -> None:
            w.string(bootstrap.fingerprint).int32(count).int32(seed).int32(code).int32(self._depths.size)
            for depth in self._depths.tolist():
                w.double(0.0 if depth == 0 else depth)
            for year in draws.ravel().tolist():
                w.int32(year)
        self._fingerprint = binary_hash(write)

    @property
    def bootstrap(self) -> CompleteYearRainfallBootstrap:
        """Return the prepared resampler and its original provenance."""
        return self._bootstrap

    @property
    def replicate_count(self) -> int:
        """Return the number of replicates."""
        return self._count

    @property
    def seed(self) -> int:
        """Return the year-selection seed."""
        return self._seed

    @property
    def convention(self) -> str:
        """Return the exceedance convention of every row."""
        return self._convention

    @property
    def depths(self) -> np.ndarray:
        """Return the reporting thresholds in caller order (read-only)."""
        return self._depths

    @property
    def fingerprint(self) -> str:
        """Return the source, policy, grid, seed and draw fingerprint."""
        return self._fingerprint

    def copy_sampled_year_rows(self) -> np.ndarray:
        """Return the original year labels, ``(replicates, n)`` int32.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._draws.copy()

    def copy_year_multiplicity_rows(self) -> np.ndarray:
        """Return the replicate-by-complete-year multiplicities, ``(replicates, n)`` int32.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._multiplicities.copy()

    def copy_summary_rows(self) -> np.ndarray:
        """Return ``(storm count, exposure sum, rate, annual zero mass, maximum depth)`` per replicate.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._summaries.copy()

    def copy_depth_rows(self) -> np.ndarray:
        """Return the replicate-major, then ordinate-major depth rows, ``(replicates, Q, 4)``.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._rows.copy()



def rate_policy_name(token: str) -> str:
    """Return the ``RainfallBootstrapRatePolicy`` member name of a rate-policy token.

    Parameters
    ----------
    token : {"record_count", "scale_catalog_rate"}
        The token.

    Returns
    -------
    str
        ``RecordCount`` or ``ScaleCatalogRate``.
    """
    return RATE_POLICY_NAMES[RATE_POLICIES.index(token)]
