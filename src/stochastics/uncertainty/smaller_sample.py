"""The exact m-year bootstrap or uniform year subsampling over complete observation blocks, with its roots.

An implementation of ``CompleteYearRainfallSmallerSample``, ``RainfallSmallerSampleReplicate``,
``RainfallSmallerSampleResult``, ``RainfallSmallerSampleSelection``, ``RainfallSampleSizeSelectionResult``,
``RainfallNormalizedRoots`` and ``RainfallRootAssumptions``.
``m`` and ``n`` count complete observed years (observed empty years included, gaps excluded); the physical
depths are unchanged; the rate and the exposure use ``m``. The fixed-threshold laws are evaluated from integer
qualification counts grouped by placement denominator (the coherent atom inverse of ``v3``). Resampling and
size selection never estimate an equivalent record length or establish coverage; the ordinary exactly-n
bootstrap stays separate (``uncertainty.bootstrap``).

- ``CompleteYearRainfallSmallerSample`` resamples one explicit draw or runs seeded replicates: one
  ``MersenneTwister(seed)`` stream, ``Next(n)`` with replacement or a partial Fisher-Yates (``j + Next(n - j)``,
  the index list reset per replicate) without.
- ``RainfallNormalizedRoots`` builds ``sqrt(m) (T*_m - T_n)`` roots of a fixed-depth intensity or AEP, or of a
  fixed-AEP depth or log depth, under explicit ``RainfallRootAssumptions``, and inverts their type-7 quantiles.
- ``fixed_candidates``, ``geometric_candidates``, ``evaluate_fixed_candidates``, ``select`` and
  ``two_sample_distance`` are the static ``RainfallSmallerSampleSelection``; ``select`` returns a
  ``RainfallSampleSizeSelectionResult``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np

from stochastics._kernels import sampling as _compiled
from stochastics._dotnet import (
    DOTNET_NAN,
    BinaryHash,
    add_hours,
    argument_error,
    is_null_or_white_space,
    out_of_range,
    require_not_none,
    require_text,
)
from pynumerics.hypothesis_tests import two_sample_kolmogorov_smirnov
from pynumerics.statistics import percentile, variance
from stochastics._experimental import require_experimental
from stochastics.random import MersenneTwister
from stochastics.transposition.rate import annual_exceedance_probability as _poisson_annual
from stochastics.uncertainty.bootstrap import (
    CompleteYearRainfallBlocks,
    _int32,
    _positive_count,
    _read_only,
    _years_argument,
    binary_hash,
)
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve, ExactRainfallMeasure, _grid, add_compensated

__all__ = [
    "METHOD_VERSION",
    "ROOTS_METHOD_VERSION",
    "ROOT_STATISTICS",
    "ROOT_STATISTIC_NAMES",
    "SAMPLING_MODES",
    "SAMPLING_MODE_NAMES",
    "SELECTION_METHOD_VERSION",
    "CompleteYearRainfallSmallerSample",
    "RainfallNormalizedRoots",
    "RainfallRootAssumptions",
    "RainfallSampleSizeSelectionResult",
    "RainfallSmallerSampleReplicate",
    "RainfallSmallerSampleResult",
    "evaluate_fixed_candidates",
    "fixed_candidates",
    "geometric_candidates",
    "select",
    "two_sample_distance",
]

METHOD_VERSION = "sst-smaller-year-sample-v3-coherent-atom-inverse"
"""The versioned sampling rules, partial Fisher-Yates for uniform subsets included."""

SELECTION_METHOD_VERSION = "sst-smaller-sample-size-selection-v1"
"""The versioned 0.75 grid, deduplication, tie-aware KS and largest exact minimizer."""

ROOTS_METHOD_VERSION = "sst-normalized-sqrt-year-root-v3-coherent-atom-inverse"
"""The versioned centering, square-root scaling, type-7 inversion and refusal rules."""

SAMPLING_MODES = ("with_replacement", "without_replacement")
"""The year-sampling tokens; the index is the ``RainfallYearSamplingMode`` value."""

SAMPLING_MODE_NAMES = ("WithReplacement", "WithoutReplacement")
"""The ``RainfallYearSamplingMode`` member names."""

ROOT_STATISTICS = ("intensity", "annual_aep", "depth", "log_depth")
"""The root-statistic tokens; the index is the ``RainfallRootStatistic`` value."""

ROOT_STATISTIC_NAMES = ("Intensity", "AnnualAep", "Depth", "LogDepth")
"""The ``RainfallRootStatistic`` member names."""

_INT64_MAX = 2**63 - 1


def _token_index(value: object, tokens: Sequence[str], names: Sequence[str], name: str) -> int:
    """Return the enum value of a token or member name, refusing unknown values."""
    if isinstance(value, str):
        if value in tokens:
            return list(tokens).index(value)
        if value in names:
            return list(names).index(value)
    raise out_of_range(name)


def _checked_long(value: int) -> int:
    """Return an Int64 value as ``checked`` arithmetic does (``OverflowException`` → ``OverflowError``)."""
    if not -_INT64_MAX - 1 <= value <= _INT64_MAX:
        raise OverflowError("Arithmetic operation resulted in an overflow.")
    return value


def _validate_annual_probability(aep: float) -> float:
    """Keep the public generalized annual inverse's finite probability validation."""
    value = float(aep)
    if not math.isfinite(value) or value < 0 or value > 1:
        raise out_of_range("aep")
    return value


def annual_tail(intensity: float, depth: float, convention: str) -> float:
    """Annualize a coherent intensity once, keeping the empty-year atom and the inclusive-zero convention.

    Parameters
    ----------
    intensity : float
        The exceedance intensity.
    depth : float
        The threshold (inclusive zero is one).
    convention : {"strict", "inclusive"}
        The exceedance convention.

    Returns
    -------
    float
        One at inclusive zero, zero at zero intensity, else ``1 - exp(-intensity)``.
    """
    if depth == 0 and convention == "inclusive":
        return 1.0
    if intensity == 0:
        return 0.0
    return _poisson_annual(intensity, 1.0)


def invert_annual_tails(aep: float, positive_annual_tail: float, support: Sequence[float],
                        strict_tails: Sequence[float]) -> float:
    """Return the first unchanged support atom whose strict coherent annual tail does not exceed ``aep``."""
    value = _validate_annual_probability(aep)
    if value >= positive_annual_tail:
        return 0.0
    low, high = 0, len(support) - 1
    while low < high:
        middle = low + (high - low) // 2
        if strict_tails[middle] <= value:
            high = middle
        else:
            low = middle + 1
    return float(support[low])


class CompleteYearRainfallSmallerSample:
    """The exact m-year bootstrap or uniform year subsampling over complete observation blocks.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The exact prepared measure with an explicit complete-year history.
    rate_policy : {"record_count", "scale_catalog_rate"}
        The explicit rate treatment.
    mode : {"with_replacement", "without_replacement"}
        Replacement (year bootstrap) or uniform subset selection.
    experimental : bool, default False
        The opt-in to this experimental method, which fails its coverage checks; it is refused without it.
    **laws
        ``count_law``, ``selection_weights``, ``record`` and ``seasonal``: each draw's count and storm laws
        (``stochastics.uncertainty.bootstrap.CompleteYearRainfallBlocks``). Under a law, ``resample`` and ``run`` read
        each draw through it, and the grouped qualification law (``intensity``, ``qualification_mass``, the normalized
        roots), which is Poisson's, is refused.

    Raises
    ------
    ValueError
        Without ``experimental=True``; for an unknown mode or policy, an ineligible history, a storm without a
        valid placement, or a law's missing policy or record.
    """

    METHOD_VERSION = METHOD_VERSION
    """The versioned sampling rules."""

    QUALIFICATION_STATUS = "unqualified-rainfall-smaller-sample"
    """The scope: draw validity does not establish a limiting law or rainfall coverage."""

    __slots__ = ("_blocks", "_mode", "_qualifications", "_denominators", "_storm_groups", "_storm_years",
                 "_sorted_pairs", "_full_tails", "_fingerprint", "_experimental")

    def __init__(self, curve: ExactRainfallFrequencyCurve, rate_policy: str, mode: str, *,
                 experimental: bool = False, **laws: Any) -> None:
        require_experimental("smaller-sample", experimental)
        self._experimental = experimental
        mode_code = _token_index(mode, SAMPLING_MODES, SAMPLING_MODE_NAMES, "mode")
        self._blocks = CompleteYearRainfallBlocks(curve, rate_policy, **laws)
        self._mode = mode_code
        storms = curve.depth_table.catalog.storms
        counts = [0] * len(storms)
        for storm in curve.depth_table.storm_indices.tolist():
            counts[storm] += 1
        if any(count <= 0 for count in counts):
            raise argument_error("Each storm must retain at least one valid placement.", "curve")
        self._denominators = sorted(set(counts))
        groups = {denominator: i for i, denominator in enumerate(self._denominators)}
        years = {year: i for i, year in enumerate(self.years)}
        self._storm_groups = [groups[count] for count in counts]
        self._storm_years = [years[curve.history.year_of_ticks(storm.storm_date_ticks)] for storm in storms]
        self._qualifications: dict[tuple[float, str], list[int]] = {}
        self._sorted_pairs: list[int] | None = None
        self._full_tails: list[float] | None = None
        blocks = self._blocks
        self._fingerprint = binary_hash(lambda w: blocks.extend_fingerprint(
            w.string(METHOD_VERSION).string(curve.fingerprint).int32(mode_code).int32(blocks.rate_policy_code)
            .double(blocks.rate_scale)))

    def _require_poisson_law(self, what: str) -> None:
        """Refuse the grouped qualification law under a count law or selection weights."""
        if self._blocks.law is not None:
            raise ValueError(f"{what} reads the grouped qualification law, which is Poisson's without selection weights; "
                             "under a count law or a seasonal storm law use resample or run.")

    # -- properties ----------------------------------------------------------------------------------

    @property
    def blocks(self) -> CompleteYearRainfallBlocks:
        """Return the shared year blocks."""
        return self._blocks

    @property
    def original_curve(self) -> ExactRainfallFrequencyCurve:
        """Return the original prepared rainfall, its full history and physical and probability identity."""
        return self._blocks.original_curve

    @property
    def years(self) -> tuple[int, ...]:
        """Return the chronological complete original years, observed empty years included."""
        return self._blocks.years

    def copy_years(self) -> np.ndarray:
        """Return the complete observation-year labels in chronological order (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self.years, dtype=np.int32)

    @property
    def observation_year_count(self) -> int:
        """Return n, the number of complete observation-year blocks (never effective years)."""
        return self._blocks.observation_year_count

    @property
    def mode(self) -> str:
        """Return the sampling-mode token."""
        return SAMPLING_MODES[self._mode]

    @property
    def mode_code(self) -> int:
        """Return the ``RainfallYearSamplingMode`` value."""
        return self._mode

    @property
    def rate_policy(self) -> str:
        """Return the explicitly fixed rate-policy token."""
        return self._blocks.rate_policy

    @property
    def rate_scale(self) -> float:
        """Return the fixed rate factor k multiplying the selected storm count / m."""
        return self._blocks.rate_scale

    @property
    def fingerprint(self) -> str:
        """Return the source, history, rate and sampling-rule identity."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the scope (``unqualified-rainfall-smaller-sample``)."""
        return self.QUALIFICATION_STATUS

    @property
    def experimental(self) -> bool:
        """Return True: the caller opted in to this experimental method (``experimental=True``)."""
        return self._experimental

    # -- draws ---------------------------------------------------------------------------------------

    def _validate_size(self, m: int) -> int:
        """Refuse sizes outside the declared smaller-sample range."""
        if isinstance(m, bool) or not isinstance(m, Integral):
            raise TypeError("sample_year_count must be an integer.")
        if m < 1 or m > self.observation_year_count:
            raise out_of_range("sample_year_count", "m must count from one through n complete observed years.")
        return int(m)

    def resample(self, sampled_years: Sequence[int]) -> RainfallSmallerSampleReplicate:
        """Reweight one explicitly supplied nonempty m-year draw, m at most n.

        Parameters
        ----------
        sampled_years : sequence of int
            Complete original year labels (repeats allowed only with replacement).

        Returns
        -------
        RainfallSmallerSampleReplicate
            The replicate keeping the exact support and the selected-year exposure.

        Raises
        ------
        ValueError
            For a size outside ``[1, n]``, a repeated year without replacement, or a label outside the
            complete years.
        """
        draws = _years_argument(sampled_years)
        self._validate_size(len(draws))
        if self._mode == 1 and len(set(draws)) != len(draws):
            raise argument_error("Without-replacement year draws cannot repeat a year.", "sampled_years")
        selected = self._blocks.reweight(draws)
        return RainfallSmallerSampleReplicate(self, *selected)

    def run(self, sample_year_count: int, replicate_count: int, seed: int, depths: object,
            convention: str = "strict") -> RainfallSmallerSampleResult:
        """Draw prefix-consistent m-year selections and their exact threshold rows.

        Parameters
        ----------
        sample_year_count : int
            The draw size m in ``[1, n]``, counting complete observation years.
        replicate_count : int
            Positive B; a larger B keeps an existing fixed-seed prefix.
        seed : int
            The year-selection seed.
        depths : array_like
            Finite nonnegative thresholds in caller order.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention (inclusive annual zero is one).

        Returns
        -------
        RainfallSmallerSampleResult
            The draws, multiplicities, summaries and rows.
        """
        m = self._validate_size(sample_year_count)
        count = _positive_count(replicate_count, "replicate_count")
        stream_seed = _int32(seed, "seed")
        grid, _ = _grid(depths, convention)
        thresholds = grid.tolist()
        n = self.observation_year_count
        if self._blocks.law is None:
            for depth in thresholds:
                self._qualification_rows(depth, convention)
            self._qualification_rows(0.0, "strict")
        draws = np.empty((count, m), dtype=np.int32)
        all_multiplicities = np.empty((count, n), dtype=np.int32)
        summaries = np.empty((count, 5), dtype=np.float64)
        rows = np.empty((count, len(thresholds), 4), dtype=np.float64)
        years = self.years
        without = self._mode == 1
        # One draw stream in replicate-then-position order: next_int(n - j) for the partial shuffle,
        # next_int(n) with replacement, exactly the per-draw calls.
        bounds = np.arange(n, n - m, -1, dtype=np.int64) if without else np.full(m, n, dtype=np.int64)
        stream = MersenneTwister(stream_seed).next_ints(np.tile(bounds, count)).reshape(count, m).tolist()
        for r in range(count):
            multiplicities = [0] * n
            indices = list(range(n)) if without else []
            drawn = stream[r]
            for j in range(m):
                if without:
                    selected = j + drawn[j]
                    indices[j], indices[selected] = indices[selected], indices[j]
                    y = indices[j]
                else:
                    y = drawn[j]
                multiplicities[y] += 1
                draws[r, j] = years[y]
            all_multiplicities[r] = multiplicities
            if self._blocks.law is not None:
                # Each draw read through its own count and storm law.
                storm_count, exposure, rate, measure = self._blocks.reweight_multiplicities(multiplicities, m)
                summaries[r] = (storm_count, exposure, rate, measure.zero_annual_mass, measure.maximum_depth)
                rows[r] = measure.copy_depth_rows(grid, convention)
                continue
            storm_count, exposure, rate, maximum = self._blocks.summarize(multiplicities, m)
            zero_intensity = self.intensity(0.0, "strict", multiplicities, m)
            summaries[r] = (storm_count, exposure, rate, math.exp(-zero_intensity), maximum)
            for q, threshold in enumerate(thresholds):
                mass = self.qualification_mass(threshold, convention, multiplicities)
                survival = 0.0 if storm_count == 0 else mass / storm_count
                intensity = self.scale_qualification(mass, m)
                rows[r, q] = (threshold, survival, intensity, annual_tail(intensity, threshold, convention))
        return RainfallSmallerSampleResult(self, m, count, stream_seed, convention, grid, draws, all_multiplicities,
                                           summaries, rows)

    # -- the grouped qualification law ---------------------------------------------------------------

    def _qualification_rows(self, depth: float, convention: str) -> list[int]:
        """Return the cached integer qualifying placements by year and ascending placement denominator."""
        self._require_poisson_law("The grouped qualification law")
        _grid([depth], convention)
        key = (0.0 if depth == 0 else float(depth), convention)
        rows = self._qualifications.get(key)
        if rows is None:
            rows = self._build_qualification_rows(key[0], convention)
            self._qualifications[key] = rows
        return rows

    def _build_qualification_rows(self, depth: float, convention: str) -> list[int]:
        """Count the unchanged physical pairs above (or at) a depth, before any division."""
        groups = len(self._denominators)
        table = self.original_curve.depth_table
        # Integer counts are exact in any order; a count cannot exceed the pair count, far below the
        # int64 range the checked arithmetic guards.
        counts = _compiled.qualification_counts(table.storm_indices, table.depths, float(depth),
                                                convention == "inclusive",
                                                np.asarray(self._storm_years, dtype=np.int64),
                                                np.asarray(self._storm_groups, dtype=np.int64), groups,
                                                self.observation_year_count)
        return counts.tolist()

    def _group_qualifications(self, rows: list[int], group: int, multiplicities: Sequence[int] | None,
                              offset: int) -> int:
        """Accumulate one denominator group's integer qualifications with checked multiplicity arithmetic."""
        count = 0
        groups = len(self._denominators)
        for year in range(self.observation_year_count):
            weight = 1 if multiplicities is None else int(multiplicities[offset + year])
            count = _checked_long(count + _checked_long(rows[year * groups + group] * weight))
        return count

    def qualification_mass(self, depth: float, convention: str, multiplicities: Sequence[int] | None = None,
                           offset: int = 0) -> float:
        """Return the unnormalized qualifying-storm mass from integer denominator statistics in a fixed order.

        Parameters
        ----------
        depth : float
            The threshold.
        convention : {"strict", "inclusive"}
            The exceedance convention.
        multiplicities : sequence of int, optional
            Year multiplicities (all ones when omitted), read from ``offset``.
        offset : int, optional
            The first multiplicity index.

        Returns
        -------
        float
            The compensated sum over denominator groups of the counts divided by the denominators.
        """
        rows = self._qualification_rows(depth, convention)
        mass, correction = 0.0, 0.0
        for group, denominator in enumerate(self._denominators):
            value = self._group_qualifications(rows, group, multiplicities, offset) / float(denominator)
            mass, correction = add_compensated(mass, correction, value)
        return mass

    def centered_qualification_mass(self, depth: float, convention: str, multiplicities: Sequence[int], m: int,
                                    offset: int = 0) -> float:
        """Center the exact integer statistics before conversion and scaling (``n K_m - m K_n`` per group).

        Parameters
        ----------
        depth : float
            The threshold.
        convention : {"strict", "inclusive"}
            The exceedance convention.
        multiplicities : sequence of int
            Year multiplicities, read from ``offset``.
        m : int
            The draw's year count.
        offset : int, optional
            The first multiplicity index.

        Returns
        -------
        float
            The centered mass.
        """
        rows = self._qualification_rows(depth, convention)
        centered, correction = 0.0, 0.0
        n = self.observation_year_count
        for group, denominator in enumerate(self._denominators):
            draw = self._group_qualifications(rows, group, multiplicities, offset)
            full = self._group_qualifications(rows, group, None, 0)
            value = float(n * draw - m * full) / denominator
            centered, correction = add_compensated(centered, correction, value)
        return centered

    def intensity(self, depth: float, convention: str, multiplicities: Sequence[int] | None, m: int,
                  offset: int = 0) -> float:
        """Return the fixed-rate intensity from the unnormalized qualifications and the actual year count.

        Parameters
        ----------
        depth : float
            The threshold.
        convention : {"strict", "inclusive"}
            The exceedance convention.
        multiplicities : sequence of int or None
            Year multiplicities (all ones when ``None``).
        m : int
            The year count.
        offset : int, optional
            The first multiplicity index.

        Returns
        -------
        float
            The intensity.
        """
        return self.scale_qualification(self.qualification_mass(depth, convention, multiplicities, offset), m)

    def scale_qualification(self, value: float, denominator: float) -> float:
        """Apply the fixed multiplier and a positive denominator without an avoidable overflowing product.

        Parameters
        ----------
        value : float
            The qualification mass.
        denominator : float
            The positive denominator.

        Returns
        -------
        float
            ``k value / denominator``.
        """
        product = self.rate_scale * value
        denominator = float(denominator)
        return product / denominator if math.isfinite(product) else self.rate_scale * (value / denominator)

    def year_qualification_values(self, depth: float, convention: str) -> np.ndarray:
        """Return each original year's fixed-rate qualification value (the observed variance diagnostic).

        Parameters
        ----------
        depth : float
            The threshold.
        convention : {"strict", "inclusive"}
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            One value per complete year.
        """
        rows = self._qualification_rows(depth, convention)
        groups = len(self._denominators)
        values = np.empty(self.observation_year_count, dtype=np.float64)
        for year in range(self.observation_year_count):
            mass, correction = 0.0, 0.0
            for group, denominator in enumerate(self._denominators):
                mass, correction = add_compensated(mass, correction, rows[year * groups + group] / float(denominator))
            values[year] = self.rate_scale * mass
        return values

    def depth_rows(self, multiplicities: Sequence[int], m: int, storm_count: int, depths: object,
                   convention: str) -> np.ndarray:
        """Return the coherent fixed-threshold rows of one multiset without rebuilding physical rainfall.

        Parameters
        ----------
        multiplicities : sequence of int
            Year multiplicities.
        m : int
            The draw's year count.
        storm_count : int
            The draw's storm count.
        depths : array_like
            The thresholds.
        convention : {"strict", "inclusive"}
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            ``(len(depths), 4)`` rows of depth, survival, intensity and annual AEP.
        """
        grid, _ = _grid(depths, convention)
        rows = np.empty((grid.size, 4), dtype=np.float64)
        for q, depth in enumerate(grid.tolist()):
            mass = self.qualification_mass(depth, convention, multiplicities)
            intensity = self.scale_qualification(mass, m)
            rows[q] = (depth, 0.0 if storm_count == 0 else mass / storm_count, intensity,
                       annual_tail(intensity, depth, convention))
        return rows

    def _pairs(self) -> list[int]:
        """Return the pair indices sorted by depth (the counts are integers, so the tie order is immaterial)."""
        if self._sorted_pairs is None:
            self._sorted_pairs = np.argsort(self.original_curve.depth_table.depths, kind="stable").tolist()
        return self._sorted_pairs

    def build_annual_tail_rows(self, multiplicities: Sequence[int] | None, m: int, support: Sequence[float]) -> list[float]:
        """Return the strict annual tails of a multiset, adding integer qualifications from the deepest atom down.

        Parameters
        ----------
        multiplicities : sequence of int or None
            Year multiplicities (all ones when ``None``).
        m : int
            The year count.
        support : sequence of float
            The selected atom support, ascending.

        Returns
        -------
        list of float
            One strict annual tail per support atom.

        Raises
        ------
        RuntimeError
            When the support is not aligned with the unchanged physical depth table.
        """
        support = list(support)
        tails = [0.0] * len(support)
        if not tails:
            return tails
        counts = [0] * len(self._denominators)
        table = self.original_curve.depth_table
        storms = table.storm_indices.tolist()
        depths = table.depths.tolist()
        pairs = self._pairs()
        atom = len(support) - 1
        current = math.nan
        for position in range(len(pairs) - 1, -1, -1):
            pair = pairs[position]
            storm = storms[pair]
            multiplicity = 1 if multiplicities is None else int(multiplicities[self._storm_years[storm]])
            if multiplicity == 0:
                continue
            depth = depths[pair]
            if depth != current:
                if atom < 0 or support[atom] != depth:
                    raise RuntimeError("Selected atom support is not aligned with the unchanged physical depth table.")
                tails[atom] = annual_tail(self.scale_qualification(self._mass_from_group_counts(counts), m), depth,
                                          "strict")
                atom -= 1
                current = depth
            group = self._storm_groups[storm]
            counts[group] = _checked_long(counts[group] + multiplicity)
        if atom != -1:
            raise RuntimeError("Selected atom support contains an unrepresented physical depth.")
        return tails

    def _mass_from_group_counts(self, counts: Sequence[int]) -> float:
        """Return the grouped qualification mass of an accumulated denominator-count vector."""
        mass, correction = 0.0, 0.0
        for count, denominator in zip(counts, self._denominators, strict=True):
            mass, correction = add_compensated(mass, correction, count / float(denominator))
        return mass

    def full_annual_quantile(self, aep: float) -> float:
        """Invert the full original-year statistic on the coherent annual law of the smaller-sample draws.

        Parameters
        ----------
        aep : float
            Annual exceedance probability in [0, 1].

        Returns
        -------
        float
            Zero or a support depth.
        """
        _validate_annual_probability(aep)
        if self._full_tails is None:
            self._full_tails = self.build_annual_tail_rows(None, self.observation_year_count,
                                                           self.original_curve.support_depths.tolist())
        positive = annual_tail(self.intensity(0.0, "strict", None, self.observation_year_count), 0.0, "strict")
        return invert_annual_tails(aep, positive, self.original_curve.support_depths.tolist(), self._full_tails)

    def replicate_fingerprint(self, multiplicities: Sequence[int], m: int) -> str:
        """Return the multiset identity; the sampled order stays separate audit data.

        Parameters
        ----------
        multiplicities : sequence of int
            The counts aligned with ``years``.
        m : int
            The draw's year count.

        Returns
        -------
        str
            The SHA-256 identity.
        """
        def write(w: BinaryHash) -> None:
            w.string(self._fingerprint).int32(m)
            for count in multiplicities:
                w.int32(count)
        return binary_hash(write)

    def __repr__(self) -> str:
        """Return a short description."""
        return (f"CompleteYearRainfallSmallerSample(years={self.observation_year_count}, mode={self.mode!r}, "
                f"rate_policy={self.rate_policy!r})")


class RainfallSmallerSampleReplicate:
    """An immutable exact reweighted rainfall curve of m selected complete original years.

    Made by ``CompleteYearRainfallSmallerSample.resample``; the survival and the annual law are the sampler's
    coherent grouped qualification law, the support the selected pairs' atoms. Under a count law or selection weights
    every read is the replicate's linked measure (``stochastics.uncertainty.exact_curve.LinkedRainfallMeasure``).

    Parameters
    ----------
    sampler : CompleteYearRainfallSmallerSample
        The prepared sampler.
    years, multiplicities : sequence of int
        The labels in draw order and the counts aligned with ``sampler.years``.
    count : int
        The retained storm count.
    exposure, rate : float
        The retained storm count / m and the fixed rate factor times it.
    measure : ExactRainfallMeasure
        The selected measure (its support and ceiling).
    """

    __slots__ = ("_sampler", "_years", "_multiplicities", "_count", "_exposure", "_rate", "_measure", "_tails",
                 "_fingerprint")

    def __init__(self, sampler: CompleteYearRainfallSmallerSample, years: Sequence[int], multiplicities: Sequence[int],
                 count: int, exposure: float, rate: float, measure: ExactRainfallMeasure) -> None:
        self._sampler = sampler
        self._years = _read_only(np.array(years, dtype=np.int32))
        self._multiplicities = _read_only(np.array(multiplicities, dtype=np.int32))
        self._count = int(count)
        self._exposure = float(exposure)
        self._rate = float(rate)
        self._measure = measure
        self._tails: list[float] | None = None
        self._fingerprint = sampler.replicate_fingerprint(list(multiplicities), len(years))

    @property
    def sampler(self) -> CompleteYearRainfallSmallerSample:
        """Return the source, history, metric, rate and sampling-rule provenance."""
        return self._sampler

    @property
    def sample_year_count(self) -> int:
        """Return m, the number of selected observed years (repetitions included when allowed)."""
        return int(self._years.size)

    @property
    def sampled_years(self) -> np.ndarray:
        """Return the selected original year labels in draw order (int32, read-only)."""
        return self._years

    @property
    def year_multiplicities(self) -> np.ndarray:
        """Return the counts aligned with ``sampler.years`` (int32, read-only)."""
        return self._multiplicities

    def copy_sampled_years(self) -> np.ndarray:
        """Return a copy of the labels in draw order.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._years.copy()

    def copy_year_multiplicities(self) -> np.ndarray:
        """Return a copy of the chronological original-year multiplicities.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._multiplicities.copy()

    @property
    def storm_count(self) -> int:
        """Return the retained storm count after complete-year duplication."""
        return self._count

    @property
    def exposure_sum(self) -> float:
        """Return the retained storm count / m (not / n)."""
        return self._exposure

    @property
    def arrival_rate(self) -> float:
        """Return the fixed rate factor times the retained storm count / m."""
        return self._rate

    @property
    def rate_source(self) -> str:
        """Return the original catalog's rate provenance token."""
        return self._sampler.original_curve.depth_table.catalog.arrival_rate_source

    @property
    def rate_policy(self) -> str:
        """Return the rate-policy token."""
        return self._sampler.rate_policy

    @property
    def rate_scale(self) -> float:
        """Return the fixed catalog multiplier."""
        return self._sampler.rate_scale

    @property
    def is_empty(self) -> bool:
        """Return whether the draw holds no storms (the draw stays valid)."""
        return self._count == 0

    @property
    def zero_annual_mass(self) -> float:
        """Return the annual probability of zero depth, exactly one for all-empty draws."""
        if self._sampler._blocks.law is not None:
            return self._measure.zero_annual_mass
        return math.exp(-self._sampler.intensity(0.0, "strict", self._multiplicities, self.sample_year_count))

    @property
    def support_depths(self) -> np.ndarray:
        """Return the retained support depths, empty for all-empty draws."""
        return self._measure.support_depths

    @property
    def maximum_depth(self) -> float:
        """Return the retained finite ceiling, zero for all-empty draws."""
        return self._measure.maximum_depth

    @property
    def fingerprint(self) -> str:
        """Return the source, policy, m and multiset identity, independent of the selection order."""
        return self._fingerprint

    def survival(self, depth: float, convention: str = "strict") -> float:
        """Return the event survival at a physical depth.

        Parameters
        ----------
        depth : float
            The depth.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        float
            The qualification mass over the storm count (zero for an empty draw).
        """
        if self._sampler._blocks.law is not None:
            return self._measure.survival(depth, convention)
        if self._count == 0:
            _grid([depth], convention)
            return 0.0
        return self._sampler.qualification_mass(depth, convention, self._multiplicities) / self._count

    def annual_exceedance_probability(self, depth: float, convention: str = "strict") -> float:
        """Return the annual exceedance, empty Poisson years kept.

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
        if self._sampler._blocks.law is not None:
            return self._measure.annual_exceedance_probability(depth, convention)
        return annual_tail(self._sampler.intensity(depth, convention, self._multiplicities, self.sample_year_count),
                           float(depth), convention)

    def annual_quantile(self, aep: float) -> float:
        """Return the annual quantile on the full unchanged atom support.

        Parameters
        ----------
        aep : float
            Annual exceedance probability in [0, 1].

        Returns
        -------
        float
            Zero or a support depth.
        """
        _validate_annual_probability(aep)
        if self._sampler._blocks.law is not None:
            return self._measure.annual_quantile(aep)
        if self._tails is None:
            self._tails = self._sampler.build_annual_tail_rows(self._multiplicities, self.sample_year_count,
                                                               self.support_depths.tolist())
        return invert_annual_tails(aep, self.annual_exceedance_probability(0.0), self.support_depths.tolist(),
                                   self._tails)

    def quantiles(self, aeps: object) -> np.ndarray:
        """Return the exact annual depth quantiles in caller order.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities.

        Returns
        -------
        numpy.ndarray
            The quantiles.
        """
        require_not_none(aeps, "aeps")
        values = np.atleast_1d(np.asarray(aeps, dtype=np.float64)).ravel().tolist()
        return np.array([self.annual_quantile(a) for a in values], dtype=np.float64)

    def copy_depth_rows(self, depths: object, convention: str = "strict") -> np.ndarray:
        """Return ``(depth, event survival, intensity, annual AEP)`` rows per threshold.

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
        if self._sampler._blocks.law is not None:
            return self._measure.copy_depth_rows(depths, convention)
        return self._sampler.depth_rows(self._multiplicities, self.sample_year_count, self._count, depths, convention)

    def copy_support_rows(self, start: int, count: int, convention: str = "strict") -> np.ndarray:
        """Return the depth rows of a bounded retained atom-support slice.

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
        support = self.support_depths
        if start < 0 or count < 0 or start > support.size - count:
            raise out_of_range("start")
        return self.copy_depth_rows(support[start:start + count].copy(), convention)


class RainfallSmallerSampleResult:
    """Replayable exact m-year draws, multiplicities, rate and support summaries and threshold rows.

    Made by ``CompleteYearRainfallSmallerSample.run``.

    Parameters
    ----------
    sampler : CompleteYearRainfallSmallerSample
        The prepared sampler.
    m, count, seed : int
        The draw size, the replicate count and the seed.
    convention : {"strict", "inclusive"}
        The threshold exceedance convention.
    depths : numpy.ndarray
        The thresholds.
    draws, multiplicities, summaries, rows : numpy.ndarray
        ``(B, m)`` labels, ``(B, n)`` multiplicities, ``(B, 5)`` summaries and ``(B, Q, 4)`` rows.
    """

    __slots__ = ("_sampler", "_m", "_count", "_seed", "_convention", "_depths", "_draws", "_multiplicities",
                 "_summaries", "_rows", "_fingerprint")

    def __init__(self, sampler: CompleteYearRainfallSmallerSample, m: int, count: int, seed: int, convention: str,
                 depths: np.ndarray, draws: np.ndarray, multiplicities: np.ndarray, summaries: np.ndarray,
                 rows: np.ndarray) -> None:
        self._sampler = sampler
        self._m, self._count, self._seed, self._convention = m, count, seed, convention
        self._depths = _read_only(np.array(depths, dtype=np.float64))
        self._draws, self._multiplicities, self._summaries, self._rows = draws, multiplicities, summaries, rows
        code = 0 if convention == "strict" else 1

        def write(w: BinaryHash) -> None:
            w.string(sampler.fingerprint).int32(m).int32(count).int32(seed).int32(code).int32(self._depths.size)
            for depth in self._depths.tolist():
                w.double(0.0 if depth == 0 else depth)
            for year in draws.ravel().tolist():
                w.int32(year)
        self._fingerprint = binary_hash(write)

    @property
    def sampler(self) -> CompleteYearRainfallSmallerSample:
        """Return the original history and the physical, rate and sampling-rule provenance."""
        return self._sampler

    @property
    def sample_year_count(self) -> int:
        """Return m, the complete observation years per draw."""
        return self._m

    @property
    def replicate_count(self) -> int:
        """Return B, the number of retained replicates (empty draws included)."""
        return self._count

    @property
    def seed(self) -> int:
        """Return the year-selection seed."""
        return self._seed

    @property
    def convention(self) -> str:
        """Return the threshold exceedance convention."""
        return self._convention

    @property
    def depths(self) -> np.ndarray:
        """Return the physical thresholds in caller order (read-only)."""
        return self._depths

    @property
    def fingerprint(self) -> str:
        """Return the complete source and sampling-realization identity."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the scope; replicate stability does not establish coverage."""
        return self._sampler.qualification_status

    def copy_depths(self) -> np.ndarray:
        """Return a copy of the thresholds.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._depths.copy()

    def copy_sampled_year_rows(self) -> np.ndarray:
        """Return the B by m original-year labels (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._draws.copy()

    def copy_year_multiplicity_rows(self) -> np.ndarray:
        """Return the B by n year multiplicities aligned with ``sampler.years`` (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._multiplicities.copy()

    def copy_summary_rows(self) -> np.ndarray:
        """Return the B by five ``(storm count, exposure, rate, annual zero mass, maximum depth)`` summaries.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._summaries.copy()

    def copy_depth_rows(self) -> np.ndarray:
        """Return the B by Q by four ``(depth, event survival, intensity, annual AEP)`` rows.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._rows.copy()

    def read_depth_value(self, replicate: int, ordinate: int, column: int) -> float:
        """Return one bulk depth-row value without copying the result.

        Parameters
        ----------
        replicate, ordinate, column : int
            The indices into the ``(B, Q, 4)`` rows.

        Returns
        -------
        float
            The value.
        """
        return float(self._rows[replicate, ordinate, column])

    def read_centered_qualification_mass(self, replicate: int, depth: float) -> float:
        """Return the exact grouped centered qualification numerator of one retained draw.

        Parameters
        ----------
        replicate : int
            The draw index.
        depth : float
            The threshold.

        Returns
        -------
        float
            The centered mass.
        """
        return self._sampler.centered_qualification_mass(depth, self._convention, self._multiplicities.ravel(),
                                                         self._m, replicate * self._sampler.observation_year_count)

    def get_replicate(self, index: int) -> RainfallSmallerSampleReplicate:
        """Replay one retained complete-year draw on full physical support, without resimulating rainfall.

        Parameters
        ----------
        index : int
            The replicate index.

        Returns
        -------
        RainfallSmallerSampleReplicate
            The replayed replicate.
        """
        if isinstance(index, bool) or not isinstance(index, Integral) or index < 0 or index >= self._count:
            raise out_of_range("index")
        return self._sampler.resample(self._draws[int(index)].tolist())


class RainfallRootAssumptions:
    """Explicit conditional limiting-law declarations for square-root observation-year roots.

    The assertions are caller evidence, not a native qualification or an inference from finite atoms.
    Fixed-threshold laws require iid stationary year vectors with positive finite variance and a fixed rate
    multiplier; smooth depth laws further declare a unique positive interior limiting solution, a finite
    strictly negative local intensity derivative and suitable local stochastic regularity.

    Parameters
    ----------
    independent_stationary_complete_years : bool
        The year vectors have a declared iid stationary law.
    positive_finite_year_variance : bool
        The limiting year-contribution variance is finite and positive.
    fixed_rate_factor : bool
        The rate multiplier is conditioned upon, not jointly estimated from the resampled record.
    evidence : str
        Nonempty rationale identifying the limiting target and observation law.
    missingness_ignorable : bool, optional
        Explicit assurance that recorded missing years can be excluded without changing the target law.
    year_boundary_independence : bool, optional
        Explicit assurance of independent year blocks despite cross-year retained events.
    smooth_interior_slope_magnitude : float, optional
        Positive finite magnitude of the declared limiting negative intensity slope; NaN (the default, .NET's
        ``double.NaN``) for unknown.
    smooth_interior_evidence : str, optional
        Evidence of a unique interior positive quantile, no limiting atom and local stochastic regularity.

    Raises
    ------
    ValueError
        For blank evidence, an invalid slope, or a slope without smooth-interior evidence.
    """

    __slots__ = ("_flags", "_evidence", "_slope", "_smooth_evidence", "_fingerprint")

    def __init__(self, independent_stationary_complete_years: bool, positive_finite_year_variance: bool,
                 fixed_rate_factor: bool, evidence: str, missingness_ignorable: bool = False,
                 year_boundary_independence: bool = False, smooth_interior_slope_magnitude: float = DOTNET_NAN,
                 smooth_interior_evidence: str | None = "") -> None:
        require_text(evidence, "evidence")
        slope = float(smooth_interior_slope_magnitude)
        if not math.isnan(slope) and (not math.isfinite(slope) or slope <= 0):
            raise out_of_range("smooth_interior_slope_magnitude")
        if not math.isnan(slope):
            require_text(smooth_interior_evidence, "smooth_interior_evidence")
        flags = tuple(bool(x) for x in (independent_stationary_complete_years, positive_finite_year_variance,
                                       fixed_rate_factor, missingness_ignorable, year_boundary_independence))
        self._flags = flags
        self._evidence = evidence
        self._slope = slope
        self._smooth_evidence = smooth_interior_evidence or ""
        self._fingerprint = binary_hash(lambda w: w.string("sst-sqrt-year-law-v1").boolean(flags[0]).boolean(flags[1])
                                        .boolean(flags[2]).string(evidence).boolean(flags[3]).boolean(flags[4])
                                        .double(slope).string(self._smooth_evidence))

    @property
    def independent_stationary_complete_years(self) -> bool:
        """Return the declared iid stationary complete-year target law."""
        return self._flags[0]

    @property
    def positive_finite_year_variance(self) -> bool:
        """Return the declared finite positive limiting year-contribution variance."""
        return self._flags[1]

    @property
    def fixed_rate_factor(self) -> bool:
        """Return whether the rate factor k is explicitly fixed and conditioned upon."""
        return self._flags[2]

    @property
    def evidence(self) -> str:
        """Return the law, target and observation evidence."""
        return self._evidence

    @property
    def missingness_ignorable(self) -> bool:
        """Return the declared ignorable missingness (required when observation gaps exist)."""
        return self._flags[3]

    @property
    def year_boundary_independence(self) -> bool:
        """Return the explicit block independence despite crossing-year events."""
        return self._flags[4]

    @property
    def smooth_interior_slope_magnitude(self) -> float:
        """Return the declared limiting negative intensity slope magnitude, or NaN for unknown."""
        return self._slope

    @property
    def smooth_interior_evidence(self) -> str:
        """Return the smooth limiting-target and stochastic-regularity evidence."""
        return self._smooth_evidence

    @property
    def has_smooth_interior_law(self) -> bool:
        """Return whether a positive finite smooth-interior law was explicitly declared."""
        return math.isfinite(self._slope) and self._slope > 0 and not is_null_or_white_space(self._smooth_evidence)

    @property
    def fingerprint(self) -> str:
        """Return the identity of every scientific assumption and its evidence."""
        return self._fingerprint


def _transform(value: float, statistic: int) -> float:
    """Use a logarithm only for positive depth; a zero estimate stays an explicit failure."""
    if statistic == 3:
        return math.log(value) if value > 0 else DOTNET_NAN
    return value


def _validate_alpha(alpha: object) -> float:
    """Refuse probabilities that cannot define two finite interior percentile levels."""
    value = float(alpha)
    if not math.isfinite(value) or value <= 0 or value >= 1 or value / 2 == 0 or 1 - value / 2 == 1:
        raise out_of_range("alpha")
    return value


def _observation_reasons(result: RainfallSmallerSampleResult, assumptions: RainfallRootAssumptions) -> list[str]:
    """Collect every absent observation-law condition without inventing completeness or independence."""
    reasons = []
    sampler = result.sampler
    if sampler.observation_year_count < 2:
        reasons.append("too-few-complete-observation-years")
    if not assumptions.independent_stationary_complete_years:
        reasons.append("independent-stationary-year-law-unavailable")
    if not assumptions.positive_finite_year_variance:
        reasons.append("positive-finite-limiting-variance-unavailable")
    if not assumptions.fixed_rate_factor:
        reasons.append("fixed-rate-factor-contract-unavailable")
    history = sampler.original_curve.history
    if any(y.coverage == "unobserved" for y in history.years) and not assumptions.missingness_ignorable:
        reasons.append("gap-missingness-law-unavailable")
    if any(history.year_of_ticks(add_hours(s.storm_date_ticks, s.steps * s.step_hours) - 1)
           != history.year_of_ticks(s.storm_date_ticks)
           for s in sampler.original_curve.depth_table.catalog.storms) and not assumptions.year_boundary_independence:
        reasons.append("year-boundary-block-independence-unavailable")
    return reasons


class RainfallNormalizedRoots:
    """Declared ``sqrt(m) (T*_m - T_n)`` roots with every replicate and explicit applicability diagnostics.

    Only the fixed-threshold mean intensity or AEP, or explicitly declared smooth interior depth laws, are
    candidates. Unsupported observations, endpoints and failed draws stay in the evidence: no
    finite-population correction, empirical smoothing, failed-draw filtering or interval clamping occurs.
    Make roots with ``RainfallNormalizedRoots.create``.

    Parameters
    ----------
    result : RainfallSmallerSampleResult
        The draws.
    statistic : {"intensity", "annual_aep", "depth", "log_depth"}
        The estimand and transformation.
    ordinate : float
        The fixed depth (intensity, AEP) or fixed annual AEP (depth, log depth).
    assumptions : RainfallRootAssumptions
        The limiting-law and observation declarations.
    """

    METHOD_VERSION = ROOTS_METHOD_VERSION
    """The versioned centering, scaling, inversion and refusal rules."""

    QUALIFICATION_STATUS = "conditional-declared-year-law;rainfall-coverage-unqualified"
    """The expressly conditional and unqualified scope."""

    __slots__ = ("_result", "_statistic", "_ordinate", "_assumptions", "_raw_full", "_full", "_estimates",
                 "_raw_estimates", "_roots", "_centered", "_full_mass", "_statuses", "_status", "_available",
                 "_fingerprint")

    def __init__(self, result: RainfallSmallerSampleResult, statistic: str, ordinate: float,
                 assumptions: RainfallRootAssumptions) -> None:
        code = _token_index(statistic, ROOT_STATISTICS, ROOT_STATISTIC_NAMES, "statistic")
        self._result, self._statistic, self._ordinate, self._assumptions = result, code, float(ordinate), assumptions
        sampler = result.sampler
        convention = result.convention
        n, m = sampler.observation_year_count, result.sample_year_count
        depth = code in (2, 3)
        full_curve = sampler.original_curve
        self._full_mass = 0.0 if depth else sampler.qualification_mass(ordinate, convention)
        full_intensity = 0.0 if depth else sampler.scale_qualification(self._full_mass, n)
        if depth:
            self._raw_full = sampler.full_annual_quantile(ordinate)
        elif code == 0:
            self._raw_full = full_intensity
        else:
            self._raw_full = annual_tail(full_intensity, ordinate, convention)
        self._centered = [0.0] * result.replicate_count if code == 0 else None
        self._full = _transform(self._raw_full, code)
        reasons = _observation_reasons(result, assumptions)
        if sampler.mode_code == 1 and m == n:
            reasons.append("full-subset-has-no-resampling-variation")
        if depth:
            if not assumptions.has_smooth_interior_law:
                reasons.append("smooth-interior-limiting-law-unavailable")
            if ordinate <= 0 or ordinate >= 1:
                reasons.append("annual-probability-endpoint")
            if self._raw_full <= 0:
                reasons.append("full-annual-zero-mass")
            if self._raw_full >= full_curve.maximum_depth:
                reasons.append("full-ceiling")
        elif code == 1 and ordinate == 0 and convention == "inclusive":
            reasons.append("inclusive-annual-zero-is-constant")
        if not math.isfinite(self._full):
            reasons.append("nonfinite-full-estimate")
        threshold = self._raw_full if depth else ordinate
        year_values = sampler.year_qualification_values(threshold, convention)
        spread = variance(year_values)
        if not math.isfinite(spread) or spread <= 0:
            reasons.append("observed-year-contributions-degenerate-or-nonfinite")
        count = result.replicate_count
        estimates = [0.0] * count
        raw_estimates = [0.0] * count
        roots = [0.0] * count
        statuses = []
        depths = result.depths.tolist()
        column = 2 if code == 0 else 3
        for r in range(count):
            status = "finite"
            if depth:
                draw = result.get_replicate(r)
                raw = draw.annual_quantile(ordinate)
                if raw <= 0:
                    status = "zero-log-depth" if code == 3 else "annual-zero-mass"
                elif raw >= draw.maximum_depth:
                    status = "replicate-ceiling"
            else:
                q = next((i for i, d in enumerate(depths) if d == ordinate), -1)
                if q >= 0:
                    raw = result.read_depth_value(r, q, column)
                else:
                    raw = float(result.get_replicate(r).copy_depth_rows([ordinate], convention)[0, column])
            raw_estimates[r] = raw
            estimates[r] = _transform(raw, code)
            if self._centered is not None:
                self._centered[r] = result.read_centered_qualification_mass(r, ordinate)
                roots[r] = sampler.scale_qualification(self._centered[r], n * math.sqrt(m))
            else:
                roots[r] = math.sqrt(m) * (estimates[r] - self._full)
            if not math.isfinite(roots[r]):
                status = "nonfinite-root" if status == "finite" else status + ";nonfinite-root"
            statuses.append(status)
        self._estimates = estimates
        self._raw_estimates = raw_estimates
        self._roots = roots
        self._statuses = tuple(statuses)
        failed = list(dict.fromkeys(s for s in statuses if s != "finite"))
        if failed:
            reasons.append("replicate-failures:" + ",".join(failed))
        if len(roots) < 2:
            reasons.append("too-few-root-replicates")
        elif all(math.isfinite(x) for x in roots) and all(x == roots[0] for x in roots):
            reasons.append("degenerate-replicate-root-law")
        self._status = "conditional-root-available-unqualified" if not reasons else ";".join(reasons)
        self._available = not reasons
        self._fingerprint = binary_hash(lambda w: w.string(ROOTS_METHOD_VERSION).string(result.fingerprint).int32(code)
                                        .double(0.0 if ordinate == 0 else float(ordinate))
                                        .string(assumptions.fingerprint))

    @classmethod
    def create(cls, result: RainfallSmallerSampleResult, statistic: str, ordinate: float,
               assumptions: RainfallRootAssumptions) -> RainfallNormalizedRoots:
        """Create roots on a fixed-depth or fixed-AEP statistic under explicit assumptions.

        Parameters
        ----------
        result : RainfallSmallerSampleResult
            The draws.
        statistic : {"intensity", "annual_aep", "depth", "log_depth"}
            The statistic (the reference member names are accepted too).
        ordinate : float
            A finite nonnegative depth, or an annual AEP in [0, 1] for the depth statistics.
        assumptions : RainfallRootAssumptions
            The declarations.

        Returns
        -------
        RainfallNormalizedRoots
            The roots.

        Raises
        ------
        TypeError
            For a missing result or assumptions.
        ValueError
            For an unknown statistic or an ordinate outside its domain.
        """
        require_not_none(result, "result")
        require_not_none(assumptions, "assumptions")
        code = _token_index(statistic, ROOT_STATISTICS, ROOT_STATISTIC_NAMES, "statistic")
        if isinstance(ordinate, bool) or not isinstance(ordinate, Real):
            raise out_of_range("ordinate")
        value = float(ordinate)
        if not math.isfinite(value) or value < 0 or (code in (2, 3) and value > 1):
            raise out_of_range("ordinate")
        return cls(result, ROOT_STATISTICS[code], value, assumptions)

    @property
    def result(self) -> RainfallSmallerSampleResult:
        """Return every original draw and the full history and physical and rate provenance."""
        return self._result

    @property
    def statistic(self) -> str:
        """Return the statistic token."""
        return ROOT_STATISTICS[self._statistic]

    @property
    def statistic_name(self) -> str:
        """Return the ``RainfallRootStatistic`` member name."""
        return ROOT_STATISTIC_NAMES[self._statistic]

    @property
    def ordinate(self) -> float:
        """Return the fixed depth (intensity, AEP) or the fixed annual AEP (depth, log depth)."""
        return self._ordinate

    @property
    def assumptions(self) -> RainfallRootAssumptions:
        """Return the limiting-law and observation assumptions."""
        return self._assumptions

    @property
    def raw_full_estimate(self) -> float:
        """Return the untransformed full estimate, zero depth included."""
        return self._raw_full

    @property
    def full_estimate(self) -> float:
        """Return ``T_n`` on the root scale (logarithmic for ``log_depth``)."""
        return self._full

    @property
    def is_available(self) -> bool:
        """Return the conditional applicability; no rainfall coverage claim is implied."""
        return self._available

    @property
    def status(self) -> str:
        """Return every global refusal reason (failed replicates are never removed)."""
        return self._status

    @property
    def replicate_statuses(self) -> tuple[str, ...]:
        """Return the per-draw finite, zero or log-zero, ceiling or nonfinite diagnostics."""
        return self._statuses

    @property
    def qualification_status(self) -> str:
        """Return the expressly conditional and unqualified scope."""
        return self.QUALIFICATION_STATUS

    @property
    def fingerprint(self) -> str:
        """Return the source, sampling, statistic, root-rule and assumption identity."""
        return self._fingerprint

    def copy_estimates(self) -> np.ndarray:
        """Return all B estimates on the root scale, NaNs kept.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self._estimates, dtype=np.float64)

    def copy_raw_estimates(self) -> np.ndarray:
        """Return all B untransformed estimates, exact zero depth kept.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self._raw_estimates, dtype=np.float64)

    def copy_roots(self) -> np.ndarray:
        """Return all B centered normalized roots, nonfinite failures kept.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self._roots, dtype=np.float64)

    def invert(self, alpha: float = 0.05) -> np.ndarray:
        """Invert the signed type-7 root quantiles through the equivalent affine sufficient-statistic law.

        The intensity uses ``C = sum_c (n K_m,c - m K_n,c) / c`` and limits
        ``(k / n) (S_n - Q_C / sqrt(m n))``, integer centering before floating scaling; the other statistics
        use ``T_n - sqrt(m / n) (Q_T - T_n)``, exponentiating last for ``log_depth``. The order reverses and
        nothing is clamped.

        Parameters
        ----------
        alpha : float, optional
            Two-sided noncoverage probability in (0, 1).

        Returns
        -------
        numpy.ndarray
            The raw ``(lower, upper)``; two NaNs for an unavailable law or nonrepresentable limits.
        """
        a = _validate_alpha(alpha)
        if not self._available:
            return np.array([DOTNET_NAN, DOTNET_NAN])
        n, m = self._result.sampler.observation_year_count, self._result.sample_year_count
        if self._centered is not None:
            low_centered = float(percentile(self._centered, a / 2))
            high_centered = float(percentile(self._centered, 1 - a / 2))
            denominator = math.sqrt(float(m) * n)
            sampler = self._result.sampler
            low = sampler.scale_qualification(self._full_mass - high_centered / denominator, n)
            high = sampler.scale_qualification(self._full_mass - low_centered / denominator, n)
        else:
            low_estimate = float(percentile(self._estimates, a / 2))
            high_estimate = float(percentile(self._estimates, 1 - a / 2))
            ratio = math.sqrt(m / float(n))
            low = self._full - ratio * (high_estimate - self._full)
            high = self._full - ratio * (low_estimate - self._full)
        if self._statistic == 3:
            low, high = _safe_exp(low), _safe_exp(high)
        if not math.isfinite(low) or not math.isfinite(high):
            return np.array([DOTNET_NAN, DOTNET_NAN])
        return np.array([low, high], dtype=np.float64)

    def interval_status(self, alpha: float = 0.05) -> str:
        """Report raw-limit domain and ceiling failures separately, keeping the raw limits unclamped.

        Parameters
        ----------
        alpha : float, optional
            Two-sided noncoverage probability.

        Returns
        -------
        str
            The interval status.
        """
        limits = self.invert(alpha)
        if not self._available:
            return self._status
        if not np.all(np.isfinite(limits)):
            return "nonrepresentable-inverted-limits"
        if limits[0] < 0 or (self._statistic == 1 and limits[1] > 1):
            return "raw-limits-outside-statistic-domain"
        if self._statistic in (2, 3) and limits[1] > self._result.sampler.original_curve.maximum_depth:
            return "raw-upper-limit-beyond-finite-catalog-support"
        return "conditional-raw-interval-unqualified"


def _safe_exp(value: float) -> float:
    """``Math.Exp``: overflow gives infinity, NaN stays NaN."""
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


class RainfallSampleSizeSelectionResult:
    """The candidate draws, adjacent diagnostics, exact ties and the selected observation-year size.

    Made by ``select``; every unsupported row stays in the ledgers.

    Parameters
    ----------
    sampler : CompleteYearRainfallSmallerSample
        The prepared sampler.
    candidates : sequence of RainfallNormalizedRoots
        Every deduplicated geometric candidate.
    rows : numpy.ndarray
        ``(k, 3)`` adjacent rows (larger m, smaller m, KS distance or NaN).
    statuses : sequence of str
        The reason of every neighbouring pair.
    ties : sequence of int
        The larger sizes attaining the exact minimum distance.
    """

    QUALIFICATION_STATUS = "unqualified-size-selection;selection-does-not-prove-root-applicability"
    """The scope: stability selection establishes neither rainfall coverage nor effective years."""

    __slots__ = ("_sampler", "_candidates", "_rows", "_statuses", "_ties", "_fingerprint")

    def __init__(self, sampler: CompleteYearRainfallSmallerSample, candidates: Sequence[RainfallNormalizedRoots],
                 rows: np.ndarray, statuses: Sequence[str], ties: Sequence[int]) -> None:
        self._sampler = sampler
        self._candidates = tuple(candidates)
        self._rows = rows
        self._statuses = tuple(statuses)
        self._ties = tuple(int(t) for t in ties)

        def write(w: BinaryHash) -> None:
            w.string(SELECTION_METHOD_VERSION).string(sampler.fingerprint).double(0.75)
            w.string("largest-exact-minimizer;original-adjacent-grid;no-filtering;no-finite-population-correction")
            w.int32(len(self._candidates))
            for candidate in self._candidates:
                w.string(candidate.fingerprint)
        self._fingerprint = binary_hash(write)

    @property
    def sampler(self) -> CompleteYearRainfallSmallerSample:
        """Return the full observation-history, physical, rate and sampling-rule provenance."""
        return self._sampler

    @property
    def candidates(self) -> tuple[RainfallNormalizedRoots, ...]:
        """Return every deduplicated geometric candidate with its draws, roots and statuses."""
        return self._candidates

    @property
    def adjacent_statuses(self) -> tuple[str, ...]:
        """Return the reason of every original neighbouring grid pair, unsupported pairs included."""
        return self._statuses

    @property
    def minimizing_sample_year_counts(self) -> tuple[int, ...]:
        """Return every larger sample size attaining the exact minimum finite adjacent distance."""
        return self._ties

    @property
    def selected_sample_year_count(self) -> int:
        """Return the largest minimizing observation-year count, or zero when no valid pair exists."""
        return max(self._ties) if self._ties else 0

    @property
    def selection_scope(self) -> str:
        """Return the declared rule scope; the without-replacement comparison is only a heuristic."""
        return ("conditional-bickel-sakov-with-replacement-rule" if self._sampler.mode_code == 0
                else "heuristic-adjacent-ks-without-replacement")

    @property
    def qualification_status(self) -> str:
        """Return the unqualified size-selection scope."""
        return self.QUALIFICATION_STATUS

    @property
    def fingerprint(self) -> str:
        """Return the source, candidate, root-law, grid and selection-rule identity."""
        return self._fingerprint

    def copy_adjacent_rows(self) -> np.ndarray:
        """Return one ``(larger m, smaller m, KS distance or NaN)`` row per original neighbour.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._rows.copy()


# -- RainfallSmallerSampleSelection --------------------------------------------------------------------

def _validate_n(n: object) -> int:
    """Refuse nonpositive original observation counts."""
    if isinstance(n, bool) or not isinstance(n, Integral):
        raise TypeError("n must be an integer.")
    if int(n) < 1:
        raise out_of_range("n")
    return int(n)


def _floor_fixed_power(n: int, numerator: int) -> int:
    """Return ``floor(n ** (numerator / 10))`` by exact integer-power comparisons after a floating seed."""
    candidate = int(math.floor(math.pow(n, numerator / 10.0)))
    target = n ** numerator
    while candidate ** 10 > target:
        candidate -= 1
    while candidate < n and (candidate + 1) ** 10 <= target:
        candidate += 1
    return candidate


def fixed_candidates(n: int) -> np.ndarray:
    """Return the deduplicated ``floor(n ** gamma)`` for gamma 0.5, 0.7, 0.9, in that order.

    Parameters
    ----------
    n : int
        Positive complete observed-year count.

    Returns
    -------
    numpy.ndarray
        The sizes (int32).

    Examples
    --------
    >>> fixed_candidates(12).tolist()
    [3, 5, 9]
    """
    count = _validate_n(n)
    sizes = list(dict.fromkeys(_floor_fixed_power(count, numerator) for numerator in (5, 7, 9)))
    return np.array(sizes, dtype=np.int32)


def geometric_candidates(n: int) -> np.ndarray:
    """Return the deduplicated descending ``ceil(0.75 ** j n)`` from n through one.

    Parameters
    ----------
    n : int
        Positive complete observed-year count.

    Returns
    -------
    numpy.ndarray
        The sizes (int32).

    Examples
    --------
    >>> geometric_candidates(12).tolist()
    [12, 9, 7, 6, 4, 3, 2, 1]
    """
    count = _validate_n(n)
    sizes: list[int] = []
    size = float(count)
    while True:
        m = int(math.ceil(size))
        if not sizes or sizes[-1] != m:
            sizes.append(m)
        if m == 1:
            break
        size *= 0.75
    return np.array(sizes, dtype=np.int32)


def _evaluate(sampler: CompleteYearRainfallSmallerSample, m: int, count: int, seed: int, statistic: str,
              ordinate: float, assumptions: RainfallRootAssumptions) -> RainfallNormalizedRoots:
    """Build one candidate from the cached unchanged physical contributions (the draws first)."""
    depths = [ordinate] if statistic in ("intensity", "annual_aep", "Intensity", "AnnualAep") else []
    return RainfallNormalizedRoots.create(sampler.run(m, count, seed, depths), statistic, ordinate, assumptions)


def evaluate_fixed_candidates(sampler: CompleteYearRainfallSmallerSample, replicate_count: int, seed: int,
                              statistic: str, ordinate: float,
                              assumptions: RainfallRootAssumptions) -> list[RainfallNormalizedRoots]:
    """Evaluate every fixed-power sensitivity candidate with the same root definition and seed.

    These candidates do not acquire a Bickel-Sakov minimizer through their fixed-power origin.

    Parameters
    ----------
    sampler : CompleteYearRainfallSmallerSample
        The prepared sampler.
    replicate_count, seed : int
        The draws per candidate and the seed.
    statistic : str
        The root statistic.
    ordinate : float
        The fixed depth or AEP.
    assumptions : RainfallRootAssumptions
        The declarations.

    Returns
    -------
    list of RainfallNormalizedRoots
        One per fixed candidate.
    """
    require_not_none(sampler, "sampler")
    return [_evaluate(sampler, int(m), replicate_count, seed, statistic, ordinate, assumptions)
            for m in fixed_candidates(sampler.observation_year_count).tolist()]


def select(sampler: CompleteYearRainfallSmallerSample, replicate_count: int, seed: int, statistic: str,
           ordinate: float, assumptions: RainfallRootAssumptions) -> RainfallSampleSizeSelectionResult:
    """Evaluate every geometric size and original adjacent pair; select the largest minimizing larger size.

    With replacement this is the Bickel-Sakov candidate rule, conditionally; on subsets the same comparison
    is explicitly a heuristic. Selection never establishes an applicable limiting law, coverage, an effective
    sample size or an equivalent record. Every original neighbouring pair stays in the ledger.

    Parameters
    ----------
    sampler : CompleteYearRainfallSmallerSample
        The prepared sampler.
    replicate_count, seed : int
        The draws per candidate and the seed (shared by every candidate).
    statistic : str
        The root statistic.
    ordinate : float
        The fixed depth or AEP.
    assumptions : RainfallRootAssumptions
        The declarations.

    Returns
    -------
    RainfallSampleSizeSelectionResult
        Every candidate, the adjacent distances and statuses, and the ties.
    """
    require_not_none(sampler, "sampler")
    require_not_none(assumptions, "assumptions")
    sizes = geometric_candidates(sampler.observation_year_count).tolist()
    candidates = [_evaluate(sampler, m, replicate_count, seed, statistic, ordinate, assumptions) for m in sizes]
    pairs = max(0, len(sizes) - 1)
    rows = np.full((pairs, 3), DOTNET_NAN, dtype=np.float64)
    statuses = []
    minimum = math.inf
    ties: list[int] = []
    for i in range(pairs):
        rows[i, 0], rows[i, 1] = sizes[i], sizes[i + 1]
        if not candidates[i].is_available or not candidates[i + 1].is_available:
            statuses.append("adjacent-root-unavailable:larger=" + candidates[i].status + ";smaller="
                            + candidates[i + 1].status)
            continue
        distance = two_sample_distance(candidates[i].copy_roots(), candidates[i + 1].copy_roots())
        rows[i, 2] = distance
        statuses.append("conditional-adjacent-comparison-unqualified")
        if distance < minimum:
            minimum = distance
            ties = [sizes[i]]
        elif distance == minimum:
            ties.append(sizes[i])
    return RainfallSampleSizeSelectionResult(sampler, candidates, rows, statuses, ties)


def two_sample_distance(first: object, second: object) -> float:
    """Return the exact two-sample ECDF sup distance (``HypothesisTests.TwoSampleKolmogorovSmirnov``).

    A distance only: no continuous-law test p-value or atom-validity conclusion is returned.

    Parameters
    ----------
    first, second : array_like
        Nonempty, entirely finite samples.

    Returns
    -------
    float
        ``max |F_a - F_b|`` over the pooled jumps.

    Raises
    ------
    ValueError
        For an empty or nonfinite sample (failed draws cannot be filtered).

    Examples
    --------
    >>> two_sample_distance([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    0.3333333333333333
    """
    require_not_none(first, "first")
    require_not_none(second, "second")
    a = sorted(np.asarray(first, dtype=np.float64).ravel().tolist())
    b = sorted(np.asarray(second, dtype=np.float64).ravel().tolist())
    if not a or not b or not all(math.isfinite(x) for x in a) or not all(math.isfinite(x) for x in b):
        raise argument_error("Both normalized-root samples must be nonempty and entirely finite; failed draws "
                             "cannot be filtered.")
    return two_sample_kolmogorov_smirnov(a, b, True)
