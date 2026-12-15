"""Exact circular delete-year rainfall inference and the separately identified delete-one influence.

The classes ``CircularYearRainfallJackknife``, ``RainfallJackknifeDeletion``,
``RainfallJackknifeIntervals``, ``RainfallJackknifeResult`` and ``RainfallYearInfluenceResult``. The prepared physical depths are reused. Circular blocks follow
the chronological complete observed-year positions, observed empty years included and missing years excluded
(so a block may bridge a calendar gap; adjacency does not prove independent or continuously observed weather
episodes). The frozen research report recipe deletes ``d = 5`` years; ``d = 3`` and ``d = 7`` are sensitivities,
and coverage stays unqualified.

- ``CircularYearRainfallJackknife`` deletes one circular block (``delete``), runs the interval algebra on a
  common-to-rare AEP grid (``run``) or the delete-one depth influence (``influence``).
- ``RainfallJackknifeIntervals`` is the frozen algebra on its own: the mean deletion logarithm and its
  standard error, the raw limits around the full-catalog estimate, then the enforcement (running maximum of
  the standard error, then of the limits, then the physical ceiling). Unavailable rows stay unavailable with
  an explicit ``JACKKNIFE_STATUSES`` reason; no equivalent record length or coverage is claimed.

The report recipe comes from an unpublished research implementation (no public reference); its values are reproduced
from committed anchors only.

References: Quenouille, M.H. (1949), Approximate tests of correlation in time-series, Journal of the Royal
Statistical Society B 11(1), 68-84, doi:10.1111/j.2517-6161.1949.tb00023.x; Quenouille, M.H. (1956), Notes on bias
in estimation, Biometrika 43(3-4), 353-360, doi:10.1093/biomet/43.3-4.353; Tukey, J.W. (1958), Bias and confidence
in not-quite large samples (abstract), Annals of Mathematical Statistics 29(2), 614, doi:10.1214/aoms/1177706647;
Kuensch, H.R. (1989), The jackknife and the bootstrap for general stationary observations, Annals of Statistics
17(3), 1217-1241, doi:10.1214/aos/1176347265 (deleting blocks of a dependent series).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np

from stochastics._experimental import require_experimental
from stochastics._dotnet import DOTNET_NAN, BinaryHash, argument_error, out_of_range, require_not_none
from pynumerics.distributions import Normal
from stochastics.uncertainty.bootstrap import (
    CompleteYearRainfallBlocks,
    _read_only,
    binary_hash,
)
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve, ExactRainfallMeasure, add_compensated

__all__ = [
    "JACKKNIFE_STATUSES",
    "JACKKNIFE_STATUS_NAMES",
    "METHOD_VERSION",
    "CircularYearRainfallJackknife",
    "RainfallJackknifeDeletion",
    "RainfallJackknifeIntervals",
    "RainfallJackknifeResult",
    "RainfallYearInfluenceResult",
]

METHOD_VERSION = "sst-circular-year-jackknife-v1"
"""The exact circular deletion and inference algorithm identifier."""

JACKKNIFE_STATUSES = ("available", "short_record", "non_positive_full_estimate", "non_finite_full_estimate",
                      "non_positive_deletion_estimate", "non_finite_deletion_estimate", "non_finite_standard_error",
                      "non_finite_limits")
"""The availability tokens; the index is the ``RainfallJackknifeStatus`` value (the rows' status code)."""

JACKKNIFE_STATUS_NAMES = ("Available", "ShortRecord", "NonPositiveFullEstimate", "NonFiniteFullEstimate",
                          "NonPositiveDeletionEstimate", "NonFiniteDeletionEstimate", "NonFiniteStandardError",
                          "NonFiniteLimits")
"""The ``RainfallJackknifeStatus`` member names, aligned with ``JACKKNIFE_STATUSES``."""


def _validate_delete_count(delete_count: object, allow_one: bool) -> int:
    """Keep delete-one diagnostics from silently becoming an interval method (``ValidateDeleteCount``)."""
    if isinstance(delete_count, bool) or not isinstance(delete_count, Integral):
        raise TypeError(f"delete_count must be an integer; got {delete_count!r}.")
    d = int(delete_count)
    if d not in (3, 5, 7) and not (allow_one and d == 1):
        raise out_of_range("delete_count", "Intervals use d=3,5,7; delete-one is a separate influence diagnostic.")
    return d


def _validate_grid(aeps: object) -> list[float]:
    """Require an explicit nonempty strictly common-to-rare probability grid (``ValidateGrid``)."""
    require_not_none(aeps, "aeps")
    values = np.atleast_1d(np.asarray(aeps, dtype=np.float64))
    if values.ndim != 1:
        raise ValueError("aeps must be one-dimensional.")
    grid = values.tolist()
    if not grid:
        raise argument_error("Supply a nonempty common-to-rare AEP grid.", "aeps")
    for q, aep in enumerate(grid):
        if not math.isfinite(aep) or aep < 0 or aep > 1 or (q > 0 and aep >= grid[q - 1]):
            raise argument_error("AEPs must be finite, in [0,1], and strictly decreasing (common to rare).", "aeps")
    return grid


def _validate_level(level: object) -> float:
    """Refuse undefined Normal confidence configurations (``ValidateLevel``)."""
    value = float(level)
    if not math.isfinite(value) or value <= 0 or value >= 1:
        raise out_of_range("confidence_level")
    return value


def _estimate_status(estimate: float, full: bool) -> int:
    """Classify a log estimate without dropping or flooring an observation (``EstimateStatus``)."""
    if not math.isfinite(estimate):
        return 3 if full else 5
    if estimate <= 0:
        return 2 if full else 4
    return 0


class RainfallJackknifeIntervals:
    """The frozen circular delete-d log-space errors and raw and enforced pointwise rainfall limits.

    The report algebra centers the errors on the mean deletion logarithm and the limits on the
    full-catalog estimate; enforcement takes the running maximum of the standard error, then of the limits,
    then caps them at the physical ceiling. The common-to-rare grid changes the enforced estimator. This is
    numerical inference only, without an equivalent record length or climatological coverage qualification.

    Parameters
    ----------
    aeps : array_like
        Nonempty strictly decreasing finite AEP grid in [0, 1].
    full_estimates : array_like
        Full-catalog depths; nonpositive or nonfinite entries are unavailable.
    deletion_estimates : array_like
        Deletion-major ``n`` by ``Q`` depths (flat or two-dimensional), or empty when ``n <= d``.
    observation_year_count : int
        The number ``n`` of complete original observed years.
    delete_count : int
        Three, five (reference) or seven deleted years.
    maximum_depth : float
        Finite nonnegative full physical support ceiling.
    confidence_level : float, optional
        Two-sided Normal confidence level in (0, 1).

    Raises
    ------
    ValueError
        For an invalid grid, level, count or ceiling, mismatched dimensions, or a finite estimate above the
        ceiling.
    """

    __slots__ = ("_aeps", "_full", "_n", "_d", "_maximum", "_level", "_statuses", "_rows")

    def __init__(self, aeps: object, full_estimates: object, deletion_estimates: object, observation_year_count: int,
                 delete_count: int, maximum_depth: float, confidence_level: float = 0.95) -> None:
        grid = _validate_grid(aeps)
        level = _validate_level(confidence_level)
        d = _validate_delete_count(delete_count, False)
        require_not_none(full_estimates, "full_estimates")
        require_not_none(deletion_estimates, "deletion_estimates")
        if isinstance(observation_year_count, bool) or not isinstance(observation_year_count, Integral):
            raise TypeError("observation_year_count must be an integer.")
        n = int(observation_year_count)
        if n <= 0:
            raise out_of_range("observation_year_count")
        ceiling = float(maximum_depth)
        if not math.isfinite(ceiling) or ceiling < 0:
            raise out_of_range("maximum_depth")
        full = np.asarray(full_estimates, dtype=np.float64).ravel().tolist()
        deleted = np.asarray(deletion_estimates, dtype=np.float64).ravel().tolist()
        q_count = len(grid)
        m = n if n > d else 0
        if len(full) != q_count or len(deleted) != m * q_count:
            raise argument_error("Full and deletion arrays must match Q and n by Q (zero deletion rows for a short "
                                 "record).")
        if (any(math.isfinite(x) and x > ceiling for x in full)
                or any(math.isfinite(x) and x > ceiling for x in deleted)):
            raise argument_error("Finite rainfall estimates cannot exceed the declared full physical ceiling.")
        self._aeps = _read_only(np.array(grid, dtype=np.float64))
        self._full = _read_only(np.array(full, dtype=np.float64))
        self._n, self._d, self._maximum, self._level = n, d, ceiling, level
        statuses = [0] * q_count
        rows = np.full((q_count, 10), DOTNET_NAN, dtype=np.float64)
        # The lower Normal tail avoids rounding (1 + level) / 2 to one near level = 1.
        z = -float(Normal(0.0, 1.0).inverse_cdf((1 - level) / 2))
        se_maximum, lower_maximum, upper_maximum = 0.0, -math.inf, -math.inf
        for q in range(q_count):
            rows[q, 0] = grid[q]
            rows[q, 1] = full[q]
            status = 1 if m == 0 else _estimate_status(full[q], True)
            j = 0
            while status == 0 and j < m:
                status = _estimate_status(deleted[j * q_count + q], False)
                j += 1
            if status == 0:
                mean, correction = 0.0, 0.0
                for j in range(m):
                    mean, correction = add_compensated(mean, correction, math.log(deleted[j * q_count + q]) / m)
                ss, correction = 0.0, 0.0
                for j in range(m):
                    dev = math.log(deleted[j * q_count + q]) - mean
                    ss, correction = add_compensated(ss, correction, dev * dev)
                se_raw = math.sqrt(((n - d) / (float(d) * m)) * ss)
                rows[q, 2] = mean
                rows[q, 3] = se_raw
                if not math.isfinite(se_raw):
                    status = 6
                else:
                    se_maximum = max(se_maximum, se_raw)
                    rows[q, 4] = se_maximum
                    log_full = math.log(full[q])
                    raw_lower = _exp(log_full - z * se_raw)
                    raw_upper = _exp(log_full + z * se_raw)
                    rows[q, 5] = raw_lower
                    rows[q, 6] = raw_upper
                    lower = _exp(log_full - z * se_maximum)
                    upper = _exp(log_full + z * se_maximum)
                    if not (math.isfinite(raw_lower) and math.isfinite(raw_upper) and math.isfinite(lower)
                            and math.isfinite(upper)):
                        status = 7
                    else:
                        lower_maximum = max(lower_maximum, lower)
                        upper_maximum = max(upper_maximum, upper)
                        # The frozen enforcement caps both limits; capping the lower one is redundant for
                        # supported full estimates.
                        rows[q, 7] = min(lower_maximum, ceiling)
                        rows[q, 8] = min(upper_maximum, ceiling)
            statuses[q] = status
            rows[q, 9] = status
        self._statuses = tuple(statuses)
        self._rows = rows

    @property
    def aeps(self) -> np.ndarray:
        """Return the exact grid, common to rare (read-only)."""
        return self._aeps

    @property
    def full_estimates(self) -> np.ndarray:
        """Return the full-catalog depth estimates, zero and nonfinite values kept (read-only)."""
        return self._full

    @property
    def statuses(self) -> tuple[str, ...]:
        """Return the availability tokens aligned with ``aeps``."""
        return tuple(JACKKNIFE_STATUSES[s] for s in self._statuses)

    @property
    def status_codes(self) -> tuple[int, ...]:
        """Return the ``RainfallJackknifeStatus`` values aligned with ``aeps``."""
        return self._statuses

    @property
    def observation_year_count(self) -> int:
        """Return the original complete observed-year count."""
        return self._n

    @property
    def delete_count(self) -> int:
        """Return the circular deletion count."""
        return self._d

    @property
    def maximum_depth(self) -> float:
        """Return the full-catalog physical depth ceiling."""
        return self._maximum

    @property
    def confidence_level(self) -> float:
        """Return the two-sided Normal confidence level."""
        return self._level

    def copy_rows(self) -> np.ndarray:
        """Return the interval rows, one per ordinate.

        Returns
        -------
        numpy.ndarray
            ``(Q, 10)``: aep, full, mean deletion log, raw SE, enforced SE, raw lower, raw upper, enforced
            lower, enforced upper and status code.
        """
        return self._rows.copy()


def _exp(value: float) -> float:
    """``Math.Exp``: overflow gives infinity instead of raising."""
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


class CircularYearRainfallJackknife:
    """Exact circular delete-year rainfall inference and separately identified delete-one influence.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The prepared exact curve with homogeneous complete-year observation evidence.
    rate_policy : {"record_count", "scale_catalog_rate"}
        Count re-estimation or an explicitly fixed original rate multiplier.
    experimental : bool, default False
        The opt-in to this experimental method, which fails its coverage checks; it is refused without it.
    **laws
        ``count_law``, ``selection_weights``, ``record`` and ``seasonal``: each deletion's count and storm laws on its
        retained years (``stochastics.uncertainty.bootstrap.CompleteYearRainfallBlocks``).

    Raises
    ------
    ValueError
        Without ``experimental=True``, when the original observation, exposure or rate contract is ineligible, or a
        law's policy or record is missing.
    """

    METHOD_VERSION = METHOD_VERSION
    """The algorithm identifier."""

    QUALIFICATION_STATUS = "unqualified-rainfall-jackknife"
    """The unqualified rainfall-only inference status."""

    __slots__ = ("_blocks", "_fingerprint", "_experimental")

    def __init__(self, curve: ExactRainfallFrequencyCurve, rate_policy: str, *, experimental: bool = False,
                 **laws: Any) -> None:
        require_experimental("jackknife", experimental)
        self._experimental = experimental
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
        """Return the unchanged full-catalog curve, physical depths and observation provenance."""
        return self._blocks.original_curve

    @property
    def years(self) -> tuple[int, ...]:
        """Return the complete original years in chronological order, observed empty years kept."""
        return self._blocks.years

    @property
    def observation_year_count(self) -> int:
        """Return the complete observed-year count n, missing years excluded."""
        return self._blocks.observation_year_count

    @property
    def rate_policy(self) -> str:
        """Return the declared rate-policy token."""
        return self._blocks.rate_policy

    @property
    def rate_scale(self) -> float:
        """Return the fixed ``k = lambda_original / (N / n)``; calibration uncertainty is not propagated."""
        return self._blocks.rate_scale

    @property
    def fingerprint(self) -> str:
        """Return the source, history, method and rate-policy identity."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the unqualified rainfall-only inference status."""
        return self.QUALIFICATION_STATUS

    @property
    def experimental(self) -> bool:
        """Return True: the caller opted in to this experimental method (``experimental=True``)."""
        return self._experimental

    def copy_years(self) -> np.ndarray:
        """Return the original observed-year labels (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self.years, dtype=np.int32)

    def delete(self, start_index: int, delete_count: int = 5) -> RainfallJackknifeDeletion:
        """Delete one circular block while keeping the original storm windows intact.

        Parameters
        ----------
        start_index : int
            Zero-based start in the complete observed-year universe.
        delete_count : int, optional
            One for influence, or three, five (reference) or seven for interval sensitivities.

        Returns
        -------
        RainfallJackknifeDeletion
            A valid exact retained curve, zero-occurrence and all-dry curves included.

        Raises
        ------
        ValueError
            For an unsupported block or when no observed year would remain.
        """
        d = _validate_delete_count(delete_count, True)
        n = self.observation_year_count
        if d >= n:
            raise out_of_range("delete_count", "At least one complete observed year must remain.")
        if isinstance(start_index, bool) or not isinstance(start_index, Integral):
            raise TypeError("start_index must be an integer.")
        start = int(start_index)
        if start < 0 or start >= n:
            raise out_of_range("start_index")
        removed = [False] * n
        deleted = []
        for k in range(d):
            index = (start + k) % n
            removed[index] = True
            deleted.append(self.years[index])
        retained = [self.years[i] for i in range(n) if not removed[i]]
        draws, multiplicities, count, exposure, rate, measure = self._blocks.reweight(retained)
        return RainfallJackknifeDeletion(self, start, deleted, retained, multiplicities, count, exposure, rate, measure)

    def run(self, aeps: object, delete_count: int = 5, confidence_level: float = 0.95) -> RainfallJackknifeResult:
        """Compute the frozen circular deletion intervals on an explicit common-to-rare AEP grid.

        Parameters
        ----------
        aeps : array_like
            Nonempty strictly decreasing finite AEPs in [0, 1]; the grid is part of the estimator.
        delete_count : int, optional
            Three, five (the frozen reference) or seven complete years.
        confidence_level : float, optional
            Two-sided Normal confidence level strictly between zero and one.

        Returns
        -------
        RainfallJackknifeResult
            Full and deletion quantiles, original labels, retained rates and raw and enforced intervals.
        """
        d = _validate_delete_count(delete_count, False)
        grid = _validate_grid(aeps)
        level = _validate_level(confidence_level)
        return RainfallJackknifeResult(self, grid, d, level)

    def influence(self, aeps: object) -> RainfallYearInfluenceResult:
        """Compute the delete-one influence in source depth units, with no confidence interval product.

        Parameters
        ----------
        aeps : array_like
            Nonempty strictly decreasing finite AEPs in [0, 1].

        Returns
        -------
        RainfallYearInfluenceResult
            The original deleted years, full and deletion depths and the centered depth-scale influence.
        """
        return RainfallYearInfluenceResult(self, _validate_grid(aeps))

    def evaluate_deletions(self, aeps: Sequence[float], d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                         np.ndarray]:
        """Evaluate one deletion curve at a time, keeping bulk summaries (``EvaluateDeletions``).

        Parameters
        ----------
        aeps : sequence of float
            The AEP grid.
        d : int
            The deletion count.

        Returns
        -------
        tuple of numpy.ndarray
            Deleted years ``(m, d)``, retained years ``(m, n - d)`` (int32), quantiles ``(m, Q)`` and
            summaries ``(m, 6)``: retained years, storm count, exposure, rate, annual zero mass, ceiling. Under fractional
            blocks the retained years are the kept blocks' observed years, ``sum_y f_y``.
        """
        n = self.observation_year_count
        fractions = self._blocks.year_fractions
        share = None if fractions is None else dict(zip(self.years, fractions, strict=True))
        m = n if n > d else 0
        deleted = np.zeros((m, d), dtype=np.int32)
        retained = np.zeros((m, max(0, n - d)), dtype=np.int32)
        quantiles = np.zeros((m, len(aeps)), dtype=np.float64)
        summaries = np.zeros((m, 6), dtype=np.float64)
        for j in range(m):
            deletion = self.delete(j, d)
            deleted[j] = deletion.deleted_years
            retained[j] = deletion.retained_years
            quantiles[j] = deletion.quantiles(aeps)
            kept = n - d if share is None else math.fsum(share[y] for y in deletion.retained_years.tolist())
            summaries[j] = (kept, deletion.storm_count, deletion.exposure_sum, deletion.arrival_rate,
                            deletion.zero_annual_mass, deletion.maximum_depth)
        return deleted, retained, quantiles, summaries

    def result_fingerprint(self, product: str, aeps: Sequence[float], d: int, level: float) -> str:
        """Hash the method, explicit grid and deletion and interval configuration (``ResultFingerprint``).

        Parameters
        ----------
        product : str
            ``intervals`` or ``depth-influence``.
        aeps : sequence of float
            The grid.
        d : int
            The deletion count.
        level : float
            The confidence level (zero for the influence).

        Returns
        -------
        str
            The SHA-256 identity.
        """
        def write(w: BinaryHash) -> None:
            w.string(self._fingerprint).string(product).int32(d).double(level).int32(len(aeps))
            for p in aeps:
                w.double(p)
        return binary_hash(write)

    def __repr__(self) -> str:
        """Return a short description."""
        return f"CircularYearRainfallJackknife(years={self.observation_year_count}, rate_policy={self.rate_policy!r})"


class RainfallJackknifeDeletion:
    """An immutable exact retained rainfall curve of one circular deletion.

    An empty retained sample has no conditional event distribution: the event survival is reported as zero,
    the occurrence rate is zero and the annual maximum is identically zero. Deletions are made by
    ``CircularYearRainfallJackknife.delete``.

    Parameters
    ----------
    jackknife : CircularYearRainfallJackknife
        The prepared jackknife.
    start_index : int
        The circular start position.
    deleted, retained, multiplicities : sequence of int
        The removed labels in block order, the retained labels in chronological order and the zero-or-one
        counts aligned with ``jackknife.years``.
    count : int
        The retained storm count.
    exposure, rate : float
        The retained exposure sum ``N / (n - d)`` and operative rate.
    measure : ExactRainfallMeasure
        The retained measure.
    """

    __slots__ = ("_jackknife", "_start", "_deleted", "_retained", "_multiplicities", "_count", "_exposure",
                 "_rate", "_measure", "_fingerprint")

    def __init__(self, jackknife: CircularYearRainfallJackknife, start_index: int, deleted: Sequence[int],
                 retained: Sequence[int], multiplicities: Sequence[int], count: int, exposure: float, rate: float,
                 measure: ExactRainfallMeasure) -> None:
        self._jackknife = jackknife
        self._start = start_index
        self._deleted = _read_only(np.array(deleted, dtype=np.int32))
        self._retained = _read_only(np.array(retained, dtype=np.int32))
        self._multiplicities = _read_only(np.array(multiplicities, dtype=np.int32))
        self._count = int(count)
        self._exposure = float(exposure)
        self._rate = float(rate)
        self._measure = measure

        def write(w: BinaryHash) -> None:
            w.string(jackknife.fingerprint).int32(start_index).int32(len(deleted)).int32(len(retained))
            for m in multiplicities:
                w.int32(m)
        self._fingerprint = binary_hash(write)

    @property
    def jackknife(self) -> CircularYearRainfallJackknife:
        """Return the prepared jackknife and its full provenance."""
        return self._jackknife

    @property
    def start_index(self) -> int:
        """Return the circular start position in the original complete-year universe."""
        return self._start

    @property
    def deleted_years(self) -> np.ndarray:
        """Return the removed original labels in circular block order (int32, read-only)."""
        return self._deleted

    @property
    def retained_years(self) -> np.ndarray:
        """Return the retained original labels in chronological order (int32, read-only)."""
        return self._retained

    @property
    def delete_count(self) -> int:
        """Return d, the number of removed complete observed years."""
        return int(self._deleted.size)

    @property
    def retained_year_count(self) -> int:
        """Return n - d, the exposure denominator (retained observed-empty years included)."""
        return int(self._retained.size)

    def copy_deleted_years(self) -> np.ndarray:
        """Return a copy of the removed labels.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._deleted.copy()

    def copy_retained_years(self) -> np.ndarray:
        """Return a copy of the retained labels.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._retained.copy()

    def copy_year_multiplicities(self) -> np.ndarray:
        """Return a copy of the zero-or-one selection counts aligned with the original year universe.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._multiplicities.copy()

    @property
    def year_multiplicities(self) -> np.ndarray:
        """Return the multiplicities aligned with the jackknife's years (int32, read-only)."""
        return self._multiplicities

    @property
    def storm_count(self) -> int:
        """Return the storm count of the retained intact original-year groups."""
        return self._count

    @property
    def exposure_sum(self) -> float:
        """Return the retained exposure sum ``N_retained / (n - d)`` in storms per observation year."""
        return self._exposure

    @property
    def arrival_rate(self) -> float:
        """Return the operative occurrence rate in storms per year, exactly zero for empty retained samples."""
        return self._rate

    @property
    def rate_source(self) -> str:
        """Return the original catalog's rate provenance token."""
        return self._jackknife.original_curve.depth_table.catalog.arrival_rate_source

    @property
    def rate_policy(self) -> str:
        """Return the explicit rate-policy token."""
        return self._jackknife.rate_policy

    @property
    def rate_scale(self) -> float:
        """Return the fixed original operative-rate / count-rate multiplier."""
        return self._jackknife.rate_scale

    @property
    def is_empty(self) -> bool:
        """Return whether the retained sample holds no storms."""
        return self._count == 0

    @property
    def zero_annual_mass(self) -> float:
        """Return the annual probability at zero, dry placements and empty Poisson years included."""
        return self._measure.zero_annual_mass

    @property
    def support_depths(self) -> np.ndarray:
        """Return the retained positive-mass depth support, ascending."""
        return self._measure.support_depths

    @property
    def maximum_depth(self) -> float:
        """Return the selected finite ceiling, or zero for empty retained samples."""
        return self._measure.maximum_depth

    @property
    def fingerprint(self) -> str:
        """Return the source, policy and deletion identity, the block position and retained exposure included."""
        return self._fingerprint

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
        """Return the annual exceedance; inclusive zero equals one even for empty retained samples.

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
            Zero or a support depth.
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


class RainfallJackknifeResult:
    """The immutable exact circular jackknife audit arrays and raw and enforced rainfall intervals.

    Made by ``CircularYearRainfallJackknife.run``: the deletion curves on full support, then the separately
    testable frozen algebra (``RainfallJackknifeIntervals``).

    Parameters
    ----------
    jackknife : CircularYearRainfallJackknife
        The prepared jackknife.
    aeps : sequence of float
        The validated common-to-rare grid.
    d : int
        The deletion count.
    level : float
        The confidence level.
    """

    __slots__ = ("_jackknife", "_aeps", "_d", "_level", "_deleted", "_retained", "_quantiles", "_summaries",
                 "_intervals", "_fingerprint")

    def __init__(self, jackknife: CircularYearRainfallJackknife, aeps: Sequence[float], d: int, level: float) -> None:
        self._jackknife = jackknife
        self._aeps = _read_only(np.array(aeps, dtype=np.float64))
        self._d = d
        self._level = level
        self._deleted, self._retained, self._quantiles, self._summaries = jackknife.evaluate_deletions(aeps, d)
        curve = jackknife.original_curve
        self._intervals = RainfallJackknifeIntervals(aeps, curve.quantiles(aeps), self._quantiles,
                                                     jackknife.observation_year_count, d, curve.maximum_depth, level)
        self._fingerprint = jackknife.result_fingerprint("intervals", aeps, d, level)

    @property
    def jackknife(self) -> CircularYearRainfallJackknife:
        """Return the source physical, observation and rate provenance and preparation."""
        return self._jackknife

    @property
    def delete_count(self) -> int:
        """Return the deleted observed-year count d."""
        return self._d

    @property
    def deletion_count(self) -> int:
        """Return n circular states, or zero when the original record is too short."""
        return int(self._summaries.shape[0])

    @property
    def confidence_level(self) -> float:
        """Return the requested two-sided confidence level."""
        return self._level

    @property
    def aeps(self) -> np.ndarray:
        """Return the explicit common-to-rare estimator grid (read-only)."""
        return self._aeps

    @property
    def intervals(self) -> RainfallJackknifeIntervals:
        """Return the full estimates and raw and enforced uncertainty with explicit unavailable reasons."""
        return self._intervals

    @property
    def fingerprint(self) -> str:
        """Return the source, method, deletion, grid and level identity."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the unqualified rainfall-only interval status."""
        return self._jackknife.qualification_status

    def copy_deleted_year_rows(self) -> np.ndarray:
        """Return the deletion-major circularly removed labels, ``(n, d)`` int32.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._deleted.copy()

    def copy_retained_year_rows(self) -> np.ndarray:
        """Return the deletion-major retained labels in chronological order, ``(n, n - d)`` int32.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._retained.copy()

    def copy_deletion_quantile_rows(self) -> np.ndarray:
        """Return the exact deletion-major annual quantiles, ``(n, Q)``, zeros kept.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._quantiles.copy()

    def copy_deletion_summary_rows(self) -> np.ndarray:
        """Return ``(retained years, storm count, exposure sum, rate, annual zero mass, ceiling)`` per state.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._summaries.copy()


class RainfallYearInfluenceResult:
    """The delete-one rainfall influence in depth units, explicitly separate from interval estimation.

    The frozen influence is ``(n - 1)`` times the mean deletion depth minus that deletion's depth. Zero depths
    are valid (no logarithm is taken). This product has no confidence limits and no equivalent record length.
    Made by ``CircularYearRainfallJackknife.influence``.

    Parameters
    ----------
    jackknife : CircularYearRainfallJackknife
        The prepared jackknife.
    aeps : sequence of float
        The validated common-to-rare grid.
    """

    QUALIFICATION_STATUS = "rainfall-influence-diagnostic"
    """The diagnostic-only interpretation, without intervals or equivalent records."""

    __slots__ = ("_jackknife", "_aeps", "_full", "_deleted", "_quantiles", "_influence", "_statuses", "_fingerprint")

    def __init__(self, jackknife: CircularYearRainfallJackknife, aeps: Sequence[float]) -> None:
        self._jackknife = jackknife
        self._aeps = _read_only(np.array(aeps, dtype=np.float64))
        self._full = _read_only(jackknife.original_curve.quantiles(aeps))
        deleted, _, quantiles, _ = jackknife.evaluate_deletions(aeps, 1)
        self._deleted = deleted.reshape(-1)
        self._quantiles = quantiles
        q_count = len(aeps)
        m = int(self._deleted.size)
        influence = np.full(quantiles.shape, DOTNET_NAN, dtype=np.float64)
        values = quantiles.tolist()
        full = self._full.tolist()
        statuses = [0] * q_count
        for q in range(q_count):
            if m == 0:
                statuses[q] = 1
                continue
            if not math.isfinite(full[q]):
                statuses[q] = 3
                continue
            mean, correction = 0.0, 0.0
            for j in range(m):
                if not math.isfinite(values[j][q]):
                    statuses[q] = 5
                    break
                mean, correction = add_compensated(mean, correction, values[j][q] / m)
            if statuses[q] != 0:
                continue
            for j in range(m):
                influence[j, q] = (m - 1) * (mean - values[j][q])
        self._influence = influence
        self._statuses = tuple(statuses)
        self._fingerprint = jackknife.result_fingerprint("depth-influence", aeps, 1, 0.0)

    @property
    def jackknife(self) -> CircularYearRainfallJackknife:
        """Return the original preparation and its complete source and rate provenance."""
        return self._jackknife

    @property
    def aeps(self) -> np.ndarray:
        """Return the explicit common-to-rare AEP grid (read-only)."""
        return self._aeps

    @property
    def full_estimates(self) -> np.ndarray:
        """Return the full-catalog exact annual depths (read-only)."""
        return self._full

    @property
    def statuses(self) -> tuple[str, ...]:
        """Return the depth-scale influence availability tokens by ordinate; zero depths are valid."""
        return tuple(JACKKNIFE_STATUSES[s] for s in self._statuses)

    @property
    def deletion_count(self) -> int:
        """Return n deletion states, or zero when only one observed year exists."""
        return int(self._deleted.size)

    @property
    def fingerprint(self) -> str:
        """Return the original-source and grid identity of this diagnostic."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the diagnostic-only interpretation."""
        return self.QUALIFICATION_STATUS

    def copy_deleted_years(self) -> np.ndarray:
        """Return one original removed year label per state (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._deleted.copy()

    def copy_deletion_quantile_rows(self) -> np.ndarray:
        """Return the deletion-major ``(n, Q)`` exact depths.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._quantiles.copy()

    def copy_influence_rows(self) -> np.ndarray:
        """Return the deletion-major ``(n, Q)`` centered influence in depth units.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._influence.copy()

    def copy_full_estimates(self) -> np.ndarray:
        """Return a copy of the full-catalog depths.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return self._full.copy()

    def copy_status_codes(self) -> np.ndarray:
        """Return the per-ordinate ``RainfallJackknifeStatus`` codes (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self._statuses, dtype=np.int32)
