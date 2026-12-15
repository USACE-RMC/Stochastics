"""Seasonal storm-selection weights: the exact harmonic I-projection of a catalog's storm-date law.

A catalog mined over another climate carries the wrong storm seasonality for the basin. A smooth seasonal weight
``s(d)`` of each storm's day of year corrects it without moving any storm off its own date:

    log s(d) = sum_{k=1..K} (b_k cos k theta + c_k sin k theta),   theta = 2 pi d / period.

With ``pi_0(j)`` the baseline share of storm ``j`` among the transposed basin storms above a threshold ``z0``
(``pi_0(j) proportional to a_j u_j(z0)``, ``u_j`` the share of the storm's placements above ``z0``), the weighted
share is the exponential tilt ``pi_s(j) proportional to pi_0(j) s(d_j)``. ``fit_seasonal_selection_weights``
chooses the ``2K`` coefficients so that ``pi_s`` reproduces the observed means of ``cos k theta`` and
``sin k theta`` (the observed basin storms' dates). The fit has three equivalent readings: the minimum-KL
projection of ``pi_0`` onto the moment constraints, the maximum-likelihood score equations of the tilted family, and
the minimum of the convex dual ``log sum_j pi_0(j) exp(theta . h_j) - theta . m``, unique in the shares whenever the
observed moments lie inside the convex hull of the storms' harmonic vectors. It is solved here by Newton steps on
that dual (a minimum-norm step, so a catalog with fewer distinct dates than coefficients still converges to the
unique shares, solved through the RMC.Numerics singular value decomposition).

Every inner product is a sequential sum in index order from 0.0 (no BLAS matrix product), so the fit and the
fingerprints built on it do not depend on the installed BLAS or the vector width.

The target contains no arrival rate: the rate cancels in the share, so fitting ``s`` and then calibrating the rate
under the weighted law is one exact pass, never a fixed point. ``s`` is scale free (``StormCatalog`` normalizes it so
that ``sum a s = sum a``); the fitted coefficients carry no intercept.

That normalization keeps a counted storm rate, so the weighted law moves the rate of basin depths above a threshold.
``rate_above_threshold`` re-rates a counted or stated rate so that the seasonal law moves only the timing of the storms
above ``u`` and leaves their rate unchanged: the peaks-over-threshold rate is a property of the record, not of the season.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from stochastics._kernels.gridded import weighted_cell_sums

if TYPE_CHECKING:
    from stochastics.catalog.catalog import StormCatalog
    from stochastics.transposition.depth_table import TranspositionDepthTable

__all__ = ["NUMERICAL_FLOOR", "SeasonalSelectionFit", "fit_seasonal_selection_weights", "harmonic_features",
           "rate_above_threshold"]

NUMERICAL_FLOOR = 1e-8
"""The moment residual at which a fit whose line search can no longer decrease the dual has converged as far as binary64 can
take it (the residual of a well-posed problem stalls between 1e-12 and 1e-9 when many weights are summed). The floor is
absolute, in the harmonic moments' units (a 1e-8 moment is about 6e-7 days of the mean season): observed moments within it
of the hull of the storms' harmonic vectors are not distinguishable from moments on the hull's boundary, and return the
boundary fit (weights concentrated on the hull's face, as a target on the boundary always has); moments farther outside
still raise."""


def _products(rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Return ``out[i, v] = sum_j rows[i, j] * columns[v, j]``, each sum sequential over ``j`` from 0.0."""
    out = np.empty((rows.shape[0], columns.shape[0]), dtype=np.float64)
    weighted_cell_sums(np.ascontiguousarray(rows, dtype=np.float64), np.ascontiguousarray(columns, dtype=np.float64),
                       out)
    return out


def harmonic_features(days: Sequence[float], harmonics: int = 2, period: float = 365.0) -> np.ndarray:
    """Return the harmonic vectors ``(cos theta, sin theta, cos 2 theta, sin 2 theta, ...)`` of days of year.

    Parameters
    ----------
    days : sequence of float
        Days of year (any real values; the harmonics are periodic in ``period``).
    harmonics : int, default 2
        The number of harmonics ``K``.
    period : float, default 365.0
        The period in days.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(days), 2 K)``: per day ``cos k theta`` then ``sin k theta`` for ``k = 1..K``.

    Raises
    ------
    ValueError
        If ``harmonics`` is below 1, ``period`` is not positive finite, or a day is not finite.
    """
    if int(harmonics) != harmonics or harmonics < 1:
        raise ValueError(f"harmonics must be a positive integer; got {harmonics!r}.")
    if not (math.isfinite(period) and period > 0.0):
        raise ValueError(f"period must be a positive finite value; got {period!r}.")
    values = np.asarray(days, dtype=np.float64).reshape(-1)
    if not bool(np.all(np.isfinite(values))):
        raise ValueError("Every day of year must be finite.")
    theta = 2.0 * math.pi * values / float(period)
    columns = []
    for k in range(1, int(harmonics) + 1):
        columns.append(np.cos(k * theta))
        columns.append(np.sin(k * theta))
    return np.column_stack(columns)


@dataclass(frozen=True)
class SeasonalSelectionFit:
    """The fitted seasonal tilt: coefficients, per-storm weights, fitted shares and the moment check.

    Parameters
    ----------
    coefficients : numpy.ndarray
        ``(b_1, c_1, ..., b_K, c_K)`` of ``log s``.
    weights : numpy.ndarray
        The per-storm weights ``s(d_j)``, unnormalized (the catalog normalizes them).
    shares : numpy.ndarray
        The fitted shares ``pi_s(j)`` of the basin storms above the threshold.
    target_moments : numpy.ndarray
        The observed harmonic means.
    fitted_moments : numpy.ndarray
        The harmonic means under ``pi_s``.
    harmonics : int
        The number of harmonics ``K``.
    period : float
        The period in days.
    iterations : int
        The Newton iterations taken.
    residual : float, optional
        The largest moment residual reached: at most the tolerance, or at most ``NUMERICAL_FLOOR`` when the line search
        stalled there (no step improved the match).
    """

    coefficients: np.ndarray
    weights: np.ndarray
    shares: np.ndarray
    target_moments: np.ndarray
    fitted_moments: np.ndarray
    harmonics: int
    period: float
    iterations: int
    residual: float = math.nan

    def weight(self, days: Sequence[float]) -> np.ndarray:
        """Evaluate the fitted weight ``s(d)`` at days of year.

        Parameters
        ----------
        days : sequence of float
            Days of year.

        Returns
        -------
        numpy.ndarray
            ``exp(theta . h(d))``, one per day.
        """
        return np.exp(_products(harmonic_features(days, self.harmonics, self.period), self.coefficients[None, :])[:, 0])

    def source(self, label: str = "seasonal-harmonic") -> str:
        """Return a provenance text for ``StormCatalog.with_selection_weights`` (the coefficients in ``repr`` form).

        Parameters
        ----------
        label : str, default "seasonal-harmonic"
            A leading label (for example the fit file's fingerprint and the threshold ``z0``).

        Returns
        -------
        str
            ``"<label>;K=<K>;period=<period>;coefficients=[...]"``.
        """
        values = ",".join(repr(float(value)) for value in self.coefficients)
        return f"{label};K={self.harmonics};period={self.period!r};coefficients=[{values}]"


def _minimum_norm_step(hessian: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """Return the minimum-norm solution of ``hessian x = gradient``, singular values below 1e-13 of the largest dropped."""
    from pynumerics.linalg import SingularValueDecomposition  # noqa: PLC0415  (starts .NET only when fitting)

    decomposition = SingularValueDecomposition(hessian)
    largest = float(decomposition.w[0])
    if not largest > 0.0:
        return np.zeros(gradient.shape, dtype=np.float64)
    return np.asarray(decomposition.solve(gradient, 1e-13 * largest), dtype=np.float64).reshape(-1)


def fit_seasonal_selection_weights(storm_days: Sequence[float], baseline_mass: Sequence[float],
                                   observed_days: Sequence[float], *, observed_weights: Sequence[float] | None = None,
                                   harmonics: int = 2, period: float = 365.0, tolerance: float = 1e-12,
                                   max_iterations: int = 200) -> SeasonalSelectionFit:
    """Fit the seasonal selection weights whose tilted shares reproduce the observed harmonic moments.

    Parameters
    ----------
    storm_days : sequence of float
        Each catalog storm's day of year ``d_j`` (its own date; storms keep it).
    baseline_mass : sequence of float
        Each storm's non-negative baseline mass ``a_j u_j(z0)`` (any positive scale): its unweighted share of the
        transposed basin storms above the threshold. Storms of zero mass take no part in the fit but still receive a
        weight.
    observed_days : sequence of float
        The days of year of the observed basin storms above the same threshold.
    observed_weights : sequence of float, optional
        Non-negative weights of the observed storms (default equal).
    harmonics : int, default 2
        The number of harmonics ``K`` (``2 K`` coefficients).
    period : float, default 365.0
        The period in days.
    tolerance : float, default 1e-12
        The convergence tolerance on the largest moment residual. A fit whose line search stalls (no step decreases the dual
        any more) at a residual of at most ``NUMERICAL_FLOOR`` has converged as far as floating point allows and returns;
        ``residual`` records how close it came.
    max_iterations : int, default 200
        The Newton iteration limit.

    Returns
    -------
    SeasonalSelectionFit
        The coefficients, weights, shares and the moment check.

    Raises
    ------
    ValueError
        If the inputs are inconsistent (lengths, negative or all-zero masses or weights), or the moments are not
        reached within ``max_iterations`` (the observed moments lie outside the convex hull of the storms' harmonic
        vectors, so no finite tilt reproduces them).

    Examples
    --------
    Two winter and two summer storms, the summer storms half as likely to put the basin above the threshold; the
    observed record is two thirds summer:

    >>> fit = fit_seasonal_selection_weights([15, 15, 196, 196], [0.5, 0.5, 0.25, 0.25], [15, 196, 196])
    >>> round(float(fit.weights[2] / fit.weights[0]), 9), round(float(fit.shares[2:].sum()), 9)
    (4.0, 0.666666667)
    """
    features = harmonic_features(storm_days, harmonics, period)
    mass = np.asarray(baseline_mass, dtype=np.float64).reshape(-1)
    if mass.shape != (features.shape[0],):
        raise ValueError(f"baseline_mass must hold one mass per storm ({features.shape[0]}).")
    if not bool(np.all(np.isfinite(mass) & (mass >= 0.0))) or not float(mass.sum()) > 0.0:
        raise ValueError("baseline_mass must be finite and non-negative with a positive total.")
    observed = harmonic_features(observed_days, harmonics, period)
    if observed.shape[0] == 0:
        raise ValueError("observed_days must hold at least one storm.")
    if observed_weights is None:
        weights_observed = np.full(observed.shape[0], 1.0 / observed.shape[0])
    else:
        weights_observed = np.asarray(observed_weights, dtype=np.float64).reshape(-1)
        if weights_observed.shape != (observed.shape[0],):
            raise ValueError("observed_weights must hold one weight per observed storm.")
        total = float(weights_observed.sum())
        if not bool(np.all(np.isfinite(weights_observed) & (weights_observed >= 0.0))) or not total > 0.0:
            raise ValueError("observed_weights must be finite and non-negative with a positive total.")
        weights_observed = weights_observed / total
    target = _products(observed.T, weights_observed[None, :])[:, 0]
    active = mass > 0.0
    log_base = np.log(mass[active] / float(mass.sum()))
    h = features[active]

    def dual(theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return the dual value, the tilted shares of the active storms and the tilted moments."""
        exponent = log_base + _products(h, theta[None, :])[:, 0]
        peak = float(exponent.max())
        tilted = np.exp(exponent - peak)
        total = float(tilted.sum())
        shares = tilted / total
        return (peak + math.log(total) - float(_products(theta[None, :], target[None, :])[0, 0]), shares,
                _products(h.T, shares[None, :])[:, 0])

    theta = np.zeros(features.shape[1], dtype=np.float64)
    value, shares, moments = dual(theta)
    iterations = 0
    while float(np.max(np.abs(moments - target))) > tolerance:
        if iterations >= max_iterations:
            raise ValueError("The seasonal fit did not reach the observed moments: they lie outside (or on the "
                             "boundary of) the convex hull of the storms' harmonic vectors.")
        centered = h - moments
        hessian = _products(centered.T, (centered * shares[:, None]).T)
        step = _minimum_norm_step(hessian, target - moments)
        scale = 1.0
        stalled = False
        while True:
            candidate = theta + scale * step
            trial = dual(candidate)
            slope = float(_products((moments - target)[None, :], step[None, :])[0, 0])
            if trial[0] <= value + 1e-4 * scale * slope:
                break
            if scale < 1e-12:
                stalled = True
                break
            scale *= 0.5
        residual = float(np.max(np.abs(moments - target)))
        if residual <= NUMERICAL_FLOOR and (stalled or float(np.max(np.abs(trial[2] - target))) >= residual):
            # At the floor no Newton step improves the moment match any more (the line search stalls, or the step only
            # trades rounding): binary64's convergence. The better of the two states is kept.
            break
        theta = candidate
        value, shares, moments = trial
        iterations += 1
    all_shares = np.zeros(features.shape[0], dtype=np.float64)
    all_shares[active] = shares
    return SeasonalSelectionFit(coefficients=theta, weights=np.exp(_products(features, theta[None, :])[:, 0]),
                                shares=all_shares,
                                target_moments=target, fitted_moments=moments, harmonics=int(harmonics),
                                period=float(period), iterations=iterations,
                                residual=float(np.max(np.abs(moments - target))))


def rate_above_threshold(catalog: StormCatalog, table: TranspositionDepthTable, threshold: float) -> StormCatalog:
    """Re-rate a seasonally weighted catalog so the counted rate of basin depths above a threshold is unchanged.

    ``StormCatalog.with_selection_weights`` normalizes the weights so that ``sum a s = sum a`` and keeps the storm
    rate ``lambda``. With ``S_j(u)`` the share of storm ``j``'s placements whose depth exceeds ``u``, the weights are
    instead normalized over the mass above ``u``, ``s_u = s sum a S(u) / sum a s S(u)``, so that
    ``sum a s_u S(u) = sum a S(u)``, and the rate becomes ``lambda' = lambda sum a s_u / sum a``. The selection law is
    unchanged (it is scale free); the counted rate of pair depths above ``u``,
    ``Lambda_D(u) = lambda' sum_{D > u} q`` under the seasonal law, equals ``lambda sum_{D > u} p`` under the exposure
    law, so the seasonal law moves only the timing of the storms above ``u``.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The seasonally weighted catalog (``with_selection_weights``), whose rate is counted (``record_count``) or stated
        (``user_specified``).
    table : stochastics.transposition.depth_table.TranspositionDepthTable
        A pair table of the same storms (of the unweighted or the weighted catalog: only its pairs and depths are read).
    threshold : float
        The threshold ``u`` in the table's depth units (the study's ``storm_sampling.normalize_above_in``, by default
        its ``target_depth_in``).

    Returns
    -------
    stochastics.catalog.StormCatalog
        The catalog at ``lambda'`` (``user_specified``) with the same weights; the catalog itself when it carries no
        weights or its rate is ``calibrated`` (a calibrated rate was solved under the weighted law and needs nothing).

    Raises
    ------
    ValueError
        If the threshold is not finite, the table holds other storms, or no pair lies above the threshold.
    """
    u = float(threshold)
    if not math.isfinite(u):
        raise ValueError(f"threshold must be finite; got {threshold!r}.")
    if not catalog.has_selection_weights or catalog.arrival_rate_source == "calibrated":
        return catalog
    storms = table.catalog.storms
    if len(storms) != len(catalog.storms) or any(a is not b for a, b in zip(storms, catalog.storms, strict=True)):
        raise ValueError("The depth table holds other storms than the catalog; build it on the catalog's storms.")
    count = len(storms)
    indices = np.asarray(table.storm_indices, dtype=np.int64)
    placements = np.bincount(indices, minlength=count)
    exceeding = np.bincount(indices[np.asarray(table.depths) > u], minlength=count)
    above = np.divide(exceeding, placements, out=np.zeros(count), where=placements > 0)
    exposure = [1.0 / storm.exposure_years for storm in catalog.storms]
    weights = np.asarray(catalog.selection_weights, dtype=np.float64).tolist()
    # Sequential sums in catalog order.
    mass = math.fsum(a * x for a, x in zip(exposure, above.tolist(), strict=True))
    weighted_mass = math.fsum(a * s * x for a, s, x in zip(exposure, weights, above.tolist(), strict=True))
    if not mass > 0.0 or not weighted_mass > 0.0:
        raise ValueError(f"No pair of positive selection mass lies above the threshold {u!r}.")
    factor = mass / weighted_mass
    total = math.fsum(exposure)
    rate = catalog.operative_arrival_rate * factor * math.fsum(a * s for a, s in zip(exposure, weights, strict=True)) / total
    return catalog.with_arrival_rate(rate, "user_specified")
