"""The seasonal-gradient kernel window of the initial-condition resampler (Proposal A).

``add_initial_conditions(..., mode="seasonal-kernel")`` (the default) draws each event's resampled date D' from an
Epanechnikov kernel in day of year around the storm date D, with a half-width w(d) derived from the state record's
own seasonality (``docs/technical-reference/initial-condition-window.md``). ``derive_seasonal_kernel_window`` computes w(d) once per study:

1. **Wetness indices.** Every state-record column belongs to one group: ``deficit`` (``InitialDeficit``, a
   sub-basin's, or ``InitialDeficit[{hru-guid}]``, a hydrologic response unit's), ``baseflow``
   (``InitialDischarge``) or ``pool`` (kind ``record``). The window is set by the ``deficit`` and
   ``baseflow`` indices (``DEFAULT_GROUPS``); pools take no part in it (``groups=`` adds the pool index, as a
   sensitivity). A reservoir pool is persistent over months, so the width of a window of a few weeks barely changes
   the pool law it pools, and the pool rides along on the event's one resampled date with every other state. Each
   column of a window group is replaced by its **normal
   scores** over the record's complete days, z = Phi^-1(r / (n + 1)) with r the average-tie rank among the n complete
   days (Phi^-1 = RMC.Numerics ``Normal.StandardZ``); a group's index is the weighted mean of its columns' scores
   (deficits negated, so wet is positive). Ranking over the whole record (not per day of year) keeps the seasonal
   mean that the rule measures, and makes the index invariant to each column's units and to any strictly increasing
   transform of it. A column ``NaN`` throughout is left out; a group with no column has no index.
2. **Seasonal moments.** For each index, the per-day-of-year mean and interannual variance (ddof 1) over the record
   years, on the leap-free 365-day circle (29 February counts as 28 February, ``chains.season.day_of_year``), are
   fitted by periodic harmonic series: K = 4 harmonics for the mean (``harmonics=``) and K = 2 for the variance
   (``variance_harmonics=``; the run script reports a mean K of 5 and 6 and a variance K of 4 as sensitivities).
   The variance fit is shorter because its second derivative enters the rule: harmonic j's curvature carries a
   factor j^2 omega^2, so a fourth variance harmonic amplifies the sampling noise of the per-day variances (relative
   standard error sqrt(2 / (n - 1)), about 26 % over 30 years) sixteen times against the first, and a stationary
   record would show a spurious seasonal curvature. On 365 equally spaced points the harmonics are orthogonal, so the
   least-squares coefficients are the exact discrete Fourier sums (exactly rounded sums, ``math.fsum``).
3. **The rule.** A uniform window of half-width w pools days whose index law has mean m(d + x) and variance
   v(d + x), x uniform on [-w, w]; the pooled (mixture) variance is E_x[v(d + x)] + Var_x[m(d + x)], which exceeds
   the target day's v(d) by (w^2 / 3) (m'(d)^2 + v''(d) / 2) + O(w^4) (v''/2 = s s'' + s'^2). Counting the
   curvature term by its magnitude (the deliberate conservative choice: where the spread narrows, v'' < 0 would
   lower the pooled variance and could cancel a moving mean, so the signed form would widen the window exactly
   where two seasonal changes meet; the magnitude bounds the distortion of either sign) and holding the change below
   epsilon v(d) gives w_k(d) = sqrt(3 epsilon) / G_k(d) with the effective gradient
   G(d) = sqrt(m'(d)^2 / v(d) + |v''(d)| / (2 v(d))) (standard deviations per day; G = |m'| / s for a constant
   spread, the rule of the review). The half-width is w(d) = clamp(min_k w_k(d), w_min, w_max) (the fastest-changing
   group sets it; G = 0 gives w_max; a fitted variance that is not positive gives w_min), smoothed by a centred
   circular running mean over ``smoothing_days`` days and rounded to 0.001 day.
4. **The kernel.** An Epanechnikov kernel K(x) = 3/4 (1 - (x/h)^2) / h on [-h, h] has variance h^2 / 5 and a uniform
   window on [-w, w] w^2 / 3, so the two give the same seasonal distortion at h = w sqrt(5/3) (about 1.29 w); the
   kernel puts less weight at the window edge, where the distortion is largest. The continuous day offset X is
   rounded to the nearest day: offset k has probability F((k + 1/2) / h) - F((k - 1/2) / h), with F the
   Epanechnikov CDF on [-1, 1]. F(t) is the Beta(2, 2) CDF at (t + 1) / 2 (the Epanechnikov kernel is a Beta(2, 2)
   on [-1, 1]), evaluated by RMC.Numerics ``Beta.CDF``: exact, where the tabulated CDF of Numerics
   ``KernelDensity`` is a 1000-bin midpoint table.

The window carries a fingerprint of its inputs (the state record's fingerprint, epsilon, the two harmonic counts,
the window groups, the bounds, the smoothing, the column weights and the stated source of the weights), recorded with
the w(d) table in the recipe's
``configuration.event_dependence.window`` (contracts Section 30.11), so a replay is reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics._normal_scores import normal_scores as _normal_scores
from stochastics.chains.season import TICKS_PER_DAY, day_of_year
from stochastics.records.states import StateColumn, StateRecord

__all__ = ["BANDWIDTH_FACTOR", "DAYS", "DEFAULT_GROUPS", "DEFAULT_HARMONICS", "DEFAULT_VARIANCE_HARMONICS",
           "INDEX_GROUPS", "SEASONAL_KERNEL",
           "SENSITIVITY_HARMONICS", "WINDOW_FORMAT", "HarmonicFit", "SeasonalKernelWindow", "column_group", "day_keys",
           "day_statistics", "derive_seasonal_kernel_window", "epanechnikov_offset_probabilities", "fit_harmonics",
           "gradient_half_widths", "kernel_candidates", "normal_scores", "ticks_to_day_numbers", "wetness_indices"]

SEASONAL_KERNEL = "seasonal-kernel"
"""The mode and window kind name."""

WINDOW_FORMAT = "stochastics.ic-window/1.2"
"""The identifier hashed into the window fingerprint.

1.1: the variance-curvature rule, fixed K, the weights' source; 1.2: a separate variance harmonic count (default 2)
and the window groups (default deficit and baseflow; pools left out).
"""

DAYS = 365
"""Days on the leap-free circle."""

BANDWIDTH_FACTOR = math.sqrt(5.0 / 3.0)
"""h / w: the Epanechnikov bandwidth with the variance of a uniform window of half-width w."""

INDEX_GROUPS = ("deficit", "baseflow", "pool")
"""The state groups that each give one wetness index."""

DEFAULT_GROUPS = ("deficit", "baseflow")
"""The groups whose indices set the window by default (pools ride along on the shared date)."""

DEFAULT_HARMONICS = 4
"""The harmonic count of the seasonal mean fit."""

DEFAULT_VARIANCE_HARMONICS = 2
"""The harmonic count of the seasonal interannual-variance fit."""

SENSITIVITY_HARMONICS = (5, 6)
"""The mean harmonic counts reported beside the default as sensitivities."""

_RESOLUTION = 1e-3


def column_group(column: StateColumn) -> str | None:
    """Return the wetness group of a state-record column.

    Parameters
    ----------
    column : stochastics.records.states.StateColumn
        The column.

    Returns
    -------
    str or None
        ``"deficit"`` (``InitialDeficit``, a sub-basin's, or ``InitialDeficit[{hru-guid}]``, a hydrologic response
        unit's), ``"baseflow"`` (``InitialDischarge``), ``"pool"`` (kind ``record``), or None for another
        initial-condition parameter (left out of every index).
    """
    if column.kind == "record":
        return "pool"
    # A unit's state carries its unit in brackets (hru_state_parameter); its deficit joins the deficit index.
    stem = column.parameter.split("[", 1)[0] if column.parameter.startswith("InitialDeficit[") else column.parameter
    return {"InitialDeficit": "deficit", "InitialDischarge": "baseflow"}.get(stem)


def day_keys(ticks: object) -> np.ndarray:
    """Return the leap-free day-of-year key (0 to 364) of .NET ticks; 29 February has the key of 28 February.

    Parameters
    ----------
    ticks : array_like of int
        .NET ticks.

    Returns
    -------
    numpy.ndarray
        ``int64`` keys.
    """
    return day_of_year(np.asarray(ticks, dtype=np.int64)) - 1


def normal_scores(values: object) -> np.ndarray:
    """Return the normal scores of a series: Phi^-1(r / (n + 1)) of each finite value's average-tie rank r.

    Parameters
    ----------
    values : array_like of float
        The series; ``NaN`` entries are not ranked and stay ``NaN``.

    Returns
    -------
    numpy.ndarray
        The scores (RMC.Numerics ``Normal.StandardZ``), invariant to any strictly increasing transform of the values.
        An array of more than one dimension is ranked as one series, in C order.
    """
    x = np.asarray(values, dtype=np.float64)
    return _normal_scores(x.reshape(-1), ties="average").reshape(x.shape)


def _check_groups(groups: object) -> tuple[str, ...]:
    """Return the groups as a tuple in ``INDEX_GROUPS`` order, checked."""
    if isinstance(groups, str):
        groups = (groups,)
    chosen = tuple(groups)
    unknown = sorted(set(chosen) - set(INDEX_GROUPS))
    if not chosen or unknown:
        raise ValueError(f"groups must name at least one of {INDEX_GROUPS}; got {chosen!r}.")
    return tuple(group for group in INDEX_GROUPS if group in chosen)


def _weights_document(record: StateRecord, weights: Mapping[str, float] | None,
                      groups: tuple[str, ...] = INDEX_GROUPS) -> dict[str, float]:
    """Return the weight of every column of the groups (1 unless given), checked."""
    known = {column.name for column in record.columns}
    supplied = dict(weights or {})
    unknown = sorted(set(supplied) - known)
    if unknown:
        raise ValueError(f"weights name columns the record does not hold: {unknown[:5]}.")
    outside = sorted(column.name for column in record.columns if column.name in supplied
                     and column_group(column) is not None and column_group(column) not in groups)
    if outside:
        raise ValueError(f"weights name columns outside the window's groups {groups}: {outside[:5]} (pass groups= "
                         "to include their group).")
    out = {}
    for column in record.columns:
        if column_group(column) not in groups:
            continue
        value = float(supplied.get(column.name, 1.0))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"The weight of {column.name!r} must be finite and positive; got {value!r}.")
        out[column.name] = value
    return out


def wetness_indices(record: StateRecord, weights: Mapping[str, float] | None = None,
                    groups: object = INDEX_GROUPS) -> dict[str, np.ndarray]:
    """Return the normal-score wetness index of each state group on every record day.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    weights : Mapping of str to float, optional
        A positive weight per column name (for example the sub-basin area of a deficit); 1 by default.
    groups : sequence of str, default every group
        The groups to index (``INDEX_GROUPS`` names).

    Returns
    -------
    dict of str to numpy.ndarray
        ``{group: index}`` for every chosen group holding a column with a finite value; the index is ``NaN`` on the
        days that are not complete (``StateRecord.complete_days``).

    Raises
    ------
    ValueError
        If a weight names an unknown column or a column outside the groups, a weight is not finite and positive, or
        a group is unknown.
    """
    chosen = _check_groups(groups)
    weight = _weights_document(record, weights, chosen)
    complete = record.complete_days()
    sums: dict[str, np.ndarray] = {}
    totals: dict[str, float] = {}
    for column in record.columns:
        group = column_group(column)
        values = np.asarray(record.values(column.name), dtype=np.float64)
        if group not in chosen or not np.isfinite(values).any():
            continue
        series = np.where(complete, values, np.nan)
        scores = normal_scores(series)
        if group == "deficit":
            scores = -scores
        if group not in sums:
            sums[group] = np.zeros(values.size)
            totals[group] = 0.0
        sums[group] = sums[group] + weight[column.name] * scores
        totals[group] += weight[column.name]
    return {group: sums[group] / totals[group] for group in INDEX_GROUPS if group in sums}


def day_statistics(index: object, keys: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the per-day-of-year mean, interannual variance (ddof 1) and count of an index.

    Parameters
    ----------
    index : array_like of float
        The index on every record day (``NaN`` days are left out).
    keys : array_like of int
        The day-of-year key (0 to 364) of every record day.

    Returns
    -------
    tuple of numpy.ndarray
        ``(means, variances, counts)``, each of length 365.

    Raises
    ------
    ValueError
        If a key holds fewer than two finite values.
    """
    x = np.asarray(index, dtype=np.float64)
    k = np.asarray(keys, dtype=np.int64)
    means, variances, counts = np.empty(DAYS), np.empty(DAYS), np.zeros(DAYS, dtype=np.int64)
    finite = np.isfinite(x)
    order = np.argsort(k[finite], kind="stable")
    values, sorted_keys = x[finite][order], k[finite][order]
    bounds = np.searchsorted(sorted_keys, np.arange(DAYS + 1))
    for day in range(DAYS):
        sample = values[bounds[day]:bounds[day + 1]]
        if sample.size < 2:
            raise ValueError(f"Day-of-year key {day} holds {sample.size} complete values; two are needed.")
        mean = math.fsum(sample.tolist()) / sample.size
        means[day] = mean
        variances[day] = math.fsum(((sample - mean) ** 2).tolist()) / (sample.size - 1)
        counts[day] = sample.size
    return means, variances, counts


@dataclass(frozen=True)
class HarmonicFit:
    """A periodic harmonic series on the 365-day circle: a_0 + sum_j a_j cos(j phi) + b_j sin(j phi).

    Parameters
    ----------
    cosines : numpy.ndarray
        The cosine coefficients a_0, a_1, ..., a_K.
    sines : numpy.ndarray
        The sine coefficients 0, b_1, ..., b_K.

    Notes
    -----
    phi = 2 pi d / 365 for day d (0 = 1 January).
    """

    cosines: np.ndarray
    sines: np.ndarray

    @property
    def harmonics(self) -> int:
        """K, the number of harmonics."""
        return self.cosines.size - 1

    def _basis(self, day: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the angular frequencies and the cosine and sine basis at the days."""
        d = np.asarray(day, dtype=np.float64)
        j = np.arange(self.harmonics + 1, dtype=np.float64)
        omega = 2.0 * math.pi * j / DAYS
        phase = np.multiply.outer(d, omega)
        return omega, np.cos(phase), np.sin(phase)

    def value(self, day: object) -> np.ndarray:
        """Return the series at the days.

        Parameters
        ----------
        day : array_like of float
            Days on the circle.

        Returns
        -------
        numpy.ndarray
            The values.
        """
        _, cos, sin = self._basis(day)
        return _row_sums(cos * self.cosines + sin * self.sines)

    def derivative(self, day: object) -> np.ndarray:
        """Return the derivative with respect to the day.

        Parameters
        ----------
        day : array_like of float
            Days on the circle.

        Returns
        -------
        numpy.ndarray
            The derivative of the series with respect to the day, per day.
        """
        omega, cos, sin = self._basis(day)
        return _row_sums(omega * (self.sines * cos - self.cosines * sin))

    def second_derivative(self, day: object) -> np.ndarray:
        """Return the second derivative with respect to the day.

        Parameters
        ----------
        day : array_like of float
            Days on the circle.

        Returns
        -------
        numpy.ndarray
            The second derivative of the series, per day squared.
        """
        omega, cos, sin = self._basis(day)
        return _row_sums(-(omega * omega) * (self.cosines * cos + self.sines * sin))


def _row_sums(terms: np.ndarray) -> np.ndarray:
    """Return the exactly rounded sum of each row (the last axis)."""
    flat = np.atleast_2d(terms)
    out = np.array([math.fsum(row.tolist()) for row in flat])
    return out.reshape(terms.shape[:-1])


def fit_harmonics(day_values: object, harmonics: int) -> HarmonicFit:
    """Return the least-squares harmonic series of 365 per-day values.

    Parameters
    ----------
    day_values : array_like of float
        One value per day of the circle.
    harmonics : int
        K, 0 to 182.

    Returns
    -------
    HarmonicFit
        The series a_0 = mean, a_j = (2/365) sum_d y_d cos(j phi_d), b_j = (2/365) sum_d y_d sin(j phi_d): on 365
        equally spaced points these orthogonal projections are the least-squares solution.

    Raises
    ------
    ValueError
        If the values are not 365 finite numbers or K is out of range.
    """
    y = np.asarray(day_values, dtype=np.float64)
    if y.shape != (DAYS,) or not np.isfinite(y).all():
        raise ValueError("day_values must hold 365 finite values.")
    if isinstance(harmonics, bool) or not isinstance(harmonics, (int, np.integer)) or not 0 <= harmonics <= 182:
        raise ValueError(f"harmonics must lie in [0, 182]; got {harmonics!r}.")
    k = int(harmonics)
    phase = 2.0 * math.pi * np.arange(DAYS, dtype=np.float64) / DAYS
    cosines, sines = np.zeros(k + 1), np.zeros(k + 1)
    cosines[0] = math.fsum(y.tolist()) / DAYS
    for j in range(1, k + 1):
        cosines[j] = 2.0 * math.fsum((y * np.cos(j * phase)).tolist()) / DAYS
        sines[j] = 2.0 * math.fsum((y * np.sin(j * phase)).tolist()) / DAYS
    return HarmonicFit(cosines, sines)


def gradient_half_widths(means: object, variances: object, *, epsilon: float, mean_harmonics: int,
                         variance_harmonics: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the unclamped half-width sqrt(3 epsilon) / G(d) and the effective seasonal gradient G(d) of one index.

    Parameters
    ----------
    means, variances : array_like of float
        The per-day mean and interannual variance (365 values each).
    epsilon : float
        The tolerated variance-inflation fraction, positive.
    mean_harmonics, variance_harmonics : int
        The harmonic counts of the two fits.

    Returns
    -------
    tuple of numpy.ndarray
        ``(w, G)``, G(d) = sqrt(m'^2 / v + |v''| / (2 v)) with m and v the fitted mean and variance (the second-order
        variance change of a uniform window of half-width w is (w^2 / 3) (m'^2 + v'' / 2)): w is ``inf`` where G = 0
        and 0 where the fitted variance is not positive (G = ``inf``).
    """
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError(f"epsilon must be finite and positive; got {epsilon!r}.")
    days = np.arange(DAYS, dtype=np.float64)
    slope = fit_harmonics(means, mean_harmonics).derivative(days)
    variance_fit = fit_harmonics(variances, variance_harmonics)
    variance = variance_fit.value(days)
    curvature = np.abs(variance_fit.second_derivative(days))
    positive = variance > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.where(positive, variance, 1.0)
        g = np.where(positive, np.sqrt(slope * slope / safe + curvature / (2.0 * safe)), np.inf)
        w = np.where(g > 0.0, math.sqrt(3.0 * epsilon) / g, np.inf)
    return w, g


def _circular_mean(values: np.ndarray, days: int) -> np.ndarray:
    """Return the centred circular running mean over ``days`` days (odd; 1 = unchanged)."""
    if days <= 1:
        return values.copy()
    half = days // 2
    out = np.empty(DAYS)
    for d in range(DAYS):
        out[d] = math.fsum(values[(np.arange(d - half, d + half + 1)) % DAYS].tolist()) / (2 * half + 1)
    return out


def epanechnikov_offset_probabilities(bandwidths: object) -> np.ndarray:
    """Return P(round(X) = k) for X ~ Epanechnikov(h), k = 0, 1, ..., per bandwidth.

    Parameters
    ----------
    bandwidths : array_like of float
        The bandwidth h per row, positive, in days.

    Returns
    -------
    numpy.ndarray
        ``(rows, K + 1)``, K the largest offset with a positive probability over the rows: column k holds
        F((k + 1/2) / h) - F((k - 1/2) / h) (offset -k has the same probability), F the Epanechnikov CDF on [-1, 1]
        evaluated as the RMC.Numerics Beta(2, 2) CDF at (t + 1) / 2 (one array call). A row sums to one over
        k = -K..K.
    """
    from pynumerics.distributions import Beta  # noqa: PLC0415  (starts .NET on first use)

    h = np.atleast_1d(np.asarray(bandwidths, dtype=np.float64))
    if not np.isfinite(h).all() or np.any(h <= 0.0):
        raise ValueError("bandwidths must be finite and positive.")
    top = int(np.max(np.ceil(h + 0.5))) - 1
    edges = (np.arange(top + 2, dtype=np.float64) - 0.5)[None, :] / h[:, None]  # (k - 1/2) / h, k = 0..K+1
    clipped = np.clip(edges, -1.0, 1.0)
    cdf = np.asarray(Beta(2.0, 2.0).cdf(((clipped + 1.0) / 2.0).ravel()), dtype=np.float64)
    cdf = cdf.reshape(clipped.shape)
    return cdf[:, 1:] - cdf[:, :-1]


@dataclass(frozen=True)
class SeasonalKernelWindow:
    """The derived seasonal-gradient window: w(d) for every day of the circle and its provenance.

    Build one with ``derive_seasonal_kernel_window`` (or ``from_document``) rather than the constructor.

    Parameters
    ----------
    half_widths : numpy.ndarray
        The half-widths w(d), days, 365 values in [w_min, w_max].
    record_fingerprint : str
        The fingerprint of the state record it was derived from.
    epsilon, w_min, w_max : float
        The rule's settings.
    smoothing_days : int
        The circular running-mean length.
    harmonic_setting : int
        The harmonic count K of the mean fits.
    harmonics : dict
        ``{group: {"mean": K, "variance": K}}`` as used.
    weights : dict
        The column weights used.
    weights_source : str
        The stated source of the weights (empty when none is given).
    variance_harmonic_setting : int
        The harmonic count K of the variance fits.
    groups : tuple of str
        The groups whose indices set the window.
    raw_half_widths : dict
        ``{group: unclamped w_k(d)}`` (diagnostics, not hashed).
    governing : tuple of str
        Per day, the group of smallest unclamped half-width (diagnostics, not hashed).
    """

    half_widths: np.ndarray
    record_fingerprint: str
    epsilon: float
    w_min: float
    w_max: float
    smoothing_days: int
    harmonic_setting: int
    harmonics: dict[str, dict[str, int]]
    weights: dict[str, float]
    weights_source: str = ""
    variance_harmonic_setting: int = DEFAULT_VARIANCE_HARMONICS
    groups: tuple[str, ...] = DEFAULT_GROUPS
    raw_half_widths: dict[str, np.ndarray] = field(default_factory=dict, compare=False, repr=False)
    governing: tuple[str, ...] = field(default=(), compare=False, repr=False)

    @property
    def bandwidths(self) -> np.ndarray:
        """The Epanechnikov bandwidths h(d) = sqrt(5/3) w(d), days."""
        return BANDWIDTH_FACTOR * self.half_widths

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of the canonical JSON of the window's inputs.

        The inputs are ``WINDOW_FORMAT``, the record fingerprint, epsilon, the bounds, the smoothing, the mean and
        variance harmonic counts, the window groups, the weights (shortest round-trip text) and the weights' source.
        """
        document = {"format": WINDOW_FORMAT, "record_fingerprint": self.record_fingerprint,
                    "epsilon": repr(float(self.epsilon)), "w_min": repr(float(self.w_min)),
                    "w_max": repr(float(self.w_max)), "smoothing_days": int(self.smoothing_days),
                    "harmonics": int(self.harmonic_setting),
                    "variance_harmonics": int(self.variance_harmonic_setting), "groups": list(self.groups),
                    "weights": [[name, repr(float(value))] for name, value in sorted(self.weights.items())],
                    "weights_source": self.weights_source}
        text = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(text.encode("ascii")).hexdigest()

    def offset_probabilities(self) -> np.ndarray:
        """Return the per-day offset probability table ``(365, K + 1)`` (``epanechnikov_offset_probabilities``).

        Returns
        -------
        numpy.ndarray
            Row d: the probability of a resampled day-of-year offset of +/-k from day d.
        """
        cache = self.__dict__.get("_table")
        if cache is None:
            cache = epanechnikov_offset_probabilities(self.bandwidths)
            cache.setflags(write=False)
            object.__setattr__(self, "_table", cache)
        return cache

    def to_document(self) -> dict[str, Any]:
        """Return the ``configuration.event_dependence.window`` block (contracts Section 30.11).

        Returns
        -------
        dict
            The window kind, kernel, settings, harmonic counts, groups, the 365 half-widths (days) and the
            fingerprint.
        """
        return {"kind": SEASONAL_KERNEL, "format": WINDOW_FORMAT, "kernel": "epanechnikov", "bandwidth_factor": BANDWIDTH_FACTOR,
                "epsilon": float(self.epsilon), "w_min": float(self.w_min), "w_max": float(self.w_max),
                "smoothing_days": int(self.smoothing_days), "harmonic_setting": int(self.harmonic_setting),
                "variance_harmonic_setting": int(self.variance_harmonic_setting), "groups": list(self.groups),
                "harmonics": {group: dict(value) for group, value in self.harmonics.items()},
                "record_fingerprint": self.record_fingerprint,
                "weights_sha256": hashlib.sha256(json.dumps(
                    [[name, repr(float(value))] for name, value in sorted(self.weights.items())],
                    separators=(",", ":")).encode("ascii")).hexdigest(),
                "weights_source": self.weights_source,
                "half_widths": [float(value) for value in self.half_widths.tolist()],
                "fingerprint": self.fingerprint}

    @classmethod
    def from_document(cls, document: Mapping[str, Any], weights: Mapping[str, float]) -> SeasonalKernelWindow:
        """Rebuild a window from its recipe block and the column weights it was derived with.

        Parameters
        ----------
        document : Mapping
            A ``to_document`` block.
        weights : Mapping of str to float
            The column weights (the block holds only their hash).

        Returns
        -------
        SeasonalKernelWindow
            The window.

        Raises
        ------
        ValueError
            If the block is not a seasonal-kernel window of this format (a ``stochastics.ic-window/1.0`` block, derived
            under the mean-gradient rule, or a ``1.1`` block, derived with K = 4 variance fits and the pool index, is
            refused: derive the window again), its fingerprint does not reproduce, or a half-width is not a finite value
            in ``[w_min, w_max]`` on the derivation's 0.001-day grid (the fingerprint covers the inputs, not the table).
        """
        if document.get("kind") != SEASONAL_KERNEL:
            raise ValueError("The block is not a seasonal-kernel window.")
        if document.get("format") != WINDOW_FORMAT:
            raise ValueError(f"The window block is not a {WINDOW_FORMAT} block (a stochastics.ic-window/1.0 block was "
                             "derived under the mean-gradient rule, a 1.1 block with K = 4 variance fits and the pool "
                             "index); derive the window again.")
        window = cls(np.asarray(document["half_widths"], dtype=np.float64), str(document["record_fingerprint"]),
                     float(document["epsilon"]), float(document["w_min"]), float(document["w_max"]),
                     int(document["smoothing_days"]), int(document["harmonic_setting"]),
                     {group: dict(value) for group, value in document["harmonics"].items()},
                     {name: float(value) for name, value in weights.items()}, str(document.get("weights_source", "")),
                     int(document["variance_harmonic_setting"]), _check_groups(document["groups"]))
        if window.fingerprint != document.get("fingerprint"):
            raise ValueError("The window block does not reproduce its fingerprint.")
        # The fingerprint hashes the derivation's inputs, not the table: the table must be one the derivation can give.
        widths = window.half_widths
        if widths.shape != (DAYS,) or not bool(np.all(np.isfinite(widths))) \
                or bool(np.any(widths < window.w_min)) or bool(np.any(widths > window.w_max)) \
                or not np.array_equal(np.round(widths / _RESOLUTION) * _RESOLUTION, widths):
            raise ValueError(f"The window block's half-widths must be {DAYS} finite values in [w_min, w_max] on the "
                             f"{_RESOLUTION!r}-day grid of the derivation.")
        widths.setflags(write=False)
        return window


def derive_seasonal_kernel_window(record: StateRecord, *, epsilon: float = 0.05, harmonics: int = DEFAULT_HARMONICS,
                                  variance_harmonics: int = DEFAULT_VARIANCE_HARMONICS, w_min: float = 7.0,
                                  w_max: float = 45.0, smoothing_days: int = 15,
                                  weights: Mapping[str, float] | None = None, weights_source: str = "",
                                  groups: object = DEFAULT_GROUPS) -> SeasonalKernelWindow:
    """Derive the seasonal-gradient window w(d) of a state record (see the module notes).

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    epsilon : float, default 0.05
        The tolerated variance-inflation fraction.
    harmonics : int, default 4
        The harmonic count K of the seasonal mean fits (1 to 182).
    variance_harmonics : int, default 2
        The harmonic count K of the seasonal interannual-variance fits (1 to 182).
    w_min, w_max : float, default 7 and 45
        The half-width bounds, days (0 < w_min <= w_max <= 182).
    smoothing_days : int, default 15
        The centred circular running-mean length, odd (1 = none).
    weights : Mapping of str to float, optional
        A positive weight per column of the groups (1 by default): for example each sub-basin's area for its deficit
        and baseflow.
    weights_source : str, default ""
        A statement of where the weights come from, hashed into the fingerprint and recorded in the block.
    groups : sequence of str, default ("deficit", "baseflow")
        The groups whose indices set the window (``INDEX_GROUPS`` names; add ``"pool"`` only as a sensitivity).

    Returns
    -------
    SeasonalKernelWindow
        The window.

    Raises
    ------
    ValueError
        If a setting is out of its domain, a weight names a column outside the groups, the record holds no column of
        the groups, or a day of year holds fewer than two complete days.
    """
    if not (0.0 < w_min <= w_max <= 182.0):
        raise ValueError(f"The bounds must satisfy 0 < w_min <= w_max <= 182; got {w_min!r}, {w_max!r}.")
    if isinstance(smoothing_days, bool) or int(smoothing_days) < 1 or int(smoothing_days) % 2 == 0:
        raise ValueError(f"smoothing_days must be an odd positive integer; got {smoothing_days!r}.")
    for name, value in (("harmonics", harmonics), ("variance_harmonics", variance_harmonics)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 1 <= int(value) <= 182:
            raise ValueError(f"{name} must be an integer in [1, 182]; got {value!r}.")
    if not isinstance(weights_source, str) or any(ch in weights_source for ch in "\n\r"):
        raise ValueError("weights_source must be a string without line breaks.")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError(f"epsilon must be finite and positive; got {epsilon!r}.")
    chosen = _check_groups(groups)
    weight = _weights_document(record, weights, chosen)
    indices = wetness_indices(record, weight, chosen)
    if not indices:
        raise ValueError(f"The state record holds no column of the groups {chosen} with a finite value.")
    keys = day_keys(record.calendar_ticks)
    raw: dict[str, np.ndarray] = {}
    used: dict[str, dict[str, int]] = {}
    for group, index in indices.items():
        means, variances, _ = day_statistics(index, keys)
        k, kv = int(harmonics), int(variance_harmonics)
        raw[group], _ = gradient_half_widths(means, variances, epsilon=epsilon, mean_harmonics=k, variance_harmonics=kv)
        used[group] = {"mean": k, "variance": kv}
    stack = np.vstack([raw[group] for group in raw])
    governing = tuple(list(raw)[int(i)] for i in np.argmin(stack, axis=0))
    clamped = np.clip(np.min(stack, axis=0), w_min, w_max)
    smoothed = np.clip(_circular_mean(clamped, int(smoothing_days)), w_min, w_max)
    half_widths = np.round(smoothed / _RESOLUTION) * _RESOLUTION
    half_widths.setflags(write=False)
    return SeasonalKernelWindow(half_widths, record.fingerprint, float(epsilon), float(w_min), float(w_max),
                                int(smoothing_days), int(harmonics), used, weight, weights_source,
                                int(variance_harmonics), chosen, raw, governing)


def kernel_candidates(record: StateRecord, driver_ticks: int, window: SeasonalKernelWindow) -> tuple[np.ndarray,
                                                                                                         np.ndarray]:
    """Return the complete record days a driver date may resample and their probabilities, ascending by date.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    driver_ticks : int
        The driver date D as .NET ticks.
    window : SeasonalKernelWindow
        The window.

    Returns
    -------
    tuple of numpy.ndarray
        ``(days, probabilities)``: a day at circular offset k from D's key carries P(k) / n_k, P the window's offset
        probability at D's key and n_k the number of complete days with that key (so the offset follows the kernel
        and the year is uniform among the complete days of the offset), renormalized over the offsets that hold a
        complete day.
    """
    table = window.offset_probabilities()
    keys = day_keys(record.calendar_ticks)
    target = int(day_keys(np.array([driver_ticks], dtype=np.int64))[0])
    delta = np.abs(keys - target)
    delta = np.minimum(delta, DAYS - delta)
    probability = table[target]
    inside = (delta < probability.size) & record.complete_days()
    inside[inside] = probability[delta[inside]] > 0.0
    days = np.flatnonzero(inside).astype(np.int64)
    if days.size == 0:
        return days, np.zeros(0)
    cell = (keys[days] - target) % DAYS
    counts = np.bincount(cell, minlength=DAYS)
    weights = probability[delta[days]] / counts[cell]
    total = math.fsum(weights.tolist())
    if total <= 0.0:
        return days[:0], np.zeros(0)
    return days, weights / total


def ticks_to_day_numbers(ticks: object) -> np.ndarray:
    """Return days since 0001-01-01 of .NET ticks.

    Parameters
    ----------
    ticks : array_like of int
        .NET ticks.

    Returns
    -------
    numpy.ndarray
        ``int64`` day numbers.
    """
    return np.asarray(ticks, dtype=np.int64) // TICKS_PER_DAY
