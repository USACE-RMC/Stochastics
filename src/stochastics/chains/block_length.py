"""Automatic block-length selection for the stationary and circular block bootstraps (Politis and White).

``optimal_block_length`` estimates the mean block length of the stationary bootstrap and the block
length of the circular block bootstrap that minimize the asymptotic mean squared error of the
bootstrap variance of the sample mean: Politis and White (2004) with the correction of Patton,
Politis and White (2009). The selection is **reported, never applied silently**: a caller passes
the reported value to ``DateIndexChainSampler.stationary`` (``mean_block_steps``) or rounds it for
``block`` itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pynumerics.statistics import autocorrelation

__all__ = ["CONVENTIONS", "BlockLengthSelection", "optimal_block_length"]

_SIGNIFICANCE_CONSTANT = 2.0

CONVENTIONS = ("paper", "lag-subsample")
"""The bandwidth-search conventions of ``optimal_block_length``."""


@dataclass(frozen=True)
class BlockLengthSelection:
    """The Politis-White block lengths of one series and the quantities they were computed from.

    Parameters
    ----------
    stationary : float
        The stationary-bootstrap mean block length ``b_SB`` (record steps), capped at
        ``max_block``. Not rounded and not floored: a weakly dependent series can report a value
        below 1, which a caller raises to 1 before using it as a mean block length.
    circular : float
        The circular-block-bootstrap block length ``b_CB``, capped at ``max_block``;
        ``b_CB = (3/2)^(1/3) b_SB`` before the cap.
    bandwidth : int
        The flat-top lag window's bandwidth ``M = min(2 m_hat, m_max)``.
    m_hat : int
        The first lag of the leading run of ``K_N`` insignificant autocorrelations (``m_max``
        when the searched lags hold no such run).
    max_block : int
        The cap ``ceil(min(3 sqrt(n), n / 3))``.
    n : int
        The series length.
    convention : str
        The bandwidth-search convention used, ``"paper"`` (the default) or ``"lag-subsample"``.
    """

    stationary: float
    circular: float
    bandwidth: int
    m_hat: int
    max_block: int
    n: int
    convention: str = "paper"


def _flat_top(t: float) -> float:
    """Return the trapezoidal flat-top lag window ``lambda(t)`` of Politis and Romano (1995)."""
    t = abs(t)
    if t <= 0.5:
        return 1.0
    if t <= 1.0:
        return 2.0 * (1.0 - t)
    return 0.0


def optimal_block_length(series: object, convention: str = "paper") -> BlockLengthSelection:
    """Return the Politis-White automatic block lengths of a series (with the 2009 correction).

    Parameters
    ----------
    series : array_like
        The series (one-dimensional, finite, at least 10 values, not constant), for example a
        record's basin-average precipitation on the chain step.
    convention : {"paper", "lag-subsample"}, optional
        How the bandwidth search reads the autocorrelations. ``"paper"`` (the default) uses
        ``rho(k) = R(k) / R(0)`` as Politis and White define them. ``"lag-subsample"`` follows the
        estimator of the Python ``arch`` package (8.0.0): lag-subsample correlations and its
        ``K_N``; see the Notes. Steps 3 and 4 are the same under both.

    Returns
    -------
    BlockLengthSelection
        The stationary and circular block lengths and the quantities behind them.

    Raises
    ------
    ValueError
        If the series is not one-dimensional and finite, is shorter than 10 values or is constant,
        its flat-top spectral estimate at frequency zero is zero, or ``convention`` is unknown.

    Notes
    -----
    With the sample autocovariances ``R(k) = n^-1 sum (x_t - xbar)(x_{t+k} - xbar)`` (computed by
    RMC.Numerics) and the autocorrelations ``rho(k) = R(k) / R(0)``:

    1. ``K_N = max(5, ceil(sqrt(log10 n)))``, ``m_max = ceil(sqrt n) + K_N`` and the significance
       bound ``c sqrt(log10(n) / n)`` with ``c = 2`` (Politis 2003).
    2. ``m_hat`` is the smallest ``m >= 1`` for which ``|rho(m)|, ..., |rho(m + K_N - 1)|`` all lie
       below the bound (lags searched up to ``min(m_max + K_N, n - 1)``), or ``m_max`` when there is
       none; the bandwidth is ``M = min(2 m_hat, m_max)``. This counts ``m_hat`` from the first
       insignificant lag, the convention of the published implementations (Patton's
       code, R ``np::b.star``, Python ``arch``), one lag later than a literal reading of
       Politis and White's "smallest m with ``rho(m + k)`` insignificant for ``k = 1..K_N``" when
       lag ``m_hat - 1`` is significant.
    3. With the flat-top window ``lambda`` (1 on ``[0, 1/2]``, ``2(1 - |t|)`` on ``[1/2, 1]``):
       ``G = sum_{|k| <= M} lambda(k/M) |k| R(k)`` and ``g = sum_{|k| <= M} lambda(k/M) R(k)``.
    4. ``D_SB = 2 g^2`` (the Patton-Politis-White correction of the stationary-bootstrap constant)
       and ``D_CB = (4/3) g^2``; ``b = (2 G^2 / D)^(1/3) n^(1/3)``, capped at
       ``ceil(min(3 sqrt n, n / 3))``.

    The references estimate the autocorrelations of step 2 from lag subsamples, and not all in the
    same way, so a series whose autocorrelation lies within rounding of the bound at the run's
    edge can pick a different ``M`` there: under the default, 39 of a random panel of 1,500
    autoregressive, moving-average and integrated series of lengths 12 to 1,500 pick a different
    ``M`` than ``arch``, and ``np`` and ``arch`` themselves disagree on some short series. On the
    committed benchmark series the three agree at 1e-10 (``tests/chains/test_benchmarks.py``).

    ``convention="lag-subsample"`` replaces step 2's inputs with those of ``arch``:
    ``K_N = max(5, floor(log10 n))``; for each lag ``i = 0..m_max`` the correlation
    ``|n R(i)| / sqrt(v_1 v_2)`` with ``v_1 = sum_{t > i} e_t^2`` and ``v_2 = sum_{t < n-i-1} e_t^2``
    (``e = x - xbar``; an undefined ratio counts as significant); ``m_hat`` is the first lag of the
    first run of ``K_N`` insignificant correlations among lags ``0..m_max - 1``, at least 1, and
    ``M = min(2 m_hat, m_max)``, or ``m_max`` when there is no run. It is offered so a selection can
    be compared with that implementation; it is checked against ``arch`` only on the committed
    benchmark series, and no equivalence with ``arch`` or ``np`` is claimed beyond them.

    References: Politis, D.N. and White, H. (2004), Automatic block-length selection for the
    dependent bootstrap, *Econometric Reviews* 23(1):53-70; Patton, A., Politis, D.N. and White, H.
    (2009), Correction to "Automatic block-length selection for the dependent bootstrap",
    *Econometric Reviews* 28(4):372-375; Politis, D.N. (2003), Adaptive bandwidth choice,
    *Journal of Nonparametric Statistics* 15(4-5):517-533; Politis, D.N. and Romano, J.P. (1995),
    Bias-corrected nonparametric spectral estimation, *Journal of Time Series Analysis* 16(1):67-103,
    doi:10.1111/j.1467-9892.1995.tb00223.x (the flat-top lag window).

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(3).standard_normal(2000).cumsum() * 0.05
    >>> selection = optimal_block_length(x)
    >>> selection.circular / selection.stationary  # (3/2)^(1/3) below the cap
    1.1447142425533319
    """
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}; got {convention!r}.")
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("series must be a one-dimensional finite array.")
    n = int(x.size)
    if n < 10:
        raise ValueError(f"series must hold at least 10 values; got {n}.")
    max_block = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))
    bound = _SIGNIFICANCE_CONSTANT * math.sqrt(math.log10(n) / n)
    if convention == "paper":
        covariance, m_hat, m_max = _paper_search(x, n, bound)
    else:
        covariance, m_hat, m_max = _lag_subsample_search(x, n, bound)
    bandwidth = min(2 * m_hat, m_max)
    big_g = 0.0
    small_g = float(covariance[0])
    for k in range(1, bandwidth + 1):
        weight = _flat_top(k / bandwidth)
        big_g += 2.0 * weight * k * float(covariance[k])
        small_g += 2.0 * weight * float(covariance[k])
    if small_g == 0.0:
        raise ValueError("the flat-top spectral estimate at frequency zero is zero; the block length is undefined.")
    cube_root_n = n ** (1.0 / 3.0)
    d_sb = 2.0 * small_g * small_g
    d_cb = (4.0 / 3.0) * small_g * small_g
    stationary = (2.0 * big_g * big_g / d_sb) ** (1.0 / 3.0) * cube_root_n
    circular = (2.0 * big_g * big_g / d_cb) ** (1.0 / 3.0) * cube_root_n
    return BlockLengthSelection(min(stationary, float(max_block)), min(circular, float(max_block)), bandwidth,
                                m_hat, max_block, n, convention)


def _paper_search(x: np.ndarray, n: int, bound: float) -> tuple[np.ndarray, int, int]:
    """Return ``(R(0..), m_hat, m_max)`` with ``rho(k) = R(k) / R(0)`` (the default convention)."""
    k_n = max(5, math.ceil(math.sqrt(math.log10(n))))
    m_max = math.ceil(math.sqrt(n)) + k_n
    searched = min(m_max + k_n, n - 1)
    covariance = autocorrelation(x, searched, "covariance")[1]
    if not covariance[0] > 0.0:
        raise ValueError("series must not be constant.")
    insignificant = np.abs(covariance[1:] / covariance[0]) < bound  # lags 1..searched
    m_hat = m_max
    for m in range(1, searched - k_n + 2):
        if bool(np.all(insignificant[m - 1:m - 1 + k_n])):
            m_hat = m
            break
    return covariance, m_hat, m_max


def _lag_subsample_search(x: np.ndarray, n: int, bound: float) -> tuple[np.ndarray, int, int]:
    """Return ``(R(0..m_max), m_hat, m_max)`` with the lag-subsample correlations of ``arch``."""
    k_n = max(5, int(math.log10(n)))
    m_max = math.ceil(math.sqrt(n)) + k_n
    lags = min(m_max, n - 1)
    covariance = autocorrelation(x, lags, "covariance")[1]
    if not covariance[0] > 0.0:
        raise ValueError("series must not be constant.")
    # Lags beyond n - 1 have an empty product sum: R = 0 there, and their correlation is undefined.
    covariance = np.concatenate([covariance, np.zeros(m_max - lags)])
    centered = x - x.mean()
    correlation = np.empty(m_max + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(m_max + 1):
            leading = centered[i + 1:]
            trailing = centered[:-(i + 1)]
            correlation[i] = np.abs(n * covariance[i]) / np.sqrt((leading @ leading) * (trailing @ trailing))
    insignificant = correlation < bound  # an undefined (NaN) correlation counts as significant
    m_hat = m_max
    for i in range(k_n, m_max + 1):
        if bool(np.all(insignificant[i - k_n:i])):
            m_hat = max(i - k_n, 1)
            break
    return covariance, m_hat, m_max
