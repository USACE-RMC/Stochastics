"""The GPD on binned pooled depths and the test that chooses its threshold.

Pooled (storm, placement) pairs are not independent: one storm gives thousands of nearly equal depths. So the fit is an independence likelihood, which
still gives consistent estimates, and everything about its uncertainty comes from whole water years. Depths are held as counts per block and bin
(``site_pot.pooled_counts``), which makes the fit and the bootstrap cost a few thousand bins and not millions of pairs.

The fit and the score test are Stochastics' (``stochastics.transposition.threshold``) at this recipe's bins: ``site_pot.BIN_IN`` wide, the last
(``site_pot.BINS``) also holding every depth above the top edge and read as right-censored at its lower edge ``CENSOR_IN``. ``score_test`` is Northrop
and Coleman's piecewise-constant shape test with a sandwich: the score is summed by block before it forms the variance, so storms count as storms.

``stable_threshold`` chooses the POT threshold of a study automatically from the ladder's table (``pot_score`` writes it as
``threshold.csv``), stability first: the classic parameter-stability reading, where above a true threshold the GPD shape and the modified
scale no longer move beyond their sampling bands, with the score test as a floor. It is the threshold rule of the SOP v2 recipe.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from pynumerics.statistics import column_percentiles
from stochastics.transposition import threshold as _threshold
from stochastics.transposition.threshold import P_LINE, select_threshold

from stochastics.study.sst_steps.site_pot import BIN_IN, BINS

__all__ = ["CENSOR_IN", "CLASSIC_P_LINE", "P_LINE", "STABLE_P_LINE", "ThresholdChoice", "fit_gpd", "ladder", "modified_scale", "score_test",
           "select_threshold", "stable_threshold"]

STABLE_P_LINE = 0.05
"""The score-test p a stable line must reach to be chosen (``stable_threshold``)."""

CLASSIC_P_LINE = 0.10
"""Northrop and Coleman's line; a table whose score test never reaches it is flagged ``score-test-under-0.10`` (``stable_threshold``)."""

CENSOR_IN = (BINS - 1) * BIN_IN
"""The lower edge of the last bin (inches). That bin also holds every deeper depth, so the fit and the test read its counts as right-censored here."""


def fit_gpd(counts: np.ndarray, threshold: float) -> tuple[float, float]:
    """Return the shape and scale of the GPD above a threshold, by likelihood on the recipe's bins.

    ``stochastics.transposition.threshold.fit_binned_gpd`` at ``BIN_IN`` and ``BINS``: the last bin's count is right-censored at ``CENSOR_IN``.

    Parameters
    ----------
    counts : numpy.ndarray
        Pairs per bin.
    threshold : float
        The threshold, on a bin edge (inches).

    Returns
    -------
    tuple of float
        The shape ``xi`` (positive is a heavy tail, Numerics' ``-kappa``) and the scale ``sigma``; NaN for both where
        the counts hold no uncensored exceedance of the threshold or the likelihood has no fit inside the support.
    """
    try:
        return _threshold.fit_binned_gpd(counts, threshold, bin_width=BIN_IN, bins=BINS)
    except _threshold._FitFailure:
        return math.nan, math.nan


def modified_scale(xi: float, sigma: float, threshold: float) -> float:
    """Return the modified scale ``sigma - xi u``, which does not change with the threshold above a true one.

    Parameters
    ----------
    xi : float
        The GPD shape.
    sigma : float
        The GPD scale at the threshold.
    threshold : float
        The threshold ``u``.

    Returns
    -------
    float
        The modified scale.
    """
    return sigma - xi * threshold


def score_test(table: np.ndarray, candidates: tuple[float, ...], *, blocked: bool = True) -> tuple[float, int, float]:
    """Test one GPD shape above ``candidates[0]`` against a shape that changes at the later candidates, on the recipe's bins.

    ``stochastics.transposition.threshold.score_test`` at ``BIN_IN`` and ``BINS``.

    Parameters
    ----------
    table : numpy.ndarray
        Pairs per block and bin.
    candidates : tuple of float
        Ascending thresholds on bin edges.
    blocked : bool, default True
        Sum the score by block before forming its variance. False treats each pair as independent, for comparison only.

    Returns
    -------
    tuple
        The statistic, its degrees of freedom and the chi-square p.
    """
    return _threshold.score_test(table, candidates, bin_width=BIN_IN, bins=BINS, blocked=blocked)


def _fit(task: tuple[np.ndarray, float]) -> tuple[float, float]:
    """``fit_gpd`` of one ``(counts, threshold)``, for a process pool."""
    return fit_gpd(*task)


def ladder(table: np.ndarray, thresholds: tuple[float, ...], *, years: float, placements: int, draws: int = 200, seed: int = 20261102,
           workers: int = 1) -> list[dict]:
    """Return, per threshold, the counted rate, the fit and their 90 % whole-block bands.

    The fits are independent, so with ``workers`` above 1 they run in that many processes; each fit is the same arithmetic wherever it runs.
    Each process is spawned and loads the .NET runtime itself: one forked from a process that has loaded the runtime cannot use it.

    Parameters
    ----------
    table : numpy.ndarray
        Pairs per block and bin.
    thresholds : tuple of float
        The thresholds, on bin edges.
    years : float
        The record's years.
    placements : int
        The placements of the pool.
    draws : int, default 200
        Block resamples.
    seed : int, default 20261102
        The generator's seed.
    workers : int, default 1
        Processes that fit.

    Returns
    -------
    list of dict
        ``u``, ``pairs``, ``rate``, ``xi``, ``sigma``, ``scale_star``, with ``_lo`` and ``_hi`` of the last three's band and of the rate.
        A resample with no fit at a threshold (no block drawn holds an exceedance) is left out of that threshold's bands; a band
        with no fitted resample is NaN.
    """
    rng = np.random.default_rng(seed)
    blocks = table.shape[0]
    pooled = table.sum(axis=0)
    resampled = [(np.bincount(rng.integers(0, blocks, size=blocks), minlength=blocks) @ table) for _ in range(draws)]
    tasks = [(counts, u) for u in thresholds for counts in (pooled, *resampled)]
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            fits = iter(list(pool.map(_fit, tasks, chunksize=max(1, len(tasks) // (4 * workers)))))
    else:
        fits = (fit_gpd(*task) for task in tasks)
    rows = []
    for u in thresholds:
        edge = int(round(u / BIN_IN))
        xi, sigma = next(fits)
        draws_xi, draws_star, draws_rate = [], [], []
        for counts in resampled:
            x, s = next(fits)
            draws_xi.append(x)
            draws_star.append(modified_scale(x, s, u))
            draws_rate.append(counts[edge + 1:].sum() / (years * placements))
        row = {"u": u, "pairs": int(pooled[edge + 1:].sum()), "rate": float(pooled[edge + 1:].sum() / (years * placements)), "xi": xi, "sigma": sigma,
               "scale_star": modified_scale(xi, sigma, u)}
        for name, values in (("rate", draws_rate), ("xi", draws_xi), ("scale_star", draws_star)):
            fitted = np.asarray(values, dtype=np.float64)
            fitted = fitted[np.isfinite(fitted)]
            if fitted.size:
                row[f"{name}_lo"], row[f"{name}_hi"] = (float(v) for v in column_percentiles(np.reshape(fitted, (-1, 1)), [0.05, 0.95])[0][:, 0])
            else:
                row[f"{name}_lo"], row[f"{name}_hi"] = math.nan, math.nan
        rows.append(row)
    return rows


@dataclass(frozen=True)
class ThresholdChoice:
    """The threshold ``stable_threshold`` chose, and why.

    Parameters
    ----------
    u_in : float or None
        The threshold, inches; None when no line is stable.
    reason : str
        One sentence: the line and what made it stable, or why none is.
    rate_at_u : float or None
        The pooled pairs a placement and a year above ``u_in`` (the table's ``rate``); None with no line.
    flags : tuple of str
        Warnings a report grades: ``score-test-under-0.10`` when no line's score test reaches ``CLASSIC_P_LINE``.
    """

    u_in: float | None
    reason: str
    rate_at_u: float | None
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        """Return the choice as a JSON-ready mapping, its flags a list.

        Returns
        -------
        dict
            ``u_in``, ``reason``, ``rate_at_u`` and ``flags``.
        """
        return {"u_in": self.u_in, "reason": self.reason, "rate_at_u": self.rate_at_u, "flags": list(self.flags)}


_THRESHOLD_COLUMNS = ("u_in", "p", "rate", "xi", "xi_lo", "xi_hi", "scale_star", "scale_star_lo", "scale_star_hi")
"""The columns ``stable_threshold`` reads, as ``pot_score`` writes ``threshold.csv``."""


def _number(value) -> float:
    """Return a table cell as a float: NaN for an empty or missing cell."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return math.nan
    return float(value)


def stable_threshold(rows: Sequence[Mapping], *, p_line: float = STABLE_P_LINE) -> ThresholdChoice:
    """Choose the POT threshold stability first: the lowest line whose fit sits inside the band of every higher line.

    Above a true threshold the GPD shape and the modified scale ``sigma* = sigma - xi u`` are constant (Coles 2001, section 4.3.4), so the
    estimates at a line that is high enough lie inside the whole-block bands of every line above it. A line is chosen when its shape and its
    modified scale both lie inside the 90 % bands of every higher line and its blocked score test against the lines above it
    (``score_test``) has p of at least ``p_line``. The last line has no line above it and no score test, so it is never chosen. The table is
    read as written: a line's ``p`` is its own test, against the lines above it.

    Parameters
    ----------
    rows : sequence of mapping
        The rows of ``threshold.csv`` (``pot_score``): ``u_in``, ``p``, ``rate``, ``xi``, ``xi_lo``, ``xi_hi``, ``scale_star``,
        ``scale_star_lo`` and ``scale_star_hi``, as numbers or as their text; an empty cell reads as missing. Any order.
    p_line : float, default ``STABLE_P_LINE``
        The score-test p a chosen line must reach.

    Returns
    -------
    ThresholdChoice
        The line and its reason, or None and why no line is stable; the flag ``score-test-under-0.10`` when no line's p reaches
        ``CLASSIC_P_LINE``.

    Raises
    ------
    ValueError
        If ``rows`` is empty or a row lacks a column.

    References
    ----------
    Coles, S. (2001). An Introduction to Statistical Modeling of Extreme Values. Springer, London. doi:10.1007/978-1-4471-3675-0

    Northrop, P. J., and Coleman, C. L. (2014). Improved threshold diagnostic plots for extreme value analyses. *Extremes*, 17(2),
    289-303. doi:10.1007/s10687-014-0183-z
    """
    if not rows:
        raise ValueError("The threshold table has no rows; pot_score writes one per candidate line.")
    table = []
    for row in rows:
        missing = [name for name in _THRESHOLD_COLUMNS if name not in row]
        if missing:
            raise ValueError(f"A threshold table row lacks {missing}; expected the columns {list(_THRESHOLD_COLUMNS)}.")
        table.append({name: _number(row[name]) for name in _THRESHOLD_COLUMNS})
    table.sort(key=lambda r: r["u_in"])
    p_values = [r["p"] for r in table if math.isfinite(r["p"])]
    flags = () if any(p >= CLASSIC_P_LINE for p in p_values) else ("score-test-under-0.10",)

    def inside(value: float, low: float, high: float) -> bool:
        return low <= value <= high

    for i, line in enumerate(table[:-1]):
        if not math.isfinite(line["p"]) or line["p"] < p_line:
            continue
        higher = table[i + 1:]
        if all(inside(line["xi"], r["xi_lo"], r["xi_hi"]) and inside(line["scale_star"], r["scale_star_lo"], r["scale_star_hi"]) for r in higher):
            reason = (f"{line['u_in']:g} in is the lowest line whose GPD shape ({line['xi']:.3f}) and modified scale ({line['scale_star']:.3f} in) "
                      f"lie inside the 90 % bands of every higher line, with score-test p {line['p']:.2f}.")
            return ThresholdChoice(line["u_in"], reason, line["rate"], flags)
    reason = (f"There is no line from {table[0]['u_in']:g} to {table[-1]['u_in']:g} in whose shape and modified scale lie inside every higher "
              f"line's band with score-test p of at least {p_line:g}.")
    return ThresholdChoice(None, reason, None, flags)
