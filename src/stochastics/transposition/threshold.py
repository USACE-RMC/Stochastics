"""The GPD threshold chosen by the blocked score test of a changing shape.

Peaks over a threshold follow a generalized Pareto law above a high enough threshold. Which threshold is high enough is
read here off Northrop and Coleman's piecewise-constant shape test: above a candidate ``u_0``, the null holds one GPD shape,
the alternative lets the shape step at each later candidate (the scale stays continuous), and the score statistic of the
steps is chi-square under the null. The threshold is the lowest candidate whose p reaches ``P_LINE`` (0.10).

The values need not be independent. Pooled (storm, placement) depths repeat one storm thousands of times; catalog storms
cluster within a year. The fit is therefore an independence likelihood, consistent for the parameters, and the score's
variance is formed from scores summed by block (whole years) before their outer product: a sandwich in the manner of
Chandler and Bate, so a block counts once however many values it holds. The information that adjusts the score for the
fitted nuisance parameters is the outer product of the per-value scores. Without blocks every threshold is rejected on
sample size alone.

Values are held as counts per block and bin (``binned_counts``), so a fit and a test cost a few thousand bins, not
millions of values. Weighted values (pooled pairs at their pair probabilities) are held as weight sums instead, and the
fit and the scores weigh each value by its weight. Bin ``b`` of width ``w`` holds values in ``((b - 1) w, b w]``, so a threshold on an edge counts strict
exceedances; the last bin, index ``bins``, holds every value above ``(bins - 1) w``, so a value there is known only to exceed
that edge. The fit and the test read that
bin as right-censored at that edge: its values add the log survival there, not a log density. With the last bin empty
both are the uncensored ones.

References:
- Northrop, P. J., and Coleman, C. L. (2014). Improved threshold diagnostic plots for extreme value analyses.
  *Extremes*, 17(2), 289-303. doi:10.1007/s10687-014-0183-z
- Chandler, R. E., and Bate, S. (2007). Inference for clustered data using the independence loglikelihood.
  *Biometrika*, 94(1), 167-183. doi:10.1093/biomet/asm015
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pynumerics.optimization import NelderMead

__all__ = ["MIN_SEGMENT_VALUES", "P_LINE", "ThresholdSelection", "binned_counts", "fit_binned_gpd", "score_test", "select_threshold",
           "threshold_path", "score_test_threshold"]

P_LINE = 0.10
"""The threshold is the lowest candidate whose p reaches this, the published reading of the test."""

MIN_SEGMENT_VALUES = 5
"""The fewest values a segment between candidates (or above the last) must hold for its shape step to be read: fewer
leave the score's variance nearly singular, and the statistic then reads a tiny p where the step is not identified."""


def binned_counts(values: Sequence[float], blocks: Sequence[int], *, bin_width: float, bins: int,
                  block_count: int | None = None, weights: Sequence[float] | None = None) -> np.ndarray:
    """Count values per block and bin, or sum their weights.

    Parameters
    ----------
    values : sequence of float
        Non-negative finite values.
    blocks : sequence of int
        Each value's block index, from 0.
    bin_width : float
        The bin width, in the values' units.
    bins : int
        The index of the open last bin. Bin ``i`` holds values in ``((i - 1) w, i w]`` (``w`` the width, the ratio rounded
        to six decimals first so a value on an edge stays on it), and bin ``bins`` every value above ``(bins - 1) w``.
    block_count : int, optional
        The blocks, empty ones included. Default: one more than the largest index.
    weights : sequence of float, optional
        One finite non-negative weight per value (a pooled (storm, placement) pair's probability, say). Default None:
        every value counts once.

    Returns
    -------
    numpy.ndarray
        ``(blocks, bins + 1)`` counts (int64), or the weight sums per block and bin (float64) when ``weights`` is given.

    Raises
    ------
    ValueError
        If a value is negative or not finite, the lengths differ, a block index is negative or not below
        ``block_count``, ``bin_width`` or ``bins`` is not positive, or a weight is negative or not finite.
    """
    x = np.asarray(values, dtype=np.float64)
    b = np.asarray(blocks)
    if b.size and (b.dtype.kind not in "iu" or int(b.max()) > np.iinfo(np.int64).max):
        raise ValueError("blocks must hold integer block indices.")
    b = b.astype(np.int64)
    if block_count is not None and (isinstance(block_count, bool) or not isinstance(block_count, (int, np.integer))
                                    or block_count < 0):
        raise ValueError("block_count must be a non-negative integer.")
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)):
        raise ValueError("bins must be a positive integer.")
    if x.shape != b.shape or x.ndim != 1:
        raise ValueError(f"values and blocks must be one-dimensional and of one length; got {x.shape} and {b.shape}.")
    if not (bin_width > 0 and math.isfinite(bin_width)) or bins < 1:
        raise ValueError(f"bin_width must be positive and finite and bins at least 1; got {bin_width!r} and {bins!r}.")
    if x.size and (not np.isfinite(x).all() or (x < 0).any()):
        raise ValueError("values must be finite and non-negative.")
    count = int(b.max()) + 1 if block_count is None and b.size else int(block_count or 0)
    if b.size and (b.min() < 0 or b.max() >= count):
        raise ValueError(f"block indices must lie in [0, {count}); got {int(b.min())} to {int(b.max())}.")
    with np.errstate(over="ignore"):
        index = np.minimum(np.ceil(np.round(x / bin_width, 6)), bins).astype(np.int64)
    if weights is None:
        table = np.zeros((count, bins + 1), dtype=np.int64)
        np.add.at(table, (b, index), 1)
        return table
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != x.shape or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError(f"weights must hold one finite non-negative weight per value; got shape {w.shape} for {x.shape}.")
    weighted = np.zeros((count, bins + 1), dtype=np.float64)
    np.add.at(weighted, (b, index), w)
    return weighted


def _excesses(counts: np.ndarray, threshold: float, bin_width: float, bins: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return the exact and the censored excesses above a threshold on a bin edge.

    Parameters
    ----------
    counts : numpy.ndarray
        Values per bin; bin ``bins``, when present, is the open last bin.
    threshold : float
        The threshold, on a bin edge.
    bin_width : float
        The bin width.
    bins : int
        The index of the open last bin.

    Returns
    -------
    tuple
        The bin midpoints below the last bin, as excesses, and their counts; then the censoring point as an excess and
        the count of the last bin (zero when the array stops short of it).
    """
    edge = int(round(threshold / bin_width))
    kept = counts[edge + 1:bins]
    used = np.flatnonzero(kept)
    censored = float(counts[bins]) if counts.size > bins and edge < bins else 0.0
    return (used + 0.5) * bin_width, kept[used].astype(np.float64), (bins - 1) * bin_width - threshold, censored


def _negative_log_likelihood(parameters: np.ndarray, x: np.ndarray, n: np.ndarray, censored_at: float = 0.0,
                             censored: float = 0.0) -> float:
    """Return the negative GPD log likelihood of binned excesses, with the right-censored ones at their censoring point.

    Parameters
    ----------
    parameters : numpy.ndarray
        ``(log sigma, xi)``.
    x : numpy.ndarray
        Exact excesses.
    n : numpy.ndarray
        Their counts.
    censored_at : float, default 0.0
        The excess at which the censored values are censored.
    censored : float, default 0.0
        The count of excesses known only to exceed ``censored_at``; each adds ``log S(censored_at)``.

    Returns
    -------
    float
        The negative log likelihood; ``1e300`` outside the support.
    """
    log_scale, xi = parameters
    z = 1 + xi * x * np.exp(-log_scale)
    if (z <= 0).any():
        return 1e300
    term = np.log(z) * (1 / xi + 1) if abs(xi) > 1e-8 else x * np.exp(-log_scale)
    value = float((n * (log_scale + term)).sum())
    if censored > 0:
        z_censored = 1 + xi * censored_at * math.exp(-log_scale)
        if z_censored <= 0:
            return 1e300
        # -log S(c): log(1 + xi c / sigma) / xi, or c / sigma at xi = 0.
        value += censored * (math.log(z_censored) / xi if abs(xi) > 1e-8 else censored_at * math.exp(-log_scale))
    return value


class _FitFailure(ValueError):
    """No usable simplex fit was found at a threshold."""


def fit_binned_gpd(counts: np.ndarray, threshold: float, *, bin_width: float, bins: int) -> tuple[float, float]:
    """Return the shape and scale of the GPD above a threshold, by likelihood on the bins.

    Each bin below the last contributes its count times the log density at its midpoint. The last bin (index ``bins``)
    also holds every value above the top edge, so its count is right-censored at ``(bins - 1) * bin_width``. With the
    last bin empty the fit is the uncensored one. The likelihood is maximized by Numerics' Nelder-Mead simplex
    (``Numerics.Mathematics.Optimization.NelderMead``) from two starts, at shapes 0.05 and -0.05 with the moment scale,
    keeping the better converged fit. If neither start converges, retry at shapes 0.1 and -0.1. Each search
    runs over the log scale within 20 of its start and shapes in [-5, 5], to a relative tolerance of 1e-15
    on the likelihood.

    Parameters
    ----------
    counts : numpy.ndarray
        Values per bin, ``bins + 1`` long (or shorter, with no censored bin).
    threshold : float
        The threshold, on a bin edge.
    bin_width : float
        The bin width.
    bins : int
        The index of the open last bin.

    Returns
    -------
    tuple of float
        The shape ``xi`` (positive is a heavy tail, Numerics' ``-kappa``) and the scale ``sigma``.

    Raises
    ------
    ValueError
        If the histogram, bin width or threshold is invalid, there is no observed uncensored exceedance,
        or neither simplex search yields a converged fit with a finite likelihood.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    if counts.ndim != 1 or not 0 < counts.size <= bins + 1 or not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError("counts must be finite non-negative bin weights, with an optional final censored bin.")
    if not (math.isfinite(bin_width) and bin_width > 0 and math.isfinite(threshold)
            and 0 <= threshold < bins * bin_width):
        raise ValueError("bin_width must be positive and threshold must lie inside the bin range.")
    if abs(threshold / bin_width - round(threshold / bin_width)) > 1e-9:
        raise ValueError("threshold must be on a bin edge.")
    x, n, censored_at, censored = _excesses(counts, threshold, bin_width, bins)
    if not n.size:
        raise ValueError("counts must include an uncensored exceedance above threshold.")
    if censored > 0:
        # The start only: the censored values enter the mean at their censoring point.
        mean = float(((x * n).sum() + censored_at * censored) / (n.sum() + censored))
    else:
        mean = float((x * n).sum() / n.sum())

    if not (mean > 0 and math.isfinite(mean)):
        raise _FitFailure("The histogram must have a positive finite mean excess.")

    def objective(parameters) -> float:
        return _negative_log_likelihood(np.asarray(parameters, dtype=np.float64), x, n, censored_at, censored)

    best = None
    # Near a flat optimum a simplex can stagnate at the iteration cap. Retry from wider starts
    # at the same tolerances only when neither ordinary search produced a usable result.
    for starts in ((0.05, -0.05), (0.1, -0.1)):
        for xi in starts:
            log_scale = float(np.log(mean * (1 - xi)))
            result = NelderMead(objective, [log_scale, xi], [log_scale - 20.0, -5.0], [log_scale + 20.0, 5.0],
                                relative_tolerance=1e-15, absolute_tolerance=1e-14, max_iterations=10000,
                                max_function_evaluations=50000, compute_hessian=False, record_traces=False).minimize()
            if not result.success or not math.isfinite(result.value) or result.value >= 1e300:
                continue
            if best is None or result.value < best.value:
                best = result
        if best is not None:
            break
    if best is None:
        raise _FitFailure("The GPD likelihood failed to converge inside the distribution's support.")
    return float(best.parameters[1]), float(np.exp(best.parameters[0]))


def _piecewise(parameters: np.ndarray, x: np.ndarray, cuts: np.ndarray, density: bool) -> np.ndarray:
    """Return the log density (or log survival) at ``x`` above ``cuts[0]``: the shape constant between cuts, the scale
    continuous.

    Parameters
    ----------
    parameters : numpy.ndarray
        ``log sigma`` at the first cut, then one shape per cut.
    x : numpy.ndarray
        Values at or above ``cuts[0]``.
    cuts : numpy.ndarray
        Ascending cuts.
    density : bool
        The log density; False gives the log survival.

    Returns
    -------
    numpy.ndarray
        The log survivals of the segments below each ``x``, plus the segment's own log density (or log survival) of the
        excess over its cut.
    """
    sigma = np.exp(parameters[0])
    shapes = parameters[1:]
    out = np.empty(x.size)
    survival = 0.0
    for j, low in enumerate(cuts):
        high = cuts[j + 1] if j + 1 < cuts.size else np.inf
        xi = shapes[j]
        here = (x >= low) & (x < high)
        excess = x[here] - low
        z = 1 + xi * excess / sigma
        if density:
            out[here] = survival - np.log(sigma) + (-(1 / xi + 1) * np.log(np.maximum(z, 1e-300)) if abs(xi) > 1e-8
                                                    else -excess / sigma)
        else:
            out[here] = survival + (-np.log(np.maximum(z, 1e-300)) / xi if abs(xi) > 1e-8 else -excess / sigma)
        if j + 1 < cuts.size:
            width = high - low
            step = 1 + xi * width / sigma
            survival += -np.log(max(step, 1e-300)) / xi if abs(xi) > 1e-8 else -width / sigma
            sigma = sigma + xi * width
    return out


def score_test(table: np.ndarray, candidates: Sequence[float], *, bin_width: float, bins: int,
               blocked: bool = True) -> tuple[float, int, float]:
    """Test one GPD shape above ``candidates[0]`` against a shape that steps at each later candidate.

    The null is fitted by ``fit_binned_gpd`` on the pooled counts. The per-value scores are central differences (step
    1e-5) of the piecewise log density at each bin's value; a value in the open last bin takes the score of the
    piecewise log survival at its censoring point. The shapes are reparameterized as the first shape and the steps from
    it, and the steps' score is adjusted for the fitted scale and first shape (the efficient score).

    Parameters
    ----------
    table : numpy.ndarray
        Values per block and bin, ``(blocks, bins + 1)``.
    candidates : sequence of float
        Ascending thresholds on bin edges; at least two.
    bin_width : float
        The bin width.
    bins : int
        The index of the open last bin.
    blocked : bool, default True
        Sum the score by block before forming its variance. False treats each value as independent, for comparison
        only.

    Returns
    -------
    tuple
        The statistic, its degrees of freedom and the chi-square p.
    """
    from pynumerics.distributions import ChiSquared

    cuts = np.asarray(candidates, dtype=float)
    pooled = table.sum(axis=0)
    xi, sigma = fit_binned_gpd(pooled, cuts[0], bin_width=bin_width, bins=bins)
    edge = int(round(cuts[0] / bin_width))
    used = np.flatnonzero(pooled[edge + 1:]) + edge + 1
    x = (used - 0.5) * bin_width
    at = np.r_[np.log(sigma), np.zeros(cuts.size) + xi]
    k = at.size
    step = 1e-5
    per_value = np.empty((used.size, k))
    for i in range(k):
        shift = np.zeros(k)
        shift[i] = step
        per_value[:, i] = (_piecewise(at + shift, x, cuts, True) - _piecewise(at - shift, x, cuts, True)) / (2 * step)
    censored = used == bins
    if censored.any():
        edge_value = np.array([(bins - 1) * bin_width])
        for i in range(k):
            shift = np.zeros(k)
            shift[i] = step
            per_value[censored, i] = ((_piecewise(at + shift, edge_value, cuts, False)
                                       - _piecewise(at - shift, edge_value, cuts, False)) / (2 * step))[0]
    # Shapes as the first shape and the steps from it, so the test is on the steps alone.
    change = np.eye(k)
    change[2:, 1] = 1.0
    per_value = per_value @ change
    counts = table[:, used].astype(np.float64)
    value_counts = counts.sum(axis=0)
    information = (per_value * value_counts[:, None]).T @ per_value
    total = per_value.T @ value_counts
    if blocked:
        by_block = counts @ per_value
        variance = by_block.T @ by_block
    else:
        variance = information
    tested = np.arange(2, k)
    kept = np.arange(2)
    adjust = np.zeros((tested.size, k))
    adjust[:, tested] = np.eye(tested.size)
    adjust[:, kept] = -information[np.ix_(tested, kept)] @ np.linalg.inv(information[np.ix_(kept, kept)])
    middle = adjust @ variance @ adjust.T
    score = adjust @ total
    statistic = float(score @ np.linalg.solve(middle, score))
    return statistic, tested.size, float(ChiSquared(tested.size).ccdf(statistic)) if tested.size else math.nan


def threshold_path(table: np.ndarray, candidates: Sequence[float], *, bin_width: float, bins: int) -> list[tuple[float, float]]:
    """Return ``(candidate, p)`` of the blocked score test at each candidate against those above it.

    Parameters
    ----------
    table : numpy.ndarray
        Values per block and bin, ``(blocks, bins + 1)``.
    candidates : sequence of float
        The candidate thresholds, ascending, on bin edges.
    bin_width : float
        The bin width.
    bins : int
        The index of the open last bin.

    Returns
    -------
    list of tuple of float
        One ``(candidate, p)`` per candidate but the last, which has none above it; p is NaN where the test cannot be made (too few
        values above the line leave its information matrix singular), so no rule chooses that line. A line with no value above it adds
        only a column of zeros, so it is left out of every test, and the lines below it are tested against the lines that hold values.
    """
    pooled = np.asarray(table).sum(axis=0)
    held = [c for c in candidates if pooled[int(round(c / bin_width)) + 1:].sum() > 0]

    def p_at(candidate: float) -> float:
        if candidate not in held or held.index(candidate) == len(held) - 1 \
                or not np.any(pooled[int(round(candidate / bin_width)) + 1:bins] > 0):
            return math.nan
        try:
            return score_test(table, held[held.index(candidate):], bin_width=bin_width, bins=bins)[2]
        except (np.linalg.LinAlgError, _FitFailure):
            return math.nan

    return [(candidates[i], p_at(candidates[i])) for i in range(len(candidates) - 1)]


def select_threshold(path: Sequence[tuple[float, float]], line: float = P_LINE) -> float | None:
    """Return the lowest candidate whose p reaches the line.

    Parameters
    ----------
    path : sequence of tuple of float
        ``(threshold, p)`` rows, thresholds ascending.
    line : float, optional
        The p a threshold must reach. Default ``P_LINE``.

    Returns
    -------
    float or None
        The threshold; None if none reaches the line.
    """
    for threshold, p in path:
        if p >= line:
            return threshold
    return None


class ThresholdSelection:
    """The outcome of ``score_test_threshold``: the chosen threshold and the path it was read from.

    Parameters
    ----------
    threshold : float or None
        The lowest candidate whose p reaches the line; None if none does.
    path : tuple of tuple of float
        ``(candidate, p)`` per candidate but the last.
    line : float
        The p line.
    bin_width : float
        The bin width the values were counted at.
    blocks : int
        The blocks (years) the score was summed over.
    """

    __slots__ = ("threshold", "path", "line", "bin_width", "blocks")

    def __init__(self, threshold: float | None, path: Sequence[tuple[float, float]], line: float, bin_width: float,
                 blocks: int) -> None:
        self.threshold = threshold
        self.path = tuple((float(u), float(p)) for u, p in path)
        self.line = float(line)
        self.bin_width = float(bin_width)
        self.blocks = int(blocks)

    def to_dict(self) -> dict:
        """Return the selection as plain values for a record.

        Returns
        -------
        dict
            ``method``, ``threshold``, ``line``, ``bin_width``, ``blocks`` and ``path`` (lists of ``[u, p]``; an undefined
            p is None).
        """
        return {"method": "score-test", "threshold": self.threshold, "line": self.line, "bin_width": self.bin_width,
                "blocks": self.blocks, "path": [[u, p if math.isfinite(p) else None] for u, p in self.path]}


def score_test_threshold(values: Sequence[float], blocks: Sequence[int], candidates: Sequence[float], *, bin_width: float,
                         block_count: int | None = None, line: float = P_LINE,
                         weights: Sequence[float] | None = None,
                         groups: Sequence[int] | None = None) -> ThresholdSelection:
    """Choose a GPD threshold for scalar values by the blocked score test.

    The values are counted at ``bin_width`` with an open last bin above every value (so nothing is censored), and the
    test runs at each candidate against those above it. Where a segment between candidates (or above the last) holds
    fewer than ``MIN_SEGMENT_VALUES`` distinct groups (values, unless ``groups`` is given) the step there is not
    identified, and every candidate below it reads p NaN, which never reaches the line.

    Parameters
    ----------
    values : sequence of float
        The values (one per storm, say), non-negative and finite.
    blocks : sequence of int
        Each value's block (its year's index), from 0.
    candidates : sequence of float
        At least two ascending thresholds, each a whole number of ``bin_width``.
    bin_width : float
        The bin width, in the values' units.
    block_count : int, optional
        The blocks, empty ones included. Default: one more than the largest index.
    line : float, optional
        The p a threshold must reach. Default ``P_LINE``.
    weights : sequence of float, optional
        One non-negative weight per value: the fit and the scores weigh each value by it, so pooled (storm, placement)
        pairs enter at their pair probabilities. The weights are rescaled to mean one over the positive ones, so a common
        factor changes nothing; a value of zero weight is left out, of the segment counts too. Default None: every value
        weighs one.
    groups : sequence of int, optional
        One identity per value, the independent unit the segment counts count: for pooled (storm, placement) pairs,
        the storm, so a segment holding many placements of one or two storms is not identified. Default None: every
        value is its own group.

    Returns
    -------
    ThresholdSelection
        The threshold (None when no candidate reaches the line) and its path.

    Raises
    ------
    ValueError
        If fewer than two candidates are given, they do not ascend, one is not on a bin edge, the binning refuses
        the values or the weights, no weight is positive, or ``groups`` does not hold one identity per value.
    """
    cuts = [float(c) for c in candidates]
    if len(cuts) < 2 or any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise ValueError(f"candidates must be at least two ascending thresholds; got {cuts}.")
    for c in cuts:
        if abs(c / bin_width - round(c / bin_width)) > 1e-9:
            raise ValueError(f"candidate {c!r} is not a whole number of bin_width {bin_width!r}.")
    x = np.asarray(values, dtype=np.float64)
    group = np.arange(x.size) if groups is None else np.asarray(groups, dtype=np.int64)
    if group.shape != x.shape:
        raise ValueError(f"groups must hold one identity per value; got {group.shape} for {x.shape} values.")
    top = float(x.max()) if x.size else 0.0
    bins = int(math.ceil(round(max(top, cuts[-1]) / bin_width, 6))) + 2
    if weights is None:
        table = binned_counts(x, blocks, bin_width=bin_width, bins=bins, block_count=block_count)
        counted, counted_groups = x, group
    else:
        w = np.asarray(weights, dtype=np.float64)
        positive = w > 0
        if w.shape == x.shape and not positive.any():
            raise ValueError("weights must hold at least one positive weight.")
        # Mean one over the positive weights: the binned fit stops at an absolute tolerance on the log likelihood.
        scale = float(w[positive].mean()) if w.shape == x.shape else 1.0
        table = binned_counts(x, blocks, bin_width=bin_width, bins=bins, block_count=block_count, weights=w / scale)
        counted, counted_groups = x[positive], group[positive]
    edges = np.r_[cuts, np.inf]
    segment_counts = [np.unique(counted_groups[(counted > low) & (counted <= high)]).size
                      for low, high in zip(edges[:-1], edges[1:])]
    path = []
    for i in range(len(cuts) - 1):
        if min(segment_counts[i:]) < MIN_SEGMENT_VALUES:
            p = math.nan  # a segment too thin to read its step: the score's variance is (nearly) singular
        else:
            try:
                p = score_test(table, cuts[i:], bin_width=bin_width, bins=bins)[2]
            except (np.linalg.LinAlgError, _FitFailure):
                p = math.nan
        path.append((cuts[i], p))
    return ThresholdSelection(select_threshold(path, line), path, line, bin_width, table.shape[0])
