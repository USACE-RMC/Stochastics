"""Realization ensembles: the full-uncertainty summaries of per-realization frequency curves.

``summarize_curves`` reduces realization curves node by node, excluding non-finite members (a realization
with fewer than two routed events has NaN levels) and counting them, as the reference
``FrequencyEnsembleResult`` does:

- the mean AEP at each level node and the mean level at each AEP node (``mean_of_levels``) through
  RMC.Numerics ``Statistics.Mean`` (a sequential sum in realization order, then one division);
- Type-7 percentiles of the level at each AEP node through ``Statistics.Percentile`` (the routine
  ``UncertaintyAnalysisResults.ProcessConfidenceIntervals`` calls), every node in one
  ``Statistics.ColumnPercentiles`` call that applies it to each column's finite members; or, for weighted
  realizations, the weighted ``Statistics.Percentile`` over members sorted by (level, realization), which equals
  Type 7 at unit weights up to the rounding of its interpolation fraction (a few ulps), so an unweighted ensemble
  keeps Type 7;
- the per-node count of excluded members.

``expected_curve`` is the expected-probability curve: RMC.Numerics
``UncertaintyAnalysisResults.ProcessMeanCurve`` over one ``EmpiricalDistribution`` per realization (the
realization's survival function on the annual axis, or an annual-maximum realization's plotting positions),
averaging non-exceedance probabilities at fixed levels and then inverting; with realization weights, the weighted
overload averages ``sum(w F) / sum(w)``, the CDF of the weighted mixture of the members. In the results contract 1.3 it is the full-uncertainty ``level-at-aep`` value; the mean of
levels is kept beside it.

``summarize`` builds the full-uncertainty ``CurveResult`` of an assembly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from pynumerics.bootstrap import UncertaintyAnalysisResults
from pynumerics.distributions import Empirical
from pynumerics.statistics import column_percentiles, mean as numerics_mean, percentile as numerics_percentile

from pynumerics.data import OrderedPairedData
from pynumerics.enums import SortOrder, Transform
from stochastics.postprocess import errors, survival
from stochastics.postprocess.measures import RealizationCurve, annualize

__all__ = ["BAND_PERCENTILES", "EnsembleSummary", "expected_curve", "realization_distribution", "summarize",
           "summarize_curves"]

BAND_PERCENTILES: dict[str, float] = {"p05": 0.05, "p25": 0.25, "p50": 0.5, "p75": 0.75, "p95": 0.95}
"""The band columns of the results contract and their percentiles."""


class EnsembleSummary(dict):
    """The node-by-node summaries of a realization ensemble (a ``dict`` of arrays).

    Keys: ``mean_aep`` (per level node), ``mean_of_levels`` (per AEP node), the ``BAND_PERCENTILES`` names,
    ``nonfinite_levels`` and ``nonfinite_aeps`` (int counts of excluded members), and any extra percentile
    requested as ``percentile_<k>``.
    """


def _finite_mean(column: np.ndarray, weights: np.ndarray | None) -> float:
    """Return the mean of a column's finite members (NaN when none)."""
    keep = np.isfinite(column)
    if not keep.any():
        return math.nan
    if weights is None:
        return numerics_mean(column[keep])
    return numerics_mean(column[keep], weights[keep])


def _finite_percentile(column: np.ndarray, k: float, weights: np.ndarray | None, order_key: np.ndarray) -> float:
    """Return the percentile of a column's finite members (NaN when none)."""
    keep = np.isfinite(column)
    if not keep.any():
        return math.nan
    if weights is None:
        return numerics_percentile(column[keep], k)
    values, w, key = column[keep], weights[keep], order_key[keep]
    order = np.lexsort((key, values))
    return numerics_percentile(values[order], k, w[order], data_is_sorted=True)


def summarize_curves(aep_curves: Any, level_curves: Any, *, weights: Any = None,
                     percentiles: Sequence[float] = ()) -> EnsembleSummary:
    """Reduce realization curves node by node.

    Parameters
    ----------
    aep_curves : array_like
        The AEP-at-level curves, shape ``(realizations, level nodes)``.
    level_curves : array_like
        The level-at-AEP curves, shape ``(realizations, AEP nodes)``.
    weights : array_like, optional
        One weight per realization (posterior row weights); None weighs every realization equally.
    percentiles : collections.abc.Sequence of float, optional
        Extra percentiles in [0, 1] to report as ``percentile_<k>``.

    Returns
    -------
    EnsembleSummary
        The summaries.

    Raises
    ------
    ValueError
        If the curves disagree in realization count, a weight is negative, or a percentile is outside [0, 1].

    Examples
    --------
    >>> s = summarize_curves([[0.5], [0.3]], [[10.0], [np.nan]])
    >>> float(s["mean_aep"][0]), float(s["mean_of_levels"][0]), int(s["nonfinite_levels"][0])
    (0.4, 10.0, 1)
    """
    aep = np.atleast_2d(np.asarray(aep_curves, dtype=np.float64))
    level = np.atleast_2d(np.asarray(level_curves, dtype=np.float64))
    if aep.shape[0] != level.shape[0]:
        raise ValueError("The AEP and level curves must hold the same realizations.")
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and (w.shape != (aep.shape[0],) or bool(np.any(~np.isfinite(w) | (w < 0.0)))):
        raise ValueError("Give one finite, non-negative weight per realization.")
    for k in percentiles:
        if not 0.0 <= float(k) <= 1.0:
            raise ValueError(f"Percentiles lie in [0, 1]; got {k!r}.")
    key = np.arange(aep.shape[0], dtype=np.float64)
    summary = EnsembleSummary()
    summary["mean_aep"] = np.array([_finite_mean(aep[:, j], w) for j in range(aep.shape[1])])
    summary["mean_of_levels"] = np.array([_finite_mean(level[:, j], w) for j in range(level.shape[1])])
    requested = list(BAND_PERCENTILES.items()) + [(f"percentile_{float(k)!r}", float(k)) for k in percentiles]
    if w is None:
        table, _ = column_percentiles(level, [k for _, k in requested])
        for row, (name, _) in enumerate(requested):
            summary[name] = table[row]
    else:
        for name, k in requested:
            summary[name] = np.array([_finite_percentile(level[:, j], k, w, key) for j in range(level.shape[1])])
    summary["nonfinite_levels"] = np.count_nonzero(~np.isfinite(level), axis=0).astype(np.int64)
    summary["nonfinite_aeps"] = np.count_nonzero(~np.isfinite(aep), axis=0).astype(np.int64)
    return summary


def _annual_link(per_event: Any, rate: float, arrivals: Any) -> np.ndarray:
    """Annualize per-event positions under a count law; the water-year-coupled law reads its reference-scale link."""
    if arrivals is not None and not arrivals.is_poisson and arrivals.family == "water-year-coupled":
        # Only an enumerated measure of the reference-scale depth carries this law, whose link is exact there.
        s = np.asarray(per_event, dtype=np.float64)
        return np.asarray(arrivals.with_mean(rate).annual_aep(np.minimum(s, 1.0)), dtype=np.float64)
    return annualize(per_event, rate, arrivals)


def realization_distribution(curve: RealizationCurve, *, arrivals: Any = None) -> Empirical | None:
    """Return a realization's survival function on the annual axis as an RMC.Numerics ``EmpiricalDistribution``.

    Parameters
    ----------
    curve : stochastics.postprocess.measures.RealizationCurve
        The realization curve. An annual-maximum curve gives the distribution of its own plotting positions
        (``RealizationCurve.distribution``: the Numerics sample constructor under naive Monte Carlo, the weighted
        positions under importance sampling; an order-statistic curve also gives its plotting positions, since a
        step read has no interpolating distribution). Otherwise the survival kernel's positions are encoded,
        annualized through the measure's count law when the curve carries a rate.
    arrivals : arrival model, optional
        The measure's count law (``stochastics.transposition.arrivals``); None or Poisson is the Poisson link.

    Returns
    -------
    pynumerics.distributions.Empirical or None
        The distribution in survival orientation, or None when fewer than two routed events exist.
    """
    if curve.distribution is not None:
        return curve.distribution
    prepared = curve.prepared
    if prepared is None or not prepared.has_level_curve:
        return None
    if not math.isfinite(curve.rate):
        return survival.to_empirical(prepared)
    levels = prepared.support_values[::-1]
    positions = _annual_link(prepared.support_positions[::-1], curve.rate, arrivals)
    if prepared.floor_is_atom:
        levels = np.concatenate([levels[:1], levels])
        positions = np.concatenate([positions[:1], _annual_link([prepared.floor_exceedance], curve.rate, arrivals),
                                    positions[1:]])
    table = OrderedPairedData(levels, positions, strict_x=False, x_order=SortOrder.ASCENDING, strict_y=False,
                              y_order=SortOrder.DESCENDING)
    return Empirical.from_paired_data(table)


def expected_curve(curves: Sequence[RealizationCurve], aeps: Any, *, is_logarithmic: bool = False,
                   weights: Any = None, arrivals: Any = None) -> np.ndarray:
    """Return the expected-probability level at each AEP: ``UncertaintyAnalysisResults.ProcessMeanCurve``.

    Parameters
    ----------
    curves : collections.abc.Sequence of RealizationCurve
        The realizations.
    aeps : array_like
        The AEP grid.
    is_logarithmic : bool, default False
        Interpolate the members' levels in log space.
    weights : array_like, optional
        One finite, non-negative weight per realization; the weighted ``ProcessMeanCurve`` overload averages
        ``sum(w F) / sum(w)`` (a zero weight drops the member from the sums and from the value range). Equal
        weights give the unweighted curve bit for bit. None weighs every realization equally.
    arrivals : arrival model, optional
        The measure's count law, which annualizes each member (``realization_distribution``); None is Poisson.

    Returns
    -------
    numpy.ndarray
        The level at each AEP of the curve ``E[F]`` (NaN everywhere when no member has a level curve).

    Raises
    ------
    ValueError
        If the weights are not one finite, non-negative value per realization, or no realization with a level
        curve carries a positive weight.
    """
    grid = np.asarray(aeps, dtype=np.float64)
    members = [realization_distribution(c, arrivals=arrivals) for c in curves]
    if is_logarithmic:
        # A curve's stored distribution is shared with the curve: interpolate a copy in log space.
        for i, member in enumerate(members):
            if member is not None and member.minimum != member.maximum:
                members[i] = member.clone()
                members[i].x_transform = Transform.LOGARITHMIC
    if all(m is None for m in members) or grid.size == 0:
        return np.full(grid.size, math.nan)
    smallest, largest = float(grid.min()), float(grid.max())
    # The value grid spans the members' quantiles from 1 - largest AEP to 1 - smallest AEP (inside UAR's bounds).
    minimum = min(0.001, 1.0 - largest)
    maximum = min(1.0 - 1e-12, max(1.0 - 1e-9, 1.0 - smallest))
    results = UncertaintyAnalysisResults()
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (len(members),) or bool(np.any(~np.isfinite(w) | (w < 0.0))):
            raise ValueError("Give one finite, non-negative weight per realization.")
        if not any(m is not None and v > 0.0 for m, v in zip(members, w.tolist(), strict=True)):
            raise ValueError("At least one realization with a level curve must carry a positive weight.")
    else:
        w = np.ones(len(members))
    active = [m for m, weight in zip(members, w.tolist(), strict=True) if m is not None and weight > 0.0]
    # A common point mass has no value interval to interpolate. Numerics' mean-curve
    # interpolator requires two distinct nodes; preserve the native all-tied end hold.
    tied = active[0].minimum
    if all(m.minimum == tied and m.maximum == tied for m in active):
        return np.full(grid.size, tied)
    if weights is not None:
        return np.asarray(results.process_mean_curve(members, 1.0 - grid, minimum, maximum, weights=w),
                          dtype=np.float64)
    return np.asarray(results.process_mean_curve(members, 1.0 - grid, minimum, maximum), dtype=np.float64)


def summarize(table: Any, measure: Any, targets: tuple[str, ...], level_grids: np.ndarray, aep_grid: np.ndarray,
              per_target: tuple[tuple[RealizationCurve, ...], ...], *, weights: Any = None,
              percentiles: Sequence[float] = ()) -> Any:
    """Build the full-uncertainty ``CurveResult`` of an assembly.

    Parameters
    ----------
    table : stochastics.postprocess.table.EventTable
        The assembled table.
    measure : object
        The measure.
    targets : tuple of str
        The target ids.
    level_grids : numpy.ndarray
        One level grid per target.
    aep_grid : numpy.ndarray
        The AEP grid.
    per_target : tuple of tuple of RealizationCurve
        The realization curves of each target.
    weights : array_like, optional
        One weight per realization (posterior row weights). They weigh the mean AEP, the mean of levels, the bands
        and the expected-probability level (the weighted ``UncertaintyAnalysisResults.ProcessMeanCurve``) alike, so
        both orientations describe the same weighted ensemble. Equal weights give the unweighted expected level
        bit for bit.
    percentiles : collections.abc.Sequence of float, optional
        Extra band levels in [0, 1], summarized as ``percentile_<k>`` beside the fixed bands (``summarize_curves``).

    Returns
    -------
    stochastics.postprocess.assemble.CurveResult
        ``aep_at_level`` the mean AEP, ``level_at_aep`` the expected-probability level, the summaries
        (``mean_of_levels``, ``expected``, the bands, ``nonfinite_levels``, ``support_failure_fraction``), NaN
        standard errors and tail effective sample sizes, and the support-failure flag where a member is excluded.

    Raises
    ------
    ValueError
        If ``weights`` are not one finite, non-negative value per realization, or no realization with a level
        curve carries a positive weight.
    """
    # Equal weights keep the unweighted expected level (the overload would take the same path); others weigh it.
    w = None if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    uniform = w is None or (w.size > 0 and bool(np.all(w == w[0])))
    from stochastics.postprocess.assemble import CurveResult, _provenance  # noqa: PLC0415  (avoids an import cycle)

    is_log = bool(getattr(measure, "is_logarithmic", False))
    summaries: dict[str, list[np.ndarray]] = {}
    for curves in per_target:
        summary = summarize_curves(np.stack([c.aep_at_level for c in curves]),
                                   np.stack([c.level_at_aep for c in curves]), weights=weights,
                                   percentiles=percentiles)
        summary["expected"] = expected_curve(curves, aep_grid, is_logarithmic=is_log,
                                             weights=None if uniform else weights,
                                             arrivals=getattr(measure, "arrivals", None))
        summary["support_failure_fraction"] = summary["nonfinite_levels"] / float(len(curves))
        for name, values in summary.items():
            summaries.setdefault(name, []).append(values)
    stacked = {name: np.stack(values) for name, values in summaries.items()}
    flags = np.where(stacked["nonfinite_levels"] > 0, errors.FLAG_SUPPORT_FAILURE, 0).astype(np.int32)
    nodes = level_grids.shape[1]
    provenance = _provenance(table, measure, level_grids, aep_grid)
    provenance.update({"ensemble_reader": "uncertainty-analysis-results",
                       "level_value_definition": "expected-probability",
                       "uncertainty_method": "realization-ensemble"})
    return CurveResult(
        targets=targets, levels=level_grids, aeps=aep_grid, aep_at_level=stacked["mean_aep"],
        standard_error=np.full((len(targets), nodes), math.nan), ess_event=np.full((len(targets), nodes), math.nan),
        level_at_aep=stacked["expected"], flags=flags,
        unaccounted_mass=np.array([sum(c.unaccounted_mass for c in curves) for curves in per_target]),
        non_exceeding_mass=np.array([sum(c.non_exceeding_mass for c in curves) for curves in per_target]),
        mode=table.mode, measure=measure.name, realizations=per_target, summaries=stacked, provenance=provenance)
