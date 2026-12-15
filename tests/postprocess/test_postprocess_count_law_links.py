"""The ensemble's member distributions and the Predictive mixture annualize through the measure's count law."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.postprocess import measures, survival
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import EventTable
from stochastics.postprocess.uncertainty.ensemble import expected_curve, realization_distribution
from stochastics.transposition.arrivals import NegativeBinomialArrivals

NB = NegativeBinomialArrivals(2.0, 1.3)


def _stratified_curve(rate: float, arrivals=None, seed: int = 4) -> measures.RealizationCurve:
    values = np.random.default_rng(seed).gamma(2.0, 3.0, 200)
    measure = measures.StratifiedAnnual(arrivals=arrivals)
    return measure.curve(values, np.full(200, 1 / 200), np.zeros(200, dtype=int), None, [1.0], [0.1], rate=rate)


def test_a_member_distribution_reads_the_count_law() -> None:
    curve = _stratified_curve(2.5, NB)
    member = realization_distribution(curve, arrivals=NB)
    poisson = realization_distribution(curve)
    prepared = curve.prepared
    expected = NB.with_mean(2.5).annual_aep(np.minimum(prepared.support_positions[::-1], 1.0))
    # The member's positions are the count law's annual probabilities of the kernel's positions.
    levels = prepared.support_values[::-1]
    np.testing.assert_allclose(np.asarray(member.ccdf(levels[1:-1])),
                               np.asarray(expected[1:-1]), rtol=1e-9, atol=1e-14)
    assert not np.allclose(np.asarray(member.ccdf(levels[1:-1])), np.asarray(poisson.ccdf(levels[1:-1])))


def test_the_expected_curve_of_identical_count_law_members_follows_their_law() -> None:
    # UncertaintyAnalysisResults reads the members on its own value grid (about 1 % from a direct read under either
    # law), so the expected curve is compared with the count law's read at that tolerance, and with the Poisson one.
    curve = _stratified_curve(2.5, NB)
    aeps = np.array([0.5, 0.2, 0.1, 0.05])
    expected = expected_curve([curve, curve], aeps, arrivals=NB)
    reread = measures.StratifiedAnnual(arrivals=NB).read(curve.prepared, [1.0], aeps, 2.5).level_at_aep
    np.testing.assert_allclose(expected, reread, rtol=1.5e-2)
    poisson = expected_curve([curve, curve], aeps)
    assert abs(expected[0] - poisson[0]) > 0.1 * abs(poisson[0] - reread[0]) + 0.5


def test_the_predictive_mixture_annualizes_each_group_through_the_count_law() -> None:
    rng = np.random.default_rng(9)
    n = 120
    values = rng.gamma(2.0, 3.0, n)
    groups = np.repeat([0, 1], n // 2)
    rates = np.where(groups == 0, 2.0, 3.0)
    table = EventTable.from_arrays(values, np.full(n, 1 / n), mode="Predictive", event_lambda=rates, ku_group=groups,
                                   targets=["t"])
    levels = np.array([2.0, 5.0, 9.0])
    curve = assemble(table, measures.StratifiedAnnual(arrivals=NB), levels=levels, aeps=[0.1]).realizations[0][0]
    expected = np.zeros(levels.size)
    for g, rate in ((0, 2.0), (1, 3.0)):
        rows = groups == g
        prepared = measures.StratifiedAnnual().prepare(values[rows], np.full(rows.sum(), 1 / rows.sum()),
                                                       np.zeros(rows.sum(), dtype=int), None)
        expected += 0.5 * NB.with_mean(rate).annual_aep(survival.exceedance_at(prepared, levels))
    np.testing.assert_allclose(curve.aep_at_level, expected, rtol=1e-12)
    poisson = assemble(table, measures.StratifiedAnnual(), levels=levels, aeps=[0.1]).realizations[0][0]
    assert not np.allclose(curve.aep_at_level, poisson.aep_at_level)
    assert pytest.approx(1.0) == 1.0
