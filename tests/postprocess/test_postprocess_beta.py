"""Annual-scale Beta limits at an input equivalent record length: the order-statistic law, read through every measure."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from stochastics.postprocess import errors, measures
from stochastics.postprocess.uncertainty.beta import (
    BETA_STATUSES,
    annual_beta_aep_quantiles,
    annual_beta_quantiles,
    annual_levels,
    beta_limits_at_erl,
)
from stochastics.transposition.arrivals import NegativeBinomialArrivals

AEPS = np.array([0.5, 0.2, 0.1, 0.04, 0.02, 0.01])


def _pairs_curve(rate: float, arrivals=None) -> measures.RealizationCurve:
    """A small enumerated-pair curve at a given rate."""
    depths = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0])
    masses = np.array([0.3, 0.2, 0.2, 0.15, 0.1, 0.05])
    return measures.EnumeratedPairs(arrivals=arrivals).curve(depths, masses, rate, [0.0], AEPS)


def _cells_curve(count_law: str) -> tuple[measures.WaterYearCells, measures.RealizationCurve]:
    """A water-year cell curve over eight cells of thirty events."""
    rng = np.random.default_rng(11)
    cells = np.repeat(np.arange(8), 30)
    values = rng.gamma(2.0, 2.0, cells.size)
    measure = measures.WaterYearCells(count_law=count_law)
    levels = np.linspace(0.5, 20.0, 40)
    curve = measure.curve(values, np.ones(cells.size), np.zeros(cells.size), np.full(cells.size, -1), cells, 8,
                          levels, AEPS, rate=3.0)
    return measure, curve


def _cases() -> list[tuple[str, object, measures.RealizationCurve]]:
    """One curve of every measure, links and count laws included."""
    rng = np.random.default_rng(3)
    values = rng.gamma(2.0, 5.0, 300)
    nb = NegativeBinomialArrivals(3.0, 2.0)
    maxima = rng.gamma(2.0, 3.0, 300)
    cases = [("pairs-poisson", measures.EnumeratedPairs(), _pairs_curve(2.0)),
             ("pairs-negative-binomial", measures.EnumeratedPairs(arrivals=nb), _pairs_curve(2.0, nb))]
    for name, arrivals, rate in (("stratified-poisson", None, 3.0), ("stratified-negative-binomial", nb, 3.0),
                                 ("stratified-identity", None, math.nan)):
        measure = measures.StratifiedAnnual(arrivals=arrivals)
        cases.append((name, measure, measure.curve(values, np.full(300, 1 / 300), np.zeros(300, dtype=int), None,
                                                   [1.0], AEPS, rate=rate)))
    poisson = measures.PoissonEvents()
    cases.append(("poisson-events", poisson, poisson.curve(maxima, np.zeros(300), [1.0], AEPS)))
    for name, measure in (("annual-plotting", measures.AnnualMaximum()),
                          ("annual-order-statistic", measures.AnnualMaximum(inversion="order-statistic"))):
        cases.append((name, measure, measure.curve(maxima, [1.0], AEPS)))
    for law in ("poisson", "annual"):
        measure, curve = _cells_curve(law)
        cases.append((f"cells-{law}", measure, curve))
    return cases


def test_quantiles_are_the_order_statistic_law() -> None:
    # Against SciPy's Beta(a, b) at the annual shapes, and at Weibull positions against the exact law of the k-th
    # smallest of n maxima, Beta(k, n + 1 - k).
    n = 44.0
    for f in (0.05, 0.5, 0.95):
        expected = stats.beta.ppf(f, (n + 1) * (1 - AEPS), (n + 1) * AEPS)
        np.testing.assert_allclose(annual_beta_quantiles(f, AEPS, n), expected, rtol=1e-10, atol=1e-13)
    k = np.arange(1, 45)
    weibull = 1.0 - k / (n + 1.0)
    np.testing.assert_allclose(annual_beta_quantiles(0.05, weibull, n), stats.beta.ppf(0.05, k, n + 1 - k),
                               rtol=1e-10, atol=1e-13)


def test_quantiles_are_nan_outside_the_open_unit_interval() -> None:
    out = annual_beta_quantiles(0.05, np.array([0.0, 0.5, 1.0]), 10.0)
    assert math.isnan(out[0]) and math.isnan(out[2]) and 0.0 < out[1] < 1.0
    assert isinstance(annual_beta_quantiles(0.5, 0.5, 1.0), float)
    with pytest.raises(ValueError, match="erl_years"):
        annual_beta_quantiles(0.5, 0.5, 0.0)


@pytest.mark.parametrize("case", range(len(_cases())), ids=[c[0] for c in _cases()])
def test_every_measure_reads_its_limits_through_its_own_annual_read(case: int) -> None:
    name, measure, curve = _cases()[case]
    result = beta_limits_at_erl(curve, measure, erl_years=45.0, aeps=AEPS)
    # The point is the curve's own level at each AEP, and each limit is the same read at the limit's AEP.
    np.testing.assert_array_equal(result.point, curve.level_at_aep)
    np.testing.assert_array_equal(result.lower, annual_levels(curve, measure, result.aep_common))
    np.testing.assert_array_equal(result.upper, annual_levels(curve, measure, result.aep_rare))
    # Each limit's AEP comes from the small side of the law (the tail as the function forms it from the 0.90 level):
    # the exceedance-side quantile where it is at most 1/2, else one minus the non-exceedance quantile.
    tail = (1.0 - 0.90) / 2.0
    for aep, q, u in ((result.aep_common, 1.0 - tail, annual_beta_quantiles(tail, AEPS, 45.0)),
                      (result.aep_rare, tail, annual_beta_quantiles(1.0 - tail, AEPS, 45.0))):
        x = annual_beta_aep_quantiles(q, AEPS, 45.0)
        np.testing.assert_array_equal(aep, np.where(x <= 0.5, x, 1.0 - u))
    # The old 1 - u formula carries an absolute error of a few units of 1e-16, a large relative error at rare AEPs.
    np.testing.assert_allclose(result.aep_common, 1.0 - annual_beta_quantiles(tail, AEPS, 45.0), rtol=0, atol=4e-16)
    np.testing.assert_allclose(result.aep_rare, 1.0 - annual_beta_quantiles(1.0 - tail, AEPS, 45.0), rtol=0, atol=4e-16)
    assert bool(np.all(result.aep_rare < AEPS)) and bool(np.all(AEPS < result.aep_common))
    finite = np.isfinite(result.lower) & np.isfinite(result.upper)
    assert bool(np.all(result.lower[finite] <= result.point[finite]))
    assert bool(np.all(result.point[finite] <= result.upper[finite]))
    assert set(result.statuses) <= set(BETA_STATUSES)


def test_the_limits_need_no_rate_and_no_hit_fraction() -> None:
    # The annual law serves the annual-maximum measure with no declared rate, and the event-scale arguments are gone.
    maxima = np.random.default_rng(5).gamma(2.0, 3.0, 400)
    measure = measures.AnnualMaximum()
    curve = measure.curve(maxima, [1.0], AEPS)
    assert beta_limits_at_erl(curve, measure, erl_years=60.0, aeps=AEPS).statuses.count("available") >= 1
    for keyword in ("rate", "hit_fraction", "saturation"):
        with pytest.raises(TypeError):
            beta_limits_at_erl(curve, measure, erl_years=60.0, aeps=AEPS, **{keyword: 1.0})


def test_provenance_carries_the_record_length_only() -> None:
    result = beta_limits_at_erl(_pairs_curve(2.0), measures.EnumeratedPairs(), erl_years=40.0, aeps=AEPS,
                                erl_provenance="explicit hypothetical input")
    assert result.provenance["uncertainty_method"] == "beta-erl"
    assert result.provenance["erl_years_input"] == 40.0
    assert result.provenance["erl_provenance"] == "explicit hypothetical input"
    for gone in ("n_eff_events", "basin_hit_rate", "hit_fraction"):
        assert gone not in result.provenance
        assert not hasattr(result, gone)


def test_a_limit_at_the_catalog_ceiling_is_a_finite_empirical_endpoint() -> None:
    result = beta_limits_at_erl(_pairs_curve(2.0), measures.EnumeratedPairs(), erl_years=10.0,
                                return_periods=[2.0, 1000.0])
    assert result.statuses[-1] == "finite_empirical_endpoint"
    assert result.upper[-1] == 8.0
    assert result.flags[-1] & errors.FLAG_FINITE_EMPIRICAL_ENDPOINT
    assert not result.flags[-1] & errors.FLAG_SATURATED


def test_beta_limits_refuse_missing_inputs_and_other_measures() -> None:
    curve = _pairs_curve(1.0)
    with pytest.raises(ValueError, match="erl_years"):
        beta_limits_at_erl(curve, measures.EnumeratedPairs(), erl_years=math.nan, return_periods=[10.0])
    with pytest.raises(ValueError, match="exactly one"):
        beta_limits_at_erl(curve, measures.EnumeratedPairs(), erl_years=10.0)
    with pytest.raises(ValueError, match="level"):
        beta_limits_at_erl(curve, measures.EnumeratedPairs(), erl_years=10.0, aeps=[0.1], level=1.0)
    with pytest.raises(ValueError, match="measures"):
        beta_limits_at_erl(curve, object(), erl_years=10.0, aeps=[0.1])


def test_a_return_period_of_one_year_is_unresolved() -> None:
    result = beta_limits_at_erl(_pairs_curve(0.1), measures.EnumeratedPairs(), erl_years=500.0, return_periods=[1.0])
    assert result.statuses == ("unresolved_beta_parameters",) and math.isnan(result.lower[0])
