"""The storm-count rate interval: Lambda ~ Gamma((n + 1) Lambda_p / c, rate (n + 1) / c), read back through the curve.

The ERL derivation's card 7 (2026-11-17) adopted it for SST curves: the curve estimates a rate from every storm, so the annual
Beta over-covers the frequent AEPs by g(p) = p / ((1 - p)(-ln(1 - p))), and c = rate Y / N counts the catalog's actual storms.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from stochastics.postprocess import measures
from stochastics.postprocess.uncertainty.beta import annual_levels, beta_limits_at_erl
from stochastics.postprocess.uncertainty.rate import (
    RATE_METHOD,
    RATE_STATUSES,
    storm_rate_aep_quantiles,
    storm_rate_limits,
)

AEPS = np.array([0.95, 0.8, 0.5, 0.2, 0.1, 0.04, 0.02, 0.01])


def pairs_curve(rate: float = 30.0) -> tuple[measures.EnumeratedPairs, measures.RealizationCurve]:
    rng = np.random.default_rng(5)
    depths = np.sort(rng.gamma(2.0, 0.6, 4000))
    measure = measures.EnumeratedPairs()
    return measure, measure.curve(depths, np.full(depths.size, 1.0 / depths.size), rate, [0.0], AEPS)


def test_the_quantiles_are_the_gamma_law_of_the_rate():
    # Arrange
    n, c = 116.0, 1.16
    lam = -np.log1p(-AEPS)

    # Act
    low = storm_rate_aep_quantiles(0.05, AEPS, n, c)
    high = storm_rate_aep_quantiles(0.95, AEPS, n, c)

    # Assert
    shape, scale = (n + 1.0) * lam / c, c / (n + 1.0)
    np.testing.assert_allclose(low, 1.0 - np.exp(-stats.gamma.ppf(0.05, shape, scale=scale)), rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(high, 1.0 - np.exp(-stats.gamma.ppf(0.95, shape, scale=scale)), rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(stats.gamma.mean(shape, scale=scale), lam, rtol=1e-14)
    np.testing.assert_allclose(stats.gamma.var(shape, scale=scale), c * lam / (n + 1.0), rtol=1e-14)


def test_c_one_is_card_fives_rate_interval():
    n = 45.0
    lam = -np.log1p(-AEPS)
    expected = 1.0 - np.exp(-stats.gamma.ppf(0.05, (n + 1.0) * lam, scale=1.0 / (n + 1.0)))
    np.testing.assert_allclose(storm_rate_aep_quantiles(0.05, AEPS, n, 1.0), expected, rtol=1e-10, atol=1e-14)


def test_the_quantiles_are_nan_outside_their_range():
    out = storm_rate_aep_quantiles(0.05, np.array([0.0, 0.5, 1.0]), 45.0, 1.0)
    assert np.isnan(out[0]) and np.isfinite(out[1]) and np.isnan(out[2])
    with pytest.raises(ValueError, match="record_years"):
        storm_rate_aep_quantiles(0.05, AEPS, 0.0, 1.0)
    with pytest.raises(ValueError, match="rate_c"):
        storm_rate_aep_quantiles(0.05, AEPS, 45.0, 0.0)


def test_given_aeps_are_kept_exactly():
    # 1 / (1 / p) differs from p in the last bit for some p: a product keyed by AEP must carry the caller's grid, or
    # a reader matching rows by AEP drops its limits there.
    aeps = np.geomspace(0.95, 1e-3, 100)
    assert bool(np.any(1.0 / (1.0 / aeps) != aeps))
    measure, curve = pairs_curve()

    limits = storm_rate_limits(curve, measure, erl_years=116.0, rate_c=1.0, aeps=aeps)

    np.testing.assert_array_equal(limits.aeps, aeps)
    np.testing.assert_array_equal(limits.return_periods, 1.0 / aeps)
    np.testing.assert_array_equal(limits.point, annual_levels(curve, measure, aeps))


def test_given_return_periods_keep_their_grid():
    measure, curve = pairs_curve()
    periods = np.array([2.0, 10.0, 100.0])

    limits = storm_rate_limits(curve, measure, erl_years=116.0, rate_c=1.0, return_periods=periods)

    np.testing.assert_array_equal(limits.return_periods, periods)
    np.testing.assert_array_equal(limits.aeps, 1.0 / periods)


def test_the_limits_bracket_the_curve_and_read_it_back():
    # Arrange
    measure, curve = pairs_curve()

    # Act
    limits = storm_rate_limits(curve, measure, erl_years=116.0, rate_c=1.16, aeps=AEPS)

    # Assert
    np.testing.assert_array_equal(limits.point, annual_levels(curve, measure, AEPS))
    assert np.all(limits.lower <= limits.point) and np.all(limits.point <= limits.upper)
    np.testing.assert_array_equal(limits.lower, annual_levels(curve, measure, limits.aep_common))
    assert set(limits.statuses) <= set(RATE_STATUSES)
    assert limits.provenance["uncertainty_method"] == "storm-rate" and limits.provenance["rate_method"] == RATE_METHOD
    assert limits.provenance["rate_c"] == 1.16 and limits.provenance["erl_years_input"] == 116.0
    assert limits.provenance["overlap"] is False


def test_the_overlap_factors_set_each_rows_record():
    measure, curve = pairs_curve()
    factors = np.linspace(0.8, 1.3, AEPS.size)
    limits = storm_rate_limits(curve, measure, erl_years=100.0, rate_c=1.0, aeps=AEPS, overlap=factors)
    np.testing.assert_allclose(limits.record_years, 100.0 * factors, rtol=1e-15)
    single = storm_rate_limits(curve, measure, erl_years=100.0 * factors[3], rate_c=1.0, aeps=AEPS[3:4])
    assert limits.lower[3] == single.lower[0] and limits.upper[3] == single.upper[0]
    assert limits.provenance["overlap"] is True
    with pytest.raises(ValueError, match="overlap"):
        storm_rate_limits(curve, measure, erl_years=100.0, rate_c=1.0, aeps=AEPS, overlap=factors[:3])


def test_the_rate_interval_is_narrower_than_the_beta_at_frequent_aeps():
    # g(p) = p / ((1 - p)(-ln(1 - p))) exceeds 1 at every p, and is 6.3 at 0.95.
    measure, curve = pairs_curve()
    rate = storm_rate_limits(curve, measure, erl_years=45.0, rate_c=1.0, aeps=AEPS[:3])
    beta = beta_limits_at_erl(curve, measure, erl_years=45.0, aeps=AEPS[:3])
    assert np.all(rate.upper - rate.lower < beta.upper - beta.lower)


def test_the_ends_never_raise_and_carry_a_status():
    measure, curve = pairs_curve(rate=2.0)
    limits = storm_rate_limits(curve, measure, erl_years=1.0, rate_c=3.0, aeps=np.array([1.0, 0.5, 1e-6]))
    assert limits.statuses[0] == "unresolved_parameters"
    assert limits.statuses[2] == "finite_empirical_endpoint"
    assert limits.upper[2] == float(curve.prepared.support_values[0])


@pytest.mark.parametrize("bad", [{"erl_years": math.nan}, {"rate_c": -1.0}, {"level": 1.0}])
def test_bad_inputs_are_refused(bad):
    measure, curve = pairs_curve()
    arguments = {"erl_years": 45.0, "rate_c": 1.0, "aeps": AEPS, "level": 0.9} | bad
    with pytest.raises(ValueError):
        storm_rate_limits(curve, measure, **arguments)
