"""The water-year cell estimator: closed forms, calibration of its standard errors, refusals and diagnostics.

The synthetic worlds have known answers. In the conditional-Poisson world a cell ``c`` holds exponential event
responses of scale ``theta_c`` arriving at rate ``lambda``, so ``P(annual max > q) = mean_c 1 - exp(-lambda
exp(-q / theta_c))``. Importance sampling draws from a wider exponential and carries the exact likelihood ratio;
stratified sampling splits each cell's law at a fixed quantile with known masses. The fragility case is the report
RMC-TR-2026-02 verification case: annual-maximum load GEV(70, 15, 0.05) from Poisson(10) generalized Pareto
events against a Normal(140, 30) capacity drawn once per year, annual failure probability 0.0522.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pynumerics.distributions import GeneralizedExtremeValue, GeneralizedPareto, Normal
from pynumerics.integration import integrate_adaptive_gauss_kronrod

from stochastics.sampling.cells import (
    CELL_WARNING_DEGENERATE,
    CELL_WARNING_DOMINANT,
    CellEstimate,
    cell_diagnostics,
    estimate_cells,
    poisson_product_check,
)

RATE = 3.0
THETAS = np.array([1.0, 2.0, 4.0])
LEVELS = np.array([1.0, 3.0, 6.0, 10.0])


def _exact(levels: np.ndarray, thetas: np.ndarray = THETAS, rate: float = RATE) -> np.ndarray:
    """The exact annual exceedance of the conditional-Poisson exponential world."""
    return np.mean(1.0 - np.exp(-rate * np.exp(-levels[None, :] / thetas[:, None])), axis=0)


def _plain_world(rng: np.random.Generator, per_cell: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit-weight events, ``per_cell`` in each cell."""
    cells = np.repeat(np.arange(THETAS.size), per_cell)
    return cells, rng.exponential(THETAS[cells])


def _importance_world(rng: np.random.Generator, per_cell: int, widen: float = 3.0):
    """Events from Exponential(widen * theta) with the exact ratio p / q to Exponential(theta)."""
    cells = np.repeat(np.arange(THETAS.size), per_cell)
    proposal = widen * THETAS[cells]
    values = rng.exponential(proposal)
    weights = (proposal / THETAS[cells]) * np.exp(-values / THETAS[cells] + values / proposal)
    return cells, values, weights


# region Closed forms


def test_unit_weights_recover_the_conditional_poisson_curve() -> None:
    # Arrange: 40,000 plain events a cell
    rng = np.random.default_rng(1)
    cells, values = _plain_world(rng, 40_000)

    # Act
    estimate = estimate_cells(cells, values, LEVELS, rate=RATE)

    # Assert: within four standard errors of the exact curve, and the standard errors are positive
    exact = _exact(LEVELS)
    assert isinstance(estimate, CellEstimate)
    assert np.all(estimate.standard_error > 0.0)
    assert np.all(np.abs(estimate.probability - exact) <= 4.0 * estimate.standard_error)


def test_cell_probability_is_the_event_exceedance_share_of_each_cell() -> None:
    # Arrange: hand-built cells; cell 0 has 1 of 4 above 2, cell 1 has 3 of 4
    cells = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    values = np.array([1.0, 1.5, 0.5, 3.0, 4.0, 5.0, 0.1, 6.0])

    # Act
    estimate = estimate_cells(cells, values, np.array([2.0]), rate=2.0)

    # Assert: P_c, then 1 - exp(-lambda P_c), averaged with equal cell masses
    np.testing.assert_allclose(estimate.cell_probability[:, 0], [0.25, 0.75], rtol=0, atol=1e-15)
    expected = 0.5 * ((1.0 - math.exp(-0.5)) + (1.0 - math.exp(-1.5)))
    assert estimate.probability[0] == pytest.approx(expected, rel=1e-15)


def test_annual_count_law_averages_the_cell_probabilities() -> None:
    # Arrange: one event a year (the parametric annual layout), unequal cell masses
    cells = np.array([0, 0, 1, 1, 1, 1])
    values = np.array([1.0, 3.0, 0.0, 0.0, 5.0, 5.0])

    # Act
    estimate = estimate_cells(cells, values, np.array([2.0]), count_law="annual", cell_masses=np.array([0.25, 0.75]))

    # Assert: 0.25 * 0.5 + 0.75 * 0.5, and no plug-in correction under the annual law
    assert estimate.probability[0] == pytest.approx(0.5, rel=1e-15)
    assert estimate.plugin_correction[0] == 0.0


def test_importance_weights_recover_the_curve_and_their_errors_are_calibrated() -> None:
    # Arrange: 300 replicate runs of 2,000 importance-sampled events a cell
    rng = np.random.default_rng(2)
    exact = _exact(LEVELS)
    z = []
    for _ in range(300):
        cells, values, weights = _importance_world(rng, 2_000)
        estimate = estimate_cells(cells, values, LEVELS, weights=weights, rate=RATE)
        z.append((estimate.probability - exact) / estimate.standard_error)
    z = np.asarray(z)

    # Assert: the replicate z-scores are centred and of unit spread (the delta-method SE is honest)
    assert np.all(np.abs(z.mean(axis=0)) < 0.25)
    assert np.all(np.abs(z.std(axis=0, ddof=1) - 1.0) < 0.15)


def test_stratified_cells_recover_the_curve_with_known_stratum_masses() -> None:
    # Arrange: each cell's law split at its median; 500 events in the lower half, 500 in the upper
    rng = np.random.default_rng(3)
    per = 500
    cells = np.repeat(np.arange(THETAS.size), 2 * per)
    strata = np.tile(np.repeat([0, 1], per), THETAS.size)
    u = rng.random(cells.size)
    u = np.where(strata == 0, 0.5 * u, 0.5 + 0.5 * u)
    values = -THETAS[cells] * np.log1p(-u)
    z = []
    for _ in range(200):
        u = rng.random(cells.size)
        u = np.where(strata == 0, 0.5 * u, 0.5 + 0.5 * u)
        values = -THETAS[cells] * np.log1p(-u)
        estimate = estimate_cells(cells, values, LEVELS, strata=strata, stratum_masses=np.array([0.5, 0.5]),
                                  rate=RATE)
        z.append((estimate.probability - _exact(LEVELS)) / estimate.standard_error)
    z = np.asarray(z)

    # Assert
    assert np.all(np.abs(z.mean(axis=0)) < 0.3)
    assert np.all(np.abs(z.std(axis=0, ddof=1) - 1.0) < 0.2)


def test_the_plugin_correction_is_the_second_order_term_of_the_concave_link() -> None:
    # Arrange: one cell, unit weights, 50 events: Var(P_c) = P(1 - P) / (n - 1) by the stratified rule
    cells = np.zeros(50, dtype=np.int64)
    values = np.r_[np.full(10, 5.0), np.zeros(40)]

    # Act
    estimate = estimate_cells(cells, values, np.array([1.0]), rate=4.0)

    # Assert: B = 0.5 exp(-lambda P) lambda^2 Var, relative to the estimate
    p, n = 0.2, 50
    variance = p * (1.0 - p) / (n - 1)
    b = 0.5 * math.exp(-4.0 * p) * 16.0 * variance
    assert estimate.plugin_correction[0] == pytest.approx(b, rel=1e-13)
    assert estimate.relative_plugin_correction[0] == pytest.approx(b / (1.0 - math.exp(-0.8)), rel=1e-13)
    assert estimate.standard_error[0] == pytest.approx(math.exp(-0.8) * 4.0 * math.sqrt(variance), rel=1e-13)


def test_the_corrected_estimate_removes_the_plugin_bias_over_replicates() -> None:
    # Arrange: small cells (40 events), where the concave link biases the plug-in low
    rng = np.random.default_rng(4)
    level, exact = np.array([2.0]), _exact(np.array([2.0]), rate=8.0)
    plain, corrected = [], []
    for _ in range(4000):
        cells, values = _plain_world(rng, 40)
        estimate = estimate_cells(cells, values, level, rate=8.0)
        plain.append(estimate.probability[0])
        corrected.append(estimate.probability[0] + estimate.plugin_correction[0])

    # Assert: the plug-in runs low by about B; adding B leaves a bias far smaller than the plug-in's
    plain_bias = np.mean(plain) - exact[0]
    corrected_bias = np.mean(corrected) - exact[0]
    se = np.std(plain, ddof=1) / math.sqrt(len(plain))
    assert plain_bias < -3.0 * se
    assert abs(corrected_bias) < abs(plain_bias) / 3.0


def test_ess_annual_is_the_binomial_equivalent_year_count() -> None:
    # Arrange: one cell, annual law, 101 unit-weight years: SE^2 = P (1 - P) / (n - 1)
    cells = np.zeros(101, dtype=np.int64)
    values = np.r_[np.ones(30), np.zeros(71)]

    # Act
    estimate = estimate_cells(cells, values, np.array([0.5, 2.0]), count_law="annual")

    # Assert: ESS = n - 1 where the estimate is interior, NaN where it is degenerate
    assert estimate.ess_annual[0] == pytest.approx(100.0, rel=1e-12)
    assert math.isnan(estimate.ess_annual[1])


def test_one_positive_exceedance_still_has_one_effective_event_when_its_square_underflows() -> None:
    result = estimate_cells([0, 0], [1., 0.], [.5], count_law="annual", weights=[1e-200, 1.])
    assert result.probability[0] == pytest.approx(1e-200, rel=1e-12, abs=0.)
    assert result.ess_event[0] == 1.


def test_exceedances_only_in_a_zero_mass_stratum_have_zero_effective_size() -> None:
    # A replicate reads one stratum at a time, assigning zero mass to the other strata.
    with np.errstate(invalid="raise", divide="raise"):
        result = estimate_cells([0] * 4, [0., 0., 2., 2.], [1.], count_law="annual",
                                strata=[0, 0, 1, 1], stratum_masses=[1., 0.])
    assert result.probability[0] == 0.
    assert result.ess_event[0] == 0.


def test_ess_event_is_the_kish_size_of_the_exceeding_contributions() -> None:
    # Arrange: two cells of equal mass; the exceeding events carry contributions 0.5/2, 0.5/2 and 0.5/4
    cells = np.array([0, 0, 1, 1, 1, 1])
    values = np.array([5.0, 5.0, 5.0, 0.0, 0.0, 0.0])

    # Act
    estimate = estimate_cells(cells, values, np.array([1.0]), rate=1.0)

    # Assert
    c = np.array([0.25, 0.25, 0.125])
    assert estimate.ess_event[0] == pytest.approx(c.sum() ** 2 / np.dot(c, c), rel=1e-14)


# endregion

# region Fragility pseudo-years (Monte Carlo groups)


def _event_gpa() -> GeneralizedPareto:
    """The report's conditional event law (Madsen): GEV(70, 15, 0.05) annual maxima from Poisson(10) events."""
    location, scale, shape, rate = 70.0, 15.0, 0.05, 10.0
    return GeneralizedPareto(location - scale / shape * (1.0 - rate ** -shape), scale * rate ** -shape, -shape)


def _exact_apf() -> float:
    """The exact per-year APF: int P(annual max > r) dF_R(r) by RMC.Numerics quadrature."""
    annual, capacity = GeneralizedExtremeValue(70.0, 15.0, -0.05), Normal(140.0, 30.0)
    result = integrate_adaptive_gauss_kronrod(lambda r: float(annual.ccdf(r)) * float(capacity.pdf(r)),
                                              float(capacity.inverse_cdf(1e-15)), float(capacity.inverse_cdf(1 - 1e-15)))
    return float(result.value)


def test_pseudo_year_capacity_groups_recover_the_report_annual_failure_probability() -> None:
    # Arrange: one water-year cell split into M pseudo-years, each with one capacity draw shared by its events
    rng = np.random.default_rng(5)
    pseudo_years, per_year = 4000, 60
    capacity = np.asarray(Normal(140.0, 30.0).inverse_cdf(rng.random(pseudo_years)), dtype=np.float64)
    cells = np.repeat(np.arange(pseudo_years), per_year)
    loads = np.asarray(_event_gpa().inverse_cdf(rng.random(cells.size)), dtype=np.float64)
    failures = (loads >= capacity[cells]).astype(np.float64)

    # Act: the failure flag is the response, and the pseudo-years form one Monte Carlo group
    estimate = estimate_cells(cells, failures, np.array([0.5]), rate=10.0, groups=np.zeros(pseudo_years, np.int64))

    # Assert: the exact value is the report's 0.0522, and the estimate is within four standard errors of it
    exact = _exact_apf()
    assert exact == pytest.approx(0.0522, abs=5e-5)
    assert abs(estimate.probability[0] - exact) <= 4.0 * estimate.standard_error[0]


def test_group_standard_error_is_the_between_member_spread() -> None:
    # Arrange: two cells in one group, each with a known g
    cells = np.array([0, 0, 1, 1])
    values = np.array([1.0, 0.0, 1.0, 1.0])

    # Act
    estimate = estimate_cells(cells, values, np.array([0.5]), count_law="annual", groups=np.array([0, 0]))

    # Assert: members g = 0.5 and 1.0, so SE = (sum of masses) sqrt(var / M) = sqrt(0.125 / 2)
    assert estimate.probability[0] == pytest.approx(0.75, rel=1e-15)
    assert estimate.standard_error[0] == pytest.approx(math.sqrt(0.125 / 2.0), rel=1e-14)


# endregion

# region Unbiased check


def test_the_poisson_product_check_is_unbiased_where_the_plugin_is_not() -> None:
    # Arrange: small cells where the plug-in bias is visible
    rng = np.random.default_rng(6)
    level, exact = np.array([2.0]), _exact(np.array([2.0]), rate=8.0)[0]
    checks = []
    for _ in range(3000):
        cells, values = _plain_world(rng, 400)
        checks.append(poisson_product_check(cells, values, level, rate=8.0, seed=int(rng.integers(1 << 31)))[0])
    checks = np.asarray(checks)

    # Assert: the product estimator's mean is the exact value within four of its own standard errors
    se = checks.std(ddof=1) / math.sqrt(checks.size)
    assert abs(checks.mean() - exact) <= 4.0 * se


# endregion

# region Diagnostics


def test_cell_diagnostics_report_kish_ess_and_warnings() -> None:
    # Arrange: cell 0 balanced; cell 1 dominated by one weight
    cells = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    weights = np.array([1.0, 1.0, 1.0, 1.0, 100.0, 1.0, 1.0, 1.0])

    # Act
    table = cell_diagnostics(cells, weights)

    # Assert: one row per cell and a run-level row (cell -1)
    by_cell = {int(c): i for i, c in enumerate(table["cell"])}
    assert table["ess"][by_cell[0]] == pytest.approx(4.0, rel=1e-15)
    assert table["ess"][by_cell[1]] == pytest.approx(103.0 ** 2 / 10003.0, rel=1e-14)
    assert table["warning"][by_cell[0]] == 0
    assert table["warning"][by_cell[1]] & CELL_WARNING_DOMINANT
    assert -1 in by_cell


def test_cell_diagnostics_flag_a_degenerate_cell() -> None:
    # Arrange: one weight carries everything among 100 events
    cells = np.zeros(100, dtype=np.int64)
    weights = np.r_[1e6, np.ones(99)]

    # Act
    table = cell_diagnostics(cells, weights)

    # Assert
    assert table["warning"][0] & CELL_WARNING_DEGENERATE


# endregion

# region Refusals


@pytest.mark.parametrize("kwargs, message", [
    ({"rate": -1.0}, "rate"),
    ({"count_law": "annual", "rate": 1.0}, "rate"),
    ({"count_law": "binomial"}, "count_law"),
    ({"weights": np.array([1.0, -1.0, 1.0, 1.0])}, "weights"),
    ({"cell_masses": np.array([0.5, 0.6])}, "cell_masses"),
    ({"strata": np.array([0, 1, 0, 1]), "stratum_masses": np.array([0.5, 0.4])}, "stratum_masses"),
])
def test_invalid_arguments_are_refused(kwargs: dict, message: str) -> None:
    # Arrange
    cells, values = np.array([0, 0, 1, 1]), np.array([1.0, 2.0, 3.0, 4.0])
    kwargs = {"rate": 1.0, **kwargs} if kwargs.get("count_law", "poisson") == "poisson" else kwargs

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        estimate_cells(cells, values, np.array([1.0]), **kwargs)


def test_a_positive_mass_cell_without_events_is_refused() -> None:
    # Arrange: three cell masses, events only in cells 0 and 1
    with pytest.raises(ValueError, match="cell 2"):
        estimate_cells(np.array([0, 0, 1, 1]), np.ones(4), np.array([0.5]), rate=1.0,
                       cell_masses=np.full(3, 1.0 / 3.0))


def test_a_stratum_with_one_event_is_refused() -> None:
    # Arrange: the variance of a one-event stratum is not estimable
    with pytest.raises(ValueError, match="at least two"):
        estimate_cells(np.array([0, 0, 0]), np.ones(3), np.array([0.5]), rate=1.0, strata=np.array([0, 0, 1]),
                       stratum_masses=np.array([0.5, 0.5]))


# endregion


# region Ordinary importance sampling


def test_ordinary_shares_are_the_mean_weighted_indicator_with_its_sample_variance() -> None:
    # Arrange: one cell, exact ratios (2, 0.5, 1, 0.5) and one exceedance at the ratio-0.5 event
    cells = np.zeros(4, dtype=np.int64)
    values = np.array([1.0, 5.0, 1.0, 0.0])
    weights = np.array([2.0, 0.5, 1.0, 0.5])

    # Act
    estimate = estimate_cells(cells, values, np.array([2.0]), weights=weights, count_law="annual",
                              normalization="ordinary")

    # Assert: P = mean(w 1(x > q)) = 0.125; Var = sum (w I - P)^2 / (n (n - 1))
    terms = weights * (values > 2.0)
    assert estimate.probability[0] == pytest.approx(0.125, rel=1e-15)
    assert estimate.standard_error[0] ** 2 == pytest.approx(np.sum((terms - 0.125) ** 2) / 12.0, rel=1e-14)


def test_ordinary_estimates_are_unbiased_where_self_normalized_ones_are_not() -> None:
    # Arrange: small cells (25 events) of the importance world under the annual law, 4,000 replicates
    rng = np.random.default_rng(31)
    levels = np.array([4.0, 8.0])
    exact = np.mean(np.exp(-levels[None, :] / THETAS[:, None]), axis=0)
    ordinary, normalized = [], []
    for _ in range(4_000):
        cells, values, weights = _importance_world(rng, 25, widen=4.0)
        ordinary.append(estimate_cells(cells, values, levels, weights=weights, count_law="annual",
                                       normalization="ordinary").probability)
        normalized.append(estimate_cells(cells, values, levels, weights=weights, count_law="annual").probability)
    ordinary, normalized = np.array(ordinary), np.array(normalized)

    # Act
    z_ordinary = (ordinary.mean(axis=0) - exact) / (ordinary.std(axis=0, ddof=1) / math.sqrt(len(ordinary)))
    z_normalized = (normalized.mean(axis=0) - exact) / (normalized.std(axis=0, ddof=1) / math.sqrt(len(normalized)))

    # Assert: the ordinary estimator is centred; the self-normalized one carries its O(1/n) bias
    assert np.all(np.abs(z_ordinary) <= 3.5)
    assert np.any(np.abs(z_normalized) > 5.0)


def test_ordinary_stratified_cells_take_their_masses_from_the_caller() -> None:
    # Arrange: two strata of equal-ratio events; the masses are not the weight sums
    cells = np.zeros(8, dtype=np.int64)
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    values = np.array([0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 0.0, 0.0])

    # Act
    estimate = estimate_cells(cells, values, np.array([1.0]), strata=strata, stratum_masses=[0.8, 0.2],
                              count_law="annual", normalization="ordinary")

    # Assert: 0.8 * 1/4 + 0.2 * 2/4
    assert estimate.probability[0] == pytest.approx(0.3, rel=1e-15)


def test_an_unknown_normalization_is_refused() -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="normalization"):
        estimate_cells(np.zeros(2, dtype=np.int64), np.zeros(2), np.array([1.0]), count_law="annual",
                       normalization="exact")


# endregion


def test_the_poisson_product_check_is_unbiased_under_strongly_unequal_exact_ratios():
    # Arrange: target P(x = 1) = 0.1 drawn at 0.5, so the exact ratios are 0.2 and 1.8; 40 events, rate 8.
    rate, n, replicates = 8.0, 40, 20_000
    rng = np.random.default_rng(11)
    exact = -math.expm1(-rate * 0.1)
    checks = np.empty(replicates)
    for r in range(replicates):
        hit = rng.random(n) < 0.5
        values = hit.astype(float)
        weights = np.where(hit, 0.2, 1.8)
        checks[r] = poisson_product_check(np.zeros(n, dtype=np.int64), values, [0.5], rate=rate, weights=weights,
                                          seed=r)[0]
    # Act
    mean, se = checks.mean(), checks.std(ddof=1) / math.sqrt(replicates)
    # Assert
    assert abs(mean - exact) <= 4.0 * se, (mean, exact, se)


@pytest.mark.parametrize("scale", [1e-300, 1e-170, 1e160, 1e300])
def test_self_normalized_estimates_do_not_depend_on_the_weights_scale(scale: float) -> None:
    # Arrange: relative weights matter only by their ratios within a stratum
    rng = np.random.default_rng(3)
    cells = np.repeat(np.arange(3), 50)
    values = rng.exponential(2.0, cells.size)
    weights = rng.uniform(0.5, 2.0, cells.size)
    reference = estimate_cells(cells, values, LEVELS, weights=weights, rate=RATE)

    # Act: one cell's weights scaled far from one (a log-weight shift of a few hundred)
    scaled = weights.copy()
    scaled[cells == 1] *= scale
    estimate = estimate_cells(cells, values, LEVELS, weights=scaled, rate=RATE)

    # Assert
    np.testing.assert_allclose(estimate.probability, reference.probability, rtol=1e-12)
    np.testing.assert_allclose(estimate.standard_error, reference.standard_error, rtol=1e-12)


def test_self_normalized_estimates_of_ordinary_weights_keep_their_bits() -> None:
    # Arrange: power-of-two rescaling is exact, so ordinary-range weights give the same bits
    rng = np.random.default_rng(4)
    cells = np.repeat(np.arange(4), 40)
    values = rng.exponential(2.0, cells.size)
    weights = rng.uniform(0.1, 9.0, cells.size)
    doubled = weights * 2.0 ** 40

    # Act
    left = estimate_cells(cells, values, LEVELS, weights=weights, rate=RATE)
    right = estimate_cells(cells, values, LEVELS, weights=doubled, rate=RATE)

    # Assert
    for name in ("probability", "standard_error", "plugin_correction", "ess_event"):
        assert getattr(left, name).tobytes() == getattr(right, name).tobytes(), name


def test_a_very_large_rate_gives_a_finite_error_and_correction() -> None:
    # Arrange
    rng = np.random.default_rng(5)
    cells = np.repeat(np.arange(2), 30)
    values = rng.exponential(2.0, cells.size)

    # Act
    estimate = estimate_cells(cells, values, LEVELS, rate=1e200)

    # Assert
    assert np.all(np.isfinite(estimate.standard_error)) and np.all(np.isfinite(estimate.plugin_correction))


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"values": np.array([0.0, np.nan, 1.0, 2.0])}, r"values\[1\] is nan"),
    ({"weights": np.array([1.0, 1.0, -2.0, 1.0])}, r"weights\[2\] is -2"),
    ({"rate": np.array([1.0, 2.0, 3.0])}, r"rate must be a scalar or hold one rate for each of the 2 cells"),
    ({"strata": np.zeros(4, dtype=np.int64), "stratum_masses": np.ones((2, 1, 1))}, r"stratum_masses must be"),
])
def test_refusals_name_the_offending_input(kwargs: dict, message: str) -> None:
    # Arrange
    base = {"cells": np.array([0, 0, 1, 1]), "values": np.array([0.0, 3.0, 3.0, 3.0]), "rate": 2.0}
    base.update(kwargs)

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        estimate_cells(base.pop("cells"), base.pop("values"), np.array([1.0]), **base)


def test_a_stratum_refusal_says_why() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="1 event"):
        estimate_cells(np.array([0, 0, 1]), np.array([1.0, 2.0, 3.0]), np.array([1.0]), rate=1.0)
    with pytest.raises(ValueError, match="weight sum 0"):
        estimate_cells(np.array([0, 0, 1, 1]), np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0]), rate=1.0,
                       weights=np.array([1.0, 1.0, 0.0, 0.0]))


def test_the_poisson_product_check_refuses_a_cell_too_small_for_its_rate_up_front() -> None:
    # Arrange: 25 draws against a rate of 20 run short of a Poisson count at some seeds
    cells = np.zeros(25, dtype=np.int64)
    values = np.linspace(0.0, 5.0, 25)

    # Act / Assert: refused whatever the seed, naming the cell, the rate and the draws
    for seed in range(5):
        with pytest.raises(ValueError, match=r"cell 0 .*25 draws.*rate 20"):
            poisson_product_check(cells, values, np.array([1.0]), rate=20.0, seed=seed)


@pytest.mark.parametrize("a,b", [(1., 1. + 1e-9), (1e-200, 2e-200), (1e200, 2e200), (1., np.nextafter(1., 2.)),
                                  (1e308, 1e308), (1e308, 9e307)])
def test_ordinary_error_is_half_the_distance_for_two_hits(a, b):
    result = estimate_cells([0, 0], [2., 3.], [1.], count_law="annual", weights=[a, b], normalization="ordinary")
    assert result.probability[0] == pytest.approx(a / 2 + b / 2, rel=1e-14, abs=0.)
    assert result.standard_error[0] == pytest.approx(abs(a - b) / 2, rel=1e-12, abs=0.)
    group = estimate_cells([0, 0, 1, 1], [2.] * 4, [1.], count_law="annual", weights=[a, a, b, b],
                           normalization="ordinary", groups=[0, 0])
    assert group.standard_error[0] == pytest.approx(abs(a - b) / 2, rel=1e-12, abs=0.)


def test_ordinary_equal_hits_have_zero_spread_even_when_the_sum_rounds():
    for weight in [.7, np.finfo(float).max]:
        result = estimate_cells([0] * 3, [2.] * 3, [1.], count_law="annual", weights=[weight] * 3,
                                normalization="ordinary")
        assert result.standard_error[0] == 0.
        assert result.probability[0] == pytest.approx(weight)


@pytest.mark.parametrize("miss", [1e-6, 1e-10, 1e-17, 1e-200])
def test_ratio_error_includes_both_residuals_when_a_hit_rounds_to_one(miss):
    result = estimate_cells([0, 0], [2., 0.], [1.], count_law="annual", weights=[1., miss])
    assert result.standard_error[0] == pytest.approx(2 * miss / (1 + miss) ** 2, rel=1e-12, abs=0.)
