"""``separable_least_squares``: the study steps' curve fits, exact in their coefficients and searched in one scale.

The reference in each comparison is SciPy's trust-region ``curve_fit``, the routine these fits used before; the
separable fit must reach a sum of squares at least as low, on data where a simplex search stalls on a bound.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import curve_fit

from stochastics.study.sst_steps.atlas14 import ARF_AEPS, SMALLEST_AREA_MI2, arf_curve, fit_arf, fit_arf_trend
from stochastics.study.sst_steps.common import separable_least_squares
from stochastics.study.sst_steps.tables import exponential_fit


def _exponential(h, c, length):
    return c * np.exp(-h / length)


def _rmse(model, x, y, parameters) -> float:
    return float(np.sqrt(np.mean((model(x, *parameters) - y) ** 2)))


def test_the_areal_reduction_fit_recovers_a_curve_whose_fall_is_near_the_lower_bound() -> None:
    """A fall of 0.005 per decade lies next to the bound c = 0, where the curve is flat in A0."""
    areas = np.array([10.0, 100.0, 1000.0, 10000.0])
    c, a0, rmse = fit_arf(areas, arf_curve(areas, 0.005, 5.0))
    assert (c, a0) == pytest.approx((0.005, 5.0), rel=1e-6)
    assert rmse < 1e-7


def test_the_correlation_fit_recovers_a_short_decay_length_far_from_its_start() -> None:
    distance = np.linspace(10.0, 400.0, 40)
    c, length, rmse = exponential_fit(distance, 0.2 * np.exp(-distance / 10.0))
    assert (c, length) == pytest.approx((0.2, 10.0), rel=1e-6)
    assert rmse < 1e-7


def test_the_trend_fit_recovers_exact_data() -> None:
    areas = np.repeat([10.0, 100.0, 1000.0, 10000.0], len(ARF_AEPS))
    aeps = np.tile(ARF_AEPS, 4)
    truth = (0.03, 0.0203, 5.0)

    def trend(c0, c1, a0):
        from stochastics.study.sst_steps.atlas14 import _trend_curve, _z  # noqa: PLC0415
        return _trend_curve(np.vstack([areas, _z(aeps)]), c0, c1, a0)

    c0, c1, a0, rmse = fit_arf_trend(areas, aeps, trend(*truth))
    assert (c0, c1, a0) == pytest.approx(truth, rel=1e-6)
    assert rmse < 1e-7


def test_the_areal_reduction_fit_is_never_worse_than_the_trust_region_fit() -> None:
    rng = np.random.default_rng(3)
    for _ in range(200):
        areas = np.sort(10.0 ** rng.uniform(1.0, 4.0, rng.integers(3, 7)))
        factors = arf_curve(areas, rng.uniform(0.002, 0.3), 10.0 ** rng.uniform(-0.5, 2.5)) + rng.normal(0.0, 0.005,
                                                                                                         areas.size)
        upper = float(areas.max())
        reference, _ = curve_fit(arf_curve, areas, factors, p0=(0.05, min(50.0, upper)), bounds=((0.0, 0.1), (1.0, upper)))
        c, a0, rmse = fit_arf(areas, factors)
        assert 0.0 <= c <= 1.0 and 0.1 <= a0 <= upper
        assert rmse <= _rmse(arf_curve, areas, factors, reference) * (1.0 + 1e-7) + 1e-12


def test_the_correlation_fit_is_never_worse_than_the_trust_region_fit() -> None:
    rng = np.random.default_rng(4)
    for _ in range(200):
        distance = np.sort(rng.uniform(5.0, 600.0, rng.integers(6, 60)))
        rho = _exponential(distance, rng.uniform(0.1, 1.0), rng.uniform(5.0, 900.0)) + rng.normal(0.0, 0.05,
                                                                                                  distance.size)
        reference, _ = curve_fit(_exponential, distance, rho, p0=(0.9, 200.0), bounds=([0.0, 1.0], [1.0, 1e5]))
        c, length, rmse = exponential_fit(distance, rho)
        assert 0.0 <= c <= 1.0 and 1.0 <= length <= 1e5
        assert rmse <= _rmse(_exponential, distance, rho, reference) * (1.0 + 1e-7) + 1e-12


def test_a_fit_on_well_determined_data_agrees_with_the_trust_region_fit() -> None:
    rng = np.random.default_rng(5)
    areas = np.array([10.0, 50.0, 100.0, 400.0, 1000.0, 3000.0])
    factors = arf_curve(areas, 0.12, 30.0) + rng.normal(0.0, 0.01, areas.size)
    reference, _ = curve_fit(arf_curve, areas, factors, p0=(0.05, 50.0), bounds=((0.0, 0.1), (1.0, 3000.0)))
    assert fit_arf(areas, factors)[:2] == pytest.approx(reference, rel=1e-5)
    distance = np.linspace(5.0, 800.0, 60)
    rho = 0.85 * np.exp(-distance / 240.0) + rng.normal(0.0, 0.03, distance.size)
    reference, _ = curve_fit(_exponential, distance, rho, p0=(0.9, 200.0), bounds=([0.0, 1.0], [1.0, 1e5]))
    assert exponential_fit(distance, rho)[:2] == pytest.approx(reference, rel=1e-5)


def test_data_that_no_scale_explains_keep_the_starting_scale() -> None:
    """Factors of exactly 1 are fitted by c = 0 at every A0: the tie is resolved to the start, the same every call."""
    areas = np.array([10.0, 100.0, 1000.0])
    assert fit_arf(areas, np.ones(3)) == (0.0, 50.0, 0.0)
    assert fit_arf(areas, np.ones(3)) == fit_arf(areas, np.ones(3))


def test_the_coefficients_stay_inside_their_bounds() -> None:
    """The exact fall, 0.3, lies above the bound 0.2: the fit takes the bound and the best A0 for it."""
    areas = np.array([10.0, 100.0, 1000.0])
    y = arf_curve(areas, 0.3, 5.0) - 1.0
    coefficients, scale = separable_least_squares(lambda a0: -np.maximum(0.0, np.log10(areas / a0))[:, None], y,
                                                  (0.0,), (0.2,), 20.0, 1000.0, 50.0)
    assert coefficients[0] <= 0.2 and 20.0 <= scale <= 1000.0
    reference, _ = curve_fit(arf_curve, areas, y + 1.0, p0=(0.05, 50.0), bounds=((0.0, 20.0), (0.2, 1000.0)))
    assert _rmse(arf_curve, areas, y + 1.0, (coefficients[0], scale)) <= _rmse(arf_curve, areas, y + 1.0, reference) + 1e-12


def test_two_bounded_coefficients_are_fitted_exactly_at_a_fixed_scale() -> None:
    rng = np.random.default_rng(8)
    design = rng.uniform(0.0, 1.0, (12, 2))
    for truth in ((0.3, 0.6), (0.0, 0.9), (1.4, 0.2), (-0.5, -0.2)):
        y = design @ np.array(truth) + rng.normal(0.0, 0.01, 12)
        coefficients, scale = separable_least_squares(lambda _: design, y, (0.0, 0.0), (1.0, 1.0), 3.0, 3.0, 3.0)
        assert scale == 3.0 and np.all((coefficients >= 0.0) & (coefficients <= 1.0))
        grid = np.linspace(0.0, 1.0, 201)
        brute = min(float(np.sum((design @ np.array([a, b]) - y) ** 2)) for a in grid for b in grid)
        assert float(np.sum((design @ coefficients - y) ** 2)) <= brute + 1e-12


@pytest.mark.parametrize("y", [[0.9, np.nan, 0.7], [0.9, np.inf, 0.7]])
def test_observations_that_are_not_finite_are_refused(y: list[float]) -> None:
    areas = np.array([10.0, 100.0, 1000.0])
    with pytest.raises(ValueError, match="finite"):
        fit_arf(areas, np.array(y))


def test_a_start_or_bounds_out_of_order_are_refused() -> None:
    def columns(scale):
        return np.ones((3, 1)) / scale

    y = np.ones(3)
    with pytest.raises(ValueError, match="scale bounds"):
        separable_least_squares(columns, y, (0.0,), (1.0,), 5.0, 1.0, 2.0)
    with pytest.raises(ValueError, match="scale bounds"):
        separable_least_squares(columns, y, (0.0,), (1.0,), 0.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="start"):
        separable_least_squares(columns, y, (0.0,), (1.0,), 1.0, 5.0, 9.0)
    with pytest.raises(ValueError, match="coefficient bounds"):
        separable_least_squares(columns, y, (1.0,), (0.0,), 1.0, 5.0, 2.0)
    with pytest.raises(ValueError, match="one or two"):
        separable_least_squares(lambda _: np.ones((3, 3)), y, (0.0,) * 3, (1.0,) * 3, 1.0, 5.0, 2.0)


def test_the_single_scale_trend_fit_takes_the_smallest_area() -> None:
    areas = np.repeat([400.0], len(ARF_AEPS))
    c0, c1, a0, rmse = fit_arf_trend(areas, np.array(ARF_AEPS), np.array([0.9, 0.88, 0.86])[: len(ARF_AEPS)])
    assert a0 == SMALLEST_AREA_MI2 and np.isfinite([c0, c1, rmse]).all()
