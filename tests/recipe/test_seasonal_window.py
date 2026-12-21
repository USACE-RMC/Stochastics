"""The seasonal-gradient kernel window (Proposal A): closed forms, invariances, the kernel law and the recipe contract."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid  # numpy.trapezoid needs NumPy 2; the declared floor is 1.26
import pytest

from apply.test_temperature_apply import World
from stochastics.chains.season import day_of_year
from stochastics.identity import dotnet_ticks
from stochastics.random import INT32_MAX, MersenneTwister, derive_seed
from stochastics.recipe import GridDeclaration, RecipeValidationError
from stochastics.recipe.initial_conditions import EVENT_DATE_WINDOW_STREAM, IC_MODES, add_initial_conditions
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.seasonal_window import (
    BANDWIDTH_FACTOR,
    DAYS,
    DEFAULT_GROUPS,
    DEFAULT_HARMONICS,
    DEFAULT_VARIANCE_HARMONICS,
    INDEX_GROUPS,
    SEASONAL_KERNEL,
    WINDOW_FORMAT,
    SeasonalKernelWindow,
    _circular_mean,
    day_keys,
    day_statistics,
    derive_seasonal_kernel_window,
    epanechnikov_offset_probabilities,
    fit_harmonics,
    gradient_half_widths,
    kernel_candidates,
    normal_scores,
    wetness_indices,
)
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.records.states import StateColumn, StateRecord
from stochastics.transposition.designs import UniformTranspositionDesign

GUID = "6f1c2a5e-0000-4000-8000-000000000002"
OMEGA = 2.0 * math.pi / DAYS


def _column(kind: str, parameter: str, letter: str) -> StateColumn:
    """A state-record column of a kind and parameter."""
    token = letter * 64 + "#0"
    name = ("pool__" + token) if kind == "record" else f"ic__{token}.{parameter}"
    return StateColumn(name, kind, GUID, token, parameter, "u", letter.upper())


COLUMNS = (_column("initial-condition", "InitialDeficit", "a"), _column("initial-condition", "InitialDischarge", "b"),
           _column("record", "InitialElevation", "c"))


def _calendar(first: datetime, days: int) -> np.ndarray:
    """Ticks of ``days`` consecutive midnights."""
    start = dotnet_ticks(first)
    return start + np.arange(days, dtype=np.int64) * 864_000_000_000


def _seasonal_record(years: int = 30, seed: int = 3, amplitude: float = 1.0, noise: float = 0.3) -> StateRecord:
    """Three columns with a seasonal sine of different phases plus persistent yearly noise and daily noise."""
    ticks = _calendar(datetime(1981, 1, 1), years * 365 + years // 4)
    phase = OMEGA * (day_of_year(ticks) - 1)
    rng = np.random.default_rng(seed)
    year = (ticks - ticks[0]) // (864_000_000_000 * 365)
    values = {}
    for k, column in enumerate(COLUMNS):
        offset = rng.normal(size=years + 2)[year]
        values[column.name] = 5.0 + amplitude * np.sin(phase + k) + noise * (offset + rng.normal(size=ticks.size))
    return StateRecord("USCustomary", COLUMNS, ticks, values)


# ----------------------------------------------------------------------------------------------- closed forms


def test_a_sine_seasonality_recovers_the_analytic_half_width() -> None:
    """m = A sin(omega d + phi), s = sigma: w(d) = sqrt(3 eps) sigma / (A omega |cos(omega d + phi)|), at 1e-9."""
    # Arrange: per-day values of an even number of years, +-c around the mean, so the per-day mean is the sine and the
    # ddof-1 variance is sigma^2 exactly
    years, amplitude, sigma, epsilon, phi = 40, 1.3, 0.4, 0.05, 0.7
    days = np.arange(DAYS)
    mean = amplitude * np.sin(OMEGA * days + phi)
    c = sigma * math.sqrt((years - 1) / years)
    index = np.concatenate([mean + c * (1 if y % 2 else -1) for y in range(years)])
    keys = np.tile(days, years)
    # Act
    means, variances, counts = day_statistics(index, keys)
    w, g = gradient_half_widths(means, variances, epsilon=epsilon, mean_harmonics=4, variance_harmonics=4)
    # Assert
    assert np.all(counts == years)
    np.testing.assert_allclose(means, mean, rtol=0, atol=1e-13)
    np.testing.assert_allclose(variances, sigma ** 2, rtol=1e-12)
    expected_g = amplitude * OMEGA * np.abs(np.cos(OMEGA * days + phi)) / sigma
    np.testing.assert_allclose(g, expected_g, rtol=1e-9, atol=1e-15)
    away = np.abs(np.cos(OMEGA * days + phi)) > 1e-3
    np.testing.assert_allclose(w[away], math.sqrt(3 * epsilon) / expected_g[away], rtol=1e-9)
    clamped = np.clip(w, 7.0, 45.0)
    assert clamped.min() == 7.0 and clamped.max() == 45.0  # both bounds bind on this sine


def _spread_index(sd: np.ndarray, mean: np.ndarray, years: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Per-day values +-c sd(d) around mean(d) over an even number of years: day means mean(d), ddof-1 variances sd^2."""
    c = math.sqrt((years - 1) / years)
    index = np.concatenate([mean + c * sd * (1 if y % 2 else -1) for y in range(years)])
    return index, np.tile(np.arange(DAYS), years)


def test_a_seasonal_spread_with_a_constant_mean_recovers_the_curvature_half_width() -> None:
    """m constant, s = s0 (1 + a sin phi): w = sqrt(3 eps) / sqrt(|v''| / (2 v)), v = s^2, at 1e-9.

    v'' / 2 = s s'' + s'^2 = s0^2 a omega^2 (a cos^2 phi - (1 + a sin phi) sin phi); v holds harmonics 0 to 2, so the
    default K = 2 variance fit is exact.
    """
    # Arrange
    s0, a, epsilon = 0.8, 0.3, 0.05
    days = np.arange(DAYS)
    phi = OMEGA * days
    sd = s0 * (1.0 + a * np.sin(phi))
    index, keys = _spread_index(sd, np.full(DAYS, 2.5))
    # Act
    means, variances, _ = day_statistics(index, keys)
    w, g = gradient_half_widths(means, variances, epsilon=epsilon, mean_harmonics=DEFAULT_HARMONICS,
                                variance_harmonics=DEFAULT_VARIANCE_HARMONICS)
    # Assert
    v = sd ** 2
    half_curvature = s0 ** 2 * a * OMEGA ** 2 * (a * np.cos(phi) ** 2 - (1.0 + a * np.sin(phi)) * np.sin(phi))
    expected_g = np.sqrt(np.abs(half_curvature) / v)
    away = np.abs(half_curvature) / v > 1e-3 * OMEGA ** 2
    np.testing.assert_allclose(g[away], expected_g[away], rtol=1e-9)
    np.testing.assert_allclose(w[away], math.sqrt(3 * epsilon) / expected_g[away], rtol=1e-9)
    assert 7.0 < np.min(w) < 45.0  # the curvature alone narrows the window inside the bounds


def test_mean_gradient_and_spread_curvature_add_in_quadrature() -> None:
    """A sine mean with a sine spread: G^2 = m'^2 / v + |v''| / (2 v) at 1e-9."""
    # Arrange
    amplitude, s0, a, epsilon = 1.1, 0.5, 0.4, 0.05
    days = np.arange(DAYS)
    phi = OMEGA * days
    sd = s0 * (1.0 + a * np.cos(phi + 0.4))
    index, keys = _spread_index(sd, amplitude * np.sin(phi))
    # Act
    means, variances, _ = day_statistics(index, keys)
    w, g = gradient_half_widths(means, variances, epsilon=epsilon, mean_harmonics=DEFAULT_HARMONICS,
                                variance_harmonics=DEFAULT_VARIANCE_HARMONICS)
    # Assert
    v = sd ** 2
    slope = amplitude * OMEGA * np.cos(phi)
    psi = phi + 0.4
    half_curvature = s0 ** 2 * a * OMEGA ** 2 * (a * np.sin(psi) ** 2 - (1.0 + a * np.cos(psi)) * np.cos(psi))
    expected = np.sqrt(slope ** 2 / v + np.abs(half_curvature) / v)
    np.testing.assert_allclose(g, expected, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(w, math.sqrt(3 * epsilon) / expected, rtol=1e-9)


def test_the_two_harmonic_variance_fit_leaves_out_higher_variance_harmonics() -> None:
    """v = v0 (1 + b cos phi + c cos 3 phi), constant mean: K_v = 2 sees v0 (1 + b cos phi) only, at 1e-9; K_v = 4 all.

    G^2 = |v_2''| / (2 v_2) with v_2 the fit's span: |v0 b omega^2 cos phi| / (2 v0 (1 + b cos phi)); the third
    harmonic (9 omega^2 c in the curvature) is the scale of sampling noise that the two-harmonic variance fit leaves
    out.
    """
    # Arrange
    v0, b, c, epsilon = 0.6, 0.3, 0.1, 0.05
    days = np.arange(DAYS)
    phi = OMEGA * days
    v = v0 * (1.0 + b * np.cos(phi) + c * np.cos(3.0 * phi))
    flat = np.zeros(DAYS)
    # Act
    _, g2 = gradient_half_widths(flat, v, epsilon=epsilon, mean_harmonics=4, variance_harmonics=2)
    _, g4 = gradient_half_widths(flat, v, epsilon=epsilon, mean_harmonics=4, variance_harmonics=4)
    # Assert
    v2 = v0 * (1.0 + b * np.cos(phi))
    np.testing.assert_allclose(g2, np.sqrt(np.abs(v0 * b * OMEGA ** 2 * np.cos(phi)) / (2.0 * v2)), rtol=1e-9,
                               atol=1e-15)
    curvature = np.abs(v0 * OMEGA ** 2 * (b * np.cos(phi) + 9.0 * c * np.cos(3.0 * phi)))
    np.testing.assert_allclose(g4, np.sqrt(curvature / (2.0 * v)), rtol=1e-9, atol=1e-15)


def test_the_second_order_rule_matches_the_exact_mixture_variance_of_both_windows() -> None:
    """At the derived w the exact pooled variance departs from v(d) by eps v(d) within 7 %, uniform and Epanechnikov.

    The exact pooled variance of a window is E_x[v(d + x)] + Var_x[m(d + x)] (quadrature over x); the rule keeps its
    w^2 term. On the inside-the-bounds days of the constant-mean sinusoidal-spread case the fourth-order remainder
    stays below 7 % of eps for both the uniform window and its Epanechnikov equivalent h = sqrt(5/3) w.
    """
    # Arrange
    s0, a, epsilon = 1.0, 0.3, 0.05
    days = np.arange(DAYS)
    sd = s0 * (1.0 + a * np.sin(OMEGA * days))
    index, keys = _spread_index(sd, np.zeros(DAYS))
    means, variances, _ = day_statistics(index, keys)
    w, _ = gradient_half_widths(means, variances, epsilon=epsilon, mean_harmonics=DEFAULT_HARMONICS,
                                variance_harmonics=DEFAULT_VARIANCE_HARMONICS)
    t = np.linspace(-1.0, 1.0, 4001)
    epanechnikov = 0.75 * (1.0 - t ** 2)
    # Act
    ratios = []
    for d in np.flatnonzero(w <= 45.0):
        v = (s0 * (1.0 + a * np.sin(OMEGA * (d + w[d] * t)))) ** 2
        uniform = trapezoid(v, t) / 2.0
        h = BANDWIDTH_FACTOR * w[d]
        v_k = (s0 * (1.0 + a * np.sin(OMEGA * (d + h * t)))) ** 2
        kernel = trapezoid(v_k * epanechnikov, t)
        ratios.append([abs(uniform - sd[d] ** 2) / (epsilon * sd[d] ** 2),
                       abs(kernel - sd[d] ** 2) / (epsilon * sd[d] ** 2)])
    # Assert
    ratios = np.asarray(ratios)
    assert ratios.shape[0] > 100
    assert np.all((ratios > 0.93) & (ratios < 1.01))


def test_harmonic_fits_are_exact_in_their_span() -> None:
    """A five-harmonic series and its first two derivatives are fitted at round-off with K >= 5."""
    # Arrange
    days = np.arange(DAYS, dtype=np.float64)
    truth = 2.0 + sum(np.cos(j * OMEGA * days + j) / j for j in range(1, 6))
    # Act
    fit = fit_harmonics(truth, 6)
    # Assert
    np.testing.assert_allclose(fit.value(days), truth, atol=1e-12)
    derivative = -sum(OMEGA * np.sin(j * OMEGA * days + j) for j in range(1, 6))
    np.testing.assert_allclose(fit.derivative(days), derivative, atol=1e-12)
    second = -sum(j * OMEGA ** 2 * np.cos(j * OMEGA * days + j) for j in range(1, 6))
    np.testing.assert_allclose(fit.second_derivative(days), second, atol=1e-12)


def test_the_mean_takes_four_harmonics_and_the_variance_two_both_overridable() -> None:
    """K = 4 for the mean and K = 2 for the variance unless harmonics= or variance_harmonics= say otherwise."""
    # Arrange
    record = _seasonal_record(years=12)
    # Act
    window = derive_seasonal_kernel_window(record)
    six = derive_seasonal_kernel_window(record, harmonics=6)
    former = derive_seasonal_kernel_window(record, harmonics=4, variance_harmonics=4)
    # Assert
    assert DEFAULT_HARMONICS == 4 and DEFAULT_VARIANCE_HARMONICS == 2
    assert window.harmonic_setting == 4 and window.variance_harmonic_setting == 2
    assert all(value == {"mean": 4, "variance": 2} for value in window.harmonics.values())
    assert all(value == {"mean": 6, "variance": 2} for value in six.harmonics.values())
    assert all(value == {"mean": 4, "variance": 4} for value in former.harmonics.values())
    assert former.fingerprint != window.fingerprint and not np.array_equal(former.half_widths, window.half_widths)
    document = window.to_document()
    assert document["harmonic_setting"] == 4 and document["variance_harmonic_setting"] == 2
    assert document["format"] == WINDOW_FORMAT == "stochastics.ic-window/1.2"
    with pytest.raises(ValueError, match="harmonics"):
        derive_seasonal_kernel_window(record, harmonics="bic")
    with pytest.raises(ValueError, match="variance_harmonics"):
        derive_seasonal_kernel_window(record, variance_harmonics=0)


def test_a_constant_seasonal_mean_and_spread_give_w_max_and_epsilon_moves_w_as_its_root() -> None:
    """g = 0 -> w = inf (clamped to w_max); unclamped w scales as sqrt(eps); eps -> 0 clamps to w_min."""
    # Arrange
    days = np.arange(DAYS)
    flat = np.full(DAYS, 3.0)
    sine = np.sin(OMEGA * days)
    # Act
    w_flat, _ = gradient_half_widths(flat, np.ones(DAYS), epsilon=0.05, mean_harmonics=4, variance_harmonics=4)
    w_1, _ = gradient_half_widths(sine, np.ones(DAYS), epsilon=0.01, mean_harmonics=4, variance_harmonics=4)
    w_4, _ = gradient_half_widths(sine, np.ones(DAYS), epsilon=0.04, mean_harmonics=4, variance_harmonics=4)
    tiny, _ = gradient_half_widths(sine, np.ones(DAYS), epsilon=1e-12, mean_harmonics=4, variance_harmonics=4)
    # Assert
    assert np.all(np.clip(w_flat, 7, 45) == 45)
    finite = np.isfinite(w_1)
    np.testing.assert_allclose(w_4[finite], 2.0 * w_1[finite], rtol=1e-12)
    assert np.all(np.clip(tiny, 7, 45) == 7)


def test_a_record_without_seasonality_derives_w_max_everywhere() -> None:
    """Values constant within each (non-leap) year: every day of year sees the same scores, so w = w_max."""
    # Arrange
    ticks = _calendar(datetime(2001, 1, 1), 3 * 365)
    year = np.arange(ticks.size) // 365
    record = StateRecord("USCustomary", COLUMNS, ticks,
                         {column.name: np.array([1.0, 4.0, 2.0])[year] + k for k, column in enumerate(COLUMNS)})
    # Act
    window = derive_seasonal_kernel_window(record)
    # Assert
    assert np.all(window.half_widths == 45.0)


@pytest.mark.parametrize("value", [200.0, 3.0, float("nan"), 20.0005])
def test_a_window_block_with_a_half_width_off_its_domain_is_refused(value: float) -> None:
    """The fingerprint hashes the inputs, not the table: every w(d) must lie on the derivation's grid in [w_min, w_max]."""
    # Arrange
    window = derive_seasonal_kernel_window(_seasonal_record(years=6))
    document = window.to_document()
    assert SeasonalKernelWindow.from_document(document, window.weights).fingerprint == window.fingerprint
    document["half_widths"] = list(document["half_widths"])
    document["half_widths"][100] = value
    # Act / Assert
    with pytest.raises(ValueError, match="half-width"):
        SeasonalKernelWindow.from_document(document, window.weights)


def test_a_window_block_with_a_short_table_is_refused() -> None:
    window = derive_seasonal_kernel_window(_seasonal_record(years=6))
    document = window.to_document()
    document["half_widths"] = document["half_widths"][:-1]
    with pytest.raises(ValueError, match="half-width"):
        SeasonalKernelWindow.from_document(document, window.weights)


def test_smoothing_is_a_centred_circular_running_mean() -> None:
    """The 15-day mean wraps the year end."""
    # Arrange
    values = np.zeros(DAYS)
    values[0] = 15.0
    # Act
    smoothed = _circular_mean(values, 15)
    # Assert
    assert smoothed[7] == 1.0 and smoothed[358] == 1.0 and smoothed[8] == 0.0 and smoothed[357] == 0.0
    assert math.isclose(smoothed.sum(), 15.0)


# ----------------------------------------------------------------------------------------------- invariance


def test_the_window_is_invariant_to_units_and_monotone_transforms() -> None:
    """Normal scores: scaling a column, shifting it, or taking a strictly increasing transform moves no half-width."""
    # Arrange
    record = _seasonal_record()
    transformed = StateRecord("Metric", COLUMNS, record.calendar_ticks, {
        COLUMNS[0].name: 25.4 * record.values(COLUMNS[0].name),
        COLUMNS[1].name: np.exp(record.values(COLUMNS[1].name)),
        COLUMNS[2].name: 0.3048 * record.values(COLUMNS[2].name) + 100.0})
    # Act
    first = derive_seasonal_kernel_window(record)
    second = derive_seasonal_kernel_window(transformed)
    # Assert
    assert np.array_equal(first.half_widths, second.half_widths)
    assert first.harmonics == second.harmonics
    assert first.fingerprint != second.fingerprint  # the record's fingerprint is an input
    for group in ("deficit", "baseflow", "pool"):
        assert np.array_equal(wetness_indices(record)[group], wetness_indices(transformed)[group])


def test_normal_scores_use_average_ranks_and_ignore_nan() -> None:
    """z = Phi^-1(r / (n + 1)) with tied values sharing their average rank."""
    # Arrange
    from statistics import NormalDist

    values = np.array([3.0, 1.0, np.nan, 3.0, 2.0])
    # Act
    scores = normal_scores(values)
    # Assert
    ranks = np.array([3.5, 1.0, np.nan, 3.5, 2.0])
    expected = [NormalDist().inv_cdf(r / 5.0) if np.isfinite(r) else np.nan for r in ranks]
    np.testing.assert_allclose(scores, expected, rtol=1e-12)


def test_deficits_are_negated_and_weights_average_within_a_group() -> None:
    """A deficit rising with a baseflow gives opposite indices; a weight of 3 on one deficit triples its share."""
    # Arrange
    ticks = _calendar(datetime(2001, 1, 1), 400)
    x = np.arange(400, dtype=np.float64)
    second = _column("initial-condition", "InitialDeficit", "d")
    columns = COLUMNS[:2] + (second,)
    record = StateRecord("USCustomary", columns, ticks, {columns[0].name: x, columns[1].name: x,
                                                          columns[2].name: x[::-1].copy()})
    # Act
    plain = wetness_indices(record)
    weighted = wetness_indices(record, {columns[0].name: 3.0})
    # Assert
    np.testing.assert_allclose(plain["deficit"], 0.0, atol=1e-12)  # the two deficits cancel
    z = normal_scores(x)
    np.testing.assert_allclose(plain["baseflow"], z)
    np.testing.assert_allclose(weighted["deficit"], (-3 * z + z) / 4, atol=1e-12)
    with pytest.raises(ValueError, match="weight"):
        wetness_indices(record, {columns[0].name: 0.0})


# ----------------------------------------------------------------------------------------------- the kernel


def test_offset_probabilities_are_the_epanechnikov_cell_masses() -> None:
    """P(k) = F((k + 1/2)/h) - F((k - 1/2)/h), F(t) = (2 + 3t - t^3)/4: Numerics' Beta(2, 2) CDF at 1e-15."""
    # Arrange
    h = np.array([0.7, 9.03, 17.5, 58.09])
    # Act
    table = epanechnikov_offset_probabilities(h)
    # Assert
    k = np.arange(table.shape[1], dtype=np.float64)

    def cdf(t: np.ndarray) -> np.ndarray:
        t = np.clip(t, -1.0, 1.0)
        return (2.0 + 3.0 * t - t ** 3) / 4.0

    expected = cdf((k[None, :] + 0.5) / h[:, None]) - cdf((k[None, :] - 0.5) / h[:, None])
    np.testing.assert_allclose(table, expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(table[:, 0] + 2.0 * table[:, 1:].sum(axis=1), 1.0, atol=1e-14)
    assert table.shape[1] - 1 == math.ceil(58.09 + 0.5) - 1


def test_numerics_kernel_density_is_the_same_law_up_to_its_cdf_table() -> None:
    """Numerics KernelDensity([0], Epanechnikov, h) agrees with the Beta(2, 2) form within its 1000-bin table.

    Its default BoundedByData = true makes a one-point density degenerate (InverseCDF NaN); with it off the table spans
    [-3h, 3h] (two thirds of it outside the kernel's support), each bin's cumulative mass sits at the bin midpoint (a
    half-bin shift: the median is -3h/1000, at most 0.75 * 3h/1000 / h in probability), and the CDF is NaN on part of
    the flat top (h <= x < 3h, Numerics 2.3.0-dev.3). The sampler therefore evaluates the exact Beta(2, 2) CDF
    (recorded in the reference upstream-numerics-flags).
    """
    # Arrange
    from pynumerics.distributions import KernelDensity
    from pynumerics.enums import KernelType

    h = 20.0
    kde = KernelDensity([0.0], KernelType.EPANECHNIKOV, h)
    # Act
    degenerate = float(kde.inverse_cdf(0.3))
    kde.bounded_by_data = False
    x = np.linspace(-0.95 * h, 0.95 * h, 39)
    numerics = np.array([float(kde.cdf(float(v))) for v in x])
    t = x / h
    exact = (2.0 + 3.0 * t - t ** 3) / 4.0
    # Assert
    assert math.isnan(degenerate)
    assert np.max(np.abs(numerics - exact)) <= 0.75 * 3.0 * 2.0 * h / 1000.0 / h + 1e-12
    assert np.max(np.abs(numerics - exact)) > 1e-6  # the table's shift is real, not round-off
    assert math.isclose(float(kde.inverse_cdf(0.5)), -3.0 * h / 1000.0, rel_tol=1e-9)


def _complete_record(years: int = 24) -> StateRecord:
    """A complete record starting on 1 January (six leap years in 24)."""
    return _seasonal_record(years=years)


def test_kernel_draws_follow_the_epanechnikov_law_and_every_year_equally() -> None:
    """Many uniforms through the sampler's pick rule: KS of the day offsets against the analytic law, chi-square years."""
    # Arrange
    record = _complete_record()
    window = derive_seasonal_kernel_window(record)
    driver = dotnet_ticks(datetime(2011, 6, 20))
    days, probabilities = kernel_candidates(record, driver, window)
    uniforms = MersenneTwister(11).next_doubles(200_000)
    # Act
    cumulative = np.cumsum(probabilities)
    picks = np.minimum(np.searchsorted(cumulative, uniforms * cumulative[-1], side="right"), days.size - 1)
    chosen = days[picks]
    target = int(day_keys(np.array([driver]))[0])
    offset = (day_keys(record.calendar_ticks[chosen]) - target + 182) % DAYS - 182
    # Assert
    h = window.bandwidths[target]
    k = np.arange(-math.ceil(h + 0.5), math.ceil(h + 0.5) + 1)

    def cdf(x: np.ndarray) -> np.ndarray:
        t = np.clip(x / h, -1.0, 1.0)
        return (2.0 + 3.0 * t - t ** 3) / 4.0

    empirical = np.searchsorted(np.sort(offset), k, side="right") / offset.size
    ks = np.max(np.abs(empirical - cdf(k + 0.5)))
    assert ks < 1.63 / math.sqrt(offset.size)  # alpha = 0.01
    years = (record.calendar_ticks[chosen] - record.calendar_ticks[0]) // (864_000_000_000 * 365.25)
    counts = np.bincount(years.astype(np.int64), minlength=24)[:24]
    expected = offset.size / 24
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    assert chi2 < 41.6  # chi-square 23 degrees of freedom, alpha = 0.01


def test_candidates_wrap_the_year_and_29_february_shares_28_february() -> None:
    """Offsets wrap 31 December to 1 January; a 29 February driver has the candidates of 28 February."""
    # Arrange
    record = _complete_record()
    window = derive_seasonal_kernel_window(record)
    # Act
    december, p_december = kernel_candidates(record, dotnet_ticks(datetime(2010, 12, 31)), window)
    leap, p_leap = kernel_candidates(record, dotnet_ticks(datetime(2012, 2, 29)), window)
    february, p_february = kernel_candidates(record, dotnet_ticks(datetime(2013, 2, 28)), window)
    # Assert
    assert np.any(day_of_year(record.calendar_ticks[december]) < 20)  # January days of the next year
    np.testing.assert_array_equal(leap, february)
    np.testing.assert_array_equal(p_leap, p_february)
    key = day_keys(record.calendar_ticks[february])
    assert math.isclose(float(p_february.sum()), 1.0, rel_tol=1e-14)
    cell = p_february[key == 58]  # 28 February and the six 29 Februaries share one cell's mass
    assert cell.size == 24 + 6 and np.allclose(cell, cell[0])
    table = window.offset_probabilities()[58]
    np.testing.assert_allclose(cell.sum(), table[0] / (table[0] + 2 * table[1:].sum()), rtol=1e-12)


# ----------------------------------------------------------------------------------------------- the sampler


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world of the temperature tests."""
    return World()


def _sst(world: World, mode: str = "PointEstimate", realizations: int = 1, seed: int = 2026):
    """A uniform-design recipe of the fixture catalog."""
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    return generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels, grid=grid,
                                    events_per_stratum=60, master_seed=seed, mode=mode, realizations=realizations)


@pytest.fixture(scope="module")
def record() -> StateRecord:
    """A seasonal record covering the fixture catalog's storm dates."""
    ticks = _calendar(datetime(1980, 1, 1), 14_610)
    phase = OMEGA * (day_of_year(ticks) - 1)
    rng = np.random.default_rng(5)
    return StateRecord("USCustomary", COLUMNS, ticks, {column.name: 3.0 + np.sin(phase + k) + 0.2 * rng.normal(
        size=ticks.size) for k, column in enumerate(COLUMNS)})


def test_the_default_mode_is_the_seasonal_kernel_and_picks_by_the_stream(world: World, record: StateRecord) -> None:
    """D' = candidates[searchsorted(cumsum(p), u sum(p), right)], u from derive_seed(master, 'EventDate.Window')."""
    # Arrange
    recipe = _sst(world)
    window = derive_seasonal_kernel_window(record)
    # Act
    warm = add_initial_conditions(recipe, world.catalog, record)
    supplied = add_initial_conditions(recipe, world.catalog, record, window=window)
    # Assert
    assert IC_MODES[0] == SEASONAL_KERNEL
    events = warm.events()
    uniforms = MersenneTwister(derive_seed(2026, EVENT_DATE_WINDOW_STREAM)).next_doubles(events.rows)
    for row in range(events.rows):
        days, p = kernel_candidates(record, int(events["driver_date"][row]), window)
        cumulative = np.cumsum(p)
        pick = min(int(np.searchsorted(cumulative, uniforms[row] * cumulative[-1], side="right")), days.size - 1)
        assert events["resampled_date"][row] == record.calendar_ticks[days[pick]]
        for column in COLUMNS:
            assert events[column.name][row] == record.values(column.name)[days[pick]]
    assert np.array_equal(supplied.events()["resampled_date"], events["resampled_date"])
    declared = warm.manifest.configuration["event_dependence"]
    assert declared["mode"] == SEASONAL_KERNEL and declared["window"] == window.to_document()
    assert declared["window"]["kind"] == SEASONAL_KERNEL and len(declared["window"]["half_widths"]) == DAYS
    rebuilt = SeasonalKernelWindow.from_document(declared["window"], window.weights)
    assert np.array_equal(rebuilt.half_widths, window.half_widths) and rebuilt.fingerprint == window.fingerprint
    for name in recipe.events().names:
        assert np.array_equal(events[name], recipe.events()[name])


def test_kernel_dates_are_seed_stable_and_full_uncertainty_draws_per_realization(world: World,
                                                                                 record: StateRecord) -> None:
    """Same seed, same dates; another seed, others; FU realization r draws from the r-th seed of the stream."""
    # Arrange
    recipe = _sst(world)
    full = _sst(world, mode="FullUncertainty", realizations=3)
    window = derive_seasonal_kernel_window(record)
    passed = add_initial_conditions(recipe, world.catalog, record, variance_harmonics=4, groups=INDEX_GROUPS)
    # Act
    first = add_initial_conditions(recipe, world.catalog, record, window=window).events()["resampled_date"]
    again = add_initial_conditions(recipe, world.catalog, record, window=window).events()["resampled_date"]
    other = add_initial_conditions(recipe, world.catalog, record, window=window, master_seed=7).events()
    events = add_initial_conditions(full, world.catalog, record, window=window).events()
    # Assert
    assert np.array_equal(first, again) and not np.array_equal(first, other["resampled_date"])
    block = passed.manifest.configuration["event_dependence"]["window"]
    assert block["variance_harmonic_setting"] == 4 and block["groups"] == list(INDEX_GROUPS)
    per = full.manifest.counts.events_per_realization
    seeds = MersenneTwister(derive_seed(2026, EVENT_DATE_WINDOW_STREAM)).next_integers(1, INT32_MAX, 3)
    for r, seed in enumerate(seeds.tolist()):
        uniforms = MersenneTwister(int(seed)).next_doubles(per)
        for k in range(0, per, 13):
            row = r * per + k
            days, p = kernel_candidates(record, int(events["driver_date"][row]), window)
            cumulative = np.cumsum(p)
            pick = min(int(np.searchsorted(cumulative, uniforms[k] * cumulative[-1], side="right")), days.size - 1)
            assert events["resampled_date"][row] == record.calendar_ticks[days[pick]]


def test_kernel_recipes_round_trip_and_foreign_windows_are_refused(world: World, record: StateRecord,
                                                                    tmp_path: Path) -> None:
    """The window block survives Parquet; a window of another record is refused; bad settings raise."""
    # Arrange
    warm = add_initial_conditions(_sst(world), world.catalog, record)
    other = derive_seasonal_kernel_window(_seasonal_record(years=8))
    # Act
    write_recipe(tmp_path / "recipe", warm)
    back = read_recipe(tmp_path / "recipe")
    # Assert
    assert back.manifest.configuration["event_dependence"] == warm.manifest.configuration["event_dependence"]
    with pytest.raises(RecipeValidationError, match="another state record"):
        add_initial_conditions(_sst(world), world.catalog, record, window=other)
    with pytest.raises(ValueError, match="epsilon"):
        derive_seasonal_kernel_window(record, epsilon=0.0)
    with pytest.raises(ValueError, match="smoothing_days"):
        derive_seasonal_kernel_window(record, smoothing_days=4)
    with pytest.raises(ValueError, match="harmonics"):
        derive_seasonal_kernel_window(record, harmonics=0)
    with pytest.raises(ValueError, match="fingerprint"):
        SeasonalKernelWindow.from_document({**warm.manifest.configuration["event_dependence"]["window"],
                                            "epsilon": 0.1}, derive_seasonal_kernel_window(record).weights)


def test_the_window_records_its_inputs_and_moves_with_each(record: StateRecord) -> None:
    """The fingerprint hashes the record, epsilon, K, bounds, smoothing, weights and their source."""
    # Arrange
    base = derive_seasonal_kernel_window(record)
    # Act
    variants = [derive_seasonal_kernel_window(record, epsilon=0.1), derive_seasonal_kernel_window(record, harmonics=5),
                derive_seasonal_kernel_window(record, smoothing_days=1),
                derive_seasonal_kernel_window(record, weights={COLUMNS[0].name: 2.0}),
                derive_seasonal_kernel_window(record, w_min=5.0),
                derive_seasonal_kernel_window(record, variance_harmonics=3),
                derive_seasonal_kernel_window(record, groups=INDEX_GROUPS),
                derive_seasonal_kernel_window(record, weights_source="sub-basins: area")]
    # Assert
    assert len({base.fingerprint, *[variant.fingerprint for variant in variants]}) == 9
    sourced = variants[-1].to_document()
    assert sourced["weights_source"] == "sub-basins: area"
    assert np.array_equal(variants[-1].half_widths, base.half_widths)  # the source is provenance only
    rebuilt = SeasonalKernelWindow.from_document(sourced, variants[-1].weights)
    assert rebuilt.fingerprint == variants[-1].fingerprint
    for former in ("stochastics.ic-window/1.0", "stochastics.ic-window/1.1"):
        with pytest.raises(ValueError, match="derive the window again"):
            SeasonalKernelWindow.from_document({**base.to_document(), "format": former}, base.weights)
    with pytest.raises(ValueError, match="weights_source"):
        derive_seasonal_kernel_window(record, weights_source="two\nlines")
    assert base.fingerprint == derive_seasonal_kernel_window(record).fingerprint
    assert np.all((base.half_widths >= 7.0) & (base.half_widths <= 45.0))
    assert np.array_equal(np.round(base.half_widths / 1e-3) * 1e-3, base.half_widths)  # the 0.001-day rounding
    np.testing.assert_allclose(base.bandwidths, BANDWIDTH_FACTOR * base.half_widths)
    assert set(base.harmonics) == {"deficit", "baseflow"} and base.groups == DEFAULT_GROUPS
    assert base.to_document()["groups"] == ["deficit", "baseflow"]


def test_pools_take_no_part_in_the_default_window_and_ride_along_on_the_shared_date(world: World,
                                                                                    record: StateRecord) -> None:
    """The default groups are the deficit and the baseflow: a pool column moves no half-width; groups= adds it.

    The pool's state is still read at the event's one resampled date, with every other state.
    """
    # Arrange
    steep = 3.0 + 50.0 * np.sin(OMEGA * (day_of_year(record.calendar_ticks) - 1))
    changed = StateRecord("USCustomary", COLUMNS, record.calendar_ticks,
                          {**{c.name: record.values(c.name) for c in COLUMNS[:2]}, COLUMNS[2].name: steep})
    # Act
    base = derive_seasonal_kernel_window(record)
    moved_pool = derive_seasonal_kernel_window(changed)
    with_pool = derive_seasonal_kernel_window(changed, groups=INDEX_GROUPS)
    weighted_pool = derive_seasonal_kernel_window(record, groups=INDEX_GROUPS, weights={COLUMNS[2].name: 4.0})
    warm = add_initial_conditions(_sst(world), world.catalog, changed).events()
    # Assert
    assert DEFAULT_GROUPS == ("deficit", "baseflow")
    assert np.array_equal(base.half_widths, moved_pool.half_widths) and "pool" not in base.raw_half_widths
    assert "pool" in with_pool.raw_half_widths and "pool" in set(with_pool.governing)
    assert not np.array_equal(with_pool.half_widths, moved_pool.half_widths)
    assert weighted_pool.weights[COLUMNS[2].name] == 4.0 and COLUMNS[2].name not in base.weights
    with pytest.raises(ValueError, match="outside the window's groups"):
        derive_seasonal_kernel_window(record, weights={COLUMNS[2].name: 4.0})
    with pytest.raises(ValueError, match="groups"):
        derive_seasonal_kernel_window(record, groups=("pool", "snow"))
    with pytest.raises(ValueError, match="groups"):
        derive_seasonal_kernel_window(record, groups=())
    position = np.searchsorted(changed.calendar_ticks, np.asarray(warm["resampled_date"], dtype=np.int64))
    np.testing.assert_array_equal(np.asarray(warm[COLUMNS[2].name]), steep[position])


def test_the_date_and_season_arms_are_unchanged(world: World, record: StateRecord) -> None:
    """The sensitivity arms keep their window blocks and floor(u n) picks."""
    # Arrange
    recipe = _sst(world)
    # Act
    date = add_initial_conditions(recipe, world.catalog, record, mode="date").manifest.configuration
    season = add_initial_conditions(recipe, world.catalog, record, mode="season").manifest.configuration
    # Assert
    assert date["event_dependence"]["window"] == {"kind": "day_of_year", "half_width": 14}
    assert season["event_dependence"]["window"] == {"kind": "month", "half_width": 0}



@pytest.mark.parametrize("mode", ["seasonal-kernel", "date", "season"])
@pytest.mark.parametrize("layout", ["PointEstimate", "FullUncertainty"])
def test_every_state_of_an_event_is_the_record_row_of_its_one_resampled_date(world: World, mode: str,
                                                                              layout: str) -> None:
    """One D' per event: every ic__ and pool__ value equals the state record's row at resampled_date, exactly.

    Each record row carries a value unique to its row and column, so a value read at another date (a per-slot date)
    could not match; the window only chooses D', never a date per state.
    """
    # Arrange
    ticks = _calendar(datetime(1980, 1, 1), 14_610)
    phase = OMEGA * (day_of_year(ticks) - 1)
    rows = np.arange(ticks.size, dtype=np.float64)
    record = StateRecord("USCustomary", COLUMNS, ticks, {
        column.name: 1e6 * (k + 1) + rows + 0.25 * np.sin(phase + k) for k, column in enumerate(COLUMNS)})
    recipe = _sst(world, mode=layout, realizations=1 if layout == "PointEstimate" else 3)
    # Act
    events = add_initial_conditions(recipe, world.catalog, record, mode=mode).events()
    # Assert
    resampled = np.asarray(events["resampled_date"], dtype=np.int64)
    position = np.searchsorted(record.calendar_ticks, resampled)
    assert events.rows > 0 and np.array_equal(record.calendar_ticks[position], resampled)
    for column in COLUMNS:
        assert np.array_equal(np.asarray(events[column.name]), record.values(column.name)[position])


def test_harmonic_order_must_be_whole():
    from stochastics.recipe.seasonal_window import fit_harmonics

    with pytest.raises(ValueError, match="harmonics"):
        fit_harmonics(np.zeros(365), 1.75)
