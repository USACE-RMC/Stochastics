"""The parameter-set sampler, the common-random-number reuse, and the covariances of the Pearson III,
log-Pearson III, LogNormal and LnNormal parents."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics._dotnet import format_g17
from stochastics.frequency import regional, sampler as sampler_module
from stochastics.frequency.enums import FrequencyUncertaintyMethod, ParameterDrawDesign
from stochastics.frequency.sampler import (
    ParameterSampler,
    sample_gev_parameter_sets,
    sample_parameter_sets,
    validity_mask,
)
from stochastics.random import MersenneTwister, _zero_latin_hypercube, _zero_uniform, derive_seed
from pynumerics import distributions as dist
from pynumerics.multivariate import MultivariateNormal
from pynumerics.distributions import standard_cdf

BLAKELY = dist.GeneralizedExtremeValue(4.8294, 1.2409, -0.1136)
CELLS = [
    (FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL, ParameterDrawDesign.SIMPLE_RANDOM),
    (FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL, ParameterDrawDesign.LATIN_HYPERCUBE),
    (FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL, ParameterDrawDesign.SIMPLE_RANDOM),
    (FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL, ParameterDrawDesign.LATIN_HYPERCUBE),
]
FIRST_ROW_BITS = [
    (0x4014155D764D6FBA, 0x3FF6AE3AE31E4542, 0xBFBD1A8166CF07A5),
    (0x4012B68DCF87B0C4, 0x3FF42A179F1312D8, 0xBFCD26EC25610BD5),
    (0x4014155D764D6FBA, 0x3FF6E441AFA4BB43, 0xBFBD1A8166CF07A6),
    (0x4012B68DCF87B0C4, 0x3FF42AB714207C64, 0xBFCD26EC25610BD5),
]
"""The pinned first rows (Blakely parent, n 115.53, 200 sets, seed 12345); the Latin hypercube shape
words moved seven ulps (0xBFCD26EC25610BCE) when Numerics' ``Tools.Log1p`` took the compensated form."""


def as_bits(values: np.ndarray) -> np.ndarray:
    """Return the int64 bit patterns of a float array."""
    return np.ascontiguousarray(values, dtype=np.float64).view(np.int64)


def test_first_rows_match_the_pinned_bit_patterns_within_four_ulps() -> None:
    for cell, (method, design) in enumerate(CELLS):
        sets = sample_parameter_sets(method, design, BLAKELY, 115.53, 200, 12345)
        pinned = np.array(FIRST_ROW_BITS[cell], dtype=np.uint64).view(np.int64)
        assert np.all(np.abs(as_bits(sets[0]) - pinned) <= 4), f"{method.value}/{design.value}"


def test_kernel_wrapper_equals_the_plain_simple_random_cell() -> None:
    kernel = sample_gev_parameter_sets(BLAKELY, 115.53, 200, 12345)
    wrapper = sample_parameter_sets("AsymptoticNormal", "SimpleRandom", BLAKELY, 115.53, 200, 12345)
    assert np.array_equal(as_bits(kernel), as_bits(wrapper))


@pytest.mark.parametrize(("method", "design"), CELLS)
def test_every_cell_returns_count_by_three_finite_values(method: FrequencyUncertaintyMethod,
                                                         design: ParameterDrawDesign) -> None:
    sets = sample_parameter_sets(method, design, BLAKELY, 115.53, 200, 12345)
    assert sets.shape == (200, 3)
    assert np.all(np.isfinite(sets))


def test_kernel_sampler_is_bit_deterministic() -> None:
    fitted = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    first = sample_gev_parameter_sets(fitted, 100.0, 500, 12345)
    assert np.array_equal(as_bits(first), as_bits(sample_gev_parameter_sets(fitted, 100.0, 500, 12345)))


def test_quadrupled_sample_size_halves_every_deviation() -> None:
    fitted = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    mean = np.array(fitted.parameters)
    at_n = sample_gev_parameter_sets(fitted, 100.0, 200, 42)
    at_four_n = sample_gev_parameter_sets(fitted, 400.0, 200, 42)
    deviation = at_n - mean
    assert np.all(np.abs((at_four_n - mean) - deviation / 2.0) <= np.abs(deviation) * 1e-12 + 1e-300)


def test_kernel_sampler_matches_a_hand_built_unit_draw() -> None:
    fitted = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    unit = MultivariateNormal(np.zeros(3), fitted.parameter_covariance(1)).generate_random_values(300, 2026)
    expected = np.array(fitted.parameters) + unit * (1.0 / math.sqrt(75.0))
    assert np.array_equal(as_bits(expected), as_bits(sample_gev_parameter_sets(fitted, 75.0, 300, 2026)))


def test_kernel_sampler_guards_and_regularity() -> None:
    fitted = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    with pytest.raises(TypeError):
        sample_gev_parameter_sets(None, 100.0, 100, 1)
    for size, count, seed in ((0.0, 100, 1), (math.nan, 100, 1), (100.0, 99, 1), (100.0, 100, 0), (100.0, 100, -1)):
        with pytest.raises(ValueError):
            sample_gev_parameter_sets(fitted, size, count, seed)
    with pytest.raises(RuntimeError, match="1/2"):
        sample_gev_parameter_sets(dist.GeneralizedExtremeValue(4.0, 1.0, 0.6), 100.0, 100, 1)
    try:
        assert sample_gev_parameter_sets(dist.GeneralizedExtremeValue(4.0, 1.0, 0.49), 100.0, 100, 1).shape[0] == 100
    except RuntimeError:
        pass


@pytest.mark.parametrize("kappa", [0.6, 0.4999999, -5.0])
def test_unresolved_covariance_is_wrapped_with_the_shape(kappa: float) -> None:
    with pytest.raises(RuntimeError) as failure:
        sample_gev_parameter_sets(dist.GeneralizedExtremeValue(4.0, 1.0, kappa), 100.0, 100, 1)
    message = str(failure.value)
    assert format_g17(kappa) in message
    assert "1/2" in message
    assert failure.value.__cause__ is not None


def test_latin_hypercube_stratifies_the_first_marginal() -> None:
    gev = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    sd = math.sqrt(gev.parameter_covariance(1)[0, 0])
    draws = sample_parameter_sets("AsymptoticNormal", "LatinHypercube", gev, 1.0, 200, 2026)
    bins = np.minimum(199, np.floor(standard_cdf((draws[:, 0] - gev.location) / sd) * 200).astype(int))
    assert np.unique(bins).size == 200


@pytest.mark.parametrize("design", list(ParameterDrawDesign))
def test_draws_are_deterministic_and_seed_sensitive(design: ParameterDrawDesign) -> None:
    gev = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    first = sample_parameter_sets("AsymptoticNormal", design, gev, 80.0, 300, 11)
    assert np.array_equal(first, sample_parameter_sets("AsymptoticNormal", design, gev, 80.0, 300, 11))
    assert not np.array_equal(first, sample_parameter_sets("AsymptoticNormal", design, gev, 80.0, 300, 12))


def test_sampler_guards() -> None:
    gev = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    with pytest.raises(TypeError):
        sample_parameter_sets("AsymptoticNormal", "SimpleRandom", None, 10.0, 100, 1)
    for parent, size, count, seed, method in (
            (dist.GeneralizedExtremeValue(4.0, -1.0, 0.0), 10.0, 100, 1, "AsymptoticNormal"),
            (gev, 0.0, 100, 1, "AsymptoticNormal"), (gev, 10.0, 99, 1, "AsymptoticNormal"),
            (gev, 10.0, 100, 0, "AsymptoticNormal"), (gev, 10.0, 100, 1, "Bootstrap")):
        with pytest.raises(ValueError):
            sample_parameter_sets(method, "SimpleRandom", parent, size, count, seed)
    with pytest.raises(ValueError):
        sample_parameter_sets("NotAMethod", "SimpleRandom", gev, 10.0, 100, 1)


def test_linked_scales_stay_positive_where_plain_fails() -> None:
    gev = dist.GeneralizedExtremeValue(4.0, 1.0, -0.4)
    plain = sample_parameter_sets("AsymptoticNormal", "SimpleRandom", gev, 10.0, 10000, 12345)
    linked = sample_parameter_sets("LinkedAsymptoticNormal", "SimpleRandom", gev, 10.0, 10000, 12345)
    assert np.count_nonzero(~(plain[:, 1] > 0.0)) > 0
    assert np.all((linked[:, 1] > 0.0) & np.isfinite(linked[:, 1]))


@pytest.mark.parametrize("design", list(ParameterDrawDesign))
def test_linked_common_random_numbers_scale_by_root_n(design: ParameterDrawDesign) -> None:
    eta_hat = np.array([BLAKELY.location, math.log(BLAKELY.scale), BLAKELY.shape])
    a = sample_parameter_sets("LinkedAsymptoticNormal", design, BLAKELY, 100.0, 500, 99)
    b = sample_parameter_sets("LinkedAsymptoticNormal", design, BLAKELY, 400.0, 500, 99)
    ea = np.column_stack([a[:, 0], np.log(a[:, 1]), a[:, 2]])
    eb = np.column_stack([b[:, 0], np.log(b[:, 1]), b[:, 2]])
    assert np.all(np.abs(10.0 * (ea - eta_hat) - 20.0 * (eb - eta_hat)) <= 1e-12)


def test_linked_draws_are_centred_in_link_space() -> None:
    sets = sample_parameter_sets("LinkedAsymptoticNormal", "LatinHypercube", BLAKELY, 100.0, 10000, 12345)
    log_scale = np.log(sets[:, 1])
    sd = math.sqrt(float(np.sum((log_scale - log_scale.mean()) ** 2)) / 9999.0)
    assert abs(log_scale.mean() - math.log(BLAKELY.scale)) <= 3.0 * sd / 100.0


def test_linked_method_refuses_other_families() -> None:
    with pytest.raises(ValueError, match="GEV"):
        sample_parameter_sets("LinkedAsymptoticNormal", "SimpleRandom", dist.Gumbel(10.0, 2.0), 50.0, 100, 1)


@pytest.mark.parametrize(("method", "design"), CELLS)
def test_one_sampler_reproduces_fresh_draws_at_every_record_length(method: FrequencyUncertaintyMethod,
                                                                   design: ParameterDrawDesign) -> None:
    sampler = ParameterSampler(method, design, BLAKELY, 300, 7)
    for n in (10.0, 37.25, 115.53138619436638, 5000.0):
        assert np.array_equal(as_bits(sampler.sets(n)), as_bits(sample_parameter_sets(method, design, BLAKELY, n, 300, 7)))


def test_plain_cells_serve_every_family_with_a_covariance() -> None:
    parents = [dist.Gumbel(10.0, 2.0), dist.Normal(10.0, 2.0), dist.GeneralizedPareto(1.0, 2.0, 0.1),
               dist.LogNormal(1.0, 0.2), dist.LnNormal(10.0, 3.0), dist.PearsonTypeIII(10.0, 2.0, 0.5),
               dist.LogPearsonTypeIII(1.0, 0.2, 0.3)]
    for parent in parents:
        for design in ParameterDrawDesign:
            sets = sample_parameter_sets("AsymptoticNormal", design, parent, 50.0, 200, 3)
            assert sets.shape == (200, parent.number_of_parameters)
            assert np.all(np.isfinite(sets))


def test_families_without_a_covariance_are_refused() -> None:
    with pytest.raises(ValueError, match="exposes no MLE-asymptotic parameter covariance"):
        sample_parameter_sets("AsymptoticNormal", "SimpleRandom", dist.Uniform(0.0, 1.0), 50.0, 200, 3)


def test_validity_mask_matches_the_family_rule() -> None:
    rows = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [math.nan, 1.0, 0.0], [1.0, math.inf, 0.0], [1.0, 1.0, math.nan]])
    expected = [dist.GeneralizedExtremeValue.validate_parameters(row) is None for row in rows.tolist()]
    assert validity_mask(BLAKELY, rows).tolist() == expected == [True, False, False, False, False]
    gumbel_rows = np.array([[1.0, 1.0], [1.0, -1.0]])
    assert validity_mask(dist.Gumbel(0.0, 1.0), gumbel_rows).tolist() == [True, False]


def test_pearson_covariance_regimes_and_regularity() -> None:
    small = dist.PearsonTypeIII(100.0, 10.0, 0.3).parameter_covariance(1)
    large = dist.PearsonTypeIII(100.0, 10.0, 1.0).parameter_covariance(4)
    for covariance in (small, large):
        assert np.allclose(covariance, covariance.T) and np.all(np.linalg.eigvalsh(covariance) > 0.0)
    assert small[0, 0] == 100.0 and small[0, 1] == 15.0 and small[0, 2] == 0.0
    assert large[0, 0] == 25.0
    with pytest.raises(ValueError, match="sqrt\\(2\\)"):
        dist.PearsonTypeIII(100.0, 10.0, 1.5).parameter_covariance(1)
    with pytest.raises(ValueError):
        dist.PearsonTypeIII(100.0, 10.0, 0.3).parameter_covariance(0)
    log_space = dist.LogPearsonTypeIII(3.0, 0.2, 0.1).parameter_covariance(2)
    assert np.array_equal(log_space, dist.PearsonTypeIII(3.0, 0.2, 0.1).parameter_covariance(2))


def test_log_normal_covariances() -> None:
    assert np.array_equal(dist.LogNormal(3.0, 0.5).parameter_covariance(4), [[0.0625, 0.0], [0.0, 0.03125]])
    for parent in (dist.LnNormal(10.0, 4.0), dist.LnNormal(10.0, 40.0)):
        covariance = parent.parameter_covariance(1)
        assert np.allclose(covariance, covariance.T) and np.all(np.linalg.eigvalsh(covariance) > 0.0)
    # Delta method check of the physical-moment covariance at a small log variance.
    parent = dist.LnNormal.from_log_parameters(2.0, 0.1)
    mu, sigma, h = 2.0, 0.1, 1e-6

    def moments(m: float, s: float) -> np.ndarray:
        candidate = dist.LnNormal.from_log_parameters(m, s)
        return np.array([candidate.mean, candidate.standard_deviation])

    jacobian = np.column_stack([(moments(mu + h, sigma) - moments(mu - h, sigma)) / (2 * h),
                                (moments(mu, sigma + h) - moments(mu, sigma - h)) / (2 * h)])
    expected = jacobian @ np.diag([sigma * sigma, sigma * sigma / 2.0]) @ jacobian.T
    np.testing.assert_allclose(parent.parameter_covariance(1), expected, rtol=1e-6)


ZERO_SEED, ZERO_PLACE = derive_seed(41001529, "region.homogeneity/124"), 3318
"""A seed, and the place among its generator's outputs of an output of exactly zero."""


def test_a_simple_random_draw_holding_a_zero_uniform_takes_the_next_seed() -> None:
    # Arrange: 1,200 rows of three parameters read past the zero, 1,100 rows stop before it
    parent = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    again = derive_seed(ZERO_SEED, "frequency.parameter-sampler/again")
    assert 1100 * 3 <= ZERO_PLACE < 1200 * 3 and not _zero_uniform(again, 3600)

    # Act
    guarded = ParameterSampler("AsymptoticNormal", "SimpleRandom", parent, 1200, ZERO_SEED)
    successor = ParameterSampler("AsymptoticNormal", "SimpleRandom", parent, 1200, again)
    kept = ParameterSampler("AsymptoticNormal", "SimpleRandom", parent, 1100, ZERO_SEED)
    unit = MultivariateNormal(np.zeros(3), kept.unit_covariance)

    # Assert: the raw draw holds the -38.47, the guarded one is the successor's, and a shorter draw keeps its seed
    assert np.abs(np.asarray(unit.generate_random_values(1200, ZERO_SEED)) / np.sqrt(np.diag(kept.unit_covariance))).max() > 30
    np.testing.assert_array_equal(guarded.sets(50.0), successor.sets(50.0))
    np.testing.assert_allclose(kept.sets(1.0) - np.array(parent.parameters), unit.generate_random_values(1100, ZERO_SEED), atol=1e-9)


def test_the_latin_hypercube_replay_gives_the_lowest_bin_of_every_column() -> None:
    # Arrange: independent normals, whose uniforms are read back
    count, columns, seed = 100, 4, 12345
    z = np.asarray(MultivariateNormal(np.zeros(columns), np.eye(columns)).latin_hypercube_random_values(count, seed))

    # Act: each column's generator is seeded by the next integer of the master, and its first output places the lowest bin
    master = MersenneTwister(seed)
    lowest = [MersenneTwister(master.next_int31()).next_double() / count for _ in range(columns)]

    # Assert
    np.testing.assert_allclose(np.asarray(standard_cdf(z)).min(axis=0), lowest, rtol=1e-9, atol=0.0)
    assert not _zero_latin_hypercube(seed, columns)


def test_a_latin_hypercube_draw_holding_a_zero_uniform_takes_the_next_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: seed 7 is declared to hold a zero
    parent = dist.GeneralizedExtremeValue(4.0, 1.0, -0.1)
    expected = ParameterSampler("AsymptoticNormal", "LatinHypercube", parent, 100, derive_seed(7, "frequency.parameter-sampler/again"))
    monkeypatch.setattr(sampler_module, "_zero_latin_hypercube", lambda seed, columns: seed == 7 and columns == 3)

    # Act
    guarded = ParameterSampler("AsymptoticNormal", "LatinHypercube", parent, 100, 7)

    # Assert
    np.testing.assert_array_equal(guarded.sets(50.0), expected.sets(50.0))


def test_a_regional_bootstrap_realization_holding_a_zero_uniform_takes_the_next_seed() -> None:
    again = derive_seed(ZERO_SEED, f"{regional.BOOTSTRAP_STREAM}/again")
    assert regional._realization_seed(ZERO_SEED, ZERO_PLACE) == ZERO_SEED           # the zero is not read
    assert regional._realization_seed(ZERO_SEED, ZERO_PLACE + 1) == again
