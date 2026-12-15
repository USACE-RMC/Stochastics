"""Parent strata: full parent-stratum and conditional pattern weight composition.

The statistical checks draw a NumPy stream against six-standard-error bounds fixed before the draw; the
caller's buffers and worker clones reproduce the same rows.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from pynumerics.distributions import GeneralizedExtremeValue, UnivariateDistribution, create_distribution
from pynumerics.enums import ImportanceDistribution
from stochastics.sampling.events import SstEventSampler
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.parent_strata import PARENT_COLUMNS, SstParentSampler, make_stratification
from stochastics.sampling.stratify import CODED_WITHIN_BIN_RULES, MagnitudeStratification
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from transposition.test_depth_table import make_kernels


def make(rule: str = "uniform_in_probability") -> SstParentSampler:
    """An unequal-exposure parent with nontrivial conditional pattern proposals (``SstParentSamplerTests.Make``)."""
    table = TranspositionDepthTable.create(make_kernels(), 1.5)
    aligned = SstEventSampler(table, "mm", [1.0], RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.5, "mm"))
    return SstParentSampler(aligned, MagnitudeStratification(0.01, 0.9, 3, ImportanceDistribution.UNIFORM, rule), 1)


def test_worker_clone_and_fixed_bin_are_independent_and_reuse_buffers() -> None:
    sampler = make()
    clone = sampler.clone()
    uniforms = np.full(32, 0.4)
    rows = np.zeros(32 * 14)
    probabilities = np.zeros(32)
    weights = np.zeros(32)
    configuration = sampler.magnitude
    configuration.number_of_bins = 5
    clone.fill_fixed_quota_bin(0, uniforms, uniforms, rows, probabilities, weights)
    expected = rows.copy()
    for _ in range(10):
        clone.fill_fixed_quota_bin(0, uniforms, uniforms, rows, probabilities, weights)
        assert np.array_equal(rows, expected)
    assert sampler.bin_count == 3
    assert np.array_equal(sampler.sample_fixed_quota_bin(0, uniforms, uniforms).ravel(), expected)
    assert clone.aligned_sampler is not sampler.aligned_sampler
    with pytest.raises(ValueError, match="row-buffer"):
        sampler.fill_fixed_quota_bin(0, uniforms, uniforms, np.zeros(10), probabilities, weights)


@pytest.mark.parametrize("rule", CODED_WITHIN_BIN_RULES)
def test_fixed_quotas_reuse_native_rules_and_compose_the_conditional_ratio(rule: str) -> None:
    sampler = make(rule)
    magnitude = sampler.magnitude
    uniforms = [0.1, 0.4, 0.9]
    probabilities, weights = magnitude.sample_bin(1, uniforms)
    rows = sampler.sample_fixed_quota_bin(1, uniforms, [0.1, 0.6, 0.9])
    for i in range(3):
        assert rows[i, 8] == probabilities[i] and rows[i, 9] == weights[i]
        assert rows[i, 12] == pytest.approx(rows[i, 10] / rows[i, 11], abs=1e-14)
        assert rows[i, 13] == pytest.approx(weights[i] * rows[i, 12], abs=1e-14)
        assert rows[i, 6] == pytest.approx(rows[i, 5] * rows[i, 7], abs=1e-13)


def test_iid_full_support_and_annual_empty_atom() -> None:
    sampler = make()
    rows = sampler.sample_iid_rows([0.0, 0.999999], [0.0, 0.999999], [0.1, 0.9], [0.2, 0.3, 0.5])
    annual = sampler.sample_iid_rows([0.0], [0.01], [0.2], None, True)
    assert rows[0, 8] == 0 and rows[1, 8] > 0.99
    assert rows[0, 9] * rows[0, 12] == rows[0, 13]
    assert annual[0, 0] == -1 and annual[0, 6] == 0
    assert annual[0, 12] == 1
    with pytest.raises(ValueError, match="proposal"):
        sampler.sample_iid_rows([0.5], [0.5], [0.5], [0.0, 0.5, 0.5])
    with pytest.raises(ValueError, match="equal lengths"):
        sampler.sample_iid_rows([0.5], [0.5, 0.5], [0.5])


def test_construction_requires_a_parent_a_finite_tilt_and_no_skipping() -> None:
    table = TranspositionDepthTable.create(make_kernels(), 1.5)
    plain = SstEventSampler(table, "mm", [1.0])
    magnitude = MagnitudeStratification(0.01, 0.9, 3, "uniform", "uniform_in_variate")
    with pytest.raises(ValueError, match="parametric parent"):
        SstParentSampler(plain, magnitude)
    aligned = SstEventSampler(table, "mm", [1.0], RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.5, "mm"))
    with pytest.raises(ValueError, match="pattern_depth_exponent"):
        SstParentSampler(aligned, magnitude, math.inf)
    skipping = MagnitudeStratification(0.01, 0.9, 3, "uniform", "uniform_in_variate", skip_event_aep=0.5)
    with pytest.raises(ValueError, match="skipping"):
        SstParentSampler(aligned, skipping)
    with pytest.raises(ValueError, match="reduce the exponent"):
        SstParentSampler(aligned, magnitude, -1e6)
    sampler = SstParentSampler(aligned, magnitude, 1)
    with pytest.raises(ValueError, match="pair"):
        sampler.conditional_ratio(17)
    assert sampler.magnitude.to_xml() == magnitude.to_xml()
    assert len(PARENT_COLUMNS) == 14


def test_make_stratification_accepts_the_member_names_and_the_tokens() -> None:
    by_name = make_stratification(number_of_bins=3, scale="Log10Uniform", rule="Midpoint")
    by_token = make_stratification(number_of_bins=3, scale="log10_uniform", rule="midpoint")
    assert by_name.to_xml() == by_token.to_xml()
    assert by_name.is_initialized
    with pytest.raises(ValueError, match="integer"):
        make_stratification(number_of_bins=2.5)
    with pytest.raises(ValueError, match="rule"):
        make_stratification(rule="Unknown")


def _verification_sampler() -> SstParentSampler:
    """``SstParentSamplerVerification.MakeSampler``: depth-tilted proposals over tied and untied pairs."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    storms = [CatalogStorm(np.array([[[14, 2]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 14.0, 10.0),
              CatalogStorm(np.array([[[6, 6]]], dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 6.0, 20.0)]
    catalog = StormCatalog(grid, storms, 40.0, 1.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare(), 1)
    aligned = SstEventSampler(table, "mm", [1.0], RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1, "mm"))
    return SstParentSampler(aligned, MagnitudeStratification(0.01, 0.9, 3, "uniform", "uniform_in_probability"), 1)


def test_full_poisson_and_direct_annual_recover_the_known_parent_with_composed_weights() -> None:
    years = 120000
    rate = 2.0
    threshold = 10 - 2 * math.log(0.1)
    truth = 1 - math.exp(-rate * 0.1)
    joint_truth = 1 - math.exp(-rate * 0.1 / 3)
    nominal = np.array([1 / 3, 1 / 3, 1 / 6, 1 / 6])
    proposal = np.array([14 / 22, 2 / 22, 3 / 22, 3 / 22])
    pattern_second = float(np.sum(nominal * nominal / proposal))
    pi = np.array([0.1 + 0.89 / 3, 0.89 / 3, 1 - (0.1 + 2 * 0.89 / 3)])
    alpha = [0.3, 0.3, 0.4]
    event_second = pattern_second * float(np.sum(pi * pi / np.array(alpha)))
    year_second = math.exp(rate * (event_second - 1))
    tolerance = 6 * math.sqrt(year_second / years)
    sampler = _verification_sampler()
    rng = np.random.default_rng(92243)
    counts = rng.poisson(rate, years)
    n = int(counts.sum())
    rows = sampler.sample_iid_rows(rng.random(n), rng.random(n), rng.random(n), alpha)
    year = np.repeat(np.arange(years), counts)
    log_weight = np.zeros(years)
    np.add.at(log_weight, year, np.log(rows[:, 13]))
    hit = np.zeros(years, dtype=bool)
    marked = np.zeros(years, dtype=bool)
    np.logical_or.at(hit, year, rows[:, 6] > threshold)
    np.logical_or.at(marked, year, (rows[:, 6] > threshold) & (rows[:, 0] == 0))
    weight = np.exp(log_weight)
    pairs = np.zeros(4)
    np.add.at(pairs, rows[:, 0].astype(int), rows[:, 13])
    annual = sampler.sample_iid_rows(rng.random(years), rng.random(years), rng.random(years), alpha, True)
    annual_above = annual[annual[:, 6] > threshold, 13].sum()
    assert weight.sum() / years == pytest.approx(1, abs=tolerance)
    assert weight[hit].sum() / years == pytest.approx(truth, abs=tolerance)
    assert weight[marked].sum() / years == pytest.approx(joint_truth, abs=tolerance)
    assert annual_above / years == pytest.approx(truth, abs=6 * math.sqrt(event_second / years))
    np.testing.assert_allclose(pairs / n, nominal, rtol=0, atol=6 * math.sqrt(event_second / n))


def test_fill_refuses_buffers_it_cannot_write_in_place() -> None:
    sampler = make()
    uniforms = np.full(4, 0.4)
    good = (np.zeros((4, 14)), np.zeros(4), np.zeros(4))
    sampler.fill_fixed_quota_bin(0, uniforms, uniforms, *good)
    assert np.any(good[0] != 0)
    for rows, probabilities, weights in ((np.zeros((4, 14), order="F"), np.zeros(4), np.zeros(4)),
                                         (np.zeros((14, 4)).T, np.zeros(4), np.zeros(4)),
                                         (np.zeros(56, dtype=np.float32), np.zeros(4), np.zeros(4)),
                                         (np.zeros(56), np.zeros(4, dtype=np.float32), np.zeros(4))):
        with pytest.raises(TypeError, match="C-contiguous float64"):
            sampler.fill_fixed_quota_bin(0, uniforms, uniforms, rows, probabilities, weights)
    with pytest.raises(ValueError, match="same non-zero length"):
        sampler.fill_fixed_quota_bin(0, uniforms, uniforms, np.zeros(56), np.zeros(5), np.zeros(4))


KAPPA_FOUR = (0.8334 * 3.34, 0.2598 * 3.34, -0.0807, -0.0490)
"""A fitted 72-hour annual Kappa 4 (xi, alpha, kappa, h), whose quantile at ``exp(-23.08)`` is negative."""

KAPPA_FOUR_RATE = 23.08
"""The catalog rate at which the Kappa 4 quantile of ``exp(-lambda)`` falls below zero."""


def _annual_sampler(law: UnivariateDistribution, rate: float = KAPPA_FOUR_RATE) -> SstParentSampler:
    """The verification sampler's catalog at ``rate`` under a generic annual parent."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    storms = [CatalogStorm(np.array([[[14, 2]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 14.0, 10.0),
              CatalogStorm(np.array([[[6, 6]]], dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 6.0, 20.0)]
    catalog = StormCatalog(grid, storms, 40.0, 1.0, 1.0, arrival_rate=rate, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare(), 1)
    aligned = SstEventSampler(table, "mm", [1.0], RainfallParentDefinition.annual_distribution(law, 1, "mm"))
    return SstParentSampler(aligned, MagnitudeStratification(0.01, 0.9, 3, "uniform", "uniform_in_probability"), 1)


def _annual_rows(sampler: SstParentSampler, probabilities: list[float], zero_below_threshold: bool = True) -> np.ndarray:
    """Annual IID rows whose parent probabilities are ``probabilities`` (nominal bin proposal)."""
    ends = sampler.copy_probability_ends().tolist()
    bins, magnitudes = [], []
    for p in probabilities:
        b = next(i for i, end in enumerate(ends) if p < end)
        lower = 0.0 if b == 0 else ends[b - 1]
        bins.append((lower + ends[b]) / 2.0)
        magnitudes.append((p - lower) / (ends[b] - lower))
    return sampler.sample_iid_rows(bins, magnitudes, [0.5] * len(probabilities), None, True, zero_below_threshold)


@pytest.mark.parametrize(("law", "rate"), [(create_distribution("KappaFour", list(KAPPA_FOUR)), KAPPA_FOUR_RATE),
                                           (GeneralizedExtremeValue(2.78, 0.87, -0.08), 5.0)], ids=["kappa4", "gev"])
def test_annual_scope_targets_are_the_annual_law_quantiles(law: UnivariateDistribution, rate: float) -> None:
    # Arrange: annual non-exceedance probabilities across [0.01, 1 - 1e-5]
    sampler = _annual_sampler(law, rate)
    probabilities = np.concatenate([np.linspace(0.01, 0.99, 99), 1.0 - np.logspace(-2, -5, 31)]).tolist()
    # Act
    rows = _annual_rows(sampler, probabilities)
    # Assert: the target is G^-1(p) of the row's own probability; the rate enters only the alignment
    assert np.all(rows[:, 0] >= 0)
    expected = np.asarray(law.inverse_cdf(rows[:, 8]), dtype=np.float64)
    np.testing.assert_allclose(rows[:, 6], expected, rtol=1e-12, atol=0)


def test_annual_draws_at_or_below_zero_depth_are_the_empty_year_atom() -> None:
    # Arrange: G^-1(exp(-lambda)) < 0 < G^-1(p) only above G(0)
    law = create_distribution("KappaFour", list(KAPPA_FOUR))
    sampler = _annual_sampler(law)
    floor = math.exp(-KAPPA_FOUR_RATE)
    zero = float(law.cdf(0.0))
    assert floor < zero
    probabilities = [floor / 2, floor * 1.0001, (floor + zero) / 2, zero * 0.9999, zero * 1.01]
    # Act
    rows = _annual_rows(sampler, probabilities)
    # Assert: below the Poisson floor and in the band G^-1(p) <= 0 both write the empty year
    for row in rows[:4]:
        assert row[0] == -1 and row[6] == 0 and row[12] == 1 and row[13] == row[9]
    assert rows[4, 0] >= 0 and rows[4, 6] == pytest.approx(float(law.inverse_cdf(rows[4, 8])), rel=1e-12)
    assert rows[4, 6] > 0


def test_scale_policy_refuses_a_generic_negative_lower_tail() -> None:
    law = create_distribution("KappaFour", list(KAPPA_FOUR))
    sampler = _annual_sampler(law)
    floor = math.exp(-KAPPA_FOUR_RATE)
    zero = float(law.cdf(0.0))
    for p in (floor / 2, (floor + zero) / 2):
        with pytest.raises(NotImplementedError, match="analytic GEV/GPD parent"):
            _annual_rows(sampler, [p], zero_below_threshold=False)
    above = _annual_rows(sampler, [0.5], zero_below_threshold=False)
    assert above[0, 6] == pytest.approx(float(law.inverse_cdf(above[0, 8])), rel=1e-12)
