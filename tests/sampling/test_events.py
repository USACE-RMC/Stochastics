"""The IID SST event sampler: likelihoods, magnitude alignment, realized exposure measures and records.

Covers the event sampler (the bulk-peak test lives with the scaler), sampled events, fixed-quota event metadata
and sampling bands, with determinism checks across clones and batches; the statistical checks draw NumPy streams
against fixed six-standard-error bounds, not bit comparisons.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.sampling.events import (
    EVENT_COLUMNS,
    SstEventSampler,
    SstFixedQuotaEventMetadata,
    SstSampledEvent,
    _cumulative,
    _select,
    _select_many,
)
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.scaling import SstStormScaler
from transposition.test_depth_table import make_kernels


def _table() -> TranspositionDepthTable:
    """The depth-table fixture at 1.5 h: depths 14, 2, 6, 6; nominal pair masses 1/3, 1/3, 1/6, 1/6."""
    return TranspositionDepthTable.create(make_kernels(), 1.5)


def _gpd(shape: float = 0.0, duration: float = 1.5) -> RainfallParentDefinition:
    """The verification's POT parent: threshold 10, scale 2, rate 2."""
    return RainfallParentDefinition.pot_gpd(10, 2, shape, 2, duration, "mm")


def _row(event: SstSampledEvent) -> list[float]:
    """The 18 ``EVENT_COLUMNS`` of one event."""
    return [getattr(event, name) for name in EVENT_COLUMNS]


def test_copy_support_rows_binds_pair_and_conditional_provenance() -> None:
    sampler = SstEventSampler(_table(), "mm", [1.0], _gpd())
    rows = sampler.copy_support_rows([0, 3])
    quantiles = sampler.parent.quantile_rows([1.0, 0.5])
    assert rows.shape == (2, 8)
    assert rows[0, 4] == 14 and rows[0, 6] == pytest.approx(1 / 3, abs=1e-14)
    assert rows[1, 4] == 6 and rows[1, 6] == pytest.approx(1 / 6, abs=1e-14)
    np.testing.assert_array_equal(quantiles, [sampler.parent.quantile(0), sampler.parent.quantile(0.5)])
    with pytest.raises(ValueError, match="pair_indices"):
        sampler.copy_support_rows([-1])


def test_select_pattern_rows_use_parent_survival_and_nominal_conditionals() -> None:
    sampler = SstEventSampler(_table(), "mm", [0.2, 0.5, 1.0], _gpd(), [0.2, 0.3, 0.5])
    selected = sampler.sample(0.9, 0.37, 0.64, 0.71)
    rows = sampler.select_pattern_rows([selected.parent_event_survival, 1.0, 1e-250], [0.37] * 3, [0.64] * 3)
    assert rows.shape == (3, 8)
    assert rows[0, 0] == selected.pair_index
    assert rows[0, 4] == selected.catalog_depth
    assert rows[0, 6] == selected.conditional_storm_probability
    assert rows[0, 7] == selected.conditional_placement_probability
    assert rows[1, 3] == 0
    assert rows[2, 3] == 2
    with pytest.raises(ValueError, match="parent_survivals"):
        sampler.select_pattern_rows([0.0], [0.5], [0.5])
    with pytest.raises(ValueError, match="equal lengths"):
        sampler.select_pattern_rows([0.5], [], [0.5])


def test_bands_preserve_pair_mass_and_align_parent_intervals() -> None:
    table = _table()
    definition = _gpd()
    sampler = SstEventSampler(table, "mm", [0.2, 0.5, 1.0], definition, [0.2, 0.3, 0.5])
    pair_mass = np.zeros(4)
    mean_weight = 0.0
    for band in sampler.bands:
        band_uniform = sum(b.proposal_probability for b in sampler.bands[:band.index]) + band.proposal_probability / 2
        for placement_uniform in (0.25, 0.75):
            event = sampler.sample(band_uniform, 0.5, placement_uniform, 0.5)
            pair_mass[event.pair_index] += band.proposal_probability / 2 * event.event_likelihood_ratio
            mean_weight += band.proposal_probability / 2 * event.event_likelihood_ratio
            assert band.nominal_probability == pytest.approx(1 / 3, abs=1e-14)
            assert event.conditional_likelihood_ratio == 1
            assert event.nominal_pair_probability / event.proposal_pair_probability == pytest.approx(
                event.event_likelihood_ratio, abs=1e-14)
            assert math.exp(event.log_event_likelihood_ratio) == pytest.approx(event.event_likelihood_ratio, abs=1e-14)
            assert 1 - sampler.parent.survival(event.target_depth) == pytest.approx(
                (band.parent_cdf_lower + band.parent_cdf_upper) / 2, abs=1e-14)
            assert event.multiplier * event.catalog_depth == pytest.approx(event.target_depth, abs=1e-13)
    assert mean_weight == pytest.approx(1, abs=1e-14)
    np.testing.assert_allclose(pair_mass, table.nominal_probabilities, rtol=0, atol=1e-14)
    largest = math.nextafter(1.0, 0.0)
    assert sampler.sample(0.99, 0.5, 0.5, largest).catalog_depth == 14
    assert sampler.sample(0.99, 0.5, 0.5, largest).target_depth > 80
    with pytest.raises(ValueError, match="parent"):
        SstEventSampler(table, "in", [1.0], definition)
    with pytest.raises(ValueError, match="proposal_probabilities"):
        SstEventSampler(table, "mm", [0.5, 1.0], definition, [1.0, 0.0])
    with pytest.raises(ValueError, match="uniform"):
        sampler.sample(1, 0, 0, 0)


def _dry_table() -> TranspositionDepthTable:
    """A one-storm, three-placement fixture whose first placement is dry (depths 0, 4, 16 at 2 h)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=3, crs="TEST")
    storm = CatalogStorm(np.array([[[0, 2, 8]], [[0, 2, 8]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0,
                         16.0, 10.0)
    catalog = StormCatalog(grid, [storm], 10.0, 2.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2], [1.0, 1.0, 1.0], 3.0)
    return TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare(), 2)


def test_dry_patterns_and_empty_bands_are_explicit() -> None:
    table = _dry_table()
    parametric = SstEventSampler(table, "mm", [0.1, 0.2, 0.6, 1.0], _gpd(duration=2))
    plain = SstEventSampler(table, "mm", [1.0])
    assert [b.nominal_probability for b in parametric.bands] == [0.5, 0.0, 0.5, 0.0]
    assert parametric.excluded_dry_shape_probability == pytest.approx(1 / 3, abs=1e-14)
    assert parametric.arrival_rate == 2
    assert plain.excluded_dry_shape_probability == 0
    assert plain.sample(0.5, 0.5, 0, 0.5).catalog_depth == 0
    assert plain.sample(0.5, 0.5, 0, 0.5).multiplier == 1


def test_multiplicities_resolve_the_parent_at_the_same_operative_rate() -> None:
    kernels = make_kernels()
    table = TranspositionDepthTable.create(kernels, 1.5)
    annual = RainfallParentDefinition.annual_gev(20, 2, 0, 1.5, "mm")
    sampler = SstEventSampler(table, "mm", [0.5, 1.0], annual, storm_multiplicities=[0, 3])
    counted = StormCatalog(kernels.catalog.grid, kernels.catalog.storms, 40.0, 3.0, 1.0)
    resolved = annual.resolve(counted, [2, 0])
    assert sampler.arrival_rate == 2
    assert sampler.parent.arrival_rate == 2
    assert sampler.sample(0.5, 0.5, 0.5, 0.5).storm_index == 1
    assert resolved.arrival_rate == pytest.approx(0.2, abs=1e-15)
    assert resolved.clone().arrival_rate == resolved.arrival_rate
    with pytest.raises(RuntimeError, match="reference rate"):
        RainfallParentDefinition.pot_gpd(10, 2, 0, 0.15, 1.5, "mm").resolve(counted, [2, 0])
    with pytest.raises(ValueError, match="multiplicities"):
        SstEventSampler(table, "mm", [1.0], storm_multiplicities=[0, 0])


def test_prepared_sampling_is_deterministic_across_clones_and_batches() -> None:
    table = _table()
    parent = _gpd(0.1)
    sampler = SstEventSampler(table, "mm", [0.2, 0.5, 1.0], parent)
    clone = sampler.clone()
    band_uniforms = [(i + 0.5) / 256 for i in range(256)]
    serial = [sampler.sample(u, 0.33, 0.77, 0.9) for u in band_uniforms]
    cloned = [clone.sample(u, 0.33, 0.77, 0.9) for u in reversed(band_uniforms)][::-1]
    batch: list[SstSampledEvent | None] = [None] * 256
    sampler.fill_batch(band_uniforms, [0.33] * 256, [0.77] * 256, [0.9] * 256, batch)
    assert serial == cloned == batch
    assert clone.parent is not sampler.parent and clone.bands is sampler.bands
    assert sampler.context_fingerprint == clone.context_fingerprint
    identity = SstEventSampler(table, "mm", [0.2, 0.5, 1.0], parent, storm_multiplicities=[1, 1])
    assert sampler.context_fingerprint == identity.context_fingerprint
    assert sampler.sample(0.6, 0.3, 0.7, 0.8) == identity.sample(0.6, 0.3, 0.7, 0.8)
    rows = sampler.sample_rows([0.6], [0.3], [0.7], [0.8])
    one = sampler.sample(0.6, 0.3, 0.7, 0.8)
    assert rows[0, 0] == one.pair_index
    assert rows[0, 6] == one.target_depth
    assert rows[0, 14] == one.event_likelihood_ratio
    assert rows[0, 17] == one.proposal_pair_probability
    assert rows.tolist()[0] == _row(one)
    with pytest.raises(ValueError, match="equal lengths"):
        sampler.sample_rows([0.5], [0.5], [0.5], [])
    with pytest.raises(ValueError, match="equal lengths"):
        sampler.fill_batch([0.5], [0.5], [0.5], [0.5], [None, None])


def test_unrepresentable_positive_support_raises_instead_of_dropping_a_storm() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    storms = [CatalogStorm(np.array([[[14]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 14.0, 1e308),
              CatalogStorm(np.array([[[6]]], dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 6.0, 1e-10)]
    catalog = StormCatalog(grid, storms, 40.0, 1.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, basin)).prepare(), 1)
    assert table.nominal_probabilities[0] > 0
    with pytest.raises(ValueError, match="underflows"):
        SstEventSampler(table, "mm", [1.0], storm_multiplicities=[1, 2147483647])


def test_construction_validates_ends_units_and_cutoff() -> None:
    table = _table()
    for ends in ([], [0.5], [0.0, 1.0], [0.6, 0.5, 1.0], [math.nan, 1.0]):
        with pytest.raises(ValueError, match="Band ends"):
            SstEventSampler(table, "mm", ends)
    with pytest.raises(ValueError, match="whitespace"):
        SstEventSampler(table, " ", [1.0])
    with pytest.raises(TypeError):
        SstEventSampler(None, "mm", [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="minimum_pattern_depth"):
        SstEventSampler(table, "mm", [1.0], minimum_pattern_depth=1.0)
    with pytest.raises(ValueError, match="parent"):
        SstEventSampler(TranspositionDepthTable.create(make_kernels(), 1.0), "mm", [1.0], _gpd())
    with pytest.raises(RuntimeError, match="parametric parent"):
        SstEventSampler(table, "mm", [1.0]).quantile_in_band(0, 0.5)


def test_minimum_pattern_depth_is_explicit_and_does_not_change_the_rate() -> None:
    table = _table()
    sampler = SstEventSampler(table, "mm", [1.0], _gpd(), minimum_pattern_depth=5)
    assert sampler.arrival_rate == 2
    assert sampler.eligible_shape_probability == pytest.approx(2 / 3, abs=1e-14)
    assert sampler.sample(0.5, 0.5, 0.5, 0.5).catalog_depth > 5
    with pytest.raises(ValueError, match="No eligible"):
        SstEventSampler(table, "mm", [1.0], _gpd(), minimum_pattern_depth=14)


def test_in_band_selections_follow_the_band_tables() -> None:
    sampler = SstEventSampler(_table(), "mm", [0.2, 0.5, 1.0], _gpd())
    for band in range(3):
        storm = sampler.select_storm_in_band(band, 0.5)
        groups = sampler.band_groups(band)
        assert storm in [int(sampler.depth_table.storm_indices[g[0]]) for g in groups]
        placement = sampler.select_placement_in_band(band, storm, 0.5)
        assert placement in sampler.depth_table.placement_indices.tolist()
    with pytest.raises(ValueError, match="absent"):
        sampler.select_placement_in_band(2, 1, 0.5)
    with pytest.raises(ValueError, match="band"):
        sampler.select_storm_in_band(3, 0.5)


def test_cumulative_and_select_are_pinned() -> None:
    table = _cumulative([0.0, 1.0, 0.0, 2.0, 0.0])
    assert table.tolist() == [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0]
    assert _select(table, 0.0) == 1 and _select(table, 0.5) == 3 and _select(table, 0.99) == 3
    with pytest.raises(ValueError, match="cumulative double precision"):
        _cumulative([1.0, 1e-300])
    uniforms = np.linspace(0, 0.999, 41)
    noisy = np.array([0.1, 0.1, 0.05, 0.6, 0.6, 1.0])
    for cumulative in (table, noisy, np.array([1.0])):
        assert _select_many(cumulative, uniforms).tolist() == [_select(cumulative, u) for u in uniforms.tolist()]


def test_weight_components_are_distinct_from_the_integration_contribution() -> None:
    event = SstSampledEvent(0, 0, 0, 0, 2, 0, 10, 5, 0.1, 0.1, 0.5, 0.25, 0.5)
    assert event.conditional_likelihood_ratio == 1
    assert event.event_likelihood_ratio == 0.2
    assert event.nominal_pair_probability == 0.0125
    assert event.proposal_pair_probability == 0.0625
    assert event.integration_weight(100) == 0.002
    with pytest.raises(ValueError, match="sample_count"):
        event.integration_weight(0)


def test_fixed_quota_metadata_weight_scope_is_explicit() -> None:
    metadata = SstFixedQuotaEventMetadata(0, 1, datetime(2000, 1, 1), 24, 10, 5, 9, 0, "mm", "peak_duration_window",
                                          0.1, 0.5, 0.001)
    assert metadata.weight_scope == "fixed-quota"
    assert metadata.conditional_likelihood_ratio == 1
    assert metadata.event_likelihood_ratio is None
    assert metadata.integration_weight == 0.001
    assert metadata.parent_integration_weight == 0.001
    assert metadata.target_depth != metadata.global_peak_depth


def test_ties_expose_actual_intervals_and_an_empty_band() -> None:
    sampler = SstEventSampler(_table(), "mm", [0.1, 0.2, 1.0])
    assert sampler.bands[1].pair_count == 0
    assert sampler.bands[1].nominal_probability == 0
    assert sampler.bands[1].parent_cdf_lower == sampler.bands[1].parent_cdf_upper
    assert math.isnan(sampler.bands[1].minimum_catalog_depth)
    assert sum(b.nominal_probability for b in sampler.bands) == 1
    assert sum(b.proposal_probability for b in sampler.bands) == 1


@pytest.mark.parametrize("shape", [-0.2, 0.0, 0.2])
@pytest.mark.parametrize("stratified", [False, True])
def test_weighted_joint_law_recovers_independent_marginals(shape: float, stratified: bool) -> None:
    # SstEventSamplerVerification: two exposure rates, two placements, tied shape depths; six-SE bounds fixed
    # before the draw.
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    storms = [CatalogStorm(np.array([[[14, 2]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 14.0, 10.0),
              CatalogStorm(np.array([[[6, 6]]], dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 6.0, 20.0)]
    catalog = StormCatalog(grid, storms, 40.0, 1.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare(), 1)
    count = 120000
    expected_pairs = np.array([1 / 3, 1 / 3, 1 / 6, 1 / 6])
    probabilities = np.array([0.05, 0.25, 0.5, 0.8, 0.99])
    sampler = SstEventSampler(table, "mm", [0.2, 0.5, 1.0] if stratified else [1.0],
                              RainfallParentDefinition.pot_gpd(10, 2, shape, 2, 1, "mm"),
                              [0.2, 0.3, 0.5] if stratified else None)
    thresholds = (10 - 2 * np.log(1 - probabilities) if shape == 0
                  else 10 + 2 / shape * ((1 - probabilities) ** -shape - 1))
    uniforms = np.random.default_rng(73127).random((count, 4))
    rows = sampler.sample_rows(uniforms[:, 0], uniforms[:, 1], uniforms[:, 2], uniforms[:, 3])
    ratio = rows[:, 14]
    pairs = rows[:, 0].astype(int)
    upper = np.array([b.parent_cdf_upper for b in sampler.bands])[rows[:, 3].astype(int)]
    lower = np.array([b.parent_cdf_lower for b in sampler.bands])[rows[:, 3].astype(int)]
    joint_mask = rows[:, 8] >= 1 - (lower + upper) / 2
    second_moment = (1 / 9) * (1 / 0.2 + 1 / 0.3 + 1 / 0.5) if stratified else 1.0
    tolerance = 6 * math.sqrt(second_moment / count)
    assert ratio.sum() / count == pytest.approx(1, abs=tolerance)
    for j in range(4):
        assert ratio[pairs == j].sum() / count == pytest.approx(expected_pairs[j], abs=tolerance)
        assert ratio[(pairs == j) & joint_mask].sum() / count == pytest.approx(expected_pairs[j] / 2, abs=tolerance)
    for p, threshold in zip(probabilities, thresholds, strict=True):
        assert ratio[rows[:, 6] <= threshold].sum() / count == pytest.approx(p, abs=tolerance)


@pytest.mark.parametrize("unit", [1.0, 1 / 25.4])
def test_annual_parent_event_scaling_matches_an_independent_depth_oracle(unit: float) -> None:
    # SstStormScalerVerification: the scaled sub-basin series of a sampled annual-GEV event reproduce the target
    # under a direct overlap integration of the critical window (no production duration helper).
    units = "mm" if unit == 1 else "in"
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    rain = (np.array([12, 0, 8, 0, 0, 0, 10, 0, 8, 0], dtype=np.float64) * unit).astype(np.float32).reshape(5, 1, 2)
    storm = CatalogStorm(rain, 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 19.0 * unit, 10.0)
    catalog = StormCatalog(grid, [storm], 10.0, 5.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    parts = [CellWeightMask(grid, [0], [1.0], 1.0), CellWeightMask(grid, [1], [1.0], 1.0)]
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, basin), parts).prepare()
    table = TranspositionDepthTable.create(kernels, 1.5)
    sampler = SstEventSampler(table, units, [1.0],
                              RainfallParentDefinition.annual_gev(10 * unit, 2 * unit, 0.1, 1.5, units))
    scaler = SstStormScaler(kernels, table)
    destinations = [np.zeros(5), np.zeros(5)]
    scratch = np.zeros(5)
    for event_probability in (0.0, 0.5, 0.9, 0.99999):
        event = sampler.sample(0.5, 0.5, 0.5, event_probability)
        scaler.write_event(event.pair_index, event.target_depth, destinations, scratch)
        expected = unit * (10 + 20 * (math.pow(2 * (1 - event_probability), -0.1) - 1))
        actual = 0.0
        for half_hour in range(8):
            start = half_hour / 2.0
            end = start + 1.5
            depth = sum(max(0.0, min(end, t + 1) - max(start, t)) * (destinations[0][t] + destinations[1][t]) / 2
                        for t in range(5))
            actual = max(actual, depth)
        assert actual == pytest.approx(expected, abs=1e-12 * max(1.0, expected))


def test_not_applicable_values_carry_the_dotnet_nan_bits() -> None:
    # .NET's double.NaN is the negative quiet NaN on x64; saved product arrays carry its bits.
    sampler = SstEventSampler(_table(), "mm", [0.1, 0.2, 1.0])
    rows = sampler.sample_rows([0.5], [0.5], [0.5], [0.5])
    assert int(rows[0, 8:9].view(np.uint64)[0]) == 0xFFF8000000000000
    assert int(np.array([sampler.bands[1].minimum_catalog_depth]).view(np.uint64)[0]) == 0xFFF8000000000000
    assert int(np.array([sampler.sample(0.5, 0.5, 0.5, 0.5).parent_event_survival]).view(np.uint64)[0]) \
        == 0xFFF8000000000000


def test_multiplicities_beyond_int32_are_refused_at_entry() -> None:
    with pytest.raises(ValueError, match="32-bit"):
        SstEventSampler(_table(), "mm", [1.0], storm_multiplicities=[1, 2**31])


def test_record_ratios_divide_as_ieee() -> None:
    event = SstSampledEvent(0, 0, 0, 0, 2, 0, 10, 5, 0.1, 0.1, 0.0, 0.25, 0.5)
    assert event.event_likelihood_ratio == math.inf
    metadata = SstFixedQuotaEventMetadata(0, 1, datetime(2000, 1, 1), 24, 10, 5, 9, 0, "mm", "entire_pattern", 0.1,
                                          0.5, 0.001, 0.0)
    assert metadata.parent_integration_weight == math.inf
