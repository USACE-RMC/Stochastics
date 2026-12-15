"""Inspection projections preserve the sampler's exact joint event law."""

from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.geometry import CellWeightMask, valid_placements
from stochastics.sampling.inspection import SamplingProjection, create_preview_sampler
from stochastics.transposition.kernels import ResponseKernels


@pytest.fixture
def kernels():
    grid = make_grid(0, 0, 1, 1, 1, 6, "TEST")
    storms = [make_storm(np.array([[[0, 1, 1, 9]]], dtype=np.float32), 0, 0, 1,
                         datetime(2000 + j, 1, 1), 0, 0, 9, exposure)
              for j, exposure in enumerate([10, 20])]
    catalog = make_catalog(grid, storms, 10, 1, 1)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2, 3, 4], [1.0] * 5, 5.0)
    return ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()


def test_joint_pair_projection_and_marginal_overview(kernels):
    sampler = create_preview_sampler(kernels, depth_units="mm", band_probability_ends=[.5, .9, 1])
    q = [.2 if b.nominal_probability else 0 for b in sampler.bands]
    active = [b.index for b in sampler.bands if b.pair_count]
    for b in active:
        q[b] = 1 / len(active)
    sampler = create_preview_sampler(kernels, depth_units="mm", band_probability_ends=[.5, .9, 1],
                                     proposal_probabilities=q, depth_table=sampler.depth_table)
    projection = SamplingProjection(sampler)
    rows = projection.pair_page(limit=100)
    assert len(rows) == 8
    assert sum(r["nominal_pair_probability"] for r in rows) == pytest.approx(1)
    assert sum(r["proposal_pair_probability"] for r in rows) == pytest.approx(1)
    for r in rows:
        assert r["nominal_pair_probability"] == pytest.approx(
            r["proposal_pair_probability"] * r["event_likelihood_ratio"])
        assert r["row"] == 0 and r["column"] == r["placement_index"]
    overview = projection.placement_page(limit=6)
    assert "event_likelihood_ratio" not in overview[0]
    assert overview[0]["dry_pair_count"] == 2
    assert overview[0]["geometry_valid"] is True
    assert overview[4]["geometry_valid"] is True  # Domain supports it, footprint does not.
    assert overview[4]["valid_pair_count"] == 0
    assert overview[5]["geometry_valid"] is False
    assert sum(r["nominal_joint_mass"] for r in overview) == pytest.approx(1)
    selected = projection.placement_page(limit=5, storm_index=1)
    assert sum(r["nominal_joint_mass"] for r in selected) == pytest.approx(1 / 3)
    assert [r["pair_index"] for r in projection.pair_page(offset=1, limit=2, storm_index=1)] == [5, 6]
    assert projection.bands == sampler.bands


def test_probabilities_equal_actual_sample_law_and_cached_depths_are_reused(kernels, monkeypatch):
    from stochastics.transposition.depth_table import TranspositionDepthTable

    base = create_preview_sampler(kernels, depth_units="mm", band_probability_ends=[.5, .9, 1])
    monkeypatch.setattr(TranspositionDepthTable, "create", lambda *a, **k: pytest.fail("depths recomputed"))
    sampler = create_preview_sampler(kernels, depth_units="mm", band_probability_ends=[.5, .9, 1],
                                     proposal_probabilities=[.5, .5, 0], depth_table=base.depth_table)
    rows = {r["pair_index"]: r for r in SamplingProjection(sampler).pair_page()}
    for b, band in enumerate(sampler.bands):
        if not band.pair_count:
            continue
        lower = 0 if b == 0 else sampler.proposal_cumulative[b - 1]
        u_band = (lower + sampler.proposal_cumulative[b]) / 2
        for u_storm in [.1, .8]:
            for u_place in [.1, .9]:
                event = sampler.sample(u_band, u_storm, u_place, .5)
                row = rows[event.pair_index]
                for prefix in ("nominal", "proposal"):
                    expected = (getattr(event, prefix + "_band_probability")
                                * event.conditional_storm_probability * event.conditional_placement_probability)
                    assert row[prefix + "_pair_probability"] == expected
                assert row["event_likelihood_ratio"] == event.event_likelihood_ratio


def test_default_ties_empty_bands_dry_pairs_and_allocation_validation(kernels):
    sampler = create_preview_sampler(kernels, depth_units="mm")
    assert sampler.parent is None and sampler.depth_table.critical_duration_hours is None
    assert sampler.band_probability_ends == (.8, .99, 1)
    assert any(b.pair_count == 0 for b in sampler.bands)
    assert all(b.nominal_probability == b.proposal_probability for b in sampler.bands)
    rows = SamplingProjection(sampler).pair_page()
    assert all(r["band_index"] >= 0 and r["nominal_pair_probability"] > 0 for r in rows if r["depth"] == 0)
    assert len({r["band_index"] for r in rows if r["depth"] == 1}) == 1
    for proposal in ([.2, .3, .5], [0, 1, 0], [2, 0, 0], [0, 0, 0], [np.nan, 0, 1]):
        with pytest.raises(ValueError, match="Proposal probabilities"):
            create_preview_sampler(kernels, depth_units="mm", depth_table=sampler.depth_table,
                                   proposal_probabilities=proposal)


@pytest.mark.parametrize("kwargs", [{"offset": -1}, {"limit": 0}, {"limit": 1001}, {"storm_index": -1},
                                    {"storm_index": True}])
def test_projection_bounds(kernels, kwargs):
    projection = SamplingProjection(create_preview_sampler(kernels, depth_units="mm"))
    with pytest.raises((TypeError, ValueError)):
        projection.pair_page(**kwargs)


def test_conditional_dry_exclusion_is_distinct_from_geometry_exclusion(kernels):
    from stochastics.sampling.events import create_event_sampler, make_parent

    parent = make_parent("pot-gpd", threshold=1, scale=2, shape=0, arrival_rate=kernels.catalog.operative_arrival_rate,
                         critical_duration_hours=1, depth_units="mm")
    sampler = create_event_sampler(kernels, depth_units="mm", critical_duration_hours=1,
                                   band_probability_ends=[1], parent=parent, pattern_pairing="rank-band")
    projection = SamplingProjection(sampler)
    dry = projection.pair_page()[0]
    assert dry["depth"] == 0 and dry["band_index"] == -1
    assert dry["nominal_pair_probability"] == dry["proposal_pair_probability"] == 0
    assert np.isnan(dry["event_likelihood_ratio"])
    placement = projection.placement_page()[0]
    assert placement["geometry_valid"] is True
    assert placement["valid_pair_count"] == placement["dry_pair_count"] == placement["excluded_pair_count"] == 2
