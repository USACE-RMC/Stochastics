"""GROW's build: walls, the similarity surface, the grown family, the H1 test, the membership and the record."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json

import numpy as np
import pytest
from pynumerics.distributions import standard_cdf

shapely = pytest.importorskip("shapely")

from domain.grow.conftest import SMALL as ENV  # noqa: E402
from stochastics.domain.grow import build as build_mod  # noqa: E402
from stochastics.domain.grow import layout as layout_mod  # noqa: E402
from stochastics.domain.grow import synthetic_env as se  # noqa: E402
from stochastics.domain.grow.build import Settings, buffer_barrier, build, evaluate, prepare, record  # noqa: E402

QUICK = Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60)
"""A quick setting for tests."""

NONE = se.Scenario("none")
"""The world with no planted difference."""


def run(world, scenario=NONE, settings=QUICK, *, soft=True, **inputs):
    """Build one scenario of the small world; return the build, its sites' stepped flags and the layout."""
    lay, area, soft_spill, storms = world
    level = 1.25 if settings.normalized else 1.10
    sites, stepped = se.world(ENV, lay, storms, scenario, lattice_km=settings.lattice_km, level_tolerance=level)
    if settings.normalized:
        inputs.setdefault("ratio", se.planted_ratio(scenario, stepped, level))      # the planted world's normal grid
    return build(lay, sites, area, settings, soft_spill=soft_spill if soft else None, **inputs), stepped, lay, sites


def test_the_global_buffer_is_the_watersheds_furthest_point_outside_the_barrier_plus_one_cell():
    units, watershed = shapely.box(0, 0, 10, 10), shapely.box(9, 9, 12, 12)
    buffered, buffer = buffer_barrier(units, watershed, 1.0, scope="global")
    assert buffer == pytest.approx(np.hypot(2.0, 2.0) + 1.0)
    assert buffered.contains(watershed)


def test_the_local_buffer_opens_the_barrier_only_where_the_basin_crosses_it():
    # Arrange: a barrier x < 30 with a basin poking 10 cells across it at y 17-23, on 1-unit cells
    units, watershed = shapely.box(0, 0, 30, 60), shapely.box(25, 17, 40, 23)

    # Act
    local, local_buffer = buffer_barrier(units, watershed, 1.0)
    wide, wide_buffer = buffer_barrier(units, watershed, 1.0, scope="global")

    # Assert: both hold the basin; 20 cells along the barrier only the global form has moved it 10 cells across
    assert local.contains(watershed) and wide.contains(watershed)
    assert local_buffer == 1.0 and wide_buffer > 10.0
    beyond = shapely.box(31, 40, 38, 45)
    assert not local.intersects(beyond) and wide.contains(beyond)
    with pytest.raises(ValueError, match="scope"):
        buffer_barrier(units, watershed, 1.0, scope="everywhere")


def test_a_homogeneous_world_keeps_every_site_inside_the_wall(small_world):
    # Act
    result, _, lay, _ = run(small_world)
    found = result.rule

    # Assert: one region tested and accepted, every candidate kept, and no placement behind the wall
    assert found.accepted and len(found.ladder) == 1 and found.ladder[0]["h1"] < 1.0
    assert np.array_equal(found.site_keep, found.candidate) and found.candidate.sum() == np.isfinite(found.surface.total).sum()
    assert not (result.keep & ~result.within).any()
    assert (lay.spill[result.keep] <= QUICK.share + layout_mod.SHARE_TOLERANCE).all()
    assert "wall" in {edge["set_by"] for edge in result.edges}


@pytest.mark.parametrize("scenario", [NONE, se.Scenario("lcv", "lcv", 4.0), se.Scenario("season", "season", 2.0)], ids=lambda s: s.name)
def test_the_domain_holds_the_basin_and_its_reference_disc_in_every_run_and_subsample(small_world, scenario):
    # Arrange
    lay, area, soft, storms = small_world
    sites, _ = se.world(ENV, lay, storms, scenario)
    prepared = prepare(lay, sites, area, QUICK, soft_spill=soft)
    rng = np.random.default_rng(0)

    # Act: the whole record, and three subsamples of its years
    runs = [build_mod.rule(prepared, None)] + [build_mod.rule(prepared, np.sort(rng.choice(ENV.years, 32, replace=False))) for _ in range(3)]

    # Assert
    for found in runs:
        assert found.keep[lay.home] and (found.keep | ~prepared.reference).all()
        assert not (found.keep & ~prepared.within).any()
        assert (found.envelope | ~found.keep).all()


def test_an_l_cv_step_of_four_margins_is_left_out_by_h1(small_world):
    # Act: the outer half of the sites has a 1 % growth factor (1.05 ** 4) times the inner half's
    result, stepped, _, _ = run(small_world, se.Scenario("lcv", "lcv", 4.0))
    found = result.rule

    # Assert: every site is a candidate (no characteristic differs), the whole region is refused, and the domain stops near the
    # step: at least four fifths of the stepped sites are left out (the edge falls on a rung or a bisection of the family)
    assert found.candidate.sum() == np.isfinite(found.surface.total).sum()
    assert found.ladder[0]["h1"] > 2.0 and found.accepted
    assert (found.site_keep & stepped).sum() <= 0.2 * stepped.sum()
    assert (found.site_keep & ~stepped).sum() >= 0.9 * (found.candidate & ~stepped).sum()
    assert any(edge["set_by"].startswith("H1") for edge in result.edges)
    assert any(rung["refined"] for rung in found.ladder), "the edge is placed by bisection between the refused and the accepted region"


@pytest.mark.parametrize(("attribute", "reason"), [("season", "tolerance: season"), ("width", "tolerance: width"), ("level", "ratio cap")])
def test_a_step_of_two_tolerances_in_a_storm_characteristic_is_never_a_candidate(small_world, attribute, reason):
    # Act
    result, stepped, _, _ = run(small_world, se.Scenario(attribute, attribute, 2.0))
    found = result.rule

    # Assert: the stepped sites are not candidates (but for the smoothed rim), the test is not what stopped the domain
    assert (found.candidate & stepped).sum() <= 0.05 * stepped.sum()
    assert found.ladder[0]["h1"] < 1.0 and len(found.ladder) == 1
    assert reason in {edge["set_by"] for edge in result.edges}


def test_raw_depths_read_the_level_and_normalized_depths_read_it_only_on_a_normal_grid_under_a_cap(small_world):
    # Arrange: the outer half's depths are 1.21 times the inner half's (two tolerances of 10 %), the growth curve the same
    scenario = se.Scenario("level", "level", 2.0)
    raw = Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60, normalized=False)
    uncapped = Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60, ratio_cap=None)
    capped = Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60)

    # Act
    lay, area, soft, storms = small_world
    sites, stepped = se.world(ENV, lay, storms, scenario, level_tolerance=1.10)
    grid_ratio = se.planted_ratio(se.Scenario("level", "level", 4.0), stepped, 1.25)     # a normal grid 2.44 times deeper outside
    held = build(lay, sites, area, raw, soft_spill=soft).rule
    joined = build(lay, sites, area, uncapped, soft_spill=soft, ratio=grid_ratio).rule
    no_grid = build(lay, sites, area, capped, soft_spill=soft)
    on_grid = build(lay, sites, area, capped, soft_spill=soft, ratio=grid_ratio)

    # Assert: raw, the level keeps them out; normalized with no cap, nothing does and H1 (scale-free) accepts them
    assert (held.candidate & stepped).sum() <= 0.05 * stepped.sum()
    assert (joined.candidate & stepped).sum() == stepped.sum()
    assert joined.accepted and (joined.site_keep & stepped).sum() >= 0.9 * stepped.sum()
    # Assert: under the cap the level is read on the normal grid's ratio alone, never on the record's own depths
    assert "level" not in no_grid.rule.surface.parts and (no_grid.rule.candidate & stepped).sum() == stepped.sum()
    assert (on_grid.rule.candidate & stepped).sum() <= 0.05 * stepped.sum()
    assert "ratio cap" in {edge["set_by"] for edge in on_grid.edges}
    described = [record(result, lay, basin="b", watershed=shapely.box(0.0, 0.0, 96000.0, 96000.0))["similarity"]["level"] for result in (no_grid, on_grid)]
    assert described == ["not read", "normal grid ratio"]


def test_a_callers_normalization_ratio_replaces_the_records_own(small_world):
    # Arrange: a normal grid whose ratio is 2 over the western half of the placements
    lay = small_world[0]
    ratio = np.where(lay.column_shift < lay.column_shift[lay.home] - 6, 2.0, 1.0)

    # Act
    result, _, _, sites = run(small_world, ratio=ratio)

    # Assert
    west = ratio[sites.placement] > 1.5
    assert west.any() and not (result.rule.candidate & west).any()
    assert "ratio cap" in {edge["set_by"] for edge in result.edges}
    with pytest.raises(ValueError, match="per site"):
        run(small_world, ratio=ratio[:-1])


def test_switching_the_walls_off_lets_the_domain_cross_the_divide(small_world):
    # Act
    walled, _, lay, _ = run(small_world)
    open_, _, _, _ = run(small_world, settings=Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60, walls=False))

    # Assert: the storms are the same on both sides, so only the wall kept the domain west of it
    across = lay.spill > 0.5
    assert not (walled.keep & across).any() and (open_.keep & across).any()


def test_switching_the_similarity_surface_off_reads_no_tolerance(small_world):
    # Act
    result, stepped, _, _ = run(small_world, se.Scenario("season", "season", 2.0),
                                settings=Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60, similarity=False))

    # Assert
    assert result.rule.surface.parts == {} and (result.rule.candidate & stepped).sum() == stepped.sum()


def test_a_soft_barrier_orders_the_joining_and_never_excludes(small_world):
    # Act
    with_soft, _, _, sites = run(small_world)
    without, _, _, _ = run(small_world, soft=False)
    surface = with_soft.rule.surface

    # Assert: the same candidates either way; across the soft barrier a site only joins later
    soft = small_world[2][sites.placement]
    inside = np.isfinite(surface.total)
    assert np.array_equal(with_soft.rule.candidate, without.rule.candidate)
    assert (with_soft.rule.candidate & (soft > 0.5)).any()
    assert np.allclose(surface.joining[inside], surface.total[inside] + QUICK.soft_penalty * soft[inside])
    cost = with_soft.rule.cost
    assert np.nanmax(cost[np.isfinite(cost)]) > np.nanmax(without.rule.cost[np.isfinite(without.rule.cost)])


def test_every_region_is_tested_on_a_capped_nested_set_of_sites(small_world):
    # Act
    result, _, _, _ = run(small_world, se.Scenario("lcv", "lcv", 4.0))
    ladder = result.rule.ladder

    # Assert: the largest region fixes the thinning; no region reads more than the cap
    assert all(rung["tested"] <= QUICK.homogeneity_sites for rung in ladder)
    assert ladder[0]["thinning"] == max(rung["thinning"] for rung in ladder)
    assert [rung["sites"] for rung in ladder if not rung["refined"]] == sorted((r["sites"] for r in ladder if not r["refined"]), reverse=True)


def test_when_no_region_passes_the_domain_is_the_reference_disc(small_world):
    # Act: an acceptance no region can meet
    result, _, _, _ = run(small_world, settings=Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60,
                                                         h_accept=-50.0, h_envelope=-49.0))

    # Assert
    assert not result.rule.accepted and np.array_equal(result.keep, result.reference)


def test_subsamples_of_whole_years_give_each_placement_a_membership(small_world):
    # Act
    result, _, lay, _ = run(small_world, settings=Settings(lattice_km=16.0, master_seed=1, sampling_resamples=4, homogeneity_simulations=60))

    # Assert
    assert result.subsamples == 4 and result.membership.min() >= 0.0 and result.membership.max() <= 1.0
    assert result.membership[lay.home] == 1.0 and (result.membership[result.reference] == 1.0).all()
    assert all(len(edge["sampling_km"]) == 3 for edge in result.edges)


def test_the_same_seed_gives_a_byte_identical_record(small_world):
    # Arrange
    basin = shapely.box(0.0, 0.0, 96000.0, 96000.0)

    def text():
        result, _, lay, sites = run(small_world, se.Scenario("lcv", "lcv", 4.0))
        return result, json.dumps(record(result, lay, basin="small", watershed=basin, years=[1, ENV.years]), allow_nan=False, sort_keys=True)

    # Act
    (first, one), (_, two) = text(), text()

    # Assert: strict JSON, the same bytes, and the placements named by their hash
    out = json.loads(one)
    assert one == two
    assert (out["format"], out["version"], out["method"]) == ("stochastics.domain-build", "2.0", "grow")
    assert out["domain"]["placements_sha256"] == hashlib.sha256(np.asarray(first.region.placement_indices, dtype=np.int64).tobytes()).hexdigest()
    assert out["domain"]["placements"] == int(first.keep.sum()) and out["membership"] is None and out["barrier"] is None
    assert [edge["sector"] for edge in out["edges"]] == list(build_mod.SECTOR_NAMES)
    assert out["parent"]["family"] == "GEV" and out["parent"]["lower_90"][2] < out["parent"]["growth"][2] < out["parent"]["upper_90"][2]


def test_the_parents_bounds_are_simulated_on_sites_one_basin_side_apart(small_world):
    # Arrange
    lay, area, soft, storms = small_world
    sites, _ = se.world(ENV, lay, storms, NONE)
    prepared = prepare(lay, sites, area, QUICK, soft_spill=soft)

    # Act
    result = evaluate(prepared)
    chosen = build_mod.bound_sites(prepared, result.rule.site_keep)
    parent = result.parent

    # Assert: one basin side is six steps of the 16 km lattice; the basin's own site is one of them; the record says what joined them
    step = build_mod.bound_spacing(prepared)
    assert step == round(ENV.basin_km / QUICK.lattice_km) == 6
    assert prepared.home_site in chosen and np.all(result.rule.site_keep[chosen])
    assert np.all(prepared.rows[chosen] % step == 0) and np.all(prepared.columns[chosen] % step == 0)
    apart = np.hypot(prepared.rows[chosen][:, None] - prepared.rows[chosen][None, :], prepared.columns[chosen][:, None] - prepared.columns[chosen][None, :])
    assert apart[apart > 0].min() == step
    assert parent["simulated_sites"] == chosen.size and parent["spacing_km"] == step * QUICK.lattice_km
    assert (parent["copula"], parent["freedom"]) == ("gaussian", None) or (parent["copula"] == "t" and parent["freedom"] in build_mod.homogeneity.COPULA_FREEDOMS)
    assert np.all(np.array(parent["lower_90"]) < np.array(parent["growth"])) and np.all(np.array(parent["growth"]) < np.array(parent["upper_90"]))
    assert "shrinkage" not in parent

    # A domain of the reference disc alone holds one such site: its bounds are that site's own, and wider
    disc = dataclasses.replace(result.rule, site_keep=prepared.site_reference.copy())
    small = build_mod._parent(prepared, disc, prepared.summaries.maxima, QUICK.master_seed)
    assert (small["simulated_sites"], small["copula"], small["freedom"]) == (1, "none", None)
    assert np.all(np.log(np.array(small["upper_90"]) / np.array(small["lower_90"])) > np.log(np.array(parent["upper_90"]) / np.array(parent["lower_90"])))


def test_prepare_once_then_evaluate_gives_the_build(small_world):
    # Arrange
    lay, area, soft, storms = small_world
    sites, _ = se.world(ENV, lay, storms, NONE)

    # Act
    whole = build(lay, sites, area, QUICK, soft_spill=soft)
    again = evaluate(prepare(lay, sites, area, QUICK, soft_spill=soft))
    half = evaluate(prepare(lay, sites, area, QUICK, soft_spill=soft), years=np.arange(0, ENV.years, 2), parent=False)

    # Assert
    assert np.array_equal(whole.keep, again.keep) and whole.parent == again.parent
    assert half.parent["growth"] is not None and half.parent["lower_90"] is None


def test_a_basin_too_small_for_its_lattice_is_refused(small_world):
    lay, area, soft, storms = small_world
    sites, _ = se.world(ENV, lay, storms, NONE, lattice_km=32.0)
    with pytest.raises(ValueError, match="too small for a 32 km lattice"):
        prepare(lay, sites, area / 16.0, Settings(lattice_km=32.0))


def test_sites_off_the_settings_lattice_are_refused(small_world):
    lay, area, _, storms = small_world
    sites, _ = se.world(ENV, lay, storms, NONE)
    with pytest.raises(ValueError, match="not on the lattice"):
        prepare(lay, sites, area, Settings(lattice_km=32.0))


def test_no_function_takes_a_hand_drawn_domain():
    # Assert: only the record takes one, and only to draw it
    for function in (prepare, build, evaluate, build_mod.rule):
        assert not {"previous", "polygon", "domain", "hand_drawn"} & set(inspect.signature(function).parameters), function.__name__
    assert "previous" in inspect.signature(record).parameters


def test_the_search_stops_at_the_first_region_accepted_and_bisects_toward_the_last_refused():
    # Arrange: H1 by region size; 68 is refused, so the edge settles between 65 and 68
    values = {100: 2.4, 75: 1.3, 50: 0.2, 62: 0.7, 68: 1.1, 65: 0.9}
    asked = []

    def h1(size, refined):
        asked.append((size, refined))
        return values[size]

    # Act
    found = build_mod.search([100, 75, 50, 25], h1, h_accept=1.0, h_envelope=2.0, refinements=3)

    # Assert: the rungs from the largest to the first accepted, then three bisections; the smaller rung is never tested
    assert found == (65, 75)
    assert asked == [(100, False), (75, False), (50, False), (62, True), (68, True), (65, True)]
    assert build_mod.search([100, 75], lambda size, refined: None, h_accept=1.0, h_envelope=2.0, refinements=3) == (None, None)
    assert build_mod.search([100, 75], lambda size, refined: 0.5, h_accept=1.0, h_envelope=2.0, refinements=3) == (100, 100)


def test_every_size_the_search_can_test_is_a_rung_or_a_bisection_between_neighbours():
    from stochastics.domain.grow.similarity import search_sizes

    sizes = search_sizes([100, 75, 50, 25], 3)
    assert {62, 68, 65}.issubset(sizes) and sizes == sorted(set(sizes), reverse=True)
    assert search_sizes([100, 75, 50, 25], 0) == [100, 75, 50, 25] and search_sizes([40], 3) == [40]


def test_a_homogeneous_family_reads_a_selected_h1_near_its_own_and_is_kept_whole_in_most_worlds(small_world):
    # Act
    result, _, _, _ = run(small_world)
    read = result.rule.selection

    # Assert: the family is kept whole on the record and in about five worlds in six; with no cut, selection moves H1 little.
    # The selected value is a rank among the simulated worlds, so the two are compared as probabilities: a rank among a
    # few dozen worlds cannot place a value far in the tail to within half a unit of H.
    assert result.rule.domain_size == result.rule.order.size and read["worlds"] == QUICK.homogeneity_simulations
    assert 0.6 < read["whole_kept"] <= 1.0 and read["cut_p"] == 1.0 and read["null_h1_mean"] < 0.0
    assert abs(standard_cdf(read["h1_selected"]) - standard_cdf(result.homogeneity["h1"])) < 0.15
    assert read["sites"] >= result.rule.screen_sites.size and read["regions"] >= len([r for r in result.rule.ladder if r["h1"] is not None])


def test_a_domain_cut_by_h1_reads_a_selected_h1_above_its_own_and_a_cut_few_homogeneous_worlds_make(small_world):
    # Act: an L-CV step of four margins, which H1 leaves out
    result, _, _, _ = run(small_world, se.Scenario("lcv", "lcv", 4.0))
    read = result.rule.selection

    # Assert: the domain's own H1 is below the acceptance by construction; read against the search it is higher
    assert result.rule.accepted and result.rule.domain_size < result.rule.order.size
    assert result.homogeneity["h1"] < QUICK.h_accept and read["h1_selected"] > result.homogeneity["h1"]
    assert read["cut_p"] < 0.2


def test_the_subsamples_do_not_simulate_the_search_and_the_record_carries_it(small_world):
    lay, area, soft, storms = small_world
    sites, _ = se.world(ENV, lay, storms, NONE, lattice_km=16.0)
    prepared = prepare(lay, sites, area, QUICK, soft_spill=soft)
    assert build_mod.rule(prepared).selection is None and build_mod.rule(prepared, selected=True).selection is not None
    result = evaluate(prepared)
    import shapely

    out = record(result, lay, basin="b", watershed=shapely.box(0.0, 0.0, 96000.0, 96000.0))
    assert set(out["selection"]) == {"worlds", "regions", "sites", "whole_kept", "none_accepted", "null_h1_mean", "cut_p", "h1_selected"}


def test_a_search_that_accepts_nothing_has_no_selected_h1(small_world):
    result, _, _, _ = run(small_world, settings=Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60,
                                                         h_accept=-50.0, h_envelope=-49.0))
    read = result.rule.selection
    assert read["h1_selected"] is None and read["cut_p"] is None and read["none_accepted"] == 1.0 and read["null_h1_mean"] is None


def test_a_measure_that_is_not_a_number_is_a_region_that_could_not_be_tested(small_world, monkeypatch):
    # Arrange: the homogeneous world, with the first region's test answering NaN
    real, tested = build_mod.homogeneity.regional_test, []

    def first_is_not_a_number(samples, **options):
        test = real(samples, **options)
        tested.append(int(np.asarray(samples).shape[0]))
        return dataclasses.replace(test, h1=float("nan")) if len(tested) == 1 else test

    monkeypatch.setattr(build_mod.homogeneity, "regional_test", first_is_not_a_number)

    # Act
    result, _, _, _ = run(small_world)

    # Assert: the largest region is recorded as untested, not as refused, and the next one is the domain
    ladder = result.rule.ladder
    assert ladder[0]["h1"] is None and ladder[0]["tested"] == tested[0]
    assert result.rule.accepted and ladder[1]["h1"] is not None and ladder[1]["h1"] < QUICK.h_accept
    assert not any(entry["refined"] for entry in ladder)
