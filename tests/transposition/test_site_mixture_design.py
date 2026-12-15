"""The site-mixture design: nonparametric importance sampling of the catalog pairs, and its routing view.

The design draws a storm, then a placement, from the pair proposal ``q = p h`` of a ``SiteMixture`` built over the
pairs of a ``TranspositionDepthTable`` (whose nominal law is the uniform design's), and gives each event the raw
weight ``p / q``. The fixed-quota generator then assembles the self-normalized importance weights; the routing view
hands a model the same events under the uniform design's own weights.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from apply.test_temperature_apply import FIXTURE, World
from stochastics.geometry import CellWeightMask, valid_placements
from stochastics.recipe import GridDeclaration
from stochastics.recipe.importance import IMPORTANCE, routing_recipe
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import UniformTranspositionDesign
from stochastics.transposition.importance import SiteMixtureDesign
from stochastics.transposition.kernels import ResponseKernels

GRID = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world with three sub-basins."""
    return World()


@pytest.fixture(scope="module")
def table(world: World) -> TranspositionDepthTable:
    """The whole-block pair table of the world."""
    return TranspositionDepthTable.create(world.kernels, None)


def _sub_basin_depths(world: World, table: TranspositionDepthTable) -> dict[str, np.ndarray]:
    """Each sub-basin's whole-block depth of every pair (the axes of the tests)."""
    axes = {}
    buffer = np.zeros(max(storm.steps for storm in world.catalog.storms))
    for s in range(len(world.sub_basins)):
        values = np.empty(table.pair_count)
        for j, (storm, placement) in enumerate(zip(table.storm_indices.tolist(), table.placement_indices.tolist())):
            view = buffer[:world.catalog.storms[storm].steps]
            world.kernels.write_transposed_hyetograph(storm, placement, s, 1.0, view)
            values[j] = float(view.sum())
        axes[f"sub-basin {s}"] = values
    return axes


@pytest.fixture(scope="module")
def mixture(world: World, table: TranspositionDepthTable) -> SiteMixture:
    """A mixture over the basin and the three sub-basin axes, steep bands so the tilt is visible."""
    axes = {"basin": table.depths, **_sub_basin_depths(world, table)}
    return SiteMixture.build(table.nominal_probabilities, axes, defensive=0.2, tops=(0.05, 0.2),
                             band_shares=(0.2, 0.4, 0.4))


def _design(table: TranspositionDepthTable, mixture: SiteMixture, world: World) -> SiteMixtureDesign:
    """A prepared design."""
    design = SiteMixtureDesign(mixture, table)
    design.prepare(world.catalog, world.kernels)
    return design


# -- the design --------------------------------------------------------------------------------------------------------

def test_one_stratum_of_unit_mass_with_importance_raw_weights(world, table, mixture):
    # Arrange / Act
    design = _design(table, mixture, world)
    # Assert
    assert design.stratum_count == 1
    assert design.stratum_masses.tolist() == [1.0]
    assert design.has_unit_raw_weights is False
    assert design.uses_multipliers is False
    for j in (0, table.pair_count // 2, table.pair_count - 1):
        storm, placement = int(table.storm_indices[j]), int(table.placement_indices[j])
        assert design.compute_raw_weight(storm, placement, 1.0) == pytest.approx(1.0 / mixture.ratio[j], rel=1e-15)


def test_storm_then_placement_draws_follow_the_pair_proposal(world, table, mixture):
    # Arrange
    design = _design(table, mixture, world)
    rng = np.random.default_rng(23)
    count = 200_000
    storm_u, placement_u = rng.random(count), rng.random(count)
    # Act
    position = {(int(s), int(p)): j for j, (s, p) in enumerate(zip(table.storm_indices, table.placement_indices))}
    drawn = np.empty(count, dtype=np.int64)
    for i in range(count):
        storm = design.sample_storm(0, float(storm_u[i]))
        drawn[i] = position[(storm, design.sample_placement(0, storm, float(placement_u[i])))]
    frequency = np.bincount(drawn, minlength=table.pair_count) / count
    # Assert: every pair's frequency within five binomial standard errors of q.
    q = mixture.proposal
    assert np.all(np.abs(frequency - q) <= 5 * np.sqrt(q * (1 - q) / count) + 1e-12)


def test_the_weighted_events_recover_the_nominal_depth_law(world, table, mixture):
    # Arrange: the fixed-quota generator over the design.
    recipe = generate_sst_fixed_quota(SiteMixtureDesign(mixture, table), world.catalog, world.kernels, grid=GRID,
                                      events_per_stratum=40_000, master_seed=7)
    events = recipe.events()
    depth = np.asarray(events["basin_average_depth"])
    weight = np.asarray(events["weight"])
    # Act: the self-normalized share above each pair depth's median and upper quartile.
    levels = np.quantile(table.depths, [0.5, 0.9])
    exact = [math.fsum(table.nominal_probabilities[table.depths > q].tolist()) for q in levels]
    estimate = [float(weight[depth > q].sum()) for q in levels]
    # Assert
    assert recipe.manifest.design == "sst-site-mixture"
    assert recipe.manifest.weight_scope == "fixed-quota-event"
    assert weight.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.asarray(events["raw_weight"]).max() <= 1.0 / 0.2 + 1e-12
    for e, x in zip(estimate, exact):
        assert e == pytest.approx(x, abs=4 * math.sqrt(x * (1 - x) / 40_000) * mixture.max_weight)
    configuration = recipe.manifest.configuration["design"]
    assert configuration["type"] == "SiteMixtureDesign"
    assert configuration["mixture"]["fingerprint"] == mixture.fingerprint
    assert configuration["depth_table_binding"] == table.context_fingerprint


def test_the_design_refuses_a_table_of_other_kernels_and_a_foreign_mixture(world, table, mixture):
    # Arrange: kernels of the same catalog over another watershed (sub-basin 0) bind other placement sets.
    entry = FIXTURE["domain"]
    domain = CellWeightMask(world.grid, entry["cells"], entry["weights"], float(sum(entry["weights"])))
    watershed = world.sub_basins[0]
    other = ResponseKernels(world.catalog, watershed, valid_placements(watershed, domain)).prepare()
    foreign = SiteMixture.build(np.full(table.pair_count, 1.0 / table.pair_count), {"v": table.depths})
    # Act / Assert
    design = SiteMixtureDesign(mixture, table)
    with pytest.raises(ValueError, match="kernels"):
        design.prepare(world.catalog, other)
    with pytest.raises(ValueError, match="nominal"):
        SiteMixtureDesign(foreign, table)
    with pytest.raises(ValueError, match="items"):
        SiteMixtureDesign(SiteMixture.build([0.5, 0.5], {"v": [0.0, 1.0]}), table)


def test_the_design_is_unprepared_until_prepare_and_clones_unprepared(world, table, mixture):
    # Arrange
    design = SiteMixtureDesign(mixture, table)
    # Act / Assert
    assert not design.is_prepared
    with pytest.raises(RuntimeError, match="prepare"):
        design.sample_storm(0, 0.5)
    design.prepare(world.catalog, world.kernels)
    clone = design.clone()
    assert design.is_prepared and not clone.is_prepared
    assert clone.to_dict() == design.to_dict()
    assert design.validate() == (True, [])
    with pytest.raises(ValueError, match="stratum"):
        design.sample_storm(1, 0.5)
    with pytest.raises(ValueError, match="knowledge"):
        design.create_realization_state()


# -- the routing view --------------------------------------------------------------------------------------------------

def test_the_routing_view_carries_the_uniform_design_weights_and_the_same_events(world, table, mixture):
    # Arrange
    recipe = generate_sst_fixed_quota(SiteMixtureDesign(mixture, table), world.catalog, world.kernels, grid=GRID,
                                      events_per_stratum=500, master_seed=11)
    uniform = generate_sst_fixed_quota(UniformTranspositionDesign(1), world.catalog, world.kernels, grid=GRID,
                                       events_per_stratum=500, master_seed=11)
    # Act
    routed = routing_recipe(recipe)
    # Assert: the routing view's design, scope and weights; every other column unchanged.
    m = routed.manifest
    assert m.design == "sst-uniform" and m.weight_scope == "fixed-quota-event"
    assert m.configuration["design"] == uniform.manifest.configuration["design"]
    assert m.configuration[IMPORTANCE]["recipe_fingerprint"] == recipe.manifest.fingerprint
    assert m.configuration[IMPORTANCE]["design"] == recipe.manifest.configuration["design"]
    events, source = routed.events(), recipe.events()
    assert np.array_equal(np.asarray(events["raw_weight"]), np.ones(500))
    assert np.array_equal(np.asarray(events["weight"]), np.asarray(uniform.events()["weight"]))
    for name in source.names:
        if name not in ("raw_weight", "weight"):
            left, right = np.asarray(source[name]), np.asarray(events[name])
            assert left.tolist() == right.tolist() if left.dtype.kind == "O" else np.array_equal(left, right), name
    assert routed.strata.equals(uniform.strata)


def test_the_routing_view_refuses_recipes_that_are_not_importance_sampled(world):
    # Arrange
    uniform = generate_sst_fixed_quota(UniformTranspositionDesign(1), world.catalog, world.kernels, grid=GRID,
                                       events_per_stratum=10, master_seed=1)
    # Act / Assert
    with pytest.raises(ValueError, match="sst-site-mixture"):
        routing_recipe(uniform)


def test_the_design_refuses_a_table_whose_pairs_are_not_storm_major(world, table):
    # Arrange: the same pairs, reversed
    order = np.arange(table.pair_count)[::-1]
    reversed_table = TranspositionDepthTable(table.kernels, table.critical_duration_hours,
                                             np.asarray(table.storm_indices)[order],
                                             np.asarray(table.placement_indices)[order], np.asarray(table.depths)[order],
                                             np.asarray(table.peak_start_hours)[order],
                                             np.asarray(table.nominal_probabilities)[order])
    mixture = SiteMixture.build(reversed_table.nominal_probabilities, {"basin": reversed_table.depths})
    # Act / Assert
    with pytest.raises(ValueError, match="storm-major"):
        SiteMixtureDesign(mixture, reversed_table)
