"""kNN pattern pairing through the parametric design, the event samplers and the recipe generators.

The rank-band rule keeps its recorded configuration and its draws bit for bit; a kNN design records
``pattern_pairing`` and ``pattern_neighbours``, draws each pattern from its magnitude's donor set, carries no pattern
weight, and pairs rare magnitudes with deep storms, so its scale factors there are far smaller than rank-band's.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.recipe import GridDeclaration
from stochastics.recipe.parametric import parametric_rainfall_curves
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_iid, generate_sst_poisson_years
from stochastics.sampling.events import create_event_sampler, sample_events
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
"""The model grid of the synthetic catalog."""

NEIGHBOURS = 5
"""``K`` of the tests' kNN designs (the synthetic catalog holds 60 storms)."""


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels."""
    return parametric_kernels()


def _parent() -> RainfallParentDefinition:
    return RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")


def _magnitude() -> MagnitudeStratification:
    return MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=10, scale="uniform",
                                   rule="uniform_in_probability")


def _design(pairing: str, **options) -> ParametricTranspositionDesign:
    return ParametricTranspositionDesign(_parent(), "mm", (0.5, 1.0), magnitude=_magnitude(), pattern_pairing=pairing,
                                         pattern_neighbours=NEIGHBOURS, **options)


def _annual(design, kernels, seed: int = 5):
    return generate_sst_fixed_quota(design, kernels.catalog, kernels, grid=GRID, events_per_stratum=50,
                                    master_seed=seed, weight_scope="fixed-quota-annual", below_threshold="zero-event")


def test_knn_is_the_default_and_the_configuration_records_it() -> None:
    default = ParametricTranspositionDesign(_parent(), "mm", (0.5, 1.0))
    assert default.pattern_pairing == "knn" and default.pattern_neighbours == 50
    document = _design("knn").to_dict()
    assert document["pattern_pairing"] == "knn" and document["pattern_neighbours"] == NEIGHBOURS
    restored = ParametricTranspositionDesign.from_dict(document)
    assert restored.pattern_pairing == "knn" and restored.pattern_neighbours == NEIGHBOURS
    # A rank-band design writes neither key, and a configuration without the key is a rank-band design.
    banded = _design("rank-band").to_dict()
    assert "pattern_pairing" not in banded and "pattern_neighbours" not in banded
    assert ParametricTranspositionDesign.from_dict(banded).pattern_pairing == "rank-band"
    with pytest.raises(ValueError, match="pattern_pairing"):
        ParametricTranspositionDesign(_parent(), "mm", (0.5, 1.0), pattern_pairing="nearest")
    with pytest.raises(ValueError, match="pattern_neighbours"):
        ParametricTranspositionDesign(_parent(), "mm", (0.5, 1.0), pattern_neighbours=0)


def test_a_rank_band_recipe_regenerates_bit_for_bit_from_a_configuration_without_the_key(kernels) -> None:
    first = _annual(_design("rank-band"), kernels)
    legacy = ParametricTranspositionDesign.from_dict(_design("rank-band").to_dict())
    second = _annual(legacy, kernels)
    assert first.manifest.configuration == second.manifest.configuration
    left, right = first.events(), second.events()
    assert list(left.columns) == list(right.columns)
    assert not any(name.startswith("diag__donor") for name in left.columns)
    for name in ("storm_index", "placement_index", "multiplier", "target", "weight", "raw_weight", "pair_index"):
        assert np.array_equal(np.asarray(left[name]), np.asarray(right[name])), name


def test_knn_annual_rows_draw_from_the_donor_sets_and_carry_no_pattern_weight(kernels) -> None:
    recipe = _annual(_design("knn"), kernels)
    banded = _annual(_design("rank-band"), kernels)
    events = recipe.events()
    # The replay columns are rank-band's; only the donor diagnostics are added.
    assert set(events.columns) - set(banded.events().columns) == {"diag__donor_pair_count", "diag__donor_storm_count"}
    assert recipe.manifest.configuration["design"]["pattern_pairing"] == "knn"
    routed = np.asarray(events["storm_index"]) >= 0
    assert np.all(np.asarray(events["raw_weight"])[routed] == 1.0)
    # Every row's weight is its parent weight alone (equal rows within a uniform-in-probability stratum).
    weights = np.asarray(events["weight"]).reshape(10, 50)
    assert np.all(weights == weights[:, :1])
    design = _design("knn")
    design.prepare(kernels.catalog, kernels)
    pairing = design.sampler.pairing
    targets = np.asarray(events["target"])
    pairs = np.asarray(events["pair_index"])
    storms = np.asarray(events["diag__donor_storm_count"])
    for i in np.flatnonzero(routed)[::17].tolist():
        assert pairs[i] in set(pairing.donor_set(targets[i]).tolist())
        assert storms[i] >= NEIGHBOURS
    assert np.all(np.isnan(storms[~routed]))


def test_knn_scale_factors_at_rare_targets_are_far_smaller_than_rank_bands(kernels) -> None:
    def rare_median(pairing: str) -> float:
        curves = parametric_rainfall_curves(_design(pairing), kernels.catalog, kernels, grid=GRID, scope="annual",
                                            master_seed=7, events_per_stratum=200, aeps=(0.1, 0.01, 0.001))
        rare = [b for b in curves.scale_factors([1.0, 0.01, 0.0]) if b["aep_upper"] == 0.01][0]
        assert rare["p99"] >= rare["p90"] >= rare["median"] and rare["maximum"] >= rare["p99"]
        assert 0.0 <= rare["share_beyond_deepest_pair"] <= 1.0
        return rare["median"]
    assert rare_median("knn") < 0.5 * rare_median("rank-band")


def test_a_tilt_inside_the_donor_set_records_the_conditional_ratio(kernels) -> None:
    recipe = _annual(_design("knn", pattern_depth_exponent=2.0), kernels)
    events = recipe.events()
    routed = np.asarray(events["storm_index"]) >= 0
    raw = np.asarray(events["raw_weight"])[routed]
    assert np.all(raw > 0.0) and not np.all(raw == 1.0)
    weights = np.asarray(events["weight"]).reshape(10, 50)
    raw_all = np.asarray(events["raw_weight"]).reshape(10, 50)
    # The combined weight is the parent weight times the conditional ratio.
    assert np.allclose(weights / raw_all, (weights / raw_all)[:, :1], rtol=1e-13)


def test_knn_without_parent_strata_and_over_poisson_years(kernels) -> None:
    design = ParametricTranspositionDesign(_parent(), "mm", (0.5, 0.9, 1.0), pattern_neighbours=NEIGHBOURS)
    recipe = generate_sst_fixed_quota(design, kernels.catalog, kernels, grid=GRID, events_per_stratum=40,
                                      master_seed=3)
    events = recipe.events()
    assert np.all(np.asarray(events["raw_weight"]) == 1.0)
    assert np.all(np.asarray(events["diag__donor_storm_count"]) >= NEIGHBOURS)
    target, multiplier = np.asarray(events["target"]), np.asarray(events["multiplier"])
    depths = np.asarray(events["basin_average_depth"])
    assert np.allclose(depths, target, rtol=1e-12) and np.all(multiplier > 0.0)
    years = generate_sst_poisson_years(design, kernels.catalog, kernels, grid=GRID, years=200, master_seed=4,
                                       below_threshold="zero-event")
    year_events = years.events()
    assert np.all(np.asarray(year_events["diag__donor_storm_count"]) >= NEIGHBOURS)
    assert years.manifest.configuration["design"]["pattern_pairing"] == "knn"


def test_the_iid_sampler_pairs_by_knn_and_its_products_validate(kernels) -> None:
    sampler = create_event_sampler(kernels, depth_units="mm", critical_duration_hours=CRITICAL_DURATION_HOURS,
                                   band_probability_ends=(0.5, 1.0), parent=_parent().clone(),
                                   pattern_neighbours=NEIGHBOURS)
    assert sampler.pattern_pairing == "knn"
    banded = create_event_sampler(kernels, depth_units="mm", critical_duration_hours=CRITICAL_DURATION_HOURS,
                                  band_probability_ends=(0.5, 1.0), parent=_parent().clone(),
                                  pattern_pairing="rank-band")
    assert sampler.context_fingerprint != banded.context_fingerprint
    uniforms = np.random.default_rng(2).random((300, 4))
    batch = sample_events(sampler, uniforms)
    assert np.all(batch["conditional_likelihood_ratio"] == 1.0)
    assert np.all(batch["donor_storm_count"] >= NEIGHBOURS)
    for i in range(0, 300, 29):
        assert batch["pair_index"][i] in set(sampler.pairing.donor_set(batch["target_depth"][i]).tolist())
    recipe = generate_sst_iid(sampler, grid=GRID, master_seed=1, events=200)
    assert "diag__donor_storm_count" in recipe.events().columns


def test_recipes_record_the_supplied_pair_depths_digest(kernels) -> None:
    design = _design("knn")
    recipe = _annual(design, kernels)
    work = design.clone()
    work.prepare(kernels.catalog, kernels)
    table = work.sampler.depth_table
    pairs = np.asarray(recipe.events()["pair_index"])
    supplied = table.supplied_depths(pairs)
    expected = hashlib.sha256(supplied.astype("<f8").tobytes()).hexdigest()
    assert table.supplied_depths_sha256(pairs) == expected
    assert recipe.manifest.inputs["supplied_pair_depths_sha256"] == expected
    named = np.unique(pairs[pairs >= 0])
    assert np.array_equal(supplied[named], table.pair_peaks(named)[0])
    others = np.setdiff1d(np.arange(table.pair_count), named)
    assert np.array_equal(supplied[others], table.depths[others])
