"""Parametric importance recipes over water-year cells: a magnitude proposal for Poisson years, the cell layout of
Poisson-year and annual-strata recipes, and their routing view.

A parametric Poisson-year recipe draws its parent bins from an IID proposal (``proposal_probabilities``) and carries
each event's full likelihood ratio in ``log_weight``; an annual-strata recipe holds one independent draw of its stratum
per row. Both may be re-laid over enumerated water-year cells (``lay_cells(..., replace_years=True)``): the years only
grouped independent draws. A model routes them through ``routing_recipe``, one event a year.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.recipe import GridDeclaration, RecipeValidationError
from stochastics.recipe.cells import WATER_YEAR_CELLS, cell_inputs, lay_cells
from stochastics.recipe.importance import IMPORTANCE, routing_recipe
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
from stochastics.sampling.cells import estimate_cells
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
WATER_YEARS = (2001, 2002, 2003)


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels (60 storms, two sub-basins)."""
    return parametric_kernels()


def _design(magnitude: bool = True) -> ParametricTranspositionDesign:
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    strata = MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform",
                                     rule="uniform_in_probability") if magnitude else None
    return ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), magnitude=strata, pattern_pairing="knn",
                                         pattern_neighbours=5)


def _poisson(kernels, years: int, seed: int, proposal=None):
    return generate_sst_poisson_years(_design(), kernels.catalog, kernels, grid=GRID, years=years, master_seed=seed,
                                      below_threshold="zero-event", proposal_probabilities=proposal)


def _bins(kernels) -> int:
    work = _design().clone()
    work.prepare(kernels.catalog, kernels)
    return work.parent_sampler.bin_count


def _same(left, right) -> bool:
    """Whether two columns hold the same values (NaN equal to NaN in a float column)."""
    a, b = np.asarray(left), np.asarray(right)
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


def _rate(recipe) -> float:
    return float(recipe.manifest.annualization["arrival_rate"])


# region Poisson-year magnitude proposal

def test_poisson_years_draw_their_bins_from_the_proposal_with_full_likelihood_ratios(kernels):
    # Arrange: every bin drawn equally often, against its nominal mass.
    count = _bins(kernels)
    proposal = np.full(count, 1.0 / count)
    # Act
    recipe = _poisson(kernels, 3000, 3, proposal)
    nominal = _poisson(kernels, 3000, 3)
    # Assert: the bins follow the proposal; the log weight is log(mass / proposal) plus the conditional log ratio.
    events = recipe.events()
    strata = np.asarray(events["stratum_id"])
    share = np.bincount(strata, minlength=count) / strata.size
    assert np.max(np.abs(share - proposal)) < 5.0 * math.sqrt(proposal[0] * (1 - proposal[0]) / strata.size)
    work = _design().clone()
    work.prepare(kernels.catalog, kernels)
    ends = np.array([b.upper_bound for b in work.parent_sampler.magnitude.stratification_bins])
    ends[-1] = 1.0
    masses = np.diff(np.r_[0.0, ends])
    expected = np.log(masses[strata] / proposal[strata]) + np.log(np.asarray(events["raw_weight"]))
    assert np.allclose(np.asarray(events["log_weight"]), expected, atol=1e-12)
    assert recipe.manifest.configuration["parent_proposal_probabilities"] == pytest.approx(proposal.tolist())
    assert "parent_proposal_probabilities" not in nominal.manifest.configuration
    assert _rate(recipe) == _rate(nominal)


def test_poisson_years_refuse_a_proposal_without_parent_strata_or_of_another_length(kernels):
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="proposal"):
        generate_sst_poisson_years(_design(magnitude=False), kernels.catalog, kernels, grid=GRID, years=10,
                                   master_seed=1, below_threshold="zero-event", proposal_probabilities=[1.0])
    with pytest.raises(ValueError, match="proposal"):
        _poisson(kernels, 10, 1, [0.5, 0.5])


def test_the_weighted_poisson_year_exceedance_agrees_with_the_nominal_draws(kernels):
    # Arrange: a proposal leaning on the upper bins, against nominal draws of the same law.
    count = _bins(kernels)
    proposal = np.linspace(1.0, 3.0, count)
    proposal /= proposal.sum()
    tilted = _poisson(kernels, 4000, 21, proposal)
    plain = _poisson(kernels, 4000, 22)

    def rate_above(recipe, level):
        events = recipe.events()
        weight = np.exp(np.asarray(events["log_weight"]))
        hits = weight * (np.asarray(events["basin_average_depth"]) > level)
        years = recipe.manifest.counts.synthetic_years
        return hits.sum() / years, hits.std(ddof=1) * math.sqrt(hits.size) / years

    level = float(np.quantile(np.asarray(plain.events()["basin_average_depth"]), 0.9))
    # Act
    (a, sa), (b, sb) = rate_above(plain, level), rate_above(tilted, level)
    # Assert
    assert abs(a - b) <= 4.0 * math.hypot(sa, sb)

# endregion


# region Cell layout of laid recipes

def test_poisson_years_relay_over_cells_as_one_stratum(kernels):
    # Arrange
    recipe = _poisson(kernels, 300, 5)
    # Act
    laid = lay_cells(recipe, water_years=WATER_YEARS, replace_years=True)
    # Assert: every event keeps its columns; the cells hold equal shares in row order.
    events, source = laid.events(), recipe.events()
    for name in source.names:
        if name != "year_id":
            assert _same(events[name], source[name]), name
    year = np.asarray(events["year_id"])
    assert laid.manifest.counts.synthetic_years == len(WATER_YEARS)
    assert np.all(np.diff(year) >= 0) and np.ptp(np.bincount(year)) <= 1
    block = laid.manifest.configuration[WATER_YEAR_CELLS]
    assert block["replaced_years"]["synthetic_years"] == recipe.manifest.counts.synthetic_years
    inputs = cell_inputs(laid, normalization="ordinary")
    assert np.array_equal(inputs["weights"], np.exp(np.asarray(source["log_weight"])))


def test_annual_strata_relay_over_cells_by_stratum(kernels):
    # Arrange
    recipe = generate_sst_fixed_quota(_design(), kernels.catalog, kernels, grid=GRID, events_per_stratum=30,
                                      master_seed=6, weight_scope="fixed-quota-annual", below_threshold="zero-event")
    # Act
    laid = lay_cells(recipe, water_years=WATER_YEARS, replace_years=True)
    # Assert: each stratum's rows are spread equally over the cells.
    events = laid.events()
    strata, year = np.asarray(events["stratum_id"]), np.asarray(events["year_id"])
    for s in np.unique(strata):
        assert np.array_equal(np.bincount(year[strata == s], minlength=3), [10, 10, 10])
    assert laid.manifest.counts.synthetic_years == 3


def test_the_layout_replaces_years_only_when_asked_and_only_for_independent_rows(kernels):
    # Arrange
    recipe = _poisson(kernels, 300, 5)
    laid = lay_cells(recipe, water_years=WATER_YEARS, replace_years=True)
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="already laid"):
        lay_cells(recipe, water_years=WATER_YEARS)
    with pytest.raises(RecipeValidationError, match="water-year cells"):
        lay_cells(laid, water_years=WATER_YEARS, replace_years=True)


def test_a_relaid_poisson_recipe_recovers_its_own_exceedance(kernels):
    # Arrange: one record water year (no state), so the cell estimate is the plain Poisson read of the same events.
    count = _bins(kernels)
    proposal = np.full(count, 1.0 / count)
    recipe = _poisson(kernels, 4000, 9, proposal)
    laid = lay_cells(recipe, water_years=(2001,), replace_years=True)
    depth = np.asarray(laid.events()["basin_average_depth"])
    levels = np.quantile(depth, [0.9, 0.99])
    # Act
    estimate = estimate_cells(values=depth, levels=levels, rate=_rate(recipe), count_law="poisson",
                              **cell_inputs(laid, normalization="ordinary"))
    # Assert: the cell estimate equals 1 - exp(-lambda mean(w 1(x > q))) of the events.
    weight = np.exp(np.asarray(recipe.events()["log_weight"]))
    for k, level in enumerate(levels):
        rate = _rate(recipe) * float(np.mean(weight * (depth > level)))
        assert estimate.probability[k] == pytest.approx(1.0 - math.exp(-rate), rel=1e-12)

# endregion


# region Routing view

@pytest.mark.parametrize("scope", ["poisson", "annual"])
def test_the_parametric_routing_view_routes_one_event_a_year(kernels, scope):
    # Arrange
    if scope == "poisson":
        recipe = _poisson(kernels, 300, 5)
    else:
        recipe = generate_sst_fixed_quota(_design(), kernels.catalog, kernels, grid=GRID, events_per_stratum=30,
                                          master_seed=6, weight_scope="fixed-quota-annual",
                                          below_threshold="zero-event")
    laid = lay_cells(recipe, water_years=WATER_YEARS, replace_years=True)
    # Act
    routed = routing_recipe(laid)
    # Assert: the source's columns, one event a year in row order, the cell layout kept as provenance.
    events, source = routed.events(), laid.events()
    rows = events.rows
    assert np.array_equal(np.asarray(events["year_id"]), np.arange(rows))
    assert routed.manifest.counts.synthetic_years == rows
    for name in source.names:
        if name != "year_id":
            assert _same(events[name], source[name]), name
    assert routed.manifest.design == "sst-parametric" and routed.manifest.weight_scope == laid.manifest.weight_scope
    assert routed.manifest.configuration[IMPORTANCE]["recipe_fingerprint"] == laid.manifest.fingerprint


def test_the_parametric_routing_view_needs_a_cell_layout(kernels):
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="cells"):
        routing_recipe(_poisson(kernels, 30, 5))

# endregion


def test_the_layout_refuses_poisson_years_holding_catalog_events_below_the_threshold(kernels):
    # Arrange: the empirical rule adds catalog events at a rate beyond the parent's, which one cell rate would miss.
    recipe = generate_sst_poisson_years(_design(), kernels.catalog, kernels, grid=GRID, years=200, master_seed=3,
                                        below_threshold="empirical",
                                        storm_rate=3.0 * float(kernels.catalog.operative_arrival_rate))
    assert recipe.manifest.configuration["below_threshold_events"]["events"] > 0
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="below the parent threshold"):
        lay_cells(recipe, water_years=WATER_YEARS, replace_years=True)
