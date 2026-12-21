"""Importance-sampled recipes through the post-processor's water-year cell measure, end to end.

A site-mixture recipe (exact ratios ``p / q`` in ``raw_weight``, assembled self-normalized weights in ``weight``) and a
parametric Poisson-year recipe drawn from a parent-bin proposal (the full likelihood ratio in both ``weight`` and
``log_weight``) are joined to responses and assembled with ``WaterYearCells``. Both normalizations read the same
estimates ``cell_inputs`` gives the cell estimator directly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from apply.test_temperature_apply import World
from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import WaterYearCells
from stochastics.postprocess.table import EventTable
from stochastics.recipe import GridDeclaration
from stochastics.recipe.cells import cell_inputs, lay_cells
from stochastics.recipe.model import EventStatus
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
from stochastics.responses import ResponseMetadata, ResponseStatus, ResponseTable, RoutedResponses
from stochastics.sampling.cells import estimate_cells
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.importance import SiteMixtureDesign

RATE = 3.0
TARGET = "basin/depth"


def _table(recipe) -> EventTable:
    """Join the recipe to responses that are each row's basin depth."""
    events = recipe.events()
    n = events.rows
    status = np.where(np.asarray(events["status"]) == EventStatus.ROUTE, ResponseStatus.ROUTED,
                      ResponseStatus.NOT_ROUTED)
    columns = {"event_index": events["event_index"], "realization_id": events["realization_id"],
               "target_id": np.array([TARGET] * n, dtype=object),
               "value": np.where(status == ResponseStatus.ROUTED, np.asarray(events["basin_average_depth"]), np.nan),
               "status": status.astype(np.int8)}
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="test", model_identity="a" * 64,
                                targets={TARGET: {"units": "in", "harvest": "peak"}}, generator="stochastics",
                                generator_version="0.3.0")
    return EventTable.from_recipe(recipe, RoutedResponses(metadata, ResponseTable(columns)))


def _direct(laid, levels: np.ndarray, rate: float, normalization: str):
    """The cell estimator read directly from the recipe (``cell_inputs``)."""
    return estimate_cells(values=np.asarray(laid.events()["basin_average_depth"]), levels=levels, rate=rate,
                          **cell_inputs(laid, normalization=normalization))


@pytest.fixture(scope="module")
def site_mixture_recipe():
    """A site-mixture recipe over the two-storm world, laid over ten water years, and its exact AEPs."""
    world = World()
    table = TranspositionDepthTable.create(world.kernels, None)
    mixture = SiteMixture.build(table.nominal_probabilities, {"basin": table.depths}, defensive=0.2,
                                tops=(0.05, 0.2), band_shares=(0.2, 0.3, 0.5))
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    recipe = generate_sst_fixed_quota(SiteMixtureDesign(mixture, table), world.catalog, world.kernels, grid=grid,
                                      events_per_stratum=6_000, master_seed=19)
    laid = lay_cells(recipe, water_years=list(range(1990, 2000)))
    levels = np.quantile(table.depths, [0.5, 0.8, 0.95])
    exact = np.array([-math.expm1(-RATE * math.fsum(table.nominal_probabilities[table.depths > q].tolist()))
                      for q in levels])
    return laid, levels, exact


@pytest.mark.parametrize("normalization", ["ordinary", "self-normalized"])
def test_a_site_mixture_recipe_assembles_to_the_direct_cell_estimate(site_mixture_recipe, normalization):
    # Arrange
    laid, levels, exact = site_mixture_recipe
    measure = WaterYearCells(rate=RATE, normalization=normalization, allow_rate_override=True)
    # Act
    curve = assemble(_table(laid), measure, levels=levels, aeps=np.array([0.5, 0.1]))
    direct = _direct(laid, levels, RATE, normalization)
    # Assert: the measure reads the recipe's exact ratios, and recovers the exact AEP.
    np.testing.assert_allclose(curve.aep_at_level[0], direct.probability, rtol=1e-12)
    np.testing.assert_allclose(curve.standard_error[0], direct.standard_error, rtol=1e-12)
    assert np.all(np.abs(curve.aep_at_level[0] - exact) <= 4.0 * curve.standard_error[0])


def test_the_ordinary_measure_refuses_a_table_without_exact_ratios():
    # Arrange: a stratified table built from arrays carries no raw weights.
    table = EventTable.from_arrays(np.arange(1.0, 9.0), np.full(8, 0.125), stratum_id=np.repeat([0, 1], 4),
                                   year_id=np.tile([0, 1], 4), synthetic_years=2, lambda_basin=RATE)
    # Act / Assert
    with pytest.raises(ValueError, match="raw_weight"):
        assemble(table, WaterYearCells(normalization="ordinary"), levels=np.array([2.0, 5.0]),
                 aeps=np.array([0.5]))


@pytest.fixture(scope="module")
def poisson_recipe():
    """A tilted-magnitude parametric Poisson-year recipe re-laid over three water years."""
    kernels = parametric_kernels()
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    strata = MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform",
                                     rule="uniform_in_probability")
    design = ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), magnitude=strata, pattern_pairing="knn",
                                           pattern_neighbours=5)
    grid = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
    recipe = generate_sst_poisson_years(design, kernels.catalog, kernels, grid=grid, years=3000, master_seed=4,
                                        below_threshold="zero-event",
                                        proposal_probabilities=np.linspace(1.0, 3.0, 6) / 12.0)
    laid = lay_cells(recipe, water_years=(2001, 2002, 2003), replace_years=True)
    rate = float(recipe.manifest.annualization["arrival_rate"])
    depth = np.asarray(laid.events()["basin_average_depth"])
    return laid, rate, np.quantile(depth, [0.8, 0.98])


@pytest.mark.parametrize("normalization", ["ordinary", "self-normalized"])
def test_a_poisson_year_recipe_reads_its_likelihood_ratio_once(poisson_recipe, normalization):
    # Arrange
    laid, rate, levels = poisson_recipe
    measure = WaterYearCells(rate=rate, normalization=normalization)
    # Act
    curve = assemble(_table(laid), measure, levels=levels, aeps=np.array([0.5]))
    direct = _direct(laid, levels, rate, normalization)
    # Assert: one stratum, weights exp(log_weight), never weight * exp(log_weight).
    np.testing.assert_allclose(curve.aep_at_level[0], direct.probability, rtol=1e-12)
    np.testing.assert_allclose(curve.standard_error[0], direct.standard_error, rtol=1e-12)


def test_the_measure_refuses_pseudo_years_other_than_the_recipes_layout():
    # Arrange: a recipe laid over three water years of four pseudo-years each
    world = World()
    table = TranspositionDepthTable.create(world.kernels, None)
    mixture = SiteMixture.build(table.nominal_probabilities, {"basin": table.depths}, defensive=0.2,
                                tops=(0.05, 0.2), band_shares=(0.2, 0.3, 0.5))
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    recipe = generate_sst_fixed_quota(SiteMixtureDesign(mixture, table), world.catalog, world.kernels, grid=grid,
                                      events_per_stratum=800, master_seed=19)
    laid = lay_cells(recipe, water_years=[1990, 1991, 1992], pseudo_years=4)
    levels = np.quantile(table.depths, [0.8, 0.95])
    joined = _table(laid)

    # Act
    curve = assemble(joined, WaterYearCells(rate=RATE, pseudo_years=4, allow_rate_override=True), levels=levels, aeps=np.array([0.5]))

    # Assert: the layout's pseudo-years read the estimate cell_inputs gives; any other count is refused
    direct = _direct(laid, levels, RATE, "self-normalized")
    np.testing.assert_allclose(curve.standard_error[0], direct.standard_error, rtol=1e-12)
    for count in (1, 2, 3, 6):
        with pytest.raises(ValueError, match="laid with 4 pseudo-years"):
            assemble(joined, WaterYearCells(rate=RATE, pseudo_years=count), levels=levels, aeps=np.array([0.5]))


@pytest.mark.parametrize("normalization", ["self-normalized", "ordinary"])
def test_annual_strata_laid_over_cells_assemble_under_the_annual_law(normalization):
    # Arrange: a parametric annual-strata recipe laid over three water years
    kernels = parametric_kernels()
    grid = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    strata = MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform",
                                     rule="uniform_in_probability")
    design = ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), magnitude=strata, pattern_pairing="knn",
                                           pattern_neighbours=5)
    recipe = generate_sst_fixed_quota(design, kernels.catalog, kernels, grid=grid, events_per_stratum=60,
                                      master_seed=6, weight_scope="fixed-quota-annual", below_threshold="zero-event")
    laid = lay_cells(recipe, water_years=(2001, 2002, 2003), replace_years=True)
    depth = np.asarray(laid.events()["basin_average_depth"])
    levels = np.quantile(depth[depth > 0.0], [0.5, 0.9])
    direct = estimate_cells(values=depth, levels=levels, count_law="annual",
                            **cell_inputs(laid, normalization=normalization))

    # Act
    curve = assemble(_table(laid), WaterYearCells(count_law="annual", normalization=normalization), levels=levels,
                     aeps=np.array([0.5]))

    # Assert
    np.testing.assert_allclose(curve.aep_at_level[0], direct.probability, rtol=1e-12)
    np.testing.assert_allclose(curve.standard_error[0], direct.standard_error, rtol=1e-12)
    with pytest.raises(ValueError, match="annual"):
        assemble(_table(laid), WaterYearCells(rate=RATE), levels=levels, aeps=np.array([0.5]))
