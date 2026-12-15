"""kNN pattern pairing draws its patterns only from inside the transposition domain.

The synthetic catalog's row of twelve cells is cut to a domain of its first seven, so the two-cell watershed has six
valid placements of the twelve cells' eleven; storms rain over the whole row. Every pattern a kNN design draws, for
one neighbour, five, and every storm of the catalog as a neighbour, must be a catalog storm at one of the domain's
placements, with the shifted watershed inside the domain.
"""

from __future__ import annotations

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.geometry import CellWeightMask, valid_placements
from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
DOMAIN_CELLS = 7
STORMS = 60


@pytest.fixture(scope="module")
def confined():
    """The synthetic catalog's kernels on a domain of the row's first seven cells."""
    full = parametric_kernels(storms=STORMS)
    grid = full.catalog.grid
    domain = CellWeightMask(grid, list(range(DOMAIN_CELLS)), [1.0] * DOMAIN_CELLS, float(DOMAIN_CELLS))
    region = valid_placements(full.watershed, domain)
    return ResponseKernels(full.catalog, full.watershed, region, full.sub_basin_masks).prepare()


def _design(neighbours: int, magnitude: bool) -> ParametricTranspositionDesign:
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    strata = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=10, scale="uniform",
                                     rule="uniform_in_probability") if magnitude else None
    return ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), magnitude=strata, pattern_pairing="knn",
                                         pattern_neighbours=neighbours)


def _drawn(events) -> tuple[np.ndarray, np.ndarray]:
    storms = np.asarray(events["storm_index"])
    routed = storms >= 0
    return storms[routed], np.asarray(events["placement_index"])[routed]


@pytest.mark.parametrize("neighbours", [1, 5, STORMS])
@pytest.mark.parametrize("scope", ["annual", "poisson"])
def test_every_knn_pattern_is_a_catalog_storm_at_a_placement_inside_the_domain(confined, neighbours, scope):
    # Arrange
    region = confined.placement_region
    if scope == "annual":
        recipe = generate_sst_fixed_quota(_design(neighbours, True), confined.catalog, confined, grid=GRID, events_per_stratum=40,
                                          master_seed=11, weight_scope="fixed-quota-annual", below_threshold="zero-event")
    else:
        recipe = generate_sst_poisson_years(_design(neighbours, False), confined.catalog, confined, grid=GRID, years=400,
                                            master_seed=11, below_threshold="zero-event")

    # Act
    storms, placements = _drawn(recipe.events())

    # Assert: the domain has six placements (anchors 0 to 5), each keeping both watershed cells inside its seven cells
    assert region.count == DOMAIN_CELLS - 1
    assert storms.size > 0
    assert storms.min() >= 0 and storms.max() < STORMS
    assert placements.min() >= 0 and placements.max() < region.count
    anchors = np.asarray(region.placement_indices)[placements]
    assert anchors.max() + 1 < DOMAIN_CELLS
