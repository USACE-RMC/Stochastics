"""The joint (storm, placement, multiplier) measure every transposition design delivers, against exact enumeration.

A predeclared finite world: ten storms on a 12 by 12 grid with footprints of different sizes (so the storms have
different placement counts ``|V_j|``) and exposure windows of 10, 25 and 60 years (so the storm choice is not
uniform), transposed over a two-by-two watershed. Its nominal joint law is enumerated exactly,

    p(j, x) = (a_j / sum_k a_k) / |V_j|,   a_j = 1 / Y_j,   x in V_j,

and every design's own tables give the probability of each draw. For ``UniformTranspositionDesign`` and
``EnumeratedDepthDesign`` the delivered measure ``sum_s pi_s P_s(j) P_s(x | j) r(j, x)`` (stratum mass, storm and
placement draw probabilities, raw weight) equals ``p(j, x)`` at every pair. For ``ParametricTranspositionDesign``
with parent strata and a pattern-depth tilt, every alignment band's conditional proposal times the pattern ratio is
the nominal conditional law ``p / sum_band p`` at every pair, the drawn multiplier is the parent target over the
pair's depth, and the delivered weight is the parent weight times the ratio, so the joint delivered measure of
``(bin, pair, multiplier)`` is ``pi_k p(pair | band)``. The draws themselves are checked by sampling each table at
the midpoint of every entry's uniform interval.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import (
    EnumeratedDepthDesign,
    ParametricTranspositionDesign,
    UniformTranspositionDesign,
)
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.scaling import compute_scale_factor

SIZE = 12
"""The grid's rows and columns."""


@pytest.fixture(scope="module")
def world():
    """The finite world: catalog, kernels and the exact nominal joint law by (storm, placement)."""
    rng = np.random.default_rng(41)
    grid = Grid(0.0, 0.0, 1.0, 1.0, SIZE, SIZE, "TEST")
    storms = []
    for i in range(10):
        rows, columns = int(rng.integers(3, SIZE + 1)), int(rng.integers(3, SIZE + 1))
        row, column = int(rng.integers(0, SIZE - rows + 1)), int(rng.integers(0, SIZE - columns + 1))
        block = rng.gamma(2.0, 1.0, size=(2, rows, columns)) * rng.uniform(0.5, 3.0)
        storms.append(CatalogStorm(block.astype(np.float32), row, column, 1.0, datetime(1990 + i, 7, 1), row, column,
                                   float(block.sum(0).max()), float((10.0, 25.0, 60.0)[i % 3])))
    catalog = StormCatalog(grid, storms, 30.0, 2.0, 1.0)
    cells = [r * SIZE + c for r in (5, 6) for c in (5, 6)]
    watershed = CellWeightMask(grid, cells, [1.0] * 4, 4.0)
    domain = CellWeightMask(grid, list(range(SIZE * SIZE)), [1.0] * SIZE * SIZE, float(SIZE * SIZE))
    sub_basins = [CellWeightMask(grid, [cell], [1.0], 1.0) for cell in cells]
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain), sub_basins).prepare()
    exposure = np.array([1.0 / s.exposure_years for s in storms])
    nominal = {}
    for j in range(len(storms)):
        placements = kernels.valid_placements(j)
        for x in placements.tolist():
            nominal[(j, x)] = exposure[j] / exposure.sum() / placements.size
    return catalog, kernels, nominal


def test_the_world_has_unequal_exposure_and_placement_counts(world):
    catalog, kernels, nominal = world
    counts = {kernels.valid_placements(j).size for j in range(len(catalog.storms))}
    assert len(counts) > 3 and min(counts) > 0
    assert len({s.exposure_years for s in catalog.storms}) == 3
    assert math.fsum(nominal.values()) == pytest.approx(1.0, rel=1e-14)
    # the library's own nominal pair measure is the enumeration's
    table = TranspositionDepthTable.create(kernels, 1.0)
    for pair in range(table.pair_count):
        key = (int(table.storm_indices[pair]), int(table.placement_indices[pair]))
        assert table.nominal_probabilities[pair] == pytest.approx(nominal[key], rel=1e-12)


def _table_probabilities(design, stratum: int, members: np.ndarray) -> np.ndarray:
    """The storm draw probabilities of a stratum from its cumulative table, each checked against the sampler."""
    cumulative = np.asarray(design.base_tables[stratum], dtype=np.float64)
    increments = np.diff(cumulative, prepend=0.0)
    for i in range(members.size):
        if increments[i] > 0.0:
            midpoint = (cumulative[i] - 0.5 * increments[i]) / cumulative[-1]
            assert design.sample_storm(stratum, midpoint) == int(members[i])
    return increments / cumulative[-1]


def _placement_list(design, stratum: int, storm: int, placements: np.ndarray) -> np.ndarray:
    """Check that the sampler maps the midpoint of every uniform interval to its placement, in order."""
    n = placements.size
    drawn = [design.sample_placement(stratum, storm, (k + 0.5) / n) for k in range(n)]
    assert drawn == placements.tolist()
    return placements


def _delivered(design, kernels, placement_lists) -> dict[tuple[int, int], float]:
    """The measure the design delivers: stratum mass times storm and placement draw probabilities times raw weight."""
    delivered: dict[tuple[int, int], float] = {}
    for s in range(design.stratum_count):
        members = np.asarray(design.stratification.storms_in_stratum(s))
        probabilities = _table_probabilities(design, s, members)
        for i, j in enumerate(members.tolist()):
            if probabilities[i] == 0.0:
                continue
            placements = _placement_list(design, s, j, placement_lists(s, i, j))
            for x in placements.tolist():
                share = design.stratum_masses[s] * probabilities[i] / placements.size
                delivered[(j, x)] = delivered.get((j, x), 0.0) + share * design.compute_raw_weight(j, x, 1.0)
    return delivered


@pytest.mark.parametrize("strata", [1, 2, 4])
def test_the_uniform_design_delivers_the_nominal_joint_measure(world, strata):
    # Arrange
    catalog, kernels, nominal = world
    design = UniformTranspositionDesign(strata)
    design.prepare(catalog, kernels)

    # Act
    delivered = _delivered(design, kernels, lambda s, i, j: kernels.valid_placements(j))

    # Assert: every pair, exactly once in the support, at its nominal probability
    assert delivered.keys() == nominal.keys()
    for key, p in nominal.items():
        assert delivered[key] == pytest.approx(p, rel=1e-12), key
    assert design.sample_multiplier(0, 0.3) == 1.0


@pytest.mark.parametrize("strata,deep", [(2, 0.2), (4, 0.05)])
def test_the_enumerated_depth_design_delivers_the_nominal_joint_measure(world, strata, deep):
    # Arrange
    catalog, kernels, nominal = world
    design = EnumeratedDepthDesign(strata, 0.5 if strata > 2 else deep, deep)
    design.prepare(catalog, kernels)

    # Act
    delivered = _delivered(design, kernels, lambda s, i, j: np.asarray(design.placement_lists[s][i]))

    # Assert
    assert delivered.keys() == nominal.keys()
    for key, p in nominal.items():
        assert delivered[key] == pytest.approx(p, rel=1e-12), key


@pytest.fixture(scope="module")
def parametric(world):
    """A parametric design with three midpoint parent strata and a pattern-depth tilt."""
    catalog, kernels, _ = world
    parent = RainfallParentDefinition.annual_gev(4.0, 1.5, 0.1, 1.0, "mm")
    magnitude = MagnitudeStratification(min_aep=0.01, max_aep=0.9, number_of_bins=3, scale="uniform", rule="midpoint")
    design = ParametricTranspositionDesign(parent, "mm", (0.3, 0.7, 1.0), magnitude=magnitude,
                                           pattern_depth_exponent=1.5, depth_method="exact", pattern_pairing="rank-band")
    design.prepare(catalog, kernels)
    return design


def test_each_band_proposal_times_its_ratio_is_the_nominal_conditional_law(world, parametric):
    # Arrange
    _, _, nominal = world
    sampler = parametric.parent_sampler
    table = parametric.sampler.depth_table

    # Act / Assert
    covered = 0
    for band, pairs in zip(parametric.sampler.bands, sampler.support_pairs, strict=True):
        if pairs.size == 0:
            continue
        depths = table.depths
        expected = np.flatnonzero((depths >= band.minimum_catalog_depth) & (depths <= band.maximum_catalog_depth)
                                  & (table.nominal_probabilities > 0.0))
        assert np.array_equal(pairs, expected)
        p = np.array([nominal[(int(table.storm_indices[i]), int(table.placement_indices[i]))] for i in pairs])
        rows = sampler.copy_support_rows(pairs)
        np.testing.assert_allclose(rows[:, 6], p / p.sum(), rtol=1e-12)
        tilted = p * depths[pairs] ** 1.5
        np.testing.assert_allclose(rows[:, 7], tilted / tilted.sum(), rtol=1e-12)
        ratios = np.array([parametric.compute_raw_weight(int(table.storm_indices[i]),
                                                         int(table.placement_indices[i]), 1.0) for i in pairs])
        np.testing.assert_allclose(rows[:, 7] * ratios, p / p.sum(), rtol=1e-12)
        covered += pairs.size
    assert covered > 0


def test_parent_strata_deliver_the_joint_storm_placement_and_multiplier_measure(parametric):
    # Arrange
    sampler = parametric.parent_sampler
    table = parametric.sampler.depth_table
    masses = parametric.stratum_masses

    for k in range(sampler.bin_count):
        # The band of the bin's (midpoint) magnitude, then one draw at the midpoint of every pair's proposal interval
        band = int(sampler.sample_fixed_quota_bin(k, [0.5], [0.5])[0, 3])
        pairs = sampler.support_pairs[band]
        proposal = sampler.copy_support_rows(pairs)[:, 7]
        cumulative = np.cumsum(proposal)
        uniforms = (cumulative - 0.5 * proposal) / cumulative[-1]

        # Act
        rows = sampler.sample_fixed_quota_bin(k, np.full(pairs.size, 0.5), uniforms)

        # Assert: each pair once, its multiplier the target over its depth, its weight the parent weight times ratio
        assert np.array_equal(rows[:, 0].astype(np.int64), pairs) and np.all(rows[:, 3] == band)
        for row in rows:
            pair = int(row[0])
            assert (int(row[1]), int(row[2])) == (int(table.storm_indices[pair]), int(table.placement_indices[pair]))
            assert row[7] == compute_scale_factor(float(table.pair_peak(pair)[0]), float(row[6]))
            assert row[12] == sampler.conditional_ratio(pair)
            assert row[13] == pytest.approx(row[9] * row[12], rel=1e-15)
        # the parent weights of the bin sum to its mass, and the delivered pair measure is pi_k p(pair | band)
        assert math.fsum(rows[:, 9].tolist()) == pytest.approx(masses[k] * 1.0, rel=1e-12)
        delivered = rows[:, 11] * rows[:, 12] * masses[k]
        np.testing.assert_allclose(delivered, masses[k] * rows[:, 10], rtol=1e-12)
        assert math.fsum(delivered.tolist()) == pytest.approx(masses[k], rel=1e-12)
