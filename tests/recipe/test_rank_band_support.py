"""Rank-band pattern pairing over an FFT pair table: every drawn pattern is inside its alignment band.

A band's pairs are chosen by the table's depths; under ``depth_method="fft"`` those are FFT depths, while each row
records its pair's exact-order depth, which can differ from the FFT value by a few units in the last place.
Band membership is therefore read from the depth that chose it (the support reference's band of each pair), so a
pair on a band's edge is admitted whatever its exact depth. A product without a
support reference (version 1.0) still checks the recorded depths, and its refusal names the offending pair.
"""

from __future__ import annotations

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_poisson_years
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.validation import validate_parent_support

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
PARENT = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels (60 storms, two sub-basins)."""
    return parametric_kernels()


def _design(method: str, ends, magnitude: bool) -> ParametricTranspositionDesign:
    strata = (MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform",
                                      rule="uniform_in_probability") if magnitude else None)
    return ParametricTranspositionDesign(PARENT, "mm", ends, magnitude=strata, pattern_pairing="rank-band",
                                         depth_method=method)


@pytest.mark.parametrize(("ends", "magnitude", "seed"), [((0.5, 0.9, 1.0), True, 7), ((0.5, 0.9, 1.0), True, 10),
                                                         (tuple(np.linspace(0.01, 1.0, 100)), False, 7)],
                         ids=["strata-seed7", "strata-seed10", "aligned-100-bands"])
def test_an_fft_table_admits_the_band_edge_pairs_it_draws(kernels, ends, magnitude, seed):
    # Arrange
    design = _design("fft", ends, magnitude)
    # Act
    recipe = generate_sst_poisson_years(design, kernels.catalog, kernels, grid=GRID, years=150, master_seed=seed,
                                        below_threshold="zero-event")
    # Assert: every routed row holds its pair's exact depth times its multiplier
    events = recipe.events()
    pairs = np.asarray(events["pair_index"])
    design.prepare(kernels.catalog, kernels)
    exact = design.sampler.depth_table.pair_peaks(pairs)[0]
    np.testing.assert_array_equal(np.asarray(events["basin_average_depth"]), exact * np.asarray(events["multiplier"]))


def test_a_version_1_0_product_refuses_a_depth_outside_its_band_and_names_the_pair():
    # Arrange: one routed event whose recorded depth lies above its band's support
    arrays = {"pair_index": np.array([3]), "storm_index": np.array([1]), "placement_index": np.array([0]),
              "band_index": np.array([0]), "catalog_depth": np.array([2.5]), "target_depth": np.array([2.5]),
              "multiplier": np.array([1.0]), "peak_start_hours": np.array([0.0]),
              "conditional_storm_probability": np.array([1.0]), "conditional_placement_probability": np.array([1.0])}
    metadata = {"version": "1.0", "parent": None, "weight_scope": "iid-event",
                "pair_count": 10, "catalog": {"storms": [{}, {}]},
                "bands": [{"minimum_catalog_depth": 1.0, "maximum_catalog_depth": 2.0, "parent_cdf_lower": 0.0,
                           "parent_cdf_upper": 1.0}]}
    # Act / Assert
    with pytest.raises(ValueError, match=r"pair 3 .*2\.5.*\[1(\.0)?, 2(\.0)?\]"):
        validate_parent_support(arrays, metadata)


def test_a_pattern_depth_exponent_too_large_for_double_precision_names_the_exponent(kernels):
    # Arrange: rank-band parent strata tilted by depth**50 over each band
    strata = MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform",
                                     rule="uniform_in_probability")
    design = ParametricTranspositionDesign(PARENT, "mm", (0.5, 0.9, 1.0), magnitude=strata, pattern_pairing="rank-band",
                                           depth_method="exact", pattern_depth_exponent=50.0)

    # Act / Assert
    with pytest.raises(ValueError, match=r"pattern-depth exponent 50\.0 .*reduce the exponent"):
        design.prepare(kernels.catalog, kernels)
