"""The tail splice of the basin parent fitted to pooled pairs (``BasinParentFit.splice`` and ``check_design``).

Below the threshold ``u`` the catalog's own pairs keep their rates; above it the fitted parent takes over, and the
parametric design's patterns are the pairs at or above ``minimum_pattern_depth = u``. The event-rate curve is
continuous at ``u`` (the parent's rate equals the catalog's rate of pairs above ``u``), a design that splices elsewhere
or scales another parent is refused, and the splice reports the parent's rate share above the deepest pair.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels, rebind
from stochastics.recipe import GridDeclaration
from stochastics.recipe.parametric import parametric_rainfall_curves
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.transposition.basin_parent import TailSplice, fit_basin_parent
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import ParametricTranspositionDesign

THRESHOLD = 1.0
"""The pooled parent's threshold on the synthetic catalog."""


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels."""
    return parametric_kernels()


@pytest.fixture(scope="module")
def table(kernels):
    """The catalog's pair table at the critical duration."""
    return TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")


@pytest.fixture(scope="module", params=["pooled", "seasonal"])
def fit(request, table):
    """The pooled parent and the two-season parent (split at stated change points)."""
    if request.param == "pooled":
        return fit_basin_parent(table, threshold=THRESHOLD, depth_units="mm")
    return fit_basin_parent(table, threshold=THRESHOLD, depth_units="mm", season="seasonal", change_points=(92, 275),
                            minimum_storms=5)


def test_the_parent_rate_equals_the_catalog_rate_above_the_threshold(fit, table):
    # Act
    splice = fit.splice(table)

    # Assert: lambda_parent(u) = R * sum_{D > u} p, so the spliced event-rate curve is continuous at u
    assert isinstance(splice, TailSplice) and splice.threshold == THRESHOLD == fit.minimum_pattern_depth
    expected = table.catalog.operative_arrival_rate * table.survival(THRESHOLD, "strict")
    assert splice.catalog_rate_above_threshold == expected
    assert splice.parent_rate == fit.rate
    assert splice.rate_gap == pytest.approx(0.0, abs=1e-12)
    # and the annual law of the parent at u is the catalog's empty-year probability of pairs above u
    event = fit.definition().resolve(fit.rated_catalog(table.catalog))
    assert event.annual_cdf(THRESHOLD) == pytest.approx(math.exp(-expected), rel=1e-6)


def test_the_splice_reports_the_parent_rate_share_above_the_deepest_pair(fit, table):
    # Act
    splice = fit.splice(table)

    # Assert
    deepest = float(np.max(table.depths))
    event = fit.definition().resolve(fit.rated_catalog(table.catalog))
    assert splice.deepest_pair_depth == pytest.approx(deepest, rel=1e-12)
    assert splice.rate_share_above_deepest_pair == event.survival(splice.deepest_pair_depth)
    assert 0.0 < splice.rate_share_above_deepest_pair < 1.0
    assert splice.annual_probability_above_deepest_pair == pytest.approx(
        -math.expm1(-fit.rate * splice.rate_share_above_deepest_pair), rel=1e-15)
    assert TailSplice(**splice.to_dict()) == splice


def test_the_splice_matches_the_rainfall_check_of_the_recipe(table, kernels):
    # Arrange
    fit = fit_basin_parent(table, threshold=THRESHOLD, depth_units="mm")
    rated = rebind(kernels, fit.rated_catalog(kernels.catalog))
    design = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0),
                                           minimum_pattern_depth=fit.minimum_pattern_depth, pattern_pairing="rank-band")

    # Act
    curves = parametric_rainfall_curves(design, rated.catalog, rated, grid=GridDeclaration(
        1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric"), scope="poisson", master_seed=3, years=50,
        storm_rate=fit.operative_storm_rate)

    # Assert
    splice = fit.splice(table)
    assert splice.deepest_pair_depth == curves.deepest_pair_depth
    assert splice.rate_share_above_deepest_pair == curves.rate_share_above_deepest_pair


def test_a_design_that_splices_at_the_threshold_is_accepted(fit):
    # Arrange
    design = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0),
                                           minimum_pattern_depth=fit.minimum_pattern_depth, pattern_pairing="rank-band")

    # Act / Assert
    fit.check_design(design)


@pytest.mark.parametrize("minimum", [0.0, 0.5, 1.5])
def test_a_design_that_splices_elsewhere_is_refused(fit, minimum):
    design = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0), minimum_pattern_depth=minimum, pattern_pairing="rank-band")
    with pytest.raises(ValueError, match="minimum_pattern_depth"):
        fit.check_design(design)


def test_a_design_of_another_parent_is_refused(fit):
    other = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    design = ParametricTranspositionDesign(other, "mm", (0.5, 1.0), minimum_pattern_depth=THRESHOLD, pattern_pairing="rank-band")
    with pytest.raises(ValueError, match="parent"):
        fit.check_design(design)
    with pytest.raises(TypeError, match="ParametricTranspositionDesign"):
        fit.check_design(object())  # type: ignore[arg-type]


def test_the_splice_refuses_a_table_of_another_binding(fit, kernels):
    other = TranspositionDepthTable.create(kernels, 3.0, method="fft")
    with pytest.raises(ValueError, match="table"):
        fit.splice(other)
