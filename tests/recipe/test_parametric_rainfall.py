"""Rainfall-frequency curves of parametric storm-transposition recipes, by scale (``stochastics.recipe.parametric``).

The basin curve of annual strata reproduces the parent's annual quantiles, and the annual maxima of Poisson years of
the pooled peaks-over-threshold parent reproduce its Madsen GEV, each within three Monte Carlo standard errors; the
sub-basin values are the critical-duration maxima of the scaled sub-basin hyetographs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels, rebind
from stochastics.recipe import GridDeclaration
from stochastics.recipe.parametric import PARAMETRIC_SCOPES, parametric_rainfall_curves
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.basin_parent import fit_basin_parent
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.patterns import find_peak

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
"""The model grid of the synthetic catalog."""

AEPS = (0.3, 0.1, 0.02, 0.005)
"""The AEPs the curves are checked at."""


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels."""
    return parametric_kernels()


@pytest.fixture(scope="module")
def annual(kernels):
    """Annual strata of an annual GEV parent: 20 strata of 200 years each."""
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    magnitude = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=20, scale="uniform",
                                        rule="uniform_in_probability")
    design = ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), magnitude=magnitude, pattern_pairing="rank-band")
    gev = parent.distribution
    levels = [float(gev.inverse_cdf(1.0 - a)) for a in AEPS]
    return parent, parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="annual",
                                              master_seed=11, events_per_stratum=200, levels=levels, aeps=AEPS,
                                              sub_basin_names=["west", "east"])


@pytest.fixture(scope="module")
def poisson(kernels):
    """Poisson years of the pooled peaks-over-threshold parent fitted to the catalog's pairs."""
    fit = fit_basin_parent(kernels, threshold=1.0, depth_units="mm", critical_duration_hours=CRITICAL_DURATION_HOURS)
    rated = rebind(kernels, fit.rated_catalog(kernels.catalog))
    design = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0),
                                           minimum_pattern_depth=fit.minimum_pattern_depth, pattern_pairing="rank-band")
    gev = fit.annual_distribution()
    levels = [float(gev.inverse_cdf(1.0 - a)) for a in AEPS]
    curves = parametric_rainfall_curves(design, rated.catalog, rated, grid=GRID, scope="poisson", master_seed=13,
                                        years=40000, storm_rate=fit.operative_storm_rate, levels=levels, aeps=AEPS)
    return fit, curves


def test_the_annual_basin_curve_reproduces_the_parent_quantiles(annual):
    # Arrange
    _, curves = annual

    # Act
    aep, se = curves.aep_at_level[0], curves.standard_error[0]

    # Assert
    assert curves.scales == ("basin", "west", "east") and curves.scope == "annual"
    assert np.all(se > 0.0)
    assert np.all(np.abs(aep - np.array(AEPS)) <= 3.0 * se), (aep, se)


def test_the_poisson_annual_maxima_reproduce_the_madsen_gev(poisson):
    # Arrange
    fit, curves = poisson

    # Act
    aep, se = curves.aep_at_level[0], curves.standard_error[0]

    # Assert: every checked level lies above the threshold, where the Madsen map is exact
    assert np.all(curves.levels[0] > fit.threshold)
    assert np.all(se > 0.0)
    assert np.all(np.abs(aep - np.array(AEPS)) <= 3.0 * se), (aep, se)


@pytest.mark.parametrize("which", ["annual", "poisson"])
def test_sub_basin_values_are_the_critical_duration_maxima_of_the_scaled_hyetographs(which, annual, poisson, kernels):
    # Arrange
    curves = annual[1] if which == "annual" else poisson[1]
    events = curves.recipe.events()
    routed = np.flatnonzero(np.isfinite(curves.values[:, 0]))[:25]
    catalog = kernels.catalog

    # Act / Assert: under the whole-pattern scaling a sub-basin peak is the multiplier times the unscaled one
    for i in routed.tolist():
        storm, placement = int(events["storm_index"][i]), int(events["placement_index"][i])
        multiplier = float(events["multiplier"][i])
        for j in range(2):
            series = kernels.transposed_hyetograph(storm, placement, j, multiplier)
            expected = find_peak(series, catalog.storms[storm].step_hours, CRITICAL_DURATION_HOURS)[0]
            assert curves.values[i, j + 1] == pytest.approx(expected, rel=1e-12)
    assert np.all(np.isnan(curves.values[~np.isfinite(curves.values[:, 0])]))


def test_the_shares_above_the_deepest_pair_are_the_parent_survival(poisson):
    # Arrange
    fit, curves = poisson
    gpd_scale, gpd_shape = fit.components[0].scale, fit.components[0].shape

    # Act
    deepest = curves.deepest_pair_depth

    # Assert
    survival = (1.0 + gpd_shape * (deepest - fit.threshold) / gpd_scale) ** (-1.0 / gpd_shape)
    assert curves.rate_share_above_deepest_pair == pytest.approx(survival, rel=1e-10)
    assert curves.annual_probability_above_deepest_pair == pytest.approx(-math.expm1(-fit.rate * survival),
                                                                         rel=1e-12)
    assert 0.0 <= curves.sampled_share_above_deepest_pair <= 1.0
    assert abs(curves.sampled_share_above_deepest_pair - survival) <= 5.0 * math.sqrt(survival / 20000) + 1e-3


def test_scale_factors_are_summarized_by_the_aep_of_the_parent_magnitude(annual, poisson):
    for curves in (annual[1], poisson[1]):
        # Act
        bins = curves.scale_factors([1.0, 0.1, 0.01, 0.0])

        # Assert
        drawn = np.isfinite(curves.event_aep)
        assert sum(b["rows"] for b in bins) == int(drawn.sum())
        assert all(b["maximum"] >= b["median"] > 0.0 for b in bins if b["rows"])
    with pytest.raises(ValueError, match="descending"):
        annual[1].scale_factors([0.1, 0.5])


def test_the_scope_and_its_count_are_checked(kernels):
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    design = ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), pattern_pairing="rank-band")
    assert PARAMETRIC_SCOPES == ("annual", "poisson")
    with pytest.raises(ValueError, match="scope"):
        parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="events", master_seed=1)
    with pytest.raises(ValueError, match="years"):
        parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="poisson", master_seed=1,
                                   events_per_stratum=4)
    with pytest.raises(ValueError, match="sub-basin"):
        parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="poisson", master_seed=1,
                                   years=20, sub_basin_names=["only"])
    with pytest.raises(TypeError, match="ParametricTranspositionDesign"):
        parametric_rainfall_curves(object(), kernels.catalog, kernels, grid=GRID, scope="poisson",  # type: ignore[arg-type]
                                   master_seed=1, years=10)
