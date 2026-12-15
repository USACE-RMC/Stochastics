"""An Atlas 14 point GEV times an areal-reduction factor applies the factor exactly once (``areal_parent``).

The basin-average parent is the point GEV with location and scale times the factor ``f``; the parametric recipe scales
each pattern to that parent's magnitude, so every drawn target and routed basin depth is ``f`` times the point
quantile, unchanged when the catalog's storms are normalized (scaled) differently. A duration beyond 72 hours read
from the published curve warns that the 3-day factor is held.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pynumerics.distributions import GeneralizedExtremeValue, KappaFour

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels, rebind
from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.frequency.arf_table import ArealReductionFactor, estimate_areal_reduction, three_day_hold_warning
from stochastics.recipe import EventStatus, GridDeclaration
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.sampling.parent import areal_parent
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
"""The model grid of the synthetic catalog."""

POINT = GeneralizedExtremeValue(2.4, 0.7, -0.08)
"""A point-depth annual GEV (Numerics' Hosking shape: a heavy upper tail)."""

FACTOR = 0.83
"""The basin's areal-reduction factor."""


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels."""
    return parametric_kernels()


def _normalized(kernels, scale: float):
    """The same catalog with every storm's depths times ``scale`` (a stand-in for a normalization), rebound."""
    catalog = kernels.catalog
    storms = [CatalogStorm(s.block * np.float32(scale), s.footprint_row, s.footprint_column, s.step_hours, s.storm_date,
                           s.source_row, s.source_column, s.source_basin_average_depth * scale, s.exposure_years)
              for s in catalog.storms]
    return rebind(kernels, StormCatalog(catalog.grid, storms, 30.0, 2.0, 1.0))


def test_the_areal_parent_is_the_point_gev_times_the_factor(kernels):
    # Act
    parent = areal_parent(POINT, FACTOR, CRITICAL_DURATION_HOURS, "mm")

    # Assert
    gev = parent.definition.distribution
    assert parent.factor == FACTOR and parent.warnings == ()
    assert parent.definition.interpretation == "annual_gev" and gev.shape == POINT.shape
    for aep in (0.5, 0.1, 0.01, 1e-4):
        assert float(gev.inverse_cdf(1.0 - aep)) == pytest.approx(FACTOR * float(POINT.inverse_cdf(1.0 - aep)),
                                                                  rel=1e-12)


def test_the_recipe_applies_the_factor_once_whatever_the_catalog_normalization(kernels):
    # Arrange
    parent = areal_parent(POINT, FACTOR, CRITICAL_DURATION_HOURS, "mm")
    magnitude = MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=5, scale="uniform",
                                        rule="uniform_in_probability")
    design = ParametricTranspositionDesign(parent.definition, "mm", (0.5, 1.0), magnitude=magnitude, pattern_pairing="rank-band")
    runs = []
    for bound in (kernels, _normalized(kernels, 1.4)):
        # Act
        runs.append(generate_sst_fixed_quota(design, bound.catalog, bound, grid=GRID, events_per_stratum=8,
                                             master_seed=17, weight_scope="fixed-quota-annual",
                                             below_threshold="zero-event").events())

    # Assert: every drawn target is f times the point quantile, and the routed basin depth is the target
    rate = kernels.catalog.operative_arrival_rate
    for events in runs:
        drawn = np.asarray(events["status"]) == EventStatus.ROUTE
        nonexceedance = np.asarray(events["nonexceedance"])[drawn]
        assert drawn.any() and np.all(nonexceedance > math.exp(-rate))
        targets = np.asarray(events["target"])[drawn]
        np.testing.assert_allclose(targets, FACTOR * np.asarray(POINT.inverse_cdf(nonexceedance)), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(events["basin_average_depth"])[drawn], targets, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(runs[0]["target"]), np.asarray(runs[1]["target"]))
    # the normalization changed the patterns' depths, so their multipliers carry it, not the targets
    assert not np.array_equal(np.asarray(runs[0]["multiplier"]), np.asarray(runs[1]["multiplier"]))


@pytest.mark.parametrize("hours,warns", [(24.0, False), (72.0, False), (96.0, True)])
def test_a_duration_beyond_72_hours_warns_that_the_3_day_factor_is_held(hours, warns):
    # Arrange
    curve, _ = estimate_areal_reduction(400.0, 12, "USCustomary")

    # Act
    parent = areal_parent(POINT, curve, hours, "in")

    # Assert
    assert parent.factor == curve.get_factor(hours)
    assert parent.warnings == ((three_day_hold_warning(hours),) if warns else ())
    if warns:
        assert "3-day" in parent.warnings[0] and parent.factor == curve.get_factor(72.0)
    assert areal_parent(POINT, ArealReductionFactor(0.9), hours, "in").warnings == ()


def test_the_areal_parent_refuses_what_it_cannot_scale():
    with pytest.raises(TypeError, match="GeneralizedExtremeValue"):
        areal_parent(KappaFour(2.0, 0.6, -0.1, 0.2), FACTOR, 24.0, "in")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ArealReductionFactor"):
        areal_parent(POINT, "0.9", 24.0, "in")  # type: ignore[arg-type]
    for factor in (0.0, 1.2, math.nan):
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            areal_parent(POINT, factor, 24.0, "in")
