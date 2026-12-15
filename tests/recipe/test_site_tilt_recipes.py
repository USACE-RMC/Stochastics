"""A site tilt inside the kNN donor sets, through the parametric design and both annual and Poisson-year generators.

The tilt draws each magnitude's pattern in proportion to its donor mass times a ``SiteMixture`` ratio over the
pairs. A tilted recipe records the conditional ratio per row (``raw_weight``, and inside the combined weight), the
tilt's identity in its configuration, and estimates the same sub-basin exceedances as the untilted design: the
weighted estimates of the two agree within their standard errors.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import ParametricTranspositionDesign

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
NEIGHBOURS = 5


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels (60 storms, two sub-basins)."""
    return parametric_kernels()


@pytest.fixture(scope="module")
def table(kernels) -> TranspositionDepthTable:
    """The critical-duration pair table the parametric design builds."""
    return TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")


def _window(values: np.ndarray, steps: int) -> float:
    """The largest total of ``steps`` consecutive values."""
    if values.size <= steps:
        return float(values.sum())
    c = np.concatenate(([0.0], np.cumsum(values)))
    return float(np.max(c[steps:] - c[:-steps]))


def _sub_basin_depth(kernels, storm: int, placement: int, sub_basin: int, multiplier: float) -> float:
    """One event's sub-basin critical-duration depth through the transposed hyetograph."""
    buffer = np.zeros(kernels.catalog.storms[storm].steps)
    kernels.write_transposed_hyetograph(storm, placement, sub_basin, multiplier, buffer)
    return _window(buffer, int(round(CRITICAL_DURATION_HOURS / kernels.catalog.storms[storm].step_hours)))


@pytest.fixture(scope="module")
def tilt(kernels, table) -> SiteMixture:
    """A tilt toward the pairs that put a large share of their basin depth on each sub-basin."""
    axes = {}
    for s in (0, 1):
        share = np.array([_sub_basin_depth(kernels, int(st), int(pl), s, 1.0) for st, pl in
                          zip(table.storm_indices, table.placement_indices)])
        axes[f"sub-basin {s}"] = share / np.maximum(table.depths, 1e-12)
    return SiteMixture.build(table.nominal_probabilities, axes, defensive=0.2, tops=(0.1, 0.3),
                             band_shares=(0.1, 0.4, 0.5))


def _parent() -> RainfallParentDefinition:
    return RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")


def _magnitude() -> MagnitudeStratification:
    return MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform",
                                   rule="uniform_in_probability")


def _design(**options) -> ParametricTranspositionDesign:
    return ParametricTranspositionDesign(_parent(), "mm", (0.5, 1.0), magnitude=_magnitude(), pattern_pairing="knn",
                                         pattern_neighbours=NEIGHBOURS, **options)


def _sub_basin_depths(recipe, kernels, sub_basin: int) -> np.ndarray:
    """Each row's sub-basin depth (0 for an empty year)."""
    e = recipe.events()
    return np.array([_sub_basin_depth(kernels, int(s), int(p), sub_basin, float(m)) if s >= 0 else 0.0
                     for s, p, m in zip(e["storm_index"], e["placement_index"], e["multiplier"])])


def test_the_tilt_is_recorded_by_identity_and_refused_where_it_does_not_apply(tilt):
    # Arrange / Act
    design = _design(pattern_tilt=tilt)
    # Assert
    assert design.to_dict()["pattern_tilt"]["fingerprint"] == tilt.fingerprint
    assert "pattern_tilt" not in _design().to_dict()
    assert design.has_unit_raw_weights is False and _design().has_unit_raw_weights is True
    rebuilt = ParametricTranspositionDesign.from_dict(design.to_dict(), pattern_tilt=tilt)
    assert rebuilt.to_dict() == design.to_dict()
    with pytest.raises(ValueError, match="site tilt"):
        ParametricTranspositionDesign.from_dict(design.to_dict())
    with pytest.raises(ValueError, match="site tilt"):
        ParametricTranspositionDesign(_parent(), "mm", (0.5, 1.0), magnitude=_magnitude(), pattern_pairing="rank-band",
                                      pattern_tilt=tilt)
    with pytest.raises(ValueError, match="site tilt"):
        ParametricTranspositionDesign(_parent(), "mm", (0.5, 1.0), pattern_pairing="knn", pattern_tilt=tilt)
    with pytest.raises(TypeError, match="SiteMixture"):
        _design(pattern_tilt=np.ones(3))


def test_annual_rows_carry_the_conditional_ratio_in_raw_weight_and_the_combined_weight(kernels, tilt):
    # Arrange / Act
    recipe = generate_sst_fixed_quota(_design(pattern_tilt=tilt), kernels.catalog, kernels, grid=GRID,
                                      events_per_stratum=200, master_seed=5, weight_scope="fixed-quota-annual",
                                      below_threshold="zero-event")
    plain = generate_sst_fixed_quota(_design(), kernels.catalog, kernels, grid=GRID, events_per_stratum=200,
                                     master_seed=5, weight_scope="fixed-quota-annual", below_threshold="zero-event")
    # Assert: the magnitudes are the untilted design's; the patterns and their ratios are the tilt's.
    events, base = recipe.events(), plain.events()
    assert np.array_equal(np.asarray(events["target"]), np.asarray(base["target"]))
    routed = np.asarray(events["storm_index"]) >= 0
    raw = np.asarray(events["raw_weight"])
    assert np.all(raw[routed] > 0.0) and not np.allclose(raw[routed], 1.0)
    assert np.allclose(np.asarray(events["weight"]), np.asarray(base["weight"]) * raw, rtol=1e-13)
    assert recipe.manifest.configuration["design"]["pattern_tilt"]["fingerprint"] == tilt.fingerprint


@pytest.mark.parametrize("sub_basin", [0, 1])
def test_annual_tilted_and_untilted_estimates_of_a_sub_basin_exceedance_agree(kernels, tilt, sub_basin):
    # Arrange: two independent annual runs (different seeds) of each design.
    def estimate(design, seed):
        recipe = generate_sst_fixed_quota(design, kernels.catalog, kernels, grid=GRID, events_per_stratum=1500,
                                          master_seed=seed, weight_scope="fixed-quota-annual",
                                          below_threshold="zero-event")
        depth = _sub_basin_depths(recipe, kernels, sub_basin)
        weight = np.asarray(recipe.events()["weight"])
        strata = np.asarray(recipe.events()["stratum_id"])
        return depth, weight, strata

    plain = estimate(_design(), 11)
    tilted = estimate(_design(pattern_tilt=tilt), 12)
    level = float(np.quantile(plain[0], 0.97))

    def annual(depth, weight, strata):
        # The stratified estimate and its standard error (within-stratum variance of the weighted indicator).
        value = float(np.sum(weight * (depth > level)))
        variance = 0.0
        for s in np.unique(strata):
            terms = (weight * (depth > level))[strata == s]
            variance += terms.size * terms.var(ddof=1)
        return value, math.sqrt(variance)

    # Act
    (a, sa), (b, sb) = annual(*plain), annual(*tilted)
    # Assert
    assert abs(a - b) <= 4.0 * math.hypot(sa, sb)


def test_poisson_years_carry_the_conditional_ratio_in_the_event_likelihood(kernels, tilt):
    # Arrange / Act
    recipe = generate_sst_poisson_years(_design(pattern_tilt=tilt), kernels.catalog, kernels, grid=GRID, years=400,
                                        master_seed=7, below_threshold="zero-event")
    plain = generate_sst_poisson_years(_design(), kernels.catalog, kernels, grid=GRID, years=400, master_seed=7,
                                       below_threshold="zero-event")
    events, base = recipe.events(), plain.events()
    # Assert: the same magnitudes; the log weight adds the conditional log ratio, the raw weight its exponent.
    assert np.array_equal(np.asarray(events["target"]), np.asarray(base["target"]))
    raw = np.asarray(events["raw_weight"])
    assert np.allclose(np.asarray(events["log_weight"]), np.asarray(base["log_weight"]) + np.log(raw), atol=1e-12)
    assert recipe.manifest.configuration["design"]["pattern_tilt"]["fingerprint"] == tilt.fingerprint


def test_a_tilt_over_another_pair_law_of_the_same_size_is_refused(kernels, table, tilt):
    # Arrange: the same number of items, another nominal law
    nominal = np.asarray(table.nominal_probabilities)
    shifted = nominal * np.linspace(1.0, 2.0, nominal.size)
    foreign = SiteMixture.build(shifted, {"basin": np.asarray(table.depths)}, defensive=0.2)
    # Act / Assert
    with pytest.raises(ValueError, match="nominal"):
        generate_sst_fixed_quota(_design(pattern_tilt=foreign), kernels.catalog, kernels, grid=GRID,
                                 events_per_stratum=10, master_seed=5, weight_scope="fixed-quota-annual",
                                 below_threshold="zero-event")


def test_rebuilding_a_tilted_design_refuses_a_tilt_that_is_not_a_mixture(tilt):
    # Act / Assert
    with pytest.raises(TypeError, match="SiteMixture"):
        ParametricTranspositionDesign.from_dict(_design(pattern_tilt=tilt).to_dict(), pattern_tilt=np.ones(3))
