"""Monte Carlo standard errors of parametric parent strata (``StratifiedAnnual(weighted_errors=True)``).

Under a pattern-depth tilt each row of a parent stratum carries the stratum's quadrature weight times its own pattern
likelihood ratio, so the stratum's rows weigh unequally and the binomial form does not apply. The stratified
estimator's variance is then the sum over strata of each stratum's sample variance of ``w_i 1(v_i > x)``; the level
at an AEP takes the curve's one-standard-error interval inverted through the curve. Over 200 independent replicates
of a synthetic annual-strata run, the mean reported standard error of each AEP and each level lies within 10 % of the
replicates' standard deviation.
"""

from __future__ import annotations

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.postprocess import measures, survival
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.survival import TotalProbabilityAssembler
from stochastics.postprocess.table import EventTable
from stochastics.recipe import EventStatus, GridDeclaration
from stochastics.recipe.parametric import parametric_rainfall_curves
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
"""The model grid of the synthetic catalog."""

AEPS = (0.5, 0.3, 0.15)
"""The AEPs checked."""

REPLICATES = 200
"""The independent replicates of the brute-force check."""


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels."""
    return parametric_kernels()


def _design() -> ParametricTranspositionDesign:
    """An annual GEV parent in four strata, patterns proposed with a depth tilt."""
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    magnitude = MagnitudeStratification(min_aep=0.05, max_aep=0.9, number_of_bins=4, scale="uniform",
                                        rule="uniform_in_probability")
    return ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), magnitude=magnitude, pattern_depth_exponent=1.0, pattern_pairing="rank-band")


def _levels() -> list[float]:
    """The parent's annual quantiles at ``AEPS``."""
    gev = _design().parent_definition.distribution
    return [float(gev.inverse_cdf(1.0 - a)) for a in AEPS]


def _curve(kernels, seed: int):
    """One replicate: the basin curve of the annual strata, with the level standard errors."""
    recipe = generate_sst_fixed_quota(_design(), kernels.catalog, kernels, grid=GRID, events_per_stratum=40,
                                      master_seed=seed, weight_scope="fixed-quota-annual")
    events = recipe.events()
    routed = np.asarray(events["status"]) == EventStatus.ROUTE
    values = np.where(routed, np.asarray(events["basin_average_depth"], dtype=np.float64), np.nan)[:, None]
    m = recipe.manifest
    table = EventTable.from_arrays(values, np.asarray(events["weight"], dtype=np.float64), targets=("basin",),
                                   channel=np.where(routed, 0, 1).astype(np.int8),
                                   stratum_id=np.asarray(events["stratum_id"]), year_id=np.asarray(events["year_id"]),
                                   design=m.design, mode=m.mode, weight_scope=m.weight_scope,
                                   normalization=m.normalization, synthetic_years=m.counts.synthetic_years)
    result = assemble(table, measures.StratifiedAnnual(weighted_errors=True), levels=_levels(), aeps=AEPS)
    level_errors = survival.level_standard_errors_at(result.realizations[0][0].prepared, result.aeps, weighted=True)
    return result, level_errors


@pytest.fixture(scope="module")
def replicates(kernels):
    """The AEP and level estimates and their reported standard errors over the replicates."""
    rows = [_curve(kernels, seed) for seed in range(1, REPLICATES + 1)]
    return {"aep": np.array([r.aep_at_level[0] for r, _ in rows]),
            "aep_se": np.array([r.standard_error[0] for r, _ in rows]),
            "level": np.array([r.level_at_aep[0] for r, _ in rows]),
            "level_se": np.array([e for _, e in rows])}


def test_the_weighted_rows_have_unequal_weights_within_a_stratum(kernels):
    # Act
    events = generate_sst_fixed_quota(_design(), kernels.catalog, kernels, grid=GRID, events_per_stratum=40,
                                      master_seed=1, weight_scope="fixed-quota-annual").events()

    # Assert: the tilt makes the binomial form inapplicable
    weights, strata = np.asarray(events["weight"]), np.asarray(events["stratum_id"])
    assert any(np.ptp(weights[strata == s]) > 0.0 for s in np.unique(strata))


def test_the_aep_standard_error_matches_the_replicate_spread(replicates):
    # Act
    reported = replicates["aep_se"].mean(axis=0)
    spread = replicates["aep"].std(axis=0, ddof=1)

    # Assert
    assert np.all(np.isfinite(reported)) and np.all(reported > 0.0)
    np.testing.assert_allclose(reported, spread, rtol=0.10)


def test_the_level_standard_error_matches_the_replicate_spread(replicates):
    # Act
    reported = replicates["level_se"].mean(axis=0)
    spread = replicates["level"].std(axis=0, ddof=1)

    # Assert
    assert np.all(np.isfinite(reported)) and np.all(reported > 0.0)
    np.testing.assert_allclose(reported, spread, rtol=0.10)


def test_the_weighted_form_is_the_binomial_form_for_equal_weights():
    # Arrange: two strata of equal-weight rows
    rng = np.random.default_rng(5)
    assembler = TotalProbabilityAssembler()
    for stratum, (mass, rows) in enumerate(((0.7, 30), (0.3, 20))):
        assembler.add_events(rng.gamma(2.0, 1.0, rows).tolist(), mass / rows, stratum)
    levels = [0.5, 1.5, 3.0, 6.0]

    # Act / Assert
    np.testing.assert_allclose(assembler.compute_standard_errors(levels, weighted=True),
                               assembler.compute_standard_errors(levels), rtol=1e-12)


def test_the_parametric_check_reports_finite_errors_under_a_tilt(kernels):
    # Act
    curves = parametric_rainfall_curves(_design(), kernels.catalog, kernels, grid=GRID, scope="annual",
                                        master_seed=3, events_per_stratum=20, levels=_levels(), aeps=AEPS)

    # Assert
    assert np.all(np.isfinite(curves.standard_error)) and np.all(curves.standard_error > 0.0)
    assert curves.level_standard_error.shape == (3, len(AEPS))
    assert np.all(np.isfinite(curves.level_standard_error[0]))
    assert curves.curves.provenance["standard_errors"] == "stratum-sample-variance"
