"""Annual-maximum parents in Poisson synthetic years (``generate_sst_poisson_years``).

An annual-maximum law ``G`` (here a four-parameter kappa) runs as Poisson years through its event law at the catalog's
rate ``lambda``: the event survival ``s(x) = -ln G(x) / lambda`` above the event threshold ``u = max(0, G^-1(e^-lambda))``,
so the largest event of a year follows ``G`` exactly. Every event of a year is routed. The year maxima recover ``G``
within three binomial standard errors from AEP 0.5 to 1e-3, agree in law with the annual-strata run of the same parent,
and the study options select the layout for a ``user`` annual parent.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pynumerics.distributions import KappaFour

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.recipe import EventStatus, GridDeclaration
from stochastics.recipe.options import SstOptions
from stochastics.recipe.parametric import parametric_rainfall_curves
from stochastics.recipe.sst import generate_sst_poisson_years
from stochastics.recipe.study import resolve_parent
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
"""The model grid of the synthetic catalog."""

KAPPA = (2.0, 0.6, -0.1, 0.2)
"""The kappa's location, scale, shape and second shape in Numerics' order (Hosking's sign: a heavy upper tail)."""

AEPS = (0.5, 0.2, 0.1, 0.02, 0.01, 0.005, 0.001)
"""The annual exceedance probabilities checked."""

YEARS = 40000
"""The Poisson synthetic years."""


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels (declared rate two storms a year)."""
    return parametric_kernels()


def _definition() -> RainfallParentDefinition:
    """The kappa as an annual-maximum parent at the critical duration."""
    return RainfallParentDefinition.annual_distribution(KappaFour(*KAPPA), CRITICAL_DURATION_HOURS, "mm")


def _levels() -> list[float]:
    """The kappa's annual quantiles at ``AEPS``."""
    kappa = KappaFour(*KAPPA)
    return [float(kappa.inverse_cdf(1.0 - a)) for a in AEPS]


@pytest.fixture(scope="module")
def poisson(kernels):
    """The kappa's Poisson years."""
    design = ParametricTranspositionDesign(_definition(), "mm", (0.5, 1.0), pattern_pairing="rank-band")
    return parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="poisson", master_seed=29,
                                      years=YEARS, levels=_levels(), aeps=AEPS)


def test_the_annual_law_resolves_to_its_event_law_at_the_catalog_rate(kernels):
    # Arrange
    rate = kernels.catalog.operative_arrival_rate
    kappa = KappaFour(*KAPPA)

    # Act
    event = _definition().resolve(kernels.catalog)

    # Assert: u = G^-1(e^-lambda) and s(x) = -ln G(x) / lambda, so exp(-lambda s(x)) = G(x) above u
    assert event.arrival_rate == rate and not event.is_generalized_pareto
    assert event.threshold == pytest.approx(float(kappa.inverse_cdf(math.exp(-rate))), rel=1e-12)
    for x in _levels():
        assert event.survival(x) == pytest.approx(-math.log(float(kappa.cdf(x))) / rate, rel=1e-12)
        assert event.annual_cdf(x) == pytest.approx(float(kappa.cdf(x)), rel=1e-12)


def test_poisson_year_maxima_of_an_annual_kappa_recover_it(poisson):
    # Act
    aep, se = poisson.aep_at_level[0], poisson.standard_error[0]

    # Assert: the binomial standard error of the fraction of years whose largest event exceeds the level (the
    # post-processor's sample form divides by n - 1)
    assert poisson.recipe.manifest.counts.synthetic_years == YEARS
    expected = np.sqrt(np.array(AEPS) * (1.0 - np.array(AEPS)) / YEARS)
    np.testing.assert_allclose(se, np.sqrt(aep * (1.0 - aep) / (YEARS - 1)), rtol=1e-12)
    assert np.all(np.abs(aep - np.array(AEPS)) <= 3.0 * expected), (aep, expected)


def test_every_event_of_a_year_is_routed_and_none_lies_below_the_threshold(poisson, kernels):
    # Arrange
    events = poisson.recipe.events()
    event = _definition().resolve(kernels.catalog)

    # Act
    years = np.asarray(events["year_id"])
    per_year = np.bincount(years, minlength=YEARS)

    # Assert: the annual parent resolves at the catalog's own rate, so no catalog event is added below u
    assert np.all(np.asarray(events["status"]) == EventStatus.ROUTE)
    assert np.all(np.asarray(events["stratum_id"]) >= 0)
    assert poisson.recipe.manifest.configuration["below_threshold_events"]["rate"] == 0.0
    assert np.all(np.asarray(events["target"]) >= event.threshold)
    rate = kernels.catalog.operative_arrival_rate
    assert abs(per_year.mean() - rate) <= 5.0 * math.sqrt(rate / YEARS)
    assert abs(np.mean(per_year == 0) - math.exp(-rate)) <= 5.0 * math.sqrt(math.exp(-rate) / YEARS)
    assert int((per_year > 1).sum()) > 0


def test_poisson_years_equal_the_annual_strata_in_law(poisson, kernels):
    # Arrange
    magnitude = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=20, scale="uniform",
                                        rule="uniform_in_probability")
    design = ParametricTranspositionDesign(_definition(), "mm", (0.5, 1.0), magnitude=magnitude, pattern_pairing="rank-band")

    # Act
    annual = parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="annual", master_seed=31,
                                        events_per_stratum=400, levels=_levels(), aeps=AEPS)

    # Assert: the two layouts estimate one annual curve
    difference = annual.aep_at_level[0] - poisson.aep_at_level[0]
    combined = np.hypot(annual.standard_error[0], poisson.standard_error[0])
    assert np.all(combined > 0.0)
    assert np.all(np.abs(difference) <= 3.0 * combined), (difference, combined)


def test_the_study_options_select_poisson_years_for_a_user_annual_parent(kernels):
    # Arrange
    options = SstOptions.from_dict({
        "critical_duration_hours": CRITICAL_DURATION_HOURS,
        "parent": {"kind": "user", "user": {"form": "annual", "family": "KappaFour", "parameters": list(KAPPA)}},
        "sampling": {"design": "parametric", "scope": "poisson", "count": 200}})

    # Act
    parent = resolve_parent(options, catalog=kernels.catalog, domain=None, depth_units="mm")
    design = ParametricTranspositionDesign(parent.definition, "mm", (0.5, 1.0), pattern_pairing="rank-band")
    recipe = generate_sst_poisson_years(design, kernels.catalog, kernels, grid=GRID, years=options.sampling.count,
                                        master_seed=3, below_threshold=options.parent.below_threshold)

    # Assert
    assert options.sampling.scope == "poisson" and parent.definition.interpretation == "annual_distribution"
    assert parent.event.threshold == pytest.approx(_definition().resolve(kernels.catalog).threshold, rel=1e-15)
    m = recipe.manifest
    assert (m.design, m.weight_scope, m.counts.synthetic_years) == ("sst-parametric", "iid-event", 200)
    assert m.configuration["design"] == design.to_dict()


NEGATIVE_FLOOR_KAPPA = (0.0, 0.6, -0.1, 0.2)
"""A kappa whose quantile at ``e^-2`` (the catalog's rate) is negative: ``G(0) = 0.32768``."""


def _negative_floor_definition() -> RainfallParentDefinition:
    """The negative-floor kappa as an annual-maximum parent at the critical duration."""
    return RainfallParentDefinition.annual_distribution(KappaFour(*NEGATIVE_FLOOR_KAPPA), CRITICAL_DURATION_HOURS,
                                                        "mm")


def _negative_floor_levels() -> list[float]:
    """The negative-floor kappa's annual quantiles at ``AEPS``."""
    kappa = KappaFour(*NEGATIVE_FLOOR_KAPPA)
    return [float(kappa.inverse_cdf(1.0 - a)) for a in AEPS]


@pytest.fixture(scope="module")
def negative_floor(kernels):
    """The negative-floor kappa's Poisson years."""
    design = ParametricTranspositionDesign(_negative_floor_definition(), "mm", (0.5, 1.0), pattern_pairing="rank-band")
    return parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="poisson", master_seed=37,
                                      years=YEARS, levels=_negative_floor_levels(), aeps=AEPS)


def test_a_negative_floor_annual_law_resolves_at_zero_at_the_rate_of_positive_depths(kernels):
    # Arrange
    kappa = KappaFour(*NEGATIVE_FLOOR_KAPPA)
    assert float(kappa.inverse_cdf(math.exp(-kernels.catalog.operative_arrival_rate))) < 0.0

    # Act
    event = _negative_floor_definition().resolve(kernels.catalog)

    # Assert: u = 0 and lambda0 = -ln G(0), so exp(-lambda0 s(x)) = G(x) for x >= 0
    rate = -float(kappa.log_cdf(0.0))
    assert event.threshold == 0.0 and event.arrival_rate == rate
    assert event.survival(0.0) == 1.0
    for x in _negative_floor_levels():
        assert event.annual_cdf(x) == pytest.approx(float(kappa.cdf(x)), rel=1e-12)


def test_poisson_year_maxima_of_a_negative_floor_kappa_recover_it(negative_floor, kernels):
    # Arrange
    rate = -float(KappaFour(*NEGATIVE_FLOOR_KAPPA).log_cdf(0.0))
    events = negative_floor.recipe.events()
    per_year = np.bincount(np.asarray(events["year_id"]), minlength=YEARS)

    # Act
    aep = negative_floor.aep_at_level[0]

    # Assert: the years hold Poisson(lambda0) events, every target is a nonnegative depth, and the year maxima
    # follow G within three binomial standard errors
    expected = np.sqrt(np.array(AEPS) * (1.0 - np.array(AEPS)) / YEARS)
    assert np.all(np.abs(aep - np.array(AEPS)) <= 3.0 * expected), (aep, expected)
    assert np.all(np.asarray(events["target"]) >= 0.0)
    assert negative_floor.recipe.manifest.configuration["poisson_years"]["arrival_rate"] == rate
    assert abs(per_year.mean() - rate) <= 5.0 * math.sqrt(rate / YEARS)


def test_negative_floor_poisson_years_equal_the_annual_strata_in_law(negative_floor, kernels):
    # Arrange
    magnitude = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=20, scale="uniform",
                                        rule="uniform_in_probability")
    design = ParametricTranspositionDesign(_negative_floor_definition(), "mm", (0.5, 1.0), magnitude=magnitude, pattern_pairing="rank-band")

    # Act
    annual = parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="annual", master_seed=41,
                                        events_per_stratum=400, levels=_negative_floor_levels(), aeps=AEPS)

    # Assert
    difference = annual.aep_at_level[0] - negative_floor.aep_at_level[0]
    combined = np.hypot(annual.standard_error[0], negative_floor.standard_error[0])
    assert np.all(np.abs(difference) <= 3.0 * combined), (difference, combined)
