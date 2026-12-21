"""``frequency.regional.regional_screening``: Hosking-Wallis regional statistics, the areal index and the bootstrap."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pynumerics.distributions import GeneralizedExtremeValue
from pynumerics.regional import RegionalData, RegionalGrowthCurve, RegionalHomogeneityTest

from stochastics.frequency.arf_table import ArealReductionFactor
from stochastics.frequency.areal import sampling_cells
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.regional import (
    BOOTSTRAP_STREAM,
    CANDIDATES,
    CONTRACT,
    CONTRACT_VERSION,
    AnnualMaxima,
    RegionalScreening,
    areal_index,
    regional_screening,
)
from stochastics.random import derive_seed
from stochastics.domain.grow import homogeneity
from stochastics.domain.grow.homogeneity import latent_correlation, regional_test, site_ratios
from stochastics.streams import resolve

WATERSHED = [(np.array([-97.30, -97.10, -97.10, -97.30]), np.array([32.70, 32.70, 32.90, 32.90]))]
"""A 0.2-degree square watershed (longitude, latitude), counter-clockwise."""


def _gev_tau3(kappa: float) -> float:
    """The L-skewness of a GEV of shape ``kappa`` (Numerics ``LinearMomentsFromParameters``)."""
    gev = GeneralizedExtremeValue(0.0, 1.0, kappa)
    return float(gev.linear_moments_from_parameters(gev.parameters)[2])


def _sites(l_cvs, *, years: int = 40, kappa: float = -0.1, seed: int = 7, days: int = 1,
           units: str = "mm") -> tuple[list[AnnualMaxima], dict[str, tuple[float, float]]]:
    """Sites drawn from GEV growth curves of shape ``kappa``, one L-CV each, around the watershed."""
    rng = np.random.default_rng(seed)
    t3 = _gev_tau3(kappa)
    sites, locations = [], {}
    for index, l_cv in enumerate(l_cvs):
        growth = RegionalGrowthCurve.from_ratios("GEV", float(l_cv), t3)
        mean = 50.0 + 2.0 * index
        values = mean * np.asarray(growth.growth_factors(rng.random(years)), dtype=np.float64)
        name = f"USC{index:08d}"
        sites.append(AnnualMaxima(site=name, years=np.arange(1960, 1960 + years, dtype=np.int64), values=values,
                                  skipped_years=np.empty(0, dtype=np.int64), days=days, units=units))
        angle = 2.0 * np.pi * index / len(l_cvs)
        locations[name] = (-97.2 + 0.3 * np.cos(angle), 32.8 + 0.3 * np.sin(angle))
    return sites, locations


def _screen(sites, locations, **options) -> RegionalScreening:
    settings = {"watershed": WATERSHED, "duration_days": 1, "simulations": 100, "realizations": 120,
                "master_seed": 2026, "locations": locations}
    settings.update(options)
    return regional_screening(sites, **settings)


@pytest.fixture(scope="module")
def planted() -> tuple[list[AnnualMaxima], dict[str, tuple[float, float]]]:
    """The homogeneous planted region: 15 sites, GEV(kappa = -0.1), L-CV 0.2, 40 years."""
    return _sites([0.2] * 15, seed=13)


@pytest.fixture(scope="module")
def planted_screening(planted) -> RegionalScreening:
    sites, locations = planted
    return _screen(sites, locations)


def test_regional_average_equals_numerics(planted, planted_screening) -> None:
    # Arrange
    sites, _ = planted
    reference = RegionalData.from_samples([site.values for site in sites], [site.site for site in sites])

    # Act
    average = planted_screening.regional_average

    # Assert: bit for bit the Numerics record-length-weighted average.
    assert np.array_equal(np.asarray(average), reference.regional_average())
    assert np.array_equal(np.asarray(planted_screening.discordancy), reference.discordancy())


def test_growth_curve_equals_numerics(planted, planted_screening) -> None:
    # Arrange
    sites, _ = planted
    data = RegionalData.from_samples([site.values for site in sites])
    reference = RegionalGrowthCurve(planted_screening.distribution, data)
    probabilities = np.array([0.5, 0.9, 0.99, 0.999])

    # Act
    factors = planted_screening.growth_factors(probabilities)

    # Assert
    assert np.array_equal(np.asarray(planted_screening.growth), reference.parameters)
    assert np.array_equal(factors, reference.growth_factors(probabilities))


def test_h3_independent_equals_numerics(planted) -> None:
    # Arrange
    sites, _ = planted
    samples = np.vstack([site.values for site in sites])
    ratios = site_ratios(samples)
    data = RegionalData([str(i) for i in range(len(sites))], ratios.n, ratios.l1, ratios.l_cv, ratios.t3, ratios.t4)
    reference = RegionalHomogeneityTest(data, 100, derive_seed(3, "region.homogeneity"))

    # Act
    test = regional_test(samples, simulations=100, correlated=False, seed=3)
    correlated = regional_test(samples, simulations=100, correlated=True, seed=3)

    # Assert
    assert (test.h1, test.h2, test.h3) == tuple(reference.heterogeneity)
    assert (test.v1, test.v2, test.v3) == tuple(reference.observed_dispersion)
    assert np.isfinite(correlated.h3) and correlated.v3 == pytest.approx(test.v3, rel=1e-12)
    accepted = [name for name in test.acceptable_distributions(1.64)]
    names = {"GeneralizedLogistic": "GLO", "GeneralizedExtremeValue": "GEV", "GeneralizedNormal": "GNO",
             "PearsonTypeIII": "PE3", "GeneralizedPareto": "GPA"}
    full = regional_test(samples, simulations=100, correlated=False, seed=3,
                         distributions=("GLO", "GEV", "GNO", "PE3", "GPA"))
    assert full.acceptable_distributions(1.64) == tuple(names[d] for d in reference.acceptable_distributions(1.64))
    assert set(accepted) <= set(full.acceptable_distributions(1.64))


def test_homogeneous_planted_region(planted_screening) -> None:
    # Act
    screening = planted_screening

    # Assert: on the fixed seed the region reads as not heterogeneous and the choice is the best acceptable fit.
    assert screening.test.h1 < 2.0
    assert not any(flag.startswith("heterogeneous") for flag in screening.flags)
    assert screening.distribution in screening.acceptable
    assert abs(screening.test.z[screening.distribution]) == min(abs(screening.test.z[d]) for d in screening.acceptable)
    assert isinstance(screening.curve, FrequencyCurve) and screening.curve.is_uncertain
    assert screening.curve.imported_ensemble.size == screening.realizations - screening.failed_realizations


def test_homogeneous_planted_regions_over_seeds() -> None:
    # Arrange: ten data seeds of the planted region (15 sites, 40 years), 100 simulated regions each.
    tests = []
    for seed in range(1, 11):
        sites, _ = _sites([0.2] * 15, seed=seed)
        tests.append(regional_test(np.vstack([site.values for site in sites]), simulations=100, seed=2026,
                                   distributions=CANDIDATES))

    # Act
    h1 = np.array([test.h1 for test in tests])
    gev_accepted = sum("GEV" in test.acceptable_distributions(1.64) for test in tests)

    # Assert: H has unit spread under the null, so the claim is about the seeds together.
    assert float(np.median(h1)) < 1.0
    assert int(np.count_nonzero(h1 < 1.0)) >= 7
    assert gev_accepted >= 8


def test_planted_growth_factor_over_seeds() -> None:
    # Arrange: the planted 1e-2 growth factor; ten data seeds of 20 sites by 60 years.
    truth = RegionalGrowthCurve.from_ratios("GEV", 0.2, _gev_tau3(-0.1)).growth_factors(0.99)
    errors = []

    # Act
    for seed in range(1, 11):
        sites, _ = _sites([0.2] * 20, years=60, seed=seed)
        data = RegionalData.from_samples([site.values for site in sites])
        errors.append(RegionalGrowthCurve("GEV", data).growth_factors(0.99) / truth - 1.0)

    # Assert
    assert abs(float(np.median(errors))) < 0.05
    assert float(np.median(np.abs(errors))) < 0.05


def test_unfittable_candidate_dropped_with_flag(planted, monkeypatch) -> None:
    # Arrange: make the GPA fit fail, as it does for regional ratios outside its range.
    sites, locations = planted
    real = homogeneity._fitted

    def failing(family, moments):
        if family == "GeneralizedPareto":
            raise ValueError("The GeneralizedPareto fitted to the L-moments has invalid parameters.")
        return real(family, moments)

    monkeypatch.setattr(homogeneity, "_fitted", failing)
    samples = np.vstack([site.values for site in sites])

    # Act
    screening = _screen(sites, locations, realizations=20)

    # Assert: the screening leaves GPA out; GROW's strict default still refuses; a named GPA is refused.
    assert "unfitted-distribution:GPA" in screening.flags
    assert "GPA" not in screening.test.z and "GPA" not in screening.acceptable
    assert screening.test.unfitted == ("GPA",)
    assert isinstance(screening.curve, FrequencyCurve)
    with pytest.raises(ValueError, match="invalid parameters"):
        regional_test(samples, simulations=20, seed=0, distributions=CANDIDATES)
    with pytest.raises(ValueError, match="distribution 'GPA'"):
        _screen(sites, locations, realizations=20, distribution="GPA")


def test_unfittable_candidate_dropped_on_the_independent_path() -> None:
    # Arrange: regional t3 near 0.99, where some candidates have no valid fit (Numerics reports NaN tau4).
    samples = np.random.default_rng(7).pareto(0.15, size=(6, 60)) + 1.0

    # Act
    test = regional_test(samples, simulations=20, correlated=False, seed=0, distributions=CANDIDATES,
                         on_unfitted="drop")

    # Assert
    assert test.unfitted and set(test.unfitted).isdisjoint(test.z)
    assert set(test.unfitted) | set(test.z) == set(CANDIDATES)
    with pytest.raises(ValueError, match="invalid parameters"):
        regional_test(samples, simulations=20, correlated=False, seed=0, distributions=CANDIDATES)
    with pytest.raises(ValueError, match="on_unfitted"):
        regional_test(samples, simulations=20, seed=0, on_unfitted="ignore")


def test_simulation_parent_is_the_simulated_parent(planted) -> None:
    sites, _ = planted
    samples = np.vstack([site.values for site in sites])

    test = regional_test(samples, simulations=20, seed=0)

    parent = test.simulation_parent()
    assert parent.type_name == "KappaFour" and tuple(parent.parameters) == test.kappa
    assert np.array_equal(test.correlation, latent_correlation(samples))


def test_idw_identical_sites_exact() -> None:
    # Arrange: equal site means anywhere around the watershed.
    cells = sampling_cells(WATERSHED, cell_size_degrees=0.05)
    longitude = np.array([-97.5, -97.0, -97.21, -96.8, -97.3])
    latitude = np.array([32.5, 33.1, 32.81, 32.7, 32.95])

    # Act
    index = areal_index(np.full(5, 61.7), longitude, latitude, cells)
    nearby = areal_index(np.array([10.0, 20.0, 30.0, 40.0, 50.0]), longitude, latitude, cells)

    # Assert: exactly that mean, and a weighted mean of unequal means stays inside their range.
    assert index == 61.7
    assert 10.0 < nearby < 50.0


def test_bootstrap_reproducible_and_centered(planted, planted_screening) -> None:
    # Arrange
    sites, locations = planted

    # Act
    again = _screen(sites, locations)
    rows = planted_screening.curve.imported_ensemble
    point = float(planted_screening.curve.parent_distribution.inverse_cdf(0.99))
    family = planted_screening.curve.parent_distribution
    quantiles = np.array([type(family)(*row).inverse_cdf(0.99) for row in rows.values])

    # Assert: the same seed gives identical rows; the replicates centre on the point estimate.
    assert np.array_equal(again.curve.imported_ensemble.values, rows.values)
    assert abs(float(np.median(quantiles)) / point - 1.0) < 0.05
    assert quantiles.std() > 0.0
    assert resolve(BOOTSTRAP_STREAM).status == "normative"
    assert planted_screening.index == pytest.approx(np.mean([site.values.mean() for site in sites]), rel=0.05)
    other = _screen(sites, locations, master_seed=2027)
    assert not np.array_equal(other.curve.imported_ensemble.values, rows.values)


def test_areal_reduction_applied_only_when_given(planted, planted_screening) -> None:
    sites, locations = planted

    reduced = _screen(sites, locations, areal_reduction=ArealReductionFactor(0.9), realizations=20)

    assert reduced.areal_reduction_factor == 0.9 and planted_screening.areal_reduction_factor is None
    assert reduced.index == planted_screening.index * 0.9
    assert reduced.curve.depth_basis.value == "BasinAverage" and planted_screening.curve.depth_basis.value == "Point"


def test_to_dict_contract(planted_screening) -> None:
    record = planted_screening.to_dict()

    assert (record["contract"], record["version"]) == (CONTRACT, CONTRACT_VERSION)
    assert CONTRACT == "stochastics.frequency.regional-screening" and CONTRACT_VERSION == "1.1"
    json.dumps(record, allow_nan=False)  # every non-finite value is written as null
    assert record["test"]["h3"] == planted_screening.test.h3
    assert record["distribution"] == planted_screening.distribution
    assert record["curve"]["contract"] == "stochastics.frequency.curve"


def test_fewer_than_five_sites_refused() -> None:
    sites, locations = _sites([0.2] * 4)
    with pytest.raises(ValueError, match="5 usable sites"):
        _screen(sites, locations)
    short, short_locations = _sites([0.2] * 6, years=9)
    with pytest.raises(ValueError, match="10 years"):
        _screen(short, short_locations)


def test_inputs_refused_with_named_errors(planted) -> None:
    sites, locations = planted
    inches = [AnnualMaxima(site.site, site.years, site.values, site.skipped_years, site.days, "in")
              for site in sites[:3]] + list(sites[3:])
    with pytest.raises(ValueError, match="units"):
        _screen(inches, locations)
    with pytest.raises(ValueError, match="duration_days"):
        _screen(sites, locations, duration_days=2)
    with pytest.raises(ValueError, match="distribution"):
        _screen(sites, locations, distribution="LP3")
    with pytest.raises(ValueError, match="discordant"):
        _screen(sites, locations, discordant="ignore")
    with pytest.raises(ValueError, match="locations"):
        _screen(sites, {key: value for key, value in list(locations.items())[1:]})
    with pytest.raises(TypeError, match="sites"):
        _screen([object()] * 6, locations)


def test_heterogeneous_flagged_not_refused() -> None:
    sites, locations = _sites(np.linspace(0.08, 0.40, 15), seed=11)

    screening = _screen(sites, locations, realizations=20)

    assert screening.test.h1 > 2.0
    assert "heterogeneous-H1>2" in screening.flags
    assert isinstance(screening.curve, FrequencyCurve)


def test_drop_discordant_recorded() -> None:
    # Arrange: one site with three times the regional L-CV and a heavier tail.
    sites, locations = _sites([0.2] * 15, seed=13)
    odd = sites[6]
    values = odd.values.mean() + 3.0 * (odd.values - odd.values.mean())
    values = np.where(values > 1.0, values, 1.0)
    sites[6] = AnnualMaxima(odd.site, odd.years, values, odd.skipped_years, odd.days, odd.units)

    # Act
    flagged = _screen(sites, locations, realizations=20)
    dropped = _screen(sites, locations, realizations=20, discordant="drop")

    # Assert
    assert odd.site in flagged.discordant and "discordant:" + ",".join(flagged.discordant) in flagged.flags
    assert odd.site in [site.site for site in flagged.sites] and flagged.dropped == ()
    assert odd.site in dropped.dropped and dropped.dropped == flagged.discordant
    assert odd.site not in [site.site for site in dropped.sites]
    assert len(dropped.sites) == 15 - len(dropped.dropped)
    assert "dropped-discordant:" + ",".join(dropped.dropped) in dropped.flags
    assert dropped.to_dict()["dropped"] == list(dropped.dropped)


@pytest.mark.parametrize("days", [[0, 1, 20], [0, 0, 1], [2, 1, 0]])
def test_screening_windows_require_consecutive_calendar_days(days):
    from stochastics.frequency.regional import annual_maxima_peak_months

    with pytest.raises(ValueError, match="consecutive"):
        annual_maxima_peak_months([1, 10, 20], np.datetime64("2001-01-01") + days, min_peak_years=1,
                                  good_year_days=3)
