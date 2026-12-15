"""Rainfall parents: interpretation, support, rate binding and their XML texts."""

from __future__ import annotations

import math
import re
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.catalog.catalog import StormCatalog
from pynumerics.distributions import (CompetingRisks, GeneralizedExtremeValue, Gumbel, Mixture, Normal, Uniform,
                                      create_distribution, from_xml)
from stochastics.sampling.parent import (INTERPRETATIONS, RainfallEventParent, RainfallParentDefinition,
                                        resolve_arrival_rate)
from transposition.test_depth_table import make_kernels


def _catalog() -> StormCatalog:
    """The depth-table fixture's two-storm catalog (declared rate 2)."""
    return make_kernels().catalog


def _record_count(catalog: StormCatalog) -> StormCatalog:
    """The same storms with a record-count rate over 40 years (operative rate 1/10 + 1/20)."""
    return StormCatalog(catalog.grid, catalog.storms, 40.0, 3.0, 1.0)


def test_rate_binding_annual_and_pot_use_the_operative_catalog_rate() -> None:
    catalog = _catalog()
    definition = RainfallParentDefinition.annual_gev(100, 10, 0.1, 24, "mm")
    parent = definition.resolve(catalog)
    pot = RainfallParentDefinition.pot_gpd(parent.threshold, parent.scale, parent.shape, 2, 24, "mm").resolve(catalog)
    assert parent.arrival_rate == catalog.operative_arrival_rate
    assert pot.quantile(0.99) == pytest.approx(parent.quantile(0.99), abs=1e-12)
    assert parent.no_event_probability == math.exp(-2)
    with pytest.raises(RuntimeError, match="reference rate differs"):
        RainfallParentDefinition.pot_gpd(10, 2, 0, 3, 24, "mm").resolve(catalog)
    with pytest.raises(RuntimeError, match="nonnegative threshold"):
        RainfallParentDefinition.annual_gev(0, 10, 0, 24, "mm").resolve(catalog)
    record_count = _record_count(catalog)
    assert definition.resolve(record_count).arrival_rate == pytest.approx(0.15, abs=1e-15)
    assert definition.resolve(record_count).arrival_rate != record_count.arrival_rate
    calibrated = record_count.with_arrival_rate(3, "calibrated")
    assert definition.resolve(calibrated).arrival_rate == 3
    assert parent.catalog_fingerprint != definition.resolve(calibrated).catalog_fingerprint


def test_generic_annual_parent_snapshots_and_round_trips() -> None:
    catalog = _catalog()
    original = Normal(100, 10)
    definition = RainfallParentDefinition.annual_distribution(original, 24, "mm")
    saved = definition.to_dict()
    # The definition holds a frozen copy: changing the caller's distribution does not reach it.
    original.mean = -100.0
    assert definition.distribution.mean == 100.0
    with pytest.raises(AttributeError):
        definition.distribution.mean = -100.0
    restored = RainfallParentDefinition.from_dict(saved).clone().resolve(catalog)
    assert definition.interpretation == "annual_distribution" and not restored.is_generalized_pareto
    assert restored.threshold > 0
    assert definition.resolve(catalog).threshold > 0
    assert restored.quantile(0.9) == pytest.approx(float(Normal(100, 10).inverse_cdf(math.exp(-2 * 0.1))), abs=1e-12)
    assert restored.survival(restored.quantile(0.9)) == pytest.approx(0.1, abs=1e-12)
    with pytest.raises(NotImplementedError, match="probability endpoint"):
        restored.quantile_from_survival(1e-30)
    assert math.isnan(restored.scale) and math.isnan(restored.shape)
    assert RainfallParentDefinition.annual_distribution(GeneralizedExtremeValue(10, 2, 0.1), 24, "mm").interpretation \
        == "annual_gev"


@pytest.mark.parametrize("shape", [-0.2, -1e-12, 0.0, 1e-12, 0.2])
def test_quantiles_and_support_respect_threshold_and_no_event_atom(shape: float) -> None:
    catalog = _catalog()
    parent = RainfallParentDefinition.pot_gpd(10, 2, shape, 2, 24, "mm").resolve(catalog)
    for survival in (1.0, 0.5, 0.01, 1e-10):
        depth = parent.quantile_from_survival(survival)
        assert parent.survival(depth) == pytest.approx(survival, abs=1e-12)
    assert parent.quantile(0) == 10
    assert parent.annual_cdf(5) == math.exp(-2)
    assert parent.annual_cdf(-1) == 0
    assert parent.clone().quantile(0.7) == parent.quantile(0.7)
    with pytest.raises(ValueError, match="probability"):
        parent.quantile(1)
    if shape < 0:
        assert parent.survival(parent.upper_endpoint) == 0
    else:
        assert parent.upper_endpoint == math.inf
    np.testing.assert_array_equal(parent.quantile_rows([1.0, 0.5]), [parent.quantile(0), parent.quantile(0.5)])


@pytest.mark.parametrize("definition", [
    RainfallParentDefinition.pot_gpd(10, 2, -0.2, 2, 24, "mm"), RainfallParentDefinition.pot_gpd(10, 2, 0.0, 2, 24, "mm"),
    RainfallParentDefinition.pot_gpd(10, 2, 0.15, 2, 24, "mm"), RainfallParentDefinition.annual_gev(100, 10, 0.1, 24, "mm"),
    RainfallParentDefinition.annual_distribution(Normal(100, 10), 24, "mm")], ids=["gpd-", "gpd0", "gpd+", "gev", "normal"])
def test_quantile_rows_are_bitwise_the_scalar_quantiles(definition: RainfallParentDefinition) -> None:
    # Arrange: survivals across (0, 1], small ones included (the compensated Expm1 below |x| = 1e-4)
    parent = definition.resolve(_catalog())
    rng = np.random.default_rng(13)
    survivals = np.concatenate([[1.0, 0.5], rng.uniform(1e-6, 1.0, 500), 10.0 ** rng.uniform(-9, -1, 500)])
    # Act
    rows = parent.quantile_rows(survivals)
    # Assert
    expected = np.array([parent.quantile_from_survival(s) for s in survivals.tolist()])
    assert rows.view(np.int64).tolist() == expected.view(np.int64).tolist()


def test_quantile_rows_keep_the_scalar_refusals_in_order() -> None:
    parent = RainfallParentDefinition.pot_gpd(10, 2, 0.1, 2, 24, "mm").resolve(_catalog())
    assert parent.quantile_rows([]).shape == (0,)
    with pytest.raises(ValueError, match="survival"):
        parent.quantile_rows([0.5, 0.0, 0.2])
    generic = RainfallParentDefinition.annual_distribution(Normal(100, 10), 24, "mm").resolve(_catalog())
    with pytest.raises(NotImplementedError, match="probability endpoint"):
        generic.quantile_rows([0.5, 1e-30])


def test_negative_pot_threshold_is_refused() -> None:
    with pytest.raises(ValueError, match="POT input"):
        RainfallParentDefinition.pot_gpd(-1, 2, 0, 2, 24, "mm")


@pytest.mark.parametrize("rate", [0.2, 2.0, 30.0])
@pytest.mark.parametrize("units", [1.0, 25.4])
@pytest.mark.parametrize("shape", [-0.2, -1e-12, 0.0, 1e-12, 0.2])
def test_annual_gev_event_mapping_matches_the_closed_form(rate: float, units: float, shape: float) -> None:
    # RainfallEventParentVerification: the annual GEV recovered above the threshold, both signs, near zero, units.
    grid = make_grid(0, 0, 1, 1, 1, 1, "TEST")
    storm = make_storm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 24, datetime(2000, 1, 1), 0, 0, 1, 10)
    catalog = make_catalog(grid, [storm], 10, 24, 24, arrival_rate=rate, arrival_rate_source="user_specified")
    parent = RainfallParentDefinition.annual_gev(100 * units, 10 * units, shape, 24, "declared-unit").resolve(catalog)
    for survival in (1.0, 0.5, 0.01, 1e-8, 1e-20):
        logarithm = -math.log(rate * survival)
        if abs(shape) < 1e-6:
            standardized = (logarithm + shape * logarithm * logarithm / 2
                            + shape * shape * math.pow(logarithm, 3) / 6)
        else:
            standardized = (math.pow(rate * survival, -shape) - 1) / shape
        expected = units * (100 + 10 * standardized)
        assert parent.quantile_from_survival(survival) == pytest.approx(expected, rel=2e-12, abs=0)
        if survival >= 0.01:
            assert parent.annual_cdf(expected) == pytest.approx(math.exp(-rate * survival), rel=0, abs=3e-13)
    assert parent.shape == shape, "Tiny shapes must not be collapsed by the event adapter."
    assert parent.annual_cdf(parent.threshold / 2) == math.exp(-rate)


def test_multiset_rates_follow_record_counts_only() -> None:
    catalog = _catalog()
    counted = _record_count(catalog)
    assert resolve_arrival_rate(counted, [2, 0]) == pytest.approx(0.2, abs=1e-15)
    assert resolve_arrival_rate(counted, [1, 1]) == counted.operative_arrival_rate
    assert resolve_arrival_rate(catalog, [2, 5]) == catalog.operative_arrival_rate
    annual = RainfallParentDefinition.annual_gev(20, 2, 0, 1.5, "mm")
    resolved = annual.resolve(counted, [2, 0])
    assert resolved.arrival_rate == pytest.approx(0.2, abs=1e-15)
    assert resolved.clone().arrival_rate == resolved.arrival_rate
    with pytest.raises(RuntimeError, match="reference rate"):
        RainfallParentDefinition.pot_gpd(10, 2, 0, 0.15, 1.5, "mm").resolve(counted, [2, 0])
    for bad in ([0, 0], [1], [1, -1]):
        with pytest.raises(ValueError, match="multiplicities"):
            resolve_arrival_rate(counted, bad)


def test_construction_validates_parameters_interpretation_duration_and_units() -> None:
    with pytest.raises(ValueError, match="interpretation must be valid"):
        RainfallParentDefinition.annual_gev(10, -1, 0, 24, "mm")
    with pytest.raises(ValueError, match="interpretation must be valid"):
        RainfallParentDefinition(Gumbel(10, 2), "pot_gpd", 24, "mm", 2)
    with pytest.raises(ValueError, match="critical_duration_hours"):
        RainfallParentDefinition.annual_gev(10, 2, 0, 0, "mm")
    with pytest.raises(ValueError, match="whitespace"):
        RainfallParentDefinition.annual_gev(10, 2, 0, 24, "  ")
    with pytest.raises(TypeError):
        RainfallParentDefinition(None, "annual_gev", 24, "mm")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _catalog_parent = RainfallParentDefinition.annual_gev(10, 2, 0, 24, "mm")
        _catalog_parent.resolve(None)  # type: ignore[arg-type]
    assert INTERPRETATIONS == ("annual_gev", "pot_gpd", "annual_distribution")


def test_xml_texts_are_pinned() -> None:
    # The XML texts: CRLF and two-space indent formatted, the attributes in a fixed order, the reference rate last,
    # G17 numbers, kappa = -shape.
    pot = RainfallParentDefinition.pot_gpd(10.0, 2.0, 0.1, 2.0, 1.5, "mm")
    assert pot.to_xml() == ('<RainfallParentDefinition Version="1" Interpretation="PotGpd" CriticalDurationHours="1.5" '
                            'DepthUnits="mm" ReferenceArrivalRate="2">\r\n  <Distribution Type="GeneralizedPareto" '
                            'Xi="10" Alpha="2" Kappa="-0.10000000000000001" />\r\n</RainfallParentDefinition>')
    assert pot.to_xml(formatted=False) == pot.to_xml().replace("\r\n  ", "").replace("\r\n", "")
    gev = RainfallParentDefinition.annual_gev(10.0, 2.0, 0.0, 1.5, "m&m<")
    assert gev.to_xml() == ('<RainfallParentDefinition Version="1" Interpretation="AnnualGev" CriticalDurationHours='
                            '"1.5" DepthUnits="m&amp;m&lt;">\r\n  <Distribution Type="GeneralizedExtremeValue" Xi="10" '
                            'Alpha="2" Kappa="-0" />\r\n</RainfallParentDefinition>')
    gumbel = RainfallParentDefinition.annual_distribution(Gumbel(100.0, 10.0), 24.0, "declared-unit")
    assert gumbel.to_xml() == ('<RainfallParentDefinition Version="1" Interpretation="AnnualDistribution" '
                               'CriticalDurationHours="24" DepthUnits="declared-unit">\r\n  <Distribution Type="Gumbel" '
                               'Xi="100" Alpha="10" />\r\n</RainfallParentDefinition>')


@pytest.mark.parametrize("definition", [
    RainfallParentDefinition.annual_gev(20.0, 2.0, 0.1, 6.0, "mm"),
    RainfallParentDefinition.pot_gpd(10.0, 2.0, -0.2, 2.0, 6.0, "in"),
    RainfallParentDefinition.annual_distribution(Normal(100.0, 10.0), 6.0, "mm"),
])
def test_dictionary_round_trip_preserves_the_definition(definition: RainfallParentDefinition) -> None:
    restored = RainfallParentDefinition.from_dict(definition.to_dict())
    assert restored.to_xml() == definition.to_xml()
    assert restored.distribution == definition.distribution
    with pytest.raises(ValueError, match="version"):
        RainfallParentDefinition.from_dict({**definition.to_dict(), "version": 2})
    with pytest.raises(ValueError, match="distribution is missing"):
        RainfallParentDefinition.from_dict({**definition.to_dict(), "distribution": None})


KAPPA_FOUR = (0.8334 * 3.34, 0.2598 * 3.34, -0.0807, -0.0490)
"""A fitted 72-hour annual Kappa 4 (xi, alpha, kappa, h) in inches, negative at ``exp(-23.08)``."""


def _rate_catalog(rate: float) -> StormCatalog:
    """A one-storm catalog at a declared rate."""
    grid = make_grid(0, 0, 1, 1, 1, 1, "TEST")
    storm = make_storm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 24, datetime(2000, 1, 1), 0, 0, 1, 10)
    return make_catalog(grid, [storm], 10, 72, 24, arrival_rate=rate, arrival_rate_source="user_specified")


def test_generic_annual_parent_with_a_negative_floor_quantile_resolves_at_zero_at_its_own_rate() -> None:
    # Arrange: G^-1(exp(-lambda)) < 0 for the Kappa 4 at lambda 23.08
    law = create_distribution("KappaFour", list(KAPPA_FOUR))
    assert float(law.inverse_cdf(math.exp(-23.08))) < 0.0
    rate = -float(law.log_cdf(0.0))
    # Act
    parent = RainfallParentDefinition.annual_distribution(law, 72.0, "in").resolve(_rate_catalog(23.08))
    # Assert: threshold zero at the rate of positive annual depths, lambda0 = -ln G(0), with no-event mass G(0)
    assert parent.threshold == 0.0 and not parent.is_generalized_pareto
    assert parent.arrival_rate == rate and rate < 23.08
    assert parent.no_event_probability == pytest.approx(float(law.cdf(0.0)), rel=1e-12)
    assert parent.upper_endpoint == math.inf
    assert parent.survival(-1e-9) == 1.0 and parent.survival(0.0) == 1.0
    assert parent.annual_cdf(3.0) == pytest.approx(float(law.cdf(3.0)), rel=1e-12)
    survival = -math.log(0.5) / rate
    assert parent.quantile_from_survival(survival) == pytest.approx(float(law.inverse_cdf(0.5)), rel=1e-12)
    for s in (0.5, 0.9, 0.99, 1.0):
        depth = parent.quantile_from_survival(s)
        assert math.isfinite(depth) and depth >= 0.0, s
        assert depth == pytest.approx(max(0.0, float(law.inverse_cdf(math.exp(-rate * s)))), rel=1e-12, abs=1e-12)
    np.testing.assert_array_equal(parent.quantile_rows([0.5, 0.9, 0.99, 1.0]),
                                  [parent.quantile_from_survival(s) for s in (0.5, 0.9, 0.99, 1.0)])
    assert parent.clone().threshold == 0.0 and parent.clone().arrival_rate == rate


def test_generic_annual_parent_with_a_nonnegative_floor_keeps_the_catalog_rate() -> None:
    # Arrange: a Gumbel whose quantile at exp(-2) is positive
    definition = RainfallParentDefinition.annual_distribution(Gumbel(100, 10), 24, "mm")
    # Act
    parent = definition.resolve(_rate_catalog(2.0))
    # Assert
    assert parent.arrival_rate == 2.0 and parent.threshold == float(Gumbel(100, 10).inverse_cdf(math.exp(-2.0)))


KAPPA_FOUR_PIN = [0.6737610107250434, 2.0586433895231715, 4.1551844846101, 9.620106627334826, 17.537199999548772]
"""The Kappa 4 parent's event quantiles at survivals 0.5, 0.1, 0.01, 1e-4 and 1e-6 (recorded on Windows)."""


def test_regression_pin_kappa_four_parent() -> None:
    # Regression pin of the zero-threshold Kappa 4 parent at its own rate -ln G(0).
    law = create_distribution("KappaFour", list(KAPPA_FOUR))
    parent = RainfallParentDefinition.annual_distribution(law, 72.0, "in").resolve(_rate_catalog(23.08))
    depths = [parent.quantile_from_survival(s) for s in (0.5, 0.1, 0.01, 1e-4, 1e-6)]
    np.testing.assert_allclose(depths, KAPPA_FOUR_PIN, rtol=1e-12, atol=0)
    assert parent.arrival_rate == 22.464728386486794 and parent.no_event_probability == math.exp(-22.464728386486794)


@pytest.mark.parametrize(("threshold", "scale", "shape", "annual"), [
    (math.nan, 2.0, 0.1, None), (10.0, 0.0, 0.1, None), (10.0, -1.0, 0.1, None), (10.0, math.nan, 0.1, None),
    (10.0, 2.0, math.nan, None), (-1.0, 2.0, 0.1, None),
    (math.nan, math.nan, math.nan, Normal(100, 10)), (-0.5, math.nan, math.nan, Normal(100, 10)),
    (0.0, math.nan, math.nan, Uniform(-10.0, -1.0)), (5.0, math.nan, math.nan, Uniform(1.0, 5.0)),
], ids=["nan-threshold", "zero-scale", "negative-scale", "nan-scale", "nan-shape", "negative-threshold",
        "generic-nan", "generic-negative", "generic-upper-below", "generic-upper-at"])
def test_invalid_resolved_supports_are_still_refused(threshold: float, scale: float, shape: float,
                                                     annual: Normal | Uniform | None) -> None:
    definition = RainfallParentDefinition.annual_gev(100, 10, 0.1, 24, "mm")
    with pytest.raises(RuntimeError, match="nonnegative threshold"):
        RainfallEventParent(definition, _catalog(), threshold, scale, shape, annual)


def test_generic_upper_support_at_or_below_zero_is_refused_on_resolve() -> None:
    with pytest.raises(RuntimeError, match="nonnegative threshold"):
        RainfallParentDefinition.annual_distribution(Uniform(-10.0, -1.0), 24, "mm").resolve(_catalog())
    with pytest.raises(RuntimeError, match="nonnegative threshold"):
        RainfallParentDefinition.annual_gev(0, 10, 0, 24, "mm").resolve(_catalog())


def _seasonal_maximum(minimum: bool = False) -> CompetingRisks:
    """The maximum of two annual GEVs, the annual law of a two-season parent."""
    law = CompetingRisks([GeneralizedExtremeValue(10.0, 2.0, -0.1), GeneralizedExtremeValue(12.0, 3.0, 0.05)])
    law.minimum_of_random_variables = minimum
    return law


def test_competing_risks_parent_writes_the_numerics_element() -> None:
    # Arrange
    law = _seasonal_maximum()

    # Act
    definition = RainfallParentDefinition.annual_distribution(law, 72.0, "in")

    # Assert: the Distribution child is CompetingRisks.ToXElement byte for byte, nested in the definition
    assert definition.interpretation == "annual_distribution"
    # Numerics writes the platform newline; the definition writes CRLF on every platform.
    nested = "\r\n".join("  " + line for line in law.to_xml().splitlines())
    assert definition.to_xml() == ('<RainfallParentDefinition Version="1" Interpretation="AnnualDistribution" '
                                   'CriticalDurationHours="72" DepthUnits="in">\r\n' + nested
                                   + "\r\n</RainfallParentDefinition>")
    assert definition.to_xml(formatted=False) == re.sub(r"\r\n *", "", definition.to_xml())
    restored = from_xml(definition.to_xml().split("\r\n", 1)[1].rsplit("\r\n", 1)[0])
    assert isinstance(restored, CompetingRisks) and restored.minimum_of_random_variables is False
    assert float(restored.inverse_cdf(0.99)) == float(law.inverse_cdf(0.99))


@pytest.mark.parametrize("minimum", [False, True])
def test_competing_risks_parent_round_trips_through_its_record(minimum: bool) -> None:
    # Arrange
    law = _seasonal_maximum(minimum)
    law.prng_seed = 7
    definition = RainfallParentDefinition.annual_distribution(law, 72.0, "in")

    # Act
    record = definition.to_dict()
    restored = RainfallParentDefinition.from_dict(record)

    # Assert
    assert record["distribution"]["family"] == "CompetingRisks"
    assert [c["family"] for c in record["distribution"]["components"]] == ["GeneralizedExtremeValue"] * 2
    assert record["distribution"]["minimum_of_random_variables"] is minimum
    assert restored.to_xml() == definition.to_xml()
    assert restored.to_dict() == record
    assert float(restored.distribution.cdf(15.0)) == float(law.cdf(15.0))


def test_nested_competing_risks_round_trip() -> None:
    # Arrange: a composite component writes the Components child Numerics reads back
    outer = CompetingRisks([_seasonal_maximum(), GeneralizedExtremeValue(11.0, 1.0, 0.0)])
    outer.minimum_of_random_variables = False
    definition = RainfallParentDefinition.annual_distribution(outer, 24.0, "mm")

    # Act
    restored = RainfallParentDefinition.from_dict(definition.to_dict())

    # Assert
    assert "<Components>" in definition.to_xml()
    assert restored.to_xml() == definition.to_xml()


def test_composites_without_a_definition_form_are_refused() -> None:
    correlated = _seasonal_maximum()
    correlated.dependency = "PerfectlyPositive"
    assert RainfallParentDefinition.annual_distribution(correlated, 24.0, "mm").to_dict()["distribution"][
        "dependency"] == "PerfectlyPositive"
    correlated.dependency = "CorrelationMatrix"
    with pytest.raises(ValueError, match="correlation matrix"):
        RainfallParentDefinition.annual_distribution(correlated, 24.0, "mm")
    mixture = Mixture([0.5, 0.5], [Normal(100.0, 10.0), Normal(110.0, 10.0)])
    with pytest.raises(ValueError, match="no Numerics XML form"):
        RainfallParentDefinition.annual_distribution(mixture, 24.0, "mm")
    with pytest.raises(ValueError, match="components"):
        RainfallParentDefinition.from_dict({**RainfallParentDefinition.annual_distribution(
            _seasonal_maximum(), 24.0, "mm").to_dict(), "distribution": {"family": "CompetingRisks"}})


class _NanFloorLaw:
    """An annual law whose quantile at the floor probability is NaN (every other member is the wrapped law's)."""

    def __init__(self, law: object) -> None:
        self._law = law

    def inverse_cdf(self, probability: float) -> float:
        return math.nan

    def __getattr__(self, name: str) -> object:
        return getattr(self._law, name)


def test_generic_annual_parent_with_a_nan_floor_quantile_is_refused() -> None:
    # Arrange: a generic annual law whose quantile at exp(-lambda) is NaN, not negative
    definition = RainfallParentDefinition.annual_distribution(Normal(100, 10), 24, "mm")
    definition._distribution = _NanFloorLaw(definition._distribution)
    # Act / Assert: the support refusal, never the negative-floor branch at threshold zero
    with pytest.raises(RuntimeError, match="finite nonnegative threshold"):
        definition.resolve(_rate_catalog(2.0))
