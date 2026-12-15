"""Seasonal selection weights normalized over the mass above a threshold leave the rate above it unchanged.

``StormCatalog.with_selection_weights`` normalizes the weights so that ``sum a s = sum a`` and keeps a counted rate,
which keeps the storm rate but moves the rate of basin depths above a threshold ``u``. ``rate_above_threshold`` re-rates
a counted or stated rate to ``lambda' = lambda sum a s_u / sum a`` with ``s_u`` normalized so that
``sum a s_u S(u) = sum a S(u)``: the seasonal law then moves only the timing, and the counted rate of pair depths above
``u``, ``Lambda_D(u) = lambda sum_{D > u} p``, is the same under the exposure law and the seasonal law.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels, rebind
from stochastics.catalog.seasonal import rate_above_threshold
from stochastics.transposition.depth_table import TranspositionDepthTable

THRESHOLD = 1.0
"""The threshold ``u`` of the identity, in the catalog's depth units."""


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels (a counted rate, two storms a year)."""
    return parametric_kernels()


@pytest.fixture(scope="module")
def table(kernels):
    """The pair table of the unweighted catalog."""
    return TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS)


def _seasonal(catalog):
    """The catalog with a strong one-harmonic seasonal weight of each storm's day of year."""
    weights = [math.exp(1.5 * math.cos(2.0 * math.pi * s.storm_date.timetuple().tm_yday / 365.0))
               for s in catalog.storms]
    return catalog.with_selection_weights(weights, source="test: one harmonic")


def _counted_rate_above(kernels, catalog) -> float:
    """``Lambda_D(u) = lambda sum_{D > u} p`` of a catalog, read from its own pair table."""
    bound = rebind(kernels, catalog)
    return catalog.operative_arrival_rate * TranspositionDepthTable.create(bound, CRITICAL_DURATION_HOURS).survival(
        THRESHOLD, "strict")


def test_the_rate_above_the_threshold_is_the_same_under_the_exposure_and_seasonal_laws(kernels, table):
    # Arrange
    catalog = kernels.catalog
    weighted = _seasonal(catalog)
    assert catalog.arrival_rate_source == "record_count"

    # Act
    rated = rate_above_threshold(weighted, table, THRESHOLD)

    # Assert: the seasonal law alone moves the rate above u; the re-rated one does not
    exposure = _counted_rate_above(kernels, catalog)
    assert abs(_counted_rate_above(kernels, weighted) / exposure - 1.0) > 1e-3
    assert _counted_rate_above(kernels, rated) == pytest.approx(exposure, rel=1e-12)
    assert np.array_equal(rated.selection_probabilities, weighted.selection_probabilities)


def test_the_new_rate_is_lambda_times_sum_a_s_over_sum_a_with_s_normalized_above_u(kernels, table):
    # Arrange
    weighted = _seasonal(kernels.catalog)
    a = np.array([1.0 / s.exposure_years for s in weighted.storms])
    s = np.asarray(weighted.selection_weights)
    storms, depths = np.asarray(table.storm_indices), np.asarray(table.depths)
    counts = np.bincount(storms, minlength=a.size)
    above = np.bincount(storms[depths > THRESHOLD], minlength=a.size) / counts
    s_u = s * math.fsum(a * above) / math.fsum(a * s * above)

    # Act
    rated = rate_above_threshold(weighted, table, THRESHOLD)

    # Assert
    assert math.fsum(a * s_u * above) == pytest.approx(math.fsum(a * above), rel=1e-12)
    expected = weighted.operative_arrival_rate * math.fsum(a * s_u) / math.fsum(a)
    assert rated.operative_arrival_rate == pytest.approx(expected, rel=1e-12)
    assert rated.arrival_rate_source == "user_specified"


def test_an_unweighted_or_calibrated_catalog_is_returned_unchanged(kernels, table):
    catalog = kernels.catalog
    assert rate_above_threshold(catalog, table, THRESHOLD) is catalog
    calibrated = _seasonal(catalog).with_arrival_rate(1.7, "calibrated")
    assert rate_above_threshold(calibrated, table, THRESHOLD) is calibrated


def test_the_table_and_threshold_are_checked(kernels, table):
    weighted = _seasonal(kernels.catalog)
    with pytest.raises(ValueError, match="storms"):
        rate_above_threshold(weighted, TranspositionDepthTable.create(parametric_kernels(storms=20),
                                                                      CRITICAL_DURATION_HOURS), THRESHOLD)
    with pytest.raises(ValueError, match="above the threshold"):
        rate_above_threshold(weighted, table, 1e9)
    with pytest.raises(ValueError, match="threshold"):
        rate_above_threshold(weighted, table, math.nan)


def test_the_study_option_names_the_threshold_and_defaults_to_the_target_depth():
    from stochastics.recipe.options import SstOptions
    default = SstOptions.from_dict({})
    assert default.storm_sampling.rate_threshold_in == default.storm_sampling.target_depth_in == 2.0
    assert "normalize_above_in" not in default.storm_sampling.to_dict()
    stated = SstOptions.from_dict({"storm_sampling": {"normalize_above_in": 1.5}})
    assert stated.storm_sampling.rate_threshold_in == 1.5
    rows = {row.key: row for row in stated.describe()}
    assert rows["storm_sampling.normalize_above_in"].value == "1.5 in"
    assert not rows["storm_sampling.normalize_above_in"].default
    with pytest.raises(ValueError, match="seasonal weights"):
        SstOptions.from_dict({"storm_sampling": {"law": "non-seasonal", "normalize_above_in": 1.5}})
