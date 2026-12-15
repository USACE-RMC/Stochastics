"""``StormCatalog``: rate provenance, exposure aggregates, the validation matrix, fingerprints, clone, truncation.

Covers the module's behaviour, and adds
the builders' argument checks and the IEEE division and rainfall-identity rules.
"""

from __future__ import annotations

import math
import struct
from datetime import datetime

import numpy as np
import pytest

from stochastics._dotnet import ARRIVAL_RATE_SOURCE_NAMES
from stochastics.catalog.catalog import (
    ARRIVAL_RATE_SOURCES,
    DEFAULT_RATE_COHERENCE_WARNING_TOLERANCE,
    DEFAULT_RESIDENT_MEMORY_WARNING_BYTES,
    StormCatalog,
    make_catalog,
    make_grid,
    make_storm,
    truncate_to_top,
)
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import Grid

FIXTURE_FINGERPRINT = "74b611c39e4217f36e2d419b891bf8743d69c8df9bc93bb654b14749f40a08ed"
"""The pinned fixture fingerprint, shared with the blob tests."""


def make_test_grid() -> Grid:
    """The shared 3 by 4 test grid."""
    return Grid(10.0, 20.0, 4.0, 4.0, 3, 4, "EPSG:5070")


def storm(date: datetime, depth: float, exposure_years: float) -> CatalogStorm:
    """A small valid storm with a ramp block: 2 steps over a 2 by 3 footprint at grid origin (0, 1)."""
    block = (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3))
    return CatalogStorm(block, 0, 1, 1.0, date, 2, 3, depth, exposure_years)


def fixture_catalog() -> StormCatalog:
    """The two-storm interop fixture catalog whose fingerprint is pinned."""
    one = CatalogStorm((0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3)), 0, 1, 1.0, datetime(2015, 12, 7),
                       2, 3, 15.91, 45.915)
    two = CatalogStorm(np.array([[[1.5, 2.5]]], dtype=np.float32), 1, 0, 1.0, datetime(2016, 1, 2), 0, 0, 3.5, 45.915)
    return StormCatalog(make_test_grid(), [one, two], 45.915, 72.0, 24.0)


# -- constructor ---------------------------------------------------------------------------------

def test_validate_nonuniform_occurrence_is_an_error() -> None:
    grid = make_test_grid()
    occurrence = np.ones(grid.cell_count)
    occurrence[0] = 9.0
    catalog = StormCatalog(grid, [storm(datetime(2000, 1, 1), 1, 10)], 10, 2, 24, nominal_occurrence=occurrence)
    valid, messages = catalog.validate()
    assert not valid
    assert any("nonuniform" in message.lower() for message in messages)


def test_truncate_to_top_unequal_exposure_preserves_retained_intensity() -> None:
    catalog = StormCatalog(make_test_grid(), [storm(datetime(2000, 1, 1), 1, 10), storm(datetime(2001, 1, 1), 3, 20)],
                           10, 2, 24, arrival_rate=6, arrival_rate_source="calibrated")
    retained = catalog.truncate_to_top(1)
    assert retained.arrival_rate == pytest.approx(2.0, abs=1e-14)
    assert retained.operative_arrival_rate == pytest.approx(2.0, abs=1e-14)
    assert catalog.truncate_to_top(2).arrival_rate == catalog.arrival_rate
    record_count = StormCatalog(catalog.grid, catalog.storms, 10, 2, 24)
    assert record_count.operative_arrival_rate == pytest.approx(0.15, abs=1e-15)


def test_constructor_bad_arguments_raise() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000, 1, 1), 2.0, 40.0)]
    with pytest.raises(TypeError, match="grid"):
        StormCatalog(None, storms, 40.0, 72.0, 24.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="storm list"):
        StormCatalog(grid, None, 40.0, 72.0, 24.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="index 0"):
        StormCatalog(grid, [None], 40.0, 72.0, 24.0)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="record_count"):
        StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=None, arrival_rate_source="calibrated")
    with pytest.raises(ValueError, match="calibrated"):
        StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=5.0, arrival_rate_source="record_count")
    with pytest.raises(ValueError, match="arrival_rate_source"):
        StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=5.0, arrival_rate_source="bogus")
    with pytest.raises(TypeError, match="record_years"):
        StormCatalog(grid, storms, "40", 72.0, 24.0)  # type: ignore[arg-type]


def test_constructor_arrival_rate_defaults() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000 + i, 1, 1), 2.0 + i, 40.0) for i in range(3)]
    by_count = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    calibrated = StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=11.25, arrival_rate_source="calibrated")
    assert by_count.arrival_rate == 3.0 / 40.0
    assert by_count.arrival_rate_source == "record_count"
    assert calibrated.arrival_rate == 11.25
    assert calibrated.arrival_rate_source == "calibrated"


def test_constructor_exposure_aggregates_exact() -> None:
    grid = make_test_grid()
    uniform = StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 40.0), storm(datetime(2001, 1, 1), 3.0, 40.0)],
                           40.0, 72.0, 24.0)
    mixed = StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 40.0), storm(datetime(2001, 1, 1), 3.0, 160.0)],
                         40.0, 72.0, 24.0)
    assert uniform.has_uniform_exposure
    assert uniform.exposure_sum == 1.0 / 40.0 + 1.0 / 40.0
    assert uniform.rate_coherence_delta == 0.0
    assert not mixed.has_uniform_exposure
    sigma = 1.0 / 40.0 + 1.0 / 160.0
    assert mixed.exposure_sum == sigma
    assert mixed.rate_coherence_delta == pytest.approx(abs(2.0 / 40.0 - sigma) / (2.0 / 40.0), abs=1e-15)
    assert uniform.resident_memory_estimate_bytes == 96


def test_settings_defaults_and_resident_size_counts_the_dense_grids() -> None:
    grid = make_test_grid()
    catalog = StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 40.0)], 40.0, 72.0, 24.0,
                           nominal_occurrence=np.ones((3, 4)), climatology_adjustment=np.ones(12))
    assert catalog.rate_coherence_warning_tolerance == DEFAULT_RATE_COHERENCE_WARNING_TOLERANCE == 0.05
    assert catalog.resident_memory_warning_bytes == DEFAULT_RESIDENT_MEMORY_WARNING_BYTES == 16 * 1024**3
    assert catalog.resident_memory_estimate_bytes == 48 + 8 * 12 + 8 * 12
    assert catalog.nominal_occurrence.shape == (12,) and not catalog.nominal_occurrence.flags.writeable
    with pytest.raises(ValueError, match="rows, cols"):
        StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 40.0)], 40.0, 72.0, 24.0,
                     nominal_occurrence=np.ones((3, 3)))
    with pytest.raises(ValueError, match="1-D flat or 2-D"):
        StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 40.0)], 40.0, 72.0, 24.0,
                     climatology_adjustment=np.ones((1, 3, 4)))


def test_divisions_follow_ieee_rules() -> None:
    grid = make_test_grid()
    zero_years = StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 0.0)], 0.0, 72.0, 24.0)
    assert zero_years.arrival_rate == math.inf
    assert zero_years.exposure_sum == math.inf
    assert math.isnan(zero_years.rate_coherence_delta)
    empty = StormCatalog(grid, [], 0.0, 72.0, 24.0)
    assert math.isnan(empty.arrival_rate) and empty.exposure_sum == 0.0 and empty.has_uniform_exposure
    nan_exposure = StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, math.nan)], 40.0, 72.0, 24.0)
    assert not nan_exposure.has_uniform_exposure


# -- validation ----------------------------------------------------------------------------------

def test_validate_clean_catalog_has_no_messages() -> None:
    storms = [storm(datetime(2000, month, 1), 2.0 + month, 0.25) for month in (1, 2, 3)]
    assert StormCatalog(make_test_grid(), storms, 0.25, 72.0, 24.0).validate() == (True, [])


def test_validate_error_matrix() -> None:
    grid = make_test_grid()
    one = [storm(datetime(2000, 1, 1), 2.0, 40.0)]
    empty = StormCatalog(grid, [], 40.0, 72.0, 24.0)
    outside = StormCatalog(grid, [CatalogStorm(np.zeros((2, 2, 3), dtype=np.float32), 2, 2, 1.0, datetime(2000, 1, 1),
                                               0, 0, 1.0, 40.0)], 40.0, 72.0, 24.0)
    nan_storm = StormCatalog(grid, [CatalogStorm(np.array([[[math.nan]]], dtype=np.float32), 0, 0, 1.0,
                                                 datetime(2000, 1, 1), 0, 0, 1.0, 40.0)], 40.0, 72.0, 24.0)
    bad_years = StormCatalog(grid, one, 0.0, 72.0, 24.0)
    bad_rate = StormCatalog(grid, one, 40.0, 72.0, 24.0, arrival_rate=-1.0, arrival_rate_source="user_specified")
    bad_duration = StormCatalog(grid, one, 40.0, 0.0, 24.0)
    bad_separation = StormCatalog(grid, one, 40.0, 72.0, -1.0)
    assert not empty.validate()[0]
    valid, messages = outside.validate()
    assert not valid and "footprint outside the grid" in messages[0]
    assert messages[0] == ("Error: Storm 0 (2000-01-01) has a footprint outside the grid (origin (2, 2), extent "
                           "2×3 on a 3×4 grid).")
    valid, messages = nan_storm.validate()
    assert not valid and messages[0].startswith("Storm 0 (2000-01-01): Error: ")
    for catalog in (bad_years, bad_rate, bad_duration, bad_separation):
        assert not catalog.validate()[0]


def test_validate_reports_the_grid() -> None:
    catalog = StormCatalog(Grid(0.0, 0.0, 0.0, 1.0, 1, 1, ""), [storm(datetime(2000, 1, 1), 2.0, 0.1)], 0.1, 72.0, 24.0)
    valid, messages = catalog.validate()
    assert not valid
    assert messages[:2] == ["Error: The cell width and height must be positive finite values.",
                            "Error: The CRS token must be non-empty so bound geometries can assert token identity."]


def test_validate_optional_grid_errors() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000, 1, 1), 2.0, 0.1)]
    full = np.ones(grid.cell_count)
    negative = full.copy()
    negative[3] = -0.5
    wrong_length = StormCatalog(grid, storms, 0.1, 72.0, 24.0, nominal_occurrence=np.zeros(5))
    bad_entry = StormCatalog(grid, storms, 0.1, 72.0, 24.0, nominal_occurrence=negative)
    massless = StormCatalog(grid, storms, 0.1, 72.0, 24.0, nominal_occurrence=np.zeros(grid.cell_count))
    bad_climatology = StormCatalog(grid, storms, 0.1, 72.0, 24.0, climatology_adjustment=negative)
    clean = StormCatalog(grid, storms, 0.1, 72.0, 24.0, nominal_occurrence=full, climatology_adjustment=full)
    valid, messages = wrong_length.validate()
    assert not valid and messages[0] == "Error: The nominal-occurrence grid length (5) must equal the grid cell count (12)."
    valid, messages = bad_entry.validate()
    assert not valid and messages[0] == ("Error: The nominal-occurrence grid contains an invalid value (-0.5) at flat "
                                         "index 3; entries must be finite and non-negative.")
    valid, messages = massless.validate()
    assert not valid and "no positive mass" in messages[0]
    assert not bad_climatology.validate()[0]
    assert clean.validate()[0]


def test_validate_warning_matrix() -> None:
    grid = make_test_grid()
    undersized = StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 40.0)], 40.0, 72.0, 24.0)
    out_of_order = StormCatalog(grid, [storm(datetime(2001, 1, 1), 2.0, 0.2), storm(datetime(2000, 1, 1), 3.0, 0.2)],
                                0.2, 72.0, 24.0)
    mixed = [storm(datetime(2000, 1, 1), 2.0, 0.2), storm(datetime(2000, 2, 1), 3.0, 400.0)]
    incoherent = StormCatalog(grid, mixed, 0.2, 72.0, 24.0, arrival_rate=10.0, arrival_rate_source="user_specified")
    calibrated = StormCatalog(grid, mixed, 0.2, 72.0, 24.0, arrival_rate=10.0, arrival_rate_source="calibrated")
    over_memory = StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 0.1)], 0.1, 72.0, 24.0,
                               resident_memory_warning_bytes=10)
    valid, messages = undersized.validate()
    assert valid and messages == ["Warning: The catalog holds 1 storms over 40 record years, below the m ≥ 10"
                                  "·n sizing guidance; the low-AEP end of the frequency curve will be "
                                  "catalog-limited."]
    valid, messages = out_of_order.validate()
    assert valid and any("monotone" in message for message in messages)
    valid, messages = incoherent.validate()
    assert valid and any("rate-coherence" in message for message in messages)
    assert not any("rate-coherence" in message for message in calibrated.validate()[1])
    valid, messages = over_memory.validate()
    assert valid and messages == ["Warning: The catalog resident-size estimate (0 GiB) exceeds the 0 GiB threshold; "
                                  "blocks are shared read-only across workers (one copy per process), but confirm the "
                                  "host has headroom."]


# -- fingerprints --------------------------------------------------------------------------------

def test_content_fingerprint_fixture_pin() -> None:
    first, second = fixture_catalog(), fixture_catalog()
    assert len(first.content_fingerprint) == 64
    assert set(first.content_fingerprint) <= set("0123456789abcdef")
    assert first.content_fingerprint == second.content_fingerprint == FIXTURE_FINGERPRINT


def test_content_fingerprint_sensitivity() -> None:
    grid = make_test_grid()

    def variant(last: float) -> CatalogStorm:
        block = (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3))
        block[1, 1, 2] = last
        return CatalogStorm(block, 0, 1, 1.0, datetime(2015, 12, 7), 2, 3, 15.91, 45.915)

    flipped = struct.unpack("<f", struct.pack("<i", struct.unpack("<i", struct.pack("<f", 2.75))[0] ^ 1))[0]
    baseline = StormCatalog(grid, [variant(2.75)], 45.915, 72.0, 24.0)
    others = [
        StormCatalog(grid, [variant(flipped)], 45.915, 72.0, 24.0),
        StormCatalog(grid, [variant(2.75)], 45.916, 72.0, 24.0),
        StormCatalog(grid, [variant(2.75)], 45.915, 72.0, 24.0, arrival_rate=30.0, arrival_rate_source="calibrated"),
        StormCatalog(grid, [variant(2.75)], 45.915, 72.0, 24.0, climatology_adjustment=np.ones(grid.cell_count)),
        StormCatalog(Grid(10.0, 20.0, 4.0, 4.0, 3, 4, "EPSG:5071"), [variant(2.75)], 45.915, 72.0, 24.0),
    ]
    for other in others:
        assert other.content_fingerprint != baseline.content_fingerprint


def test_content_fingerprint_excludes_validation_settings() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000, 1, 1), 2.0, 40.0)]
    defaults = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    custom = StormCatalog(grid, storms, 40.0, 72.0, 24.0, rate_coherence_warning_tolerance=0.5,
                          resident_memory_warning_bytes=10)
    assert defaults.content_fingerprint == custom.content_fingerprint


def test_rainfall_fingerprint_ignores_the_probability_model_only() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000, 1, 1), 2.0, 40.0)]
    base = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    same_rainfall = [
        StormCatalog(grid, storms, 41.0, 72.0, 24.0),
        StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=3.0, arrival_rate_source="calibrated"),
        StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 80.0)], 40.0, 72.0, 24.0),
        StormCatalog(grid, storms, 40.0, 72.0, 24.0, nominal_occurrence=np.ones(12)),
    ]
    for other in same_rainfall:
        assert other.rainfall_fingerprint == base.rainfall_fingerprint
        assert other.content_fingerprint != base.content_fingerprint
    other_rainfall = [
        StormCatalog(grid, storms, 40.0, 48.0, 24.0),
        StormCatalog(grid, storms, 40.0, 72.0, 24.0, climatology_adjustment=np.ones(12)),
        StormCatalog(grid, [storm(datetime(2000, 1, 2), 2.0, 40.0)], 40.0, 72.0, 24.0),
    ]
    for other in other_rainfall:
        assert other.rainfall_fingerprint != base.rainfall_fingerprint
    assert base.rainfall_fingerprint != base.content_fingerprint


# -- clone ---------------------------------------------------------------------------------------

def test_clone_shares_everything_by_reference() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000, 1, 1), 2.0, 40.0), storm(datetime(2001, 1, 1), 3.0, 40.0)]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0, climatology_adjustment=np.ones(grid.cell_count))
    clone = catalog.clone()
    assert clone is not catalog
    assert clone.grid is catalog.grid
    assert clone.storms[0] is catalog.storms[0] and clone.storms[1] is catalog.storms[1]
    assert clone.storms[0].block is catalog.storms[0].block
    assert clone.climatology_adjustment is catalog.climatology_adjustment
    assert clone.content_fingerprint is catalog.content_fingerprint
    assert clone.arrival_rate == catalog.arrival_rate and clone.exposure_sum == catalog.exposure_sum
    assert clone.rainfall_fingerprint is catalog.rainfall_fingerprint


# -- truncation ----------------------------------------------------------------------------------

def test_truncate_to_top_selection_and_sharing() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000 + i, 1, 1), depth, 40.0) for i, depth in enumerate([3.0, 9.0, 5.0, 9.0, 1.0])]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    truncated = catalog.truncate_to_top(3)
    assert len(truncated.storms) == 3
    assert truncated.storms[0] is catalog.storms[1]
    assert truncated.storms[1] is catalog.storms[2]
    assert truncated.storms[2] is catalog.storms[3]
    assert truncated.storms[0].block is catalog.storms[1].block
    assert truncated.grid is catalog.grid
    for bad in (0, 6):
        with pytest.raises(ValueError, match=r"\[1, 5\]"):
            catalog.truncate_to_top(bad)
    with pytest.raises(TypeError):
        catalog.truncate_to_top(2.0)  # type: ignore[arg-type]
    assert truncate_to_top(catalog, 3).content_fingerprint == truncated.content_fingerprint
    with pytest.raises(TypeError, match="StormCatalog"):
        truncate_to_top(object(), 1)  # type: ignore[arg-type]


def test_truncate_to_top_rate_rescale_and_aggregates() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000, 1, 1), 3.0, 40.0), storm(datetime(2001, 1, 1), 9.0, 160.0),
              storm(datetime(2002, 1, 1), 5.0, 40.0), storm(datetime(2003, 1, 1), 8.0, 40.0)]
    by_count = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    calibrated = StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=12.5, arrival_rate_source="calibrated")
    by_count_sub = by_count.truncate_to_top(2)
    calibrated_sub = calibrated.truncate_to_top(2)
    assert by_count_sub.arrival_rate == 2.0 / 40.0
    assert by_count_sub.arrival_rate_source == "record_count"
    assert calibrated_sub.arrival_rate == pytest.approx(12.5 * (5.0 / 13.0), abs=1e-14)
    assert calibrated_sub.arrival_rate_source == "calibrated"
    assert by_count_sub.exposure_sum == 1.0 / 160.0 + 1.0 / 40.0
    assert not by_count_sub.has_uniform_exposure


def test_truncate_to_top_exceedance_rate_invariance() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000 + i, 1, 1), i + 1.0, 40.0) for i in range(8)]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=9.75, arrival_rate_source="calibrated")
    truncated = catalog.truncate_to_top(3)
    for level in (6.0, 6.5, 7.0, 7.5, 8.0):
        parent_count = sum(s.source_basin_average_depth > level for s in catalog.storms)
        sub_count = sum(s.source_basin_average_depth > level for s in truncated.storms)
        assert parent_count == sub_count, level
        parent_rate = catalog.arrival_rate * parent_count / len(catalog.storms)
        sub_rate = truncated.arrival_rate * sub_count / len(truncated.storms)
        assert sub_rate == pytest.approx(parent_rate, abs=abs(parent_rate) * 1e-12), level


def test_truncate_to_top_fingerprint_contract() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000, 1, 1), 3.0, 40.0), storm(datetime(2001, 1, 1), 9.0, 40.0),
              storm(datetime(2002, 1, 1), 5.0, 40.0)]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=12.5, arrival_rate_source="calibrated")
    truncated = catalog.truncate_to_top(2)
    independent = StormCatalog(grid, [storms[1], storms[2]], 40.0, 72.0, 24.0, arrival_rate=12.5 * (2.0 / 3.0),
                               arrival_rate_source="calibrated")
    full = catalog.truncate_to_top(3)
    assert truncated.content_fingerprint != catalog.content_fingerprint
    assert independent.content_fingerprint == truncated.content_fingerprint
    assert full.content_fingerprint == catalog.content_fingerprint


def test_truncate_to_top_orders_nan_depths_last() -> None:
    grid = make_test_grid()
    storms = [storm(datetime(2000 + i, 1, 1), depth, 40.0) for i, depth in enumerate([math.nan, 1.0, -0.0, 0.0])]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    kept = catalog.truncate_to_top(3).storms
    assert [s is catalog.storms[i] for i, s in zip((1, 2, 3), kept)] == [True, True, True]


def test_with_arrival_rate_shares_storms_and_refreshes_fingerprint() -> None:
    catalog = fixture_catalog()
    calibrated = catalog.with_arrival_rate(7.25, "calibrated")
    assert calibrated.arrival_rate == 7.25
    assert calibrated.arrival_rate_source == "calibrated"
    assert calibrated.storms[0] is catalog.storms[0]
    assert calibrated.grid is catalog.grid
    assert calibrated.exposure_sum == catalog.exposure_sum
    assert calibrated.content_fingerprint != catalog.content_fingerprint
    independent = StormCatalog(catalog.grid, list(catalog.storms), catalog.record_years, catalog.duration_hours,
                               catalog.time_separation_hours, arrival_rate=7.25, arrival_rate_source="calibrated")
    assert independent.content_fingerprint == calibrated.content_fingerprint
    assert calibrated.rainfall_fingerprint == catalog.rainfall_fingerprint
    with pytest.raises(ValueError, match="calibrated"):
        catalog.with_arrival_rate(5.0, "record_count")


# -- builders ------------------------------------------------------------------------------------

def test_builders_make_the_fixture_catalog() -> None:
    grid = make_grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs_token="EPSG:5070")
    assert grid == make_test_grid()
    one = make_storm((0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3)), footprint_row=0, footprint_column=1,
                     step_hours=1.0, storm_date=datetime(2015, 12, 7, 0, 0, 0, 999), source_row=2, source_column=3,
                     source_basin_average_depth=15.91, exposure_years=45.915)
    two = make_storm(np.array([[[1.5, 2.5]]], dtype=np.float32), 1, 0, 1.0, datetime(2016, 1, 2), 0, 0, 3.5, 45.915)
    assert one.storm_date == datetime(2015, 12, 7)
    catalog = make_catalog(grid, [one, two], record_years=45.915, duration_hours=72.0, time_separation_hours=24.0)
    assert catalog.content_fingerprint == FIXTURE_FINGERPRINT
    assert catalog.operative_arrival_rate == catalog.exposure_sum
    with pytest.raises(ValueError, match="arrival_rate_source"):
        make_catalog(grid, [one], 10.0, 72.0, 24.0, arrival_rate_source="bogus")
    with pytest.raises(ValueError, match="rows, cols"):
        make_catalog(grid, [one], 10.0, 72.0, 24.0, nominal_occurrence=np.ones((3, 3)))


def test_arrival_rate_sources_follow_the_declared_enumeration() -> None:
    assert ARRIVAL_RATE_SOURCES == ("record_count", "calibrated", "user_specified")
    assert tuple(ARRIVAL_RATE_SOURCE_NAMES) == ARRIVAL_RATE_SOURCES
    assert tuple(ARRIVAL_RATE_SOURCE_NAMES.values()) == ("RecordCount", "Calibrated", "UserSpecified")


# -- review regressions: NaN bits, copies, immutability, pickling, message text ------------------

def _float_bits(value: float) -> int:
    """Return the IEEE-754 bit pattern of a double."""
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def test_undefined_rates_carry_the_dotnet_nan_bits() -> None:
    with np.errstate(invalid="ignore"):
        hardware = float(np.float64(0.0) / np.float64(0.0))
    empty = StormCatalog(make_test_grid(), [], 0.0, 72.0, 24.0)
    assert _float_bits(empty.arrival_rate) == _float_bits(hardware)
    assert _float_bits(empty.rate_coherence_delta) == 0xFFF8000000000000
    zero_years = StormCatalog(make_test_grid(), [storm(datetime(2000, 1, 1), 2.0, 1.0)], 0.0, 72.0, 24.0)
    assert _float_bits(zero_years.rate_coherence_delta) == 0xFFF8000000000000


def test_make_storm_copies_and_blocks_cannot_be_made_writable() -> None:
    buffer = np.empty((1, 1, 1), dtype=np.float32)
    storms = []
    for value in (1.0, 2.0, 3.0):
        buffer[...] = value
        storms.append(make_storm(buffer, 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 10.0))
    assert [float(s.block[0, 0, 0]) for s in storms] == [1.0, 2.0, 3.0]
    converted = CatalogStorm(np.ones((1, 1, 2)), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 10.0)
    for owned in (storms[0], converted):
        with pytest.raises(ValueError):
            owned.block.flags.writeable = True


def test_dense_grids_are_copied() -> None:
    grid = make_test_grid()
    climatology = np.ones(12)
    catalog = StormCatalog(grid, [storm(datetime(2000, 1, 1), 2.0, 40.0)], 40.0, 72.0, 24.0,
                           climatology_adjustment=climatology)
    before = catalog.content_fingerprint
    climatology[0] = 7.0
    assert catalog.climatology_adjustment[0] == 1.0
    assert StormCatalog(grid, catalog.storms, 40.0, 72.0, 24.0,
                        climatology_adjustment=catalog.climatology_adjustment).content_fingerprint == before
    with pytest.raises(ValueError):
        catalog.climatology_adjustment.flags.writeable = True


def test_catalogs_and_storms_pickle_with_their_identities() -> None:
    import pickle

    grid = make_test_grid()
    storms = [storm(datetime(2000, 1, 1, 6, 30, 0, 250), 2.0, 40.0), storm(datetime(2001, 1, 1), 3.0, 160.0)]
    for catalog in (StormCatalog(grid, storms, 40.0, 72.0, 24.0, climatology_adjustment=np.ones(12)),
                    StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=3.5, arrival_rate_source="calibrated")):
        copy = pickle.loads(pickle.dumps(catalog))
        assert copy.content_fingerprint == catalog.content_fingerprint
        assert copy.rainfall_fingerprint == catalog.rainfall_fingerprint
        assert copy.arrival_rate == catalog.arrival_rate and copy.arrival_rate_source == catalog.arrival_rate_source
        assert copy.storms[0].storm_date == storms[0].storm_date
        with pytest.raises(ValueError):
            copy.storms[0].block.flags.writeable = True


def test_validation_messages_use_the_dotnet_number_text() -> None:
    grid = make_test_grid()
    bad = CatalogStorm(np.array([[[-1.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 1.0)
    assert "invalid value (-1) at flat index 0" in bad.validate()[1][0]
    nominal = np.full(12, 1.0)
    nominal[2] = -1e20
    small = [storm(datetime(2000, 1, 1), 2.0, 0.1)]
    messages = StormCatalog(grid, small, 0.1, 72.0, 24.0, nominal_occurrence=nominal).validate()[1]
    assert "invalid value (-1E+20) at flat index 2" in messages[0]
    messages = StormCatalog(grid, small, 1.0005, 72.0, 24.0).validate()[1]
    assert "1 storms over 1.001 record years" in messages[0]


def test_dotnet_number_text_pins() -> None:
    from stochastics.catalog._messages import dotnet_fixed, dotnet_number

    cases = {-1.0: "-1", 1e20: "1E+20", 1e-7: "1E-07", 1e16: "10000000000000000", 1e17: "1E+17", 1e-4: "0.0001",
             1e-5: "1E-05", -0.0: "-0", 0.1: "0.1", 5e-324: "5E-324", 999999999999999.9: "999999999999999.9"}
    for value, text in cases.items():
        assert dotnet_number(value) == text, value
    assert dotnet_number(float(np.float32(0.1)), single=True) == "0.1"
    assert dotnet_number(1e10, single=True) == "1E+10"
    assert dotnet_number(12345678.0, single=True) == "12345678"
    fixed = {(1.0005, 3): "1.001", (0.0005, 2): "0", (0.005, 2): "0.01", (-0.0004, 3): "-0",
             (58629341905453.25, 3): "58629341905453.2", (1234567890123456.0, 3): "1234567890123460",
             (45.915, 2): "45.92", (math.nan, 3): "NaN", (math.inf, 3): "\u221e"}
    for (value, decimals), text in fixed.items():
        assert dotnet_fixed(value, decimals) == text, value
