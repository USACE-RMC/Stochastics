"""The isopercentile producer, its record, the export helpers and the double-application guards."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from normalization import scenario as sc
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import Grid
from stochastics.normalization import (
    IsopercentileNormalization,
    NormalGrid,
    NormalizationApplicationError,
    NormalizedCatalog,
    hms_bias_grid,
    isopercentile_ratio,
    normalize_catalog,
    normalized_storm_block,
    require_single_application,
    require_unnormalized,
    storm_displacement,
)

TINY = Grid(0.0, 0.0, 1.0, 1.0, 1, 2, "EPSG:5070")


def tiny_catalog(**kwargs: object) -> StormCatalog:
    """A one-storm, two-cell catalog."""
    storm = CatalogStorm(np.array([[[2.0, 4.0]], [[1.0, 0.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1),
                         0, 0, 3.0, 10.0)
    return StormCatalog(TINY, [storm], 10.0, 2.0, 1.0, **kwargs)  # type: ignore[arg-type]


def tiny_normal(values: tuple[float, float] = (8.0, 10.0)) -> NormalGrid:
    """A two-cell normal grid."""
    return NormalGrid(TINY, list(values), 72.0, 0.01, "in", source="two cells")


# -- the normal grid ------------------------------------------------------------------------------------

def test_normal_grid_accepts_both_layouts_and_freezes_a_copy() -> None:
    values = sc.atlas14_values(72.0, 0.01).copy()
    flat = NormalGrid(sc.GRID, values.reshape(-1), 72.0, 0.01, "in")
    shaped = NormalGrid(sc.GRID, values, 72.0, 0.01, "in")
    values[0, 0] = 99.0
    assert flat.fingerprint == shaped.fingerprint and len(flat.fingerprint) == 64
    assert shaped.values[0] == sc.atlas14_values(72.0, 0.01)[0, 0]
    assert not shaped.values.flags.writeable
    assert (shaped.duration_hours, shaped.annual_exceedance_probability, shaped.units) == (72.0, 0.01, "in")
    assert "72.0 h" in repr(shaped)


def test_normal_grid_fingerprint_names_the_content_not_the_description() -> None:
    base = tiny_normal()
    assert NormalGrid(TINY, [8.0, 10.0], 72.0, 0.01, "in", source="other").fingerprint == base.fingerprint
    for changed in (NormalGrid(TINY, [8.0, 10.5], 72.0, 0.01, "in"), NormalGrid(TINY, [8.0, 10.0], 24.0, 0.01, "in"),
                    NormalGrid(TINY, [8.0, 10.0], 72.0, 0.1, "in"), NormalGrid(TINY, [8.0, 10.0], 72.0, 0.01, "mm"),
                    NormalGrid(Grid(0.0, 0.0, 2.0, 1.0, 1, 2, "EPSG:5070"), [8.0, 10.0], 72.0, 0.01, "in")):
        assert changed.fingerprint != base.fingerprint


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_normal_grid_refuses_gaps_and_non_positive_cells(value: float) -> None:
    with pytest.raises(ValueError, match="positive and finite on every cell"):
        NormalGrid(TINY, [8.0, value], 72.0, 0.01, "in")


def test_normal_grid_argument_matrix() -> None:
    with pytest.raises(TypeError):
        NormalGrid("grid", [1.0, 1.0], 72.0, 0.01, "in")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        NormalGrid(TINY, [[1.0], [1.0]], 72.0, 0.01, "in")
    with pytest.raises(ValueError, match="flat array"):
        NormalGrid(TINY, [1.0, 1.0, 1.0], 72.0, 0.01, "in")
    for aep in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            NormalGrid(TINY, [1.0, 1.0], 72.0, aep, "in")
    with pytest.raises(ValueError):
        NormalGrid(TINY, [1.0, 1.0], 0.0, 0.01, "in")
    with pytest.raises(TypeError):
        NormalGrid(TINY, [1.0, 1.0], "72", 0.01, "in")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NormalGrid(TINY, [1.0, 1.0], 72.0, 0.01, "")
    with pytest.raises(TypeError):
        NormalGrid(TINY, [1.0, 1.0], 72.0, 0.01, "in", source=None)  # type: ignore[arg-type]


# -- the ratio ------------------------------------------------------------------------------------------

def test_ratio_is_destination_over_source_by_default() -> None:
    normal = tiny_normal()
    assert isopercentile_ratio(normal, [1, 0, 0], [0, 1, 0]).tolist() == [10.0 / 8.0, 8.0 / 10.0, 1.0]
    assert isopercentile_ratio(normal, [1], [0], "source_over_destination").tolist() == [8.0 / 10.0]
    with pytest.raises(ValueError, match="ratio_direction"):
        isopercentile_ratio(normal, [1], [0], "up")
    with pytest.raises(ValueError, match="same shape"):
        isopercentile_ratio(normal, [1, 0], [0])
    with pytest.raises(ValueError, match="lie in"):
        isopercentile_ratio(normal, [2], [0])
    with pytest.raises(TypeError):
        isopercentile_ratio(normal, [1.0], [0])
    with pytest.raises(TypeError):
        isopercentile_ratio("normal", [1], [0])  # type: ignore[arg-type]


# -- the producer ---------------------------------------------------------------------------------------

def test_normalize_divides_blocks_and_sets_the_adjustment_grid() -> None:
    catalog = tiny_catalog()
    result = normalize_catalog(catalog, tiny_normal(), applied_by="stochastics")
    storm = result.catalog.storms[0]
    expected = (catalog.storms[0].block.astype(np.float64) / np.array([8.0, 10.0])).astype(np.float32)
    assert np.array_equal(storm.block, expected)
    assert result.catalog.climatology_adjustment.tolist() == [8.0, 10.0]
    original = catalog.storms[0]
    for name in ("footprint_row", "footprint_column", "step_hours", "storm_date", "source_row", "source_column",
                 "source_basin_average_depth", "exposure_years"):
        assert getattr(storm, name) == getattr(original, name)
    for name in ("grid", "record_years", "duration_hours", "time_separation_hours", "arrival_rate",
                 "arrival_rate_source", "exposure_sum"):
        assert getattr(result.catalog, name) == getattr(catalog, name)
    assert result.catalog.validate()[0]


def test_reciprocal_direction_multiplies_blocks_and_stores_the_reciprocal() -> None:
    result = normalize_catalog(tiny_catalog(), tiny_normal(), applied_by="hec_hms",
                               ratio_direction="source_over_destination")
    assert result.catalog.storms[0].block[0, 0].tolist() == [16.0, 40.0]
    assert result.catalog.climatology_adjustment.tolist() == [1.0 / 8.0, 1.0 / 10.0]
    assert result.record.ratio_direction == "source_over_destination"


def test_both_appliers_sample_the_same_catalog() -> None:
    catalog = sc.make_catalog()
    normal = sc.normal_grid(72.0, 0.01)
    ours = normalize_catalog(catalog, normal, applied_by="stochastics")
    theirs = normalize_catalog(catalog, normal, applied_by="hec_hms")
    assert ours.catalog.content_fingerprint == theirs.catalog.content_fingerprint
    assert ours.record != theirs.record
    assert ours.record.to_dict() | {"applied_by": "hec_hms"} == theirs.record.to_dict()


def test_a_normalized_catalog_is_refused_a_second_time() -> None:
    once = normalize_catalog(tiny_catalog(), tiny_normal(), applied_by="stochastics").catalog
    with pytest.raises(NormalizationApplicationError, match="twice"):
        normalize_catalog(once, tiny_normal(), applied_by="stochastics")
    with pytest.raises(NormalizationApplicationError):
        require_unnormalized(tiny_catalog(climatology_adjustment=[1.0, 1.0]))
    require_unnormalized(tiny_catalog())
    with pytest.raises(TypeError):
        require_unnormalized("catalog")  # type: ignore[arg-type]


def test_rates_are_carried_or_refused_by_provenance() -> None:
    declared = normalize_catalog(tiny_catalog(arrival_rate=0.5, arrival_rate_source="user_specified"), tiny_normal(),
                                 applied_by="stochastics").catalog
    assert (declared.arrival_rate, declared.arrival_rate_source) == (0.5, "user_specified")
    with pytest.raises(ValueError, match="calibrate afterwards"):
        normalize_catalog(tiny_catalog(arrival_rate=0.5, arrival_rate_source="calibrated"), tiny_normal(),
                          applied_by="stochastics")


def test_normalize_argument_matrix() -> None:
    catalog = tiny_catalog()
    with pytest.raises(ValueError, match="catalog's grid"):
        normalize_catalog(catalog, NormalGrid(Grid(0.0, 0.0, 1.0, 1.0, 1, 2, "EPSG:4326"), [1.0, 1.0], 72.0, 0.01,
                                              "in"), applied_by="stochastics")
    with pytest.raises(ValueError, match="applied_by"):
        normalize_catalog(catalog, tiny_normal(), applied_by="both")
    with pytest.raises(ValueError, match="ratio_direction"):
        normalize_catalog(catalog, tiny_normal(), applied_by="hec_hms", ratio_direction="")
    with pytest.raises(TypeError):
        normalize_catalog(catalog, [8.0, 10.0], applied_by="hec_hms")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalize_catalog(None, tiny_normal(), applied_by="hec_hms")  # type: ignore[arg-type]
    outside = CatalogStorm(np.ones((1, 1, 2), dtype=np.float32), 0, 1, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 10.0)
    with pytest.raises(ValueError, match="footprint"):
        normalize_catalog(StormCatalog(TINY, [outside], 10.0, 1.0, 1.0), tiny_normal(), applied_by="hec_hms")


# -- the record -----------------------------------------------------------------------------------------

def test_record_names_grid_and_catalogs_and_round_trips() -> None:
    catalog = sc.make_catalog()
    normal = sc.normal_grid(72.0, 0.01)
    result = normalize_catalog(catalog, normal, applied_by="hec_hms")
    record = result.record
    assert (record.producer, record.producer_version, record.applied_by) == ("isopercentile", "2.0", "hec_hms")
    assert record.normal_grid_fingerprint == normal.fingerprint
    assert (record.duration_hours, record.statistic, record.annual_exceedance_probability, record.normal_grid_units) == (72.0, "quantile", 0.01, "in")
    assert record.normal_grid_source == normal.source and record.normal_grid_file_sha256 == ""
    assert record.source_catalog_fingerprint == catalog.content_fingerprint
    assert record.source_rainfall_fingerprint == catalog.rainfall_fingerprint
    assert record.normalized_catalog_fingerprint == result.catalog.content_fingerprint
    assert record.normalized_rainfall_fingerprint == result.catalog.rainfall_fingerprint
    assert record.source_catalog_fingerprint != record.normalized_catalog_fingerprint
    restored = IsopercentileNormalization.from_dict(record.to_dict())
    assert restored == record and hash(restored) == hash(record)
    assert record.contract == "stochastics.normalization.isopercentile"
    assert list(record.to_dict()) == ["contract", "producer", "producer_version", "applied_by", "ratio_direction",
                                      "normal_grid_fingerprint", "normal_grid_source", "normal_grid_file_sha256",
                                      "duration_hours", "statistic", "annual_exceedance_probability", "normal_grid_units",
                                      "source_catalog_fingerprint", "source_rainfall_fingerprint",
                                      "normalized_catalog_fingerprint", "normalized_rainfall_fingerprint"]
    assert "hec_hms" in repr(record)
    assert record.__eq__("record") is NotImplemented


def test_record_refuses_unknown_layouts() -> None:
    document = normalize_catalog(tiny_catalog(), tiny_normal(), applied_by="stochastics").record.to_dict()
    for change in ({"contract": "stochastics.other"}, {"producer": "other"}, {"producer_version": "3.0"}, {"applied_by": "nobody"},
                   {"annual_exceedance_probability": 1.0}, {"normal_grid_fingerprint": ""}, {"statistic": "median"},
                   {"statistic": "mean-annual-maximum"}, {"annual_exceedance_probability": None}):
        with pytest.raises(ValueError):
            IsopercentileNormalization.from_dict(document | change)
    with pytest.raises(ValueError, match="missing"):
        IsopercentileNormalization.from_dict({k: v for k, v in document.items() if k != "applied_by"})
    with pytest.raises(ValueError, match="unknown"):
        IsopercentileNormalization.from_dict(document | {"extra": 1})
    with pytest.raises(TypeError):
        IsopercentileNormalization.from_dict([])  # type: ignore[arg-type]


def _version_1_0_fingerprint(normal: NormalGrid) -> str:
    """The normal grid fingerprint as layout 1.0 computed it: the AEP's binary64 after the duration."""
    from stochastics.identity import CanonicalStream

    grid = normal.grid
    stream = CanonicalStream()
    stream.text("isopercentile")
    for value in (grid.origin_x, grid.origin_y, grid.cell_width, grid.cell_height):
        stream.float64(value)
    stream.int32(grid.rows)
    stream.int32(grid.columns)
    stream.text(grid.crs)
    stream.float64(normal.duration_hours)
    stream.float64(normal.annual_exceedance_probability)
    stream.text(normal.units)
    stream.int64(normal.values.size)
    stream.raw(np.ascontiguousarray(normal.values, dtype="<f8").view(np.uint8))
    return stream.hexdigest()


def test_quantile_grid_keeps_the_version_1_0_fingerprint() -> None:
    normal = sc.normal_grid(72.0, 0.01)
    assert normal.statistic == "quantile"
    assert normal.fingerprint == _version_1_0_fingerprint(normal)


def test_mean_annual_maximum_grid_records_no_aep() -> None:
    quantile = tiny_normal()
    index = NormalGrid(quantile.grid, quantile.values, quantile.duration_hours, None, quantile.units, statistic="mean-annual-maximum")
    assert (index.statistic, index.annual_exceedance_probability) == ("mean-annual-maximum", None)
    assert "mean annual maximum" in repr(index) and "AEP" not in repr(index)
    assert index.fingerprint != quantile.fingerprint
    for aep in (0.01, 0.43, 0.5):
        assert index.fingerprint != NormalGrid(quantile.grid, quantile.values, quantile.duration_hours, aep, quantile.units).fingerprint
    with pytest.raises(ValueError, match="no annual exceedance probability"):
        NormalGrid(quantile.grid, quantile.values, 72.0, 0.43, "in", statistic="mean-annual-maximum")
    with pytest.raises(ValueError, match="needs its annual_exceedance_probability"):
        NormalGrid(quantile.grid, quantile.values, 72.0, None, "in")
    with pytest.raises(ValueError, match="statistic"):
        NormalGrid(quantile.grid, quantile.values, 72.0, 0.01, "in", statistic="median")
    catalog = tiny_catalog()
    by_index = normalize_catalog(catalog, index, applied_by="stochastics")
    by_quantile = normalize_catalog(catalog, quantile, applied_by="stochastics")
    # The statistic names the grid; the depths are the values' ratios alone.
    assert by_index.catalog.content_fingerprint == by_quantile.catalog.content_fingerprint
    record = by_index.record
    assert (record.statistic, record.annual_exceedance_probability, record.normal_grid_fingerprint) == ("mean-annual-maximum", None, index.fingerprint)
    assert IsopercentileNormalization.from_dict(record.to_dict()) == record
    assert "mean annual maximum" in repr(record)


def test_version_1_0_record_still_reads() -> None:
    record = normalize_catalog(tiny_catalog(), tiny_normal(), applied_by="stochastics").record
    earlier = {k: v for k, v in record.to_dict().items() if k != "statistic"} | {"producer_version": "1.0"}
    restored = IsopercentileNormalization.from_dict(earlier)
    assert (restored.producer_version, restored.statistic, restored.annual_exceedance_probability) == ("1.0", "quantile", 0.01)
    assert restored.to_dict() == earlier
    with pytest.raises(ValueError, match="unknown"):
        IsopercentileNormalization.from_dict(earlier | {"statistic": "quantile"})
    with pytest.raises(ValueError, match="version 1.0"):
        IsopercentileNormalization(**({k: v for k, v in earlier.items()} | {"annual_exceedance_probability": None, "statistic": "mean-annual-maximum"}))


def test_normalized_catalog_binds_only_the_named_catalog() -> None:
    result = normalize_catalog(tiny_catalog(), tiny_normal(), applied_by="stochastics")
    assert NormalizedCatalog(result.catalog, result.record).catalog is result.catalog
    with pytest.raises(NormalizationApplicationError):
        NormalizedCatalog(tiny_catalog(), result.record)
    with pytest.raises(TypeError):
        NormalizedCatalog(result.catalog, result.record.to_dict())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NormalizedCatalog("catalog", result.record)  # type: ignore[arg-type]


# -- the double-application guards ------------------------------------------------------------------------

@pytest.mark.parametrize(("applied_by", "hms_applies_bias", "refused"), [
    ("stochastics", False, False), ("stochastics", True, True), ("hec_hms", True, False), ("hec_hms", False, True)])
def test_exactly_one_side_applies_the_ratio(applied_by: str, hms_applies_bias: bool, refused: bool) -> None:
    record = normalize_catalog(tiny_catalog(), tiny_normal(), applied_by=applied_by).record
    if refused:
        with pytest.raises(NormalizationApplicationError):
            require_single_application(record, hms_applies_bias=hms_applies_bias)
    else:
        require_single_application(record, hms_applies_bias=hms_applies_bias)


def test_single_application_argument_types() -> None:
    record = normalize_catalog(tiny_catalog(), tiny_normal(), applied_by="hec_hms").record
    with pytest.raises(TypeError):
        require_single_application(record, hms_applies_bias=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        require_single_application(record.to_dict(), hms_applies_bias=True)  # type: ignore[arg-type]


def test_hms_bias_grid_is_the_normal_grid_unchanged() -> None:
    normal = sc.normal_grid(72.0, 0.01)
    record = normalize_catalog(sc.make_catalog(), normal, applied_by="hec_hms").record
    handed = hms_bias_grid(normal, record)
    assert handed.tobytes() == np.ascontiguousarray(sc.atlas14_values(72.0, 0.01)).reshape(-1).tobytes()
    with pytest.raises(NormalizationApplicationError, match="not the one"):
        hms_bias_grid(sc.normal_grid(24.0, 0.01), record)
    ours = normalize_catalog(sc.make_catalog(), normal, applied_by="stochastics").record
    with pytest.raises(NormalizationApplicationError, match="no bias grid"):
        hms_bias_grid(normal, ours)
    with pytest.raises(TypeError):
        hms_bias_grid(normal, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        hms_bias_grid(None, record)  # type: ignore[arg-type]


# -- the export block -------------------------------------------------------------------------------------

def test_displacement_is_the_negated_placement_offset() -> None:
    kernels = sc.make_kernels(sc.make_catalog())
    region = kernels.placement_region
    anchor = sc.GRID.flat_index(region.anchor_row, region.anchor_column)
    assert storm_displacement(region, anchor) == (0, 0)
    assert storm_displacement(region, anchor + 2 * sc.GRID.columns - 3) == (-2, 3)
    with pytest.raises(TypeError):
        storm_displacement("region", anchor)  # type: ignore[arg-type]


def test_export_block_scales_each_observed_cell_by_its_move() -> None:
    catalog = tiny_catalog()
    normal = tiny_normal()
    record = normalize_catalog(catalog, normal, applied_by="stochastics").record
    raw = catalog.storms[0].block.astype(np.float64)
    assert np.array_equal(normalized_storm_block(catalog, 0, (0, 0), normal, record), raw)
    moved = normalized_storm_block(catalog, 0, (0, -1), normal, record, outside_grid="unit_ratio")
    assert np.array_equal(moved, raw * np.array([1.0, 8.0 / 10.0]))
    with pytest.raises(ValueError, match="move outside the grid"):
        normalized_storm_block(catalog, 0, (0, 1), normal, record)
    reciprocal = normalize_catalog(catalog, normal, applied_by="stochastics", ratio_direction="source_over_destination")
    flipped = normalized_storm_block(catalog, 0, (0, -1), normal, reciprocal.record, outside_grid="unit_ratio")
    assert np.array_equal(flipped, raw * np.array([1.0, 10.0 / 8.0]))


def test_export_block_refuses_the_wrong_side_catalog_or_grid() -> None:
    catalog = tiny_catalog()
    normal = tiny_normal()
    result = normalize_catalog(catalog, normal, applied_by="stochastics")
    with pytest.raises(NormalizationApplicationError, match="scaled twice"):
        normalized_storm_block(result.catalog, 0, (0, 0), normal, result.record)
    with pytest.raises(NormalizationApplicationError, match="not the one"):
        normalized_storm_block(catalog, 0, (0, 0), tiny_normal((8.0, 11.0)), result.record)
    theirs = normalize_catalog(catalog, normal, applied_by="hec_hms").record
    with pytest.raises(NormalizationApplicationError, match="HEC-HMS applies"):
        normalized_storm_block(catalog, 0, (0, 0), normal, theirs)
    with pytest.raises(ValueError, match="storm_index"):
        normalized_storm_block(catalog, 1, (0, 0), normal, result.record)
    with pytest.raises(ValueError, match="outside_grid"):
        normalized_storm_block(catalog, 0, (0, 0), normal, result.record, outside_grid="clip")
    with pytest.raises(TypeError):
        normalized_storm_block(catalog, 0, [0, 0], normal, result.record)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalized_storm_block(catalog, 0, (0, 0), normal, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalized_storm_block(None, 0, (0, 0), normal, result.record)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalized_storm_block(catalog, 0, (0, 0), None, result.record)  # type: ignore[arg-type]


def test_storm_reach_is_the_farthest_row_or_column_move_of_any_valid_placement() -> None:
    from stochastics.geometry import CellWeightMask, Grid
    from stochastics.geometry.placements import valid_placements
    from stochastics.normalization import storm_displacement, storm_reach

    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=5, columns=7, crs="T")
    domain = CellWeightMask(grid, range(35), [1.0] * 35, 35.0)
    region = valid_placements(CellWeightMask(grid, [2 * 7 + 3], [1.0], 1.0), domain)
    moves = [storm_displacement(region, int(p)) for p in region.placement_indices]
    assert storm_reach(region) == max(max(abs(r), abs(c)) for r, c in moves) == 3
    alone = valid_placements(CellWeightMask(grid, [0], [1.0], 1.0), CellWeightMask(grid, [0], [1.0], 1.0))
    assert storm_reach(alone) == 0
    with pytest.raises(TypeError, match="placement_region"):
        storm_reach(object())  # type: ignore[arg-type]
