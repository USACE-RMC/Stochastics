"""Scaling the SHG precipitation grids of an exported storm: bit for bit the normalized storm block."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from normalization import scenario as sc
from stochastics.gridded.conventions import SCALE_FACTOR
from stochastics.gridded.mirror.extract import ExtractedStorm
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.exports.dss import ShgGrids, grids_from_extracted_storm
from stochastics.geometry import Grid
from stochastics.normalization import (
    NormalGrid,
    NormalizationApplicationError,
    normalize_catalog,
    normalized_shg_grids,
    normalized_storm_block,
)

SHG = Grid(-50 * 4000.0, 400 * 4000.0, 4000.0, 4000.0, 5, 16, "EPSG:5070")
"""A 5 x 16 block of 4-km SHG cells (lower-left SHG cell (-50, 400))."""

FOOTPRINTS = ((0, 0, 5, 16), (1, 3, 4, 9), (0, 5, 5, 11))
"""(footprint row, footprint column, rows, columns) of the three storms; the third has cells without data."""

MOVES = [(rows, columns) for rows in range(-2, 3) for columns in range(-5, 6, 2)]
"""Displacements to test, some moving cells off the grid."""


def counts(steps: int, rows: int, columns: int, seed: int) -> np.ndarray:
    """Deterministic AORC counts (0.1 mm units) of one storm."""
    index = np.arange(steps * rows * columns, dtype=np.int64).reshape(steps, rows, columns)
    return (index * (37 + seed) + 11 * seed) % 397


def observed_cells(index: int, rows: int, columns: int) -> np.ndarray:
    """Cells with data: all, except a block of the third storm."""
    observed = np.ones((rows, columns), dtype=bool)
    if index == 2:
        observed[:2, :3] = False
    return observed


def make_catalog() -> StormCatalog:
    """A millimetre catalog on the SHG block whose blocks hold float32(k * 0.10000000149011612)."""
    storms = []
    for i, (row, column, rows, columns) in enumerate(FOOTPRINTS):
        depths = (counts(3, rows, columns, i) * SCALE_FACTOR).astype(np.float32)
        depths[:, ~observed_cells(i, rows, columns)] = 0.0
        storms.append(CatalogStorm(depths, row, column, 1.0, datetime(2001 + i, 6, 1), row, column, 10.0, 40.0))
    return StormCatalog(SHG, storms, 40.0, 3.0, 24.0)


def raw_grids(catalog: StormCatalog, index: int) -> ShgGrids:
    """The unadjusted SHG grids of a catalog storm, wrapped as the extraction a DSS export reads."""
    storm = catalog.storms[index]
    observed = observed_cells(index, storm.footprint_rows, storm.footprint_columns)
    extracted = ExtractedStorm(start=np.datetime64(storm.storm_date, "s"), depths=storm.block,
                               lower_left_x=-50 + storm.footprint_column, lower_left_y=400 + storm.footprint_row,
                               observed=observed, fill_cells=storm.steps * int(np.count_nonzero(~observed)),
                               depth_unit="mm")
    return grids_from_extracted_storm(extracted)


@pytest.fixture(scope="module")
def setup() -> tuple[StormCatalog, NormalGrid, object]:
    """The catalog, the Atlas 14 72-hour 1-percent values on the SHG block, and the record."""
    catalog = make_catalog()
    normal = NormalGrid(SHG, sc.atlas14_values(72.0, 0.01), 72.0, 0.01, "in")
    return catalog, normal, normalize_catalog(catalog, normal, applied_by="stochastics")


def bits(values: np.ndarray) -> np.ndarray:
    """Binary64 bit patterns."""
    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


@pytest.mark.parametrize("index", range(len(FOOTPRINTS)))
def test_grids_equal_the_normalized_storm_block_bit_for_bit(setup: tuple, index: int) -> None:
    catalog, normal, result = setup
    grids = raw_grids(catalog, index)
    present = ~np.isnan(grids.values)
    compared = 0
    for move in MOVES:
        scaled = normalized_shg_grids(grids, catalog, index, move, normal, result.record, outside_grid="unit_ratio")
        block = normalized_storm_block(catalog, index, move, normal, result.record, outside_grid="unit_ratio")
        assert np.array_equal(bits(scaled.values[present]), bits(block[present]))
        assert np.isnan(scaled.values[~present]).all() and (block[~present] == 0.0).all()
        assert (scaled.window_start, scaled.lower_left_x, scaled.lower_left_y) == (
            grids.window_start, grids.lower_left_x, grids.lower_left_y)
        compared += int(present.sum())
    assert compared > 0
    assert bool((~present).any()) == (index == 2)


def test_the_normalized_catalog_gives_the_same_grids(setup: tuple) -> None:
    catalog, normal, result = setup
    grids = raw_grids(catalog, 1)
    from_source = normalized_shg_grids(grids, catalog, 1, (-1, -2), normal, result.record)
    from_normalized = normalized_shg_grids(grids, result.catalog, 1, (-1, -2), normal, result.record)
    assert np.array_equal(bits(from_source.values), bits(from_normalized.values))


def test_binary32_cells_are_within_one_step_of_scaling_the_binary64_value(setup: tuple) -> None:
    catalog, normal, result = setup
    differing = 0
    total = 0
    for index in range(len(FOOTPRINTS)):
        grids = raw_grids(catalog, index)
        present = ~np.isnan(grids.values)
        for move in MOVES:
            scaled = normalized_shg_grids(grids, catalog, index, move, normal, result.record, outside_grid="unit_ratio")
            # The scaling the plugin applied before: the binary64 AORC value itself times the ratio.
            direct = (grids.values * _ratio(catalog, index, move, normal, result.record)).astype(np.float32)
            written = scaled.values.astype(np.float32)
            step = np.abs(direct.view(np.int32)[present].astype(np.int64) - written.view(np.int32)[present])
            assert int(step.max()) <= 1
            differing += int(np.count_nonzero(step))
            total += int(present.sum())
    assert 0 < differing < total


def _ratio(catalog: StormCatalog, index: int, move: tuple[int, int], normal: NormalGrid, record: object) -> np.ndarray:
    """The binary64 ratio of each footprint cell: the normalized block of a storm of ones."""
    storm = catalog.storms[index]
    ones = CatalogStorm(np.ones((1, storm.footprint_rows, storm.footprint_columns), dtype=np.float32),
                        storm.footprint_row, storm.footprint_column, 1.0, storm.storm_date, 0, 0, 1.0, 40.0)
    single = StormCatalog(SHG, [ones], 40.0, 1.0, 1.0)
    unit = normalize_catalog(single, normal, applied_by="stochastics")
    return normalized_storm_block(single, 0, move, normal, unit.record, outside_grid="unit_ratio")[0][None, :, :]


def test_a_unit_ratio_writes_the_unscaled_binary32_cells(setup: tuple) -> None:
    catalog, normal, result = setup
    grids = raw_grids(catalog, 2)
    scaled = normalized_shg_grids(grids, catalog, 2, (0, 0), normal, result.record)
    assert np.array_equal(scaled.values.astype(np.float32).view(np.uint32),
                          grids.values.astype(np.float32).view(np.uint32))


def test_a_second_application_and_the_wrong_side_are_refused(setup: tuple) -> None:
    catalog, normal, result = setup
    grids = raw_grids(catalog, 0)
    once = normalized_shg_grids(grids, catalog, 0, (1, 1), normal, result.record, outside_grid="unit_ratio")
    with pytest.raises(ValueError, match="twice"):
        normalized_shg_grids(once, catalog, 0, (1, 1), normal, result.record, outside_grid="unit_ratio")
    theirs = normalize_catalog(catalog, normal, applied_by="hec_hms").record
    with pytest.raises(NormalizationApplicationError, match="HEC-HMS applies"):
        normalized_shg_grids(grids, catalog, 0, (0, 0), normal, theirs)
    with pytest.raises(NormalizationApplicationError, match="normal grid"):
        normalized_shg_grids(grids, catalog, 0, (0, 0), NormalGrid(SHG, np.full(SHG.shape, 3.0), 72.0, 0.01, "in"),
                             result.record)
    with pytest.raises(NormalizationApplicationError, match="neither"):
        normalized_shg_grids(grids, make_shifted_catalog(), 0, (0, 0), normal, result.record)


def make_shifted_catalog() -> StormCatalog:
    """A catalog the record does not name (another arrival-rate declaration)."""
    catalog = make_catalog()
    return StormCatalog(SHG, catalog.storms, 41.0, 3.0, 24.0)


def test_temperature_is_never_scaled(setup: tuple) -> None:
    catalog, normal, result = setup
    temperature = ShgGrids(variable="temperature", window_start=datetime(2001, 6, 1), values=np.full((3, 5, 16), 290.0),
                           lower_left_x=-50, lower_left_y=400)
    with pytest.raises(ValueError, match="never scaled"):
        normalized_shg_grids(temperature, catalog, 0, (0, 0), normal, result.record)


def test_grids_off_the_footprint_or_off_the_shg_lattice_are_refused(setup: tuple) -> None:
    catalog, normal, result = setup
    with pytest.raises(ValueError, match="covers"):
        normalized_shg_grids(raw_grids(catalog, 0), catalog, 1, (0, 0), normal, result.record)
    with pytest.raises(ValueError, match="move outside the grid"):
        normalized_shg_grids(raw_grids(catalog, 0), catalog, 0, (1, 0), normal, result.record)
    lattice = sc.make_catalog()
    lattice_result = normalize_catalog(lattice, sc.normal_grid(72.0, 0.01), applied_by="stochastics")
    with pytest.raises(ValueError, match="whole 4-km SHG cells"):
        normalized_shg_grids(raw_grids(catalog, 0), lattice, 0, (0, 0), sc.normal_grid(72.0, 0.01),
                             lattice_result.record)


def test_argument_types(setup: tuple) -> None:
    catalog, normal, result = setup
    grids = raw_grids(catalog, 0)
    with pytest.raises(TypeError):
        normalized_shg_grids(grids.values, catalog, 0, (0, 0), normal, result.record)
    with pytest.raises(TypeError):
        normalized_shg_grids(grids, None, 0, (0, 0), normal, result.record)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalized_shg_grids(grids, catalog, 0, (0, 0), None, result.record)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalized_shg_grids(grids, catalog, 0, (0, 0), normal, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalized_shg_grids(grids, catalog, 0, [0, 0], normal, result.record)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="storm_index"):
        normalized_shg_grids(grids, catalog, 3, (0, 0), normal, result.record)
    with pytest.raises(ValueError, match="outside_grid"):
        normalized_shg_grids(grids, catalog, 0, (0, 0), normal, result.record, outside_grid="clip")
