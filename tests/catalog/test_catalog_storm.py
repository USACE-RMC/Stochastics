"""``CatalogStorm``: shape enforcement, the C-order block contract, the validation matrix, the shared clone.

Covers the module's behaviour.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from stochastics.catalog.storm import CatalogStorm

DATE_MIN = datetime(1, 1, 1)


def make_storm() -> CatalogStorm:
    """A small valid storm: 2 steps over a 2 by 3 footprint at grid origin (1, 2)."""
    block = (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3))
    return CatalogStorm(block, footprint_row=1, footprint_column=2, step_hours=1.0, storm_date=datetime(2015, 12, 7),
                        source_row=2, source_column=3, source_basin_average_depth=15.91, exposure_years=45.915)


def test_constructor_bad_shape_raises() -> None:
    with pytest.raises(TypeError):
        CatalogStorm(None, 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)  # type: ignore[arg-type]
    for shape in ((0, 2, 3), (2, 0, 3), (2, 2, 0), (12,), (2, 6)):
        with pytest.raises(ValueError, match="steps, rows, columns"):
            CatalogStorm(np.zeros(shape, dtype=np.float32), 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)


def test_constructor_stores_fields_and_shares_a_float32_block() -> None:
    block = (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3))
    storm = CatalogStorm(block, 1, 2, 1.0, datetime(2015, 12, 7), 2, 3, 15.91, 45.915)
    assert np.shares_memory(storm.block, block)
    assert not storm.block.flags.writeable
    assert storm.block.dtype == np.dtype("<f4") and storm.block.flags.c_contiguous
    assert (storm.steps, storm.footprint_rows, storm.footprint_columns) == (2, 2, 3)
    assert (storm.footprint_row, storm.footprint_column) == (1, 2)
    assert storm.step_hours == 1.0
    assert storm.storm_date == datetime(2015, 12, 7)
    assert storm.storm_date_ticks == 635850432000000000
    assert (storm.source_row, storm.source_column) == (2, 3)
    assert storm.source_basin_average_depth == 15.91
    assert storm.exposure_years == 45.915
    assert storm.block_bytes == 48
    assert storm.shape == (2, 2, 3)


def test_float64_blocks_are_rounded_to_float32() -> None:
    values = np.array([[[0.1, 1.0 / 3.0]]])
    storm = CatalogStorm(values, 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)
    assert storm.block.tobytes() == np.ascontiguousarray(values, dtype=np.float32).tobytes()
    assert not np.shares_memory(storm.block, values)


def test_flat_layout_is_c_order() -> None:
    steps, rows, columns = 3, 4, 5
    t, r, c = np.meshgrid(np.arange(steps), np.arange(rows), np.arange(columns), indexing="ij")
    block = (10000.0 * t + 100.0 * r + c).astype(np.float32)
    flat = CatalogStorm(block, 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0).block.reshape(-1)
    for ti, ri, ci in [(0, 0, 0), (1, 2, 3), (2, 3, 4)]:
        assert flat[(ti * rows + ri) * columns + ci] == block[ti, ri, ci]


def test_constructor_refuses_wrong_types_and_aware_dates() -> None:
    block = np.ones((1, 1, 1), dtype=np.float32)
    with pytest.raises(TypeError, match="footprint_row"):
        CatalogStorm(block, 1.5, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="footprint_column"):
        CatalogStorm(block, 0, True, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)
    with pytest.raises(ValueError, match="32 bits"):
        CatalogStorm(block, 2**31, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)
    with pytest.raises(TypeError, match="step_hours"):
        CatalogStorm(block, 0, 0, "1", DATE_MIN, 0, 0, 1.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="storm_date"):
        CatalogStorm(block, 0, 0, 1.0, "2000-01-01", 0, 0, 1.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="naive"):
        CatalogStorm(block, 0, 0, 1.0, datetime(2000, 1, 1, tzinfo=timezone.utc), 0, 0, 1.0, 1.0)


def test_validate_clean_storm_is_valid() -> None:
    assert make_storm().validate() == (True, [])


def test_validate_invalid_depths_name_the_first_flat_index() -> None:
    nan = CatalogStorm(np.array([[[0.0, 1.0], [math.nan, 2.0]]], dtype=np.float32), 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)
    inf = CatalogStorm(np.array([[[0.0, math.inf], [1.0, 2.0]]], dtype=np.float32), 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)
    negative = CatalogStorm(np.array([[[0.0, 1.0], [2.0, -0.5]]], dtype=np.float32), 0, 0, 1.0, DATE_MIN, 0, 0, 1.0,
                            1.0)
    valid, messages = nan.validate()
    assert not valid and "flat index 2" in messages[0] and "(NaN)" in messages[0]
    assert not inf.validate()[0]
    valid, messages = negative.validate()
    assert not valid and "flat index 3" in messages[0] and "(-0.5)" in messages[0]
    assert len(messages) == 1


def test_validate_negative_zero_depth_is_valid() -> None:
    storm = CatalogStorm(np.array([[[-0.0]]], dtype=np.float32), 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, 1.0)
    assert storm.validate() == (True, [])


def test_validate_bad_scalars() -> None:
    block = np.ones((1, 1, 1), dtype=np.float32)
    cases = {
        "step": CatalogStorm(block, 0, 0, 0.0, DATE_MIN, 0, 0, 1.0, 1.0),
        "exposure": CatalogStorm(block, 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, 0.0),
        "nan exposure": CatalogStorm(block, 0, 0, 1.0, DATE_MIN, 0, 0, 1.0, math.nan),
        "depth": CatalogStorm(block, 0, 0, 1.0, DATE_MIN, 0, 0, -1.0, 1.0),
    }
    for name, storm in cases.items():
        valid, messages = storm.validate()
        assert not valid, name
        assert len(messages) == 1 and messages[0].startswith("Error: "), name


def test_clone_shares_the_block() -> None:
    storm = make_storm()
    clone = storm.clone()
    assert clone is not storm
    assert clone.block is storm.block
    for name in ("steps", "footprint_rows", "footprint_columns", "footprint_row", "footprint_column", "step_hours",
                 "storm_date", "source_row", "source_column", "source_basin_average_depth", "exposure_years"):
        assert getattr(clone, name) == getattr(storm, name), name
