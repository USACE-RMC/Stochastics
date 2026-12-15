"""The catalog grid before a catalog exists: laid from the study's sampling map, the grid the catalog will be written on."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_steps import measure
from stochastics.study.sst_steps.measure import catalog_grid, load_grid


def fake_study(tmp_path, catalog_exists=False, sampling_map=None):
    catalog = tmp_path / "x.catalog"
    if catalog_exists:
        catalog.write_bytes(b"")
    return SimpleNamespace(name="fake", catalog=catalog, sampling_map=sampling_map)


def test_without_a_catalog_the_grid_is_laid_from_the_sampling_map(tmp_path, monkeypatch):
    # Arrange: a 3 by 4 map of 4-km SHG cells from SHG cell (200, 300), its south-west cell outside the domain
    index = np.arange(12, dtype=np.int32).reshape(3, 4)
    index[0, 0] = -1
    fake = SimpleNamespace(extent=(200, 300, 4, 3), source_index=index)
    monkeypatch.setattr(measure, "_read_sampling_map", lambda path: fake)
    (tmp_path / "x.shg4k").mkdir()
    study = fake_study(tmp_path, sampling_map=tmp_path / "x.shg4k")

    # Act
    grid, valid = catalog_grid(study)
    header, same = load_grid(study)

    # Assert
    assert (grid.origin_x, grid.origin_y, grid.cell_width, grid.rows, grid.columns) == (800000.0, 1200000.0, 4000.0, 3, 4)
    assert valid.shape == (3, 4) and valid.sum() == 11 and not valid[0, 0]
    assert header is None and same == grid


def test_without_a_catalog_or_a_sampling_map_the_grid_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="sampling map"):
        catalog_grid(fake_study(tmp_path))


def test_a_catalog_without_a_data_mask_holds_data_on_every_cell(tmp_path, monkeypatch):
    from stochastics.geometry.grid import Grid

    blob = tmp_path / "x.catalog"
    blob.write_bytes(b"blob")
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, 2, 3, "EPSG:5070")
    monkeypatch.setattr(measure, "load_grid", lambda study: (SimpleNamespace(data_valid=None), grid))
    found, valid = catalog_grid(SimpleNamespace(name="x", catalog=blob, sampling_map=None))
    assert found == grid and valid.shape == (2, 3) and valid.all()
