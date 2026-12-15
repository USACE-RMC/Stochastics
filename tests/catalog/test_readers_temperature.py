"""Tests for reading stormhub DSS files that hold temperature records beside the precipitation records.

stormhub's ``noaa_zarr_to_dss`` (storm-cloud ``convert-to-dss``) writes a storm's ``PRECIPITATION`` records and then
its ``TEMPERATURE`` records into one file. ``storm-a.dss`` is such a file, written by stormhub 0.5.0 (6819c65) with
hecdss 0.1.29 (``tests/gridded/fixtures/temperature``, copied byte for byte from ``tests/exports/fixtures/dss`` at
commit 75bf848).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hecdss")
pytest.importorskip("pyproj")

from hecdss import HecDss  # noqa: E402

from stochastics.catalog.readers import read_stormhub_catalog  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "gridded" / "fixtures" / "temperature"
UNDEFINED = np.float32(-3.4028234663852886e38)


def _event_tree(root: Path, dss_file: Path, start: str = "2015-12-31T20:00:00Z") -> Path:
    """Return a one-storm stormhub event tree holding a copy of a DSS file and a STAC item for rank 1."""
    folder = root / "6hr-events" / "1"
    folder.mkdir(parents=True)
    shutil.copyfile(dss_file, folder / dss_file.name)
    item = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [-96.1, 38.3]},
            "properties": {"start_datetime": start,
                           "aorc:statistics": {"mean": 0.5, "min": 0.0, "max": 2.0, "units": "inches"}}}
    (folder / "1.json").write_text(json.dumps(item), encoding="utf-8")
    return folder.parent


def _catalog(path: Path) -> list[str]:
    """Return the pathnames stored in a DSS file."""
    HecDss.set_global_debug_level(1)
    dss = HecDss(str(path))
    try:
        return sorted(str(entry) for entry in dss.get_catalog())
    finally:
        dss.close()


def test_a_file_with_temperature_reads_as_its_precipitation(tmp_path: Path) -> None:
    """stormhub's storm-a file (6 precipitation then 6 temperature records) reads as its precipitation alone."""
    pathnames = _catalog(FIXTURES / "storm-a.dss")
    assert sum("/TEMPERATURE/" in path for path in pathnames) == 6
    assert sum("/PRECIPITATION/" in path for path in pathnames) == 6
    headers = json.loads((FIXTURES / "storm-a-records.json").read_text(encoding="utf-8"))
    with np.load(FIXTURES / "storm-a-records.npz") as archive:
        cells = {key: archive[key] for key in archive.files}
    records = [index for index, header in enumerate(headers) if "/PRECIPITATION/" in header["pathname"]]

    catalog, metadata, data_valid = read_stormhub_catalog(_event_tree(tmp_path, FIXTURES / "storm-a.dss"),
                                                          record_years=1.0, duration_hours=6.0, depth_unit="mm")
    (row,) = metadata
    assert row["steps"] == 6
    assert row["extent"] == (-2, 421, 9, 9) and row["cell_size"] == 4000.0
    stored = np.stack([cells[f"record_{index}"] for index in records])
    millimetres = stored.astype(np.float64)
    millimetres[stored == UNDEFINED] = 0.0
    block = catalog.storms[0].block
    assert np.array_equal(block.view(np.uint32), millimetres.astype(np.float32).view(np.uint32))
    assert row["fill_cells"] == int(np.count_nonzero(stored == UNDEFINED))
    assert data_valid.tolist() == (~(stored == UNDEFINED).all(axis=0)).tolist()


def test_a_file_without_precipitation_records_is_refused(tmp_path: Path) -> None:
    """A file holding only temperature records has no precipitation to read."""
    from hecdss.gridded_data import GriddedData

    path = tmp_path / "temperature.dss"
    HecDss.set_global_debug_level(1)
    dss = HecDss(str(path))
    try:
        grid = GriddedData.create(path="/SHG4K/TEST/TEMPERATURE/31DEC2015:2100//AORC/", lowerLeftCellX=0,
                                  lowerLeftCellY=0, numberOfCellsX=2, numberOfCellsY=2, cellSize=4000.0,
                                  data=np.full((2, 2), 5.0, dtype=np.float32), dataUnits="DEG C")
        assert dss.put(grid) == 0
    finally:
        dss.close()
    with pytest.raises(ValueError, match="No PRECIPITATION records"):
        read_stormhub_catalog(_event_tree(tmp_path, path), record_years=1.0)


def test_the_precipitation_part_matches_without_case(tmp_path: Path) -> None:
    """DSS pathname parts compare without case, so a lower-case C part still names precipitation."""
    from hecdss.gridded_data import GriddedData

    path = tmp_path / "lower.dss"
    HecDss.set_global_debug_level(1)
    dss = HecDss(str(path))
    try:
        for hour in (20, 21):
            grid = GriddedData.create(path=f"/SHG4K/TEST/precipitation/31DEC2015:{hour:02d}00/"
                                           f"31DEC2015:{hour + 1:02d}00/AORC/", lowerLeftCellX=0,
                                      lowerLeftCellY=0, numberOfCellsX=2, numberOfCellsY=2, cellSize=4000.0,
                                      data=np.full((2, 2), 1.5, dtype=np.float32), dataUnits="MM")
            assert dss.put(grid) == 0
    finally:
        dss.close()
    assert all("/precipitation/" in pathname for pathname in _catalog(path))

    catalog, metadata, _ = read_stormhub_catalog(_event_tree(tmp_path, path), record_years=1.0, duration_hours=2.0,
                                                 depth_unit="mm")

    (row,) = metadata
    assert row["steps"] == 2
    assert np.array_equal(catalog.storms[0].block, np.full((2, 2, 2), 1.5, dtype=np.float32))
