"""The record of a study with none of its own: the stack's hourly cells, their reduction to a basin record, and the order of ``qaqc`` and ``record``."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.setup import BasinSetup
from stochastics.study.sst import SstRecipe
from stochastics.study.sst_steps import STEPS, archive_pass, common, record, stack
from stochastics.study.sst_steps.geometry import WHOLE_BASIN
from stochastics.study.sst_study import BASIN_SCALE, SstStudy

COLUMNS = 4
ROWS = 3
HOUR = np.timedelta64(3600, "s")


def make_study(tmp_path, **options) -> SstStudy:
    catalog = tmp_path / "study.catalog"
    catalog.write_bytes(b"blob")
    return SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "basin.geojson", tmp_path / "domain.geojson", tmp_path / "data", tmp_path / "out",
                    catalog=catalog, geometry=tmp_path / "geometry.npz", recipe=SstRecipe(normal_grid="none"), **options)


def write_masks(study: SstStudy, cells, weights, names=(WHOLE_BASIN,), watershed=None) -> None:
    shed_cells, shed_weights = watershed or (np.concatenate(cells), np.concatenate(weights))
    arrays = {"names": np.array(names), "watershed_cells": np.asarray(shed_cells, dtype=np.int32), "watershed_weights": np.asarray(shed_weights, dtype=np.float64)}
    for i in range(len(names)):
        arrays[f"sub{i}_cells"] = np.asarray(cells[i], dtype=np.int32)
        arrays[f"sub{i}_weights"] = np.asarray(weights[i], dtype=np.float64)
        arrays[f"sub{i}_area"] = np.array([sum(weights[i]) * 2_589_988.110336])
    np.savez(study.geometry, **arrays)


def write_stream(study: SstStudy, years) -> None:
    (study.stack / "stream.json").write_text(json.dumps({"years": {str(y): {"metadata_sha256": str(y)} for y in years}}), "utf-8")


def write_year(study: SstStudy, year: int, first_end: str, counts: np.ndarray, cells: np.ndarray) -> None:
    study.stack.mkdir(parents=True, exist_ok=True)
    stack.write_hours(stack.hours_path(study, year), counts.astype(np.int16), np.datetime64(first_end, "s"), cells)


def short_study(tmp_path, **options) -> SstStudy:
    return make_study(tmp_path, years=(1980, 1980), **options)


def test_the_kept_cells_are_the_basin_and_its_neighbours_and_a_study_with_a_record_keeps_none(tmp_path):
    # Arrange: one basin cell in the middle of a 3 x 4 grid.
    study = make_study(tmp_path)
    write_masks(study, [[1 * COLUMNS + 1]], [[1.0]])

    # Act
    cells = stack.hour_cells(study, (ROWS, COLUMNS))

    # Assert: every cell of the three columns around it, and not the fourth.
    assert cells.tolist() == [0, 1, 2, 4, 5, 6, 8, 9, 10]
    assert stack.hour_cells(make_study(tmp_path, record_series=tmp_path / "record.json"), (ROWS, COLUMNS)) is None


def test_the_record_weights_its_mask_and_reads_a_missing_cell_as_zero(tmp_path):
    # Arrange: two kept cells weighted 3 to 1; the second cell is missing in the second hour.
    study = short_study(tmp_path)
    write_masks(study, [[2, 3]], [[0.75, 0.25]])
    cells = np.array([1, 2, 3])
    write_year(study, 1979, "1979-12-31T23:00", np.array([[9, 100, 200]]), cells)
    write_year(study, 1980, "1980-01-01T00:00", np.array([[9, 100, 200], [9, 100, -1]]), cells)
    write_stream(study, (1979, 1980))

    # Act
    found = record.stack_record(study)

    # Assert
    assert found.precipitation[:, 0] == pytest.approx(np.array([125, 125, 75]) * stack.COUNT_TO_IN)
    assert found.stamps()[0] == np.datetime64("1979-12-31T23:00", "s")
    assert [(g.first_stamp, g.hours) for g in found.gaps] == [(np.datetime64("1980-01-01T01:00", "s"), 1)]


def test_the_basin_record_is_its_own_watershed_not_the_sub_basins_mean(tmp_path):
    # Arrange: sub-basins of cells 0 and 1 in a watershed of cells 0, 1 and 2; cell 2 is in no sub-basin.
    study = short_study(tmp_path, subbasins=tmp_path / "gis")
    write_masks(study, [[0], [1]], [[1.0], [1.0]], names=("a", "b"), watershed=([0, 1, 2], [1.0, 1.0, 1.0]))
    write_year(study, 1979, "1979-12-31T23:00", np.array([[30, 60, 90]]), np.array([0, 1, 2]))
    write_year(study, 1980, "1980-01-01T00:00", np.array([[30, 60, 90]] * 3), np.array([0, 1, 2]))
    write_stream(study, (1979, 1980))

    # Act
    found = record.stack_record(study, basin=True)
    with np.load(study.geometry) as data:
        shares = record.basin_shares(data, 2)

    # Assert: the basin reads cell 2 too, 60 counts, where the sub-basins' mean reads 45; each sub-basin holds a third of it.
    assert found.subbasins == ("a", "b", BASIN_SCALE)
    assert found.precipitation[:, 2] == pytest.approx(np.full(4, 60 * stack.COUNT_TO_IN))
    assert record.stack_record(study).subbasins == ("a", "b")
    assert shares == pytest.approx([1 / 3, 1 / 3])


def test_the_record_refuses_a_year_that_does_not_join_the_last_and_a_cell_it_did_not_keep(tmp_path):
    # Arrange
    study = short_study(tmp_path)
    write_masks(study, [[1]], [[1.0]])
    write_year(study, 1979, "1979-12-31T23:00", np.array([[1]]), np.array([1]))
    write_year(study, 1980, "1980-01-01T05:00", np.array([[1]]), np.array([1]))
    write_stream(study, (1979, 1980))

    # Act / Assert
    with pytest.raises(ValueError, match="begin at"):
        record.stack_record(study)
    write_masks(study, [[7]], [[1.0]])
    with pytest.raises(ValueError, match="did not keep"):
        record.stack_record(study)


def test_the_record_step_writes_the_basin_tables_and_applies_the_patch(tmp_path):
    # Arrange: a 10-count hour for every sub-basin-free hour, with one spike the patch lowers.
    study = make_study(tmp_path, years=(1980, 1981))
    write_masks(study, [[0]], [[1.0]])
    hours = 24 * 366
    counts = np.zeros((hours, 1))
    counts[100:124] = 50
    counts[5000] = 2540
    write_year(study, 1979, "1979-09-28T00:00", np.zeros((96 * 24 - 24, 1)), np.array([0]))
    write_year(study, 1980, "1980-01-01T00:00", counts, np.array([0]))
    write_year(study, 1981, np.datetime_as_string(np.datetime64("1980-01-01T00:00", "s") + hours * HOUR, "m"), counts[:24 * 365], np.array([0]))
    write_stream(study, (1979, 1980, 1981))
    spike = np.datetime_as_string(np.datetime64("1980-01-01T00:00", "s") + 5000 * HOUR, "m")
    common.Table("record_patch.csv", ["stamp", "subbasin", "found_in", "written_in"], ["a test"]).write(study.tables)
    with (study.tables / "record_patch.csv").open("a", encoding="utf-8") as handle:
        handle.write(f"{spike},{WHOLE_BASIN},10,0.5\n")

    # Act
    record.run(study)

    # Assert
    rows = {r["year"]: r for r in common.read_commented_csv(study.tables / "por_ams.csv")}
    assert {r["scale"] for r in common.read_commented_csv(study.scales_csv)} == {BASIN_SCALE}
    assert float(rows["1980"]["ams_found_in"]) == pytest.approx(10.0)
    assert float(rows["1980"]["ams_in"]) == pytest.approx(24 * 50 * stack.COUNT_TO_IN)
    assert (study.climatology / "basin_storms.csv").exists() and (study.climatology / "monthly_rates.csv").exists()
    assert "1-km cell nearest its centre" in (study.tables / "por_ams.csv").read_text("utf-8")


def series(names, rain) -> record.ForcingRecord:
    ticks = int(np.datetime64("1980-01-01T01:00", "s").astype(np.int64)) * 10_000_000 + record.TICKS_AT_UNIX_EPOCH
    return record.ForcingRecord(ticks, tuple(names), np.asarray(rain, dtype=float), np.zeros((0, len(names))), "fixture", "")


def test_a_supplied_series_without_its_tables_forms_them(tmp_path, monkeypatch):
    # Arrange
    study = make_study(tmp_path, years=(1980, 1980), record_series=tmp_path / "record.json")
    write_masks(study, [[0]], [[1.0]])
    rain = np.zeros((24 * 366, 1))
    rain[100:124] = 0.1
    monkeypatch.setattr(record, "load_record", lambda path: series((WHOLE_BASIN,), rain))

    # Act
    record.run(study)

    # Assert
    rows = common.read_commented_csv(study.tables / "por_ams.csv")
    assert float(next(r for r in rows if r["year"] == "1980")["ams_in"]) == pytest.approx(2.4)
    assert "the supplied series record.json" in (study.tables / "por_ams.csv").read_text("utf-8")


def test_a_supplied_series_of_sub_basins_without_the_basin_is_refused(tmp_path, monkeypatch):
    # Arrange
    study = make_study(tmp_path, years=(1980, 1980), record_series=tmp_path / "record.json", subbasins=tmp_path / "gis")
    write_masks(study, [[0], [1]], [[1.0], [1.0]], names=("a", "b"))
    monkeypatch.setattr(record, "load_record", lambda path: series(("a", "b"), np.zeros((48, 2))))

    # Act / Assert
    with pytest.raises(ValueError, match="no 'BA' column"):
        record.run(study)


def test_qaqc_screens_the_stack_only_where_sub_basins_can_be_compared(tmp_path):
    # Arrange
    write = short_study(tmp_path)
    write_masks(write, [[0], [1]], [[1.0], [1.0]], names=("a", "b"))
    write_year(write, 1979, "1979-12-31T23:00", np.array([[1, 2]]), np.array([0, 1]))
    write_year(write, 1980, "1980-01-01T00:00", np.array([[1, 2]]), np.array([0, 1]))
    write_stream(write, (1979, 1980))

    # Act
    basin = record.screened_record(write)
    subbasins = record.screened_record(short_study(tmp_path, subbasins=tmp_path / "gis"))
    supplied = record.screened_record(short_study(tmp_path, subbasins=tmp_path / "gis", record_supplied=True))

    # Assert
    assert basin is None and supplied is None
    assert subbasins.subbasins == ("a", "b") and subbasins.steps == 2


def test_the_record_follows_the_qaqc_that_patches_it_and_the_stages_never_go_back():
    # Arrange
    names = [s.name for s in STEPS]
    order = ["materializing", "validating", "running", "writing_results"]

    # Act
    stages = [order.index(s.stage) for s in STEPS]

    # Assert
    assert names.index("qaqc") < names.index("record") < names.index("measure")
    assert stages == sorted(stages)


class FakeStore:
    """Three store years of one cell per ``stack.run``'s calls, with a window that crosses every new year."""

    def __init__(self):
        self.reads = []

    def stamps(self, year):
        count = 24 * (365 + (year % 4 == 0))
        return np.datetime64(f"{year}-01-01T00:00:00", "s") + np.arange(count) * HOUR

    def block(self, year, t, chunk_steps):
        self.reads.append((year, t))
        stamps = self.stamps(year)[t * chunk_steps:(t + 1) * chunk_steps]
        values = np.zeros((stamps.size, 2), dtype=np.int16)
        values[(stamps >= np.datetime64(f"{year}-12-31T00:00:00")) | (stamps < np.datetime64(f"{year}-01-02T00:00:00"))] = 25
        return values


@pytest.fixture
def fake_store(monkeypatch):
    store = FakeStore()
    spec = SimpleNamespace(chunks=(144, 128, 256), attributes={})

    class Source:
        def __init__(self, **_):
            pass

        def get(self, year, _name):
            return SimpleNamespace(data=str(year).encode())

    def metadata(document):
        year = int(document)
        return SimpleNamespace(arrays={"APCP_surface": SimpleNamespace(chunks=spec.chunks, shape=(store.stamps(year).size, 2, 2), name="APCP_surface"), "time": spec, "year": year})

    def coordinate(_source, year, _metadata, name):
        return store.stamps(year) if name == "time" else np.array([0.0, 1.0])

    monkeypatch.setattr("stochastics.gridded.fetch.KeptAliveObjectSource", Source)
    monkeypatch.setattr("stochastics.gridded.aorc.parse_consolidated_metadata", metadata)
    monkeypatch.setattr("stochastics.gridded.aorc.decode_time", lambda stamps, _attributes: stamps)
    monkeypatch.setattr(stack, "coordinate", coordinate)
    monkeypatch.setattr(stack, "catalog_cell_centres", lambda _study: ((1, 2), np.array([0.0, 1.0]), np.array([0.0, 0.0])))
    monkeypatch.setattr(stack, "catalog_shape", lambda _study: (1, 2))
    monkeypatch.setattr(archive_pass, "read_tile", lambda _source, year, spec, t, _tile, _stack, _record, steps: (store.block(year, t, spec.chunks[0])[:steps], None, 1))
    return store


def test_a_stopped_stream_resumes_with_the_carry_of_the_year_before_it(tmp_path, fake_store):
    # Arrange: the first pass writes every year; removing the last year stops the run there.
    study = make_study(tmp_path, years=(1980, 1981))
    write_masks(study, [[0]], [[1.0]])
    stack.run(study, workers=1)
    with np.load(study.stack / "ams_1981.npz") as data:
        whole = data["ams_in"].copy()
    first_pass = len(fake_store.reads)
    (study.stack / "ams_1981.npz").unlink()
    fake_store.reads.clear()

    # Act
    stack.run(study, workers=1)

    # Assert: 1980's last chunks are read for the carry and no more, so the window that crosses the new year survives.
    with np.load(study.stack / "ams_1981.npz") as data:
        assert data["ams_in"] == pytest.approx(whole)
    assert len(fake_store.reads) < first_pass
    assert {year for year, _ in fake_store.reads} == {1980, 1981}
    assert len([t for year, t in fake_store.reads if year == 1980]) == 2


def test_the_stream_keeps_the_hours_from_before_the_first_water_year_and_they_join(tmp_path, fake_store):
    # Arrange
    study = make_study(tmp_path, years=(1980, 1981))
    write_masks(study, [[0]], [[1.0]])

    # Act
    stack.run(study, workers=1)
    found = record.stack_record(study)

    # Assert: the record reaches the first step of the first window of water year 1980, which ends on 1 October 00:00, and the 1980 maximum keeps
    # the window ending on 1 January 00:00, which its lead year holds.
    assert found.stamps()[0] <= np.datetime64("1979-09-28T01:00", "s")
    assert found.steps == np.argmax(found.stamps() == np.datetime64("1981-12-31T23:00", "s")) + 2
    with np.load(study.stack / "ams_1980.npz") as data:
        assert np.nanmax(data["ams_in"]) == pytest.approx(72 * 25 * stack.COUNT_TO_IN * (48 / 72), rel=1e-6)


def test_a_year_written_in_part_as_a_lead_year_counts_as_missing(tmp_path):
    # Arrange: 1980 written from late September only, as a run starting in 1981 writes its lead year.
    study = make_study(tmp_path)
    write_year(study, 1980, "1980-09-28T00:00", np.zeros((10, 1)), np.array([0]))
    write_year(study, 1981, "1981-01-01T00:00", np.zeros((10, 1)), np.array([0]))

    # Act / Assert
    assert not stack.complete_hours(study, 1980) and stack.complete_hours(study, 1981)
    assert not stack.complete_hours(study, 1982)
