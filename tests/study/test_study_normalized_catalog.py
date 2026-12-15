"""The ``normalized_catalog`` step: the catalog the study measured, written as a normalized blob for programs that read its storms."""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.gridded.assemble import StormBlock  # noqa: E402
from stochastics.catalog.blob import BlobProvenance, load_blob, read_blob_header, write_blob  # noqa: E402
from stochastics.geometry import Grid  # noqa: E402
from stochastics.normalization import NORMALIZED_CODECS  # noqa: E402
from stochastics.study.setup import BasinSetup  # noqa: E402
from stochastics.study.sst_steps import STEPS, common, normalized_catalog  # noqa: E402
from stochastics.study.sst_study import NORMALIZED_PAYLOADS, SstStudy  # noqa: E402

STEP = {s.name: s for s in STEPS}
GRID = Grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs="EPSG:5070")


def make_study(tmp_path, payload: str | None = "zstd-f32") -> SstStudy:
    """A study whose catalog holds two whole-grid storms, with an Atlas 14 grid and a one-cell QA/QC patch."""
    first = StormBlock(datetime(2015, 12, 7), (0.25 * np.arange(1, 25, dtype=np.float32)).reshape((2, 3, 4)), footprint_row=0,
                       footprint_column=0, source_row=2, source_column=3, source_basin_average_depth=3.0)
    second = StormBlock(datetime(2016, 1, 2), np.full((1, 3, 4), 0.5, dtype=np.float32), footprint_row=0, footprint_column=0,
                        source_row=0, source_column=0, source_basin_average_depth=0.5)
    (tmp_path / "catalog").mkdir()
    write_blob(tmp_path / "catalog" / "test.catalog", GRID, [first, second], 45.0, provenance=BlobProvenance(selection="fixture"),
               time_separation_hours=24.0)
    study = SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "basin.geojson", tmp_path / "domain.geojson",
                     tmp_path / "data", tmp_path / "out", catalog=tmp_path / "catalog" / "test.catalog", normalized_catalog=payload)
    study.normals.mkdir(parents=True)
    np.savez(study.normals / "atlas14-100.npz", values=5.0 + np.arange(12, dtype=np.float64).reshape(3, 4) / 3.0, gaps=np.zeros((3, 4), bool))
    study.work.mkdir(parents=True)
    np.savez(study.work / "qaqc_patch.npz", storm=np.array([0], np.int32), step=np.array([1], np.int16), row=np.array([2], np.int16),
             column=np.array([1], np.int16), rule=np.array(["isolated"]), found_in=np.array([9.0]), written_in=np.array([0.75]))
    return study


@pytest.fixture
def atlas14(monkeypatch):
    """The recipe's normal grid resolves to the study's Atlas 14 grid, with no free-space floor, so a CI disk without FLOOR_GB
    free still writes the blob; the tests of room set their own."""
    monkeypatch.setattr(normalized_catalog, "floor_bytes", lambda study: 0)
    monkeypatch.setattr(common, "resolved_grid", lambda study: "atlas14-100")


def test_the_step_writes_the_patched_storms_divided_by_the_studys_grid(tmp_path, atlas14):
    # Arrange
    study = make_study(tmp_path)
    source, _, _ = load_blob(study.catalog)
    values = np.load(study.normals / "atlas14-100.npz")["values"]

    # Act
    normalized_catalog.run(study)

    # Assert: each storm's block, its patched cell-hour written first, over the grid; the grid kept as the climatology adjustment
    written, _, _ = load_blob(study.normalized_catalog_path)
    patched = np.array(source.storms[0].block, dtype=np.float64)
    patched[1, 2, 1] = 0.75
    np.testing.assert_allclose(written.storms[0].block, patched / values[None], rtol=2.0 ** -23)
    np.testing.assert_allclose(written.storms[1].block, np.asarray(source.storms[1].block) / values[None], rtol=2.0 ** -23)
    np.testing.assert_array_equal(written.climatology_adjustment.reshape(3, 4), values)
    assert read_blob_header(study.normalized_catalog_path).codec == "zstd-f32"
    record = json.loads(normalized_catalog.record_path(study).read_text("utf-8"))
    assert record["normal_grid"] == "atlas14-100" and record["payload"] == "zstd-f32" and record["patched_cell_hours"] == 1
    assert record["normalization"]["normalized_catalog_fingerprint"] == written.content_fingerprint
    assert record["normalization"]["applied_by"] == "stochastics"


def test_the_step_asks_for_the_temperature_fill_a_model_needs(tmp_path, atlas14, monkeypatch):
    # Arrange: a spy on the normalizer the step calls
    from stochastics import normalization
    study, seen = make_study(tmp_path), {}
    real = normalization.normalize_blob

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(normalization, "normalize_blob", spy)

    # Act
    normalized_catalog.run(study)

    # Assert: the hour-day-cell fill is asked for, and the record states what the written blob holds (no temperature here)
    assert seen["temperature_gap_fill"] == "hour-day-cell"
    assert json.loads(normalized_catalog.record_path(study).read_text("utf-8"))["temperature_gap_fill"] is None


def test_a_second_run_replaces_the_blob_and_never_normalizes_twice(tmp_path, atlas14):
    study = make_study(tmp_path)
    normalized_catalog.run(study)
    first = read_blob_header(study.normalized_catalog_path).content_fingerprint
    normalized_catalog.run(study)
    assert read_blob_header(study.normalized_catalog_path).content_fingerprint == first
    assert not list(study.normalized_catalog_path.parent.glob("*.tmp"))


def test_the_step_is_skipped_without_the_key_or_a_normal_grid(tmp_path, monkeypatch):
    for name in ("off", "none"):
        (tmp_path / name).mkdir()
    off, plain = make_study(tmp_path / "off", payload=None), make_study(tmp_path / "none")
    assert STEP["normalized_catalog"].skip(off) == "the study asks for no normalized catalog"
    monkeypatch.setattr(common, "resolved_grid", lambda study: "none")
    assert STEP["normalized_catalog"].skip(plain) == "the recipe normalizes by no grid, so the catalog is its own normalized blob"


def test_the_step_comes_last_of_the_rainfall_steps_and_its_payload_enters_its_digest(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    packed, plain = make_study(tmp_path / "a"), make_study(tmp_path / "b", payload="float32")
    # arf_nureg reads only arf.csv; parametric reads the blob
    assert [step.name for step in STEPS[-4:]] == ["normalized_catalog", "arf_nureg", "parametric", "report"]
    assert STEP["normalized_catalog"].settings(packed) != STEP["normalized_catalog"].settings(plain)


def test_a_study_refuses_a_payload_the_normalizer_cannot_write(tmp_path):
    assert NORMALIZED_PAYLOADS == NORMALIZED_CODECS
    with pytest.raises(ValueError, match="normalized_catalog must be one of"):
        make_study(tmp_path, payload="zstd-u16")


def test_a_skipped_step_names_the_blob_its_own_record_wrote_as_its_outputs(tmp_path, atlas14):
    # Arrange: the step wrote its blob, then the study dropped the key; a blob no record of this study names is someone else's
    study = make_study(tmp_path)
    normalized_catalog.run(study)
    other = study.catalog.with_name("other.normalized.catalog")
    other.write_bytes(b"not this study's")

    # Act
    named = set(STEP["normalized_catalog"].outputs(study))

    # Assert
    assert named == {normalized_catalog.record_path(study), study.normalized_catalog_path}
    normalized_catalog.record_path(study).unlink()
    assert set(STEP["normalized_catalog"].outputs(study)) == set()


def _room(monkeypatch, free: dict) -> None:
    """Each folder's free bytes, by the folder's name; the step's own estimate of the blob is a few kilobytes here."""
    monkeypatch.setattr(normalized_catalog, "free_bytes", lambda folder: free[folder.name])
    monkeypatch.setattr(normalized_catalog, "floor_bytes", lambda study: 0)


def test_a_catalog_drive_without_room_writes_the_blob_in_the_overflow_folder(tmp_path, atlas14, monkeypatch):
    # Arrange
    study = make_study(tmp_path)
    overflow = tmp_path / "overflow"
    overflow.mkdir()
    object.__setattr__(study, "normalized_catalog_overflow", overflow)
    _room(monkeypatch, {"catalog": 0, "overflow": 10**12})

    # Act
    verdicts = normalized_catalog.run(study)

    # Assert: the blob in the overflow folder, the record naming it, nothing beside the catalog, and the skip removing it there
    written = overflow / study.normalized_catalog_path.name
    assert written.is_file() and not study.normalized_catalog_path.exists()
    assert normalized_catalog.written_path(study) == written
    assert [(v.check, v.grade) for v in verdicts] == [("normalized-catalog", "pass")]
    assert set(STEP["normalized_catalog"].outputs(study)) == {normalized_catalog.record_path(study), written}
    assert json.loads(normalized_catalog.record_path(study).read_text("utf-8"))["folder"] == "overflow"  # no machine path


def test_a_record_written_before_the_overflow_marker_still_names_its_blob(tmp_path):
    # Arrange: a record of an earlier run, its overflow folder as an absolute path
    study = make_study(tmp_path)
    overflow = tmp_path / "overflow"
    overflow.mkdir()
    normalized_catalog.record_path(study).parent.mkdir(parents=True, exist_ok=True)
    normalized_catalog.record_path(study).write_text(json.dumps({"catalog": "x.normalized.catalog", "folder": str(overflow)}), "utf-8")

    # Act / Assert
    assert normalized_catalog.written_path(study) == overflow / "x.normalized.catalog"


def test_no_room_anywhere_defers_the_blob_with_a_retrying_warning(tmp_path, atlas14, monkeypatch):
    # Arrange
    study = make_study(tmp_path)
    _room(monkeypatch, {"catalog": 0})

    # Act
    verdicts = normalized_catalog.run(study)

    # Assert
    assert [(v.gate, v.check, v.grade, v.retry) for v in verdicts] == [("catalog", "normalized-catalog", "warn", True)]
    assert "normalized_catalog_overflow" in verdicts[0].fix
    assert not study.normalized_catalog_path.exists() and not normalized_catalog.record_path(study).exists()


def test_an_unfillable_temperature_defers_the_blob_with_a_retrying_warning(tmp_path, atlas14, monkeypatch):
    # Arrange
    from stochastics import normalization

    study = make_study(tmp_path)
    _room(monkeypatch, {"catalog": 10**12})

    def refuse(*args, **kwargs):
        raise normalization.UnfilledTemperatureError("storm 0 holds 3 cells missing on some days but not all")

    monkeypatch.setattr(normalization, "normalize_blob", refuse)

    # Act
    verdicts = normalized_catalog.run(study)

    # Assert
    assert [(v.check, v.grade, v.retry) for v in verdicts] == [("normalized-catalog", "warn", True)]
    assert "storm 0" in verdicts[0].detail and "Rebuild" in verdicts[0].fix
    assert not any(study.catalog.parent.glob("*.normalized.catalog*"))


def test_an_overflow_folder_without_a_payload_is_refused(tmp_path):
    with pytest.raises(ValueError, match="normalized_catalog_overflow"):
        SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "basin.geojson", tmp_path / "domain.geojson",
                 tmp_path / "data", tmp_path / "out", catalog=tmp_path / "test.catalog", normalized_catalog_overflow=tmp_path)


def test_the_normalized_blob_and_its_record_do_not_depend_on_where_the_study_sits(tmp_path, atlas14):
    # Arrange: the same study in two folders
    for folder in ("here", "elsewhere"):
        (tmp_path / folder).mkdir()
    studies = [make_study(tmp_path / folder) for folder in ("here", "elsewhere")]

    # Act
    for study in studies:
        normalized_catalog.run(study)

    # Assert: the blob and its record are byte for byte the same, and name the normal grid by its place in the study and its digest
    blobs = [study.normalized_catalog_path.read_bytes() for study in studies]
    records = [normalized_catalog.record_path(study).read_text("utf-8") for study in studies]
    assert blobs[0] == blobs[1] and records[0] == records[1]
    import hashlib

    normalization = json.loads(records[0])["normalization"]
    assert "normal-grid/atlas14-100.npz" in normalization["normal_grid_source"]
    assert normalization["normal_grid_file_sha256"] == hashlib.sha256((studies[0].normals / "atlas14-100.npz").read_bytes()).hexdigest()
    assert json.dumps(str(tmp_path))[1:-1] not in records[0] and json.dumps(str(tmp_path))[1:-1] not in blobs[0].decode("latin-1")
