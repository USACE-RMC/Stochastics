"""The POT record written from one read of the archive, bit for bit against the extractor's 144-hour spans."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.gridded.conventions import FILL_VALUE

from stochastics.study.sst_steps import archive_pass, day_cube, hour_pass
from stochastics.study.sst_steps.qaqc import QaqcSettings

HOUR = np.timedelta64(3600, "s")
SHAPE = (6, 7)


class FakeExtractor:
    """Sampled cells of a grid, served as ``StormExtractor.grid_counts`` serves them and mapped as ``to_grid`` maps them."""

    def __init__(self, sampled: np.ndarray, source_index: np.ndarray, first: str) -> None:
        self.sampled, self.first = sampled, np.datetime64(first, "s")
        flat = source_index.reshape(-1)
        self.position = np.where(flat >= 0, np.cumsum(flat >= 0) - 1, sampled.shape[1])
        self.sampled_cells = sampled.shape[1]

    def to_grid(self, counts: np.ndarray) -> np.ndarray:
        return counts[:, self.position].reshape(counts.shape[0], *SHAPE)

    def grid_counts(self, start, hours):
        i = int((np.datetime64(start, "s") - self.first) // HOUR)
        gathered = np.concatenate([self.sampled[i:i + hours], np.full((hours, 1), FILL_VALUE, dtype=np.int16)], axis=1)
        return np.datetime64(start, "s") + np.arange(1, hours + 1) * HOUR, self.to_grid(gathered)


def old_record(extractor, folder, days: int, record_days: int, sampling) -> None:
    """The daily totals and the hourly record as ``day_cube.run`` and ``hour_pass.run`` wrote them from the extractor."""
    folder.mkdir(parents=True)
    sampled = sampling.source_index >= 0
    report = day_cube.day_totals(extractor, day_cube.FIRST_DAY, days, folder / "day_counts.npy", folder / "day_flags.csv", sampled=sampled)
    report |= {"first_day": day_cube.FIRST_DAY, "last_day": day_cube.LAST_DAY, "sampling_map": sampling.fingerprint}
    (folder / "day_counts.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", "utf-8", newline="\n")
    writer = hour_pass.RecordWriter(folder / "hourly", SHAPE)
    first, missing, corrected = np.datetime64(f"{day_cube.FIRST_DAY}T00", "s"), 0, 0
    for day0 in range(0, record_days, day_cube.CHUNK_DAYS):
        span = min(day_cube.CHUNK_DAYS, record_days - day0)
        hourly, _, lost, fixed = day_cube.screened_hours(extractor, first + np.timedelta64(day0 * 86400, "s"), span * 24, QaqcSettings(), sampled)
        writer.write(hourly)
        missing, corrected = missing + lost, corrected + fixed
    writer.close({"sampling_map": sampling.fingerprint, "missing_cell_hours": missing, "corrected_cell_hours": corrected})


@pytest.mark.parametrize("cuts", [[144], [1, 143, 7, 300], [50] * 30])
def test_the_record_from_one_read_is_the_record_of_the_extractor_spans(tmp_path, monkeypatch, cuts):
    # Arrange: 13 days of sampled counts with gaps, a dead hour and spikes the screen corrects or flags; the daily record ends a day early.
    monkeypatch.setattr(day_cube, "LAST_DAY", "1979-02-12")
    monkeypatch.setattr(hour_pass, "RECORD_DAYS", 13)
    rng = np.random.default_rng(len(cuts))
    source_index = np.arange(SHAPE[0] * SHAPE[1]).reshape(SHAPE)
    source_index[0, :3] = -1
    cells = int((source_index >= 0).sum())
    sampled = np.where(rng.random((13 * 24 + 5, cells)) < 0.4, rng.integers(0, 60, (13 * 24 + 5, cells)), 0).astype(np.int16)
    sampled[rng.random(sampled.shape) < 0.01] = FILL_VALUE
    sampled[40] = FILL_VALUE
    sampled[100, 10] = int(round(7.0 / day_cube.COUNT_TO_IN))
    sampled[300, 20] = int(round(7.0 / day_cube.COUNT_TO_IN))
    sampled[200:205, 5:9] = int(round(9.0 / day_cube.COUNT_TO_IN))
    extractor = FakeExtractor(sampled, source_index, "1979-02-01T00")
    sampling = SimpleNamespace(shape=SHAPE, source_index=source_index, fingerprint="f" * 64)
    old_record(extractor, tmp_path / "old", 12, 13, sampling)
    study = SimpleNamespace(pot_dir=tmp_path / "new")
    stamps = np.datetime64("1979-02-01T01", "s") + np.arange(sampled.shape[0]) * HOUR

    # Act: the stamps arrive in uneven runs, as time chunks of the stores do.
    spans = archive_pass.RecordSpans(extractor, archive_pass.RecordBuilder(study, sampling))
    begin = 0
    for size in cuts * 40:
        if begin >= stamps.size:
            break
        spans.add(stamps[begin:begin + size], sampled[begin:begin + size])
        begin += size
    spans.finish()

    # Assert
    for name in ("day_counts.npy", "day_flags.csv", "day_counts.json", "hourly/record.zst", "hourly/record_index.npy", "hourly/record.json"):
        assert (tmp_path / "new" / name).read_bytes() == (tmp_path / "old" / name).read_bytes(), name
    with (tmp_path / "old" / "day_flags.csv").open(encoding="utf-8") as handle:
        flags = list(csv.reader(handle))[1:]
    screen = json.loads((tmp_path / "new" / "hourly" / "record_screen.json").read_text("utf-8"))
    manifest = json.loads((tmp_path / "old" / "hourly" / "record.json").read_text("utf-8"))
    assert flags and screen["corrected_cell_hours"] == manifest["corrected_cell_hours"] > 0
    assert screen["missing_cell_hours"] == manifest["missing_cell_hours"] > json.loads((tmp_path / "old" / "day_counts.json").read_text("utf-8"))["missing_cell_hours"]
    assert screen["flagged_cell_hours"] >= len(flags)
    assert all((study.pot_dir / name).exists() for name in archive_pass.RECORD_FILES)


def test_a_stamp_no_store_holds_is_refused(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.setattr(hour_pass, "RECORD_DAYS", 7)
    source_index = np.arange(SHAPE[0] * SHAPE[1]).reshape(SHAPE)
    sampled = np.zeros((7 * 24, source_index.size), dtype=np.int16)
    extractor = FakeExtractor(sampled, source_index, "1979-02-01T00")
    spans = archive_pass.RecordSpans(extractor, archive_pass.RecordBuilder(SimpleNamespace(pot_dir=tmp_path),
                                                                           SimpleNamespace(shape=SHAPE, source_index=source_index, fingerprint="f")))
    stamps = np.datetime64("1979-02-01T01", "s") + np.arange(7 * 24) * HOUR

    # Act and assert: a gap of one hour, and a record that ends early.
    spans.add(stamps[:10], sampled[:10])
    with pytest.raises(ValueError, match="No present store holds stamp 1979-02-01T11"):
        spans.add(stamps[11:20], sampled[11:20])
    with pytest.raises(ValueError, match="No present store holds stamp 1979-02-01T11"):
        spans.finish()


def _spec():
    from stochastics.gridded.aorc import ArraySpec

    return ArraySpec("APCP_surface", (4, 4, 4), (4, 2, 2), "<i2", -1, "zstd", ".", {})


def _frame(values: np.ndarray) -> bytes:
    import zstandard

    return zstandard.ZstdCompressor().compress(np.ascontiguousarray(values, dtype="<i2").tobytes())


class Objects:
    """An object source of fixed bytes by key."""

    def __init__(self, objects):
        self.objects = objects

    def get(self, year, key, required=False):
        return self.objects[key]


def test_a_tile_read_after_another_on_one_thread_leaves_the_first_unchanged():
    # Arrange
    spec = _spec()
    first, second = np.arange(16, dtype="<i2").reshape(4, 2, 2), 100 + np.arange(16, dtype="<i2").reshape(4, 2, 2)
    source = Objects({spec.chunk_key((0, 0, 0)): _frame(first), spec.chunk_key((0, 0, 1)): _frame(second)})
    cells = (np.array([0, 1]), np.array([1, 0]))

    # Act
    a_stack, a_record, _ = archive_pass.read_tile(source, 1980, spec, 0, (0, 0), cells, np.array([0, 3]), 4)
    archive_pass.read_tile(source, 1980, spec, 0, (0, 1), cells, np.array([0, 3]), 4)

    # Assert
    assert a_stack.tolist() == first[:, [0, 1], [1, 0]].tolist()
    assert a_record.tolist() == first.reshape(4, -1)[:, [0, 3]].tolist()


def test_a_cached_stack_tile_that_does_not_decode_is_read_from_the_store_and_a_record_tile_stops():
    # Arrange
    import zstandard

    spec = _spec()
    good = np.arange(16, dtype="<i2").reshape(4, 2, 2)
    key = spec.chunk_key((0, 0, 0))  # noqa: F841 - the key the cache below is asked for

    class Cache:
        def read_object(self, year, key):
            return b"not a zstd frame"

    class Store:
        def get(self, year, key):
            return SimpleNamespace(data=_frame(good))

    source = archive_pass.CacheFirst(Cache(), Store())

    # Act
    stack_values, _, _ = archive_pass.read_tile(source, 1980, spec, 0, (0, 0), (np.array([0]), np.array([0])), None, 4)

    # Assert
    assert stack_values.tolist() == good[:, [0], [0]].tolist()
    with pytest.raises(zstandard.ZstdError):
        archive_pass.read_tile(source, 1980, spec, 0, (0, 0), None, np.array([0]), 4)
