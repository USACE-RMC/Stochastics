"""Tests for candidate tables, their Parquet and CSV files, scan identifiers, and year checkpoints."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from stochastics._salts import SCAN_ID_CONTRACT# noqa: E402
from stochastics.gridded.candidates import (  # noqa: E402
    CANDIDATE_CONTRACT,
    CANDIDATE_SCHEMA,
    CHECKPOINT_CONTRACT,
    CONTRACT_VERSION,
    candidate_table,
    combine_years,
    completed_years,
    load_year_checkpoint,
    read_candidates,
    scan_id,
    scan_inputs_fingerprint,
    write_candidates,
    write_year_checkpoint,
)
from stochastics.gridded.conventions import DecodeConvention  # noqa: E402
import stochastics.gridded.candidates as candidate_module  # noqa: E402

HOUR = np.timedelta64(3600, "s")
GEOMETRY = "a" * 64
INPUTS = "b" * 64
METADATA_SHA256 = hashlib.sha256(b"store metadata").hexdigest()
CHUNK_SHA256 = hashlib.sha256(b"precipitation chunk").hexdigest()
CONTRACT_COLUMNS = [
    ("window_start", "timestamp[s]"), ("duration_h", "int16"), ("n_missing_stamps", "int16"),
    ("n_partial_stamps", "int16"), ("home_mean_binary_mm", "double"), ("best_mean_binary_mm", "double"),
    ("best_row_binary", "int32"), ("best_col_binary", "int32"), ("best_mean_binary_s4_mm", "double"),
    ("best_row_binary_s4", "int32"), ("best_col_binary_s4", "int32"), ("home_mean_fraction_mm", "double"),
    ("best_mean_fraction_mm", "double"), ("best_row_fraction", "int32"), ("best_col_fraction", "int32"),
    ("n_valid_binary", "int32"), ("n_valid_binary_s4", "int32"), ("n_valid_fraction", "int32"),
]


def _columns(first: str, hours: int, seed: int, duration: int = 72) -> dict[str, np.ndarray]:
    """Return seeded candidate columns for consecutive hourly window starts."""
    rng = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {"window_start": np.datetime64(first, "s") + np.arange(hours) * HOUR}
    for name, type_name in CONTRACT_COLUMNS[1:]:
        if name == "duration_h":
            columns[name] = np.full(hours, duration, dtype=np.int16)
        elif type_name == "int16":
            columns[name] = rng.integers(0, duration + 1, size=hours).astype(np.int16)
        elif type_name == "int32":
            columns[name] = rng.integers(0, 100_000, size=hours).astype(np.int32)
        else:
            columns[name] = rng.gamma(0.5, 20.0, size=hours)
    return columns


def _metadata(table: Any, **overrides: Any) -> dict[str, Any]:
    """Return contract metadata that matches a candidate table."""
    starts = table.column("window_start").to_numpy()
    metadata: dict[str, Any] = {
        "contract": CANDIDATE_CONTRACT, "version": CONTRACT_VERSION, "decode": "legacy-float32",
        "duration_h": int(table.column("duration_h").to_numpy()[0]), "geometry_fingerprint": GEOMETRY,
        "inputs_fingerprint": INPUTS, "generator": "stochastics.forcing.scan", "generator_version": "0.1.0",
        "first_start": str(starts[0]), "last_start": str(starts[-1]),
    }
    metadata.update(overrides)
    return metadata


def _entry_lines(year: int) -> list[str]:
    """Return the sorted input entry lines of one synthetic year, including a read of the next year's store."""
    return sorted([f"{year} .zmetadata {METADATA_SHA256}", f"{year} APCP_surface/0.0.0 {CHUNK_SHA256}",
                   f"{year} APCP_surface/0.0.1 absent", f"{year + 1} .zmetadata {METADATA_SHA256}"])


def _fingerprint(lines: list[str]) -> str:
    """Return the closed-form inputs fingerprint: SHA-256 of the sorted unique lines joined with LF."""
    return hashlib.sha256("\n".join(sorted(set(lines))).encode("utf-8")).hexdigest()


def _summary(entries_year: int = 1980, **overrides: Any) -> dict[str, Any]:
    """Return a valid per-year checkpoint summary whose inputs fingerprint matches its entry lines."""
    lines = _entry_lines(entries_year)
    summary: dict[str, Any] = {"n_missing_stamps": 1, "n_partial_stamps": 2, "fft_direct_gate": 3.5e-15,
                               "home_identity_gate": 0.0, "input_entries": lines,
                               "inputs_fingerprint": _fingerprint(lines)}
    summary.update(overrides)
    return summary


def test_schema_matches_the_contract_columns() -> None:
    """Column names and order follow contract Section 5; window_start is timestamp[s] in memory and milliseconds in Parquet."""
    assert [(field.name, str(field.type)) for field in CANDIDATE_SCHEMA] == CONTRACT_COLUMNS
    assert (CANDIDATE_CONTRACT, CHECKPOINT_CONTRACT, CONTRACT_VERSION) == (
        "stochastics.forcing.candidates", "stochastics.forcing.scan-checkpoint", "1.0")


def test_candidate_table_builds_the_contract_schema() -> None:
    """Valid columns become a table with the contract schema and unchanged values."""
    columns = _columns("2015-01-01T00", 24, 1)
    table = candidate_table(columns)
    assert table.schema.equals(CANDIDATE_SCHEMA) and table.num_rows == 24
    for name, values in columns.items():
        assert np.array_equal(table.column(name).to_numpy(), values)


Mutation = Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]


@pytest.mark.parametrize(("mutate", "message"), [
    (lambda c: {k: v for k, v in c.items() if k != "n_valid_fraction"}, "n_valid_fraction"),
    (lambda c: {**c, "extra": c["duration_h"]}, "extra"),
    (lambda c: dict(reversed(list(c.items()))), "order"),
    (lambda c: {**c, "duration_h": c["duration_h"].astype(np.int64)}, "duration_h"),
    (lambda c: {**c, "best_row_fraction": c["best_row_fraction"][:-1]}, "rows"),
    (lambda c: {**c, "home_mean_binary_mm": c["home_mean_binary_mm"].reshape(-1, 1)}, "home_mean_binary_mm"),
    (lambda c: {**c, "window_start": c["window_start"] + np.where(np.arange(6) >= 3, HOUR, 0 * HOUR)}, "one hour"),
    (lambda c: {**c, "window_start": c["window_start"][::-1].copy()}, "one hour"),
    (lambda c: {**c, "window_start": c["window_start"] + np.timedelta64(60, "s")}, "whole hours"),
    (lambda c: {k: v[:0] for k, v in c.items()}, "at least one row"),
])
def test_candidate_table_rejects_malformed_columns(mutate: Mutation, message: str) -> None:
    """Names, order, types, lengths, and hourly starts are all checked."""
    with pytest.raises(ValueError, match=message):
        candidate_table(mutate(_columns("2015-01-01T00", 6, 1)))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_candidate_table_rejects_non_finite_means(value: float) -> None:
    """A NaN or infinite mean raises ValueError naming its column."""
    columns = _columns("2015-01-01T00", 6, 1)
    columns["best_mean_fraction_mm"][3] = value
    with pytest.raises(ValueError, match="best_mean_fraction_mm"):
        candidate_table(columns)


def test_written_files_are_deterministic_and_independent_of_chunking(tmp_path: Path) -> None:
    """Rewriting a table, re-chunking it, or reordering metadata keys changes no byte."""
    table = candidate_table(_columns("2015-01-01T00", 500, 2))
    metadata = _metadata(table)
    write_candidates(table, tmp_path / "a.parquet", tmp_path / "a.csv", metadata)
    write_candidates(table, tmp_path / "b.parquet", tmp_path / "b.csv", metadata)
    chunked = pa.concat_tables([table.slice(0, 123), table.slice(123)])
    assert chunked.column(0).num_chunks == 2
    write_candidates(chunked, tmp_path / "c.parquet", tmp_path / "c.csv", dict(reversed(list(metadata.items()))))
    for suffix in ("parquet", "csv"):
        first = (tmp_path / f"a.{suffix}").read_bytes()
        assert first == (tmp_path / f"b.{suffix}").read_bytes() == (tmp_path / f"c.{suffix}").read_bytes()
    assert not list(tmp_path.glob("*.partial"))


def test_parquet_round_trip_restores_types_and_metadata(tmp_path: Path) -> None:
    """Reading restores timestamp[s] and the metadata; the file stores millisecond timestamps and an integer duration."""
    table = candidate_table(_columns("1979-02-01T00", 48, 3))
    metadata = _metadata(table)
    write_candidates(table, tmp_path / "t.parquet", tmp_path / "t.csv", metadata)
    restored, restored_metadata = read_candidates(tmp_path / "t.parquet")
    assert restored.schema.equals(CANDIDATE_SCHEMA)
    assert restored.equals(table)
    assert restored_metadata == metadata
    assert type(restored_metadata["duration_h"]) is int
    file_metadata = pq.read_metadata(str(tmp_path / "t.parquet"))
    stored = json.loads(file_metadata.metadata[b"stochastics"])
    assert stored["duration_h"] == 72 and type(stored["duration_h"]) is int
    logical = str(file_metadata.schema.column(0).logical_type)
    assert "timeUnit=milliseconds" in logical and "isAdjustedToUTC=false" in logical


def test_csv_twin_lists_metadata_header_and_round_trip_values(tmp_path: Path) -> None:
    """The CSV holds sorted metadata lines, the header, hourly starts, and repr floats with LF endings."""
    columns = {
        "window_start": np.array(["2015-01-01T00", "2015-01-01T01", "2015-01-01T02"], dtype="datetime64[s]"),
        "duration_h": np.array([72, 72, 72], dtype=np.int16),
        "n_missing_stamps": np.array([0, 1, 72], dtype=np.int16),
        "n_partial_stamps": np.array([0, 2, 0], dtype=np.int16),
        "home_mean_binary_mm": np.array([0.1, 1e-300, 2.5]),
        "best_mean_binary_mm": np.array([12.375, 0.0, 3.0]),
        "best_row_binary": np.array([1, 2, 3], dtype=np.int32),
        "best_col_binary": np.array([4, 5, 6], dtype=np.int32),
        "best_mean_binary_s4_mm": np.array([0.30000000000000004, 7.0, 8.5]),
        "best_row_binary_s4": np.array([0, 4, 8], dtype=np.int32),
        "best_col_binary_s4": np.array([12, 16, 20], dtype=np.int32),
        "home_mean_fraction_mm": np.array([1.5, 2.25, 3.125]),
        "best_mean_fraction_mm": np.array([100.0, 1e20, 5e-324]),
        "best_row_fraction": np.array([7, 8, 9], dtype=np.int32),
        "best_col_fraction": np.array([10, 11, 12], dtype=np.int32),
        "n_valid_binary": np.array([92121] * 3, dtype=np.int32),
        "n_valid_binary_s4": np.array([5808] * 3, dtype=np.int32),
        "n_valid_fraction": np.array([90000] * 3, dtype=np.int32),
    }
    table = candidate_table(columns)
    write_candidates(table, tmp_path / "t.parquet", tmp_path / "t.csv", _metadata(table))
    expected = "\n".join([
        "# contract: stochastics.forcing.candidates",
        "# decode: legacy-float32",
        "# duration_h: 72",
        "# first_start: 2015-01-01T00:00:00",
        "# generator: stochastics.forcing.scan",
        "# generator_version: 0.1.0",
        f"# geometry_fingerprint: {GEOMETRY}",
        f"# inputs_fingerprint: {INPUTS}",
        "# last_start: 2015-01-01T02:00:00",
        "# version: 1.0",
        ",".join(name for name, _ in CONTRACT_COLUMNS),
        "2015-01-01T00,72,0,0,0.1,12.375,1,4,0.30000000000000004,0,12,1.5,100.0,7,10,92121,5808,90000",
        "2015-01-01T01,72,1,2,1e-300,0.0,2,5,7.0,4,16,2.25,1e+20,8,11,92121,5808,90000",
        "2015-01-01T02,72,72,0,2.5,3.0,3,6,8.5,8,20,3.125,5e-324,9,12,92121,5808,90000",
    ]) + "\n"
    assert (tmp_path / "t.csv").read_bytes() == expected.encode("utf-8")


@pytest.mark.parametrize(("overrides", "message"), [
    ({"contract": "stochastics.forcing.other"}, "contract"),
    ({"version": "2.0"}, "version"),
    ({"decode": "float32"}, "float32"),
    ({"first_start": "2015-01-01T01:00:00"}, "first_start"),
    ({"last_start": "2015-01-01T00:00:00"}, "last_start"),
    ({"duration_h": 24}, "duration_h"),
    ({"duration_h": "72"}, "duration_h"),
    ({"inputs_fingerprint": "xyz"}, "inputs_fingerprint"),
    ({"generator_version": 1}, "string"),
])
def test_write_candidates_validates_metadata(tmp_path: Path, overrides: dict[str, Any], message: str) -> None:
    """Metadata must match the contract and the table; nothing is written otherwise."""
    table = candidate_table(_columns("2015-01-01T00", 4, 4))
    with pytest.raises(ValueError, match=message):
        write_candidates(table, tmp_path / "t.parquet", tmp_path / "t.csv", _metadata(table, **overrides))
    assert not (tmp_path / "t.parquet").exists() and not (tmp_path / "t.csv").exists()


def test_write_candidates_requires_every_metadata_key(tmp_path: Path) -> None:
    """Each contract metadata key is required."""
    table = candidate_table(_columns("2015-01-01T00", 4, 4))
    metadata = _metadata(table)
    del metadata["generator"]
    with pytest.raises(ValueError, match="generator"):
        write_candidates(table, tmp_path / "t.parquet", tmp_path / "t.csv", metadata)


def test_read_candidates_rejects_files_of_other_contracts(tmp_path: Path) -> None:
    """Checkpoint files and Parquet files without contract metadata are not candidate tables."""
    table = candidate_table(_columns("1980-06-01T00", 5, 5))
    write_year_checkpoint(tmp_path / "work", 1980, table, _summary())
    with pytest.raises(ValueError, match="contract"):
        read_candidates(tmp_path / "work" / "years" / "1980.parquet")
    pq.write_table(table, str(tmp_path / "plain.parquet"))
    with pytest.raises(ValueError, match="metadata"):
        read_candidates(tmp_path / "plain.parquet")


def test_scan_id_hashes_canonical_json() -> None:
    """The scan identifier is the SHA-256 of sorted, compact JSON of its inputs and the contract version."""
    document = ('{"contract":"' + SCAN_ID_CONTRACT + '","decode":"legacy-float32","duration_h":72,'
                f'"first_start":"1979-02-01T00:00:00","geometry_fingerprint":"{GEOMETRY}",'
                '"last_start":"2024-12-31T23:00:00","version":"1.0"}')
    expected = hashlib.sha256(document.encode("utf-8")).hexdigest()
    assert scan_id(GEOMETRY, "legacy-float32", 72, "1979-02-01T00", "2024-12-31T23") == expected
    assert scan_id(GEOMETRY, DecodeConvention.LEGACY_FLOAT32, 72, np.datetime64("1979-02-01T00"),
                   np.datetime64("2024-12-31T23:00:00")) == expected
    variants = {
        scan_id("c" * 64, "legacy-float32", 72, "1979-02-01T00", "2024-12-31T23"),
        scan_id(GEOMETRY, "store-declared", 72, "1979-02-01T00", "2024-12-31T23"),
        scan_id(GEOMETRY, "legacy-float32", 24, "1979-02-01T00", "2024-12-31T23"),
        scan_id(GEOMETRY, "legacy-float32", 72, "1979-02-01T01", "2024-12-31T23"),
        scan_id(GEOMETRY, "legacy-float32", 72, "1979-02-01T00", "2024-12-31T22"),
    }
    assert expected not in variants and len(variants) == 5
    for arguments in [("A" * 64, "legacy-float32", 72, "1979-02-01T00", "2024-12-31T23"),
                      (GEOMETRY, "legacy-float32", 0, "1979-02-01T00", "2024-12-31T23"),
                      (GEOMETRY, "legacy-float32", 72, "2024-12-31T23", "1979-02-01T00"),
                      (GEOMETRY, "legacy-float32", 72, "1979-02-01T00:30", "2024-12-31T23")]:
        with pytest.raises(ValueError):
            scan_id(*arguments)


def test_scan_id_rejects_sub_second_starts() -> None:
    """A start with a fractional second raises ValueError instead of being truncated to the whole hour."""
    document = ('{"contract":"' + SCAN_ID_CONTRACT + '","decode":"legacy-float32","duration_h":72,'
                f'"first_start":"1979-02-01T00:00:00","geometry_fingerprint":"{GEOMETRY}",'
                '"last_start":"2024-12-31T23:00:00","version":"1.0"}')
    expected = hashlib.sha256(document.encode("utf-8")).hexdigest()
    first, last = "1979-02-01T00:00:00", np.datetime64("2024-12-31T23:00:00")
    assert scan_id(GEOMETRY, "legacy-float32", 72, first, last) == expected
    with pytest.raises(ValueError, match="whole hours"):
        scan_id(GEOMETRY, "legacy-float32", 72, "1979-02-01T00:00:00.5", last)
    with pytest.raises(ValueError, match="whole hours"):
        scan_id(GEOMETRY, "legacy-float32", 72, first, np.datetime64("2024-12-31T23:00:00.5"))


def test_year_checkpoints_round_trip(tmp_path: Path) -> None:
    """A checkpoint reloads its table and summary, and rewriting it changes no byte."""
    work = tmp_path / "work" / "scan"
    table = candidate_table(_columns("1980-03-01T00", 30, 6))
    write_year_checkpoint(work, 1980, table, _summary(note="kept"))
    assert completed_years(work) == frozenset({1980})
    loaded, summary = load_year_checkpoint(work, 1980)
    assert loaded.equals(table)
    assert summary == {"contract": CHECKPOINT_CONTRACT, "version": CONTRACT_VERSION, "year": 1980, "row_count": 30,
                       **_summary(note="kept")}
    json_bytes = (work / "years" / "1980.json").read_bytes()
    parquet_bytes = (work / "years" / "1980.parquet").read_bytes()
    assert json_bytes.endswith(b"\n") and b"\r" not in json_bytes and json.loads(json_bytes) == summary
    write_year_checkpoint(work, 1980, table, _summary(note="kept"))
    assert (work / "years" / "1980.json").read_bytes() == json_bytes
    assert (work / "years" / "1980.parquet").read_bytes() == parquet_bytes


def test_a_year_is_complete_only_when_both_files_exist(tmp_path: Path) -> None:
    """A year without its JSON or without its Parquet file is incomplete."""
    work = tmp_path / "scan"
    assert completed_years(work) == frozenset()
    table = candidate_table(_columns("1981-01-01T00", 10, 7))
    write_year_checkpoint(work, 1981, table, _summary())
    (work / "years" / "1981.json").unlink()
    assert completed_years(work) == frozenset()
    with pytest.raises(FileNotFoundError):
        load_year_checkpoint(work, 1981)
    write_year_checkpoint(work, 1981, table, _summary())
    (work / "years" / "1981.parquet").unlink()
    assert completed_years(work) == frozenset()


def test_year_checkpoint_rejects_rows_outside_the_year(tmp_path: Path) -> None:
    """Every window start of a year checkpoint lies in that year."""
    table = candidate_table(_columns("1980-12-31T22", 4, 8))
    with pytest.raises(ValueError, match="1981"):
        write_year_checkpoint(tmp_path, 1980, table, _summary())


@pytest.mark.parametrize(("overrides", "message"), [
    ({"n_missing_stamps": True}, "n_missing_stamps"),
    ({"fft_direct_gate": float("nan")}, "fft_direct_gate"),
    ({"inputs_fingerprint": "short"}, "inputs_fingerprint"),
    ({"inputs_fingerprint": "c" * 64}, "inputs_fingerprint"),
    ({"input_entries": None}, "input_entries"),
    ({"input_entries": _entry_lines(1980)[::-1]}, "input_entries"),
    ({"input_entries": ["1980 APCP_surface/0.0.0 maybe"]}, "input_entries"),
    ({"year": 1981}, "reserved"),
])
def test_year_checkpoint_validates_the_summary(tmp_path: Path, overrides: dict[str, Any], message: str) -> None:
    """Summary fields are typed, entry lines are sorted and match the fingerprint, and reserved names stay reserved."""
    table = candidate_table(_columns("1980-01-01T00", 3, 9))
    with pytest.raises(ValueError, match=message):
        write_year_checkpoint(tmp_path, 1980, table, _summary(**overrides))
    assert completed_years(tmp_path) == frozenset()
    assert not (tmp_path / "years" / "1980.parquet").exists()


@pytest.mark.parametrize("note", ["\udc80", {1: "one", "two": 2}], ids=["lone-surrogate", "mixed-key-types"])
def test_unencodable_summary_leaves_a_complete_year_intact(tmp_path: Path, note: object) -> None:
    """A rewrite whose summary cannot be encoded raises ValueError and leaves both files of the complete year untouched."""
    work = tmp_path / "scan"
    write_year_checkpoint(work, 1980, candidate_table(_columns("1980-03-01T00", 30, 6)), _summary())
    json_bytes = (work / "years" / "1980.json").read_bytes()
    parquet_bytes = (work / "years" / "1980.parquet").read_bytes()
    with pytest.raises(ValueError) as caught:
        write_year_checkpoint(work, 1980, candidate_table(_columns("1980-03-01T00", 30, 7)), _summary(note=note))
    assert (work / "years" / "1980.json").read_bytes() == json_bytes
    assert (work / "years" / "1980.parquet").read_bytes() == parquet_bytes
    assert completed_years(work) == frozenset({1980})
    assert "cannot be written as JSON" in str(caught.value)


def test_scan_inputs_fingerprint_unions_year_lines_whatever_the_completion_order(tmp_path: Path) -> None:
    """The scan fingerprint hashes the union of every year's lines, whatever order the years completed in."""
    year_1980 = candidate_table(_columns("1980-12-31T20", 4, 10))
    year_1981 = candidate_table(_columns("1981-01-01T00", 6, 11))
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    write_year_checkpoint(straight, 1980, year_1980, _summary(1980))
    write_year_checkpoint(straight, 1981, year_1981, _summary(1981))
    write_year_checkpoint(resumed, 1981, year_1981, _summary(1981))
    write_year_checkpoint(resumed, 1980, year_1980, _summary(1980, n_missing_stamps=5))
    write_year_checkpoint(resumed, 1980, year_1980, _summary(1980))
    union = set(_entry_lines(1980)) | set(_entry_lines(1981))
    assert len(union) == 7
    expected = _fingerprint(sorted(union))
    assert scan_inputs_fingerprint(straight, [1980, 1981]) == expected
    assert scan_inputs_fingerprint(resumed, [1981, 1980]) == expected
    assert expected not in {_fingerprint(_entry_lines(1980)), _fingerprint(_entry_lines(1981))}
    with pytest.raises(FileNotFoundError):
        scan_inputs_fingerprint(resumed, [1980, 1982])
    with pytest.raises(ValueError):
        scan_inputs_fingerprint(resumed, [])


def test_combined_table_is_contiguous_and_independent_of_resume_history(tmp_path: Path) -> None:
    """Years written in any order, with a recomputed year, combine to identical bytes, inputs fingerprint included."""
    year_1980 = candidate_table(_columns("1980-12-31T20", 4, 10))
    year_1981 = candidate_table(_columns("1981-01-01T00", 6, 11))
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    write_year_checkpoint(straight, 1980, year_1980, _summary())
    write_year_checkpoint(straight, 1981, year_1981, _summary(1981))
    write_year_checkpoint(resumed, 1981, year_1981, _summary(1981))
    write_year_checkpoint(resumed, 1980, year_1980, _summary(n_missing_stamps=5))
    write_year_checkpoint(resumed, 1980, year_1980, _summary())
    outputs = []
    for work in (straight, resumed):
        combined = combine_years(work, [1981, 1980])
        assert combined.num_rows == 10
        assert np.all(np.diff(combined.column("window_start").to_numpy().astype(np.int64)) == 3600)
        metadata = _metadata(combined, inputs_fingerprint=scan_inputs_fingerprint(work, [1981, 1980]))
        write_candidates(combined, work / "all.parquet", work / "all.csv", metadata)
        outputs.append(((work / "all.parquet").read_bytes(), (work / "all.csv").read_bytes()))
    assert outputs[0] == outputs[1]


def test_combine_years_rejects_gaps_missing_years_and_mixed_durations(tmp_path: Path) -> None:
    """Combining needs hourly continuity across years, every requested year, and one duration."""
    write_year_checkpoint(tmp_path / "gap", 1980, candidate_table(_columns("1980-12-31T20", 3, 12)), _summary())
    write_year_checkpoint(tmp_path / "gap", 1981, candidate_table(_columns("1981-01-01T00", 3, 13)), _summary())
    with pytest.raises(ValueError, match="gap"):
        combine_years(tmp_path / "gap", [1980, 1981])
    with pytest.raises(FileNotFoundError):
        combine_years(tmp_path / "gap", [1980, 1981, 1982])
    write_year_checkpoint(tmp_path / "mixed", 1980, candidate_table(_columns("1980-12-31T23", 1, 14)), _summary())
    write_year_checkpoint(tmp_path / "mixed", 1981, candidate_table(_columns("1981-01-01T00", 2, 15, duration=24)),
                          _summary())
    with pytest.raises(ValueError, match="duration"):
        combine_years(tmp_path / "mixed", [1980, 1981])
    with pytest.raises(ValueError):
        combine_years(tmp_path / "mixed", [])


@pytest.mark.parametrize("kind", ["parquet", "csv"])
def test_failed_overlapping_candidate_writer_cannot_publish_its_bytes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """A nested writer's failed sync cannot replace another writer's completed partial."""
    outer = candidate_table(_columns("2015-01-01T00", 4, 1))
    inner = candidate_table(_columns("2015-01-01T00", 4, 2))
    metadata = _metadata(outer)
    writer = candidate_module._write_parquet if kind == "parquet" else candidate_module._write_csv
    expected = tmp_path / f"expected.{kind}"
    different = tmp_path / f"inner.{kind}"
    destination = tmp_path / f"target.{kind}"
    writer(outer, expected, metadata)
    writer(inner, different, metadata)
    assert expected.read_bytes() != different.read_bytes()

    replace = candidate_module.replace_with_retry
    sync = candidate_module.os.fsync
    entered = False

    def fail_sync(descriptor: int) -> None:
        raise OSError("nested sync failure")

    def overlap(source: Path, target: Path, *args: Any, **kwargs: Any) -> None:
        nonlocal entered
        if Path(target) == destination and not entered:
            entered = True
            monkeypatch.setattr(candidate_module.os, "fsync", fail_sync)
            try:
                with pytest.raises(OSError, match="nested sync failure"):
                    writer(inner, destination, metadata)
            finally:
                monkeypatch.setattr(candidate_module.os, "fsync", sync)
        replace(source, target, *args, **kwargs)

    monkeypatch.setattr(candidate_module, "replace_with_retry", overlap)
    writer(outer, destination, metadata)

    assert entered
    assert destination.read_bytes() == expected.read_bytes()
    assert not list(tmp_path.glob("target.*.partial"))
