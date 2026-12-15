"""Event-manifest contract tests: identifiers, table checks, and the companion files."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from stochastics._salts import EVENT_ID_CONTEXT
from stochastics.gridded import manifest

FINGERPRINT = "96cd0cf2e415d08c6b9606352d500c4fc01e54ae287c0e7afd013a0db8a15cee"
PINNED_EVENT_ID = "3df3fec82a0906bedba7d5a96a2538f0d6f64491ae1f541a2a30ad329832708f"


def _columns(rows: int = 3) -> dict[str, np.ndarray]:
    storms = np.arange(rows, dtype=np.int32)
    placements = (np.arange(rows, dtype=np.int32) + 1) * 100
    multipliers = np.ones(rows, dtype=np.float64)
    return {
        "event_id": manifest.event_ids(FINGERPRINT, storms, placements, multipliers),
        "storm_index": storms,
        "storm_date": np.array([f"2016-03-0{i + 1}T12:00:00" for i in range(rows)], dtype=object),
        "placement_index": placements,
        "placement_row": placements // 439,
        "placement_col": placements % 439,
        "multiplier": multipliers,
        "weight": np.full(rows, 1.0 / rows),
        "stratum": np.array(["0"] * rows, dtype=object),
        "design": np.array(["uniform-mc"] * rows, dtype=object),
        "catalog_fingerprint": np.array([FINGERPRINT] * rows, dtype=object),
        "basin_average_depth": np.linspace(1.0, 3.0, rows),
        "aep_annual": np.linspace(0.5, 0.01, rows),
    }


def _metadata() -> dict[str, object]:
    return {
        "contract": manifest.MANIFEST_CONTRACT,
        "version": manifest.MANIFEST_CONTRACT_VERSION,
        "lambda_basin": 0.5126,
        "basin_hit_probability": 1.0,
        "depth_unit": "in",
        "normalization": "self-normalized-within-stratum",
        "generator": "test",
        "generator_version": "0.0",
    }


def test_event_id_matches_hand_computed_bytes() -> None:
    parts = []
    for text in (EVENT_ID_CONTEXT, FINGERPRINT):
        data = text.encode("utf-8")
        parts.append(struct.pack("<i", len(data)))
        parts.append(data)
    digest = hashlib.sha256(b"".join(parts))
    digest.update(struct.pack("<i", 7))
    digest.update(struct.pack("<i", 12345))
    digest.update(struct.pack("<d", 1.0))
    assert manifest.event_id(FINGERPRINT, 7, 12345, 1.0) == digest.hexdigest() == PINNED_EVENT_ID


def test_event_ids_match_scalar_loop() -> None:
    storms = np.array([0, 5, 1377], dtype=np.int32)
    placements = np.array([0, 40000, 120724], dtype=np.int32)
    multipliers = np.array([1.0, 1.0, 2.5])
    vector = manifest.event_ids(FINGERPRINT, storms, placements, multipliers)
    scalar = [manifest.event_id(FINGERPRINT, int(s), int(p), float(m))
              for s, p, m in zip(storms, placements, multipliers)]
    assert vector.tolist() == scalar


def test_event_id_rejects_bad_fingerprint() -> None:
    with pytest.raises(ValueError, match="hexadecimal"):
        manifest.event_id("not-a-fingerprint", 0, 0, 1.0)


def test_manifest_table_round_trip() -> None:
    table = manifest.manifest_table(_columns())
    assert table.schema.equals(manifest.MANIFEST_SCHEMA)
    assert table.num_rows == 3


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.pop("weight"), "must be exactly"),
        (lambda c: c.update(weight=c["weight"].astype(np.float32)), "one-dimensional"),
        (lambda c: c.update(weight=np.array([-0.1, 0.5, 0.6])), "non-negative"),
        (lambda c: c.update(design=np.array(["mystery"] * 3, dtype=object)), "Unknown designs"),
        (lambda c: c["catalog_fingerprint"].__setitem__(0, "f" * 64), "one catalog"),
        (lambda c: c["event_id"].__setitem__(1, "0" * 64), "does not match"),
        (lambda c: c["storm_date"].__setitem__(2, "2016-03-03 12:00"), "YYYY-MM-DDTHH:MM:SS"),
        (lambda c: c.update(aep_annual=np.array([0.5, np.nan, 0.01])), "finite"),
    ],
)
def test_manifest_table_rejects_contract_violations(mutate, message) -> None:
    columns = _columns()
    mutate(columns)
    with pytest.raises(ValueError, match=message):
        manifest.manifest_table(columns)


def test_write_and_read_round_trip(tmp_path) -> None:
    table = manifest.manifest_table(_columns())
    parquet_path, csv_path = manifest.write_event_manifest(tmp_path / "toy", table, _metadata())
    assert parquet_path.name == "toy.events.parquet"
    assert csv_path.name == "toy.events.csv"
    columns, metadata = manifest.read_event_manifest(parquet_path)
    assert list(columns) == manifest.MANIFEST_SCHEMA.names
    assert metadata["lambda_basin"] == pytest.approx(0.5126)
    assert isinstance(metadata["lambda_basin"], float)
    np.testing.assert_array_equal(columns["storm_index"], np.arange(3, dtype=np.int32))
    text = csv_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0].startswith("# basin_hit_probability: ")
    assert lines[len(_metadata())] == ",".join(manifest.MANIFEST_SCHEMA.names)
    assert "\r" not in text
    assert len(lines) == len(_metadata()) + 1 + 3


def test_write_is_byte_deterministic(tmp_path) -> None:
    table = manifest.manifest_table(_columns())
    first_parquet, first_csv = manifest.write_event_manifest(tmp_path / "a", table, _metadata())
    second_parquet, second_csv = manifest.write_event_manifest(tmp_path / "b", table, _metadata())
    assert first_parquet.read_bytes() == second_parquet.read_bytes()
    assert first_csv.read_bytes() == second_csv.read_bytes()


def test_write_rejects_bad_metadata(tmp_path) -> None:
    table = manifest.manifest_table(_columns())
    bad = _metadata()
    bad["normalization"] = "sometimes"
    with pytest.raises(ValueError, match="normalization"):
        manifest.write_event_manifest(tmp_path / "toy", table, bad)
    incomplete = _metadata()
    del incomplete["depth_unit"]
    with pytest.raises(ValueError, match="lacks"):
        manifest.write_event_manifest(tmp_path / "toy", table, incomplete)


def test_read_rejects_other_contract(tmp_path) -> None:
    import json

    import pyarrow.parquet as pq

    table = pa.table({"event_id": pa.array(["x"], pa.string())})
    annotated = table.replace_schema_metadata(
        {"stochastics": json.dumps({"contract": "something.else", "version": "1.0"})})
    path = tmp_path / "other.events.parquet"
    pq.write_table(annotated, str(path))
    with pytest.raises(ValueError, match="does not follow contract"):
        manifest.read_event_manifest(path)


@pytest.mark.parametrize("kind", ["parquet", "csv"])
def test_failed_overlapping_manifest_writer_cannot_publish_its_bytes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """Each manifest file keeps its own completed bytes across another writer's failed sync."""
    outer = manifest.manifest_table(_columns(3))
    inner = manifest.manifest_table(_columns(2))
    metadata = _metadata()
    expected_parquet, expected_csv = manifest.write_event_manifest(tmp_path / "expected", outer, metadata)
    inner_parquet, inner_csv = manifest.write_event_manifest(tmp_path / "inner", inner, metadata)
    expected = expected_parquet if kind == "parquet" else expected_csv
    different = inner_parquet if kind == "parquet" else inner_csv
    assert expected.read_bytes() != different.read_bytes()

    stem = tmp_path / "target"
    destination = tmp_path / f"target.events.{kind}"
    replace = manifest.replace_with_retry
    sync = manifest.os.fsync
    entered = False
    sync_calls = 0

    def fail_inner_sync(descriptor: int) -> None:
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == (1 if kind == "parquet" else 2):
            raise OSError("nested sync failure")
        sync(descriptor)

    def overlap(source: Path, target: Path, *args, **kwargs) -> None:
        nonlocal entered
        if Path(target) == destination and not entered:
            entered = True
            monkeypatch.setattr(manifest.os, "fsync", fail_inner_sync)
            try:
                with pytest.raises(OSError, match="nested sync failure"):
                    manifest.write_event_manifest(stem, inner, metadata)
            finally:
                monkeypatch.setattr(manifest.os, "fsync", sync)
        replace(source, target, *args, **kwargs)

    monkeypatch.setattr(manifest, "replace_with_retry", overlap)
    manifest.write_event_manifest(stem, outer, metadata)

    assert entered
    assert destination.read_bytes() == expected.read_bytes()
    assert not list(tmp_path.glob("target.events.*.partial"))
