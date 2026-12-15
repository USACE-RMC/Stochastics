"""Small, post-timing source-cache audit tests using real ChunkCache fixtures."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from stochastics.gridded.cache import ChunkCache

YEAR = 2020
METADATA = b'{"zarr_consolidated_format":1}'
CHUNK_KEY = "APCP_surface/0.0.0"
ABSENT_KEY = "APCP_surface/0.0.1"
CHUNK = b"AAAA"


def _audit_module() -> ModuleType:
    script = Path(__file__).resolve().parents[2] / "scripts/verify_source_cache.py"
    spec = importlib.util.spec_from_file_location("verify_source_cache", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed(root: Path, *, include_chunk: bool = True, include_metadata: bool = True,
          transport: str = "same") -> ChunkCache:
    cache = ChunkCache(root)
    etag = f'"{transport}"'
    modified = "2020-01-02T00:00:00Z" if transport == "new" else "2020-01-01T00:00:00Z"
    if include_metadata:
        cache.put_object(YEAR, ".zmetadata", METADATA, etag, modified)
    if include_chunk:
        cache.put_object(YEAR, CHUNK_KEY, CHUNK, etag, modified)
    cache.record_absent(YEAR, ABSENT_KEY)
    cache.flush(YEAR)
    cache.write_snapshot({YEAR: {
        "zmetadata_sha256": hashlib.sha256(METADATA).hexdigest(),
        "etag": etag,
        "last_modified": modified,
    }})
    return cache


def _run(reference: ChunkCache, fresh: ChunkCache, report: Path) -> tuple[int, dict]:
    outcome = _audit_module().audit(reference, fresh, report)
    return outcome, json.loads(report.read_text(encoding="utf-8"))


def test_matching_bytes_absences_and_reference_extras_pass_with_transport_differences(tmp_path: Path) -> None:
    reference = _seed(tmp_path / "reference", transport="old")
    fresh = _seed(tmp_path / "fresh", transport="new")
    reference.put_object(YEAR, "unused/0", b"EXTRA", '"old"', "2020-01-01T00:00:00Z")
    reference.record_absent(YEAR, "unused/1")
    reference.flush(YEAR)
    reference.put_object(2019, ".zmetadata", METADATA, '"old"', "2020-01-01T00:00:00Z")
    reference.flush(2019)
    reference.write_snapshot({2019: {
        "zmetadata_sha256": hashlib.sha256(METADATA).hexdigest(),
        "etag": '"old"',
        "last_modified": "2020-01-01T00:00:00Z",
    }})

    outcome, report = _run(reference, fresh, tmp_path / "audit.json")

    assert outcome == 0 and report["summary"]["status"] == "pass"
    assert report["summary"]["mismatches"] == 0
    assert report["summary"]["fresh_objects"] == report["summary"]["fresh_objects_verified"] == 2
    assert report["summary"]["reference_objects_verified"] == 2
    assert report["summary"]["fresh_absences"] == report["summary"]["fresh_absences_verified"] == 1
    assert report["summary"]["reference_absences_verified"] == 1
    assert report["summary"]["fresh_bytes_verified"] == len(METADATA) + len(CHUNK)
    assert report["summary"]["reference_extra_objects"] == 2
    assert report["summary"]["reference_extra_absences"] == 1
    assert report["summary"]["transport_differences"] >= 2
    assert {finding["code"] for finding in report["findings"]} >= {
        "snapshot_transport_metadata_differs", "object_transport_metadata_differs",
        "snapshot_year", "object", "absence",
    }


def test_same_size_corrupt_fresh_bytes_fail_sha_verification(tmp_path: Path) -> None:
    reference = _seed(tmp_path / "reference")
    fresh = _seed(tmp_path / "fresh")
    fresh.object_path(YEAR, CHUNK_KEY).write_bytes(b"BBBB")

    outcome, report = _run(reference, fresh, tmp_path / "audit.json")

    assert outcome == 1 and report["summary"]["status"] == "fail"
    findings = [item for item in report["findings"] if item["code"] == "fresh_object_bytes_invalid"]
    assert len(findings) == 1 and findings[0]["key"] == CHUNK_KEY
    assert findings[0]["actual_size"] == len(CHUNK)
    assert findings[0]["actual_sha256"] == hashlib.sha256(b"BBBB").hexdigest()
    assert report["summary"]["fresh_objects_verified"] == 1


def test_missing_reference_object_fails_presence_comparison(tmp_path: Path) -> None:
    reference = _seed(tmp_path / "reference", include_chunk=False)
    fresh = _seed(tmp_path / "fresh")

    outcome, report = _run(reference, fresh, tmp_path / "audit.json")

    assert outcome == 1 and report["summary"]["status"] == "fail"
    assert any(item["code"] == "object_missing_in_reference" and item["key"] == CHUNK_KEY
               and item["reference_state"] == "unrecorded" for item in report["findings"])


def test_malformed_metadata_pin_fails(tmp_path: Path) -> None:
    reference = _seed(tmp_path / "reference")
    fresh = _seed(tmp_path / "fresh")
    snapshot = fresh.dataset_dir / "stores.json"
    document = json.loads(snapshot.read_text(encoding="utf-8"))
    document["stores"][str(YEAR)]["zmetadata_sha256"] = "not-a-sha256"
    snapshot.write_text(json.dumps(document), encoding="utf-8")

    outcome, report = _run(reference, fresh, tmp_path / "audit.json")

    assert outcome == 1 and report["summary"]["status"] == "fail"
    assert any(item["code"] == "fresh_zmetadata_pin_malformed" for item in report["findings"])


def test_present_store_missing_metadata_object_fails(tmp_path: Path) -> None:
    reference = _seed(tmp_path / "reference")
    fresh = _seed(tmp_path / "fresh", include_metadata=False)

    outcome, report = _run(reference, fresh, tmp_path / "audit.json")

    assert outcome == 1 and report["summary"]["status"] == "fail"
    assert any(item["code"] == "fresh_present_store_missing_zmetadata" for item in report["findings"])

def test_missing_metadata_pin_reports_audit_error(tmp_path: Path, monkeypatch) -> None:
    reference = _seed(tmp_path / "reference")
    fresh = _seed(tmp_path / "fresh")
    snapshot = fresh.dataset_dir / "stores.json"
    document = json.loads(snapshot.read_text(encoding="utf-8"))
    del document["stores"][str(YEAR)]["zmetadata_sha256"]
    snapshot.write_text(json.dumps(document), encoding="utf-8")
    report_path = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", [
        "verify_source_cache.py", "--reference-cache", str(reference.root),
        "--fresh-cache", str(fresh.root), "--report", str(report_path),
    ])

    outcome = _audit_module().main()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert outcome == 2 and report["status"] == "error"
    assert "zmetadata_sha256" in report["error"]


@pytest.mark.parametrize("side", ["fresh", "reference"])
def test_declared_absence_with_physical_object_fails(tmp_path: Path, side: str) -> None:
    """A file at an absent key is visible to physical-store readers despite the manifest."""
    reference = _seed(tmp_path / "reference")
    fresh = _seed(tmp_path / "fresh")
    cache = fresh if side == "fresh" else reference
    cache.object_path(YEAR, ABSENT_KEY).write_bytes(b"STRAY")

    outcome, report = _run(reference, fresh, tmp_path / "audit.json")

    assert outcome == 1 and report["summary"]["status"] == "fail"
    findings = [item for item in report["findings"]
                if item["code"] == f"{side}_absence_has_physical_path"]
    assert len(findings) == 1 and findings[0]["year"] == YEAR
    assert findings[0]["key"] == ABSENT_KEY
    assert findings[0]["actual_size"] == len(b"STRAY")
    assert report["summary"][f"{side}_absences_verified"] == 0
