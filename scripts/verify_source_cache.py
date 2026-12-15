"""Verify a fresh AORC chunk cache against a reference after source acquisition.

Every fresh cached object and every matching reference object is SHA-256 checked
through ChunkCache.is_cached(verify=True). The audit reads one object at a time
with bounded buffers; reference-only keys and years are reported as coverage
extras, not failures. ETag and Last-Modified differences are recorded separately
from byte-identity failures. Run only after acquisition and timing have stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from stochastics.gridded.cache import ChunkCache, ObjectRecord

_YEAR_STORE = re.compile(r"^([0-9]{4})\.zarr$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _store_years(cache: ChunkCache) -> set[int]:
    """Discover only immediate year-store directories, including unlisted ones."""
    directory = cache.dataset_dir
    if not directory.is_dir():
        return set()
    years: set[int] = set()
    for child in directory.iterdir():
        match = _YEAR_STORE.fullmatch(child.name)
        if match is not None and child.is_dir():
            years.add(int(match.group(1)))
    return years


def _absent_keys(cache: ChunkCache, year: int) -> set[str]:
    """Enumerate absent keys from the validated manifest.

    ChunkCache has no public absent-key enumerator. All verification below uses
    its public is_absent/read_object APIs, including the pending-pin checks.
    """
    return set(cache._manifest(year).absent)


def _file_evidence(path: Path) -> dict[str, Any]:
    """Describe a failed object verification without loading its bytes at once."""
    try:
        size = path.stat().st_size
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return {"actual_size": size, "actual_sha256": digest.hexdigest()}
    except OSError as error:
        return {"file_error": f"{type(error).__name__}: {error}"}


def audit(reference: ChunkCache, fresh: ChunkCache, report: Path) -> int:
    """Write a complete finding stream and summary; return 0 only on full agreement."""
    reference_snapshot = reference.read_snapshot()
    fresh_snapshot = fresh.read_snapshot()
    fresh_years = set(fresh_snapshot) | _store_years(fresh)
    reference_years = set(reference_snapshot) | _store_years(reference)
    summary: Counter[str] = Counter()
    for name in (
        "mismatches", "reference_extras", "transport_differences",
        "fresh_objects", "fresh_absences", "fresh_objects_verified",
        "fresh_bytes_verified", "fresh_absences_verified",
        "matching_reference_objects", "matching_reference_absences",
        "reference_objects_verified", "reference_bytes_verified",
        "reference_absences_verified", "reference_extra_objects",
        "reference_extra_bytes", "reference_extra_absences",
    ):
        summary[name] = 0
    report.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=report.parent,
            prefix=report.name + ".", suffix=".partial", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write("{\n")
            handle.write('  "contract": "sst-source-cache-audit/1",\n')
            handle.write('  "reference_cache": ' + json.dumps(str(reference.root.resolve())) + ",\n")
            handle.write('  "fresh_cache": ' + json.dumps(str(fresh.root.resolve())) + ",\n")
            handle.write('  "findings": [\n')
            first = True

            def emit(category: str, code: str, year: int | None = None, key: str | None = None,
                     **detail: Any) -> None:
                nonlocal first
                finding: dict[str, Any] = {"category": category, "code": code}
                if year is not None:
                    finding["year"] = year
                if key is not None:
                    finding["key"] = key
                finding.update(detail)
                if not first:
                    handle.write(",\n")
                handle.write("    ")
                json.dump(finding, handle, sort_keys=True)
                first = False
                summary[{"mismatch": "mismatches", "reference_extra": "reference_extras",
                         "transport_difference": "transport_differences"}[category]] += 1

            def verify_present(cache: ChunkCache, label: str, year: int, key: str) -> ObjectRecord | None:
                try:
                    record = cache.object_record(year, key)
                except (OSError, ValueError, KeyError) as error:
                    emit("mismatch", f"{label}_object_record_error", year, key,
                         error=f"{type(error).__name__}: {error}")
                    return None
                try:
                    valid = cache.is_cached(year, key, verify=True)
                except (OSError, ValueError) as error:
                    emit("mismatch", f"{label}_object_verification_error", year, key,
                         error=f"{type(error).__name__}: {error}")
                    return record
                if not valid:
                    emit("mismatch", f"{label}_object_bytes_invalid", year, key,
                         manifest_size=record.size, manifest_sha256=record.sha256,
                         **_file_evidence(cache.object_path(year, key)))
                    return record
                summary[f"{label}_objects_verified"] += 1
                summary[f"{label}_bytes_verified"] += record.size
                return record

            def verify_absent(cache: ChunkCache, label: str, year: int, key: str) -> None:
                try:
                    absent = cache.is_absent(year, key)
                    value = cache.read_object(year, key, verify=True)
                    path = cache.object_path(year, key)
                    try:
                        physical = path.lstat()
                    except FileNotFoundError:
                        physical = None
                    if physical is not None:
                        emit("mismatch", f"{label}_absence_has_physical_path", year, key,
                             path=str(path), actual_size=physical.st_size)
                    elif not absent or value is not None:
                        emit("mismatch", f"{label}_absence_invalid", year, key,
                             is_absent=absent, read_returned_none=value is None)
                    else:
                        summary[f"{label}_absences_verified"] += 1
                except (OSError, ValueError, KeyError) as error:
                    emit("mismatch", f"{label}_absence_error", year, key,
                         error=f"{type(error).__name__}: {error}")

            if not fresh_snapshot:
                emit("mismatch", "fresh_snapshot_empty")

            for year in sorted(fresh_snapshot):
                fresh_entry = fresh_snapshot[year]
                if fresh_entry is not None and _SHA256.fullmatch(fresh_entry["zmetadata_sha256"]) is None:
                    emit("mismatch", "fresh_zmetadata_pin_malformed", year,
                         value=fresh_entry["zmetadata_sha256"])
                if year not in reference_snapshot:
                    emit("mismatch", "snapshot_year_missing_in_reference", year,
                         fresh=fresh_entry)
                else:
                    reference_entry = reference_snapshot[year]
                    if (reference_entry is not None and
                            _SHA256.fullmatch(reference_entry["zmetadata_sha256"]) is None):
                        emit("mismatch", "reference_zmetadata_pin_malformed", year,
                             value=reference_entry["zmetadata_sha256"])
                    if (fresh_entry is None) != (reference_entry is None):
                        emit("mismatch", "snapshot_presence_differs", year,
                             fresh=fresh_entry, reference=reference_entry)
                    elif fresh_entry is not None and reference_entry is not None:
                        if fresh_entry["zmetadata_sha256"] != reference_entry["zmetadata_sha256"]:
                            emit("mismatch", "snapshot_zmetadata_sha256_differs", year,
                                 fresh=fresh_entry["zmetadata_sha256"],
                                 reference=reference_entry["zmetadata_sha256"])
                        transport = {
                            name: {"fresh": fresh_entry[name], "reference": reference_entry[name]}
                            for name in ("etag", "last_modified")
                            if fresh_entry[name] != reference_entry[name]
                        }
                        if transport:
                            emit("transport_difference", "snapshot_transport_metadata_differs", year,
                                 fields=transport)

            for year in sorted(set(reference_snapshot) - set(fresh_snapshot)):
                emit("reference_extra", "snapshot_year", year,
                     reference=reference_snapshot[year])

            for year in sorted(fresh_years):
                present = fresh.cached_keys(year)
                absent = _absent_keys(fresh, year)
                reference_present = reference.cached_keys(year)
                reference_absent = _absent_keys(reference, year)
                fresh_all = present | absent
                summary["fresh_objects"] += len(present)
                summary["fresh_absences"] += len(absent)

                if year not in fresh_snapshot:
                    emit("mismatch", "fresh_store_not_in_snapshot", year)
                elif fresh_snapshot[year] is None and fresh_all:
                    emit("mismatch", "fresh_absent_store_has_keys", year, key_count=len(fresh_all))
                elif fresh_snapshot[year] is not None:
                    if ".zmetadata" not in present:
                        emit("mismatch", "fresh_present_store_missing_zmetadata", year)
                    else:
                        try:
                            metadata_record = fresh.object_record(year, ".zmetadata")
                        except (OSError, ValueError, KeyError) as error:
                            emit("mismatch", "fresh_zmetadata_record_error", year, ".zmetadata",
                                 error=f"{type(error).__name__}: {error}")
                        else:
                            pinned = fresh_snapshot[year]["zmetadata_sha256"]
                            if metadata_record.sha256 != pinned:
                                emit("mismatch", "fresh_zmetadata_pin_differs", year, ".zmetadata",
                                     manifest_sha256=metadata_record.sha256, snapshot_sha256=pinned)

                for key in sorted(present & absent):
                    emit("mismatch", "fresh_object_and_absent_overlap", year, key)

                for key in sorted(present):
                    fresh_record = verify_present(fresh, "fresh", year, key)
                    if key in reference_present:
                        summary["matching_reference_objects"] += 1
                        reference_record = verify_present(reference, "reference", year, key)
                        if fresh_record is not None and reference_record is not None:
                            identity = {
                                name: {"fresh": getattr(fresh_record, name),
                                       "reference": getattr(reference_record, name)}
                                for name in ("size", "sha256")
                                if getattr(fresh_record, name) != getattr(reference_record, name)
                            }
                            if identity:
                                emit("mismatch", "object_record_differs", year, key, fields=identity)
                            transport = {
                                name: {"fresh": getattr(fresh_record, name),
                                       "reference": getattr(reference_record, name)}
                                for name in ("etag", "last_modified")
                                if getattr(fresh_record, name) != getattr(reference_record, name)
                            }
                            if transport:
                                emit("transport_difference", "object_transport_metadata_differs",
                                     year, key, fields=transport)
                    else:
                        emit("mismatch", "object_missing_in_reference", year, key,
                             reference_state="absent" if key in reference_absent else "unrecorded")

                for key in sorted(absent):
                    verify_absent(fresh, "fresh", year, key)
                    if key in reference_absent:
                        summary["matching_reference_absences"] += 1
                        verify_absent(reference, "reference", year, key)
                    else:
                        emit("mismatch", "absence_missing_in_reference", year, key,
                             reference_state="present" if key in reference_present else "unrecorded")

            for year in sorted(reference_years):
                reference_present = reference.cached_keys(year)
                reference_absent = _absent_keys(reference, year)
                fresh_all = (fresh.cached_keys(year) | _absent_keys(fresh, year)) if year in fresh_years else set()
                for key in sorted(reference_present - fresh_all):
                    summary["reference_extra_objects"] += 1
                    try:
                        record = reference.object_record(year, key)
                    except (OSError, ValueError, KeyError) as error:
                        emit("reference_extra", "object_record_unreadable", year, key,
                             error=f"{type(error).__name__}: {error}")
                    else:
                        summary["reference_extra_bytes"] += record.size
                        emit("reference_extra", "object", year, key, size=record.size, sha256=record.sha256)
                for key in sorted(reference_absent - fresh_all):
                    summary["reference_extra_absences"] += 1
                    emit("reference_extra", "absence", year, key)

            handle.write("\n  ],\n")
            result = {
                "status": "pass" if summary["mismatches"] == 0 else "fail",
                "fresh_snapshot_years": len(fresh_snapshot),
                "reference_snapshot_years": len(reference_snapshot),
                "fresh_store_years": len(fresh_years),
                "reference_store_years": len(reference_years),
                **dict(sorted(summary.items())),
            }
            handle.write('  "summary": ')
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, report)
        return 0 if summary["mismatches"] == 0 else 1
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--fresh-cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    reference_root = args.reference_cache.resolve()
    fresh_root = args.fresh_cache.resolve()
    if reference_root == fresh_root:
        parser.error("reference and fresh cache roots must differ")
    if not reference_root.is_dir() or not fresh_root.is_dir():
        parser.error("both cache roots must already exist")
    report = args.report.resolve()
    try:
        result = audit(ChunkCache(reference_root), ChunkCache(fresh_root), report)
    except Exception as error:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({
            "contract": "sst-source-cache-audit/1",
            "status": "error",
            "reference_cache": str(reference_root),
            "fresh_cache": str(fresh_root),
            "error": f"{type(error).__name__}: {error}",
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Source cache audit could not finish: {report}")
        return 2
    print(f"Source cache audit {'passed' if result == 0 else 'failed'}: {report}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())