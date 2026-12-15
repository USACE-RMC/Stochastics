"""Tests for the chunk cache: layout, manifests, snapshot, integrity, eviction, fingerprint."""

from __future__ import annotations

import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import stochastics._platform as platform_module
import stochastics.gridded.cache as cache_module

from stochastics.gridded.cache import (
    CACHE_DIR_ENVIRONMENT_VARIABLE,
    ChunkCache,
    ObjectRecord,
    _cache_root_for,
    default_cache_root,
    input_entry_lines,
    inputs_fingerprint,
)

ETAG = '"etag-1"'
MODIFIED = "2025-02-13T19:47:32Z"
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
MANIFEST = ".stochastics-manifest.json"


def test_cache_root_prefers_the_environment_variable(tmp_path: Path) -> None:
    """The override wins on every platform."""
    environ = {CACHE_DIR_ENVIRONMENT_VARIABLE: str(tmp_path), "LOCALAPPDATA": "ignored", "XDG_CACHE_HOME": "ignored"}
    assert _cache_root_for(environ, True, Path.home) == tmp_path
    assert _cache_root_for(environ, False, Path.home) == tmp_path


def test_cache_root_on_windows_uses_localappdata() -> None:
    """Windows uses LOCALAPPDATA/stochastics/cache."""
    local = str(Path("C:/Users/someone/AppData/Local"))
    assert _cache_root_for({"LOCALAPPDATA": local}, True, Path.home) == Path(local) / "stochastics" / "cache"


def test_cache_root_on_windows_requires_localappdata() -> None:
    """Without LOCALAPPDATA or the override, Windows has no default."""
    with pytest.raises(RuntimeError, match="LOCALAPPDATA"):
        _cache_root_for({}, True, Path.home)


def test_cache_root_elsewhere_uses_xdg_then_home() -> None:
    """Other platforms use XDG_CACHE_HOME, then ~/.cache; empty values count as unset."""
    home = Path("home-directory")
    assert _cache_root_for({"XDG_CACHE_HOME": "xdg-cache"}, False, lambda: home) == Path("xdg-cache") / "stochastics"
    assert _cache_root_for({}, False, lambda: home) == home / ".cache" / "stochastics"
    assert _cache_root_for({CACHE_DIR_ENVIRONMENT_VARIABLE: ""}, False, lambda: home) == home / ".cache" / "stochastics"


def test_default_cache_root_reads_the_process_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The public function and the cache constructor honor the environment variable."""
    monkeypatch.setenv(CACHE_DIR_ENVIRONMENT_VARIABLE, str(tmp_path))
    assert default_cache_root() == tmp_path
    assert ChunkCache().root == tmp_path


def test_layout_matches_the_contract(tmp_path: Path) -> None:
    """Directories and object paths follow contract Section 3.2."""
    cache = ChunkCache(tmp_path)
    store = tmp_path / "aorc-v1.1-1km" / "1980.zarr"
    assert cache.root == tmp_path
    assert cache.dataset_dir == tmp_path / "aorc-v1.1-1km"
    assert cache.store_dir(1980) == store
    assert cache.object_path(1980, "APCP_surface/28.0.0") == store / "APCP_surface" / "28.0.0"
    assert cache.object_path(1980, ".zmetadata") == store / ".zmetadata"


@pytest.mark.parametrize("key", ["", "APCP_surface/../x", "APCP_surface\\0.0.0", MANIFEST,
                                 "APCP_surface/1.2.3.partial", "APCP_surface/1.2.3.pending", "C:/x"])
def test_object_path_rejects_unsafe_keys(tmp_path: Path, key: str) -> None:
    """Keys cannot escape the store or collide with cache bookkeeping files."""
    with pytest.raises(ValueError):
        ChunkCache(tmp_path).object_path(1980, key)


def test_put_object_is_verbatim_and_recorded(tmp_path: Path) -> None:
    """Stored bytes equal the input, the record hashes them, and no temporary file remains."""
    cache = ChunkCache(tmp_path)
    data = bytes(range(256)) * 3
    record = cache.put_object(1980, "APCP_surface/28.0.0", data, ETAG, MODIFIED)
    assert record == ObjectRecord(size=768, etag=ETAG, last_modified=MODIFIED, sha256=hashlib.sha256(data).hexdigest())
    assert cache.object_path(1980, "APCP_surface/28.0.0").read_bytes() == data
    assert not list(tmp_path.rglob("*.partial"))
    assert cache.is_cached(1980, "APCP_surface/28.0.0")
    assert cache.is_cached(1980, "APCP_surface/28.0.0", verify=True)
    assert cache.read_object(1980, "APCP_surface/28.0.0", verify=True) == data
    assert cache.object_record(1980, "APCP_surface/28.0.0") == record
    assert cache.cached_keys(1980) == frozenset({"APCP_surface/28.0.0"})


def test_manifest_bytes_follow_the_contract(tmp_path: Path) -> None:
    """The manifest holds the contract fields in order, with LF endings."""
    cache = ChunkCache(tmp_path)
    cache.put_object(1980, "APCP_surface/0.0.0", b"abc", ETAG, MODIFIED)
    cache.record_absent(1980, "APCP_surface/0.0.1")
    cache.flush(1980)
    expected = "\n".join([
        "{",
        '  "contract": "stochastics.forcing.chunk-cache",',
        '  "version": "1.0",',
        '  "source": "https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com/1980.zarr",',
        '  "objects": {',
        '    "APCP_surface/0.0.0": {',
        '      "size": 3,',
        '      "etag": "\\"etag-1\\"",',
        '      "last_modified": "2025-02-13T19:47:32Z",',
        f'      "sha256": "{ABC_SHA256}"',
        "    }",
        "  },",
        '  "absent": [',
        '    "APCP_surface/0.0.1"',
        "  ]",
        "}",
        "",
    ])
    assert (cache.store_dir(1980) / MANIFEST).read_bytes() == expected.encode("utf-8")


def test_manifest_bytes_do_not_depend_on_operation_order(tmp_path: Path) -> None:
    """Objects and absent keys are written sorted, whatever order they arrived in."""
    keys = [f"APCP_surface/{t}.0.0" for t in range(6)]
    put_keys, absent_keys = keys[:4], keys[4:]
    manifests = []
    for label, reverse in (("forward", False), ("reverse", True)):
        cache = ChunkCache(tmp_path / label)
        for key in (put_keys[::-1] if reverse else put_keys):
            cache.put_object(1980, key, key.encode("ascii") * 3, ETAG, MODIFIED)
        for key in (absent_keys[::-1] if reverse else absent_keys):
            cache.record_absent(1980, key)
        cache.flush(1980)
        manifests.append((cache.store_dir(1980) / MANIFEST).read_bytes())
    assert manifests[0] == manifests[1]
    document = json.loads(manifests[0])
    assert list(document["objects"]) == sorted(put_keys)
    assert document["absent"] == sorted(absent_keys)


def test_flushed_manifest_reloads_in_a_new_cache(tmp_path: Path) -> None:
    """A new cache instance sees flushed objects and absent keys."""
    cache = ChunkCache(tmp_path)
    record = cache.put_object(1980, "time/0", b"\x00" * 16, ETAG, MODIFIED)
    cache.record_absent(1980, "APCP_surface/61.0.3")
    cache.flush(1980)
    reopened = ChunkCache(tmp_path)
    assert reopened.is_cached(1980, "time/0", verify=True)
    assert reopened.object_record(1980, "time/0") == record
    assert reopened.is_absent(1980, "APCP_surface/61.0.3")
    assert reopened.read_object(1980, "APCP_surface/61.0.3") is None


def test_unflushed_objects_are_not_trusted_after_a_restart(tmp_path: Path) -> None:
    """An object whose manifest entry was never flushed is fetched again on resume."""
    ChunkCache(tmp_path).put_object(1980, "time/0", b"\x01" * 16, ETAG, MODIFIED)
    reopened = ChunkCache(tmp_path)
    assert not reopened.is_cached(1980, "time/0")
    with pytest.raises(KeyError):
        reopened.read_object(1980, "time/0")


def test_reads_check_size_always_and_sha256_on_request(tmp_path: Path) -> None:
    """A size mismatch always fails; a same-size corruption fails only a verifying read."""
    cache = ChunkCache(tmp_path)
    cache.put_object(1980, "APCP_surface/1.2.3", b"0123456789", ETAG, MODIFIED)
    path = cache.object_path(1980, "APCP_surface/1.2.3")
    path.write_bytes(b"9876543210")
    assert cache.read_object(1980, "APCP_surface/1.2.3") == b"9876543210"
    assert cache.is_cached(1980, "APCP_surface/1.2.3")
    assert not cache.is_cached(1980, "APCP_surface/1.2.3", verify=True)
    with pytest.raises(ValueError, match="SHA-256"):
        cache.read_object(1980, "APCP_surface/1.2.3", verify=True)
    path.write_bytes(b"01234")
    assert not cache.is_cached(1980, "APCP_surface/1.2.3")
    with pytest.raises(ValueError, match="bytes"):
        cache.read_object(1980, "APCP_surface/1.2.3")
    path.unlink()
    assert not cache.is_cached(1980, "APCP_surface/1.2.3")


def test_absent_and_unknown_objects(tmp_path: Path) -> None:
    """Absent chunks read as None; objects in neither state raise KeyError."""
    cache = ChunkCache(tmp_path)
    cache.record_absent(1980, "APCP_surface/0.0.1")
    assert cache.is_absent(1980, "APCP_surface/0.0.1")
    assert not cache.is_cached(1980, "APCP_surface/0.0.1")
    assert cache.read_object(1980, "APCP_surface/0.0.1") is None
    with pytest.raises(KeyError):
        cache.read_object(1980, "APCP_surface/9.9.9")
    with pytest.raises(KeyError):
        cache.object_record(1980, "APCP_surface/0.0.1")


def test_absent_and_cached_states_are_exclusive(tmp_path: Path) -> None:
    """A cached object cannot be marked absent; storing an absent key clears the mark."""
    cache = ChunkCache(tmp_path)
    cache.put_object(1980, "APCP_surface/0.0.0", b"x", ETAG, MODIFIED)
    with pytest.raises(ValueError):
        cache.record_absent(1980, "APCP_surface/0.0.0")
    cache.record_absent(1980, "APCP_surface/0.0.1")
    cache.put_object(1980, "APCP_surface/0.0.1", b"y", ETAG, MODIFIED)
    assert not cache.is_absent(1980, "APCP_surface/0.0.1")
    assert cache.is_cached(1980, "APCP_surface/0.0.1")


def test_snapshot_round_trip_and_bytes(tmp_path: Path) -> None:
    """The snapshot follows contract Section 3.4 with years in ascending order."""
    cache = ChunkCache(tmp_path)
    entry = {"zmetadata_sha256": ABC_SHA256, "etag": ETAG, "last_modified": "2023-12-15T01:04:32Z"}
    cache.write_snapshot({2026: None, 1979: entry})
    assert cache.read_snapshot() == {1979: entry, 2026: None}
    expected = "\n".join([
        "{",
        '  "contract": "stochastics.forcing.chunk-cache",',
        '  "version": "1.0",',
        '  "stores": {',
        '    "1979": {',
        f'      "zmetadata_sha256": "{ABC_SHA256}",',
        '      "etag": "\\"etag-1\\"",',
        '      "last_modified": "2023-12-15T01:04:32Z"',
        "    },",
        '    "2026": null',
        "  }",
        "}",
        "",
    ])
    assert (cache.dataset_dir / "stores.json").read_bytes() == expected.encode("utf-8")
    assert not list(tmp_path.rglob("*.partial"))


def test_missing_snapshot_reads_as_empty(tmp_path: Path) -> None:
    """A cache that was never probed has an empty snapshot."""
    assert ChunkCache(tmp_path).read_snapshot() == {}


@pytest.mark.parametrize(("contract", "version"), [("other.contract", "1.0"),
                                                   ("stochastics.forcing.chunk-cache", "2.0")])
def test_snapshot_rejects_other_contracts_and_major_versions(tmp_path: Path, contract: str, version: str) -> None:
    """Readers reject artifacts of another contract or an unimplemented major version."""
    cache = ChunkCache(tmp_path)
    cache.dataset_dir.mkdir(parents=True)
    (cache.dataset_dir / "stores.json").write_text(
        json.dumps({"contract": contract, "version": version, "stores": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        cache.read_snapshot()


def test_snapshot_accepts_minor_versions_and_ignores_unknown_fields(tmp_path: Path) -> None:
    """Unknown fields within major version 1 are ignored."""
    cache = ChunkCache(tmp_path)
    cache.dataset_dir.mkdir(parents=True)
    document = {"contract": "stochastics.forcing.chunk-cache", "version": "1.3", "extra": 1,
                "stores": {"1980": {"zmetadata_sha256": ABC_SHA256, "etag": ETAG, "last_modified": MODIFIED,
                                    "new_field": "x"}}}
    (cache.dataset_dir / "stores.json").write_text(json.dumps(document), encoding="utf-8")
    assert cache.read_snapshot() == {1980: {"zmetadata_sha256": ABC_SHA256, "etag": ETAG, "last_modified": MODIFIED}}


def test_write_snapshot_requires_contract_fields(tmp_path: Path) -> None:
    """A present store needs its SHA-256, entity tag, and modification time."""
    with pytest.raises(ValueError, match="etag"):
        ChunkCache(tmp_path).write_snapshot({1980: {"zmetadata_sha256": ABC_SHA256, "last_modified": MODIFIED}})


def test_evict_removes_one_store_and_keeps_the_snapshot(tmp_path: Path) -> None:
    """Eviction deletes one store directory and its manifest, nothing else."""
    cache = ChunkCache(tmp_path)
    for year in (1980, 1981):
        cache.put_object(year, "APCP_surface/0.0.0", b"payload", ETAG, MODIFIED)
        cache.flush(year)
    snapshot = {1980: {"zmetadata_sha256": ABC_SHA256, "etag": ETAG, "last_modified": MODIFIED}, 1981: None}
    cache.write_snapshot(snapshot)
    cache.evict(1980)
    assert not cache.store_dir(1980).exists()
    assert not cache.is_cached(1980, "APCP_surface/0.0.0")
    assert not ChunkCache(tmp_path).is_cached(1980, "APCP_surface/0.0.0")
    assert cache.is_cached(1981, "APCP_surface/0.0.0")
    assert cache.read_snapshot() == snapshot


def test_input_entry_and_store_metadata_mismatches_name_the_first_difference(tmp_path: Path) -> None:
    """Entries match the manifests and the present stores, or the first difference is described; no object is read."""
    import stochastics.gridded.cache as cache_module  # private helpers

    cache = ChunkCache(tmp_path)
    record = cache.put_object(1980, "APCP_surface/0.0.0", b"payload", ETAG, MODIFIED)
    cache.record_absent(1980, "APCP_surface/1.0.0")
    cache.flush(1980)
    held = [(1980, "APCP_surface/0.0.0", record.sha256), (1980, "APCP_surface/1.0.0", "absent")]
    assert cache_module._input_entry_mismatch(ChunkCache(tmp_path), held) is None
    assert cache_module._input_entry_mismatch(cache, [(1980, "APCP_surface/2.0.0", "absent")]) == (
        "1980 APCP_surface/2.0.0 was read as an absent chunk, but the cache no longer records it absent")
    assert cache_module._input_entry_mismatch(cache, [(1980, "APCP_surface/2.0.0", ABC_SHA256)]) == (
        f"1980 APCP_surface/2.0.0 was read with SHA-256 {ABC_SHA256}, but the cache no longer holds it")
    assert cache_module._input_entry_mismatch(cache, [(1980, "APCP_surface/0.0.0", ABC_SHA256)]) == (
        f"1980 APCP_surface/0.0.0 was read with SHA-256 {ABC_SHA256}, but the cache now holds SHA-256 {record.sha256}")
    entries = [(1980, ".zmetadata", ABC_SHA256), (1981, ".zmetadata", record.sha256), (1981, "time/0", ABC_SHA256)]
    assert cache_module._store_metadata_mismatch(entries, {1980: ABC_SHA256, 1981: record.sha256}) is None
    assert cache_module._store_metadata_mismatch(entries, {1980: ABC_SHA256, 1981: record.sha256, 1982: ABC_SHA256}) == (
        "the 1982 store was not present when the year was computed, but the store availability snapshot now records it "
        "present")
    assert cache_module._store_metadata_mismatch(entries, {1980: ABC_SHA256}) == (
        "the 1981 store was read as a present store, but the store availability snapshot no longer records it present")
    assert cache_module._store_metadata_mismatch(entries, {1980: ABC_SHA256, 1981: ABC_SHA256}) == (
        f"the 1981 store was read with .zmetadata SHA-256 {record.sha256}, but the store availability snapshot now "
        f"records {ABC_SHA256}")


def test_disk_usage_counts_every_file_under_the_root(tmp_path: Path) -> None:
    """Disk usage sums object and manifest file sizes."""
    cache = ChunkCache(tmp_path / "root")
    assert cache.disk_usage() == 0
    cache.put_object(1980, "APCP_surface/0.0.0", b"a" * 100, ETAG, MODIFIED)
    cache.put_object(1980, "time/0", b"b" * 50, ETAG, MODIFIED)
    cache.flush(1980)
    manifest_size = (cache.store_dir(1980) / MANIFEST).stat().st_size
    # the persistent process lock holds one byte on Windows, where byte-range locking needs one, and none on POSIX
    assert cache.disk_usage() == 150 + manifest_size + (1 if os.name == "nt" else 0)


def test_disk_usage_reads_sizes_from_directory_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A nested tree totals the same as a per-file walk, without calling os.stat per file."""
    root = tmp_path / "root"
    cache = ChunkCache(root)
    keys = ["APCP_surface/0.0.0", "APCP_surface/12.3.4", "time/0", ".zmetadata"]
    for index, key in enumerate(keys):
        cache.put_object(1980 + index % 2, key, bytes(17 * (index + 1)), ETAG, MODIFIED)
    cache.flush(1980)
    cache.flush(1981)
    cache.write_snapshot({1980: None})
    (cache.dataset_dir / "empty" / "deeper").mkdir(parents=True)
    (root / "stray.bin").write_bytes(b"x" * 9)
    expected = sum(os.path.getsize(os.path.join(directory, name))
                   for directory, _, files in os.walk(root) for name in files)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("disk_usage called os.stat")

    monkeypatch.setattr(os, "stat", refuse)
    try:
        total = cache.disk_usage()
    finally:
        monkeypatch.undo()
    assert total == expected
    assert ChunkCache(tmp_path / "missing").disk_usage() == 0


def test_concurrent_puts_record_every_object(tmp_path: Path) -> None:
    """Puts from many threads all reach the manifest."""
    cache = ChunkCache(tmp_path)
    keys = [f"APCP_surface/{t}.{y}.0" for t in range(20) for y in range(10)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda key: cache.put_object(1980, key, key.encode("ascii"), ETAG, MODIFIED), keys))
    cache.flush(1980)
    reopened = ChunkCache(tmp_path)
    assert reopened.cached_keys(1980) == frozenset(keys)
    assert all(reopened.read_object(1980, key, verify=True) == key.encode("ascii") for key in keys)


def test_inputs_fingerprint_matches_the_closed_form() -> None:
    """The fingerprint hashes the sorted, de-duplicated, LF-joined lines of contract Section 3.5."""
    sha_a = hashlib.sha256(b"a").hexdigest()
    sha_b = hashlib.sha256(b"b").hexdigest()
    entries = [(1980, "APCP_surface/1.0.0", sha_b), (1979, "time/0", sha_a),
               (1980, "APCP_surface/0.0.1", "absent"), (1980, "APCP_surface/1.0.0", sha_b)]
    lines = f"1979 time/0 {sha_a}\n1980 APCP_surface/0.0.1 absent\n1980 APCP_surface/1.0.0 {sha_b}"
    expected = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    assert inputs_fingerprint(entries) == expected
    shuffled = entries[:]
    random.Random(20260912).shuffle(shuffled)
    assert inputs_fingerprint(shuffled) == expected
    assert inputs_fingerprint([]) == hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize("digest", ["ABC", "0" * 63, "g" * 64, "Absent"])
def test_inputs_fingerprint_rejects_malformed_digests(digest: str) -> None:
    """Digests are 64 lower-case hexadecimal characters or the word absent."""
    with pytest.raises(ValueError):
        inputs_fingerprint([(1980, "time/0", digest)])


def test_object_record_rejects_malformed_values() -> None:
    """Records need a non-negative size and a lower-case hexadecimal SHA-256."""
    with pytest.raises(ValueError):
        ObjectRecord(size=1, etag="", last_modified="", sha256="xyz")
    with pytest.raises(ValueError):
        ObjectRecord(size=-1, etag="", last_modified="", sha256=ABC_SHA256)


def test_input_entry_lines_are_formatted_distinct_and_sorted() -> None:
    """Each entry becomes ``<year> <key> <digest>`` with a four-digit year; lines are distinct and ascending."""
    sha_a = hashlib.sha256(b"a").hexdigest()
    sha_b = hashlib.sha256(b"b").hexdigest()
    entries = [(1980, "APCP_surface/1.0.0", sha_b), (1979, "time/0", sha_a), (1980, "APCP_surface/0.0.1", "absent"),
               (1980, "APCP_surface/1.0.0", sha_b), (1980, ".zmetadata", sha_a)]
    expected = [f"1979 time/0 {sha_a}", f"1980 .zmetadata {sha_a}", "1980 APCP_surface/0.0.1 absent",
                f"1980 APCP_surface/1.0.0 {sha_b}"]
    assert input_entry_lines(entries) == expected
    shuffled = entries[:]
    random.Random(20260913).shuffle(shuffled)
    assert input_entry_lines(iter(shuffled)) == expected
    assert input_entry_lines([]) == []


def test_inputs_fingerprint_is_the_sha256_of_the_joined_entry_lines() -> None:
    """The fingerprint hashes the entry lines joined with LF, without a trailing LF."""
    entries = [(1981, "APCP_surface/0.0.0", "absent"), (1980, "time/0", ABC_SHA256),
               (1981, "APCP_surface/0.0.0", "absent")]
    lines = input_entry_lines(entries)
    assert lines == [f"1980 time/0 {ABC_SHA256}", "1981 APCP_surface/0.0.0 absent"]
    assert inputs_fingerprint(entries) == hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    assert inputs_fingerprint(reversed(entries)) == inputs_fingerprint(entries)


@pytest.mark.parametrize("entry", [
    (980, "time/0", ABC_SHA256),
    (1980, "time/../0", ABC_SHA256),
    (1980, "time\\0", ABC_SHA256),
    (1980, "time/0", ABC_SHA256.upper()),
    (1980, "time/0", "missing"),
])
def test_input_entry_lines_validate_every_entry(entry: tuple[int, str, str]) -> None:
    """Years have four digits, keys are safe object keys, and digests are lower-case SHA-256 or absent."""
    with pytest.raises(ValueError):
        input_entry_lines([(1980, "time/1", ABC_SHA256), entry])


def test_independent_cache_instances_merge_distinct_manifest_entries(tmp_path: Path) -> None:
    """Flushing one instance cannot erase another instance's already flushed key."""
    first, second = ChunkCache(tmp_path), ChunkCache(tmp_path)
    first.put_object(1980, "time/0", b"first", "", "")
    second.put_object(1980, "time/1", b"second", "", "")
    first.flush(1980)
    second.flush(1980)
    reopened = ChunkCache(tmp_path)
    assert reopened.read_object(1980, "time/0", verify=True) == b"first"
    assert reopened.read_object(1980, "time/1", verify=True) == b"second"


def test_stale_instance_refuses_conflicting_object_update(tmp_path: Path) -> None:
    """A stale instance must not replace a newly flushed object with different bytes."""
    first, second = ChunkCache(tmp_path), ChunkCache(tmp_path)
    assert second.cached_keys(1980) == frozenset()
    first.put_object(1980, "time/0", b"pinned", "", "")
    first.flush(1980)
    with pytest.raises(ValueError, match="conflict"):
        second.put_object(1980, "time/0", b"different", "", "")
    assert ChunkCache(tmp_path).read_object(1980, "time/0", verify=True) == b"pinned"


def test_independent_cache_instances_merge_disjoint_snapshot_years(tmp_path: Path) -> None:
    """A later probe of another year keeps the first process's pinned store entry."""
    first, second = ChunkCache(tmp_path), ChunkCache(tmp_path)
    entry = {"zmetadata_sha256": ABC_SHA256, "etag": ETAG, "last_modified": MODIFIED}
    first.write_snapshot({1980: entry})
    second.write_snapshot({1981: None})
    assert ChunkCache(tmp_path).read_snapshot() == {1980: entry, 1981: None}


def test_cached_source_bytes_are_pinned_until_explicit_replacement(tmp_path: Path) -> None:
    """A fresh cache instance cannot silently change a flushed source object."""
    cache = ChunkCache(tmp_path)
    cache.put_object(1980, "time/0", b"pinned", "", "")
    cache.flush(1980)
    with pytest.raises(ValueError, match="pinned|conflict"):
        ChunkCache(tmp_path).put_object(1980, "time/0", b"changed", "", "")
    assert ChunkCache(tmp_path).read_object(1980, "time/0", verify=True) == b"pinned"


@pytest.mark.skipif(os.name != "nt", reason="msvcrt.locking is Windows-only")
def test_process_lock_retries_windows_permission_error_without_winerror(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows reports ordinary lock contention as errno EACCES with no winerror."""
    import msvcrt

    real_locking = msvcrt.locking
    attempts = 0

    def locking(fd: int, mode: int, length: int) -> None:
        nonlocal attempts
        if mode == msvcrt.LK_NBLCK:
            attempts += 1
            if attempts == 1:
                raise PermissionError(13, "lock is held")
        real_locking(fd, mode, length)

    monkeypatch.setattr(msvcrt, "locking", locking)
    monkeypatch.setattr(platform_module.time, "sleep", lambda _: None)
    with cache_module.process_lock(tmp_path / ".lock"):
        pass
    assert attempts == 2


def test_unflushed_writers_cannot_relabel_one_anothers_object_bytes(tmp_path: Path) -> None:
    """A second writer's different bytes are refused before replacing the first writer's path."""
    first, second = ChunkCache(tmp_path), ChunkCache(tmp_path)
    first_record = first.put_object(1980, "time/0", b"AAAA", "", "")
    with pytest.raises(ValueError, match="conflict|pending"):
        second.put_object(1980, "time/0", b"BBBB", "", "")
    assert first.read_object(1980, "time/0") == b"AAAA"
    assert first.object_record(1980, "time/0") == first_record
    first.flush(1980)
    assert ChunkCache(tmp_path).read_object(1980, "time/0", verify=True) == b"AAAA"


def test_reader_refuses_an_unflushed_replacement_of_a_committed_object(tmp_path: Path) -> None:
    """A stale reader never labels pending replacement bytes with the old SHA-256."""
    first = ChunkCache(tmp_path)
    first.put_object(1980, "time/0", b"AAAA", "", "")
    first.flush(1980)
    stale = ChunkCache(tmp_path)
    assert stale.read_object(1980, "time/0") == b"AAAA"
    first.put_object(1980, "time/0", b"BBBB", "", "", replace_existing=True)
    with pytest.raises(ValueError, match="pending|conflict"):
        stale.read_object(1980, "time/0")
    with pytest.raises(ValueError, match="pending|conflict"):
        stale.object_record(1980, "time/0")


def test_identical_unflushed_object_retries_after_restart(tmp_path: Path) -> None:
    """An interrupted unflushed fetch can retry identical bytes and commit its manifest."""
    ChunkCache(tmp_path).put_object(1980, "time/0", b"AAAA", "", "")
    resumed = ChunkCache(tmp_path)
    resumed.put_object(1980, "time/0", b"AAAA", "", "")
    resumed.flush(1980)
    assert ChunkCache(tmp_path).read_object(1980, "time/0", verify=True) == b"AAAA"


def test_read_roots_are_read_in_order_and_never_written(tmp_path: Path) -> None:
    """Objects split across volumes read through one cache; writes stay on the own root."""
    # Arrange
    precipitation = ChunkCache(tmp_path / "c")
    precipitation.put_object(1980, "APCP_surface/0.0.0", b"rain", ETAG, MODIFIED)
    precipitation.put_object(1980, "TMP_2maboveground/0.0.0", b"old", ETAG, MODIFIED)
    precipitation.record_absent(1980, "TMP_2maboveground/0.0.1")
    precipitation.flush(1980)
    precipitation.write_snapshot({1980: {"zmetadata_sha256": "a" * 64, "etag": "", "last_modified": ""}, 1981: None})
    layered = ChunkCache(tmp_path / "d", read_roots=[tmp_path / "c"])
    layered.put_object(1980, "TMP_2maboveground/0.0.0", b"new", ETAG, MODIFIED)
    layered.put_object(1980, "TMP_2maboveground/0.0.1", b"found", ETAG, MODIFIED)
    layered.flush(1980)
    # Act and Assert
    assert layered.read_roots == (tmp_path / "c",)
    assert layered.read_object(1980, "APCP_surface/0.0.0") == b"rain"  # from the read root
    assert layered.read_object(1980, "TMP_2maboveground/0.0.0") == b"new"  # the own root first
    assert layered.read_object(1980, "TMP_2maboveground/0.0.1") == b"found"  # an object beats an absence
    assert layered.object_record(1980, "APCP_surface/0.0.0").sha256 == hashlib.sha256(b"rain").hexdigest()
    assert layered.is_cached(1980, "APCP_surface/0.0.0") and not layered.is_absent(1980, "APCP_surface/0.0.0")
    assert layered.cached_keys(1980) == frozenset({"APCP_surface/0.0.0", "TMP_2maboveground/0.0.0",
                                                   "TMP_2maboveground/0.0.1"})
    assert layered.read_snapshot() == precipitation.read_snapshot()
    with pytest.raises(KeyError):
        layered.read_object(1980, "APCP_surface/9.9.9")
    assert not (tmp_path / "d" / "aorc-v1.1-1km" / "1980.zarr" / "APCP_surface").exists()
    assert precipitation.read_object(1980, "TMP_2maboveground/0.0.0") == b"old"  # the read root is untouched


def test_read_roots_refuse_two_versions_of_a_store(tmp_path: Path) -> None:
    """A store year whose metadata differs between roots cannot be read through one cache."""
    # Arrange
    ChunkCache(tmp_path / "c").write_snapshot({1980: {"zmetadata_sha256": "a" * 64, "etag": "", "last_modified": ""}})
    layered = ChunkCache(tmp_path / "d", read_roots=[tmp_path / "c"])
    layered.write_snapshot({1980: {"zmetadata_sha256": "b" * 64, "etag": "", "last_modified": ""}})
    # Act and Assert
    with pytest.raises(ValueError, match="different metadata"):
        layered.read_snapshot()
    with pytest.raises(ValueError, match="sequence"):
        ChunkCache(tmp_path / "d", read_roots=str(tmp_path / "c"))
