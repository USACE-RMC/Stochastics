"""Tests for the shared file helpers: atomic writes, rename retries, digests, and canonical JSON."""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import stochastics._platform as platform_module
import stochastics.gridded._files as files_module
from stochastics.gridded._files import (
    PARTIAL_SUFFIX,
    canonical_json_bytes,
    check_writable,
    is_sha256,
    replace_with_retry,
    reserved_partial,
    same_path,
    sha256_file,
    write_atomically,
)

DEFAULT_DELAYS = [0.05, 0.1, 0.2, 0.4]
"""The waits of the default retry schedule: doubling from 0.05 s and at most 0.75 s in all."""

BLOB_DELAYS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6] + [2.0] * 8
"""The waits of the schedule with a 20 s budget, which the blob writer uses: doubling from 0.05 s, at most 2 s each."""


def _refusing_replace(refusals: int, calls: list[Path]) -> Callable[[Path, Path], None]:
    """Return an ``os.replace`` stand-in that raises PermissionError on its first ``refusals`` calls."""
    real_replace = os.replace

    def replace(source: Path, destination: Path) -> None:
        calls.append(Path(source))
        if len(calls) <= refusals:
            raise PermissionError(f"refused attempt {len(calls)}")
        real_replace(source, destination)

    return replace


def _file_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Return a source file holding b"new" and a destination file holding b"old"."""
    source, destination = tmp_path / "new.partial", tmp_path / "old"
    source.write_bytes(b"new")
    destination.write_bytes(b"old")
    return source, destination


def test_write_atomically_creates_parents_and_replaces_existing_files(tmp_path: Path) -> None:
    """Missing directories are created, an existing file is replaced, and no partial file remains."""
    path = tmp_path / "a" / "b" / "file.bin"
    write_atomically(path, b"first")
    write_atomically(path, b"second, and longer")
    assert path.read_bytes() == b"second, and longer"
    assert [entry.name for entry in path.parent.iterdir()] == ["file.bin"]
    assert PARTIAL_SUFFIX == ".partial"


def test_write_atomically_syncs_a_complete_partial_file_before_renaming_it(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """The bytes are written to ``<name>.partial`` and synced to disk before the rename over the destination."""
    events: list[object] = []
    real_fsync, real_replace = os.fsync, files_module.replace_with_retry

    def fsync(descriptor: int) -> None:
        events.append("fsync")
        real_fsync(descriptor)

    def replace(source: Path, destination: Path, **options: float) -> None:
        events.append((source, destination, source.read_bytes(), destination.exists(), options))
        real_replace(source, destination, **options)

    monkeypatch.setattr(files_module.os, "fsync", fsync)
    monkeypatch.setattr(files_module, "replace_with_retry", replace)
    path = tmp_path / "out.json"
    write_atomically(path, b"{}\n")
    assert events[0] == "fsync"
    source, destination, data, existed, options = events[1]
    assert source.parent == tmp_path and source.name.startswith("out.json.") and source.name.endswith(".partial")
    assert (destination, data, existed, options) == (path, b"{}\n", False, {"budget_seconds": 0.75})
    assert path.read_bytes() == b"{}\n"


def test_write_atomically_waits_only_the_default_schedule_for_a_refused_rename(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A destination that stays locked costs the 0.75 s default schedule, not the blob writer's 20 s budget."""
    path = tmp_path / "manifest.json"
    path.write_bytes(b"old")
    calls: list[Path] = []
    delays: list[float] = []
    monkeypatch.setattr(files_module.os, "replace", _refusing_replace(100, calls))
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    with pytest.raises(PermissionError, match="refused attempt 5$"):
        write_atomically(path, b"new")
    assert len(calls) == 5 and delays == DEFAULT_DELAYS
    assert path.read_bytes() == b"old"


def test_write_atomically_follows_a_given_rename_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 5 s budget, which statistics year checkpoints use, waits seven attempts across 3.15 s before the refusal."""
    path = tmp_path / "1980.json"
    path.write_bytes(b"old")
    calls: list[Path] = []
    delays: list[float] = []
    monkeypatch.setattr(files_module.os, "replace", _refusing_replace(100, calls))
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    with pytest.raises(PermissionError, match="refused attempt 7$"):
        write_atomically(path, b"new", budget_seconds=5.0)
    assert len(calls) == 7 and delays == [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
    assert path.read_bytes() == b"old"


def test_same_path_matches_spellings_of_one_file_whether_or_not_it_exists(tmp_path: Path) -> None:
    """Equivalent spellings name one file; on Windows so do spellings of a missing file that differ in letter case."""
    target = tmp_path / "out" / "storm-stats.csv"
    assert same_path(target, tmp_path / "out" / ".." / "out" / "storm-stats.csv")
    assert same_path(str(target), target)
    assert not same_path(target, tmp_path / "out" / "storm-stats.stats-flags.csv")
    assert not target.exists()
    assert same_path(target, tmp_path / "OUT" / "Storm-Stats.CSV") == (os.name == "nt")


def test_check_writable_refuses_a_file_held_open_against_writing_and_changes_nothing(
        tmp_path: Path, hold_open: Callable[[Path], contextlib.AbstractContextManager[None]]) -> None:
    """A file that another program holds open is refused as the writer's rename would be, and passes once released."""
    target = tmp_path / "basin.catalog-flags.csv"
    target.write_bytes(b"open in a spreadsheet")
    with hold_open(target):
        message = f"{target} cannot be replaced: another program may hold it open ("
        with pytest.raises(OSError, match=re.escape(message)) as raised:
            check_writable(target, "flag report")
        assert str(raised.value).endswith("). Close it before writing the flag report.")
        with pytest.raises(PermissionError):
            write_atomically(target, b"new report", budget_seconds=0.0)
        for partial in tmp_path.glob(f"{target.name}.*{PARTIAL_SUFFIX}"):
            partial.unlink()
    check_writable(target, "flag report")
    check_writable(tmp_path / "new" / "deeper" / "report.csv", "flag report")
    assert target.read_bytes() == b"open in a spreadsheet"
    assert sorted(entry.name for entry in tmp_path.iterdir()) == [target.name]


def test_replace_with_retry_retries_refused_renames_with_doubling_delays(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """Two refused renames wait 0.05 and 0.1 seconds, and the third attempt replaces the file."""
    source, destination = _file_pair(tmp_path)
    calls: list[Path] = []
    delays: list[float] = []
    monkeypatch.setattr(files_module.os, "replace", _refusing_replace(2, calls))
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    replace_with_retry(source, destination)
    assert calls == [source, source, source]
    assert delays == [0.05, 0.1]
    assert destination.read_bytes() == b"new" and not source.exists()


@pytest.mark.parametrize(("options", "expected"), [({}, DEFAULT_DELAYS), ({"budget_seconds": 20.0}, BLOB_DELAYS)])
def test_replace_with_retry_succeeds_on_the_last_attempt_of_a_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       options: dict[str, Any],
                                                                       expected: list[float]) -> None:
    """A rename refused before every wait replaces the file next: on the 5th attempt by default, the 15th with 20 s."""
    source, destination = _file_pair(tmp_path)
    calls: list[Path] = []
    delays: list[float] = []
    monkeypatch.setattr(files_module.os, "replace", _refusing_replace(len(expected), calls))
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    replace_with_retry(source, destination, **options)
    assert len(calls) == len(expected) + 1 and delays == expected
    assert destination.read_bytes() == b"new" and not source.exists()


@pytest.mark.parametrize(("options", "expected", "total"), [
    ({}, DEFAULT_DELAYS, 0.75),
    ({"budget_seconds": 20.0}, BLOB_DELAYS, 19.15),
])
def test_replace_with_retry_reraises_the_refusal_that_would_exceed_the_budget(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], expected: list[float],
        total: float) -> None:
    """The refusal after the last wait propagates: 5 attempts across 0.75 s by default, 15 across 19.15 s with 20 s."""
    source, destination = _file_pair(tmp_path)
    calls: list[Path] = []
    delays: list[float] = []
    monkeypatch.setattr(files_module.os, "replace", _refusing_replace(100, calls))
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    with pytest.raises(PermissionError, match=f"refused attempt {len(expected) + 1}$"):
        replace_with_retry(source, destination, **options)
    assert len(calls) == len(expected) + 1 and delays == expected
    assert math.isclose(sum(delays), total)
    assert source.read_bytes() == b"new" and destination.read_bytes() == b"old"


@pytest.mark.parametrize(("options", "expected"), [
    ({"budget_seconds": 1.0, "first_delay_seconds": 0.1, "max_delay_seconds": 0.3}, [0.1, 0.2, 0.3, 0.3]),
    ({"budget_seconds": 0.2}, [0.05, 0.1]),
    ({"budget_seconds": 0.15}, [0.05, 0.1]),
    ({"budget_seconds": 0.3, "first_delay_seconds": 0.1, "max_delay_seconds": 0.1}, [0.1, 0.1, 0.1]),
    ({"budget_seconds": 0.0}, []),
])
def test_replace_with_retry_follows_a_configured_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          options: dict[str, Any], expected: list[float]) -> None:
    """The cap bounds each wait, the budget bounds their exact total, and a zero budget attempts the rename once."""
    source, destination = _file_pair(tmp_path)
    calls: list[Path] = []
    delays: list[float] = []
    monkeypatch.setattr(files_module.os, "replace", _refusing_replace(100, calls))
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    with pytest.raises(PermissionError):
        replace_with_retry(source, destination, **options)
    assert delays == expected and len(calls) == len(expected) + 1


@pytest.mark.parametrize("options", [
    {"budget_seconds": -1.0},
    {"budget_seconds": math.inf},
    {"budget_seconds": math.nan},
    {"first_delay_seconds": 0.0},
    {"first_delay_seconds": -0.05},
    {"first_delay_seconds": 4e-7},
    {"first_delay_seconds": 3.0},
    {"first_delay_seconds": math.nan},
    {"first_delay_seconds": math.inf, "max_delay_seconds": math.inf},
    {"max_delay_seconds": math.inf},
    {"max_delay_seconds": math.nan},
])
def test_replace_with_retry_refuses_invalid_schedules_before_renaming(tmp_path: Path, options: dict[str, Any]) -> None:
    """Negative or non-finite budgets and non-finite, sub-microsecond, or inverted delays raise ValueError first."""
    source, destination = _file_pair(tmp_path)
    with pytest.raises(ValueError, match="rename retry"):
        replace_with_retry(source, destination, **options)
    assert source.read_bytes() == b"new" and destination.read_bytes() == b"old"


def test_replace_with_retry_does_not_retry_other_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rename that fails for another reason, such as a missing source, raises at once."""
    delays: list[float] = []
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    with pytest.raises(FileNotFoundError):
        replace_with_retry(tmp_path / "missing", tmp_path / "destination")
    assert delays == []


def test_is_sha256_accepts_only_lower_case_hexadecimal_digests() -> None:
    """Exactly 64 characters from 0-9 and a-f; anything else, including bytes, is rejected."""
    assert is_sha256(hashlib.sha256(b"digest").hexdigest())
    for value in ("A" * 64, "a" * 63, "a" * 65, "g" * 64, " " + "a" * 63, b"a" * 64, None, 64):
        assert not is_sha256(value), value


def test_sha256_file_matches_hashlib_for_empty_and_multi_block_files(tmp_path: Path) -> None:
    """Files are hashed over all their bytes, across the 1 MiB read blocks."""
    empty, large = tmp_path / "empty", tmp_path / "large"
    data = bytes(range(256)) * 4099 + b"tail"
    empty.write_bytes(b"")
    large.write_bytes(data)
    assert len(data) > 1 << 20
    assert sha256_file(empty) == hashlib.sha256(b"").hexdigest()
    assert sha256_file(large) == hashlib.sha256(data).hexdigest()


def test_canonical_json_bytes_follow_the_contract_encoding() -> None:
    """Keys sort by code point, separators are compact, non-ASCII stays unescaped, and numbers keep their shortest form."""
    document = {
        "zeta": [3, -0.0, 0.1, 1e-07, 1e16, 2.5, True, None],
        "Alpha": {"rivière": "Duwamish ☔", "count": 12, "quote": 'say "hi"\n\x1f'},
        "é": 1.0,
        "alpha": [],
    }
    expected = ('{"Alpha":{"count":12,"quote":"say \\"hi\\"\\n\\u001f","rivière":"Duwamish ☔"},'
                '"alpha":[],"zeta":[3,-0.0,0.1,1e-07,1e+16,2.5,true,null],"é":1.0}')
    assert canonical_json_bytes(document) == expected.encode("utf-8")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_canonical_json_bytes_rejects_non_finite_numbers(value: float) -> None:
    """NaN and infinities are not JSON numbers."""
    with pytest.raises(ValueError):
        canonical_json_bytes({"values": [1.0, value]})


def test_concurrent_atomic_writers_have_private_partial_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two writers must rename distinct synced partial files for the same destination."""
    path = tmp_path / "shared.json"
    barrier = threading.Barrier(2)
    sources: list[Path] = []
    real_replace = files_module.replace_with_retry

    def replace(source: Path, destination: Path, **options: float) -> None:
        sources.append(source)
        barrier.wait(timeout=5)
        real_replace(source, destination, **options)

    monkeypatch.setattr(files_module, "replace_with_retry", replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(write_atomically, path, payload) for payload in (b"first", b"second")]
        for call in calls:
            call.result()
    assert len(set(sources)) == 2
    assert path.read_bytes() in (b"first", b"second")
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX creation mode bits are not available on Windows")
def test_reserved_partial_publishes_normal_created_file_mode(tmp_path: Path) -> None:
    """A renamed partial keeps the 0666-and-umask mode of a normal open-created file."""
    normal = tmp_path / "normal.bin"
    with open(normal, "wb") as handle:
        handle.write(b"normal")
    destination = tmp_path / "published.bin"
    with reserved_partial(destination) as temporary:
        with open(temporary, "wb") as handle:
            handle.write(b"published")
            handle.flush()
            os.fsync(handle.fileno())
    replace_with_retry(temporary, destination)

    assert stat.S_IMODE(destination.stat().st_mode) == stat.S_IMODE(normal.stat().st_mode)


def test_reserved_partial_retries_a_name_collision_without_touching_its_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exclusive creation skips an occupied token and never truncates the occupant."""
    destination = tmp_path / "published.bin"
    occupied = tmp_path / "published.bin.occupied.partial"
    occupied.write_bytes(b"another writer's partial")
    tokens = iter(("occupied", "available"))
    monkeypatch.setattr(files_module.secrets, "token_hex", lambda length: next(tokens))

    with reserved_partial(destination) as temporary:
        assert temporary == tmp_path / "published.bin.available.partial"
        temporary.write_bytes(b"published")
    replace_with_retry(temporary, destination)

    assert occupied.read_bytes() == b"another writer's partial"
    assert destination.read_bytes() == b"published"
