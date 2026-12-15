"""The platform shim: locks, atomic replacement, cache root."""

import os
from pathlib import Path

import pytest

from stochastics import _platform


def test_lock_and_unlock_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "lock"
    path.write_bytes(b"\0")
    with path.open("r+b") as handle:
        assert _platform.try_lock(handle)
        _platform.unlock(handle)
        assert _platform.try_lock(handle)
        _platform.unlock(handle)


def test_replace_with_retry_replaces_atomically(tmp_path: Path) -> None:
    source = tmp_path / "a.partial"
    target = tmp_path / "a.txt"
    target.write_text("old", encoding="utf-8")
    source.write_text("new", encoding="utf-8")
    _platform.replace_with_retry(source, target)
    assert target.read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_user_cache_dir_is_absolute_and_app_scoped() -> None:
    root = _platform.user_cache_dir("stochastics-test")
    assert root.is_absolute()
    assert root.name == "stochastics-test"


def test_lock_survives_reads_and_writes_through_the_handle(tmp_path: Path) -> None:
    path = tmp_path / "lock"
    path.write_bytes(b"\0" * 16)
    with path.open("r+b") as handle:
        assert _platform.try_lock(handle)
        handle.seek(8)
        handle.write(b"xy")
        handle.read(2)
        _platform.unlock(handle)
        assert _platform.try_lock(handle)
        _platform.unlock(handle)


def test_process_lock_creates_its_file_and_excludes_a_second_holder(tmp_path: Path) -> None:
    """The lock file is created with its directories; a second holder times out while the first holds it."""
    path = tmp_path / "locks" / "store.lock"
    with _platform.process_lock(path):
        assert path.stat().st_size == (1 if _platform.IS_WINDOWS else 0)
        with pytest.raises(TimeoutError, match="Timed out waiting for the lock"):
            with _platform.process_lock(path, timeout_s=0.05, poll_s=0.01):
                pass
    with _platform.process_lock(path, timeout_s=0.05):
        pass
    assert path.stat().st_size == (1 if _platform.IS_WINDOWS else 0)


def _winerror(code: int) -> OSError:
    """Return an error that carries only a Windows error code, as a lock failure reported without errno would."""
    error = OSError("lock refused")
    error.winerror = code  # type: ignore[attr-defined]
    return error


@pytest.mark.skipif(not _platform.IS_WINDOWS, reason="msvcrt.locking is Windows-only")
@pytest.mark.parametrize("error", [PermissionError(13, "lock is held"), OSError(11, "try again"), _winerror(33),
                                   _winerror(36)], ids=["eacces", "eagain", "winerror-33", "winerror-36"])
def test_windows_contention_errors_report_a_held_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      error: OSError) -> None:
    """EACCES, EAGAIN, and a winerror of 33 or 36 mean another process holds the byte; other errors raise."""
    import msvcrt

    assert error.errno in (None, 11, 13)

    path = tmp_path / "lock"
    path.write_bytes(b"\0")

    def refuse(fd: int, mode: int, length: int) -> None:
        raise error

    with path.open("r+b") as handle:
        monkeypatch.setattr(msvcrt, "locking", refuse)
        assert _platform.try_lock(handle) is False
        monkeypatch.setattr(msvcrt, "locking", lambda fd, mode, length: (_ for _ in ()).throw(OSError(9, "bad fd")))
        with pytest.raises(OSError, match="bad fd"):
            _platform.try_lock(handle)


def test_process_lock_retries_contention_until_the_lock_is_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused attempt waits ``poll_s`` and tries again."""
    real_try_lock = _platform.try_lock
    attempts: list[int] = []
    delays: list[float] = []

    def busy_once(handle: object) -> bool:
        attempts.append(1)
        return len(attempts) > 1 and real_try_lock(handle)  # type: ignore[arg-type]

    monkeypatch.setattr(_platform, "try_lock", busy_once)
    monkeypatch.setattr(_platform.time, "sleep", delays.append)
    with _platform.process_lock(tmp_path / "lock", poll_s=0.25):
        pass
    assert (len(attempts), delays) == (2, [0.25])


def test_replace_with_retry_retries_on_every_platform_with_the_budgeted_schedule(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused rename is retried after 0.05 s and then 0.1 s, on Windows and elsewhere alike."""
    source, target = tmp_path / "a.partial", tmp_path / "a.txt"
    source.write_text("new", encoding="utf-8")
    real_replace = os.replace
    refusals = [PermissionError(13, "held"), PermissionError(13, "held")]
    delays: list[float] = []

    def replace(first: Path, second: Path) -> None:
        if refusals:
            raise refusals.pop(0)
        real_replace(first, second)

    monkeypatch.setattr(_platform.os, "replace", replace)
    monkeypatch.setattr(_platform.time, "sleep", delays.append)
    _platform.replace_with_retry(source, target)
    assert delays == [0.05, 0.1]
    assert target.read_text(encoding="utf-8") == "new"


def test_process_death_releases_lock_without_exposing_partial_replacement(tmp_path: Path) -> None:
    """An actual competing process cannot acquire the lock; termination preserves the committed bytes."""
    import subprocess
    import sys

    lock, target, partial = tmp_path / "store.lock", tmp_path / "store", tmp_path / "store.partial"
    target.write_bytes(b"committed")
    script = (
        "import sys; from pathlib import Path; from stochastics import _platform\n"
        "with _platform.process_lock(Path(sys.argv[1])):\n"
        "    Path(sys.argv[2]).write_bytes(b'uncommitted')\n"
        "    print('locked', flush=True)\n"
        "    sys.stdin.read()\n"
    )
    child = subprocess.Popen([sys.executable, "-c", script, str(lock), str(partial)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(TimeoutError):
            with _platform.process_lock(lock, timeout_s=0.05, poll_s=0.01):
                pass
        assert target.read_bytes() == b"committed"
    finally:
        child.terminate()
        child.communicate(timeout=15)
    with _platform.process_lock(lock, timeout_s=1):
        assert target.read_bytes() == b"committed"
        _platform.replace_with_retry(partial, target)
    assert target.read_bytes() == b"uncommitted" and not partial.exists()
