"""Machine-wide lock files for heavy runs on this workstation.

A lock is a file in the lock folder holding the holder's name and start time; it is created exclusively and removed
when the run ends. Runs on one machine agree on the names: ``heavy-io.lock`` for a timing run or a bulk copy, ``full-suite.lock``
for a full test run or an image build, ``hms-loop.lock`` for an HMS run. A timing run also waits while
``full-suite.lock`` exists (``blocked_by``). The folder is the environment variable ``STOCHASTICS_LOCKS``, or the
``directory`` a caller passes; with neither, taking a lock raises.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from stochastics._earlier_identifiers import environment_value

__all__ = ["LOCKS", "LockBusy", "held", "present", "release_held"]

LOCKS = Path(environment_value(os.environ, "STOCHASTICS_LOCKS")) if environment_value(os.environ, "STOCHASTICS_LOCKS") \
    else None
"""The lock folder, from ``STOCHASTICS_LOCKS``; None when it is unset."""


_HELD: dict[Path, str] = {}
"""The locks this process holds, with the text it wrote into each."""


def release_held() -> None:
    """Remove every lock this process holds that still carries its text; for a process about to end without unwinding."""
    for path, text in list(_HELD.items()):
        if _holder(path) == text:
            path.unlink(missing_ok=True)
        _HELD.pop(path, None)


class LockBusy(RuntimeError):
    """A lock, or a lock that blocks it, is held and the wait ran out."""


def _holder(path: Path) -> str:
    """Return a lock file's text, or a note that it vanished."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return "(released while reading)"


def present(names: Sequence[str], directory: Path | None = None) -> list[str]:
    """Return which of the named locks exist now in ``directory`` (default ``LOCKS``); none without a lock folder."""
    folder = LOCKS if directory is None else directory
    return [] if folder is None else [name for name in names if (folder / name).exists()]


def _lines(path: Path) -> list[str]:
    """Return a queue file's lines, or none when it is missing."""
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []


def _enqueue(path: Path, line: str) -> None:
    """List ``line`` in the queue file unless it is there already."""
    if line not in _lines(path):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _unqueue(path: Path, line: str) -> None:
    """Remove ``line`` from the queue file, keeping the others in order."""
    if path.exists():
        rest = [other for other in _lines(path) if other != line]
        path.write_text("".join(other + "\n" for other in rest), encoding="utf-8")


@contextmanager
def held(name: str, holder: str, *, directory: Path | None = None, wait_seconds: float = 0.0, poll_seconds: float = 30.0,
         blocked_by: Sequence[str] = (), note: str = "", queue: str | None = None, queue_line: str = "") -> Iterator[Path]:
    """Hold a lock for the body of a ``with`` block.

    Parameters
    ----------
    name : str
        The lock file's name, such as ``heavy-io.lock``.
    holder : str
        The holder written into the file, first word.
    directory : pathlib.Path, optional
        The lock folder; created when missing. Default ``LOCKS``.
    wait_seconds : float, optional
        How long to wait for the lock (and the blocking locks) to be free. Default 0: refuse at once.
    poll_seconds : float, optional
        The wait between attempts. Default 30.
    blocked_by : sequence of str, optional
        Locks whose presence also keeps this one from being taken. Default none.
    note : str, optional
        Text after the start time, saying what the run is.
    queue : str, optional
        The queue file beside the lock (``heavy-io.queue``): while waiting, ``queue_line`` is listed there (appended when
        absent), and it is removed the moment the lock is taken. Default none.
    queue_line : str, optional
        The waiter's line: its name, what for and how long.

    Yields
    ------
    pathlib.Path
        The lock file.

    Raises
    ------
    LockBusy
        If the wait runs out; the message names the holder.
    """
    folder = LOCKS if directory is None else Path(directory)
    if folder is None:
        raise ValueError("No lock folder: set STOCHASTICS_LOCKS or pass directory.")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    text = f"{holder} {datetime.now().astimezone().isoformat(timespec='seconds')} {note}".rstrip()
    deadline = time.monotonic() + wait_seconds
    queued = folder / queue if queue and queue_line else None
    while True:
        blocking = present(blocked_by, folder)
        if not blocking:
            try:
                with open(path, "x", encoding="utf-8") as handle:
                    handle.write(text)
                if queued is not None:
                    _unqueue(queued, queue_line)
                break
            except FileExistsError:
                reason = f"{name} is held: {_holder(path)}"
        else:
            reason = "; ".join(f"{other} is held: {_holder(folder / other)}" for other in blocking)
        if time.monotonic() >= deadline:
            if queued is not None and wait_seconds > 0:
                _unqueue(queued, queue_line)
            raise LockBusy(reason)
        if queued is not None:
            _enqueue(queued, queue_line)
        time.sleep(poll_seconds)
    _HELD[path] = text
    try:
        yield path
    finally:
        _HELD.pop(path, None)
        if _holder(path) == text:
            path.unlink(missing_ok=True)
