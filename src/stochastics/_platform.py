"""The only module that branches on the operating system.

Everything else in the package is portable by construction: ``pathlib`` paths, forward
slashes in contracts, invariant number formatting, no ``locale``. The services here are the
ones Python does not provide portably: advisory file locks and the lock files that hold them
across processes, atomic replacement that survives transient sharing violations on Windows,
and the per-user cache root. ``IS_WINDOWS`` is the one platform flag the rest of the package
reads.
"""

from __future__ import annotations

import errno
import math
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

_LOCK_CONTENTION_WINERRORS = (33, 36)
"""Windows errors of a refused byte-range lock: ERROR_LOCK_VIOLATION and ERROR_SHARING_BUFFER_EXCEEDED."""

_MICROSECONDS_PER_SECOND = 1_000_000

IS_WINDOWS: bool = os.name == "nt"
"""True on Windows (``os.name == "nt"``)."""


def try_lock(handle: IO[bytes]) -> bool:
    """Try to take an exclusive, non-blocking advisory lock on an open file.

    Windows locks the first byte of the file with ``msvcrt.locking`` (the handle is seeked to
    offset 0 first, so a caller may read or write through it between lock and unlock); other
    systems use ``fcntl.flock``. Both conventions are process-scoped: threads of one process
    must serialize among themselves before calling this. Only "another process holds the
    lock" returns False: on Windows an error with errno ``EACCES`` or ``EAGAIN`` or with
    winerror 33 or 36, elsewhere ``BlockingIOError``. Every other failure (a closed handle, a
    file system without lock support) raises.

    Parameters
    ----------
    handle : IO[bytes]
        An open file object (any mode that permits locking on the platform).

    Returns
    -------
    bool
        True when the lock was taken; False when another process holds it.

    Raises
    ------
    OSError
        If the lock request fails for a reason other than contention.
    """
    if IS_WINDOWS:
        import msvcrt

        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if (error.errno in (errno.EACCES, errno.EAGAIN)
                    or getattr(error, "winerror", None) in _LOCK_CONTENTION_WINERRORS):
                return False
            raise
        return True
    import fcntl

    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def unlock(handle: IO[bytes]) -> None:
    """Release a lock taken by :func:`try_lock`.

    Parameters
    ----------
    handle : IO[bytes]
        The locked file object.
    """
    if IS_WINDOWS:
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def process_lock(path: Path, *, timeout_s: float | None = None, poll_s: float = 0.02) -> Iterator[None]:
    """Hold an exclusive lock file across processes.

    The lock file and its parent directories are created on first use, and the file is never
    removed: deleting it would let two holders lock different files. On Windows the lock covers
    the file's first byte, which a new lock file receives (a zero byte), so a lock file is one
    byte long there and empty elsewhere. The lock is taken with :func:`try_lock`, retried every
    ``poll_s`` seconds while another process holds it, and released with :func:`unlock`.
    Threads of one process keep their own thread lock around this one.

    Parameters
    ----------
    path : pathlib.Path
        Lock file.
    timeout_s : float or None, optional
        Longest wait in seconds; None waits indefinitely.
    poll_s : float, optional
        Delay between attempts in seconds, default 0.02.

    Yields
    ------
    None
        While the lock is held.

    Raises
    ------
    TimeoutError
        If the lock is not acquired within ``timeout_s``.
    OSError
        If the lock file cannot be created or a lock request fails for a reason other than
        contention.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = None if timeout_s is None else time.monotonic() + max(0.0, timeout_s)
    with open(path, "a+b") as handle:
        if IS_WINDOWS and handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\0")
            handle.flush()
        while not try_lock(handle):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for the lock {path}.")
            time.sleep(poll_s)
        try:
            yield
        finally:
            unlock(handle)


def replace_with_retry(source: Path, destination: Path, *, budget_seconds: float = 0.75,
                       first_delay_seconds: float = 0.05, max_delay_seconds: float = 2.0) -> None:
    """Rename a file over a destination, retrying with backoff while the rename is refused.

    ``os.replace`` is atomic on every platform, and an attempt that raises ``PermissionError``
    is followed by a wait and another attempt. The first wait lasts ``first_delay_seconds``
    and each later wait doubles the one before, up to ``max_delay_seconds``. A wait that would
    take the total waiting time past ``budget_seconds`` is not started; the
    ``PermissionError`` of the last attempt propagates instead. The budget and the delays are
    rounded to whole microseconds and the waits are added up in microseconds, so waits of 0.05
    and 0.1 seconds fit a budget of 0.15 seconds exactly. With the defaults the waits last
    0.05, 0.1, 0.2, and 0.4 seconds: five attempts across 0.75 seconds of waiting. With
    ``budget_seconds=20.0`` they last 0.05, 0.1, 0.2, 0.4, 0.8, and 1.6 seconds and then
    2 seconds eight times: 15 attempts across 19.15 seconds of waiting. On Windows a rename is
    refused while another process, such as a virus scanner, a search indexer, or a reader of
    the destination, holds the destination open.

    Parameters
    ----------
    source : pathlib.Path
        The file to rename.
    destination : pathlib.Path
        The path it replaces, on the same volume.
    budget_seconds : float, default 0.75
        Longest total waiting time between attempts, in seconds; finite and not negative. With
        0 the rename is attempted once.
    first_delay_seconds : float, default 0.05
        Wait after the first refused attempt, in seconds; finite and at least one microsecond.
    max_delay_seconds : float, default 2.0
        Longest single wait, in seconds; finite and at least ``first_delay_seconds``.

    Raises
    ------
    PermissionError
        If every attempt that the budget allows is refused.
    OSError
        If the rename fails for another reason, which is not retried.
    ValueError
        If ``budget_seconds`` is negative or not finite, or if a delay is not finite,
        ``first_delay_seconds`` is shorter than one microsecond, or ``first_delay_seconds``
        exceeds ``max_delay_seconds``.
    """
    if not (math.isfinite(budget_seconds) and budget_seconds >= 0.0 and math.isfinite(first_delay_seconds)
            and math.isfinite(max_delay_seconds)
            and 1 <= round(first_delay_seconds * _MICROSECONDS_PER_SECOND)
            <= round(max_delay_seconds * _MICROSECONDS_PER_SECOND)):
        raise ValueError("A rename retry needs a finite budget_seconds of at least 0 and finite delays with "
                         f"1 microsecond <= first_delay_seconds <= max_delay_seconds; got {budget_seconds!r}, "
                         f"{first_delay_seconds!r}, and {max_delay_seconds!r}.")
    budget = round(budget_seconds * _MICROSECONDS_PER_SECOND)
    delay = round(first_delay_seconds * _MICROSECONDS_PER_SECOND)
    longest = round(max_delay_seconds * _MICROSECONDS_PER_SECOND)
    waited = 0
    while True:
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if waited + delay > budget:
                raise
        time.sleep(delay / _MICROSECONDS_PER_SECOND)
        waited += delay
        delay = min(2 * delay, longest)


def user_cache_dir(app: str = "stochastics") -> Path:
    """Return the per-user cache root for an application.

    Windows uses ``%LOCALAPPDATA%``; other systems use ``$XDG_CACHE_HOME`` or ``~/.cache``.
    The directory is not created.

    Parameters
    ----------
    app : str, optional
        The application folder name (default ``"stochastics"``).

    Returns
    -------
    pathlib.Path
        The cache root for ``app``.
    """
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_CACHE_HOME")
        root = Path(base) if base else Path.home() / ".cache"
    return root / app
