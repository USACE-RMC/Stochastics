"""A small processing-time log: one CSV row per compute stage, with the machine it ran on.

Commands and scripts that run long computes append rows to a ``timings.csv`` beside their outputs, so
runtimes can be compared across sessions and machines before speed work. Columns: ``stage``,
``start_utc``, ``end_utc``, ``wall_seconds``, ``items``, ``throughput_per_second``, ``threads``,
``logical_cpus``, ``processor``, ``drive``, ``notes``. The log is informative; nothing reads it back.
"""

from __future__ import annotations

import csv
import os
import platform
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["TIMING_COLUMNS", "TimingLog"]

TIMING_COLUMNS = ("stage", "start_utc", "end_utc", "wall_seconds", "items", "throughput_per_second", "threads",
                  "logical_cpus", "processor", "drive", "notes")
"""The columns of a timings CSV, in order."""


def _utc(moment: float) -> str:
    """Return a POSIX time as ISO 8601 UTC with seconds."""
    return datetime.fromtimestamp(moment, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TimingLog:
    """Append timing rows to a CSV file, creating it with a header row.

    Parameters
    ----------
    path : str or os.PathLike or None
        The CSV file; None records nothing (every call is a no-op).
    drive : str, optional
        The drive or volume the stage reads and writes; defaults to the anchor of ``path``.
    extra_columns : sequence of str, optional
        Columns after ``TIMING_COLUMNS`` that ``record`` fills from its ``extra`` mapping (a step's peak memory, say). Default none.
    """

    def __init__(self, path: str | os.PathLike[str] | None, drive: str | None = None, *, extra_columns: Sequence[str] = ()) -> None:
        self._path = None if path is None else Path(path)
        self._drive = drive if drive is not None else ("" if self._path is None else self._path.resolve().anchor)
        self._extra = tuple(extra_columns)

    def record(self, stage: str, started: float, ended: float, *, items: int | None = None, threads: int = 1,
               notes: str = "", extra: Mapping[str, object] | None = None) -> None:
        """Append one row.

        Parameters
        ----------
        stage : str
            The stage name.
        started, ended : float
            POSIX times (``time.time()``) of the start and end.
        items : int, optional
            Items processed (storms, events, bytes); the throughput is items per wall second.
        threads : int, default 1
            Threads the stage used.
        notes : str, default ""
            Free text.
        extra : mapping, optional
            Values of the log's ``extra_columns``; a column it lacks is left blank.
        """
        if self._path is None:
            return
        wall = max(ended - started, 0.0)
        throughput = "" if items is None or wall <= 0.0 else f"{items / wall:.6g}"
        row = [stage, _utc(started), _utc(ended), f"{wall:.3f}", "" if items is None else str(items), throughput,
               str(threads), str(os.cpu_count() or ""), platform.processor() or platform.machine(), self._drive, notes]
        row += ["" if (extra or {}).get(name) is None else str(extra[name]) for name in self._extra]
        self._path.parent.mkdir(parents=True, exist_ok=True)
        new = not self._path.exists()
        with self._path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            if new:
                writer.writerow((*TIMING_COLUMNS, *self._extra))
            writer.writerow(row)

    @contextmanager
    def stage(self, stage: str, *, items: int | None = None, threads: int = 1, notes: str = "") -> Iterator[dict]:
        """Time a block and append its row on exit; the yielded dict may set ``items`` and ``notes``.

        Parameters
        ----------
        stage : str
            The stage name.
        items : int, optional
            Items processed, if known before the block runs.
        threads : int, default 1
            Threads the stage used.
        notes : str, default ""
            Free text.

        Yields
        ------
        dict
            ``{"items": ..., "notes": ...}``, read when the block ends.
        """
        info = {"items": items, "notes": notes}
        started = time.time()
        try:
            yield info
        finally:
            self.record(stage, started, time.time(), items=info["items"], threads=threads, notes=str(info["notes"]))
