"""Append stage timings to a CSV beside the outputs (stage, UTC start/end, wall seconds, items, throughput)."""

from __future__ import annotations

import csv
import datetime as dt
import os
import platform
from pathlib import Path

FIELDS = ["stage", "start_utc", "end_utc", "wall_seconds", "items", "item_unit", "throughput_per_s", "bytes",
          "mb_per_s", "threads", "cpu", "logical_cpus", "drive", "notes"]


def now() -> dt.datetime:
    """Return the current UTC time."""
    return dt.datetime.now(dt.timezone.utc)


def record(path: Path, stage: str, start: dt.datetime, end: dt.datetime, *, items: float = 0, item_unit: str = "",
           nbytes: int = 0, threads: int = 1, drive: str = "", notes: str = "") -> None:
    """Append one timing row, writing the header when the file is new."""
    wall = (end - start).total_seconds()
    row = {"stage": stage, "start_utc": start.isoformat(timespec="seconds"),
           "end_utc": end.isoformat(timespec="seconds"), "wall_seconds": f"{wall:.3f}", "items": items,
           "item_unit": item_unit, "throughput_per_s": f"{items / wall:.4g}" if wall > 0 and items else "",
           "bytes": nbytes or "", "mb_per_s": f"{nbytes / 1e6 / wall:.4g}" if wall > 0 and nbytes else "",
           "threads": threads, "cpu": platform.processor(), "logical_cpus": os.cpu_count(), "drive": drive,
           "notes": notes}
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)
