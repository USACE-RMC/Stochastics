"""Profile one step of an SST study, in process, for where its time or its memory goes.

The step runs through ``sst_run.run_study(study, STEPS, only=[step], force=True)`` on a study whose earlier steps
have already run (a warm copy), so only that step's work is measured.

``--mode time`` runs it under ``cProfile`` and writes the ``.prof`` file and a summary: own time grouped by module and
the top functions by own and by cumulative time. A compiled kernel (numba, .NET through pythonnet, a numpy ufunc)
shows as one call; its cost is real but not broken down further.

``--mode memory`` runs it under ``tracemalloc`` and snapshots the traced allocations whenever the traced total
passes its last snapshot by 10 %, so the last snapshot is the set of blocks alive near the peak. Each live block is
charged to the innermost frame of its traceback inside ``stochastics``; numpy arrays are traced. Allocations of
child processes are not traced; ``run_timed.py`` measures their resident memory.

The two modes inflate the step's wall time differently, so they are separate runs and neither is the baseline.

Usage::

    python benchmarks/sop/profile_step.py PERF/studies/duwamish-sop-v2.json meteorology --mode memory --out PERF/profiles
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import sys
import threading
import time
import tracemalloc
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "suite"))
import _locks  # noqa: E402

__all__ = ["by_module", "module_of", "top_functions"]


def module_of(filename: str) -> str:
    """Return the module a profiled or traced frame belongs to.

    ``stochastics`` files give their dotted module; an installed package gives its top-level name; built-ins and frozen
    modules give ``builtins``; a standard-library file gives its top-level name.
    """
    if filename.startswith(("<", "~")) or not filename:
        return "builtins"
    parts = PureWindowsPath(filename).parts
    lowered = [part.lower() for part in parts]
    if "site-packages" in lowered:
        index = len(lowered) - 1 - lowered[::-1].index("site-packages")
        top = parts[index + 1] if index + 1 < len(parts) else parts[-1]
        if top.lower() != "stochastics":
            return top.removesuffix(".py")
        dotted = parts[index + 1:]
    elif "stochastics" in parts:
        index = len(parts) - 1 - parts[::-1].index("stochastics")
        dotted = parts[index:]
    else:
        if "lib" in lowered:
            index = len(lowered) - 1 - lowered[::-1].index("lib")
            if index + 1 < len(parts):
                return parts[index + 1].removesuffix(".py")
        return PureWindowsPath(filename).stem
    names = [part.removesuffix(".py") for part in dotted]
    if names[-1] == "__init__":
        names = names[:-1]
    return ".".join(names)


def by_module(stats: Mapping) -> list[dict]:
    """Return own time summed by module, largest first, from ``pstats.Stats.stats``."""
    totals: dict[str, float] = {}
    for (filename, _, _), (_, _, own, _, _) in stats.items():
        module = module_of(filename)
        totals[module] = totals.get(module, 0.0) + own
    return [{"module": module, "own_seconds": seconds} for module, seconds in sorted(totals.items(), key=lambda item: -item[1])]


def top_functions(stats: Mapping, key: str, count: int = 40) -> list[dict]:
    """Return the ``count`` functions with the most ``own`` or ``cumulative`` time."""
    column = {"own": 2, "cumulative": 3}[key]
    rows = sorted(stats.items(), key=lambda item: -item[1][column])[:count]
    return [{"function": f"{module_of(filename)}:{line}({name})", "calls": calls, "own_seconds": own, "cumulative_seconds": cumulative}
            for (filename, line, name), (_, calls, own, cumulative, _) in rows]


class _PeakSnapshots(threading.Thread):
    """Keep the tracemalloc snapshot nearest the traced peak."""

    def __init__(self, interval: float = 0.5, growth: float = 1.10, floor_bytes: int = 64 * 1024 * 1024) -> None:
        super().__init__(daemon=True)
        self._interval, self._growth, self._floor = interval, growth, floor_bytes
        self._halt = threading.Event()
        self.snapshot: tracemalloc.Snapshot | None = None
        self.snapshot_bytes = 0
        self.snapshot_seconds = 0.0

    def run(self) -> None:
        while not self._halt.wait(self._interval):
            current, _ = tracemalloc.get_traced_memory()
            if current > max(self._floor, self.snapshot_bytes * self._growth):
                started = time.perf_counter()
                self.snapshot, self.snapshot_bytes = tracemalloc.take_snapshot(), current
                self.snapshot_seconds += time.perf_counter() - started

    def stop(self) -> None:
        self._halt.set()
        self.join()


def attribute(snapshot: tracemalloc.Snapshot, count: int = 40) -> list[dict]:
    """Charge each live block to the innermost ``stochastics`` frame of its traceback; return the largest sites."""
    sites: dict[str, list] = {}
    for trace in snapshot.traces:
        site = None
        for frame in reversed(trace.traceback):
            module = module_of(frame.filename)
            if module.startswith("stochastics"):
                site = f"{module}:{frame.lineno}"
                break
        if site is None:
            frame = trace.traceback[-1]
            site = f"{module_of(frame.filename)}:{frame.lineno}"
        entry = sites.setdefault(site, [0, 0])
        entry[0] += trace.size
        entry[1] += 1
    rows = sorted(sites.items(), key=lambda item: -item[1][0])[:count]
    return [{"site": site, "bytes": size, "blocks": blocks} for site, (size, blocks) in rows]


class MemoryGuard(threading.Thread):
    """Stop the profile when this process's resident memory passes a limit (tracemalloc can double a step's footprint).

    Parameters
    ----------
    limit_gb : float
        The resident memory, GB, past which ``on_trip`` is called once.
    interval : float, optional
        Seconds between readings. Default 1.
    read_rss : callable, optional
        Returns the resident bytes. Default this process's, through psutil.
    on_trip : callable, optional
        Called with the reading in GB when the limit is passed. Default: report on stderr and end the process with exit
        code 4, leaving the step unfinished (profiles run on a scratch copy of the study, never on a bundle).
    """

    def __init__(self, limit_gb: float, interval: float = 1.0, read_rss=None, on_trip=None) -> None:
        super().__init__(daemon=True)
        if read_rss is None:
            import psutil  # noqa: PLC0415

            process = psutil.Process()
            read_rss = lambda: process.memory_info().rss  # noqa: E731
        self._limit, self._interval, self._read = limit_gb, interval, read_rss
        self._on_trip = on_trip or self._stop_process
        self._halt = threading.Event()
        self.peak_gb = 0.0
        self.tripped = False

    @staticmethod
    def _stop_process(gb: float) -> None:
        print(f"profile_step: resident memory {gb:.1f} GB passed the limit; stopping the profile.", file=sys.stderr, flush=True)
        _locks.release_held()  # os._exit skips the lock's own release
        os._exit(4)

    def check(self) -> None:
        """Take one reading and trip on the first one past the limit."""
        gb = self._read() / 1e9
        self.peak_gb = max(self.peak_gb, gb)
        if gb > self._limit and not self.tripped:
            self.tripped = True
            self._on_trip(gb)

    def run(self) -> None:
        while not self._halt.wait(self._interval):
            self.check()

    def stop(self) -> None:
        self._halt.set()
        self.join()


def profile(study_file: Path, step: str, mode: str, out: Path, frames: int = 12, max_rss_gb: float = 40.0) -> dict:
    """Run one step under the chosen profiler and return the summary; write the raw profile beside it."""
    from stochastics.study.sst_run import load_study, run_study  # noqa: PLC0415
    from stochastics.study.sst_steps import STEPS  # noqa: PLC0415

    guard = MemoryGuard(max_rss_gb)
    guard.start()
    study = load_study(study_file)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary: dict = {"study": study.name if hasattr(study, "name") else study_file.stem, "step": step, "mode": mode}
    if mode == "time":
        profiler = cProfile.Profile()
        profiler.enable()
        outcomes = run_study(study, STEPS, only=[step], force=True)
        profiler.disable()
        raw = out / f"{summary['study']}-{step}-{stamp}.prof"
        profiler.dump_stats(raw)
        stats = pstats.Stats(profiler).stats
        summary |= {"profile_file": raw.name, "total_own_seconds": sum(value[2] for value in stats.values()),
                    "by_module": by_module(stats)[:40], "top_own": top_functions(stats, "own"),
                    "top_cumulative": top_functions(stats, "cumulative")}
    else:
        tracemalloc.start(frames)
        watcher = _PeakSnapshots()
        watcher.start()
        outcomes = run_study(study, STEPS, only=[step], force=True)
        watcher.stop()
        _, peak = tracemalloc.get_traced_memory()
        snapshot = watcher.snapshot or tracemalloc.take_snapshot()
        tracemalloc.stop()
        summary |= {"traced_peak_gb": peak / 1e9, "snapshot_gb": watcher.snapshot_bytes / 1e9,
                    "snapshot_seconds": watcher.snapshot_seconds, "frames": frames, "sites": attribute(snapshot)}
    guard.stop()
    summary["rss_peak_gb_under_profiler"] = guard.peak_gb
    summary["max_rss_gb"] = max_rss_gb
    summary["wall_seconds_under_profiler"] = time.perf_counter() - started
    summary["outcomes"] = [{"name": outcome.name, "state": outcome.state, "seconds": outcome.seconds} for outcome in outcomes]
    return summary


def main(argv: list[str] | None = None) -> int:
    """Profile one step under the heavy-I/O lock and write a receipt."""
    from _receipt import write_receipt  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", type=Path)
    parser.add_argument("step")
    parser.add_argument("--mode", choices=("time", "memory"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--holder", "--session", dest="holder", default="benchmark", help="the holder written into the lock file")
    parser.add_argument("--wait-minutes", type=float, default=0.0)
    parser.add_argument("--queue-line", default=None, help="the line listed in heavy-io.queue while waiting; default the holder and the run")
    parser.add_argument("--max-rss-gb", type=float, default=40.0, help="stop the profile past this resident memory; default 40")
    parser.add_argument("--no-lock", action="store_true",
                        help="run without heavy-io.lock (a profile measures shares, not wall time)")
    args = parser.parse_args(argv)
    note = f"profiling {args.study.stem} {args.step} ({args.mode})"
    if args.no_lock:
        lock_text = "none (--no-lock)"
        summary = profile(args.study, args.step, args.mode, args.out, args.frames, args.max_rss_gb)
        full_suite = _locks.present(["full-suite.lock"])
    else:
        with _locks.held("heavy-io.lock", args.holder, wait_seconds=60 * args.wait_minutes, queue="heavy-io.queue",
                         queue_line=args.queue_line or f"{args.holder}: {note}", blocked_by=("full-suite.lock",), note=note) as lock:
            lock_text = lock.read_text(encoding="utf-8")
            summary = profile(args.study, args.step, args.mode, args.out, args.frames, args.max_rss_gb)
            full_suite = _locks.present(["full-suite.lock"])
    summary |= {"lock": lock_text, "full_suite_lock_at_end": bool(full_suite)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = write_receipt("sop-profile", f"{summary['study']}-{args.step}-{args.mode}", summary,
                         output=args.out / f"sop-profile-{summary['study']}-{args.step}-{args.mode}-{stamp}.json")
    print(json.dumps({key: summary[key] for key in ("step", "mode", "wall_seconds_under_profiler")}))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
