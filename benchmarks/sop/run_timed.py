"""Time a whole SST study run, step by step: wall, CPU and vCPU, peak memory, I/O and the machine's other load.

The study runs as ``stochastics.study.sst_run.main([STUDY, "--force"])`` in a fresh child process (``RUNNER``), with this checkout's
``src`` first on ``PYTHONPATH``. A sampler thread reads the child's process tree once a ``--interval`` (psutil): the
resident memory summed over the tree, the CPU seconds and read and write bytes of every process seen (a child that has
ended keeps its last seen counts, so a short-lived worker loses at most one interval), the machine's busy cores, and
whether ``full-suite.lock`` appeared. After the run the runner's own ``timings.csv`` rows (one per step, with the step's
UTC start and end to the second and the runner's own sampled ``peak_rss_gb``) are joined to the samples by window, so
each step gets its CPU seconds, its effective vCPU (CPU seconds over wall seconds), its sampled peak, its I/O and the
busy cores of other processes during it. Step boundaries are good to about a second; the steps that matter run minutes.

Before and after each run the read-only inputs (every study path but ``data_dir``, ``out_dir`` and ``pot_dir``) are
snapshotted, and the receipt names any that changed. The run holds ``heavy-io.lock`` and does not start while
``full-suite.lock`` exists.

Usage::

    python benchmarks/sop/run_timed.py PERF/studies/duwamish-sop-v1.json \\
        --repeats 3 --out PERF/receipts
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "suite"))
import _locks  # noqa: E402
import stage_copy  # noqa: E402

__all__ = ["Sample", "TreeCounters", "TreeSampler", "join_steps", "read_timings", "run_once"]


@dataclass(frozen=True)
class Sample:
    """One reading of the process tree and the machine."""

    time: float
    rss_bytes: float
    cpu_seconds: float
    read_bytes: int
    write_bytes: int
    busy_cores: float
    full_suite_lock: bool


class TreeCounters:
    """Cumulative CPU seconds and I/O bytes over every process seen, each kept at its last reading after it ends."""

    def __init__(self) -> None:
        self._last: dict = {}

    def update(self, readings: Mapping) -> None:
        """Record the latest ``(cpu_seconds, read_bytes, write_bytes)`` of each process, keyed by a stable identity."""
        self._last.update(readings)

    @property
    def cpu_seconds(self) -> float:
        """CPU seconds of every process seen."""
        return float(sum(value[0] for value in self._last.values()))

    @property
    def read_bytes(self) -> int:
        """Bytes read by every process seen."""
        return int(sum(value[1] for value in self._last.values()))

    @property
    def write_bytes(self) -> int:
        """Bytes written by every process seen."""
        return int(sum(value[2] for value in self._last.values()))


class TreeSampler(threading.Thread):
    """Sample a process and its descendants until ``stop`` is called."""

    def __init__(self, pid: int, interval: float = 1.0, locks: Path | None = None) -> None:
        super().__init__(daemon=True)
        import psutil  # noqa: PLC0415 - needed only for live runs

        self._psutil = psutil
        self._root = psutil.Process(pid)
        self._interval = interval
        self._locks = _locks.LOCKS if locks is None else locks
        self._counters = TreeCounters()
        self._processes: list = [self._root]
        self._halt = threading.Event()
        self.samples: list[Sample] = []
        psutil.cpu_percent(None)

    def _read(self) -> None:
        psutil = self._psutil
        try:
            processes = [self._root, *self._root.children(recursive=True)]
            self._processes = processes
        except psutil.Error:
            # The root has ended: read the processes last seen, so its children's final counts are kept.
            processes = [process for process in self._processes if process.is_running()]
        rss, readings = 0, {}
        for process in processes:
            try:
                with process.oneshot():
                    memory = process.memory_info().rss
                    times = process.cpu_times()
                    try:
                        io = process.io_counters()
                        read, write = io.read_bytes, io.write_bytes
                    except (psutil.Error, AttributeError):
                        read = write = 0
                    readings[(process.pid, process.create_time())] = (times.user + times.system, read, write)
                rss += memory
            except psutil.Error:
                continue
        self._counters.update(readings)
        busy = psutil.cpu_percent(None) / 100.0 * (psutil.cpu_count() or 1)
        self.samples.append(Sample(time.time(), float(rss), self._counters.cpu_seconds, self._counters.read_bytes,
                                   self._counters.write_bytes, busy, bool(_locks.present(["full-suite.lock"], self._locks))))

    def run(self) -> None:
        while not self._halt.is_set():
            self._read()
            self._halt.wait(self._interval)
        self._read()

    def stop(self) -> None:
        """Stop sampling after one last reading."""
        self._halt.set()
        self.join()


def _epoch(text: str) -> float:
    """Return a ``%Y-%m-%dT%H:%M:%SZ`` UTC time as POSIX seconds."""
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def read_timings(path: Path) -> list[dict]:
    """Return the runner's timing rows with ``start`` and ``end`` as POSIX seconds and ``wall_seconds`` as a float."""
    with open(path, newline="", encoding="utf-8") as handle:
        return [{**row, "start": _epoch(row["start_utc"]), "end": _epoch(row["end_utc"]), "wall_seconds": float(row["wall_seconds"])}
                for row in csv.DictReader(handle)]


def join_steps(rows: Sequence[Mapping], samples: Sequence[Sample], started: float) -> list[dict]:
    """Measure each step of one run from the samples inside its window.

    Parameters
    ----------
    rows : sequence of mapping
        The runner's timing rows (``read_timings``); rows that started before this run are dropped.
    samples : sequence of Sample
        The run's samples, in time order.
    started : float
        POSIX time the run started.

    Returns
    -------
    list of dict
        One entry per step row of this run, in order, with ``attempt`` counting a step that ran again.
    """
    times = [sample.time for sample in samples]

    def at(moment: float) -> Sample:
        return samples[max(bisect.bisect_right(times, moment) - 1, 0)]

    first, attempts, steps = int(started) - 1, {}, []
    for row in rows:
        if row["start"] < first:
            continue
        start, end = row["start"], row["end"]
        attempts[row["stage"]] = attempts.get(row["stage"], 0) + 1
        inside = [sample for sample in samples if start <= sample.time <= end]
        cpu = at(end).cpu_seconds - at(start).cpu_seconds
        span = end - start
        wall = row["wall_seconds"]
        runner_peak = row.get("peak_rss_gb") or ""
        steps.append({
            "step": row["stage"],
            "attempt": attempts[row["stage"]],
            "start_utc": row.get("start_utc", ""),
            "wall_seconds": wall,
            "cpu_seconds": cpu,
            "vcpu": cpu / wall if wall > 0 else 0.0,
            "peak_rss_gb_sampled": max(sample.rss_bytes for sample in inside) / 1e9 if inside else None,
            "peak_rss_gb_runner": float(runner_peak) if runner_peak else None,
            "read_bytes": at(end).read_bytes - at(start).read_bytes,
            "write_bytes": at(end).write_bytes - at(start).write_bytes,
            "other_busy_cores": fmean(sample.busy_cores for sample in inside) - (cpu / span if span > 0 else 0.0) if inside else None,
            "full_suite_lock_seen": any(sample.full_suite_lock for sample in inside),
        })
    return steps


def _child_environment() -> dict[str, str]:
    """Return the environment with this checkout's ``src`` first on ``PYTHONPATH``."""
    environment = dict(os.environ)
    source = str(REPOSITORY / "src")
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [source, environment.get("PYTHONPATH", "")]))
    return environment


def imported_from() -> str:
    """Return where the child interpreter imports ``stochastics`` from, to prove the run measures this checkout."""
    return subprocess.run([sys.executable, "-c", "import stochastics; print(stochastics.__file__)"], capture_output=True, text=True,
                          env=_child_environment(), check=True).stdout.strip()


RUNNER = "import sys; from stochastics.study.sst_run import main; sys.exit(main(sys.argv[1:]))"
"""The child's program: the study runner's ``main``, imported. ``python -m stochastics.study.sst_run`` would load the module
twice (as ``__main__`` and as the module the steps import), and its ``GateVerdict`` check then refuses every step verdict; the
six-basin runs called ``main`` through an import the same way (the predecessor package's ``recipes.sst_run``)."""


def run_once(study_file: Path, logs: Path, *, interval: float = 1.0, steps: Sequence[str] | None = None) -> dict:
    """Run one study once with ``--force`` and return the run's record (per-step measures, totals, input check)."""
    study = json.loads(Path(study_file).read_text(encoding="utf-8"))
    read_only = stage_copy.read_only_paths(study)
    before = stage_copy.snapshot(read_only)
    command = [sys.executable, "-c", RUNNER, str(study_file), "--force"]
    if steps:
        command += ["--steps", *steps]
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stdout, stderr = logs / f"{study['name']}-{stamp}.out.log", logs / f"{study['name']}-{stamp}.err.log"
    started = time.time()
    with open(stdout, "wb") as out, open(stderr, "wb") as err:
        child = subprocess.Popen(command, cwd=str(REPOSITORY), env=_child_environment(), stdout=out, stderr=err)
        sampler = TreeSampler(child.pid, interval)
        sampler.start()
        code = child.wait()
        sampler.stop()
    ended = time.time()
    after = stage_copy.snapshot(read_only)
    timings = Path(study["out_dir"]) / "timings.csv"
    rows = read_timings(timings) if timings.exists() else []  # a run that failed before its first step has none
    joined = join_steps(rows, sampler.samples, started)
    samples_file = logs / f"{study['name']}-{stamp}.samples.csv"
    with open(samples_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(sampler.samples[0])))
        writer.writeheader()
        writer.writerows(asdict(sample) for sample in sampler.samples)
    return {
        "exit_code": code,
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
        "wall_seconds": ended - started,
        "cpu_seconds": sampler.samples[-1].cpu_seconds,
        "peak_rss_gb": max(sample.rss_bytes for sample in sampler.samples) / 1e9,
        "mean_other_busy_cores": fmean(sample.busy_cores for sample in sampler.samples) - sampler.samples[-1].cpu_seconds / max(ended - started, 1e-9),
        "full_suite_lock_seen": any(sample.full_suite_lock for sample in sampler.samples),
        "read_only_inputs_changed": stage_copy.snapshot_changes(before, after),
        "read_only_inputs": {key: {"before": before[key], "after": after[key]} for key in before},
        "steps": joined,
        "logs": {"stdout": stdout.name, "stderr": stderr.name, "samples": samples_file.name},
    }


def main(argv: list[str] | None = None) -> int:
    """Run a study ``--repeats`` times under the heavy-I/O lock and write one receipt."""
    from _receipt import write_receipt  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--steps", nargs="+", default=None, help="only these steps (each with --force); default all")
    parser.add_argument("--out", type=Path, required=True, help="folder for the receipt, logs and samples")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--holder", "--session", dest="holder", default="benchmark", help="the holder written into the lock file")
    parser.add_argument("--wait-minutes", type=float, default=0.0)
    parser.add_argument("--queue-line", default=None, help="the line listed in heavy-io.queue while waiting; default the holder and the run")
    args = parser.parse_args(argv)
    study = json.loads(args.study.read_text(encoding="utf-8"))
    note = f"timing {study['name']} x{args.repeats}"
    with _locks.held("heavy-io.lock", args.holder, wait_seconds=60 * args.wait_minutes, queue="heavy-io.queue",
                     queue_line=args.queue_line or f"{args.holder}: {note}", blocked_by=("full-suite.lock",), note=note) as lock:
        lock_text = lock.read_text(encoding="utf-8")
        source = imported_from()
        runs = []
        for repeat in range(args.repeats):
            run = run_once(args.study, args.out / "logs", interval=args.interval, steps=args.steps)
            runs.append(run)
            print(f"{study['name']} run {repeat + 1}: exit {run['exit_code']}, {run['wall_seconds']:.0f} s, peak {run['peak_rss_gb']:.2f} GB, "
                  f"other load {run['mean_other_busy_cores']:.1f} cores, inputs changed {run['read_only_inputs_changed'] or 'none'}")
            if run["exit_code"] != 0:
                break
    payload = {"study": study["name"], "study_file_name": args.study.name, "steps_requested": args.steps, "repeats": args.repeats,
               "interval_seconds": args.interval, "lock": lock_text, "stochastics_imported_from": source, "runs": runs}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = write_receipt("sop-study", study["name"], payload, output=args.out / f"sop-study-{study['name']}-{stamp}.json")
    print(path)
    return 0 if all(run["exit_code"] == 0 for run in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
