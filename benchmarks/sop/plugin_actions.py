"""Measure the plugin's actions one process each: wall, CPU, mean and peak vCPU, peak memory and I/O per action.

Each payload runs as ``<plugin python> -m stochastics_plugin run-local --payload PAYLOAD --store-root ROOT`` in a fresh
child process, sampled like ``run_timed.py``. Peak vCPU is the largest CPU rate over any ``--window`` seconds; mean vCPU
is CPU seconds over wall seconds. These are the per-action resource numbers of the plugin's runtime reference.

The plugin must import the Stochastics build under test: give ``--stochastics-src`` (put first on ``PYTHONPATH``) or
use a plugin environment installed from it; the receipt records where ``stochastics`` was imported from.

Usage::

    python benchmarks/sop/plugin_actions.py --plugin-python PLUGIN_PYTHON \\
        --store-root PERF/stores --payload prepare.json sample-events.json export-event.json --out PERF/receipts
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "suite"))
import _locks  # noqa: E402
from run_timed import Sample, TreeSampler  # noqa: E402

__all__ = ["peak_rate", "run_action"]


def peak_rate(samples: Sequence[Sample], window: float) -> float:
    """Return the largest CPU rate (cores) over any span of at least ``window`` seconds between two samples."""
    best, start = 0.0, 0
    for end in range(1, len(samples)):
        while start < end - 1 and samples[end].time - samples[start + 1].time >= window:
            start += 1
        span = samples[end].time - samples[start].time
        if span >= window:
            best = max(best, (samples[end].cpu_seconds - samples[start].cpu_seconds) / span)
    if best == 0.0 and len(samples) > 1:
        span = samples[-1].time - samples[0].time
        best = (samples[-1].cpu_seconds - samples[0].cpu_seconds) / span if span > 0 else 0.0
    return best


def _environment(stochastics_src: Path | None) -> dict[str, str]:
    environment = dict(os.environ)
    if stochastics_src is not None:
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(stochastics_src), environment.get("PYTHONPATH", "")]))
    return environment


def run_action(python: Path, payload: Path, store_root: Path, logs: Path, *, stochastics_src: Path | None = None,
               interval: float = 0.5, window: float = 5.0) -> dict:
    """Run one payload and return its measures."""
    document = json.loads(payload.read_text(encoding="utf-8"))
    actions = [action.get("type", action.get("name")) for action in document.get("actions", [])]
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out, err = logs / f"{payload.stem}-{stamp}.out.log", logs / f"{payload.stem}-{stamp}.err.log"
    command = [str(python), "-m", "stochastics_plugin", "run-local", "--payload", str(payload), "--store-root", str(store_root)]
    started = time.time()
    with open(out, "wb") as stdout, open(err, "wb") as stderr:
        child = subprocess.Popen(command, env=_environment(stochastics_src), stdout=stdout, stderr=stderr)
        sampler = TreeSampler(child.pid, interval)
        sampler.start()
        code = child.wait()
        sampler.stop()
    wall = time.time() - started
    samples = sampler.samples
    cpu = samples[-1].cpu_seconds if samples else 0.0
    return {"payload": payload.name, "actions": actions, "exit_code": code, "wall_seconds": wall, "cpu_seconds": cpu,
            "mean_vcpu": cpu / wall if wall > 0 else 0.0, "peak_vcpu": peak_rate(samples, window), "peak_window_seconds": window,
            "peak_rss_gb": max((s.rss_bytes for s in samples), default=0.0) / 1e9,
            "read_bytes": samples[-1].read_bytes if samples else 0, "write_bytes": samples[-1].write_bytes if samples else 0,
            "mean_busy_cores_machine": sum(s.busy_cores for s in samples) / max(len(samples), 1),
            "full_suite_lock_seen": any(s.full_suite_lock for s in samples), "logs": {"stdout": out.name, "stderr": err.name}}


def main(argv: list[str] | None = None) -> int:
    """Run the payloads in order under the heavy-I/O lock and write one receipt."""
    from _receipt import write_receipt  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plugin-python", type=Path, required=True)
    parser.add_argument("--store-root", type=Path, required=True)
    parser.add_argument("--payload", type=Path, nargs="+", required=True)
    parser.add_argument("--stochastics-src", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="duwamish")
    parser.add_argument("--holder", "--session", dest="holder", default="benchmark", help="the holder written into the lock file")
    parser.add_argument("--wait-minutes", type=float, default=0.0)
    parser.add_argument("--queue-line", default=None, help="the line listed in heavy-io.queue while waiting; default the holder and the run")
    args = parser.parse_args(argv)
    imported = subprocess.run([str(args.plugin_python), "-c", "import stochastics, stochastics_plugin; print(stochastics.__file__); "
                               "print(stochastics_plugin.__version__)"], capture_output=True, text=True,
                              env=_environment(args.stochastics_src), check=True).stdout.split()
    runs = []
    with _locks.held("heavy-io.lock", args.holder, wait_seconds=60 * args.wait_minutes, queue="heavy-io.queue",
                     queue_line=args.queue_line or f"{args.holder}: plugin actions {args.label}", blocked_by=("full-suite.lock",),
                     note=f"plugin actions {args.label}") as lock:
        lock_text = lock.read_text(encoding="utf-8")
        for repeat in range(args.repeats):
            for payload in args.payload:
                record = run_action(args.plugin_python, payload, args.store_root, args.out / "logs", stochastics_src=args.stochastics_src)
                record["repeat"] = repeat
                runs.append(record)
                print(f"{payload.name}: exit {record['exit_code']}, {record['wall_seconds']:.1f} s, mean vCPU {record['mean_vcpu']:.2f}, "
                      f"peak vCPU {record['peak_vcpu']:.2f}, peak {record['peak_rss_gb']:.2f} GB")
                if record["exit_code"] != 0:
                    break
    payload = {"label": args.label, "lock": lock_text, "stochastics_imported_from": imported[0] if imported else "",
               "plugin_version": imported[1] if len(imported) > 1 else "", "runs": runs}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(write_receipt("sop-plugin-actions", args.label, payload, output=args.out / f"sop-plugin-actions-{args.label}-{stamp}.json"))
    return 0 if all(run["exit_code"] == 0 for run in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
