"""Time one CLI command in a fresh process and write a receipt (for the T1 and T2 full-record runs).

The command runs as a child process with its own interpreter; wall time is measured around it
with ``time.perf_counter`` and includes interpreter start-up. Stdout and stderr are kept beside
the receipt only as their SHA-256 and the last lines, so machine paths in tool output stay out of
the published receipt unless a caller copies them in.

Usage::

    python benchmarks/suite/time_command.py --task t1 --side stochastics-stats -- python -m stochastics.gridded stats ...
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import write_receipt  # noqa: E402


def main(argv=None) -> int:
    """Run the command and write its receipt; exit with the command's status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--side", required=True)
    parser.add_argument("--describe", default="", help="what the command computes, recorded verbatim")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    runs = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        seconds = time.perf_counter() - start
        runs.append({"seconds": seconds, "returncode": completed.returncode,
                     "stdout_sha256": hashlib.sha256(completed.stdout.encode()).hexdigest(),
                     "stderr_tail": completed.stderr.strip().splitlines()[-3:]})
        if completed.returncode:
            break
    payload = {"describe": args.describe, "program": Path(command[0]).name,
               "arguments": [Path(a).name if ("\\" in a or "/" in a) else a for a in command[1:]],
               "runs": runs, "stages_seconds": {"command": min(r["seconds"] for r in runs)}}
    print(write_receipt(args.task, args.side, payload))
    print(runs)
    return runs[-1]["returncode"]


if __name__ == "__main__":
    raise SystemExit(main())
