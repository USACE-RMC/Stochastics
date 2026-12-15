"""T7: building SLAM transposition domains, Stochastics against SLAM-SIGSIM's own stage scripts.

Both sides run the synthetic domain fixture of ``tests/domain/slam_fixture.py`` (a 24 by 28 grid of
0.125-degree cells, six years of twelve hourly days, an irregular watershed, lakes and one gap) for
the three CLMPV runs of ``tests/domain/reference/``: the mean composite in SIM mode (sizes 2 and 4)
and in SIG mode (levels 0.05 and 0.25), and the median composite in SIM mode (size 3), with
24-hour storms and 10,000 bootstrap trials.

``slam`` runs ``t7_slam_driver.py`` in the SLAM reference image (SLAM-SIGSIM ``1a55b2a`` driven by
slam-plugin ``acb2edd``'s action logic, each stage script in its own interpreter as the plugin runs
them) and records each stage's time. ``stochastics`` times
``stochastics.domain.pipeline.build_transposition_domains`` for the same three runs, once in
``slam-compatible`` mode and once in the default ``corrected`` mode; each call runs all four stages
(PP2WAP, AMC, LMC, CLMPV), so the Stochastics total repeats the first three stages three times where
the reference runs them once. The first call of a process includes numba's compilation (or its cache
load); the receipt keeps every repeat.

Usage::

    python benchmarks/suite/t7_slam_domain.py slam --slam <SLAM-SIGSIM checkout> --plugin <slam-plugin checkout>
    python benchmarks/suite/t7_slam_domain.py stochastics --repeats 3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import git_revision, write_receipt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
DOMAIN_TESTS = REPOSITORY / "tests" / "domain"
IMAGE = "o3-slam-reference"
RUNS = (("mean", "SIM", (4, 2)), ("mean", "SIG", (0.05, 0.25)), ("median", "SIM", (3,)))
SEED = 20261022


def run_slam(slam: Path, plugin: Path, image: str) -> Path:
    """Run SLAM-SIGSIM's stages in the reference image and write the receipt."""
    command = ["docker", "run", "--rm", "-v", f"{DOMAIN_TESTS}:/fixture:ro", "-v", f"{slam / 'sub_python'}:/slam:ro",
               "-v", f"{plugin / 'src'}:/plugin:ro", "-v", f"{HERE}:/suite:ro", image, "python",
               "/suite/t7_slam_driver.py", "/fixture", "/slam", "/plugin"]
    start = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, check=False,
                               env={**os.environ, "MSYS_NO_PATHCONV": "1"})
    container_seconds = time.perf_counter() - start
    if completed.returncode:
        sys.stderr.write(completed.stderr[-4000:])
        raise SystemExit(completed.returncode)
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    payload = {
        "describe": ("SLAM-SIGSIM 1a55b2a stage scripts driven by slam-plugin acb2edd's action logic "
                     "(tests/domain/reference/run_slam_reference.py) on the domain fixture: PP2WAP and AMC per "
                     "year, LMC blocks, CLMPV mean SIM {2,4}, mean SIG {0.05,0.25}, median SIM {3}"),
        "container": result["environment"],
        "inputs": {"image": image, "calls": result["calls"]},
        "stages_seconds": result["stages_seconds"],
        "container_wall_seconds": container_seconds,
    }
    return write_receipt("t7", "slam", payload, repositories={"slam_sigsim": slam, "slam_plugin": plugin})


def run_stochastics(repeats: int) -> Path:
    """Time the three domain runs in both compatibility modes and write the receipt."""
    sys.path.insert(0, str(DOMAIN_TESTS))
    import slam_fixture as fixture

    from stochastics.domain.pipeline import build_transposition_domains
    from stochastics.domain.watershed import read_watershed

    class Day:
        """One fixture day in the shape ``build_transposition_domains`` reads."""

        def __init__(self, rainrate: np.ndarray) -> None:
            self.latitude, self.longitude, self.rainrate = fixture.LATITUDE, fixture.LONGITUDE, rainrate

    def read_day(day: np.datetime64) -> Day:
        """Return a fixture day."""
        year = int(str(day)[:4])
        return Day(fixture.daily_precipitation(year, int((day - np.datetime64(f"{year}-01-01"))
                                                       / np.timedelta64(1, "D"))))

    days = [day for year in fixture.YEARS for day in fixture.days(year)]
    watershed = read_watershed(fixture.WATERSHED)
    repeats_seconds: dict[str, list[float]] = {}
    outlines: dict[str, list[str]] = {}
    for _ in range(repeats):
        for compatibility in ("slam-compatible", "corrected"):
            for composite, mode, values in RUNS:
                name = f"{compatibility}_{composite}_{mode}"
                keywords = {"seed": SEED} if compatibility == "corrected" else {}
                start = time.perf_counter()
                run = build_transposition_domains(days, read_day, watershed, mode=mode, values=list(values),
                                                  composite=composite, compatibility=compatibility, **keywords)
                repeats_seconds.setdefault(name, []).append(time.perf_counter() - start)
                drawn = run.similarity if mode == "SIM" else run.significance.domains
                outlines[name] = [domain.geometry.wkt for domain in drawn if domain.geometry is not None]
    stages = {name: float(np.median(values)) for name, values in repeats_seconds.items()}
    for compatibility in ("slam-compatible", "corrected"):
        stages[f"{compatibility}_total"] = sum(stages[f"{compatibility}_{c}_{m}"] for c, m, _ in RUNS)
    reference = json.loads((DOMAIN_TESTS / "reference" / "slam_reference.json").read_text(encoding="utf-8"))
    payload = {
        "describe": ("stochastics.domain.pipeline.build_transposition_domains on the domain fixture: mean SIM {2,4}, "
                     "mean SIG {0.05,0.25}, median SIM {3}; every call runs PP2WAP, AMC, LMC and CLMPV"),
        "inputs": {"fixture_digest": fixture.record_digest(), "reference_fixture_digest": reference["fixture_digest"],
                   "repeats": repeats, "bootstrap_seed_corrected": SEED},
        "stages_seconds": stages,
        "all_repeats_seconds": repeats_seconds,
        "checks": {"domains": {name: len(values) for name, values in outlines.items()}},
    }
    return write_receipt("t7", "stochastics", payload, repositories={"stochastics_worktree": REPOSITORY})


def main(argv=None) -> int:
    """Dispatch the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    slam = sub.add_parser("slam")
    slam.add_argument("--slam", required=True, type=Path, help="SLAM-SIGSIM checkout at 1a55b2a")
    slam.add_argument("--plugin", required=True, type=Path, help="slam-plugin checkout at acb2edd")
    slam.add_argument("--image", default=IMAGE)
    ours = sub.add_parser("stochastics")
    ours.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.command == "slam":
        for path, commit in ((args.slam, "1a55b2a"), (args.plugin, "acb2edd")):
            revision = git_revision(path) or {}
            if not str(revision.get("commit", "")).startswith(commit):
                raise SystemExit(f"{path} is not at {commit}: {revision}")
        print(run_slam(args.slam, args.plugin, args.image))
    else:
        print(run_stochastics(args.repeats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
