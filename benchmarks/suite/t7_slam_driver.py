"""Time SLAM-SIGSIM's stages on the domain fixture (runs inside the SLAM reference image).

``t7_slam_domain.py slam`` runs this script in the image that ``tests/domain/reference/README.md``
describes, with the same mounts as the reference run. It imports
``tests/domain/reference/run_slam_reference.py`` and runs its ``main`` unchanged, timing each call
of its ``_run`` (one stage script in its own interpreter, as slam-plugin runs it) by script name,
and the whole run. It prints one JSON line with the stage times and the environment; the
reference files it writes go to a scratch directory and are discarded.

Usage (inside the container)::

    python t7_slam_driver.py <fixture dir> <slam sub_python dir> <slam-plugin src dir>
"""

from __future__ import annotations

import json
import platform
import sys
import tempfile
import time
from pathlib import Path


def main() -> None:
    """Run the reference driver with its stage calls timed and print the timings."""
    fixture, slam, plugin = (Path(value) for value in sys.argv[1:4])
    sys.path.insert(0, str(fixture / "reference"))
    import run_slam_reference as driver

    stages: dict[str, float] = {}
    calls: dict[str, int] = {}
    original = driver._run

    def timed(command: list[str], cwd: Path) -> None:
        """Run one stage script and add its wall time to its stage."""
        name = Path(command[1]).stem
        start = time.perf_counter()
        original(command, cwd)
        stages[name] = stages.get(name, 0.0) + time.perf_counter() - start
        calls[name] = calls.get(name, 0) + 1

    driver._run = timed
    scratch = Path(tempfile.mkdtemp())
    start = time.perf_counter()
    driver.main(slam, plugin, scratch / "work", scratch / "out")
    total = time.perf_counter() - start
    stages["driver_total"] = total
    stages["outside_stage_scripts"] = total - sum(value for key, value in stages.items() if key != "driver_total")
    print(json.dumps({"stages_seconds": stages, "calls": calls,
                      "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                      "versions": driver._versions()}}))


if __name__ == "__main__":
    main()
