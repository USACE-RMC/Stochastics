"""Install the built wheel and source distribution into clean environments and check each one.

For every interpreter and every artifact, the artifact is installed (with its dependencies resolved from the package
index against its own metadata) into a fresh virtual environment outside the checkout, and
``scripts/check_installed_package.py`` runs there: it imports the installed package, checks its version, package
data and console command, and makes a first call into RMC.Numerics on the .NET 10 runtime::

    python -m build --outdir dist .
    python scripts/release/clean_install.py --dist dist --python py:3.12 --python py:3.14
    python scripts/release/clean_install.py --dist dist --docker 3.11,3.12,3.13,3.14

``--python`` takes an interpreter path, or ``py:<version>`` for the Windows launcher. ``--docker`` builds
``docker/clean-install.Dockerfile`` once per CPython version (the Linux check; the images are removed afterwards
unless ``--keep-images``). Each line of the summary is ``<platform> <python> <artifact>: OK`` or ``FAILED``; the
exit status is non-zero when any check failed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
"""The repository root."""

CHECK = ROOT / "scripts" / "check_installed_package.py"
"""The installed-distribution check run in every environment."""

VERSION = ROOT / "src" / "stochastics" / "_version.py"
"""The version module the check compares the installed version with."""

DOCKERFILE = ROOT / "docker" / "clean-install.Dockerfile"
"""The Linux clean-install image."""

IMAGE = "stochastics-clean-install"
"""The local image name; the tag is ``py<version>``."""


def artifacts(dist: Path) -> dict[str, Path]:
    """Return the one wheel and the one source distribution in a folder.

    Parameters
    ----------
    dist : pathlib.Path
        The folder ``python -m build`` wrote.

    Returns
    -------
    dict of str to pathlib.Path
        ``{"wheel": ..., "sdist": ...}``.

    Raises
    ------
    ValueError
        If the folder does not hold exactly one of each.
    """
    found = {"wheel": sorted(dist.glob("*.whl")), "sdist": sorted(dist.glob("*.tar.gz"))}
    for kind, paths in found.items():
        if len(paths) != 1:
            raise ValueError(f"{dist} must hold exactly one {kind}, found {[p.name for p in paths]}")
    return {kind: paths[0] for kind, paths in found.items()}


def _interpreter(spec: str) -> list[str]:
    """Return the command that starts an interpreter given as a path or ``py:<version>``."""
    return ["py", f"-{spec[3:]}"] if spec.startswith("py:") else [spec]


def _run(command: list[str], log: Path, cwd: Path | None = None) -> bool:
    """Run a command, append its output to a log file, and return whether it succeeded."""
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"$ {' '.join(command)}\n")
        stream.flush()
        result = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        stream.write(f"[exit {result.returncode}]\n")
    return result.returncode == 0


def check_local(spec: str, kind: str, artifact: Path, logs: Path) -> bool:
    """Install one artifact into a fresh environment of a local interpreter and run the check there."""
    log = logs / f"local-{spec.replace(':', '')}-{kind}.log"
    with tempfile.TemporaryDirectory(prefix="stochastics-clean-") as scratch:
        venv = Path(scratch) / "venv"
        if not _run([*_interpreter(spec), "-m", "venv", str(venv)], log):
            return False
        python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        return (_run([str(python), "-m", "pip", "install", "--quiet", "--upgrade", "pip"], log)
                and _run([str(python), "-m", "pip", "install", "--quiet", str(artifact)], log)
                and _run([str(python), str(CHECK), "--version-file", str(VERSION)], log, cwd=Path(scratch)))


def check_docker(version: str, found: dict[str, Path], logs: Path, keep: bool) -> dict[str, bool]:
    """Build the Linux image for one CPython version and run the check for each artifact."""
    tag = f"{IMAGE}:py{version}"
    log = logs / f"linux-py{version}.log"
    results = {}
    with tempfile.TemporaryDirectory(prefix="stochastics-clean-ctx-") as scratch:
        context = Path(scratch)
        (context / "dist").mkdir()
        for artifact in found.values():
            shutil.copy2(artifact, context / "dist" / artifact.name)
        shutil.copy2(CHECK, context / CHECK.name)
        shutil.copy2(VERSION, context / VERSION.name)
        built = _run(["docker", "build", "--build-arg", f"PYTHON={version}", "-t", tag, "-f", str(DOCKERFILE),
                      str(context)], log)
    try:
        for kind in found:
            results[kind] = built and _run(["docker", "run", "--rm", "-e", f"ARTIFACT={kind}", tag], log)
    finally:
        if built and not keep:
            _run(["docker", "image", "rm", tag], log)
    return results


def main(argv: list[str] | None = None) -> int:
    """Run the requested clean installs, print the summary and return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dist", type=Path, default=ROOT / "dist", help="the folder holding the built artifacts")
    parser.add_argument("--python", action="append", default=[], help="a local interpreter (path or py:<version>)")
    parser.add_argument("--docker", default="", help="comma-separated CPython versions to check on Linux")
    parser.add_argument("--logs", type=Path, help="the folder for the per-run logs (default: a new temporary one)")
    parser.add_argument("--keep-images", action="store_true", help="keep the Linux images after the run")
    args = parser.parse_args(argv)
    found = artifacts(args.dist)
    logs = args.logs or Path(tempfile.mkdtemp(prefix="stochastics-clean-logs-"))
    logs.mkdir(parents=True, exist_ok=True)
    summary = []
    for spec in args.python:
        for kind, artifact in found.items():
            summary.append((f"{sys.platform} {spec} {kind}", check_local(spec, kind, artifact, logs)))
    for version in filter(None, (v.strip() for v in args.docker.split(","))):
        for kind, ok in check_docker(version, found, logs, args.keep_images).items():
            summary.append((f"linux {version} {kind}", ok))
    for label, ok in summary:
        print(f"{label}: {'OK' if ok else 'FAILED'}")
    print(f"logs: {logs}")
    return 0 if summary and all(ok for _, ok in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
