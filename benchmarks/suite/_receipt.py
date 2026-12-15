"""Shared receipt writer for the cross-tool benchmark suite.

Every task script measures wall time with ``time.perf_counter`` and writes one JSON receipt
holding the measurements beside the environment that produced them: the machine, the CPU, the
interpreter and the numerical library versions, and the git revision of every repository a run
touched. Inputs are identified by content (fingerprints and byte counts), never by machine
paths, so a receipt can be published as it is.
"""

from __future__ import annotations

import datetime as _datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
"""The Stochastics checkout the suite belongs to."""

RECEIPTS = REPOSITORY / "docs" / "benchmarks" / "receipts"
"""Where task receipts are written."""


def _cpu_name() -> str:
    """Return the processor's marketing name, falling back to ``platform.processor``."""
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=30, check=False).stdout.strip()
            if out:
                return out
        except OSError:
            pass
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _memory_bytes() -> int | None:
    """Return the physical memory in bytes when psutil is importable."""
    try:
        import psutil  # noqa: PLC0415 - optional
    except ImportError:
        return None
    return int(psutil.virtual_memory().total)


def _load_percent() -> float | None:
    """Return the machine-wide CPU load over one second when psutil is importable.

    The suite runs on a workstation, so the receipt records how busy the machine already was.
    """
    try:
        import psutil  # noqa: PLC0415 - optional
    except ImportError:
        return None
    return float(psutil.cpu_percent(interval=1.0))


def _version(distribution: str) -> str | None:
    """Return an installed distribution's version, or None."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def git_revision(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Return the commit and the dirty flag of the git checkout containing ``path``."""
    try:
        sha = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=30, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=60, check=True).stdout.strip() != ""
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return {"commit": sha, "dirty": dirty}


def numerics_identity() -> dict[str, Any] | None:
    """Describe the RMC.Numerics assembly the run used: the pins of ``pynumerics`` and, once loaded, the file.

    The pins name the bundled ``Numerics.dll`` (version, assembly version, SHA-256 and, for a locally built
    assembly, its source commit and build command); when the .NET runtime is running, the loaded file's own
    assembly version, informational version and SHA-256 are recorded beside them. None when ``pynumerics``
    is not installed.
    """
    try:
        import pynumerics
    except ImportError:
        return None
    record: dict[str, Any] = {
        "version": pynumerics.NUMERICS_VERSION,
        "assembly_version": pynumerics.NUMERICS_ASSEMBLY_VERSION,
        "sha256": pynumerics.NUMERICS_SHA256,
        "source_commit": getattr(pynumerics, "NUMERICS_SOURCE_COMMIT", ""),
        "build_command": getattr(pynumerics, "NUMERICS_BUILD_COMMAND", ""),
    }
    if pynumerics.is_initialized():
        loaded = pynumerics.numerics_identity()
        record["loaded"] = {"assembly_version": loaded.version, "informational_version": loaded.informational_version,
                            "sha256": loaded.sha256}
    return record


def environment(repositories: dict[str, str | os.PathLike[str]] | None = None) -> dict[str, Any]:
    """Describe the machine, the interpreter, the libraries, RMC.Numerics and the repository revisions."""
    libraries = {name: _version(name) for name in ("numpy", "scipy", "numba", "llvmlite", "hydrostochastics",
                                                   "pythonnet", "pynumerics", "stormhub",
                                                   "pytest-benchmark")}
    revisions = {"stochastics": git_revision(REPOSITORY)}
    for name, path in (repositories or {}).items():
        revisions[name] = git_revision(path)
    return {
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "memory_bytes": _memory_bytes(),
            "cpu_load_percent_at_receipt": _load_percent(),
        },
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
        "libraries": {k: v for k, v in libraries.items() if v is not None},
        "numerics": numerics_identity(),
        "revisions": revisions,
    }


def file_identity(path: str | os.PathLike[str], hash_bytes: bool = True) -> dict[str, Any]:
    """Identify an input file by its name, size and (optionally) SHA-256, never by its full path."""
    target = Path(path)
    if target.is_dir():
        # A directory artifact: the SHA-256 over its files' relative paths and bytes, in sorted order.
        digest = hashlib.sha256()
        total = 0
        for item in sorted(p for p in target.rglob("*") if p.is_file()):
            digest.update(item.relative_to(target).as_posix().encode("utf-8"))
            data = item.read_bytes() if hash_bytes else b""
            digest.update(data)
            total += item.stat().st_size
        return {"name": target.name, "bytes": total, "sha256": digest.hexdigest() if hash_bytes else None}
    identity: dict[str, Any] = {"name": target.name, "bytes": target.stat().st_size}
    if hash_bytes:
        digest = hashlib.sha256()
        with open(target, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 24), b""):
                digest.update(chunk)
        identity["sha256"] = digest.hexdigest()
    return identity


class Timer:
    """Collects named wall-clock stage timings in insertion order."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        """Time the body of a ``with`` block and record it under ``name`` (summing repeats)."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + (time.perf_counter() - start)

    def measure(self, name: str, function: Callable[[], Any]) -> Any:
        """Call ``function`` inside a timed stage and return its result."""
        with self.stage(name):
            return function()


def write_receipt(task: str, side: str, payload: dict[str, Any], repositories: dict[str, Any] | None = None,
                  output: str | os.PathLike[str] | None = None) -> Path:
    """Write a receipt ``<task>-<side>-<UTC stamp>.json`` and return its path."""
    stamp = _datetime.datetime.now(_datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    document = {"task": task, "side": side, "utc": stamp, "environment": environment(repositories), **payload}
    target = Path(output) if output else RECEIPTS / f"{task}-{side}-{stamp}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    return target
