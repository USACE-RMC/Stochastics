"""Copy SST studies and the folders they write to a perf area, verified by SHA-256, and write repointed study files.

A study writes under its ``data_dir``, its ``out_dir`` and its ``pot_dir`` (the POT steps' record and cubes, by default
``data_dir / "pot"``). Those folders are copied; the copied study file points the three keys at the copies, and every
other path (watershed, domain, sub-basins, AORC caches, GHCN, PRISM, sampling map) stays as it was and is only read.
``snapshot`` records the file count, bytes and newest modification time of each of those read-only inputs, so a run
that wrote to one shows up when the snapshots before and after it are compared.

Usage (holds ``heavy-io.lock`` for the copy)::

    python benchmarks/sop/stage_copy.py --dest PERF \\
        --study STUDIES/duwamish-sop-v1.json STUDIES/duwamish-sop-v2.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _locks  # noqa: E402

__all__ = ["WRITTEN", "apply_settings", "copy_roots", "copy_verified", "read_only_paths", "repoint", "snapshot", "snapshot_changes", "verify"]

WRITTEN = ("data_dir", "out_dir", "pot_dir")
"""The study keys whose folders a run writes into."""

_CHUNK = 8 * 1024 * 1024


def _sha256(path: Path) -> str:
    """Return a file's SHA-256."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def _inside(path: Path, root: Path) -> bool:
    """Return whether ``path`` is ``root`` or lies under it."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def repoint(study: Mapping, roots: Sequence[tuple[Path, Path]]) -> dict:
    """Return a copy of a study whose written paths point into the copied roots.

    Parameters
    ----------
    study : mapping
        The study file's contents.
    roots : sequence of (pathlib.Path, pathlib.Path)
        Each copied folder and where it was copied to.

    Returns
    -------
    dict
        The study with ``data_dir``, ``out_dir`` and ``pot_dir`` moved (those it has); everything else unchanged.

    Raises
    ------
    ValueError
        If a written path lies under no copied root.
    """
    moved = copy.deepcopy(dict(study))
    for key in WRITTEN:
        if key not in moved:
            continue
        path = Path(moved[key])
        matches = [(source, target) for source, target in roots if _inside(path, Path(source))]
        if not matches:
            raise ValueError(f"The study's {key} ({path}) lies under no copied folder; copy it too.")
        source, target = max(matches, key=lambda pair: len(Path(pair[0]).parts))
        moved[key] = str(Path(target) / path.relative_to(Path(source)))
    return moved


def _strings(value, prefix: str) -> Iterable[tuple[str, str]]:
    """Yield the dotted key and value of every string in a nested study value."""
    if isinstance(value, str):
        yield prefix, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, f"{prefix}[{index}]")


def read_only_paths(study: Mapping) -> dict[str, Path]:
    """Return the study's input paths that a run only reads: every absolute path but the written ones, by dotted key."""
    return {key: Path(value) for key, value in _strings({k: v for k, v in study.items() if k not in WRITTEN}, "")
            if Path(value).is_absolute()}


def copy_roots(study: Mapping) -> list[Path]:
    """Return the folders to copy for a study: its ``data_dir``, and its ``out_dir`` and ``pot_dir`` where they lie outside it."""
    data = Path(study["data_dir"])
    roots = [data]
    for key in ("out_dir", "pot_dir"):
        if key in study and not _inside(Path(study[key]), data):
            roots.append(Path(study[key]))
    return roots


def copy_verified(source: Path, target: Path) -> list[dict]:
    """Copy a folder file by file, verifying each copy by SHA-256; a target file that already matches is left.

    Parameters
    ----------
    source, target : pathlib.Path
        The folder and its copy.

    Returns
    -------
    list of dict
        One entry per file, sorted by path: ``path`` (relative, ``/``-separated), ``bytes``, ``sha256`` and ``copied``
        (False when the target already matched).

    Raises
    ------
    OSError
        On any read or write error, or when a copy does not match its source.
    """
    source, target = Path(source), Path(target)
    files = sorted(path for path in source.rglob("*") if path.is_file())
    manifest = []
    for path in files:
        relative = path.relative_to(source).as_posix()
        destination = target / relative
        digest = _sha256(path)
        copied = not (destination.is_file() and destination.stat().st_size == path.stat().st_size and _sha256(destination) == digest)
        if copied:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            if _sha256(destination) != digest:
                raise OSError(f"The copy of {relative} does not match its source.")
        manifest.append({"path": relative, "bytes": path.stat().st_size, "sha256": digest, "copied": copied})
    return manifest


def verify(manifest: Sequence[Mapping], root: Path) -> list[str]:
    """Return the manifest's paths that are missing under ``root`` or whose SHA-256 differs."""
    bad = []
    for entry in manifest:
        path = Path(root) / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or _sha256(path) != entry["sha256"]:
            bad.append(entry["path"])
    return bad


def snapshot(paths: Mapping[str, Path]) -> dict[str, dict]:
    """Return each path's file count, bytes and newest modification time (``exists`` False when it is missing)."""
    records = {}
    for key, path in paths.items():
        path = Path(path)
        if path.is_file():
            stat = path.stat()
            records[key] = {"exists": True, "files": 1, "bytes": stat.st_size, "newest_mtime": stat.st_mtime}
        elif path.is_dir():
            files = size = 0
            newest = path.stat().st_mtime
            for folder, _, names in os.walk(path):
                newest = max(newest, os.stat(folder).st_mtime)
                for name in names:
                    stat = os.stat(os.path.join(folder, name))
                    files, size, newest = files + 1, size + stat.st_size, max(newest, stat.st_mtime)
            records[key] = {"exists": True, "files": files, "bytes": size, "newest_mtime": newest}
        else:
            records[key] = {"exists": False}
    return records


def snapshot_changes(before: Mapping[str, Mapping], after: Mapping[str, Mapping]) -> list[str]:
    """Return the keys whose snapshot changed."""
    return sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))


def apply_settings(study: Mapping, settings: Sequence[str]) -> dict:
    """Return a copy of a study with ``KEY=JSON`` settings applied; a dotted key sets a nested value.

    Parameters
    ----------
    study : mapping
        The study file's contents.
    settings : sequence of str
        Each ``KEY=VALUE`` with ``VALUE`` in JSON, such as ``normalized_catalog="zstd-f32"``.

    Returns
    -------
    dict
        The changed study.

    Raises
    ------
    ValueError
        If a setting has no ``=``, its value is not JSON, or it would move a written path.
    """
    changed = copy.deepcopy(dict(study))
    for setting in settings:
        key, separator, text = setting.partition("=")
        if not separator or not key:
            raise ValueError(f"A setting is KEY=JSON; got {setting!r}.")
        try:
            value = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"The value of {key} is not JSON: {text!r}.") from error
        names = key.split(".")
        if names[0] in WRITTEN:
            raise ValueError(f"{names[0]} is set by the copy, not by a setting.")
        node = changed
        for name in names[:-1]:
            node = node.setdefault(name, {})
        node[names[-1]] = value
    return changed


def stage(study_file: Path, dest: Path, settings: Sequence[str] = ()) -> dict:
    """Copy one study's written folders under ``dest / name`` and write its repointed study file; return the copy record."""
    study = json.loads(Path(study_file).read_text(encoding="utf-8"))
    name = study["name"]
    roots = []
    for index, root in enumerate(copy_roots(study)):
        roots.append((root, dest / name / ("data" if index == 0 else root.name)))
    started = time.time()
    manifests = {}
    for source, target in roots:
        manifest = copy_verified(source, target)
        bad = verify(manifest, target)
        if bad:
            raise OSError(f"{len(bad)} copied files of {source} do not verify, first {bad[0]}.")
        manifests[str(target)] = {"source": str(source), "files": len(manifest), "bytes": sum(e["bytes"] for e in manifest),
                                  "copied": sum(e["copied"] for e in manifest), "entries": manifest}
    moved = apply_settings(repoint(study, roots), settings)
    studies = dest / "studies"
    (studies / "original").mkdir(parents=True, exist_ok=True)
    shutil.copy2(study_file, studies / "original" / Path(study_file).name)
    (studies / f"{name}.json").write_text(json.dumps(moved, indent=1), encoding="utf-8")
    record = {"study": name, "source_study": str(study_file), "study_sha256": _sha256(Path(study_file)),
              "copied_study": str(studies / f"{name}.json"), "settings": list(settings), "seconds": round(time.time() - started, 1), "roots": manifests}
    (dest / "manifests").mkdir(parents=True, exist_ok=True)
    (dest / "manifests" / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    """Copy the studies under the heavy-I/O lock and print a line per copied folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", nargs="+", type=Path, help="the original study files to copy")
    parser.add_argument("--dest", type=Path, help="the perf area")
    parser.add_argument("--set", dest="settings", action="append", default=[], metavar="KEY=JSON",
                        help="a study setting for the copied study file; repeatable")
    parser.add_argument("--edit", nargs="+", type=Path, default=None,
                        help="apply --set to these copied study files in place, copying nothing")
    parser.add_argument("--holder", "--session", dest="holder", default="benchmark", help="the holder written into the lock file")
    parser.add_argument("--wait-minutes", type=float, default=0.0, help="how long to wait for heavy-io.lock; default refuse at once")
    parser.add_argument("--queue-line", default=None, help="the line listed in heavy-io.queue while waiting; default the holder and the run")
    args = parser.parse_args(argv)
    if args.edit:
        for path in args.edit:
            changed = apply_settings(json.loads(path.read_text(encoding="utf-8")), args.settings)
            path.write_text(json.dumps(changed, indent=1), encoding="utf-8")
            print(f"{path.name}: set {', '.join(args.settings) or 'nothing'}")
        return 0
    if not args.study or args.dest is None:
        parser.error("--study and --dest are needed to copy")
    with _locks.held("heavy-io.lock", args.holder, wait_seconds=60 * args.wait_minutes, queue="heavy-io.queue",
                     queue_line=args.queue_line or f"{args.holder}: perf study copy", note="perf study copy"):
        for study_file in args.study:
            record = stage(study_file, args.dest, args.settings)
            for target, root in record["roots"].items():
                print(f"{record['study']}: {root['source']} -> {target}: {root['files']} files, {root['bytes'] / 1e9:.2f} GB, "
                      f"{root['copied']} copied, all verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
