"""Move a study's files to another folder or volume: rewrite the absolute paths its JSON files hold under an old root to a new one.

Usage::

    python -m stochastics.study.relocate FILE.json [FILE.json ...] --from /mnt/old/hydrology --to /mnt/new/hydrology

A study file may hold absolute paths (its inputs, its folders, a ``catalog_build`` block's caches, a GROW barrier's layer).
``relocate_file`` rewrites every text value of a JSON document that is a path at or under ``old`` (only at a folder boundary, so
``/data-old`` is not under ``/data``; a drive path compared without regard to case or slash direction, a POSIX path exactly) to the
same path under ``new``, written with forward slashes, and keeps the document as it first was beside it (``<name>.json.bak``, never
overwritten by a later rewrite). A relative path, which resolves against the study file's folder, needs no rewrite.

A GROW grid's ``grid.json`` is not rewritten: the domain step reads it by content (its rewrite would rerun the domain step and every step
after it), and the barrier it records is compared by its layer's digest (``stochastics.domain.grow.barrier.differences``), not its path.

The step stamps need nothing from this module: from stamp form 2 (``sst_run.STAMP_FORM``) a step's digest holds its inputs by content
and its paths by file name. A study whose stamps are still form 1 is restamped where it stands, before the copy
(``python -m stochastics.study.sst_run STUDY.json --restamp``).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path, PureWindowsPath
from typing import Any

__all__ = ["main", "relocate_file", "relocated"]


def _parts(text: str) -> list[str]:
    """Return a path's parts with its drive or root first; a drive path's case-folded (Windows paths ignore case), a POSIX path's as
    written."""
    path = PureWindowsPath(text)
    fold = str.casefold if path.drive else str
    return [fold(part).replace("\\", "/").rstrip("/") or "/" for part in path.parts]


def relocated(text: str, old: str, new: str) -> str | None:
    """Return a path moved from under ``old`` to under ``new``, or None when it does not lie at or under ``old``.

    Parameters
    ----------
    text : str
        The path, absolute.
    old, new : str
        The old and new roots.

    Returns
    -------
    str or None
        The new path with forward slashes, or None.
    """
    if not PureWindowsPath(text).is_absolute() and not text.startswith("/"):
        return None
    root, path = _parts(old), _parts(text)
    if len(path) < len(root) or path[:len(root)] != root:
        return None
    rest = PureWindowsPath(text).parts[len(root):]
    return "/".join([str(new).replace("\\", "/").rstrip("/"), *rest])


def _walk(value: Any, old: str, new: str, where: str, changed: list[str]) -> Any:
    """Return a JSON value with its paths under ``old`` moved, naming each in ``changed``."""
    if isinstance(value, str):
        moved = relocated(value, old, new)
        if moved is None:
            return value
        changed.append(where)
        return moved
    if isinstance(value, dict):
        return {key: _walk(item, old, new, f"{where}.{key}" if where else key, changed) for key, item in value.items()}
    if isinstance(value, list):
        return [_walk(item, old, new, f"{where}[{i}]", changed) for i, item in enumerate(value)]
    return value


def relocate_file(path: str | Path, old: str, new: str) -> list[str]:
    """Rewrite the paths under ``old`` in a JSON file to lie under ``new``, keeping the original as ``<name>.bak``.

    Parameters
    ----------
    path : str or pathlib.Path
        A study file, or another JSON record of a study's that names its files (not a GROW grid's ``grid.json``).
    old : str
        The root the files moved from, such as ``/mnt/old/hydrology`` or a drive's folder.
    new : str
        The root they moved to, such as ``/mnt/new/hydrology``.

    Returns
    -------
    list of str
        The rewritten values' keys, dotted, with list positions; empty when nothing lay under ``old``, and then the file is left
        untouched and no backup is written.

    Raises
    ------
    ValueError
        If ``old`` or ``new`` is not an absolute path, or the file is not JSON.
    """
    for name, root in (("old", old), ("new", new)):
        if not PureWindowsPath(str(root)).is_absolute() and not str(root).startswith("/"):
            raise ValueError(f"{name} must be an absolute path; got {root!r}.")
    path = Path(path)
    document = json.loads(path.read_text("utf-8"))
    changed: list[str] = []
    moved = _walk(document, str(old), str(new), "", changed)
    if changed:
        backup = path.with_name(path.name + ".bak")
        if not backup.exists():  # the first backup is the original; a second rewrite keeps it
            shutil.copy2(path, backup)
        path.write_text(json.dumps(moved, indent=1) + "\n", "utf-8")
    return changed


def main(argv: list[str] | None = None) -> int:
    """Rewrite the paths of study files from the command line.

    Parameters
    ----------
    argv : list of str, optional
        The arguments. Default the process's.

    Returns
    -------
    int
        0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="study files or a study's JSON records")
    parser.add_argument("--from", dest="old", required=True, help="the root the files moved from")
    parser.add_argument("--to", dest="new", required=True, help="the root they moved to")
    args = parser.parse_args(argv)
    for name in args.files:
        changed = relocate_file(name, args.old, args.new)
        print(f"{name}: {len(changed)} paths moved" + (f" ({', '.join(changed)})" if changed else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
