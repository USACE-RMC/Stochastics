"""Export a tag's tree as a new repository with one commit and no history, and prove the trees are identical.

The public repository starts from the release tag's tree alone: its history carries working records the tree no
longer holds. The export never pushes; it writes a local repository for the maintainer to inspect and push::

    python scripts/release/squash_export.py v0.1.0 ../stochastics-public
    python scripts/release/squash_export.py v0.1.0 ../stochastics-public --repo ../Stochastics

Steps: ``git archive`` of the tag (tracked files only, ``core.autocrlf`` off so text keeps its committed bytes),
leaving out the folders the public tree does not carry (``public_tree_gate.EXCLUDED``: the service packages
maintained beside the library), into an empty destination; ``git init -b main``; one commit ``Stochastics <version>``;
an annotated tag of the same name; then the identity check: every path's mode and blob id in the new commit equals
the tag's, the excluded folders aside. Last, the release grep gate (``public_tree_gate.py``) scans the exported tree.
The script refuses a destination that exists and is not empty, and exits non-zero on any difference or gate hit.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
"""The repository root (the default source repository)."""


def _gate():
    """Import the release grep gate beside this script."""
    spec = importlib.util.spec_from_file_location("release_public_tree_gate", Path(__file__).with_name("public_tree_gate.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


gate = _gate()


def public_listing(listing: list[str]) -> list[str]:
    """Return a tree listing without the paths the public export leaves out (``gate.EXCLUDED``).

    Parameters
    ----------
    listing : list of str
        ``mode blob path`` lines from :func:`tree_listing`.

    Returns
    -------
    list of str
        The lines whose path is not under an excluded folder, in the same order.
    """
    return [line for line in listing if not gate.excluded(line.split(" ", 2)[2])]


def _git(repo: Path, *args: str, data: bytes | None = None) -> bytes:
    """Run git in a repository with line-ending conversion off and long paths on, and return its standard output.

    ``core.longpaths`` lets git on Windows handle paths past 260 characters (a deep destination folder plus the tree's
    longest paths); elsewhere it has no effect. A new repository does not inherit it from the source's configuration.
    """
    result = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "-c", "core.longpaths=true",
                             *args], cwd=repo,
                            input=data, capture_output=True, stdin=None if data is not None else subprocess.DEVNULL)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def tree_listing(repo: Path, revision: str) -> list[str]:
    """Return the sorted ``mode blob path`` lines of every file in a revision's tree.

    Parameters
    ----------
    repo : pathlib.Path
        The repository.
    revision : str
        A commit or tag.

    Returns
    -------
    list of str
        One line per tracked file, the object type dropped, sorted.
    """
    listing = _git(repo, "ls-tree", "-r", "-z", "--full-tree", f"{revision}^{{tree}}")
    lines = []
    for entry in filter(None, listing.split(b"\0")):
        meta, _, path = entry.partition(b"\t")
        mode, _, blob = meta.decode().split(" ")
        lines.append(f"{mode} {blob} {path.decode('utf-8', errors='surrogateescape')}")
    return sorted(lines)


def export(source: Path, tag: str, destination: Path, message: str | None = None) -> list[str]:
    """Write the squashed repository and return the differences between its tree and the tag's public tree.

    The tag's public tree is its tree without the folders in ``gate.EXCLUDED``; the result is empty when the two are
    identical.

    Parameters
    ----------
    source : pathlib.Path
        The repository that holds the tag.
    tag : str
        The release tag (``v<version>``).
    destination : pathlib.Path
        A folder that does not exist or is empty.
    message : str, optional
        The commit and tag message; ``Stochastics <version>`` by default, the version being the tag without ``v``.

    Returns
    -------
    list of str
        The ``-``/``+`` lines that differ between the tag's tree and the new commit's.

    Raises
    ------
    ValueError
        If the destination is not empty.
    RuntimeError
        If a git command fails.
    """
    if not hasattr(tarfile, "tar_filter"):
        raise RuntimeError("the export needs Python 3.11.4 or later (tarfile extraction filters)")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"{destination} is not empty; the export writes only into an empty folder")
    _git(source, "rev-parse", "--verify", f"{tag}^{{commit}}")
    message = message or f"Stochastics {tag.removeprefix('v')}"
    destination.mkdir(parents=True, exist_ok=True)
    archive = _git(source, "archive", "--format=tar", tag, "--", ".",
                   *(f":(exclude){folder.rstrip('/')}" for folder in gate.EXCLUDED))
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(destination, filter="tar")
    _git(destination, "init", "-q", "-b", "main")
    _git(destination, "add", "-A", "--force")  # the tag's .gitignore must not drop a file the tag tracks
    _git(destination, "commit", "-q", "--no-verify", "-m", message)
    _git(destination, "tag", "-a", tag, "-m", message)
    return differences(public_listing(tree_listing(source, tag)), tree_listing(destination, "HEAD"))


def differences(old: list[str], new: list[str]) -> list[str]:
    """Return the listing lines only in ``old`` (``- ``) and only in ``new`` (``+ ``); empty when the trees agree.

    Parameters
    ----------
    old, new : list of str
        Tree listings from :func:`tree_listing`.

    Returns
    -------
    list of str
        The differing lines, the removed ones first.
    """
    return [f"- {line}" for line in sorted(set(old) - set(new))] + [f"+ {line}" for line in sorted(set(new) - set(old))]


def main(argv: list[str] | None = None) -> int:
    """Run the export and return the process exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tag", help="the release tag to export")
    parser.add_argument("destination", type=Path, help="an empty or missing folder for the new repository")
    parser.add_argument("--repo", type=Path, default=ROOT, help="the source repository (default: this checkout)")
    args = parser.parse_args(argv)
    try:
        differences = export(args.repo, args.tag, args.destination)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"squash_export: {error}", file=sys.stderr)
        return 1
    if differences:
        print("squash_export: the exported tree differs from the tag:", *differences, sep="\n", file=sys.stderr)
        return 1
    hits = gate.scan(args.destination.resolve())
    if hits:
        print("squash_export: the release grep gate refuses the exported tree:", *hits, sep="\n", file=sys.stderr)
        return 1
    count = len(tree_listing(args.destination, "HEAD"))
    print(f"squash_export: {args.destination} holds one commit, {count} files, identical to {args.tag}'s public tree; "
          "the release grep gate finds nothing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
