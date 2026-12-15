"""The release grep gate: no internal vocabulary, private paths or working records in the published tree.

The gate reads every file of a tree, either the tracked files of a checkout (``git ls-files``) or every file of an
exported folder (the squashed public tree, which has no index of its own), and refuses:

* **paths** of working records and local artefacts: the backlog, the progress log, assistant instruction files and
  folders, the plans, archive and review folders under ``docs/``, the public-release checklist, profiler dumps
  (``*.out``, ``*.prof``), and work-log tags in a file or folder name (``session4``, ``wave-2``, ``lane16``, a session
  prefix such as ``s4_``);
* **content** (text files; a file holding a NUL byte in its first 8 KiB is binary and is skipped): assistant and
  vendor names, development-session and decision codes, planning vocabulary, maintainers' local paths and machine
  folders, internal issue identifiers, a maintainer's handle, the one model framework the package does not
  name (its short forms and its name written in hexadecimal included), work-log narration (review fixes, numbered
  lanes, an owner's rulings, dated retirements, the maintainers'
  private records) and references to AI agents.

``ALLOWED`` in ``scripts/release/public_tree_allow.txt`` lists the accepted hits: a path (a file, or a folder
ending in ``/``), the class it may carry and the reason. An allowance covers only its own path and class. Run::

    python scripts/release/public_tree_gate.py                # this checkout's tracked files
    python scripts/release/public_tree_gate.py ../stochastics-public  # an exported tree

It prints one line per hit (``path:line: class: text``) and exits non-zero when any remains.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
"""The repository root."""

EXCLUDED = ("packages/",)
"""Folders the public tree does not carry: the service packages maintained beside the library. ``squash_export.py``
leaves them out of the export, and the gate does not scan them in a checkout, so a checkout is judged as the tree it
exports."""


def excluded(path: str) -> bool:
    """Whether a slash-separated tree path lies under a folder of ``EXCLUDED``."""
    return path.startswith(EXCLUDED)


ALLOW_FILE = Path(__file__).with_name("public_tree_allow.txt")
"""The accepted hits: ``path | class | reason`` per line."""

SELF = ("scripts/release/public_tree_gate.py", "scripts/release/public_tree_allow.txt", "tests/test_public_tree.py",
        "tests/test_public_labels.py")
"""The gates, their tests and the allowlist, which name the refused vocabulary in order to refuse it; their content
is never scanned (their paths are)."""

PATHS: dict[str, re.Pattern[str]] = {
    "working record": re.compile(
        r"(?i)(?:^|/)(?:backlog|progress)(?:\.md)?$|(?:^|/)public-release-todo|(?:^|/)docs/(?:plans|archive|reviews)/"),
    "assistant file": re.compile(r"(?i)(?:^|/)(?:claude\.md|agents\.md|\.claude/|\.codex/|\.cursor/)"),
    "profiler dump": re.compile(r"(?i)\.(?:out|prof|pstats)$"),
    "work-log tag": re.compile(r"(?i)(?:^|[/_-])(?:session|wave|sprint|lane)[-_]?\d+|(?:^|/)s(?!3[-_])\d{1,2}[-_][a-z]"),
}
"""Refused path classes, matched against the slash-separated path relative to the tree."""

CONTENT: dict[str, re.Pattern[str]] = {
    "assistant name": re.compile(r"(?i)\b(?:claude|codex|anthropic|openai|chatgpt|copilot)\b"),
    "session code": re.compile(r"\bA-S\d+\b|\bB-[A-Z]+\d+\b"),
    "decision label": re.compile(r"(?i)\bdecisions?\s+D\d+\b"),
    "planning vocabulary": re.compile(
        r"(?i)\bcut-over\b|\bparity port\b|\bprogram plan\b|\bworkstreams?\b|\borchestrator\b|\bhand-?offs?\b"),
    "private path": re.compile(
        r"(?<![A-Za-z0-9?])[A-Za-z]:(?:\\\\?|/)(?=[A-Za-z0-9_.$])"
        r"|Hydro" r"Forcing|codex-tmp|\.claude[\\/]worktrees"),
    "issue identifier": re.compile(r"(?i)\bHYDRO-\d+\b"),
    "maintainer handle": re.compile(r"(?i)\bhaden\b"),
    "model framework": re.compile(
        r"(?i)hydro" r"logics|pyh" r"cat|hycs" r"prep|" + ("ydro" + "logics").encode().hex()),
    "work-log narration": re.compile(
        r"(?i)\breview fix(?:es)?\b|\blanes? \d+\b|\bsessions? \d+\b|\bthe (?:owner|maintainers?) (?:ruled|said|asked)\b"
        r"|\bowner(?:'s)? (?:rule|rules|guidance|ruling)\b|\bHydro-" r"Program\b|\bdocs/superpowers/|\brelease sprint\b"
        r"|(?-i:\bsprint\b)"
        r"|\b(?:retired|removed|adopted|amended|ratified|ruled)\s+\(?(?:on\s+)?20\d\d-\d\d-\d\d"),
    "agent reference": re.compile(r"(?i)\b(?:AI|coding|LLM|autonomous)\s+agents?\b|\bsub-?agents?\b"),
}
"""Refused content classes."""


@dataclass(frozen=True)
class Hit:
    """One refused path or line."""

    path: str
    line: int
    kind: str
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.kind}: {self.text}"


def read_allowlist(path: Path = ALLOW_FILE) -> list[tuple[str, str, str]]:
    """Return the allowlist entries as ``(path, class, reason)``.

    Parameters
    ----------
    path : pathlib.Path
        The allowlist file: ``path | class | reason`` per line; blank lines and ``#`` comments are skipped.

    Returns
    -------
    list of tuple of (str, str, str)
        The entries in file order.

    Raises
    ------
    ValueError
        If a line is malformed, names an unknown class or gives no reason.
    """
    entries = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"{path.name}:{number}: expected 'path | class | reason', got {raw!r}")
        if parts[1] not in PATHS and parts[1] not in CONTENT:
            raise ValueError(f"{path.name}:{number}: unknown class {parts[1]!r}")
        entries.append((parts[0], parts[1], parts[2]))
    return entries


def _allowed(path: str, kind: str, allow: list[tuple[str, str, str]]) -> bool:
    return any(kind == k and (path == p or (p.endswith("/") and path.startswith(p))) for p, k, _ in allow)


def tree_files(tree: Path) -> list[str]:
    """Return the files to scan: the tracked files of a checkout outside ``EXCLUDED``, or every file of an exported folder.

    Parameters
    ----------
    tree : pathlib.Path
        A checkout root (it holds ``.git``) or an exported folder.

    Returns
    -------
    list of str
        Slash-separated paths relative to ``tree``, sorted.
    """
    if (tree / ".git").exists():
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=tree, capture_output=True, check=True).stdout
        paths = (p.decode("utf-8", errors="surrogateescape") for p in filter(None, listing.split(b"\0")))
        return sorted(path for path in paths if not excluded(path))
    found = []
    for folder, names, files in os.walk(tree):
        names[:] = [name for name in names if name != ".git"]
        found += [Path(folder, name).relative_to(tree).as_posix() for name in files]
    return sorted(found)


def scan_text(path: str, data: bytes, allow: list[tuple[str, str, str]]) -> list[Hit]:
    """Return the content hits of one file's bytes (none for a binary file or the gate's own files)."""
    if path in SELF or b"\0" in data[:8192]:
        return []
    hits = []
    text = data.decode("utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(), 1):
        for kind, pattern in CONTENT.items():
            if pattern.search(line) and not _allowed(path, kind, allow):
                hits.append(Hit(path, number, kind, line.strip()[:160]))
    return hits


def scan_path(path: str, allow: list[tuple[str, str, str]]) -> list[Hit]:
    """Return the path hits of one file's relative path."""
    return [Hit(path, 0, kind, path) for kind, pattern in PATHS.items()
            if pattern.search(path) and not _allowed(path, kind, allow)]


def scan(tree: Path, allow: list[tuple[str, str, str]] | None = None) -> list[Hit]:
    """Return every hit in a tree.

    Parameters
    ----------
    tree : pathlib.Path
        A checkout or an exported folder.
    allow : list of tuple, optional
        The allowlist; ``scripts/release/public_tree_allow.txt`` by default.

    Returns
    -------
    list of Hit
        Path hits and content hits, in path order.
    """
    allow = read_allowlist() if allow is None else allow
    hits = []
    for path in tree_files(tree):
        hits += scan_path(path, allow)
        file = tree / path
        if file.is_file() and not file.is_symlink():
            hits += scan_text(path, file.read_bytes(), allow)
    return hits


def unused_allowances(tree: Path, allow: list[tuple[str, str, str]] | None = None) -> list[tuple[str, str, str]]:
    """Return the allowlist entries that no longer cover any hit, so the list cannot outlive its reasons."""
    allow = read_allowlist() if allow is None else allow
    raw = scan(tree, [])
    return [entry for entry in allow if not any(_allowed(hit.path, hit.kind, [entry]) for hit in raw)]


def main(argv: list[str] | None = None) -> int:
    """Scan the tree, print every hit and return the process exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tree", nargs="?", type=Path, default=ROOT, help="a checkout or an exported tree")
    args = parser.parse_args(argv)
    hits = scan(args.tree.resolve())
    for hit in hits:
        print(hit)
    print(f"public_tree_gate: {len(hits)} hits in {args.tree}" if hits else f"public_tree_gate: {args.tree} is clean")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
