"""The public-tree gate: no tracked file names the forbidden term, beyond a baseline that is kept exact.

The package is model-agnostic and is published without reference to any one model's own framework, so its name
(``FORBIDDEN``, compared case-insensitively), the short forms of it and the name written in hexadecimal may not
appear in a tracked file's content or in any tracked path.

The tree is clean, so there is no ``tests/public_tree_baseline.json`` and the gate fails on any match. The listing
mode stays for a sweep that needs it: the baseline records, for each file that still carries the term, how many
times it does (content and path together), and every tracked file must carry exactly its baseline count, so a file
new to the list or above its count fails, and so does a file that has dropped below it.

Every tracked file is scanned, binary ones included (read byte for byte as Latin-1, so a plain-text occurrence
inside a binary container counts). Compressed content is not decompressed. Symbolic links count their target text,
read from the index so both platforms agree; a submodule is refused. The baseline itself is reviewed in each pull
request's diff: the test does not compare it with the main branch's copy.

``ALLOWED`` names the paths that keep the term on purpose, each with its reason.

To regenerate the baseline after a sweep (it may only lose entries or counts)::

    python tests/test_public_tree.py --write-baseline
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

FORBIDDEN = "hydro" + "logics"
"""The forbidden term, assembled so this file does not carry it."""

BASELINE = Path(__file__).with_name("public_tree_baseline.json")
"""The listing-mode baseline: file path to the number of times it still carries the term."""

ALLOWED: dict[str, str] = {
}
"""Paths (a file, or a folder ending in ``/``) that keep the term on purpose, each with its one-line reason."""

SHORT_FORMS = ("pyh" + "cat", "hycs" + "prep")
"""Abbreviations of the term in former file markers and extensions."""

_PATTERN = re.compile("|".join(map(re.escape, (FORBIDDEN, *SHORT_FORMS, FORBIDDEN[1:].encode().hex()))), re.IGNORECASE)


def _allowed(path: str) -> bool:
    return any(path == entry or (entry.endswith("/") and path.startswith(entry)) for entry in ALLOWED)


def count_in(data: bytes) -> int:
    """Return how many times the term occurs in a file's bytes, text or binary."""
    return len(_PATTERN.findall(data.decode("latin-1")))


def tracked_counts(root: Path = ROOT) -> dict[str, int]:
    """Return each tracked file that carries the term, with how many times (content and path)."""
    try:
        listing = subprocess.run(["git", "ls-files", "-s", "-z"], cwd=root, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"the public-tree gate needs a git checkout at {root}: {error}") from error
    counts = {}
    for entry in filter(None, listing.split(b"\0")):
        stage, _, path_bytes = entry.partition(b"\t")  # "<mode> <object> <stage>", a tab, the path
        mode = stage.split(b" ")[0]
        path = path_bytes.decode("utf-8", errors="surrogateescape")  # git -z writes paths unquoted, as UTF-8
        if _allowed(path):
            continue
        if mode == b"160000":
            raise RuntimeError(f"{path} is a submodule; the public-tree gate cannot scan it")
        count = len(_PATTERN.findall(path))
        if mode == b"120000":
            count += count_in(subprocess.run(["git", "cat-file", "-p", f":{path}"], cwd=root, capture_output=True,
                                             check=True).stdout)
        elif (root / path).is_file():
            count += count_in((root / path).read_bytes())
        if count:
            counts[path] = count
    return counts


def tracked_paths(root: Path = ROOT) -> set[str]:
    """Return every path this checkout tracks."""
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
    return {path.decode("utf-8", errors="surrogateescape") for path in filter(None, listing.split(b"\0"))}


def differences(counts: dict[str, int], baseline: dict[str, int], tracked: set[str] | None = None) -> list[str]:
    """Return every file whose count is not its baseline count, described.

    With ``tracked``, a baseline entry for a path this checkout does not track is ignored: a partial copy of the
    tree (the Linux image's, which tracks only what it copied) is checked on what it holds.
    """
    found = []
    listed = {path for path in baseline if tracked is None or path in tracked}
    for path in sorted(set(counts) | listed):
        now, was = counts.get(path, 0), baseline.get(path, 0)
        if now > was:
            found.append(f"{path}: {now} occurrences, baseline {was} (a new reference)")
        elif now < was:
            found.append(f"{path}: {now} occurrences, baseline {was} (lower the baseline: --write-baseline)")
    return found


def test_every_tracked_file_carries_exactly_its_baseline_count():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else {}
    found = differences(tracked_counts(), baseline, tracked_paths())
    assert not found, "The forbidden term against the baseline: " + "; ".join(found)


def test_a_new_reference_and_a_stale_baseline_entry_are_both_reported():
    found = differences({"a.py": 2, "b.py": 1}, {"a.py": 1, "c.py": 3})
    assert found == ["a.py: 2 occurrences, baseline 1 (a new reference)",
                     "b.py: 1 occurrences, baseline 0 (a new reference)",
                     "c.py: 0 occurrences, baseline 3 (lower the baseline: --write-baseline)"]


def test_a_partial_copy_of_the_tree_is_checked_on_what_it_tracks():
    assert differences({"a.py": 1}, {"a.py": 1, "c.py": 3}, tracked={"a.py"}) == []


def test_the_term_is_counted_in_binary_content_and_in_any_case():
    assert count_in(b"\x00\x01PAR1" + FORBIDDEN.upper().encode() + b"\xff\xfe" + FORBIDDEN.encode()) == 2


def test_every_allowed_path_exists_and_gives_a_reason():
    for entry, reason in ALLOWED.items():
        assert reason.strip(), entry
        assert (ROOT / entry.rstrip("/")).exists(), f"{entry} is allowed but does not exist"


# --- the release grep gate (scripts/release/public_tree_gate.py) ----------------------------------------------------
# The gate above counts one term against a baseline; the release gate refuses every class of internal vocabulary,
# private path and working record, in a checkout or in the exported public tree, beyond its reviewed allowlist.

def _release_gate():
    import importlib.util

    spec = importlib.util.spec_from_file_location("release_public_tree_gate",
                                                  ROOT / "scripts" / "release" / "public_tree_gate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = _release_gate()


def test_the_release_gate_finds_nothing_in_the_tracked_tree():
    hits = gate.scan(ROOT)
    assert hits == [], "\n".join(map(str, hits))


def test_every_release_gate_allowance_still_covers_a_hit():
    # A partial copy of the tree (the Linux image's, which copies no ignore files) is checked on the allowances for the
    # paths it holds; a full checkout (it tracks .gitignore) on every allowance, so a stale entry cannot linger.
    tracked = tracked_paths()
    allow = gate.read_allowlist()
    if ".gitignore" not in tracked:
        allow = [entry for entry in allow
                 if any(p == entry[0] or (entry[0].endswith("/") and p.startswith(entry[0])) for p in tracked)]
    assert gate.unused_allowances(ROOT, allow) == []
    assert all(reason for _, _, reason in allow)


# Planted text, assembled so this file carries none of it whole.
_PLANTED = {
    "assistant name": "written with " + "Cla" + "ude" + " help",
    "session code": "see " + "A-S" + "3",
    "decision label": "per decision " + "D" + "4",
    "planning vocabulary": "the " + "orches" + "trator" + " said",
    "private path": "copied from " + "C:" + "\\GIT\\x",
    "issue identifier": "tracked in " + "HYDRO" + "-1234",
    "maintainer handle": "ask " + "haden",
    "model framework": FORBIDDEN.capitalize() + ".dll",
    "work-log narration": "# --- review " + "fixes ---",
    "agent reference": "written by coding " + "agents",
}


@pytest.fixture
def planted(tmp_path):
    """An exported tree (no git) holding one planted line per content class and one file per refused path class."""
    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    for number, (kind, text) in enumerate(_PLANTED.items()):
        (tree / "src" / f"m{number}.py").write_text(f"x = 1\n# {text}\n", encoding="utf-8")
    for name in ("BACK" + "LOG.md", "docs/plans/p.md", "CLAUDE.md", "profile.out", "tests/fixtures/session4/a.json",
                 "clean.py"):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text("clean\n", encoding="utf-8")
    (tree / "data.bin").write_bytes(b"\x00\x01" + _PLANTED["model framework"].encode())
    return tree


def test_the_release_gate_refuses_each_class_in_an_exported_tree(planted):
    hits = gate.scan(planted, [])
    content = {(h.path, h.kind, h.line) for h in hits if h.line}
    for number, kind in enumerate(_PLANTED):
        assert (f"src/m{number}.py", kind, 2) in content, kind
    paths = {(h.path, h.kind) for h in hits if not h.line}
    assert paths == {("BACK" + "LOG.md", "working record"), ("docs/plans/p.md", "working record"),
                     ("CLAUDE.md", "assistant file"), ("profile.out", "profiler dump"),
                     ("tests/fixtures/session4/a.json", "work-log tag")}
    assert not any(h.path in ("clean.py", "data.bin") for h in hits), "a clean file or a binary file was refused"
    assert len(content) == len(_PLANTED)


@pytest.mark.parametrize("text", [*SHORT_FORMS, SHORT_FORMS[0].upper() + "LG", "." + SHORT_FORMS[0] + "lg",
                                  FORBIDDEN.encode().hex(), FORBIDDEN.capitalize().encode().hex()])
def test_a_short_form_or_a_hexadecimal_spelling_is_refused(text):
    line = f'MARK = "{text}"'
    assert count_in(line.encode()) == 1
    assert [hit.kind for hit in gate.scan_text("src/m.py", line.encode(), [])] == ["model framework"]


def test_an_allowance_covers_only_its_own_path_and_class(planted):
    number = list(_PLANTED).index("maintainer handle")
    allow = [(f"src/m{number}.py", "maintainer handle", "the author"), ("src/", "assistant name", "a folder")]
    kinds = {(h.path, h.kind) for h in gate.scan(planted, allow)}
    assert (f"src/m{number}.py", "maintainer handle") not in kinds
    assert not any(kind == "assistant name" for _, kind in kinds)
    assert ("src/m0.py", "assistant name") not in kinds and (f"src/m{number + 1}.py", "model framework") in kinds
    assert gate.unused_allowances(planted, allow + [("src/m0.py", "private path", "nothing there")]) == [
        ("src/m0.py", "private path", "nothing there")]


def test_a_malformed_allowlist_is_refused(tmp_path):
    for text in ("a.py | assistant name\n", "a.py | unknown class | why\n", "a.py |  | why\n"):
        (tmp_path / "allow.txt").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            gate.read_allowlist(tmp_path / "allow.txt")


def test_the_release_gate_exits_non_zero_on_a_hit(planted, capsys):
    assert gate.main([str(planted)]) == 1
    assert "hits in" in capsys.readouterr().out


if __name__ == "__main__":
    if sys.argv[1:] != ["--write-baseline"]:
        sys.exit(__doc__)
    old = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else {}
    new = tracked_counts()
    if old:
        risen = {p: c for p, c in new.items() if c > old.get(p, 0)}
        if risen:
            sys.exit(f"refusing to raise the baseline: {sorted(risen)}")
    BASELINE.write_text(json.dumps(dict(sorted(new.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{BASELINE.name}: {len(new)} files, {sum(new.values())} occurrences")
