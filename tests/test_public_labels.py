"""Public text cites no internal labels, private paths or working records.

The repository is public: its comments, docstrings, string literals and documentation are read by
people who never saw the planning that produced them. This gate scans every tracked Python source
(comments and string literals, docstrings included), every tracked Markdown, YAML, TOML, CFF,
PowerShell and R file, and refuses:

* development-session and planning codes (``A-S3``, ``B-HF1``, a bare ``S6`` used as a label,
  ``decision D4`` or a bare ``D4``) and planning vocabulary (program plan, workstream, cut-over,
  parity port, orchestrator rulings);
* names of AI assistants or "AI-generated" markers;
* narration that describes the package relative to the C# code it was derived from ("the oracle",
  "engine-bound"): the package stands on its own, so text names the reference C#
  implementation or the reference engine plainly instead;
* absolute Windows paths (``C:\\`` or ``C:/``), which name one machine;
* references to the maintainers' working records (the backlog, the progress log, handoffs), which are
  not part of the repository;
* issue-tracker references: internal issue identifiers (``HYDRO-`` and a number) and GitHub issue or
  pull-request numbers cited as ``issue #12``, ``fixes #12``, ``(#12)`` or ``GH-12`` (a ``#`` followed by
  digits elsewhere, as in the stream names ``StartingPool:<token>#1``, is not one);
* decision-log phrasing: an owner's decision, approval or ruling, "approved by", a decision dated
  ``decided 2026-01-01`` or ``decisions of 2026-01-01``, and numbered design decisions (``decision Q6``);
  ordinary uses of "decided" ("the recipe was decided against these patterns") and "decision" (the
  decision side of a chain driver) are technical prose and are not refused;
* work-session narration: "this session", "the next wave", "session 3", and working branch names such as
  ``s3/w3-sst`` (a pytest session fixture and an S3 session token are not narration);
* review-finding identifiers (``closeout review``, ``review F-20``, ``review R-11c-10``): a regression test
  states the failure it guards against, not the review that found it;
* citations of internal design documents by section or row (the split design, the post-processor design,
  verification rows ``V-C5``), which a reader of the repository cannot open: text cites the contracts
  pages or states the rule itself;
* narration of the code's derivation as "the port" or "ported from" (an attribution such as "a port of
  SLAM-SIGSIM" names the upstream work and is not refused), and plan gate numbers (``gate G8``);
* invariant and toy labels of a design note the repository does not hold (``I3``, ``J6``, ``toy 5``);
* work-log narration: review fixes, numbered lanes and rulings, what an owner or orchestrator ruled or asked, the
  owner's rules and guidance, dated amendments and retirements (``retired (2026-11-23)``), plan phases (``Phase C``),
  sprints and work-session names (``pkg-perf``), and paths and names of the maintainers' private records;
* references to AI agents or language models in the code and documentation (the README's "Use of AI tools" section
  names the tools once, on purpose);
* development-log dates (2025 or later) inside comments: a comment states why the code is as it is,
  and the history belongs to version control. Data dates (the AORC record ends in 2024) are not
  development-log dates and are not refused.

Accepted findings live in ``ALLOWED`` with the reason each one is acceptable.
"""

from __future__ import annotations

import io
import re
import subprocess
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

SELF = ("tests/test_public_labels.py", "scripts/release/public_tree_gate.py", "tests/test_public_tree.py")
"""This gate and the release grep gate with its test, which name the refused labels in order to refuse them; never
scanned."""

LABELS: dict[str, re.Pattern[str]] = {
    "session code": re.compile(r"\bA-S\d+\b|\bA-G\b|\bB-[A-Z]+\d+\b|\bS\d{1,2}\b"),
    "decision label": re.compile(r"(?i:\bdecisions?\s+D\d+\b)|\bD[1-9]\b"),
    "planning vocabulary": re.compile(
        r"(?i)\bcut-over\b|\bparity port\b|\bprogram plan\b|\bworkstreams?\b|\borchestrator\b"),
    "assistant name": re.compile(r"\b(?:Claude|Codex)\b|(?i:\bAI-generated\b)"),
    "derivation narration": re.compile(r"(?i)\boracles?\b|\bengine-bound\b"),
    "Windows path": re.compile(r"(?<![A-Za-z0-9?])[A-Za-z]:[\\/]"),
    "working record": re.compile(r"\bBACKLOG\b|\bPROGRESS\.md\b|\bdocs/PROGRESS\b|(?i:\bhand-?offs?\b)"),
    "issue reference": re.compile(
        r"(?i:\bHYDRO-?\d+\b)|(?i:\b(?:issues?|PR|pull request|fixe[sd]|closes|closed|resolves|resolved)\s+#\d+\b)"
        r"|\bGH-\d+\b|\(#\d+\)"),
    "decision log": re.compile(
        r"(?i)\bowner(?:'s)?[- ](?:decisions?|decided|approved|approval|ruling|sign-?off)\b|\bapproved by\b"
        r"|\b(?:decided|ratified|agreed)\s+(?:on\s+)?20\d\d-\d\d-\d\d\b"
        r"|\b(?:decisions?|rulings?)\s+of\s+20\d\d-\d\d-\d\d\b|\bdecisions?\s+Q\d+\b|\bQ\d+\s+decision\b"),
    "session narration": re.compile(
        r"(?i)\b(?:this|next|previous|last|earlier|later|that)\s+(?:work\s+)?(?:session|wave)\b"
        r"|\b(?:session|wave)\s+\d+\b|\b[cosw]\d+/[a-z][a-z0-9]*-[a-z0-9-]+\b"),
    "review finding": re.compile(
        r"(?i:\bclose-?out review\b)|\breview\s+(?:finding\s+)?[A-Z]+(?:-[A-Z0-9]+)*-\d+[a-z]?(?:-\d+)?\b"),
    "design citation": re.compile(
        r"(?i)\bsplit design\b|\bpost-?processor design\b|\bV-C\d+\b|\bdesign verification rows?\b"),
    "port narration": re.compile(r"(?i)\bthe port\b|\bported (?:from|in)\b|\(ported\)"),
    "plan gate": re.compile(r"(?i)\bgates?\s+G\d+\b"),
    "design-note label": re.compile(r"\b[IJ]\d{1,2}\b|(?i:\btoys? \d+\b)"),
    "work-log narration": re.compile(
        r"(?i)\breview fix(?:es)?\b|\blanes? \d+\b|\bthe (?:owner|orchestrator|maintainers?) (?:ruled|said|asked)\b"
        r"|\bowner(?:'s)? (?:rule|rules|guidance|ruling)\b|\bguidance of 20\d\d|\bamendment of 20\d\d|\bruling \d+\b"
        r"|\bHydro-" r"Program\b|\bdocs/superpowers/|\bsprint\b|\bpkg-(?:perf|study|docs|modes|release|legacy)\b"
        r"|\b(?:retired|removed|adopted|amended|ratified|ruled)\s+\(?(?:on\s+)?20\d\d-\d\d-\d\d"
        r"|(?-i:\bPhase [A-H]\b)"),
    "agent reference": re.compile(
        r"(?i)\b(?:AI|coding|LLM|autonomous)\s+agents?\b|\bsub-?agents?\b|\bLLMs?\b|(?-i:\bAnthropic\b)"),
}
"""Labels refused anywhere in scanned text."""

STORAGE_WORDS = re.compile(
    r"(?i:\bstores?\b|\bstorage\b|\bbuckets?\b|\bobjects?\b|s3://|\bboto3?\b|\bmoto\b|\bminio\b|\buploads?\b"
    r"|\bassets?\b|\bartifacts?\b|\bendpoints?\b|\bprefix(?:es)?\b|\bamazon\b|\baws\b|\bcache\b|\bkeys?\b"
    r"|\buris?\b|\breferences?\b|\blocations?\b|\bcredentials?\b|\bregist(?:er|ered|ers|ration|rations)\b)|\bS3[A-Z_]\w*|_S3_")
"""Words that make ``S3`` on the same line the object storage service rather than a session code."""

LOG_DATE = re.compile(r"\b20(?:2[5-9]|[3-9]\d)-[01]\d-[0-3]\d\b")
"""A development-log date, refused inside comments."""

SUFFIXES = (".py", ".md", ".yml", ".yaml", ".toml", ".cff", ".ps1", ".R")
"""Tracked file types the gate scans."""

ALLOWED: dict[tuple[str, str], str] = {
    ("docs/technical-reference/references.md", "D2"):
        "The published identifier of the Australian Rainfall and Runoff discussion paper the page cites.",
    ("src/stochastics/exports/materialized.py", "S1"):
        "NumPy/NetCDF dtype for one-byte characters in bounded UTF-8 identifier arrays.",
    ("mkdocs.yml", "PROGRESS.md"):
        "The site's exclude_docs entry that keeps a local working record out of the published site.",
    ("src/stochastics/gridded/scan_geometry.py", "C:/"):
        "A docstring example of the geometry-name rule applied to a Windows path.",
    ("tests/gridded/test_aorc.py", "C:/"):
        "A drive-letter key the AORC key validator must refuse.",
    ("tests/gridded/test_cache.py", "C:/"):
        "A synthetic Windows cache location and a drive-letter key the cache must refuse.",
    ("tests/gridded/test_scan_geometry.py", "C:/"):
        "Windows paths exercising the geometry-name rule.",
    ("tests/catalog/test_readers.py", "C:\\"):
        "A Windows path exercising the read-only SQLite URI encoding.",
    ("tests/catalog/test_readers.py", "C:/"):
        "The expected URI of that Windows path.",
    ("verification/r/install.R", "2026-10-18"):
        "The date of the CRAN Windows binary snapshot the benchmark files were generated with, a data date that "
        "identifies the installed package builds.",
}
"""Accepted ``(path, matched text)`` findings, each mapped to the reason the text is acceptable."""


def _tracked() -> list[str]:
    """Return the tracked files the gate scans, relative to the root, in sorted order."""
    # The gate scans exactly what git tracks, so it needs git and the repository's metadata; say so
    # plainly instead of surfacing a bare FileNotFoundError or CalledProcessError.
    try:
        listing = subprocess.run(["git", "ls-files", *(f"*{suffix}" for suffix in SUFFIXES)], cwd=ROOT,
                                 capture_output=True, text=True, check=True)
    except FileNotFoundError:
        pytest.fail("The public-label gate lists the tracked files with git, and git is not on PATH; install git "
                    "(the Docker image installs it) to run this gate.", pytrace=False)
    except subprocess.CalledProcessError as error:
        pytest.fail(f"The public-label gate needs a git checkout at {ROOT}; git ls-files failed: "
                    f"{error.stderr.strip()}", pytrace=False)
    return sorted(path for path in listing.stdout.splitlines() if (ROOT / path).is_file())


def _python_parts(text: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Return ``(comments, strings)`` of a Python source as ``(first line, text)`` pairs."""
    comments, strings = [], []
    string_types = {tokenize.STRING} | {getattr(tokenize, name) for name in ("FSTRING_MIDDLE", "TSTRING_MIDDLE")
                                        if hasattr(tokenize, name)}
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            comments.append((token.start[0], token.string))
        elif token.type in string_types:
            strings.append((token.start[0], token.string))
    return comments, strings


def _hash_comments(text: str) -> list[tuple[int, str]]:
    """Return ``(line, comment)`` for the ``#`` comments of a YAML, TOML, PowerShell or R file."""
    parts = []
    for number, line in enumerate(text.split("\n"), 1):
        match = re.search(r"(?:^|\s)(#.*)$", line)
        if match:
            parts.append((number, match.group(1)))
    return parts


def _storage_line(text: str, position: int) -> bool:
    """Whether the line holding ``position`` speaks of object storage, so its ``S3`` is the service."""
    start = text.rfind("\n", 0, position) + 1
    end = text.find("\n", position)
    line = text[start:] if end < 0 else text[start:end]
    return STORAGE_WORDS.search(line) is not None


def _findings(path: str) -> list[tuple[int, str, str]]:
    """Return ``(line, kind, matched text)`` for every label in one file."""
    text = (ROOT / path).read_bytes().decode("utf-8-sig")
    if path.endswith(".py"):
        comments, strings = _python_parts(text)
        prose = comments + strings
    else:
        prose = [(1, text)]
        comments = [] if path.endswith((".md", ".cff")) else _hash_comments(text)
    found = []
    for start, part in prose:
        for kind, pattern in LABELS.items():
            for match in pattern.finditer(part):
                if kind == "session code" and match.group(0) == "S3" and _storage_line(part, match.start()):
                    continue
                found.append((start + part.count("\n", 0, match.start()), kind, match.group(0)))
    for start, part in comments:
        for match in LOG_DATE.finditer(part):
            found.append((start + part.count("\n", 0, match.start()), "comment date", match.group(0)))
    return found


def test_public_text_cites_no_internal_labels() -> None:
    """No tracked source, document or configuration file carries an internal label."""
    problems = [f"{path}:{line}: {kind}: {text!r}"
                for path in _tracked() if path not in SELF
                for line, kind, text in _findings(path)
                if (path, text) not in ALLOWED]
    assert not problems, "Internal labels in public text:\n  " + "\n  ".join(problems)


KNOWN_LABELS = [
    ("# see A-S12 for the history", "session code"),
    ("the B-HF1 copy", "session code"),
    ("an S6 receipt", "session code"),
    ("program decision D4", "decision label"),
    ("the Codex review", "assistant name"),
    ("C:\\GIT\\Stochastics", "Windows path"),
    ("recorded in BACKLOG.md", "working record"),
    ("after the cut-over", "planning vocabulary"),
    ("replays the C# oracle", "derivation narration"),
    ("the engine-bound wrapper", "derivation narration"),
    ("# Interim (HYDRO-5537): the pin moves", "issue reference"),
    ("see issue #123", "issue reference"),
    ("fixes #45", "issue reference"),
    ("the merged change (#67)", "issue reference"),
    ("tracked as GH-12", "issue reference"),
    ("(owner decision 2026-10-22)", "decision log"),
    ("owner-approved deviation", "decision log"),
    ("the owner's ruling", "decision log"),
    ("approved by the program lead", "decision log"),
    ("decided 2026-10-21", "decision log"),
    ("owner decisions of 2026-10-21 and 2026-10-22", "decision log"),
    ("decisions of 2026-10-21", "decision log"),
    ("decision Q6 of the design", "decision log"),
    ("the defect the design's Q17 decision removes", "decision log"),
    ("measured in this session", "session narration"),
    ("finished in the next wave", "session narration"),
    ("added in session 4", "session narration"),
    ("copied from branch s3/w3-sst", "session narration"),
    ("the working branch o3/dss-export", "session narration"),
    ("# Regression (closeout review R-11c-10): the table", "review finding"),
    ("review F-20", "review finding"),
    ("review X-NET-09", "review finding"),
    ("the split design section 9.3", "design citation"),
    ("equation (5.2) of the post-processor design", "design citation"),
    ("the design's V-C5 and V-C6", "design citation"),
    ("design verification rows", "design citation"),
    ("Two places where the port does not follow SLAM", "port narration"),
    ("ported from the C# analyzer", "port narration"),
    ("RainfallCatalogBetaIntervals (ported)", "port narration"),
    ("# coverage (gate G8)", "plan gate"),
    ("the invariants I1-I10", "design-note label"),
    ("the closed form of toy 5", "design-note label"),
    ("calibrate (gates G6, G7)", "plan gate"),
    ("# --- review fixes ---", "work-log narration"),
    ("stopped in lane 16", "work-log narration"),
    ("the owner ruled it out", "work-log narration"),
    ("The owner's rule of the recipe", "work-log narration"),
    ("(owner guidance of 2026-11-14)", "work-log narration"),
    ("(ruling 5)", "work-log narration"),
    ("retained in the Hydro-" "Program ledger", "work-log narration"),
    ("docs/superpowers/specs/x.md", "work-log narration"),
    ("in the 2026 release sprint", "work-log narration"),
    ("--session pkg-perf", "work-log narration"),
    ("is retired (2026-11-23): name it", "work-log narration"),
    ("adopted 2026-11-17", "work-log narration"),
    ("the Phase C cards", "work-log narration"),
    ("written by coding agents", "agent reference"),
    ("a subagent reviewed it", "agent reference"),
    ("an LLM wrote it", "agent reference"),
    ("with Anthropic tools", "agent reference"),
]
"""Representative ``(sample, kind)`` pairs, at least one for every refused label kind."""


@pytest.mark.parametrize("sample, kind", KNOWN_LABELS)
def test_patterns_catch_known_labels(sample: str, kind: str) -> None:
    """Each refused label kind matches a representative sample."""
    assert LABELS[kind].search(sample)


def test_every_label_kind_has_a_sample() -> None:
    """A label kind added to ``LABELS`` comes with a sample it must catch."""
    assert {kind for _, kind in KNOWN_LABELS} == set(LABELS)


@pytest.mark.parametrize("sample", [
    "s3://noaa-nws-aorc-v1-1-1km", "D72 storms", "https://example.org/x", "PROGRESS_SECONDS", "a 4-km grid", "SHA-256",
    # stream and slot names carry an occurrence after "#", and format strings fold a seed's high bits
    '"StartingPool:" + "0" * 64 + "#1.Uncertainty"', 'f"{name}#{high}"', "so #1 < #10 < #2 survives the suffix",
    # the distribution and engine names are not issue identifiers
    "pip install hydrostochastics", "the reference engine",
    # technical uses of decide and decision
    "the recipe was decided against exactly these patterns", "the status is decided per cell",
    "the decision side of a chain driver", "a sampling decision", "the owner's NormalZ extrapolator",
    # sessions and waves that are not work narration
    "the golden groups are session fixtures", "the session token has expired", "a kinematic wave",
    "a session probes store availability once", "results computed once per session",
    # attribution of upstream code, licence statements and ordinary reviews
    "a port of SLAM-SIGSIM by Benjamin FitzGerald", "run as a reference only, never read or ported",
    "Review the budget report, then rerun", "Econometric Reviews 23(1)",
    # local check labels a script defines, and plain designs
    "GATE G1a PASSED", "the design's stratum masses", "contracts Section 30.3",
    # ordinary words near the new work-log patterns
    "the lane of a highway", "a phase shift", "phase A of the hyetograph", "Recorded 2026-09-24 from the NOAA server",
    "the owner element of a column", "the User-Agent header", "retired keys are refused",
])
def test_patterns_spare_ordinary_text(sample: str) -> None:
    """Ordinary technical text matches no label pattern."""
    assert not any(pattern.search(sample) for pattern in LABELS.values())


def test_log_dates_spare_data_dates() -> None:
    """Data dates in the AORC record are not development-log dates."""
    assert not LOG_DATE.search("# A storm from 2000-12-31 23:00 to 2024-06-10")
    assert LOG_DATE.search("# measured 2026-10-01")


def test_allowed_entries_give_reasons() -> None:
    """Every accepted finding explains itself, and its file still exists."""
    assert all(reason.strip() for reason in ALLOWED.values())
    tracked = set(_tracked())
    assert not [path for path, _ in ALLOWED if path not in tracked]


def test_allowed_entries_are_still_needed() -> None:
    """An accepted finding that no longer occurs is removed from ``ALLOWED``."""
    stale = [key for key in ALLOWED
             if not any(text == key[1] for _, _, text in _findings(key[0]))]
    assert not stale, f"Stale ALLOWED entries: {stale}"


@pytest.mark.parametrize(("line", "storage"), [
    ("Artifacts live in an S3 bucket.", True), ("register the S3 reference", True), ("the S3ArtifactStore", True),
    ("S3 reviewed the sampler", False), ("see S3 for the history", False), ("S3 and S4 ran in parallel", False),
])
def test_s3_is_spared_only_as_object_storage(line: str, storage: bool) -> None:
    """``S3`` is the storage service when its line speaks of storage, and a session code otherwise."""
    assert _storage_line(line, line.index("S3")) is storage
