"""Every Python block of the documentation runs, and every ``stochastics`` command line in it parses.

Each page's Python blocks run in order in one namespace, in a scratch working directory, so a block may use what an
earlier block of the same page defined. A block that cannot run offline (it needs a routing model, a network,
or data that is not in the repository) is preceded by an opt-out line naming why::

    <!-- snippet: skip needs the AORC archive -->

A skipped block is still compiled, and every name it imports from ``stochastics`` must exist, so a renamed or removed
member fails here even where the block cannot run. A page may also carry hidden setup, run where it stands and never
shown on the site (fixtures a reader would have on disk)::

    <!-- snippet: setup
    import numpy as np
    -->

Command lines that start with ``stochastics`` in shell, console or untagged blocks are parsed by the real command-line
parser (``stochastics.cli.main.build_parser``); nothing is executed. A ``<placeholder>`` is read as one argument.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import io
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
"""The repository root."""

DOCS = ROOT / "docs"
"""The documentation root."""


def _excluded() -> tuple[str, ...]:
    """Return the ``exclude_docs`` patterns of ``mkdocs.yml`` (paths from the documentation root)."""
    lines = (ROOT / "mkdocs.yml").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("exclude_docs:"))
    patterns = []
    for line in lines[start + 1:]:
        if not line.startswith(" "):
            break
        if line.strip():
            patterns.append(line.strip())
    return tuple(patterns)


EXCLUDED = _excluded()
"""The documentation paths that are not published (``exclude_docs`` in ``mkdocs.yml``)."""

FENCE = re.compile(r"^(?P<indent>[ ]*)```(?P<lang>[^\s`]*)[^\n]*$")
"""The opening or closing line of a fenced block."""

SKIP = re.compile(r"^\s*<!--\s*snippet:\s*skip\s+(?P<reason>\S.*?)\s*-->\s*$")
"""The opt-out line before a block; the reason is required."""

SETUP_OPEN = re.compile(r"^\s*<!--\s*snippet:\s*setup\s*$")
"""The first line of hidden setup code."""

SHELL = {"", "sh", "bash", "shell", "console", "powershell", "ps1", "pwsh", "text", "plain"}
"""Block languages searched for command lines."""


@dataclass
class Block:
    """A fenced block (or hidden setup) of a page."""

    page: Path
    line: int
    lang: str
    code: str
    skip: str | None = None
    hidden: bool = False


def _pages() -> list[Path]:
    """Return the published Markdown pages and the README."""
    pages = [ROOT / "README.md"]
    for path in sorted(DOCS.rglob("*.md")):
        relative = "/" + path.relative_to(DOCS).as_posix()
        if any(relative == pattern or (pattern.endswith("/") and relative.startswith(pattern)) for pattern in EXCLUDED):
            continue
        pages.append(path)
    return pages


def _blocks(page: Path) -> list[Block]:
    """Return the page's fenced blocks and hidden setup in order, each with its opt-out reason if any."""
    lines = page.read_text(encoding="utf-8").splitlines()
    blocks: list[Block] = []
    i = 0
    while i < len(lines):
        if SETUP_OPEN.match(lines[i]):
            end = next(j for j in range(i + 1, len(lines)) if lines[j].strip() == "-->")
            blocks.append(Block(page, i + 1, "python", "\n".join(lines[i + 1:end]) + "\n", hidden=True))
            i = end + 1
            continue
        opening = FENCE.match(lines[i])
        if not opening:
            i += 1
            continue
        indent = len(opening["indent"])
        end = next(j for j in range(i + 1, len(lines)) if lines[j].strip() == "```")
        body = [line[indent:] if line[:indent].strip() == "" else line for line in lines[i + 1:end]]
        previous = next((lines[j] for j in range(i - 1, -1, -1) if lines[j].strip()), "")
        skip = SKIP.match(previous)
        blocks.append(Block(page, i + 1, opening["lang"].lower(), "\n".join(body) + "\n",
                            skip["reason"] if skip else None))
        i = end + 1
    return blocks


def _name(page: Path) -> str:
    """Return the page's path from the repository root, with forward slashes."""
    return page.relative_to(ROOT).as_posix()


PYTHON_PAGES = [page for page in _pages() if any(b.lang == "python" for b in _blocks(page))]
"""The pages that show Python."""

def _check_imports(block: Block) -> None:
    """Compile a block and resolve every name it imports from ``stochastics``."""
    tree = ast.parse(block.code, f"{_name(block.page)}:{block.line}")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "stochastics":
            module = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                if not hasattr(module, alias.name):
                    importlib.import_module(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "stochastics":
                    importlib.import_module(alias.name)


def test_every_skip_carries_a_reason() -> None:
    """A bare ``snippet: skip`` (no reason) is not accepted."""
    bare = re.compile(r"<!--\s*snippet:\s*skip\s*-->")
    offenders = [f"{_name(page)}:{n}" for page in _pages()
                 for n, line in enumerate(page.read_text(encoding="utf-8").splitlines(), start=1) if bare.search(line)]
    assert not offenders, f"skip markers without a reason: {offenders}"


@pytest.mark.parametrize("page", PYTHON_PAGES, ids=_name)
def test_the_python_blocks_of_a_page_run(page: Path, tmp_path: Path) -> None:
    """Every Python block runs in order in one namespace; a skipped block still compiles and its imports resolve."""
    namespace: dict = {"__name__": f"snippet_{page.stem.replace('-', '_')}"}
    previous = Path.cwd()
    os.chdir(tmp_path)
    try:
        for block in _blocks(page):
            if block.lang != "python":
                continue
            where = f"{_name(page)}:{block.line}"
            if block.skip:
                _check_imports(block)
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(block.code, where, "exec"), namespace)  # noqa: S102  (the documentation's own code)
    finally:
        os.chdir(previous)


def _commands() -> list[tuple[str, str]]:
    """Return every ``stochastics`` command line shown in a shell, console or untagged block, with where it is."""
    found = []
    for page in _pages():
        for block in _blocks(page):
            if block.lang not in SHELL or block.skip:
                continue
            joined = re.sub(r"[\\`^]\n\s*", " ", block.code)
            for number, line in enumerate(joined.splitlines()):
                text = re.sub(r"^\s*(\$|>|PS[^>]*>)\s*", "", line).strip()
                if text.startswith("stochastics ") or text == "stochastics":
                    found.append((f"{_name(page)}:{block.line + 1 + number}", text))
    return found


COMMANDS = _commands()
"""Every command line shown."""


@pytest.mark.parametrize(("where", "line"), COMMANDS, ids=[w for w, _ in COMMANDS])
def test_every_command_line_parses(where: str, line: str) -> None:
    """The real parser accepts the line (placeholders read as single arguments)."""
    from stochastics.cli.main import build_parser

    text = re.sub(r"<[^>]+>", "PLACEHOLDER", line.split(" #")[0])
    tokens = shlex.split(text, posix=False)[1:]
    errors = io.StringIO()
    with contextlib.redirect_stderr(errors):
        try:
            build_parser().parse_args(tokens)
        except SystemExit as stop:
            assert stop.code == 0, f"{where}: the parser refused {line!r}: {errors.getvalue()}"
