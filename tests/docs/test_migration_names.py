"""Every package name and command the migration pages cite exists.

The migration pages (``docs/migration/``) map other tools' inputs and actions to Stochastics calls in tables, not in
runnable blocks, so the snippet test does not reach them. Here every inline code span that is a dotted
``stochastics.`` name (optionally followed by a call's arguments) must import or resolve as an attribute, and every
span that starts with the ``stochastics`` command must name existing subcommands (``a|b`` lists alternatives).
"""

from __future__ import annotations

import argparse
import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
"""The repository root."""

PAGES = sorted((ROOT / "docs" / "migration").glob("*.md"))
"""The migration pages."""

SPAN = re.compile(r"`([^`\n]+)`")
"""An inline code span."""

DOTTED = re.compile(r"(stochastics(?:\.[A-Za-z_]\w*)+)(?:\(.*\))?")
"""A dotted package name, optionally called."""


def _spans() -> list[tuple[str, str]]:
    """Return ``(page, span)`` for every inline code span of the migration pages."""
    return [(page.name, span) for page in PAGES for span in SPAN.findall(page.read_text(encoding="utf-8"))]


def _resolve(dotted: str) -> object:
    """Import the longest importable module prefix of ``dotted`` and read the rest as attributes."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError as error:
            if error.name is not None and not ".".join(parts[:cut]).startswith(error.name):
                raise
            continue
        for name in parts[cut:]:
            obj = getattr(obj, name)
        return obj
    raise ModuleNotFoundError(dotted)


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """Return a parser's subcommand parsers by name."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


NAMES = sorted({(page, m.group(1)) for page, span in _spans() if (m := DOTTED.fullmatch(span))})
"""The dotted names cited, with their page."""

COMMANDS = sorted({(page, span) for page, span in _spans() if span.startswith("stochastics ")})
"""The command lines cited, with their page."""


def test_the_pages_cite_names_and_commands() -> None:
    """The scan finds the pages and what they cite (an empty scan would pass every check vacuously)."""
    assert len(PAGES) >= 4
    assert len(NAMES) > 50 and len(COMMANDS) > 5


@pytest.mark.parametrize(("page", "dotted"), NAMES, ids=[f"{p}:{d}" for p, d in NAMES])
def test_every_cited_name_resolves(page: str, dotted: str) -> None:
    """A cited ``stochastics.`` name imports, or resolves as an attribute of a module."""
    try:
        _resolve(dotted)
    except ImportError as error:
        if error.name is not None and not error.name.startswith("stochastics"):
            pytest.skip(f"{dotted} needs {error.name}, an optional dependency that is not installed")
        raise


@pytest.mark.parametrize(("page", "line"), COMMANDS, ids=[f"{p}:{c}" for p, c in COMMANDS])
def test_every_cited_command_exists(page: str, line: str) -> None:
    """Each word of a cited command after ``stochastics`` that is not an option names an existing subcommand."""
    from stochastics.cli.main import build_parser

    parsers = [build_parser()]
    for word in line.split()[1:]:
        if word.startswith("-") or not _subcommands(parsers[0]):
            break
        nested = []
        for alternative in word.split("|"):
            choices = _subcommands(parsers[0])
            assert alternative in choices, f"{page}: `{line}` names no subcommand {alternative!r}"
            nested.append(choices[alternative])
        parsers = nested
