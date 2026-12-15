"""The report package names no basin: every study's facts reach a page through its tables and its basin setup."""

from __future__ import annotations

import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "stochastics" / "study" / "report"
"""The report family's sources."""


def test_the_report_modules_hold_no_basin_literal():
    # Arrange
    banned = re.compile(r"Trinity|Dallas|West.Fork|Duwamish|Benbrook|(?<![.\d])43\b|\b45 (?:years|annual)|72-hour|72-h\b|\b4-km|\b48-km|20,000|[A-Z]:/|hand[o]ff|Hydro" r"Risk|the study's")

    # Act
    found = [f"{path.name}:{n}: {match.group(0)}" for path in sorted(PACKAGE.glob("*.py"))
             for n, line in enumerate(path.read_text("utf-8").splitlines(), 1) for match in banned.finditer(line)]

    # Assert
    assert len(list(PACKAGE.glob("*.py"))) >= 13
    assert not found
