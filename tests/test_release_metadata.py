"""The release metadata agrees with the package: citation, CodeMeta, changelog and project URLs.

A release changes the version in one place (``stochastics._version``); these checks fail when the citation
files or the changelog are left behind, and when a project URL still names the repository's former name.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import stochastics

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

REPOSITORY = "https://github.com/USACE-RMC/Stochastics"
"""The repository URL every project link starts from."""


def _citation_field(name: str) -> str:
    """Return a top-level scalar field of ``CITATION.cff``, unquoted."""
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    match = re.search(rf"^{name}:\s*\"?([^\"\n]+)\"?\s*$", text, flags=re.MULTILINE)
    assert match is not None, f"CITATION.cff has no top-level {name} field"
    return match.group(1)


def test_citation_version_matches_the_package() -> None:
    assert _citation_field("version") == stochastics.__version__


def test_citation_repository_is_the_current_one() -> None:
    assert _citation_field("repository-code") == REPOSITORY


def test_codemeta_version_and_repository_match_the_package() -> None:
    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    assert codemeta["version"] == stochastics.__version__
    assert codemeta["codeRepository"] == REPOSITORY


def test_changelog_has_an_unreleased_or_current_version_section() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (\S+)", text, flags=re.MULTILINE)
    assert headings, "CHANGELOG.md has no release sections"
    assert headings[0] in ("Unreleased", stochastics.__version__)


def test_project_urls_name_the_current_repository() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for name, url in project["urls"].items():
        assert "Hydro" "Forcing" not in url, f"project URL {name} names the former repository: {url}"
    assert project["urls"]["Repository"] == REPOSITORY


def test_codemeta_software_requirements_are_the_core_dependencies() -> None:
    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert codemeta["softwareRequirements"] == project["dependencies"]
