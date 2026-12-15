"""The guides' worked examples run as written and print the output the guides show.

Each case names a guide and, optionally, the section whose examples run offline (other sections of the page may
need data or a network). The Python blocks of the case run in order in one namespace; every Python block that is
followed directly by a ``text`` block must print exactly that block. A block marked ``<!-- snippet: skip <reason> -->``
(it needs data or a service the guide does not build) is not run, as in ``test_snippets``.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
"""The documentation root."""

CASES: dict[str, tuple[str, str | None]] = {
    "stochastic-workflow": ("guides/stochastic-workflow.md", None),
    "contracts": ("guides/contracts.md", None),
    "chain-records-offline": ("guides/chain-records.md", "## An offline example"),
    "volume-recipes": ("guides/volume-recipes.md", None),
    "cloud-compute": ("guides/cloud-compute.md", None),
    "secondary-sources": ("guides/secondary-sources.md", None),
    "nonparametric-gather": ("guides/nonparametric-drivers.md", "## Gather the forcing"),
    "rainfall-recipes-tail-bin": ("guides/rainfall-recipes.md", "## The tail bin"),
    "importance-sampling": ("guides/importance-sampling.md", None),
}
"""Case name to (page, section heading or None for the whole page)."""

BLOCK = re.compile(r"```python\n(.*?)```(\s*```text\n(.*?)```)?", re.DOTALL)
"""A Python block and the output block that directly follows it, if any."""

SKIP = re.compile(r"<!--\s*snippet:\s*skip\b[^>]*-->\s*$")
"""The marker of a block the snippet runner skips, directly before the block."""


def _section(text: str, heading: str | None) -> str:
    """Return the page, or the part of it from the heading to the next heading of the same level."""
    if heading is None:
        return text
    start = text.index(heading)
    following = text.find("\n## ", start + len(heading))
    return text[start:] if following < 0 else text[start:following]


@pytest.mark.parametrize("case", sorted(CASES))
def test_guide_examples_run_and_print_their_output(case: str, tmp_path: Path) -> None:
    """Every block runs; each block's printed output equals the output block shown after it."""
    page, heading = CASES[case]
    text = _section((DOCS / page).read_text(encoding="utf-8"), heading)
    blocks = [match.groups() for match in BLOCK.finditer(text) if not SKIP.search(text[:match.start()])]
    assert blocks, f"{page} shows no Python example."
    namespace: dict = {"__name__": f"guide_{case.replace('-', '_')}"}
    previous = Path.cwd()
    os.chdir(tmp_path)
    try:
        for number, (code, _, expected) in enumerate(blocks, start=1):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(code, f"{page} block {number}", "exec"), namespace)  # noqa: S102  (the guide's own code)
            if expected:
                assert output.getvalue() == expected, f"{page} block {number} printed other output."
    finally:
        os.chdir(previous)
