"""The documentation's math is written in the two forms GitHub's file view and the MkDocs site both typeset.

GitHub's Markdown runs its backslash escapes and emphasis inside ``$$ ... $$`` blocks and ``$ ... $`` spans, so
``\\!``, ``\\,``, ``\\{`` and ``\\\\`` are lost there. Display math goes in a fenced block whose info string is
``math``, and inline math is ``$`` followed by a code span and ``$`` (``scripts/docs/github_math.py``). This gate scans
every tracked Markdown file and refuses a ``$$`` block, an inline ``$...$`` span outside code, and a ``|`` inside
inline math on a table row (GitHub splits the cell there; write ``\\lvert`` and ``\\rvert``), a ``<`` or ``>``
inside inline math (GitHub escapes it twice, so its renderer reads ``&lt;``; write ``\\lt`` and ``\\gt``), and an
indented ``math`` fence (GitHub leaves a fence inside a list item as code; the equation goes after the list), and a
letter or digit right before inline math (GitHub then leaves the span as text), and a math line ending in a row break
``\\\\`` (GitHub adds a backslash there; the break starts the next line).
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

PENDING: dict[str, str] = {}
"""Pages still written in the ``$$``/``$`` forms, each with its reason; an entry that no longer applies fails."""


def _module():
    spec = importlib.util.spec_from_file_location("github_math", ROOT / "scripts" / "docs" / "github_math.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MATH = _module()


def _markdown() -> list[str]:
    listing = subprocess.run(["git", "ls-files", "*.md", ":!packages"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout
    return sorted(path for path in listing.splitlines() if (ROOT / path).is_file())


def problems(text: str) -> list[str]:
    """Return the math written in a form GitHub does not render, one line each."""
    found = []
    for fenced, piece in MATH._blocks(text):
        if fenced:
            if re.match(r"\s+(`{3,}|~{3,})\s*math\b", piece):
                found.append("an indented math fence: GitHub shows it as code")
            if MATH._fence_rows(piece) != piece:
                found.append("a math fence not in the GitHub forms: a line ending in \\\\, a \\tag or an \\operatorname")
            if re.match(r"\s*(`{3,}|~{3,})\s*math\b", piece) and "\\xrightarrow" in piece:
                found.append("\\xrightarrow: Chromium's MathML does not stretch the arrow under its label")
            continue
        if "$$" in piece:
            found.append("a $$ block: use a ```math fence")
        bare = MATH.INLINE_SPAN.sub("", piece)

        def inline(part: str) -> str:
            found.extend(f"inline ${m.group(1)[:40]}$: write $`...`$" for m in MATH.ARITHMATEX_INLINE.finditer(part))
            return part

        MATH._outside_code_spans(bare, inline)
        for line in piece.splitlines():
            if line.lstrip().startswith("|"):
                found.extend(f"a | inside $`{m.group(1)[:40]}`$ on a table row" for m in MATH.INLINE_SPAN.finditer(line)
                             if "|" in m.group(1))
        found.extend(f"a < or > inside $`{m.group(1)[:40]}`$: write \\lt or \\gt"
                     for m in MATH.INLINE_SPAN.finditer(piece) if re.search("[<>]", m.group(1)))
        found.extend(f"{m.group(0)[:40]}: a letter or digit right before it" for m in MATH.INLINE_SPAN.finditer(piece)
                     if m.start() and piece[m.start() - 1].isalnum())
        found.extend(f"\\operatorname in {m.group(0)[:40]}: GitHub refuses it; write \\mathop{{\\mathrm{{...}}}}"
                     for m in MATH.INLINE_SPAN.finditer(piece) if "\\operatorname" in m.group(1))
        found.extend(f"math in the heading {line[:40]!r}: the site's table of contents shows it as raw TeX"
                     for line in piece.splitlines() if line.startswith("#") and MATH.INLINE_SPAN.search(line))
    return found


@pytest.mark.parametrize("path", [path for path in _markdown() if path not in PENDING])
def test_math_is_written_in_the_github_forms(path: str) -> None:
    found = problems((ROOT / path).read_text(encoding="utf-8"))
    assert not found, f"{path}: " + "; ".join(found[:5])


def test_pending_pages_still_need_their_exception() -> None:
    assert all(reason.strip() for reason in PENDING.values())
    for path in PENDING:
        assert problems((ROOT / path).read_text(encoding="utf-8")), f"{path} is converted; remove it from PENDING"


@pytest.mark.parametrize("text, kind", [
    ("$$\nx\n$$\n", "$$"),
    ("the rate $\\lambda$ a year\n", "inline"),
    ("| a | $`|z|`$ |\n", "table row"),
    ("when $`x < 0`$ holds\n", "< or >"),
    ("the Beta$`(1, n)`$ law\n", "right before"),
    ("### Over $`\\sqrt{R}`$\n", "heading"),
    ("the $`\\operatorname{erf}(x)`$ law\n", "operatorname"),
    ("```math\nx = 1 \\tag{3}\n```\n", "tag"),
    ("```math\na \\\\\nb\n```\n", "ending in"),
    ("- item\n\n  ```math\n  x\n  ```\n", "indented"),
])
def test_the_gate_refuses_each_form(text: str, kind: str) -> None:
    assert any(kind in problem for problem in problems(text))


@pytest.mark.parametrize("text", [
    "```math\n\\exp\\!\\Big\\{x\\Big\\}\n```\n",
    "the rate $`\\lambda_0`$ a year, `$HOME` in code\n",
    "when $`x \\lt 0`$ holds\n",
    "```math\nx < D_j\n```\n",
    "```math\na \\\\[2pt]\n\\\\ b\n```\n",
    "```powershell\n$env:STOCHASTICS_LOCKS = 'x'; $a = $b\n```\n",
    "a price of \\$5\n",
])
def test_the_gate_accepts_the_github_forms_and_code(text: str) -> None:
    assert problems(text) == []


def test_conversion_moves_both_forms_and_the_site_reads_them_back() -> None:
    source = "Rate $\\lambda$:\n\n$$\nG = e^{-\\lambda}. \\tag{1}\n$$\nand `$x$` stays.\n"
    github = MATH.to_github(source)
    assert github == "Rate $`\\lambda`$:\n\n```math\nG = e^{-\\lambda}. \\qquad (1)\n```\n\nand `$x$` stays.\n"
    assert problems(github) == []
    assert MATH.to_site(github).startswith("Rate $\\lambda$:")
    assert "```math" in MATH.to_site(github)


def test_row_breaks_move_to_the_start_of_the_next_line() -> None:
    assert MATH.row_breaks_first(["a & b \\\\", "  c & d \\\\", "e"]) == ["a & b", "  \\\\ c & d", "\\\\ e"]
    assert MATH.to_github("```math\na \\\\\nb\n```\n") == "```math\na\n\\\\ b\n```\n"


def test_the_site_sets_a_written_equation_number_as_a_tag() -> None:
    html = MATH.math_fence("G = e^{-x}. \\qquad (14)", "math", "arithmatex", {}, None)
    assert html == '<div class="arithmatex">\\[\nG = e^{-x}. \\tag{14}\n\\]</div>'
    assert "tag" not in MATH.math_fence("a \\qquad b", "math", "arithmatex", {}, None)


def test_operator_names_and_tags_take_the_forms_github_renders() -> None:
    assert MATH.to_github("$\\operatorname{expm1}(x)$\n") == "$`\\mathop{\\mathrm{expm1}}(x)`$\n"
    assert MATH.to_github("```math\na \\tag{2}\n```\n") == "```math\na \\qquad (2)\n```\n"


def test_a_math_fence_is_escaped_for_html() -> None:
    html = MATH.math_fence("x < D_j & y", "math", "arithmatex", {}, None)
    assert html == '<div class="arithmatex">\\[\nx &lt; D_j &amp; y\n\\]</div>'


def test_the_site_configures_mathjax_with_the_arithmatex_delimiters() -> None:
    # In a JavaScript string "\(" is a bare "(", so the delimiters need a doubled backslash; with single ones MathJax
    # reads every parenthesis and bracket inside an arithmatex element as a delimiter.
    script = (ROOT / "docs" / "javascripts" / "mathjax.js").read_text(encoding="utf-8")
    assert 'inlineMath: [["\\\\(", "\\\\)"]]' in script
    assert 'displayMath: [["\\\\[", "\\\\]"]]' in script


def test_conversion_leaves_spans_already_in_the_github_form_alone() -> None:
    # The "$" signs of two spans lie outside their code spans; they must not pair up across the prose between them.
    text = "the rule ($`n = 19`$, $`p = 0.9`$) and between\n  ($`n = 24`$).\n"
    assert MATH.to_github(text) == text
    assert MATH.to_github(MATH.to_github("Rate $\\lambda$ and $x$.\n")) == MATH.to_github("Rate $\\lambda$ and $x$.\n")


@pytest.mark.parametrize("path", [path for path in _markdown() if path not in PENDING])
def test_every_converted_page_is_a_fixed_point_of_the_conversion(path: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    assert MATH.to_github(text) == text


def test_the_site_maps_the_math_fence() -> None:
    config = {"mdx_configs": {"pymdownx.superfences": {"custom_fences": [{"name": "mermaid", "class": "m"}]}}}
    fences = MATH.on_config(config)["mdx_configs"]["pymdownx.superfences"]["custom_fences"]
    assert [fence["name"] for fence in fences] == ["mermaid", "math"]
    assert fences[-1]["format"] is MATH.math_fence
    assert re.search(r"^hooks:\n  - scripts/docs/github_math\.py$", (ROOT / "mkdocs.yml").read_text(encoding="utf-8"), re.M)
