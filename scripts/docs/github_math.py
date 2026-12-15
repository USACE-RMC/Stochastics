"""Math in the documentation, written once so GitHub's file view and the MkDocs site both typeset it.

GitHub's Markdown runs its backslash escapes and emphasis inside ``$$ ... $$`` blocks and ``$ ... $`` spans before
the math renderer sees them, so ``\\!``, ``\\,``, ``\\{`` and ``\\\\`` are lost and ``a_1 ... b_2`` turns italic. Two
forms reach GitHub's renderer verbatim, and the documentation uses only those:

* display math in a fenced block whose info string is ``math``;
* inline math as ``$`` followed by a code span and ``$``, for example ``$`\\lambda_0`$``.

GitHub typesets the math as MathML and refuses some macros, so an equation number is written last as ``\\qquad (N)``
(GitHub's MathML for ``\\tag`` stacks the equation into one column in Chromium; the site restores the tag) and an
operator name as ``\\mathop{\\mathrm{...}}`` (``\\operatorname`` is refused). Four details keep GitHub's output exact: a row break ``\\\\`` starts a line instead of ending one (a backslash at a
line end is a hard line break to GitHub, which adds another); inline math writes ``\\lt`` and ``\\gt`` (GitHub escapes
``<`` and ``>`` there twice); a ``|`` in inline math on a table row is ``\\lvert`` or ``\\rvert``; and a fence is never
indented into a list item, nor inline math written straight after a letter or digit, since GitHub leaves either as
text.

The site renders the same source: this module is an MkDocs hook (``hooks`` in ``mkdocs.yml``). It maps the ``math``
fence to arithmatex's display block through a ``pymdownx.superfences`` custom fence, and before a page is converted
it rewrites each inline span to arithmatex's ``$...$`` form, outside fenced code. ``tests/test_docs_math.py``
refuses any other math form in the tracked Markdown.

Run as a script, it converts Markdown files written in the ``$$``/``$`` forms in place::

    python scripts/docs/github_math.py docs/technical-reference/*.md
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

INLINE_SPAN = re.compile(r"\$`([^`]+?)`\$")
"""An inline math span in the GitHub form."""

ARITHMATEX_INLINE = re.compile(r"(?<![\\$])\$(?![\s$])((?:\\.|[^\\$])+?)(?<!\s)\$(?!\$)")
"""Inline ``$...$`` math as ``pymdownx.arithmatex`` (generic mode) reads it."""

FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})")
"""The opening or closing line of a fenced block."""

EQUATION_NUMBER = re.compile(r"\s*\\qquad\s*\((\d+[a-z]?)\)\s*$")
"""An equation number written last in a ``math`` fence: GitHub renders ``\\tag`` as MathML that Chromium cannot lay
out, so the source writes the number in parentheses and the site restores the tag."""

CODE_SPAN = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
"""A code span."""


def _blocks(text: str) -> list[tuple[bool, str]]:
    """Split Markdown into ``(fenced, text)`` pieces, keeping every character; fenced pieces are left alone."""
    pieces: list[tuple[bool, str]] = []
    current: list[str] = []
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        match = FENCE.match(line)
        if fence is None and match:
            if current:
                pieces.append((False, "".join(current)))
            current, fence = [line], match.group(2)
        elif fence is not None:
            current.append(line)
            if match and match.group(2).startswith(fence[0] * len(fence)) and not line.strip()[len(match.group(2)):]:
                pieces.append((True, "".join(current)))
                current, fence = [], None
        else:
            current.append(line)
    if current:
        pieces.append((fence is not None, "".join(current)))
    return pieces


def _outside_code_spans(text: str, convert) -> str:
    """Apply ``convert`` to the parts of ``text`` that are not code spans."""
    out, last = [], 0
    for match in CODE_SPAN.finditer(text):
        out.append(convert(text[last:match.start()]))
        out.append(match.group(0))
        last = match.end()
    out.append(convert(text[last:]))
    return "".join(out)


def to_site(markdown: str) -> str:
    """Return a page with its GitHub-form inline spans rewritten to arithmatex's ``$...$``.

    Parameters
    ----------
    markdown : str
        A page's Markdown source.

    Returns
    -------
    str
        The same source, each ``$`...`$`` outside fenced blocks replaced by ``$...$``.
    """
    return "".join(piece if fenced else INLINE_SPAN.sub(lambda m: f"${m.group(1)}$", piece)
                   for fenced, piece in _blocks(markdown))


def math_fence(source: str, language: str, class_name: str, options: dict, md: object, **_: object) -> str:
    """Format a ``math`` fence as arithmatex's generic display block, its TeX escaped for HTML.

    MathJax reads the element's text, so ``<``, ``>`` and ``&`` reach it unchanged while the page stays valid HTML. An
    equation number written last as ``\\qquad (N)`` becomes ``\\tag{N}``, so the site sets it at the right margin.
    """
    source = EQUATION_NUMBER.sub(lambda m: f" \\tag{{{m.group(1)}}}", source)
    return f'<div class="arithmatex">\\[\n{html.escape(source, quote=False)}\n\\]</div>'


def on_config(config):
    """MkDocs hook: map the ``math`` fence of ``pymdownx.superfences`` to :func:`math_fence`."""
    settings = config["mdx_configs"].setdefault("pymdownx.superfences", {})
    fences = [fence for fence in settings.get("custom_fences", []) if fence.get("name") != "math"]
    settings["custom_fences"] = [*fences, {"name": "math", "class": "arithmatex", "format": math_fence}]
    return config


def on_page_markdown(markdown: str, **_: object) -> str:
    """MkDocs hook: rewrite the page's inline math for arithmatex before it is converted."""
    return to_site(markdown)


def _display_to_fences(text: str) -> str:
    """Rewrite ``$$ ... $$`` display blocks of one unfenced piece as ``math`` fences at the same indentation."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if not stripped.startswith("$$"):
            out.append(line)
            i += 1
            continue
        indent = line[:len(line) - len(stripped)]
        body = stripped[2:]
        content: list[str] = []
        while True:
            end = body.find("$$")
            if end >= 0:
                if body[:end].strip():
                    content.append(body[:end].strip())
                tail = body[end + 2:].strip()
                break
            if body.strip():
                content.append(body.strip())
            i += 1
            if i >= len(lines):
                raise ValueError("an unclosed $$ block")
            body = lines[i]
        if out and out[-1].strip():
            out.append("")
        out += [f"{indent}```math", *(f"{indent}{part}" for part in content), f"{indent}```"]
        if tail:
            out += ["", f"{indent}{tail}"]
        i += 1
        if i < len(lines) and lines[i].strip():
            out.append("")
    return "\n".join(out)


def row_breaks_first(lines: list[str]) -> list[str]:
    """Move each ``\\\\`` that ends a line of math to the start of the next line.

    GitHub's Markdown reads a backslash before a line end as a hard line break and adds one, so a row break written
    last on a line reaches its renderer as ``\\\\\\``. Written first on the next line it passes through unchanged.

    Parameters
    ----------
    lines : list of str
        The lines of one display equation.

    Returns
    -------
    list of str
        The same lines, no line but the last ending in ``\\\\``.
    """
    out = list(lines)
    for i in range(len(out) - 1):
        stripped = out[i].rstrip()
        if stripped.endswith("\\\\") and not stripped.endswith("\\\\\\"):
            out[i] = stripped[:-2].rstrip()
            following = out[i + 1]
            indent = following[:len(following) - len(following.lstrip())]
            out[i + 1] = f"{indent}\\\\ {following.lstrip()}"
    return out


def _fence_rows(piece: str) -> str:
    """Bring the body of a ``math`` fence to the GitHub forms; other fenced pieces are returned unchanged.

    Row breaks move first on their line (``row_breaks_first``), a final ``\\tag{N}`` becomes ``\\qquad (N)`` and
    ``\\operatorname{X}`` becomes ``\\mathop{\\mathrm{X}}``.
    """
    lines = piece.split("\n")
    if not re.match(r"\s*(`{3,}|~{3,})math\s*$", lines[0]):
        return piece
    closing = max(i for i, line in enumerate(lines) if FENCE.match(line))
    body = "\n".join(row_breaks_first(lines[1:closing]))
    body = re.sub(r"\s*\\tag\{([^}]+)\}(\s*)$", lambda m: f" \\qquad ({m.group(1)}){m.group(2)}", body)
    return "\n".join([lines[0], *operator_names(body).split("\n"), *lines[closing:]])


def operator_names(tex: str) -> str:
    """Return TeX with each ``\\operatorname{X}``, which GitHub refuses, written ``\\mathop{\\mathrm{X}}``."""
    return re.sub(r"\\operatorname\{([^}]*)\}", lambda m: f"\\mathop{{\\mathrm{{{m.group(1)}}}}}", tex)


def to_github(markdown: str) -> str:
    """Return a page written in the ``$$``/``$`` forms in the GitHub forms (see the module docstring).

    Parameters
    ----------
    markdown : str
        A page's Markdown source.

    Returns
    -------
    str
        The same page with display math in ``math`` fences, each row break first on its line, and inline math as
        ``$`...`$``.
    """
    out = []
    for fenced, piece in _blocks(markdown):
        if fenced:
            out.append(_fence_rows(piece))
            continue
        piece = "".join(_fence_rows(part) if inner else part for inner, part in _blocks(_display_to_fences(piece)))
        # Spans already in the GitHub form are set aside first: their "$" signs lie outside the code span and would
        # otherwise pair up with each other as arithmatex math across the prose between two spans.
        kept: list[str] = []

        def keep(match: re.Match[str]) -> str:
            kept.append(match.group(0))
            return f"\0{len(kept) - 1}\0"

        piece = _outside_code_spans(INLINE_SPAN.sub(keep, piece), lambda part: ARITHMATEX_INLINE.sub(
            lambda m: "$`" + operator_names(" ".join(line.strip() for line in m.group(1).split("\n"))) + "`$", part))
        out.append(re.sub(r"\0(\d+)\0", lambda m: kept[int(m.group(1))], piece))
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    """Convert the named files in place; print each one that changed."""
    for name in sys.argv[1:] if argv is None else argv:
        path = Path(name)
        text = path.read_text(encoding="utf-8")
        new = to_github(text)
        if new != text:
            path.write_text(new, encoding="utf-8", newline="\n")
            print(f"converted {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
