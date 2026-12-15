"""What the report templates share above the chart primitives: flags, part headings, chips, the scorecard, the settings table, the shared style and the whole document.

A template holds its own sections and hands these its checks, so two templates flag, grade and title a page the same way. ``document`` returns a complete page; what a host
needs in the page's head comes from the caller through ``head``. The module reads no data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stochastics.study.report import charts
from stochastics.study.report.checks import FAIL, INFO, NOT_AVAILABLE, ORDER, PASS, WARN, Check

__all__ = ["CHIP_CLASSES", "FIX_LABEL", "PERCENT_LIMITS", "STATUS_WORDS", "STYLE", "chip", "document", "flags", "part", "scorecard", "settings_table"]

CHIP_CLASSES = {PASS: "good", WARN: "warn", FAIL: "bad", NOT_AVAILABLE: "none", INFO: "none"}
"""The chip class of each check status."""

PERCENT_LIMITS = (5.0, 10.0)
"""The percent differences at which a chip turns from good to warn and from warn to bad."""

STYLE = charts.STYLE + charts.BANNER_STYLE + charts.CONTENTS_STYLE + """
:root{--rm-lo:#2f6fd0;--rm-hi:#b5462a}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--rm-lo:#8fb6ff;--rm-hi:#f09a7c}}
:root[data-theme="dark"]{--rm-lo:#8fb6ff;--rm-hi:#f09a7c}
.flag{border-radius:8px;padding:8px 12px;margin:10px 0;border:1px solid var(--rule)}.flag p{margin:4px 0}
.flag.warn{background:var(--warn-bg);color:var(--warn)}.flag.fail{background:var(--bad-bg);color:var(--bad)}
.flag .fix{color:var(--ink)}
.lead{border-left:3px solid var(--rule);padding:2px 0 2px 12px;margin:10px 0}.lead p{margin:4px 0}
details.more>summary{color:var(--muted)}
.ln-ref{stroke:var(--muted);stroke-width:1;stroke-dasharray:3 3}
.settings .scroll{margin:0}.settings table{table-layout:fixed;width:100%}.settings th,.settings td{white-space:normal;overflow-wrap:anywhere;vertical-align:top}.settings td,.settings td.n{text-align:left}.settings tbody th{width:42%;font-weight:600}.settings th.group{width:auto}.settings td small{display:inline;margin-left:4px}
@media (min-width:640px){.pair.settings{grid-template-columns:minmax(0,3fr) minmax(0,2fr)}}
figure.quad{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:8px 12px;margin:10px 0}
figure.quad figure{margin:0}
.grid2{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,460px),1fr));gap:0 12px}
.rm-lo0,.rm-lo1,.rm-lo2,.rm-lo3{fill:var(--rm-lo);stroke:var(--surface);stroke-width:.5}
.rm-hi0,.rm-hi1,.rm-hi2,.rm-hi3{fill:var(--rm-hi);stroke:var(--surface);stroke-width:.5}
.rm-lo0,.rm-hi0{fill-opacity:.18}.rm-lo1,.rm-hi1{fill-opacity:.42}.rm-lo2,.rm-hi2{fill-opacity:.7}.rm-lo3,.rm-hi3{fill-opacity:1}
.rm-none{fill:var(--none-bg);stroke:var(--surface);stroke-width:.5}
table.anchors td,table.anchors th{padding:4px 8px}
table.setup{width:100%;table-layout:auto}table.setup td,table.setup th{white-space:normal;text-align:left;overflow-wrap:anywhere}
table.setup tbody th{min-width:8rem;width:28%}table.setup td .chip,table.setup td svg.key,table.setup th svg.key{vertical-align:middle;margin-right:3px}
td.wide{white-space:normal;min-width:16rem}
table.runs td,table.runs th{text-align:left;vertical-align:top;overflow-wrap:normal;word-break:normal}
table.runs .law{white-space:normal;min-width:14rem}table.runs .w{white-space:normal;min-width:7rem}table.runs .n{white-space:nowrap}
table.runs tbody th{white-space:nowrap}table.runs th svg.key{vertical-align:middle;margin-right:3px}
sub{line-height:0}
"""
"""The style every template's page starts from: the chart primitives' style, the banner, the contents panel, flags and the sub-basin ratio map (light and dark)."""


def chip(value: float, text: str | None = None, limits: tuple[float, float] = PERCENT_LIMITS) -> str:
    """Return a chip for a percent difference.

    Parameters
    ----------
    value : float
        The difference, percent.
    text : str, optional
        The chip's text; default the value.
    limits : tuple of float, optional
        The absolute differences above which the chip warns and turns bad. Default ``PERCENT_LIMITS``.

    Returns
    -------
    str
        The element; a neutral ``n/a`` chip for a non-finite value.
    """
    if not math.isfinite(value):
        return '<span class="chip none">n/a</span>'
    warn, fail = limits
    size = abs(value)
    css = "good" if size <= warn else "warn" if size <= fail else "bad"
    return f'<span class="chip {css}">{charts.esc(text or f"{value:+.0f} %")}</span>'


FIX_LABEL = "Next step:"
"""The label of a flag's fix."""

STATUS_WORDS = {PASS: "pass", WARN: "warning", FAIL: "fail", NOT_AVAILABLE: "not checked", INFO: "information"}
"""How the scorecard names each status."""


def flags(checks: Sequence[Check], section: str, *, fix_label: str = FIX_LABEL, reasons: dict[str, str] | None = None) -> str:
    """Return a part's flagged checks as callouts, each with what is wrong and its fix, and lines naming the checks that passed and those not made.

    A flag reads: its title, what is wrong (the check's meaning, with the value where the meaning does not already state it), then the fix.

    Parameters
    ----------
    checks : sequence of Check
        The run's checks.
    section : str
        The anchor of the part.
    fix_label : str, optional
        The label of a fix. Default ``FIX_LABEL``.
    reasons : dict, optional
        A check's key to why it was not made in this run; a check not named is said to have no table.

    Returns
    -------
    str
        The markup; empty for a part with no checks.
    """
    own = [c for c in checks if c.section == section]
    reasons = reasons or {}
    parts = []
    for check in sorted((c for c in own if c.status in (FAIL, WARN)), key=lambda c: ORDER[c.status]):
        word = "Fail" if check.status == FAIL else "Warning"
        value = "" if check.value and check.value in check.meaning else f" ({charts.esc(check.value)})"
        parts.append(f'<div class="flag {check.status}"><p><b>{word}: {charts.esc(check.title)}</b>{value}. {charts.esc(check.meaning)}</p>'
                     f'<p class="fix"><b>{charts.esc(fix_label)}</b> {charts.esc(check.fix)}</p></div>')
    passed = [c.title for c in own if c.status == PASS]
    missing = [c for c in own if c.status == NOT_AVAILABLE]
    informed = [f"{c.title} ({c.value})" for c in own if c.status == INFO]
    if passed:
        parts.append(f'<p class="note">Passed: {charts.esc(", ".join(passed))}.</p>')
    if informed:
        parts.append(f'<p class="note">For information, not graded: {charts.esc("; ".join(informed))}.</p>')
    if missing:
        named = "; ".join(f"{c.title} ({reasons.get(c.key, 'the run wrote no table for it')})" for c in missing)
        parts.append(f'<p class="note">Not checked: {charts.esc(named)}.</p>')
    return "".join(parts)


def part(checks: Sequence[Check], anchor: str, title: str, intro: str = "", *, fix_label: str = FIX_LABEL, reasons: dict[str, str] | None = None) -> str:
    """Return a part's heading, its introduction and its flags.

    Parameters
    ----------
    checks : sequence of Check
        The run's checks.
    anchor : str
        The part's anchor.
    title : str
        The part's title.
    intro : str, optional
        An introduction, as markup.
    fix_label : str, optional
        The label of a fix. Default ``FIX_LABEL``.
    reasons : dict, optional
        A check's key to why it was not made in this run (``flags``).

    Returns
    -------
    str
        The markup.
    """
    return (f'<h2 class="branch-title" id="{anchor}">{charts.esc(title)}</h2>' + (f"<p>{intro}</p>" if intro else "")
            + flags(checks, anchor, fix_label=fix_label, reasons=reasons))


def scorecard(checks: Sequence[Check], reasons: dict[str, str] | None = None) -> str:
    """Return the scorecard: every check, the worst first, with what to do about it, why it was not made, or its limits.

    Parameters
    ----------
    checks : sequence of Check
        The run's checks.
    reasons : dict, optional
        A check's key to why it was not made in this run.

    Returns
    -------
    str
        The markup.
    """
    reasons = reasons or {}

    def todo(c: Check) -> str:
        if c.fix:
            return c.fix
        if c.status == NOT_AVAILABLE:
            return "Not checked: " + reasons.get(c.key, "the run wrote no table for it") + "."
        return "Information only, not graded." if c.status == INFO else f"Limits: {c.limit}."

    rows = "".join(f'<tr><th><a href="#{c.section}">{charts.esc(c.title)}</a></th><td><span class="chip {CHIP_CLASSES[c.status]}">{STATUS_WORDS[c.status]}</span></td>'
                   f'<td class="n">{charts.esc(c.value)}</td><td class="wide">{charts.esc(todo(c))}</td></tr>' for c in sorted(checks, key=lambda c: ORDER[c.status]))
    return ('<details class="what" open><summary>Scorecard</summary><p class="note">Every check, the most serious first. A fail must be fixed before the curves '
            'are used; a warning needs a reviewer\'s judgement; "not checked" means the run could not make the check, so it is not cleared. '
            'Each title links to its section.</p><div class="scroll"><table><thead><tr><th>Check</th><th>Result</th><th class="n">Value</th>'
            f"<th>What to do</th></tr></thead><tbody>{rows}</tbody></table></div></details>")


def settings_table(title: str, rows: Sequence[tuple[str, str]]) -> str:
    """Return one table of a run's settings.

    Parameters
    ----------
    title : str
        The table's title.
    rows : sequence of tuple of str
        (name, value) per row, both as markup.

    Returns
    -------
    str
        The markup.
    """
    body = "".join(f'<tr><th>{name}</th><td>{value}</td></tr>' for name, value in rows)
    return f'<div class="scroll"><table class="anchors setup"><thead><tr><th colspan="2">{title}</th></tr></thead><tbody>{body}</tbody></table></div>'


def document(title: str, style: str, body: str, *, script: str = "", head: str = "") -> str:
    """Return a complete HTML page.

    Parameters
    ----------
    title : str
        The page's title.
    style : str
        The page's style.
    body : str
        The content of the ``main`` element.
    script : str, optional
        A script element placed after ``main``.
    head : str, optional
        Markup added to the head, for what a host needs.

    Returns
    -------
    str
        The document.
    """
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{charts.esc(title)}</title>\n" + (f"{head}\n" if head else "") + charts.FONTS + "\n<style>" + style + "</style>\n</head>\n<body>\n"
            f'<main class="page">{body}</main>\n' + (f"{script}\n" if script else "") + "</body>\n</html>\n")
