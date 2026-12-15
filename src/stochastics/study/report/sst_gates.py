"""The run gates of a storm-transposition study: what the Stochastics runner graded, as the page's checks.

The runner grades three gates as it goes and writes them, before its final steps, to ``gates.json`` in a study's output folder (the same
rows sit in ``run_receipt.json``): ``inputs`` (the domain contains the watershed, the disk has room, the AORC chunks are cached),
``threshold`` (a stable POT threshold, the rate at it, Poisson counts, the score test) and ``catalog`` (storms a year, the temperature
chunks, the GPA ladder's reach, parity with a stormhub build). A gate that fails stops the run at the step that graded it, ``stopped_at``;
the steps marked to run after a stop, the report among them, still run, and the report then draws the early-exit page
(``recipes.early_exit``).

The page grades nothing here: each gate row becomes a ``checks.Check`` graded as the runner graded it, with the runner's line, detail and fix,
so the gates sit in the same scorecard and verdict as the page's own checks. A folder without the document has no gates, and the page is as
it was before the runner graded any.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from stochastics.study.report import charts as R
from stochastics.study.report.checks import FAIL, NOT_AVAILABLE, ORDER, PASS, WARN, Check

__all__ = ["GATES_FILE", "GATE_NAMES", "GATE_SECTION", "RECEIPT_FILE", "gate_checks", "gates_table", "grade_chip", "read_gates", "stopped_gate"]

GATES_FILE = "gates.json"
"""The runner's gate document, in a study's output folder."""

RECEIPT_FILE = "run_receipt.json"
"""The runner's receipt, which holds the same document; read when ``GATES_FILE`` is absent."""

GATE_SECTION = "gates"
"""The anchor of the gates' table on a page, which their scorecard rows link to."""

GATE_NAMES = {"inputs": "Inputs", "threshold": "Threshold", "catalog": "Catalog"}
"""What each gate grades."""

_GRADES = {"pass": PASS, "warn": WARN, "fail": FAIL, "not available": NOT_AVAILABLE}
"""The runner's grades as check statuses; any other grade reads not available."""


def read_gates(out_dir: str | Path) -> dict | None:
    """Return the runner's gate document of a study's output folder.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        The study's output folder, where the runner writes ``gates.json`` and ``run_receipt.json``.

    Returns
    -------
    dict or None
        ``stopped_at`` (a step's name, or None) and ``gates`` (a list of rows); None when neither file holds gates.
    """
    folder = Path(out_dir)
    path = folder / GATES_FILE
    if path.is_file():
        document = json.loads(path.read_text("utf-8"))
        return {"stopped_at": document.get("stopped_at"), "gates": list(document.get("gates") or [])}
    receipt = folder / RECEIPT_FILE
    if receipt.is_file():
        document = json.loads(receipt.read_text("utf-8"))
        held = document.get("gates")
        if isinstance(held, list):
            return {"stopped_at": document.get("stopped_at"), "gates": held}
    return None


def _value(row: dict) -> str:
    """Return a gate row's value as the page shows it."""
    value = row.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "not available"
    return f"{value:,.3g}"


def gate_checks(document: dict | None) -> list[Check]:
    """Return the gate rows as checks, graded as the runner graded them.

    Parameters
    ----------
    document : dict or None
        The gate document (``read_gates``).

    Returns
    -------
    list of Check
        One check per row, in the document's order, keyed ``gate-<check>``: titled by the gate and its label, the value as a number or
        ``not available``, the runner's warn and fail lines as the limits, its detail as the meaning and its fix where the gate is
        flagged. None gives none.
    """
    out = []
    for row in (document or {}).get("gates", []):
        status = _GRADES.get(str(row.get("grade", "")).lower(), NOT_AVAILABLE)
        gate = str(row.get("gate", ""))
        title = f"{GATE_NAMES.get(gate, gate.capitalize())} gate: {row.get('label', row.get('check', ''))}"
        out.append(Check(f"gate-{row.get('check', '')}", GATE_SECTION, title, status, _value(row), str(row.get("line") or ""), str(row.get("detail") or ""),
                         str(row.get("fix") or "") if status in (WARN, FAIL) else ""))
    return out


def stopped_gate(document: dict | None) -> dict | None:
    """Return the gate that stopped the run: the worst-graded row of the step it stopped at, a failed row first.

    Parameters
    ----------
    document : dict or None
        The gate document (``read_gates``).

    Returns
    -------
    dict or None
        The row; None when the run did not stop. A stop with no row of its step returns the first failed row anywhere, else an
        empty row naming only the step.
    """
    if not document or not document.get("stopped_at"):
        return None
    step = document["stopped_at"]
    rows = document.get("gates", [])

    def rank(row: dict) -> int:
        return ORDER[_GRADES.get(str(row.get("grade", "")).lower(), NOT_AVAILABLE)]

    own = sorted((r for r in rows if r.get("step") == step), key=rank)
    if own and rank(own[0]) == ORDER[FAIL]:
        return own[0]
    failed = [r for r in rows if rank(r) == ORDER[FAIL]]
    if failed:
        return failed[0]
    return own[0] if own else {"step": step}


def grade_chip(grade: str) -> str:
    """Return a gate's grade as the page's chip.

    Parameters
    ----------
    grade : str
        The runner's grade.

    Returns
    -------
    str
        The chip.
    """
    css = {"pass": "good", "warn": "warn", "fail": "bad"}.get(grade, "none")
    return f'<span class="chip {css}">{R.esc(grade.capitalize() if grade else "Not available")}</span>'


def gates_table(rows: list[dict]) -> str:
    """Return the table of every gate the run graded: the gate, the check, its grade and what was found, with the fix of a flagged one.

    Parameters
    ----------
    rows : list of dict
        The gate rows (``read_gates``).

    Returns
    -------
    str
        The table; empty without rows.
    """
    if not rows:
        return ""
    body = "".join(f'<tr><th>{R.esc(GATE_NAMES.get(str(g.get("gate")), str(g.get("gate"))))}</th><td>{R.esc(str(g.get("label", "")))}</td>'
                   f'<td>{grade_chip(str(g.get("grade", "")))}</td><td>{R.esc(str(g.get("detail", "")))}'
                   + (f'<small><b>Next step:</b> {R.esc(str(g.get("fix")))}</small>' if g.get("grade") in ("warn", "fail") and g.get("fix") else "") + "</td></tr>" for g in rows)
    return ('<div class="scroll"><table class="wrap"><thead><tr><th>Gate</th><th>Check</th><th>Result</th><th>Found</th></tr></thead>'
            f"<tbody>{body}</tbody></table></div>")
