"""The page of a storm-transposition run that a gate stopped: why it stopped, what to do, and every diagnostic made before the stop.

The Stochastics runner grades gates as it goes (``recipes.sst_gates``) and stops at the first that fails, before the work that could not
succeed. Its report step still runs and draws this page in place of the Nonparametric SST Report: a red banner naming the gate, the failed
check with what was found and what to do, every gate the run graded, the catalog's selection where it got that far, the POT threshold
diagnostics (``recipes.pot_panels``) where the threshold step wrote them, and the basin and domain map when the caller passes one. It reads
only the output folder's files, and a table that was never written is simply left out.
"""

from __future__ import annotations

import json
from pathlib import Path

from stochastics.study.setup import BasinSetup

from stochastics.study.report import charts as R
from stochastics.study.report import page as P
from stochastics.study.report import pot_panels as U
from stochastics.study.report import tables as T
from stochastics.study.report.sst_gates import GATE_NAMES, gates_table, read_gates, stopped_gate

__all__ = ["STYLE", "build_early_exit"]

STYLE = P.STYLE + U.PANEL_STYLE
"""The page's style: the shared report style and the threshold panels'."""


def _rows(folder: Path, name: str) -> list[dict]:
    """Return a table's rows, none when the file was never written."""
    path = folder / f"{name}.csv"
    return T.read_table(path).rows if path.exists() else []


def _json(path: Path) -> dict:
    """Return a JSON document, empty when absent."""
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def _again(fix: str) -> str:
    """Return the reminder to run the study again, unless the fix already says to."""
    return "" if "rerun" in fix.lower() or "run again" in fix.lower() else " Then run the study again."


def build_early_exit(out_dir: str | Path, setup: BasinSetup, *, map_html: str = "", head: str = "") -> str:
    """Return the page of a stopped run.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        The study's output folder: ``gates.json`` (or ``run_receipt.json``) and the tables under ``rainfall``.
    setup : BasinSetup
        The basin's facts.
    map_html : str, optional
        The basin and domain map's markup (``basin_map.basin_map_svg``). Default none.
    head : str, optional
        Markup added to the page's head, for what a host needs.

    Returns
    -------
    str
        A complete HTML page.

    Raises
    ------
    ValueError
        If the folder holds no stopped run.
    """
    folder = Path(out_dir)
    document = read_gates(folder)
    stop = stopped_gate(document)
    if stop is None:
        raise ValueError(f"{folder} holds no run that a gate stopped; draw the Nonparametric SST Report instead.")
    tables = folder / "rainfall"
    gate = GATE_NAMES.get(str(stop.get("gate", "")), str(stop.get("gate", "")).capitalize() or "A")
    headline = f"Stopped at the {gate.lower()} gate"
    label = stop.get("label")
    word = "Failed check" if str(stop.get("grade", "")).lower() == "fail" else "Check"
    detail = (f"{word}: {label}. " if label else "A gate stopped the run. ") + f"Nothing after the {stop.get('step', document['stopped_at'])} step was run."
    parts = [R.banner("red", headline, detail), f'<p class="eyebrow">{R.esc(setup.basin)}</p><h1>Nonparametric SST Report</h1>',
             f'<p class="lede">This run stopped before the work that depends on the {gate.lower()} gate, so no frequency curves were drawn. '
             "A gate is a check the runner makes before a step whose result could not be trusted without it. Fix what the gate found and run "
             "the study again; every step that finished is reused.</p>"]
    if stop.get("detail") or stop.get("fix"):
        parts.append('<section class="card"><h2>What the gate found</h2>'
                     + (f"<p><strong>What is wrong.</strong> {R.esc(str(stop['detail']))}</p>" if stop.get("detail") else "")
                     + (f"<p><strong>Next step.</strong> {R.esc(str(stop['fix']))}{_again(str(stop['fix']))}</p>" if stop.get("fix") else "")
                     + (f'<p class="note">The gate\'s rule: {R.esc(str(stop["line"]))}.</p>' if stop.get("line") else "") + "</section>")
    parts.append("<h2>Every gate of the run</h2>" + gates_table(document.get("gates", [])))
    selection = _json(tables / "catalog_selection.json")
    if selection:
        parts.append("<h2>Catalog selection</h2>" + U.table(["Setting", "Value"], [[R.esc(str(k).replace("_", " ")), R.esc(str(v))] for k, v in selection.items()]))
    threshold = _rows(tables, "pot_threshold")
    if threshold:
        reason = _json(tables / "pot_threshold_choice.json").get("reason")
        parts.append("<h2>Threshold diagnostics</h2><p>The threshold is the lowest line whose GPD shape and modified scale sit inside the 90 % bands of "
                     "every higher line, with the block score test's p at least 0.05." + (f" {R.esc(str(reason))}" if reason else "") + "</p>"
                     + U.threshold_panels(threshold) + U.poisson_table(_rows(tables, "pot_sites")))
    ladder = _rows(tables, "gpa_ladder")
    if ladder:
        parts.append("<h2>Completeness</h2>" + U.ladder_table(ladder, {"catalog": "This catalog"}))
    if map_html:
        parts.append("<h2>Basin and domain</h2>" + map_html)
    parts.append('<p class="note">Drawn by the Nonparametric SST recipe from the files a stopped run left.</p>')
    return P.document(f"{setup.short_name} Nonparametric SST, stopped", STYLE, "".join(parts), head=head)
