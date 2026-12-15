"""Storm totals far above their neighbours: the QA/QC rule that corrects them, or stops the run at the catalog gate.

The hourly isolation rule of ``sst_steps.qaqc`` looks only at hours of ``QaqcSettings.isolation_floor_in`` and more, so a cell that
rains a few inches an hour for days passes it: one AORC cell of a mountain storm held 87 in over 72 hours among neighbours of 6
to 11 in, deeper than the measure's 80 in bins. After the hourly repair the ``qaqc`` step lists a storm total of
``total_floor_in`` or more above ``total_ratio`` times its ``total_window_cells`` neighbours' median (the cell left out). This
rule acts on those at ``IsolatedTotalSettings.ratio`` times their median or more, or beside a dry median:

- ``correct`` (the default): each of the cell's hours takes its ``window_cells`` neighbours' hourly median, as the hourly rule
  corrects a value. Every changed cell-hour joins the QA/QC patch the later steps apply (``qaqc_patch.npz``, rule
  ``total_isolated``), the storm's corrected total replaces its row of ``storm_totals_qc.npy``, and the cell is listed in
  ``qaqc_totals.csv``, which the report shows.
- ``warn``: nothing is corrected, and the ``catalog`` gate fails, naming each cell, its total and its neighbours' median, so the
  run stops at the QA/QC step and not inside the measure.

Totals between ``total_ratio`` and the ratio keep their warning only: real orographic totals reach about four times their
neighbours. A study with no such total keeps its QA/QC outputs bit for bit. ``QaqcSettings.correct`` false identifies and
changes nothing, as for every rule.

The settings are the study file's ``qaqc`` keys ``total_isolated`` and ``total_correct_ratio`` (``split_settings``), read into
``SstStudy.isolated_totals``. They are kept out of ``QaqcSettings``, whose properties a POT record's stamp holds, and the QA/QC
and measure modules are left as they are, since a POT product's stamp holds their code: this module runs after ``qaqc.run``
(``run``) and turns the measure's bin overflow into a gate verdict (``run_measure``). The settings enter the ``qaqc`` step's
digest, the one product that reads them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS, Table, num, omit
from stochastics.study.sst_study import SstStudy

__all__ = ["RULES", "SETTING_KEYS", "TOTALS_TABLE", "IsolatedTotalSettings", "correct_cells", "isolated_cells", "run", "run_measure",
           "split_settings", "total_gate"]

RULES = ("correct", "warn")
"""What ``IsolatedTotalSettings.rule`` does with a storm total far above its neighbours."""

SETTING_KEYS = {"total_isolated": "rule", "total_correct_ratio": "ratio"}
"""The study file's ``qaqc`` keys of these settings, each to its ``IsolatedTotalSettings`` field."""

TOTALS_TABLE = "qaqc_totals.csv"
"""The table of the storm totals the rule corrected."""

_BINS_MESSAGE = re.compile(r"A depth (?:above|of) ([0-9.eE+-]+|inf|nan)(?: in)? exceeds the ([0-9.]+) in the bins hold")
"""The measure's refusals of a depth beyond its bins: ``measure.depth_bins`` writes the depth bare, its point tally with ``in``."""


@dataclass(frozen=True)
class IsolatedTotalSettings:
    """What the QA/QC step does with a storm total far above its neighbours.

    Parameters
    ----------
    rule : {"correct", "warn"}, optional
        ``correct`` gives each of the cell's hours its neighbours' hourly median; ``warn`` fails the ``catalog`` gate. Default
        ``correct``.
    ratio : float, optional
        The multiple of the neighbours' median at or above which a total is acted on. Default 5.

    Raises
    ------
    ValueError
        If the rule is unknown or the ratio is not a number above 1.
    """

    rule: str = "correct"
    ratio: float = 5.0

    def __post_init__(self) -> None:
        """Refuse an unknown rule and a ratio that is not a number above 1."""
        if self.rule not in RULES:
            raise ValueError(f"qaqc.total_isolated must be one of {list(RULES)}; got {self.rule!r}.")
        if isinstance(self.ratio, bool) or not isinstance(self.ratio, (int, float)) or not self.ratio > 1.0:
            raise ValueError(f"qaqc.total_correct_ratio must be a number above 1; got {self.ratio!r}.")


def split_settings(block: Any) -> tuple[Any, IsolatedTotalSettings]:
    """Return a study file's ``qaqc`` block without this rule's keys, and the rule's settings.

    Parameters
    ----------
    block : dict or None
        The ``qaqc`` block as the file states it.

    Returns
    -------
    tuple
        The block for ``QaqcSettings.from_dict`` (None when it held only this rule's keys), and the settings.

    Raises
    ------
    ValueError
        If a setting is refused (``IsolatedTotalSettings``).
    """
    if not isinstance(block, dict):
        return block, IsolatedTotalSettings()
    rest = {key: value for key, value in block.items() if key not in SETTING_KEYS}
    settings = IsolatedTotalSettings(**{SETTING_KEYS[key]: value for key, value in block.items() if key in SETTING_KEYS})
    return (rest if rest or not block else None), settings


def isolated_cells(total: np.ndarray, qaqc: Any) -> list[tuple[int, int, float, float]]:
    """Return a storm total field's cells at or above ``total_floor_in`` and above ``total_ratio`` times their neighbours' median.

    The cells the ``qaqc`` step lists as ``total_isolated``.

    Parameters
    ----------
    total : numpy.ndarray
        The storm's totals after the hourly repair, rows by columns, in.
    qaqc : QaqcSettings
        The floor, the ratio and the window.

    Returns
    -------
    list of tuple
        ``(row, column, total, neighbour median)`` of each such cell, in row-major order.
    """
    from stochastics.study.sst_steps.qaqc import neighbour_median

    rows, columns = np.nonzero(total >= qaqc.total_floor_in)
    if not rows.size:
        return []
    medians = neighbour_median(total, rows, columns, qaqc.total_window_cells)
    return [(r, c, float(total[r, c]), float(m)) for r, c, m in zip(rows.tolist(), columns.tolist(), medians.tolist(), strict=True)
            if total[r, c] > qaqc.total_ratio * m]


def correct_cells(block: np.ndarray, cells: list[tuple[int, int]], window: int) -> list[tuple[int, int, int, float, float]]:
    """Give each listed cell's hours, in place, their neighbours' hourly median; return each change.

    Each hour's medians are read before any listed cell of that hour is replaced, so the result does not depend on the cells'
    order (a spike next door still sits in the window, a median moves little for it). A neighbourhood with no finite value gives 0.

    Parameters
    ----------
    block : numpy.ndarray
        The storm's hourly-repaired block, steps by rows by columns, in; changed in place.
    cells : list of tuple
        The ``(row, column)`` cells.
    window : int
        The odd side of the hourly neighbourhood square (``QaqcSettings.window_cells``).

    Returns
    -------
    list of tuple
        ``(step, row, column, value before, value written)`` of each changed cell-hour.
    """
    from stochastics.study.sst_steps.qaqc import neighbour_median

    rows = np.array([r for r, _ in cells], dtype=np.int64)
    columns = np.array([c for _, c in cells], dtype=np.int64)
    changes = []
    for step in range(block.shape[0]):
        medians = neighbour_median(block[step], rows, columns, window)
        for r, c, median in zip(rows.tolist(), columns.tolist(), medians.tolist(), strict=True):
            value = float(median) if math.isfinite(median) else 0.0
            before = float(block[step, r, c])
            if before != value:
                block[step, r, c] = value
                changes.append((step, r, c, before, value))
    return changes


def _ratio(value: float, median: float) -> float:
    return math.inf if median <= 0.0 else value / median


def total_gate(cells: list[tuple], storms: Any, qaqc: Any, settings: IsolatedTotalSettings) -> list:
    """Return the failed ``catalog`` gate of the totals the ``warn`` rule leaves, naming each cell.

    Parameters
    ----------
    cells : list of tuple
        ``(storm, row, column, total, neighbour median)`` of each total at or above the ratio.
    storms : sequence
        The catalog's header entries, to date each storm.
    qaqc : QaqcSettings
        The floor and the window the verdict states.
    settings : IsolatedTotalSettings
        The ratio.

    Returns
    -------
    list of stochastics.study.sst_run.GateVerdict
        One ``fail``.
    """
    from stochastics.study.sst_run import GateVerdict

    worst = sorted(cells, key=lambda f: -_ratio(f[3], f[4]))
    shown = "; ".join(f"storm {j} ({storms[j].storm_date:%Y-%m-%d}) row {r}, column {c}: {value:.2f} in against a neighbour median "
                      f"of {median:.2f} in ({_ratio(value, median):.1f} times)" for j, r, c, value, median in worst[:5])
    more = f"; and {len(worst) - 5} more" if len(worst) > 5 else ""
    w = qaqc.total_window_cells
    return [GateVerdict("catalog", "total-isolated", "No storm total stands far above its neighbours", "fail",
                        round(min(_ratio(worst[0][3], worst[0][4]), 1e9), 3),
                        f"fail at {settings.ratio:g} times the {w} by {w} median, totals of {qaqc.total_floor_in:g} in and more "
                        "(qaqc.total_isolated warn)",
                        f"{len(worst)} storm totals stand far above their neighbours: {shown}{more}.",
                        "Check the cells by eye. Set qaqc.total_isolated correct to give each such cell's hours its neighbours' hourly "
                        "median (logged in qaqc_totals.csv and the patch), or raise qaqc.total_correct_ratio past a total confirmed as real.")]


def _depth_warning(stack: np.ndarray, storms: Any) -> list:
    """Return the ``catalog`` warning of a repaired total deeper than the measure's bins hold, before the measure starts."""
    from stochastics.study.sst_run import GateVerdict
    from stochastics.study.sst_steps.measure import BIN_IN, BINS

    limit = BINS * BIN_IN
    if not stack.size or stack.max() <= limit:
        return []
    j = int(np.argmax(stack.reshape(stack.shape[0], -1).max(axis=1)))
    return [GateVerdict("catalog", "depth-bins", "Every transposed depth fits the measure's bins", "warn", round(float(stack.max()), 3),
                        f"warn over {limit:g} in anywhere on the catalog's grid",
                        f"Storm {j} ({storms[j].storm_date:%Y-%m-%d}) holds a repaired total of {float(stack.max()):.2f} in at one cell; the "
                        "measure fails if such a depth reaches the basin at a valid placement.",
                        "Look for the cell in qaqc_rules.csv (total_isolated); if the total is real, the measure's bins need widening.")]


def _patch(study: SstStudy) -> dict[str, np.ndarray]:
    with np.load(study.work / "qaqc_patch.npz") as patch:
        return {key: patch[key].copy() for key in patch.files}


def _write_patch(study: SstStudy, patch: dict[str, np.ndarray]) -> None:
    """Write the QA/QC patch in the ``qaqc`` step's layout and types."""
    np.savez_compressed(study.work / "qaqc_patch.npz", storm=patch["storm"].astype(np.int32), step=patch["step"].astype(np.int16),
                        row=patch["row"].astype(np.int16), column=patch["column"].astype(np.int16), rule=patch["rule"],
                        found_in=patch["found_in"].astype(np.float32), written_in=patch["written_in"].astype(np.float32))


def _rules_row(study: SstStudy, settings: IsolatedTotalSettings, corrected: int) -> None:
    """Rewrite the ``total_isolated`` row of ``qaqc_rules.csv`` after a correction: severity ``error``, and the totals corrected."""
    path = study.tables / "qaqc_rules.csv"
    lines = path.read_text("utf-8").splitlines()
    for k, line in enumerate(lines):
        if line.startswith("total_isolated,"):
            parts = line.split(",")
            parts[1] = "error" if settings.rule == "correct" else "warning"
            parts[3] = str(corrected)
            lines[k] = ",".join(parts)
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def _storms_rows(study: SstStudy, patch: dict[str, np.ndarray], corrected: list[int], storms: Any) -> None:
    """Bring ``qaqc_storms.csv`` up to date for the corrected storms, from the final patch as the ``qaqc`` step counts it: errors the
    cell-hours of an error rule or whose value was changed, warnings the others, the deepest value found at them and the deepest
    value written; the table stays deepest first."""
    import csv

    path = study.tables / "qaqc_storms.csv"
    lines = path.read_text("utf-8").splitlines()
    head = [line for line in lines if line.startswith("#")]
    rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
    by_storm = {int(row["storm"]): row for row in rows}
    for j in corrected:
        mine = patch["storm"] == j
        rule, found, written = patch["rule"][mine], patch["found_in"][mine], patch["written_in"][mine]
        error = (rule != "high_supported") | (written != found)
        by_storm[j] = {"storm": str(j), "storm_date": storms[j].storm_date.strftime("%Y-%m-%d"), "errors": str(int(error.sum())),
                       "warnings": str(int((~error).sum())), "largest_found_in": num(round(float(found.max()), 2)),
                       "largest_after_in": num(round(float(written.max()), 2))}
    columns = ["storm", "storm_date", "errors", "warnings", "largest_found_in", "largest_after_in"]
    ordered = sorted(by_storm.values(), key=lambda row: -float(row["largest_found_in"]))
    body = [",".join(columns)] + [",".join(str(row[name]) for name in columns) for row in ordered]
    path.write_bytes(("\n".join(head + body) + "\n").encode("utf-8"))


def _write_totals(study: SstStudy, corrections: list[tuple], storms: Any, qaqc: Any, settings: IsolatedTotalSettings) -> None:
    """Write ``qaqc_totals.csv``, each total the rule corrected; remove it when none was."""
    if not corrections:
        omit(study.tables, TOTALS_TABLE)
        return
    from stochastics.study.sst_steps.qaqc import SCRIPT

    w = qaqc.total_window_cells
    table = Table(TOTALS_TABLE, ["storm", "storm_date", "row", "column", "found_in", "written_in", "neighbour_median_in", "ratio"], [
        f"generator: {SCRIPT}",
        f"rule total_isolated correct: a storm total of {qaqc.total_floor_in:g} in or more at {settings.ratio:g} times or more its {w} by "
        f"{w} neighbours' median (the cell left out) after the hourly repair; each of its hours took its {qaqc.window_cells} by "
        f"{qaqc.window_cells} neighbours' hourly median (the cell-hours are in qaqc_patch.npz, rule total_isolated)"])
    for j, r, c, value, written, median in corrections:
        table.add(storm=j, storm_date=storms[j].storm_date.strftime("%Y-%m-%d"), row=r, column=c, found_in=num(round(value, 3)),
                  written_in=num(round(written, 3)), neighbour_median_in=num(round(median, 3)),
                  ratio=num(round(value / median, 2)) if median > 0 else "inf")
    table.write(study.tables)


def run(study: SstStudy, progress=NO_PROGRESS) -> list | None:
    """Run the ``qaqc`` step: ``qaqc.run``, then the isolated-total rule on its repaired totals.

    Parameters
    ----------
    study : SstStudy
        The study; its ``qaqc`` and ``isolated_totals`` settings.
    progress : Progress, optional
        Counts the storms of the QA/QC pass.

    Returns
    -------
    list of stochastics.study.sst_run.GateVerdict or None
        The ``total-isolated`` failure under ``warn``, and the ``depth-bins`` warning when a repaired total still exceeds the
        measure's bins; None when neither applies.
    """
    from stochastics.study.sst_steps import qaqc as qaqc_step
    from stochastics.study.sst_steps.common import catalog_blocks
    from stochastics.study.sst_steps.measure import STORM_WINDOWS, critical_steps, load_grid, qaqc_patches, window_totals

    verdicts = list(qaqc_step.run(study, progress) or [])
    qaqc = study.qaqc or qaqc_step.QaqcSettings()
    settings = study.isolated_totals or IsolatedTotalSettings()
    header, _grid = load_grid(study)
    storms = header.storms
    stack = np.load(study.totals_qc)
    acting = {}
    for j in range(stack.shape[0]):
        cells = [(r, c, value, median) for r, c, value, median in isolated_cells(stack[j], qaqc) if value >= settings.ratio * median]
        if cells:
            acting[j] = cells
    corrections = []
    if acting and settings.rule == "warn" and qaqc.correct:  # QaqcSettings.correct false identifies only, as for every rule
        verdicts += total_gate([(j, *cell) for j, cells in acting.items() for cell in cells], storms, qaqc, settings)
    elif acting and settings.rule == "correct" and qaqc.correct:
        steps = critical_steps(storms, study.recipe.critical_duration_hours)
        windows = np.load(study.work / STORM_WINDOWS) if steps is not None else None
        patches = qaqc_patches(study)
        patch = _patch(study)
        keys = {(int(s), int(t), int(r), int(c)): k for k, (s, t, r, c) in
                enumerate(zip(patch["storm"], patch["step"], patch["row"], patch["column"], strict=True))}
        added: dict[str, list] = {name: [] for name in patch}
        for j, _storm, block in catalog_blocks(study.catalog):
            if j not in acting:
                continue
            repaired = np.array(block, dtype=np.float32, copy=True)
            if j in patches:
                step, row, column, value = patches[j]
                repaired[step, row, column] = value
            changes = correct_cells(repaired, [(r, c) for r, c, _, _ in acting[j]], qaqc.window_cells)
            for t, r, c, _before, value in changes:
                key = (j, t, r, c)
                if key in keys:
                    patch["written_in"][keys[key]] = value
                else:
                    for name, item in (("storm", j), ("step", t), ("row", r), ("column", c), ("rule", "total_isolated"),
                                       ("found_in", float(block[t, r, c])), ("written_in", value)):
                        added[name].append(item)
            total = repaired.sum(axis=0, dtype=np.float64) if windows is None else window_totals(repaired, steps)[windows[j]]
            corrections += [(j, r, c, value, float(total[r, c]), median) for r, c, value, median in acting[j]]
            stack[j] = total
        if added["storm"]:
            patch = {name: np.concatenate([patch[name], np.asarray(added[name], dtype=None if name == "rule" else patch[name].dtype)])
                     for name in patch}
        _write_patch(study, patch)
        _storms_rows(study, patch, sorted(acting), storms)
        np.save(study.work / "storm_totals_qc.tmp.npy", stack)
        (study.work / "storm_totals_qc.tmp.npy").replace(study.totals_qc)
    if corrections:  # a study with nothing corrected keeps the table the qaqc step wrote, bit for bit
        _rules_row(study, settings, len(corrections))
    _write_totals(study, corrections, storms, qaqc, settings)
    verdicts += _depth_warning(stack, storms)
    return verdicts or None


def run_measure(study: SstStudy, progress) -> list | None:
    """Run the ``measure`` step, its refusal of a depth beyond its bins turned into a failed ``catalog`` gate.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        The measure's progress.

    Returns
    -------
    list of stochastics.study.sst_run.GateVerdict or None
        One ``depth-bins`` failure naming the depth and the remedy, or None.

    Raises
    ------
    ValueError
        Any other refusal of the measure.
    """
    from stochastics.study.sst_run import GateVerdict
    from stochastics.study.sst_steps import measure

    try:
        measure.run(study, progress)
    except ValueError as error:
        found = _BINS_MESSAGE.search(str(error))
        if found is None:
            raise
        depth, limit = float(found.group(1)), float(found.group(2))
        return [GateVerdict("catalog", "depth-bins", "Every transposed depth fits the measure's bins", "fail", round(depth, 3),
                            f"fail over {limit:g} in",
                            f"The measure found a transposed cell depth of {depth:.2f} in, as it measures it (on the normal grid's scale "
                            "where the measure normalizes).",
                            "A depth this deep is most often a spike the QA/QC rules left: look for it in qaqc_rules.csv and "
                            "qaqc_totals.csv, and set qaqc.total_isolated correct or lower qaqc.total_correct_ratio; correct the storm in "
                            "the catalog if it is not a spike.")]
    return None
