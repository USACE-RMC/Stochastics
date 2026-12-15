"""The runner's gates on the page: read from the output folder, graded as the runner graded them, and the gate that stopped a run."""

from __future__ import annotations

import json

from stochastics.study.report.checks import FAIL, NOT_AVAILABLE, PASS, WARN
from stochastics.study.report.sst_gates import gate_checks, read_gates, stopped_gate


def row(gate, check, grade, step, value=1.0):
    return {"gate": gate, "check": check, "label": f"{check} label", "grade": grade, "value": value, "line": "fail under 1",
            "detail": f"{check} detail", "fix": f"{check} fix", "step": step}


def test_the_gates_file_is_read_and_the_receipt_stands_in_for_it(tmp_path):
    rows = [row("inputs", "domain-contains-basin", "pass", "archive_geometry")]
    (tmp_path / "run_receipt.json").write_text(json.dumps({"stopped_at": None, "gates": rows}), "utf-8")
    assert read_gates(tmp_path) == {"stopped_at": None, "gates": rows}
    (tmp_path / "gates.json").write_text(json.dumps({"stopped_at": "pot_threshold", "gates": rows}), "utf-8")
    assert read_gates(tmp_path)["stopped_at"] == "pot_threshold"
    assert read_gates(tmp_path / "missing") is None


def test_each_row_becomes_a_check_graded_as_the_runner_graded_it():
    checks = gate_checks({"stopped_at": None, "gates": [row("inputs", "aorc-chunks", "pass", "archive_fetch", 0.0),
                                                       row("threshold", "poisson-counts", "warn", "pot_threshold", 0.2),
                                                       row("catalog", "ladder-reach", "fail", "pot_catalog", 1.0),
                                                       row("threshold", "score-test", "not available", "pot_threshold", None)]})
    assert [(c.key, c.status) for c in checks] == [("gate-aorc-chunks", PASS), ("gate-poisson-counts", WARN), ("gate-ladder-reach", FAIL),
                                                   ("gate-score-test", NOT_AVAILABLE)]
    assert checks[1].title == "Threshold gate: poisson-counts label"
    assert checks[0].fix == "" and checks[1].fix == "poisson-counts fix"
    assert gate_checks(None) == []


def test_the_stopping_gate_is_the_failed_row_of_the_step_the_run_stopped_at():
    document = {"stopped_at": "pot_threshold", "gates": [row("inputs", "aorc-chunks", "pass", "archive_fetch"),
                                                         row("threshold", "poisson-counts", "warn", "pot_threshold"),
                                                         row("threshold", "threshold-stable", "fail", "pot_threshold")]}
    assert stopped_gate(document)["check"] == "threshold-stable"
    assert stopped_gate({"stopped_at": None, "gates": []}) is None
