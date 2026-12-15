"""The page of a run a gate stopped: the stopping gate first, every gate, and the diagnostics the run made before it stopped."""

from __future__ import annotations

import json

import pytest
from stochastics.study.setup import BasinSetup

from stochastics.study.report.early_exit import build_early_exit

SETUP = BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45)


def write_run(folder, stopped_at="pot_threshold", threshold=True):
    gates = [{"gate": "inputs", "check": "domain-contains-basin", "label": "The transposition domain contains the basin", "grade": "pass", "value": 0.0,
              "line": "fail over 0.1 %", "detail": "0.00 % lies outside.", "fix": "Enlarge the domain.", "step": "archive_geometry"},
             {"gate": "threshold", "check": "threshold-stable", "label": "A threshold whose GPD is stable", "grade": "fail", "value": None,
              "line": "fail when no line is stable", "detail": "There is no stable line.", "fix": "State a threshold.", "step": "pot_threshold"}]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "gates.json").write_text(json.dumps({"stopped_at": stopped_at, "gates": gates}), "utf-8")
    tables = folder / "rainfall"
    tables.mkdir(exist_ok=True)
    if threshold:
        (tables / "pot_threshold.csv").write_text("u_in,p,rate,xi,xi_lo,xi_hi,scale_star,scale_star_lo,scale_star_hi\n"
                                                  "1.0,0.01,10,0.0,-0.05,0.05,1.0,0.9,1.1\n1.5,0.02,5,0.2,0.1,0.3,0.7,0.6,0.8\n2.0,,2,0.4,0.3,0.5,0.4,0.3,0.5\n", "utf-8")
        (tables / "pot_sites.csv").write_text("line_in,sites,dispersion,share_rejecting,arrival_ratio,arrival_share_rejecting\n1.0,100,1.2,0.2,0.9,0.0\n", "utf-8")
        (tables / "pot_threshold_choice.json").write_text(json.dumps({"u_in": None, "reason": "No line is stable.", "rate_at_u": None, "flags": []}), "utf-8")
    return folder


def test_the_stopping_gate_leads_with_its_finding_and_fix(tmp_path):
    page = build_early_exit(write_run(tmp_path / "out"), SETUP)
    assert page.startswith("<!doctype html>")
    assert "Stopped at the threshold gate" in page and "Nothing after the pot_threshold step was run." in page
    assert "There is no stable line." in page and "State a threshold." in page
    assert page.index("What the gate found") < page.index("Every gate of the run")


def test_every_gate_and_the_threshold_diagnostics_made_before_the_stop_are_drawn(tmp_path):
    page = build_early_exit(write_run(tmp_path / "out"), SETUP)
    assert page.count('<span class="chip ') == 2 and "Inputs" in page
    assert "Threshold diagnostics" in page and "No line is stable." in page and "Block score test p against threshold" in page


def test_tables_that_were_never_written_are_left_out(tmp_path):
    page = build_early_exit(write_run(tmp_path / "out", "archive_geometry", threshold=False), SETUP)
    assert "Threshold diagnostics" not in page and "Completeness" not in page and "Catalog selection" not in page


def test_a_run_that_did_not_stop_is_refused(tmp_path):
    folder = write_run(tmp_path / "out", stopped_at=None)
    with pytest.raises(ValueError, match="no run that a gate stopped"):
        build_early_exit(folder, SETUP)


def test_the_stopping_gate_says_what_is_wrong_then_the_next_step(tmp_path):
    page = build_early_exit(write_run(tmp_path / "out"), SETUP)
    assert "<strong>What is wrong.</strong> There is no stable line." in page
    assert "<strong>Next step.</strong> State a threshold. Then run the study again." in page
    assert page.index("What is wrong.") < page.index("Next step.")
    assert "Failed check: " in page.split("<h1>")[0]
