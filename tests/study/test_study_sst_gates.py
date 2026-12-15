"""The runner's gates: a step's verdicts, the early stop, the steps that still run after it, and the per-step timing log."""

from __future__ import annotations

import csv
import json

import pytest

pytest.importorskip("stochastics")

from stochastics.study.setup import BasinSetup
from stochastics.study.sst_run import GATES_FILE, TIMINGS_FILE, GateVerdict, Step, plan, run_study
from stochastics.study.sst_study import SstStudy


def make_study(tmp_path) -> SstStudy:
    catalog = tmp_path / "study.catalog"
    catalog.write_bytes(b"blob")
    study = SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "basin.geojson", tmp_path / "domain.geojson",
                     tmp_path / "data", tmp_path / "out", catalog=catalog)
    study.out_dir.mkdir(parents=True, exist_ok=True)
    return study


def quiet(*_, **__):
    pass


def verdict(grade: str, gate: str = "threshold", check: str = "threshold-stable") -> GateVerdict:
    return GateVerdict(gate, check, "A stable threshold", grade, 1.0, "fail when none", "detail", "the fix", "")


def steps_with(ran: list[str], grade: str) -> list[Step]:
    def note(name, result=None):
        def run(study, progress):
            ran.append(name)
            return result
        return run

    return [Step("first", "materializing", note("first")),
            Step("gate", "validating", note("gate", [verdict(grade)])),
            Step("costly", "running", note("costly")),
            Step("report", "writing_results", note("report"), after_stop=True)]


def test_a_failed_gate_stops_the_run_and_only_after_stop_steps_still_run(tmp_path):
    # Arrange
    ran = []
    study = make_study(tmp_path)

    # Act
    outcomes = run_study(study, steps_with(ran, "fail"), emit=quiet)

    # Assert
    assert ran == ["first", "gate", "report"]
    assert [o.state for o in outcomes] == ["ran", "ran", "not run (threshold gate)", "ran"]
    gates = json.loads((study.out_dir / GATES_FILE).read_text("utf-8"))
    assert gates["stopped_at"] == "gate"
    assert gates["gates"][0] | {"step": "gate"} == gates["gates"][0]
    assert gates["gates"][0]["grade"] == "fail" and gates["gates"][0]["fix"] == "the fix"
    receipt = json.loads((study.out_dir / "run_receipt.json").read_text("utf-8"))
    assert receipt["ended"] == "stopped at the threshold gate"
    assert receipt["stopped_at"] == "gate" and receipt["gates"] == gates["gates"]


def test_a_warning_is_recorded_and_the_run_goes_on(tmp_path):
    ran = []
    study = make_study(tmp_path)
    outcomes = run_study(study, steps_with(ran, "warn"), emit=quiet)
    assert ran == ["first", "gate", "costly", "report"]
    assert all(o.state == "ran" for o in outcomes)
    gates = json.loads((study.out_dir / GATES_FILE).read_text("utf-8"))
    assert gates["stopped_at"] is None and gates["gates"][0]["grade"] == "warn"


def test_a_deferring_warning_reruns_its_step_next_time_and_a_plain_warning_does_not(tmp_path):
    # Arrange: one study whose gate step deferred its work (retry), one whose gate step only warned
    for name in ("deferred", "plain"):
        (tmp_path / name).mkdir()
    deferred, plain = make_study(tmp_path / "deferred"), make_study(tmp_path / "plain")
    retry = [GateVerdict("inputs", "chunks-fit", "Chunks fit", "warn", 1.0, "warn when short", "deferred", "free space", retry=True)]
    steps = [Step("first", "materializing", lambda s, p: None), Step("gate", "validating", lambda s, p: retry),
             Step("costly", "running", lambda s, p: None)]
    run_study(deferred, steps, emit=quiet)
    run_study(plain, steps_with([], "warn"), emit=quiet)

    # Act
    again = [o.state for o in plan(deferred, steps)]
    ran = []
    run_study(plain, steps_with(ran, "warn"), emit=quiet)

    # Assert: the deferred step and those after it run again; the plain warning stays current, and the retry flag is kept in the gates
    assert again == ["current", "to run", "to run"]
    assert ran == []
    assert json.loads((deferred.out_dir / GATES_FILE).read_text("utf-8"))["gates"][0]["retry"] is True
    assert "retry" not in json.loads((plain.out_dir / GATES_FILE).read_text("utf-8"))["gates"][0]


def test_a_step_whose_gate_failed_runs_again_so_a_fixed_cause_can_clear_it(tmp_path):
    # Arrange: the gate failed (a full disk, a missed fetch); the cause is fixed outside the study file, so no digest changes
    study = make_study(tmp_path)
    run_study(study, steps_with([], "fail"), emit=quiet)
    ran = []

    # Act
    outcomes = run_study(study, steps_with(ran, "pass"), emit=quiet)

    # Assert: the gate step reran and passed, and the run went on
    assert ran == ["gate", "costly", "report"]
    assert [o.state for o in outcomes] == ["current", "ran", "ran", "ran"]
    assert json.loads((study.out_dir / GATES_FILE).read_text("utf-8"))["stopped_at"] is None
    assert [o.state for o in plan(study, steps_with([], "pass"))] == ["current", "current", "current", "current"]


def test_steps_after_a_stop_keep_their_stamps(tmp_path):
    # Arrange: a full run stamps every step, then the gate turns to a fail
    study = make_study(tmp_path)
    run_study(study, steps_with([], "pass"), emit=quiet)
    costly_stamp = study.stamps / "costly.json"
    before = costly_stamp.read_text("utf-8")

    # Act
    ran = []
    failing = steps_with(ran, "fail")
    failing[1] = Step("gate", "validating", lambda s, p: [verdict("fail")], version=2)
    run_study(study, failing, emit=quiet)

    # Assert: the stopped step's stamp is untouched (a later pass of the gate decides whether it reruns)
    assert costly_stamp.read_text("utf-8") == before


def test_the_plan_reruns_a_step_whose_gate_failed_and_what_follows(tmp_path):
    study = make_study(tmp_path)
    run_study(study, steps_with([], "fail"), emit=quiet)
    states = [(o.name, o.state) for o in plan(study, steps_with([], "fail"))]
    assert states == [("first", "current"), ("gate", "to run"), ("costly", "to run"), ("report", "to run")]


def test_a_step_that_returns_something_else_is_refused(tmp_path):
    study = make_study(tmp_path)
    with pytest.raises(TypeError, match="GateVerdict"):
        run_study(study, [Step("bad", "running", lambda s, p: ["not a verdict"])], emit=quiet)


def test_an_unknown_grade_is_refused():
    with pytest.raises(ValueError, match="grade"):
        verdict("maybe")


def test_every_step_that_runs_writes_one_timing_row_with_its_peak_memory(tmp_path):
    # Arrange
    study = make_study(tmp_path)

    # Act
    run_study(study, steps_with([], "pass"), emit=quiet)
    run_study(study, steps_with([], "pass"), emit=quiet)

    # Assert: four rows from the first run; the second run found every step current and ran none
    with (study.out_dir / TIMINGS_FILE).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["stage"] for r in rows] == ["first", "gate", "costly", "report"]
    assert all(float(r["wall_seconds"]) >= 0.0 for r in rows)
    assert "peak_rss_gb" in rows[0]
