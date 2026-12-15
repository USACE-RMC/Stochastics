"""The ordered run of a storm-transposition study: its steps, stamps, progress and study file, on fake steps."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytest.importorskip("stochastics")


from stochastics.study.setup import BasinSetup
from stochastics.study.sst import SstRecipe
from stochastics.study.sst_run import STAGES, Cancelled, Progress, Step, plan, run_study
from stochastics.study.sst_study import SstStudy


def make_study(tmp_path, **options) -> SstStudy:
    catalog = tmp_path / "study.catalog"
    catalog.write_bytes(b"blob")
    return SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "basin.geojson", tmp_path / "domain.geojson", tmp_path / "data", tmp_path / "out",
                    catalog=catalog, **options)


def make_steps(ran: list[str], input_file=None) -> list[Step]:
    def run(name):
        return lambda study, progress: ran.append(name)

    return [Step("first", "materializing", run("first")),
            Step("second", "running", run("second"), reads=lambda study: [input_file] if input_file else []),
            Step("third", "writing_results", run("third"))]


class Emitted:
    def __init__(self):
        self.calls = []

    def __call__(self, stage, progress=None, *, detail_stage=None, detail_progress=None):
        self.calls.append((stage, progress, detail_stage, detail_progress))


def prepare(study: SstStudy) -> SstStudy:
    study.out_dir.mkdir(parents=True, exist_ok=True)
    return study


def quiet(*_, **__):
    pass


def test_the_steps_run_in_order_and_a_second_run_finds_them_current(tmp_path):
    # Arrange
    ran = []
    study = prepare(make_study(tmp_path))

    # Act
    first = run_study(study, make_steps(ran), emit=quiet)
    second = run_study(study, make_steps(ran), emit=quiet)

    # Assert
    assert ran == ["first", "second", "third"]
    assert [o.state for o in first] == ["ran"] * 3
    assert [o.state for o in second] == ["current"] * 3


def test_a_skipped_step_gives_its_reason_counts_in_the_total_and_stays_unstamped(tmp_path):
    # Arrange
    ran = []
    study = prepare(make_study(tmp_path))
    steps = make_steps(ran)
    steps[1] = Step("second", "running", lambda s, p: ran.append("second"), skip=lambda s: "nothing to do")
    emitted = Emitted()

    # Act
    outcomes = run_study(study, steps, emit=emitted)

    # Assert
    assert ran == ["first", "third"]
    assert (outcomes[1].state, outcomes[1].reason) == ("skipped", "nothing to do")
    assert emitted.calls[-1][1] == {"completed": 3, "total": 3}
    assert not (study.stamps / "second.json").exists()


def test_a_stopped_run_resumes_after_its_last_finished_step(tmp_path):
    # Arrange
    ran = []
    study = prepare(make_study(tmp_path))
    steps = make_steps(ran)

    def fail(_study, _progress):
        raise RuntimeError("stopped")

    broken = [steps[0], Step("second", "running", fail), steps[2]]
    with pytest.raises(RuntimeError, match="stopped"):
        run_study(study, broken, emit=quiet)
    ran.clear()

    # Act
    outcomes = run_study(study, steps, emit=quiet)

    # Assert
    assert ran == ["second", "third"]
    assert [o.state for o in outcomes] == ["current", "ran", "ran"]


def test_an_input_change_reruns_its_step_and_those_after_it(tmp_path):
    # Arrange
    ran = []
    study = prepare(make_study(tmp_path))
    source = tmp_path / "input.txt"
    source.write_text("one", "utf-8")
    run_study(study, make_steps(ran, source), emit=quiet)
    ran.clear()
    source.write_text("a longer value", "utf-8")

    # Act
    outcomes = run_study(study, make_steps(ran, source), emit=quiet)

    # Assert
    assert ran == ["second", "third"]
    assert [o.state for o in outcomes] == ["current", "ran", "ran"]


def test_a_settings_change_reruns_its_step_and_those_after_it(tmp_path):
    # Arrange
    ran = []
    study = prepare(make_study(tmp_path))
    steps = make_steps(ran)
    run_study(study, steps, emit=quiet)
    ran.clear()
    changed = [steps[0], Step("second", "running", lambda s, p: ran.append("second"), settings=lambda s: {"rate": 2}), steps[2]]

    # Act
    run_study(study, changed, emit=quiet)

    # Assert
    assert ran == ["second", "third"]


def test_the_plan_says_what_a_run_would_do_and_changes_nothing(tmp_path):
    # Arrange
    ran = []
    study = make_study(tmp_path)
    steps = make_steps(ran)

    # Act
    outcomes = plan(study, steps, only=["second"])

    # Assert
    assert [o.state for o in outcomes] == ["not chosen", "to run", "not chosen"]
    assert ran == [] and not study.stamps.exists()


def test_a_cancel_file_stops_the_run_and_the_finished_steps_stay_stamped(tmp_path):
    # Arrange
    ran = []
    study = prepare(make_study(tmp_path))
    cancel = tmp_path / "cancel"

    def run_then_cancel(_study, progress):
        ran.append("second")
        cancel.write_text("stop", "utf-8")
        progress.count(1, 2)

    steps = make_steps(ran)
    steps[1] = Step("second", "running", run_then_cancel)

    # Act / Assert
    with pytest.raises(Cancelled):
        run_study(study, steps, emit=quiet, cancel=cancel)
    assert (study.stamps / "first.json").exists() and not (study.stamps / "second.json").exists()


def test_emit_never_goes_backward_and_reports_only_allowed_stages(tmp_path):
    # Arrange
    study = prepare(make_study(tmp_path))
    emitted = Emitted()

    def counting(_study, progress):
        for done in range(1, 6):
            progress.count(done, 5)

    steps = [Step("first", "materializing", counting), Step("second", "running", counting)]

    # Act
    run_study(study, steps, emit=emitted)

    # Assert
    overall = [c[1]["completed"] for c in emitted.calls if c[1]]
    assert overall == sorted(overall) and overall[-1] == 2
    assert {c[0] for c in emitted.calls} <= set(STAGES)
    for name in ("first", "second"):
        counts = [c[3]["completed"] for c in emitted.calls if c[2] == name and c[3]]
        assert counts == sorted(counts) and counts[-1] == 5


def test_a_stretch_of_a_step_counts_on_the_steps_own_total():
    # Arrange
    from stochastics.study.sst_steps.common import Offset

    emitted = Emitted()
    progress = Progress(emitted, 1)
    offset = Offset(progress, 10, 20)

    # Act
    offset.count(10, 10)

    # Assert
    assert emitted.calls[-1][3] == {"completed": 20, "total": 20}


def test_an_unknown_step_is_refused(tmp_path):
    # Arrange
    study = make_study(tmp_path)

    # Act / Assert
    with pytest.raises(ValueError, match="Unknown steps"):
        run_study(study, make_steps([]), emit=quiet, only=["nothing"])


def write_file(tmp_path, **keys):
    document = {"name": "test", "basin": {"basin": "Test Basin", "short_name": "Test", "record": "AORC", "record_period": "1980-2024", "record_years": 45},
                "watershed": "basin.geojson", "domain": "domain.geojson", "data_dir": "data", "out_dir": "out", "stormhub": "storms"} | keys
    path = tmp_path / "study.json"
    path.write_text(json.dumps(document), "utf-8")
    return path


def test_a_study_file_resolves_its_paths_against_itself_and_expands_variables(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.setenv("TEST_DATA_ROOT", str(tmp_path / "elsewhere"))
    path = write_file(tmp_path, data_dir="${TEST_DATA_ROOT}/data", anchors_t=[2, 5], recipe={"erl": 60.0})

    # Act
    study = SstStudy.from_file(path)

    # Assert
    assert study.watershed == (tmp_path / "basin.geojson").resolve()
    assert study.data_dir == (tmp_path / "elsewhere" / "data").resolve()
    assert study.anchors_t == (2, 5) and study.recipe.erl == 60.0
    assert study.basin_only and study.catalog.name == "test.catalog"


def test_a_study_file_reads_named_anchor_sets_as_return_periods(tmp_path):
    # Arrange
    path = write_file(tmp_path, anchor_sets={"frequent": [1.25, 2, 5, 10], "T 10": [10]})

    # Act
    study = SstStudy.from_file(path)

    # Assert
    assert study.anchor_sets == {"frequent": (1.25, 2.0, 5.0, 10.0), "T 10": (10.0,)}
    assert study.anchors_t == (2.0, 5.0, 10.0)


@pytest.mark.parametrize(("keys", "message"), [
    ({"anchors_t": []}, "anchors_t"),
    ({"anchors_t": [2, 2, 5]}, "anchors_t"),
    ({"anchor_sets": {"low": [1.0, 2]}}, "low"),
    ({"anchor_sets": {"none": []}}, "none"),
    ({"diagnostic_anchors_t": [0.5]}, "diagnostic_anchors_t"),
    ({"anchor_sets": {"calibration": [2, 5]}}, "calibration"),
])
def test_a_study_file_refuses_an_anchor_list_that_cannot_calibrate_a_rate(tmp_path, keys, message):
    with pytest.raises(ValueError, match=message):
        SstStudy.from_file(write_file(tmp_path, **keys))


def test_a_study_may_show_no_diagnostic_anchor(tmp_path):
    assert SstStudy.from_file(write_file(tmp_path, diagnostic_anchors_t=[])).diagnostic_anchors_t == ()


def test_anchor_sets_enter_the_tables_digest_only_when_a_study_has_some(tmp_path):
    # Arrange
    from stochastics.study.sst_steps import STEPS

    step = next(s for s in STEPS if s.name == "tables")
    plain = SstStudy.from_file(write_file(tmp_path))
    tested = SstStudy.from_file(write_file(tmp_path, anchor_sets={"T 1.25": [1.25]}))

    # Act / Assert
    assert "anchor_sets" not in step.settings(plain)
    assert step.settings(tested)["anchor_sets"] == {"T 1.25": (1.25,)}
    assert {k: v for k, v in step.settings(tested).items() if k != "anchor_sets"} == step.settings(plain)


def test_a_study_file_refuses_an_unknown_key(tmp_path):
    with pytest.raises(ValueError, match="sub_basins"):
        SstStudy.from_file(write_file(tmp_path, sub_basins="x"))


def test_a_study_with_no_catalog_and_no_source_is_refused(tmp_path):
    # Arrange
    document = json.loads(write_file(tmp_path).read_text("utf-8"))
    del document["stormhub"]
    path = tmp_path / "bare.json"
    path.write_text(json.dumps(document), "utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="no stormhub folder"):
        SstStudy.from_file(path)


def test_the_recipe_refuses_an_erl_that_is_neither_computed_nor_a_positive_number():
    with pytest.raises(ValueError, match="erl"):
        SstRecipe(erl=-3.0)
    with pytest.raises(ValueError, match="erl"):
        SstRecipe(erl="estimated")


def step_names():
    from stochastics.study.sst_steps import STEPS

    return [s.name for s in STEPS]


def test_the_recipe_steps_keep_their_order():
    assert step_names() == ["catalog", "archive_geometry", "archive_fetch", "sampling_map", "archive_stats", "archive_rank", "archive_catalog", "domain",
                            "geometry", "aorc_stack", "normal_grid", "pot_record", "pot_threshold", "pot_catalog", "totals", "qaqc", "record", "measure", "erl",
                            "tables", "atlas14", "gage_reference", "temperature_record", "meteorology", "normalized_catalog", "arf_nureg",
                            "parametric", "report"]


def test_every_recipe_step_reports_an_allowed_stage_in_order():
    # Arrange
    from stochastics.study.sst_steps import STEPS

    # Act
    order = [STAGES.index(s.stage) for s in STEPS]

    # Assert
    assert order == sorted(order)


def test_the_steps_package_loads_no_heavy_library():
    # Arrange
    code = ("import sys, stochastics.study.sst_steps as S\n"
            "assert len(S.STEPS) == 28\n"
            "print(sorted(m for m in ('scipy', 'rasterio', 'netCDF4', 'numba', 'stochastics.gridded', 'pythonnet', 'clr') if m in sys.modules))")

    # Act
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    # Assert
    assert result.stdout.strip() == "[]"


def test_a_stated_erl_skips_its_step_with_the_reason(tmp_path):
    # Arrange
    from stochastics.study.sst_steps import STEPS

    study = make_study(tmp_path, recipe=SstRecipe(uncertainty={"method": "annual-beta", "erl": 60}))
    rate = make_study(tmp_path, recipe=SstRecipe(erl=60))
    step = next(s for s in STEPS if s.name == "erl")

    # Act / Assert: a stated record length still runs the step when the storm-rate interval reads its overlap curve.
    assert "60 years" in step.skip(study)
    assert step.skip(rate) is None
    assert step.skip(make_study(tmp_path)) is None


def test_supplied_inputs_and_absent_atlas14_skip_their_steps(tmp_path):
    # Arrange
    from stochastics.study.sst_steps import STEPS

    study = make_study(tmp_path, record_supplied=True, geometry_supplied=True)
    steps = {s.name: s for s in STEPS}

    # Act / Assert
    assert steps["record"].skip(study) and steps["geometry"].skip(study) and steps["catalog"].skip(study)
    assert steps["atlas14"].skip(study) == "the study has no Atlas 14 file"
    assert steps["record"].skip(make_study(tmp_path)) is None


def test_the_measures_of_a_study_keep_the_order_the_seeded_tables_read(tmp_path, monkeypatch):
    # Arrange
    from stochastics.study.sst_steps import measure

    study = make_study(tmp_path)
    study.normals.mkdir(parents=True)
    for grid in ("aorc-2", "aorc-10", "aorc-mean"):
        (study.normals / f"{grid}.npz").write_bytes(b"")
    monkeypatch.setattr(measure, "resolved_grid", lambda _: "atlas14-100")

    # Act
    variants = measure.measure_variants(study)

    # Assert
    assert variants == ["source", "atlas14-100", "source-qc", "atlas14-100-qc", "aorc-2-qc", "aorc-2-odd-qc", "aorc-2-even-qc", "aorc-10-qc", "aorc-10-odd-qc",
                        "aorc-10-even-qc", "aorc-mean-qc", "aorc-mean-odd-qc",
                        "aorc-mean-even-qc", "atlas14-100-qc-l10"]


def test_a_measures_name_gives_its_grid_totals_and_rate():
    # Arrange
    from stochastics.study.sst_steps.measure import variant_parts

    # Act / Assert
    assert variant_parts("source") == ("source", False, None)
    assert variant_parts("aorc-2-odd-qc") == ("aorc-2-odd", True, None)
    assert variant_parts("atlas14-100-qc-l10") == ("atlas14-100", True, 10.0)


def test_a_study_file_without_its_basin_is_refused_as_a_missing_key(tmp_path):
    # Arrange
    document = json.loads(write_file(tmp_path).read_text("utf-8"))
    del document["basin"]
    path = tmp_path / "bare.json"
    path.write_text(json.dumps(document), "utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="basin"):
        SstStudy.from_file(path)


def test_a_study_file_path_naming_an_unset_variable_is_refused(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.delenv("TEST_UNSET_STUDY_ROOT", raising=False)

    # Act / Assert
    with pytest.raises(ValueError, match="TEST_UNSET_STUDY_ROOT"):
        SstStudy.from_file(write_file(tmp_path, stormhub="${TEST_UNSET_STUDY_ROOT}/storms"))


def test_a_null_gage_reference_is_none(tmp_path):
    assert SstStudy.from_file(write_file(tmp_path, gage_reference=None)).gage_reference is None


def test_a_skipped_step_removes_the_tables_an_earlier_run_wrote(tmp_path):
    # Arrange
    study = prepare(make_study(tmp_path))
    study.tables.mkdir(parents=True)
    stale = study.tables / "stale.csv"
    stale.write_text("old", "utf-8")
    steps = [Step("only", "running", lambda s, p: None, skip=lambda s: "not here", outputs=lambda s: [stale])]

    # Act
    outcomes = run_study(study, steps, emit=quiet)

    # Assert
    assert outcomes[0].state == "skipped" and not stale.exists()


def test_the_recipe_steps_remove_their_tables_when_skipped(tmp_path):
    # Arrange
    from stochastics.study.sst_steps import STEPS

    study = make_study(tmp_path)
    study.tables.mkdir(parents=True)
    for name in ("atlas14.csv", "arf_fit.csv", "gage_network.csv", "met_monthly_a.csv", "rain_volume_a.csv"):
        (study.tables / name).write_text("old", "utf-8")
    by_name = {s.name: s for s in STEPS}

    # Act
    held = {name: [p.name for p in by_name[name].outputs(study)] for name in ("atlas14", "gage_reference", "meteorology")}

    # Assert
    assert held == {"atlas14": ["arf_fit.csv", "atlas14.csv"], "gage_reference": ["gage_network.csv"], "meteorology": ["met_monthly_a.csv", "rain_volume_a.csv"]}


def test_the_receipt_is_written_when_the_out_folder_is_absent_and_when_a_step_fails(tmp_path):
    # Arrange
    study = make_study(tmp_path)

    def fail(_study, _progress):
        raise RuntimeError("stopped")

    # Act
    run_study(study, make_steps([]), emit=quiet)
    first = json.loads((study.out_dir / "run_receipt.json").read_text("utf-8"))
    with pytest.raises(RuntimeError):
        run_study(study, [Step("broken", "running", fail)], emit=quiet, force=True)
    second = json.loads((study.out_dir / "run_receipt.json").read_text("utf-8"))

    # Assert
    assert first["ended"] == "finished" and len(first["steps"]) == 3
    assert second["ended"] == "failed"


@pytest.mark.parametrize(("seconds", "text"), [(12.4, "12 s"), (258, "4 min 18 s"), (5280, "1 h 28 min")])
def test_durations_read_in_common_units(seconds, text):
    from stochastics.study.sst_run import format_seconds

    assert format_seconds(seconds) == text


def test_the_steps_option_needs_a_name():
    from stochastics.study.sst_run import main

    with pytest.raises(SystemExit):
        main(["study.json", "--steps"])
