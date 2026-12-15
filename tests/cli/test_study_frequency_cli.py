"""The ``stochastics study`` and ``stochastics frequency`` commands, offline, on fake study steps and recorded fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stochastics.cli import frequency as frequency_cli
from stochastics.cli import study as study_cli
from stochastics.cli.main import build_parser, main
from study.test_study_sst_run import make_steps, make_study, prepare

HERE = Path(__file__).resolve().parents[1] / "frequency"
BLAKELY = HERE / "assets" / "blakely-watershed-boundary.geojson"
ATLAS14 = HERE / "fixtures" / "atlas14" / "blakely"
GHCN = HERE / "fixtures" / "ghcn" / "blakely"


# -- stochastics study ----------------------------------------------------------------------------------------------

def _study_args(tmp_path: Path, *rest: str, ran: list[str] | None = None):
    study = prepare(make_study(tmp_path))
    steps = make_steps([] if ran is None else ran)
    parsed = build_parser(gridded_commands=False).parse_args(["study", *rest])
    return parsed, study, steps


def test_study_run_runs_the_steps_and_a_second_run_finds_them_current(tmp_path, capsys) -> None:
    ran: list[str] = []
    parsed, study, steps = _study_args(tmp_path, "run", "study.json", ran=ran)
    assert study_cli.run_parsed(parsed, steps=steps, load=lambda path: study) == 0
    assert ran == ["first", "second", "third"]
    first = capsys.readouterr().out
    assert "first" in first and "ran" in first
    assert study_cli.run_parsed(parsed, steps=make_steps(ran), load=lambda path: study) == 0
    assert ran == ["first", "second", "third"]  # current: nothing reran
    assert "current" in capsys.readouterr().out


def test_study_run_chooses_steps_and_forces_them(tmp_path) -> None:
    ran: list[str] = []
    parsed, study, steps = _study_args(tmp_path, "run", "study.json", "--steps", "second", ran=ran)
    assert study_cli.run_parsed(parsed, steps=steps, load=lambda path: study) == 0
    assert ran == ["second"]
    parsed = build_parser(gridded_commands=False).parse_args(["study", "run", "study.json", "--steps", "second",
                                                              "--force"])
    assert study_cli.run_parsed(parsed, steps=make_steps(ran), load=lambda path: study) == 0
    assert ran == ["second", "second"]


def test_study_plan_lists_what_would_run_and_runs_nothing(tmp_path, capsys) -> None:
    ran: list[str] = []
    parsed, study, steps = _study_args(tmp_path, "plan", "study.json", ran=ran)
    assert study_cli.run_parsed(parsed, steps=steps, load=lambda path: study) == 0
    assert ran == []
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ["first", "second", "third"]
    assert all("to run" in line for line in lines)


def test_study_run_returns_3_when_cancelled(tmp_path, capsys) -> None:
    cancel = tmp_path / "stop"
    cancel.write_text("")
    parsed, study, steps = _study_args(tmp_path, "run", "study.json", "--cancel-file", str(cancel))
    assert study_cli.run_parsed(parsed, steps=steps, load=lambda path: study) == 3
    assert capsys.readouterr().err


def test_study_steps_lists_the_package_steps(capsys) -> None:
    from stochastics.study.sst_steps import STEPS  # noqa: PLC0415

    assert main(["study", "steps"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == [step.name for step in STEPS]
    assert all(line.split()[1] == step.stage for line, step in zip(lines, STEPS))


def test_study_refuses_an_unreadable_study_file_with_status_2(tmp_path, capsys) -> None:
    bad = tmp_path / "study.json"
    bad.write_text("{not json")
    assert main(["study", "run", str(bad)]) == 2
    assert "stochastics study:" in capsys.readouterr().err
    assert main(["study", "plan", str(tmp_path / "missing.json")]) == 2
    assert main(["study"]) == 2


# -- stochastics frequency ------------------------------------------------------------------------------------------

def test_frequency_dst_writes_the_profiled_atlas14_curve(tmp_path, capsys) -> None:
    out = tmp_path / "dst"
    assert main(["frequency", "dst", "--boundary", str(BLAKELY), "--duration", "72", "--cache-dir", str(ATLAS14),
                 "--offline", "--out", str(out)]) == 0
    record = json.loads((out / "atlas14-curve.json").read_text(encoding="utf-8"))
    assert record["dst_profile"]["used"]["realizations"] == 10000
    assert (out / "frequency-curve.json").exists()
    assert str(out) in capsys.readouterr().out


def test_frequency_atlas14_takes_the_curve_settings(tmp_path) -> None:
    out = tmp_path / "a14"
    assert main(["frequency", "atlas14", "--boundary", str(BLAKELY), "--duration", "72", "--cache-dir", str(ATLAS14),
                 "--offline", "--realizations", "1000", "--seed", "7", "--record-length", "80",
                 "--out", str(out)]) == 0
    record = json.loads((out / "atlas14-curve.json").read_text(encoding="utf-8"))
    assert record["estimate"]["realizations"] == 1000 and record["estimate"]["seed"] == 7
    assert record["erl"]["years"] == 80.0
    assert "dst_profile" not in record


def test_frequency_atlas14_takes_a_bootstrap_estimation(tmp_path) -> None:
    out = tmp_path / "table9"
    assert main(["frequency", "atlas14", "--boundary", str(BLAKELY), "--duration", "72", "--cache-dir", str(ATLAS14),
                 "--offline", "--method", "Bootstrap", "--estimation-method", "MethodOfMoments",
                 "--record-length", "150", "--realizations", "1000", "--out", str(out)]) == 0
    estimate = json.loads((out / "atlas14-curve.json").read_text(encoding="utf-8"))["estimate"]
    assert (estimate["method"], estimate["estimation_method"]) == ("Bootstrap", "MethodOfMoments")
    assert main(["frequency", "atlas14", "--boundary", str(BLAKELY), "--duration", "72", "--cache-dir", str(ATLAS14),
                 "--offline", "--method", "Bootstrap", "--out", str(tmp_path / "no-erl")]) == 2


def test_frequency_regional_writes_the_regional_curve(tmp_path, monkeypatch) -> None:
    from stochastics.frequency import ghcn_regional  # noqa: PLC0415

    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(ghcn_regional, "fetch_ghcn_daily", refuse)
    monkeypatch.setattr(ghcn_regional, "fetch_ghcn_metadata", refuse)
    out = tmp_path / "regional"
    assert main(["frequency", "regional", "--boundary", str(BLAKELY), "--duration", "72", "--cache-dir", str(GHCN),
                 "--offline", "--realizations", "100", "--simulations", "40", "--out", str(out)]) == 0
    written = sorted(p.name for p in out.iterdir())
    assert written and any(name.endswith(".json") for name in written)


def test_frequency_supplied_writes_the_curve_record(tmp_path) -> None:
    from frequency.test_supplied import parametric  # noqa: PLC0415
    from stochastics.frequency.curve import FrequencyCurve  # noqa: PLC0415

    definition = tmp_path / "curve.json"
    definition.write_text(json.dumps(parametric()), encoding="utf-8")
    out = tmp_path / "supplied"
    assert main(["frequency", "supplied", "--definition", str(definition), "--duration", "72", "--units", "us",
                 "--basis", "areal", "--out", str(out)]) == 0
    curve = FrequencyCurve.from_json(out / "frequency-curve.json")
    assert curve.duration_hours == 72.0


def test_frequency_refuses_bad_inputs_with_status_2(tmp_path, capsys) -> None:
    assert main(["frequency", "dst", "--boundary", str(BLAKELY), "--duration", "5", "--cache-dir", str(ATLAS14),
                 "--offline", "--out", str(tmp_path / "x")]) == 2
    assert "stochastics frequency:" in capsys.readouterr().err
    assert main(["frequency", "atlas14", "--boundary", str(BLAKELY), "--duration", "72",
                 "--cache-dir", str(tmp_path / "empty"), "--offline", "--out", str(tmp_path / "y")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"kind": "nonsense"}), encoding="utf-8")
    assert main(["frequency", "supplied", "--definition", str(bad), "--duration", "72", "--units", "us",
                 "--basis", "areal", "--out", str(tmp_path / "z")]) == 2
    assert main(["frequency"]) == 2


def test_the_top_level_help_lists_every_command(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    text = capsys.readouterr().out
    for command in ("gridded", "postprocess", "study", "frequency"):
        assert command in text
    assert frequency_cli.SUBCOMMANDS == ("atlas14", "dst", "regional", "supplied")


def test_study_refuses_unknown_step_names_in_plan_and_run(tmp_path, capsys) -> None:
    for command in ("plan", "run"):
        parsed, study, steps = _study_args(tmp_path, command, "study.json", "--steps", "second", "bogus")
        assert study_cli.run_parsed(parsed, steps=steps, load=lambda path: study) == 2
        assert "bogus" in capsys.readouterr().err


def test_a_step_that_fails_while_running_is_not_reported_as_a_refused_input(tmp_path) -> None:
    from stochastics.study.sst_run import Step  # noqa: PLC0415

    def broken(study, progress):
        raise ValueError("the step's own failure")

    parsed, study, _ = _study_args(tmp_path, "run", "study.json")
    with pytest.raises(ValueError, match="own failure"):
        study_cli.run_parsed(parsed, steps=[Step("broken", "running", broken)], load=lambda path: study)


def test_the_guides_study_examples_name_real_steps() -> None:
    import re  # noqa: PLC0415

    from stochastics.study.sst_steps import STEPS  # noqa: PLC0415

    guide = (Path(__file__).resolve().parents[2] / "docs" / "guides" / "study-and-frequency-commands.md").read_text(
        encoding="utf-8")
    named = {name for match in re.findall(r"--steps ([a-z_ ]+?)(?: --| *\n)", guide) for name in match.split()}
    assert named and named <= {step.name for step in STEPS}


@pytest.mark.parametrize("command", ["plan", "run"])
def test_a_missing_declared_input_is_a_refused_study_with_status_2(tmp_path, capsys, command: str) -> None:
    ran: list[str] = []
    study = prepare(make_study(tmp_path))
    steps = make_steps(ran, input_file=tmp_path / "absent.dss")
    parsed = build_parser(gridded_commands=False).parse_args(["study", command, "study.json"])
    assert study_cli.run_parsed(parsed, steps=steps, load=lambda path: study) == 2
    assert "stochastics study:" in capsys.readouterr().err
    assert ran == []  # nothing ran
