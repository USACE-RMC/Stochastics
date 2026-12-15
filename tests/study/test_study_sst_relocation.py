"""A study moved to another folder or volume keeps its step stamps: digests read inputs by content and paths by name.

Earlier stamps (form 1) held each input's modified time; ``restamp`` and every run carry a form-1 stamp that is still current
into form 2, so a study restamped before a move needs no step rerun after it.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("stochastics")

from stochastics.study import relocate
from stochastics.study.setup import BasinSetup
from stochastics.study.sst_run import STAMP_FORM, Step, legacy_digest, plan, restamp, run_study
from stochastics.study.sst_study import SstStudy


def quiet(*_, **__):
    pass


def make_study(root: Path) -> SstStudy:
    catalog = root / "study.catalog"
    if not catalog.exists():
        catalog.write_bytes(b"blob")
    study = SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), root / "basin.geojson", root / "domain.geojson",
                     root / "data", root / "out", catalog=catalog, stormhub=root / "stormhub" / "catalog.json")
    study.out_dir.mkdir(parents=True, exist_ok=True)
    return study


def make_steps(ran: list[str]) -> list[Step]:
    def run(name):
        return lambda study, progress: ran.append(name)

    return [Step("first", "materializing", run("first"), reads=lambda s: [s.catalog, s.catalog.parent / "input.txt"], settings=lambda s: {"stormhub": s.stormhub}),
            Step("second", "running", run("second"), reads=lambda s: [s.stormhub.parent]),
            Step("third", "writing_results", run("third"), settings=lambda s: {"where": str(s.catalog)})]


def seeded(root: Path) -> SstStudy:
    (root / "stormhub").mkdir(parents=True, exist_ok=True)
    (root / "stormhub" / "catalog.json").write_text("{}", "utf-8")
    (root / "stormhub" / "storm-1.json").write_text("[1]", "utf-8")
    (root / "input.txt").write_text("one", "utf-8")
    study = make_study(root)
    return study


def moved(source: Path, target: Path) -> SstStudy:
    shutil.copytree(source, target)
    for path in target.rglob("*"):
        os.utime(path, ns=(1_600_000_000_123_456_789, 1_600_000_000_123_456_789))  # a coarser volume's times
    study = make_study(target)
    return study


def test_a_study_copied_to_another_folder_with_new_file_times_is_current(tmp_path):
    # Arrange
    ran = []
    run_study(seeded(tmp_path / "c"), make_steps(ran), emit=quiet)
    study = moved(tmp_path / "c", tmp_path / "d")

    # Act
    outcomes = plan(study, make_steps(ran))

    # Assert
    assert [o.state for o in outcomes] == ["current"] * 3


def test_an_input_whose_content_changes_after_the_move_still_reruns(tmp_path):
    # Arrange
    ran = []
    run_study(seeded(tmp_path / "c"), make_steps(ran), emit=quiet)
    study = moved(tmp_path / "c", tmp_path / "d")
    (tmp_path / "d" / "stormhub" / "storm-1.json").write_text("[2]", "utf-8")  # same size, other content

    # Act
    outcomes = plan(study, make_steps(ran))

    # Assert
    assert [o.state for o in outcomes] == ["current", "to run", "to run"]


def test_a_stamp_records_its_form(tmp_path):
    # Arrange
    study = seeded(tmp_path)

    # Act
    run_study(study, make_steps([]), emit=quiet)

    # Assert
    assert json.loads((study.stamps / "first.json").read_text("utf-8"))["form"] == STAMP_FORM == 2


def write_form_one_stamps(study: SstStudy, steps: list[Step]) -> None:
    study.stamps.mkdir(parents=True, exist_ok=True)
    before = ""
    for step in steps:
        before = legacy_digest(step, study, before)
        (study.stamps / f"{step.name}.json").write_text(json.dumps({"digest": before}) + "\n", "utf-8")


def test_restamp_carries_current_form_one_stamps_into_form_two_without_running_a_step(tmp_path):
    # Arrange
    ran = []
    study = seeded(tmp_path / "c")
    write_form_one_stamps(study, make_steps(ran))

    # Act
    upgraded = restamp(study, make_steps(ran))
    after = moved(tmp_path / "c", tmp_path / "d")

    # Assert
    assert upgraded == ["first", "second", "third"]
    assert ran == []
    assert [o.state for o in plan(after, make_steps(ran))] == ["current"] * 3


def test_restamp_stops_at_a_stale_form_one_stamp(tmp_path):
    # Arrange
    ran = []
    study = seeded(tmp_path)
    write_form_one_stamps(study, make_steps(ran))
    (tmp_path / "input.txt").write_text("two, longer", "utf-8")  # read by the first step

    # Act
    upgraded = restamp(study, make_steps(ran))

    # Assert
    assert upgraded == []
    assert [o.state for o in plan(study, make_steps(ran))] == ["to run"] * 3


def test_a_run_upgrades_a_current_form_one_stamp_instead_of_rerunning(tmp_path):
    # Arrange
    ran = []
    study = seeded(tmp_path)
    write_form_one_stamps(study, make_steps(ran))

    # Act
    outcomes = run_study(study, make_steps(ran), emit=quiet)

    # Assert
    assert ran == []
    assert [o.state for o in outcomes] == ["current"] * 3
    assert json.loads((study.stamps / "third.json").read_text("utf-8"))["form"] == 2


def test_a_plan_reads_a_current_form_one_stamp_as_current(tmp_path):
    # Arrange
    study = seeded(tmp_path)
    write_form_one_stamps(study, make_steps([]))

    # Act
    outcomes = plan(study, make_steps([]))

    # Assert
    assert [o.state for o in outcomes] == ["current"] * 3
    assert "form" not in json.loads((study.stamps / "first.json").read_text("utf-8"))  # a plan changes nothing


DRIVE, OTHER_DRIVE, THIRD_DRIVE = "Q" + ":", "R" + ":", "S" + ":"
"""Drive letters of made-up volumes, built from parts so no machine path is spelled in the source."""


def test_relocate_rewrites_every_path_under_the_old_root_and_keeps_a_backup(tmp_path):
    # Arrange: drive paths in either slash and any case, one on another drive, one outside the root
    path = tmp_path / "study.json"
    document = {"name": "x", "watershed": f"{DRIVE}/hydrology/basin/w.json", "data_dir": f"{DRIVE}\\hydrology\\runs\\x",
                "aorc_cache": f"{DRIVE}\\elsewhere\\cache", "gage_reference": {"ghcn_dir": f"{DRIVE.lower()}/Hydrology/ghcn"},
                "catalog_build": {"read_cache_dirs": [f"{DRIVE}/hydrology/cache", f"{THIRD_DRIVE}/other"], "threshold": 1.0},
                "recipe": {"domain": {"grow": {"barriers": [{"layer": f"{DRIVE}/hydrology/wbd/WBDHU4.shp"}]}}}}
    path.write_text(json.dumps(document), "utf-8")

    # Act
    changed = relocate.relocate_file(path, f"{DRIVE}/hydrology", f"{OTHER_DRIVE}/hydrology")

    # Assert
    after = json.loads(path.read_text("utf-8"))
    assert after["watershed"] == f"{OTHER_DRIVE}/hydrology/basin/w.json"
    assert after["data_dir"] == f"{OTHER_DRIVE}/hydrology/runs/x"
    assert after["aorc_cache"] == f"{DRIVE}\\elsewhere\\cache"
    assert after["gage_reference"]["ghcn_dir"] == f"{OTHER_DRIVE}/hydrology/ghcn"
    assert after["catalog_build"]["read_cache_dirs"] == [f"{OTHER_DRIVE}/hydrology/cache", f"{THIRD_DRIVE}/other"]
    assert after["recipe"]["domain"]["grow"]["barriers"][0]["layer"] == f"{OTHER_DRIVE}/hydrology/wbd/WBDHU4.shp"
    assert sorted(changed) == ["catalog_build.read_cache_dirs[0]", "data_dir", "gage_reference.ghcn_dir",
                               "recipe.domain.grow.barriers[0].layer", "watershed"]
    assert json.loads(path.with_suffix(".json.bak").read_text("utf-8")) == document


def test_relocate_does_not_take_a_folder_that_only_starts_with_the_old_root(tmp_path):
    # Arrange
    path = tmp_path / "study.json"
    path.write_text(json.dumps({"data_dir": f"{DRIVE}/hydrology-old/x"}), "utf-8")

    # Act
    changed = relocate.relocate_file(path, f"{DRIVE}/hydrology", f"{OTHER_DRIVE}/hydrology")

    # Assert
    assert changed == []
    assert not path.with_suffix(".json.bak").exists()


def write_six_basin_like_study(root: Path) -> Path:
    """A study file shaped like the six-basin ones, every path absolute under ``root``."""
    base = root.as_posix()
    document = {
        "name": "basin", "basin": {"basin": "Test Basin", "short_name": "Test", "record": "AORC", "record_period": "1980-2024",
                                   "record_years": 45},
        "watershed": f"{base}/inputs/watershed.geojson", "domain": f"{base}/inputs/domain.geojson",
        "subbasins": f"{base}/inputs/subbasins.geojson", "data_dir": f"{base}/run", "out_dir": f"{base}/run/out",
        "aorc_cache": f"{base}/cache",
        "gage_reference": {"ghcn_dir": f"{base}/ghcn", "prism_normal": f"{base}/prism/normal.tif", "prism_dem": f"{base}/prism/dem.bil"},
        "recipe": {"normal_grid": {"source": "aorc-mean"}, "temperature": {"mode": "co-transposed", "lapse_rate": "monthly-estimated",
                                                                          "elevation": "prism"}},
        "catalog_build": {"method": "archive-top", "stormhub": f"{base}/hub", "read_cache_dirs": [f"{base}/cache2"]},
    }
    path = root / "studies" / "basin.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), "utf-8")
    return path


def test_every_study_step_settings_are_the_same_after_the_study_file_is_relocated(tmp_path):
    # Arrange
    from stochastics.study.sst_run import _named, _settings
    from stochastics.study.sst_steps import STEPS

    here = SstStudy.from_file(write_six_basin_like_study(tmp_path / "c"))
    path = write_six_basin_like_study(tmp_path / "d")
    relocate.relocate_file(path, (tmp_path / "d").as_posix(), (tmp_path / "elsewhere" / "data").as_posix())
    there = SstStudy.from_file(path)

    # Act
    def settings(study):
        return {step.name: json.dumps(_named(_settings(step, study)), sort_keys=True, default=str) for step in STEPS}

    # Assert
    assert there.data_dir != here.data_dir
    assert settings(there) == settings(here)


def test_restamp_copy_relocate_then_dry_run_finds_every_step_current_through_the_command_line(tmp_path, capsys):
    # Arrange: a study file of absolute paths under C, its inputs and run folder there, stamped in form 1 as before form 2
    from stochastics.study import sst_run

    source = tmp_path / "C" / "data"
    path = write_six_basin_like_study(source)
    for name in ("watershed.geojson", "domain.geojson", "subbasins.geojson"):
        (source / "inputs" / name).parent.mkdir(parents=True, exist_ok=True)
        (source / "inputs" / name).write_text(f'{{"name": "{name}"}}', "utf-8")
    (source / "hub").mkdir()
    (source / "hub" / "storm-1.json").write_text("[1]", "utf-8")
    steps = [Step("archive", "materializing", lambda s, p: None, reads=lambda s: [s.watershed, s.domain],
                  settings=lambda s: {"hub": s.catalog_build.stormhub, "where": str(s.data_dir)}),
             Step("geometry", "materializing", lambda s, p: None, reads=lambda s: [s.subbasins, s.catalog_build.stormhub]),
             Step("tables", "running", lambda s, p: None, settings=lambda s: {"out": s.out_dir})]
    study = sst_run.load_study(path)
    write_form_one_stamps(study, steps)
    assert [o.state for o in plan(study, steps)] == ["current"] * 3

    # Act: restamp where it stands, copy with new file times, rewrite the study file's paths, plan through the command line
    assert sst_run.main([str(path), "--restamp"], steps=steps) == 0
    target = tmp_path / "D" / "data"
    shutil.copytree(source, target)
    for item in target.rglob("*"):
        os.utime(item, ns=(1_700_000_000_120_000_000, 1_700_000_000_120_000_000))
    moved = target / "studies" / "basin.json"
    relocate.relocate_file(moved, source.as_posix(), target.as_posix())
    capsys.readouterr()
    assert sst_run.main([str(moved), "--dry-run"], steps=steps) == 0

    # Assert
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in lines] == ["current"] * 3
    assert sst_run.load_study(moved).data_dir.is_relative_to(target)


def test_a_step_upgraded_alone_leaves_the_form_one_stamps_after_it_current(tmp_path):
    # Arrange: current form-1 stamps, then a run of the first step alone, which upgrades it to form 2
    ran = []
    study = seeded(tmp_path)
    write_form_one_stamps(study, make_steps(ran))
    run_study(study, make_steps(ran), emit=quiet, only=["first"])

    # Act
    states = [o.state for o in plan(study, make_steps(ran))]

    # Assert: the upgraded stamp still hands on its form-1 digest, so the steps after it are current
    assert ran == [] and states == ["current"] * 3
    assert restamp(study, make_steps(ran)) == ["second", "third"]


def test_a_run_stopped_after_an_upgrade_reruns_nothing_on_the_next_run(tmp_path):
    # Arrange: a run that ended after its first step, which it upgraded (a cancel, a crash, or a host's list of steps)
    ran = []
    study = seeded(tmp_path)
    write_form_one_stamps(study, make_steps(ran))
    run_study(study, make_steps(ran)[:1], emit=quiet)

    # Act
    outcomes = run_study(study, make_steps(ran), emit=quiet)

    # Assert
    assert ran == [] and [o.state for o in outcomes] == ["current"] * 3


def test_relocate_compares_a_posix_path_with_its_case_and_keeps_the_first_backup(tmp_path):
    # Arrange
    path = tmp_path / "study.json"
    original = {"data_dir": "/data/x", "out_dir": "/Data/y"}
    path.write_text(json.dumps(original), "utf-8")

    # Act: two rewrites
    first = relocate.relocate_file(path, "/data", "/mnt/d/data")
    second = relocate.relocate_file(path, "/mnt/d/data", "/mnt/e/data")

    # Assert: /Data is another folder on a POSIX volume; the backup is the file as it first was
    assert first == ["data_dir"] and second == ["data_dir"]
    assert json.loads(path.read_text("utf-8")) == {"data_dir": "/mnt/e/data/x", "out_dir": "/Data/y"}
    assert json.loads(path.with_name("study.json.bak").read_text("utf-8")) == original


def test_a_step_rerun_on_unchanged_inputs_keeps_the_form_one_stamps_after_it_current(tmp_path):
    # Arrange: current form-1 stamps, then the middle step forced to run again on the same inputs
    ran = []
    study = seeded(tmp_path)
    write_form_one_stamps(study, make_steps(ran))
    run_study(study, make_steps(ran), emit=quiet, only=["second"], force=True)

    # Act
    states = [o.state for o in plan(study, make_steps(ran))]

    # Assert: as main would have written the same digest for it, the step after it is current
    assert ran == ["second"] and states == ["current"] * 3
