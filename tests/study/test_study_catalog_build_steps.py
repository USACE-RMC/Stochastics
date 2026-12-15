"""The catalog-build steps' logic offline: which steps apply, the inputs gate containment, the threshold gate verdicts and the stormhub parity."""

from __future__ import annotations

import csv
import json
import math

import pytest

pytest.importorskip("stochastics")
pytest.importorskip("shapely")
pytest.importorskip("pyproj")

from stochastics.study.sst_run import plan
from stochastics.study.sst_steps import STEPS
from stochastics.study.sst_steps.catalog_build import FAIL_RATE, containment, parity, run_geometry, skip, threshold_verdicts
from stochastics.study.sst_steps.pot_fit import ThresholdChoice
from stochastics.study.sst_study import SstStudy


def square(x0, y0, size):
    return {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
        [x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]]}}


def write_study(tmp_path, method="archive-top", watershed=(-97.5, 32.5, 0.5), domain=(-99.0, 31.0, 3.0)):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "watershed.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [square(*watershed)]}), "utf-8")
    (tmp_path / "domain.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [square(*domain)]}), "utf-8")
    document = {"name": "basin", "basin": {"basin": "Test", "short_name": "T", "record": "AORC", "record_period": "1980-2024", "record_years": 45},
                "watershed": "watershed.geojson", "domain": "domain.geojson", "data_dir": "data", "out_dir": "out",
                "catalog_build": {"method": method}}
    (tmp_path / "study.json").write_text(json.dumps(document), "utf-8")
    return SstStudy.from_file(tmp_path / "study.json")


def test_each_method_runs_its_own_build_steps_and_the_shared_ones(tmp_path):
    top, pot = write_study(tmp_path / "a"), write_study(tmp_path / "b", "pot-groups")
    assert skip(top) is None and skip(top, "archive-top") is None and "pot-groups" not in (skip(top, "pot-groups") or "x")
    assert skip(pot, "archive-top") == "the study builds its catalog by pot-groups"
    names = {s.name: s for s in STEPS}
    assert names["archive_stats"].skip(pot) and not names["archive_stats"].skip(top)
    assert names["pot_threshold"].skip(top) and not names["pot_threshold"].skip(pot)


def test_a_study_with_its_own_catalog_skips_every_build_step(tmp_path):
    catalog = tmp_path / "x.catalog"
    catalog.write_bytes(b"blob")
    from stochastics.study.setup import BasinSetup

    study = SstStudy("s", BasinSetup("B", "B", "AORC", "1980-2024", 45), tmp_path / "w.geojson", tmp_path / "d.geojson", tmp_path / "data",
                     tmp_path / "out", catalog=catalog)
    build = [s for s in STEPS if s.name.startswith(("archive_", "pot_")) or s.name == "sampling_map"]
    assert len(build) == 9
    assert all(s.skip(study) == "the study supplies its catalog" for s in build)


def test_containment_is_the_share_of_the_basin_outside_the_domain(tmp_path):
    inside = write_study(tmp_path / "in")
    half = write_study(tmp_path / "half", watershed=(-96.25, 32.5, 0.5))
    assert containment(inside) == pytest.approx(0.0, abs=1e-12)
    assert containment(half) == pytest.approx(0.5, abs=0.02)


def test_a_domain_that_misses_the_basin_fails_gate_g1_before_anything_is_fetched(tmp_path):
    study = write_study(tmp_path, watershed=(-90.0, 40.0, 0.5))
    verdicts = run_geometry(study, progress=None)
    assert [(v.gate, v.check, v.grade) for v in verdicts] == [("inputs", "domain-contains-basin", "fail")]
    assert verdicts[0].value == pytest.approx(1.0)
    assert not (study.archive_dir / "basin.geometry").exists()


def test_a_failed_containment_gate_stops_a_planned_run_at_the_first_step(tmp_path):
    from stochastics.study.sst_run import run_study

    study = write_study(tmp_path, watershed=(-90.0, 40.0, 0.5))
    outcomes = run_study(study, emit=lambda *a, **k: None)
    states = {o.name: o.state for o in outcomes}
    assert states["archive_geometry"] == "ran"
    assert states["archive_fetch"] == "not run (inputs gate)" and states["meteorology"] == "not run (inputs gate)"
    assert [o.state for o in plan(study, STEPS)][1:3] == ["to run", "to run"]  # the failed gate's step is checked again


def site_rows(share_at_15=0.05):
    return [[1.0, 1000, 0.8, 0.16, 0.9, 0.0], [1.5, 1000, 0.97, share_at_15, 0.88, 0.0], [2.0, 1000, 1.06, 0.07, 0.87, 0.0]]


def test_a_stable_threshold_with_poisson_counts_passes_gate_g2():
    choice = ThresholdChoice(1.25, "stable", 9.0, ())
    verdicts = {v.check: v for v in threshold_verdicts(choice, site_rows())}
    assert {k: v.grade for k, v in verdicts.items()} == {"threshold-stable": "pass", "rate-at-threshold": "pass", "poisson-counts": "pass", "score-test": "pass"}
    assert verdicts["poisson-counts"].value == 0.05  # read at the first line at or above the threshold


def test_no_stable_threshold_fails_gate_g2_and_leaves_the_rest_not_available():
    verdicts = threshold_verdicts(ThresholdChoice(None, "no line", None, ("score-test-under-0.10",)), site_rows())
    assert [v.grade for v in verdicts] == ["fail", "not available", "not available", "not available"]


def test_a_rate_under_the_completeness_bound_fails_and_overdispersion_warns():
    verdicts = {v.check: v.grade for v in threshold_verdicts(ThresholdChoice(1.5, "stable", FAIL_RATE / 2, ("score-test-under-0.10",)), site_rows(0.2))}
    assert verdicts == {"threshold-stable": "pass", "rate-at-threshold": "fail", "poisson-counts": "warn", "score-test": "warn"}



def test_the_poisson_fix_names_the_direction_of_the_dispersion():
    rows = site_rows(0.2)
    under = {v.check: v for v in threshold_verdicts(ThresholdChoice(1.5, "stable", 9.0, ()), rows)}["poisson-counts"]
    rows[1][2] = 1.4
    over = {v.check: v for v in threshold_verdicts(ThresholdChoice(1.5, "stable", 9.0, ()), rows)}["poisson-counts"]
    assert "underdispersed" in under.fix and "run low" in under.fix
    assert "overdispersed" in over.fix and "run high" in over.fix

def write_ranking(path, dates):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["storm_date", "mean", "min", "max", "por_rank", "annual_rank"])
        for rank, date in enumerate(dates, start=1):
            writer.writerow([date, 1.0, 0.5, 2.0, rank, 1])


def test_parity_counts_the_stormhub_top_storms_the_ranking_holds(tmp_path):
    ours, theirs = tmp_path / "ours.csv", tmp_path / "hub"
    theirs.mkdir()
    write_ranking(ours, ["2000-01-01T00", "2001-01-01T00", "2002-01-01T00", "2003-01-01T00"])
    write_ranking(theirs / "ranked-storms.csv", ["2001-01-01T00", "2000-01-01T00", "2009-01-01T00", "2002-01-01T00"])
    found = parity(ours, theirs, 3)
    assert (found["compared"], found["shared"]) == (3, 2) and found["share"] == pytest.approx(2 / 3)
    assert found["first_ours"] == "2000-01-01T00" and found["first_stormhub"] == "2001-01-01T00"
    assert math.isclose(parity(ours, theirs / "ranked-storms.csv", 4)["share"], 0.75)
    assert found["stormhub_ranking"] == "ranked-storms.csv" and str(tmp_path) not in json.dumps(found)  # no machine path


def test_a_sampling_map_the_study_supplies_is_read_and_never_rebuilt(tmp_path, monkeypatch):
    from stochastics.study.sst_steps import catalog_build

    study = write_study(tmp_path)
    supplied = tmp_path / "elsewhere" / "basin.shg4k"
    supplied.mkdir(parents=True)
    (supplied / "shg4k.json").write_text("{}", "utf-8")
    object.__setattr__(study, "sampling_map", supplied)
    read = []
    monkeypatch.setattr("stochastics.gridded.mirror.extract.read_sampling_map", lambda path: read.append(path))
    catalog_build.run_sampling_map(study, progress=None)
    assert read == [supplied] and (supplied / "shg4k.json").read_text("utf-8") == "{}"


def _ladder(*holding, pct=3.0):
    rungs = (0.5, 1.0, 1.6, 2.0, 3.0, 5.0, 8.0, 12.0)
    return [{"rung": r, "holds": int(r in holding), "pot_gev_pct": pct if r in holding else 5.06} for r in rungs]


def test_a_ladder_that_misses_at_its_rarest_rung_warns_on_the_tail_shape():
    from stochastics.study.sst_steps.catalog_build import ladder_verdict

    verdict = ladder_verdict(_ladder())
    assert verdict.grade == "warn" and verdict.check == "ladder-reach"
    assert "rarest rung" in verdict.detail and "5.1 %" in verdict.detail and "shape" in verdict.detail


def test_a_ladder_that_holds_then_stops_short_still_grades_on_its_reach():
    from stochastics.study.sst_steps.catalog_build import ladder_verdict

    assert ladder_verdict(_ladder(0.5, 1.0)).grade == "fail"
    assert ladder_verdict(_ladder(0.5, 1.0, 1.6, 2.0)).grade == "warn"
    assert ladder_verdict(_ladder(0.5, 1.0, 1.6, 2.0, 3.0, 5.0, 8.0, 12.0)).grade == "pass"



def test_a_pot_catalog_fills_its_temperature_by_the_hour_day_cell_rule():
    """A model binds only finite temperatures, so a POT co-catalog is built filled; the method change reruns pot_catalog."""
    from stochastics.catalog.blob import TEMPERATURE_GAP_FILL
    from stochastics.study.sst_steps import STEPS, catalog_build

    assert catalog_build.BUILD_TEMPERATURE_GAP_FILL == TEMPERATURE_GAP_FILL == "hour-day-cell"
    assert next(s for s in STEPS if s.name == "pot_catalog").version == 2


def _top_study(tmp_path, temperature: str):
    """An archive-top study ranked through three storms, its recipe's temperature ``co-transposed`` or ``none``."""
    study = write_study(tmp_path)
    document = json.loads((tmp_path / "study.json").read_text("utf-8"))
    document["recipe"] = {"temperature": {"mode": temperature, "pet": "none"}}
    document["catalog_build"] |= {"read_cache_dirs": [str(tmp_path / "extra-cache")]}
    (tmp_path / "study.json").write_text(json.dumps(document), "utf-8")
    study = SstStudy.from_file(tmp_path / "study.json")
    folder = study.data_dir / "archive"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "ranked-storms.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["por_rank", "storm_date"])
        writer.writerows([[1, "1990-06-01T00:00:00"], [2, "1985-03-02T00:00:00"], [3, "2001-09-10T00:00:00"]])
    return study


class _Budget:
    def __init__(self, objects, gb, free_gb):
        self.objects_to_fetch, self.bytes_estimated, self.free_disk_bytes = objects, gb * 1e9, free_gb * 1e9


def _built(monkeypatch, study, budget):
    """Run run_top_catalog with the catalog command and the temperature fetch replaced; return the command and the fetch calls."""
    import stochastics.cli.gridded as gridded_cli
    from stochastics.study.sst_steps import catalog_build

    calls = {"argv": None, "planned": None, "fetched": None}

    class Fetcher:
        def fetch(self, keys):
            calls["fetched"] = keys

    def plan_temperature(study_, dates):
        calls["planned"] = dates
        return {1990: ["k"]}, budget, Fetcher()

    def command(argv, out):
        calls["argv"] = argv
        return 0

    monkeypatch.setattr(catalog_build, "_folder", lambda s: s.data_dir / "archive")
    monkeypatch.setattr(catalog_build, "_temperature_plan", plan_temperature)
    monkeypatch.setattr(gridded_cli, "run_command", command)
    monkeypatch.setattr(catalog_build, "_write_json", lambda path, document: None)
    verdicts = catalog_build.run_top_catalog(study, None)
    return calls, verdicts


def test_a_co_transposed_top_catalog_fetches_and_carries_each_storms_temperature(tmp_path, monkeypatch):
    # Arrange
    study = _top_study(tmp_path, "co-transposed")

    # Act
    calls, verdicts = _built(monkeypatch, study, _Budget(3, 0.1, 500.0))

    # Assert: the storms' temperature chunks are fetched first, then the catalog is built with their daily temperature, filled,
    # on the sampling map the fetch was planned on
    from datetime import datetime

    argv = calls["argv"]
    assert calls["planned"] == [datetime(1990, 6, 1), datetime(1985, 3, 2), datetime(2001, 9, 10)]
    assert calls["fetched"] == {1990: ["k"]}
    assert argv[argv.index("--temperature-days") + 1] == str(study.catalog_build.temperature_days)
    assert argv[argv.index("--temperature-gap-fill") + 1] == "hour-day-cell"
    assert argv[argv.index("--sampling-map") + 1] == str(study.sampling_map)
    assert argv[argv.index("--read-cache-dir") + 1] == str(tmp_path / "extra-cache")
    assert argv[argv.index("--codec") + 1] == "zstd-f32" and argv[argv.index("--out") + 1] == str(study.catalog)
    assert ("catalog", "temperature-chunks", "pass") in [(v.gate, v.check, v.grade) for v in verdicts]


def test_a_top_catalog_without_temperature_builds_as_before(tmp_path, monkeypatch):
    # Arrange
    study = _top_study(tmp_path, "none")

    # Act
    calls, verdicts = _built(monkeypatch, study, _Budget(3, 0.1, 500.0))

    # Assert: no temperature fetch, no temperature argument, no temperature verdict
    assert calls["planned"] is None and calls["fetched"] is None
    assert not {"--temperature-days", "--temperature-gap-fill", "--read-cache-dir", "--sampling-map"} & set(calls["argv"])
    assert "temperature-chunks" not in [v.check for v in verdicts]


def test_a_top_catalog_whose_temperature_chunks_do_not_fit_fails_before_building(tmp_path, monkeypatch):
    # Arrange: a fetch that would leave less than the floor free
    study = _top_study(tmp_path, "co-transposed")

    # Act
    calls, verdicts = _built(monkeypatch, study, _Budget(5000, 400.0, 405.0))

    # Assert: refused at the catalog gate, nothing fetched, the catalog not built
    assert calls["fetched"] is None and calls["argv"] is None
    assert [(v.gate, v.check, v.grade) for v in verdicts] == [("catalog", "temperature-chunks", "fail")]


def test_the_top_catalog_digest_holds_the_temperature_only_when_co_transposed(tmp_path):
    # Arrange
    steps = {s.name: s for s in STEPS}
    plain = _top_study(tmp_path / "plain", "none")
    warm = _top_study(tmp_path / "warm", "co-transposed")

    # Act
    plain_settings, warm_settings = steps["archive_catalog"].settings(plain), steps["archive_catalog"].settings(warm)

    # Assert: a study set to none keeps its earlier settings, so its stamp stays current
    assert set(plain_settings) == {"storms_per_year", "stormhub", "label", "duration_hours"}
    assert warm_settings == plain_settings | {"temperature": "co-transposed", "temperature_days": warm.catalog_build.temperature_days}


def test_the_module_run_with_python_m_accepts_a_steps_gate_verdict(tmp_path):
    """``python -m stochastics.study.sst_run`` runs the package's own module, so a step's GateVerdict is the class it checks."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    # Arrange: a study whose first build step fails its inputs gate before anything is fetched
    write_study(tmp_path, watershed=(-90.0, 40.0, 0.5))
    source = str(Path(__file__).resolve().parents[2] / "src")
    env = os.environ | {"PYTHONPATH": os.pathsep.join([source, os.environ.get("PYTHONPATH", "")])}

    # Act
    done = subprocess.run([sys.executable, "-m", "stochastics.study.sst_run", str(tmp_path / "study.json"), "--steps", "archive_geometry"],
                          capture_output=True, text=True, env=env, timeout=600, check=False)

    # Assert: the run ends normally, the step ran and its gate stopped the run
    assert done.returncode == 0, done.stderr[-2000:]
    assert "TypeError" not in done.stderr
    lines = {line.split()[0]: line for line in done.stdout.splitlines() if line.strip() and not line.startswith("[")}
    assert lines["archive_geometry"].split()[1] == "ran"
