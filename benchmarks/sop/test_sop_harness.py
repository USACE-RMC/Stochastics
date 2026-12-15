"""Focused tests of the SOP measurement harness: locks, the study copy, the per-step join, profiles and the ranking.

Run with ``pytest benchmarks/sop/test_sop_harness.py``. Nothing here touches the machine's lock folder or real data:
every test works in ``tmp_path``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _locks  # noqa: E402
import hotspots  # noqa: E402
import profile_step  # noqa: E402
import run_timed  # noqa: E402
import stage_copy  # noqa: E402


# --- locks -----------------------------------------------------------------------------------------------------------

def test_lock_is_taken_written_and_released(tmp_path):
    with _locks.held("heavy-io.lock", "benchmark", directory=tmp_path) as path:
        assert path.exists()
        assert path.read_text(encoding="utf-8").startswith("benchmark ")
    assert not path.exists()


def test_a_held_lock_refuses_and_names_its_holder(tmp_path):
    (tmp_path / "heavy-io.lock").write_text("data-to-d 2026-11-25T11:43:17", encoding="utf-8")
    with pytest.raises(_locks.LockBusy, match="data-to-d"):
        with _locks.held("heavy-io.lock", "benchmark", directory=tmp_path, wait_seconds=0):
            pass
    assert (tmp_path / "heavy-io.lock").read_text(encoding="utf-8").startswith("data-to-d")


def test_a_blocking_lock_refuses_without_taking_ours(tmp_path):
    (tmp_path / "full-suite.lock").write_text("someone 2026-11-25", encoding="utf-8")
    with pytest.raises(_locks.LockBusy, match="full-suite.lock"):
        with _locks.held("heavy-io.lock", "benchmark", directory=tmp_path, wait_seconds=0, blocked_by=("full-suite.lock",)):
            pass
    assert not (tmp_path / "heavy-io.lock").exists()


def test_release_leaves_a_lock_that_is_no_longer_ours(tmp_path):
    with _locks.held("heavy-io.lock", "benchmark", directory=tmp_path) as path:
        path.write_text("another 2026-11-25", encoding="utf-8")
    assert path.read_text(encoding="utf-8") == "another 2026-11-25"


def test_a_lock_freed_while_waiting_is_taken(tmp_path, monkeypatch):
    path = tmp_path / "heavy-io.lock"
    path.write_text("data-to-d", encoding="utf-8")
    monkeypatch.setattr(_locks.time, "sleep", lambda seconds: path.unlink())
    with _locks.held("heavy-io.lock", "benchmark", directory=tmp_path, wait_seconds=60, poll_seconds=1):
        assert path.read_text(encoding="utf-8").startswith("benchmark ")


# --- the study copy --------------------------------------------------------------------------------------------------

def _study(tmp_path: Path) -> dict:
    return {
        "name": "basin-sop-v2",
        "watershed": str(tmp_path / "inputs" / "watershed.geojson"),
        "data_dir": str(tmp_path / "six" / "basin" / "sop-v2"),
        "out_dir": str(tmp_path / "six" / "basin" / "sop-v2" / "out"),
        "pot_dir": str(tmp_path / "pot" / "basin"),
        "aorc_cache": str(tmp_path / "cache"),
        "gage_reference": {"ghcn_dir": str(tmp_path / "ghcn")},
        "catalog_build": {"read_cache_dirs": [str(tmp_path / "cache2")], "fetch_workers": 32},
    }


def test_repoint_moves_only_the_written_paths(tmp_path):
    study = _study(tmp_path)
    roots = [(tmp_path / "six" / "basin" / "sop-v2", tmp_path / "perf" / "sop-v2"), (tmp_path / "pot" / "basin", tmp_path / "perf" / "pot")]
    moved = stage_copy.repoint(study, roots)
    assert Path(moved["data_dir"]) == tmp_path / "perf" / "sop-v2"
    assert Path(moved["out_dir"]) == tmp_path / "perf" / "sop-v2" / "out"
    assert Path(moved["pot_dir"]) == tmp_path / "perf" / "pot"
    for key in ("name", "watershed", "aorc_cache", "gage_reference", "catalog_build"):
        assert moved[key] == study[key]
    assert study["data_dir"] == str(tmp_path / "six" / "basin" / "sop-v2")  # the input is not changed


def test_repoint_refuses_a_written_path_outside_every_copied_root(tmp_path):
    study = _study(tmp_path)
    with pytest.raises(ValueError, match="pot_dir"):
        stage_copy.repoint(study, [(tmp_path / "six" / "basin" / "sop-v2", tmp_path / "perf" / "sop-v2")])


def test_repoint_gives_a_default_pot_dir_its_place_under_the_copied_data(tmp_path):
    study = _study(tmp_path)
    del study["pot_dir"]
    moved = stage_copy.repoint(study, [(tmp_path / "six" / "basin" / "sop-v2", tmp_path / "perf" / "sop-v2")])
    assert "pot_dir" not in moved


def test_read_only_paths_are_every_input_but_the_written_ones(tmp_path):
    paths = stage_copy.read_only_paths(_study(tmp_path))
    assert set(paths) == {"watershed", "aorc_cache", "gage_reference.ghcn_dir", "catalog_build.read_cache_dirs[0]"}


def _tree(root: Path) -> None:
    (root / "a" / "b").mkdir(parents=True)
    (root / "top.txt").write_bytes(b"top")
    (root / "a" / "b" / "deep.bin").write_bytes(bytes(range(256)) * 100)


def test_copy_is_verified_and_a_second_copy_skips_identical_files(tmp_path):
    _tree(tmp_path / "src")
    manifest = stage_copy.copy_verified(tmp_path / "src", tmp_path / "dst")
    assert {entry["path"] for entry in manifest} == {"top.txt", "a/b/deep.bin"}
    assert (tmp_path / "dst" / "a" / "b" / "deep.bin").read_bytes() == (tmp_path / "src" / "a" / "b" / "deep.bin").read_bytes()
    assert stage_copy.verify(manifest, tmp_path / "dst") == []
    again = stage_copy.copy_verified(tmp_path / "src", tmp_path / "dst")
    assert [entry["copied"] for entry in again] == [False, False]


def test_verify_names_a_changed_or_missing_file(tmp_path):
    _tree(tmp_path / "src")
    manifest = stage_copy.copy_verified(tmp_path / "src", tmp_path / "dst")
    (tmp_path / "dst" / "top.txt").write_bytes(b"tap")
    (tmp_path / "dst" / "a" / "b" / "deep.bin").unlink()
    assert sorted(stage_copy.verify(manifest, tmp_path / "dst")) == ["a/b/deep.bin", "top.txt"]


def test_snapshot_shows_a_write_to_a_read_only_input(tmp_path):
    _tree(tmp_path / "cache")
    before = stage_copy.snapshot({"aorc_cache": tmp_path / "cache"})
    assert before["aorc_cache"]["files"] == 2
    (tmp_path / "cache" / "new.bin").write_bytes(b"x")
    after = stage_copy.snapshot({"aorc_cache": tmp_path / "cache"})
    assert stage_copy.snapshot_changes(before, after) == ["aorc_cache"]


# --- the per-step join -----------------------------------------------------------------------------------------------

def _samples() -> list:
    # time, tree RSS bytes, cumulative tree CPU seconds, cumulative read bytes, cumulative write bytes, machine busy cores
    return [run_timed.Sample(t, rss, cpu, read, write, busy, False)
            for t, rss, cpu, read, write, busy in [
                (100.0, 1e9, 0.0, 0, 0, 1.0), (101.0, 2e9, 1.0, 10, 1, 2.0), (102.0, 3e9, 3.0, 20, 2, 3.0),
                (103.0, 1e9, 4.0, 30, 3, 2.0), (104.0, 5e9, 8.0, 40, 4, 5.0), (105.0, 1e9, 9.0, 50, 5, 1.0)]]


def _rows() -> list:
    return [{"stage": "old", "start": 50.0, "end": 60.0, "wall_seconds": 10.0, "peak_rss_gb": "9.0"},
            {"stage": "first", "start": 100.0, "end": 102.0, "wall_seconds": 2.0, "peak_rss_gb": "3.0"},
            {"stage": "second", "start": 102.0, "end": 105.0, "wall_seconds": 3.0, "peak_rss_gb": "5.0"},
            {"stage": "first", "start": 105.0, "end": 105.0, "wall_seconds": 0.2, "peak_rss_gb": "1.0"}]


def test_join_measures_each_step_from_its_window_and_drops_earlier_rows():
    steps = run_timed.join_steps(_rows(), _samples(), started=99.0)
    assert [(step["step"], step["attempt"]) for step in steps] == [("first", 1), ("second", 1), ("first", 2)]
    first, second = steps[0], steps[1]
    assert first["cpu_seconds"] == pytest.approx(3.0)
    assert first["vcpu"] == pytest.approx(1.5)
    assert first["peak_rss_gb_sampled"] == pytest.approx(3.0)
    assert first["peak_rss_gb_runner"] == pytest.approx(3.0)
    assert first["read_bytes"] == 20 and first["write_bytes"] == 2
    assert second["cpu_seconds"] == pytest.approx(6.0)
    assert second["peak_rss_gb_sampled"] == pytest.approx(5.0)
    # machine busy cores less the tree's own rate over the window, averaged
    assert second["other_busy_cores"] == pytest.approx((3.0 + 2.0 + 5.0 + 1.0) / 4 - 6.0 / 3.0)


def test_join_of_a_step_shorter_than_a_sample_is_zero_cpu_not_an_error():
    steps = run_timed.join_steps(_rows(), _samples(), started=99.0)
    assert steps[2]["cpu_seconds"] == pytest.approx(0.0)
    assert steps[2]["vcpu"] == pytest.approx(0.0)


def test_timings_rows_are_read_from_the_runner_csv(tmp_path):
    path = tmp_path / "timings.csv"
    path.write_text("stage,start_utc,end_utc,wall_seconds,items,throughput_per_second,threads,logical_cpus,processor,drive,notes,peak_rss_gb\n"
                    "geometry,2026-11-19T23:17:50Z,2026-11-19T23:17:52Z,2.094,,,1,22,cpu,,,0.202\n", encoding="utf-8")
    [row] = run_timed.read_timings(path)
    assert row["stage"] == "geometry"
    assert row["end"] - row["start"] == pytest.approx(2.0)
    assert row["wall_seconds"] == pytest.approx(2.094)


def test_tree_cpu_keeps_the_time_of_a_child_that_ended():
    tree = run_timed.TreeCounters()
    tree.update({1: (1.0, 0, 0), 2: (5.0, 100, 10)})
    tree.update({1: (2.0, 0, 0)})  # child 2 has exited; its last seen counts stay
    assert tree.cpu_seconds == pytest.approx(7.0)
    assert tree.read_bytes == 100 and tree.write_bytes == 10


# --- profiles --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("filename", "module"), [
    ("/repo/src/stochastics/study/sst_steps/met.py", "stochastics.study.sst_steps.met"),
    ("/venv/Lib/site-packages/numpy/_core/fromnumeric.py", "numpy"),
    ("/venv/Lib/site-packages/xarray/core/dataset.py", "xarray"),
    ("~", "builtins"),
    ("<frozen importlib._bootstrap>", "builtins"),
])
def test_module_of_a_profiled_frame(filename, module):
    assert profile_step.module_of(filename) == module


def test_profile_summary_groups_own_time_by_module():
    stats = {("/r/src/stochastics/a/b.py", 1, "f"): (1, 1, 2.0, 5.0, {}),
             ("/r/src/stochastics/a/b.py", 9, "g"): (1, 1, 1.0, 1.0, {}),
             ("/v/site-packages/numpy/x.py", 3, "h"): (1, 1, 4.0, 4.0, {})}
    modules = profile_step.by_module(stats)
    assert modules[0] == {"module": "numpy", "own_seconds": 4.0}
    assert modules[1] == {"module": "stochastics.a.b", "own_seconds": 3.0}


# --- the ranking -----------------------------------------------------------------------------------------------------

def test_rank_orders_by_share_and_shares_sum_to_one():
    ranked = hotspots.rank([{"step": "a", "value": 1.0}, {"step": "b", "value": 6.0}, {"step": "c", "value": 3.0}], "value")
    assert [row["step"] for row in ranked] == ["b", "c", "a"]
    assert sum(row["share"] for row in ranked) == pytest.approx(1.0)
    assert ranked[1]["cumulative_share"] == pytest.approx(0.9)


def test_owner_is_the_longest_matching_prefix():
    owners = {"stochastics": "team", "stochastics.study": "study team", "stochastics.study.sst_steps.met": "met owner"}
    assert hotspots.owner("stochastics.study.sst_steps.met", owners) == "met owner"
    assert hotspots.owner("stochastics.study.sst_run", owners) == "study team"
    assert hotspots.owner("stochastics.catalog.blob", owners) == "team"
    assert hotspots.owner("numpy", owners) == "external"
    assert hotspots.owner("stochastics.catalog", {}) == "external"


def test_step_totals_take_the_last_attempt_of_each_step(tmp_path):
    receipt = {"study": "x", "runs": [{"steps": [{"step": "a", "attempt": 1, "wall_seconds": 5.0, "peak_rss_gb_sampled": 1.0},
                                                 {"step": "a", "attempt": 2, "wall_seconds": 1.0, "peak_rss_gb_sampled": 2.0},
                                                 {"step": "b", "attempt": 1, "wall_seconds": 3.0, "peak_rss_gb_sampled": 4.0}]},
                                      {"steps": [{"step": "a", "attempt": 1, "wall_seconds": 3.0, "peak_rss_gb_sampled": 1.0},
                                                 {"step": "b", "attempt": 1, "wall_seconds": 5.0, "peak_rss_gb_sampled": 3.0}]}]}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    steps = {row["step"]: row for row in hotspots.step_medians(json.loads(path.read_text(encoding="utf-8")))}
    assert steps["a"]["wall_seconds"] == pytest.approx(2.0)  # median of 1.0 and 3.0
    assert steps["b"]["peak_rss_gb"] == pytest.approx(4.0)  # the largest across runs


# --- plugin actions --------------------------------------------------------------------------------------------------

def test_peak_vcpu_is_the_fastest_window():
    import plugin_actions  # noqa: PLC0415

    samples = [run_timed.Sample(float(t), 0.0, cpu, 0, 0, 0.0, False) for t, cpu in enumerate([0.0, 1.0, 3.0, 4.0, 8.0])]
    assert plugin_actions.peak_rate(samples, 1.0) == pytest.approx(4.0)
    assert plugin_actions.peak_rate(samples, 2.0) == pytest.approx(2.5)
    assert plugin_actions.peak_rate(samples, 10.0) == pytest.approx(2.0)  # no window that long: the whole run's rate


# --- study settings on the copy --------------------------------------------------------------------------------------

def test_settings_set_top_level_and_nested_values_without_touching_the_input(tmp_path):
    study = _study(tmp_path)
    changed = stage_copy.apply_settings(study, ['normalized_catalog="zstd-f32"', "catalog_build.fetch_workers=8", 'recipe.temperature={"mode": "co-transposed"}'])
    assert changed["normalized_catalog"] == "zstd-f32"
    assert changed["catalog_build"]["fetch_workers"] == 8
    assert changed["recipe"]["temperature"] == {"mode": "co-transposed"}
    assert "normalized_catalog" not in study and study["catalog_build"]["fetch_workers"] == 32


@pytest.mark.parametrize("setting", ["normalized_catalog", "normalized_catalog=zstd-f32", 'data_dir="/x"'])
def test_a_bad_setting_is_refused(tmp_path, setting):
    with pytest.raises(ValueError):
        stage_copy.apply_settings(_study(tmp_path), [setting])


def test_edit_applies_settings_to_a_copied_study_file(tmp_path):
    path = tmp_path / "basin.json"
    path.write_text(json.dumps(_study(tmp_path)), encoding="utf-8")
    assert stage_copy.main(["--edit", str(path), "--set", 'normalized_catalog="zstd-f32"']) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["normalized_catalog"] == "zstd-f32"


# --- the lock queue --------------------------------------------------------------------------------------------------

def test_a_waiter_queues_once_and_leaves_the_queue_when_it_takes_the_lock(tmp_path, monkeypatch):
    lock, queue = tmp_path / "heavy-io.lock", tmp_path / "heavy-io.queue"
    lock.write_text("data-to-d", encoding="utf-8")
    queue.write_text("runner-a: v1 runs\nrunner-b: parity\n", encoding="utf-8")
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            lock.unlink()

    monkeypatch.setattr(_locks.time, "sleep", sleep)
    with _locks.held("heavy-io.lock", "benchmark", directory=tmp_path, wait_seconds=60, poll_seconds=1,
                     queue="heavy-io.queue", queue_line="runner-a: v1 runs"):
        assert queue.read_text(encoding="utf-8") == "runner-b: parity\n"
    assert queue.read_text(encoding="utf-8") == "runner-b: parity\n"


def test_a_waiter_not_yet_listed_appends_its_line(tmp_path, monkeypatch):
    lock, queue = tmp_path / "heavy-io.lock", tmp_path / "heavy-io.queue"
    lock.write_text("data-to-d", encoding="utf-8")
    seen = []

    def sleep(seconds):
        seen.append(queue.read_text(encoding="utf-8"))
        lock.unlink()

    monkeypatch.setattr(_locks.time, "sleep", sleep)
    with _locks.held("heavy-io.lock", "benchmark", directory=tmp_path, wait_seconds=60, poll_seconds=1,
                     queue="heavy-io.queue", queue_line="runner-a: v2 run"):
        pass
    assert seen == ["runner-a: v2 run\n"]
    assert queue.read_text(encoding="utf-8") == ""


# --- the memory guard of a profile -----------------------------------------------------------------------------------

def test_memory_guard_trips_once_over_its_limit():
    readings = iter([10e9, 20e9, 41e9, 50e9])
    tripped = []
    guard = profile_step.MemoryGuard(40.0, interval=0.0, read_rss=lambda: next(readings), on_trip=tripped.append)
    for _ in range(4):
        guard.check()
    assert tripped == [41.0]
    assert guard.peak_gb == pytest.approx(50.0)


def test_memory_guard_under_its_limit_never_trips():
    tripped = []
    guard = profile_step.MemoryGuard(40.0, interval=0.0, read_rss=lambda: 39e9, on_trip=tripped.append)
    guard.check()
    assert tripped == [] and guard.peak_gb == pytest.approx(39.0)


# --- lock release and sparse samples ---------------------------------------------------------------------------------

def test_held_locks_are_released_by_release_held(tmp_path):
    with _locks.held("heavy-io.lock", "benchmark", directory=tmp_path) as path:
        _locks.release_held()
        assert not path.exists()
    assert not path.exists()


def test_a_step_with_no_sample_inside_it_has_no_sampled_peak():
    steps = run_timed.join_steps(_rows(), _samples(), started=99.0)
    rows = [{"stage": "short", "start": 100.5, "end": 100.5, "wall_seconds": 0.2, "peak_rss_gb": ""}]
    [short] = run_timed.join_steps(rows, _samples(), started=99.0)
    assert short["peak_rss_gb_sampled"] is None and short["other_busy_cores"] is None
    assert steps[2]["peak_rss_gb_sampled"] == pytest.approx(1.0)  # a sample at 105 lies inside [105, 105]


def test_step_medians_skip_steps_without_a_sampled_peak():
    receipt = {"runs": [{"steps": [{"step": "a", "attempt": 1, "wall_seconds": 1.0, "peak_rss_gb_sampled": None}]}]}
    [row] = hotspots.step_medians(receipt)
    assert row["peak_rss_gb"] is None


def test_the_tree_sampler_still_reads_after_the_root_ends(tmp_path):
    import subprocess  # noqa: PLC0415
    import time  # noqa: PLC0415

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.4)"])
    sampler = run_timed.TreeSampler(child.pid, interval=0.05, locks=tmp_path)
    sampler.start()
    child.wait()
    ended = time.time()
    time.sleep(0.2)
    sampler.stop()
    assert sampler.samples and sampler.samples[-1].time >= ended  # the reading after the end is kept, not dropped
    assert sampler.samples[-1].cpu_seconds >= max(sample.cpu_seconds for sample in sampler.samples)
