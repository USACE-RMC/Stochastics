"""The synthetic environment: planted geometry, a storm record, a stepped world, and the driver that runs and scores arms."""

from __future__ import annotations

import json

import numpy as np
import pytest

from domain.grow.conftest import SEED, SMALL
from stochastics.domain.grow import synthetic_env as se
from stochastics.domain.grow.exceedances import annual_maxima, pot_growth
from stochastics.domain.grow.homogeneity import site_ratios


def test_the_geometry_plants_a_divide_east_of_the_basin_and_a_soft_ellipse_round_it(small_world):
    # Arrange
    lay, area, soft, _ = small_world
    east = (lay.column_shift - lay.column_shift[lay.home]) * SMALL.cell_km

    # Assert: the basin is inside both; beyond the divide a footprint is wholly across; far from the basin it is outside the ellipse
    assert area == 96.0 ** 2 and lay.spill[lay.home] == 0.0 and soft[lay.home] == 0.0
    assert (lay.spill[east >= SMALL.wall_km + SMALL.basin_km / 2] == 1.0).all()
    assert (lay.spill[east <= SMALL.wall_km - SMALL.basin_km / 2] == 0.0).all()
    assert (soft[np.abs(east) >= SMALL.alike_km + SMALL.basin_km] == 1.0).all()
    assert se.geometry(se.Environment(name="open", basin_km=96.0, alike_km=200.0, strip_km=160.0, years=40))[0].spill.max() == 0.0


def test_a_storm_record_repeats_with_its_seed_and_neighbours_share_storms(small_world):
    # Arrange
    lay, _, _, storms = small_world

    # Act
    again = se.storm_field(SMALL, lay, SEED)
    other = se.storm_field(SMALL, lay, SEED + 1)
    sites, _ = se.world(SMALL, lay, storms, se.Scenario("none"))
    maxima = annual_maxima(sites.events, np.arange(sites.year_count))

    # Assert
    assert np.array_equal(np.nan_to_num(again.probability), np.nan_to_num(storms.probability))
    assert not np.array_equal(np.nan_to_num(other.probability), np.nan_to_num(storms.probability))
    assert (np.isfinite(sites.events).sum((1, 2)) == round(SMALL.rate * SMALL.years)).all()
    distance = np.hypot(storms.east - storms.east[0], storms.north - storms.north[0])
    near, far = np.argsort(distance)[1], np.argmax(distance)
    assert np.corrcoef(maxima[0], maxima[near])[0, 1] > np.corrcoef(maxima[0], maxima[far])[0, 1] + 0.3


def test_the_exceedance_rate_is_the_storm_models_own_at_a_point():
    # Arrange: forty thousand years of storms round one point, drawn as storm_field draws them, a thousand years at a
    # time so that the draw holds about four million storms at once rather than 150 million
    env = se.Environment(storms_per_site=25.0, storm_km=100.0, storm_spread=0.5, magnitude_sd=0.6, noise_sd=0.1)
    rng = np.random.default_rng(3)
    half = 30.0 * env.storm_km
    density = env.storms_per_site / (np.pi * 2.0 * np.log(10.0) * env.storm_km ** 2 * np.exp(2.0 * env.storm_spread ** 2))
    years, block = 40_000, 1_000
    levels = (-0.9, 0.0, 0.8, 1.4)
    exceeded = np.zeros(len(levels), dtype=np.int64)
    for _ in range(years // block):
        count = rng.poisson(density * (2.0 * half) ** 2 * block)
        east, north = rng.uniform(-half, half, count), rng.uniform(-half, half, count)
        length = env.storm_km * np.exp(env.storm_spread * rng.standard_normal(count))
        depth = env.magnitude_sd * rng.standard_normal(count) - (east ** 2 + north ** 2) / (2.0 * length ** 2) + env.noise_sd * rng.standard_normal(count)
        exceeded += [(depth > level).sum() for level in levels]

    # Act and assert: the closed form is the simulated rate, within four standard errors, from ten a year to one in ten years
    for level, hits in zip(levels, exceeded, strict=True):
        expected = float(se.exceedance_rate(env, level))
        simulated = hits / years
        assert simulated == pytest.approx(expected, abs=4.0 * np.sqrt(expected / years))
    assert np.isnan(se.exceedance_rate(env, np.array([np.nan, 0.0]))).tolist() == [True, False]


def test_records_are_samples_of_one_law_and_differ_in_their_pooled_depths(small_world):
    # Arrange
    lay, _, _, storms = small_world
    other = se.storm_field(SMALL, lay, SEED + 1)

    # Act: every kept depth of each record, and the events a year above the level the law's threshold stands at
    first, second = (np.sort(record.probability[np.isfinite(record.probability)]) for record in (storms, other))
    above = (np.nan_to_num(storms.probability, nan=-1.0) >= 0.0).sum((1, 2)) / SMALL.years

    # Assert: the same count of depths, never the same depths; about the rate kept stand above the threshold
    assert first.size == second.size and not np.allclose(first, second)
    assert abs(float(np.median(first)) - float(np.median(second))) > 1e-4
    assert 0.8 * SMALL.rate < above.mean() <= SMALL.rate and first.max() < 1.0


def test_the_planted_growth_is_the_poisson_gpa_curve_with_the_years_factor():
    aeps = np.array([0.1, 0.02, 0.01])
    still = se.Environment(year_sd=0.0, a=0.47, k=0.03)
    varying = se.Environment(year_sd=0.3, a=0.47, k=0.03)
    assert se.planted_growth(still, aeps) == pytest.approx(pot_growth(still.a, still.k, still.rate, aeps), rel=1e-9)
    assert se.planted_growth(se.Environment(year_sd=0.0, k=0.0), aeps) == pytest.approx(pot_growth(0.5, 0.0, 10.0, aeps), rel=1e-9)
    # A year's factor of mean 1 lowers the mean annual maximum a little and leaves the rare quantiles, so the growth factors rise
    assert (se.planted_growth(varying, aeps) > se.planted_growth(still, aeps)).all()
    assert se.planted_growth(varying, aeps) == pytest.approx(se.planted_growth(still, aeps), rel=0.02)
    stepped = se.stepped_scale(still.a, still.k, still.rate, 1.05)
    assert float(se.planted_growth(still, 0.01, a=stepped)) == pytest.approx(1.05 * float(se.planted_growth(still, 0.01)), rel=1e-6)


def test_the_coarse_lattice_is_a_subset_of_the_fine_sites(small_world):
    lay, _, _, storms = small_world
    fine, _ = se.world(SMALL, lay, storms, se.Scenario("none"))
    coarse, _ = se.world(SMALL, lay, storms, se.Scenario("none"), lattice_km=SMALL.coarse_km)
    assert set(coarse.placement.tolist()) < set(fine.placement.tolist()) and 3 * coarse.size < fine.size < 5 * coarse.size


def test_an_l_cv_step_raises_the_growth_curve_and_leaves_the_mean_annual_maximum(small_world):
    # Arrange
    lay, _, _, storms = small_world
    base, _ = se.world(SMALL, lay, storms, se.Scenario("none"))

    # Act
    stepped_sites, stepped = se.world(SMALL, lay, storms, se.Scenario("lcv", "lcv", 4.0))
    before = annual_maxima(base.events, np.arange(base.year_count))
    after = annual_maxima(stepped_sites.events, np.arange(base.year_count))

    # Assert: the outer half of the sites inside the wall is stepped; its L-CV rises, its mean annual maximum does not move
    inside = lay.spill[base.placement] <= 0.10
    assert stepped.sum() == pytest.approx(0.5 * inside.sum(), abs=0.02 * inside.sum()) and not (stepped & ~inside).any()
    assert np.array_equal(np.nan_to_num(before[~stepped]), np.nan_to_num(after[~stepped]))
    assert np.nanmean(after[stepped]) == pytest.approx(np.nanmean(before[stepped]), rel=0.02)
    lcv_before, lcv_after = site_ratios(before[stepped]).l_cv, site_ratios(after[stepped]).l_cv
    assert np.nanmean(lcv_after) > 1.15 * np.nanmean(lcv_before)


def test_the_stepped_scale_multiplies_the_one_percent_growth_factor():
    aep = np.array([0.01])
    scale = se.stepped_scale(0.3, -0.1, 10.0, 1.05 ** 2)
    assert float(pot_growth(scale, -0.1, 10.0, aep)[0]) == pytest.approx(1.05 ** 2 * float(pot_growth(0.3, -0.1, 10.0, aep)[0]), rel=1e-6)
    with pytest.raises(ValueError, match="No scale"):
        se.stepped_scale(0.3, -0.1, 10.0, 50.0)


@pytest.mark.parametrize(("attribute", "share"), [("tail", 0.5), ("lcv", 0.0), ("lcv", 1.5)])
def test_a_scenario_refuses_an_unknown_attribute_or_share(attribute, share):
    with pytest.raises(ValueError):
        se.Scenario("bad", attribute, 1.0, share=share)


def test_the_binomial_interval_brackets_the_share():
    low, high = se.binomial_interval(25, 500)
    assert low < 0.05 < high and 0.03 < low and high < 0.075
    assert all(np.isnan(se.binomial_interval(0, 0)))


def test_the_suite_names_the_arms_of_every_graded_line():
    arms = {arm["name"]: arm for arm in se.suite(SMALL, subsamples=7, stability_replicates=3)}
    assert {"none", "none@coarse", "lcv_1", "lcv_2", "lcv_3", "lcv_4", "lcv_2@coarse", "season_2", "width_2", "level_2", "none/raw", "level_2/raw",
            "none/stability", "lcv_2/stability"} <= set(arms)
    assert arms["none@coarse"]["lattice_km"] == SMALL.coarse_km and arms["none/raw"]["settings"] == {"normalized": False}
    assert arms["lcv_2/stability"]["subsamples"] == 7 and arms["lcv_2/stability"]["replicates"] == 3
    assert all(arm["replicates"] is None for name, arm in arms.items() if "stability" not in name)
    capped = {arm["name"]: arm["replicates"] for arm in se.suite(SMALL, stability_replicates=3, step_replicates=5)}
    assert capped["none"] is None and capped["lcv_2"] == capped["none@coarse"] == capped["level_2/raw"] == 5 and capped["none/stability"] == 3


def test_a_graded_share_or_mean_passes_only_when_its_null_is_rejected():
    # A share above a value: 368 of 500 rejects "at most 0.70" at the 5 % level, 367 does not
    assert se._more(368, 500, 0.70)["passed"] and not se._more(367, 500, 0.70)["passed"]
    assert se._more(0, 500, 0.70)["p"] == 1.0 and se._more(367, 500, 0.70)["null"] == "share <= 0.7"
    # A share below a value: one world of 500 rejects "at least 0.01", two do not
    assert se._less(1, 500, 0.01)["passed"] and not se._less(2, 500, 0.01)["passed"]
    assert se._less(1, 500, 0.01)["p"] == pytest.approx(0.0398, abs=2e-4)
    # A mean inside limits: both one-sided bounds must clear them
    values = np.random.default_rng(1).normal(0.01, 0.05, 500)
    inside = se._mean(values, above=-0.03, below=0.03)
    assert inside["passed"] and inside["lower_95"] < inside["mean"] < inside["upper_95"] and inside["null"] == "mean <= -0.03 or mean >= 0.03"
    assert not se._mean(values - values.mean() + 0.028, above=-0.03, below=0.03)["passed"]      # the mean inside, its bound not
    assert "passed" not in se._mean(values) and se._mean([])["mean"] is None


def test_the_driver_streams_rows_resumes_and_scores(tmp_path):
    # Arrange: two arms on two storm records
    arms = [arm | {"settings": arm["settings"] | {"homogeneity_simulations": 40}} for arm in se.suite(SMALL) if arm["name"] in ("none", "lcv_4")]
    said: list[str] = []

    # Act
    rows = se.run(tmp_path, SMALL, arms, replicates=2, seed=SEED, progress=said.append, code="test")
    again = se.run(tmp_path, SMALL, arms, replicates=2, seed=SEED, progress=said.append, code="test")
    score = se.score(rows, truth=se.planted_growth(SMALL, se.build_mod.AEPS))

    # Assert: four rows, written once; the lines read from them
    lines = (tmp_path / "rows.jsonl").read_text("utf-8").splitlines()
    assert len(rows) == len(lines) == 4 and {row["arm"] for row in rows} == {"none", "lcv_4"}
    assert [json.dumps(row, sort_keys=True) for row in again] == [json.dumps(row, sort_keys=True) for row in rows]
    assert json.loads((tmp_path / "run.json").read_text("utf-8"))["code"] == "test"
    assert all(row["contains"] and row["across_wall"] == 0 for row in rows)
    assert score["lines"]["1"]["passed"] and score["lines"]["3"]["passed"]
    stepped = [row for row in rows if row["arm"] == "lcv_4"]
    assert all(row["stepped_reachable_kept"] <= 0.2 * row["stepped_reachable"] for row in stepped)
    json.dumps(score, allow_nan=False)
    # Two worlds show nothing: a line is graded only on its own null rejected, and the verdict only with every line read
    assert not score["lines"]["4"]["passed"] and score["lines"]["4"]["whole"]["null"] == "share <= 0.7"
    assert score["graded"] == {"lines": score["graded"]["lines"], "complete": False, "passed": False, "bounds": score["graded"]["bounds"]}
    assert score["truth"]["growth"] == pytest.approx(se.planted_growth(SMALL, se.build_mod.AEPS)) and len(score["truth"]["pooled"]) == 3
    assert se.score(rows)["truth"]["growth"] == score["truth"]["pooled"]


def test_the_driver_gives_the_same_rows_on_spawned_workers(tmp_path, monkeypatch):
    # Arrange: this process has loaded the .NET runtime (the fixtures build regions), which a forked worker could not use.
    # The pool is watched for how its processes start, and is the real pool.
    started = []
    real = se.ProcessPoolExecutor

    def pool(workers, mp_context=None, **fresh):
        started.append((workers, None if mp_context is None else mp_context.get_start_method(), fresh))
        return real(workers, mp_context=mp_context, **fresh)

    monkeypatch.setattr(se, "ProcessPoolExecutor", pool)
    assert se.planted_growth(SMALL, [0.01]) > 1.0
    arms = [arm | {"settings": arm["settings"] | {"homogeneity_simulations": 40}} for arm in se.suite(SMALL) if arm["name"] == "none"]

    # Act
    alone = se.run(tmp_path / "alone", SMALL, arms, replicates=3, seed=SEED, progress=lambda _: None)
    pooled = se.run(tmp_path / "pooled", SMALL, arms, replicates=3, seed=SEED, workers=2, progress=lambda _: None)
    fresh = se.run(tmp_path / "fresh", SMALL, arms, replicates=3, seed=SEED, workers=2, progress=lambda _: None, recycle=1)

    # Assert: two spawned workers ran, and gave the serial run's rows (but for their timing); so did two pools one after
    # the other, the second taking the record the first pool's two workers left
    def rows(run):
        return sorted((json.dumps({k: v for k, v in row.items() if k != "seconds"}, sort_keys=True) for row in run))

    assert started == [(2, "spawn", {})] * 3
    assert rows(pooled) == rows(alone) and len(pooled) == 3
    assert rows(fresh) == rows(alone)


def test_the_score_grades_every_line_once_its_arms_are_all_read(tmp_path):
    # Arrange: two real worlds, repeated under the names of every arm so that each line has rows to read
    arms = [arm | {"settings": arm["settings"] | {"homogeneity_simulations": 40}} for arm in se.suite(SMALL) if arm["name"] in ("none", "lcv_4")]
    rows = se.run(tmp_path, SMALL, arms, replicates=2, seed=SEED, progress=lambda _: None)
    homogeneous, stepped = ([row for row in rows if row["arm"] == name] for name in ("none", "lcv_4"))
    made = []
    for copy in range(200):
        for name in ("none", "none@coarse", "season_2", "width_2", "level_2"):
            made += [row | {"arm": name, "index": 2 * copy + row["index"]} for row in homogeneous]
        for name in ("lcv_1", "lcv_2", "lcv_3", "lcv_4", "lcv_2@coarse"):
            made += [row | {"arm": name, "index": 2 * copy + row["index"]} for row in stepped]

    # Act
    score = se.score(made, truth=se.planted_growth(SMALL, se.build_mod.AEPS))

    # Assert: all eight graded lines are read; 400 worlds with no stepped site joined reject a join rate of 1 %
    assert score["graded"]["complete"] and set(score["graded"]["lines"]) == {"1", "3", "4", "5", "6", "7", "9", "11"}
    assert score["lines"]["6"]["passed"] and score["lines"]["6"]["by_attribute"]["level"]["worlds_joined"]["hits"] == 0
    assert score["lines"]["7"]["passed"] and score["lines"]["7"]["by_scenario"]["none"]["mean"] == 1.0
    assert set(score["lines"]["11"]["tests"]) == {"h1_selected_at_least_1", "h1_selected_at_least_2", "cut_p_at_most_0.16", "cut_p_at_most_0.05",
                                                  "family_cut"}
    assert score["graded"]["passed"] == all(score["graded"]["lines"].values())
    assert len(score["lines"]["9"]["bias_tests"]) == len(score["lines"]["9b"]["coverage_tests"]) == 3
    # The bounds are graded on their own: line 9b is read, stands outside the domain's eight lines, and carries the Gaussian copula beside it
    bounds = score["lines"]["9b"]
    assert score["graded"]["bounds"] == {"read": True, "passed": bounds["passed"]} and "9b" not in score["graded"]["lines"]
    assert bounds["passed"] == all(t["passed"] for t in bounds["coverage_tests"])
    assert bounds["reported"]["gaussian_copula"]["replicates"] == bounds["replicates"]
    assert set(score["lines"]["5"]["by_steps"]) == {"1", "2", "3", "4"} and "four_fifths_out" in score["lines"]["5"]["by_steps"]["2"]["reported"]
    json.dumps(score, allow_nan=False)
