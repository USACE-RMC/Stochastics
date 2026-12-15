"""The record's ARF as one curve whose fall varies with AEP, and its whole-year bootstrap carried into the GHCN band."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy.stats import norm

pytest.importorskip("stochastics")

from test_study_sst_steps import ROWS, built, gaged, scaled  # noqa: F401 - the fixtures this module builds on

from stochastics.study.sst_steps import atlas14, common, gage_reference, tables
from stochastics.study.sst_study import BASIN_SCALE, ArfSettings

TABLES = ("arf.csv", "arf_fit.csv", "atlas14.csv", "arf_nureg.csv")

DEFAULT_DIGESTS = {
    "arf.csv": "b014e4da629343a0982d44cc0178117a2913afc16fcd75af0d08112754c56989",
    "arf_fit.csv": "33ddd9871911bde22c4890c8ee2754c1c6bd5c822b831eccb40ef23346b4df4e",
    "atlas14.csv": "21e86a327813828c76fb1da62ce1f321ef4482f080f16bbe103ac22c5b3be53d",
    "arf_nureg.csv": "e65b54b639d327189ced769e70a30082ea01c86767a5c75ac32c35fe4d93436d",
}
"""The SHA-256 of each ARF table under the default settings, as the code before the ``arf`` block wrote them on this fixture
(re-recorded once when the tables' ``generator`` lines took the step modules' names). ``arf_fit.csv`` and the two tables that
read it were re-recorded when the fit became the separable least squares: at AEP 0.1 the trust-region fit had stopped at a local
minimum (c 0.08029, A0 105.72, RMSE 0.0176) and the fit is now the lowest one (c 0.02381, A0 0.13, RMSE 0.0109); the fits at AEP
0.5 and 0.2 and ``arf.csv`` are unchanged."""

GAGE_HEADER_DIGEST = "a6db9c64f26b242cb7120fdc295c47d88cf724d8c414c287a3bc141d1617e0a9"
"""The SHA-256 of ``gage_reference.csv``'s header lines under the default settings, without the GHCN ``source`` line.

The table's numbers are the gauges' regional fit and bootstrap, whose last digits move with the installed geospatial and numeric
libraries (Python 3.11 resolves older pyproj, rasterio, numpy and scipy than 3.12 and later), so the rows are checked as the
default ARF reduces them (``_gage_rows_hold``), not by their bytes."""

GAGE_ARF_DIGEST = "8dea0c1ea822c2ca543b08c4a13772db5ed139e3571d44e531d42787ee68c53e"
"""The SHA-256 of ``gage_reference.csv``'s scale, AEP and ARF columns under the default settings: the record's per-AEP fit at each
scale's area, which no gauge fit moves (re-recorded with ``arf_fit.csv`` when the fit became the separable least squares)."""

COLUMNS = 40
FIRST, LAST = 1980, 2024
CELLS = {"West": [(r, c) for r in range(10, 16) for c in range(14, 18)], "East": [(r, c) for r in range(10, 16) for c in range(18, 22)], "Speck": [(12, 15)]}


@dataclass(frozen=True)
class _Average:
    """The parts of ``ArealDdfTable`` the atlas14 step reads."""

    durations_hours: tuple
    aeps: tuple
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    cell_size_degrees: float
    dataset: dict
    weights: tuple


def _average(_boundary, _fetch):
    depths = 3.0 + 1.2 * norm.ppf(1.0 - np.array(gage_reference.AEPS))
    rows = np.vstack([0.5 * depths, depths])
    return _Average((24.0, 72.0), gage_reference.AEPS, rows, 0.8 * rows, 1.25 * rows, 0.05, {"volume_version": "a test fixture"}, (0.5, 0.5))


def _write_stack(study) -> None:
    """Write a stack whose cells share each year's storm, and scale maxima that fall with area, consistent with it."""
    rng = np.random.default_rng(23)
    study.stack.mkdir(parents=True, exist_ok=True)
    years = range(FIRST, LAST + 1)
    common_storm = rng.gumbel(3.0, 0.8, len(years))
    fields = []
    for k, year in enumerate(years):
        field = (common_storm[k] * rng.uniform(0.7, 1.3, (ROWS, COLUMNS))).astype(np.float32)
        np.savez(study.stack / f"ams_{year}.npz", ams_in=field, end_hour=np.zeros((ROWS, COLUMNS), dtype=np.int32))
        fields.append(field)
    stack = np.stack(fields)
    members = {"BA": ["West", "East", "Speck"], "Upstream": ["West", "Speck"]} | {name: [name] for name in CELLS}
    lines = ["scale,year,ams_in,ams_found_in,month"]
    for scale, names in members.items():
        cells = [cell for name in names for cell in CELLS[name]]
        mean = np.mean([stack[:, r, c] for r, c in cells], axis=0) * (0.97 - 0.004 * len(cells) ** 0.5)
        lines += [f"{scale},{year},{v:.6f},{v:.6f},8" for year, v in zip(years, mean.tolist(), strict=True)]
    (study.tables / "por_ams.csv").write_text("\n".join(lines) + "\n", "utf-8")


def _write_geometry(study, source) -> None:
    geometry = dict(np.load(source))
    for k, name in enumerate(("West", "East", "Speck")):
        cells = np.array([r * COLUMNS + c for r, c in CELLS[name]], dtype=np.int32)
        geometry[f"sub{k}_cells"], geometry[f"sub{k}_weights"], geometry[f"sub{k}_area"] = cells, np.ones(cells.size), np.array([cells.size * 16.0])
    np.savez(study.geometry, **geometry)


def _chain(study) -> None:
    """Run the ARF table, the atlas14 step on a stand-in Atlas 14 average, and the gage reference."""
    import stochastics.frequency as frequency

    tables.write_arf(study, {}, tables.record(study)[0])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(frequency, "areal_average", _average)
        atlas14.run(study, offline=True)
    atlas14.run_nureg(study)
    gage_reference.run(study, offline=True)


def _copy(source, root, **changes):
    shutil.copytree(source.data_dir, root / "data")
    shutil.copytree(source.out_dir, root / "out")
    return replace(source, data_dir=root / "data", out_dir=root / "out", geometry=root / "geometry.npz", **changes)


@pytest.fixture(scope="module")
def stacked(scaled, tmp_path_factory):  # noqa: F811 - the imported fixture
    """The scaled study with a stack, its record maxima drawn from it and the default ``arf`` settings, through the chain."""
    root = tmp_path_factory.mktemp("stacked")
    study = _copy(scaled, root)
    _write_geometry(study, scaled.geometry)
    _write_stack(study)
    _chain(study)
    return study


@pytest.fixture(scope="module")
def booted(stacked, tmp_path_factory):
    """The same study under the trend model and its bootstrap."""
    root = tmp_path_factory.mktemp("booted")
    study = _copy(stacked, root, arf=ArfSettings(model="trend", uncertainty="bootstrap", draws=60, seed=5))
    shutil.copy(stacked.geometry, study.geometry)
    _chain(study)
    return study


def _digest(path) -> str:
    """Return a table's SHA-256 without a GHCN ``source`` line, whose digest of the gauges' gzip files moves with their write time."""
    lines = path.read_bytes().splitlines(keepends=True)
    return hashlib.sha256(b"".join(line for line in lines if not line.startswith(b"# source: GHCN"))).hexdigest()


def _gage_rows_hold(study) -> bool:
    """Return whether ``gage_reference.csv`` is the default table: its header and its ARF column as before the ``arf`` block, and
    every row's mean and limits its point curve and point limits times the row's ARF, to the table's rounding."""
    lines = (study.tables / "gage_reference.csv").read_bytes().splitlines(keepends=True)
    header = b"".join(line for line in lines if line.startswith(b"#") and not line.startswith(b"# source: GHCN"))
    if hashlib.sha256(header).hexdigest() != GAGE_HEADER_DIGEST:
        return False
    rows = common.read_commented_csv(study.tables / "gage_reference.csv")
    arf = ";".join(f"{r['scale']},{r['aep']},{r['arf']}" for r in rows)
    if hashlib.sha256(arf.encode()).hexdigest() != GAGE_ARF_DIGEST:
        return False
    pairs = [("point_in", "mean_in"), ("point_lower_in", "lower_in"), ("point_upper_in", "upper_in")]
    return bool(rows) and all(abs(float(r[point]) * float(r["arf"]) - float(r[reduced])) <= 2e-3 for r in rows for point, reduced in pairs)


def _rows(study, name) -> dict:
    return {(r["scale"], float(r["aep"])): r for r in common.read_commented_csv(study.tables / name)}


def test_the_default_settings_leave_every_arf_table_byte_identical(stacked):
    # Act / Assert
    assert {name: _digest(stacked.tables / name) for name in TABLES} == DEFAULT_DIGESTS
    assert _gage_rows_hold(stacked)
    assert not (stacked.tables / "arf_trend.csv").exists() and not (stacked.tables / "arf_bootstrap.csv").exists()


def test_the_trend_fit_recovers_a_planted_curve_from_noise_free_ratios():
    # Arrange
    areas = np.repeat([50.0, 200.0, 800.0, 3000.0], 3)
    aeps = np.tile(tables.ARF_AEPS, 4)
    c0, c1, a0 = 0.06, 0.025, 20.0
    factors = np.array([atlas14.trend_factor_at((c0, c1, a0, 0.0), a, p) for a, p in zip(areas, aeps, strict=True)])

    # Act
    found = atlas14.fit_arf_trend(areas, aeps, factors)

    # Assert
    assert found[:3] == pytest.approx((c0, c1, a0), rel=1e-5)
    assert found[3] == pytest.approx(0.0, abs=1e-7)


def test_one_scale_fixes_a0_and_fits_the_fall_and_its_slope():
    # Arrange
    aeps = np.array(tables.ARF_AEPS)
    factors = np.array([atlas14.trend_factor_at((0.05, 0.01, atlas14.SMALLEST_AREA_MI2, 0.0), 1000.0, p) for p in aeps])

    # Act
    c0, c1, a0, _ = atlas14.fit_arf_trend(np.full(3, 1000.0), aeps, factors)

    # Assert
    assert a0 == atlas14.SMALLEST_AREA_MI2
    assert (c0, c1) == pytest.approx((0.05, 0.01), rel=1e-6)


def test_the_trend_holds_its_ends_outside_aep_0_1_to_0_5():
    # Arrange
    fit = (0.06, 0.03, 20.0, 0.0)

    # Act / Assert
    assert atlas14.trend_factor_at(fit, 900.0, 0.01) == atlas14.trend_factor_at(fit, 900.0, 0.1)
    assert atlas14.trend_factor_at(fit, 900.0, 0.9) == atlas14.trend_factor_at(fit, 900.0, 0.5)
    assert atlas14.trend_factor_at(fit, 900.0, 0.1) < atlas14.trend_factor_at(fit, 900.0, 0.2) < atlas14.trend_factor_at(fit, 900.0, 0.5)


def test_the_vectorized_weibull_depths_match_the_scalar_ones():
    # Arrange
    sample = np.random.default_rng(3).gumbel(3.0, 1.0, (45, 7))

    # Act
    found = atlas14.weibull_depths(sample, np.array(tables.ARF_AEPS))

    # Assert
    for k in range(7):
        assert found[:, k] == pytest.approx(common.weibull_anchor_depths(sample[:, k], 1.0 / np.array(tables.ARF_AEPS)), rel=1e-12)


def test_each_draw_resamples_one_year_vector_for_every_cell_and_scale(stacked):
    # Arrange
    inputs = atlas14.arf_inputs(stacked, ["West", "East", "BA"])
    index = atlas14.year_draws(inputs.cells.shape[0], 3, seed=9)

    # Act
    found = atlas14.record_arf_ratios(inputs, index[1])
    resampled = replace(inputs, cells=inputs.cells[index[1]], series=inputs.series[index[1]])

    # Assert
    assert np.array_equal(found, atlas14.record_arf_ratios(resampled))
    assert np.array_equal(index, atlas14.year_draws(inputs.cells.shape[0], 3, seed=9))
    assert not np.array_equal(index, atlas14.year_draws(inputs.cells.shape[0], 3, seed=10))


def test_the_record_ratios_match_arf_csv(stacked):
    # Arrange
    inputs = atlas14.arf_inputs(stacked, ["West", "East", "BA"])
    written = _rows(stacked, "arf.csv")

    # Act
    found = atlas14.record_arf_ratios(inputs)

    # Assert
    for j, scale in enumerate(inputs.scales):
        for k, aep in enumerate(tables.ARF_AEPS):
            assert found[j, k] == pytest.approx(float(written[(scale, aep)]["arf"]), abs=6e-5)


def test_the_bootstrap_is_reproducible_by_seed_and_read_back_from_its_cache(booted):
    # Arrange
    areas, scales = atlas14.report_scales(booted)
    area_of = {s: sum(areas[m] for m in names) for s, names in scales.items()}
    first = (booted.tables / "arf_bootstrap.csv").read_bytes()

    # Act
    model = atlas14.record_arf_model(booted, area_of)

    # Assert
    assert (booted.tables / "arf_bootstrap.csv").read_bytes() == first
    assert model.draws.shape == (60, 4)
    trend = common.read_commented_csv(booted.tables / "arf_trend.csv")[0]
    assert 0.0 <= float(trend["c1_positive_share"]) <= 1.0
    assert float(trend["c1_p05"]) <= float(trend["c1_p50"]) <= float(trend["c1_p95"])


def test_atlas14_is_reduced_by_the_central_trend_arf(booted):
    # Arrange
    areas, scales = atlas14.report_scales(booted)
    area_of = {s: sum(areas[m] for m in names) for s, names in scales.items()}
    model = atlas14.record_arf_model(booted, area_of)

    # Act / Assert
    for (scale, aep), row in _rows(booted, "atlas14.csv").items():
        assert float(row["arf"]) == pytest.approx(atlas14.trend_factor_at(model.trend, area_of[scale], aep), abs=5e-5)
        assert float(row["mean_in"]) == pytest.approx(float(row["point_in"]) * float(row["arf"]), abs=2e-3)


def test_the_ghcn_band_holds_the_arf_sampling_and_keeps_its_point(booted, stacked):
    # Arrange
    before, after = _rows(stacked, "gage_reference.csv"), _rows(booted, "gage_reference.csv")

    # Act / Assert
    # 40 realizations against 60 draws: the limits are noisy points, so the band must be wider on the whole, not at every row
    assert before.keys() == after.keys()
    widened, held = 0.0, 0.0
    for key, row in after.items():
        old = before[key]
        assert (row["point_in"], row["point_lower_in"], row["point_upper_in"]) == (old["point_in"], old["point_lower_in"], old["point_upper_in"])
        arf = float(row["arf"])
        assert float(row["mean_in"]) == pytest.approx(float(row["point_in"]) * arf, abs=2e-3)
        assert float(row["lower_in"]) < float(row["mean_in"]) < float(row["upper_in"]), key
        widened += float(row["upper_in"]) - float(row["lower_in"])
        held += (float(row["point_upper_in"]) - float(row["point_lower_in"])) * arf
    assert widened > held


def test_the_nureg_rows_carry_the_aorc_bootstrap_limits(booted):
    # Act
    rows = common.read_commented_csv(booted.tables / "arf_nureg.csv")

    # Assert
    assert rows
    for r in rows:
        assert float(r["aorc_lower"]) <= float(r["aorc_arf"]) <= float(r["aorc_upper"])
    assert "0.01" in (booted.tables / "arf_nureg.csv").read_text("utf-8").split("resolution")[1][:40]


def test_a_bootstrap_of_the_per_aep_model_is_refused():
    with pytest.raises(ValueError, match="needs model 'trend'"):
        ArfSettings(uncertainty="bootstrap")


def test_a_rerun_with_the_default_settings_removes_the_trend_tables_and_restores_the_default_ones(booted, stacked, tmp_path):
    # Arrange
    study = _copy(booted, tmp_path, arf=ArfSettings())
    shutil.copy(booted.geometry, study.geometry)
    assert (study.tables / "arf_bootstrap.csv").exists() and (study.tables / "arf_trend.csv").exists()

    # Act
    _chain(study)

    # Assert
    assert not (study.tables / "arf_bootstrap.csv").exists() and not (study.tables / "arf_trend.csv").exists()
    assert {name: _digest(study.tables / name) for name in TABLES} == DEFAULT_DIGESTS
    assert _digest(study.tables / "gage_reference.csv") == _digest(stacked.tables / "gage_reference.csv")


def test_the_trend_tables_state_the_active_settings(booted):
    # Act / Assert
    for name in ("arf_fit.csv", "gage_reference.csv"):
        assert "# arf settings: model trend, uncertainty bootstrap" in (booted.tables / name).read_text("utf-8").splitlines(), name


def test_the_fall_stays_at_least_0_across_aep_0_5_to_0_1_where_an_unconstrained_line_would_cross_it():
    # Arrange: at AEP 0.5 the ratios rise above 1 with area, at AEP 0.1 they fall steeply
    areas = np.repeat([50.0, 200.0, 800.0, 3000.0], 3)
    aeps = np.tile(tables.ARF_AEPS, 4)
    fall = {0.5: -0.02, 0.2: 0.03, 0.1: 0.09}
    factors = np.array([1.0 - fall[p] * np.log10(a / 20.0) for a, p in zip(areas, aeps, strict=True)])

    # Act
    fit = atlas14.fit_arf_trend(areas, aeps, factors)

    # Assert
    z05 = norm.ppf(0.5) - norm.ppf(0.9)
    assert fit[0] >= 0.0 and fit[0] + fit[1] * z05 >= -1e-12
    for area in (0.5, 5.0, 50.0, 500.0, 5000.0):
        for aep in (0.9, 0.5, 0.3, 0.2, 0.1, 0.01):
            assert atlas14.trend_factor_at(fit, area, aep) <= 1.0


def test_scales_all_below_the_start_value_of_a0_still_fit():
    # Arrange
    areas = np.repeat([1.0, 5.0, 20.0, 40.0], 3)
    aeps = np.tile(tables.ARF_AEPS, 4)
    factors = np.array([atlas14.trend_factor_at((0.04, 0.01, 0.5, 0.0), a, p) for a, p in zip(areas, aeps, strict=True)])

    # Act
    found = atlas14.fit_arf_trend(areas, aeps, factors)
    c, a0, _ = atlas14.fit_arf(areas[::3], factors[::3])

    # Assert
    assert found[:3] == pytest.approx((0.04, 0.01, 0.5), rel=1e-4)
    assert 0.1 <= a0 <= 40.0 and c >= 0.0


def test_when_every_draw_fails_the_nureg_limits_fall_back_to_the_central_factor():
    # Arrange
    from stochastics.frequency.huc2 import region_for_code

    fits = {a: (0.05, 20.0, 0.0) for a in tables.ARF_AEPS}
    model = atlas14.ArfModel(fits, (0.06, 0.01, 20.0, 0.0), np.full((5, 4), np.nan), 3)

    # Act
    rows, _ = atlas14.nureg_comparison(fits, {BASIN_SCALE: 1000.0}, 72.0, region_for_code("12"), model)

    # Assert
    assert model.kept == 0 and model.draw_factors(1000.0, 0.01).size == 0
    assert rows[0]["aorc_lower"] == rows[0]["aorc_arf"] == rows[0]["aorc_upper"]


def test_a_study_refuses_an_arf_block_that_is_not_arf_settings(stacked):
    with pytest.raises(TypeError, match="arf must be an ArfSettings"):
        replace(stacked, arf={"model": "trend"})


def test_the_nureg_comparison_needs_no_atlas14_file(stacked, tmp_path):
    # Arrange: the stacked study without its Atlas 14 tables, as a study without an Atlas 14 file (Duwamish) has none
    from stochastics.study.sst_steps import STEPS

    study = _copy(stacked, tmp_path, atlas14=None)
    shutil.copy(stacked.geometry, study.geometry)
    for name in ("atlas14.csv", "arf_fit.csv", "arf_nureg.csv"):
        (study.tables / name).unlink(missing_ok=True)
    steps = {s.name: s for s in STEPS}

    # Act
    reason = steps["arf_nureg"].skip(study) if steps["arf_nureg"].skip else None
    atlas14.run_nureg(study)

    # Assert: the step applies, and writes the rows the chain wrote beside Atlas 14
    assert steps["atlas14"].skip(study) and reason is None
    assert [s.name for s in STEPS][-3:] == ["arf_nureg", "parametric", "report"]  # parametric is skipped outside its design
    assert common.read_commented_csv(study.tables / "arf_nureg.csv") == common.read_commented_csv(stacked.tables / "arf_nureg.csv") != []
    assert "arf_nureg.csv" not in [p.name for p in steps["atlas14"].outputs(stacked)]


def test_a_skipped_atlas14_or_gage_step_leaves_the_shared_arf_bootstrap_for_the_comparison(booted, tmp_path):
    # Arrange: the booted study's draws, which the atlas14, gage_reference and arf_nureg steps all read back by their key
    from stochastics.study.sst_steps import STEPS

    steps = {s.name: s for s in STEPS}
    study = _copy(booted, tmp_path)
    shutil.copy(booted.geometry, study.geometry)
    before = (study.tables / "arf_bootstrap.csv").read_bytes()

    # Act
    atlas14.run_nureg(study)

    # Assert: no skipped step removes the draws, and the comparison reads them back rather than drawing again
    for name in ("atlas14", "gage_reference"):
        assert "arf_bootstrap.csv" not in [path.name for path in steps[name].outputs(study)]
    assert (study.tables / "arf_bootstrap.csv").read_bytes() == before


def test_the_nureg_comparison_is_skipped_with_its_reason_when_the_tables_hold_no_record_arf(stacked, tmp_path):
    # Arrange
    from stochastics.study.sst_steps import STEPS

    step = next(s for s in STEPS if s.name == "arf_nureg")
    study = _copy(stacked, tmp_path)

    # Act
    held = step.skip(study)
    (study.tables / "arf.csv").unlink()
    missing = step.skip(study)

    # Assert
    assert held is None
    assert missing is not None and "arf.csv" in missing


def test_a_nureg_comparison_without_atlas14_names_the_fit_it_reads(stacked, tmp_path):
    # Arrange
    study = _copy(stacked, tmp_path, atlas14=None)
    shutil.copy(stacked.geometry, study.geometry)
    (study.tables / "arf_fit.csv").unlink(missing_ok=True)

    # Act
    atlas14.run_nureg(study)

    # Assert: the header names the record's ARF it fitted, not a table the skipped atlas14 step would have written
    text = (study.tables / "arf_nureg.csv").read_text("utf-8")
    assert "the record's ARF (fitted through arf.csv)" in text and "atlas14 step" not in text
