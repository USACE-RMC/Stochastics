"""The report's grading against the SST's own draws: the merged checks, multiplicity, the analytic nulls and the labels."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("stochastics")

from stochastics.study.report import checks as K
from stochastics.study.report import nonparametric_sst as B
from stochastics.study.report import nonparametric_sst_rules as F
from stochastics.study.sst import SstRecipe

from test_report_nonparametric_sst import LAW, VARIANT, _write


def _flags(metrics: dict) -> dict[str, str]:
    """Return the graded checks that warn or fail, by key."""
    return {c.key: c.status for c in F.evaluate(metrics, SstRecipe()) if c.status in (K.WARN, K.FAIL)}


def test_a_catalog_too_thin_near_two_inches_fails_once_and_only_once():
    # Arrange: every view of the one defect the old checks graded five times, and the new check's p.
    defect = {"anchor_rate_ratio": 1.63, "rate_method_ratio": 1.4, "shape_p": 0.001, "gev_share": 0.6, "storm_rain_percent": 25.0,
              "frequency_slope_percent": 12.0, "shape_null_p": 0.002}

    # Act
    flags = _flags(defect)

    # Assert
    assert flags == {"rate-depth-shape": K.FAIL}


def test_the_merged_checks_read_their_family_p_from_the_null_table(basin):
    # Act
    found = B.metrics(B.load(basin))

    # Assert
    assert found["shape_null_p"] == pytest.approx(0.5)
    assert found["subbasin_null_p"] == pytest.approx(0.6)


def test_without_the_null_table_the_merged_checks_are_not_made(own_basin):
    # Arrange
    (own_basin / "sst" / "rainfall" / "null_checks.csv").unlink()

    # Act
    checks = {c.key: c.status for c in B.load(own_basin).checks}

    # Assert
    assert checks["rate-depth-shape"] == K.NOT_AVAILABLE and checks["subbasin-conformance"] == K.NOT_AVAILABLE


def test_equal_seasonal_shares_pass_the_season_check(basin):
    # Act
    statistic, p = B.season_share_test(B.load(basin))

    # Assert
    assert statistic == pytest.approx(0.0, abs=1e-12) and p == pytest.approx(1.0)


def _season(folder, record_summer: float, dispersion: float) -> None:
    """Write a season table whose record puts ``record_summer`` of its storms a month into summer, and the dispersion at 2 in."""
    rows = [["por", "", 2, m, record_summer if m in (6, 7, 8) else 0.1] for m in range(1, 13)]
    rows += [[VARIANT, LAW, 2, m, 0.3] for m in range(1, 13)]
    _write(folder, "season", ["variant", "law", "depth_above_in", "month", "per_year"], rows)
    _write(folder, "dispersion", ["scale", "depth_above_in", "mean", "dispersion", "p", "none_observed", "none_poisson"],
           [["BA", d, 1.5, dispersion, 0.4, 0.2, 0.22] for d in (2, 3)])


def test_a_record_storm_season_the_sst_lacks_fails_and_clustering_softens_it(own_basin):
    # Arrange
    folder = own_basin / "sst" / "rainfall"
    _season(folder, 1.0, 1.0)
    poisson = B.season_share_test(B.load(own_basin))
    _season(folder, 1.0, 3.0)
    clustered = B.season_share_test(B.load(own_basin))

    # Assert
    assert poisson[1] < 0.001
    assert clustered[0] == pytest.approx(poisson[0] / 3.0)
    assert clustered[1] > poisson[1]


@pytest.mark.parametrize("misses, k, expected", [(0, 12, 1.0), (1, 12, 1.0 - 0.9**12), (3, 3, 0.001)])
def test_the_scales_check_is_the_binomial_chance_of_as_many_misses(misses, k, expected):
    # Arrange
    rows = [{"scale": "BA", "ratio_p05": "0.9", "ratio_p95": "1.1"}]
    rows += [{"scale": f"G{j}", "ratio_p05": "1.2" if j < misses else "0.9", "ratio_p95": "1.5" if j < misses else "1.1"} for j in range(k)]

    # Act / Assert
    assert B.scales_binomial_p(rows) == pytest.approx(expected)


def test_the_scales_check_is_not_made_with_the_basin_alone(own_basin):
    # Arrange
    folder = own_basin / "sst" / "rainfall"
    _write(folder, "lambda_scales", ["variant", "law", "scale", "g6", "g6_ratio", "ratio_p05", "ratio_p95", "mle", "mle_p05", "mle_p95", "shape_p"],
           [[VARIANT, LAW, "BA", 7.5, 1.0, 1.0, 1.0, 7.6, 7.0, 8.0, 0.5]])

    # Act
    found = B.metrics(B.load(own_basin))

    # Assert
    assert "scales_off_p" not in found


@pytest.mark.parametrize("p, status", [(0.3, K.PASS), (0.01, K.FAIL)])
def test_a_large_dispersion_is_flagged_only_when_the_record_shows_it(p, status):
    # Act
    check = {c.key: c for c in F.evaluate({"dispersion": 3.0, "dispersion_p": p}, SstRecipe())}["dispersion"]

    # Assert
    assert check.status == status
    assert (check.fix == "") == (status == K.PASS)


def test_atlas14_checks_are_named_not_independent_only_under_an_atlas14_grid():
    # Act
    under = {c.key: c.title for c in F.evaluate({"atlas14_inside": 0.9, "atlas14_normalized": 1.0}, SstRecipe())}
    apart = {c.key: c.title for c in F.evaluate({"atlas14_inside": 0.9}, SstRecipe())}

    # Assert
    assert under["atlas14-inside"].endswith(F.NOT_INDEPENDENT) and under["atlas14-median"].endswith(F.NOT_INDEPENDENT)
    assert not apart["atlas14-inside"].endswith(F.NOT_INDEPENDENT)
    assert not under["ghcn-inside"].endswith(F.NOT_INDEPENDENT)


def test_the_fixture_measure_is_atlas14_normalized(basin):
    # Act / Assert
    assert B.metrics(B.load(basin)).get("atlas14_normalized") == 1.0


def test_pet_on_the_same_dates_reads_as_a_percent_of_the_years_mean_pet(own_basin):
    # Arrange: a small winter PET, 0.2 in, that the SST doubles; the year's mean PET is 2.0 in.
    folder = own_basin / "sst" / "rainfall"
    values = {"DJF": 0.2, "MAM": 2.6, "JJA": 3.6, "SON": 1.6}
    rows = [[src, "BA", season, "pet28", 50, (2 * v if src == f"sst_all_{LAW}" and season == "DJF" else v)]
            for src in ("same_dates", f"sst_all_{LAW}") for season, v in values.items()]
    _write(folder, f"met_quantiles_{VARIANT}", ["source", "region", "season", "field", "percent", "value"], rows)

    # Act
    found = B.metrics(B.load(own_basin))

    # Assert: 0.2 in of 2.0 in is 10 %, not the 100 % of the winter's own PET.
    assert found["same_date_pet_percent"] == pytest.approx(10.0)


def test_the_grid_spread_is_scaled_from_half_records_to_the_full_record(basin):
    # Act / Assert: the fixture's curve_spread_max is 2.0.
    assert B.metrics(B.load(basin))["grid_spread_percent"] == pytest.approx(1.0)


def test_the_scales_check_is_left_out_with_the_basin_alone(own_basin):
    # Arrange
    folder = own_basin / "sst" / "rainfall"
    _write(folder, "lambda_scales", ["variant", "law", "scale", "g6", "g6_ratio", "ratio_p05", "ratio_p95", "mle", "mle_p05", "mle_p95", "shape_p"],
           [[VARIANT, LAW, "BA", 7.5, 1.0, 1.0, 1.0, 7.6, 7.0, 8.0, 0.5]])

    # Act
    keys = {c.key for c in B.load(own_basin).checks}

    # Assert
    assert "scales" not in keys


def test_record_storms_in_a_season_the_sst_never_visits_fail_the_season_check(own_basin):
    # Arrange: the record's storms spread over the year; the SST has none in winter.
    folder = own_basin / "sst" / "rainfall"
    rows = [["por", "", 2, m, 0.3] for m in range(1, 13)] + [[VARIANT, LAW, 2, m, 0.0 if m in (12, 1, 2) else 0.4] for m in range(1, 13)]
    _write(folder, "season", ["variant", "law", "depth_above_in", "month", "per_year"], rows)

    # Act
    statistic, p = B.season_share_test(B.load(own_basin))

    # Assert
    assert math.isinf(statistic) and p == 0.0


def _nureg(folder, rows, header=()) -> None:
    """Write ``arf_nureg.csv``."""
    _write(folder, "arf_nureg", ["scale", "area_mi2", "aep", "duration_hours", "family", "region", "aorc_arf", "nureg_arf", "difference"], rows, header)


def test_the_nureg_comparison_shows_the_largest_gap_over_the_basin_and_gages_and_is_never_graded(own_basin):
    # Arrange: a sub-basin's larger gap is left out of the row.
    folder = own_basin / "sst" / "rainfall"
    _nureg(folder, [["BA", 780, 0.01, 72, "hundred_year_three_day", "12", 0.80, 0.86, -0.06],
                    ["G1", 210, 0.01, 72, "hundred_year_three_day", "12", 0.95, 0.93, 0.02],
                    ["SB12", 120, 0.01, 72, "hundred_year_three_day", "12", 0.60, 0.95, -0.35]])

    # Act
    data = B.load(own_basin)
    check = {c.key: c for c in data.checks}["arf-nureg"]

    # Assert
    assert B.metrics(data)["arf_nureg_difference"] == pytest.approx(0.06)
    assert check.status == K.INFO


def test_a_nureg_comparison_that_could_not_be_made_reads_its_reason(own_basin):
    # Arrange
    _nureg(own_basin / "sst" / "rainfall", [], ("na: the basin lies outside HUC-2 regions 01–18, where NUREG/CR-7271 publishes no factors",))

    # Act
    data = B.load(own_basin)

    # Assert
    assert math.isnan(B.metrics(data)["arf_nureg_difference"])
    assert "outside HUC-2" in B.not_checked_reasons(data)["arf-nureg"]


def test_without_the_nureg_table_the_comparison_is_left_out(own_basin):
    # Act
    keys = {c.key for c in B.load(own_basin).checks}

    # Assert
    assert "arf-nureg" not in keys


def test_the_arf_section_overlays_the_nureg_factors_on_the_record_curve(own_basin):
    # Arrange
    _nureg(own_basin / "sst" / "rainfall", [["BA", 780, 0.01, 72, "hundred_year_three_day", "12", 0.80, 0.86, -0.06]])

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert 'data-role="arf-nureg"' in page and "NUREG/CR-7271" in page


def _trend(folder, booted: bool) -> None:
    """Write the trend rows of ``arf_fit.csv``, ``arf_trend.csv`` and, when ``booted``, ``arf_bootstrap.csv``."""
    _write(folder, "arf_fit", ["aep", "c", "a0_mi2", "rmse", "scales", "model"],
           [[a, 0.05, 20.0, 0.02, 3, "per-aep"] for a in (0.5, 0.1)] + [[a, c, 25.0, 0.03, 3, "trend"] for a, c in ((0.5, 0.04), (0.1, 0.06))],
           (f"arf settings: model trend, uncertainty {'bootstrap' if booted else 'none'}",))
    spread = [60, 0, -0.01, 0.015, 0.04, 0.8] if booted else ["", "", "", "", "", ""]
    _write(folder, "arf_trend", ["c0", "c1", "a0_mi2", "rmse", "scales", "draws", "failed", "c1_p05", "c1_p50", "c1_p95", "c1_positive_share"],
           [[0.06, 0.0156, 25.0, 0.03, 3, *spread]])
    if booted:
        _write(folder, "arf_bootstrap", ["draw", "c0", "c1", "a0_mi2", "rmse"], [[k, 0.05 + 0.0005 * k, 0.01, 25.0, 0.03] for k in range(40)])


def test_the_arf_section_shows_the_trend_its_band_and_the_slope_share(own_basin):
    # Arrange
    folder = own_basin / "sst" / "rainfall"
    _trend(folder, booted=True)
    _write(folder, "arf_nureg", ["scale", "area_mi2", "aep", "duration_hours", "family", "region", "aorc_arf", "nureg_arf", "difference", "aorc_lower", "aorc_upper"],
           [["BA", 780, 0.01, 72, "hundred_year_three_day", "12", 0.80, 0.86, -0.06, 0.74, 0.85]])

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert "c, trend (used)" in page and "Draws with c<sub>1</sub> &gt; 0" in page and "80%" in page
    assert "±0.01" in page and "0.740 to 0.850" in page


def test_the_trend_without_its_bootstrap_draws_no_band(own_basin):
    # Arrange
    _trend(own_basin / "sst" / "rainfall", booted=False)

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert "c, trend (used)" in page and "bootstrap band" not in page


def test_a_bootstrap_table_left_by_an_earlier_run_draws_no_band(own_basin):
    # Arrange: this run's arf_fit.csv states no bootstrap, but an earlier run's draws remain
    folder = own_basin / "sst" / "rainfall"
    _trend(folder, booted=True)
    _write(folder, "arf_fit", ["aep", "c", "a0_mi2", "rmse", "scales"], [[a, 0.05, 20.0, 0.02, 3] for a in (0.5, 0.1)])
    (folder / "arf_trend.csv").unlink()

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert "bootstrap band" not in page and "c, trend (used)" not in page and "Draws with c<sub>1</sub>" not in page
