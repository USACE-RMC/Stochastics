"""The Nonparametric SST Report on a synthetic basin whose counts differ from any study, with its tables removed one by one."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import pytest

pytest.importorskip("stochastics")


from stochastics.study.setup import BasinSetup
from stochastics.study.sst import SstRecipe

from stochastics.study.report import basin_map
from stochastics.study.report import charts as R
from stochastics.study.report import checks as K
from stochastics.study.report import nonparametric_sst as B

VARIANT, LAW, SUBBASINS, YEARS, HOURS = "atlas14-100-qc", "seasonal", 12, 30, 24
SEASONS = ("DJF", "MAM", "JJA", "SON")
SOURCES = ("por_storms", "por_climate", "same_dates", f"sst_all_{LAW}", f"sst_deep_{LAW}")
GAGE_FACTORS = {"BA": 1.0, "G1": 0.8, "SB01": 1.07}


def _write(folder: Path, name: str, columns: list[str], rows: list[list], header: tuple[str, ...] = ()) -> None:
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        for line in header:
            stream.write(f"# {line}\n")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def write_basin(root: Path) -> Path:
    """Write every table of the contract for a basin of 12 sub-basins, two gages, 30 years and 24-hour storms."""
    folder = root / "sst" / "rainfall"
    folder.mkdir(parents=True)
    (root / "gis").mkdir()
    subs = [f"SB{i:02d}" for i in range(1, SUBBASINS + 1)]
    gages = {"G1": subs[:6], "G2": subs[:3]}
    groups = {"BA": subs, **gages}
    areas = {s: 10.0 * (i + 1) for i, s in enumerate(subs)}
    scales = [*subs, *groups]

    def area(scale: str) -> float:
        return sum(areas[s] for s in groups[scale]) if scale in groups else areas[scale]

    (root / "basin_setup.json").write_text(json.dumps({"basin": "Test River", "short_name": "Test", "record": "Gage grid", "record_period": "1991-2020", "record_years": YEARS}), "utf-8")
    def ring(i):
        return [[[i * 100, 0], [i * 100 + 90, 0], [i * 100 + 90, 90], [i * 100, 90], [i * 100, 0]]]
    (root / "gis" / "map.json").write_text(json.dumps({"subbasins": {s: ring(i) for i, s in enumerate(subs)}, "gages": [{"site": "1", "label": "Gage One"}, {"site": "2", "label": "Gage Two"}]}), "utf-8")
    _write(folder, "scales", ["scale", "gage", "subbasin", "area_mi2"], [[g, "1" if g == "G1" else "2" if g == "G2" else "Test River", s, areas[s]] for g, ss in groups.items() for s in ss])
    _write(folder, "por_ams", ["scale", "year", "ams_in", "ams_found_in", "month"], [[s, 1991 + y, 2.0 + 0.1 * y, 2.5 + 0.1 * y if y == 3 else 2.0 + 0.1 * y, 6] for s in scales for y in range(YEARS)])
    _write(folder, "curves", ["variant", "law", "scale", "aep", "depth_in"], [[VARIANT, LAW, s, a, d] for s in scales for a, d in ((0.9, 1.5), (0.5, 3.0), (0.1, 5.0), (0.01, 8.0))],
           ("curve: exact, first bin edge at or below the AEP, bin 0.01 in; ends at the deepest pair",))
    _write(folder, "bands", ["variant", "law", "scale", "aep", "lower_in", "upper_in"], [[VARIANT, LAW, s, a, 1.0 + a, 9.0 + a] for s in scales for a in (0.9, 0.5, 0.1, 0.02, 0.01)])
    _write(folder, "anchors", ["variant", "law", "scale", "aep", "sst_in", "por_in", "ratio"], [[VARIANT, LAW, s, a, 3.1, 3.0, 1.033] for s in scales for a in (0.5, 0.2, 0.1, 0.04)])
    field = {f"{VARIANT}/{LAW}": {"field_p": 0.5, "null_median": 1.0, "sites": SUBBASINS, "sites_below": 1}}
    _write(folder, "gof", ["variant", "law", "scale", "ks", "ks_p", "ad", "ad_p", "inside_band"], [[VARIANT, LAW, s, 0.1, 0.5, 1.0, 0.5, 0.97] for s in scales], (f"field: {json.dumps(field)}",))
    _write(folder, "summary", ["variant", "law", "scale", "area_mi2", "por_max_in", "por_max_year", "sst_max_in", "por_point_max_in", "sst_point_max_in"],
           [[VARIANT, LAW, s, area(s), 5.0, 2001, 20.0, 9.0, 30.0] for s in scales])
    _write(folder, "tcap", ["variant", "law", "scale", "area_mi2", "p_hit", "t_cap_point_years", "t_cap_weighted_years"],
           [[VARIANT, LAW, s, area(s) if s != "Point" else 0.4, 0.01, 2000, 2500] for s in ("BA", "G1", "G2", "Point")])
    _write(folder, "run_settings", ["variant", "law", "storms", "placements", "duration_hours", "record_years", "lambda_per_year", "weight_min", "weight_max"], [[VARIANT, LAW, 210, 900, HOURS, 30.5, 7.5, 0.5, 1.5]])
    _write(folder, f"rain_volume_{VARIANT}", ["source", "depth_above_in", "storms_per_year", "inches_per_year"], [[src, d, 3.0, 9.0] for src in ("por", f"sst_{LAW}") for d in (2, 3)])
    _write(folder, f"met_quantiles_{VARIANT}", ["source", "region", "season", "field", "percent", "value"],
           [[src, "BA", season, f, p, 50.0 + p / 10] for src in SOURCES for season in ("All", *SEASONS) for f in ("t7", "t28", "pet7", "pet28") for p in (25, 50, 75)])
    _write(folder, f"met_density_{VARIANT}", ["source", "region", "season", "field", "value", "density"],
           [[src, "BA", season, f, v, 0.1] for src in SOURCES for season in SEASONS for f in ("t7", "pet7") for v in (40, 45, 50)])
    _write(folder, f"met_monthly_{VARIANT}", ["source", "region", "month", "t7_f", "t28_f", "t28_sd_f", "pet7_in", "pet28_in", "weight"],
           [[src, "BA", m, 60, 61, 3, 0.5, 2.0, 0.1] for src in SOURCES for m in range(1, 13)])
    _write(folder, "season", ["variant", "law", "depth_above_in", "month", "per_year"], [[v, law, d, m, 0.3] for v, law in (("por", ""), (VARIANT, LAW)) for d in (2, 3) for m in range(1, 13)])
    _write(folder, "timing", ["source", "storms", "peak_24h_share_p25", "peak_24h_share_p50", "peak_24h_share_p75", "peak_hour_share_p50"],
           [["por", 40, 0.5, 0.6, 0.7, 0.1], ["catalog, median placement", 210, 0.5, 0.62, 0.7, 0.1]])
    _write(folder, "structure", ["variant", "law", "subbasin", "area_mi2", "ratio"], [[v, law, s, areas[s], 0.9] for v, law in (("por", ""), (VARIANT, LAW)) for s in subs])
    pairs = [(i, j) for i in range(SUBBASINS) for j in range(i + 1, SUBBASINS)]
    _write(folder, "correlation", ["variant", "law", "kind", "a", "b", "distance_km", "r"],
           [[v, law, kind, i, j, 10.0 * (j - i), 0.9 - 0.02 * (j - i)] for v, law in (("por", ""), (VARIANT, LAW)) for kind in ("ams", "event") for i, j in pairs],
           ("pairs: kind ams: Pearson correlation of the annual maxima (SST: 5000 seeded Poisson years)",))
    _write(folder, "correlation_fits", ["variant", "law", "kind", "c", "length_km", "rmse", "mean_r"], [[v, law, kind, 1.0, 200.0, 0.05, 0.7] for v, law in (("por", ""), (VARIANT, LAW)) for kind in ("ams", "event")])
    _write(folder, "arf", ["variant", "scale", "aep", "arf"], [[v, s, a, 0.9] for v in ("por", VARIANT) for s in scales for a in (0.5, 0.1)])
    aeps = (0.5, 0.1, 0.02, 0.01)
    _write(folder, "arf_fit", ["aep", "c", "a0_mi2", "rmse", "scales"], [[a, 0.05, 20.0, 0.02, len(scales)] for a in (0.5, 0.1)])
    _write(folder, "atlas14", ["scale", "aep", "point_in", "point_lower_in", "point_upper_in", "arf", "mean_in", "lower_in", "upper_in"],
           [[s, a, d, d - 1, d + 1, 0.9, 0.9 * d, 0.9 * (d - 1), 0.9 * (d + 1)] for s in scales for a, d in zip(aeps, (3.0, 5.0, 7.0, 8.0), strict=True)],
           ("source: Atlas 14 Test Volume, annual maximum series",))
    # The gages cover the basin, one gage scale and one sub-basin, each a constant factor of the SST curve: on it, 20 % below it and 7 % above it.
    _write(folder, "gage_reference", ["scale", "aep", "point_in", "point_lower_in", "point_upper_in", "arf", "mean_in", "lower_in", "upper_in"],
           [[s, a, d, d, d, 1.0, f * d, 0.9 * f * d, 1.1 * f * d] for s, f in GAGE_FACTORS.items() for a, d in ((0.9, 1.5), (0.5, 3.0), (0.1, 5.0), (0.01, 8.0))],
           ("point: the regional GEV curve of 20 gauges in the domain times the scale's prism index",))
    _write(folder, "gage_coverage", ["scale", "area_mi2", "cells", "prism_missing_cells", "reason"],
           [[s, area(s), 12, 0, ""] for s in GAGE_FACTORS] + [[subs[1], area(subs[1]), 0, 0, "the sub-basin covers no sampling cell"]])
    _write(folder, "erl", ["years", "placements", "rho", "tau2", "v", "h", "erl_years", "dependence_years", "ceiling_years", "lower_years", "upper_years", "detrended_years"],
           [[45, 1397, 0.176, 0.00049, 0.00047, 1.04, 70.7, 255.1, 88.3, 56.1, 255.1, 75.8]])
    _write(folder, "erl_radial", ["radius_km", "placements", "rho", "h", "erl_years", "dependence_years"], [[0, 1, 1.0, 0.0, 45.0, 45.0], [300, 256, 0.411, 0.14, 85.6, 109.6], ["", 1397, 0.176, 1.04, 70.7, 255.1]])
    _write(folder, "lmoments", ["variant", "law", "scale", "l1", "l_cv", "t3", "t4", "discordancy"], [[v, law, s, 3.0, 0.2, 0.2, 0.15, 1.0] for v, law in (("por", ""), (VARIANT, LAW)) for s in subs]
           + [[v, law, "BA", 3.2, 0.2, 0.2, 0.163, ""] for v, law in (("por", ""), (VARIANT, LAW))])
    _write(folder, "homogeneity", ["band", "sites", "mean_ams_in", "l_cv", "t3", "t4", "mean_day", "discordant_share", "h1"], [["0-100 km", 9, 3.0, 0.2, 0.2, 0.15, 200, 0.0, 0.5]])
    _write(folder, "domain_map", ["row", "column", "in_domain", "distance_km", "mean_ams_in", "l_cv", "l_skew", "mean_day", "concentration", "atlas14_100_in", "aorc_2_in", "aorc_10_in",
                                    "aorc_mean_in"],
           [[5 * i, 5 * j, 1, 10, 3.0 + i, 0.2 + 0.01 * j, 0.1, 100 + 30 * i, 0.5, 9.0 + j, 3.0, 5.4, 3.1] for i in range(3) for j in range(3)])
    _write(folder, "grid_stability", ["grid", "grid_rms_percent", "basin_rms_percent", "curve_spread_median", "curve_spread_max", "lambda_spread"], [["atlas14-100", 3.0, 2.0, 1.0, 2.0, 1.0]])
    _write(folder, "lambda_anchors", ["variant", "law", "anchor_t_years", "anchor_depth_in", "severity", "lambda_t_per_year", "in_set"],
           [[VARIANT, LAW, t, 3.0, 0.1, 7.5, in_set] for t, in_set in ((3, "True"), (7, "True"), (15, "False"))])
    _write(folder, "lambda_scales", ["variant", "law", "scale", "g6", "g6_ratio", "ratio_p05", "ratio_p95", "mle", "mle_p05", "mle_p95", "shape_p"],
           [[VARIANT, LAW, s, 7.5, 1.0, 0.9, 1.1, 7.6, 7.0, 8.0, 0.5] for s in groups])
    _write(folder, "rate_curves", ["variant", "law", "scale", "depth_in", "per_year"], [[v, law, s, d, 8.0 / d] for v, law in (("por", ""), (VARIANT, LAW)) for s in groups for d in (1, 2, 4, 15)])
    _write(folder, "por_storm_counts", ["scale", "depth_above_in", "water_year", "storms"], [["BA", d, 1991 + y, y % 4] for d in (2, 3) for y in range(YEARS)])
    _write(folder, "dispersion", ["scale", "depth_above_in", "mean", "dispersion", "p", "none_observed", "none_poisson"], [[s, d, 1.5, 1.1, 0.4, 0.2, 0.22] for s in groups for d in (2, 3)])
    _write(folder, "null_checks", ["variant", "law", "check", "scale", "observed", "null_p05", "null_p50", "null_p95", "p", "p_family"],
           [[VARIANT, LAW, "shape", "BA", 1.0, 0.1, 1.0, 5.0, 0.5, 0.5]] + [[VARIANT, LAW, "subbasins", s, 0.8, 0.3, 0.8, 2.5, 0.5, 0.6] for s in ["BA", *subs]])
    _write(folder, "qaqc_rules", ["rule","severity", "identified", "corrected", "storms", "largest_in"], [["hard_limit", "error", 2, 2, 1, 20.0], ["other_rule", "warning", 1, 0, 1, ""]])
    _write(folder, "qaqc_checks", ["check", "result", "detail"], [["Non-finite values", "pass", "none"], ["Other", "unheard of", "x"]])
    _write(folder, "qaqc_storms", ["storm", "storm_date", "errors", "warnings", "largest_found_in", "largest_after_in"], [[1, "2001-06-01", 2, 0, 20.0, 5.0]])
    _write(folder, "qaqc_effect", ["scale", "aep", "found_in", "corrected_in", "change_percent"], [["BA", 0.5, 3.1, 3.0, -3.2], ["G1", 0, 9.0, 8.0, -11.1]])
    _write(folder, "record_patch", ["stamp", "subbasin", "found_in", "written_in"], [["2001-06-01T01:00", "SB01", 5.0, 1.0]])
    (folder / "normal_grids.json").write_text(json.dumps({"spikes_replaced": {"2001": 3}}), "utf-8")
    (folder / "qaqc_settings.json").write_text(json.dumps({"settings": {"hourly_hard_limit_in": 15.0}}), "utf-8")
    return root


@pytest.fixture(scope="module")
def basin(tmp_path_factory) -> Path:
    return write_basin(tmp_path_factory.mktemp("basin"))


@pytest.fixture
def own_basin(tmp_path) -> Path:
    return write_basin(tmp_path)


def sized_setup(root: Path, **sizes) -> BasinSetup:
    return BasinSetup(**json.loads((root / "basin_setup.json").read_text("utf-8")), **sizes)


def test_the_page_prints_this_basins_counts_and_no_others(basin):
    # Arrange: the recipe the tables were built with, so its settings in Run setup are this basin's too.
    recipe = SstRecipe.from_dict({"critical_duration_hours": 24, "sampling": {"rainfall": {"years": 5000}}})

    # Act
    page = B.build_report(basin, recipe, setup=sized_setup(basin, cell_km=1.0, lattice_stride=5))

    # Assert: each number comes from the setup and the tables.
    for text in ("All 12 sub-basins", "Every pair of the 12 sub-basins", "the deepest annual maximum in 30 years", "the record's from 30 years", "the 30 annual maxima of one 1-km cell",
                 "Sites on a 5-km lattice", "One 1-km cell", "deepest 24-hour depth on any 1-km cell", "its 1-km cells", "5,000 seeded Poisson years", "24-hour depth (in)",
                 "Mean 24-hour annual maximum", "T = 3 and 7 years", "reads two order statistics", "24-hour basin depth", "0.01-in bin edges"):
        assert text in page, text
    for text in ("43", "45 ", "72-hour", "4-km", "48-km", "20,000", "Trinity", "catalog_qaqc", "forcing_checks", "G6", "Poisson model stays"):
        assert not re.search(rf"(?<![\d.#a-f]){re.escape(text)}(?![\d.])", re.sub(r"<style>.*?</style>", "", page, flags=re.DOTALL)), text


def test_conformance_draws_the_sst_and_atlas14_with_their_limits(basin):
    # Act
    page = B.build_report(basin)

    # Assert: the SST's shaded limits, Atlas 14 as points with error bars, the source named, the driver stated.
    assert 'id="conformance"' in page
    assert 'class="band-os"' in page and 'class="err-a14"' in page and 'class="pt-a14"' in page
    assert 'class="ln-a14" fill="none" d="M' not in page.split('id="basin"')[1].split('id="depth-area"')[0]
    assert "Atlas 14 Test Volume" in page and "storm-count rate interval, effective record" in page
    assert "15 of 15" in page


def test_an_error_bar_cap_on_the_edge_of_the_chart_stops_at_the_frame(basin):
    # Arrange
    data = B.load(basin)

    # Act: a point at the rare end of the axis.
    chart = B.frequency_chart(data, "BA", "label", lines=[], fills=[], bars=[("a14", [(B.AEP_MIN, 5.0, 4.0, 6.0)])])

    # Assert
    path = re.search(r'class="err-a14" d="([^"]+)"', chart)[1]
    assert max(float(x) for x in re.findall(r"[ML]([\d.]+) ", path)) <= R.W - R.MR


def test_limits_that_do_not_touch_do_not_count_as_overlap(own_basin):
    # Arrange: move the SST's limits clear above every Atlas 14 upper limit.
    path = own_basin / "sst" / "rainfall" / "bands.csv"
    lines = [re.sub(r",([\d.]+),([\d.]+)$", lambda m: f",{float(m[1]) + 50},{float(m[2]) + 50}", line) for line in path.read_text("utf-8").splitlines()]
    path.write_text("\n".join(lines) + "\n", "utf-8")

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert "0 of 15" in page


def test_the_range_takes_its_years_from_the_effective_record_length(own_basin):
    # Act
    data = B.load(own_basin)
    page = B.build_report(own_basin)

    # Assert
    assert B.band_years(data) == 71
    assert "effective record 71 years" in B.record_key(data)
    assert "Effective record length</th><td" in page and "71 years" in page


def test_without_an_effective_record_length_the_range_takes_the_records_years(own_basin):
    # Arrange
    (own_basin / "sst" / "rainfall" / "erl.csv").unlink()

    # Act
    data = B.load(own_basin)
    page = B.build_report(own_basin)

    # Assert
    assert B.band_years(data) == data.setup.record_years
    assert 'id="erl"' not in page


def test_an_empty_effective_record_length_cell_falls_back_to_the_records_years(own_basin):
    # Arrange
    path = own_basin / "sst" / "rainfall" / "erl.csv"
    text = path.read_text(encoding="utf-8").replace(",70.7,255.1,88.3,", ",,255.1,88.3,")
    path.write_text(text, encoding="utf-8")

    # Act
    data = B.load(own_basin)
    page = B.build_report(own_basin)

    # Assert
    assert B.band_years(data) == data.setup.record_years
    assert 'id="erl"' not in page


def test_a_curve_value_between_a_zero_and_a_positive_depth_is_nan():
    # Act / Assert
    assert math.isnan(B._at([(0.5, 0.0), (0.02, 4.0)], 0.1))
    assert B._at([(0.5, 2.0), (0.02, 4.0)], 0.5) == pytest.approx(2.0)


def test_the_report_reads_in_order_and_draws_one_set_of_frequency_charts(own_basin):
    # Act
    page = B.build_report(own_basin)

    # Assert
    order = [page.index(f'id="{a}"') for a in ("setup", "catalog", "quality", "erl", "arrival", "conformance", "basin", "depth-area", "season", "method")]
    assert order == sorted(order)
    data = B.load(own_basin)
    assert page.count('data-role="freq-rain"') == len(data.scales) + len(data.subbasins) - ("BA" in data.subbasins)


def test_a_frequency_chart_marks_the_catalogs_deepest_pair_from_the_summary(own_basin):
    # Arrange: the catalog's deepest pair at the basin lies inside the chart, below the range's largest upper limit
    path = own_basin / "sst" / "rainfall" / "summary.csv"
    lines = path.read_text("utf-8").splitlines(keepends=True)
    lines = [line.replace(",20.0,", ",8.5,") if line.startswith(f"{VARIANT},{LAW},BA,") else line for line in lines]
    path.write_text("".join(lines), "utf-8", newline="")
    data = B.load(own_basin)
    upper = max(b for _, _, b in data.bands[(VARIANT, LAW, "BA")])

    # Act
    chart = B.frequency_chart(data, "BA", "L")

    # Assert
    assert "Catalog maximum 8.5 in" in chart and f"Catalog maximum {upper:.1f} in" not in chart
    assert "Catalog maximum" not in B.frequency_chart(data, "BA", "L", fills=[])


def test_every_sst_limit_comes_from_one_driver(own_basin):
    # Arrange: a stray limits table no chart may read.
    folder = own_basin / "sst" / "rainfall"
    without = B.build_report(own_basin)
    (folder / "bootstrap.csv").write_text(f"variant,law,scale,aep,lower_in,upper_in\n{VARIANT},{LAW},BA,0.1,0.001,99.0\n", "utf-8")
    data = B.load(own_basin)

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert B.frequency_chart(data, "BA", "L").count('class="band-os"') == 1
    assert B._scale_card(data, "BA", "T", "S").count('class="band-os"') == 1
    assert "fill-src" not in B.build_report(own_basin).split("</style>")[1]
    assert page == without
    assert "every SST limit on this page" in page and "order statistics" in page


def test_a_basin_without_atlas14_keeps_the_part_and_drops_its_curves(own_basin):
    # Arrange
    (own_basin / "sst" / "rainfall" / "atlas14.csv").unlink()

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert 'id="conformance"' in page and 'class="pt-a14"' not in page.split("<style")[0] + page.split("</style>")[1]


def test_the_effective_record_length_section_states_the_measure_and_its_outward_reading(basin):
    # Act
    page = B.build_report(basin)

    # Assert
    assert 'id="erl"' in page and "ERL = Y (1 − ρ̄ + H) / (ρ̄ (1 − ρ̄) + H)" in page
    assert "Effective record length by domain radius" in page
    assert "has not been tested on a second basin" in page


def test_a_failed_test_c_takes_the_place_of_the_untested_wording(own_basin):
    # Arrange
    _write(own_basin / "sst" / "rainfall", "erl_test_c", ["arrangement", "graded", "h", "mix_beats_both"], [["0-1-2", "yes", 0, "no"], ["0-2-1", "", 0.5, "yes"]])

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert "It failed test C on this basin" in page and "the mix was the pool" in page
    assert "has not been tested on a second basin" not in page


def test_a_passed_test_c_is_stated(own_basin):
    # Arrange
    _write(own_basin / "sst" / "rainfall", "erl_test_c", ["arrangement", "graded", "h", "mix_beats_both"], [["0-1-2", "yes", 0.4, "yes"]])

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert "it passed test C on this basin" in page and "It failed test C" not in page


def test_a_basin_only_run_says_it_shows_the_basin_average_only(own_basin):
    # Arrange: one scale, as a study with no sub-basins writes it.
    _write(own_basin / "sst" / "rainfall", "scales", ["scale", "gage", "subbasin", "area_mi2"], [["BA", "Test River", "Whole", 780.0]])

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert "the study names no sub-basins" in page
    assert "All 0 sub-basins" not in page


def test_a_run_with_sub_basins_does_not_promise_them(basin):
    # Act
    page = B.build_report(basin)

    # Assert
    assert "the study names no sub-basins" not in page


def test_a_record_formed_from_the_store_states_how(own_basin):
    # Arrange
    folder = own_basin / "sst" / "rainfall"
    rows = list(csv.reader(line for line in (folder / "por_ams.csv").read_text("utf-8").splitlines()))
    _write(folder, "por_ams", rows[0], rows[1:], ("record: AORC hourly store, each catalog cell read at the 1-km cell nearest its centre, mask weights, fingerprint abc; 49 hours with a missing cell, read as zero; 72-h trailing sums",))

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert "each catalog cell read at the 1-km cell nearest its centre, mask weights." in page
    assert "49 hours with a missing cell, read as zero." in page


def test_a_supplied_record_keeps_the_method_list_as_it_was(basin):
    # Act
    page = B.build_report(basin)

    # Assert
    assert "its record is formed from the store" not in page


def test_settings_state_the_uncertainty_method(basin):
    # Act
    page = B.build_report(basin)

    # Assert
    assert "Uncertainty method" in page and "Storm rate" in page


def test_the_page_says_cell_with_no_size_when_the_setup_gives_none(basin):
    # Act
    page = B.build_report(basin)

    # Assert
    assert "One cell" in page and "Sites on a lattice" in page


def test_the_article_of_a_lattice_follows_its_size(basin):
    # Act
    page = B.build_report(basin, setup=sized_setup(basin, cell_km=16.0, lattice_stride=5))

    # Assert
    assert "Sites on an 80-km lattice" in page


def test_a_complete_basin_grades_every_check(basin):
    # Act
    data = B.load(basin)

    # Assert
    assert [c.key for c in data.checks if c.status == K.NOT_AVAILABLE] == []


def test_the_stride_reaches_the_lattice_maps(basin):
    # Act
    derived = B.build_report(basin, setup=sized_setup(basin))
    stated = B.build_report(basin, setup=sized_setup(basin, lattice_stride=5))
    other = B.build_report(basin, setup=sized_setup(basin, lattice_stride=10))

    # Assert
    assert derived == stated
    assert 'viewBox="0 0 24.0 24.0"' in stated and 'viewBox="0 0 16.0 16.0"' in other


def test_axes_come_from_the_data(basin):
    # Act
    page = B.build_report(basin)

    # Assert: depths reach 15 in, distances 110 km and the anchors 15 years.
    rate_chart = re.search(r'data-role="rate-curve".*?</svg>', page, re.DOTALL).group(0)
    assert ">15<" in rate_chart
    correlation = re.search(r'data-role="correlation".*?</svg>', page, re.DOTALL).group(0)
    assert ">150<" in correlation and ">350<" not in correlation


def test_the_anchors_live_on_the_run(basin):
    # Act
    data = B.load(basin)

    # Assert
    assert data.anchors[(VARIANT, LAW, "BA", 0.5)] == (3.1, 3.0)
    assert not hasattr(B, "_CACHE")
    assert B.percent_at(data, VARIANT, LAW, "BA", 0.5) == pytest.approx(100.0 * (3.1 / 3.0 - 1.0))


def test_a_recipe_with_no_measure_names_what_the_tables_hold_and_no_script(basin):
    # Act / Assert
    with pytest.raises(FileNotFoundError) as error:
        B.load(basin, SstRecipe(normal_grid="aorc-2"))
    assert "aorc-2-qc" in str(error.value) and VARIANT in str(error.value) and ".py" not in str(error.value)


def test_a_folder_without_curves_is_refused(own_basin):
    # Arrange
    (own_basin / "sst" / "rainfall" / "curves.csv").unlink()

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="curves.csv"):
        B.load(own_basin)


REMOVALS = [
    ("anchors.csv", ("frequency_slope_percent",), ('id="depth-area"',)),
    ("bands.csv", (), ()),
    ("por_ams.csv", (), ()),
    ("scales.csv", ("arf_difference",), ('id="basin"', 'id="gages"', 'id="subbasins"')),
    ("gof.csv", ("field_p", "inside_range"), ('id="gof"',)),
    ("summary.csv", (), ('id="summary"',)),
    ("tcap.csv", ("t_cap_years",), ("Return-period caps",)),
    ("run_settings.csv", (), ()),
    (f"rain_volume_{VARIANT}.csv", ("storm_rain_percent",), ('id="storm-rain"',)),
    (f"met_quantiles_{VARIANT}.csv", ("temperature_difference_f", "pet_difference_percent", "same_date_pet_percent"), ()),
    (f"met_density_{VARIANT}.csv", (), ()),
    (f"met_monthly_{VARIANT}.csv", (), ('id="temperature"', 'id="et"')),
    ("season.csv", ("season_rate_ratio",), ('id="season"',)),
    ("timing.csv", ("timing_difference",), ("wettest 24 hours",)),
    ("structure.csv", ("rain_per_inch_percent",), ('id="structure"',)),
    ("correlation.csv", (), ('id="correlation"',)),
    ("correlation_fits.csv", ("correlation_length_ratio",), ('id="correlation"',)),
    ("arf.csv", ("arf_difference",), ("Areal reduction factors",)),
    ("arf_fit.csv", (), ("is fitted through every scale",)),
    ("atlas14.csv", ("atlas14_median_percent", "atlas14_worst_percent", "atlas14_inside"), ("Agreement by scale",)),
    ("gage_reference.csv", ("ghcn_median_percent", "ghcn_worst_percent", "ghcn_inside"), ("GHCN: the sub-basin covers no sampling cell",)),
    ("gage_coverage.csv", (), ("GHCN: the sub-basin covers no sampling cell",)),
    ("lmoments.csv", ("gev_share",), ('id="lmoments"',)),
    ("homogeneity.csv", ("homogeneity_h1",), ('id="domain"',)),
    ("domain_map.csv", (), ("Mean date of the annual maximum",)),
    ("grid_stability.csv", (), ('id="split"',)),
    ("lambda_anchors.csv", ("anchor_rate_ratio",), ("Rate by anchor", "Calibration anchors")),
    ("lambda_scales.csv", ("rate_method_ratio", "shape_p", "scales_off_rate"), ("Rate by scale", "Calibrated ratio, 90 % interval")),
    ("rate_curves.csv", (), ("Storm rate by depth",)),
    ("por_storm_counts.csv", (), ("Clustering of storms",)),
    ("dispersion.csv", ("dispersion",), ("Years with none",)),
    ("qaqc_rules.csv", (), ("Identified and corrected",)),
    ("qaqc_checks.csv", (), ()),
    ("qaqc_storms.csv", (), ("Storms with a finding",)),
    ("qaqc_effect.csv", (), ("largest changes the corrections",)),
    ("record_patch.csv", (), ()),
    ("normal_grids.json", (), ("cell-years replaced",)),
    ("qaqc_settings.json", (), ("Properties of this run",)),
]


@pytest.mark.parametrize("name, gone_metrics, gone_text", REMOVALS, ids=[r[0] for r in REMOVALS])
def test_a_missing_table_leaves_its_metric_and_its_section_out(own_basin, name, gone_metrics, gone_text):
    # Arrange
    (own_basin / "sst" / "rainfall" / name).unlink()

    # Act
    data = B.load(own_basin)
    page = B.build_report(own_basin)

    # Assert
    found = B.metrics(data)
    assert not set(gone_metrics) & set(found)
    for text in gone_text:
        assert text not in page, text
    assert "Nonparametric SST Report" in page


def test_a_table_of_headers_alone_is_a_missing_table(own_basin):
    # Arrange
    for path in (own_basin / "sst" / "rainfall").glob("*.csv"):
        if path.name != "curves.csv":
            header = next(line for line in path.read_text("utf-8").splitlines() if not line.startswith("#"))
            path.write_text(header + "\n", "utf-8")

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert 'class="banner amber"' in page and "Not fully assessed" in page


def test_a_missing_map_leaves_the_ratio_map_out_and_the_page_whole(own_basin):
    # Arrange
    (own_basin / "gis" / "map.json").unlink()

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert 'id="structure"' not in page and "Gage contributing areas" in page


def test_a_basin_with_no_storms_in_a_season_leaves_out_what_needs_it(own_basin):
    # Arrange
    path = own_basin / "sst" / "rainfall" / f"met_quantiles_{VARIANT}.csv"
    lines = path.read_text("utf-8").splitlines()
    path.write_text("\n".join(line for line in lines if ",DJF," not in line) + "\n", "utf-8")

    # Act
    data = B.load(own_basin)
    page = B.build_report(own_basin)

    # Assert
    assert "same_date_pet_percent" not in B.metrics(data)
    assert next(c for c in data.checks if c.key == "pet-dates").status == K.NOT_AVAILABLE
    assert '<tr><th>DJF</th><td class="n">–</td>' in page


@pytest.mark.parametrize("change, metric", [
    (("rain_volume", "sst_seasonal,2", "sst_seasonal,9"), "storm_rain_percent"),
    (("season", ",2,", ",9,"), "season_rate_ratio"),
])
def test_a_missing_depth_leaves_its_metric_out(own_basin, change, metric):
    # Arrange
    stem, old, new = change
    path = next((own_basin / "sst" / "rainfall").glob(f"{stem}*.csv"))
    path.write_text(path.read_text("utf-8").replace(old, new), "utf-8")

    # Act
    found = B.metrics(B.load(own_basin))

    # Assert
    assert metric not in found


def test_a_rate_table_without_the_basin_leaves_its_metric_out(own_basin):
    # Arrange
    path = own_basin / "sst" / "rainfall" / "lambda_scales.csv"
    path.write_text("\n".join(line for line in path.read_text("utf-8").splitlines() if ",BA," not in line) + "\n", "utf-8")

    # Act
    data = B.load(own_basin)

    # Assert
    assert "rate_method_ratio" not in B.metrics(data)
    assert "Nonparametric SST Report" in B.build_report(own_basin)


def test_a_chart_of_one_value_in_the_domain_draws(own_basin):
    # Arrange
    path = own_basin / "sst" / "rainfall" / "domain_map.csv"
    lines = path.read_text("utf-8").splitlines()
    path.write_text("\n".join(lines[:2]) + "\n", "utf-8")

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert 'id="domain"' in page


def test_a_run_missing_a_table_is_not_ready_on_its_page(own_basin):
    # Arrange: the SST curve on the record's own maxima, so no check fails (the fixture's coarse curve fails the record envelope).
    (own_basin / "sst" / "rainfall" / "timing.csv").unlink()
    _curve_from_record(own_basin / "sst" / "rainfall", 1.0)

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert page.index("Not fully assessed") < page.index("<h1>")
    assert "Not checked: " in page and "the run wrote no table for it" in page


def test_a_fixed_rate_names_its_own_measure(own_basin):
    # Arrange
    path = own_basin / "sst" / "rainfall" / "curves.csv"
    text = path.read_text("utf-8")
    path.write_text(text + "".join(line.replace(VARIANT, f"{VARIANT}-l10") + "\n" for line in text.splitlines() if line.startswith(VARIANT)), "utf-8")

    # Act
    data = B.load(own_basin, SstRecipe(arrival_rate=10.0))

    # Assert
    assert data.variant == f"{VARIANT}-l10" and "fixed λ 10" in data.label


def test_the_same_tables_give_the_same_bytes(basin):
    # Act / Assert
    assert B.build_report(basin) == B.build_report(basin)


def test_the_page_is_a_whole_document_and_the_caller_adds_host_markup(basin):
    # Act
    page = B.build_report(basin)
    hosted = B.build_report(basin, head='<meta name="host" content="x">')

    # Assert
    assert page.startswith("<!doctype html>") and page.count("<script") == 1
    assert '<meta name="host" content="x">' in hosted


def test_the_contents_count_scales(basin):
    # Act
    page = B.build_report(basin)

    # Assert
    assert "14 scales" in page and "locations" not in page  # the gage areas and sub-basins share one navigator section


def _setup_box(page: str) -> str:
    return page.split('id="setup"')[1].split('<div class="hero">')[0]


def _row(box: str, label: str) -> str:
    return box.split(f"<th>{label}</th>", 1)[1].split("</tr>", 1)[0]


def test_run_setup_lists_every_setting_with_its_default_and_its_path(basin):
    # Act
    box = _setup_box(B.build_report(basin))

    # Assert: every recipe setting in force, each at its default, and the routed-only ones named.
    for row in SstRecipe().describe():
        assert f"<th>{row.label}</th>" in box, row.label
    assert box.count("(default)") >= len(SstRecipe().describe())
    for label in ("Rate calibrator", "Ties at a depth", "Mode", "Window", "State pool", "Plan", "Run length", "Realizations", "Uncertainty mode"):
        assert "routed runs only" in _row(box, label), label
    for label in ("Critical duration", "Source", "Law", "Design", "Synthetic years (annual-maximum correlation)", "Uncertainty method"):
        assert "routed runs only" not in _row(box, label), label
    assert "the apply kernel&#x27;s default is 0.0055" in _row(box, "Hamon coefficient")
    assert "Properties and thresholds" in box and "all at their defaults" in box


def test_run_setup_shows_the_block_length_beside_the_critical_duration(basin):
    # Act
    box = _setup_box(B.build_report(basin, SstRecipe.from_dict({"critical_duration_hours": 24})))

    # Assert: the catalog's blocks and the duration the depths are measured over, each labelled; no "hours each".
    assert "<th>Catalog block length</th><td>24 hours</td>" in box
    assert "24 hours, each storm's whole block" in box and "hours each" not in box
    assert "(default)" not in _row(box, "Critical duration")


def test_a_changed_setting_loses_its_default_mark_and_a_stated_erl_says_so(basin):
    # Arrange
    recipe = SstRecipe.from_dict({"storm_sampling": {"harmonics": 3}, "sampling": {"design": "importance", "rainfall": {"seed": 11}},
                                  "initial_conditions": {"mode": "per-event"}, "uncertainty": {"erl": 40}})

    # Act
    page = B.build_report(basin, recipe)
    box = _setup_box(page)

    # Assert
    assert _row(box, "Seasonal harmonics").endswith("3</td>") and "(default)" not in _row(box, "Seasonal harmonics")
    assert "Importance" in _row(box, "Design") and "routed runs only" in _row(box, "Design")
    assert "(default)" not in _row(box, "Seed of the sampled tables")
    assert "40 years, stated" in box and "40 years <small>stated</small>" in box
    assert "One state per storm" in _row(box, "Mode") and "One state per synthetic year" in page


def test_a_setting_the_rainfall_path_cannot_run_is_named_as_not_run(basin):
    # Arrange: a recipe the study loader refuses, given to the page directly.
    recipe = SstRecipe.from_dict({"domain": {"method": "grow", "experimental": True}, "parent": {"kind": "regional"}, "arrivals": {"process": "block"}})

    # Act
    page = B.build_report(basin, recipe)
    box = _setup_box(page)

    # Assert: the layout the rainfall path does not run says so (a grown domain and a parent it runs), and the arrival
    # section claims no process the curves did not use.
    assert "not run: the rainfall path cannot run it yet" in _row(box, "Process")
    assert "not run" not in _row(box, "Method") and "not run" not in _row(box, "Parent")
    assert "GROW: homogeneous region growth" in box and "Regional (GROW growth curve)" in box
    assert "Storms arrive as a Poisson process." not in page and "these curves use Poisson arrivals and do not reflect it" in page


def test_a_counted_or_fixed_rate_names_its_measure_and_its_rate():
    # Arrange
    available = {"source-qc", "atlas14-100-qc", "atlas14-100-qc-counted", "atlas14-100-qc-l10", "aorc-mean-qc", "aorc-10-qc"}

    # Act / Assert
    assert B.run_variant(SstRecipe.from_dict({"arrivals": {"rate": "counted"}}), available) == ("atlas14-100-qc-counted", "atlas14-100")
    assert B.run_variant(SstRecipe.from_dict({"arrival_rate": 10}), available) == ("atlas14-100-qc-l10", "atlas14-100")
    assert B.run_variant(SstRecipe.from_dict({"normal_grid": "aorc-10"}), available) == ("aorc-10-qc", "aorc-10")
    with pytest.raises(FileNotFoundError, match="atlas14-50-qc"):
        B.run_variant(SstRecipe.from_dict({"normal_grid": "atlas14-50"}), available)


def test_temperature_off_leaves_out_the_meteorology_and_its_checks(basin):
    # Act
    data = B.load(basin, SstRecipe.from_dict({"temperature": {"mode": "none", "pet": "none"}}))
    page = B.build_report(basin, SstRecipe.from_dict({"temperature": {"mode": "none", "pet": "none"}}))
    on = {c.key for c in B.load(basin).checks}

    # Assert
    assert {"temperature", "pet", "pet-dates"} <= on
    assert not {"temperature", "pet", "pet-dates"} & {c.key for c in data.checks}
    assert "Temperature is off in this run (temperature none)" in page and "Hamon coefficient" not in _setup_box(page)


def test_pet_off_leaves_out_the_pet_section_and_checks(basin):
    # Act
    recipe = SstRecipe.from_dict({"temperature": {"pet": "none"}})
    page = B.build_report(basin, recipe)
    keys = {c.key for c in B.load(basin, recipe).checks}

    # Assert
    assert "temperature" in keys and not {"pet", "pet-dates"} & keys
    assert "PET is off in this run (temperature.pet none)" in page and "Hamon potential ET" not in page


def test_run_inputs_name_the_basin_files_and_the_sub_basin_field(own_basin):
    # Arrange
    (own_basin / "run_inputs.json").write_text(json.dumps({"watershed": "basin.shp", "subbasins": "subbasins.shp", "subbasin_field": "HUC12",
                                                           "domain": "domain.geojson", "catalog": {"file": "c.catalog", "selection": "the deepest 10 a year"}}), "utf-8")

    # Act
    box = _setup_box(B.build_report(own_basin))

    # Assert
    assert "basin.shp" in _row(box, "Watershed") and "subbasins.shp" in _row(box, "Sub-basins")
    assert "each sub-basin is labelled by its HUC12" in _row(box, "Sub-basin field") and "(default)" not in _row(box, "Sub-basin field")
    assert "As the catalog was built: the deepest 10 a year" in _row(box, "Selection")
    assert "domain.geojson" in _row(box, "Domain polygon")


def test_changed_thresholds_and_qaqc_properties_are_marked(own_basin):
    # Arrange
    path = own_basin / "sst" / "rainfall" / "qaqc_settings.json"
    path.write_text(json.dumps({"settings": {"hourly_hard_limit_in": 12.0}}), "utf-8")

    # Act
    box = _setup_box(B.build_report(own_basin, settings=B.F.CheckSettings.from_dict({"field_p": [0.2, 0.1]})))

    # Assert
    assert "2 changed: QA/QC hourly_hard_limit_in, Check field_p" in box
    assert "(default)" not in _row(box, "Check field_p") and "warn 0.2, fail 0.1" in _row(box, "Check field_p")
    assert "(default)" in _row(box, "Check shape_p")


def _square(lon: float, lat: float, size: float) -> list[list[float]]:
    return [[lon, lat], [lon + size, lat], [lon + size, lat + size], [lon, lat + size], [lon, lat]]


def write_grow_build(root: Path) -> Path:
    """Write a GROW record: a hard and a soft barrier, the candidates, the ladder of regions, edges by direction, spill and parent."""
    def edge(sector, set_by, km, **frontier):
        return {"sector": sector, "set_by": set_by, "frontier": frontier or {set_by: 3}, "edge_km": km,
                "sampling_km": [None] * 3 if km is None else [km - 10.0, km, km + 10.0]}

    def rung(sites, share, tested, h1, refined=False):
        return {"sites": sites, "share": share, "tested": tested, "thinning": 4, "refined": refined, "h1": h1, "h2": 0.3, "h3": -0.2,
                "z": {"GEV": -0.4}, "discordant": 1}

    box = {"type": "Polygon", "coordinates": [[[-103, 33], [-98.5, 33], [-98.5, 36], [-103, 36], [-103, 33]]]}
    build = {
        "format": "stochastics.domain-build", "version": "2.0", "method": "grow",
        "basin": {"name": "Test River", "area_km2": 2020.0, "outline": {"type": "Polygon", "coordinates": [_square(-100.2, 34.6, 0.4)]},
                  "storms": {"season": [1.0 / 12] * 12, "width_km": 310.0, "day_share": 0.55, "index": 3.2, "elevation_m": None}},
        "domain": {"placements": 3456, "reference_disc": 126, "placements_sha256": "ab" * 32, "area_km2": 61234.0, "sites": 640, "accepted": True,
                   "ratio": [0.82, 0.97, 1.24], "dissimilarity": {"season": [0.3, 0.7, 0.9]},
                   "outline": {"type": "Polygon", "coordinates": [_square(-101.5, 33.5, 2.5)]}},
        "envelope": {"placements": 4100, "area_km2": 70500.0, "sites": 760, "outline": {"type": "Polygon", "coordinates": [_square(-101.8, 33.3, 2.9)]}},
        "previous": {"label": "hand-drawn", "area_km2": 80321.0, "outline": {"type": "Polygon", "coordinates": [_square(-102.0, 33.2, 3.0)]}},
        "barrier": {"kind": "hard", "units": [{"layer": "WBDHU4.shp", "field": "huc4", "codes": ["1708", "1709"], "buffer_km": 4.0, "scope": "local"}],
                    "outline": box},
        "soft_barrier": {"kind": "soft", "units": [{"layer": "us_eco_l3.shp", "field": "US_L3CODE", "codes": ["29", "32"], "buffer_km": 4.0,
                                                    "scope": "local"}], "outline": box},
        "settings": {"share": 0.1, "normalized": True, "ratio_cap": 1.25, "tolerance_season": 0.1, "tolerance_width": 1.25, "tolerance_day_share": 0.1,
                     "tolerance_level": 1.1, "tolerance_elevation_m": 500.0, "soft_penalty": 1.0, "smoothing_areas": 2.0, "rungs": 12, "refinements": 3,
                     "h_accept": 1.0, "h_envelope": 2.0, "homogeneity_sites": 100, "homogeneity_simulations": 500, "sampling_resamples": 100,
                     "subsample": 0.8, "lattice_km": 8.0, "sectors": 8, "walls": True, "similarity": True, "master_seed": 0},
        "series": "72-hour declustered peaks", "years": [1980, 2024],
        "candidates": {"sites": 2955, "within_walls": 1620, "placements_within_walls": 6454,
                       "beyond_tolerance": {"season": 51, "width": 408, "day_share": 0, "level": 623}, "candidates": 900, "reachable": 880},
        "similarity": {"parts": ["season", "width", "day_share", "level"],
                       "tolerances": {"season": 0.1, "width": 1.25, "day_share": 0.1, "level": 1.1, "ratio_cap": 1.25, "elevation_m": 500.0},
                       "level": "normal grid ratio"},
        "normal_grid": {"source": "default", "grid": "atlas14-100", "statistic": "72-hour depth at the 100-year return period",
                        "uncovered_share": 0.02, "file": "NOAA_Atlas_14_CONUS.nc", "sha256": "cd" * 32, "basin_normal_in": 9.4},
        "ladder": [rung(880, 1.0, 55, 2.61), rung(807, 0.917, 52, 1.42), rung(733, 0.833, 47, 0.8), rung(770, 0.875, 50, 1.1, True)],
        "edges": [edge("N", "wall", 120.0), edge("NE", "ratio cap", 150.0), edge("E", "H1", 260.0, **{"H1": 5, "tolerance: width": 2}),
                  edge("SE", "tolerance: season", 200.0), edge("S", "data edge", 410.0), edge("SW", "H1 at the soft barrier", 312.0),
                  edge("W", "tolerance: width", 230.0), edge("NW", "no sites", None)],
        "homogeneity": {"sites": 47, "h1": 0.8, "h2": 0.3, "h3": -0.2, "z": {"GEV": -0.4}, "discordant": 1, "discordancy_critical": 3.0,
                        "regional": [0.17, 0.2, 0.21], "fallback": "glo"},
        "screen": {"sites": 55, "h1": 2.61, "h2": 0.9, "h3": 0.2, "z": {"GEV": -1.1}, "discordant": 2, "discordancy_critical": 3.0,
                   "regional": [0.18, 0.2, 0.21], "fallback": "glo"},
        "parent": {"family": "GEV", "aeps": [0.1, 0.02, 0.01], "sites": 640, "growth": [1.3, 1.6, 1.7], "lower_90": [1.27, 1.5, 1.59],
                   "upper_90": [1.33, 1.66, 1.8], "rmse": [0.02, 0.05, 0.07], "regional": [0.17, 0.2, 0.21], "simulated_sites": 21,
                   "spacing_km": 176.0, "copula": "t", "freedom": 10.0},
        "selection": {"worlds": 500, "regions": 89, "sites": 249, "whole_kept": 0.836, "none_accepted": 0.0, "null_h1_mean": -0.15,
                      "cut_p": 0.072, "h1_selected": 0.97},
        "membership": {"subsamples": 100, "always": 3100, "ever": 3700, "between_0.1_and_0.9": 240},
        "spill": {"domain": {"mean_share": 0.012, "max_share": 0.1, "area_km2": 70000.0, "across_km2": 490.0, "across_percent": 0.7},
                  "largest_reach_km": 8.0, "storms": {"events": 405000, "over_half": 12, "worst": []}},
    }
    (root / "sst" / "rainfall" / "domain_build.json").write_text(json.dumps(build), "utf-8")
    return root


def test_a_grow_record_says_what_set_each_edge_and_shows_every_region_tested(own_basin):
    # Arrange
    write_grow_build(own_basin)

    # Act
    section = _domain_section(B.build_report(own_basin))

    # Assert: the map layers, the method in words, the edge table and the ladder of regions.
    for css in ("dm-domain", "dm-envelope", "dm-previous", "dm-barrier", "dm-soft", "dm-basin"):
        assert f'<path class="{css}" fill-rule="evenodd" d="M' in section, css
    for text in ("A hard barrier is a wall: a placement with more than 10 % of its footprint across it is never a candidate",
                 "<code>WBDHU4.shp</code> whose <code>huc4</code> is 1708 or 1709, opened only where the basin crosses it (the basin's outline grown 4 km)",
                 "A soft barrier does not exclude a placement", "<code>us_eco_l3.shp</code> whose <code>US_L3CODE</code> is 29 or 32",
                 "its normalization ratio (the basin's value of the 72-hour depth at the 100-year return period over the placement's, by footprint) "
                 "inside 0.80 to 1.25",
                 "The domain is the largest region with H1 below 1; the envelope is the largest with H1 below 2.",
                 "against 500 simulated homogeneous regions", "water years 1980 to 2024 (45 years)",
                 "Of 2,955 lattice sites, 1,620 lie inside the walls, 900 of those are candidates (beyond a limit: 51 on season, 408 on width and 623 on "
                 "ratio cap), and 880 can be reached",
                 "Hard barrier", "Normalization ratio cap", "Homogeneity test (H1)", "Homogeneity test (H1), at the soft barrier", "Storm season",
                 "Edge of the search grid", "No placements", "homogeneity test (h1) 5, storm width 2",
                 "The domain holds 3,456 placements over 61,234 km², against 80,321 km² for hand-drawn.",
                 "0.7 % of the domain's area lies across the barrier", "12 of 405,000 storms",
                 "On 47 of the domain's sites: H1 0.80, H2 0.30, H3 -0.20, Z of the GEV -0.40, 1 discordant.",
                 "H1 chose the domain, so the domain's own H1 is below 1 by construction. Read against 500 simulated homogeneous worlds run through "
                 "the same search, it is 0.97 on the same scale",
                 "the largest region is kept in 84 %, and the domain is no larger than this one in 7 %.",
                 "1.700 (1.590 to 1.800)", "Rebuilt on 100 subsamples of 80 % of the water years, 3,100 placements were kept every time",
                 "simulated on 21 of those sites, 176 km apart so that their footprints do not overlap, joined by a t copula with 10 degrees of freedom"):
        assert text in section, text
    assert section.count("<td>refused</td>") == 1 and section.count("<td>envelope</td>") == 2 and section.count("<td>accepted</td>") == 1
    assert "nan" not in section and "None" not in section


def test_the_section_follows_the_records_own_settings_never_fixed_words(own_basin):
    # Arrange: raw depths, another acceptance, no soft barrier, no membership, and a domain no region was accepted for
    write_grow_build(own_basin)
    path = own_basin / "sst" / "rainfall" / "domain_build.json"
    build = json.loads(path.read_text("utf-8"))
    build["settings"] |= {"normalized": False, "h_accept": 0.5, "h_envelope": 1.5}
    build["similarity"]["level"], build["normal_grid"] = "mean annual maximum", {"source": "none", "grid": "none", "statistic": None, "uncovered_share": None}
    build["soft_barrier"], build["membership"], build["years"] = None, None, [1990, 2019]
    build["domain"]["accepted"] = False
    build["selection"] |= {"h1_selected": None, "cut_p": None}
    build["parent"]["lower_90"] = build["parent"]["upper_90"] = None
    path.write_text(json.dumps(build), "utf-8")

    # Act
    section = _domain_section(B.build_report(own_basin))

    # Assert
    assert "its mean annual maximum within 10 % of the basin's (depths are not normalized)" in section
    assert "largest region with H1 below 0.5; the envelope is the largest with H1 below 1.5" in section and "(30 years)" in section
    assert "No tested region read H1 below 0.5, so the domain is the basin's reference disc and is not shown homogeneous." in section
    assert "A soft barrier" not in section and "dm-soft" not in section and "subsamples" not in section
    assert "H1 chose the domain" not in section
    assert "<td>1.700</td>" in section and "623 on level" in section and "joined by" not in section


def test_a_domain_with_one_basin_spaced_site_says_its_bounds_are_that_sites_own(own_basin):
    # Arrange: a record whose parent was simulated on the basin's own site alone
    write_grow_build(own_basin)
    path = own_basin / "sst" / "rainfall" / "domain_build.json"
    build = json.loads(path.read_text("utf-8"))
    build["parent"] |= {"simulated_sites": 1, "copula": "none", "freedom": None}
    path.write_text(json.dumps(build), "utf-8")

    # Act
    section = _domain_section(B.build_report(own_basin))

    # Assert
    assert "The domain holds no second site 176 km (one basin side) from the basin's own, so the bounds are simulated on that site alone" in section
    assert "joined by" not in section and "None" not in section


def test_normalized_depths_without_a_normal_grid_say_the_level_was_not_read(own_basin):
    # Arrange: a record built with no ratio given.
    write_grow_build(own_basin)
    path = own_basin / "sst" / "rainfall" / "domain_build.json"
    build = json.loads(path.read_text("utf-8"))
    build["similarity"] |= {"parts": ["season", "width", "day_share"], "level": "not read"}
    build["normal_grid"] = None
    build["candidates"]["beyond_tolerance"].pop("level")
    path.write_text(json.dumps(build), "utf-8")

    # Act
    section = _domain_section(B.build_report(own_basin))

    # Assert
    assert "no limit on its level (the ratio cap is read only on a normal grid, and none was given)" in section
    assert "normalization ratio (" not in section


def test_a_barrier_buffered_along_its_whole_length_is_described_so(own_basin):
    # Arrange
    write_grow_build(own_basin)
    path = own_basin / "sst" / "rainfall" / "domain_build.json"
    build = json.loads(path.read_text("utf-8"))
    build["barrier"]["units"][0]["scope"] = "global"
    path.write_text(json.dumps(build), "utf-8")

    # Act
    section = _domain_section(B.build_report(own_basin))

    # Assert
    assert "is 1708 or 1709, buffered by 4 km so that the basin's own outline lies inside it" in section


def _domain_section(page: str) -> str:
    return page.split('id="transposition-domain"')[1].split('id="catalog"')[0]


def test_without_a_domain_build_the_section_is_left_out(basin):
    # Act
    page = B.build_report(basin)

    # Assert
    assert 'id="transposition-domain"' not in page and "dm-domain" not in page


def test_a_domain_build_missing_a_part_leaves_the_section_out_and_the_page_whole(own_basin):
    # Arrange
    write_grow_build(own_basin)
    path = own_basin / "sst" / "rainfall" / "domain_build.json"
    build = json.loads(path.read_text("utf-8"))
    del build["basin"]
    path.write_text(json.dumps(build), "utf-8")

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert 'id="transposition-domain"' not in page and 'id="catalog"' in page


@pytest.mark.parametrize("missing", ["edges", "ladder"])
def test_a_domain_record_of_an_earlier_rule_is_left_out(own_basin, missing):
    # Arrange: a record without its edges by direction, or without the ladder of regions (the rule the H1 test replaced)
    write_grow_build(own_basin)
    path = own_basin / "sst" / "rainfall" / "domain_build.json"
    build = json.loads(path.read_text("utf-8"))
    del build[missing]
    path.write_text(json.dumps(build), "utf-8")

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert 'id="transposition-domain"' not in page and 'id="catalog"' in page


def test_a_tall_domain_map_keeps_its_height():
    # Act: a strip ten times as tall as it is wide.
    chart = B._domain_map([("dm-domain", {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 10], [0, 10], [0, 0]]]}, "Strip")], "Strip")

    # Assert
    height = float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', chart)[1])
    assert height <= B._MAP_ASPECT * (R.MAP_W - R.MAP_PAD - R.MAP_PAD_RIGHT) + 2 * R.MAP_PAD + 0.1


def test_the_median_averages_the_two_middle_values_of_an_even_count():
    # Act and Assert: the even count takes the midpoint, the odd count the middle value, an empty list NaN
    assert B._median([4.0, -2.0, 1.0, 3.0]) == 2.0
    assert B._median([5.0, 1.0, 3.0]) == 3.0
    assert math.isnan(B._median([]))


def test_the_pooled_measure_states_both_record_lengths_its_terms_and_what_is_graded(own_basin):
    # Arrange: erl.csv of the pooled-exceedance measure (the measure of Stochastics' erl step) and its terms.
    folder = own_basin / "sst" / "rainfall"
    _write(folder, "erl", ["years", "placements", "rho_eff", "clamped", "basin", "h_placements", "guard_removed", "guard_skipped", "tau2", "v", "h",
                           "erl_h0_years", "erl_with_h_years", "erl_years", "erl_value", "lower_years", "upper_years", "c"],
           [[45, 34811, 0.1847, "false", "false", 1397, 3, 0, 0.00049, 0.00047, 1.04, 243.7, 70.9, 243.7, "h-zero", 56.1, 243.7, 1.027]])
    _write(folder, "erl_terms", ["aep", "weight", "level_in", "rho_eff", "capable", "kappa_level_in", "kappa", "factor"],
           [[a, 0.1, 3.0, 0.2, 120, 3.0, 0.15, 1.1] for a in (0.95, 0.9, 0.8, 0.5, 0.2, 0.1, 0.05)])

    # Act
    data = B.load(own_basin)
    page = B.build_report(own_basin)

    # Assert
    assert B.band_years(data) == 244
    assert "storm-count rate interval, effective record 244 years, with the overlap curve" in B.record_key(data)
    assert "Pooled-exceedance dispersion, ρ̄_eff" in page and "At H = 0, max(Y, Y / ρ̄_eff)" in page
    assert "71 years" in page and "the guard removed 3" in page
    assert "<b>244 years</b>, the record at H = 0" in page and "Storm-rate factor, c" in page
    assert "Record factor κ̄ / κ" in page and "What is graded." in page and "Capable storms, n_cap" in page and "κ read at depth, in" in page


def test_a_built_catalog_and_the_runner_gates_are_drawn_from_their_json_numbers(own_basin):
    # Arrange: a pot catalog's selection document and the runner's gates beside the tables
    folder = own_basin / "sst" / "rainfall" if (own_basin / "sst" / "rainfall").is_dir() else own_basin / "rainfall"
    (folder / "catalog_selection.json").write_text(json.dumps({"label": "SOP V2", "method": "pot-groups", "selection": "pot", "u_in": 1.0, "storms": 1234,
                                                               "storms_per_year": 26.9, "record_years": 45.9, "ladder_reach_pairs_per_year": 3.0}), "utf-8")
    (own_basin / "gates.json").write_text(json.dumps({"stopped_at": None, "gates": [
        {"gate": "threshold", "check": "poisson-counts", "label": "Poisson counts at the threshold", "grade": "warn", "value": 0.2, "line": "warn over 10 %",
         "detail": "20 % reject.", "fix": "Consider a count law.", "step": "pot_threshold"}]}), "utf-8")

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert 'id="gates"' in page and "1,234, 26.9 a record year" in page and "1 in on the normal grid" in page
    assert "Threshold gate: Poisson counts at the threshold" in page and "20 % reject." in page


def test_the_record_inside_the_band_is_shown_but_not_graded(own_basin):
    # The band is the SST's at the regional effective record length, far narrower than the record's own scatter, so the share of the
    # record inside it is information, not a check.
    from stochastics.study.report import nonparametric_sst_rules as F

    assert "inside" not in {rule.key for rule in F.RULES}
    page = B.build_report(own_basin)
    assert "Record inside the 90 % range" in page and "not graded" in page
    assert F.CheckSettings(inside_range=(0.5, 0.4)).inside_range == (0.5, 0.4)  # older check files still load


def _restate(folder: Path, name: str, header: str) -> None:
    """Rewrite a table's provenance lines as one line, keeping its rows."""
    path = folder / f"{name}.csv"
    rows = [line for line in path.read_text("utf-8").splitlines() if not line.startswith("#")]
    path.write_text(f"# {header}\n" + "\n".join(rows) + "\n", "utf-8")


def _monte_carlo(root: Path, years: int = 2000) -> Path:
    folder = root / "sst" / "rainfall"
    _restate(folder, "curves", f"curve: naive Monte Carlo, the Weibull quantiles of the annual maxima of {years:,} simulated Poisson years "
                               "(sampling.design monte-carlo); no AEP rarer than the years reach")
    _restate(folder, "bands", f"band: the 90% order-statistic range of each empirical quantile of the run's {years:,} simulated years (naive Monte Carlo)")
    return root


def _section(page: str, anchor: str) -> str:
    start = page.index(f'id="{anchor}"')
    return page[start:page.index("<h3", start + 1)]


def test_a_monte_carlo_run_says_so_with_its_simulated_years_wherever_the_method_matters(own_basin):
    # Arrange
    data = B.load(_monte_carlo(own_basin, 3000))

    # Act
    page = B.build_report(own_basin)

    # Assert
    assert (B.curve_method(data), B.simulated_years(data), B.band_kind(data)) == ("monte-carlo", 3000, "monte-carlo")
    basin = _section(page, "basin")
    assert "naive Monte Carlo: 3,000 years were simulated" in basin and "Nothing on the curve is sampled" not in basin
    assert "only the Monte Carlo sampling noise of the 3,000 simulated years" in basin
    assert "not the uncertainty that comes from the 30-year Gage grid record" in basin
    assert "Monte Carlo sampling noise of 3,000 simulated years (not the record's uncertainty)" in B.record_key(data)
    assert "storm-count rate interval" not in B.record_key(data)
    assert "Curves are naive Monte Carlo" in page and "Curves are exact" not in page
    assert data.label.endswith(", Monte Carlo")


def test_an_exact_run_says_exact_and_names_its_knowledge_band(basin):
    # Act
    data = B.load(basin)
    page = B.build_report(basin)

    # Assert
    assert (B.curve_method(data), B.band_kind(data)) == ("exact", "storm-rate")
    assert "The curves are exact" in _section(page, "basin") and "Monte Carlo" not in _section(page, "basin")
    assert "what the catalog knows of the curve: the storm-rate interval at an effective record of" in page


def test_the_rate_text_follows_the_rate_the_run_used(own_basin):
    # Arrange
    path = own_basin / "sst" / "rainfall" / "curves.csv"
    text = path.read_text("utf-8")
    path.write_text(text + "".join(line.replace(VARIANT, f"{VARIANT}-counted") + "\n" + line.replace(VARIANT, f"{VARIANT}-l10") + "\n"
                                   for line in text.splitlines() if line.startswith(VARIANT)), "utf-8")

    # Act
    calibrated = B.build_report(own_basin)
    counted = B.build_report(own_basin, SstRecipe.from_dict({"arrivals": {"rate": "counted"}}))
    fixed = B.build_report(own_basin, SstRecipe(arrival_rate=10.0))

    # Assert
    assert "The storm rate is calibrated" in calibrated and "The rate is calibrated to the basin's annual maxima" in calibrated
    assert "The storm rate is counted" in counted and "The rate is calibrated" not in counted
    assert "The storm rate is fixed by the recipe at 10 storms a year" in fixed and "The rate is calibrated" not in fixed


def test_a_flag_says_what_is_wrong_with_its_value_then_one_next_step():
    # Arrange
    metrics = {"subbasin_null_p": 0.02, "season_share_p": 0.001, "shape_null_p": 0.001}

    from stochastics.study.report import nonparametric_sst_rules as F

    # Act
    flagged = [c for c in F.evaluate(metrics, SstRecipe(storm_law="exposure")) if c.status in (K.WARN, K.FAIL)]

    # Assert
    assert {c.key for c in flagged} == {"subbasin-conformance", "season", "rate-depth-shape"}
    for check in flagged:
        assert check.value in check.meaning, check.key
        assert check.meaning.endswith(".") and check.fix.startswith(("Rerun", "Rebuild", "Set", "Do not", "Compare", "Check", "If", "Review")), check.key


def test_a_check_not_made_says_why(basin):
    # Act
    recipe = SstRecipe.from_dict({"temperature": {"mode": "none", "pet": "none"}})
    data = B.load(basin, recipe)
    page = B.build_report(basin, recipe)

    # Assert: storm rain needs the meteorology step's rain-volume table but is information only, so its absence leaves no check unmade;
    # season and timing read tables every run writes, so they are graded.
    reasons = B.not_checked_reasons(data)
    checks = {c.key: c for c in data.checks}
    assert reasons["storm-rain"].startswith("graded only when temperature is on")
    assert checks["storm-rain"].status == K.INFO
    assert "season" not in reasons and "timing" not in reasons
    assert checks["season"].status != K.NOT_AVAILABLE and checks["timing"].status != K.NOT_AVAILABLE
    assert "Not checked: graded only when temperature is on" not in page


def test_season_and_timing_are_graded_with_temperature_off(basin):
    # Act
    recipe = SstRecipe.from_dict({"temperature": {"mode": "none", "pet": "none"}})
    metrics = B.metrics(B.load(basin, recipe))

    # Assert
    assert "season_share_p" in metrics and "timing_difference" in metrics
    assert "temperature_difference_f" not in metrics and "storm_rain_percent" not in metrics


def test_the_gage_checks_grade_every_scale_the_gages_cover(basin):
    # Act
    found = B.metrics(B.load(basin))

    # Assert: the basin on the gages, a gage scale 25 % above them and a sub-basin 6.5 % below, at three AEPs each
    assert found["ghcn_median_percent"] == pytest.approx(100.0 * (1.0 - 1.0 / 1.07), rel=1e-6)
    assert found["ghcn_worst_percent"] == pytest.approx(25.0, rel=1e-6)
    # every AEP the gages publish is graded, weighted: overlap is never rarer than a mean inside the band
    assert 0.0 < found["ghcn_inside"] <= found["ghcn_overlap"] <= 1.0
    assert {"atlas14_median_percent", "atlas14_worst_percent", "atlas14_inside", "scales_poor_share"} <= set(found)


@pytest.mark.parametrize("p_values, expected", [((0.02, 0.5, 0.9), 0.06), ((0.02, 0.5, "nan"), 0.04), ((0.4, 0.5, 0.9), 1.0)])
def test_the_shape_check_grades_the_holm_adjusted_minimum_over_the_scales(own_basin, p_values, expected):
    # Arrange: three scales with their own depth-shape p; a NaN p is not a test, so it does not count toward m.
    folder = own_basin / "sst" / "rainfall"
    _write(folder, "lambda_scales", ["variant", "law", "scale", "g6", "g6_ratio", "ratio_p05", "ratio_p95", "mle", "mle_p05", "mle_p95", "shape_p"],
             [[VARIANT, LAW, s, 7.5, 1.0, 0.9, 1.1, 7.6, 7.0, 8.0, p] for s, p in zip(("BA", "G1", "G2"), p_values, strict=True)])

    # Act
    found = B.metrics(B.load(own_basin))

    # Assert: min(1, m p_min)
    assert found["shape_p"] == pytest.approx(expected)


def test_the_shape_message_says_the_p_is_adjusted_for_the_number_of_scales():
    from stochastics.study.report import nonparametric_sst_rules as F

    check = next(c for c in F.evaluate({"shape_p": 0.001}, SstRecipe()) if c.key == "shape")
    assert "adjusted for the number of scales" in check.meaning


def _band_around_curve(folder: Path, factor: float) -> None:
    """Rewrite every scale's SST band as the curve times 1 ∓ factor, at the curve's own AEPs."""
    rows = list(csv.DictReader((folder / "curves.csv").read_text("utf-8").splitlines()[1:]))
    _write(folder, "bands", ["variant", "law", "scale", "aep", "lower_in", "upper_in"],
             [[r["variant"], r["law"], r["scale"], r["aep"], (1.0 - factor) * float(r["depth_in"]), (1.0 + factor) * float(r["depth_in"])] for r in rows])


@pytest.mark.parametrize("factor, atlas14, ghcn, ghcn_overlap", [(0.15, 1.0, 6.0 / 9.0, 1.0), (0.05, 0.0, 3.0 / 9.0, 6.0 / 9.0)])
def test_the_inside_checks_ask_whether_the_reference_mean_lies_inside_the_sst_band(own_basin, factor, atlas14, ghcn, ghcn_overlap):
    # Arrange: Atlas 14's mean is 10-11 % below the SST curve; the gages' are on it (BA), 20 % below (G1) and 7 % above (SB01).
    _band_around_curve(own_basin / "sst" / "rainfall", factor)

    # Act
    found = B.metrics(B.load(own_basin))

    # Assert: a ±15 % band holds Atlas 14 and two of three gage scales; a ±5 % band holds only the gage on the curve.
    assert found["atlas14_inside"] == pytest.approx(atlas14)
    assert found["ghcn_inside"] == pytest.approx(ghcn)
    # The overlap test: Atlas 14's wide limits always meet the band; G1's (0.72 to 0.88 of the curve) miss only the ±5 % band.
    assert found["atlas14_overlap"] == pytest.approx(1.0)
    assert found["ghcn_overlap"] == pytest.approx(ghcn_overlap)


def test_the_aep_weights_are_each_aeps_span_on_the_normal_score_axis():
    from stochastics.study.report import charts as R

    aeps = [0.5, 0.1, 0.01, 0.001]
    z = [R.z_of_aep(a) for a in aeps]

    weights = B.aep_weights(aeps)

    assert weights[1] == pytest.approx((z[2] - z[0]) / 2.0)
    assert weights[0] == pytest.approx(z[1] - z[0]) and weights[3] == pytest.approx(z[3] - z[2])
    assert sum(weights[:2]) < sum(weights[2:]) * 1.5  # the two rare AEPs are not outvoted by the frequent ones


def test_the_inside_checks_are_titled_for_the_reference_inside_the_sst():
    from stochastics.study.report import nonparametric_sst_rules as F

    titles = {r.key: r.title for r in F.RULES}
    assert titles["atlas14-inside"] == "Atlas 14 inside the SST's limits"
    assert titles["ghcn-inside"] == "GHCN gages inside the SST's limits"


def _curve_from_record(folder: Path, aep_factor: float) -> None:
    """Rewrite every scale's SST curve as the record's own maxima at their Weibull AEPs, the AEPs times a factor."""
    values: dict[str, list[float]] = {}
    for r in csv.DictReader((folder / "por_ams.csv").read_text("utf-8").splitlines()):
        values.setdefault(r["scale"], []).append(float(r["ams_in"]))
    rows = []
    for scale, maxima in values.items():
        ordered = sorted(maxima, reverse=True)
        rows += [[VARIANT, LAW, scale, aep_factor * (i + 1) / (len(ordered) + 1), v] for i, v in enumerate(ordered)]
    _write(folder, "curves", ["variant", "law", "scale", "aep", "depth_in"], rows, ("curve: exact, first bin edge at or below the AEP, bin 0.01 in; ends at the deepest pair",))


@pytest.mark.parametrize("aep_factor, share", [(1.0, 1.0), (1.0 / 50.0, 0.0)])
def test_the_record_envelope_counts_the_order_statistics_inside_their_beta_limits(own_basin, aep_factor, share):
    # Arrange: on the record's own empirical curve each order statistic sits at its Beta mean; with every AEP fifty times rarer, none does.
    _curve_from_record(own_basin / "sst" / "rainfall", aep_factor)

    # Act
    found = B.metrics(B.load(own_basin))

    # Assert
    assert found["record_envelope_share"] == pytest.approx(share)


INFORMATION_ONLY = {"anchors": "anchor_rate_ratio", "homogeneity": "homogeneity_h1", "gev-line": "gev_share", "pet": "pet_difference_percent",
                    "scales-poor": "scales_poor_share"}


@pytest.mark.parametrize("value", [0.0, 0.5, 1e6, -1e6, math.nan])
def test_the_information_checks_never_warn_or_fail_or_move_the_banner(value):
    from stochastics.study.report import nonparametric_sst_rules as F

    # Act: every information check at a value far past any limit, and every other metric absent from the run.
    found = {c.key: c for c in F.evaluate(dict.fromkeys(INFORMATION_ONLY.values(), value), SstRecipe())}
    alone = [found[key] for key in INFORMATION_ONLY]

    # Assert: shown, not graded, and a run of only these has no verdict to move.
    assert all(c.status == K.INFO and not c.fix for c in alone)
    assert K.verdict(alone) == K.verdict([])


@pytest.mark.parametrize("value, status", [(0.9, K.PASS), (0.85, K.PASS), (0.84, K.WARN), (0.74, K.FAIL)])
def test_the_record_envelope_check_grades_at_its_limits(value, status):
    from stochastics.study.report import nonparametric_sst_rules as F

    found = {c.key: c for c in F.evaluate({"record_envelope_share": value}, SstRecipe())}
    rule = next(r for r in F.RULES if r.metric == "record_envelope_share")
    assert rule.title == "SST inside the record's sampling envelope" and rule.section == "conformance"
    assert found[rule.key].status == status


def test_the_poor_share_counts_the_scales_rated_poor_against_their_record(basin):
    # Arrange
    data = B.load(basin)

    # Act
    errors = [B.record_error(data, n) for n in B.graded_scales(data)]

    # Assert
    rated = [e for e in errors if math.isfinite(e)]
    assert B.metrics(data)["scales_poor_share"] == pytest.approx(sum(abs(e) > 20.0 for e in rated) / len(rated))


@pytest.mark.parametrize("metric, value, status", [
    ("atlas14_median_percent", 10.0, K.PASS), ("atlas14_median_percent", 10.1, K.WARN), ("atlas14_median_percent", 20.1, K.FAIL),
    ("atlas14_worst_percent", 20.0, K.PASS), ("atlas14_worst_percent", 35.0, K.WARN), ("atlas14_worst_percent", 35.1, K.FAIL),
    ("atlas14_inside", 0.8, K.PASS), ("atlas14_inside", 0.79, K.WARN), ("atlas14_inside", 0.59, K.FAIL),
    ("ghcn_median_percent", 9.9, K.PASS), ("ghcn_median_percent", 20.0, K.WARN), ("ghcn_median_percent", 21.0, K.FAIL),
    ("ghcn_worst_percent", 19.0, K.PASS), ("ghcn_worst_percent", 34.0, K.WARN), ("ghcn_worst_percent", 40.0, K.FAIL),
    ("ghcn_inside", 0.9, K.PASS), ("ghcn_inside", 0.6, K.WARN), ("ghcn_inside", 0.5, K.FAIL),
    ("scales_poor_share", 0.10, K.INFO), ("scales_poor_share", 0.2, K.INFO), ("scales_poor_share", 0.26, K.INFO),
])
def test_the_scale_checks_grade_at_their_limits(metric, value, status):
    # Arrange
    from stochastics.study.report import nonparametric_sst_rules as F

    # Act
    found = {c.key: c for c in F.evaluate({metric: value}, SstRecipe())}

    # Assert
    key = next(r.key for r in F.RULES if r.metric == metric)
    assert found[key].status == status


def test_without_atlas_14_or_the_gages_their_checks_read_not_available(own_basin):
    # Arrange
    for name in ("atlas14.csv", "gage_reference.csv"):
        (own_basin / "sst" / "rainfall" / name).unlink()

    # Act
    found = {c.key: c.status for c in B.load(own_basin).checks}

    # Assert
    for key in ("atlas14-median", "atlas14-worst", "atlas14-inside", "ghcn-median", "ghcn-worst", "ghcn-inside"):
        assert found[key] == K.NOT_AVAILABLE, key
    assert found["scales-poor"] != K.NOT_AVAILABLE


def test_the_conformance_by_scale_table_rates_every_scale_and_says_why_the_gages_skip_one(basin):
    # Act
    page = B.build_report(basin)

    # Assert
    table = page.split('id="scale-grades"', 1)[1].split('<table class="summary grades">', 1)[1].split("</table>", 1)[0]
    assert table.count('<tr><th scope="row">') == len(B.graded_scales(B.load(basin))) == SUBBASINS + 3
    assert "+25 % P" in table and "−7 % G" in table and "+0 % E" in table
    assert "GHCN: the sub-basin covers no sampling cell" in table
    assert "The GHCN gages cover 3 of 15 scales" in page
    assert page.index('id="conformance-summary"') < page.index('id="scale-grades"')


def test_a_page_without_the_gages_drops_their_columns(own_basin):
    # Arrange
    (own_basin / "sst" / "rainfall" / "gage_reference.csv").unlink()

    # Act
    page = B.build_report(own_basin)

    # Assert
    table = page.split('id="scale-grades"', 1)[1].split('<table class="summary grades">', 1)[1].split("</table>", 1)[0]
    assert "SST vs Atlas 14, reduced" in table and "SST vs GHCN gages" not in table and "GHCN:" not in table


def test_the_conformance_by_scale_draws_a_rated_subbasin_map(basin):
    # Act
    page = B.build_report(basin)

    # Assert: every sub-basin is coloured in every view, the views switch reference and AEP, the record view is the AEP 0.5-and-rarer error
    section = page.split('id="scale-grades"', 1)[1].split("<h3", 1)[0]
    assert section.count('<path class="sb ') == SUBBASINS
    for label in ("Record", "Atlas 14", "GHCN gages", "AEP 0.1", "AEP 0.02", "AEP 0.01"):
        assert f">{label}<" in section, label
    data = B.load(basin)
    first = sorted(data.subbasins)[0]
    letter = basin_map.rating_class(B.record_error(data, first))[0]
    assert f"s-reca1-{letter}" in section
    assert section.index("<svg") < section.index('<table class="summary grades">')


def test_without_a_map_the_conformance_by_scale_keeps_its_table(own_basin):
    # Arrange
    (own_basin / "gis" / "map.json").unlink()

    # Act
    page = B.build_report(own_basin)

    # Assert
    section = page.split('id="scale-grades"', 1)[1].split("<h3", 1)[0]
    assert '<table class="summary grades">' in section and "<svg" not in section


def test_a_counted_rate_run_reads_the_base_meteorology_and_rescales_its_storm_rain(own_basin):
    # The meteorology step writes its tables for the base measure: temperature and PET do not depend on the storm rate, and the SST's
    # storm rain per year scales with it, so a counted-rate run reads them with its rain scaled by its rate over the base rate.
    folder = own_basin / "sst" / "rainfall"
    counted = f"{VARIANT}-counted"
    for name, scale in (("curves", 1.0), ("bands", 1.0), ("rate_curves", 0.5)):
        path = folder / f"{name}.csv"
        lines = path.read_text("utf-8").splitlines()
        extra = []
        for line in lines:
            if line.startswith(f"{VARIANT},"):
                parts = line.replace(VARIANT, counted, 1).split(",")
                if name == "rate_curves":
                    parts[-1] = f"{float(parts[-1]) * scale:g}"
                extra.append(",".join(parts))
        path.write_text("\n".join(lines + extra) + "\n", "utf-8")
    recipe = SstRecipe.from_dict({"arrivals": {"rate": "counted"}})

    # Act
    data = B.load(own_basin, recipe)
    page = B.build_report(own_basin, recipe)

    # Assert
    assert data.variant == counted
    sst = [r for r in data.rows(f"rain_volume_{counted}") if r["source"] == f"sst_{LAW}"]
    assert sst and all(float(r["inches_per_year"]) == pytest.approx(4.5) for r in sst)
    assert data.rows(f"met_quantiles_{counted}") == data.rows(f"met_quantiles_{VARIANT}")
    assert 'id="et"' in page and 'id="temperature"' in page and 'id="storm-rain"' in page
    assert "pet_difference_percent" in B.metrics(data)


def test_meteorology_without_the_record_side_says_why_its_comparisons_were_not_made(own_basin):
    # A study without an observed record series writes only the SST's side of the meteorology tables.
    path = own_basin / "sst" / "rainfall" / f"met_quantiles_{VARIANT}.csv"
    lines = path.read_text("utf-8").splitlines()
    path.write_text("\n".join(line for line in lines if not line.startswith(("por", "same_dates"))) + "\n", "utf-8")

    reasons = B.not_checked_reasons(B.load(own_basin))

    for key in ("temperature", "pet", "pet-dates"):
        assert "observed record series" in reasons[key], key


def test_the_lmoment_section_names_discordant_sub_basins_by_the_critical_value_for_their_count(own_basin):
    # Arrange: 12 record sub-basins, whose Hosking-Wallis critical discordancy (Table 3.1) is 2.757, not 3.
    folder = own_basin / "sst" / "rainfall"
    subs = [f"SB{i:02d}" for i in range(1, SUBBASINS + 1)]
    d = {subs[0]: 2.9, subs[1]: 2.7}
    _write(folder, "lmoments", ["variant", "law", "scale", "l1", "l_cv", "t3", "t4", "discordancy"],
           [[v, law, s, 3.0, 0.2, 0.2, 0.15, d.get(s, 1.0) if v == "por" else 1.0] for v, law in (("por", ""), (VARIANT, LAW)) for s in subs]
           + [[v, law, "BA", 3.2, 0.2, 0.2, 0.163, ""] for v, law in (("por", ""), (VARIANT, LAW))])

    # Act
    html = B._section_lmoments(B.load(own_basin))

    # Assert
    assert "discordancy above 2.757 (Hosking and Wallis's critical value for 12 sites): SB01." in html


def test_the_quality_section_lists_every_storm_total_qaqc_corrected(own_basin):
    # Arrange: one cell the isolated-total rule corrected
    folder = own_basin / "sst" / "rainfall"
    _write(folder, "qaqc_totals", ["storm", "storm_date", "row", "column", "found_in", "written_in", "neighbour_median_in", "ratio"],
           [[11, "1980-01-25", 169, 89, 87.039, 8.4, 6.81, 12.78]],
           ("rule total_isolated correct: a storm total of 20 in or more at 5 times or more its 7 by 7 neighbours' median",))

    # Act
    html = B._quality_body(B.load(own_basin))

    # Assert
    assert "Storm totals corrected" in html and "1980-01-25" in html and "169, 89" in html and "87.04" in html and "8.40" in html
    assert "at 5 times or more" in html

def test_the_lmoment_section_says_when_no_record_sub_basin_has_a_discordancy(own_basin):
    # Arrange: discordancy left empty at every record sub-basin, as when one site's ratios cannot be fitted
    folder = own_basin / "sst" / "rainfall"
    subs = [f"SB{i:02d}" for i in range(1, SUBBASINS + 1)]
    _write(folder, "lmoments", ["variant", "law", "scale", "l1", "l_cv", "t3", "t4", "discordancy"],
           [[v, law, s, 3.0, 0.2, 0.2, 0.15, "" if v == "por" else 1.0] for v, law in (("por", ""), (VARIANT, LAW)) for s in subs]
           + [[v, law, "BA", 3.2, 0.2, 0.2, 0.163, ""] for v, law in (("por", ""), (VARIANT, LAW))])

    # Act
    html = B._section_lmoments(B.load(own_basin))

    # Assert
    assert "No record sub-basin's discordancy could be measured." in html and "for 0 sites" not in html


def test_the_lmoment_section_writes_the_critical_value_without_trailing_zeros(own_basin):
    # Arrange: 15 record sub-basins, whose critical discordancy is 3
    folder = own_basin / "sst" / "rainfall"
    subs = [f"SB{i:02d}" for i in range(1, 16)]
    _write(folder, "lmoments", ["variant", "law", "scale", "l1", "l_cv", "t3", "t4", "discordancy"],
           [["por", "", s, 3.0, 0.2, 0.2, 0.15, 1.0] for s in subs] + [["por", "", "BA", 3.2, 0.2, 0.2, 0.163, ""]])

    # Act
    html = B._section_lmoments(B.load(own_basin))

    # Assert
    assert "discordancy above 3 (Hosking and Wallis's critical value for 15 sites)" in html


def test_the_parametric_curve_is_drawn_beside_the_nonparametric_curve_and_never_graded(own_basin):
    # Arrange: the parametric step's table, the basin and one sub-basin
    folder = own_basin / "sst" / "rainfall"
    rows = [[s, a, d, 0.05] for s in ("BA", "SB01") for a, d in ((0.9, 1.6), (0.5, 3.1), (0.1, 5.2), (0.01, 8.6))]
    before = B.build_report(own_basin)
    _write(folder, "parametric_curves", ["scale", "aep", "depth_in", "standard_error_in"], rows,
           ("curve: parametric, the pooled GPD above u = 1 in",))

    # Act
    page = B.build_report(own_basin)

    # Assert: the section draws both curves and tables every scale; the checks are the nonparametric curve's alone
    assert 'id="parametric"' not in before and 'id="parametric"' in page
    for text in ("Parametric, BA", "Parametric, SB01", "Standard error, SB01", "the pooled GPD above u = 1 in",
                 "every check on this page reads the nonparametric curve"):
        assert text in page, text
    strip = re.compile(r'<h3 id="parametric">.*?(?=<h3 id=)', re.DOTALL)
    link = re.compile(r'<a class="c\d" href="#parametric">[^<]*</a>')
    assert link.sub("", strip.sub("", page)) == strip.sub("", before)
