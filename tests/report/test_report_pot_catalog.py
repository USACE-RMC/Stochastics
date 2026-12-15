"""Tests for the POT scoring helpers and the POT Storm Catalog Report built from a small set of tables."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("stochastics")

from stochastics.study.sst_steps.common import weibull_anchor_depths
from stochastics.study.sst_steps.hour_pass import START_DAYS
from stochastics.study.sst_steps.pot_score import (
    OBSERVED_T,
    calibrated_rate,
    depth_at,
    observed_record,
    rate_at,
    rows_curve,
    tail,
)
from stochastics.study.sst_steps.site_pot import BIN_IN, BINS
from stochastics.study.setup import BasinSetup

from stochastics.study.report import pot_catalog
from stochastics.study.report import pot_catalog_rules as F


def test_depth_at_and_rate_at_invert_each_other_on_an_exponential_curve():
    edges = np.arange(BINS + 1) * BIN_IN
    curve = 10.0 * np.exp(-edges / 0.8)
    for depth in (0.37, 1.0, 2.55):
        assert depth_at(curve, rate_at(curve, depth)) == pytest.approx(depth, abs=1e-9)
    assert depth_at(curve, 100.0) == 0.0


def test_tail_counts_the_pairs_strictly_above_each_edge():
    counts = np.zeros(BINS + 1, dtype=np.int64)
    counts[[0, 5, 5, 12]] = [3, 2, 2, 1]
    assert tail(counts)[0] == 3 and tail(counts)[4] == 3 and tail(counts)[5] == 1 and tail(counts)[12] == 0


def test_rows_curve_is_the_mean_share_of_placements_above_a_depth_per_year():
    rows = [np.array([0.5, 1.5, 2.5, 3.5]), np.array([0.0, 0.0, 4.0, 4.0])]
    curve = rows_curve(rows, years=2.0)
    assert curve[int(1.0 / BIN_IN)] == pytest.approx((3 / 4 + 2 / 4) / 2.0)
    assert curve[int(3.0 / BIN_IN)] == pytest.approx((1 / 4 + 2 / 4) / 2.0)


def test_calibrated_rate_back_solves_the_rate_that_meets_each_anchor():
    rows = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 1.0, 5.0, 5.0])]
    rate, per = calibrated_rate(rows, {2.0: 2.5, 10.0: 4.5})
    assert per[2.0] == pytest.approx(-np.log(0.5) / (4 / 8))
    assert per[10.0] == pytest.approx(-np.log(0.9) / (2 / 8))
    assert rate == pytest.approx(np.median([per[2.0], per[10.0]]))


def test_observed_record_reads_calendar_annual_maxima_with_a_band_around_the_point():
    rng = np.random.default_rng(1)
    home = np.zeros(START_DAYS * 24, dtype=np.float32)
    stamps = np.datetime64("1979-02-01T00", "h") + np.arange(home.size)
    years = stamps.astype("datetime64[Y]").astype(int) + 1970
    peaks = {}
    for year in range(1980, 2025):
        at = np.flatnonzero(years == year)[100]
        peaks[year] = home[at] = rng.gamma(4.0, 1.0)
    out = observed_record(home, draws=200)
    assert np.allclose(out["ams"], [peaks[y] for y in range(1980, 2025)])
    point = weibull_anchor_depths(out["ams"], OBSERVED_T)
    for t, p in zip(OBSERVED_T, point):
        assert out["point"][t] == pytest.approx(p) and out["low"][t] <= p <= out["high"][t]


def write_tables(folder, *, record_days=0, rejecting=(0.5, 0.2, 0.02, 0.01)):
    folder.mkdir(parents=True, exist_ok=True)
    run = {"basin": "test", "grid": "aorc-mean", "window_hours": 72, "separation_hours": 72, "variants": ["aorc-mean"], "placements": 10, "years": 45.9, "subbasins": 2, "record_bytes": 1000, "record_days": 10,
           "record_days_differing_from_day_counts": record_days, "gates": {"aorc-mean": {"t00_gap_in": 2e-5, "t00_checked": True}}, "sampled": 5,
           "anchors": {"aorc-mean": {"2.0": 4.0, "5.0": 5.0, "10.0": 6.0}}, "built": "today"}
    (folder / "run.json").write_text(json.dumps(run), "utf-8")

    def table(name, header, rows):
        with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    compare = []
    for candidate, rate, factor, shift in (("pot72", "count", 1.0, 0.0), ("pot72", "calibrated", 0.8, 0.0), ("pot96", "count", 1.0, -0.3), ("top10", "count", 1.0, -2.0),
                                           ("top10", "calibrated", 0.9, -0.5), ("groups10", "count", 1.0, 0.2), ("groups10", "calibrated", 0.82, 0.3)):
        for t in (1.25, 2, 5, 10, 25, 50, 100):
            observed = "" if t not in (2, 5, 10, 25) else 12.0 if (candidate, rate) == ("pot72", "count") else 3.0
            compare.append([candidate, "aorc-mean", rate, 459 if candidate != "pot72" else "", factor, t, 4.0 + t / 50, shift, shift, observed, "" if observed == "" else 1])
    table("compare", ["candidate", "variant", "rate", "storms", "factor", "t_years", "depth_in", "pct_vs_pot", "pct_vs_pot_calibrated", "pct_vs_observed", "inside_observed_band"], compare)
    table("curves", ["candidate", "variant", "rate", "aep", "depth_in"], [[c, "aorc-mean", r, a, 3.0 - np.log(a)] for c, r in (("pot72", "calibrated"), ("top10", "calibrated"),
                                                                                                                  ("groups10", "calibrated"), ("pot72", "count")) for a in (0.5, 0.1, 0.01)])
    table("observed", ["t_years", "depth_in", "low_in", "high_in"], [[t, 3.0 + t / 10, 2.8 + t / 10, 3.3 + t / 10] for t in (2, 5, 10, 25)])
    table("ams", ["year", "depth_in", "aep"], [[1980 + i, 6.0 - i * 0.1, (i + 1) / 46] for i in range(45)])
    table("subbasins", ["candidate", "rate", "factor", "subbasin", "t_years", "depth_in", "pct_vs_pot", "pct_vs_pot_calibrated"],
          [[c, r, 1.0, s, t, 3.0, 1.0, 1.5] for c, r in (("top10", "calibrated"), ("groups10", "calibrated")) for s in ("A", "B") for t in (1.25, 2, 5, 10, 25)])
    table("storage", ["candidate", "kind", "storms", "mb_float32", "mb_compressed", "gb_float32", "gb_compressed"],
          [["top10", "72-hour storm", 459, 6.0, 0.2, 2.8, 0.09], ["groups10", "143-hour storm group", 459, 12.0, 0.3, 5.5, 0.14], ["record", "whole hourly record", 10, 2.0, 0.03, 0.02, 0.001]])
    table("threshold", ["u_in", "p", "rate", "xi", "xi_lo", "xi_hi", "scale_star", "scale_star_lo", "scale_star_hi"],
          [[u, p, 10 / u, 0.01, -0.02, 0.04, 1.2, 1.1, 1.3] for u, p in ((0.5, 0.01), (0.75, 0.2), (1.0, 0.5), (1.5, 0.6))])
    table("sites", ["line_in", "sites", "dispersion", "share_rejecting", "arrival_ratio", "arrival_share_rejecting"],
          [[line, 100, 0.9, share, 0.9, 0.0] for line, share in zip((1.0, 1.5, 2.0, 2.5), rejecting)])
    return BasinSetup("Test basin", "Test", "AORC", "1979-2024", 46)


def test_the_report_grades_poisson_counts_at_the_joint_threshold(tmp_path):
    setup = write_tables(tmp_path)
    data = pot_catalog.load(tmp_path, setup)
    checks = {c.key: c for c in data.checks}
    assert checks["dispersion_reject"].status == F.PASS and checks["dispersion_reject"].value == "2.0%"
    assert checks["top_shape"].status == F.PASS and checks["top_inside"].status == F.PASS
    assert checks["top_calibration"].value == "0.10" and checks["groups_calibration"].status == F.WARN
    assert checks["pot_above_record"].status == F.FAIL


def test_the_report_fails_a_record_that_disagrees_with_the_daily_totals_and_names_a_fix(tmp_path):
    setup = write_tables(tmp_path, record_days=3)
    check = next(c for c in pot_catalog.load(tmp_path, setup).checks if c.key == "record_days")
    assert check.status == F.FAIL and "hour_pass.run" in check.fix


def test_the_report_is_one_page_with_every_part(tmp_path):
    setup = write_tables(tmp_path)
    page = pot_catalog.build_report(tmp_path, setup)
    assert page.startswith("<!doctype html>") and "<title>Test POT Storm Catalog</title>" in page
    for anchor in ("record", "pot", "arms", "subbasins", "rate", "storage", "method"):
        assert f'id="{anchor}"' in page
    assert "Not ready for production" in page


def write_completeness(folder):
    from stochastics.study.sst_steps.pot_ladder import LADDER_PAIRS, write_ladder
    from stochastics.study.sst_steps.pot_series import (
        choose_selection_line,
        write_selection,
    )

    def ladder(reach):
        return [{"rung": r, "pairs_per_year": r * 1.01, "u_in": 3.0 - r / 10, "l1_in": 0.8, "l2_in": 0.42, "k": -0.06, "alpha_in": 0.75,
                 "modified_scale_in": 0.6, "pot_gev_pct": 1.0 if r <= reach else 9.0, "holds": r <= reach} for r in LADDER_PAIRS]

    write_ladder(folder / "gpa_ladder.csv", {"top10": ladder(0.5), "groups10": ladder(3.0), "pot72": ladder(12.0)})
    shares = np.array([[0.0, 0.007], [0.03, 0.07]])
    write_selection(folder / "selection.csv", choose_selection_line(shares, (1.5, 2.0), basis="rainfall", names=["A", "B"]))


def test_the_report_grades_each_catalogs_gpa_ladder_on_the_predeclared_lines(tmp_path):
    # Arrange
    setup = write_tables(tmp_path)
    write_completeness(tmp_path)
    # Act
    checks = {c.key: c for c in pot_catalog.load(tmp_path, setup).checks}
    # Assert: groups 10 holds to 3 pairs a year and passes, top 10 to 0.5 and fails.
    assert checks["groups_ladder"].status == F.PASS and checks["groups_ladder"].value == "3.0 pairs a year"
    assert checks["top_ladder"].status == F.FAIL and "storms" in checks["top_ladder"].fix


def test_the_report_leaves_out_the_ladder_checks_without_the_table(tmp_path):
    setup = write_tables(tmp_path)
    keys = {c.key for c in pot_catalog.load(tmp_path, setup).checks}
    assert "top_ladder" not in keys and "groups_ladder" not in keys


def test_the_report_shows_the_selection_line_and_its_basis(tmp_path):
    setup = write_tables(tmp_path)
    write_completeness(tmp_path)
    page = pot_catalog.build_report(tmp_path, setup)
    assert 'id="completeness"' in page and "1.5 in" in page and "rainfall shares" in page
