"""Exercise the long-run verification path with a small replication count."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
VERIFICATION = ROOT / "verification" / "python"


def test_parametric_receipt_uses_the_test_catalog_and_records_run_spread(monkeypatch):
    monkeypatch.syspath_prepend(str(VERIFICATION))
    import is_vs_plain_monte_carlo as experiment

    monkeypatch.setattr(experiment, "PARAMETRIC_REPLICATIONS", 3)
    rows = experiment.parametric_rows()
    problem = experiment.parametric.world()
    fixed = [row for row in rows if row["estimator"] == "fixed-quota band design"]
    np.testing.assert_array_equal([row["level"] for row in fixed], problem.levels)
    for row in rows:
        assert row["p10"] <= row["p90"]
        assert row["run_sd"] == pytest.approx(row["standard_error_of_mean"] * np.sqrt(3))


def test_verification_tables_track_the_receipt_and_use_run_variance(monkeypatch):
    monkeypatch.syspath_prepend(str(VERIFICATION))
    import sampling_report as report

    receipt = json.loads(report.RECEIPT.read_text(encoding="utf-8"))
    page = report.PAGE.read_text(encoding="utf-8")
    assert report.update_tables(page, receipt) == page
    for problem in (report.EVENTS, report.YEARS):
        pairs = report.comparison(receipt["rows"], problem)
        assert len(pairs) == 5
        assert pairs == report.comparison(list(reversed(receipt["rows"])), problem)
        for plain, band in pairs:
            assert band["variance_ratio"] == pytest.approx((plain["run_sd"] / band["run_sd"]) ** 2)
            assert plain["level"] == band["level"]
            for row in (plain, band):
                n = receipt["replications"]["parametric"]
                assert row["run_sd"] == pytest.approx(row["standard_error_of_mean"] * np.sqrt(n))
                assert 0. < row["p10"] <= row["p90"]
    # A proposal can make common annual levels less precise while improving the rarest ones.
    yearly = report.comparison(receipt["rows"], report.YEARS)
    assert yearly[0][1]["variance_ratio"] < 1. < yearly[-1][1]["variance_ratio"]
    assert "Variance gain" not in report.tables(receipt)["quadrature"]


def test_spread_reduction_and_variance_gain_have_different_units(monkeypatch):
    monkeypatch.syspath_prepend(str(VERIFICATION))
    import sampling_report as report

    row = {"problem": report.EVENTS, "level": 30., "truth": .01}
    plain = dict(row, estimator=report.PLAIN, run_sd=.004)
    band = dict(row, estimator=report.BAND, run_sd=.002, variance_ratio=4.)
    assert "40.0% | 20.0% | 50% less | 4×" in report.comparison_table([band, plain], report.EVENTS)
    with pytest.raises(ValueError, match="mismatched"):
        report.comparison([plain, dict(band, level=31.)], report.EVENTS)
