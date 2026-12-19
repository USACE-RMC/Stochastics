"""Exercise the long-run verification path with a small replication count."""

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
