"""Tests for the GPA ladder: the catalog's binned survival against Poisson-GPA theory at thresholds set by placed pairs a year."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from stochastics.study.sst_steps.pot_ladder import LADDER_PAIRS, gpa_ladder, ladder_reach, write_ladder

BIN = 0.005


def _gpa_curve(rate=20.0, k=-0.06, alpha=0.8, top=60.0):
    """Placed pairs a year above each edge of an exact Poisson-GPA process above 0 in, Hosking's GPA."""
    x = np.arange(int(top / BIN) + 1) * BIN
    survival = (1.0 - k * x / alpha) ** (1.0 / k)
    curve = rate * survival
    curve[-1] = 0.0
    return curve


def test_the_ladder_recovers_the_shape_and_the_modified_scale_of_a_gpa_process():
    # Arrange
    k, alpha = -0.06, 0.8
    curve = _gpa_curve(k=k, alpha=alpha)
    # Act
    rows = gpa_ladder(curve, bin_in=BIN)
    # Assert: every rung reads the same shape and the same modified scale alpha + k u, and its GEV meets the exact curve.
    for row in rows:
        assert row["k"] == pytest.approx(k, abs=2e-3)
        assert row["modified_scale_in"] == pytest.approx(alpha, rel=2e-3)
        assert abs(row["pot_gev_pct"]) < 0.5
    assert [row["rung"] for row in rows] == list(LADDER_PAIRS)
    assert all(row["pairs_per_year"] >= row["rung"] for row in rows)


def test_the_ladder_reads_the_l_moments_of_a_linear_survival_exactly():
    # Arrange: uniform exceedances on (u, u + 1): mean excess 1/2, L-scale 1/6, so k = 1 and alpha = 1.
    curve = np.zeros(1001)
    edges = np.arange(1001) * 0.01
    curve[:] = np.clip(2.0 - edges, 0.0, None) * 4.0
    curve[:101] = np.linspace(8.0, 4.0, 101)
    # Act
    row = gpa_ladder(curve, bin_in=0.01, rungs=(4.0,))[0]
    # Assert
    assert row["u_in"] == pytest.approx(1.0)
    assert row["l1_in"] == pytest.approx(0.5, abs=1e-12) and row["l2_in"] == pytest.approx(1.0 / 6.0, abs=1e-12)
    assert row["k"] == pytest.approx(1.0, abs=1e-10) and row["alpha_in"] == pytest.approx(1.0, abs=1e-10)


def test_the_reach_ends_where_an_incomplete_catalog_bends_the_ladder():
    # Arrange: a GPA process above 3 pairs a year and a thinned catalog below it, as a catalog that stops keeping storms.
    curve = _gpa_curve()
    edge = int(np.flatnonzero(curve >= 3.0)[-1])
    curve[:edge] = curve[edge] + (curve[:edge] - curve[edge]) * 0.15
    # Act
    rows = gpa_ladder(curve, bin_in=BIN)
    reach = ladder_reach(rows)
    # Assert: the rungs at and above 3 pairs a year hold, those below do not.
    assert reach["reach_pairs_per_year"] == 3.0 and reach["grade"] == "pass"
    assert all(row["holds"] for row in rows if row["rung"] <= 3.0)
    assert not all(row["holds"] for row in rows if row["rung"] > 3.0)


def test_the_reach_grades_warn_and_fail_on_the_predeclared_lines():
    def rows_holding(*holding):
        return [{"rung": r, "holds": r in holding} for r in LADDER_PAIRS]

    assert ladder_reach(rows_holding(0.5, 1.0, 1.6, 2.0))["grade"] == "warn"
    assert ladder_reach(rows_holding(0.5, 1.0))["grade"] == "fail"
    assert ladder_reach(rows_holding(1.0, 1.6, 2.0, 3.0))["reach_pairs_per_year"] == 0.0
    assert ladder_reach(rows_holding(*LADDER_PAIRS))["reach_pairs_per_year"] == LADDER_PAIRS[-1]


def test_a_rung_the_curve_never_reaches_is_left_out():
    curve = _gpa_curve(rate=2.5)
    rows = gpa_ladder(curve, bin_in=BIN)
    assert max(row["rung"] for row in rows) == 2.0


def test_the_ladder_table_round_trips(tmp_path):
    rows = gpa_ladder(_gpa_curve(), bin_in=BIN)
    path = write_ladder(tmp_path / "gpa_ladder.csv", {"groups10": rows})
    with path.open(newline="", encoding="utf-8") as handle:
        read = list(csv.DictReader(handle))
    assert [float(r["rung"]) for r in read] == list(LADDER_PAIRS) and {r["candidate"] for r in read} == {"groups10"}
    assert float(read[0]["k"]) == pytest.approx(rows[0]["k"], rel=1e-15)
