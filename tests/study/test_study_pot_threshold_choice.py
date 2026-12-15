"""Tests for the automatic POT threshold: stability first, the score test as a floor."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_steps.pot_fit import STABLE_P_LINE, ThresholdChoice, stable_threshold


def row(u, p, xi, band, star, star_band, rate=10.0):
    return {"u_in": u, "p": p, "rate": rate, "xi": xi, "xi_lo": xi - band, "xi_hi": xi + band,
            "scale_star": star, "scale_star_lo": star - star_band, "scale_star_hi": star + star_band}


def test_the_lowest_line_whose_fit_sits_inside_every_higher_band_is_chosen():
    rows = [row(0.5, 0.001, 0.00, 0.01, 0.95, 0.02, rate=25.0),   # shape drifts below the higher bands
            row(1.0, 0.40, 0.05, 0.03, 0.81, 0.05, rate=14.0),
            row(1.5, 0.80, 0.06, 0.04, 0.80, 0.06, rate=8.0),
            row(2.0, 0.70, 0.055, 0.05, 0.80, 0.08, rate=4.0),
            row(3.0, math.nan, 0.05, 0.07, 0.82, 0.12, rate=1.5)]
    choice = stable_threshold(rows)
    assert isinstance(choice, ThresholdChoice)
    assert choice.u_in == 1.0
    assert choice.rate_at_u == 14.0
    assert choice.flags == ()
    assert "1" in choice.reason


def test_a_stable_line_whose_score_test_is_under_the_floor_is_passed_over():
    rows = [row(1.0, STABLE_P_LINE / 2, 0.05, 0.03, 0.80, 0.05),
            row(1.5, 0.30, 0.05, 0.04, 0.80, 0.06),
            row(2.0, 0.40, 0.05, 0.05, 0.80, 0.08),
            row(3.0, math.nan, 0.05, 0.07, 0.80, 0.12)]
    assert stable_threshold(rows).u_in == 1.5


def test_the_modified_scale_must_be_stable_too():
    rows = [row(1.0, 0.5, 0.05, 0.03, 0.60, 0.02),                # scale far below the higher bands
            row(1.5, 0.5, 0.05, 0.04, 0.80, 0.06),
            row(2.0, 0.5, 0.05, 0.05, 0.80, 0.08),
            row(3.0, math.nan, 0.05, 0.07, 0.80, 0.12)]
    assert stable_threshold(rows).u_in == 1.5


def test_no_stable_line_returns_none_with_its_reason():
    rows = [row(1.0, 0.01, 0.00, 0.01, 0.80, 0.01),
            row(1.5, 0.01, 0.20, 0.01, 0.50, 0.01),
            row(2.0, math.nan, 0.40, 0.01, 0.30, 0.01)]
    choice = stable_threshold(rows)
    assert choice.u_in is None and choice.rate_at_u is None
    assert "no line" in choice.reason
    assert "score-test-under-0.10" in choice.flags


def test_rows_read_from_a_csv_as_text_and_out_of_order_are_accepted():
    rows = [row(1.5, 0.8, 0.06, 0.04, 0.80, 0.06), row(1.0, 0.4, 0.05, 0.03, 0.81, 0.05), row(2.0, "", 0.055, 0.05, 0.80, 0.08)]
    text = [{key: ("" if value == "" else str(value)) for key, value in r.items()} for r in rows]
    assert stable_threshold(text).u_in == 1.0


def test_the_last_line_has_no_score_test_so_it_is_never_chosen():
    rows = [row(1.0, 0.01, 0.0, 0.001, 0.5, 0.001), row(2.0, math.nan, 0.2, 0.5, 0.8, 0.5)]
    assert stable_threshold(rows).u_in is None


def test_the_flag_reports_a_score_test_under_the_classic_line_everywhere():
    rows = [row(1.0, 0.06, 0.05, 0.03, 0.80, 0.05), row(1.5, 0.07, 0.05, 0.04, 0.80, 0.06), row(2.0, math.nan, 0.05, 0.05, 0.80, 0.08)]
    choice = stable_threshold(rows)
    assert choice.u_in == 1.0
    assert choice.flags == ("score-test-under-0.10",)


def test_an_empty_table_is_refused():
    with pytest.raises(ValueError, match="threshold"):
        stable_threshold([])
