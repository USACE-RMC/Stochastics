"""Tests for the selection line v: the highest mark such that storms below it supply at most 2 % of the worst sub-basin's annual maxima."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("stochastics")

from stochastics.study.sst_steps.pot_series import (
    SELECTION_SHARE,
    annual_maximum_shares,
    choose_selection_line,
    write_selection,
)


def test_shares_of_two_atoms_are_the_poisson_probabilities_that_each_is_the_year_maximum():
    # Arrange: a low-mark storm at 1 in, 2 a year, and a high-mark storm at 3 in, 0.5 a year, at one target.
    values = np.array([[1.0, 3.0]])
    rates = np.array([2.0, 0.5])
    marks = np.array([0.8, 4.0])
    # Act
    shares = annual_maximum_shares(values, rates, marks, lines=(1.0, 5.0))
    # Assert: the low storm is the maximum in a year with it and without the high one.
    wet = 1.0 - math.exp(-2.5)
    assert shares[0, 0] == pytest.approx((1.0 - math.exp(-2.0)) * math.exp(-0.5) / wet, rel=1e-14)
    assert shares[1, 0] == pytest.approx(1.0, rel=1e-14)


def test_tied_values_share_their_year_maximum_in_proportion_to_their_rates():
    values = np.array([[2.0, 2.0]])
    shares = annual_maximum_shares(values, np.array([1.0, 3.0]), np.array([0.5, 1.5]), lines=(1.0,))
    assert shares[0, 0] == pytest.approx(0.25, rel=1e-14)


def test_shares_match_a_simulation_of_poisson_years():
    # Arrange: events of two kinds at three targets.
    rng = np.random.default_rng(7)
    n = 4000
    marks = rng.uniform(0.0, 3.0, n)
    values = marks[None, :] * rng.uniform(0.5, 1.5, (3, n))
    rates = np.full(n, 6.0 / n)
    # Act
    shares = annual_maximum_shares(values, rates, marks, lines=(1.0, 2.0))
    # Assert: against years drawn from the same events.
    wins, total = np.zeros((2, 3)), 0
    for _ in range(30000):
        chosen = rng.integers(0, n, rng.poisson(6.0))
        if chosen.size == 0:
            continue
        total += 1
        top = values[:, chosen].argmax(axis=1)
        wins += marks[chosen][top][None, :] < np.array([1.0, 2.0])[:, None]
    assert np.allclose(shares, wins / total, atol=0.012)


def test_the_line_is_the_highest_where_the_worst_target_stays_at_or_under_the_share():
    # Arrange
    shares = np.array([[0.0, 0.004], [0.007, 0.019], [0.03, 0.07]])
    # Act
    line = choose_selection_line(shares, (1.0, 1.5, 2.0), basis="routed", names=["A", "B"])
    # Assert
    assert SELECTION_SHARE == 0.02
    assert line.v_in == 1.5 and line.basis == "routed" and line.worst_name == "B"
    assert line.worst == pytest.approx(0.019) and line.median == pytest.approx(0.013)


def test_no_line_passing_gives_no_line():
    line = choose_selection_line(np.array([[0.05, 0.1]]), (1.0,), basis="rainfall")
    assert math.isnan(line.v_in) and line.worst_name == ""


def test_the_basis_must_be_routed_or_rainfall():
    with pytest.raises(ValueError, match="basis"):
        choose_selection_line(np.zeros((1, 1)), (1.0,), basis="gauged")


def test_the_selection_table_names_the_basis_and_the_chosen_line(tmp_path):
    shares = np.array([[0.0, 0.004], [0.007, 0.019], [0.03, 0.07]])
    line = choose_selection_line(shares, (1.0, 1.5, 2.0), basis="rainfall", names=["A", "B"])
    with write_selection(tmp_path / "selection.csv", line).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["chosen"] for r in rows] == ["0", "1", "0"] and {r["basis"] for r in rows} == {"rainfall"}
    assert rows[2]["worst_name"] == "B" and float(rows[2]["worst_share"]) == 0.07
