"""The shared normal-score helper: the two tie rules, NaN handling and row independence."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm, rankdata

from stochastics._normal_scores import normal_scores


def test_average_ties_match_scipy_average_ranks() -> None:
    x = np.array([3.0, 1.0, np.nan, 3.0, 2.0, 3.0])
    finite = np.isfinite(x)
    expected = np.full(x.shape, np.nan)
    expected[finite] = norm.ppf(rankdata(x[finite], method="average") / (finite.sum() + 1.0))
    got = normal_scores(x, ties="average")
    assert np.isnan(got[2])
    np.testing.assert_allclose(got[finite], expected[finite], rtol=1e-12)
    assert got[0] == got[3] == got[5]


def test_ordinal_ties_follow_position() -> None:
    x = np.array([2.0, 1.0, 2.0])
    np.testing.assert_allclose(normal_scores(x, ties="ordinal"), norm.ppf(np.array([2.0, 1.0, 3.0]) / 4.0), rtol=1e-12)


def test_table_rows_are_scored_one_at_a_time_bit_for_bit() -> None:
    rng = np.random.default_rng(5)
    table = np.round(rng.normal(size=(4, 9)), 1)
    table[rng.random(table.shape) < 0.3] = np.nan
    table[1] = np.nan
    for ties in ("average", "ordinal"):
        whole = normal_scores(table, ties=ties)
        rows = np.vstack([normal_scores(row, ties=ties) for row in table])
        assert np.array_equal(whole.view(np.int64), rows.view(np.int64))


def test_refuses_unknown_rule_and_shape() -> None:
    with pytest.raises(ValueError, match="ties"):
        normal_scores([1.0, 2.0], ties="dense")
    with pytest.raises(ValueError, match="dimensions"):
        normal_scores(np.zeros((2, 2, 2)), ties="ordinal")
