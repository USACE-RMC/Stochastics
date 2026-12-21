"""A requested lag must identify exactly one stored column."""

import numpy as np
import pytest

from stochastics.domain.grow.exceedances import Sites


def test_lag_order_missing_and_ambiguous_matches():
    sites = Sites(np.ones((1, 1, 5)), np.zeros((1, 1, 5), int), np.ones((1, 2, 1, 5)),
                  np.array([10., 20.]), np.array([1.]), 5., np.array([0]), np.array([2000]))
    assert sites.with_lags([20., 10.]).lags_km.tolist() == [20., 10.]
    for lag in [30., np.nan]:
        with pytest.raises(ValueError, match="lags_km"):
            sites.with_lags([lag])
    duplicate = sites.with_lags([10., 10.])
    with pytest.raises(ValueError, match="found 2"):
        duplicate.with_lags([10.])
