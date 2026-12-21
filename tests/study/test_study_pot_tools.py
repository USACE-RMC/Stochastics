"""Tests that the POT tools reach RMC.Numerics, and that the fast site rule agrees with Numerics' runs where it should."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pynumerics")

from stochastics.study.sst_steps.pot_tools import autocorrelations, hypothesis_tests, peaks_over_threshold
from stochastics.study.sst_steps.site_pot import site_event_mask

FIRST = np.datetime64("1990-01-01", "D")


def test_numerics_keeps_the_peak_of_each_run():
    values = np.zeros(40)
    values[[5, 6, 7]] = (1.0, 3.0, 2.0)
    values[[20, 21]] = (5.0, 4.0)
    days, depths = peaks_over_threshold(values, FIRST, 0.5, 3)
    assert days.tolist() == [6, 20]
    assert depths.tolist() == [3.0, 5.0]


def test_numerics_is_strict_at_the_threshold():
    values = np.zeros(20)
    values[4] = 2.0
    assert peaks_over_threshold(values, FIRST, 2.0, 3)[0].size == 0


def test_the_site_rule_and_numerics_agree_on_sparse_storms_at_a_high_line():
    rng = np.random.default_rng(8)
    series = np.zeros(20000)
    centres = np.flatnonzero(rng.random(series.size) < 0.01)
    depth = 1 + rng.exponential(1.5, size=centres.size)
    for centre, value in zip(centres, depth, strict=True):
        series[centre:centre + 3] = np.maximum(series[centre:centre + 3], value * np.array([0.7, 1.0, 0.6])[:min(3, series.size - centre)])
    line = 3.0
    fast = np.flatnonzero(site_event_mask(series[:, None].astype(np.float32), 4)[:, 0])
    fast = fast[series[fast] > line]
    days, _ = peaks_over_threshold(series, FIRST, line, 3)
    assert abs(fast.size - days.size) <= 0.03 * days.size
    assert np.isin(days, fast).mean() > 0.95


def test_the_acf_is_numerics_and_a_white_series_stays_near_zero():
    rng = np.random.default_rng(1)
    lags, acf, partial_lags, pacf = autocorrelations(rng.normal(size=4000), 20)
    assert lags[0] == 0 and acf[0] == pytest.approx(1.0)
    assert partial_lags[0] == 1 and pacf.size == 20
    assert np.abs(acf[1:]).max() < 0.08


def test_the_tests_hold_on_white_noise_and_see_a_trend():
    rng = np.random.default_rng(2)
    white = hypothesis_tests(rng.normal(size=400))
    assert set(white) == {"ljung_box", "wald_wolfowitz", "mann_kendall", "mann_whitney"}
    assert min(white.values()) > 0.01
    trended = hypothesis_tests(rng.normal(size=400) + np.linspace(0, 3, 400))
    assert trended["mann_kendall"] < 1e-4


def test_a_run_keeps_its_last_equal_maximum():
    values = np.zeros(25)
    values[[5, 6, 12]] = 4.
    offsets, peaks = peaks_over_threshold(values, FIRST, 1., 2)
    assert offsets.tolist() == [6, 12]
    assert peaks.tolist() == [4., 4.]


def test_the_series_and_the_separation_are_checked():
    with pytest.raises(ValueError, match="min_steps_between_events"):
        peaks_over_threshold(np.zeros(5), FIRST, 1., -1)
    with pytest.raises(ValueError, match="min_steps_between_events"):
        peaks_over_threshold(np.zeros(5), FIRST, 1., 1.5)
    with pytest.raises(ValueError, match="daily vector"):
        peaks_over_threshold(np.zeros((5, 2)), FIRST, 1., 1)
    offsets, peaks = peaks_over_threshold(np.empty(0), FIRST, 1., 1)
    assert offsets.size == 0 and peaks.size == 0
