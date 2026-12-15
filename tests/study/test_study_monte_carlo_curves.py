"""A naive Monte Carlo run's curve and band: the empirical annual-maximum quantiles of its simulated years and their order-statistic range."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_steps.tables import monte_carlo_limits, monte_carlo_quantiles


def test_the_curve_is_the_weibull_quantile_of_the_simulated_annual_maxima():
    sample = np.arange(1.0, 100.0)  # 99 years, values 1 to 99
    found = monte_carlo_quantiles(sample, np.array([0.5, 0.1, 0.01]))
    assert found[0] == pytest.approx(50.0) and found[1] == pytest.approx(90.0) and found[2] == pytest.approx(99.0)


def test_an_aep_rarer_than_the_years_reach_has_no_depth():
    found = monte_carlo_quantiles(np.arange(1.0, 100.0), np.array([0.005, 0.999]))
    assert np.isnan(found).all()


def test_the_band_brackets_the_curve_and_narrows_with_more_years():
    rng = np.random.default_rng(3)
    short, long = rng.gumbel(size=500), rng.gumbel(size=20000)
    aeps = np.array([0.5, 0.1])
    for sample in (short, long):
        low, high = monte_carlo_limits(sample, aeps)
        mid = monte_carlo_quantiles(sample, aeps)
        assert np.all(low <= mid) and np.all(mid <= high)
    def width(sample):
        low, high = monte_carlo_limits(sample, aeps)
        return high - low

    assert np.all(width(long) < width(short))


def test_the_band_covers_the_true_quantile_about_ninety_percent_of_the_time():
    rng = np.random.default_rng(7)
    truth = -np.log(-np.log(0.9))  # the Gumbel quantile at AEP 0.1
    hits = 0
    for _ in range(400):
        low, high = monte_carlo_limits(rng.gumbel(size=2000), np.array([0.1]))
        hits += int(low[0] <= truth <= high[0])
    assert 0.85 <= hits / 400 <= 0.95


def test_the_record_inside_the_monte_carlo_band_reads_each_order_statistic_at_its_own_aep():
    # A record at the simulated quantiles of its own plotting positions lies inside the band; the band read at 1 - AEP would put
    # the smallest annual maximum against the rarest depths and the largest against the most frequent.
    from stochastics.study.sst_steps.tables import monte_carlo_record_inside

    sample = np.arange(1.0, 2001.0)
    n = 45
    position = 1.0 - np.arange(1, n + 1) / (n + 1)
    ams = np.sort(monte_carlo_quantiles(sample, position))
    inside = monte_carlo_record_inside(sample, ams)
    assert inside.all()


def test_the_tables_step_redoes_runs_stamped_before_the_monte_carlo_curves():
    from stochastics.study.sst_steps import STEPS

    assert {step.name: step for step in STEPS}["tables"].version >= 2
