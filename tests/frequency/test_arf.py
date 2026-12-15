"""Empirical frequency ARF checks against hand-computed Weibull quantiles."""

from types import SimpleNamespace
import numpy as np
import pytest


def example(n=10):
    cells = np.stack([np.arange(1, n + 1), np.arange(1, n + 1) * 3], axis=1)[:, None, :]
    basin = SimpleNamespace(weights=np.array([0.25, 0.75]), fingerprint="fixture", weighting="physical-area", area_m2=4)
    return SimpleNamespace(
        cell_maxima_mm=cells,
        basin_maxima_mm=np.arange(1, n + 1)[:, None] * 2,
        eligible_years=np.ones(n, dtype=bool),
        years=np.arange(2000, 2000 + n),
        fingerprint="scan",
        plan=SimpleNamespace(durations_h=(72,), basin=basin),
    )


def test_frequency_ratio_uses_cell_quantiles_and_supported_weibull_positions():
    from stochastics.frequency.arf import assess_arf

    result = assess_arf(example(), return_periods_years=(2, 5, 20))
    assert [r["status"] for r in result.rows] == ["ok", "ok", "unsupported_return_period"]
    assert result.rows[0]["basin_quantile_mm"] == 11
    assert result.rows[0]["point_quantile_mm"] == 13.75
    assert result.rows[0]["arf"] == 0.8
    assert result.rows[1]["expected_exceedances"] == 2
    assert result.rows[2]["arf"] is None


def test_common_year_exclusion_and_no_sparse_record_or_zero_denominator_estimate():
    from stochastics.frequency.arf import assess_arf

    scan = example(11)
    scan.eligible_years[0] = False
    result = assess_arf(scan, return_periods_years=(2,))
    assert result.excluded_years == (2000,)
    assert result.exclusion_reasons[0]["year"] == 2000
    assert result.exclusion_reasons[0]["reasons"] == ("ineligible_year",)
    scan.eligible_years[1] = False
    assert assess_arf(scan, return_periods_years=(2,)).rows[0]["status"] == "insufficient_years"
    scan = example()
    scan.cell_maxima_mm[:] = 0
    assert assess_arf(scan, return_periods_years=(2,)).rows[0]["status"] == "zero_denominator"


def test_unity_and_above_one_are_reported_without_clipping():
    from stochastics.frequency.arf import assess_arf

    scan = example()
    scan.cell_maxima_mm[:] = scan.basin_maxima_mm[:, :, None]
    assert assess_arf(scan, return_periods_years=(2,)).rows[0]["arf"] == 1
    scan.basin_maxima_mm *= 2
    row = assess_arf(scan, return_periods_years=(2,)).rows[0]
    assert row["arf"] == 2 and row["status"] == "above_one"


def test_export_requires_explicit_return_period_and_rejects_unavailable_slice():
    from stochastics.frequency.arf import assess_arf

    assessment = assess_arf(example(), return_periods_years=(20,))
    with pytest.raises(TypeError):
        assessment.to_areal_reduction_factor()
    with pytest.raises(ValueError, match="unavailable"):
        assessment.to_areal_reduction_factor(return_period_years=20)


def test_export_builds_the_areal_reduction_factor_twin():
    """One duration exports a fixed factor; several export a duration curve read by get_factor."""
    from stochastics.frequency.arf import assess_arf
    from stochastics.frequency.arf_table import ArealReductionFactor

    fixed = assess_arf(example(), return_periods_years=(2,)).to_areal_reduction_factor(return_period_years=2)
    assert isinstance(fixed, ArealReductionFactor) and fixed.fixed_factor == 0.8 and fixed.get_factor(72) == 0.8
    scan = example()
    scan.cell_maxima_mm = np.concatenate([scan.cell_maxima_mm, scan.cell_maxima_mm * 2], axis=1)
    scan.basin_maxima_mm = np.concatenate([scan.basin_maxima_mm, scan.basin_maxima_mm * 1.5], axis=1)
    scan.plan.durations_h = (24, 72)
    curve = assess_arf(scan, return_periods_years=(2,)).to_areal_reduction_factor(return_period_years=2)
    assert curve.get_factor(24) == 0.8 and curve.get_factor(72) == pytest.approx(0.6, rel=1e-15)


def test_quantiles_are_the_numerics_weibull_percentiles():
    # Statistics.Percentile at Weibull positions (Hyndman-Fan type 6) per basin and cell series; NumPy's
    # method="weibull" forms the same interpolation in another order and agrees to rounding.
    from pynumerics.statistics import plotting_position_percentile

    from stochastics.frequency.arf import assess_arf

    rng = np.random.default_rng(5)
    scan = example(37)
    scan.cell_maxima_mm = rng.gamma(2.0, 20.0, (37, 1, 2))
    scan.basin_maxima_mm = rng.gamma(2.0, 15.0, (37, 1))
    rows = assess_arf(scan, return_periods_years=(2, 5, 10, 20)).rows
    for row in rows:
        p = 1 - 1 / row["return_period_years"]
        assert row["basin_quantile_mm"] == plotting_position_percentile(scan.basin_maxima_mm[:, 0], p, "weibull")
        cells = [plotting_position_percentile(scan.cell_maxima_mm[:, 0, c], p, "weibull") for c in range(2)]
        assert row["point_quantile_mm"] == float(np.sum(scan.plan.basin.weights * np.array(cells)))
        assert row["basin_quantile_mm"] == pytest.approx(np.quantile(scan.basin_maxima_mm[:, 0], p, method="weibull"),
                                                         rel=1e-14)


def test_cell_quantiles_cross_in_one_column_call_bitwise_the_per_cell_loop():
    # Arrange: many cells, some years excluded, so the column form sees exactly the per-cell series
    from pynumerics.statistics import plotting_position_percentile

    from stochastics.frequency.arf import assess_arf

    rng = np.random.default_rng(11)
    scan = example(41)
    weights = rng.uniform(0.5, 1.5, 60)
    scan.plan.basin.weights = weights / weights.sum()
    scan.cell_maxima_mm = rng.gamma(2.0, 20.0, (41, 1, 60))
    scan.basin_maxima_mm = rng.gamma(2.0, 15.0, (41, 1))
    scan.eligible_years[[3, 17]] = False
    good = scan.eligible_years
    # Act
    rows = assess_arf(scan, return_periods_years=(2, 5, 10, 20)).rows
    # Assert: every point quantile is the weighted sum of the per-cell Numerics percentiles, bit for bit
    for row in rows:
        p = 1 - 1 / row["return_period_years"]
        cells = [plotting_position_percentile(scan.cell_maxima_mm[good, 0, c], p, "weibull") for c in range(60)]
        assert row["point_quantile_mm"] == float(np.sum(scan.plan.basin.weights * np.array(cells)))
