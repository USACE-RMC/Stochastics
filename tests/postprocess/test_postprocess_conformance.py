"""The model-agnostic conformance reads of ``postprocess.measures``: order-statistic errors and recession segments.

Ported with the functions from the predecessor package's validation suite, which now re-exports them.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.postprocess.measures import (
    RecessionSegment,
    order_statistic_error,
    order_statistic_log_ratios,
    order_statistic_sse,
    percent_error,
    recession_segments,
)


def _two_slope(peak: float = 1000.0, quick: float = 0.4, slow: float = 0.9, quick_days: int = 4,
               days: int = 20) -> np.ndarray:
    q = [peak]
    for t in range(1, days + 1):
        q.append(peak * quick ** t if t <= quick_days else peak * quick ** quick_days * slow ** (t - quick_days))
    return np.array(q)


def test_recession_segments_refuse_rain_of_another_length() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="one value per day"):
        recession_segments([1.0, 2.0, 1.0], [0.0], min_peak=1.0)


def test_recession_segments_end_at_rain_and_rise() -> None:
    # Arrange
    q = np.concatenate([[10.0, 10.0, 10.0, 10.0, 10.0], _two_slope(days=12), [500.0, 400.0]])
    rain = np.zeros_like(q)
    rain[5 + 10] = 1.0

    # Act
    segments = recession_segments(q, rain, min_peak=100.0, min_days=7)

    # Assert
    assert len(segments) == 1
    assert segments[0].start == 5
    assert segments[0].flows.size == 10  # the peak and nine falling days before the rain day


def test_recession_segments_skip_small_bumps_and_end_at_a_gap() -> None:
    # Arrange: a bump below the rise ratio, then a recession a gap ends
    q = np.array([10.0, 15.0, 14.0, 13.0, 10.0, 300.0, 200.0, 150.0, np.nan, 100.0, 90.0])

    # Act
    segments = recession_segments(q, min_peak=12.0, min_days=2)

    # Assert
    assert [s.start for s in segments] == [5]
    np.testing.assert_array_equal(segments[0].flows, [300.0, 200.0, 150.0])
    assert isinstance(segments[0], RecessionSegment)


def test_order_statistics_refuse_a_non_finite_value_and_an_empty_rank_set() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="positive and finite"):
        order_statistic_log_ratios([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError, match="max_aep"):
        order_statistic_log_ratios([1.0, 2.0], [1.0, 2.0], max_aep=0.01)


def test_order_statistic_error_doubled_sample_is_ln2_on_upper_ranks() -> None:
    # Arrange
    observed = np.array([5.0, 1.0, 3.0, 2.0, 4.0, 6.0, 7.0])
    modeled = 2.0 * observed[::-1]

    # Act
    error = order_statistic_error(modeled, observed)

    # Assert
    assert error == pytest.approx(math.log(2.0), abs=1e-15)
    assert percent_error(error) == pytest.approx(100.0, abs=1e-12)


def test_order_statistic_error_uses_only_ranks_at_or_below_max_aep() -> None:
    # Arrange: n = 3, Weibull 0.25, 0.5, 0.75 -> the two largest compared
    observed = np.array([10.0, 20.0, 30.0])
    modeled = np.array([1.0, 40.0, 30.0])

    # Act
    error = order_statistic_error(modeled, observed, max_aep=0.5)

    # Assert
    assert error == pytest.approx(0.5 * (math.log(40.0 / 30.0) + math.log(30.0 / 20.0)), abs=1e-15)


def test_order_statistic_error_rejects_unequal_or_nonpositive_samples() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="same number"):
        order_statistic_error([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="positive"):
        order_statistic_error([0.0, 2.0], [1.0, 2.0])


def test_order_statistic_sse_sums_squared_log_ratios_on_upper_ranks() -> None:
    # Arrange: n = 3, the two largest compared
    observed = np.array([10.0, 20.0, 30.0])
    modeled = np.array([1.0, 40.0, 30.0])

    # Act
    sse = order_statistic_sse(modeled, observed)
    ratios = order_statistic_log_ratios(modeled, observed)

    # Assert
    assert ratios == pytest.approx([math.log(40.0 / 30.0), math.log(30.0 / 20.0)], abs=1e-15)
    assert sse == pytest.approx(math.log(40.0 / 30.0) ** 2 + math.log(30.0 / 20.0) ** 2, abs=1e-15)
