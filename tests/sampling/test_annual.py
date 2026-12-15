"""The annual importance-sampling consumer: which inputs each estimator accepts."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.sampling.annual import accumulate_years, estimate_exceedance, self_normalized_exceedance
from stochastics.uncertainty.exact_curve import ExactRainfallMeasure


def test_the_estimators_accept_negative_maxima_and_levels() -> None:
    # Strict exceedance of weighted year maxima is valid for any real response.
    maxima = np.array([-5.0, -3.0, -1.0, 2.0, -4.0, -2.0])
    logs = np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.05])
    levels = np.array([-4.5, -2.5, 0.0])
    w = np.exp(logs)
    result = estimate_exceedance({"maximum": maxima, "log_weight": logs}, levels)
    np.testing.assert_allclose(result["ordinary_is"], [(w * (maxima > x)).mean() for x in levels], rtol=1e-14)
    expected = [(w * (maxima > x)).sum() / w.sum() for x in levels]
    np.testing.assert_allclose(result["self_normalized_is"], expected, rtol=1e-14)
    np.testing.assert_allclose(self_normalized_exceedance({"maximum": maxima, "log_weight": logs}, levels), expected,
                               rtol=1e-14)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_the_estimators_still_refuse_non_finite_maxima(bad: float) -> None:
    with pytest.raises(ValueError):
        estimate_exceedance({"maximum": np.array([1.0, bad]), "log_weight": np.zeros(2)}, [0.0])


def test_year_accumulation_keeps_non_negative_responses() -> None:
    # accumulate_years gives an empty year the maximum 0, which lies below every response only for depths.
    with pytest.raises(ValueError, match="nonnegative"):
        accumulate_years([1, 0], [-1.0], [0.0])


def test_the_exact_rainfall_measure_keeps_non_negative_depths() -> None:
    # The rainfall atom measure reads depths: a negative query depth is refused.
    measure = ExactRainfallMeasure(np.array([1.0, 2.0]), np.array([0.5, 0.5]), 1.0)
    with pytest.raises(ValueError, match="depth"):
        measure.survival(-1.0)
    with pytest.raises(ValueError, match="depth"):
        measure.annual_exceedance_probability(-1.0)
