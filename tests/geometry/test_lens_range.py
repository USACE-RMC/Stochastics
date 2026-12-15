"""Independent frozen high-precision and integration evidence for the finite-input range."""

import json
import math
from pathlib import Path

import pytest

from stochastics.geometry import circle_intersection_area

CASES = json.loads(Path(__file__).with_name("lens_oracle.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES)
def test_lens_range_against_independent_oracles(case):
    a, b, d = case["inputs"]
    expected = case["expected"]
    for r, R in ((a, b), (b, a)):
        actual = circle_intersection_area(r, R, d)
        # Subnormal areas have fixed absolute spacing; the relative band applies to normal results.
        assert actual == pytest.approx(expected, rel=2e-12, abs=4 * math.ulp(0.0))
        assert actual >= 0


def test_area_overflow_is_positive_infinity_and_zero_radius_is_zero():
    assert circle_intersection_area(1e308, 1e308, 1e308) == math.inf
    assert circle_intersection_area(0.0, 1e308, 1e308) == 0
