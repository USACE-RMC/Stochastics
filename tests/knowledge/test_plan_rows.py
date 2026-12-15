"""Explicit quantiles retain row weights, including equal draw and population counts."""
import numpy as np

from stochastics.frequency.ensemble import draw_weighted_rows


def test_external_uniform_assignments_follow_weighted_categorical_intervals():
    # Categorical masses 1/4, 0, 3/4 have the literal inverse below.
    result = draw_weighted_rows([1., 0., 3.], 5, 7, uniforms=[0., .249, .25, .7, .999])
    np.testing.assert_array_equal(result, [0, 0, 2, 2, 2])
