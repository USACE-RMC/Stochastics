"""Bounded maximum queries against complete direct and asymmetric FFT references."""

import numpy as np
import pytest

from stochastics.gridded.maximum import transposed_maximum
from stochastics.gridded.placement import correlate_all_placements, fft_pad_shape, kernel_spectrum


def test_refinement_preserves_peak_ties_missing_and_final_block():
    rng = np.random.default_rng(71019)
    rain = rng.random((173, 7, 9)) * 0.01
    rain[32:40, 2:5, 3:7] += 10
    rain[110] = np.nan
    kernel = np.array([[0.1, 0.3, 0], [0.8, 0.2, 1.0]])
    valid = np.ones((6, 7), dtype=bool)
    valid[0, 0] = False
    for duration in (24, 48):
        expected = transposed_maximum(rain, kernel, duration, valid_placements=valid, refine=False)
        actual = transposed_maximum(rain, kernel, duration, valid_placements=valid)
        assert (actual["depth"], actual["start"], actual["placement"]) == (
            expected["depth"],
            expected["start"],
            expected["placement"],
        )
        assert actual["pruned_starts"] > 0
        assert actual["invalid_starts"] == duration
    ties = transposed_maximum(np.ones((53, 3, 4)), np.ones((2, 2)), 24)
    assert ties["start"] == 0 and ties["placement"] == (0, 0)
    rain = np.zeros((80, 3, 4))
    rain[-1, -1, -1] = 17
    assert transposed_maximum(rain, np.ones((1, 1)), 24)["start"] == 56


def test_direct_maximum_matches_asymmetric_fft_and_rejects_bad_support():
    rain = np.random.default_rng(71020).random((61, 6, 8))
    kernel = np.array([[0, 0.2, 0.7], [0.9, 0.3, 0.1]])
    spectrum = kernel_spectrum(kernel, rain.shape[1:], fft_pad_shape(rain.shape[1:], [kernel.shape]))
    for duration in (24, 48):
        fields = np.array([np.sum(rain[t : t + duration], axis=0) for t in range(len(rain) - duration + 1)])
        fft = correlate_all_placements(fields, spectrum) / kernel.sum()
        flat = np.argmax(fft)
        start, row, col = np.unravel_index(flat, fft.shape)
        result = transposed_maximum(rain, kernel, duration)
        assert result["start"] == start and result["placement"] == (row, col)
        assert result["depth"] == pytest.approx(fft.flat[flat], rel=1e-13)
    with pytest.raises(ValueError, match="duration"):
        transposed_maximum(rain, kernel, 12)
    with pytest.raises(ValueError, match="nonnegative"):
        transposed_maximum(-rain, kernel, 24)
    with pytest.raises(ValueError, match="complete"):
        transposed_maximum(np.full_like(rain, np.nan), kernel, 24)
