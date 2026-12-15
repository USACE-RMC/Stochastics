"""Independent original-count arithmetic for rolling windows and decode conventions."""
from fractions import Fraction

import numpy as np
import pytest

from catalog.test_original_aorc_workflow import original_window
from stochastics.gridded.accumulate import StampClass, WindowAccumulator
from stochastics.gridded.conventions import DecodeConvention


@pytest.mark.parametrize('duration', [1, 3, 24, 72])
def test_original_aorc_rolling_windows_and_exact_decimal_truth(duration):
    _, _, raw = original_window()
    counts = raw[:,60:64,120:125]
    assert counts.max() > 0 and counts.min() >= 0
    accumulator = WindowAccumulator(duration, np.ones((4,5),dtype=bool))
    for end, frame in enumerate(counts, 1):
        assert accumulator.push(frame) is StampClass.COMPLETE
        if end < duration:
            continue
        window = counts[end-duration:end]
        summed = window.astype(np.int64).sum(axis=0)
        exact = np.array([float(Fraction(int(x),10)) for x in summed.flat]).reshape(4,5)
        np.testing.assert_array_equal(accumulator.window_millimetres(DecodeConvention.EXACT_DECIMAL), exact)
        store = summed * 0.10000000149011612
        np.testing.assert_array_equal(accumulator.window_millimetres(DecodeConvention.STORE_DECLARED), store)
        legacy = np.zeros((4,5), dtype=np.float64)
        for values in window:
            legacy += (values.astype(np.float64)*0.10000000149011612).astype(np.float32)
        np.testing.assert_array_equal(accumulator.window_millimetres(DecodeConvention.LEGACY_FLOAT32), legacy)
        assert accumulator.missing_stamps == accumulator.partial_stamps == 0
