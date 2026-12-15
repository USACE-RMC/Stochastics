"""The compiled kernels of the hourly pass, bit for bit against the numpy and SciPy code they replaced."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stochastics")

from scipy.ndimage import maximum_filter1d

from stochastics.study.sst_steps import hour_pass
from stochastics.study.sst_steps.kernels import first_of_deepest, window_sums


def scipy_first_of_deepest(values: np.ndarray, reach: int) -> np.ndarray:
    """``hour_pass._first_of_deepest`` before the kernel, frozen as the reference the kernel must equal."""
    deepest = maximum_filter1d(values, size=2 * reach + 1, axis=0, mode="constant", cval=0.0)
    before = np.zeros_like(values)
    centred = maximum_filter1d(values, size=reach, axis=0, mode="constant", cval=0.0)
    lag = reach - reach // 2
    before[lag:] = centred[:-lag]
    for row in range(1, min(lag, values.shape[0])):
        before[row] = values[max(0, row - reach):row].max(axis=0)
    return (values == deepest) & (values > before) & (values > 0)


def numpy_window_sums(buffer: np.ndarray, hours: int) -> np.ndarray:
    """``HourStream.push``'s window sums before the kernel, frozen as the reference the kernel must equal."""
    total = np.zeros((buffer.shape[0] + 1, buffer.shape[1]))
    np.cumsum(buffer, axis=0, out=total[1:])
    count = buffer.shape[0] - hours + 1
    windows = (total[hours:hours + count] - total[:count]).astype(np.float32)
    np.maximum(windows, 0.0, out=windows)
    return windows


@pytest.mark.parametrize("reach", [1, 2, 5, 71, 95])
def test_the_first_of_the_deepest_marks_the_rows_the_filters_marked(reach):
    # Arrange: rounded depths with plateaus, ties, dry runs and a short series.
    rng = np.random.default_rng(reach)
    values = np.round(np.where(rng.random((600, 30)) < 0.3, rng.gamma(0.5, 1.0, (600, 30)), 0.0), 1).astype(np.float32)
    values[100:140, 3] = 2.5
    short = values[:reach // 2 + 1]

    # Act and assert
    for case in (values, short, values[:, :1]):
        assert np.array_equal(first_of_deepest(np.ascontiguousarray(case), reach), scipy_first_of_deepest(case, reach))


@pytest.mark.parametrize("rows", [5, 71, 72, 73, 400])
def test_the_window_sums_are_the_bits_of_the_cumulative_sums(rows):
    # Arrange: depths of every magnitude, so the float64 running sum rounds.
    rng = np.random.default_rng(rows)
    buffer = np.where(rng.random((rows, 25)) < 0.4, rng.lognormal(-3.0, 2.5, (rows, 25)), 0.0)

    # Act
    found, expected = window_sums(buffer, hour_pass.WINDOW_H), numpy_window_sums(buffer, hour_pass.WINDOW_H)

    # Assert
    assert found.shape == expected.shape and found.tobytes() == expected.tobytes()


def test_the_threaded_hourly_transform_writes_the_bits_of_one_transform_of_all_hours():
    # Arrange: a small grid with dry and wet hours, and the spectrum of a weighted mask.
    from concurrent.futures import ThreadPoolExecutor

    from scipy import fft

    rng = np.random.default_rng(7)
    shape = (23, 17)
    hourly = np.where(rng.random((50, *shape)) < 0.3, rng.integers(0, 400, (50, *shape)), 0).astype(np.int32)
    hourly[10:14] = 0
    cells = np.array([30, 31, 47, 48, 49, 64])
    normal = 1.0 + rng.random(shape)
    pad, spectra, divisors = hour_pass.hour_spectra(cells, np.linspace(1.0, 2.0, cells.size), [None, normal], shape)
    rows, columns = np.arange(-3, 4) % pad[0], np.arange(7) % pad[1]

    for spectrum, divisor in zip(spectra, divisors):
        # Act
        with ThreadPoolExecutor(3) as pool:
            threaded = hour_pass.hour_depths(hourly, pad, spectrum, divisor, rows, columns, pool=pool)
        alone = hour_pass.hour_depths(hourly, pad, spectrum, divisor, rows, columns)

        # Assert: the stock arithmetic, every wet hour in one transform.
        fields = hourly.astype(np.float64) * hour_pass.COUNT_TO_IN
        if divisor is not None:
            fields *= divisor
        expected = fft.irfft2(fft.rfft2(fields, s=pad, workers=-1) * spectrum, s=pad, axes=(-2, -1), workers=-1)[:, rows, columns]
        expected[expected < hour_pass.DRY_IN] = 0.0
        assert threaded.tobytes() == alone.tobytes() == expected.tobytes()
