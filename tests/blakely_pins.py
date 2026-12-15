"""How the Blakely Atlas 14 pins compare on and off the platform that recorded them.

The committed Blakely records (``tests/frequency/assets/blakely_atlas14_current.ddf.csv`` with its weight
fingerprint, and the fit, record-length and curve pins of the frequency tests) were recorded on Windows,
where the cell weights' ``cos`` is the UCRT's: it misrounds the cosine of 44 of the 153 Blakely cell
latitudes by one ulp, where glibc rounds all 153 correctly. On Windows every pin compares bit for bit (the
gate). Under another C runtime:

- the table compares within ``OFF_PLATFORM_ULPS`` (4; measured 2 under glibc 2.41, the weights themselves
  2), and the weight fingerprint, a hash of the weights' ``%.17g`` text and the only pin of the weights, is
  compared only on Windows;
- every value downstream of the GEV quantile fit (the fit, the record length, the curves) compares within
  ``OFF_PLATFORM_REL`` (2^-24), the conditioning band of the Blakely refit rule: the fit is the same
  unweighted quantile-space least squares, whose argmin is pinned only to about the square root of the
  machine epsilon, so ulps of its inputs move it by about 1e-8. Measured under glibc 2.41 against Windows:
  the fit 1.2e-8, the record length 2.6e-9, the expected and mean curves 1.6e-8, the intervals 1.4e-8.
"""

from __future__ import annotations

import math

import numpy as np

from stochastics._platform import IS_WINDOWS

ON_EXPORT_PLATFORM = IS_WINDOWS
"""Whether the tests run where the Blakely pins were recorded (Windows, the UCRT)."""

OFF_PLATFORM_ULPS = 4
"""The ulps a table value or weight may differ by off the export platform."""

OFF_PLATFORM_REL = 2.0 ** -24
"""The relative band of every value downstream of the GEV quantile fit off the export platform."""

BLAKELY_WEIGHT_FINGERPRINT = "76e1fd123e86469207effd1bf6658683ba78145da042568fce1973400aba5666"
"""The committed table's weight fingerprint (contracts Section 15.2), recorded on Windows."""


def table_values_match(computed: object, pinned: object) -> bool:
    """Return whether table values match their pins: bit for bit on Windows, within 4 ulps elsewhere.

    Parameters
    ----------
    computed, pinned : array_like
        The values, of one shape.

    Returns
    -------
    bool
        True when they match.
    """
    a = np.asarray(computed, dtype=np.float64)
    b = np.asarray(pinned, dtype=np.float64)
    if a.shape != b.shape:
        return False
    if ON_EXPORT_PLATFORM:
        return bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))
    distance = np.abs(a.view(np.int64) - b.view(np.int64))
    return bool(np.all(np.sign(a) == np.sign(b)) and np.all(distance <= OFF_PLATFORM_ULPS))


def fitted_value_matches(computed: float, pinned: float, *, windows_rel: float = 0.0) -> bool:
    """Return whether a value downstream of the fit matches its pin: within ``windows_rel`` on Windows (exact by
    default), within ``OFF_PLATFORM_REL`` elsewhere.

    Parameters
    ----------
    computed, pinned : float
        The value and its pin.
    windows_rel : float, optional
        The relative tolerance the pin carries on Windows (0 for an exact pin).

    Returns
    -------
    bool
        True when they match.
    """
    tolerance = windows_rel if ON_EXPORT_PLATFORM else max(windows_rel, OFF_PLATFORM_REL)
    return computed == pinned if tolerance == 0.0 else math.isclose(computed, pinned, rel_tol=tolerance, abs_tol=0.0)
