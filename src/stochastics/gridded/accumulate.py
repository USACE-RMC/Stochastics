"""Accumulate hourly precipitation counts into streaming window sums with missing-data accounting.

``WindowAccumulator`` keeps the per-cell sums of the most recent ``duration_hours`` hourly
frames of a domain window as exact integers. Each ``push`` adds the newest frame and, once
the window is full, first subtracts the frame that leaves it,
``S(t + 1) = S(t) + P(t + 1) - P(t - D + 1)``, so a scan that pushes every stamp in order
reads every window in constant work per stamp, across chunk and year boundaries alike.
Frames are buffered as int16 counts with fill replaced by zero, int16 ``legacy-float32``
residuals, and boolean fill masks; the running sums are int32 counts, int32 residuals, and
int16 per-cell missing counts. Read-out converts the sums under any decode convention.

The module implements Section 2.2, "Window convention", and Section 2.3, "Missing-data
accounting", of the forcing contracts, with read-out under Section 2.1, "Decode
conventions".
"""

from __future__ import annotations

import enum
import functools
import operator

import numpy as np

from stochastics._kernels import gridded as _compiled
from stochastics.gridded.conventions import (
    FILL_VALUE,
    LEGACY_UNIT_EXPONENT,
    SCALE_FACTOR_NUMERATOR,
    DecodeConvention,
    legacy_residuals,
)
from stochastics.gridded.conventions import window_millimetres as _window_millimetres

__all__ = ["StampClass", "WindowAccumulator"]

_MAX_DURATION_HOURS = 32767
_COUNT_OFFSET = np.int32(32768)


def _read_only_view(array: np.ndarray) -> np.ndarray:
    """Return a read-only view of an array."""
    view = array.view()
    view.flags.writeable = False
    return view


class StampClass(enum.Enum):  # numpydoc ignore=PR01
    """Missing-data class of one hourly stamp.

    A stamp is ``MISSING`` when it is unseen or every valid cell holds the fill value,
    ``PARTIAL`` when some but not all valid cells hold the fill value, and ``COMPLETE``
    otherwise. ``StampClass("partial")`` returns ``StampClass.PARTIAL``.
    """

    COMPLETE = "complete"
    PARTIAL = "partial"
    MISSING = "missing"


class WindowAccumulator:
    """Running window sums of hourly int16 count frames over a fixed number of hours.

    Push the frames of consecutive stamps in order. After the frames of stamps
    ``S + 1 h`` through ``S + D h`` have been pushed, the accumulator holds the window that
    starts at ``S``: per-cell sums of counts and of ``legacy-float32`` residuals (missing
    cells contribute zero), per-cell counts of missing stamps, and the numbers of missing and
    partial stamps.

    Parameters
    ----------
    duration_hours : int
        Window length ``D`` in hours, from 1 to 32767.
    valid_cells : numpy.ndarray
        Boolean array of shape ``(rows, columns)`` marking the domain's valid cells; at
        least one cell is True. Only valid cells decide whether a stamp is missing or
        partial.

    Raises
    ------
    ValueError
        If ``duration_hours`` is outside 1 to 32767, or ``valid_cells`` is not a
        two-dimensional boolean array with at least one True cell.

    Notes
    -----
    The integer types are exact for every allowed duration: per-cell missing counts reach at
    most ``duration_hours <= 32767``, the int16 maximum; count sums stay within
    ``duration_hours * 32768 <= 2**31`` and residual sums within
    ``duration_hours * 16384 < 2**31``, inside int32. A push allocates no arrays: it works
    in preallocated buffers with in-place operations.
    """

    def __init__(self, duration_hours: int, valid_cells: np.ndarray) -> None:
        duration = operator.index(duration_hours)
        if not 1 <= duration <= _MAX_DURATION_HOURS:
            raise ValueError(f"duration_hours must lie in 1..{_MAX_DURATION_HOURS} so that per-cell missing "
                             f"counts fit in int16; got {duration}.")
        valid = np.asarray(valid_cells)
        if valid.dtype != np.bool_ or valid.ndim != 2:
            raise ValueError(f"valid_cells must be a two-dimensional boolean array; got {valid.dtype} with shape {valid.shape}.")
        valid_count = int(np.count_nonzero(valid))
        if valid_count == 0:
            raise ValueError("valid_cells must mark at least one valid cell.")
        rows, columns = valid.shape
        self._duration = duration
        self._valid = valid.copy()
        self._valid.flags.writeable = False
        self._valid_count = valid_count
        self._table = legacy_residuals()
        self._counts = np.zeros((duration, rows, columns), dtype=np.int16)
        self._residuals = np.zeros((duration, rows, columns), dtype=np.int16)
        self._fill = np.zeros((duration, rows, columns), dtype=bool)
        self._stamp_missing = np.zeros(duration, dtype=bool)
        self._stamp_partial = np.zeros(duration, dtype=bool)
        self._count_sums = np.zeros((rows, columns), dtype=np.int32)
        self._residual_sums = np.zeros((rows, columns), dtype=np.int32)
        self._missing_cells = np.zeros((rows, columns), dtype=np.int16)
        self._index = np.empty((rows, columns), dtype=np.intp)
        self._valid_fill = np.empty((rows, columns), dtype=bool)
        self._pushed = 0
        self._missing_stamps = 0
        self._partial_stamps = 0

    @property
    def duration_hours(self) -> int:
        """Window length in hours."""
        return self._duration

    @property
    def ready(self) -> bool:
        """True once at least ``duration_hours`` frames have been pushed."""
        return self._pushed >= self._duration

    @property
    def pushed(self) -> int:
        """Number of frames pushed so far."""
        return self._pushed

    @property
    def missing_stamps(self) -> int:
        """Missing stamps among the frames in the window."""
        return self._missing_stamps

    @property
    def partial_stamps(self) -> int:
        """Partial stamps among the frames in the window."""
        return self._partial_stamps

    @property
    def count_sums(self) -> np.ndarray:
        """Per-cell int32 sums of the window's counts, as a read-only view that later pushes update."""
        return _read_only_view(self._count_sums)

    @property
    def residual_sums(self) -> np.ndarray:
        """Per-cell int32 sums of the window's ``legacy-float32`` residuals, as a read-only view."""
        return _read_only_view(self._residual_sums)

    @property
    def missing_cells(self) -> np.ndarray:
        """Per-cell int16 counts of window stamps in which the cell is missing, as a read-only view."""
        return _read_only_view(self._missing_cells)

    def push(self, counts: np.ndarray | None) -> StampClass:
        """Add the next stamp's frame to the window and classify the stamp.

        When the window is full, the oldest frame is subtracted before the new one is added.

        Parameters
        ----------
        counts : numpy.ndarray or None
            Frame of int16 counts of shape ``valid_cells.shape`` with ``FILL_VALUE`` for
            missing cells, or None for an unseen stamp, which counts as missing in every
            cell.

        Returns
        -------
        StampClass
            The class of the pushed stamp.

        Raises
        ------
        ValueError
            If ``counts`` is not a 16-bit integer array of shape ``valid_cells.shape``; the
            window is left unchanged.
        """
        frame = None
        if counts is not None:
            frame = np.asarray(counts)
            if frame.shape != self._valid.shape or frame.dtype.kind != "i" or frame.dtype.itemsize != 2:
                raise ValueError(f"A frame must be a 16-bit integer array of shape {self._valid.shape}; "
                                 f"got {frame.dtype} with shape {frame.shape}.")
        slot = self._pushed % self._duration
        counts_slot, residual_slot, fill_slot = self._counts[slot], self._residuals[slot], self._fill[slot]
        if self._pushed >= self._duration:
            np.subtract(self._count_sums, counts_slot, out=self._count_sums)
            np.subtract(self._residual_sums, residual_slot, out=self._residual_sums)
            np.subtract(self._missing_cells, fill_slot, out=self._missing_cells)
            self._missing_stamps -= int(self._stamp_missing[slot])
            self._partial_stamps -= int(self._stamp_partial[slot])
        if frame is None:
            counts_slot.fill(0)
            residual_slot.fill(0)
            fill_slot.fill(True)
            missing, partial = True, False
        else:
            np.add(frame, _COUNT_OFFSET, out=self._index)
            np.take(self._table, self._index, out=residual_slot, mode="clip")
            np.equal(frame, FILL_VALUE, out=fill_slot)
            np.copyto(counts_slot, frame)
            np.putmask(counts_slot, fill_slot, 0)
            np.logical_and(fill_slot, self._valid, out=self._valid_fill)
            n_nan = int(np.count_nonzero(self._valid_fill))
            missing = n_nan >= self._valid_count
            partial = 0 < n_nan < self._valid_count
        np.add(self._count_sums, counts_slot, out=self._count_sums)
        np.add(self._residual_sums, residual_slot, out=self._residual_sums)
        np.add(self._missing_cells, fill_slot, out=self._missing_cells)
        self._stamp_missing[slot] = missing
        self._stamp_partial[slot] = partial
        self._missing_stamps += int(missing)
        self._partial_stamps += int(partial)
        self._pushed += 1
        if missing:
            return StampClass.MISSING
        return StampClass.PARTIAL if partial else StampClass.COMPLETE

    def window_millimetres(self, convention: DecodeConvention | str, out: np.ndarray | None = None) -> np.ndarray:
        """Return the window sums in millimetres under one decode convention.

        Parameters
        ----------
        convention : DecodeConvention or str
            The convention, or its contract token.
        out : numpy.ndarray, optional
            A float64 array of shape ``valid_cells.shape`` that receives the result.

        Returns
        -------
        numpy.ndarray
            Per-cell float64 window sums in millimetres; ``out`` when it is given.

        Raises
        ------
        ValueError
            If the convention is unknown or ``out`` is not a float64 array of the grid shape.
        """
        return _window_millimetres(self._count_sums, self._residual_sums, convention, out)


_UNITS_EXACT_HOURS = 16384
"""Longest window whose float64 unit sums stay exact: ``16384 * (13421773 * 32768 + 16384) < 2**53``."""

_UNIT_SCALE = 2.0**-LEGACY_UNIT_EXPONENT


@functools.cache
def _legacy_units_by_bits() -> np.ndarray:
    """Return the float64 ``legacy-float32`` units of every int16 count, indexed by the count's uint16 bit pattern."""
    counts = np.arange(-_COUNT_OFFSET, _COUNT_OFFSET, dtype=np.int64)
    units = (SCALE_FACTOR_NUMERATOR * counts + legacy_residuals().astype(np.int64)).astype(np.float64)
    units[FILL_VALUE + _COUNT_OFFSET] = 0.0
    table = np.concatenate([units[_COUNT_OFFSET:], units[:_COUNT_OFFSET]])
    table.flags.writeable = False
    return table


class _LegacyUnitsAccumulator:
    """Running ``legacy-float32`` window sums kept as exact float64 unit sums, for scans.

    The accumulator returns the stamp classes, the missing and partial stamp counts, and the
    ``legacy-float32`` window millimetres of ``WindowAccumulator`` bit for bit, with less work
    per stamp. One table lookup turns each count into its whole unit value
    ``13421773 * count + r(count)``, 0 for a fill cell, and the per-cell running sums of those
    units are float64 values. Every unit lies within 4.4e11 in magnitude, so the sums of a
    window of up to 16,384 hours are whole numbers below 2**53, which float64 addition and
    subtraction keep exact, and read-out is one exact multiplication by 2**-27. The
    accumulator keeps no count, residual, or per-cell missing sums, and reads out no other
    convention.
    """

    def __init__(self, duration_hours: int, valid_cells: np.ndarray) -> None:
        duration = operator.index(duration_hours)
        if not 1 <= duration <= _UNITS_EXACT_HOURS:
            raise ValueError(f"duration_hours must lie in 1..{_UNITS_EXACT_HOURS} so that float64 unit sums stay "
                             f"exact; got {duration}.")
        valid = np.asarray(valid_cells)
        if valid.dtype != np.bool_ or valid.ndim != 2:
            raise ValueError(f"valid_cells must be a two-dimensional boolean array; got {valid.dtype} with shape {valid.shape}.")
        valid_count = int(np.count_nonzero(valid))
        if valid_count == 0:
            raise ValueError("valid_cells must mark at least one valid cell.")
        rows, columns = valid.shape
        self._duration = duration
        self._valid = valid.copy()
        self._valid_count = valid_count
        self._table = _legacy_units_by_bits()
        self._frames = np.full((duration, rows, columns), FILL_VALUE, dtype=np.int16)
        self._units = np.zeros((rows, columns))
        self._stamp_missing = np.zeros(duration, dtype=bool)
        self._stamp_partial = np.zeros(duration, dtype=bool)
        self._pushed = 0
        self._missing_stamps = 0
        self._partial_stamps = 0

    @property
    def ready(self) -> bool:
        """True once at least the window's number of frames have been pushed."""
        return self._pushed >= self._duration

    @property
    def missing_stamps(self) -> int:
        """Missing stamps among the frames in the window."""
        return self._missing_stamps

    @property
    def partial_stamps(self) -> int:
        """Partial stamps among the frames in the window."""
        return self._partial_stamps

    def push(self, counts: np.ndarray | None) -> StampClass:
        """Add the next stamp's frame, or None for an unseen stamp, and classify the stamp as ``WindowAccumulator`` does."""
        frame = None
        if counts is not None:
            frame = np.asarray(counts)
            if frame.shape != self._valid.shape or frame.dtype.kind != "i" or frame.dtype.itemsize != 2:
                raise ValueError(f"A frame must be a 16-bit integer array of shape {self._valid.shape}; "
                                 f"got {frame.dtype} with shape {frame.shape}.")
        slot = self._pushed % self._duration
        stored = self._frames[slot]
        leaving = self._pushed >= self._duration
        if leaving:
            self._missing_stamps -= int(self._stamp_missing[slot])
            self._partial_stamps -= int(self._stamp_partial[slot])
        # One compiled pass per stamp: the leaving frame's units out, the arriving frame's in, cell by
        # cell; the unit sums are exact, so the result equals the whole-array subtract and add.
        if frame is None:
            if leaving:
                _compiled.remove_units(self._units, stored, self._table, FILL_VALUE)
            else:
                stored.fill(FILL_VALUE)
            missing, partial = True, False
        else:
            n_nan = int(_compiled.push_units(self._units, stored, np.ascontiguousarray(frame, dtype=np.int16),
                                             self._table, self._valid, leaving, FILL_VALUE))
            missing = n_nan >= self._valid_count
            partial = 0 < n_nan < self._valid_count
        self._stamp_missing[slot] = missing
        self._stamp_partial[slot] = partial
        self._missing_stamps += int(missing)
        self._partial_stamps += int(partial)
        self._pushed += 1
        if missing:
            return StampClass.MISSING
        return StampClass.PARTIAL if partial else StampClass.COMPLETE

    def window_millimetres(self, convention: DecodeConvention | str, out: np.ndarray | None = None) -> np.ndarray:
        """Return the window sums in ``legacy-float32`` millimetres, the only convention this accumulator reads out."""
        if not isinstance(convention, DecodeConvention):
            convention = DecodeConvention.from_token(convention)
        if convention is not DecodeConvention.LEGACY_FLOAT32:
            raise ValueError(f"This accumulator reads out only the legacy-float32 convention; got {convention.value}.")
        if out is None:
            out = np.empty(self._units.shape)
        elif out.dtype != np.float64 or out.shape != self._units.shape:
            raise ValueError(f"out must be a float64 array of shape {self._units.shape}; got {out.dtype} {out.shape}.")
        np.multiply(self._units, _UNIT_SCALE, out=out)
        return out


def _window_accumulator(duration_hours: int, valid_cells: np.ndarray,
                        convention: DecodeConvention) -> WindowAccumulator | _LegacyUnitsAccumulator:
    """Return the fastest accumulator whose read-out under a convention equals ``WindowAccumulator``'s bit for bit."""
    if convention is DecodeConvention.LEGACY_FLOAT32 and 1 <= operator.index(duration_hours) <= _UNITS_EXACT_HOURS:
        return _LegacyUnitsAccumulator(duration_hours, valid_cells)
    return WindowAccumulator(duration_hours, valid_cells)
