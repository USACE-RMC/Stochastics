"""One storm of a transposition catalog: a float32 space-time depth block and its metadata.

An implementation of ``CatalogStorm``. The depth block has shape
``(steps, rows, columns)`` and is stored C-contiguous as little-endian float32, so its flat
layout is the reference layout ``block[(t * rows + r) * columns + c]``: step ``t``, footprint row
``r``, footprint column ``c``. Footprint rows follow the grid convention, row 0 at the
bottom, so footprint cell ``(r, c)`` is grid cell ``(footprint_row + r, footprint_column + c)``.
Depths are incremental per step in the caller's depth unit, which is never converted; the
storage discipline (finite, non-negative, NaN-free depths) is reported by ``validate``, not
enforced by the constructor, and missing data must be resolved before the storm is built: a
storm touching an archive gap simply carries fewer steps.

``exposure_years`` is the record length the storm's evidence represents (the exposure-window
analogue of Hirsch and Stedinger, 1987). Ordinary catalog storms carry the catalog's record
length, which makes uniform storm selection the exact special case; archival storms carry their
own longer windows.

References: Hirsch, R.M., Stedinger, J.R. (1987), Plotting positions for historical floods and their precision,
Water Resources Research 23(4), 715-727, doi:10.1029/WR023i004p00715.
"""

from __future__ import annotations

import math
import operator
from datetime import datetime
from typing import Any

import numpy as np

from stochastics._kernels.transposition import first_invalid_depth as _first_invalid_depth
from stochastics.catalog._messages import dotnet_number
from stochastics.identity import dotnet_ticks

__all__ = ["CatalogStorm"]

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def _int32(value: object, name: str) -> int:
    """Return an integer in the int32 range that is not a boolean, or raise naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{name} must be an integer; got {value!r}.") from None
    if not _INT32_MIN <= number <= _INT32_MAX:
        raise ValueError(f"{name} must fit in 32 bits; got {number}.")
    return number


def _real(value: object, name: str) -> float:
    """Return a real number (finite or not) as a Python float, or raise ``TypeError`` naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number; got {value!r}.")
    return float(value)


def _freeze(array: np.ndarray) -> np.ndarray:
    """Return a read-only form of an array nobody else holds, whose views can never be made writable again.

    Every ndarray in the view chain is made read-only. An array that wraps a foreign buffer (an
    unpickled array, for example) is copied first, because NumPy lets a view of a writable
    foreign buffer be made writable again whatever its flags say.
    """
    root: object = array
    while isinstance(root, np.ndarray) and root.base is not None:
        root = root.base
    if not isinstance(root, np.ndarray):
        array = np.array(array, copy=True)
    node: object = array
    while isinstance(node, np.ndarray):
        node.flags.writeable = False
        node = node.base
    return array


def _check_unit_system(unit_system: str) -> None:
    """Refuse a unit system other than the two a catalog supports."""
    if unit_system not in ("USCustomary", "Metric"):
        raise ValueError(f"unit_system must be 'USCustomary' or 'Metric'; got {unit_system!r}.")


def _working_temperature(kelvin: np.ndarray, unit_system: str) -> np.ndarray:
    """Convert daily-mean kelvin to the catalog's working unit, float32 (contracts Section 9.8).

    Degrees Celsius are ``float32(float64(K) - 273.15)``; degrees Fahrenheit ``float32((float64(K) - 273.15) * 1.8 +
    32)``, so the values are reproducible bit for bit.

    Parameters
    ----------
    kelvin : numpy.ndarray
        Kelvin values of any shape.
    unit_system : {"USCustomary", "Metric"}
        Fahrenheit or Celsius.

    Returns
    -------
    numpy.ndarray
        A new float32 array of the same shape.

    Raises
    ------
    ValueError
        If ``unit_system`` is neither ``"USCustomary"`` nor ``"Metric"``.
    """
    _check_unit_system(unit_system)
    celsius = np.asarray(kelvin, dtype=np.float64) - 273.15
    return (celsius if unit_system == "Metric" else celsius * 1.8 + 32.0).astype(np.float32)


def _restored(values: np.ndarray, *fields: object) -> CatalogStorm:
    """Rebuild a pickled storm around its freshly unpickled block, made read-only first."""
    return CatalogStorm(_freeze(values), *fields)  # type: ignore[arg-type]


def _restored_with_temperature(values: np.ndarray, temperature: tuple, *fields: object) -> CatalogStorm:
    """Rebuild a pickled storm that carries a temperature field."""
    block, days, start = temperature
    return _restored(values, *fields).with_temperature(_freeze(block), days, start)


def _naive_datetime(value: object, name: str) -> datetime:
    """Return a naive datetime as a plain ``datetime``, or raise naming it."""
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime.datetime; got {value!r}.")
    if value.tzinfo is not None:
        raise ValueError(f"{name} must be a naive datetime (catalog dates carry no time zone); got {value!r}.")
    return datetime(value.year, value.month, value.day, value.hour, value.minute, value.second, value.microsecond)


class CatalogStorm:
    """One storm of a transposition catalog: a depth block clipped to its footprint, and its metadata.

    The storm is immutable and shares its block: an input that already is a C-contiguous
    little-endian float32 array is held by reference, never copied (the reference sharing rule for
    blocks that are never mutated after build), so do not modify it afterwards; ``make_storm``
    copies instead. Any other input is converted with ``numpy.ascontiguousarray(block,
    dtype="<f4")``, which rounds float64 values to the nearest float32, ties to even, as the
    .NET marshaling does, and the converted copy is made read-only. ``block`` returns a
    read-only view.

    Parameters
    ----------
    block : array_like
        Incremental depths with shape ``(steps, rows, columns)``, every dimension at least 1
        and at most 2**31 - 1 values in all.
    footprint_row : int
        Grid row of the footprint's bottom row.
    footprint_column : int
        Grid column of the footprint's left column.
    step_hours : float
        Duration of one block step, in hours.
    storm_date : datetime.datetime
        Observed storm date, the start of the block: a naive datetime on the catalog's clock.
        Its month drives seasonality downstream.
    source_row : int
        Grid row of the source placement, the placement that maximized the watershed
        accumulation at identification (informational provenance).
    source_column : int
        Grid column of the source placement (informational provenance).
    source_basin_average_depth : float
        Basin-average depth at the source placement, in the depth unit: the catalog ranking
        statistic.
    exposure_years : float
        Record length the storm's evidence represents, in years.

    Raises
    ------
    TypeError
        If ``block`` is None, an index is not an integer, a scalar is not a real number, or
        ``storm_date`` is not a ``datetime.datetime``.
    ValueError
        If ``block`` is not three-dimensional with every dimension at least 1, holds more than
        2**31 - 1 values, an index does not fit in 32 bits, or ``storm_date`` carries a time
        zone.

    See Also
    --------
    stochastics.catalog.catalog.StormCatalog : The catalog that binds storms to a grid.

    Notes
    -----
    The constructor enforces shape and types only; value validity (finite, non-negative,
    NaN-free depths; positive finite step hours and exposure years; a non-negative finite
    source depth) is the concern of ``validate``.

    Examples
    --------
    >>> from datetime import datetime
    >>> import numpy as np
    >>> storm = CatalogStorm(np.zeros((2, 2, 3), dtype=np.float32), 1, 2, 1.0, datetime(2015, 12, 7),
    ...                      2, 3, 15.91, 45.915)
    >>> storm.steps, storm.footprint_rows, storm.footprint_columns, storm.block_bytes
    (2, 2, 3, 48)
    """

    __slots__ = ("_values", "_view", "_lazy", "_shape", "_footprint_row", "_footprint_column", "_step_hours",
                 "_storm_date", "_ticks", "_source_row", "_source_column", "_source_basin_average_depth",
                 "_exposure_years", "_temperature", "_temperature_days", "_temperature_start", "_temperature_source",
                 "_depth_scan")

    def __init__(self, block: np.ndarray, footprint_row: int, footprint_column: int, step_hours: float,
                 storm_date: datetime, source_row: int, source_column: int, source_basin_average_depth: float,
                 exposure_years: float) -> None:
        """Validate the shape and types, and store the fields."""
        if block is None:
            raise TypeError("The depth block cannot be None.")
        values = np.ascontiguousarray(block, dtype="<f4")
        if values.ndim != 3 or min(values.shape) < 1:
            raise ValueError(f"The depth block must have shape (steps, rows, columns) with every dimension at "
                             f"least 1; got shape {values.shape}.")
        if values.size > _INT32_MAX:
            raise ValueError(f"The depth block holds at most 2**31 - 1 values; got {values.size}.")
        if values is not block:
            values = _freeze(values)
        view = values.view()
        view.flags.writeable = False
        self._values = values
        self._view = view
        self._lazy = None
        self._shape = values.shape
        self._depth_scan: int | None = None
        self._assign(footprint_row, footprint_column, step_hours, storm_date, source_row, source_column,
                     source_basin_average_depth, exposure_years)

    def _assign(self, footprint_row: int, footprint_column: int, step_hours: float, storm_date: datetime,
                source_row: int, source_column: int, source_basin_average_depth: float, exposure_years: float) -> None:
        """Check and store every field but the block, with no temperature."""
        self._footprint_row = _int32(footprint_row, "footprint_row")
        self._footprint_column = _int32(footprint_column, "footprint_column")
        self._step_hours = _real(step_hours, "step_hours")
        self._storm_date = _naive_datetime(storm_date, "storm_date")
        self._ticks = dotnet_ticks(self._storm_date)
        self._source_row = _int32(source_row, "source_row")
        self._source_column = _int32(source_column, "source_column")
        self._source_basin_average_depth = _real(source_basin_average_depth, "source_basin_average_depth")
        self._exposure_years = _real(exposure_years, "exposure_years")
        self._temperature: np.ndarray | None = None
        self._temperature_days = 0
        self._temperature_start: datetime | None = None
        self._temperature_source: tuple[np.ndarray, str] | None = None

    @classmethod
    def _on_demand(cls, block: Any, footprint_row: int, footprint_column: int, step_hours: float,
                   storm_date: datetime, source_row: int, source_column: int, source_basin_average_depth: float,
                   exposure_years: float) -> CatalogStorm:
        """Return a storm whose block is read on demand: ``block.shape`` is known and ``block.array()`` decodes it.

        The fields are checked as the constructor checks them; ``stochastics.catalog.blob.load_blob`` builds the storms
        of a compressed blob loaded with ``mapped=True`` this way.
        """
        shape = tuple(int(n) for n in block.shape)
        if len(shape) != 3 or min(shape) < 1 or shape[0] * shape[1] * shape[2] > _INT32_MAX:
            raise ValueError(f"The depth block must have shape (steps, rows, columns) with every dimension at least 1 "
                             f"and at most 2**31 - 1 values; got shape {shape}.")
        storm = object.__new__(cls)
        storm._values = None
        storm._view = None
        storm._lazy = block
        storm._shape = shape
        storm._depth_scan = None
        storm._assign(footprint_row, footprint_column, step_hours, storm_date, source_row, source_column,
                      source_basin_average_depth, exposure_years)
        return storm

    def with_temperature(self, block: np.ndarray, days: int, start: datetime) -> CatalogStorm:
        """Return a copy of the storm carrying a co-transposed daily-mean temperature field.

        The ``CatalogStorm.WithTemperature``: ``block`` holds ``block[(d * rows + r) * columns + c]``,
        the mean of calendar day ``start + d`` at footprint cell ``(r, c)`` on the storm's footprint, in the
        holder's working temperature unit (degrees Fahrenheit [US] or Celsius [SI]); the depth block and every
        other field are shared.

        Parameters
        ----------
        block : numpy.ndarray
            The ``days * rows * columns`` temperature values, flat or ``(days, rows, columns)`` (stored as float32).
        days : int
            The number of days, at least 1.
        start : datetime.datetime
            The calendar day of the first day, at 00:00.

        Returns
        -------
        CatalogStorm
            The storm with temperature.

        Raises
        ------
        ValueError
            If ``days`` is below 1, the block length differs from ``days * rows * columns``, or ``start`` is not at
            00:00.
        """
        count = operator.index(days)
        if count < 1:
            raise ValueError("The temperature block must hold at least one day.")
        values = np.array(block, dtype="<f4", copy=True).reshape(-1)
        if values.size != count * self.footprint_rows * self.footprint_columns:
            raise ValueError("The temperature block length must equal days * footprint rows * footprint columns.")
        moment = _naive_datetime(start, "start")
        if (moment.hour, moment.minute, moment.second, moment.microsecond) != (0, 0, 0, 0):
            raise ValueError("The temperature block must start at 00:00 of a calendar day.")
        copy = self.clone()
        object.__setattr__(copy, "_temperature", _freeze(values))
        object.__setattr__(copy, "_temperature_days", count)
        object.__setattr__(copy, "_temperature_start", moment)
        object.__setattr__(copy, "_temperature_source", None)
        return copy

    def _with_kelvin_temperature(self, kelvin: np.ndarray, days: int, start: datetime,
                                 unit_system: str) -> CatalogStorm:
        """Return a copy carrying temperature converted from a kelvin block on every read, never held converted.

        The blocks of a file-backed ``CatalogTemperature`` stay memory-mapped in kelvin; ``temperature_block``
        converts them with ``_working_temperature``, so the values (and every fingerprint over them) equal those
        ``with_temperature`` of the converted block gives, while the catalog never holds the converted copy.
        """
        count = operator.index(days)
        if count < 1 or kelvin.size != count * self.footprint_rows * self.footprint_columns:
            raise ValueError("The temperature block length must equal days * footprint rows * footprint columns.")
        moment = _naive_datetime(start, "start")
        if (moment.hour, moment.minute, moment.second, moment.microsecond) != (0, 0, 0, 0):
            raise ValueError("The temperature block must start at 00:00 of a calendar day.")
        _check_unit_system(unit_system)
        copy = self.clone()
        object.__setattr__(copy, "_temperature", None)
        object.__setattr__(copy, "_temperature_days", count)
        object.__setattr__(copy, "_temperature_start", moment)
        object.__setattr__(copy, "_temperature_source", (kelvin, unit_system))
        return copy

    @property
    def has_temperature(self) -> bool:
        """Whether the storm carries a co-transposed temperature field."""
        return self._temperature is not None or self._temperature_source is not None

    @property
    def temperature_block(self) -> np.ndarray | None:
        """The read-only flat float32 daily-mean temperature block, or None.

        A storm attached from a file-backed ``CatalogTemperature`` converts its kelvin block on each read (a new
        read-only array each time, equal bit for bit to the block ``with_temperature`` would hold).
        """
        if self._temperature is not None or self._temperature_source is None:
            return self._temperature
        kelvin, unit_system = self._temperature_source
        values = _working_temperature(kelvin, unit_system).reshape(-1)
        values.flags.writeable = False
        return values

    @property
    def temperature_days(self) -> int:
        """The days of the temperature block (0 without temperature)."""
        return self._temperature_days

    @property
    def temperature_start(self) -> datetime | None:
        """The calendar day of the temperature block's first day, or None."""
        return self._temperature_start

    @property
    def block(self) -> np.ndarray:
        """The read-only ``(steps, rows, columns)`` float32 depth block (C order, little-endian).

        A storm loaded on demand from a compressed blob (``load_blob(mapped=True)``) decodes its block here, through
        the blob's bounded cache of decoded blocks.
        """
        return self._view if self._lazy is None else self._lazy.array()

    def _array(self) -> np.ndarray:
        """Return the block's values: the stored array, or the decoded block of a storm loaded on demand."""
        return self._values if self._lazy is None else self._lazy.array()

    @property
    def is_on_demand(self) -> bool:
        """Whether the block is read on demand from a compressed blob rather than held in an array or a mapping."""
        return self._lazy is not None

    @property
    def shape(self) -> tuple[int, int, int]:
        """The block shape ``(steps, footprint_rows, footprint_columns)``."""
        return self._shape  # type: ignore[return-value]

    @property
    def steps(self) -> int:
        """The number of time steps in the block."""
        return self._shape[0]

    @property
    def footprint_rows(self) -> int:
        """The footprint's row count on the grid."""
        return self._shape[1]

    @property
    def footprint_columns(self) -> int:
        """The footprint's column count on the grid."""
        return self._shape[2]

    @property
    def footprint_row(self) -> int:
        """The grid row of the footprint's bottom row."""
        return self._footprint_row

    @property
    def footprint_column(self) -> int:
        """The grid column of the footprint's left column."""
        return self._footprint_column

    @property
    def step_hours(self) -> float:
        """The duration of one block step, in hours."""
        return self._step_hours

    @property
    def storm_date(self) -> datetime:
        """The observed storm date (the start of the block), a naive datetime."""
        return self._storm_date

    @property
    def storm_date_ticks(self) -> int:
        """The storm date as .NET ``DateTime`` ticks, the form the content fingerprint hashes."""
        return self._ticks

    @property
    def source_row(self) -> int:
        """The grid row of the source placement (informational provenance)."""
        return self._source_row

    @property
    def source_column(self) -> int:
        """The grid column of the source placement (informational provenance)."""
        return self._source_column

    @property
    def source_basin_average_depth(self) -> float:
        """The basin-average depth at the source placement: the catalog ranking statistic."""
        return self._source_basin_average_depth

    @property
    def exposure_years(self) -> float:
        """The record length, in years, that the storm's evidence represents."""
        return self._exposure_years

    @property
    def block_bytes(self) -> int:
        """The block's size in bytes (float32 storage): resident for an in-memory storm, decoded on use when on demand."""
        return 4 * self._shape[0] * self._shape[1] * self._shape[2]

    def _byte_view(self) -> np.ndarray:
        """Return the block's little-endian bytes as a flat uint8 view, without copying."""
        return self._array().reshape(-1).view(np.uint8)

    def _block_scan(self) -> int:
        """Return the block's first invalid (NaN, infinite or negative) flat index, or -1, scanning it once.

        One compiled pass that stops at the first invalid value; the result is kept, since the block is immutable.
        """
        if self._depth_scan is None:
            self._depth_scan = int(_first_invalid_depth(self._array().reshape(-1)))
        return self._depth_scan

    def _restore_block_scan(self, index: int) -> None:
        """Keep a block-scan result recorded beside this storm's content fingerprint (the prepared-kernels cache).

        A scan already kept must agree; the restored value then spares the first ``validate`` its block read.
        """
        value = operator.index(index)
        if not -1 <= value < self._shape[0] * self._shape[1] * self._shape[2]:
            raise ValueError(f"A block-scan result must be -1 or a flat index of the block; got {value}.")
        if self._depth_scan is not None and self._depth_scan != value:
            raise ValueError(f"The recorded block scan {value} disagrees with this storm's {self._depth_scan}.")
        self._depth_scan = value

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the storm against the storage discipline.

        Errors: a NaN, infinite or negative depth anywhere in the block (the first offending
        flat index is named); non-positive or non-finite step hours; non-positive or
        non-finite exposure years; a negative or non-finite source basin-average depth. The
        block scan reads every value, so call this at bind time, never inside event loops. The block is
        immutable, so the first call keeps the scan's result (the first invalid flat index, or none) and
        later calls, on this storm or on a copy sharing its block (``clone``, ``with_temperature``), reuse it
        instead of reading the block again; every other check runs on each call.

        Returns
        -------
        tuple
            ``(is_valid, messages)``; each message starts with ``"Error: "``.
        """
        messages: list[str] = []
        is_valid = True
        index = self._block_scan()
        if index >= 0:
            flat = self._array().reshape(-1)
            is_valid = False
            messages.append(f"Error: The depth block contains an invalid value ({dotnet_number(float(flat[index]), True)}) "
                            f"at flat index {index}; depths must be finite, non-negative, and NaN-free (missing data "
                            "must be resolved consumer-side).")
        if not (math.isfinite(self._step_hours) and self._step_hours > 0.0):
            is_valid = False
            messages.append("Error: The step hours must be a positive finite value.")
        if not (math.isfinite(self._exposure_years) and self._exposure_years > 0.0):
            is_valid = False
            messages.append("Error: The exposure years must be a positive finite value.")
        if not (math.isfinite(self._source_basin_average_depth) and self._source_basin_average_depth >= 0.0):
            is_valid = False
            messages.append("Error: The source basin-average depth must be a non-negative finite value.")
        temperature = self.temperature_block
        if temperature is not None:
            bad = np.flatnonzero(~np.isfinite(temperature))
            if bad.size:
                is_valid = False
                messages.append(f"Error: The temperature block contains a non-finite value at flat index {int(bad[0])}.")
        return (is_valid, messages)

    def clone(self) -> CatalogStorm:
        """Create a copy of this storm that shares its depth block.

        Returns
        -------
        CatalogStorm
            A new storm with identical fields and the same block buffer; the storm is
            immutable, so the copy is indistinguishable from a shared reference.
        """
        copy = object.__new__(CatalogStorm)
        for name in CatalogStorm.__slots__:
            object.__setattr__(copy, name, getattr(self, name))
        return copy

    def __reduce__(self) -> tuple:
        """Pickle the storm as its constructor arguments; the copy owns a read-only block."""
        fields = (self._footprint_row, self._footprint_column, self._step_hours, self._storm_date, self._source_row,
                  self._source_column, self._source_basin_average_depth, self._exposure_years)
        if not self.has_temperature:
            return (_restored, (self._array(), *fields))
        return (_restored_with_temperature,
                (self._array(), (self.temperature_block, self._temperature_days, self._temperature_start), *fields))

    def __repr__(self) -> str:
        """Return a short description: date, footprint, shape and source depth."""
        return (f"CatalogStorm({self._storm_date.isoformat()}, footprint=({self._footprint_row}, "
                f"{self._footprint_column}), shape={self.shape}, depth={self._source_basin_average_depth!r})")
