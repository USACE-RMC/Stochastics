"""Season windows of the date-index chain sampler: the calendar keys and the pool membership rule.

A record step and a target date are compared through a **season key**: the calendar month
(keys 0 to 11) or the leap-free day of year (keys 0 to 364). The leap-free day of year maps
29 February to 28 February, so every date lies on a 365-day circle:
``doy*(t) = doy(2001, month(t), min(day(t), d_max))`` and ``delta(a, b) = min(|a - b|, 365 - |a - b|)``.

A step belongs to the pool of a target date when the circular distance between their keys is at
most the window's half-width: ``day_of_year(half_width=w)`` keeps the steps within ``w`` days on
the circle (the moving window of Rajagopalan and Lall), ``month(tolerance=m)`` the steps whose
month is within ``m`` months on the circle of twelve (wrapping December to January), and
``none()`` every step. Recommended windows: day of year with a half-width of 15 days for daily and
continuous horizons, month with a tolerance of one for event windows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stochastics._dotnet import MAX_TICKS

__all__ = ["SeasonWindow", "day_of_year", "month_of"]

TICKS_PER_DAY = 864_000_000_000
"""``TimeSpan.TicksPerDay``."""

_UNIX_EPOCH_DAY = 719_162
"""Days from 0001-01-01 to 1970-01-01 in the proleptic Gregorian calendar."""

_CUMULATIVE_2001 = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int64)
"""Days before the first of each month in the non-leap year 2001."""

_LENGTH_2001 = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64)
"""Month lengths in the non-leap year 2001 (``d_max``)."""

_MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
                "October", "November", "December")

_KINDS = {"none": 0, "month": 1, "day_of_year": 2}


def _calendar(ticks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the month (1-12) and day of month of naive .NET ticks."""
    values = np.asarray(ticks, dtype=np.int64)
    if values.size and (int(values.min()) < 0 or int(values.max()) > MAX_TICKS):
        raise ValueError("ticks must lie in the .NET DateTime range [0, 3155378975999999999].")
    days = (values // TICKS_PER_DAY - _UNIX_EPOCH_DAY).astype("datetime64[D]")
    months = days.astype("datetime64[M]")
    month = (months.astype(np.int64) % 12 + 1).astype(np.int64)
    day = (days - months).astype(np.int64) + 1
    return month, day


def month_of(ticks: object) -> np.ndarray:
    """Return the calendar month (1 to 12) of naive .NET ticks.

    Parameters
    ----------
    ticks : array_like of int
        Ticks since 0001-01-01 (100-nanosecond units, the ``DateTime.Ticks`` of an unspecified-kind value).

    Returns
    -------
    numpy.ndarray
        The ``int64`` months, shaped like ``ticks``.

    Raises
    ------
    ValueError
        If a tick lies outside the .NET ``DateTime`` range.

    Examples
    --------
    >>> month_of([630822816000000000])  # 2000-01-01
    array([1])
    """
    month, _ = _calendar(ticks)
    return month


def day_of_year(ticks: object) -> np.ndarray:
    """Return the leap-free day of year (1 to 365) of naive .NET ticks, 29 February mapped to 28 February.

    Parameters
    ----------
    ticks : array_like of int
        Ticks since 0001-01-01.

    Returns
    -------
    numpy.ndarray
        The ``int64`` day of year on the 2001 calendar, shaped like ``ticks``.

    Raises
    ------
    ValueError
        If a tick lies outside the .NET ``DateTime`` range.

    Examples
    --------
    >>> day_of_year([630822816000000000 + 59 * 864000000000])  # 2000-02-29
    array([59])
    """
    month, day = _calendar(ticks)
    return _CUMULATIVE_2001[month - 1] + np.minimum(day, _LENGTH_2001[month - 1])


@dataclass(frozen=True)
class SeasonWindow:
    """A season window: which record steps may stand in for a target date.

    Build one with ``day_of_year``, ``month`` or ``none`` rather than the constructor.

    Parameters
    ----------
    kind : str
        ``"day_of_year"``, ``"month"`` or ``"none"``.
    width : int
        The half-width in days (``day_of_year``, 0 to 182) or the month tolerance (``month``, 0 to
        5); zero for ``none``.

    Raises
    ------
    ValueError
        If the kind is unknown or the width lies outside its range.
    """

    kind: str
    width: int

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}; got {self.kind!r}.")
        width = self.width
        if isinstance(width, bool) or not isinstance(width, (int, np.integer)):
            raise TypeError("width must be an int.")
        limit = {"none": 0, "month": 5, "day_of_year": 182}[self.kind]
        if not 0 <= int(width) <= limit:
            raise ValueError(f"width must lie in [0, {limit}] for a {self.kind} window; got {width}.")
        object.__setattr__(self, "width", int(width))

    @classmethod
    def day_of_year(cls, half_width: int = 15) -> SeasonWindow:
        """Return the moving day-of-year window: steps within ``half_width`` days on the 365-day circle.

        Parameters
        ----------
        half_width : int, default 15
            The half-width ``w`` in days, 0 to 182 (182 keeps every day).

        Returns
        -------
        SeasonWindow
            The window.

        Examples
        --------
        >>> SeasonWindow.day_of_year(15).key_count
        365
        """
        return cls("day_of_year", half_width)

    @classmethod
    def month(cls, tolerance: int = 1) -> SeasonWindow:
        """Return the month window: steps whose month lies within ``tolerance`` months, wrapping the year.

        Parameters
        ----------
        tolerance : int, default 1
            The month tolerance ``m``, 0 to 5.

        Returns
        -------
        SeasonWindow
            The window.
        """
        return cls("month", tolerance)

    @classmethod
    def none(cls) -> SeasonWindow:
        """Return the window that keeps every step (no season conditioning).

        Returns
        -------
        SeasonWindow
            The window.
        """
        return cls("none", 0)

    @property
    def key_count(self) -> int:
        """The number of season keys (365, 12 or 1)."""
        return {"none": 1, "month": 12, "day_of_year": 365}[self.kind]

    @property
    def code(self) -> int:
        """The kernel code of the window kind (0 none, 1 month, 2 day of year)."""
        return _KINDS[self.kind]

    def keys(self, ticks: object) -> np.ndarray:
        """Return the zero-based season key of each tick.

        Parameters
        ----------
        ticks : array_like of int
            Naive .NET ticks.

        Returns
        -------
        numpy.ndarray
            ``int64`` keys: the month minus one, the leap-free day of year minus one, or zero.
        """
        values = np.asarray(ticks, dtype=np.int64)
        if self.kind == "none":
            return np.zeros(values.shape, dtype=np.int64)
        if self.kind == "month":
            return month_of(values) - 1
        return day_of_year(values) - 1

    def describe_key(self, key: int) -> str:
        """Return a readable name of a season key, for validation messages.

        Parameters
        ----------
        key : int
            A zero-based season key.

        Returns
        -------
        str
            ``"month January"``, ``"day of year 59"`` or ``"the whole record"``.
        """
        if self.kind == "month":
            return f"month {_MONTH_NAMES[int(key)]}"
        if self.kind == "day_of_year":
            return f"day of year {int(key) + 1}"
        return "the whole record"
