"""Shared synthetic records of the chain-sampler tests."""

from __future__ import annotations

from datetime import datetime

import numpy as np

TICKS_PER_DAY = 864_000_000_000
TICKS_PER_HOUR = 36_000_000_000


def ticks(year: int, month: int = 1, day: int = 1, hour: int = 0) -> int:
    """Return the naive .NET ticks of a date."""
    return ((datetime(year, month, day) - datetime(1, 1, 1)).days * TICKS_PER_DAY) + hour * TICKS_PER_HOUR


def daily_calendar(start_year: int, years: int) -> np.ndarray:
    """Return a daily calendar from 1 January of ``start_year`` through 31 December of the last year."""
    first = ticks(start_year)
    last = ticks(start_year + years)
    return np.arange(first, last, TICKS_PER_DAY, dtype=np.int64)
