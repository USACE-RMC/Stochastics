"""Shared helpers of the record readers: file text, daily calendars, gap filling and HTTPS downloads.

This module is private to ``stochastics.records``; its names may change without notice.
"""

from __future__ import annotations

import os
import urllib.request
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path

import numpy as np

from stochastics._https import open_https
from stochastics._version import __version__
from stochastics.gridded._files import write_atomically

TICKS_PER_DAY = 864_000_000_000
"""``TimeSpan.TicksPerDay``."""

_DATE_ORIGIN = date(1, 1, 1)


def read_text(source: str | os.PathLike[str]) -> str:
    """Return a file's text, decoded as UTF-8 (a byte-order mark is dropped)."""
    return Path(source).read_text(encoding="utf-8-sig")


def date_ticks(day: date) -> int:
    """Return the ticks of a calendar date's midnight."""
    return (day - _DATE_ORIGIN).days * TICKS_PER_DAY


def datetime_ticks(moment: datetime) -> int:
    """Return the ticks of a naive datetime, exactly (microsecond resolution)."""
    delta = moment - datetime(1, 1, 1)
    return (delta.days * 86_400 + delta.seconds) * 10_000_000 + delta.microseconds * 10


def to_utc_naive(moment: datetime) -> datetime:
    """Return an aware datetime as naive UTC; a naive one unchanged."""
    if moment.tzinfo is None:
        return moment
    return (moment - moment.utcoffset()).replace(tzinfo=None)


def grid(ticks: np.ndarray, step_ticks: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Place observation ticks on the regular calendar from their first to last tick.

    Returns the calendar and each observation's position on it; refuses ticks off the grid and
    duplicated ticks.
    """
    values = np.asarray(ticks, dtype=np.int64)
    if values.size == 0:
        raise ValueError(f"{name} holds no observation.")
    first, last = int(values.min()), int(values.max())
    offsets = values - first
    if np.any(offsets % step_ticks):
        raise ValueError(f"{name}: timestamps must fall on a regular grid of the step from the first timestamp.")
    position = offsets // step_ticks
    if np.unique(position).size != position.size:
        raise ValueError(f"{name}: a timestamp occurs more than once.")
    calendar = first + np.arange((last - first) // step_ticks + 1, dtype=np.int64) * step_ticks
    return calendar, position


def fetch_bytes(url: str, timeout: float, headers: Mapping[str, str] | None = None) -> bytes:
    """Return the body of one HTTPS GET request.

    Only HTTPS is accepted and every redirect must stay on HTTPS (``stochastics._https``). ``headers``
    are added beside the ``User-Agent``; credentials belong there, never in ``url``. A credential header
    (``stochastics._https.CREDENTIAL_HEADERS``) follows a redirect to the same host and port only.
    """
    if not np.isfinite(float(timeout)) or float(timeout) <= 0:
        raise ValueError("timeout must be a positive number of seconds.")
    request = urllib.request.Request(url, headers={"User-Agent": f"stochastics/{__version__}", **(headers or {})})
    with open_https(request, timeout=float(timeout)) as response:
        return response.read()


def download(url: str, path: str | os.PathLike[str], timeout: float) -> Path:
    """Fetch an HTTPS URL into ``path`` atomically and return the path.

    Only HTTPS is accepted and every redirect must stay on HTTPS (``stochastics._https``).
    """
    data = fetch_bytes(url, timeout)
    target = Path(path)
    write_atomically(target, data)
    return target
