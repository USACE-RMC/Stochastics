# This file holds code adapted from NumPy 1.26 (https://github.com/numpy/numpy), used under the BSD 3-Clause License.
# Stochastics itself is under the Zero-Clause BSD licence (LICENSE); the notice below covers the ported code and stays
# with it.
#
# Copyright (c) 2005-2023, NumPy Developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
#     * Redistributions of source code must retain the above copyright
#        notice, this list of conditions and the following disclaimer.
#
#     * Redistributions in binary form must reproduce the above
#        copyright notice, this list of conditions and the following
#        disclaimer in the documentation and/or other materials provided
#        with the distribution.
#
#     * Neither the name of the NumPy Developers nor the names of any
#        contributors may be used to endorse or promote products derived
#        from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Reproduce stormhub storm rankings on NumPy: threshold, sort order, and non-overlapping selection.

stormhub 0.5.0 turns a storm statistics table, ``storm-stats.csv``, into a storm ranking,
``ranked-storms.csv``, in ``StormAnalyzer.rank_and_filter_storms``. It keeps the rows whose
watershed mean reaches a threshold and orders them by mean from largest to smallest with pandas'
``DataFrame.sort_values(kind="quicksort")``. It then builds an hourly availability array that runs
from the earliest kept window start up to, but not including, the latest one, and walks the
ordered rows once: a window is kept when its start hour and the hour ``duration + buffer`` hours
after it are both still available, and keeping it blocks every hour from its start up to that
later hour. Kept windows are numbered in the order of the walk (``por_rank``) and within the
calendar year of their start (``annual_rank``).

stormhub's commit ``1213bad`` (in the 0.5.0 line that storm-cloud-plugin pins, at ``6819c65``)
extends the availability array by ``duration + buffer + 1`` hours past the latest kept start, so a
window near the end of the record is no longer dropped. ``rank_storms`` offers three profiles:
``"stormhub-6819c65"``, the default, reproduces that stormhub with its pandas tie order;
``"stormhub"`` reproduces the earlier array that ends at the latest kept start; and ``"strict"``
uses the extended array with chronological tie order, independent of the statistics row order.

Rows with equal means keep the order that pandas gives them, which depends on the row order of
the statistics table: pandas reverses the column, sorts it with NumPy's quicksort ``argsort``, and
reverses the positions again. ``pandas_sort_order`` repeats those steps on NumPy, so ranking a
build's own statistics table, in that table's row order, reproduces the build's ranking.
stormhub writes its statistics rows in the order its worker processes finish, so a table with
another row order can rank tied windows differently.

``read_stats_rows`` reads the columns of a statistics table that a ranking uses, ``rank_storms``
ranks them, ``write_ranked_storms`` writes a ranking in stormhub's layout, and
``run_storm_ranking`` does all three for a file and reports the row counts, the run time, and the
peak memory. The module needs NumPy and the ``gridded`` extra, not GDAL.

The module implements Section 7.2, "Ranking mirror", of the forcing contracts, and reads
statistics tables in the layout of Section 7.1.
"""

from __future__ import annotations

import csv
import math
import operator
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stochastics.gridded._files import write_atomically
from stochastics.gridded.scan import _PeakMemory, parse_hour

__all__ = [
    "DEFAULT_RANKING_PROFILE",
    "RANKED_STORMS_HEADER",
    "RANKING_PROFILES",
    "SORT_IMPLEMENTATIONS",
    "RankedStorms",
    "StatsRows",
    "StormRankingReport",
    "pandas_sort_order",
    "rank_storms",
    "read_stats_rows",
    "run_storm_ranking",
    "write_ranked_storms",
]

RANKED_STORMS_HEADER = "storm_date,mean,min,max,por_rank,annual_rank"
"""Header line of a stormhub storm ranking, ``ranked-storms.csv``."""

RANKING_PROFILES = ("stormhub-6819c65", "stormhub", "strict")
"""The ranking profiles ``rank_storms`` accepts: stormhub ``6819c65``, stormhub before ``1213bad``, and strict."""

DEFAULT_RANKING_PROFILE = "stormhub-6819c65"
"""The profile ``rank_storms`` uses by default: the stormhub that storm-cloud-plugin ``d754419`` pins."""

_STATS_COLUMNS = ("storm_date", "min", "mean", "max", "x", "y")
_LINE_TERMINATORS = ("\n", "\r\n")
_SECONDS_PER_HOUR = 3600
_STARTS_DTYPE = np.dtype("datetime64[s]")


def _integer(value: object, name: str, minimum: int) -> int:
    """Return an integer that is not a boolean and is at least ``minimum``, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {number}.")
    return number


def _finite(value: object, name: str) -> float:
    """Return a finite real number as a Python float, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {number!r}.")
    return number


def _line_terminator(value: object) -> str:
    """Return a line terminator that is LF or CRLF, or raise ValueError."""
    if value not in _LINE_TERMINATORS:
        raise ValueError(f"line_terminator must be '\\n' or '\\r\\n'; got {value!r}.")
    return str(value)


def _vector(value: object, name: str, dtype: np.dtype) -> np.ndarray:
    """Return a read-only copy of a one-dimensional array of exactly ``dtype``, or raise ValueError naming it."""
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype != dtype:
        raise ValueError(f"{name} must be a one-dimensional {dtype} array; got {array.dtype} with shape {array.shape}.")
    copy = array.copy()
    copy.flags.writeable = False
    return copy


def _checked_starts(value: object, name: str) -> np.ndarray:
    """Return read-only ``datetime64[s]`` window starts that are whole hours in the years 1000 through 9999."""
    starts = _vector(value, name, _STARTS_DTYPE)
    if starts.size:
        if np.any(np.isnat(starts)):
            raise ValueError(f"{name} must not hold NaT.")
        seconds = starts.astype(np.int64)
        if np.any(seconds % _SECONDS_PER_HOUR):
            raise ValueError(f"{name} must hold whole hours.")
        years = starts.astype("datetime64[Y]").astype(np.int64) + 1970
        if int(years.min()) < 1000 or int(years.max()) > 9999:
            raise ValueError(f"{name} must lie in the years 1000 through 9999.")
    return starts


def _checked_inches(value: object, name: str, size: int) -> np.ndarray:
    """Return a read-only float64 vector of finite values with ``size`` entries, or raise ValueError naming it."""
    values = _vector(value, name, np.dtype(np.float64))
    if values.size != size:
        raise ValueError(f"{name} holds {values.size} values; starts holds {size}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must hold finite values.")
    return values


@dataclass(frozen=True, eq=False)
class StatsRows:
    """The window starts and inch values of a storm statistics table that a ranking reads, in row order.

    Construction checks the fields and stores read-only copies of the arrays; ``read_stats_rows``
    builds the rows of a ``storm-stats.csv`` file in file order.

    Parameters
    ----------
    starts : numpy.ndarray
        One-dimensional ``datetime64[s]`` window starts, each a whole hour in the years 1000
        through 9999; they need not be sorted or distinct.
    mean_in : numpy.ndarray
        Float64 watershed means in inches, one per start; finite.
    min_in : numpy.ndarray
        Float64 smallest cell depths in inches, one per start; finite.
    max_in : numpy.ndarray
        Float64 largest cell depths in inches, one per start; finite.

    Raises
    ------
    ValueError
        If an array does not have the stated type or is not one-dimensional, the arrays differ in
        length, a start is NaT, not a whole hour, or outside the years 1000 through 9999, or a
        value is not finite.
    """

    starts: np.ndarray
    mean_in: np.ndarray
    min_in: np.ndarray
    max_in: np.ndarray

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies of the arrays."""
        starts = _checked_starts(self.starts, "starts")
        object.__setattr__(self, "starts", starts)
        for name in ("mean_in", "min_in", "max_in"):
            object.__setattr__(self, name, _checked_inches(getattr(self, name), name, starts.size))

    @property
    def row_count(self) -> int:
        """Number of rows."""
        return int(self.starts.size)


@dataclass(frozen=True, eq=False)
class RankedStorms:
    """A storm ranking: the kept windows in rank order with their values and ranks.

    Construction checks the fields and stores read-only copies of the arrays; ``rank_storms``
    returns rankings and ``write_ranked_storms`` writes them.

    Parameters
    ----------
    starts : numpy.ndarray
        One-dimensional ``datetime64[s]`` window starts in rank order, each a whole hour in the
        years 1000 through 9999.
    mean_in : numpy.ndarray
        Float64 watershed means in inches, one per start; finite.
    min_in : numpy.ndarray
        Float64 smallest cell depths in inches, one per start; finite.
    max_in : numpy.ndarray
        Float64 largest cell depths in inches, one per start; finite.
    por_rank : numpy.ndarray
        Int64 period-of-record ranks, ``1`` through the number of rows in order.
    annual_rank : numpy.ndarray
        Int64 ranks within the calendar year of each start: the ``k``-th kept window of a year
        has rank ``k``.

    Raises
    ------
    ValueError
        If an array does not have the stated type or is not one-dimensional, the arrays differ in
        length, a start is invalid as ``StatsRows`` describes, a value is not finite, or a rank
        column does not number the rows as described.
    """

    starts: np.ndarray
    mean_in: np.ndarray
    min_in: np.ndarray
    max_in: np.ndarray
    por_rank: np.ndarray
    annual_rank: np.ndarray

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies of the arrays."""
        starts = _checked_starts(self.starts, "starts")
        object.__setattr__(self, "starts", starts)
        for name in ("mean_in", "min_in", "max_in"):
            object.__setattr__(self, name, _checked_inches(getattr(self, name), name, starts.size))
        por = _vector(self.por_rank, "por_rank", np.dtype(np.int64))
        annual = _vector(self.annual_rank, "annual_rank", np.dtype(np.int64))
        if por.size != starts.size or annual.size != starts.size:
            raise ValueError(f"por_rank and annual_rank must hold one rank per start; got {por.size} and {annual.size} "
                             f"for {starts.size} starts.")
        if not np.array_equal(por, np.arange(1, starts.size + 1)):
            raise ValueError("por_rank must number the rows 1, 2, 3, ... in order.")
        years = starts.astype("datetime64[Y]").astype(np.int64)
        counters: dict[int, int] = {}
        for year, rank in zip(years.tolist(), annual.tolist()):
            counters[year] = counters.get(year, 0) + 1
            if rank != counters[year]:
                raise ValueError("annual_rank must number the rows of each calendar year 1, 2, 3, ... in order.")
        object.__setattr__(self, "por_rank", por)
        object.__setattr__(self, "annual_rank", annual)

    @property
    def row_count(self) -> int:
        """Number of ranked windows."""
        return int(self.starts.size)


@dataclass(frozen=True)
class StormRankingReport:
    """What a storm ranking run read and wrote, and how the run went.

    The ranking file is the artifact; the counts, the wall time, and the peak memory describe one
    run only.

    Parameters
    ----------
    output : pathlib.Path
        The ranking file written.
    rows_read : int
        Rows of the statistics table.
    rows_at_threshold : int
        Rows whose mean reaches the threshold.
    rows_ranked : int
        Windows kept in the ranking.
    elapsed_seconds : float
        Wall time of the run, in seconds.
    peak_rss_bytes : int
        Peak resident memory of the process during the run, in bytes.
    """

    output: Path
    rows_read: int
    rows_at_threshold: int
    rows_ranked: int
    elapsed_seconds: float
    peak_rss_bytes: int


def read_stats_rows(path: str | os.PathLike[str]) -> StatsRows:
    """Read the window starts and inch values of a stormhub storm statistics table.

    The file must be UTF-8 CSV whose header is exactly ``storm_date,min,mean,max,x,y``; LF and
    CRLF line endings are both read. Rows keep file order, which is the order stormhub's workers
    finished in, since that order decides how a ranking orders equal means. Each ``storm_date``
    is read with ``stochastics.gridded.scan.parse_hour``, and ``min``, ``mean``, and ``max``
    with Python ``float``, the value that pandas reads for the decimal texts stormhub writes; the
    centroid columns are not used.

    Parameters
    ----------
    path : str or os.PathLike
        The statistics file, for example ``72hr-events/storm-stats.csv`` of a stormhub build.

    Returns
    -------
    StatsRows
        The starts and the inch values in file order; a file with a header and no rows gives zero
        rows.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not UTF-8 CSV, is empty, has another header, or has a row with another
        number of fields, a date that ``parse_hour`` refuses, or a value that is not a finite
        number; the message names the file and, for a row, its line.
    """
    source = Path(path)
    starts: list[np.datetime64] = []
    columns: dict[str, list[float]] = {"min": [], "mean": [], "max": []}
    try:
        with open(source, encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None or tuple(header) != _STATS_COLUMNS:
                shown = "no header" if header is None else repr(",".join(header))
                raise ValueError(f"{source} must start with the header {','.join(_STATS_COLUMNS)}; got {shown}.")
            for row in reader:
                where = f"{source} line {reader.line_num}"
                if len(row) != len(_STATS_COLUMNS):
                    raise ValueError(f"{where} has {len(row)} fields; the header names {len(_STATS_COLUMNS)}.")
                try:
                    starts.append(parse_hour(row[0]))
                except ValueError as error:
                    raise ValueError(f"{where}: {error}") from None
                for name, text in (("min", row[1]), ("mean", row[2]), ("max", row[3])):
                    try:
                        value = float(text)
                    except ValueError:
                        raise ValueError(f"{where}: {name} {text!r} is not a number.") from None
                    if not math.isfinite(value):
                        raise ValueError(f"{where}: {name} {text!r} is not a finite number.")
                    columns[name].append(value)
    except (UnicodeDecodeError, csv.Error) as error:
        raise ValueError(f"{source} is not a UTF-8 CSV file: {error}") from error
    return StatsRows(starts=np.array(starts, dtype=_STARTS_DTYPE), mean_in=np.array(columns["mean"], dtype=np.float64),
                     min_in=np.array(columns["min"], dtype=np.float64), max_in=np.array(columns["max"], dtype=np.float64))


_SMALL_QUICKSORT = 15
"""NumPy's introsort partitions a span while its last index exceeds its first by more than this."""

SORT_IMPLEMENTATIONS = ("installed", "numpy-1.26-generic")
"""The quicksort ``pandas_sort_order`` reproduces: the installed NumPy's, or NumPy 1.26's portable introsort."""


def _less(a: float, b: float) -> bool:
    """Return NumPy's sort order for two floating-point values: ``a < b``, with NaN after every number."""
    return a < b or (b != b and a == a)


def _numpy126_argheapsort(values: list[float], order: list[int], low: int, count: int) -> None:
    """Heap-sort ``order[low : low + count]`` by ``values`` in place, as NumPy 1.26's ``aheapsort_`` does.

    The heap is one-based over the slice. Ties keep no particular order; the sequence of swaps is
    NumPy's, so the order of equal values is too.
    """
    def at(index: int) -> int:
        """The order entry at a one-based heap position."""
        return order[low + index - 1]

    def put(index: int, item: int) -> None:
        """Store an order entry at a one-based heap position."""
        order[low + index - 1] = item

    n = count
    for top in range(n >> 1, 0, -1):
        item, i, j = at(top), top, top << 1
        while j <= n:
            if j < n and _less(values[at(j)], values[at(j + 1)]):
                j += 1
            if _less(values[item], values[at(j)]):
                put(i, at(j))
                i, j = j, j + j
            else:
                break
        put(i, item)
    while n > 1:
        item = at(n)
        put(n, at(1))
        n -= 1
        i, j = 1, 2
        while j <= n:
            if j < n and _less(values[at(j)], values[at(j + 1)]):
                j += 1
            if _less(values[item], values[at(j)]):
                put(i, at(j))
                i, j = j, j + j
            else:
                break
        put(i, item)


def _numpy126_argsort(values: np.ndarray) -> np.ndarray:
    """Return ``values.argsort(kind="quicksort")`` as NumPy 1.26 computes it without AVX-512.

    NumPy 1.26's portable ``aquicksort_`` is an introsort over the index array: while a partition
    holds more than ``_SMALL_QUICKSORT + 1`` (16) elements it is split around the median of its first,
    middle and last elements (ordered in place by three compare-and-swaps), the pivot is parked
    one before the end, two pointers sweep inward swapping out-of-place pairs, the pivot is swapped
    into place, the larger side is pushed on a stack and the smaller one continues; each split
    lowers a depth budget of twice the index of the highest set bit of the length, and a partition
    that exhausts it is heap-sorted; short partitions end in insertion sort. Unstable sorts order
    equal values by these exact moves, so pandas' tie order under stormhub's pinned NumPy 1.26.4
    depends on them. NumPy 2 dispatches the same call to the x86-simd-sort argsort on AVX2 CPUs,
    and NumPy 1.26 itself does so on AVX-512 CPUs; both order ties differently.

    Reference: NumPy 1.26 ``numpy/core/src/npysort/quicksort.cpp`` (``aquicksort_``) and
    ``heapsort.cpp`` (``aheapsort_``), Copyright (c) 2005-2023, NumPy Developers, BSD-3-Clause; this function is
    a transcription of them, and the licence text ships in ``stochastics/gridded/mirror/LICENSES/numpy-BSD-3.txt``.
    """
    data = [float(value) for value in np.asarray(values, dtype=np.float64).tolist()]
    count = len(data)
    order = list(range(count))
    if count < 2:
        return np.array(order, dtype=np.intp)
    stack: list[tuple[int, int, int]] = []
    low, high = 0, count - 1
    depth = 2 * (count.bit_length() - 1)
    while True:
        if depth < 0:
            _numpy126_argheapsort(data, order, low, high - low + 1)
        else:
            while high - low > _SMALL_QUICKSORT:
                middle = low + ((high - low) >> 1)
                if _less(data[order[middle]], data[order[low]]):
                    order[middle], order[low] = order[low], order[middle]
                if _less(data[order[high]], data[order[middle]]):
                    order[high], order[middle] = order[middle], order[high]
                if _less(data[order[middle]], data[order[low]]):
                    order[middle], order[low] = order[low], order[middle]
                pivot = data[order[middle]]
                i, j = low, high - 1
                order[middle], order[j] = order[j], order[middle]
                while True:
                    i += 1
                    while _less(data[order[i]], pivot):
                        i += 1
                    j -= 1
                    while _less(pivot, data[order[j]]):
                        j -= 1
                    if i >= j:
                        break
                    order[i], order[j] = order[j], order[i]
                order[i], order[high - 1] = order[high - 1], order[i]
                depth -= 1
                if i - low < high - i:
                    stack.append((i + 1, high, depth))
                    high = i - 1
                else:
                    stack.append((low, i - 1, depth))
                    low = i + 1
            for i in range(low + 1, high + 1):
                item = order[i]
                key = data[item]
                j = i
                while j > low and _less(key, data[order[j - 1]]):
                    order[j] = order[j - 1]
                    j -= 1
                order[j] = item
        if not stack:
            break
        low, high, depth = stack.pop()
    return np.array(order, dtype=np.intp)


def pandas_sort_order(values: np.ndarray, *, ascending: bool = True,
                      sort_implementation: str = "installed") -> np.ndarray:
    """Return the row order in which pandas' ``sort_values(kind="quicksort")`` places one numeric column.

    pandas sorts a single column with ``pandas.core.sorting.nargsort``: the values that are not
    NaN are taken in row order, reversed with their positions when the order is descending, and
    sorted with NumPy's ``argsort(kind="quicksort")``; the sorted positions are reversed again for
    a descending order, and the positions of NaN values follow in ascending order. This function
    repeats those steps. NumPy's quicksort is not stable, so the order of equal values depends on
    the input order, on the dtype, and on NumPy's sort implementation; the values are sorted in
    their own dtype for that reason.

    Parameters
    ----------
    values : numpy.ndarray
        One-dimensional array of integers or floating-point numbers.
    ascending : bool, default True
        Sort from smallest to largest when True, from largest to smallest when False.
    sort_implementation : {"installed", "numpy-1.26-generic"}, default "installed"
        The quicksort whose order of equal values is reproduced: the installed NumPy's, or NumPy
        1.26's portable introsort (``_numpy126_argsort``), which stormhub's pinned NumPy 1.26.4
        runs on a CPU without AVX-512. The second sorts floating-point values in binary64.

    Returns
    -------
    numpy.ndarray
        The ``intp`` positions of ``values`` in sorted order.

    Raises
    ------
    ValueError
        If ``values`` is not a one-dimensional integer or floating-point array, ``ascending`` is
        not a boolean, or ``sort_implementation`` is not one of ``SORT_IMPLEMENTATIONS``.
    """
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iuf":
        raise ValueError(f"values must be a one-dimensional integer or floating-point array; got {array.dtype} with "
                         f"shape {array.shape}.")
    if not isinstance(ascending, (bool, np.bool_)):
        raise ValueError(f"ascending must be a boolean; got {ascending!r}.")
    if sort_implementation not in SORT_IMPLEMENTATIONS:
        raise ValueError(f"sort_implementation must be one of {', '.join(map(repr, SORT_IMPLEMENTATIONS))}; got "
                         f"{sort_implementation!r}.")
    missing = np.isnan(array) if array.dtype.kind == "f" else np.zeros(array.shape, dtype=bool)
    present = array[~missing]
    positions = np.arange(array.size, dtype=np.intp)[~missing]
    if not ascending:
        present = present[::-1]
        positions = positions[::-1]
    order = positions[present.argsort(kind="quicksort") if sort_implementation == "installed"
                      else _numpy126_argsort(present)]
    if not ascending:
        order = order[::-1]
    return np.concatenate([order, np.flatnonzero(missing)]).astype(np.intp, copy=False)


def rank_storms(rows: StatsRows, *, threshold_in: float = 1.0, duration_h: int = 72, buffer_h: int = 24,
                profile: str = DEFAULT_RANKING_PROFILE) -> RankedStorms:
    """Rank the windows of a storm statistics table as stormhub 0.5.0 ranks them.

    The rows whose mean is at least ``threshold_in`` are kept in row order and ordered with
    ``pandas_sort_order(means, ascending=False)`` (the ``"strict"`` profile orders them by mean
    and then by start instead). With ``first`` and ``last`` the earliest and latest kept starts,
    the hours from ``first`` start out available: up to ``last + duration_h + buffer_h`` included
    under ``"stormhub-6819c65"`` and ``"strict"``, as stormhub ``6819c65``'s
    ``StormAnalyzer._initialize_filter`` sizes its array, and up to ``last - 1 h`` under
    ``"stormhub"``, as stormhub did before its commit ``1213bad``. The ordered rows are walked
    once: a row is ranked when its start and ``start + duration_h + buffer_h`` hours are both
    available hours, and ranking it makes the hours from its start up to, but not including, that
    later hour unavailable. Under ``"stormhub"`` the latest start is never available, so the row
    that starts there, and any row whose later hour reaches it, is never ranked.

    Parameters
    ----------
    rows : StatsRows
        The statistics rows in the row order of their table.
    threshold_in : float, default 1.0
        Smallest mean, in inches, that a ranked window has; finite.
    duration_h : int, default 72
        Window duration in hours; positive.
    buffer_h : int, default 24
        Hours that must separate the end of a ranked window from the start of the next; not
        negative.

    profile : {"stormhub-6819c65", "stormhub", "strict"}, default "stormhub-6819c65"
        stormhub ``6819c65``'s ranking, the ranking of stormhub before ``1213bad``, or the
        extended ranking with chronological tie breaking independent of statistics row order
        (``RANKING_PROFILES``).

    Returns
    -------
    RankedStorms
        The ranked windows in rank order, which may be empty, with their means, smallest and
        largest cell depths, period-of-record ranks, and annual ranks.

    Raises
    ------
    ValueError
        If ``rows`` is not a ``StatsRows``, ``threshold_in`` is not a finite number,
        ``duration_h`` or ``buffer_h`` is not an integer in range, ``profile`` is not one of
        ``RANKING_PROFILES``, or no row reaches the threshold, for which stormhub ranks nothing
        either.
    """
    if profile not in RANKING_PROFILES:
        raise ValueError(f"profile must be one of {', '.join(map(repr, RANKING_PROFILES))}; got {profile!r}.")
    if not isinstance(rows, StatsRows):
        raise ValueError(f"rows must be a StatsRows; got {type(rows).__name__}.")
    threshold = _finite(threshold_in, "threshold_in")
    span = _integer(duration_h, "duration_h", 1) + _integer(buffer_h, "buffer_h", 0)
    kept = np.flatnonzero(rows.mean_in >= threshold)
    if kept.size == 0:
        raise ValueError(f"No row of the {rows.row_count} statistics rows has a mean of at least {threshold!r} in, so "
                         "there is nothing to rank.")
    hours = rows.starts[kept].astype(np.int64) // _SECONDS_PER_HOUR
    first = int(hours.min())
    available = np.ones(int(hours.max()) - first + (0 if profile == "stormhub" else span + 1), dtype=bool)
    chosen: list[int] = []
    if profile == "strict":
        order = np.lexsort((hours, -rows.mean_in[kept]))
    else:
        order = pandas_sort_order(rows.mean_in[kept], ascending=False,
                                  sort_implementation="numpy-1.26-generic" if profile == "stormhub-6819c65"
                                  else "installed")
    for position in order.tolist():
        start = int(hours[position]) - first
        end = start + span
        if end < available.size and available[start] and available[end]:
            available[start:end] = False
            chosen.append(position)
    selected = kept[np.array(chosen, dtype=np.intp)]
    starts = rows.starts[selected]
    years = starts.astype("datetime64[Y]").astype(np.int64)
    counters: dict[int, int] = {}
    annual = np.empty(selected.size, dtype=np.int64)
    for index, year in enumerate(years.tolist()):
        counters[year] = counters.get(year, 0) + 1
        annual[index] = counters[year]
    return RankedStorms(starts=starts, mean_in=rows.mean_in[selected], min_in=rows.min_in[selected],
                        max_in=rows.max_in[selected], por_rank=np.arange(1, selected.size + 1, dtype=np.int64),
                        annual_rank=annual)


def write_ranked_storms(path: str | os.PathLike[str], ranked: RankedStorms, *, line_terminator: str = "\r\n") -> Path:
    """Write a storm ranking in the layout of stormhub's ``ranked-storms.csv``.

    The file holds the header ``storm_date,mean,min,max,por_rank,annual_rank`` and one line per
    ranked window in rank order. Dates are written ``YYYY-MM-DDTHH``, values as the shortest
    decimal text that reads back as the same binary64 value (Python ``repr``, the text that
    pandas' ``to_csv`` writes for a float column), and ranks as decimal integers. stormhub writes
    the file with ``DataFrame.to_csv``, whose lines end with the operating system's line
    separator, so builds made on Windows end their lines with CRLF, the default here. The file is
    UTF-8 without a byte-order mark and is written atomically.

    Parameters
    ----------
    path : str or os.PathLike
        The file to write; its directory is created when needed.
    ranked : RankedStorms
        The ranking.
    line_terminator : str, default "\\r\\n"
        ``"\\r\\n"`` or ``"\\n"``, written after every line including the last.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        If ``ranked`` is not a ``RankedStorms`` or ``line_terminator`` is neither LF nor CRLF.
    OSError
        If the file cannot be written.
    """
    if not isinstance(ranked, RankedStorms):
        raise ValueError(f"ranked must be a RankedStorms; got {type(ranked).__name__}.")
    terminator = _line_terminator(line_terminator)
    dates = np.datetime_as_string(ranked.starts, unit="h").tolist()
    lines = [RANKED_STORMS_HEADER]
    lines.extend(f"{date},{mean!r},{low!r},{high!r},{por},{annual}" for date, mean, low, high, por, annual in zip(
        dates, ranked.mean_in.tolist(), ranked.min_in.tolist(), ranked.max_in.tolist(), ranked.por_rank.tolist(),
        ranked.annual_rank.tolist()))
    target = Path(path)
    write_atomically(target, (terminator.join(lines) + terminator).encode("utf-8"))
    return target


def run_storm_ranking(stats_path: str | os.PathLike[str], output_path: str | os.PathLike[str], *,
                      threshold_in: float = 1.0, duration_h: int = 72, buffer_h: int = 24,
                      line_terminator: str = "\r\n",
                      profile: str = DEFAULT_RANKING_PROFILE) -> StormRankingReport:
    """Rank the windows of a storm statistics file and write the ranking file.

    The statistics are read with ``read_stats_rows``, ranked with ``rank_storms``, and written
    with ``write_ranked_storms``. The arguments are checked before the statistics file is read,
    and nothing is written when reading or ranking fails. While the run lasts, a background
    thread samples the resident memory of the process, as a scan does.

    Parameters
    ----------
    stats_path : str or os.PathLike
        The statistics file, ``storm-stats.csv``.
    output_path : str or os.PathLike
        The ranking file to write, for example ``ranked-storms.csv``.
    threshold_in : float, default 1.0
        Smallest mean, in inches, that a ranked window has; finite.
    duration_h : int, default 72
        Window duration in hours; positive.
    buffer_h : int, default 24
        Hours that must separate the end of a ranked window from the start of the next; not
        negative.
    line_terminator : str, default "\\r\\n"
        Line terminator of the ranking file, ``"\\r\\n"`` or ``"\\n"``.

    profile : {"stormhub-6819c65", "stormhub", "strict"}, default "stormhub-6819c65"
        Ranking profile passed to ``rank_storms``.

    Returns
    -------
    StormRankingReport
        The file written, the rows read, reaching the threshold, and ranked, the wall time, and
        the peak memory.

    Raises
    ------
    FileNotFoundError
        If the statistics file does not exist.
    ValueError
        If an argument is invalid, the statistics file cannot be read as ``read_stats_rows``
        describes, or no row reaches the threshold.
    OSError
        If the ranking file cannot be written.
    """
    started = time.perf_counter()
    threshold = _finite(threshold_in, "threshold_in")
    duration = _integer(duration_h, "duration_h", 1)
    buffer = _integer(buffer_h, "buffer_h", 0)
    terminator = _line_terminator(line_terminator)
    with _PeakMemory() as memory:
        rows = read_stats_rows(stats_path)
        ranked = rank_storms(rows, threshold_in=threshold, duration_h=duration, buffer_h=buffer, profile=profile)
        written = write_ranked_storms(output_path, ranked, line_terminator=terminator)
    return StormRankingReport(output=written, rows_read=rows.row_count,
                              rows_at_threshold=int(np.count_nonzero(rows.mean_in >= threshold)),
                              rows_ranked=ranked.row_count, elapsed_seconds=time.perf_counter() - started,
                              peak_rss_bytes=memory.peak_bytes)
