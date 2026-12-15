"""Scan AORC with a scan geometry: planning, per-year scoring, checkpoints, and candidate tables.

A scan evaluates every hourly window start ``S`` from a first start through a last start.
The ``D``-hour window that starts at ``S`` covers the stamps ``S + 1 h`` through
``S + D h``, so a scan reads the stamps from ``first_start + 1 h`` through
``last_start + D h``, and the windows that start late in a calendar year read stamps from
the next year's store. A scan works through its window starts one calendar year at a time:
it scores both watershed kernels of the scan geometry for every window, checkpoints each
year's rows, and combines the years into one candidate table.

Planning reads no precipitation and never uses the network. ``parse_hour`` reads an hour
written as text, ``scan_years`` splits a scan's window starts into calendar years,
``touched_store_years`` names the yearly stores that hold the stamps the windows read,
``scan_chunk_keys`` lists the precipitation chunks that a domain window needs from each of
those stores, and ``uncached_objects`` counts the objects of such a list that are still to
be fetched.

A year scan reads the stamps of its windows once, in order, with one ``StampReader`` and
keeps the exact window sums that ``WindowAccumulator`` defines. ``scan_year`` scores batches
of window fields against both kernels with the ``ScanSpectra`` of the geometry, from one
field transform per batch when the two kernels share an FFT size, in transform and scoring
buffers that the year reuses; the results equal those of the public placement functions
bit for bit. It returns a year's candidate rows and summary only after two in-run gates
have compared FFT means with direct weighted sums; a failed gate raises ``ScanGateError``.
``numeric_environment`` names the library versions that each year's summary records,
because FFT round-off decides exact ties between placements and between windows.

``run_scan`` runs a whole scan. It first checks that the cache holds every chunk the scan
reads, then scans the calendar years on worker threads that share the kernel spectra,
writes each year's checkpoint into the work directory ``<work_root>/<scan_id>``, reuses
complete checkpoints recorded under the same NumPy and SciPy versions whose recorded inputs
the cache still holds, and combines the years into one candidate table at the paths that
``candidates_paths`` names.
``scan_memory_estimate`` and ``default_year_workers`` size the worker threads.

Scans follow Section 2.2, "Window convention", and Section 2.3, "Missing-data accounting",
of the forcing contracts; they produce the candidate tables of Section 5, "Candidate table",
by way of the scan checkpoints of Section 6, "Scan checkpoints".
"""

from __future__ import annotations

import operator
import os
import platform
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import stochastics
from stochastics.gridded.accumulate import StampClass, _window_accumulator
from stochastics.gridded.aorc import PRECIPITATION_VARIABLE, chunk_keys
from stochastics.gridded.cache import (
    ChunkCache,
    _input_entry_mismatch,
    _store_metadata_mismatch,
    input_entry_lines,
    inputs_fingerprint,
)
from stochastics.gridded.candidates import (
    CANDIDATE_CONTRACT,
    CONTRACT_VERSION,
    _checked_entries,
    candidate_table,
    combine_years,
    completed_years,
    load_year_checkpoint,
    scan_id,
    scan_inputs_fingerprint,
    write_candidates,
    write_year_checkpoint,
)
from stochastics.gridded.conventions import DecodeConvention
from stochastics.gridded.decode import DomainWindow
from stochastics.gridded.scan_geometry import ScanGeometry
from stochastics.gridded.placement import (
    FFT_DIRECT_GATE,
    HOME_IDENTITY_GATE,
    KernelSpectrum,
    _CorrelationWorkspace,
    _PlacementScorer,
    fft_direct_gate,
    fft_pad_shape,
    home_identity_gate,
    kernel_spectrum,
)
from stochastics.gridded.stamps import StampReader, read_store_coordinates

try:
    import psutil
    import pyarrow as pa
    import scipy
except ImportError as error:  # pragma: no cover - only without the gridded extra
    message = 'stochastics.gridded.scan needs SciPy, pyarrow, and psutil; install "hydrostochastics[gridded]".'
    raise ImportError(message) from error

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "SCAN_GENERATOR",
    "ScanGateError",
    "ScanResult",
    "ScanSpectra",
    "ScanYear",
    "candidates_paths",
    "default_work_root",
    "default_year_workers",
    "numeric_environment",
    "parse_hour",
    "run_scan",
    "scan_chunk_keys",
    "scan_memory_estimate",
    "scan_year",
    "scan_years",
    "touched_store_years",
    "uncached_objects",
]

DEFAULT_BATCH_SIZE = 24
"""Number of window fields that a year scan scores together unless told otherwise."""

# Stable file-format identifier (contracts Section 0.1).
SCAN_GENERATOR = "stochastics.forcing.scan"
"""Generator name that scans record in the metadata of their candidate tables."""

_HOUR = np.timedelta64(3600, "s")
_MAX_DURATION_HOURS = 32767
_HOUR_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}(?::[0-9]{2}){0,2}")
_MAX_YEAR_WORKERS = 20
_ARCHIVE_TIME_CHUNK = 144
_ARCHIVE_SPATIAL_CHUNKS = (128, 256)
_MEMORY_SAMPLE_SECONDS = 0.25


def _integer(value: object, name: str) -> int:
    """Return an integer that is not a boolean, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None


def _duration(value: object) -> int:
    """Return a window duration in hours, from 1 to 32767, or raise ValueError."""
    duration = _integer(value, "duration_h")
    if not 1 <= duration <= _MAX_DURATION_HOURS:
        raise ValueError(f"duration_h must lie in 1..{_MAX_DURATION_HOURS}; got {duration}.")
    return duration


def _calendar_year(stamp: np.datetime64) -> int:
    """Return the calendar year of a time."""
    return int(stamp.astype("datetime64[Y]").astype(np.int64)) + 1970


def _start(value: object, name: str) -> np.datetime64:
    """Return a window start as ``datetime64[s]``: a whole hour in the years 1000 through 9999."""
    if isinstance(value, str):
        try:
            stamp = parse_hour(value)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
    elif isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError(f"{name} must not be NaT.")
        stamp = value.astype("datetime64[s]")
        if stamp != value or int(stamp.astype(np.int64)) % 3600:
            raise ValueError(f"{name} must be a whole hour; got {value!r}.")
    else:
        raise ValueError(f"{name} must be a numpy.datetime64 or text such as '1979-02-01T00'; got {value!r}.")
    if not 1000 <= _calendar_year(stamp) <= 9999:
        raise ValueError(f"{name} {stamp} must lie in the years 1000 through 9999.")
    return stamp


def _starts(first_start: object, last_start: object) -> tuple[np.datetime64, np.datetime64]:
    """Return the first and last window starts of a scan after checking both and their order."""
    first, last = _start(first_start, "first_start"), _start(last_start, "last_start")
    if last < first:
        raise ValueError(f"last_start {last} precedes first_start {first}.")
    return first, last


def _stamp_range(first_start: object, last_start: object, duration_h: object) -> tuple[np.datetime64, np.datetime64]:
    """Return the first and last stamps that the windows from ``first_start`` through ``last_start`` read."""
    first, last = _starts(first_start, last_start)
    last_stamp = last + _duration(duration_h) * _HOUR
    if _calendar_year(last_stamp) > 9999:
        raise ValueError(f"The windows read stamps through {last_stamp}, after the year 9999.")
    return first + _HOUR, last_stamp


def parse_hour(text: str) -> np.datetime64:
    """Parse an hour written as text into a ``datetime64[s]`` value.

    Three forms are read, each with a four-digit year and two-digit fields:
    ``YYYY-MM-DDTHH``, ``YYYY-MM-DDTHH:MM``, and ``YYYY-MM-DDTHH:MM:SS``. The text must name a
    time on the proleptic Gregorian calendar whose minutes and seconds are zero; like every
    forcing timestamp it is naive UTC. A date alone, a space in place of ``T``, fractional
    seconds, and time zone designators are refused rather than interpreted.

    Parameters
    ----------
    text : str
        The hour, for example ``"1979-02-01T00"`` or ``"2024-12-31T23:00:00"``.

    Returns
    -------
    numpy.datetime64
        The hour as a ``datetime64[s]`` value.

    Raises
    ------
    ValueError
        If ``text`` is not a string in one of the three forms, is not a time on the calendar
        (for example ``"1981-02-29T00"`` or ``"1980-01-01T24"``), or is not a whole hour (for
        example ``"1980-01-01T00:30"``).
    """
    if not isinstance(text, str) or not _HOUR_TEXT.fullmatch(text):
        raise ValueError("An hour must be text written YYYY-MM-DDTHH, YYYY-MM-DDTHH:MM, or YYYY-MM-DDTHH:MM:SS; "
                         f"got {text!r}.")
    try:
        stamp = np.datetime64(text, "s")
    except ValueError:
        raise ValueError(f"{text!r} is not a time on the calendar.") from None
    if int(stamp.astype(np.int64)) % 3600:
        raise ValueError(f"{text!r} is not a whole hour.")
    return stamp


@dataclass(frozen=True)
class ScanYear:
    """The window starts of a scan that fall in one calendar year.

    A scan works through its window starts one calendar year at a time. The year's windows
    start at every hour from ``first_start`` through ``last_start``, so the first year of a
    scan can start after January 1 and its last year can end before December 31. The
    windows read the stamps from ``first_stamp`` through ``last_stamp(duration_h)``, and the
    last of those stamps lie in the next calendar year when the year's last windows run past
    its end. The starts are stored as ``datetime64[s]`` values.

    Parameters
    ----------
    year : int
        Calendar year of every window start; four digits.
    first_start : numpy.datetime64
        First window start, a whole hour in ``year``; text that ``parse_hour`` reads is
        accepted too.
    last_start : numpy.datetime64
        Last window start, a whole hour in ``year`` not before ``first_start``; text that
        ``parse_hour`` reads is accepted too.

    Raises
    ------
    ValueError
        If ``year`` is not a four-digit integer, a start is not a whole hour in ``year``, or
        ``last_start`` precedes ``first_start``.
    """

    year: int
    first_start: np.datetime64
    last_start: np.datetime64

    def __post_init__(self) -> None:
        """Validate the fields and store the starts as ``datetime64[s]`` values."""
        year = _integer(self.year, "year")
        if not 1000 <= year <= 9999:
            raise ValueError(f"year must have four digits; got {year}.")
        first, last = _starts(self.first_start, self.last_start)
        for name, stamp in (("first_start", first), ("last_start", last)):
            if _calendar_year(stamp) != year:
                raise ValueError(f"{name} {stamp} does not lie in {year}.")
        object.__setattr__(self, "year", year)
        object.__setattr__(self, "first_start", first)
        object.__setattr__(self, "last_start", last)

    @property
    def window_count(self) -> int:
        """Number of window starts, one per hour from ``first_start`` through ``last_start``."""
        return int((self.last_start - self.first_start) // _HOUR) + 1

    @property
    def first_stamp(self) -> np.datetime64:
        """First stamp the year's windows read, ``first_start + 1 h``."""
        return self.first_start + _HOUR

    def last_stamp(self, duration_h: int) -> np.datetime64:
        """Return the last stamp the year's windows read.

        Parameters
        ----------
        duration_h : int
            Window duration ``D`` in hours, from 1 to 32767.

        Returns
        -------
        numpy.datetime64
            ``last_start + D h`` as a ``datetime64[s]`` value.

        Raises
        ------
        ValueError
            If ``duration_h`` is not an integer from 1 to 32767.
        """
        return self.last_start + _duration(duration_h) * _HOUR


def scan_years(first_start: np.datetime64 | str, last_start: np.datetime64 | str) -> list[ScanYear]:
    """Split the window starts of a scan into calendar years.

    Parameters
    ----------
    first_start : numpy.datetime64 or str
        First window start of the scan: a whole hour in the years 1000 through 9999, as a
        ``datetime64`` value or as text that ``parse_hour`` reads.
    last_start : numpy.datetime64 or str
        Last window start of the scan, in the same forms, not before ``first_start``.

    Returns
    -------
    list of ScanYear
        One entry per calendar year from the year of ``first_start`` through the year of
        ``last_start``, in ascending order. The first year starts at ``first_start`` and every
        later year ``Y`` at ``Y-01-01T00``; the last year ends at ``last_start`` and every
        earlier year at ``Y-12-31T23``. Every window start of the scan lies in exactly one
        year.

    Raises
    ------
    ValueError
        If a start is not a whole hour in the years 1000 through 9999, or ``last_start``
        precedes ``first_start``.
    """
    first, last = _starts(first_start, last_start)
    years = []
    for year in range(_calendar_year(first), _calendar_year(last) + 1):
        opening = np.datetime64(f"{year:04d}-01-01T00", "s")
        closing = np.datetime64(f"{year:04d}-12-31T23", "s")
        years.append(ScanYear(year, max(first, opening), min(last, closing)))
    return years


def touched_store_years(first_start: np.datetime64 | str, last_start: np.datetime64 | str,
                        duration_h: int) -> list[int]:
    """Return the calendar years of the stamps that the windows of a scan read.

    The ``D``-hour windows that start at every hour from ``first_start`` through
    ``last_start`` read the stamps ``first_start + 1 h`` through ``last_start + D h``. The
    archive keeps one store per calendar year, holding the stamps of that year, so these
    years name the stores the windows read. They need not include the year of
    ``first_start``: a window that starts at ``Y-12-31T23`` reads its first stamp from the
    store of the year after ``Y``.

    Parameters
    ----------
    first_start : numpy.datetime64 or str
        First window start: a whole hour in the years 1000 through 9999, as a ``datetime64``
        value or as text that ``parse_hour`` reads.
    last_start : numpy.datetime64 or str
        Last window start, in the same forms, not before ``first_start``.
    duration_h : int
        Window duration ``D`` in hours, from 1 to 32767.

    Returns
    -------
    list of int
        Every calendar year from the year of ``first_start + 1 h`` through the year of
        ``last_start + D h``, in ascending order.

    Raises
    ------
    ValueError
        If a start is not a whole hour in the years 1000 through 9999, ``last_start``
        precedes ``first_start``, ``duration_h`` is not an integer from 1 to 32767, or the
        last stamp lies after the year 9999.
    """
    first_stamp, last_stamp = _stamp_range(first_start, last_start, duration_h)
    return list(range(_calendar_year(first_stamp), _calendar_year(last_stamp) + 1))


def scan_chunk_keys(cache: ChunkCache, window: DomainWindow, first_start: np.datetime64 | str,
                    last_start: np.datetime64 | str, duration_h: int) -> dict[int, list[str]]:
    """Return the keys of the precipitation chunks that the windows of a scan read, store by store.

    The windows that start at every hour from ``first_start`` through ``last_start`` read the
    stamps ``first_start + 1 h`` through ``last_start + D h`` inside the domain window. Every
    year that ``touched_store_years`` returns for them must be in the cache's store
    availability snapshot. A store the snapshot records as absent holds none of the stamps.
    For a present store, ``searchsorted`` on its cached time coordinate locates the stamps of
    the range, and every ``APCP_surface`` chunk that holds one of them inside the window is
    listed, whether it is cached, recorded absent, or still to be fetched. Only store
    metadata and coordinates are read, as ``StoreFetcher.ensure_metadata`` caches them: no
    precipitation chunk is read and the network is never used.

    Each store of the archive holds the stamps of its own calendar year, so a stamp can come
    only from the store of its year. The plan relies on that layout and refuses a store it
    reads whose time coordinate leaves the store's year.

    Parameters
    ----------
    cache : ChunkCache
        The cache holding the stores' metadata and coordinates.
    window : DomainWindow
        Latitude and longitude index window of the scan domain, for example the grid window
        of a scan geometry.
    first_start : numpy.datetime64 or str
        First window start: a whole hour in the years 1000 through 9999, as a ``datetime64``
        value or as text that ``parse_hour`` reads.
    last_start : numpy.datetime64 or str
        Last window start, in the same forms, not before ``first_start``.
    duration_h : int
        Window duration ``D`` in hours, from 1 to 32767.

    Returns
    -------
    dict of int to list of str
        Store year to the sorted keys of the chunks the windows read from that store, in
        ascending year order. Stores recorded absent, and present stores that hold none of
        the stamps, are left out, so an empty dictionary means that every stamp is unseen.

    Raises
    ------
    LookupError
        If a store year of the stamps is not in the availability snapshot. The message names
        every such year, and no store is read; probe the stores with
        ``StoreFetcher.probe_stores`` first.
    MissingChunkError
        If the ``.zmetadata`` object or a coordinate chunk of a present store in the range is
        neither cached nor recorded absent; ``StoreFetcher.ensure_metadata`` caches them.
    KeyError
        If a present store in the range has no ``APCP_surface``, ``latitude``,
        ``longitude``, or ``time`` array.
    ValueError
        If ``cache`` is not a ``ChunkCache``, ``window`` is not a ``DomainWindow``, a start or
        the duration is invalid as ``touched_store_years`` describes, or a present store in
        the range has cached ``.zmetadata`` that differs from the snapshot, malformed
        metadata or coordinates, a time coordinate that leaves its calendar year, or a
        precipitation array that the window does not fit inside.
    """
    if not isinstance(cache, ChunkCache):
        raise ValueError(f"cache must be a ChunkCache; got {type(cache).__name__}.")
    if not isinstance(window, DomainWindow):
        raise ValueError(f"window must be a DomainWindow; got {type(window).__name__}.")
    first_stamp, last_stamp = _stamp_range(first_start, last_start, duration_h)
    years = range(_calendar_year(first_stamp), _calendar_year(last_stamp) + 1)
    snapshot = cache.read_snapshot()
    unprobed = [year for year in years if year not in snapshot]
    if unprobed:
        raise LookupError(f"The store years {unprobed} are not in the store availability snapshot of the cache at "
                          f"{cache.root}; probe them with StoreFetcher.probe_stores first.")
    plan: dict[int, list[str]] = {}
    reference_coordinates = None
    for year in years:
        if snapshot[year] is None:
            continue
        coordinates = read_store_coordinates(cache, year)
        if reference_coordinates is not None:
            for axis_name in ("latitude", "longitude"):
                if not np.array_equal(getattr(coordinates, axis_name), getattr(reference_coordinates, axis_name)):
                    raise ValueError(f"The {axis_name} coordinates of the {year} store differ from the "
                                     f"{reference_coordinates.year} store; the scan grid must be identical.")
        else:
            reference_coordinates = coordinates
        time = coordinates.time
        if _calendar_year(time[0]) != year or _calendar_year(time[-1]) != year:
            raise ValueError(f"The time coordinate of the {year} store runs from {time[0]} through {time[-1]}, "
                             f"outside the calendar year {year}; a scan reads each stamp from the store of its year.")
        spec = coordinates.metadata.array(PRECIPITATION_VARIABLE)
        window.validate(spec)
        start = int(np.searchsorted(time, first_stamp, side="left"))
        stop = int(np.searchsorted(time, last_stamp, side="right"))
        if start < stop:
            plan[year] = sorted(chunk_keys(spec, [(start, stop), (window.lat_start, window.lat_stop),
                                                  (window.lon_start, window.lon_stop)]))
    return plan


def uncached_objects(cache: ChunkCache, year_keys: Mapping[int, Sequence[str]]) -> int:
    """Count the objects of a fetch plan that are neither cached nor recorded absent.

    An object is cached when ``ChunkCache.is_cached`` finds it in its store's manifest with a
    file of the recorded size, and recorded absent when ``ChunkCache.is_absent`` finds its key
    in the manifest's list of absent chunks; ``StoreFetcher.budget`` and
    ``StoreFetcher.fetch`` apply the same two tests. Each distinct store year and key counts
    once. When the count for the plan of ``scan_chunk_keys`` is zero, a scan reads every
    chunk it needs from the cache.

    Parameters
    ----------
    cache : ChunkCache
        The cache.
    year_keys : collections.abc.Mapping
        Store year to store-relative object keys, for example the result of
        ``scan_chunk_keys``.

    Returns
    -------
    int
        The number of distinct objects still to fetch; 0 when every object is cached or
        recorded absent.

    Raises
    ------
    ValueError
        If ``cache`` is not a ``ChunkCache``, ``year_keys`` is not a mapping, a store year is
        not a four-digit integer, the keys of a year are a single string, or a key is not a
        valid object key.
    """
    if not isinstance(cache, ChunkCache):
        raise ValueError(f"cache must be a ChunkCache; got {type(cache).__name__}.")
    if not isinstance(year_keys, Mapping):
        raise ValueError(f"year_keys must be a mapping of store years to keys; got {type(year_keys).__name__}.")
    pending: set[tuple[int, str]] = set()
    for year, keys in year_keys.items():
        number = _integer(year, "A store year")
        if not 1000 <= number <= 9999:
            raise ValueError(f"A store year must have four digits; got {number}.")
        if isinstance(keys, str):
            raise ValueError(f"The keys of the {number} store must be a collection of keys, not the single string "
                             f"{keys!r}.")
        for key in keys:
            if not cache.is_cached(number, key) and not cache.is_absent(number, key):
                pending.add((number, key))
    return len(pending)


class ScanGateError(RuntimeError):
    """Raised when an in-run gate of a year scan fails, so the year's rows are withheld.

    A year scan compares its FFT placement means with direct weighted sums before it returns:
    the FFT-versus-direct gate on the year's first window and the home identity gate on every
    window, for both kernels. The message names the year, the kernel, the gate, and the value
    that is not at most the gate's threshold.
    """


def _fft_sizes(geometry: ScanGeometry) -> tuple[tuple[int, int], tuple[int, int], bool]:
    """Return a geometry's binary and area-fraction FFT sizes and whether both kernels share one field transform."""
    grid = geometry.grid.shape
    pad = fft_pad_shape(grid, [geometry.binary.shape])
    if fft_pad_shape(grid, [geometry.binary.shape, geometry.fraction.shape]) == pad:
        return pad, pad, True
    return pad, fft_pad_shape(grid, [geometry.fraction.shape]), False


@dataclass(frozen=True, eq=False)
class ScanSpectra:
    """The kernel spectra that every year scan of one scan geometry shares.

    ``binary`` is the spectrum of the ``stormhub-binary`` kernel at that kernel's own FFT
    size, ``fft_pad_shape(grid_shape, [binary_shape])``, the size of the reference surfaces.
    When the ``area-fraction`` kernel fits that size, ``fraction`` is built at the same size
    and ``shared`` is True, so each batch of window fields is transformed once for both
    kernels. Otherwise ``fraction`` has the area-fraction kernel's own FFT size, ``shared`` is False,
    and each batch is transformed once per kernel. The binary size is never enlarged to fit
    the area-fraction kernel, because the surfaces' bits depend on the FFT size. Spectra are
    read-only, so concurrent year scans can share them.

    Parameters
    ----------
    binary : stochastics.gridded.placement.KernelSpectrum
        Spectrum of the ``stormhub-binary`` kernel.
    fraction : stochastics.gridded.placement.KernelSpectrum
        Spectrum of the ``area-fraction`` kernel, built for the same grid.
    shared : bool
        True exactly when the two spectra have one FFT size.

    Raises
    ------
    ValueError
        If ``binary`` or ``fraction`` is not a ``KernelSpectrum``, the two were built for
        different grids, or ``shared`` is not a bool that is True exactly when their FFT sizes
        agree.
    """

    binary: KernelSpectrum
    fraction: KernelSpectrum
    shared: bool

    def __post_init__(self) -> None:
        """Validate the spectra and the sharing flag."""
        for name in ("binary", "fraction"):
            if not isinstance(getattr(self, name), KernelSpectrum):
                raise ValueError(f"{name} must be a KernelSpectrum; got {type(getattr(self, name)).__name__}.")
        if self.binary.grid_shape != self.fraction.grid_shape:
            raise ValueError(f"The binary spectrum was built for the grid {self.binary.grid_shape} and the area-fraction "
                             f"spectrum for the grid {self.fraction.grid_shape}; both must be built for one grid.")
        if not isinstance(self.shared, bool):
            raise ValueError(f"shared must be a bool; got {self.shared!r}.")
        if self.shared != (self.binary.pad == self.fraction.pad):
            relation = "differs from" if self.shared else "equals"
            raise ValueError(f"shared is {self.shared}, but the FFT size {self.binary.pad} of the binary spectrum "
                             f"{relation} the FFT size {self.fraction.pad} of the area-fraction spectrum.")

    @classmethod
    def for_geometry(cls, geometry: ScanGeometry) -> ScanSpectra:
        """Build the kernel spectra of a scan geometry.

        Parameters
        ----------
        geometry : ScanGeometry
            The scan geometry.

        Returns
        -------
        ScanSpectra
            The ``stormhub-binary`` spectrum at ``fft_pad_shape(grid_shape, [binary_shape])``,
            and the ``area-fraction`` spectrum at the same size when
            ``fft_pad_shape(grid_shape, [binary_shape, engine_shape])`` equals it, or else at
            ``fft_pad_shape(grid_shape, [engine_shape])``.

        Raises
        ------
        ValueError
            If ``geometry`` is not a ``ScanGeometry``.
        """
        if not isinstance(geometry, ScanGeometry):
            raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
        binary_pad, fraction_pad, shared = _fft_sizes(geometry)
        grid = geometry.grid.shape
        return cls(binary=kernel_spectrum(geometry.binary.mask, grid, binary_pad),
                   fraction=kernel_spectrum(geometry.fraction.weights, grid, fraction_pad), shared=shared)


def numeric_environment() -> dict[str, str]:
    """Return the versions of the libraries that decide the bits of scan results.

    Candidate rows depend on FFT round-off, which decides exact ties between placements and
    between windows, so they reproduce bit for bit only under the same NumPy and SciPy
    releases. Year summaries record this mapping beside the rows they describe.

    Returns
    -------
    dict of str to str
        ``numpy``, ``pyarrow``, ``stochastics``, ``python``, and ``scipy``, each mapped to
        the running version; ``python`` is ``platform.python_version()``.
    """
    return {"numpy": np.__version__, "pyarrow": pa.__version__, "stochastics": stochastics.__version__,
            "python": platform.python_version(), "scipy": scipy.__version__}


def _convention(decode: object) -> DecodeConvention:
    """Return a decode convention given as a member or as its token."""
    if isinstance(decode, DecodeConvention):
        return decode
    if isinstance(decode, str):
        return DecodeConvention.from_token(decode)
    raise ValueError(f"decode must be a DecodeConvention or its token; got {decode!r}.")


def _positive(value: object, name: str) -> int:
    """Return a positive integer that is not a boolean, or raise ValueError naming it."""
    number = _integer(value, name)
    if number < 1:
        raise ValueError(f"{name} must be a positive integer; got {number}.")
    return number


def _check_spectra(spectra: ScanSpectra, geometry: ScanGeometry) -> None:
    """Raise ValueError unless the spectra are those that ``ScanSpectra.for_geometry`` builds for the geometry."""
    binary_pad, fraction_pad, shared = _fft_sizes(geometry)
    if not (spectra.binary.grid_shape == geometry.grid.shape and spectra.shared == shared
            and (spectra.binary.pad, spectra.fraction.pad) == (binary_pad, fraction_pad)
            and np.array_equal(spectra.binary.kernel, geometry.binary.mask)
            and np.array_equal(spectra.fraction.kernel, geometry.fraction.weights)):
        raise ValueError("spectra were not built for this geometry; build them with "
                         "ScanSpectra.for_geometry(geometry).")


def _gate(year: int, kernel: str, gate: str, value: float, threshold: float) -> float:
    """Return a gate value that is at most its threshold, or raise ScanGateError naming the year, kernel, and gate."""
    if not value <= threshold:
        raise ScanGateError(f"The {gate} of the {kernel} kernel for {year} is {value!r}; it must be at most "
                            f"{threshold!r}. FFT placement means disagree with direct weighted sums, so the year's "
                            "rows are withheld.")
    return value


def _divided_surface(surface: np.ndarray, spectrum: KernelSpectrum) -> np.ndarray:
    """Return one window's placement means from its undivided surface at the FFT size: cropped, then divided."""
    return surface[: spectrum.out_shape[0], : spectrum.out_shape[1]] / spectrum.weight_sum


_ACTIVE_SCANS = [0]
_ACTIVE_LOCK = threading.Lock()


def _fft_threads() -> int:
    """Share the cores between the year scans ``run_scan`` is running: each gets ``cpu_count // active`` FFT threads.

    Read at every batch, so the last years of a scan, when fewer years remain than workers, use the
    cores the finished years released. The surfaces never depend on the thread count.
    """
    with _ACTIVE_LOCK:
        active = max(1, _ACTIVE_SCANS[0])
    return max(1, (os.cpu_count() or 1) // active)


def scan_year(cache: ChunkCache, geometry: ScanGeometry, spectra: ScanSpectra, year: ScanYear, duration_h: int, *,
              decode: DecodeConvention | str = DecodeConvention.LEGACY_FLOAT32, batch_size: int = DEFAULT_BATCH_SIZE,
              probe_placements: int = 512) -> tuple[pa.Table, dict[str, Any]]:
    """Scan the window starts of one calendar year and return the year's candidate rows and summary.

    The ``D``-hour windows that start at every hour from ``year.first_start`` through
    ``year.last_start`` read the stamps ``year.first_stamp`` through
    ``year.last_stamp(duration_h)``. One ``StampReader`` over the grid window of the geometry
    reads those stamps in order, and each complete window becomes a field of the window sums
    that ``WindowAccumulator`` computes, in millimetres under ``decode``; under
    ``legacy-float32`` the sums are kept as exact float64 unit sums, which read out
    identically. The fields are scored in batches of ``batch_size`` windows, the last batch
    holding the year's remaining windows. Both kernels are correlated with each batch, from
    one field transform when ``spectra.shared`` is True, in preallocated buffers. The scores
    follow a fixed order of operations, so they are reproducible bit for bit: the ``stormhub-binary``
    surfaces divided by the kernel's cell count and scored on the ``full`` lattice, then
    scored again, already divided, on the ``stride-4`` lattice with a weight of 1.0, and the
    ``area-fraction`` surfaces divided by the kernel's weight sum and scored on the
    ``full`` lattice, as ``correlate_with_kernels`` and ``score_surfaces`` compute them. A
    best placement is the first maximum in row-major order among the valid placements.

    Two in-run gates check the rows before they are returned. Right after the first batch,
    the FFT-versus-direct gate compares each kernel's surface of the year's first window with
    direct weighted sums at about ``probe_placements`` valid placements. After the last
    window, the home identity gate compares every home mean of the year, for each kernel, with
    the direct weighted mean over the kernel's cells at its home placement. A gate passes when
    its largest relative difference is at most ``FFT_DIRECT_GATE`` or ``HOME_IDENTITY_GATE``.

    The year's missing and partial stamp counts attribute stamp ``tau`` to the calendar year
    of ``tau - 1 h``, the hour whose precipitation it holds: of the stamps the windows read,
    those through ``(Y+1)-01-01T00`` count toward the year ``Y``, and the later stamps that
    the year's last windows read count toward the next year.

    Parameters
    ----------
    cache : ChunkCache
        The cache holding every chunk the stamps need, cached or recorded absent.
    geometry : ScanGeometry
        The scan geometry.
    spectra : ScanSpectra
        The kernel spectra of ``geometry``, from ``ScanSpectra.for_geometry``.
    year : ScanYear
        The calendar year's window starts.
    duration_h : int
        Window duration ``D`` in hours, from 1 to 32767.
    decode : DecodeConvention or str, default DecodeConvention.LEGACY_FLOAT32
        Decode convention of the window sums, or its token.
    batch_size : int, default 24
        Number of window fields scored together; positive. The rows do not depend on it, and
        memory grows with it.
    probe_placements : int, default 512
        Approximate number of valid placements the FFT-versus-direct gate checks per kernel;
        positive.

    Returns
    -------
    table : pyarrow.Table
        One row per window start with schema ``CANDIDATE_SCHEMA``: the start, the duration,
        the window's missing and partial stamp counts, the home means and the best means and
        placements of both kernels (the binary kernel on both lattices), and the geometry's
        valid placement counts.
    summary : dict
        ``n_missing_stamps`` and ``n_partial_stamps``, the year's stamp counts;
        ``fft_direct_gate_binary``, ``fft_direct_gate_fraction``, ``home_identity_gate_binary``,
        and ``home_identity_gate_fraction``, the gate values, with ``fft_direct_gate`` and
        ``home_identity_gate`` the larger value of the two kernels; ``input_entries``, the
        sorted input entry lines of every cache object read, and ``inputs_fingerprint``, their
        fingerprint; and ``environment``, the result of ``numeric_environment()``. The table
        and the summary can be passed to ``write_year_checkpoint`` as they are.

    Raises
    ------
    ValueError
        If an argument has the wrong type, ``spectra`` was not built for ``geometry``,
        ``duration_h``, ``batch_size``, or ``probe_placements`` is out of range, ``decode``
        names no convention, or a store cannot be read as ``StampReader`` describes.
    LookupError
        If a store year of the stamps is not in the cache's store availability snapshot; the
        message names every such year.
    MissingChunkError
        If an object that a stamp needs is neither cached nor recorded absent.
    KeyError
        If a present store has no ``APCP_surface`` or ``time`` array.
    ScanGateError
        If an in-run gate fails; no rows are returned.
    """
    if not isinstance(cache, ChunkCache):
        raise ValueError(f"cache must be a ChunkCache; got {type(cache).__name__}.")
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    if not isinstance(spectra, ScanSpectra):
        raise ValueError(f"spectra must be a ScanSpectra; got {type(spectra).__name__}.")
    _check_spectra(spectra, geometry)
    if not isinstance(year, ScanYear):
        raise ValueError(f"year must be a ScanYear; got {type(year).__name__}.")
    duration = _duration(duration_h)
    convention = _convention(decode)
    batch_limit = _positive(batch_size, "batch_size")
    probes = _positive(probe_placements, "probe_placements")
    snapshot = cache.read_snapshot()
    unprobed = [store for store in touched_store_years(year.first_start, year.last_start, duration)
                if store not in snapshot]
    if unprobed:
        raise LookupError(f"The store years {unprobed} are not in the store availability snapshot of the cache at "
                          f"{cache.root}; probe them with StoreFetcher.probe_stores first.")
    binary, fraction = geometry.binary, geometry.fraction
    binary_cells = (slice(binary.row0, binary.row0 + binary.shape[0]),
                    slice(binary.col0, binary.col0 + binary.shape[1]))
    fraction_cells = (slice(fraction.row0, fraction.row0 + fraction.shape[0]),
                    slice(fraction.col0, fraction.col0 + fraction.shape[1]))
    count = year.window_count
    columns: dict[str, np.ndarray] = {
        "window_start": year.first_start + np.arange(count) * _HOUR,
        "duration_h": np.full(count, duration, dtype=np.int16),
        "n_missing_stamps": np.empty(count, dtype=np.int16),
        "n_partial_stamps": np.empty(count, dtype=np.int16),
    }
    for suffix in ("binary", "binary_s4", "fraction"):
        if suffix != "binary_s4":
            columns[f"home_mean_{suffix}_mm"] = np.empty(count)
        columns[f"best_mean_{suffix}_mm"] = np.empty(count)
        columns[f"best_row_{suffix}"] = np.empty(count, dtype=np.int32)
        columns[f"best_col_{suffix}"] = np.empty(count, dtype=np.int32)
    columns["n_valid_binary"] = np.full(count, binary.n_valid_full, dtype=np.int32)
    columns["n_valid_binary_s4"] = np.full(count, binary.n_valid_stride4, dtype=np.int32)
    columns["n_valid_fraction"] = np.full(count, fraction.n_valid_full, dtype=np.int32)
    direct_binary, direct_fraction = np.empty(count), np.empty(count)
    reader = StampReader(cache, geometry.grid.window,
                         years=touched_store_years(year.first_start, year.last_start, duration))
    accumulator = _window_accumulator(duration, geometry.valid_cells, convention)
    batch = min(batch_limit, count)
    workspace = _CorrelationWorkspace([spectra.binary, spectra.fraction], batch, threads=_fft_threads)
    fields = workspace.fields
    scorers = (
        ("binary", _PlacementScorer(binary.valid_full, binary.home, spectra.binary.weight_sum, spectra.binary.pad,
                                    batch)),
        ("binary_s4", _PlacementScorer(binary.valid_stride4, binary.home, spectra.binary.weight_sum,
                                       spectra.binary.pad, batch)),
        ("fraction", _PlacementScorer(fraction.valid_full, fraction.home, spectra.fraction.weight_sum, spectra.fraction.pad,
                                    batch)),
    )
    fft_binary = fft_fraction = -1.0
    missing_stamps = partial_stamps = produced = batched = 0
    stamp, last_stamp = year.first_stamp, year.last_stamp(duration)
    while stamp <= last_stamp:
        stamp_class = accumulator.push(reader.frame(stamp))
        if _calendar_year(stamp - _HOUR) == year.year:
            missing_stamps += int(stamp_class is StampClass.MISSING)
            partial_stamps += int(stamp_class is StampClass.PARTIAL)
        stamp = stamp + _HOUR
        if not accumulator.ready:
            continue
        field = accumulator.window_millimetres(convention, out=fields[batched])
        columns["n_missing_stamps"][produced] = accumulator.missing_stamps
        columns["n_partial_stamps"][produced] = accumulator.partial_stamps
        direct_binary[produced] = float(field[binary_cells][binary.mask].sum()) / spectra.binary.weight_sum
        direct_fraction[produced] = float(np.sum(field[fraction_cells] * fraction.weights)) / spectra.fraction.weight_sum
        produced += 1
        batched += 1
        if batched < batch and produced < count:
            continue
        binary_surfaces, fraction_surfaces = workspace.correlate(batched)
        span = slice(produced - batched, produced)
        for suffix, scorer in scorers:
            scores = scorer.score(fraction_surfaces if suffix == "fraction" else binary_surfaces)
            if suffix != "binary_s4":
                columns[f"home_mean_{suffix}_mm"][span] = scores.home_value
            columns[f"best_mean_{suffix}_mm"][span] = scores.best_value
            columns[f"best_row_{suffix}"][span] = scores.best_row
            columns[f"best_col_{suffix}"][span] = scores.best_col
        if produced == batched:
            fft_binary = _gate(year.year, "stormhub-binary", "fft_direct_gate",
                               fft_direct_gate(fields[0], binary.mask, _divided_surface(binary_surfaces[0], spectra.binary),
                                               binary.valid_full, spectra.binary.weight_sum, probes), FFT_DIRECT_GATE)
            fft_fraction = _gate(year.year, "area-fraction", "fft_direct_gate",
                               fft_direct_gate(fields[0], fraction.weights, _divided_surface(fraction_surfaces[0], spectra.fraction),
                                               fraction.valid_full, spectra.fraction.weight_sum, probes), FFT_DIRECT_GATE)
        batched = 0
    home_binary = _gate(year.year, "stormhub-binary", "home_identity_gate",
                        home_identity_gate(direct_binary, columns["home_mean_binary_mm"]), HOME_IDENTITY_GATE)
    home_fraction = _gate(year.year, "area-fraction", "home_identity_gate",
                        home_identity_gate(direct_fraction, columns["home_mean_fraction_mm"]), HOME_IDENTITY_GATE)
    table = candidate_table(columns)
    entries = reader.input_entries()
    summary: dict[str, Any] = {
        "n_missing_stamps": missing_stamps,
        "n_partial_stamps": partial_stamps,
        "fft_direct_gate": max(fft_binary, fft_fraction),
        "home_identity_gate": max(home_binary, home_fraction),
        "fft_direct_gate_binary": fft_binary,
        "fft_direct_gate_fraction": fft_fraction,
        "home_identity_gate_binary": home_binary,
        "home_identity_gate_fraction": home_fraction,
        "input_entries": input_entry_lines(entries),
        "inputs_fingerprint": inputs_fingerprint(entries),
        "environment": numeric_environment(),
    }
    return table, summary


@dataclass(frozen=True)
class ScanResult:
    """What a completed scan wrote and how the run went.

    The candidate files and the inputs fingerprint are contract artifacts and do not depend on
    how the scan ran. The years computed and reused, the number of year workers, the wall time,
    and the peak memory describe one run only and are never written into an artifact.

    Parameters
    ----------
    scan_id : str
        Scan identifier, which names the work directory.
    work_dir : pathlib.Path
        The work directory, ``<work_root>/<scan_id>``.
    candidates_parquet : pathlib.Path
        The combined candidate table.
    candidates_csv : pathlib.Path
        The CSV twin of the combined candidate table.
    inputs_fingerprint : str
        Fingerprint of every cache object that the scan's years read.
    years_computed : tuple of int
        Calendar years that this run scanned, in ascending order.
    years_reused : tuple of int
        Calendar years whose complete checkpoints this run reused, in ascending order.
    fft_direct_gate : float
        Largest FFT-versus-direct gate value over every year and both kernels.
    home_identity_gate : float
        Largest home identity gate value over every year and both kernels.
    year_workers : int
        Number of year worker threads that the run allowed.
    elapsed_seconds : float
        Wall time of the run, in seconds.
    peak_rss_bytes : int
        Peak resident memory of the process during the run, in bytes.
    """

    scan_id: str
    work_dir: Path
    candidates_parquet: Path
    candidates_csv: Path
    inputs_fingerprint: str
    years_computed: tuple[int, ...]
    years_reused: tuple[int, ...]
    fft_direct_gate: float
    home_identity_gate: float
    year_workers: int
    elapsed_seconds: float
    peak_rss_bytes: int


def default_work_root(cache: ChunkCache) -> Path:
    """Return the default work root of the scans that read a cache.

    Parameters
    ----------
    cache : ChunkCache
        The cache that the scans read.

    Returns
    -------
    pathlib.Path
        ``<cache root>/work``. A scan keeps its checkpoints and candidate tables in the work
        directory ``<work root>/<scan id>``.

    Raises
    ------
    ValueError
        If ``cache`` is not a ``ChunkCache``.
    """
    if not isinstance(cache, ChunkCache):
        raise ValueError(f"cache must be a ChunkCache; got {type(cache).__name__}.")
    return cache.root / "work"


def candidates_paths(work_dir: str | os.PathLike[str], geometry_name: str, duration_h: int) -> tuple[Path, Path]:
    """Return the paths of a scan's combined candidate table and its CSV twin.

    Parameters
    ----------
    work_dir : str or os.PathLike
        The scan's work directory.
    geometry_name : str
        Name of the scan geometry, for example ``"duwamish"`` for a geometry stored as
        ``duwamish.geometry``.
    duration_h : int
        Window duration in hours, from 1 to 32767.

    Returns
    -------
    parquet : pathlib.Path
        ``<work_dir>/<geometry_name>.<duration_h>h.candidates.parquet``.
    csv : pathlib.Path
        ``<work_dir>/<geometry_name>.<duration_h>h.candidates.csv``.

    Raises
    ------
    ValueError
        If ``work_dir`` is not a path, ``geometry_name`` is not a non-empty file name free of
        path separators, or ``duration_h`` is not an integer from 1 to 32767.
    """
    if not isinstance(work_dir, (str, os.PathLike)):
        raise ValueError(f"work_dir must be a path; got {work_dir!r}.")
    if (not isinstance(geometry_name, str) or geometry_name in ("", ".", "..") or "/" in geometry_name
            or "\\" in geometry_name):
        raise ValueError(f"geometry_name must be a non-empty file name without path separators; "
                         f"got {geometry_name!r}.")
    stem = f"{geometry_name}.{_duration(duration_h)}h.candidates"
    directory = Path(work_dir)
    return directory / f"{stem}.parquet", directory / f"{stem}.csv"


def scan_memory_estimate(geometry: ScanGeometry, duration_h: int, batch_size: int = DEFAULT_BATCH_SIZE) -> int:
    """Estimate the memory that one year worker of a scan holds at once, in bytes.

    For a grid of ``H`` by ``W`` cells, a duration ``D``, and a batch size ``B``, the estimate
    is the sum of

    - the window accumulator's buffers and running sums, at most ``D * H * W * 5 + H * W * 19``;
    - the stamp reader's two cached blocks of the archive's 144-stamp time chunks and the block
      it is assembling, ``3 * 144 * H * W * 2``, and its buffer of one decompressed chunk of
      144 by 128 by 256 values, ``144 * 128 * 256 * 2``;
    - for each FFT size ``R`` by ``C`` of the kernels, one size when they share it and two
      otherwise: the zero-padded fields, ``B * R * C * 8``; the field spectrum,
      ``B * R * (C // 2 + 1) * 16``, twice when two kernels share the size; and the
      surfaces of each kernel of that size, ``B * R * C * 8``;
    - the scoring buffers, ``B * V * 8``, where ``V`` adds the binary kernel's valid
      placements on both lattices to the area-fraction kernel's.

    Arrays that every worker shares, such as the kernel spectra, and the year's per-window
    results are not counted.

    Parameters
    ----------
    geometry : ScanGeometry
        The scan geometry.
    duration_h : int
        Window duration ``D`` in hours, from 1 to 32767.
    batch_size : int, default 24
        Number of window fields scored together; positive.

    Returns
    -------
    int
        The estimate in bytes.

    Raises
    ------
    ValueError
        If ``geometry`` is not a ``ScanGeometry``, or ``duration_h`` or ``batch_size`` is not
        an integer in range.
    """
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    duration = _duration(duration_h)
    batch = _positive(batch_size, "batch_size")
    rows, columns = geometry.grid.shape
    cells = rows * columns
    binary_pad, fraction_pad, shared = _fft_sizes(geometry)
    sizes = [(binary_pad, 2)] if shared else [(binary_pad, 1), (fraction_pad, 1)]
    transforms = sum((1 + kernels) * batch * pad_rows * pad_columns * 8
                     + min(kernels, 2) * batch * pad_rows * (pad_columns // 2 + 1) * 16
                     for (pad_rows, pad_columns), kernels in sizes)
    valid = geometry.binary.n_valid_full + geometry.binary.n_valid_stride4 + geometry.fraction.n_valid_full
    chunk_rows, chunk_columns = _ARCHIVE_SPATIAL_CHUNKS
    return (duration * cells * 5 + cells * 19 + 3 * _ARCHIVE_TIME_CHUNK * cells * 2
            + _ARCHIVE_TIME_CHUNK * chunk_rows * chunk_columns * 2 + transforms + batch * valid * 8)


def default_year_workers(geometry: ScanGeometry, duration_h: int, batch_size: int = DEFAULT_BATCH_SIZE, *,
                         available_bytes: int | None = None, cpu_count: int | None = None) -> int:
    """Return the default number of year workers of a scan.

    The number is ``max(1, min(20, cpu_count, floor(0.5 * available_bytes / estimate)))``,
    where ``estimate`` is ``scan_memory_estimate(geometry, duration_h, batch_size)``: at most
    twenty workers, beyond which concurrent year scans gain little throughput because memory
    bandwidth limits the transforms, at most one per logical processor, and only as many as
    fit in half of the available memory.

    Parameters
    ----------
    geometry : ScanGeometry
        The scan geometry.
    duration_h : int
        Window duration in hours, from 1 to 32767.
    batch_size : int, default 24
        Number of window fields scored together; positive.
    available_bytes : int, optional
        Memory available to the scan, in bytes; not negative. By default the memory available
        now, ``psutil.virtual_memory().available``.
    cpu_count : int, optional
        Number of logical processors; positive. By default ``os.cpu_count()``, or 1 when that
        is unknown.

    Returns
    -------
    int
        The number of year workers, from 1 to 20.

    Raises
    ------
    ValueError
        If ``geometry``, ``duration_h``, or ``batch_size`` is invalid as
        ``scan_memory_estimate`` describes, ``available_bytes`` is not a non-negative integer,
        or ``cpu_count`` is not a positive integer.
    """
    estimate = scan_memory_estimate(geometry, duration_h, batch_size)
    if available_bytes is None:
        available = int(psutil.virtual_memory().available)
    else:
        available = _integer(available_bytes, "available_bytes")
        if available < 0:
            raise ValueError(f"available_bytes must not be negative; got {available}.")
    processors = (os.cpu_count() or 1) if cpu_count is None else _positive(cpu_count, "cpu_count")
    return max(1, min(_MAX_YEAR_WORKERS, processors, available // (2 * estimate)))


class _PeakMemory:
    """Track the peak resident memory of this process with a background sampling thread."""

    def __init__(self) -> None:
        self._process = psutil.Process()
        self._peak = int(self._process.memory_info().rss)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, name="stochastics-scan-memory", daemon=True)

    def _sample(self) -> None:
        """Record the resident set size at every sampling interval until stopped."""
        while not self._stop.wait(_MEMORY_SAMPLE_SECONDS):
            self._peak = max(self._peak, int(self._process.memory_info().rss))

    def __enter__(self) -> _PeakMemory:
        self._thread.start()
        return self

    def __exit__(self, *exception: object) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def peak_bytes(self) -> int:
        """Largest resident set size seen, or the peak working set on Windows when that is larger."""
        memory = self._process.memory_info()
        return max(self._peak, int(memory.rss), int(getattr(memory, "peak_wset", 0)))


def _scan_and_checkpoint(cache: ChunkCache, geometry: ScanGeometry, spectra: ScanSpectra, year: ScanYear,
                         duration: int, convention: DecodeConvention, batch_size: int, work_dir: Path) -> None:
    """Scan one calendar year and write its checkpoint; a failed gate raises before anything is written."""
    with _ACTIVE_LOCK:
        _ACTIVE_SCANS[0] += 1
    try:
        table, summary = scan_year(cache, geometry, spectra, year, duration, decode=convention, batch_size=batch_size)
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_SCANS[0] -= 1
    write_year_checkpoint(work_dir, year.year, table, summary)


def _check_reusable(cache: ChunkCache, work_dir: Path, year: int, environment: Mapping[str, str],
                    present: Mapping[int, str]) -> None:
    """Raise ValueError unless a complete year records this process's NumPy and SciPy versions and inputs the cache holds.

    ``present`` maps each touched store year that the availability snapshot records present
    to its ``zmetadata_sha256``. The year's input entries must name exactly those stores,
    and every entry must match the cache's manifests; no object is read.
    """
    _, summary = load_year_checkpoint(work_dir, year)
    recorded = summary.get("environment")
    if not (isinstance(recorded, dict) and all(recorded.get(name) == environment[name] for name in ("numpy", "scipy"))):
        described = ("records no numerical environment" if not isinstance(recorded, dict) else
                     f"was computed with NumPy {recorded.get('numpy')} and SciPy {recorded.get('scipy')}")
        raise ValueError(f"The {year} checkpoint in {work_dir} {described}, but this process runs NumPy "
                         f"{environment['numpy']} and SciPy {environment['scipy']}. Candidate rows depend on those "
                         "versions, so checkpoints of another numerical environment are never reused: pass another "
                         f"work_root to scan in this environment, or remove {work_dir} to scan again.")
    path = work_dir / "years" / f"{year:04d}.json"
    try:
        entries = _checked_entries(summary.get("input_entries"), summary.get("inputs_fingerprint"))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    problem = _store_metadata_mismatch(entries, present) or _input_entry_mismatch(cache, entries)
    if problem is not None:
        raise ValueError(f"The {year} checkpoint in {work_dir} no longer describes the cache: {problem}. A year is "
                         "reused only while the cache holds what it read, so that the candidate table and its inputs "
                         f"fingerprint equal those of an uninterrupted scan: remove {path} to scan {year} again, or pass "
                         "another work_root.")


def run_scan(cache: ChunkCache, geometry: ScanGeometry, geometry_name: str, first_start: np.datetime64 | str,
             last_start: np.datetime64 | str, duration_h: int, *,
             decode: DecodeConvention | str = DecodeConvention.LEGACY_FLOAT32,
             work_root: str | os.PathLike[str] | None = None, year_workers: int | None = None,
             batch_size: int = DEFAULT_BATCH_SIZE, progress: Callable[[int, int, int], None] | None = None,
             ) -> ScanResult:
    """Scan every window start from a first start through a last start and write the combined candidate table.

    A scan lives in the work directory ``<work_root>/<scan_id>``, where ``scan_id`` hashes the
    geometry fingerprint, the decode token, the duration, and both starts, so scans with other
    inputs never share a directory. Before any year is scanned, every store year of the
    stamps must be in the cache's store availability snapshot and every precipitation chunk
    that the windows read must be cached or recorded absent, as ``scan_chunk_keys`` and
    ``uncached_objects`` determine; nothing is written otherwise.

    The window starts are split into calendar years. A year whose checkpoint is complete is
    reused only when its summary records the NumPy and SciPy versions of this process, since
    candidate rows depend on them, and only while the cache holds what the year read: each of
    its input entry lines must name an object that the store's manifest records with that
    SHA-256, or a chunk that it records absent, and the stores whose consolidated metadata the
    year read must be exactly the present stores of that year's stamp range,
    with the same ``.zmetadata`` digests. These checks read manifests and the snapshot, never
    an object. The other years run on up to ``year_workers`` threads that
    share one ``ScanSpectra``: each calls ``scan_year``, whose in-run gates pass before
    ``write_year_checkpoint`` writes the year. When a year fails, the years not yet started
    are cancelled, the years already running finish and keep their checkpoints, and the first
    error is raised; a later call resumes with the incomplete years. Once every year is
    complete, the years are combined into one table, the inputs fingerprint is computed over
    every year's input entry lines, and the table is written as Parquet and CSV at the paths
    that ``candidates_paths`` names, with the contract's candidate metadata. The files are
    identical whatever the number of year workers, the batch size, or the resume history.

    While the scan runs, a background thread samples the resident memory of the process every
    0.25 s. The reported peak is the largest sample or, on Windows, the peak working set of
    the process when that is larger.

    Parameters
    ----------
    cache : ChunkCache
        The cache holding every object that the scan reads.
    geometry : ScanGeometry
        The scan geometry.
    geometry_name : str
        Name of the scan geometry, used in the candidate file names, for example
        ``"duwamish"``.
    first_start : numpy.datetime64 or str
        First window start: a whole hour in the years 1000 through 9999, as a ``datetime64``
        value or as text that ``parse_hour`` reads.
    last_start : numpy.datetime64 or str
        Last window start, in the same forms, not before ``first_start``.
    duration_h : int
        Window duration ``D`` in hours, from 1 to 32767.
    decode : DecodeConvention or str, default DecodeConvention.LEGACY_FLOAT32
        Decode convention of the window sums, or its token.
    work_root : str or os.PathLike, optional
        Directory holding the work directories of scans; ``default_work_root(cache)`` when
        omitted.
    year_workers : int, optional
        Number of year worker threads; positive. ``default_year_workers`` decides when it is
        omitted.
    batch_size : int, default 24
        Number of window fields scored together; positive.
    progress : callable, optional
        Called as ``progress(done, total, year)`` in the calling thread after each year that
        this run scans, where ``done`` counts the reused years and the years scanned so far and
        ``total`` is the number of calendar years.

    Returns
    -------
    ScanResult
        The scan identifier, work directory, candidate file paths, inputs fingerprint, years
        computed and reused, largest gate values, and the run's year workers, wall time, and
        peak memory.

    Raises
    ------
    ValueError
        If an argument is invalid, chunks that the scan reads are neither cached nor recorded
        absent (the message gives their number), a complete year records other NumPy or SciPy
        versions or none, or inputs that the cache's manifests or availability snapshot no
        longer hold (the message names the year and ``work_root``), or a store or checkpoint
        cannot be read.
    LookupError
        If a store year of the stamps is not in the cache's store availability snapshot.
    MissingChunkError
        If the metadata or coordinates of a store that the scan reads are not cached.
    ScanGateError
        If a year fails an in-run gate; that year has no checkpoint.
    OSError
        If a checkpoint or candidate file cannot be written.
    """
    if not isinstance(cache, ChunkCache):
        raise ValueError(f"cache must be a ChunkCache; got {type(cache).__name__}.")
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    first, last = _starts(first_start, last_start)
    duration = _duration(duration_h)
    convention = _convention(decode)
    batch = _positive(batch_size, "batch_size")
    if work_root is not None and not isinstance(work_root, (str, os.PathLike)):
        raise ValueError(f"work_root must be a path or None; got {work_root!r}.")
    if progress is not None and not callable(progress):
        raise ValueError(f"progress must be callable or None; got {progress!r}.")
    workers = (default_year_workers(geometry, duration, batch) if year_workers is None
               else _positive(year_workers, "year_workers"))
    geometry_fingerprint = geometry.fingerprint
    identifier = scan_id(geometry_fingerprint, convention, duration, first, last)
    work_dir = (default_work_root(cache) if work_root is None else Path(work_root)) / identifier
    parquet_path, csv_path = candidates_paths(work_dir, geometry_name, duration)
    started = time.perf_counter()
    with _PeakMemory() as memory:
        missing = uncached_objects(cache, scan_chunk_keys(cache, geometry.grid.window, first, last, duration))
        if missing:
            raise ValueError(f"{missing} chunk objects that the scan reads are neither cached nor recorded absent; "
                             "fetch them first with StoreFetcher.fetch or the stochastics gridded fetch command.")
        spectra = ScanSpectra.for_geometry(geometry)
        years = scan_years(first, last)
        complete = completed_years(work_dir)
        environment = numeric_environment()
        present = {number: entry["zmetadata_sha256"] for number, entry in cache.read_snapshot().items()
                   if entry is not None}
        reused = [year.year for year in years if year.year in complete]
        for number in reused:
            selected = next(item for item in years if item.year == number)
            touched = touched_store_years(selected.first_start, selected.last_start, duration)
            _check_reusable(cache, work_dir, number, environment,
                            {store: present[store] for store in touched if store in present})
        computed: list[int] = []
        pending = [year for year in years if year.year not in complete]
        if pending:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stochastics-scan-year") as executor:
                futures = {executor.submit(_scan_and_checkpoint, cache, geometry, spectra, year, duration, convention,
                                           batch, work_dir): year.year for year in pending}
                try:
                    for future in as_completed(futures):
                        future.result()
                        computed.append(futures[future])
                        if progress is not None:
                            progress(len(reused) + len(computed), len(years), futures[future])
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        numbers = [year.year for year in years]
        table = combine_years(work_dir, numbers)
        inputs = scan_inputs_fingerprint(work_dir, numbers)
        summaries = [load_year_checkpoint(work_dir, number)[1] for number in numbers]
        write_candidates(table, parquet_path, csv_path, {
            "contract": CANDIDATE_CONTRACT, "version": CONTRACT_VERSION, "decode": convention.value,
            "duration_h": duration, "geometry_fingerprint": geometry_fingerprint, "inputs_fingerprint": inputs,
            "generator": SCAN_GENERATOR, "generator_version": stochastics.__version__,
            "first_start": str(first), "last_start": str(last)})
    return ScanResult(scan_id=identifier, work_dir=work_dir, candidates_parquet=parquet_path, candidates_csv=csv_path,
                      inputs_fingerprint=inputs, years_computed=tuple(sorted(computed)), years_reused=tuple(reused),
                      fft_direct_gate=max(float(summary["fft_direct_gate"]) for summary in summaries),
                      home_identity_gate=max(float(summary["home_identity_gate"]) for summary in summaries),
                      year_workers=workers, elapsed_seconds=time.perf_counter() - started,
                      peak_rss_bytes=memory.peak_bytes)
