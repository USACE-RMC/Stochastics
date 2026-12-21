"""The complete hourly record of a domain, read once: Pass 3 of the POT catalog recipe.

The daily cube starts every window at T00, which reads a few percent shallow against hourly starts. This pass reads every hour of the store
once, screened by the same ``qaqc`` rules as the daily record, and in the same pass writes:

``HourlyRecord``   the screened hourly counts, one zstd frame of uint16 a day, so any window can be read again in milliseconds. Each day's
                   sum equals the daily record's.
depths             ``C_h(x)``, the masked mean of hour ``h`` at placement ``x``, the correlation of ``day_cube.placement_cube``, and
                   ``D(s, x) = C_s(x) + ... + C_{s+71}(x)``, the 72-hour depth from start hour ``s``. At T00 it equals the daily cube.
site events        a start is an event at ``x`` if its depth is the deepest there within ``separation - 1`` hours either side, the first
                   of equals. Depths are compared at 1e-4 in, so a plateau of dry hours keeps one start. Pooled into depth bins by
                   water-year block, and kept whole at sampled placements.
day maxima         ``M(d, x)``, the deepest start of day ``d`` at ``x``, and its hour: what a storm group reads.
domain peaks       ``r(s) = max_x D(s, x)`` at every start, and the whole row ``D(s, :)`` of every start that is the deepest ``r`` within
                   ``SEPARATIONS_H[0] - 1`` hours. A greedy domain list at that separation or longer keeps only such starts, so a domain
                   list or top-k catalog reads its depths here with no second pass.
home               ``D(s, home)``, the basin's own record, the same on every grid.

Everything is written under ``study.pot_dir / "hourly"``.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS
from stochastics.study.sst_steps.day_cube import CHUNK_DAYS, COUNT_TO_IN, DRY_IN, FIRST_DAY, HOURS_PER_DAY, home_column
from stochastics.study.sst_steps.pot_stamps import holding_lock
from stochastics.study.sst_steps.site_pot import BINS, day_water_years, depth_bins, year_blocks
from stochastics.study.sst_study import SstStudy

__all__ = ["HourStream", "HourlyRecord", "RecordWriter", "hour_depths", "hour_spectra", "run", "window_rows"]

WINDOW_H = 72
"""The window, in hours."""

SEPARATIONS_H = (72, 96)
"""Hours between two event starts at one placement: 3 days, the separation the recipe uses, and today's 96-hour block for comparison."""

START_DAYS = 16771
"""Days of window starts, 1979-02-01 through 2024-12-31: the daily record's span, 45.915 years."""

RECORD_DAYS = START_DAYS + 3
"""Days the hourly record reads, so that every start of 2024-12-31 has its whole window."""

TIE_DECIMALS = 4
"""Depths are compared at this many decimals of an inch, so the noise of the transform cannot split a plateau."""

SAMPLED_SITES = 1000
"""Placements whose events are kept whole, the home placement among them."""

PEAK_FLOOR_IN = 0.25
"""Domain peaks under this depth keep no row."""

RECORD_LEVEL = 3
"""The zstd level of the record."""

BATCH_HOURS = 8
"""Hours transformed together: one batch a thread, small enough to stay in its cache."""

THREADS = 8
"""Threads that transform batches of hours, each transform on one thread."""

SEED = 20261102


class RecordWriter:
    """Write screened hourly counts as one zstd frame a day, beside an index of byte offsets and a manifest.

    The frames go to ``record.zst.tmp`` until ``close`` moves them to ``record.zst``.

    Parameters
    ----------
    folder : pathlib.Path
        Where the record is written; made when absent.
    shape : tuple of int
        The grid's rows and columns.
    first_day : str, optional
        The record's first day, ISO date; default the daily record's.
    level : int, optional
        The zstd level.
    """

    def __init__(self, folder: Path, shape: tuple[int, int], first_day: str = FIRST_DAY, *, level: int = RECORD_LEVEL):
        import zstandard

        self._folder = Path(folder)
        self._folder.mkdir(parents=True, exist_ok=True)
        self._shape, self._first_day = tuple(int(n) for n in shape), first_day
        self._codec = zstandard.ZstdCompressor(level=level)
        self._level = level
        self._temporary = self._folder / "record.zst.tmp"
        self._handle = self._temporary.open("wb")
        self._offsets = [0]

    def write(self, hourly: np.ndarray) -> None:
        """Append whole days of counts, ``(24 n, rows, columns)``.

        Parameters
        ----------
        hourly : numpy.ndarray
            The counts of ``n`` whole days, AORC counts of 0.1 mm.

        Raises
        ------
        ValueError
            If the span is not whole days of this grid, or a count does not fit 16 bits.
        """
        hourly = np.asarray(hourly)
        if hourly.ndim != 3 or hourly.shape[0] % HOURS_PER_DAY or tuple(hourly.shape[1:]) != self._shape:
            raise ValueError(f"The record takes whole days on a {self._shape} grid, not {hourly.shape}.")
        if hourly.dtype.kind not in "iuf" or (hourly.dtype.kind == "f" and
                                               not np.all(np.isfinite(hourly) & (hourly == np.floor(hourly)))):
            raise ValueError("hourly counts must be finite integers.")
        if hourly.min(initial=0) < 0 or hourly.max(initial=0) > np.iinfo(np.uint16).max:
            raise ValueError("A count does not fit the record's 16 bits.")
        for day in range(hourly.shape[0] // HOURS_PER_DAY):
            frame = self._codec.compress(np.ascontiguousarray(hourly[day * HOURS_PER_DAY:(day + 1) * HOURS_PER_DAY], dtype="<u2").tobytes())
            self._handle.write(frame)
            self._offsets.append(self._offsets[-1] + len(frame))

    def abort(self) -> None:
        """Close and remove a record that stopped part way."""
        self._handle.close()
        self._temporary.unlink(missing_ok=True)

    def close(self, extra: dict | None = None) -> None:
        """Finish the record: the frames, the index and the manifest.

        Parameters
        ----------
        extra : dict, optional
            Entries added to ``record.json``, replacing any of the same name.
        """
        self._handle.close()
        self._temporary.replace(self._folder / "record.zst")
        np.save(self._folder / "record_index.npy", np.asarray(self._offsets, dtype=np.int64))
        manifest = {"codec": "zstd", "level": self._level, "dtype": "uint16 little-endian", "unit": "AORC count", "count_to_in": COUNT_TO_IN,
                    "shape": list(self._shape), "first_day": self._first_day, "days": len(self._offsets) - 1, "frame": "one day, hours x rows x columns",
                    "bytes": self._offsets[-1]} | (extra or {})
        (self._folder / "record.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", "utf-8", newline="\n")


class HourlyRecord:
    """Read any span of hours back from a written record; several threads may read at once.

    Parameters
    ----------
    folder : pathlib.Path
        The folder ``RecordWriter`` wrote, holding ``record.zst``, ``record_index.npy`` and ``record.json``.
    """

    def __init__(self, folder: Path):
        import threading

        folder = Path(folder)
        self.manifest = json.loads((folder / "record.json").read_text("utf-8"))
        self.shape = tuple(self.manifest["shape"])
        self.days = int(self.manifest["days"])
        self._offsets = np.load(folder / "record_index.npy")
        self._data = np.memmap(folder / "record.zst", dtype=np.uint8, mode="r")
        self._local = threading.local()

    def day(self, day: int) -> np.ndarray:
        """Return one day's counts, ``(24, rows, columns)`` uint16.

        Parameters
        ----------
        day : int
            The day's index from the record's first day.

        Returns
        -------
        numpy.ndarray
            The day's 24 hours of counts, read-only.
        """
        import zstandard

        codec = getattr(self._local, "codec", None)
        if codec is None:
            codec = self._local.codec = zstandard.ZstdDecompressor()
        frame = self._data[self._offsets[day]:self._offsets[day + 1]].tobytes()
        return np.frombuffer(codec.decompress(frame), dtype="<u2").reshape(HOURS_PER_DAY, *self.shape)

    def hours(self, first_hour: int, count: int) -> np.ndarray:
        """Return ``count`` hours from hour ``first_hour`` of the record, ``(count, rows, columns)`` uint16.

        Parameters
        ----------
        first_hour : int
            The first hour, from 00:00 of the record's first day.
        count : int
            The hours.

        Returns
        -------
        numpy.ndarray
            The counts.

        Raises
        ------
        ValueError
            If the span leaves the record.
        """
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (first_hour, count)) or count < 0:
            raise ValueError("first_hour and count must be non-negative integers.")
        first_hour, count = int(first_hour), int(count)
        if first_hour < 0 or first_hour + count > self.days * HOURS_PER_DAY:
            raise ValueError(f"Hours {first_hour} to {first_hour + count} leave the record's {self.days} days.")
        if count == 0:
            return np.empty((0, *self.shape), dtype=np.uint16)
        first, last = first_hour // HOURS_PER_DAY, (first_hour + count - 1) // HOURS_PER_DAY
        block = np.concatenate([self.day(d) for d in range(first, last + 1)])
        offset = first_hour - first * HOURS_PER_DAY
        return block[offset:offset + count]


def hour_spectra(cells: np.ndarray, weights: np.ndarray, normals: list, shape: tuple[int, int]):
    """Return the transform size and, per grid, the kernel spectrum and the field divisor (None for source depths).

    The size is the grid's own, not twice it: every placement keeps the mask inside the grid, so the circular correlation never wraps at a
    placement. The T00 gate of ``run`` checks this against the daily cube.

    Parameters
    ----------
    cells : numpy.ndarray
        The flat grid indices of the watershed mask.
    weights : numpy.ndarray
        The mask's weights at those cells; the kernel holds them over their sum.
    normals : list of numpy.ndarray or None
        Each grid's normal ``A``, rows by columns; None for source depths.
    shape : tuple of int
        The grid's rows and columns.

    Returns
    -------
    tuple
        The transform size, the list of conjugated kernel spectra (the mask times ``A``, or the mask alone) and the list of
        divisors (``1 / A``, or None).
    """
    from scipy import fft

    pad = (fft.next_fast_len(shape[0], real=True), fft.next_fast_len(shape[1], real=True))
    base = np.zeros(shape)
    base.flat[cells] = weights / weights.sum()
    spectra, divisors = [], []
    for normal in normals:
        kernel = base if normal is None else base * normal
        spectra.append(np.conj(fft.rfft2(kernel, s=pad)))
        divisors.append(None if normal is None else 1.0 / normal)
    return pad, spectra, divisors


def hour_depths(hourly: np.ndarray, pad: tuple[int, int], spectrum: np.ndarray, divisor: np.ndarray | None, rows: np.ndarray,
                columns: np.ndarray, *, pool: ThreadPoolExecutor | None = None) -> np.ndarray:
    """Return ``C_h(x)``, ``(hours, placements)`` float64 inches: each hour's masked mean at each placement, transform noise set to 0.

    The wet hours are transformed ``BATCH_HOURS`` at a time, each batch written into a zeroed buffer of the transform size and
    transformed on one thread. A transform's values depend only on its size and its input, so the batches and threads change no bit.

    Parameters
    ----------
    hourly : numpy.ndarray
        Counts, ``(hours, rows, columns)``.
    pad : tuple of int
        The transform size.
    spectrum : numpy.ndarray
        The kernel's conjugated spectrum.
    divisor : numpy.ndarray or None
        ``1 / A`` for a normal grid ``A``; None for source depths.
    rows, columns : numpy.ndarray
        Each placement's shift, modulo the transform size.
    pool : concurrent.futures.ThreadPoolExecutor, optional
        Threads that transform the batches; default the calling thread.

    Returns
    -------
    numpy.ndarray
        The depths, in; zero in dry hours and below ``DRY_IN``.
    """
    from scipy import fft

    out = np.zeros((hourly.shape[0], rows.size))
    wet = np.flatnonzero(hourly.reshape(hourly.shape[0], -1).any(axis=1))
    height, width = hourly.shape[1:]

    def batch(begin: int) -> None:
        steps = wet[begin:begin + BATCH_HOURS]
        fields = np.zeros((steps.size, *pad))
        view = fields[:, :height, :width]
        np.multiply(hourly[steps], COUNT_TO_IN, out=view)
        if divisor is not None:
            view *= divisor
        spectra = fft.rfft2(fields, workers=1)
        spectra *= spectrum
        depths = fft.irfft2(spectra, s=pad, axes=(-2, -1), workers=1)[:, rows, columns]
        depths[depths < DRY_IN] = 0.0
        out[steps] = depths

    begins = range(0, wet.size, BATCH_HOURS)
    if pool is None:
        for begin in begins:
            batch(begin)
    else:
        list(pool.map(batch, begins))
    return out


def window_rows(record: HourlyRecord, starts: np.ndarray, pad: tuple[int, int], spectrum: np.ndarray, divisor: np.ndarray | None,
                rows: np.ndarray, columns: np.ndarray, *, hours: int = WINDOW_H) -> np.ndarray:
    """Return ``D(s, x)`` of chosen starts at every placement, ``(starts, placements)`` float32, read back from the record.

    A greedy domain list keeps some windows that are not the deepest near them (a deeper neighbour may itself be suppressed by a
    deeper storm farther on), so its depths are read here, one transform a storm, and not from the stored peak rows.

    Parameters
    ----------
    record : HourlyRecord
        The hourly record.
    starts : numpy.ndarray
        The start hours, from 00:00 of the record's first day.
    pad : tuple of int
        The transform size.
    spectrum : numpy.ndarray
        The kernel's conjugated spectrum.
    divisor : numpy.ndarray or None
        ``1 / A`` for a normal grid ``A``; None for source depths.
    rows, columns : numpy.ndarray
        Each placement's shift, modulo the transform size.
    hours : int, optional
        The window, hours.

    Returns
    -------
    numpy.ndarray
        The depths, in.
    """
    out = np.zeros((len(starts), rows.size), dtype=np.float32)
    for i, start in enumerate(np.asarray(starts, dtype=np.int64).tolist()):
        total = record.hours(start, hours).sum(axis=0, dtype=np.int64)[None]
        out[i] = hour_depths(total, pad, spectrum, divisor, rows, columns)[0]
    return out


def _first_of_deepest(values: np.ndarray, reach: int) -> np.ndarray:
    """Return where a row is the deepest within ``reach`` rows either side and deeper than every row in the ``reach`` before it, and wet."""
    from stochastics.study.sst_steps.kernels import first_of_deepest

    return first_of_deepest(np.ascontiguousarray(values), int(reach))


class HourStream:
    """The streaming state of one grid: hourly depths in, window depths, events, day maxima and domain peaks out.

    Parameters
    ----------
    placements : int
        The placements.
    start_days : int
        Days of window starts.
    blocks : numpy.ndarray
        The water-year block of each start day.
    home : int
        The home placement.
    sampled : numpy.ndarray
        Placements whose events are kept whole.
    folder : pathlib.Path or None
        Where day maxima and peak rows are written; None keeps them in memory (tests).
    name : str
        The grid's name in file names.
    day_maxima : bool
        Whether to keep ``M`` and its hours.
    check : numpy.ndarray or None
        The daily cube of this grid, ``(days, placements)``, for the T00 gate.
    """

    def __init__(self, placements: int, start_days: int, blocks: np.ndarray, home: int, sampled: np.ndarray, folder: Path | None, name: str, *,
                 day_maxima: bool = True, check: np.ndarray | None = None):
        self.placements, self.start_days, self.blocks, self.home, self.sampled = placements, start_days, blocks, home, sampled
        self.starts = start_days * HOURS_PER_DAY
        self.reach = max(SEPARATIONS_H) - 1
        self.check, self.name, self.folder = check, name, folder
        self._carry = np.zeros((0, placements))
        self._carry_hour = 0
        self._pending = np.zeros((0, placements), dtype=np.float32)
        self._pending_start = 0
        self._decided = 0
        self.total_blocks = int(blocks.max()) + 1
        self.hist = {s: np.zeros((self.total_blocks, BINS + 1), dtype=np.int64) for s in SEPARATIONS_H}
        self.events = {s: [] for s in SEPARATIONS_H}
        self.r = np.zeros(self.starts, dtype=np.float32)
        self.r_arg = np.zeros(self.starts, dtype=np.int32)
        self.home_series = np.zeros(self.starts, dtype=np.float32)
        self.t00_gap = 0.0
        self.peak_starts = []
        self._peak_rows = []
        self._peak_handle = None
        if folder is not None:
            self._peak_handle = (Path(folder) / f"peaks_{name}.f32.tmp").open("wb")
        self.day_max = self.day_hour = None
        if day_maxima:
            if folder is None:
                self.day_max = np.zeros((start_days, placements), dtype=np.float32)
                self.day_hour = np.zeros((start_days, placements), dtype=np.uint8)
            else:
                self.day_max = np.lib.format.open_memmap(Path(folder) / f"day_max_{name}.tmp.npy", "w+", np.float32, (start_days, placements))
                self.day_hour = np.lib.format.open_memmap(Path(folder) / f"day_hour_{name}.tmp.npy", "w+", np.uint8, (start_days, placements))

    def push(self, first_hour: int, depths: np.ndarray) -> None:
        """Take the hourly depths ``C_h`` of hours ``first_hour`` onward, in order, and decide every start whose neighbourhood is complete.

        Parameters
        ----------
        first_hour : int
            The first hour of ``depths``; it must follow the last hour taken.
        depths : numpy.ndarray
            Hours by placements, in (``hour_depths``).

        Raises
        ------
        ValueError
            If the hours do not follow the last hour taken.
        RuntimeError
            If the window starts lose their order.
        """
        if first_hour != self._carry_hour + self._carry.shape[0]:
            raise ValueError(f"Hours must arrive in order: expected {self._carry_hour + self._carry.shape[0]}, got {first_hour}.")
        from stochastics.study.sst_steps.kernels import window_sums

        buffer = np.concatenate([self._carry, depths])
        count = buffer.shape[0] - WINDOW_H + 1
        if count > 0:
            windows = window_sums(buffer, WINDOW_H)
            start = self._carry_hour
            if start != self._pending_start + self._pending.shape[0]:
                raise RuntimeError("Window starts lost their order.")
            self._pending = np.concatenate([self._pending, windows])
            self._carry, self._carry_hour = buffer[count:], start + count
        else:
            self._carry = buffer
        ready = min(self.starts, self._pending_start + self._pending.shape[0] - self.reach)
        ready -= ready % HOURS_PER_DAY
        if ready > self._decided:
            self._decide(self._decided, ready)

    def finish(self) -> dict:
        """Decide the last starts, treating every start past the record as dry, and write what is kept.

        With a folder, the stream, peak rows and day maxima are written there; without one, the events and ``peak_rows`` stay on the
        object.

        Returns
        -------
        dict
            ``t00_gap_in``, the largest difference at T00 from the daily cube (0 without one), and ``peaks``, the domain peaks kept.
        """
        if self._decided < self.starts:
            self._decide(self._decided, self.starts)
        out = {"t00_gap_in": self.t00_gap, "peaks": len(self.peak_starts)}
        events = {}
        for s in SEPARATIONS_H:
            parts = self.events[s]
            events[s] = (np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int32),
                         np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.int32),
                         np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.float32))
        self.events = events
        if self.folder is not None:
            folder = Path(self.folder)
            arrays = {"r": self.r, "r_arg": self.r_arg, "home": self.home_series, "sampled": self.sampled, "peak_starts": np.asarray(self.peak_starts, np.int64)}
            for s in SEPARATIONS_H:
                arrays[f"hist_{s}"] = self.hist[s]
                arrays[f"event_start_{s}"], arrays[f"event_site_{s}"], arrays[f"event_depth_{s}"] = events[s]
            np.savez(folder / f"stream_{self.name}.npz", **arrays)
            self._peak_handle.close()
            rows = np.fromfile(folder / f"peaks_{self.name}.f32.tmp", dtype=np.float32).reshape(-1, self.placements)
            np.save(folder / f"peaks_{self.name}.npy", rows)
            (folder / f"peaks_{self.name}.f32.tmp").unlink()
            if self.day_max is not None:
                self.day_max.flush()
                self.day_hour.flush()
                del self.day_max, self.day_hour
                for key in ("day_max", "day_hour"):
                    (folder / f"{key}_{self.name}.tmp.npy").replace(folder / f"{key}_{self.name}.npy")
                self.day_max = self.day_hour = None
        else:
            self.peak_rows = np.concatenate(self._peak_rows) if self._peak_rows else np.zeros((0, self.placements), np.float32)
        return out

    def _window(self, first: int, last: int) -> np.ndarray:
        """Return window depths of starts ``first`` to ``last``, zero outside the record."""
        out = np.zeros((last - first, self.placements), dtype=np.float32)
        lo, hi = max(first, self._pending_start), min(last, self._pending_start + self._pending.shape[0], self.starts + self.reach)
        if hi > lo:
            out[lo - first:hi - first] = self._pending[lo - self._pending_start:hi - self._pending_start]
        return out

    def _decide(self, first: int, last: int) -> None:
        reach = self.reach
        values = self._window(first - reach, last + reach)
        values[max(0, self.starts - (first - reach)):] = 0.0
        compared = np.round(values, TIE_DECIMALS)
        core = slice(reach, reach + last - first)
        depths = values[core]
        day_blocks = np.repeat(self.blocks[first // HOURS_PER_DAY:last // HOURS_PER_DAY], HOURS_PER_DAY)
        sampled_depths = depths[:, self.sampled]
        for s in SEPARATIONS_H:
            mask = _first_of_deepest(compared, s - 1)[core]
            rows, cols = np.nonzero(mask)
            kept = depths[rows, cols].astype(np.float64)
            bins = depth_bins(kept)
            self.hist[s] += np.bincount(day_blocks[rows] * (BINS + 1) + bins, minlength=self.total_blocks * (BINS + 1)).reshape(self.total_blocks, BINS + 1)
            at_sites = mask[:, self.sampled]
            srows, scols = np.nonzero(at_sites)
            self.events[s].append(((first + srows).astype(np.int32), scols.astype(np.int32), sampled_depths[srows, scols]))
        peak_depth = values.max(axis=1)
        self.r[first:last] = peak_depth[core]
        self.r_arg[first:last] = values[core].argmax(axis=1)
        self.home_series[first:last] = depths[:, self.home]
        peaks = _first_of_deepest(np.round(peak_depth, TIE_DECIMALS)[:, None], min(SEPARATIONS_H) - 1)[core, 0] & (peak_depth[core] >= PEAK_FLOOR_IN)
        found = np.flatnonzero(peaks)
        if found.size:
            self.peak_starts.extend((first + found).tolist())
            if self._peak_handle is not None:
                self._peak_handle.write(np.ascontiguousarray(depths[found]).tobytes())
            else:
                self._peak_rows.append(depths[found].copy())
        days = slice(first // HOURS_PER_DAY, last // HOURS_PER_DAY)
        by_day = depths.reshape(-1, HOURS_PER_DAY, self.placements)
        if self.day_max is not None:
            self.day_max[days] = by_day.max(axis=1)
            self.day_hour[days] = by_day.argmax(axis=1).astype(np.uint8)
        if self.check is not None:
            daily = np.add.reduce([np.asarray(self.check[days.start + k:days.stop + k], dtype=np.float64) for k in range(3)])
            self.t00_gap = max(self.t00_gap, float(np.abs(by_day[:, 0] - daily).max(initial=0.0)))
        self._decided = last
        keep_from = last - reach - self._pending_start
        if keep_from > 0:
            self._pending = self._pending[keep_from:]
            self._pending_start += keep_from


@holding_lock
def run(study: SstStudy, progress=NO_PROGRESS, *, record_days: int = RECORD_DAYS, start_days: int = START_DAYS, workers: int = THREADS,
        folder: Path | None = None, variants: list[str] | None = None) -> dict:
    """Stream a study's hourly record and write the window depths' events, day maxima and domain peaks of each grid.

    The record is the POT record's hourly record (``archive_pass``), which the ``aorc_stack`` step writes in its own read of the archive;
    when it is not current, it is built first in a read of the record's tiles alone. It is read back in the 144-hour spans it was screened
    in, so each grid's stream takes the hours it took from the archive. When the stamp of the grids' products is current (``pot_stamps``),
    and each grid's files are still the ones this set of grids wrote, nothing is read and their gates are returned. Processes may stream
    different grids into one folder at once only after the record is current (build it first, ``day_cube.run``).

    Parameters
    ----------
    study : SstStudy
        The study, with ``aorc_cache``, ``sampling_map``, ``pot_dir`` and its normal grid.
    progress : Progress, optional
        Counts days read.
    record_days, start_days : int
        Days read and days of window starts; shorter spans time the pass.
    workers : int, optional
        Threads that transform the hours.
    folder : pathlib.Path, optional
        Where to write. Default ``study.pot_dir / "hourly"``, the record's folder.
    variants : list of str, optional
        The grids to stream. Default the study's normal grid and source depths. Day maxima are kept on every grid but source.

    Returns
    -------
    dict
        The gates and timings, also written to ``hourly_<grids>.json``. The screen's counts are the whole record's.

    Raises
    ------
    ValueError
        If ``record_days`` is less than ``start_days + 3``.
    """
    from stochastics.study.sst_steps import archive_pass, pot_stamps
    from stochastics.study.sst_steps.common import resolved_grid, stored_grid
    from stochastics.study.sst_steps.measure import geometry, load_grid, load_normal

    if record_days < start_days + 3:
        raise ValueError("The record must reach three days past the last start day.")
    out = Path(folder) if folder is not None else study.pot_dir / "hourly"
    out.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    archive_pass.run(study, progress, stack=False, record=True)
    record_value, _, _ = archive_pass.record_digest(study)
    record = HourlyRecord(study.pot_dir / "hourly")
    screen = json.loads((study.pot_dir / "hourly" / "record_screen.json").read_text("utf-8"))
    _, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    _, _, row_shift, column_shift = geometry(study, grid)
    with np.load(study.geometry) as data:
        cells, weights = data["watershed_cells"].astype(np.int64), data["watershed_weights"].astype(float)
    home = home_column(row_shift, column_shift)
    variants = list(dict.fromkeys((stored_grid(resolved_grid(study)), "source"))) if variants is None else list(variants)
    normals = [load_normal(study, v, shape) for v in variants]
    inputs = {"product": "hourly", "record": record_value, "variants": variants, "normals": [pot_stamps.arrays_digest(n) for n in normals],
              "mask": pot_stamps.arrays_digest(cells, weights), "placements": pot_stamps.arrays_digest(row_shift, column_shift),
              "cubes": {v: pot_stamps.stamped(study, f"cube_{v}") if (study.pot_dir / f"cube_{v}.npy").exists() else None for v in variants},
              "record_days": record_days, "start_days": start_days, "folder": _folder_name(study, out)}
    hourly_digest = pot_stamps.digest(inputs)
    name = f"hourly_{'_'.join(variants)}"
    gates = out / f"{name}.json"
    outputs = [gates] + [out / f"{kind}_{v}.{suffix}" for v in variants for kind, suffix in (("stream", "npz"), ("peaks", "npy"))]
    outputs += [out / f"{kind}_{v}.npy" for v in variants if v != "source" for kind in ("day_max", "day_hour")]
    grids = [f"stream_{v}" for v in variants]
    if pot_stamps.current(study, name, hourly_digest, outputs) and all(pot_stamps.stamped(study, g) == hourly_digest for g in grids):
        return json.loads(gates.read_text("utf-8"))
    pot_stamps.clear(study, name, *grids)
    pad, spectra, divisors = hour_spectra(cells, weights, normals, shape)
    rows, columns = row_shift % pad[0], column_shift % pad[1]
    start_dates = np.datetime64(FIRST_DAY, "D") + np.arange(start_days)
    blocks = year_blocks(day_water_years(start_dates))
    rng = np.random.default_rng(SEED)
    others = np.setdiff1d(np.arange(row_shift.size), [home])
    sampled = np.concatenate([[home], np.sort(rng.choice(others, min(SAMPLED_SITES - 1, others.size), replace=False))]).astype(np.int64)
    day_counts = np.load(study.pot_dir / "day_counts.npy", mmap_mode="r") if (study.pot_dir / "day_counts.npy").exists() else None
    streams = []
    for variant in variants:
        cube_path = study.pot_dir / f"cube_{variant}.npy"
        check = np.load(cube_path, mmap_mode="r") if cube_path.exists() else None
        streams.append(HourStream(row_shift.size, start_days, blocks, home, sampled, out, variant, day_maxima=variant != "source", check=check))
    record_gap_days = 0
    timings = {"read": 0.0, "record": 0.0, "transform": 0.0, "stream": 0.0}
    with ThreadPoolExecutor(workers) as pool:
        for day0 in range(0, record_days, CHUNK_DAYS):
            span = min(CHUNK_DAYS, record_days - day0)
            tick = time.perf_counter()
            hourly = record.hours(day0 * HOURS_PER_DAY, span * HOURS_PER_DAY)
            timings["read"] += time.perf_counter() - tick
            tick = time.perf_counter()
            if day_counts is not None:
                upto = min(span, day_counts.shape[0] - day0)
                if upto > 0:
                    sums = hourly[:upto * HOURS_PER_DAY].reshape(upto, HOURS_PER_DAY, *shape).sum(axis=1)
                    record_gap_days += int(np.any(sums != np.asarray(day_counts[day0:day0 + upto], dtype=np.int64), axis=(1, 2)).sum())
            timings["record"] += time.perf_counter() - tick
            for stream, spectrum, divisor in zip(streams, spectra, divisors):
                tick = time.perf_counter()
                depths = hour_depths(hourly, pad, spectrum, divisor, rows, columns, pool=pool)
                timings["transform"] += time.perf_counter() - tick
                tick = time.perf_counter()
                stream.push(day0 * HOURS_PER_DAY, depths)
                timings["stream"] += time.perf_counter() - tick
            progress.count(day0 + span, record_days)
    results = {"variants": variants, "record_days": record_days, "start_days": start_days, "placements": int(row_shift.size), "home": home,
               "pad": list(pad), "missing_cell_hours": screen["missing_cell_hours"], "corrected_cell_hours": screen["corrected_cell_hours"],
               "flagged_cell_hours": screen["flagged_cell_hours"],
               "record_days_differing_from_day_counts": record_gap_days if day_counts is not None else None}
    for stream in streams:
        results[stream.name] = stream.finish()
        results[stream.name]["t00_gate_checked"] = stream.check is not None
    results["record_bytes"] = int(record.manifest["bytes"])
    results["seconds"] = round(time.perf_counter() - begin, 1)
    results["timings"] = {k: round(v, 1) for k, v in timings.items()}
    gates.write_text(json.dumps(results, indent=1, sort_keys=True, default=float) + "\n", "utf-8", newline="\n")
    for grid_stamp in grids:
        pot_stamps.stamp(study, grid_stamp, hourly_digest, {"set": name})
    pot_stamps.stamp(study, name, hourly_digest, inputs)
    return results


def _folder_name(study: SstStudy, folder: Path) -> str:
    """Return where the hourly products are written, relative to the study's POT folder when inside it, so moving the folder keeps them current."""
    try:
        return Path(folder).resolve().relative_to(Path(study.pot_dir).resolve()).as_posix()
    except ValueError:
        return Path(folder).resolve().as_posix()
