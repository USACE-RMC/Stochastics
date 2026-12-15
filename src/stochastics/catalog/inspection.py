"""Bounded, indexed inspection of immutable STORMCAT artifacts.

Pixels retain the native bottom-row orientation and stored depth units. Dates are
naive source-clock dates. No request calls ``load_blob`` or constructs a catalog.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

from stochastics.gridded.assemble import _integer
from stochastics.catalog.blob import (
    BlobHeader,
    BlobIntegrityError,
    BlobStorm,
    _check_loadable,
    _read_block,
    read_blob_header,
    verify_blob,
)
from pynumerics.statistics import mean

__all__ = ["CatalogReader"]


def _signature(stat):
    """Identify the unchanged artifact cheaply between bounded reads."""
    # Python/Windows path stat and handle fstat disagree about legacy ctime.
    # Device, file identity, byte size and last-write time agree on both OSes.
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class CatalogReader:
    """Read bounded storm windows from one immutable catalog artifact.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing STORMCAT file, kept immutable for this reader's lifetime.
    depth_units : str
        Caller-declared stored depth units; no conversion or inference occurs.
    verify : bool, default True
        Verify the entire payload once at construction. False is only for an
        artifact whose full integrity the caller already verified and protects.
        Header validation still runs, including the version 1.2 header digest.
    max_cells : int, default 262144
        Maximum spatial cells returned per window or pixel batch, and per
        spatial working array in a whole-storm display scan.
    max_steps : int, default 10000
        Maximum intervals read by a time series, accumulation or summary request.
    max_page_size : int, default 1000
        Maximum storm metadata rows per request.

    Raises
    ------
    ValueError
        If units, limits, file layout or the catalog order are invalid.
    BlobIntegrityError
        If full verification fails or the artifact changes during construction.

    Notes
    -----
    Verification protects fingerprints, not rainfall validity: native NaNs and
    negative values are exposed unchanged. Accumulations propagate NaNs; missing
    observations are never filled with zero. An absent validity mask is unknown.
    Every read opens and closes its own handle; no memory maps or handles survive
    a method call. File-stat checks reject changes reflected in file identity,
    size or last-write time. Same-size writes within a coarse timestamp tick can
    be invisible, even without deliberate timestamp preservation. These checks
    do not authenticate mutable content: protect the artifact from writes and
    replacement after verification, and invalidate/reverify it when registering
    a replacement. Nanosecond stat fields do not guarantee nanosecond resolution.
    ``verify=False`` does not establish payload integrity. Callers using it must
    verify an immutable trusted artifact once, before accepting inspection reads.

    A compressed (version 3.0) artifact stores each storm as one zstd frame, which
    cannot be read in part: a request decodes the storm's whole block once, and the
    reader keeps the last decoded block (one block of memory) for the next request
    on the same storm. The values, and every result, are those of the same storms
    in a float32 artifact, bit for bit; ``max_cells`` still bounds what is returned.
    """

    def __init__(self, path: str | Path, *, depth_units: str, verify: bool = True,
                 max_cells: int = 262144, max_steps: int = 10000, max_page_size: int = 1000) -> None:
        if not isinstance(depth_units, str) or not depth_units.strip():
            raise ValueError("depth_units must be an explicit nonempty string.")
        if not isinstance(verify, bool):
            raise TypeError("verify must be a boolean.")
        self._path = Path(path)
        self._depth_units = depth_units
        self._max_cells = _integer(max_cells, "max_cells", 1)
        self._max_steps = _integer(max_steps, "max_steps", 1)
        self._max_page_size = _integer(max_page_size, "max_page_size", 1)
        self._signature = _signature(self._path.stat())
        self._header = verify_blob(self._path) if verify else read_blob_header(self._path)
        _check_loadable(self._header, self._path)
        self._unchanged(self._path.stat())
        self._verified = verify
        # A compressed artifact's storms by frame offset, and its last decoded block (offset, flat values).
        self._indices = ({storm.block_offset: index for index, storm in enumerate(self._header.storms)}
                         if self._header.codec != "float32" else None)
        self._decoded_block: tuple[int, np.ndarray] | None = None

    @property
    def header(self) -> BlobHeader:
        """The validated header, with unchanged format identifiers and content fingerprint."""
        return self._header

    @property
    def depth_units(self) -> str:
        """The caller's explicit stored-depth units, with no automatic conversion."""
        return self._depth_units

    @property
    def verified(self) -> bool:
        """Whether this reader performed full payload verification at construction."""
        return self._verified

    def _unchanged(self, stat):
        """Refuse a changed artifact instead of reading with stale offsets or trust."""
        if _signature(stat) != self._signature:
            raise BlobIntegrityError(f"Catalog artifact changed: {self._path}; create and verify a new reader.")

    @contextmanager
    def _open(self):
        """Open one checked handle and close it even when reading fails."""
        import os

        with self._path.open("rb") as handle:
            self._unchanged(os.fstat(handle.fileno()))
            yield handle
            self._unchanged(os.fstat(handle.fileno()))
            self._unchanged(self._path.stat())

    def storm(self, storm_index: int) -> BlobStorm:
        """Return one indexed storm's metadata without reading depth pixels.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index, independent of source rank.

        Returns
        -------
        BlobStorm
            Native metadata; ``steps`` is the actual block length, never padded.
        """
        index = _integer(storm_index, "storm_index", 0, max(0, len(self._header.storms) - 1))
        if not self._header.storms:
            raise ValueError("storm_index: the catalog is empty.")
        self._unchanged(self._path.stat())
        return self._header.storms[index]

    def storm_page(self, offset: int = 0, limit: int = 100) -> list[dict]:
        """Return a bounded page of indexed storm metadata in catalog order.

        Parameters
        ----------
        offset : int, default 0
            First catalog index; an offset beyond the catalog returns no rows.
        limit : int, default 100
            Positive row limit, at most ``max_page_size``.

        Returns
        -------
        list of dict
            ``BlobStorm`` fields plus ``storm_index``; ``encoded_bytes`` and ``scale``
            appear only for a compressed artifact. Dates remain naive Python
            datetimes; serializers must preserve the source clock without a Z.
        """
        first = _integer(offset, "offset", 0)
        count = _integer(limit, "limit", 1, self._max_page_size)
        self._unchanged(self._path.stat())
        return [dict(storm_index=i, **{name: value for name, value in asdict(self._header.storms[i]).items()
                                       if value is not None or name not in ("encoded_bytes", "scale")})
                for i in range(first, min(first + count, len(self._header.storms)))]

    def _window(self, storm, window):
        """Validate footprint-local coordinates and enforce spatial output bounds."""
        if window is None:
            window = (0, 0, storm.rows, storm.columns)
        if not isinstance(window, (tuple, list)) or len(window) != 4:
            raise ValueError("window must be (row_start, column_start, row_count, column_count).")
        row, column, rows, columns = [_integer(v, f"window[{i}]", 0 if i < 2 else 1)
                                    for i, v in enumerate(window)]
        if row + rows > storm.rows or column + columns > storm.columns:
            raise ValueError(f"window exceeds storm footprint {storm.rows} x {storm.columns}.")
        if rows * columns > self._max_cells:
            raise ValueError(f"window exceeds max_cells={self._max_cells}; request a smaller window.")
        return row, column, rows, columns

    def _steps(self, count):
        """Enforce the configured temporal work bound."""
        if count > self._max_steps:
            raise ValueError(f"request exceeds max_steps={self._max_steps}.")

    def _values(self, handle, offset, count, dtype):
        """Read exactly one contiguous run, refusing truncation."""
        handle.seek(offset)
        values = np.frombuffer(handle.read(count * np.dtype(dtype).itemsize), dtype=dtype)
        if values.size != count:
            raise BlobIntegrityError(f"Catalog artifact is truncated: {self._path}.")
        return values

    def _decoded(self, handle, storm):
        """Return a compressed storm's whole decoded block, flat read-only float32, keeping the last one."""
        cached = self._decoded_block
        if cached is not None and cached[0] == storm.block_offset:
            return cached[1]
        values = _read_block(handle, self._header, self._indices[storm.block_offset], self._path)
        values.setflags(write=False)
        self._decoded_block = (storm.block_offset, values)
        return values

    def _frame(self, handle, storm, frame_index, window):
        """Read only the requested row runs, retaining little-endian float32 pixels."""
        row, column, rows, columns = window
        if storm.encoded_bytes is not None:
            block = self._decoded(handle, storm).reshape(storm.shape)
            return np.array(block[frame_index, row:row + rows, column:column + columns], dtype="<f4")
        result = np.empty((rows, columns), dtype="<f4")
        base = self._header.payload_offset + storm.block_offset
        for i in range(rows):
            index = (frame_index * storm.rows + row + i) * storm.columns + column
            result[i] = self._values(handle, base + 4 * index, columns, "<f4")
        return result

    def frame(self, storm_index: int, frame_index: int, *, window: tuple[int, int, int, int] | None = None
              ) -> np.ndarray:
        """Read one incremental-depth frame or a bounded spatial window of it.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index.
        frame_index : int
            Zero-based interval index, less than the storm's actual ``steps``.
        window : tuple of int, optional
            Footprint-local ``(row_start, column_start, row_count, column_count)``;
            row zero is the bottom. Omitted means the full bounded footprint.

        Returns
        -------
        numpy.ndarray
            Native float32 incremental depths, shape ``(row_count, column_count)``.
            A frame starts at ``storm_date + frame_index * step_hours`` and spans
            one interval; neither dates nor depths are shifted or rescaled.
        """
        storm = self.storm(storm_index)
        frame = _integer(frame_index, "frame_index", 0, storm.steps - 1)
        bounds = self._window(storm, window)
        with self._open() as handle:
            return self._frame(handle, storm, frame, bounds)

    def accumulated(self, storm_index: int, through_frame: int | None = None, *,
                    window: tuple[int, int, int, int] | None = None) -> np.ndarray:
        """Accumulate native interval depths through a frame, inclusive, or through the whole storm.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index.
        through_frame : int, optional
            Last included interval; omitted accumulates all actual intervals.
        window : tuple of int, optional
            Footprint-local bottom-row spatial window, as in ``frame``.

        Returns
        -------
        numpy.ndarray
            Float64 totals in declared depth units, added sequentially in source
            interval order. Only one frame plus the accumulator is resident.
        """
        storm = self.storm(storm_index)
        last = storm.steps - 1 if through_frame is None else _integer(through_frame, "through_frame", 0, storm.steps - 1)
        self._steps(last + 1)
        bounds = self._window(storm, window)
        total = np.zeros(bounds[2:], dtype=np.float64)
        with self._open() as handle:
            for frame in range(last + 1):
                total += self._frame(handle, storm, frame, bounds)
        return total

    def cell_series(self, storm_index: int, row: int, column: int) -> np.ndarray:
        """Read the exact native interval series of one footprint cell.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index.
        row : int
            Footprint-local row, zero at the bottom.
        column : int
            Footprint-local column, zero at the left.

        Returns
        -------
        numpy.ndarray
            Float32 depth series with exactly ``storm.steps`` values, including
            stored missing values. Derive naive interval starts from the metadata.
        """
        storm = self.storm(storm_index)
        self._steps(storm.steps)
        bounds = self._window(storm, (row, column, 1, 1))
        result = np.empty(storm.steps, dtype="<f4")
        with self._open() as handle:
            for frame in range(storm.steps):
                result[frame] = self._frame(handle, storm, frame, bounds)[0, 0]
        return result

    def cell_projection(self, storm_index: int, row: int, column: int) -> dict:
        """Read one cell's native series, inclusive cumulative series and total in one pass.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index.
        row : int
            Footprint-local row, zero at the bottom.
        column : int
            Footprint-local column, zero at the left.

        Returns
        -------
        dict
            ``depths`` is the native float32 series; ``accumulated_depths`` is
            its inclusive float64 sequential accumulation; ``total_depth`` is
            the final raw cumulative value. Both arrays have exactly the actual
            number of intervals. NaNs propagate into every subsequent prefix,
            without filling missing values. ``observation_valid`` is the explicit
            mask value as a boolean, or None when that support is unknown. This
            separate support value never changes or masks the raw depths.

        Notes
        -----
        Each native interval is read exactly once; no spatial-prefix requests or
        full-storm block loads occur. The same ``max_steps`` and coordinate bounds
        as ``cell_series`` apply. Units and source-clock intervals come from the
        reader and storm metadata; no conversion, padding or date shifting occurs.
        """
        storm = self.storm(storm_index)
        self._steps(storm.steps)
        bounds = self._window(storm, (row, column, 1, 1))
        support = self.validity(storm_index, window=bounds)
        depths = np.empty(storm.steps, dtype="<f4")
        cumulative = np.empty(storm.steps, dtype=np.float64)
        total = 0.0
        with self._open() as handle:
            for frame in range(storm.steps):
                depths[frame] = self._frame(handle, storm, frame, bounds)[0, 0]
                total += float(depths[frame])
                cumulative[frame] = total
        return {"depths": depths, "accumulated_depths": cumulative, "total_depth": total,
                "observation_valid": None if support is None else bool(support[0, 0])}

    def validity(self, storm_index: int, *, window: tuple[int, int, int, int] | None = None) -> np.ndarray | None:
        """Read an explicit data-validity window, preserving absent-mask uncertainty.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index.
        window : tuple of int, optional
            Footprint-local bottom-row spatial window, as in ``frame``.

        Returns
        -------
        numpy.ndarray or None
            Boolean observation support; off-grid cells are false. None means no
            explicit mask exists; zero rainfall is never used to infer missingness.
        """
        storm = self.storm(storm_index)
        row, column, rows, columns = self._window(storm, window)
        span = self._header.data_valid
        if span is None:
            return None
        result = np.zeros((rows, columns), dtype=bool)
        grid = self._header.grid
        first_column = storm.footprint_column + column
        low, high = max(0, first_column), min(grid.columns, first_column + columns)
        with self._open() as handle:
            for i in range(rows):
                source_row = storm.footprint_row + row + i
                if 0 <= source_row < grid.rows and low < high:
                    offset = self._header.payload_offset + span.offset + 8 * (source_row * grid.columns + low)
                    values = self._values(handle, offset, high - low, "<f8")
                    if not np.all((values == 0) | (values == 1)):
                        raise ValueError("data_valid must hold only zero or one.")
                    result[i, low - first_column:high - first_column] = values != 0
        return result

    def _validity_run(self, handle, storm, first, count):
        """Read bounded support for a contiguous footprint-local flattened run."""
        span = self._header.data_valid
        if span is None:
            return None
        result = np.zeros(count, dtype=bool)
        grid = self._header.grid
        done = 0
        while done < count:
            row, column = divmod(first + done, storm.columns)
            length = min(count - done, storm.columns - column)
            source_row = storm.footprint_row + row
            source_column = storm.footprint_column + column
            low, high = max(0, source_column), min(grid.columns, source_column + length)
            if 0 <= source_row < grid.rows and low < high:
                offset = self._header.payload_offset + span.offset + 8 * (source_row * grid.columns + low)
                values = self._values(handle, offset, high - low, "<f8")
                if not np.all((values == 0) | (values == 1)):
                    raise ValueError("data_valid must hold only zero or one.")
                start = done + low - source_column
                result[start:start + high - low] = values != 0
            done += length
        return result

    def display_summary(self, storm_index: int) -> dict:
        """Scan a whole storm for fixed display scales and its available-data timeline.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index.

        Returns
        -------
        dict
            The display fields of ``summary`` over the whole actual footprint:
            ``display_step_minimum/maximum``, ``display_accumulated_minimum/maximum``
            and ``display_total_minimum/maximum`` are floats or None without
            finite supported values. ``display_step_mean`` is a float64 array
            of finite observed equal-cell incremental means, NaN without any
            contributors. ``display_step_observed_count`` is its int64 denominator
            per actual interval. ``display_support_basis`` is
            ``explicit-validity-mask-and-finite`` or ``finite-only-no-explicit-mask``.
            These are footprint diagnostics, never basin-average rainfall products.

        Notes
        -----
        Spatial arrays and individual native reads contain at most ``max_cells``
        cells, even when one row exceeds that bound. No storm cube or full-footprint
        buffer is materialized. Timeline arrays have ``storm.steps`` entries,
        bounded by ``max_steps``. Each native pixel is read once, chunk by chunk.
        Means follow RMC.Numerics Mean's sequential float64 sum from zero in native
        bottom-row-major order, then divide by the observed count. Each bounded
        NumPy cumulative sum starts with the preceding chunk's running sum, so
        changing the chunk bound cannot regroup the reduction or change its bits.
        Per-cell prefixes start at float64 zero and add float32 increments in
        interval order. Missing/nonfinite prefixes propagate without restarting;
        only finite prefixes contribute to display extrema. Explicit invalid
        support is excluded, valid zeros remain observations, and absent masks
        remain unknown. The original bounded ``summary`` and raw fields are unchanged.
        """
        storm = self.storm(storm_index)
        self._steps(storm.steps)
        sums = np.zeros(storm.steps, dtype=np.float64)
        counts = np.zeros(storm.steps, dtype=np.int64)
        minima = dict.fromkeys(("step", "accumulated", "total"), np.inf)
        maxima = dict.fromkeys(minima, -np.inf)
        cells = storm.rows * storm.columns
        base = self._header.payload_offset + storm.block_offset
        with self._open() as handle:
            decoded = None if storm.encoded_bytes is None else self._decoded(handle, storm)
            for first in range(0, cells, self._max_cells):
                count = min(self._max_cells, cells - first)
                support = self._validity_run(handle, storm, first, count)
                total = np.zeros(count, dtype=np.float64)
                for frame in range(storm.steps):
                    start = frame * cells + first
                    values = (self._values(handle, base + 4 * start, count, "<f4") if decoded is None
                              else decoded[start:start + count])
                    with np.errstate(invalid="ignore"):
                        total += values
                    finite = np.isfinite(values)
                    if support is not None:
                        finite &= support
                    selected = values[finite].astype(np.float64)
                    counts[frame] += selected.size
                    if selected.size:
                        minima["step"] = min(minima["step"], float(selected.min()))
                        maxima["step"] = max(maxima["step"], float(selected.max()))
                        selected[0] += sums[frame]
                        np.cumsum(selected, out=selected)
                        sums[frame] = selected[-1]
                    finite = np.isfinite(total)
                    if support is not None:
                        finite &= support
                    prefixes = total[finite]
                    if prefixes.size:
                        minima["accumulated"] = min(minima["accumulated"], float(prefixes.min()))
                        maxima["accumulated"] = max(maxima["accumulated"], float(prefixes.max()))
                if prefixes.size:
                    minima["total"] = min(minima["total"], float(prefixes.min()))
                    maxima["total"] = max(maxima["total"], float(prefixes.max()))
        means = np.full(storm.steps, np.nan, dtype=np.float64)
        np.divide(sums, counts, out=means, where=counts != 0)
        result = {}
        for name in minima:
            result[f"display_{name}_minimum"] = None if minima[name] == np.inf else minima[name]
            result[f"display_{name}_maximum"] = None if maxima[name] == -np.inf else maxima[name]
        return dict(result, display_step_mean=means, display_step_observed_count=counts,
                    display_support_basis=("finite-only-no-explicit-mask" if self._header.data_valid is None
                                           else "explicit-validity-mask-and-finite"))

    def pixels(self, storm_index: int, coordinates, *, mode: str = "step",
               frame_index: int | None = None) -> dict:
        """Gather a bounded ordered batch of exact native pixels without an enclosing window.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index.
        coordinates : iterable of pairs of int
            Footprint-local ``(row, column)`` pairs, row zero at the bottom.
            Order and duplicates are preserved. Empty batches are accepted;
            more than ``max_cells`` pairs are refused without consuming the rest.
        mode : str, default 'step'
            ``step`` reads one interval; ``accumulated`` adds through the supplied
            interval inclusively; ``total`` adds all actual storm intervals.
        frame_index : int, optional
            Required actual interval index for ``step`` and ``accumulated``.
            Must be omitted or None for ``total``; nominal duration is never padded.

        Returns
        -------
        dict
            ``depths`` is a one-dimensional native float32 array for ``step`` or
            a float64 array for ``accumulated`` and ``total``, in requested order.
            ``observation_valid`` is a separate boolean array in the same order,
            or None without an explicit mask; off-grid support is false.
            Support never rewrites raw values. Valid zero is dry, unknown support
            is never inferred from zero, and NaNs propagate through later prefixes.

        Notes
        -----
        A scoped read-only mapping supplies bounded gathers of selected native
        pixels, not a full-footprint copy or a scan of unsampled pixels. One checked
        file handle and its mapping close before return, including on errors.
        Step float32 bits are unchanged. Accumulation starts at float64 zero and
        adds selected float32 values sequentially in source interval order,
        exactly as ``accumulated``. ``max_steps`` bounds intervals actually read:
        one for ``step``, ``frame_index + 1`` for ``accumulated``, all for ``total``.
        Coordinates require integers, excluding booleans. No spatial projection,
        resampling, unit conversion or scientific weighting is performed.
        """
        from mmap import ACCESS_READ, mmap

        storm = self.storm(storm_index)
        if not isinstance(mode, str) or mode not in ("step", "accumulated", "total"):
            raise ValueError("mode must be 'step', 'accumulated' or 'total'.")
        if mode == "total":
            if frame_index is not None:
                raise ValueError("frame_index must be None for mode='total'.")
            last = storm.steps - 1
        else:
            last = _integer(frame_index, "frame_index", 0, storm.steps - 1)
        self._steps(1 if mode == "step" else last + 1)
        indices = []
        try:
            pairs = iter(coordinates)
        except TypeError:
            raise TypeError("coordinates must be an iterable of (row, column) pairs.") from None
        for i, pair in enumerate(pairs):
            if i >= self._max_cells:
                raise ValueError(f"coordinates exceeds max_cells={self._max_cells}.")
            if not isinstance(pair, (tuple, list, np.ndarray)) or len(pair) != 2:
                raise ValueError(f"coordinates[{i}] must be a (row, column) pair.")
            row = _integer(pair[0], f"coordinates[{i}][0]", 0, storm.rows - 1)
            column = _integer(pair[1], f"coordinates[{i}][1]", 0, storm.columns - 1)
            indices.append(row * storm.columns + column)
        indices = np.asarray(indices, dtype=np.int64)
        cells = storm.rows * storm.columns
        base = self._header.payload_offset + storm.block_offset
        support = None
        with self._open() as handle, mmap(handle.fileno(), 0, access=ACCESS_READ) as mapped:
            decoded = None if storm.encoded_bytes is None else self._decoded(handle, storm)

            def frame_cells(frame):
                """One interval's footprint cells: a view of the mapping, or of the decoded block."""
                if decoded is not None:
                    return decoded[frame * cells:(frame + 1) * cells]
                return np.ndarray((cells,), dtype="<f4", buffer=mapped, offset=base + 4 * frame * cells)

            if self._header.data_valid is not None:
                grid = self._header.grid
                rows = indices // storm.columns + storm.footprint_row
                columns = indices % storm.columns + storm.footprint_column
                inside = (rows >= 0) & (rows < grid.rows) & (columns >= 0) & (columns < grid.columns)
                positions = rows[inside] * grid.columns + columns[inside]
                offset = self._header.payload_offset + self._header.data_valid.offset
                values = np.ndarray((grid.rows * grid.columns,), dtype="<f8", buffer=mapped,
                                    offset=offset)[positions]
                if not np.all((values == 0) | (values == 1)):
                    raise ValueError("data_valid must hold only zero or one.")
                support = np.zeros(indices.size, dtype=bool)
                support[inside] = values != 0
            if mode == "step":
                depths = frame_cells(last)[indices]
            else:
                depths = np.zeros(indices.size, dtype=np.float64)
                with np.errstate(invalid="ignore"):
                    for frame in range(last + 1):
                        depths += frame_cells(frame)[indices]
        return {"depths": depths, "observation_valid": support}

    def summary(self, storm_index: int, *, window: tuple[int, int, int, int] | None = None) -> dict:
        """Scan a bounded window for a source-clock hyetograph and fixed display extrema.

        Parameters
        ----------
        storm_index : int
            Zero-based catalog index.
        window : tuple of int, optional
            Footprint-local bottom-row spatial window, as in ``frame``.

        Returns
        -------
        dict
            ``step_mean`` is the equally weighted spatial mean incremental depth,
            evaluated by RMC.Numerics, with one value per actual interval. It is a
            footprint/window diagnostic, not a basin-average rainfall series.
            ``step_minimum/maximum`` span all incremental pixels;
            ``accumulated_minimum/maximum`` span all inclusive prefix maps;
            ``total_minimum/maximum`` span the final total map. Every value uses
            declared depth units; NaNs propagate, never become dry observations.

            Additive display fields are ``display_step_minimum/maximum``,
            ``display_accumulated_minimum/maximum`` and ``display_total_minimum/maximum``.
            They exclude nonfinite values and explicit invalid-mask pixels, return
            None without finite support, and retain valid zero rainfall. Prefixes
            use the raw accumulation, so a missing prefix remains unavailable.
            ``display_step_mean`` is a float64 array of the equally weighted mean
            over contributing finite pixels per interval, using RMC.Numerics;
            zero-contributor intervals are NaN. ``display_step_observed_count``
            gives that interval's denominator as an int64 array. The denominator
            can change between intervals and does not imply full-window coverage.
            ``display_support_basis`` is ``explicit-validity-mask-and-finite`` or
            ``finite-only-no-explicit-mask``; absent masks never establish known
            observation support. These fields never alter the raw means/extrema.
        """
        storm = self.storm(storm_index)
        self._steps(storm.steps)
        bounds = self._window(storm, window)
        support = self.validity(storm_index, window=bounds)
        observed = np.ones(bounds[2:], dtype=bool) if support is None else support
        total = np.zeros(bounds[2:], dtype=np.float64)
        means = np.empty(storm.steps, dtype=np.float64)
        display_means = np.full(storm.steps, np.nan, dtype=np.float64)
        display_counts = np.empty(storm.steps, dtype=np.int64)
        step_min, step_max, acc_min, acc_max = np.inf, -np.inf, np.inf, -np.inf
        display_step_min, display_step_max = np.inf, -np.inf
        display_acc_min, display_acc_max = np.inf, -np.inf
        with self._open() as handle:
            for frame in range(storm.steps):
                values = self._frame(handle, storm, frame, bounds)
                total += values
                means[frame] = mean(values.ravel().astype(np.float64))
                step_min, step_max = np.minimum(step_min, values.min()), np.maximum(step_max, values.max())
                acc_min, acc_max = np.minimum(acc_min, total.min()), np.maximum(acc_max, total.max())
                finite_steps = values[observed & np.isfinite(values)]
                display_counts[frame] = finite_steps.size
                if finite_steps.size:
                    display_means[frame] = mean(finite_steps.astype(np.float64))
                    display_step_min = min(display_step_min, float(finite_steps.min()))
                    display_step_max = max(display_step_max, float(finite_steps.max()))
                finite_prefix = total[observed & np.isfinite(total)]
                if finite_prefix.size:
                    display_acc_min = min(display_acc_min, float(finite_prefix.min()))
                    display_acc_max = max(display_acc_max, float(finite_prefix.max()))
        return {"step_mean": means, "step_minimum": float(step_min), "step_maximum": float(step_max),
                "accumulated_minimum": float(acc_min), "accumulated_maximum": float(acc_max),
                "total_minimum": float(total.min()), "total_maximum": float(total.max()),
                "display_step_minimum": None if display_step_min == np.inf else display_step_min,
                "display_step_maximum": None if display_step_max == -np.inf else display_step_max,
                "display_accumulated_minimum": None if display_acc_min == np.inf else display_acc_min,
                "display_accumulated_maximum": None if display_acc_max == -np.inf else display_acc_max,
                "display_total_minimum": float(finite_prefix.min()) if finite_prefix.size else None,
                "display_total_maximum": float(finite_prefix.max()) if finite_prefix.size else None,
                "display_step_mean": display_means, "display_step_observed_count": display_counts,
                "display_support_basis": ("finite-only-no-explicit-mask" if support is None
                                          else "explicit-validity-mask-and-finite")}
