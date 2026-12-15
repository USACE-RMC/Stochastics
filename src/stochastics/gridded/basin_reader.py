"""Build sparse fixed-basin archive plans and read bounded blocks of native precipitation counts."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import operator

import numpy as np

from stochastics.gridded.basin_geometry import BasinDefinition
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.conventions import FILL_VALUE
from stochastics.gridded.scan import parse_hour, scan_chunk_keys
from stochastics.gridded.stamps import StampReader, read_store_coordinates
from stochastics.gridded.aorc import PRECIPITATION_VARIABLE, chunk_keys

__all__ = ["BasinBlockReader", "basin_chunk_keys"]


def basin_chunk_keys(
    cache: ChunkCache,
    basin: BasinDefinition,
    first_start: str | np.datetime64,
    last_start: str | np.datetime64,
    duration_h: int,
    *,
    variable: str = PRECIPITATION_VARIABLE,
) -> dict[int, list[str]]:
    """Plan only archive tiles intersecting positive basin support.

    Parameters
    ----------
    cache : ChunkCache
        Cache with metadata and coordinates for every touched store.
    basin : BasinDefinition
        Prepared basin grid and mask.
    first_start : str or numpy.datetime64
        First whole-hour window start, inclusive.
    last_start : str or numpy.datetime64
        Last whole-hour window start, inclusive.
    duration_h : int
        Positive window duration in hours.
    variable : str, default ``"APCP_surface"``
        The array to plan, ``PRECIPITATION_VARIABLE`` or ``TEMPERATURE_VARIABLE``; another array
        must share the precipitation array's shape, chunking and key separator.

    Returns
    -------
    dict of int to list of str
        Sorted keys of ``variable`` by store year; no chunks are read.

    Raises
    ------
    ValueError
        If dates, geometry, or archive coordinate alignment are invalid.
    LookupError
        If a touched store has not been probed.
    """
    return _basin_chunk_plan(cache, basin, first_start, last_start, duration_h, variable=variable)[0]


def _basin_chunk_plan(cache, basin, first_start, last_start, duration_h, *, variable=PRECIPITATION_VARIABLE):
    """Return the keys of ``variable`` and the coordinate objects establishing their alignment."""
    plan = scan_chunk_keys(cache, basin.grid.window, first_start, last_start, duration_h)
    rows, cols = np.divmod(basin.cell_indices, basin.grid.columns)
    result = {}
    entries = set()
    for year, keys in plan.items():
        coords = read_store_coordinates(cache, year)
        coordinate_keys = [".zmetadata"]
        for name in ("latitude", "longitude", "time"):
            axis = coords.metadata.array(name)
            coordinate_keys.extend(chunk_keys(axis, [(0, axis.shape[0])]))
        entries.update((year, key, cache.object_record(year, key).sha256) for key in coordinate_keys)
        g = basin.grid
        lat = coords.latitude[g.lat_index0 : g.lat_index0 + g.rows]
        lon = coords.longitude[g.lon_index0 : g.lon_index0 + g.columns]
        if not (
            np.allclose(lat, g.lat_first + np.arange(g.rows) * g.resolution_y, atol=1e-9, rtol=0)
            and np.allclose(lon, g.lon_first + np.arange(g.columns) * g.resolution_x, atol=1e-9, rtol=0)
        ):
            raise ValueError(f"Archive coordinates in {year} do not align with the prepared basin.")
        spec = coords.metadata.array("APCP_surface")
        tiles = set(zip((rows + g.lat_index0) // spec.chunks[1], (cols + g.lon_index0) // spec.chunks[2]))
        selected = [
            key
            for key in keys
            if tuple(map(int, key.removeprefix("APCP_surface/").split(spec.dimension_separator)[1:])) in tiles
        ]
        if variable != PRECIPITATION_VARIABLE:
            other = coords.metadata.array(variable)
            if (other.shape, other.chunks, other.dimension_separator) != (spec.shape, spec.chunks,
                                                                         spec.dimension_separator):
                raise ValueError(f"The {variable} array of the {year} store is not laid out like its precipitation "
                                 "array.")
            selected = [variable + key.removeprefix(PRECIPITATION_VARIABLE) for key in selected]
        result[year] = selected
    return result, tuple(sorted(entries))


class BasinBlockReader:
    """Read bounded hourly count blocks in the basin's sparse cell order.

    Parameters
    ----------
    cache : ChunkCache
        Existing source cache; network access is never performed.
    basin : BasinDefinition
        Basin and sparse cell order.
    years : iterable of int
        Only these store snapshot entries may be read.
    variable : str, default ``"APCP_surface"``
        The 16-bit count array to read, for example ``TEMPERATURE_VARIABLE``.

    Notes
    -----
    Each instance belongs to one worker. Missing observations retain the native
    fill count; active zero-rainfall cells retain zero. Existing decompression,
    digest verification, and decoded-block reuse are provided by StampReader.
    """

    def __init__(self, cache: ChunkCache, basin: BasinDefinition, *, years: Iterable[int],
                 variable: str = PRECIPITATION_VARIABLE) -> None:
        """Bind a worker-local reader with a copy of the positive-support mask."""
        self._basin = basin
        self._reader = StampReader(cache, basin.grid.window, variable=variable, years=years,
                                   active_cells=basin.fractions > 0)

    def blocks(
        self, first_stamp: str | np.datetime64, last_stamp: str | np.datetime64, *, block_hours: int = 144
    ) -> Iterator[tuple[np.datetime64, np.ndarray]]:
        """Yield consecutive blocks and their first end-of-hour stamps.

        Parameters
        ----------
        first_stamp : str or numpy.datetime64
            First whole-hour source stamp, inclusive.
        last_stamp : str or numpy.datetime64
            Last whole-hour source stamp, inclusive.
        block_hours : int, default 144
            Maximum hours in a returned block.

        Yields
        ------
        tuple of numpy.datetime64 and numpy.ndarray
            First stamp and int16 ``(hours, positive_cells)`` counts.

        Raises
        ------
        ValueError
            If dates or block_hours are invalid.
        MissingChunkError
            If a needed source chunk has not been cached or recorded absent.
        """
        first = parse_hour(str(first_stamp))
        last = parse_hour(str(last_stamp))
        if isinstance(block_hours, bool) or operator.index(block_hours) < 1 or last < first:
            raise ValueError("block_hours must be positive and last_stamp must not precede first_stamp.")
        hour = np.timedelta64(3600, "s")
        stamp = first
        while stamp <= last:
            count = min(operator.index(block_hours), int((last - stamp) / hour) + 1)
            values = np.full((count, self._basin.cell_indices.size), FILL_VALUE, dtype=np.int16)
            for offset in range(count):
                frame = self._reader.frame(stamp + offset * hour)
                if frame is not None:
                    values[offset] = frame.ravel()[self._basin.cell_indices]
            yield stamp, values
            stamp += count * hour

    def input_entries(self) -> frozenset[tuple[int, str, str]]:
        """Return the source objects read by this worker.

        Returns
        -------
        frozenset of tuple
            ``(year, key, digest)`` entries for checkpoint validation.
        """
        return self._reader.input_entries()
