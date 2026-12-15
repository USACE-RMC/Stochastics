"""The nominal pair measure of a prepared kernel binding, in pure Python.

``TranspositionDepthTable`` is the immutable
table of every (storm, placement) pair in catalog then placement order with its whole-block or
peak-duration depth, its peak start and its nominal probability ``a_j / (sum(a) * |V_j|)``, two
SHA-256 identities and the exact weighted survival at a threshold.

Depths at a critical duration go through ``find_peak`` of the pair's basin-average hyetograph;
the whole-block depth is the kernels' basin-average depth at multiplier 1. The nominal
probabilities are ``((1 / Y_j) / max_k(1 / Y_k)) / sum_k((1 / Y_k) / max(1 / Y)) / |V_j|`` with the
sums taken in storm order (``1 / Y_j`` read as ``(1 / Y_j) * s_j`` on a selection-weighted
catalog, which leaves an unweighted catalog's masses bit for bit), and ``survival`` is a
compensated (Kahan) sum over the pairs in table
order, clamped to [0, 1]. Every operation follows a fixed order, so the tables, survivals
and fingerprints are reproducible bit for bit.

The context fingerprint binds the catalog content, the geometry, the placement order, the
duration and the metric algorithm; the metric fingerprint uses the rainfall fingerprint
instead of the content fingerprint, so a table can be rebound after a probability-only
catalog edit (a new rate or new exposure years) without re-evaluating the pair metrics.

The parametric path builds its table with ``method="fft"`` instead: each storm's hourly fields are cross-correlated
with the watershed weights by real FFTs (``stochastics.gridded.placement``), giving every placement's basin-average
hyetograph to round-off (about the machine epsilon times the storm's largest weighted sums), and the same peak metric
reads it. Pair order, nominal probabilities and dry pairs are the generic table's exactly; ``pair_peaks`` returns the
exact-order depth and peak start of any pair, which is what every drawn event's multiplier, target and basin depth
are computed from. The method is bound into both fingerprints.

A table is built once per study and reused: ``save`` writes it to a depth-table cache file (contract
``stochastics.transposition.depth-table`` 1.0, the "Pair depth table cache" section of the data contracts), ``load``
restores it for kernels of the same binding, refusing a file whose context fingerprint, duration, method, array
digests or pair structure disagree, and ``cached`` keeps one file per context fingerprint in a folder. The exact
depths an ``fft`` table has evaluated for drawn pairs are kept beside it the same way (``save_exact_pairs``,
``load_exact_pairs``, read back by ``cached``), so a study evaluates each drawn pair once, not once per run.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import operator
import os
import secrets
import struct
import threading
import zipfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.lib.format

from stochastics._kernels import transposition as _compiled
from stochastics._platform import replace_with_retry
from stochastics._version import __version__
from stochastics.gridded.placement import KernelSpectrum, correlate_all_placements, fft_pad_shape, kernel_spectrum
from stochastics.catalog.catalog import StormCatalog
from stochastics.identity import canonical_json_bytes
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import ALGORITHM_VERSION

__all__ = ["DEPTH_METHODS", "DEPTH_TABLE_CONTRACT", "DEPTH_TABLE_CONTRACT_VERSION", "EXACT_PAIRS_CONTRACT",
           "EXACT_PAIRS_CONTRACT_VERSION", "EXCEEDANCE_CONVENTIONS", "TranspositionDepthTable", "context_fingerprint"]

DEPTH_METHODS: tuple[str, ...] = ("exact", "fft")
"""How pair depths are evaluated: ``exact``, cell-by-cell sums in a fixed order, or ``fft``, FFT correlation (round-off)."""

EXCEEDANCE_CONVENTIONS: tuple[str, ...] = ("strict", "inclusive")
"""The survival conventions; a token's index is its ``ExceedanceConvention`` code."""

DEPTH_TABLE_CONTRACT: str = "stochastics.transposition.depth-table"
"""The contract identifier of the depth-table cache file."""

DEPTH_TABLE_CONTRACT_VERSION: str = "1.0"
"""The contract version ``save`` writes; ``load`` accepts major version 1."""

EXACT_PAIRS_CONTRACT: str = "stochastics.transposition.exact-pairs"
"""The contract identifier of the exact-pair cache file of an ``fft`` table."""

EXACT_PAIRS_CONTRACT_VERSION: str = "1.0"
"""The contract version ``save_exact_pairs`` writes; ``load_exact_pairs`` accepts major version 1."""

_CACHE_SUFFIX = ".depth-table.npz"
_EXACT_SUFFIX = ".exact-pairs.npz"
_ARRAYS = ("storm_indices", "placement_indices", "depths", "peak_start_hours", "nominal_probabilities",
           "storm_depth_scans")
_EXACT_ARRAYS = ("pair_indices", "depths", "peak_start_hours")
_MANIFEST = "manifest"
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_ZIP_CREATE_SYSTEM = 3
_ZIP_EXTERNAL_ATTR = 0o644 << 16

_DOUBLE = struct.Struct("<d")
_INT64 = struct.Struct("<q")

_FFT_STEPS = 16
"""Hourly fields transformed at once per storm by the FFT builder (bounds each worker's buffers)."""

_FFT_WORKERS = min(8, os.cpu_count() or 1)
"""Storms the FFT builder evaluates at once, one thread each (the transforms release the GIL)."""

_FFT_TINY = 1e-12
"""Wet pairs whose FFT depth is at most this fraction of their storm's deepest pair are evaluated exactly."""


def _method(method: object) -> str:
    """Return a checked ``DEPTH_METHODS`` token."""
    if method not in DEPTH_METHODS:
        raise ValueError(f"method must be one of {DEPTH_METHODS}; got {method!r}.")
    return str(method)


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return an array with its write flag cleared."""
    array.flags.writeable = False
    return array


def _shared(values: object, dtype: type) -> np.ndarray:
    """Return a read-only array of the dtype, sharing an input that already is one (the reference by-reference rule)."""
    array = np.asarray(values, dtype=dtype)
    if array is values and not array.flags.writeable:
        return array
    return _read_only(np.array(array, dtype=dtype, copy=True))


def context_fingerprint(kernels: ResponseKernels, critical_duration_hours: float | None,
                        rainfall_only: bool = False, method: str = "exact") -> str:
    """Hash the complete numerical binding of a depth table without enumerating depths.

    The SHA-256 of the UTF-8 prefix (``sst-pair-depth-v1:`` or ``sst-pair-metric-v1:``, with
    ``fft-`` before ``v1`` for an FFT table, the metric algorithm version and the catalog's
    content or rainfall fingerprint), then the
    duration (-1 for whole blocks) as a little-endian double, the watershed cell count and the
    region's anchor row and column as little-endian int64, each watershed cell index (int64)
    with its weight (double), and each storm's placement count followed by its placements
    (int64), in catalog order.

    Parameters
    ----------
    kernels : ResponseKernels
        The kernels; prepared here when needed.
    critical_duration_hours : float or None
        The critical duration, or None for whole-block depths.
    rainfall_only : bool, default False
        True excludes the rate and exposure settings (the metric fingerprint).
    method : {"exact", "fft"}, default "exact"
        The table's depth method (``DEPTH_METHODS``).

    Returns
    -------
    str
        The 64-character lower-case hexadecimal identity.

    Raises
    ------
    TypeError
        If ``kernels`` is not a ``ResponseKernels``.
    ValueError
        If the method is unknown.
    """
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
    tag = "" if _method(method) == "exact" else "fft-"
    kernels.prepare()
    catalog = kernels.catalog
    digest = hashlib.sha256()
    prefix = f"sst-pair-metric-{tag}v1:" if rainfall_only else f"sst-pair-depth-{tag}v1:"
    identity = catalog.rainfall_fingerprint if rainfall_only else catalog.content_fingerprint
    digest.update((prefix + ALGORITHM_VERSION + ":" + identity).encode("utf-8"))
    digest.update(_DOUBLE.pack(-1.0 if critical_duration_hours is None else float(critical_duration_hours)))
    watershed = kernels.watershed
    region = kernels.placement_region
    digest.update(_INT64.pack(watershed.count))
    digest.update(_INT64.pack(region.anchor_row))
    digest.update(_INT64.pack(region.anchor_column))
    cells = watershed.cell_indices.astype("<i8")
    weights = watershed.weights.astype("<f8")
    for i in range(watershed.count):
        digest.update(cells[i].tobytes())
        digest.update(weights[i].tobytes())
    for j in range(len(catalog.storms)):
        placements = kernels.valid_placements(j)
        digest.update(_INT64.pack(placements.size))
        digest.update(placements.astype("<i8").tobytes())
    return digest.hexdigest()


def _linq_max(values: Sequence[float]) -> float:
    """Return ``Enumerable.Max`` of doubles: leading NaNs are skipped, later NaNs ignored, all-NaN gives NaN."""
    position = 0
    while position < len(values) and math.isnan(values[position]):
        position += 1
    if position == len(values):
        return math.nan
    maximum = values[position]
    for value in values[position + 1:]:
        if value > maximum:
            maximum = value
    return maximum


def _nominal_probabilities(catalog: StormCatalog, storm_indices: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return each pair's nominal mass ``((1/Y_j)/max)/total/|V_j|`` with the reference sums in storm order.

    On a selection-weighted catalog the rate ``1/Y_j`` is the selection rate ``(1/Y_j) * s_j``.
    """
    rates = [catalog.selection_rate(j) for j in range(len(catalog.storms))]
    maximum = _linq_max(rates)
    total = 0.0
    for rate in rates:
        total += rate / maximum
    # A pair's mass depends only on its storm, so each storm's value is formed once, in a fixed
    # operation order, and repeated over its pairs.
    per_storm = np.zeros(len(rates), dtype=np.float64)
    for j in np.unique(storm_indices).tolist():
        per_storm[j] = (rates[j] / maximum) / total / int(counts[j])
    return per_storm[storm_indices]


def _raise_peak_status(status: np.ndarray) -> None:
    """Raise ``find_peak``'s error for the first failing pair of a status array, if any."""
    failed = np.flatnonzero(status != _compiled.PEAK_OK)
    if failed.size:
        code = int(status[failed[0]])
        if code == _compiled.PEAK_INVALID_RECORD:
            raise ValueError("depths must be finite and non-negative; missing data are not dry rainfall.")
        if code == _compiled.PEAK_RATIO:
            raise ValueError("duration_hours: the duration ratio is not representable.")
        raise ValueError("The peak rainfall depth exceeds the numeric range.")


def _peak_depths(kernels: ResponseKernels, storm_index: int, storm: object, duration: float, depths: np.ndarray,
                 starts: np.ndarray, positions: np.ndarray | None = None) -> None:
    """Write one storm's peak-duration depths and starts into the table slices.

    The fused compiled kernel evaluates, per placement, the basin-average hyetograph that
    ``ResponseKernels.write_basin_average_hyetograph`` writes and the ``find_peak`` metric of it,
    with the same operations in the same order; a failing pair raises ``find_peak``'s error.
    ``positions`` selects placements by their position in the storm's placement set (default all);
    each placement's value is independent of the others, so a selection gives the same bits.
    """
    row_offsets, column_offsets = kernels.placement_offsets(storm_index)
    if positions is not None:
        row_offsets, column_offsets = row_offsets[positions], column_offsets[positions]
    rows, columns = kernels.watershed_rows, kernels.watershed_columns
    status = np.empty(depths.size, dtype=np.int8)
    if positions is not None:
        # A selection reads the step-major block in place (no window transpose); same sums, same bits.
        _compiled.selected_peak_depths(storm.block.reshape(storm.steps, -1), kernels.watershed_weighted, rows,
                                       columns, row_offsets, column_offsets, storm.footprint_columns,
                                       kernels.watershed_weight_sum, float(storm.step_hours), duration, depths,
                                       starts, status)
        _raise_peak_status(status)
        return
    # Only the footprint window the placed watershed can read is needed; transposing it to
    # (cell, step) order lets the kernel stream each cell's series contiguously.
    first_row = int(row_offsets.min() + rows.min())
    first_column = int(column_offsets.min() + columns.min())
    stop_row = int(row_offsets.max() + rows.max()) + 1
    stop_column = int(column_offsets.max() + columns.max()) + 1
    block_by_cell = _compiled.window_by_cell(
        storm.block.reshape(storm.steps, storm.footprint_rows, storm.footprint_columns), first_row, stop_row,
        first_column, stop_column)
    _compiled.peak_depths(block_by_cell, kernels.watershed_weighted, rows, columns, row_offsets - first_row,
                          column_offsets - first_column, stop_column - first_column, kernels.watershed_weight_sum,
                          float(storm.step_hours), duration, depths, starts, status)
    _raise_peak_status(status)


class _FftKernel:
    """The watershed weights on their bounding box, with the conjugated spectra of each storm window shape.

    ``weights`` holds the climatology-premultiplied watershed weights at ``(row - min_row, column - min_column)``;
    ``support`` marks its positive cells. Spectra are built in the calling thread before the workers start.
    """

    def __init__(self, kernels: ResponseKernels) -> None:
        rows, columns = kernels.watershed_rows, kernels.watershed_columns
        self.min_row, self.min_column = int(rows.min()), int(columns.min())
        weights = np.zeros((int(rows.max()) - self.min_row + 1, int(columns.max()) - self.min_column + 1))
        np.add.at(weights, (rows - self.min_row, columns - self.min_column), kernels.watershed_weighted)
        self.weights = weights
        self.support = weights > 0.0
        self._spectra: dict[tuple[int, int], tuple[KernelSpectrum, KernelSpectrum]] = {}

    def spectra(self, shape: tuple[int, int]) -> tuple[KernelSpectrum, KernelSpectrum]:
        """Return the weight and support spectra for fields of one window shape."""
        found = self._spectra.get(shape)
        if found is None:
            pad = fft_pad_shape(shape, [self.weights.shape])
            found = (kernel_spectrum(self.weights, shape, pad), kernel_spectrum(self.support, shape, pad))
            self._spectra[shape] = found
        return found


def _fft_window(kernels: ResponseKernels, storm_index: int, kernel: _FftKernel) -> tuple[slice, slice, np.ndarray,
                                                                                            np.ndarray]:
    """Return a storm's footprint window (row and column slices) and each placement's surface row and column."""
    row_offsets, column_offsets = kernels.placement_offsets(storm_index)
    first_row, first_column = int(row_offsets.min()), int(column_offsets.min())
    height, width = kernel.weights.shape
    rows = slice(first_row + kernel.min_row, int(row_offsets.max()) + kernel.min_row + height)
    columns = slice(first_column + kernel.min_column, int(column_offsets.max()) + kernel.min_column + width)
    return rows, columns, row_offsets - first_row, column_offsets - first_column


def _fft_peak_depths(kernels: ResponseKernels, storm_index: int, storm: object, duration: float, kernel: _FftKernel,
                     depths: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Write one storm's FFT peak-duration depths and starts; return the positions that need an exact evaluation.

    Every hourly field of the storm's window is cross-correlated with the watershed weights (``_FFT_STEPS`` fields a
    transform), each placement's surface values form its basin-average hyetograph (divided by the weight sum, round-off
    below zero set to zero), and ``find_peak`` reads it. A pair is dry, depth and start exactly zero as the exact
    sums give, when no positive watershed weight lands on a cell with rain (an integer count by FFT, read at one
    half). The wet pairs whose depth is at most ``_FFT_TINY`` of the storm's deepest pair are returned.
    """
    window_rows, window_columns, surface_rows, surface_columns = _fft_window(kernels, storm_index, kernel)
    footprint = (storm.footprint_rows, storm.footprint_columns)
    block = storm.block.reshape((storm.steps, *footprint))[:, window_rows, window_columns]
    weights, support = kernel.spectra(block.shape[1:])
    series = np.zeros((surface_rows.size, storm.steps), dtype=np.float64)
    # A dry hour of the window correlates to exact zeros, so only the wet hours are transformed.
    wet_steps = np.flatnonzero(block.reshape(storm.steps, -1).any(axis=1))
    for first in range(0, wet_steps.size, _FFT_STEPS):
        steps = wet_steps[first:first + _FFT_STEPS]
        surfaces = correlate_all_placements(block[steps].astype(np.float64), weights)
        series[:, steps] = surfaces[:, surface_rows, surface_columns].T
    series /= kernels.watershed_weight_sum
    np.maximum(series, 0.0, out=series)
    status = np.empty(depths.size, dtype=np.int8)
    _compiled.series_peaks(series, float(storm.step_hours), duration, depths, starts, status)
    _raise_peak_status(status)
    wet_field = kernels.collapsed_field(storm_index).reshape(footprint)[window_rows, window_columns] > 0.0
    counts = correlate_all_placements(wet_field.astype(np.float64)[None], support)[0]
    dry = counts[surface_rows, surface_columns] < 0.5
    depths[dry] = 0.0
    starts[dry] = 0.0
    return np.flatnonzero(~dry & (depths <= _FFT_TINY * float(depths.max(initial=0.0))))


def _fft_table(kernels: ResponseKernels, duration: float, offsets: np.ndarray, depths: np.ndarray,
               starts: np.ndarray) -> None:
    """Fill the FFT table's depths and starts, storm segments ``offsets[j]:offsets[j + 1]``, storms on threads.

    The kernel spectra are built here, before the workers start; the wet pairs at round-off scale are then
    evaluated exactly, storm by storm, in the calling thread (the exact kernel is a parallel region).
    """
    catalog = kernels.catalog
    kernel = _FftKernel(kernels)
    storms = [j for j in range(len(catalog.storms)) if offsets[j + 1] > offsets[j]]
    for j in storms:
        rows, columns, _, _ = _fft_window(kernels, j, kernel)
        kernel.spectra((rows.stop - rows.start, columns.stop - columns.start))

    def evaluate(j: int) -> np.ndarray:
        first, stop = int(offsets[j]), int(offsets[j + 1])
        return _fft_peak_depths(kernels, j, catalog.storms[j], duration, kernel, depths[first:stop],
                                starts[first:stop])

    with ThreadPoolExecutor(max_workers=_FFT_WORKERS) as pool:
        tiny = list(pool.map(evaluate, storms))
    for j, positions in zip(storms, tiny, strict=True):
        if positions.size:
            first = int(offsets[j])
            exact_depths = np.empty(positions.size, dtype=np.float64)
            exact_starts = np.empty(positions.size, dtype=np.float64)
            _peak_depths(kernels, j, catalog.storms[j], duration, exact_depths, exact_starts, positions)
            depths[first + positions] = exact_depths
            starts[first + positions] = exact_starts


def _array_bytes(array: np.ndarray) -> bytes:
    """Return the ``.npy`` bytes of an array (format 1.0, no pickled objects): what the digest covers."""
    buffer = io.BytesIO()
    numpy.lib.format.write_array(buffer, np.ascontiguousarray(array), version=(1, 0), allow_pickle=False)
    return buffer.getvalue()


def _read_cache(path: Path, contract: str = DEPTH_TABLE_CONTRACT, version_major: str = DEPTH_TABLE_CONTRACT_VERSION,
                members: tuple[str, ...] = _ARRAYS, kind: str = "a depth-table cache"
                ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read a cache archive: the checked manifest and every array, each checked against its recorded digest."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if sorted(names) != sorted(f"{name}.npy" for name in (*members, _MANIFEST)):
                raise ValueError(f"members {sorted(names)}")
            payloads = {name[:-4]: archive.read(name) for name in names}
        decoded = {name: numpy.lib.format.read_array(io.BytesIO(payload), allow_pickle=False)
                   for name, payload in payloads.items()}
        manifest = json.loads(bytes(decoded[_MANIFEST].astype(np.uint8)).decode("utf-8"))
    except (OSError, EOFError, ValueError, zipfile.BadZipFile, UnicodeDecodeError) as error:
        raise ValueError(f"{path} is not {kind}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("contract") != contract:
        raise ValueError(f"{path} is not {kind}: contract "
                         f"{manifest.get('contract') if isinstance(manifest, dict) else None!r}.")
    version = manifest.get("version")
    if not isinstance(version, str) or version.split(".")[0] != version_major.split(".")[0]:
        raise ValueError(f"{path} has version {version!r}; this reader implements major version "
                         f"{version_major.split('.')[0]}.")
    records = manifest.get("arrays")
    for name in members:
        record = records.get(name) if isinstance(records, dict) else None
        if not isinstance(record, dict) or hashlib.sha256(payloads[name]).hexdigest() != record.get("sha256"):
            raise ValueError(f"{path}: the {name} member does not reproduce its recorded digest; the file is corrupt.")
    return manifest, {name: decoded[name] for name in members}


def _publish(destination: Path, members: dict[str, bytes]) -> None:
    """Write ``.npy`` members as a deterministic uncompressed ZIP archive, by atomic replacement of a sibling file.

    Each member carries ZIP64 headers and is dated 1980-01-01T00:00:00 with host system 3 and permissions 0644, so
    equal members give identical bytes on every platform.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Unique per process, thread and call: two writers of one destination never share a partial.
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.{threading.get_ident()}."
                                      f"{secrets.token_hex(8)}.partial")
    try:
        with open(temporary, "wb") as handle:
            with zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED) as archive:
                for name, payload in members.items():
                    info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE_TIME)
                    info.create_system = _ZIP_CREATE_SYSTEM
                    info.external_attr = _ZIP_EXTERNAL_ATTR
                    with archive.open(info, "w", force_zip64=True) as member:
                        member.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        replace_with_retry(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


class TranspositionDepthTable:
    """The immutable nominal pair measure with whole-block or peak-duration depths.

    Build it with ``create`` (the evaluation) or the constructor (restored arrays); the arrays
    are read-only and may be shared between workers. Pair order is catalog then placement order.

    Parameters
    ----------
    kernels : ResponseKernels
        The prepared kernels the table binds (the catalog, geometry and placements).
    critical_duration_hours : float or None
        The critical duration in hours, or None for whole-block totals.
    storm_indices : numpy.ndarray
        The catalog storm index of every pair.
    placement_indices : numpy.ndarray
        The placement index of every pair.
    depths : numpy.ndarray
        The pair depths in the catalog's unit.
    peak_start_hours : numpy.ndarray
        The earliest peak-window starts (zero for whole-block totals).
    nominal_probabilities : numpy.ndarray
        The nominal mass of every pair.
    method : {"exact", "fft"}, default "exact"
        How the depths were evaluated (``DEPTH_METHODS``); an ``fft`` table needs a critical duration.

    See Also
    --------
    stochastics.transposition.enumeration.TranspositionEnumeration : The depth-sorted ladders of the same measure.

    Notes
    -----
    An ``fft`` table's ``depths``, ``peak_start_hours``, ``survival`` and ``copy_rows`` carry the FFT round-off
    (about the machine epsilon times the storm's largest weighted sums); its dry pairs are exactly zero. Ranking
    pairs into bands reads these depths, so a pair within round-off of a band edge may fall in the neighbouring
    band: the pattern eligibility of that pair changes, never a depth, a multiplier or an AEP, because every drawn
    pair's depth and start come from ``pair_peaks``.

    Examples
    --------
    >>> from datetime import datetime
    >>> import numpy as np
    >>> from stochastics.catalog import CatalogStorm, StormCatalog
    >>> from stochastics.geometry import CellWeightMask, Grid, valid_placements
    >>> from stochastics.transposition.kernels import ResponseKernels
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    >>> storms = [CatalogStorm(np.array([[[0, 2]], [[10, 0]], [[8, 0]]], dtype=np.float32), 0, 0, 1.0,
    ...                        datetime(2000, 1, 1), 0, 0, 18.0, 10.0),
    ...           CatalogStorm(np.array([[[4, 0]], [[4, 0]], [[0, 6]]], dtype=np.float32), 0, 0, 1.0,
    ...                        datetime(2001, 1, 1), 0, 0, 8.0, 20.0)]
    >>> catalog = StormCatalog(grid, storms, 40.0, 3.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    >>> basin = CellWeightMask(grid, [0], [1.0], 1.0)
    >>> kernels = ResponseKernels(catalog, basin, valid_placements(basin, CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)))
    >>> table = TranspositionDepthTable.create(kernels, 1.5)
    >>> table.depths.tolist(), table.survival(6.0, "inclusive")
    ([14.0, 2.0, 6.0, 6.0], 0.6666666666666666)
    """

    __slots__ = ("_kernels", "_duration", "_storms", "_placements", "_depths", "_starts", "_mass", "_context",
                 "_metric", "_method", "_exact", "_exact_path")

    def __init__(self, kernels: ResponseKernels, critical_duration_hours: float | None, storm_indices: np.ndarray,
                 placement_indices: np.ndarray, depths: np.ndarray, peak_start_hours: np.ndarray,
                 nominal_probabilities: np.ndarray, method: str = "exact") -> None:
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        method = _method(method)
        if method == "fft" and critical_duration_hours is None:
            raise ValueError("method: an fft table needs a critical duration; whole-block depths are exact only.")
        storms = _shared(storm_indices, np.int64)
        placements = _shared(placement_indices, np.int64)
        values = _shared(depths, np.float64)
        starts = _shared(peak_start_hours, np.float64)
        mass = _shared(nominal_probabilities, np.float64)
        count = storms.size
        for name, array in (("placement_indices", placements), ("depths", values), ("peak_start_hours", starts),
                            ("nominal_probabilities", mass)):
            if array.shape != (count,):
                raise ValueError(f"{name} must be one-dimensional with {count} pairs; got shape {array.shape}.")
        if storms.ndim != 1:
            raise ValueError(f"storm_indices must be one-dimensional; got shape {storms.shape}.")
        self._kernels = kernels
        self._duration = None if critical_duration_hours is None else float(critical_duration_hours)
        self._storms = storms
        self._placements = placements
        self._depths = values
        self._starts = starts
        self._mass = mass
        self._method = method
        # The exact (depth, start) of the pairs ``pair_peaks`` has evaluated; filled by any thread, each entry
        # deterministic, so a race only repeats an evaluation.
        self._exact: dict[int, tuple[float, float]] = {}
        # The exact-pair cache file beside the table's cache file, when ``cached`` restored or built the table.
        self._exact_path: Path | None = None
        self._context = context_fingerprint(kernels, self._duration, method=method)
        # Computed on first use: the rainfall fingerprint behind it reads every block of a catalog loaded
        # without hashing (a verified, memory-mapped blob), which only ``rebind`` needs.
        self._metric: str | None = None

    # -- properties ---------------------------------------------------------------------------

    @property
    def kernels(self) -> ResponseKernels:
        """The prepared kernels the table binds."""
        return self._kernels

    @property
    def catalog(self) -> StormCatalog:
        """The bound catalog, shared read-only."""
        return self._kernels.catalog

    @property
    def critical_duration_hours(self) -> float | None:
        """The critical duration in hours; None denotes whole-block totals."""
        return self._duration

    @property
    def storm_indices(self) -> np.ndarray:
        """Catalog indices in pair order (read-only ``int64``)."""
        return self._storms

    @property
    def placement_indices(self) -> np.ndarray:
        """Placement indices in pair order (read-only ``int64``)."""
        return self._placements

    @property
    def depths(self) -> np.ndarray:
        """Full-basin depths in catalog units (read-only ``float64``)."""
        return self._depths

    @property
    def peak_start_hours(self) -> np.ndarray:
        """Earliest peak-window starts, or zero for whole-block totals (read-only ``float64``)."""
        return self._starts

    @property
    def nominal_probabilities(self) -> np.ndarray:
        """The nominal mass ``a_j / (sum(a) N_j)`` of each pair (read-only ``float64``)."""
        return self._mass

    @property
    def method(self) -> str:
        """How the depths were evaluated: ``exact`` or ``fft`` (``DEPTH_METHODS``)."""
        return self._method

    @property
    def pair_count(self) -> int:
        """The number of pairs."""
        return int(self._depths.size)

    @property
    def context_fingerprint(self) -> str:
        """The identity binding catalog content, geometry, placement order, duration and algorithm."""
        return self._context

    @property
    def metric_fingerprint(self) -> str:
        """The rainfall, geometry and duration identity, excluding the catalog's rate and exposure settings."""
        if self._metric is None:
            self._metric = context_fingerprint(self._kernels, self._duration, rainfall_only=True,
                                               method=self._method)
        return self._metric

    # -- construction -------------------------------------------------------------------------

    @classmethod
    def create(cls, kernels: ResponseKernels, critical_duration_hours: float | None = None, *,
               method: str = "exact") -> TranspositionDepthTable:
        """Prepare the weighted pair depths without storing transposed hyetographs.

        Parameters
        ----------
        kernels : ResponseKernels
            The kernels; the catalog and the composition must validate.
        critical_duration_hours : float, optional
            The critical duration; None, the default, takes the whole-block depths.
        method : {"exact", "fft"}, default "exact"
            ``exact`` evaluates every pair by cell-by-cell sums in a fixed order; ``fft`` evaluates every storm's
            placements at once by FFT correlation (round-off depths; a critical duration is required), storms on
            several threads, with the dry pairs and the wet pairs at round-off scale evaluated exactly.

        Returns
        -------
        TranspositionDepthTable
            The immutable table.

        Raises
        ------
        TypeError
            If ``kernels`` is not a ``ResponseKernels``.
        ValueError
            If the catalog or the transposition geometry is invalid, the duration is not
            positive and finite or exceeds a storm's block, a pair depth is not finite and
            non-negative, or the method is unknown or ``fft`` without a critical duration.
        """
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        method = _method(method)
        if method == "fft" and critical_duration_hours is None:
            raise ValueError("method: an fft table needs a critical duration; whole-block depths are exact only.")
        if not kernels.catalog.validate()[0] or not kernels.validate()[0]:
            raise ValueError("kernels: the catalog and transposition geometry must be valid.")
        catalog = kernels.catalog
        duration = None
        if critical_duration_hours is not None:
            duration = float(critical_duration_hours)
            if (not math.isfinite(duration) or duration <= 0.0
                    or any(storm.steps * storm.step_hours < duration for storm in catalog.storms)):
                raise ValueError("critical_duration_hours: every storm must cover the positive finite critical "
                                 "duration.")
        storm_count = len(catalog.storms)
        counts = np.array([kernels.valid_placements(j).size for j in range(storm_count)], dtype=np.int64)
        total = int(counts.sum())
        storms = np.repeat(np.arange(storm_count, dtype=np.int64), counts)
        placements = (np.concatenate([kernels.valid_placements(j) for j in range(storm_count)])
                      if storm_count else np.zeros(0, dtype=np.int64))
        depths = np.empty(total, dtype=np.float64)
        starts = np.zeros(total, dtype=np.float64)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        if method == "fft":
            _fft_table(kernels, duration, offsets, depths, starts)
        else:
            for j, storm in enumerate(catalog.storms):
                first, stop = int(offsets[j]), int(offsets[j + 1])
                if duration is None:
                    depths[first:stop] = kernels.enumerate_basin_average_depths(j, 1.0)
                elif stop > first:
                    _peak_depths(kernels, j, storm, duration, depths[first:stop], starts[first:stop])
        if not bool(np.all(np.isfinite(depths) & (depths >= 0.0))):
            raise ValueError("kernels: pair depths must be finite and non-negative.")
        mass = _nominal_probabilities(catalog, storms, counts)
        return cls(kernels, duration, storms, placements, depths, starts, mass, method)

    @classmethod
    def from_enumeration(cls, kernels: ResponseKernels, enumeration: object,
                         critical_duration_hours: float | None = None) -> TranspositionDepthTable:
        """Reuse an existing whole-block enumeration as the pair measure in native placement order.

        Each storm's segment is re-sorted by placement index and the
        nominal probabilities are formed as ``create`` forms them, without any rainfall
        evaluation.

        Parameters
        ----------
        kernels : ResponseKernels
            The kernels the enumeration was swept over.
        enumeration : stochastics.transposition.enumeration.TranspositionEnumeration
            The whole-block enumeration of the same kernels.
        critical_duration_hours : float, optional
            A peak duration, allowed only when it exactly equals every stored block's complete
            duration; None, the default, labels the table whole-block.

        Returns
        -------
        TranspositionDepthTable
            The same pair measure in native placement order, with zero peak starts.

        Raises
        ------
        TypeError
            If the arguments are not of the expected types.
        ValueError
            If the enumeration does not belong to the kernels' catalog, a segment does not hold
            the kernels' composed placement set, or the duration does not equal every block's
            complete duration.
        """
        from stochastics.transposition.enumeration import (  # imported here: a cycle otherwise
            TranspositionEnumeration,
            _check_enumeration_depths,
        )

        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        if not isinstance(enumeration, TranspositionEnumeration):
            raise TypeError(f"enumeration must be a TranspositionEnumeration; got {type(enumeration).__name__}.")
        kernels.prepare()
        catalog = kernels.catalog
        if enumeration.catalog is not catalog and enumeration.catalog.content_fingerprint != catalog.content_fingerprint:
            raise ValueError("enumeration: the enumeration belongs to another catalog.")
        duration = None
        if critical_duration_hours is not None:
            duration = float(critical_duration_hours)
            if (not math.isfinite(duration) or duration <= 0.0
                    or any(storm.steps * storm.step_hours != duration for storm in catalog.storms)):
                raise ValueError("critical_duration_hours: a saved block-total enumeration is a peak-duration metric "
                                 "only when every block exactly covers that duration.")
        storm_count = len(catalog.storms)
        offsets = enumeration.segment_offsets
        placements = np.array(enumeration.sorted_placements)
        depths = np.array(enumeration.sorted_depths)
        counts = np.diff(offsets).astype(np.int64)
        for j in range(storm_count):
            start, stop = int(offsets[j]), int(offsets[j + 1])
            order = np.argsort(placements[start:stop], kind="stable")
            placements[start:stop] = placements[start:stop][order]
            depths[start:stop] = depths[start:stop][order]
            if not np.array_equal(placements[start:stop], kernels.valid_placements(j)):
                raise ValueError(f"enumeration: storm {j}'s segment does not hold the kernels' composed placement set; "
                                 "the enumeration was swept over another binding.")
        _check_enumeration_depths(kernels, enumeration, "enumeration")
        storms = np.repeat(np.arange(storm_count, dtype=np.int64), counts)
        mass = _nominal_probabilities(catalog, storms, counts)
        return cls(kernels, duration, storms, placements, depths, np.zeros(depths.size, dtype=np.float64), mass)

    def rebind(self, kernels: ResponseKernels) -> TranspositionDepthTable:
        """Reuse the numerical pair metrics after a probability-only catalog edit.

        Parameters
        ----------
        kernels : ResponseKernels
            New kernels with identical rainfall, geometry and native pair order.

        Returns
        -------
        TranspositionDepthTable
            A new binding sharing the depth and window arrays and, for rate-only edits, the
            nominal probabilities; changed exposure years refresh the probabilities. The table
            itself when ``kernels`` is the object it binds.

        Raises
        ------
        ValueError
            If the rainfall, geometry, placement support or catalog validity changed.
        """
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        if kernels is self._kernels:
            return self
        # Kernels rebound by ``ResponseKernels.with_catalog`` hold this table's storms, masks and region object for
        # object, so their metric fingerprint is this table's without the pass over the blocks it would take.
        if (not kernels.catalog.validate()[0] or not kernels.validate()[0]
                or (not kernels.shares_preparation(self._kernels)
                    and context_fingerprint(kernels, self._duration, rainfall_only=True, method=self._method)
                    != self.metric_fingerprint)):
            raise ValueError("kernels: rainfall, geometry, placement support or catalog validity changed; recompute "
                             "the pair metrics.")
        mass = self._mass
        old = self.catalog.storms
        new = kernels.catalog.storms
        if (any(a.exposure_years != b.exposure_years for a, b in zip(old, new))
                or not np.array_equal(self.catalog.selection_weights, kernels.catalog.selection_weights)):
            counts = np.bincount(self._storms, minlength=len(old)).astype(np.int64)
            mass = _nominal_probabilities(kernels.catalog, self._storms, counts)
        rebound = TranspositionDepthTable(kernels, self._duration, self._storms, self._placements, self._depths,
                                          self._starts, mass, self._method)
        rebound._metric = self._metric  # equal, as checked above
        # The exact pair peaks depend on the rainfall, geometry and duration only, which are unchanged: the two
        # bindings share the evaluated pairs (entries are only ever added, each deterministic).
        rebound._exact = self._exact
        return rebound

    # -- persistence --------------------------------------------------------------------------

    def save(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        """Write the table to a depth-table cache file (``stochastics.transposition.depth-table`` 1.0).

        The file is an uncompressed ZIP archive of ``.npy`` members (format 1.0, no pickled objects, ZIP64 headers):
        ``storm_indices``, ``placement_indices``, ``depths``, ``peak_start_hours``, ``nominal_probabilities`` and
        ``storm_depth_scans`` (each storm's first invalid flat index, or -1), then the canonical JSON ``manifest``,
        each dated 1980-01-01T00:00:00 with host system 3 and permissions 0644, so equal tables give identical bytes;
        it is published by atomic replacement of a sibling temporary file. The exact depths ``pair_peaks`` has
        evaluated are kept in a separate file (``save_exact_pairs``).

        Parameters
        ----------
        path : str or os.PathLike
            The destination file.

        Returns
        -------
        dict
            The manifest written: contract, version, generator and its version, the method, the critical duration
            (None for whole blocks), the context, metric and catalog content fingerprints, the pair count and each
            array's dtype, shape and SHA-256.
        """
        arrays = {"storm_indices": self._storms, "placement_indices": self._placements, "depths": self._depths,
                  "peak_start_hours": self._starts, "nominal_probabilities": self._mass,
                  "storm_depth_scans": np.array([storm._block_scan() for storm in self.catalog.storms],
                                                dtype=np.int64)}
        members = {name: _array_bytes(array) for name, array in arrays.items()}
        manifest: dict[str, Any] = {
            "contract": DEPTH_TABLE_CONTRACT,
            "version": DEPTH_TABLE_CONTRACT_VERSION,
            "generator": "stochastics",
            "generator_version": __version__,
            "method": self._method,
            "critical_duration_hours": self._duration,
            "context_fingerprint": self._context,
            "metric_fingerprint": self.metric_fingerprint,
            "catalog_content_fingerprint": self.catalog.content_fingerprint,
            "pair_count": self.pair_count,
            "arrays": {name: {"dtype": str(arrays[name].dtype), "shape": list(arrays[name].shape),
                              "sha256": hashlib.sha256(payload).hexdigest()} for name, payload in members.items()},
        }
        members[_MANIFEST] = _array_bytes(np.frombuffer(canonical_json_bytes(manifest), dtype=np.uint8))
        _publish(Path(path), members)
        return manifest

    def save_exact_pairs(self, path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        """Write the exact values ``pair_peaks`` has evaluated to an exact-pair cache file.

        The file (contract ``stochastics.transposition.exact-pairs`` 1.0) holds, in pair order, every pair row this
        table has evaluated, with its exact-order peak depth and start, merged with the rows already in the file:
        an uncompressed ZIP archive of ``.npy`` members ``pair_indices`` (int64, strictly increasing), ``depths`` and
        ``peak_start_hours`` (float64), then the canonical JSON ``manifest`` binding them to the table's context
        fingerprint, written as ``save`` writes. The values are the exact kernel's, deterministic for the binding, so
        a reader restores them instead of reading the storms' catalog blocks again.

        Parameters
        ----------
        path : str or os.PathLike, optional
            The destination file. Defaults to the file ``cached`` read the table beside,
            ``<context fingerprint>.exact-pairs.npz`` in the cache folder.

        Returns
        -------
        dict
            The manifest written.

        Raises
        ------
        ValueError
            If the table's method is ``exact`` (its own depths are exact), no path is given for a table ``cached``
            did not restore, or an existing file at the path belongs to another binding.
        """
        if self._method != "fft":
            raise ValueError("save_exact_pairs: an exact table's depths are already exact; only an fft table keeps "
                             "evaluated pairs.")
        destination = self._exact_path if path is None else Path(path)
        if destination is None:
            raise ValueError("save_exact_pairs: give a path; the table was not restored by TranspositionDepthTable."
                             "cached, so it has no cache folder.")
        if destination.exists():
            self.load_exact_pairs(destination)
        known = dict(self._exact)  # a snapshot: another thread may add pairs while the file is written
        pairs = np.array(sorted(known), dtype=np.int64)
        values = np.array([known[p] for p in pairs.tolist()], dtype=np.float64).reshape(-1, 2)
        arrays = {"pair_indices": pairs, "depths": np.ascontiguousarray(values[:, 0]),
                  "peak_start_hours": np.ascontiguousarray(values[:, 1])}
        members = {name: _array_bytes(array) for name, array in arrays.items()}
        manifest: dict[str, Any] = {
            "contract": EXACT_PAIRS_CONTRACT,
            "version": EXACT_PAIRS_CONTRACT_VERSION,
            "generator": "stochastics",
            "generator_version": __version__,
            "critical_duration_hours": self._duration,
            "context_fingerprint": self._context,
            "pair_count": self.pair_count,
            "evaluated_pairs": int(pairs.size),
            "arrays": {name: {"dtype": str(arrays[name].dtype), "shape": list(arrays[name].shape),
                              "sha256": hashlib.sha256(payload).hexdigest()} for name, payload in members.items()},
        }
        members[_MANIFEST] = _array_bytes(np.frombuffer(canonical_json_bytes(manifest), dtype=np.uint8))
        _publish(destination, members)
        return manifest

    def load_exact_pairs(self, path: str | os.PathLike[str]) -> int:
        """Restore the exact values of an exact-pair cache file of this table's binding into ``pair_peaks``.

        The file must be an exact-pair cache (``save_exact_pairs``) whose context fingerprint is this table's and
        whose members reproduce their recorded digests; its pair rows must be strictly increasing rows of the table,
        and its depths finite and non-negative. A pair this table already holds must agree bit for bit.

        Parameters
        ----------
        path : str or os.PathLike
            The cache file.

        Returns
        -------
        int
            The number of pair rows the file holds.

        Raises
        ------
        ValueError
            If the table's method is ``exact``, or the file is not an exact-pair cache of this binding, fails a
            digest or structure check, or disagrees with a value the table holds.
        """
        if self._method != "fft":
            raise ValueError("load_exact_pairs: an exact table's depths are already exact; only an fft table keeps "
                             "evaluated pairs.")
        source = Path(path)
        manifest, arrays = _read_cache(source, EXACT_PAIRS_CONTRACT, EXACT_PAIRS_CONTRACT_VERSION, _EXACT_ARRAYS,
                                       "an exact-pair cache")
        if manifest.get("context_fingerprint") != self._context:
            raise ValueError(f"{source} has the context fingerprint {manifest.get('context_fingerprint')!r}, not the "
                             f"table's {self._context}; it belongs to another binding.")
        pairs, depths, starts = arrays["pair_indices"], arrays["depths"], arrays["peak_start_hours"]
        if (pairs.dtype != np.int64 or depths.dtype != np.float64 or starts.dtype != np.float64 or pairs.ndim != 1
                or depths.shape != pairs.shape or starts.shape != pairs.shape):
            raise ValueError(f"{source}: the members must be one int64 pair row and two float64 values per pair.")
        if pairs.size and (int(pairs[0]) < 0 or int(pairs[-1]) >= self.pair_count or bool(np.any(np.diff(pairs) <= 0))):
            raise ValueError(f"{source}: the pair rows must be strictly increasing rows of the {self.pair_count}-pair "
                             "table.")
        if not bool(np.all(np.isfinite(depths) & (depths >= 0.0))):
            raise ValueError(f"{source}: the depths must be finite and non-negative.")
        known = self._exact
        # Every row is checked before any is added, so a refused file leaves the table's values unchanged.
        new: dict[int, tuple[float, float]] = {}
        for pair, depth, start in zip(pairs.tolist(), depths.tolist(), starts.tolist(), strict=True):
            held = known.get(pair)
            if held is None:
                new[pair] = (depth, start)
            elif _DOUBLE.pack(held[0]) != _DOUBLE.pack(depth) or _DOUBLE.pack(held[1]) != _DOUBLE.pack(start):
                raise ValueError(f"{source}: pair {pair} disagrees with the value the table evaluated.")
        known.update(new)
        return int(pairs.size)

    @classmethod
    def load(cls, path: str | os.PathLike[str], kernels: ResponseKernels, critical_duration_hours: float | None,
             method: str) -> TranspositionDepthTable:
        """Restore a saved table for kernels of the same binding, without evaluating any pair.

        The catalog and the kernels are validated as ``create`` validates them; the file's critical duration and
        method must be the requested ones, its context fingerprint the one recomputed from ``kernels`` (catalog
        content, geometry, placement order, duration, method), every array must reproduce its recorded digest, the
        pairs must be the kernels' catalog-then-placement pairs, the nominal probabilities the ones ``create`` forms
        and the depths finite and non-negative. Otherwise the file is refused, never silently reused. The stored
        block scans, bound to the catalog content by the context fingerprint, become the storms' scan results (a
        storm that already holds one must agree), so the catalog validation reads no block.

        Parameters
        ----------
        path : str or os.PathLike
            The cache file.
        kernels : ResponseKernels
            The kernels the table was built over (or an object of the same binding).
        critical_duration_hours : float or None
            The expected critical duration (None for whole-block depths).
        method : {"exact", "fft"}
            The expected depth method.

        Returns
        -------
        TranspositionDepthTable
            The restored table, bound to ``kernels``.

        Raises
        ------
        TypeError
            If ``kernels`` is not a ``ResponseKernels``.
        ValueError
            If the catalog or the geometry is invalid, or the file is not a depth-table cache of this binding,
            duration and method, or fails a digest or structure check.
        """
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        method = _method(method)
        duration = None if critical_duration_hours is None else float(critical_duration_hours)
        source = Path(path)
        manifest, arrays = _read_cache(source)
        if manifest.get("critical_duration_hours") != duration:
            raise ValueError(f"{source} holds the critical duration {manifest.get('critical_duration_hours')!r}, "
                             f"not {duration!r}.")
        if manifest.get("method") != method:
            raise ValueError(f"{source} holds the depth method {manifest.get('method')!r}, not {method!r}.")
        expected = context_fingerprint(kernels, duration, method=method)
        if manifest.get("context_fingerprint") != expected:
            raise ValueError(f"{source} has the context fingerprint {manifest.get('context_fingerprint')!r}, not the "
                             f"kernels' {expected}; the catalog content, geometry or placements differ.")
        catalog = kernels.catalog
        scans = arrays["storm_depth_scans"]
        if scans.dtype != np.int64 or scans.shape != (len(catalog.storms),):
            raise ValueError(f"{source}: the block scans do not match the catalog's storms.")
        try:
            for storm, index in zip(catalog.storms, scans.tolist(), strict=True):
                storm._restore_block_scan(index)
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from error
        if not catalog.validate()[0] or not kernels.validate()[0]:
            raise ValueError("kernels: the catalog and transposition geometry must be valid.")
        storm_count = len(catalog.storms)
        counts = np.array([kernels.valid_placements(j).size for j in range(storm_count)], dtype=np.int64)
        storms = np.repeat(np.arange(storm_count, dtype=np.int64), counts)
        placements = (np.concatenate([kernels.valid_placements(j) for j in range(storm_count)])
                      if storm_count else np.zeros(0, dtype=np.int64))
        if (arrays["storm_indices"].dtype != np.int64 or not np.array_equal(arrays["storm_indices"], storms)
                or arrays["placement_indices"].dtype != np.int64
                or not np.array_equal(arrays["placement_indices"], placements)):
            raise ValueError(f"{source}: the pairs are not the kernels' catalog-then-placement pairs.")
        mass = _nominal_probabilities(catalog, storms, counts)
        stored = arrays["nominal_probabilities"]
        if stored.dtype != np.float64 or stored.tobytes() != mass.tobytes():
            raise ValueError(f"{source}: the nominal probabilities are not the ones the catalog gives.")
        depths, starts = arrays["depths"], arrays["peak_start_hours"]
        if (depths.dtype != np.float64 or starts.dtype != np.float64 or depths.shape != storms.shape
                or starts.shape != storms.shape or not bool(np.all(np.isfinite(depths) & (depths >= 0.0)))):
            raise ValueError(f"{source}: the depths and peak starts must be float64 per pair, the depths finite and "
                             "non-negative.")
        table = cls(kernels, duration, storms, placements, _read_only(depths), _read_only(starts), mass, method)
        metric = manifest.get("metric_fingerprint")
        if not isinstance(metric, str) or len(metric) != 64:
            raise ValueError(f"{source}: the manifest holds no metric fingerprint.")
        table._metric = metric  # bound by the context fingerprint checked above
        return table

    @classmethod
    def cached(cls, kernels: ResponseKernels, critical_duration_hours: float | None,
               directory: str | os.PathLike[str], *, method: str = "exact") -> tuple[TranspositionDepthTable, bool]:
        """Load the table of a binding from a cache folder, or build it with ``create`` and save it there.

        The file is ``<context fingerprint>.depth-table.npz``, one per binding, duration and method, so a changed
        catalog, geometry, duration or method never finds another's file. A file that exists is loaded with every
        check of ``load``, and one that fails a check raises rather than being rebuilt over. An ``fft`` table also
        restores the exact pair values of ``<context fingerprint>.exact-pairs.npz`` in the same folder
        (``load_exact_pairs``) when the file exists, and ``save_exact_pairs()`` writes the pairs it has evaluated
        there, so later runs of the study read no catalog block for a pair evaluated before.

        Parameters
        ----------
        kernels : ResponseKernels
            The kernels.
        critical_duration_hours : float or None
            The critical duration, or None for whole-block depths.
        directory : str or os.PathLike
            The cache folder (created when missing).
        method : {"exact", "fft"}, default "exact"
            The depth method.

        Returns
        -------
        tuple
            ``(table, loaded)``: the table and whether it was read from the folder.

        Raises
        ------
        TypeError
            If ``kernels`` is not a ``ResponseKernels``.
        ValueError
            As ``create`` and ``load`` raise.
        """
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        method = _method(method)
        duration = None if critical_duration_hours is None else float(critical_duration_hours)
        context = context_fingerprint(kernels, duration, method=method)
        path = Path(directory) / f"{context}{_CACHE_SUFFIX}"
        loaded = path.exists()
        if loaded:
            table = cls.load(path, kernels, duration, method)
        else:
            table = cls.create(kernels, duration, method=method)
            table.save(path)
        if method == "fft":
            table._exact_path = Path(directory) / f"{context}{_EXACT_SUFFIX}"
            if table._exact_path.exists():
                table.load_exact_pairs(table._exact_path)
        return table, loaded

    # -- evaluation ---------------------------------------------------------------------------

    def pair_peaks(self, pair_indices: Sequence[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact-order peak depth and start of pairs, whatever the table's method.

        An ``exact`` table returns its own values. An ``fft`` table evaluates the pairs with the exact kernel
        (``ResponseKernels.write_basin_average_hyetograph`` and ``find_peak``, the depths a replaying model
        checks), grouped by storm, and keeps each pair's values for later calls.

        Parameters
        ----------
        pair_indices : array_like of int
            Pair rows, in any order and with repeats.

        Returns
        -------
        tuple of numpy.ndarray
            ``(depths, peak_start_hours)``, float64 arrays parallel to the flattened ``pair_indices``.

        Raises
        ------
        ValueError
            If a pair row lies outside the table.
        """
        pairs = np.asarray(pair_indices, dtype=np.int64).ravel()
        if pairs.size and (int(pairs.min()) < 0 or int(pairs.max()) >= self.pair_count):
            raise ValueError(f"pair_indices must select rows inside the {self.pair_count}-pair table.")
        if self._method == "exact":
            return self._depths[pairs], self._starts[pairs]
        known = self._exact
        # A membership test per distinct requested pair: the evaluated pairs may number millions.
        missing = np.array(sorted(p for p in set(pairs.tolist()) if p not in known), dtype=np.int64)
        # The missing rows are sorted, so each storm's rows are one contiguous run of them.
        owners = self._storms[missing]
        storms, firsts = np.unique(owners, return_index=True)
        stops = np.append(firsts[1:], owners.size) if owners.size else firsts

        def evaluate(task: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            storm, first, stop = task
            selected = missing[first:stop]
            positions = selected - int(np.searchsorted(self._storms, storm))
            depths = np.empty(selected.size, dtype=np.float64)
            starts = np.empty(selected.size, dtype=np.float64)
            _peak_depths(self._kernels, storm, self.catalog.storms[storm], self._duration, depths, starts, positions)
            return selected, depths, starts

        tasks = list(zip(storms.tolist(), firsts.tolist(), stops.tolist(), strict=True))
        if len(tasks) > 1 and _FFT_WORKERS > 1:
            # Each storm's block is decoded in a worker thread (the decoder releases the GIL); every value is the
            # storm's own, so the results are those of the serial loop, added in storm order.
            with ThreadPoolExecutor(max_workers=min(_FFT_WORKERS, len(tasks))) as pool:
                results = list(pool.map(evaluate, tasks))
        else:
            results = [evaluate(task) for task in tasks]
        for selected, depths, starts in results:
            known.update(zip(selected.tolist(), zip(depths.tolist(), starts.tolist(), strict=True), strict=True))
        values = np.array([known[p] for p in pairs.tolist()], dtype=np.float64).reshape(-1, 2)
        return values[:, 0].copy(), values[:, 1].copy()

    def supplied_depths(self, pair_indices: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        """Return the pair depths a replaying model is given as supplied depths for recipes naming these pairs.

        The table's depths with each named pair's exact-order depth (``pair_peaks``) written over it, in pair order:
        the array a holder's adapter binds as supplied pair depths. An ``exact`` table returns its own depths.

        Parameters
        ----------
        pair_indices : array_like of int, optional
            The pairs the recipes name (their ``pair_index`` column); negative entries (empty years) are ignored.

        Returns
        -------
        numpy.ndarray
            A float64 copy of the depths.
        """
        depths = np.array(self._depths, dtype=np.float64, copy=True)
        if pair_indices is not None:
            pairs = np.unique(np.asarray(pair_indices, dtype=np.int64).ravel())
            pairs = pairs[pairs >= 0]
            if pairs.size:
                depths[pairs] = self.pair_peaks(pairs)[0]
        return depths

    def supplied_depths_sha256(self, pair_indices: Sequence[int] | np.ndarray | None = None) -> str:
        """Return the SHA-256 of ``supplied_depths``: its little-endian float64 bytes, in pair order.

        The digest of the bound array, and the recipe input ``supplied_pair_depths_sha256`` a replay compares with it.

        Parameters
        ----------
        pair_indices : array_like of int, optional
            The pairs the recipes name.

        Returns
        -------
        str
            The lower-case hexadecimal digest.
        """
        return hashlib.sha256(self.supplied_depths(pair_indices).astype("<f8").tobytes()).hexdigest()

    def pair_peak(self, pair_index: int) -> tuple[float, float]:
        """Return one pair's exact-order peak depth and start (``pair_peaks`` of one row).

        Parameters
        ----------
        pair_index : int
            The pair row.

        Returns
        -------
        tuple of float
            ``(depth, peak_start_hours)``.
        """
        depths, starts = self.pair_peaks([operator.index(pair_index)])
        return float(depths[0]), float(starts[0])

    def copy_rows(self, start: int, count: int) -> np.ndarray:
        """Copy a contiguous chunk of pair rows for bulk transfer.

        Parameters
        ----------
        start : int
            The first pair row.
        count : int
            The number of rows (zero gives an empty chunk).

        Returns
        -------
        numpy.ndarray
            A ``(count, 5)`` float64 array with columns storm index, placement index, depth, peak
            start hours and nominal probability.

        Raises
        ------
        ValueError
            If the chunk lies outside the table.
        """
        first = operator.index(start)
        length = operator.index(count)
        if first < 0 or length < 0 or first > self.pair_count - length:
            raise ValueError(f"start ({first}) and count ({length}) must select rows inside the {self.pair_count}-pair "
                             "table.")
        rows = np.empty((length, 5), dtype=np.float64)
        stop = first + length
        rows[:, 0] = self._storms[first:stop]
        rows[:, 1] = self._placements[first:stop]
        rows[:, 2] = self._depths[first:stop]
        rows[:, 3] = self._starts[first:stop]
        rows[:, 4] = self._mass[first:stop]
        return rows

    def survival(self, threshold: float, convention: str = "strict") -> float:
        """Evaluate the exact weighted severity at a threshold with an explicit atom convention.

        The nominal probabilities of the pairs at or above the threshold (strictly above under
        ``"strict"``) are summed with Kahan compensation in table order and clamped to [0, 1]. A
        NaN depth is never skipped, as the reference comparison skips only what it orders below.

        Parameters
        ----------
        threshold : float
            The finite depth threshold.
        convention : {"strict", "inclusive"}, default "strict"
            Strict (``>``) or inclusive (``>=``) exceedance.

        Returns
        -------
        float
            The nominal probability of exceeding the threshold.

        Raises
        ------
        ValueError
            If the threshold is not finite or the convention is unknown.
        """
        value = float(threshold)
        if not math.isfinite(value):
            raise ValueError(f"threshold must be finite; got {threshold!r}.")
        if convention not in EXCEEDANCE_CONVENTIONS:
            raise ValueError(f"convention must be one of {EXCEEDANCE_CONVENTIONS}; got {convention!r}.")
        strict = convention == "strict"
        total = float(_compiled.compensated_selected_sum(self._depths, self._mass, value, strict))
        return min(max(total, 0.0), 1.0)

    def survivals(self, thresholds: Sequence[float], convention: str = "strict") -> np.ndarray:
        """Evaluate ``survival`` at several thresholds.

        Parameters
        ----------
        thresholds : array_like
            One-dimensional finite depth thresholds.
        convention : {"strict", "inclusive"}, default "strict"
            Strict or inclusive exceedance.

        Returns
        -------
        numpy.ndarray
            The float64 survivals, each bit-identical to the scalar call.
        """
        values = np.asarray(thresholds, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"thresholds must be one-dimensional; got shape {values.shape}.")
        return np.array([self.survival(float(value), convention) for value in values], dtype=np.float64)

    def __repr__(self) -> str:
        """Return a short description: pairs, duration and the context fingerprint prefix."""
        return (f"TranspositionDepthTable(pairs={self.pair_count}, critical_duration_hours={self._duration!r}, "
                f"method={self._method!r}, context={self._context[:16]})")
