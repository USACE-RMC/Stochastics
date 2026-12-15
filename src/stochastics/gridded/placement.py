"""Score every placement of a watershed kernel over a batch of fields with FFTs.

A placement ``(r, c)`` puts a kernel of shape ``(h, w)`` on the field cells ``r .. r + h - 1``
by ``c .. c + w - 1``, naming the kernel window's south-west cell. The surface of all
placements, ``C[r, c] = sum over i, j of field[r + i, c + j] * kernel[i, j]``, is the
cross-correlation of the field with the kernel. This module computes it with real FFTs: the
kernel spectrum is conjugated (correlation, not convolution), fields are zero-padded to at
least ``H + h - 1`` by ``W + w - 1``, and the result is cropped to the
``(H - h + 1, W - w + 1)`` placements. No cropped placement wraps around the field at any
FFT size of at least ``H`` by ``W``; the larger floor exists because the surfaces' bits
depend on the FFT size, and the scan described below rounds
``H + h - 1`` by ``W + w - 1`` up to a fast size, which ``fft_pad_shape`` reproduces.
Several kernels can share one field transform. Scoring divides a surface by the kernel
weight and takes the first maximum in row-major order over the valid placements only, and
two gates compare FFT values with direct weighted sums before results are used.

The scan is the watershed scan that wrote the records described in Section
8 of the forcing contracts, "Scan products for published records"; the Dependency matrix page
lists the releases it ran with. The operation order follows that implementation exactly, so
binary-kernel surfaces reproduce its bits: ``rfft2`` of the fields, an in-place product with
the conjugated kernel spectrum, ``irfft2``, the crop, and an in-place division by the kernel
weight. The module implements the placement rules behind Section 5, "Candidate table", and the
conventions of Sections 2.5, "Grid and index conventions", 2.6, "Kernel conventions", and 2.7,
"Placement lattices", of the forcing contracts.

FFT surfaces carry round-off of the order of the field's largest value times the machine
epsilon, so a placement over cells that are all dry can score a tiny nonzero mean, negative
included (about ``-1e-15`` millimetres). The surfaces are not clamped: clamping would change
the bits the scan wrote. A consumer that needs a sign or a zero test reads
the direct weighted sums the gates compare against, or treats magnitudes at that scale as zero.
"""

from __future__ import annotations

import functools
import importlib
import math
import operator
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics._kernels import gridded as _compiled

try:
    from scipy import fft as _fft
except ImportError as error:  # pragma: no cover - only without the gridded extra
    raise ImportError('stochastics.gridded.placement needs SciPy; install "hydrostochastics[gridded]".') from error

__all__ = [
    "FFT_DIRECT_GATE",
    "HOME_IDENTITY_GATE",
    "KernelSpectrum",
    "PlacementScores",
    "brute_force_placements",
    "correlate_all_placements",
    "correlate_with_kernels",
    "fft_direct_gate",
    "fft_pad_shape",
    "home_identity_gate",
    "kernel_spectrum",
    "score_surfaces",
    "strided_lattice_mask",
    "valid_placement_mask",
]

FFT_DIRECT_GATE = 1e-10
"""Largest relative difference allowed between FFT placement values and direct weighted sums."""

HOME_IDENTITY_GATE = 1e-8
"""Largest relative difference allowed between FFT home values and an independent exact series."""


def _shape2(shape: Sequence[int], name: str) -> tuple[int, int]:
    """Return a validated shape of two positive integers."""
    if len(shape) != 2:
        raise ValueError(f"{name} must have two entries; got {tuple(shape)}.")
    rows, columns = operator.index(shape[0]), operator.index(shape[1])
    if rows < 1 or columns < 1:
        raise ValueError(f"{name} must be positive; got {(rows, columns)}.")
    return rows, columns


def fft_pad_shape(grid_shape: tuple[int, int], kernel_shapes: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """Return the FFT size shared by a set of kernels on one grid.

    Parameters
    ----------
    grid_shape : tuple of int
        Field shape ``(H, W)``.
    kernel_shapes : sequence of tuple of int
        Shapes ``(h, w)`` of the kernels that will share the field transform.

    Returns
    -------
    tuple of int
        ``(next_fast_len(H + max_h - 1, real=True), next_fast_len(W + max_w - 1, real=True))``,
        where ``max_h`` and ``max_w`` are the largest kernel height and width.

    Raises
    ------
    ValueError
        If no kernel shape is given, a shape is not two positive integers, or a kernel does
        not fit the grid.
    """
    rows, columns = _shape2(grid_shape, "grid_shape")
    shapes = [_shape2(shape, "kernel shape") for shape in kernel_shapes]
    if not shapes:
        raise ValueError("At least one kernel shape is required.")
    for height, width in shapes:
        if height > rows or width > columns:
            raise ValueError(f"A {height} by {width} kernel does not fit the {rows} by {columns} grid.")
    return (_fft.next_fast_len(rows + max(height for height, _ in shapes) - 1, real=True),
            _fft.next_fast_len(columns + max(width for _, width in shapes) - 1, real=True))


@dataclass(frozen=True, eq=False)
class KernelSpectrum:
    """A kernel with its conjugated FFT spectrum, ready for correlation with fields of one grid.

    Parameters
    ----------
    kernel : numpy.ndarray
        Read-only float64 kernel weights of shape ``(h, w)``.
    weight_sum : float
        Sum of the kernel weights; scoring divides surfaces by it to form weighted means.
    pad : tuple of int
        FFT size ``(rows, columns)``, at least ``(H + h - 1, W + w - 1)``.
    out_shape : tuple of int
        Placement shape ``(H - h + 1, W - w + 1)``.
    conj_spectrum : numpy.ndarray
        Read-only ``conj(rfft2(kernel, s=pad))``.
    """

    kernel: np.ndarray
    weight_sum: float
    pad: tuple[int, int]
    out_shape: tuple[int, int]
    conj_spectrum: np.ndarray

    @property
    def grid_shape(self) -> tuple[int, int]:
        """Field shape ``(H, W)`` this spectrum correlates with."""
        return (self.out_shape[0] + self.kernel.shape[0] - 1, self.out_shape[1] + self.kernel.shape[1] - 1)


def kernel_spectrum(kernel: np.ndarray, grid_shape: tuple[int, int], pad: tuple[int, int],
                    workers: int = 1) -> KernelSpectrum:
    """Precompute the conjugated real FFT spectrum of one kernel for one grid.

    Parameters
    ----------
    kernel : numpy.ndarray
        Two-dimensional kernel weights: boolean for a binary kernel, or finite real weights.
    grid_shape : tuple of int
        Shape ``(H, W)`` of the fields the kernel will be correlated with.
    pad : tuple of int
        FFT size, for example from ``fft_pad_shape``; at least ``(H + h - 1, W + w - 1)``.
    workers : int, default 1
        Threads used by ``scipy.fft``.

    Returns
    -------
    KernelSpectrum
        The float64 kernel, its weight sum, the pad, the placement shape, and the conjugated
        spectrum.

    Raises
    ------
    ValueError
        If the kernel is not a non-empty two-dimensional array of finite boolean or real
        weights with a positive sum, does not fit the grid, or the pad is smaller than the
        reference size ``(H + h - 1, W + w - 1)``. The surfaces' bits depend on the FFT
        size, and a smaller pad cannot reproduce the reference FFT size.
    """
    weights = np.asarray(kernel)
    if weights.ndim != 2 or weights.size == 0 or weights.dtype.kind not in "biuf":
        raise ValueError(f"The kernel must be a non-empty two-dimensional boolean or real array; "
                         f"got {weights.dtype} with shape {weights.shape}.")
    as_float = weights.astype(np.float64)
    if not np.all(np.isfinite(as_float)):
        raise ValueError("The kernel weights must be finite.")
    weight_sum = float(as_float.sum())
    if not weight_sum > 0.0:
        raise ValueError(f"The kernel weights must have a positive sum; got {weight_sum}.")
    rows, columns = _shape2(grid_shape, "grid_shape")
    height, width = weights.shape
    if height > rows or width > columns:
        raise ValueError(f"A {height} by {width} kernel does not fit the {rows} by {columns} grid.")
    pad_rows, pad_columns = _shape2(pad, "pad")
    if pad_rows < rows + height - 1 or pad_columns < columns + width - 1:
        raise ValueError(f"The FFT size {(pad_rows, pad_columns)} is smaller than the reference size "
                         f"{(rows + height - 1, columns + width - 1)}; the surfaces' bits depend on the FFT size, "
                         "so a smaller one cannot reproduce the reference FFT size.")
    conj_spectrum = np.conj(_fft.rfft2(as_float, s=(pad_rows, pad_columns), workers=workers))
    as_float.flags.writeable = False
    conj_spectrum.flags.writeable = False
    return KernelSpectrum(kernel=as_float, weight_sum=weight_sum, pad=(pad_rows, pad_columns),
                          out_shape=(rows - height + 1, columns - width + 1), conj_spectrum=conj_spectrum)


def _check_fields(fields: np.ndarray, spectrum: KernelSpectrum) -> np.ndarray:
    """Return fields validated as a finite float64 batch on the spectrum's grid."""
    batch = np.asarray(fields)
    if batch.ndim != 3 or batch.dtype != np.float64:
        raise ValueError(f"fields must be a float64 array of shape (batch, H, W); got {batch.dtype} with shape {batch.shape}.")
    if batch.shape[1:] != spectrum.grid_shape:
        raise ValueError(f"fields have grid {batch.shape[1:]}, but the kernel spectrum was built for {spectrum.grid_shape}.")
    if not np.isfinite(batch).all():
        raise ValueError("fields must be finite; the batch holds a NaN or an infinite value.")
    return batch


def correlate_all_placements(fields: np.ndarray, spectrum: KernelSpectrum, workers: int = 1) -> np.ndarray:
    """Cross-correlate a batch of fields with one kernel at every placement.

    Parameters
    ----------
    fields : numpy.ndarray
        Finite float64 fields of shape ``(batch, H, W)``.
    spectrum : KernelSpectrum
        The kernel's precomputed spectrum for grid ``(H, W)``.
    workers : int, default 1
        Threads used by ``scipy.fft``.

    Returns
    -------
    numpy.ndarray
        Writable float64 surfaces of shape ``(batch,) + spectrum.out_shape`` with
        ``C[b, r, c] = sum over i, j of fields[b, r + i, c + j] * kernel[i, j]``, as a view
        into the padded inverse transform.

    Raises
    ------
    ValueError
        If ``fields`` is not a float64 batch on the spectrum's grid, or holds a NaN or an
        infinite value.
    """
    batch = _check_fields(fields, spectrum)
    transformed = _fft.rfft2(batch, s=spectrum.pad, axes=(-2, -1), workers=workers)
    transformed *= spectrum.conj_spectrum
    full = _fft.irfft2(transformed, s=spectrum.pad, axes=(-2, -1), workers=workers)
    return full[..., : spectrum.out_shape[0], : spectrum.out_shape[1]]


def correlate_with_kernels(fields: np.ndarray, spectra: Sequence[KernelSpectrum], workers: int = 1) -> list[np.ndarray]:
    """Cross-correlate a batch of fields with several kernels from one field transform.

    The fields are transformed once; each kernel's surface is
    ``irfft2(field_spectrum * conj_spectrum)`` cropped to its placement shape, which equals
    ``correlate_all_placements`` for that kernel bit for bit. Surfaces depend on the FFT
    size; to reproduce a single-kernel reference, the shared size must equal that kernel's
    own ``fft_pad_shape``.

    Parameters
    ----------
    fields : numpy.ndarray
        Finite float64 fields of shape ``(batch, H, W)``.
    spectra : sequence of KernelSpectrum
        Kernel spectra built for grid ``(H, W)`` with one common FFT size.
    workers : int, default 1
        Threads used by ``scipy.fft``.

    Returns
    -------
    list of numpy.ndarray
        One writable float64 surface batch per kernel, in the order of ``spectra``.

    Raises
    ------
    ValueError
        If ``spectra`` is empty, the spectra differ in FFT size or grid, or ``fields`` is not
        a float64 batch on that grid or holds a NaN or an infinite value.
    """
    if not spectra:
        raise ValueError("At least one kernel spectrum is required.")
    first = spectra[0]
    for spectrum in spectra[1:]:
        if spectrum.pad != first.pad or spectrum.grid_shape != first.grid_shape:
            raise ValueError("Kernel spectra that share a field transform need one FFT size and one grid; "
                             f"got pads {first.pad} and {spectrum.pad}.")
    batch = _check_fields(fields, first)
    field_spectrum = _fft.rfft2(batch, s=first.pad, axes=(-2, -1), workers=workers)
    surfaces = []
    for spectrum in spectra:
        full = _fft.irfft2(field_spectrum * spectrum.conj_spectrum, s=first.pad, axes=(-2, -1), workers=workers)
        surfaces.append(full[..., : spectrum.out_shape[0], : spectrum.out_shape[1]])
    return surfaces


def brute_force_placements(field: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Return the placement surface of one field by direct summation.

    This is the slow reference that FFT surfaces are tested against: the value at placement
    ``(r, c)`` is ``float(np.sum(field[r:r + h, c:c + w] * kernel))``.

    Parameters
    ----------
    field : numpy.ndarray
        Two-dimensional field of shape ``(H, W)``.
    kernel : numpy.ndarray
        Two-dimensional kernel weights of shape ``(h, w)``.

    Returns
    -------
    numpy.ndarray
        A float64 surface of shape ``(H - h + 1, W - w + 1)``.

    Raises
    ------
    ValueError
        If either array is not two-dimensional or the kernel does not fit the field.
    """
    values = np.asarray(field, dtype=np.float64)
    weights = np.asarray(kernel, dtype=np.float64)
    if values.ndim != 2 or weights.ndim != 2 or weights.shape[0] > values.shape[0] or weights.shape[1] > values.shape[1]:
        raise ValueError(f"A {weights.shape} kernel does not fit a {values.shape} field.")
    height, width = weights.shape
    surface = np.empty((values.shape[0] - height + 1, values.shape[1] - width + 1))
    for row in range(surface.shape[0]):
        for column in range(surface.shape[1]):
            surface[row, column] = float(np.sum(values[row : row + height, column : column + width] * weights))
    return surface


def valid_placement_mask(valid_cells: np.ndarray, kernel: np.ndarray, workers: int = 1) -> np.ndarray:
    """Return the placements whose every kernel cell of non-zero weight lies on a valid cell.

    The mask is the correlation of the valid-cell grid with the kernel's support compared
    with the support size, ``correlate(valid, support) >= |support| - 0.5``, computed at the
    FFT size of this kernel alone. For a binary kernel this is the stormhub rule that every
    shifted watershed cell must be a valid domain cell. Section 2.6 of the forcing contracts,
    "Kernel conventions", applies this support rule to ``stormhub-binary`` kernels only;
    ``area-fraction`` kernels are validated with the cover rule
    ``w_shed <= w_dom + 1e-12`` instead, so this mask must not supply ``n_valid_fraction``.

    Parameters
    ----------
    valid_cells : numpy.ndarray
        Boolean array of shape ``(H, W)`` marking valid cells.
    kernel : numpy.ndarray
        Two-dimensional kernel weights; cells of non-zero weight form its support.
    workers : int, default 1
        Threads used by ``scipy.fft``.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape ``(H - h + 1, W - w + 1)``.

    Raises
    ------
    ValueError
        If ``valid_cells`` is not a two-dimensional boolean array, or the kernel is empty,
        has no non-zero weight, or does not fit the grid.
    """
    valid = np.asarray(valid_cells)
    if valid.dtype != np.bool_ or valid.ndim != 2:
        raise ValueError(f"valid_cells must be a two-dimensional boolean array; got {valid.dtype} with shape {valid.shape}.")
    support = np.asarray(kernel) != 0
    spectrum = kernel_spectrum(support, valid.shape, fft_pad_shape(valid.shape, [support.shape]), workers)
    coverage = correlate_all_placements(valid.astype(np.float64)[None, ...], spectrum, workers)[0]
    return coverage >= spectrum.weight_sum - 0.5


def strided_lattice_mask(shape: tuple[int, int], stride: int = 4) -> np.ndarray:
    """Return the placement lattice whose row and column indices are multiples of a stride.

    With the default stride of 4 this is the ``stride-4`` lattice of stormhub 0.5.0.

    Parameters
    ----------
    shape : tuple of int
        Placement shape ``(rows, columns)``.
    stride : int, default 4
        Positive lattice spacing, in cells.

    Returns
    -------
    numpy.ndarray
        Boolean array of ``shape``, True at rows and columns that are multiples of ``stride``.

    Raises
    ------
    ValueError
        If ``shape`` is not two positive integers or ``stride`` is not positive.
    """
    rows, columns = _shape2(shape, "shape")
    stride = operator.index(stride)
    if stride < 1:
        raise ValueError(f"The stride must be positive; got {stride}.")
    mask = np.zeros((rows, columns), dtype=bool)
    mask[::stride, ::stride] = True
    return mask


@dataclass(frozen=True, eq=False)
class PlacementScores:
    """Best valid placement and home value of each surface in a batch.

    Parameters
    ----------
    best_value : numpy.ndarray
        Maximum divided value over the valid placements, as float64, one per surface.
    best_row : numpy.ndarray
        Row of the first maximum in row-major order, as int32.
    best_col : numpy.ndarray
        Column of the first maximum in row-major order, as int32.
    home_value : numpy.ndarray
        Divided value at the home placement, as float64.
    """

    best_value: np.ndarray
    best_row: np.ndarray
    best_col: np.ndarray
    home_value: np.ndarray


def score_surfaces(surfaces: np.ndarray, valid_mask: np.ndarray, home: tuple[int, int],
                   weight_sum: float) -> PlacementScores:
    """Divide placement surfaces by the kernel weight in place and score each one.

    The division happens first and in place, as in the published scan, so the
    maximum is taken over the divided values: two placements whose raw sums differ can tie
    after division, and a tie resolves to the first placement in row-major order. Invalid
    placements are replaced by negative infinity and never win. To score a second lattice
    from the same surfaces, call this function again on the already divided surfaces with
    ``weight_sum=1.0``; division by 1.0 leaves every value unchanged.

    Parameters
    ----------
    surfaces : numpy.ndarray
        The float64 surfaces, of shape ``(batch, rows, columns)``; divided in place.
    valid_mask : numpy.ndarray
        Boolean array of shape ``(rows, columns)`` marking valid placements, with at least one
        True entry.
    home : tuple of int
        Home placement ``(row, column)`` whose divided value is reported.
    weight_sum : float
        Positive kernel weight sum.

    Returns
    -------
    PlacementScores
        Best values, best placements, and home values, one entry per surface.

    Raises
    ------
    ValueError
        If ``surfaces`` is not a three-dimensional float64 array, the mask has the wrong
        shape or type or no valid placement, ``home`` lies outside the surfaces, or
        ``weight_sum`` is not positive.
    """
    if surfaces.ndim != 3 or surfaces.dtype != np.float64:
        raise ValueError(f"surfaces must be a float64 array of shape (batch, rows, columns); "
                         f"got {surfaces.dtype} with shape {surfaces.shape}.")
    batch, rows, columns = surfaces.shape
    mask = np.asarray(valid_mask)
    if mask.dtype != np.bool_ or mask.shape != (rows, columns):
        raise ValueError(f"valid_mask must be a boolean array of shape {(rows, columns)}; got {mask.dtype} {mask.shape}.")
    if not mask.any():
        raise ValueError("valid_mask marks no valid placement.")
    home_row, home_column = operator.index(home[0]), operator.index(home[1])
    if not (0 <= home_row < rows and 0 <= home_column < columns):
        raise ValueError(f"The home placement {(home_row, home_column)} lies outside the {rows} by {columns} surfaces.")
    if not weight_sum > 0.0:
        raise ValueError(f"weight_sum must be positive; got {weight_sum}.")
    surfaces /= weight_sum
    flat = surfaces.reshape(batch, -1)
    masked = np.where(~mask.reshape(-1)[None, :], -np.inf, flat)
    best = np.argmax(masked, axis=1)
    return PlacementScores(best_value=masked[np.arange(batch), best],
                           best_row=(best // columns).astype(np.int32),
                           best_col=(best % columns).astype(np.int32),
                           home_value=surfaces[:, home_row, home_column].copy())


def fft_direct_gate(field: np.ndarray, kernel: np.ndarray, scaled_surface: np.ndarray, valid_mask: np.ndarray,
                    weight_sum: float, probe_placements: int = 512) -> float:
    """Return the largest relative difference between a divided FFT surface and direct sums.

    The valid placements are taken in row-major order and every
    ``max(1, n_valid // probe_placements)``-th one is checked, starting with the first. At a
    checked placement the direct value is the kernel-weighted sum of the field window divided
    by ``weight_sum``, and the relative difference is
    ``abs(direct - fft) / max(abs(direct), 1.0)``.

    The gate passes when the result satisfies ``result <= FFT_DIRECT_GATE``. When the largest
    difference is not finite, for example because a checked surface value or a field value
    in a checked window is NaN, the function returns infinity, so the gate always fails.

    Parameters
    ----------
    field : numpy.ndarray
        A float64 field of shape ``(H, W)``.
    kernel : numpy.ndarray
        Kernel weights of shape ``(h, w)``.
    scaled_surface : numpy.ndarray
        The field's surface after division, of shape ``(H - h + 1, W - w + 1)``.
    valid_mask : numpy.ndarray
        Boolean placement mask of the surface shape, with at least one True entry.
    weight_sum : float
        Positive kernel weight sum.
    probe_placements : int, default 512
        Approximate number of placements to check; positive.

    Returns
    -------
    float
        The largest relative difference over the checked placements, or infinity when that
        difference is not finite.

    Raises
    ------
    ValueError
        If the shapes are inconsistent, the mask has no valid placement, or ``weight_sum`` or
        ``probe_placements`` is not positive.
    """
    values = np.asarray(field, dtype=np.float64)
    weights = np.asarray(kernel).astype(np.float64)
    surface = np.asarray(scaled_surface)
    mask = np.asarray(valid_mask)
    if values.ndim != 2 or weights.ndim != 2 or surface.ndim != 2:
        raise ValueError("field, kernel, and scaled_surface must be two-dimensional.")
    height, width = weights.shape
    rows, columns = surface.shape
    if values.shape != (rows + height - 1, columns + width - 1) or mask.shape != surface.shape or mask.dtype != np.bool_:
        raise ValueError(f"Inconsistent shapes: field {values.shape}, kernel {weights.shape}, "
                         f"surface {surface.shape}, mask {mask.shape}.")
    if not mask.any():
        raise ValueError("valid_mask marks no valid placement.")
    if not weight_sum > 0.0 or operator.index(probe_placements) < 1:
        raise ValueError("weight_sum and probe_placements must be positive.")
    valid_index = np.nonzero(mask.reshape(-1))[0]
    step = max(1, len(valid_index) // operator.index(probe_placements))
    selected = valid_index[::step]
    flat = surface.reshape(-1)
    direct = np.array([
        float(np.sum(values[index // columns : index // columns + height,
                            index % columns : index % columns + width] * weights))
        for index in selected
    ]) / weight_sum
    largest = float(np.max(np.abs(direct - flat[selected]) / np.maximum(np.abs(direct), 1.0)))
    return largest if math.isfinite(largest) else math.inf


def home_identity_gate(exact_home: np.ndarray, fft_home: np.ndarray) -> float:
    """Return the largest relative difference between an exact home series and FFT home values.

    The relative difference of each pair is ``abs(exact - fft) / max(abs(exact), 1.0)``.

    The gate passes when the result satisfies ``result <= HOME_IDENTITY_GATE``. When the
    largest difference is not finite, for example because either series holds a NaN, the
    function returns infinity, so the gate always fails.

    Parameters
    ----------
    exact_home : numpy.ndarray
        Home-placement weighted means computed independently of the FFT, for example from
        exact window sums.
    fft_home : numpy.ndarray
        The same means read from divided FFT surfaces.

    Returns
    -------
    float
        The largest relative difference, or infinity when it is not finite.

    Raises
    ------
    ValueError
        If the arrays are empty or differ in shape.
    """
    exact = np.asarray(exact_home, dtype=np.float64)
    computed = np.asarray(fft_home, dtype=np.float64)
    if exact.shape != computed.shape or exact.size == 0:
        raise ValueError(f"exact_home and fft_home must be non-empty arrays of one shape; got {exact.shape} and {computed.shape}.")
    largest = float(np.max(np.abs(exact - computed) / np.maximum(np.abs(exact), 1.0)))
    return largest if math.isfinite(largest) else math.inf


_PRIVATE_FFT_MODULES = (("scipy.fft._duccfft", "pyduccfft"), ("scipy.fft._pocketfft", "pypocketfft"))
"""SciPy's private FFT backends as (package, module), newest first; their ``r2c`` and ``c2r`` accept output arrays."""


def _same_bytes(first: np.ndarray, second: np.ndarray) -> bool:
    """Return True when two arrays have one dtype and shape and identical bytes."""
    return first.dtype == second.dtype and first.shape == second.shape and first.tobytes() == second.tobytes()


@functools.cache
def _private_fft(grid_shape: tuple[int, int], pad: tuple[int, int]) -> tuple[Any, int, int] | None:
    """Return a SciPy FFT backend whose transforms into output arrays equal ``scipy.fft`` bit for bit at one size.

    ``scipy.fft.rfft2`` and ``irfft2`` call the ``r2c`` and ``c2r`` functions of a private
    backend module, which can also write into preallocated arrays. Seeded fields of
    ``grid_shape`` are correlated with a seeded spectrum at the FFT size ``pad`` both ways:
    with the public functions, as ``correlate_with_kernels`` does, and through each backend
    module in turn from a zero-padded buffer, taking the product with the spectrum both into
    another array and in place. The first module whose spectra and surfaces equal the public
    ones bit for bit is returned with its forward and inverse normalization arguments; None
    means that no module matched, so the public functions must be used.
    """
    rows, columns = grid_shape
    rng = np.random.default_rng(20260913)
    fields = rng.gamma(0.6, 8.0, size=(2, rows, columns))
    conj_spectrum = np.conj(_fft.rfft2(rng.random(pad), workers=1))
    public_spectrum = _fft.rfft2(fields, s=pad, axes=(-2, -1), workers=1)
    public = _fft.irfft2(public_spectrum * conj_spectrum, s=pad, axes=(-2, -1), workers=1)
    padded = np.zeros((2, *pad))
    padded[:, :rows, :columns] = fields
    for package, name in _PRIVATE_FFT_MODULES:
        try:
            backend = importlib.import_module(f"{package}.{name}")
            helper = importlib.import_module(f"{package}.helper")
            forward, inverse = helper._normalization(None, True), helper._normalization(None, False)
            spectrum = np.empty_like(public_spectrum)
            backend.r2c(padded, (1, 2), True, forward, spectrum, 1)
            matched = _same_bytes(spectrum, public_spectrum)
            for in_place in (False, True):
                product = spectrum if in_place else np.empty_like(spectrum)
                np.multiply(spectrum, conj_spectrum, out=product)
                surfaces = np.empty_like(public)
                backend.c2r(product, (1, 2), pad[1], False, inverse, surfaces, 1)
                matched = matched and _same_bytes(surfaces, public)
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
            continue
        if matched:
            return backend, forward, inverse
    return None


@dataclass(frozen=True, eq=False)
class _TransformGroup:
    """The buffers of the kernels of a ``_CorrelationWorkspace`` that share one FFT size."""

    pad: tuple[int, int]
    padded: np.ndarray
    spectrum: np.ndarray
    product: np.ndarray | None
    members: tuple[int, ...]
    backend: tuple[Any, int, int] | None


class _CorrelationWorkspace:
    """Preallocated buffers that correlate batches of fields with the kernels of one grid, for scans.

    A scan writes each field into ``fields``, views of shape ``(batch_size, H, W)`` into a
    zero-padded buffer at the FFT size of the first kernel. ``correlate(count)`` transforms
    the first ``count`` fields once per distinct FFT size and writes the undivided surfaces
    of every kernel, uncropped at its FFT size, into a buffer of its own. When
    ``_private_fft`` accepts a size, the transforms write straight into those buffers and the
    last kernel of the size takes its product with the field spectrum in place; otherwise the
    public ``scipy.fft`` functions compute the surfaces. Either way the surfaces equal the
    uncropped outputs of ``correlate_with_kernels`` for kernels that share an FFT size, and of
    ``correlate_all_placements`` for a kernel with an FFT size of its own, bit for bit. Fields
    are not checked for finiteness, and a workspace is not safe for concurrent use. ``threads``
    (a count, or a callable read at every batch) shares each batch between that many threads of a
    process-wide pool, in contiguous spans of fields; the surfaces do not depend on it.
    """

    def __init__(self, spectra: Sequence[KernelSpectrum], batch_size: int,
                 threads: Callable[[], int] | int = 1) -> None:
        if not spectra:
            raise ValueError("At least one kernel spectrum is required.")
        grid = spectra[0].grid_shape
        batch = operator.index(batch_size)
        if batch < 1:
            raise ValueError(f"batch_size must be positive; got {batch}.")
        members: dict[tuple[int, int], list[int]] = {}
        for index, spectrum in enumerate(spectra):
            if spectrum.grid_shape != grid:
                raise ValueError(f"The kernel spectra of one workspace need one grid; got {grid} and "
                                 f"{spectrum.grid_shape}.")
            members.setdefault(spectrum.pad, []).append(index)
        rows, columns = grid
        self._grid = grid
        self._batch = batch
        self._conj_spectra = [spectrum.conj_spectrum for spectrum in spectra]
        self._surfaces = [np.zeros((batch, *spectrum.pad)) for spectrum in spectra]
        self._groups = [
            _TransformGroup(pad=pad, padded=np.zeros((batch, *pad)),
                            spectrum=np.zeros((batch, pad[0], pad[1] // 2 + 1), dtype=np.complex128),
                            product=(np.zeros((batch, pad[0], pad[1] // 2 + 1), dtype=np.complex128)
                                     if len(indices) > 1 else None),
                            members=tuple(indices), backend=_private_fft(grid, pad))
            for pad, indices in members.items()]
        self.fields = self._groups[0].padded[:, :rows, :columns]
        self._threads = threads

    def _thread_count(self, count: int) -> int:
        """Return how many threads share a batch of ``count`` fields (at most one field each)."""
        threads = self._threads() if callable(self._threads) else self._threads
        return max(1, min(operator.index(threads), count))

    def correlate(self, count: int) -> list[np.ndarray]:
        """Correlate the first ``count`` fields with every kernel and return the undivided, uncropped surfaces.

        Each returned array has shape ``(count, pad_rows, pad_columns)`` of its kernel's FFT
        size, in the order of the spectra, and is a view into the workspace that the next call
        overwrites. ``count`` lies from 1 to the batch size; other values raise ValueError.
        """
        number = operator.index(count)
        if not 1 <= number <= self._batch:
            raise ValueError(f"count must lie in 1..{self._batch}; got {number}.")
        threads = self._thread_count(number)
        if threads == 1:
            self._correlate_span(0, number)
        else:
            # Every field's transforms are independent of the others, so contiguous spans of the batch
            # on separate threads write exactly the bytes one call over the batch writes; the FFT
            # library releases the GIL while it transforms.
            bounds = [number * k // threads for k in range(threads + 1)]
            futures = [_fft_pool().submit(self._correlate_span, bounds[k], bounds[k + 1]) for k in range(threads)]
            for future in futures:
                future.result()
        return [surfaces[:number] for surfaces in self._surfaces]

    def _correlate_span(self, first: int, stop: int) -> None:
        """Correlate fields ``first`` to ``stop - 1`` with every kernel into their surface buffers."""
        rows, columns = self._grid
        fields = self.fields[first:stop]
        for group in self._groups:
            pad = group.pad
            if group.backend is None:
                transformed = _fft.rfft2(np.ascontiguousarray(fields), s=pad, axes=(-2, -1), workers=1)
                for index in group.members:
                    product = transformed * self._conj_spectra[index]
                    self._surfaces[index][first:stop] = _fft.irfft2(product, s=pad, axes=(-2, -1), workers=1)
                continue
            backend, forward, inverse = group.backend
            if group.padded is not self._groups[0].padded:
                group.padded[first:stop, :rows, :columns] = fields
            transformed = group.spectrum[first:stop]
            backend.r2c(group.padded[first:stop], (1, 2), True, forward, transformed, 1)
            for index in group.members:
                product = transformed if index == group.members[-1] else group.product[first:stop]
                np.multiply(transformed, self._conj_spectra[index], out=product)
                backend.c2r(product, (1, 2), pad[1], False, inverse, self._surfaces[index][first:stop], 1)


@functools.lru_cache(maxsize=1)
def _fft_pool() -> ThreadPoolExecutor:
    """The process-wide thread pool that shares FFT batches between cores."""
    return ThreadPoolExecutor(max_workers=os.cpu_count() or 1, thread_name_prefix="stochastics-fft")


class _PlacementScorer:
    """First-maximum scoring of the valid placements of padded, undivided surfaces, for scans.

    ``score`` gathers the values of the valid placements, in row-major order, from surfaces
    at the FFT size ``pad`` into a preallocated buffer, divides them by the kernel weight,
    and takes the first maximum; the home value is divided the same way. The scores equal
    those of ``score_surfaces`` on the cropped surfaces bit for bit. A value divided by 1.0
    is unchanged, so they also equal the scores of a second lattice that ``score_surfaces``
    takes from surfaces it has already divided. The surfaces are left unchanged.
    """

    def __init__(self, valid_mask: np.ndarray, home: tuple[int, int], weight_sum: float, pad: tuple[int, int],
                 batch_size: int) -> None:
        mask = np.asarray(valid_mask)
        pad_rows, pad_columns = _shape2(pad, "pad")
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[0] > pad_rows or mask.shape[1] > pad_columns:
            raise ValueError(f"valid_mask must be a two-dimensional boolean array within the FFT size "
                             f"{(pad_rows, pad_columns)}; got {mask.dtype} with shape {mask.shape}.")
        if not mask.any():
            raise ValueError("valid_mask marks no valid placement.")
        home_row, home_column = operator.index(home[0]), operator.index(home[1])
        if not (0 <= home_row < mask.shape[0] and 0 <= home_column < mask.shape[1]):
            raise ValueError(f"The home placement {(home_row, home_column)} lies outside the placements {mask.shape}.")
        if not weight_sum > 0.0:
            raise ValueError(f"weight_sum must be positive; got {weight_sum}.")
        batch = operator.index(batch_size)
        if batch < 1:
            raise ValueError(f"batch_size must be positive; got {batch}.")
        rows, columns = np.nonzero(mask)
        self._pad = (pad_rows, pad_columns)
        self._index = rows.astype(np.intp) * pad_columns + columns
        self._rows = rows.astype(np.int32)
        self._columns = columns.astype(np.int32)
        self._home = home_row * pad_columns + home_column
        self._weight = float(weight_sum)
        self._batch = batch

    def score(self, surfaces: np.ndarray) -> PlacementScores:
        """Score C-contiguous float64 surfaces of shape ``(count, pad_rows, pad_columns)``, count at most the batch size."""
        if (surfaces.ndim != 3 or surfaces.dtype != np.float64 or surfaces.shape[1:] != self._pad
                or not surfaces.flags.c_contiguous or not 1 <= surfaces.shape[0] <= self._batch):
            raise ValueError(f"surfaces must be C-contiguous float64 of shape (count, {self._pad[0]}, {self._pad[1]}) "
                             f"with count in 1..{self._batch}; got {surfaces.dtype} {surfaces.shape}.")
        count = surfaces.shape[0]
        flat = surfaces.reshape(count, -1)
        # The compiled scorer divides each gathered value by the weight and keeps the first maximum
        # (a NaN counting as the maximum, as numpy.argmax does), without materializing the gather.
        best_value = np.empty(count)
        best = np.empty(count, dtype=np.int64)
        home_value = np.empty(count)
        _compiled.score_gathered(flat, self._index, self._weight, self._home, best_value, best, home_value)
        return PlacementScores(best_value=best_value, best_row=self._rows[best], best_col=self._columns[best],
                               home_value=home_value)
