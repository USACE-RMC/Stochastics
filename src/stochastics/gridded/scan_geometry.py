"""Define the scan geometry artifact: domain grid, both watershed kernels, and their valid placements.

A scan geometry fixes what a scan needs to know about a watershed and its transposition
domain: the domain grid as a window of the AORC latitude and longitude arrays and its valid
cells, the ``stormhub-binary`` and ``area-fraction`` watershed kernels with their home
positions and valid placements, the watershed centroid, the archive stamps the valid cells
were probed from, and the names and SHA-256 digests of the domain and watershed files. It
is stored as a directory ``<name>.geometry`` holding ``geometry.json`` and ``arrays.npz``.

``arrays_sha256`` in ``geometry.json`` is the SHA-256 of ``arrays.npz``, and
``fingerprint`` is the SHA-256 of the canonical JSON of every other field, so the
fingerprint identifies the arrays as well; candidate tables and scan identifiers record it.
``arrays.npz`` is written with fixed ZIP fields (uncompressed ``.npy`` members in a fixed
order, each dated 1980-01-01T00:00:00 with host system 3 and permissions 0644), so a
geometry has the same archive bytes, and so the same fingerprint, on every platform.

Building the stormhub-binary kernel needs GDAL; this module only holds,
validates, writes, and reads the artifact and needs neither. It implements Section 4.1,
"Artifact", of the forcing contracts, with the grid conventions of Section 2.5, the kernel
conventions of Section 2.6, and the placement lattices of Section 2.7.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import operator
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.lib.format

from stochastics.gridded._files import canonical_json_bytes, is_sha256, sha256_file, write_atomically
from stochastics.gridded.decode import DomainWindow

__all__ = [
    "ARRAY_NAMES",
    "GEOMETRY_CONTRACT",
    "GEOMETRY_CONTRACT_VERSION",
    "GEOMETRY_SUFFIX",
    "BinaryKernel",
    "FractionKernel",
    "GeometryGrid",
    "GeometryProbe",
    "ScanGeometry",
    "SourceFile",
    "geometry_name",
    "read_geometry",
    "write_geometry",
]

# Stable file-format identifier (contracts Section 0.1).
GEOMETRY_CONTRACT = "stochastics.forcing.scan-geometry"
"""Contract identifier embedded in every ``geometry.json``."""

GEOMETRY_CONTRACT_VERSION = "1.0"
"""Contract version this module writes; its reader accepts major version 1."""

GEOMETRY_SUFFIX = ".geometry"
"""Suffix of every scan geometry directory name, ``<name>.geometry``."""

ARRAY_NAMES = ("valid_cells", "kernel_stormhub_binary", "kernel_area_fraction",
               "valid_stormhub_binary_full", "valid_stormhub_binary_stride4", "valid_area_fraction_full")
"""Arrays of ``arrays.npz`` in archive order; each is stored as the member ``<name>.npy``."""

_JSON_NAME = "geometry.json"
_ARRAYS_NAME = "arrays.npz"
_BINARY_KEY = "stormhub-binary"
_FRACTION_KEY = "area-fraction"
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_ZIP_CREATE_SYSTEM = 3
_ZIP_EXTERNAL_ATTR = 0o644 << 16
_STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}")
_GRID_FIELDS = ("lat_index0", "lon_index0", "rows", "columns", "lat_first", "lon_first", "resolution_x",
                "resolution_y", "crs")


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
    """Return a finite number as a Python float, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {number!r}.")
    return number


def _read_only_array(value: object, name: str, dtype: np.dtype) -> np.ndarray:
    """Return a read-only C-ordered copy of a non-empty two-dimensional array of exactly ``dtype``."""
    array = np.asarray(value)
    if array.dtype != dtype or array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional {dtype} array; "
                         f"got {array.dtype} with shape {array.shape}.")
    copy = np.array(array, dtype=dtype, order="C", copy=True)
    copy.flags.writeable = False
    return copy


@dataclass(frozen=True)
class GeometryGrid:
    """Domain grid of a scan geometry: a contiguous window of the AORC coordinate arrays.

    Row ``r`` is latitude index ``lat_index0 + r`` and column ``c`` is longitude index
    ``lon_index0 + c``; AORC latitudes ascend, so row 0 is the southernmost row.
    ``lat_first`` and ``lon_first`` are the coordinates of row 0 and column 0, and the
    resolutions are the cell sizes of the grid transform. AORC coordinates are not an exact
    lattice, so the resolutions only approximate the coordinate steps.

    Parameters
    ----------
    lat_index0 : int
        Latitude index of row 0; not negative.
    lon_index0 : int
        Longitude index of column 0; not negative.
    rows : int
        Number of rows; positive.
    columns : int
        Number of columns; positive.
    lat_first : float
        Latitude of row 0 in degrees; finite.
    lon_first : float
        Longitude of column 0 in degrees; finite.
    resolution_x : float
        Cell width in degrees of longitude; finite and positive.
    resolution_y : float
        Cell height in degrees of latitude; finite and positive.
    crs : str, default "EPSG:4326"
        Coordinate reference system of the coordinates; not empty.

    Raises
    ------
    ValueError
        If a field violates the constraints above, or an integer field holds a boolean or a
        float. NumPy scalars are stored as Python numbers.
    """

    lat_index0: int
    lon_index0: int
    rows: int
    columns: int
    lat_first: float
    lon_first: float
    resolution_x: float
    resolution_y: float
    crs: str = "EPSG:4326"

    def __post_init__(self) -> None:
        """Validate the fields and store them as Python numbers."""
        object.__setattr__(self, "lat_index0", _integer(self.lat_index0, "lat_index0", 0))
        object.__setattr__(self, "lon_index0", _integer(self.lon_index0, "lon_index0", 0))
        object.__setattr__(self, "rows", _integer(self.rows, "rows", 1))
        object.__setattr__(self, "columns", _integer(self.columns, "columns", 1))
        for name in ("lat_first", "lon_first", "resolution_x", "resolution_y"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if not (self.resolution_x > 0.0 and self.resolution_y > 0.0):
            raise ValueError(f"The grid resolutions must be positive; got {self.resolution_x!r} and {self.resolution_y!r}.")
        if not isinstance(self.crs, str) or not self.crs:
            raise ValueError(f"crs must be a non-empty string; got {self.crs!r}.")

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape ``(rows, columns)``."""
        return (self.rows, self.columns)

    @property
    def latitudes(self) -> np.ndarray:
        """Row latitudes of the grid transform, ``lat_first + r * resolution_y``, as binary64.

        They step by the resolution, so they only approximate the AORC coordinates of the rows.
        """
        return self.lat_first + np.arange(self.rows) * self.resolution_y

    @property
    def window(self) -> DomainWindow:
        """Latitude and longitude index window of the grid, for reading the archive."""
        return DomainWindow(self.lat_index0, self.lat_index0 + self.rows, self.lon_index0, self.lon_index0 + self.columns)

    @property
    def index_origin(self) -> tuple[float, float]:
        """Lower-left grid corner ``(lon_first - resolution_x / 2, lat_first - resolution_y / 2)`` in degrees."""
        return (self.lon_first - self.resolution_x / 2, self.lat_first - self.resolution_y / 2)


@dataclass(frozen=True)
class SourceFile:
    """Name and SHA-256 digest of an input file that a scan geometry was built from.

    Parameters
    ----------
    name : str
        File name without any directory, for example ``"watershed-boundary.geojson"``.
    sha256 : str
        Lower-case hexadecimal SHA-256 of the file's bytes.

    Raises
    ------
    ValueError
        If ``name`` is not a non-empty string free of path separators, or ``sha256`` is not
        64 lower-case hexadecimal characters.
    """

    name: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate the name and the digest."""
        if not isinstance(self.name, str) or not self.name or "/" in self.name or "\\" in self.name:
            raise ValueError(f"A source file name must be a non-empty file name without directories; got {self.name!r}.")
        if not is_sha256(self.sha256):
            raise ValueError(f"The SHA-256 of {self.name} must be 64 lower-case hexadecimal characters; got {self.sha256!r}.")

    @classmethod
    def from_path(cls, path: str | os.PathLike[str]) -> SourceFile:
        """Describe a file by its name and the SHA-256 of its bytes.

        Parameters
        ----------
        path : str or os.PathLike
            Path of the file.

        Returns
        -------
        SourceFile
            The final component of ``path`` and the digest of the file's bytes.

        Raises
        ------
        OSError
            If the file cannot be read, for example ``FileNotFoundError`` when it does not
            exist.
        """
        source = Path(path)
        return cls(name=source.name, sha256=sha256_file(source))


@dataclass(frozen=True)
class GeometryProbe:
    """Archive stamps that the valid cells of a scan geometry were determined from.

    Parameters
    ----------
    year : int
        Year of the probed store; four digits.
    first_stamp : str
        First probed stamp as ``YYYY-MM-DDTHH:MM:SS``.
    last_stamp : str
        Last probed stamp, inclusive, as ``YYYY-MM-DDTHH:MM:SS``; not before
        ``first_stamp``.
    stamp_count : int
        Number of stamps the probe read; positive.

    Raises
    ------
    ValueError
        If a field violates the constraints above, or a stamp is not a valid time.
    """

    year: int
    first_stamp: str
    last_stamp: str
    stamp_count: int

    def __post_init__(self) -> None:
        """Validate the fields."""
        year = _integer(self.year, "The probe year", 1000)
        if year > 9999:
            raise ValueError(f"The probe year must have four digits; got {year}.")
        object.__setattr__(self, "year", year)
        stamps = []
        for name in ("first_stamp", "last_stamp"):
            text = getattr(self, name)
            if not isinstance(text, str) or not _STAMP.fullmatch(text):
                raise ValueError(f"{name} must be written YYYY-MM-DDTHH:MM:SS; got {text!r}.")
            try:
                stamp = np.datetime64(text, "s")
            except ValueError:
                raise ValueError(f"{name} {text!r} is not a valid time.") from None
            if str(stamp) != text:
                raise ValueError(f"{name} {text!r} is not a valid time.")
            stamps.append(stamp)
        if stamps[1] < stamps[0]:
            raise ValueError(f"last_stamp {self.last_stamp} precedes first_stamp {self.first_stamp}.")
        object.__setattr__(self, "stamp_count", _integer(self.stamp_count, "stamp_count", 1))


@dataclass(frozen=True, eq=False)
class BinaryKernel:
    """The ``stormhub-binary`` watershed kernel with its window position and valid placements.

    A placement ``(r, c)`` puts the kernel window's first row and column on grid row ``r``
    and column ``c``. For a kernel of shape ``(h, w)`` on a grid of ``rows`` by ``columns``
    cells the placement grids have shape ``(rows - h + 1, columns - w + 1)``, which
    ``ScanGeometry`` checks. The arrays are stored as read-only copies.

    Parameters
    ----------
    mask : numpy.ndarray
        Boolean kernel of shape ``(h, w)``, True for each grid cell the watershed touches,
        cropped to its bounding window; at least one cell is True.
    row0 : int
        Grid row of the kernel window's first row, which is also the home placement's row;
        not negative.
    col0 : int
        Grid column of the kernel window's first column, which is also the home placement's
        column; not negative.
    valid_full : numpy.ndarray
        Boolean placement grid of the ``full`` lattice, True where every kernel cell lies on
        a valid cell.
    valid_stride4 : numpy.ndarray
        Boolean placement grid of the ``stride-4`` lattice with the shape of ``valid_full``:
        a subset of ``valid_full`` that is False wherever the row or the column is not a
        multiple of 4.

    Raises
    ------
    ValueError
        If an array does not have the stated type or shape, the mask marks no cell, a
        position is negative, or ``valid_stride4`` is not a subset of ``valid_full`` on the
        ``stride-4`` lattice.
    """

    mask: np.ndarray
    row0: int
    col0: int
    valid_full: np.ndarray
    valid_stride4: np.ndarray

    def __post_init__(self) -> None:
        """Validate the kernel and store read-only copies of its arrays."""
        mask = _read_only_array(self.mask, "The stormhub-binary mask", np.dtype(bool))
        if not mask.any():
            raise ValueError("The stormhub-binary mask must mark at least one cell.")
        full = _read_only_array(self.valid_full, "The stormhub-binary valid_full placements", np.dtype(bool))
        stride4 = _read_only_array(self.valid_stride4, "The stormhub-binary valid_stride4 placements", np.dtype(bool))
        if stride4.shape != full.shape:
            raise ValueError(f"The stormhub-binary valid_stride4 placements have shape {stride4.shape}; "
                             f"valid_full has shape {full.shape}.")
        if np.any(stride4 & ~full):
            raise ValueError("The stormhub-binary valid_stride4 placements must be a subset of valid_full.")
        lattice = np.zeros(full.shape, dtype=bool)
        lattice[::4, ::4] = True
        if np.any(stride4 & ~lattice):
            raise ValueError("The stormhub-binary valid_stride4 placements must be False where the row or column "
                             "is not a multiple of 4.")
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "row0", _integer(self.row0, "The stormhub-binary row0", 0))
        object.__setattr__(self, "col0", _integer(self.col0, "The stormhub-binary col0", 0))
        object.__setattr__(self, "valid_full", full)
        object.__setattr__(self, "valid_stride4", stride4)

    @property
    def shape(self) -> tuple[int, int]:
        """Kernel shape ``(h, w)``."""
        return (int(self.mask.shape[0]), int(self.mask.shape[1]))

    @property
    def home(self) -> tuple[int, int]:
        """Home placement ``(row0, col0)``, the kernel window's position in the grid."""
        return (self.row0, self.col0)

    @property
    def cell_count(self) -> int:
        """Number of kernel cells ``|J|``, the True cells of the mask."""
        return int(np.count_nonzero(self.mask))

    @property
    def n_valid_full(self) -> int:
        """Number of valid placements on the ``full`` lattice."""
        return int(np.count_nonzero(self.valid_full))

    @property
    def n_valid_stride4(self) -> int:
        """Number of valid placements on the ``stride-4`` lattice."""
        return int(np.count_nonzero(self.valid_stride4))


@dataclass(frozen=True, eq=False)
class FractionKernel:
    """The ``area-fraction`` watershed kernel with its window position and valid placements.

    The weights are the watershed's area fractions of the grid cells, cropped to their
    bounding window, and the kernel mean over a placement is ``sum(w * x) / weight_sum``.
    The arrays are stored as read-only copies.

    Parameters
    ----------
    weights : numpy.ndarray
        Float64 kernel weights of shape ``(h, w)``: finite, not negative, and positive in at
        least one cell.
    row0 : int
        Grid row of the kernel window's first row, which is also the home placement's row;
        not negative.
    col0 : int
        Grid column of the kernel window's first column, which is also the home placement's
        column; not negative.
    weight_sum : float
        Sum of the weights; it must equal ``float(weights.sum())`` exactly.
    valid_full : numpy.ndarray
        Boolean placement grid of the ``full`` lattice under the per-cell cover rule.

    Raises
    ------
    ValueError
        If an array does not have the stated type or shape, a weight is negative or not
        finite, no weight is positive, a position is negative, or ``weight_sum`` differs
        from the sum of the weights.
    """

    weights: np.ndarray
    row0: int
    col0: int
    weight_sum: float
    valid_full: np.ndarray

    def __post_init__(self) -> None:
        """Validate the kernel and store read-only copies of its arrays."""
        weights = _read_only_array(self.weights, "The area-fraction weights", np.dtype(np.float64))
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("The area-fraction weights must be finite and not negative.")
        if not np.any(weights > 0.0):
            raise ValueError("The area-fraction weights must be positive in at least one cell.")
        weight_sum = _finite(self.weight_sum, "The area-fraction weight_sum")
        if weight_sum != float(weights.sum()):
            raise ValueError(f"The area-fraction weight_sum {weight_sum!r} must equal the sum of its weights, "
                             f"{float(weights.sum())!r}.")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "row0", _integer(self.row0, "The area-fraction row0", 0))
        object.__setattr__(self, "col0", _integer(self.col0, "The area-fraction col0", 0))
        object.__setattr__(self, "weight_sum", weight_sum)
        object.__setattr__(self, "valid_full", _read_only_array(self.valid_full, "The area-fraction valid_full "
                                                                "placements", np.dtype(bool)))

    @property
    def shape(self) -> tuple[int, int]:
        """Kernel shape ``(h, w)``."""
        return (int(self.weights.shape[0]), int(self.weights.shape[1]))

    @property
    def home(self) -> tuple[int, int]:
        """Home placement ``(row0, col0)``, the kernel window's position in the grid."""
        return (self.row0, self.col0)

    @property
    def n_valid_full(self) -> int:
        """Number of valid placements on the ``full`` lattice."""
        return int(np.count_nonzero(self.valid_full))


def _check_placements(grid: GeometryGrid, kernel: str, shape: tuple[int, int], home: tuple[int, int],
                      valid_full: np.ndarray) -> None:
    """Raise ValueError unless a kernel fits the grid, its placement grid has the placement shape, and home is valid."""
    height, width = shape
    if height > grid.rows or width > grid.columns:
        raise ValueError(f"The {height} by {width} {kernel} kernel does not fit the {grid.rows} by {grid.columns} grid.")
    placements = (grid.rows - height + 1, grid.columns - width + 1)
    if valid_full.shape != placements:
        raise ValueError(f"The {kernel} valid_full placements have shape {valid_full.shape}; a {height} by {width} "
                         f"kernel on the {grid.rows} by {grid.columns} grid has {placements}.")
    row0, col0 = home
    if row0 >= placements[0] or col0 >= placements[1]:
        raise ValueError(f"The {kernel} kernel window at row0 {row0} and col0 {col0} extends beyond the grid.")
    if not valid_full[row0, col0]:
        raise ValueError(f"The {kernel} home placement ({row0}, {col0}) is not a valid placement.")


@dataclass(frozen=True, eq=False)
class ScanGeometry:
    """A complete scan geometry: grid, input files, probe, valid cells, both kernels, and centroid.

    Construction checks that the parts agree: ``valid_cells`` has the grid's shape; each
    kernel fits the grid, its placement grids have the kernel's placement shape, its window
    lies inside the grid, and its home placement is valid; and every ``stormhub-binary``
    kernel cell at the home placement lies on a valid cell.

    Parameters
    ----------
    grid : GeometryGrid
        The domain grid.
    domain : SourceFile
        The transposition domain file.
    watershed : SourceFile
        The watershed boundary file.
    probe : GeometryProbe
        The archive stamps the valid cells were determined from.
    valid_cells : numpy.ndarray
        Boolean array of the grid's shape marking the valid domain cells; stored as a
        read-only copy.
    binary : BinaryKernel
        The ``stormhub-binary`` kernel.
    fraction : FractionKernel
        The ``area-fraction`` kernel.
    watershed_centroid : tuple of float
        Centroid ``(longitude, latitude)`` of the watershed polygon in degrees; finite.
    contract : str, default GEOMETRY_CONTRACT
        The contract name the geometry records, which its fingerprint covers.

    Raises
    ------
    ValueError
        If a part has the wrong type or the parts disagree as described above.
    """

    grid: GeometryGrid
    domain: SourceFile
    watershed: SourceFile
    probe: GeometryProbe
    valid_cells: np.ndarray
    binary: BinaryKernel
    fraction: FractionKernel
    watershed_centroid: tuple[float, float]
    contract: str = GEOMETRY_CONTRACT

    def __post_init__(self) -> None:
        """Validate the parts and their agreement."""
        if self.contract != GEOMETRY_CONTRACT:
            raise ValueError(f"contract must name the {GEOMETRY_CONTRACT} format; got {self.contract!r}.")
        for name, kind in (("grid", GeometryGrid), ("domain", SourceFile), ("watershed", SourceFile),
                           ("probe", GeometryProbe), ("binary", BinaryKernel), ("fraction", FractionKernel)):
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f"{name} must be a {kind.__name__}; got {type(getattr(self, name)).__name__}.")
        valid = _read_only_array(self.valid_cells, "valid_cells", np.dtype(bool))
        if valid.shape != self.grid.shape:
            raise ValueError(f"valid_cells has shape {valid.shape}; the grid has shape {self.grid.shape}.")
        object.__setattr__(self, "valid_cells", valid)
        try:
            longitude, latitude = self.watershed_centroid
        except (TypeError, ValueError):
            raise ValueError(f"watershed_centroid must be a (longitude, latitude) pair; "
                             f"got {self.watershed_centroid!r}.") from None
        object.__setattr__(self, "watershed_centroid", (_finite(longitude, "The watershed centroid longitude"),
                                                        _finite(latitude, "The watershed centroid latitude")))
        _check_placements(self.grid, _BINARY_KEY, self.binary.shape, self.binary.home, self.binary.valid_full)
        _check_placements(self.grid, _FRACTION_KEY, self.fraction.shape, self.fraction.home, self.fraction.valid_full)
        height, width = self.binary.shape
        row0, col0 = self.binary.home
        if not np.all(valid[row0 : row0 + height, col0 : col0 + width][self.binary.mask]):
            raise ValueError("Every stormhub-binary kernel cell at the home placement must lie on a valid cell.")

    def _arrays(self) -> tuple[np.ndarray, ...]:
        """Return the arrays in the order of ``ARRAY_NAMES``."""
        return (self.valid_cells, self.binary.mask, self.fraction.weights, self.binary.valid_full,
                self.binary.valid_stride4, self.fraction.valid_full)

    def arrays_bytes(self) -> bytes:
        """Return the bytes of this geometry's ``arrays.npz``.

        The archive is an uncompressed ZIP file whose members are the arrays named in
        ``ARRAY_NAMES``, in that order, each stored as ``<name>.npy`` in ``.npy`` format
        version 1.0 without pickled objects. Every member records the date
        1980-01-01T00:00:00, host system 3, and permissions 0644, so equal geometries give
        identical bytes on every platform.

        Returns
        -------
        bytes
            The archive.
        """
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            for name, array in zip(ARRAY_NAMES, self._arrays()):
                info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE_TIME)
                info.create_system = _ZIP_CREATE_SYSTEM
                info.external_attr = _ZIP_EXTERNAL_ATTR
                with archive.open(info, "w") as member:
                    numpy.lib.format.write_array(member, np.ascontiguousarray(array), version=(1, 0), allow_pickle=False)
        return buffer.getvalue()

    @property
    def arrays_sha256(self) -> str:
        """Lower-case hexadecimal SHA-256 of ``arrays_bytes()``."""
        return hashlib.sha256(self.arrays_bytes()).hexdigest()

    def _document(self, arrays_sha256: str) -> dict[str, Any]:
        """Return the ``geometry.json`` fields for a given archive digest, the fingerprint included."""
        grid, binary, fraction = self.grid, self.binary, self.fraction
        document: dict[str, Any] = {
            "contract": self.contract,
            "version": GEOMETRY_CONTRACT_VERSION,
            "grid": {"lat_index0": grid.lat_index0, "lon_index0": grid.lon_index0, "rows": grid.rows,
                     "columns": grid.columns, "lat_first": grid.lat_first, "lon_first": grid.lon_first,
                     "resolution_x": grid.resolution_x, "resolution_y": grid.resolution_y, "crs": grid.crs},
            "domain": {"name": self.domain.name, "sha256": self.domain.sha256},
            "watershed": {"name": self.watershed.name, "sha256": self.watershed.sha256},
            "probe": {"year": self.probe.year, "first_stamp": self.probe.first_stamp,
                      "last_stamp": self.probe.last_stamp, "stamp_count": self.probe.stamp_count},
            "kernels": {
                _BINARY_KEY: {"row0": binary.row0, "col0": binary.col0, "rows": binary.shape[0],
                              "columns": binary.shape[1], "cell_count": binary.cell_count, "home_row": binary.row0,
                              "home_col": binary.col0, "valid_full": binary.n_valid_full,
                              "valid_stride4": binary.n_valid_stride4},
                _FRACTION_KEY: {"row0": fraction.row0, "col0": fraction.col0, "rows": fraction.shape[0],
                              "columns": fraction.shape[1], "weight_sum": fraction.weight_sum, "home_row": fraction.row0,
                              "home_col": fraction.col0, "valid_full": fraction.n_valid_full},
            },
            "watershed_centroid": {"lon": self.watershed_centroid[0], "lat": self.watershed_centroid[1]},
            "arrays_sha256": arrays_sha256,
        }
        document["fingerprint"] = hashlib.sha256(canonical_json_bytes(document)).hexdigest()
        return document

    def document(self) -> dict[str, Any]:
        """Return the fields of this geometry's ``geometry.json``.

        Returns
        -------
        dict
            ``contract`` and ``version``; ``grid`` with ``lat_index0``, ``lon_index0``,
            ``rows``, ``columns``, ``lat_first``, ``lon_first``, ``resolution_x``,
            ``resolution_y``, and ``crs``; ``domain`` and ``watershed``, each with ``name``
            and ``sha256``; ``probe`` with ``year``, ``first_stamp``, ``last_stamp``, and
            ``stamp_count``; ``kernels`` holding ``stormhub-binary`` with ``row0``,
            ``col0``, ``rows``, ``columns``, ``cell_count``, ``home_row``, ``home_col``,
            ``valid_full``, and ``valid_stride4``, and ``area-fraction`` with ``row0``,
            ``col0``, ``rows``, ``columns``, ``weight_sum``, ``home_row``, ``home_col``, and
            ``valid_full``; ``watershed_centroid`` with ``lon`` and ``lat``;
            ``arrays_sha256``; and ``fingerprint``. A kernel's ``rows`` and ``columns`` give
            its shape, and ``valid_full`` and ``valid_stride4`` count valid placements.
        """
        return self._document(self.arrays_sha256)

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON of every ``document()`` field except ``fingerprint`` itself."""
        return self._document(self.arrays_sha256)["fingerprint"]


def geometry_name(path: str | os.PathLike[str]) -> str:
    """Return the name of a scan geometry from its directory path.

    Parameters
    ----------
    path : str or os.PathLike
        A path whose final component is ``<name>.geometry``.

    Returns
    -------
    str
        ``<name>``, for example ``"duwamish"`` for ``"C:/work/duwamish.geometry"``.

    Raises
    ------
    ValueError
        If the final component does not end with ``.geometry`` or has nothing before it.
    """
    name = Path(path).name
    if not name.endswith(GEOMETRY_SUFFIX) or len(name) == len(GEOMETRY_SUFFIX):
        raise ValueError(f"A scan geometry directory must be named <name>{GEOMETRY_SUFFIX}; got {os.fspath(path)!r}.")
    return name[: -len(GEOMETRY_SUFFIX)]


def write_geometry(path: str | os.PathLike[str], geometry: ScanGeometry) -> Path:
    """Write a scan geometry as a ``<name>.geometry`` directory.

    The directory and its parents are created as needed. ``arrays.npz`` is written first and
    ``geometry.json`` last, each atomically through a ``.partial`` file. ``geometry.json``
    holds ``document()`` as UTF-8 JSON with sorted keys, two-space indentation, unescaped
    non-ASCII characters, and a final LF; the fingerprint is computed over canonical JSON,
    not over this text. Writing equal geometries produces identical files.

    Parameters
    ----------
    path : str or os.PathLike
        The artifact directory; its name must end with ``.geometry``.
    geometry : ScanGeometry
        The geometry to write.

    Returns
    -------
    pathlib.Path
        The artifact directory.

    Raises
    ------
    ValueError
        If the directory name does not end with ``.geometry`` or ``geometry`` is not a
        ``ScanGeometry``.
    OSError
        If a directory or file cannot be written.
    """
    directory = Path(path)
    geometry_name(directory)
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    arrays = geometry.arrays_bytes()
    document = geometry._document(hashlib.sha256(arrays).hexdigest())
    text = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    write_atomically(directory / _ARRAYS_NAME, arrays)
    write_atomically(directory / _JSON_NAME, text.encode("utf-8"))
    return directory


def _reject_constant(name: str) -> float:
    """Refuse the NaN and infinity constants that Python's JSON parser would otherwise accept."""
    raise ValueError(f"geometry.json holds {name}, which is not a JSON number.")


def _field(document: dict[str, Any], *keys: str) -> Any:
    """Return a nested ``geometry.json`` field, or raise ValueError naming it."""
    value: Any = document
    for depth, key in enumerate(keys):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"The field {'.'.join(keys[: depth + 1])} is missing.")
        value = value[key]
    return value


def _load_arrays(data: bytes) -> dict[str, np.ndarray]:
    """Load the six arrays from the bytes of ``arrays.npz`` without allowing pickled objects."""
    if not data.startswith(b"PK\x03\x04"):
        raise ValueError("arrays.npz is not a ZIP archive of .npy members.")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            missing = [f"{name}.npy" for name in ARRAY_NAMES if name not in archive.files]
            if missing:
                raise ValueError(f"arrays.npz lacks the members {missing}.")
            return {name: archive[name] for name in ARRAY_NAMES}
    except (OSError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"arrays.npz cannot be read: {error}") from error


def _rebuild(document: dict[str, Any], arrays: dict[str, np.ndarray]) -> ScanGeometry:
    """Build a geometry from ``geometry.json`` fields and archive arrays, then compare every recorded count."""
    binary_fields, fraction_fields = ("kernels", _BINARY_KEY), ("kernels", _FRACTION_KEY)
    geometry = ScanGeometry(
        grid=GeometryGrid(**{name: _field(document, "grid", name) for name in _GRID_FIELDS}),
        domain=SourceFile(_field(document, "domain", "name"), _field(document, "domain", "sha256")),
        watershed=SourceFile(_field(document, "watershed", "name"), _field(document, "watershed", "sha256")),
        probe=GeometryProbe(*(_field(document, "probe", name) for name in ("year", "first_stamp", "last_stamp",
                                                                            "stamp_count"))),
        valid_cells=arrays["valid_cells"],
        binary=BinaryKernel(arrays["kernel_stormhub_binary"], _field(document, *binary_fields, "row0"),
                            _field(document, *binary_fields, "col0"), arrays["valid_stormhub_binary_full"],
                            arrays["valid_stormhub_binary_stride4"]),
        fraction=FractionKernel(arrays["kernel_area_fraction"], _field(document, *fraction_fields, "row0"),
                            _field(document, *fraction_fields, "col0"), _field(document, *fraction_fields, "weight_sum"),
                            arrays["valid_area_fraction_full"]),
        watershed_centroid=(_field(document, "watershed_centroid", "lon"),
                            _field(document, "watershed_centroid", "lat")),
        contract=document["contract"],
    )
    binary, fraction = geometry.binary, geometry.fraction
    recorded = [
        (_BINARY_KEY, "rows", binary.shape[0]), (_BINARY_KEY, "columns", binary.shape[1]),
        (_BINARY_KEY, "cell_count", binary.cell_count), (_BINARY_KEY, "home_row", binary.row0),
        (_BINARY_KEY, "home_col", binary.col0), (_BINARY_KEY, "valid_full", binary.n_valid_full),
        (_BINARY_KEY, "valid_stride4", binary.n_valid_stride4),
        (_FRACTION_KEY, "rows", fraction.shape[0]), (_FRACTION_KEY, "columns", fraction.shape[1]),
        (_FRACTION_KEY, "home_row", fraction.row0), (_FRACTION_KEY, "home_col", fraction.col0),
        (_FRACTION_KEY, "valid_full", fraction.n_valid_full),
    ]
    for kernel, name, actual in recorded:
        value = _field(document, "kernels", kernel, name)
        if isinstance(value, bool) or not isinstance(value, int) or value != actual:
            raise ValueError(f"kernels.{kernel}.{name} records {value!r}, but the arrays give {actual}.")
    return geometry


def read_geometry(path: str | os.PathLike[str]) -> ScanGeometry:
    """Read and verify a scan geometry artifact.

    The reader rejects another contract or a major version other than 1 and ignores fields
    it does not know within major version 1. It checks ``arrays_sha256`` against the bytes of
    ``arrays.npz``; loads the six arrays without allowing pickled objects, ignoring other
    archive members; rebuilds the geometry, which runs every construction check; compares
    each recorded kernel shape, count, home, and weight sum with the arrays; and recomputes
    the fingerprint over every field of ``geometry.json`` except ``fingerprint``, unknown
    fields included.

    Parameters
    ----------
    path : str or os.PathLike
        The artifact directory, whose name ends with ``.geometry``.

    Returns
    -------
    ScanGeometry
        The geometry. Its ``document()`` holds the fields of version 1.0 only, so a geometry
        read from a later minor version with added fields has a different ``fingerprint``
        from the one that file records.

    Raises
    ------
    FileNotFoundError
        If ``geometry.json`` or ``arrays.npz`` does not exist.
    ValueError
        If the directory name does not end with ``.geometry`` or any check above fails; the
        message names the file and the field or member.
    """
    directory = Path(path)
    geometry_name(directory)
    json_path, arrays_path = directory / _JSON_NAME, directory / _ARRAYS_NAME
    for file in (json_path, arrays_path):
        if not file.is_file():
            raise FileNotFoundError(f"The scan geometry {directory} has no {file.name}.")
    try:
        document = json.loads(json_path.read_bytes().decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{json_path} is not valid UTF-8 JSON: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{json_path} is not a JSON object.")
    if document.get("contract") != GEOMETRY_CONTRACT:
        raise ValueError(f"{json_path} has contract {document.get('contract')!r}; expected {GEOMETRY_CONTRACT!r}.")
    version = document.get("version")
    if not isinstance(version, str) or version.split(".")[0] != GEOMETRY_CONTRACT_VERSION.split(".")[0]:
        raise ValueError(f"{json_path} has version {version!r}; this reader implements major version 1.")
    data = arrays_path.read_bytes()
    if document.get("arrays_sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError(f"{arrays_path} does not match the arrays_sha256 that {json_path} records.")
    try:
        geometry = _rebuild(document, _load_arrays(data))
    except ValueError as error:
        raise ValueError(f"{directory}: {error}") from error
    body = {key: value for key, value in document.items() if key != "fingerprint"}
    expected = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    if document.get("fingerprint") != expected:
        raise ValueError(f"{json_path} records the fingerprint {document.get('fingerprint')!r}, "
                         f"but its fields give {expected}.")
    return geometry
