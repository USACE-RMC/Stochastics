"""Terrain elevation on the catalog grid and the temperature lapse-rate options.

An ``ElevationGrid`` is one float64 elevation per catalog cell, in metres, with the SHA-256 fingerprint of its
little-endian bytes and a free-text source. It is built from an array (``elevation_from_array``) or by
area-averaging a DEM raster onto the catalog cells (``elevation_from_raster``, which needs rasterio and pyproj,
both in the ``domain`` extra). The values are terrain means at the resolution of the catalog cell, not point
elevations. ``ElevationGrid.save`` and ``ElevationGrid.load`` persist a grid as NPZ and verify its fingerprint
on load.

A ``LapseRate`` is the rate in K/m at which near-surface air temperature falls with height: no lapse (the default,
which leaves transposed temperature unchanged), one constant rate, or a table of twelve monthly rates, applied by
calendar month. The U.S. Standard Atmosphere (1976) gradient is 0.0065 K/m; observed near-surface rates in
mountain terrain are usually shallower and vary by season (Blandford et al. 2008; Minder et al. 2010), so a
regional monthly table is preferable. ``estimate_monthly_lapse_rates`` derives one from the catalog's own
daily-mean temperature blocks.

The AORC v1.1 stores carry no terrain variable (their arrays are the eight forcing fields and the three
coordinates), so an elevation grid always comes from a caller's array or DEM.

References
----------
NOAA, NASA and USAF (1976). U.S. Standard Atmosphere, 1976. NOAA-S/T 76-1562.

Blandford, T.R., Humes, K.S., Harshburger, B.J., Moore, B.C., Walden, V.P., Ye, J. (2008). Seasonal and synoptic
variations in near-surface air temperature lapse rates in a mountainous basin. Journal of Applied Meteorology and
Climatology 47, 249-261.

Minder, J.R., Mote, P.W., Lundquist, J.D. (2010). Surface temperature lapse rates over complex terrain: lessons
from the Cascade Mountains. Journal of Geophysical Research 115, D14122.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics._kernels import geometry as _compiled
from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask

if TYPE_CHECKING:
    from stochastics.catalog.catalog import StormCatalog
    from stochastics.catalog.temperature import CatalogTemperature

__all__ = [
    "ElevationGrid",
    "LapseRate",
    "elevation_from_array",
    "elevation_from_raster",
    "estimate_monthly_lapse_rates",
]

METRES_PER_FOOT = 0.3048
"""Metres per international foot (exact by definition)."""

_ELEVATION_UNITS = {"m": 1.0, "ft": METRES_PER_FOOT}
_LAPSE_UNITS = {"K/m": 1.0, "C/100m": 0.01}
_METHODS = ("none", "constant", "monthly")
_COVER_TOLERANCE = 1e-9
"""Relative shortfall of valid raster area below which a catalog cell still counts as wholly covered."""


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return an owned, read-only, C-contiguous copy."""
    owned = np.array(array, dtype=np.float64, order="C", copy=True)
    owned.flags.writeable = False
    return owned


@dataclass(frozen=True, eq=False)
class ElevationGrid:
    """Terrain elevation in metres, one value per cell of a catalog grid.

    Parameters
    ----------
    values : numpy.ndarray
        ``(rows, columns)`` elevations (row 0 the bottom row), or the same values flat in row-major order. NaN
        marks a cell without terrain; infinities are refused.
    grid : stochastics.geometry.Grid
        The catalog grid the values lie on.
    units : {"m", "ft"}, default "m"
        The units of ``values``; feet are converted to metres (0.3048 m per foot), and the grid then records "m".
    source : str
        Where the values came from (a file name and digest, a dataset name); not empty.

    Raises
    ------
    TypeError
        If ``grid`` is not a ``Grid`` or ``source`` is not a string.
    ValueError
        If the units are not "m" or "ft", the grid is not valid, the values do not fit it or hold an infinity, or
        ``source`` is empty.

    Notes
    -----
    The values, not the raster, are the shipped input: a recipe pins ``fingerprint``, and every holder refuses a
    mismatch. A materializer on another machine should ``load`` the grid ``save`` wrote rather than reproject the
    raster through ``elevation_from_raster``, because PROJ and the platform's libm can differ in the last bit and
    one changed bit changes the fingerprint.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="EPSG:5070")
    >>> ElevationGrid([[100.0, 1000.0]], grid, units="ft", source="example").values.tolist()
    [[30.48, 304.8]]
    """

    values: np.ndarray
    grid: Grid
    _: KW_ONLY
    units: str = "m"
    source: str

    def __post_init__(self) -> None:
        """Check the grid, convert to metres and store the values read-only."""
        if not isinstance(self.grid, Grid):
            raise TypeError(f"grid must be a Grid; got {type(self.grid).__name__}.")
        is_valid, messages = self.grid.validate()
        if not is_valid:
            raise ValueError("grid is not valid: " + " ".join(messages))
        if self.units not in _ELEVATION_UNITS:
            raise ValueError(f"units must be 'm' or 'ft'; got {self.units!r}.")
        if not isinstance(self.source, str):
            raise TypeError(f"source must be a string; got {type(self.source).__name__}.")
        if not self.source.strip():
            raise ValueError("source must name where the elevations came from; got an empty string.")
        try:
            array = np.asarray(self.values, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("values must be numbers.") from None
        if array.shape == (self.grid.cell_count,):
            array = array.reshape(self.grid.shape)
        if array.shape != self.grid.shape:
            raise ValueError(f"values must have the grid's shape {self.grid.shape}; got {array.shape}.")
        if np.isinf(array).any():
            raise ValueError("values must be finite or NaN; got an infinity.")
        factor = _ELEVATION_UNITS[self.units]
        metres = array if factor == 1.0 else array * factor
        # One NaN bit pattern and no negative zero, so equal elevations always have one fingerprint.
        metres = np.where(np.isnan(metres), np.nan, metres) + 0.0
        object.__setattr__(self, "values", _read_only(metres))
        object.__setattr__(self, "units", "m")

    @property
    def fingerprint(self) -> str:
        """The lower-case hexadecimal SHA-256 of the metres as little-endian float64, row-major."""
        return hashlib.sha256(self.values.astype("<f8", copy=False).tobytes()).hexdigest()

    def save(self, path: str | Path) -> Path:
        """Write the grid as an uncompressed NPZ file.

        The members are ``values`` (float64 little-endian metres, row-major), ``grid`` (the grid descriptor,
        ``Grid.to_dict`` as JSON text), ``units`` (``"m"``), ``source`` and ``fingerprint``; none needs pickling.

        Parameters
        ----------
        path : str or pathlib.Path
            The file to write, used exactly as given (no suffix is added).

        Returns
        -------
        pathlib.Path
            The path written.

        Raises
        ------
        TypeError
            If ``path`` is not a string or a path.
        """
        if not isinstance(path, (str, Path)):
            raise TypeError(f"path must be a string or a Path; got {type(path).__name__}.")
        target = Path(path)
        members = {"values": self.values.astype("<f8"),
                   "grid": np.array(json.dumps(self.grid.to_dict())),
                   "units": np.array(self.units), "source": np.array(self.source),
                   "fingerprint": np.array(self.fingerprint)}
        with target.open("wb") as handle:
            np.savez(handle, **members)
        return target

    @classmethod
    def load(cls, path: str | Path) -> ElevationGrid:
        """Read a grid written by ``save``, verifying its fingerprint.

        Parameters
        ----------
        path : str or pathlib.Path
            The NPZ file.

        Returns
        -------
        ElevationGrid
            The grid, bit for bit the one saved.

        Raises
        ------
        TypeError
            If ``path`` is not a string or a path.
        ValueError
            If a member is missing or the values' SHA-256 differs from the recorded fingerprint.
        """
        if not isinstance(path, (str, Path)):
            raise TypeError(f"path must be a string or a Path; got {type(path).__name__}.")
        with np.load(Path(path), allow_pickle=False) as archive:
            missing = sorted({"values", "grid", "units", "source", "fingerprint"} - set(archive.files))
            if missing:
                raise ValueError(f"{path} is not a saved ElevationGrid; missing members {missing}.")
            values = np.asarray(archive["values"], dtype="<f8")
            grid = Grid.from_dict(json.loads(str(archive["grid"])))
            units, source, fingerprint = str(archive["units"]), str(archive["source"]), str(archive["fingerprint"])
        loaded = cls(values, grid, units=units, source=source)
        if loaded.fingerprint != fingerprint:
            raise ValueError(f"The elevation values in {path} do not match their recorded fingerprint "
                             f"{fingerprint}; got {loaded.fingerprint}.")
        return loaded

    def __eq__(self, other: object) -> bool:
        """Equal when the grids, the sources and the value bytes are equal."""
        if not isinstance(other, ElevationGrid):
            return NotImplemented
        return self.grid == other.grid and self.source == other.source and self.fingerprint == other.fingerprint

    def __hash__(self) -> int:
        """Hash the grid, the source and the fingerprint."""
        return hash((self.grid, self.source, self.fingerprint))


def elevation_from_array(values: Any, grid: Grid, *, units: str, source: str) -> ElevationGrid:
    """Build an elevation grid from caller-supplied values.

    Parameters
    ----------
    values : array_like
        ``(rows, columns)`` elevations on ``grid`` (row 0 the bottom row), or the same values flat, row-major.
    grid : stochastics.geometry.Grid
        The catalog grid.
    units : {"m", "ft"}
        The units of ``values``.
    source : str
        Where the values came from.

    Returns
    -------
    ElevationGrid
        The values in metres.

    Raises
    ------
    TypeError
        If ``grid`` is not a ``Grid``.
    ValueError
        If the units are unknown or the values do not fit the grid.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="EPSG:5070")
    >>> elevation_from_array([[250.0]], grid, units="m", source="survey").values.tolist()
    [[250.0]]
    """
    return ElevationGrid(values, grid, units=units, source=source)


def _parse_crs(token: str, name: str) -> Any:
    """Return a pyproj CRS for a token, or raise ``ValueError`` naming it."""
    from pyproj import CRS  # noqa: PLC0415
    from pyproj.exceptions import CRSError  # noqa: PLC0415

    try:
        return CRS.from_user_input(token)
    except CRSError:
        raise ValueError(f"{name} {token!r} is not a coordinate reference system pyproj can read.") from None


def elevation_from_raster(path: str | Path, grid: Grid, *, units: str = "m") -> ElevationGrid:
    """Area-average a DEM raster onto the catalog grid's cells.

    Each raster cell is a quadrilateral whose four corners are transformed into the grid's CRS (identically when
    the CRSs are equal) and clipped exactly against every catalog cell it meets, by the Sutherland-Hodgman stages
    of ``rasterize``. A catalog cell's elevation is the sum of ``overlap area * value`` over the valid raster cells
    divided by the sum of their overlap areas, both accumulated in the raster's row-major order (the northern row
    first). A catalog cell that the valid raster cells do not wholly cover (a relative shortfall above 1e-9) is
    NaN: the mean of part of a cell is never reported as the cell's.

    The archive's sampling map is not reused: it is a nearest-neighbour map from the AORC latitude-longitude
    cells, which a DEM of another resolution does not share, and nearest-neighbour sampling would give point
    elevations rather than cell means.

    Parameters
    ----------
    path : str or pathlib.Path
        A single-band raster rasterio can read, with a CRS. Its nodata value and NaN cells are invalid.
    grid : stochastics.geometry.Grid
        The catalog grid; its CRS token must be one pyproj reads.
    units : {"m", "ft"}, default "m"
        The units of the raster values.

    Returns
    -------
    ElevationGrid
        The cell means in metres; ``source`` is ``"raster:<file name>#sha256=<digest of the file>"``.

    Raises
    ------
    TypeError
        If ``grid`` is not a ``Grid``.
    ValueError
        If the units are unknown, the file does not exist, has no CRS or not one band, has a non-finite scale or
        offset, a CRS is unreadable, or the grid CRS is geographic.
    ImportError
        If rasterio or pyproj is not installed (the ``domain`` extra brings both).

    Notes
    -----
    The raster's band scale and offset are applied (``scale * stored + offset``) before averaging. A raster cell's
    edges are taken as straight lines between its transformed corners, which is exact when the CRSs are equal and
    accurate to the curvature of a cell edge otherwise. Cell overlap areas are planar areas in the grid's CRS: a
    geographic grid CRS is refused, and the weights are true ground areas only when the grid CRS is equal-area
    (as the catalog's SHG grid, EPSG:5070, is); on any other projected CRS they carry its areal distortion.

    The corner transforms run through PROJ and the platform's libm, which can differ in the last bit between
    platforms, so a grid built here on one machine may not reproduce the fingerprint on another. Build the grid
    once, ``ElevationGrid.save`` it, and have a materializer on another machine ``ElevationGrid.load`` it.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 4.0, 4.0, rows=1, columns=1, crs="EPSG:5070")
    >>> elevation_from_raster("dem.tif", grid).values.shape  # doctest: +SKIP
    (1, 1)
    """
    if not isinstance(grid, Grid):
        raise TypeError(f"grid must be a Grid; got {type(grid).__name__}.")
    if units not in _ELEVATION_UNITS:
        raise ValueError(f"units must be 'm' or 'ft'; got {units!r}.")
    is_valid, messages = grid.validate()
    if not is_valid:
        raise ValueError("grid is not valid: " + " ".join(messages))
    raster_path = Path(path)
    if not raster_path.is_file():
        raise ValueError(f"path {str(raster_path)!r} is not a file.")
    import rasterio  # noqa: PLC0415
    from pynumerics.identity import file_sha256  # noqa: PLC0415
    from pyproj import Transformer  # noqa: PLC0415
    from rasterio.windows import Window, from_bounds  # noqa: PLC0415

    grid_crs = _parse_crs(grid.crs, "grid.crs")
    if grid_crs.is_geographic:
        raise ValueError(f"grid.crs {grid.crs!r} is geographic; the overlap areas need a projected (preferably "
                         "equal-area) grid CRS.")
    with rasterio.open(raster_path) as dataset:
        if dataset.count != 1:
            raise ValueError(f"path {raster_path.name!r} has {dataset.count} bands; one is needed.")
        if dataset.crs is None:
            raise ValueError(f"path {raster_path.name!r} has no coordinate reference system.")
        raster_crs = _parse_crs(dataset.crs.to_wkt(), "The raster CRS")
        same = raster_crs.equals(grid_crs, ignore_axis_order=True)
        to_grid = None if same else Transformer.from_crs(raster_crs, grid_crs, always_xy=True)
        # Read only the raster window under the grid's extent (outward-rounded, one cell of margin).
        extent = (grid.origin_x, grid.origin_y, grid.origin_x + grid.columns * grid.cell_width,
                  grid.origin_y + grid.rows * grid.cell_height)
        if not same:
            extent = Transformer.from_crs(grid_crs, raster_crs, always_xy=True).transform_bounds(*extent,
                                                                                               densify_pts=21)
        window = from_bounds(*extent, transform=dataset.transform)
        row0 = max(int(math.floor(window.row_off)) - 1, 0)
        col0 = max(int(math.floor(window.col_off)) - 1, 0)
        row1 = min(int(math.ceil(window.row_off + window.height)) + 1, dataset.height)
        col1 = min(int(math.ceil(window.col_off + window.width)) + 1, dataset.width)
        if row1 <= row0 or col1 <= col0:
            data = np.zeros((0, 0))
            valid = np.zeros((0, 0), dtype=bool)
        else:
            read_window = Window(col0, row0, col1 - col0, row1 - row0)
            band = dataset.read(1, window=read_window, masked=True)
            data = np.ma.getdata(band).astype(np.float64)
            valid = ~np.ma.getmaskarray(band) & np.isfinite(data)
            # Stored values are scale * value + offset (GDAL's convention); the identity leaves them untouched.
            scale, offset = float(dataset.scales[0]), float(dataset.offsets[0])
            if not (math.isfinite(scale) and math.isfinite(offset)):
                raise ValueError(f"path {raster_path.name!r} has a non-finite scale or offset.")
            if scale != 1.0:
                data = data * scale
            if offset != 0.0:
                data = data + offset
        transform = dataset.transform
    height, width = data.shape
    # Corner (i, j) of the window in the raster CRS, then in the grid's.
    corner_rows, corner_columns = np.meshgrid(np.arange(row0, row0 + height + 1, dtype=np.float64),
                                              np.arange(col0, col0 + width + 1, dtype=np.float64), indexing="ij")
    corner_x = transform.c + transform.a * corner_columns + transform.b * corner_rows
    corner_y = transform.f + transform.d * corner_columns + transform.e * corner_rows
    if to_grid is not None:
        corner_x, corner_y = to_grid.transform(corner_x, corner_y)
        corner_x, corner_y = np.asarray(corner_x, dtype=np.float64), np.asarray(corner_y, dtype=np.float64)
    rows_index, columns_index = np.nonzero(valid)
    quad_x = np.stack([corner_x[rows_index, columns_index], corner_x[rows_index, columns_index + 1],
                       corner_x[rows_index + 1, columns_index + 1], corner_x[rows_index + 1, columns_index]], axis=1)
    quad_y = np.stack([corner_y[rows_index, columns_index], corner_y[rows_index, columns_index + 1],
                       corner_y[rows_index + 1, columns_index + 1], corner_y[rows_index + 1, columns_index]], axis=1)
    finite = np.isfinite(quad_x).all(axis=1) & np.isfinite(quad_y).all(axis=1)
    quad_x, quad_y = quad_x[finite], quad_y[finite]
    cell_values = np.ascontiguousarray(data[rows_index, columns_index][finite])
    # The clipper keeps positive (counter-clockwise) areas; a north-up raster lists its corners clockwise.
    twice_area = ((quad_x[:, 0] * quad_y[:, 1] - quad_x[:, 1] * quad_y[:, 0])
                  + (quad_x[:, 1] * quad_y[:, 2] - quad_x[:, 2] * quad_y[:, 1])
                  + (quad_x[:, 2] * quad_y[:, 3] - quad_x[:, 3] * quad_y[:, 2])
                  + (quad_x[:, 3] * quad_y[:, 0] - quad_x[:, 0] * quad_y[:, 3]))
    clockwise = twice_area < 0.0
    quad_x[clockwise] = quad_x[clockwise][:, ::-1]
    quad_y[clockwise] = quad_y[clockwise][:, ::-1]
    sums, areas = _compiled.quad_area_sums(np.ascontiguousarray(quad_x), np.ascontiguousarray(quad_y), cell_values,
                                           float(grid.origin_x), float(grid.origin_y), float(grid.cell_width),
                                           float(grid.cell_height), grid.rows, grid.columns)
    covered = areas >= grid.cell_area * (1.0 - _COVER_TOLERANCE)
    means = np.full(grid.shape, np.nan)
    np.divide(sums, areas, out=means, where=covered)
    source = f"raster:{raster_path.name}#sha256={file_sha256(raster_path)}"
    return ElevationGrid(means, grid, units=units, source=source)


def _rate(value: object, name: str, factor: float) -> float:
    """Return one finite rate in K/m, or raise naming it."""
    if isinstance(value, (bool, str, bytes)):
        raise TypeError(f"{name} must be a number; got {value!r}.")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number; got {value!r}.") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {number!r}.")
    return number if factor == 1.0 else number * factor


def _lapse_factor(units: object) -> float:
    """Return the factor to K/m of a lapse-rate unit, or raise."""
    if units not in _LAPSE_UNITS:
        raise ValueError(f"units must be 'K/m' or 'C/100m'; got {units!r}.")
    return _LAPSE_UNITS[units]  # type: ignore[index]



def _months(values: object, name: str) -> tuple[int, ...]:
    """Return sorted, distinct calendar months 1 to 12, or raise naming them."""
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, (Sequence, np.ndarray)):
        raise TypeError(f"{name} must be a sequence of calendar months; got {type(values).__name__}.")
    months = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must hold integer months; got {value!r}.")
        months.append(int(value))
    if any(month < 1 or month > 12 for month in months) or len(set(months)) != len(months):
        raise ValueError(f"{name} must hold distinct months from 1 to 12; got {months}.")
    return tuple(sorted(months))


@dataclass(frozen=True)
class LapseRate:
    """The rate in K/m at which near-surface air temperature falls with height, by calendar month.

    Build one with ``none``, ``constant`` or ``monthly``; a positive rate cools a cell that is higher than the
    cell its temperature came from.

    Parameters
    ----------
    method : {"none", "constant", "monthly"}
        No lapse, one rate for every month, or twelve monthly rates.
    rates : tuple of float
        The rates in K/m: none, one, or twelve (January first).
    filled_months : tuple of int, default ()
        For a monthly table, the months whose rate was filled in rather than estimated.

    Raises
    ------
    TypeError
        If a rate is not a number or a filled month is not an integer.
    ValueError
        If the method is unknown, the rate count does not match it, a rate is not finite, or filled months are
        given for a method other than "monthly" or are not distinct months from 1 to 12.

    Examples
    --------
    >>> LapseRate.constant(0.5, units="C/100m").rate_for_months([1, 7]).tolist()
    [0.005, 0.005]
    >>> LapseRate.none().to_dict()
    {'method': 'none', 'lapse_rate_K_per_m': None}
    """

    method: str
    rates: tuple[float, ...]
    filled_months: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Check the method, the rate count and the filled months."""
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}; got {self.method!r}.")
        rates = tuple(_rate(value, "rate", 1.0) for value in self.rates)
        expected = {"none": 0, "constant": 1, "monthly": 12}[self.method]
        if len(rates) != expected:
            raise ValueError(f"A {self.method!r} lapse rate holds {expected} rates; got {len(rates)}"
                             + (" (a monthly table holds 12)." if self.method == "monthly" else "."))
        filled = _months(self.filled_months, "filled_months")
        if filled and self.method != "monthly":
            raise ValueError(f"filled_months applies to a monthly table only; got method {self.method!r}.")
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "filled_months", filled)

    @classmethod
    def none(cls) -> LapseRate:
        """No lapse: transposed temperature is left unchanged.

        Returns
        -------
        LapseRate
            The rate 0 K/m in every month.
        """
        return cls("none", ())

    @classmethod
    def constant(cls, rate: float, *, units: str = "K/m") -> LapseRate:
        """One lapse rate for every month.

        Parameters
        ----------
        rate : float
            The rate; finite.
        units : {"K/m", "C/100m"}, default "K/m"
            The units of ``rate``.

        Returns
        -------
        LapseRate
            The rate in K/m.

        Raises
        ------
        TypeError
            If ``rate`` is not a number.
        ValueError
            If the units are unknown or the rate is not finite.
        """
        return cls("constant", (_rate(rate, "rate", _lapse_factor(units)),))

    @classmethod
    def monthly(cls, rates: Sequence[float], *, units: str = "K/m",
                filled_months: Sequence[int] = ()) -> LapseRate:
        """Twelve lapse rates, January first.

        Parameters
        ----------
        rates : sequence of float
            Twelve finite rates.
        units : {"K/m", "C/100m"}, default "K/m"
            The units of ``rates``.
        filled_months : sequence of int, default ()
            The months whose rate was filled in rather than estimated.

        Returns
        -------
        LapseRate
            The rates in K/m.

        Raises
        ------
        TypeError
            If ``rates`` is not a sequence, a rate is not a number, or a filled month is not an integer.
        ValueError
            If there are not 12 rates, the units are unknown, a rate is not finite, or the filled months are not
            distinct months from 1 to 12.
        """
        factor = _lapse_factor(units)
        if isinstance(rates, (str, bytes, Mapping)) or not isinstance(rates, (Sequence, np.ndarray)):
            raise TypeError(f"rates must be a sequence of 12 numbers; got {type(rates).__name__}.")
        values = list(rates)
        if len(values) != 12:
            raise ValueError(f"rates must hold 12 monthly values; got {len(values)}.")
        return cls("monthly", tuple(_rate(value, f"rates[{k}]", factor) for k, value in enumerate(values)),
                   tuple(filled_months))

    def rate_for_months(self, months: Any) -> np.ndarray:
        """Return the rate in K/m for each calendar month given.

        Parameters
        ----------
        months : array_like of int
            Calendar months, 1 (January) to 12.

        Returns
        -------
        numpy.ndarray
            The float64 rates, of the shape of ``months``; zeros for no lapse.

        Raises
        ------
        ValueError
            If a month is not an integer from 1 to 12.
        """
        array = np.asarray(months)
        if array.dtype.kind not in "iu":
            raise ValueError(f"months must be integers from 1 to 12; got dtype {array.dtype}.")
        if array.size and (int(array.min()) < 1 or int(array.max()) > 12):
            raise ValueError("months must be integers from 1 to 12.")
        if self.method == "none":
            return np.zeros(array.shape, dtype=np.float64)
        if self.method == "constant":
            return np.full(array.shape, self.rates[0], dtype=np.float64)
        return np.asarray(self.rates, dtype=np.float64)[array - 1]

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready form.

        Returns
        -------
        dict
            ``{"method", "lapse_rate_K_per_m"}``: None, one number, or a list of twelve; a monthly table with filled
            months also carries ``"filled_months"``.
        """
        value: Any = None if self.method == "none" else (
            self.rates[0] if self.method == "constant" else list(self.rates))
        document: dict[str, Any] = {"method": self.method, "lapse_rate_K_per_m": value}
        if self.filled_months:
            document["filled_months"] = list(self.filled_months)
        return document

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> LapseRate:
        """Rebuild a lapse rate from ``to_dict`` output.

        Parameters
        ----------
        document : Mapping
            ``{"method", "lapse_rate_K_per_m"}``, and ``"filled_months"`` for a monthly table that has them.

        Returns
        -------
        LapseRate
            The lapse rate.

        Raises
        ------
        ValueError
            If ``document`` is not a mapping, a key is missing or extra, or the values do not fit the method (a
            value of the wrong type included).
        """
        if not isinstance(document, Mapping):
            raise ValueError(f"document must be a mapping; got {type(document).__name__}.")
        keys = set(document)
        if not {"method", "lapse_rate_K_per_m"} <= keys <= {"method", "lapse_rate_K_per_m", "filled_months"}:
            raise ValueError("document must hold 'method' and 'lapse_rate_K_per_m' (and optionally "
                             f"'filled_months'); got {sorted(keys)}.")
        method, value = document["method"], document["lapse_rate_K_per_m"]
        try:
            if method == "none" and value is None and "filled_months" not in keys:
                return cls.none()
            if method == "constant" and "filled_months" not in keys:
                return cls.constant(value)
            if method == "monthly":
                return cls.monthly(value, filled_months=document.get("filled_months", ()))
        except TypeError as error:
            raise ValueError(str(error)) from None
        raise ValueError(f"document does not describe a lapse rate: method {method!r} with "
                         f"lapse_rate_K_per_m {value!r} and keys {sorted(keys)}.")


def _clipped_window(storm: Any, shape: tuple[int, int], grid: Grid) -> tuple[tuple[slice, slice],
                                                                             tuple[slice, slice]] | None:
    """Return the grid and block slices of a footprint's on-grid part, or None when none of it is on the grid."""
    rows, columns = shape
    row_low, row_high = max(storm.footprint_row, 0), min(storm.footprint_row + rows, grid.rows)
    column_low, column_high = max(storm.footprint_column, 0), min(storm.footprint_column + columns, grid.columns)
    if row_low >= row_high or column_low >= column_high:
        return None
    on_grid = (slice(row_low, row_high), slice(column_low, column_high))
    in_block = (slice(row_low - storm.footprint_row, row_high - storm.footprint_row),
                slice(column_low - storm.footprint_column, column_high - storm.footprint_column))
    return on_grid, in_block


def estimate_monthly_lapse_rates(temperature: CatalogTemperature, elevation: ElevationGrid, *,
                                 catalog: StormCatalog, domain_mask: CellWeightMask | None = None,
                                 fill: LapseRate | None = None) -> LapseRate:
    """Estimate twelve monthly lapse rates by regressing daily-mean temperature on elevation within each day.

    Each storm-day (one day of one storm's block) gets its own offset, so day-to-day weather never enters the
    slope; the slope is pooled over the storm-days of each calendar month. The observations of a storm-day are its
    valid cells (a finite temperature on a cell with a finite elevation, inside ``domain_mask`` when one is given,
    on the grid). Their elevation and temperature are centred on the storm-day's means (Numerics
    ``Statistics.Mean``, a sequential sum in the footprint's row-major cell order), and the month's centred values,
    in catalog storm order, then day order, then cell order, are fitted through the origin by Numerics
    ``LinearRegression``. This is the least-squares slope of the model with one intercept per storm-day; the
    month's rate is minus the slope.

    Parameters
    ----------
    temperature : stochastics.catalog.CatalogTemperature
        The catalog's daily-mean temperature blocks, in kelvin.
    elevation : ElevationGrid
        Elevation on the catalog grid, in metres.
    catalog : stochastics.catalog.StormCatalog
        The catalog the blocks belong to; it places each block's footprint on the grid. Footprint cells off the
        grid are skipped.
    domain_mask : stochastics.geometry.CellWeightMask, optional
        Cells to use (those with a positive weight), on the catalog grid; every cell by default.
    fill : LapseRate, optional
        A constant rate for the months without enough data. By default such months are refused.

    Returns
    -------
    LapseRate
        A monthly table in K/m; ``filled_months`` lists the months that took ``fill``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the blocks do not belong to the catalog, the grids differ, ``fill`` is not a constant rate, or, without
        ``fill``, a month has fewer than three centred observations or no spread of elevation within a storm-day
        (the message names the months).

    Notes
    -----
    Near-surface rates vary with inversions and with windward versus lee slopes, which one monthly rate cannot
    represent. A storm-day whose valid cells share one elevation carries no information about the rate and is
    skipped (tested exactly, before centring).

    Examples
    --------
    >>> rates = estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog)  # doctest: +SKIP
    >>> rates.rate_for_months([1]).shape  # doctest: +SKIP
    (1,)
    """
    from stochastics.catalog.catalog import StormCatalog  # noqa: PLC0415
    from stochastics.catalog.temperature import CatalogTemperature  # noqa: PLC0415

    if not isinstance(temperature, CatalogTemperature):
        raise TypeError(f"temperature must be a CatalogTemperature; got {type(temperature).__name__}.")
    if not isinstance(elevation, ElevationGrid):
        raise TypeError(f"elevation must be an ElevationGrid; got {type(elevation).__name__}.")
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    if fill is not None:
        if not isinstance(fill, LapseRate):
            raise TypeError(f"fill must be a LapseRate or None; got {type(fill).__name__}.")
        if fill.method != "constant":
            raise ValueError(f"fill must be a constant rate (LapseRate.constant); got method {fill.method!r}.")
    temperature.check_catalog(catalog)
    grid = catalog.grid
    if elevation.grid != grid:
        raise ValueError("elevation must lie on the catalog's grid.")
    inside = np.ones(grid.shape, dtype=bool)
    if domain_mask is not None:
        if not isinstance(domain_mask, CellWeightMask):
            raise TypeError(f"domain_mask must be a CellWeightMask; got {type(domain_mask).__name__}.")
        if domain_mask.grid != grid:
            raise ValueError("domain_mask must lie on the catalog's grid.")
        inside = domain_mask.to_dense_grid() > 0.0
    usable = inside & np.isfinite(elevation.values)
    from pynumerics.statistics import mean  # noqa: PLC0415  (starts .NET on first use)

    # The fit is a regression through the origin on centred values, slope = sum(x y) / sum(x x), accumulated per month as the
    # storm-days go: a basin-scale catalog holds billions of cell-days a month, past a 32-bit count and any memory budget.
    sxy = np.zeros(12)
    sxx = np.zeros(12)
    counts = np.zeros(12, dtype=np.int64)
    spread = np.zeros(12, dtype=bool)
    for index, storm in enumerate(catalog.storms):
        block = temperature.block(index)
        windows = _clipped_window(storm, block.shape[1:], grid)
        if windows is None:
            continue
        on_grid, in_block = windows
        z = elevation.values[on_grid].reshape(-1)
        keep = usable[on_grid].reshape(-1)
        start = temperature.block_start(index)
        for day in range(block.shape[0]):
            values = block[day][in_block].astype(np.float64).reshape(-1)
            valid = keep & np.isfinite(values)
            if np.count_nonzero(valid) < 2:
                continue
            day_z, day_t = z[valid], values[valid]
            # One elevation carries no information; centring it would leave only rounding residue, not spread.
            if np.ptp(day_z) == 0.0:
                continue
            month = (start + timedelta(days=day)).month
            x = day_z - mean(day_z)
            y = day_t - mean(day_t)
            sxy[month - 1] += float(x @ y)
            sxx[month - 1] += float(x @ x)
            counts[month - 1] += x.size
            spread[month - 1] |= bool(np.any(x != 0.0))

    rates: list[float] = []
    filled: list[int] = []
    for k in range(12):
        if counts[k] < 3 or not spread[k] or sxx[k] == 0.0:
            filled.append(k + 1)
            rates.append(math.nan)
            continue
        rates.append(-sxy[k] / sxx[k])
    if filled and fill is None:
        names = ", ".join(calendar.month_name[month] for month in filled)
        raise ValueError("Too few valid cell-days (three or more centred observations, with a spread of elevation "
                         f"within a storm-day) to estimate a lapse rate in {names}; pass fill to fill them.")
    if filled:
        rates = [fill.rates[0] if month in filled else rate for month, rate in zip(range(1, 13), rates)]
    return LapseRate.monthly(rates, filled_months=filled)
