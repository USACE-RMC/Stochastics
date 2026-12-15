"""GROW on a barrier-wide search grid: the layout, the barriers, the exceedance tables, the build, the record and the map.

``load_layout``   every placement of a member basin on its grid (``search_grid``), with its spill share and the grid's
                  outside-coverage raster.
``barrier_fields`` the layout against the study's hard barriers, every placement's share across its soft ones, and the two
                  entries of the record.
``site_tables``   the exceedance tables of every lattice placement, inside and across the barrier, with width readings at the
                  ladder lags (1, 2, 4 and 8 basin extents, rounded to the lattice so a neighbour is a lattice placement);
                  cached as ``pot_<member>.npz`` beside the cube and reused only while its ``tables_identity`` holds.
``storm_spill``   each domain site's storms with most of their 72-hour rain across the barrier.
``run``           the build (``stochastics.domain.grow.build``) with its spill report, the record (``domain_build_<member>.json``,
                  strict JSON, carrying each barrier's buffer and scope, the method's ``qualification`` and
                  ``experimental: true``) and the map (``map_<member>.png``): footprint unions over the basin outline,
                  never footprint centres. It asks for no opt-in: the opt-in is the study file's (``domain.experimental``).

The hand-drawn transposition domain is passed only to the map and the record, to be drawn as a dashed reference.
"""

from __future__ import annotations

import json
import time
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

from stochastics.study.sst_steps.day_cube import FIRST_DAY
from stochastics.study.sst_steps.search_grid import IDENTITY, LATTICE_CELLS, LATTICE_KM

__all__ = ["BUFFER_TOLERANCE_KM", "LADDER", "SERIES", "YEARS", "atlas14_field", "barrier_fields", "cell_mean_annual_maximum", "draw_map", "edge_summary", "lag_cells", "load_layout", "run",
           "normal_ratio", "site_tables", "storm_spill", "tables_identity"]

LADDER = (1, 2, 4, 8)
"""The width lags tried, in basin extents."""

YEARS = np.arange(1980, 2025)
"""The water years of the record."""

SERIES = "72-hour declustered peaks"
"""The series the exceedance tables hold: ``stochastics.domain.grow.exceedances.exceedance_tables`` at its default three-day window."""

BUFFER_TOLERANCE_KM = 0.0005
"""How far a barrier record's stated ``buffer_km`` may sit from the buffer the build computes: the rounding of the grid record."""


def planned_scope(grid_record: dict, member: str, stated: dict, grid_dir: Path | None = None) -> str:
    """Return the buffer scope a member's strip was sampled against, refusing a grid planned on another barrier.

    Parameters
    ----------
    grid_record : dict
        The grid's ``grid.json``.
    member : str
        The member basin.
    stated : dict
        The barrier the build is asked to grow through (``stochastics.domain.grow.barrier.units_of``).
    grid_dir : pathlib.Path, optional
        The grid's folder, against which a relative barrier file the record names is read. Default the working folder.

    Returns
    -------
    str
        The member's recorded ``buffer_scope``.

    Raises
    ------
    ValueError
        If the member records no ``buffer_scope`` (a grid planned before the scope was recorded), if its barrier cannot be
        read back, or if that barrier differs from ``stated``; each names the remedy, re-planning the grid.
    """
    from stochastics.domain.grow import barrier as barrier_mod

    planned = grid_record["members"][member]
    name = grid_record.get("name", "the grid")
    if "buffer_scope" not in planned:
        raise ValueError(f"{name}: member {member} records no buffer_scope, so which buffer its strip was sampled against is unknown; "
                         "re-plan the grid (search_grid.plan_grid records it).")
    spec = planned.get("barrier_spec")
    if spec is None:
        path = Path(planned.get("barrier", ""))
        # A grid planned on Windows records a drive path, which is not absolute to a POSIX Path.
        if grid_dir is not None and not path.is_absolute() and not PureWindowsPath(planned["barrier"]).is_absolute():
            path = Path(grid_dir) / path
        if not planned.get("barrier") or not path.is_file():
            raise ValueError(f"{name}: member {member} records neither its barrier nor a barrier file that exists; re-plan the grid.")
        spec = json.loads(path.read_text("utf-8"))
    differ = barrier_mod.differences(spec, stated)
    if differ:
        raise ValueError(f"{name}: member {member} was planned on another barrier (it differs in {', '.join(differ)}); re-plan the grid on "
                         "this barrier, or name the grid's barrier.")
    return str(planned["buffer_scope"])


def lag_cells(extent_cells: int, ladder=LADDER, step: int = LATTICE_CELLS) -> list[int]:
    """Return the ladder lags in cells, each rounded to a multiple of the lattice step and distinct.

    Parameters
    ----------
    extent_cells : int
        The basin mask's larger side.
    ladder : sequence of float, default LADDER
        The lags in extents.
    step : int, default LATTICE_CELLS
        The lattice step.

    Returns
    -------
    list of int
        Lags in cells, ascending.
    """
    lags = sorted({max(step, int(round(extent_cells * f / step)) * step) for f in ladder})
    return lags


def load_layout(grid_dir: Path, member: str) -> tuple[Any, np.ndarray, dict]:
    """Return a member's layout on its grid, the grid's outside-coverage raster for it and the grid record.

    Parameters
    ----------
    grid_dir : pathlib.Path
        The grid's folder.
    member : str
        The member basin.

    Returns
    -------
    tuple
        ``(layout, outside, record)``.
    """
    from stochastics.geometry.grid import Grid
    from stochastics.geometry.mask import CellWeightMask
    from stochastics.domain.grow.layout import Layout

    record = json.loads((grid_dir / "grid.json").read_text("utf-8"))
    g = record["grid"]
    grid = Grid(g["origin_x"], g["origin_y"], g["cell"], g["cell"], g["rows"], g["columns"], "EPSG:5070")
    geo = np.load(grid_dir / "geometry.npz")
    mask = CellWeightMask(grid, geo[f"{member}_cells"].astype(np.int64), geo[f"{member}_weights"], float(geo[f"{member}_area"][0]))
    z = np.load(grid_dir / f"placements_{member}.npz")
    layout = Layout(grid, mask, z["row_shift"].astype(np.int64), z["column_shift"].astype(np.int64), int(z["home"]), z["spill"])
    return layout, geo[f"{member}_outside"].astype(np.float64), record


def barrier_fields(layout, outside: np.ndarray, specs: list[dict], basin, scope: str) -> tuple[Any, np.ndarray | None, dict | None, dict | None]:
    """Return a layout against its hard barriers, the share of each footprint across its soft ones, and the record's two entries.

    The first barrier is the one the grid was planned on: its outside raster is the grid's own, opened at the grid's buffer
    scope. Every other barrier is opened where the basin crosses it (``local``) and rasterized on the grid. A placement must
    lie inside every barrier of a kind, so the kind's outside raster is the cell-wise largest of its barriers'.

    Parameters
    ----------
    layout : stochastics.domain.grow.layout.Layout
        The member's placements, with their spill against the planned barrier (``load_layout``).
    outside : numpy.ndarray
        The grid's outside-coverage raster for the planned barrier (``load_layout``).
    specs : list of dict
        The barriers in the study's order (``SstStudy.grow_barrier_specs``): ``layer``, ``field``, ``codes``, ``union_basin`` and
        ``kind`` (``hard`` or ``soft``; ``hard`` when absent).
    basin : shapely.Geometry
        The basin's outline in the grid's metres.
    scope : str
        The buffer scope the grid was planned at (``planned_scope``).

    Returns
    -------
    tuple
        ``(layout, soft_spill, hard, soft)``: the layout with its spill against the hard barriers (zero everywhere where
        there is none), every placement's share across the soft barriers (None where there is none), and the record entries
        of each kind (``units``, each with its ``layer``, ``field``, ``codes``, ``buffer_km`` and ``scope``, and the shapely
        ``geometry`` the units share; None where there is none).
    """
    import shapely

    from stochastics.domain.grow import barrier as barrier_mod
    from stochastics.domain.grow.build import buffer_barrier
    from stochastics.domain.grow.layout import outside_coverage, respill

    rasters: dict[str, list] = {"hard": [], "soft": []}
    shapes: dict[str, list] = {"hard": [], "soft": []}
    units: dict[str, list] = {"hard": [], "soft": []}
    for k, spec in enumerate(specs):
        kind = str(spec.get("kind", "hard"))
        here = scope if k == 0 else "local"
        buffered, buffer_m = buffer_barrier(barrier_mod.units_of(spec, basin), basin, layout.grid.cell_width, scope=here)
        rasters[kind].append(np.asarray(outside, dtype=np.float64) if k == 0
                             else outside_coverage(barrier_mod.permitted_polygon(buffered), layout.grid))
        shapes[kind].append(buffered)
        units[kind].append({"layer": spec["layer"], "field": spec["field"], "codes": list(spec["codes"]),
                            "buffer_km": round(buffer_m / 1000.0, 3), "scope": here})

    def entry(kind: str):
        if not units[kind]:
            return None
        return {"kind": kind, "units": units[kind], "geometry": shapely.intersection_all(shapes[kind])}

    planned_only = len(rasters["hard"]) == 1 and str(specs[0].get("kind", "hard")) == "hard"
    if not planned_only:
        hard = np.maximum.reduce(rasters["hard"]) if rasters["hard"] else np.zeros(layout.grid.shape)
        layout = respill(layout, hard)
    soft_spill = np.array(respill(layout, np.maximum.reduce(rasters["soft"])).spill) if rasters["soft"] else None
    return layout, soft_spill, entry("hard"), entry("soft")


def cell_mean_annual_maximum(grid_dir: Path, *, years: np.ndarray = YEARS, window_days: int = 3, rows_at_a_time: int = 16) -> np.ndarray:
    """Return each grid cell's mean annual maximum of the 72-hour depth over the water years, inches.

    Read from the grid's day totals (``day_counts.npy``): the largest sum of ``window_days`` consecutive days of each water
    year (a window belongs to the water year of its first day, as the exceedance tables count it), averaged over the
    years. This is the AORC mean normal grid (``aorc-mean``) of the search area, before any smoothing.

    Parameters
    ----------
    grid_dir : pathlib.Path
        The grid's folder.
    years : numpy.ndarray, default YEARS
        The water years.
    window_days : int, default 3
        The days summed.
    rows_at_a_time : int, default 16
        Grid rows read at once.

    Returns
    -------
    numpy.ndarray
        ``(rows, columns)``; NaN where the store holds no data (``wet.npy``).
    """
    from stochastics.domain.grow.exceedances import _water_calendar
    from stochastics.study.sst_steps.day_cube import COUNT_TO_IN

    counts = np.load(grid_dir / "day_counts.npy", mmap_mode="r")
    wet = np.load(grid_dir / "wet.npy")
    windows = counts.shape[0] - int(window_days) + 1
    water_year, _ = _water_calendar(np.datetime64(FIRST_DAY), windows)
    years = np.asarray(years, dtype=np.int64)
    starts = np.searchsorted(water_year, years)                    # the water years are consecutive runs of days
    ends = np.searchsorted(water_year, years, side="right")
    # Every year must begin in the record and be followed by a later day, so none is cut short.
    if starts.max() >= windows or not np.all(water_year[starts] == years) or int(ends[-1]) >= windows:
        raise ValueError(f"The grid's day totals do not hold the water years {int(years[0])} to {int(years[-1])}.")
    out = np.full(counts.shape[1:], np.nan)
    for first in range(0, counts.shape[1], int(rows_at_a_time)):
        block = np.asarray(counts[:, first:first + int(rows_at_a_time)], dtype=np.float32)
        total = block[:windows].copy()
        for offset in range(1, int(window_days)):
            total += block[offset:offset + windows]
        maxima = np.stack([total[a:b].max(axis=0) for a, b in zip(starts, ends, strict=True)])
        out[first:first + int(rows_at_a_time)] = maxima.mean(axis=0, dtype=np.float64) * COUNT_TO_IN
    out[~wet] = np.nan
    return out


def atlas14_field(path: Path, grid, *, hours: float = 72.0, ari: float = 100.0) -> np.ndarray:
    """Return NOAA Atlas 14's depth at a duration and return period on a grid's cells, inches; NaN where it has no value.

    The CONUS file's band is cut to the grid's extent and warped onto the grid by average resampling, as the study's normal
    grid is (``stochastics.study.sst_steps.normal.phase_grid``).

    Parameters
    ----------
    path : pathlib.Path
        ``NOAA_Atlas_14_CONUS.nc``.
    grid : stochastics.geometry.Grid
        The target grid.
    hours : float, default 72.0
        The duration.
    ari : float, default 100.0
        The return period, years.

    Returns
    -------
    numpy.ndarray
        ``(rows, columns)``, row 0 the grid's bottom row.

    Raises
    ------
    ValueError
        If the file holds no grid at the duration or the return period.
    """
    import netCDF4
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    from stochastics.study.sst_steps.normal import CELL_DEGREES, atlas14_variable, catalog_cut

    cut = catalog_cut(grid)
    with netCDF4.Dataset(path) as data:
        if hours != round(hours) or atlas14_variable(hours) not in data.variables:
            raise ValueError(f"{Path(path).name} holds no Atlas 14 depths at {hours:g} hours.")
        aris = [float(v) for v in np.asarray(data["ari"][:], float)]
        if float(ari) not in aris:
            raise ValueError(f"{Path(path).name} holds Atlas 14 return periods of {', '.join(f'{v:g}' for v in aris)} years, not {ari:g}.")
        lat, lon = np.asarray(data["lat"][:], float), np.asarray(data["lon"][:], float)
        i0, i1 = np.searchsorted(lat, cut[0]), np.searchsorted(lat, cut[1])
        j0, j1 = np.searchsorted(lon, cut[2]), np.searchsorted(lon, cut[3])
        if i1 <= i0 or j1 <= j0:
            return np.full((grid.rows, grid.columns), np.nan)
        values = np.ma.filled(data[atlas14_variable(hours)][i0:i1, j0:j1, aris.index(float(ari))].astype(float), np.nan)[::-1]
    transform = from_origin(lon[j0] - CELL_DEGREES / 2, lat[i1 - 1] + CELL_DEGREES / 2, CELL_DEGREES, CELL_DEGREES)
    warped = np.full((grid.rows, grid.columns), np.nan)
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", height=values.shape[0], width=values.shape[1], count=1, dtype="float64", crs="EPSG:4326",
                         transform=transform, nodata=np.nan) as target:
            target.write(values, 1)
        with memory.open() as source:
            reproject(source=source.read(1), destination=warped, src_transform=source.transform, src_crs=source.crs, src_nodata=np.nan,
                      dst_transform=from_origin(grid.origin_x, grid.origin_y + grid.rows * grid.cell_height, grid.cell_width, grid.cell_height),
                      dst_crs=grid.crs, dst_nodata=np.nan, resampling=Resampling.average)
    return warped[::-1]


def normal_ratio(grid_dir: Path, layout, *, source: str = "default", atlas14: Path | None = None, hours: float = 72.0,
                 ari: float = 100.0, years: np.ndarray = YEARS, share: float = 0.10) -> tuple[np.ndarray | None, dict]:
    """Return every placement's normalization ratio on the study's normal grid, read over the search grid, and its record.

    The ratio is the basin's footprint-mean normal over the placement's: the factor iso-percentile normalization multiplies
    a storm moved from the placement to the basin by, on basin averages. It is 1 at the basin's own placement. The grid is
    the one the study's catalog will be normalized by (``normal_grid.source``), read here over the whole search area because
    the study's own grid is built on the domain, which does not exist yet:

    - ``atlas14`` reads NOAA Atlas 14 at the duration and return period (``atlas14_field``) and refuses a search grid it
      does not cover;
    - ``aorc-mean`` and ``aorc-ari`` read the record's mean annual maximum by cell (``cell_mean_annual_maximum``); the
      frequency grid of ``aorc-ari`` is fitted on the domain, so the mean stands in for it here;
    - ``default`` takes Atlas 14 where it covers every placement within the walls, otherwise the AORC mean, the study's own
      rule (``common.choose_normal``);
    - ``none`` returns no ratio: the catalog is not normalized.

    A grid covers a placement when at most ``common.FILLED_SHARE_LIMIT`` of its footprint weight lies on cells without a
    value. Cells without a value take the nearest valid cell, as the study's grids do.

    Parameters
    ----------
    grid_dir : pathlib.Path
        The grid's folder.
    layout : stochastics.domain.grow.layout.Layout
        The member's placements, with their spill shares across the hard barriers.
    source : str, default "default"
        The recipe's ``normal_grid.source``.
    atlas14 : pathlib.Path, optional
        The Atlas 14 CONUS file.
    hours : float, default 72.0
        The critical duration.
    ari : float, default 100.0
        The Atlas 14 return period, years.
    years : numpy.ndarray, default YEARS
        The water years of the AORC mean.
    share : float, default 0.10
        The largest spill share of a placement within the walls.

    Returns
    -------
    ratio : numpy.ndarray or None
        One value per placement; None for ``none``.
    record : dict
        ``source``, the ``grid`` read (``atlas14-<years>``, ``aorc-mean`` or ``none``), its ``statistic``, the largest
        uncovered footprint share within the walls (``uncovered_share``) and, for Atlas 14, the ``file`` and its ``sha256``.

    Raises
    ------
    FileNotFoundError
        If ``atlas14`` is asked for and the file is missing or does not cover the placements within the walls.
    ValueError
        If the basin's own footprint holds no value.
    """
    from pynumerics.identity import file_sha256
    from scipy import ndimage

    from stochastics.domain.grow.layout import SHARE_TOLERANCE, respill
    from stochastics.study.sst_steps.common import FILLED_SHARE_LIMIT

    if source == "none":
        return None, {"source": source, "grid": "none", "statistic": None, "uncovered_share": None}
    within = np.asarray(layout.spill) <= float(share) + SHARE_TOLERANCE

    def uncovered(field: np.ndarray) -> float:
        return float(respill(layout, (~np.isfinite(field)).astype(np.float64)).spill[within].max())

    record: dict = {"source": source}
    field = None
    if source in ("default", "atlas14"):
        if atlas14 is not None and Path(atlas14).exists():
            candidate = atlas14_field(Path(atlas14), layout.grid, hours=hours, ari=ari)
            gap = uncovered(candidate)
            if gap <= FILLED_SHARE_LIMIT:
                field = candidate
                record.update({"grid": f"atlas14-{ari:g}", "statistic": f"{hours:g}-hour depth at the {ari:g}-year return period",
                               "uncovered_share": gap, "file": Path(atlas14).name, "sha256": file_sha256(Path(atlas14))})
            elif source == "atlas14":
                raise FileNotFoundError(f"Atlas 14 does not cover the search grid: a placement within the barriers has {gap:.0%} of its "
                                        "footprint on cells without a value. Choose normal_grid.source aorc-mean or default.")
        elif source == "atlas14":
            raise FileNotFoundError(f"normal_grid.source is atlas14, but the Atlas 14 file {atlas14} is missing.")
    if field is None:
        field = cell_mean_annual_maximum(grid_dir, years=years, window_days=max(1, round(hours / 24.0)))
        record.update({"grid": "aorc-mean", "statistic": f"mean annual maximum {hours:g}-hour depth, water years {int(years[0])} to {int(years[-1])}",
                       "uncovered_share": uncovered(field)})
    gaps = ~np.isfinite(field)
    if gaps.all():
        raise ValueError("The normal grid holds no value on the search grid.")
    nearest = ndimage.distance_transform_edt(gaps, return_distances=False, return_indices=True)
    footprint = respill(layout, field[tuple(nearest)]).spill
    home = float(footprint[layout.home])
    if not np.isfinite(home) or home <= 0.0:
        raise ValueError("The normal grid holds no value under the basin.")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = home / footprint
    record["basin_normal_in"] = home
    return ratio, record


def site_tables(grid_dir: Path, member: str, *, rate: float = 10.0, years: np.ndarray = YEARS):
    """Return the exceedance tables of every lattice placement of a member, building and caching them on the first call.

    The cache ``pot_<member>.npz`` carries its ``tables_identity``; a cache built at another rate or years, on another cube or
    lattice, or by other code (one written before the identity existed included) is rebuilt, never read.

    Parameters
    ----------
    grid_dir : pathlib.Path
        The grid's folder (``cube_<member>.npy`` on the lattice placements).
    member : str
        The member basin.
    rate : float, default 10.0
        Events a year.
    years : numpy.ndarray, default YEARS
        The water years.

    Returns
    -------
    stochastics.domain.grow.exceedances.Sites
        The tables; ``placement`` holds layout indices.
    """
    from stochastics.domain.grow.exceedances import Sites, exceedance_tables

    path = grid_dir / f"pot_{member}.npz"
    layout, _, _ = load_layout(grid_dir, member)
    lattice = np.load(grid_dir / f"placements_{member}.npz")["lattice"]
    rows, columns = np.divmod(layout.mask.cell_indices, layout.grid.columns)
    extent = int(max(np.ptp(rows), np.ptp(columns)) + 1)
    cube_path = grid_dir / f"cube_{member}.npy"
    cube = np.load(cube_path, mmap_mode="r")
    lags = lag_cells(extent)
    identity = tables_identity(grid_dir, member, rate=rate, years=years, lags=lags, cube_shape=cube.shape)
    if path.exists():
        with np.load(path) as z:
            if "identity" in z.files and str(z["identity"]) == identity:
                return Sites(z["events"], z["month"], z["lnr"], z["lags_km"], z["threshold"], float(z["rate"]), z["placement"], z["years"], z["day"],
                             z["peak_share"] if "peak_share" in z.files else None)
        print(f"[grow] {path.name} was built from another rate, years, cube, lattice or code; rebuilding it", flush=True)
    sites = exceedance_tables(cube, layout.row_shift[lattice], layout.column_shift[lattice], np.arange(lattice.size), lags,
                              layout.cell_km, first_day=np.datetime64(FIRST_DAY), years=years, rate=rate)
    sites.placement = lattice[sites.placement]
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, events=sites.events, month=sites.month, lnr=sites.lnr, lags_km=sites.lags_km, threshold=sites.threshold, rate=sites.rate,
             placement=sites.placement, years=sites.years, day=sites.day, peak_share=sites.peak_share, identity=np.array(identity))
    temporary.replace(path)
    return sites


def tables_identity(grid_dir: Path, member: str, *, rate: float, years: np.ndarray, lags: list[int], cube_shape: tuple[int, ...]) -> str:
    """Return the SHA-256 of what a member's exceedance tables are built from, which ``site_tables`` compares before reusing its cache.

    Parameters
    ----------
    grid_dir : pathlib.Path
        The grid's folder.
    member : str
        The member basin.
    rate : float
        Events a year.
    years : numpy.ndarray
        The water years.
    lags : list of int
        The width lags, cells.
    cube_shape : tuple of int
        The placement cube's shape.

    Returns
    -------
    str
        The SHA-256 of the rate, the years, the lags, the cube's shape and recorded identity (``search_grid.cube_identity``), the lattice
        placements' shifts, and the code of ``stochastics.domain.grow.exceedances``.
    """
    import hashlib

    from stochastics.study.sst_steps.pot_stamps import modules_digest

    z = np.load(grid_dir / f"placements_{member}.npz")
    on = z["lattice"]
    shifts = hashlib.sha256(np.ascontiguousarray(z["row_shift"][on], dtype="<i8").tobytes() + np.ascontiguousarray(z["column_shift"][on], dtype="<i8").tobytes())
    stored = grid_dir / IDENTITY
    cube = json.loads(stored.read_text("utf-8")).get(f"cube_{member}") if stored.exists() else None
    inputs = {"rate": float(rate), "years": [int(y) for y in np.asarray(years)], "lags": [int(v) for v in lags], "cube_shape": [int(v) for v in cube_shape],
              "cube": cube, "shifts": shifts.hexdigest(), "code": modules_digest(("stochastics.domain.grow.exceedances",))}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def storm_spill(grid_dir: Path, member: str, sites, keep: np.ndarray, *, worst: int = 20) -> dict:
    """Return the domain sites' storms with most of their 72-hour rain across the barrier.

    Parameters
    ----------
    grid_dir : pathlib.Path
        The grid's folder (``cube_<member>.npy`` and ``outside_<member>.npy``).
    member : str
        The member basin.
    sites : stochastics.domain.grow.exceedances.Sites
        The tables.
    keep : numpy.ndarray
        Booleans per layout placement: the domain.
    worst : int, default 20
        How many of the worst storms to list.

    Returns
    -------
    dict
        ``events`` (the domain sites' storms), ``over_half`` (those with more than half their rain across) and ``worst``.
    """
    z = np.load(grid_dir / f"placements_{member}.npz")
    column_of = {int(p): k for k, p in enumerate(z["lattice"])}
    cube = np.load(grid_dir / f"cube_{member}.npy", mmap_mode="r")
    across = np.load(grid_dir / f"outside_{member}.npy", mmap_mode="r")
    first = np.datetime64(FIRST_DAY)
    events = over = 0
    rows = []
    for i in np.flatnonzero(keep[sites.placement]):
        column = column_of[int(sites.placement[i])]
        start = sites.day[i][sites.day[i] >= 0]
        if start.size == 0:
            continue
        depth = np.asarray(cube[:, column], dtype=np.float64)
        outside = np.asarray(across[:, column], dtype=np.float64)
        total = depth[start] + depth[start + 1] + depth[start + 2]
        share = (outside[start] + outside[start + 1] + outside[start + 2]) / np.maximum(total, 1e-9)
        events += start.size
        over += int((share > 0.5).sum())
        for d, s in zip(start[share > 0.5], share[share > 0.5], strict=True):
            rows.append((float(s), str(first + np.timedelta64(int(d), "D")), int(sites.placement[i])))
    rows.sort(key=lambda r: (-r[0], r[1], r[2]))
    return {"events": int(events), "over_half": int(over), "worst": [{"share": round(s, 4), "start": d, "placement": p} for s, d, p in rows[:worst]]}


def _outline(path: Path):
    """Return a polygon file's shape in EPSG:5070."""
    from stochastics.study.sst_steps.search_grid import _basin

    return _basin(path)[0]


def edge_summary(edges: list[dict]) -> str:
    """Return what set the domain's edge in each direction, in two lines of four, for a map's title.

    Parameters
    ----------
    edges : list of dict
        The record's edges, each with its ``sector`` and ``set_by`` (a wall, the ratio cap, a tolerance, ``H1`` at the soft barrier,
        ``H1``, the data's edge, or no sites).

    Returns
    -------
    str
        The directions in record order, four to a line.
    """
    short = {"tolerance: season": "season", "tolerance: width": "width", "tolerance: day_share": "one-day share", "tolerance: level": "level",
             "tolerance: elevation": "elevation", "no sites": "none"}
    parts = [f"{e['sector']} {short.get(e['set_by'], e['set_by'])}" for e in edges]
    return ", ".join(parts[:4]) + "\n" + ", ".join(parts[4:])


def draw_map(target: Path, layout, result, *, basin, barrier=None, soft_barrier=None, previous=None, title: str = "") -> None:
    """Draw a domain as footprint unions over the basin outline: the envelope, the domain and, where it was sampled, the membership.

    Parameters
    ----------
    target : pathlib.Path
        The PNG written.
    layout : stochastics.domain.grow.layout.Layout
        The placements.
    result : stochastics.domain.grow.build.DomainBuild
        The build.
    basin : shapely.Geometry
        The basin outline.
    barrier : shapely.Geometry, optional
        The hard barrier, opened for the basin.
    soft_barrier : shapely.Geometry, optional
        The soft barrier.
    previous : shapely.Geometry, optional
        A hand-drawn domain, drawn dotted as a reference only.
    title : str, optional
        The title.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from stochastics.domain.grow.layout import union_polygon

    def draw(ax, geometry, **style):
        for part in getattr(geometry, "geoms", [geometry]):
            if part.is_empty or part.geom_type != "Polygon":
                continue
            x, y = part.exterior.xy
            if style.get("fill"):
                ax.fill(np.asarray(x) / 1000, np.asarray(y) / 1000, color=style["color"], alpha=style.get("alpha", 0.4), lw=0)
            else:
                ax.plot(np.asarray(x) / 1000, np.asarray(y) / 1000, color=style["color"], lw=style.get("lw", 1.0), ls=style.get("ls", "-"))

    fig, ax = plt.subplots(figsize=(9, 9))
    membership = np.where(np.isfinite(result.membership), result.membership, 0.0)
    shades = [(result.envelope, "#deebf7", "envelope (H1 below the envelope limit)")]
    if (membership > 0).any():
        shades += [(membership > 0.0, "#c6dbef", "kept in some subsamples of years"), (membership >= 0.5, "#6baed6", "kept in half or more"),
                   (membership >= 0.95, "#2171b5", "kept in 95 % or more")]
    else:
        shades.append((result.keep, "#6baed6", "domain"))
    for flags, colour, label in shades:
        if flags.any():
            draw(ax, union_polygon(layout, flags), color=colour, fill=True, alpha=0.85)
            ax.fill([], [], color=colour, label=label)
    draw(ax, union_polygon(layout, result.keep), color="#08306b", lw=1.6)
    ax.plot([], [], color="#08306b", lw=1.6, label="domain, footprint union")
    if barrier is not None:
        draw(ax, barrier, color="k", lw=1.2, ls="--")
        ax.plot([], [], color="k", ls="--", label="hard barrier")
    if soft_barrier is not None:
        draw(ax, soft_barrier, color="0.3", lw=1.0, ls="-.")
        ax.plot([], [], color="0.3", ls="-.", label="soft barrier")
    if previous is not None:
        draw(ax, previous, color="0.45", lw=1.0, ls=":")
        ax.plot([], [], color="0.45", ls=":", label="hand-drawn domain (reference only)")
    draw(ax, basin, color="crimson", lw=2.2)
    ax.plot([], [], color="crimson", lw=2.2, label="basin")
    minx, miny, maxx, maxy = union_polygon(layout, result.envelope | result.keep | (membership > 0.0)).bounds
    pad = 0.05 * max(maxx - minx, maxy - miny)
    ax.set_xlim((minx - pad) / 1000, (maxx + pad) / 1000)
    ax.set_ylim((miny - pad) / 1000, (maxy + pad) / 1000)
    ax.set_aspect("equal")
    ax.set_xlabel("km (EPSG:5070)")
    # Below the axes, so the key never covers the domain.
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    ax.set_title(title, fontsize=10)
    fig.savefig(target, dpi=110, bbox_inches="tight")
    plt.close(fig)


def run(grid_dir: Path, member: str, basin_outline: Path, barrier_record: Path, out_dir: Path, *, settings=None,
        previous: Path | None = None, rate: float = 10.0, normal_source: str = "default", atlas14: Path | None = None,
        hours: float = 72.0, ari: float = 100.0) -> dict:
    """Build a member's GROW domain on its grid and write its record and map.

    Parameters
    ----------
    grid_dir : pathlib.Path
        The grid's folder.
    member : str
        The member basin.
    basin_outline : pathlib.Path
        The watershed outline.
    barrier_record : pathlib.Path
        The barrier record the grid was planned on: ``layer``, ``field``, ``codes``, optionally ``union_basin``, and ``kind``
        (``hard``, the default, or ``soft``).
    out_dir : pathlib.Path
        Where the record and map go.
    settings : stochastics.domain.grow.build.Settings, optional
        The build settings.
    previous : pathlib.Path, optional
        A hand-drawn domain, for the map and the record only.
    rate : float, default 10.0
        Events a year.
    normal_source : str, default "default"
        The normal grid the catalog will be normalized by (``normal_ratio``): the level and its ratio cap are read on it.
        ``none`` builds on raw depths, as do settings with ``normalized`` off.
    atlas14 : pathlib.Path, optional
        The Atlas 14 CONUS file; without it ``default`` reads the AORC mean.
    hours : float, default 72.0
        The critical duration the normal grid is read at.
    ari : float, default 100.0
        The Atlas 14 return period, years.

    Returns
    -------
    dict
        The record, with the method's ``qualification`` (``stochastics.recipe.study.GROW_QUALIFICATION``) and
        ``experimental: true``, as the study's domain step writes them.

    Raises
    ------
    ValueError
        If the settings' lattice is not the grid's, the grid records no buffer scope or was planned on another barrier
        (``planned_scope``), or the barrier record states a buffer other than the one the build computes.
    """
    from dataclasses import replace

    from stochastics.recipe.study import GROW_QUALIFICATION
    from stochastics.domain.grow.build import Settings, build, record
    from stochastics.domain.grow.layout import spill_report

    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = settings or Settings()
    layout, outside, grid_record = load_layout(grid_dir, member)
    planned = grid_record["members"][member]
    lattice_km = float(planned.get("lattice_km", LATTICE_KM))
    if float(settings.lattice_km) != lattice_km:
        raise ValueError(f"The settings read a {float(settings.lattice_km):g} km lattice, but the grid {grid_record['name']} holds tables on its "
                         f"{lattice_km:g} km lattice; build with lattice_km={lattice_km:g}.")
    spec = json.loads(barrier_record.read_text("utf-8"))
    scope = planned_scope(grid_record, member, spec, grid_dir)
    basin = _outline(basin_outline)
    layout, soft_spill, hard, soft = barrier_fields(layout, outside, [spec], basin, scope)
    buffer_km = (hard or soft)["units"][0]["buffer_km"]
    if "buffer_km" in spec and abs(float(spec["buffer_km"]) - buffer_km) > BUFFER_TOLERANCE_KM:
        raise ValueError(f"{barrier_record.name} states a buffer of {float(spec['buffer_km']):g} km, but the {scope} buffer the build computes is "
                         f"{buffer_km:g} km; correct the record or remove its buffer_km.")
    sites = site_tables(grid_dir, member, rate=rate)
    ratio, normal = normal_ratio(grid_dir, layout, source=normal_source if settings.normalized else "none", atlas14=atlas14, hours=hours,
                                 ari=ari, years=sites.years, share=float(settings.share))
    if normal["grid"] == "none":
        settings = replace(settings, normalized=False)          # no normal grid: the level is read on raw depths
    tables_seconds = time.perf_counter() - started
    result = build(layout, sites, basin.area / 1e6, settings, ratio=ratio, soft_spill=soft_spill)
    build_seconds = time.perf_counter() - started - tables_seconds
    spill = spill_report(layout, result.keep, outside)
    spill["storms"] = storm_spill(grid_dir, member, sites, result.keep)
    previous_shape = _outline(previous) if previous else None
    out = record(result, layout, basin=member, watershed=basin, barrier=hard, soft_barrier=soft,
                 previous=("hand-drawn", previous_shape) if previous_shape is not None else None, series=SERIES,
                 years=[int(sites.years[0]), int(sites.years[-1])], spill=spill, normal_grid=normal)
    out["grid"] = {"name": grid_record["name"], "strip_km": grid_record["members"][member]["strip_km"], "placements": layout.count,
                   "sites": int(sites.size)}
    out["qualification"] = GROW_QUALIFICATION
    out["experimental"] = True
    # Strict JSON: the record writes null for a value it could not read, never the bare NaN token.
    (out_dir / f"domain_build_{member}.json").write_text(json.dumps(out, indent=1, allow_nan=False), "utf-8")
    seconds = {"tables": round(tables_seconds, 1), "build": round(build_seconds, 1), "all": round(time.perf_counter() - started, 1)}
    (out_dir / f"run_{member}.json").write_text(json.dumps({"seconds": seconds}, indent=1, allow_nan=False), "utf-8")
    edges = edge_summary(out["edges"])
    draw_map(out_dir / f"map_{member}.png", layout, result, basin=basin, barrier=None if hard is None else hard["geometry"],
             soft_barrier=None if soft is None else soft["geometry"], previous=previous_shape,
             title=f"{member}: {out['domain']['placements']:,} placements, {out['domain']['area_km2']:,} km2\n{edges}")
    return out
