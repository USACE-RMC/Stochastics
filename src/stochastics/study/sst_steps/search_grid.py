"""Barrier-wide search grids for an automatic transposition domain, with a staged strip past the barrier.

An automatic domain grows outward from the basin through a barrier of published units that it may cross only on evidence
of sameness, so its search grid must hold data over the whole barrier and past it. The first strip reaches one footprint
radius beyond the buffered barrier (``footprint_radius_m``: the farthest corner of a mask cell from the mask's centroid);
a direction whose crossing reaches the grid's edge gets a further strip in a later build.

``plan_grid``        the label grid on the SHG lattice over each member basin's buffered barrier grown by its strip, the
                     sampling map (each SHG cell takes the AORC cell under its centre; cells an existing study map already
                     samples keep that map's AORC cell, so the basin's own placement reads what its catalog read), each
                     member's mask, its outside-coverage raster and every placement of it with its spill share.
``write_grid``       the sampling map, the geometry, the placements and the build record.
``missing_chunks``   the AORC chunks the day-total pass needs that the C: cache lacks, priced by a listing sample.
``fetch_missing``    those chunks into the C: cache, over kept-alive connections, 32 threads.
``build_cubes``      the day totals, the cells with data (``wet_cells``: a cell never wet in the record is outside the store),
                     each member's placements redone on them (``refine_placements``), and for each member the placement cube
                     and the outside-rain cube on its lattice (``lattice_placements``); each product is reused only when its
                     identity (``cube_identity``, recorded in ``cube_identity.json``) matches today's grid and placements.
``outside_cube``     ``O(d, x)``, the part of ``C(d, x)`` that lands on cells across the barrier, weighted by each cell's outside
                     fraction, so ``O / C`` is the share of a day's footprint rain from across the barrier.

The hand-drawn transposition domain of a study is not read: the grid is the barrier and its strip alone.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS
from stochastics.study.sst_steps.day_cube import COUNT_TO_IN, DRY_IN, FIRST_DAY, LAST_DAY, day_totals, placement_cube
from stochastics.study.sst_steps.measure import correlation_spectrum

__all__ = ["BUFFER_SCOPE", "CELL_M", "IDENTITY", "LATTICE_CELLS", "LATTICE_KM", "GridPlan", "Member", "build_cubes", "cube_identity", "fetch_missing",
           "footprint_radius_m", "label_extent", "lattice_placements", "missing_chunks", "outside_cube", "plan_grid", "refine_placements", "strip_wedges",
           "wet_cells", "write_grid"]

CELL_M = 4000.0
"""The SHG cell, metres."""

LATTICE_KM = 8.0
"""The statistics' site spacing, km: ``stochastics.domain.grow.build.Settings.lattice_km``, which a build on the grid must equal."""

LATTICE_CELLS = 2
"""The statistics' lattice step in cells (``LATTICE_KM`` over the 4 km cell), anchored at the basin's own placement."""

BUFFER_SCOPE = "local"
"""Where the barrier is opened to hold the basin (``stochastics.domain.grow.build.buffer_barrier``): only where the basin crosses it."""

IDENTITY = "cube_identity.json"
"""The record of what the day totals, the wet cells and each member's cubes were built from; a cube is reused only when it matches."""


def lattice_placements(layout) -> np.ndarray:
    """Return the statistics' sites of a layout: ``stochastics.domain.grow.layout.lattice`` at ``LATTICE_KM``, the one lattice the build reads.

    Parameters
    ----------
    layout : stochastics.domain.grow.layout.Layout
        The placements.

    Returns
    -------
    numpy.ndarray
        The lattice placements' indices, in layout order.
    """
    from stochastics.domain.grow import layout as layout_mod

    return layout_mod.lattice(layout, layout_mod.lattice_step(LATTICE_KM, layout.cell_km))


def _sha256(*arrays: np.ndarray) -> str:
    """Return the SHA-256 of arrays' dtypes, shapes and little-endian bytes, in order."""
    hasher = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        hasher.update(f"{array.dtype.str}{array.shape}".encode())
        hasher.update(array.tobytes())
    return hasher.hexdigest()


def cube_identity(out_dir: Path, record: dict) -> dict:
    """Return what the grid's day totals, wet cells and each member's cubes are built from, as they stand now.

    The day totals and the wet cells follow the sampling map's fingerprint and the record's days; a member's cubes follow them, its
    mask and the shifts of its lattice placements. A replan into the same folder (a further strip with ``plan_grid(extend=)``) changes
    the map or the placements, so an earlier cube no longer matches.

    Parameters
    ----------
    out_dir : pathlib.Path
        The grid's folder.
    record : dict
        The build record (``grid.json``), with ``map_fingerprint``.

    Returns
    -------
    dict
        ``day_counts``, ``wet`` and, per member, ``cube_<member>`` and ``outside_<member>``, each a SHA-256.
    """
    days = hashlib.sha256(json.dumps({"map": record["map_fingerprint"], "days": [FIRST_DAY, LAST_DAY]}, sort_keys=True).encode()).hexdigest()
    geo = np.load(out_dir / "geometry.npz")
    identity = {"day_counts": days, "wet": hashlib.sha256(f"{days} {_sha256(geo['sampled'])}".encode()).hexdigest()}
    for member in record["members"]:
        z = np.load(out_dir / f"placements_{member}.npz")
        on = z["lattice"]
        placements = _sha256(geo[f"{member}_cells"], geo[f"{member}_weights"], z["row_shift"][on], z["column_shift"][on])
        identity[f"cube_{member}"] = hashlib.sha256(f"{days} {placements}".encode()).hexdigest()
        identity[f"outside_{member}"] = hashlib.sha256(f"{days} {placements} {_sha256(geo[f'{member}_outside'])}".encode()).hexdigest()
    return identity


def footprint_radius_m(mask) -> float:
    """Return the distance from a mask's weighted centroid to the farthest corner of its farthest covered cell.

    Parameters
    ----------
    mask : stochastics.geometry.mask.CellWeightMask
        The basin's mask.

    Returns
    -------
    float
        Metres.
    """
    grid = mask.grid
    rows, columns = np.divmod(mask.cell_indices, grid.columns)
    x = grid.origin_x + (columns + 0.5) * grid.cell_width
    y = grid.origin_y + (rows + 0.5) * grid.cell_height
    w = mask.weights / mask.weights.sum()
    cx, cy = float((w * x).sum()), float((w * y).sum())
    return float((np.hypot(np.abs(x - cx) + grid.cell_width / 2, np.abs(y - cy) + grid.cell_height / 2)).max())


def label_extent(bounds: tuple[float, float, float, float], cell: float = CELL_M) -> tuple[int, int, int, int]:
    """Return the SHG cells covering a box with one cell of padding.

    Parameters
    ----------
    bounds : tuple of float
        ``(min x, min y, max x, max y)`` in the SHG CRS, metres.
    cell : float, default CELL_M
        The cell size.

    Returns
    -------
    tuple of int
        ``(first column, first row, rows, columns)`` on the global SHG lattice.
    """
    minx, miny, maxx, maxy = bounds
    col0, row0 = math.floor(minx / cell) - 1, math.floor(miny / cell) - 1
    col1, row1 = math.ceil(maxx / cell) + 1, math.ceil(maxy / cell) + 1
    return col0, row0, row1 - row0, col1 - col0


def outside_cube(day_path: Path, cells: np.ndarray, weights: np.ndarray, outside: np.ndarray, row_shift: np.ndarray,
                 column_shift: np.ndarray, target: Path, *, batch: int = 4, threads: int = 8, progress=NO_PROGRESS) -> None:
    """Write ``O(d, x)``, inches: the masked mean of day ``d``'s total weighted by each landing cell's outside fraction.

    ``O(d, x) = sum_c w(c) o(c + x) T_d(c + x) / sum_c w(c)``, one correlation of ``o T_d`` with the mask per day, so ``O <= C``
    and ``O / C`` is the share of the placement's rain from across the barrier.

    Parameters
    ----------
    day_path : pathlib.Path
        The daily totals, ``(days, rows, columns)`` counts.
    cells, weights : numpy.ndarray
        The mask's flat cell indices and weights.
    outside : numpy.ndarray
        ``(rows, columns)`` fractions outside the barrier.
    row_shift, column_shift : numpy.ndarray
        The placements.
    target : pathlib.Path
        The ``.npy`` written, ``(days, placements)`` float32, atomically.
    batch : int, default 4
        Days transformed together.
    threads : int, default 8
        Batches transformed at once; batches and threads change no bit, as in ``day_cube.placement_cube``.
    progress : Progress
        Counts days.
    """
    from scipy import fft

    totals = np.load(day_path, mmap_mode="r")
    days, shape = totals.shape[0], totals.shape[1:]
    kernel = np.zeros(shape)
    kernel.flat[cells] = weights / weights.sum()
    pad, spectra = correlation_spectrum(kernel[None], shape)
    rows, columns = row_shift % pad[0], column_shift % pad[1]
    fraction = np.asarray(outside, dtype=np.float64)
    temporary = target.with_suffix(".tmp.npy")
    cube = np.lib.format.open_memmap(temporary, "w+", np.float32, (days, row_shift.size))

    def transform(begin: int) -> tuple[int, np.ndarray]:
        count = min(batch, days - begin)
        fields = np.zeros((count, *pad))
        view = fields[:, :shape[0], :shape[1]]
        np.multiply(totals[begin:begin + count], COUNT_TO_IN, out=view)
        view *= fraction
        surfaces = fft.rfft2(fields, workers=1)
        surfaces *= spectra
        depths = fft.irfft2(surfaces, s=pad, axes=(-2, -1), workers=1)[:, rows, columns]
        depths[depths < DRY_IN] = 0.0
        return begin, depths

    with ThreadPoolExecutor(threads) as pool:
        for begin, depths in pool.map(transform, range(0, days, batch)):
            cube[begin:begin + depths.shape[0]] = depths
            progress.count(begin + depths.shape[0], days)
    cube.flush()
    del cube
    temporary.replace(target)


def strip_wedges(centre: tuple[float, float], sectors, radius_m: float, *, count: int = 8):
    """Return the union of bearing wedges from a point: the area a further strip may cover in grid-bound directions.

    Parameters
    ----------
    centre : tuple of float
        The basin's centroid, EPSG:5070 metres.
    sectors : iterable of int
        The grid-bound sectors (0 north, clockwise).
    radius_m : float
        The wedges' reach.
    count : int, default 8
        The number of sectors.

    Returns
    -------
    shapely.Geometry
        The wedges' union, empty for no sector.
    """
    import shapely

    half = np.pi / count
    parts = []
    for sector in sectors:
        bearing = 2.0 * np.pi * int(sector) / count
        angles = np.linspace(bearing - half, bearing + half, 9)
        ring = [centre] + [(centre[0] + radius_m * np.sin(a), centre[1] + radius_m * np.cos(a)) for a in angles]
        parts.append(shapely.Polygon(ring))
    return shapely.union_all(parts) if parts else shapely.Polygon()


def wet_cells(day_path: Path, *, batch: int = 500) -> np.ndarray:
    """Return the cells with rain on at least one day of the record.

    The day-total pass counts hours missing from the store as dry, so a cell the store never covers (open sea, beyond the
    record's edge) reads zero on every day. Such a cell holds no data, and no placement may land on it.

    Parameters
    ----------
    day_path : pathlib.Path
        The daily totals, ``(days, rows, columns)``.
    batch : int, default 500
        Days read together.

    Returns
    -------
    numpy.ndarray
        ``(rows, columns)`` booleans.
    """
    totals = np.load(day_path, mmap_mode="r")
    wet = np.zeros(totals.shape[1:], dtype=bool)
    for begin in range(0, totals.shape[0], batch):
        wet |= np.asarray(totals[begin:begin + batch]).max(axis=0) > 0
    return wet


@dataclass
class Member:
    """One basin on a search grid: its outline, its barrier and its strip.

    Parameters
    ----------
    name : str
        The basin's short name, used in file names.
    outline : pathlib.Path
        The watershed outline.
    barrier : pathlib.Path
        The barrier record (``barrier.json``: layer, field, codes, whether the basin is unioned in).
    basin : shapely.Geometry, optional
        The outline in EPSG:5070, filled by ``plan_grid``.
    buffered : shapely.Geometry, optional
        The barrier opened to hold the basin, filled by ``plan_grid``.
    buffer_m : float, optional
        The buffer applied, metres, filled by ``plan_grid``.
    margin_m : float, optional
        The strip past the barrier, metres, filled by ``plan_grid``.
    mask : stochastics.geometry.mask.CellWeightMask, optional
        The basin's mask on the grid, filled by ``plan_grid``.
    outside : numpy.ndarray, optional
        Each cell's fraction across the barrier, filled by ``plan_grid``.
    layout : stochastics.domain.grow.layout.Layout, optional
        Every placement of the basin on the grid, filled by ``plan_grid``.
    spec : dict, optional
        The barrier that names it (``stochastics.domain.grow.barrier.BARRIER_KEYS``), read from ``barrier`` by ``plan_grid`` and
        recorded with the member so a study can check it grows through the same barrier.
    """

    name: str
    outline: Path
    barrier: Path
    basin: Any = field(default=None, repr=False)
    buffered: Any = field(default=None, repr=False)
    buffer_m: float = 0.0
    margin_m: float = 0.0
    mask: Any = field(default=None, repr=False)
    outside: Any = field(default=None, repr=False)
    layout: Any = field(default=None, repr=False)
    spec: Any = field(default=None, repr=False)


@dataclass
class GridPlan:
    """A search grid before any data: the label grid, the sampling map and each member's geometry.

    Parameters
    ----------
    name : str
        The grid's name.
    grid : stochastics.geometry.grid.Grid
        The label grid on the SHG lattice.
    members : list of Member
        The basins sharing the grid, their geometry filled.
    data_polygon : shapely.Geometry
        Each member's buffered barrier grown by its strip, joined.
    sampling_map : dict
        The fields of the sampling map ``write_grid`` writes.
    sampled : numpy.ndarray
        ``(rows, columns)`` booleans: the cells the map samples.
    alignment : str
        The alignment map's path.
    record : dict
        The build record, written as ``grid.json``.
    """

    name: str
    grid: Any
    members: list
    data_polygon: Any
    sampling_map: Any
    sampled: np.ndarray
    alignment: str
    record: dict


def _basin(path: Path):
    """Return a watershed outline as shapely in EPSG:5070 and as the package's polygon."""
    import shapely

    from stochastics.study.sst_steps.geometry import read_polygon

    polygon = read_polygon(path)
    rings = [np.asarray(r) for r in polygon.to_coordinates()]
    outers = [shapely.Polygon(r) for r in rings if shapely.LinearRing(r).is_ccw] or [shapely.Polygon(rings[0])]
    return shapely.union_all(outers), polygon


def plan_grid(name: str, members: list[Member], alignment_map: Path, cache_root: Path, *, margin_m: dict | None = None,
              extend=None) -> GridPlan:
    """Plan a search grid over the members' buffered barriers and their strips.

    Parameters
    ----------
    name : str
        The grid's name.
    members : list of Member
        The basins sharing the grid.
    alignment_map : pathlib.Path
        An existing study's sampling map (``.shg4k``): its offset of data positions from the labels and its AORC cells are kept.
    cache_root : pathlib.Path
        The AORC chunk cache on C:, for the store coordinates.
    margin_m : dict, optional
        A strip width per member name; default each member's ``footprint_radius_m``.
    extend : shapely.Geometry, optional
        Area joined to the data polygon: a further strip in the grid-bound directions (``strip_wedges``).

    Returns
    -------
    GridPlan
        The plan; nothing is written.
    """
    import shapely
    from pyproj import Transformer
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.mirror.extract import SHG_WKT, SamplingMap, _coordinates_sha256, read_sampling_map
    from stochastics.gridded.scan_geometry import GeometryGrid
    from stochastics.gridded.stamps import read_store_coordinates
    from stochastics.geometry import rasterize
    from stochastics.geometry.grid import Grid
    from stochastics.domain.grow import barrier as barrier_mod
    from stochastics.domain.grow import layout as layout_mod
    from stochastics.domain.grow.build import buffer_barrier

    started = time.perf_counter()
    old = read_sampling_map(alignment_map)
    data = []
    for m in members:
        spec = json.loads(Path(m.barrier).read_text("utf-8"))
        m.spec = barrier_mod.identified(spec)
        m.basin, _ = _basin(Path(m.outline))
        units = barrier_mod.units_of(spec, m.basin)
        m.buffered, m.buffer_m = buffer_barrier(units, m.basin, CELL_M, scope=BUFFER_SCOPE)
        data.append(m)
    # The mask's radius needs a grid; any grid on the SHG lattice gives the same cells, so rasterize on a box round the basin.
    for m in members:
        c0, r0, rr, cc = label_extent(m.basin.bounds)
        probe = Grid(c0 * CELL_M, r0 * CELL_M, CELL_M, CELL_M, rr, cc, "EPSG:5070")
        _, polygon = _basin(Path(m.outline))
        m.margin_m = float((margin_m or {}).get(m.name, footprint_radius_m(rasterize(polygon, probe))))
    data_polygon = shapely.union_all([m.buffered.buffer(m.margin_m) for m in members] + ([extend] if extend is not None else []))
    col0, row0, rows, columns = label_extent(data_polygon.bounds)
    grid = Grid(col0 * CELL_M, row0 * CELL_M, CELL_M, CELL_M, rows, columns, "EPSG:5070")

    dx = old.transform[2] - old.lower_left_x * CELL_M
    dy = (old.transform[5] - old.shape[0] * CELL_M) - old.lower_left_y * CELL_M
    cx = grid.origin_x + dx + (np.arange(columns) + 0.5) * CELL_M
    cy = grid.origin_y + dy + (np.arange(rows) + 0.5) * CELL_M
    X, Y = np.meshgrid(cx, cy)
    sampled = shapely.contains_xy(data_polygon, X, Y)

    coords = read_store_coordinates(ChunkCache(cache_root), 2000)
    lat, lon = np.asarray(coords.latitude, float), np.asarray(coords.longitude, float)
    lon_c, lat_c = Transformer.from_crs(SHG_WKT, "EPSG:4326", always_xy=True).transform(X, Y)
    lon_edges = np.r_[lon[0] - (lon[1] - lon[0]) / 2, (lon[1:] + lon[:-1]) / 2, lon[-1] + (lon[-1] - lon[-2]) / 2]
    lat_edges = np.r_[lat[0] - (lat[1] - lat[0]) / 2, (lat[1:] + lat[:-1]) / 2, lat[-1] + (lat[-1] - lat[-2]) / 2]
    glon = np.searchsorted(lon_edges, lon_c, side="right") - 1
    glat = np.searchsorted(lat_edges, lat_c, side="right") - 1

    # The alignment map's cells inside the data polygon keep its AORC cells.
    o_rows, o_cols = old.shape
    r_lo, c_lo = old.lower_left_y - row0, old.lower_left_x - col0
    rs, re_ = max(0, r_lo), min(rows, r_lo + o_rows)
    cs, ce = max(0, c_lo), min(columns, c_lo + o_cols)
    kept = 0
    if rs < re_ and cs < ce:
        si = old.source_index[rs - r_lo:re_ - r_lo, cs - c_lo:ce - c_lo].astype(np.int64)
        og = old.grid
        here = (si >= 0) & sampled[rs:re_, cs:ce]
        glat[rs:re_, cs:ce] = np.where(here, og.lat_index0 + si // og.columns, glat[rs:re_, cs:ce])
        glon[rs:re_, cs:ce] = np.where(here, og.lon_index0 + si % og.columns, glon[rs:re_, cs:ce])
        kept = int(here.sum())
    lat0, lat1 = int(glat[sampled].min()), int(glat[sampled].max())
    lon0, lon1 = int(glon[sampled].min()), int(glon[sampled].max())
    res_x = (lon[-1] - lon[0]) / (lon.size - 1)
    res_y = (lat[-1] - lat[0]) / (lat.size - 1)
    aorc = GeometryGrid(lat0, lon0, lat1 - lat0 + 1, lon1 - lon0 + 1, float(lat[lat0]), float(lon[lon0]), float(res_x), float(res_y), "EPSG:4326")
    source_index = np.where(sampled, (glat - lat0) * aorc.columns + (glon - lon0), -1).astype(np.int32)

    for m in members:
        _, polygon = _basin(Path(m.outline))
        m.mask = rasterize(polygon, grid)
        m.outside = layout_mod.outside_coverage(barrier_mod.permitted_polygon(m.buffered), grid)
        m.layout = layout_mod.layout(m.mask, m.outside, sampled)

    fingerprint = hashlib.sha256(json.dumps({"grid": [col0, row0, rows, columns], "data_offset": [dx, dy],
                                             "members": {m.name: [m.margin_m, m.buffer_m] for m in members},
                                             "alignment": old.fingerprint}, sort_keys=True).encode()).hexdigest()
    plan_map = {"SamplingMap": SamplingMap, "grid": aorc, "fingerprint": fingerprint,
                "coordinates_sha256": _coordinates_sha256(lat, lon, aorc), "band_count": old.band_count,
                "lower_left": (col0, row0), "transform": (CELL_M, 0.0, grid.origin_x + dx, 0.0, -CELL_M, grid.origin_y + dy + rows * CELL_M),
                "source_index": source_index}
    CY, CX = 128, 256
    spatial = sorted(set(zip((glat[sampled] // CY).tolist(), (glon[sampled] // CX).tolist(), strict=True)))
    record = {"name": name, "grid": {"origin_x": grid.origin_x, "origin_y": grid.origin_y, "rows": rows, "columns": columns, "cell": CELL_M,
                                     "lower_left_shg": [col0, row0]},
              "data_offset_m": [dx, dy], "alignment_map": PureWindowsPath(str(alignment_map)).name, "alignment_map_fingerprint": old.fingerprint, "alignment_cells_kept": kept,
              "sampled_cells": int(sampled.sum()), "data_km2": round(data_polygon.area / 1e6), "aorc_window": [lat0, lon0, aorc.rows, aorc.columns],
            # The barrier by name and layer digest (barrier.differences), never by a machine path: the record moves with the grid.
              "spatial_chunks": len(spatial), "day_totals_gb": round(16_772 * rows * columns * 2 / 1e9, 2),
              "members": {m.name: {"barrier": PureWindowsPath(str(m.barrier)).name, "barrier_spec": m.spec | {"layer": PureWindowsPath(str(m.spec["layer"])).name}, "buffer_km": round(m.buffer_m / 1000, 3), "buffer_scope": BUFFER_SCOPE,
                                   "strip_km": round(m.margin_m / 1000, 1), "lattice_km": LATTICE_KM,
                                   "mask_cells": int(m.mask.count), "basin_km2": round(m.basin.area / 1e6),
                                   "placements": int(m.layout.count),
                                   "lattice_placements": int(lattice_placements(m.layout).size),
                                   "home_spill": round(float(m.layout.spill[m.layout.home]), 4)} for m in members},
              "plan_seconds": round(time.perf_counter() - started, 1)}
    for m in members:
        lattice = record["members"][m.name]["lattice_placements"]
        record["members"][m.name]["cubes_gb"] = round(2 * 16_772 * lattice * 4 / 1e9, 2)
    return GridPlan(name, grid, members, data_polygon, plan_map, sampled, str(alignment_map), record)


def write_grid(plan: GridPlan, out_dir: Path) -> dict:
    """Write a planned grid: the sampling map, the data polygon, each member's geometry and placements, and the record.

    Parameters
    ----------
    plan : GridPlan
        The plan.
    out_dir : pathlib.Path
        The grid's folder on C:.

    Returns
    -------
    dict
        The build record, also written as ``grid.json``.
    """
    import shapely
    from pyproj import Transformer
    from stochastics.gridded.mirror.extract import write_sampling_map
    from stochastics.gridded.scan_geometry import SourceFile

    out_dir.mkdir(parents=True, exist_ok=True)
    to_ll = Transformer.from_crs("EPSG:5070", "OGC:CRS84", always_xy=True)
    polygon_path = out_dir / "data-domain.geojson"
    polygon_path.write_text(json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {
        "name": f"{plan.name} search grid: each member's buffered barrier grown by its strip"},
        "geometry": shapely.geometry.mapping(shapely.transform(plan.data_polygon, lambda xy: np.column_stack(to_ll.transform(xy[:, 0], xy[:, 1]))))}]}),
        "utf-8")
    p = plan.sampling_map
    sampling_map = p["SamplingMap"](domain=SourceFile.from_path(polygon_path), grid=p["grid"], geometry_fingerprint=p["fingerprint"],
                                    coordinates_sha256=p["coordinates_sha256"], band_count=p["band_count"], lower_left_x=p["lower_left"][0],
                                    lower_left_y=p["lower_left"][1], transform=p["transform"], source_index=p["source_index"],
                                    environment={"note": "search_grid: exact nearest neighbour, the alignment map's cells kept"})
    write_sampling_map(out_dir / f"{plan.name}.shg4k", sampling_map)
    arrays = {"sampled": plan.sampled}
    for m in plan.members:
        lay = m.layout
        arrays[f"{m.name}_cells"] = m.mask.cell_indices
        arrays[f"{m.name}_weights"] = m.mask.weights
        arrays[f"{m.name}_area"] = np.array([m.mask.total_area])
        arrays[f"{m.name}_outside"] = m.outside.astype(np.float32)
        np.savez(out_dir / f"placements_{m.name}.npz", row_shift=lay.row_shift, column_shift=lay.column_shift, spill=lay.spill,
                 home=lay.home, lattice=lattice_placements(lay))
    np.savez(out_dir / "geometry.npz", **arrays)
    record = dict(plan.record, map_fingerprint=sampling_map.fingerprint)
    (out_dir / "grid.json").write_text(json.dumps(record, indent=1), "utf-8")
    return record


def missing_chunks(out_dir: Path, name: str, cache_root: Path, *, sample: int = 8) -> dict:
    """Find the AORC chunks the day-total pass reads that the C: cache neither holds nor records absent, and price them.

    Parameters
    ----------
    out_dir : pathlib.Path
        The grid's folder.
    name : str
        The grid's name (its sampling map is ``<name>.shg4k``).
    cache_root : pathlib.Path
        The C: chunk cache; no other cache is read.
    sample : int, default 8
        Listing prefixes a year for the budget.

    Returns
    -------
    dict
        Counts and the budget; ``fetch_keys.json`` and ``fetch_budget.json`` are written.
    """
    from stochastics.study.sst_steps.day_cube import CHUNK_DAYS, HOURS_PER_DAY
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.fetch import StoreFetcher
    from stochastics.gridded.mirror.extract import StormExtractor, read_sampling_map

    cache = ChunkCache(cache_root)
    sampling_map = read_sampling_map(out_dir / f"{name}.shg4k")
    extractor = StormExtractor(cache, sampling_map, duration_hours=sampling_map.band_count, workers=1)
    days = int((np.datetime64(LAST_DAY, "D") - np.datetime64(FIRST_DAY, "D")).astype(int)) + 1
    first = np.datetime64(f"{FIRST_DAY}T00", "s")
    needed: dict[int, set[str]] = {}
    for begin in range(0, days, CHUNK_DAYS):
        hours = min(CHUNK_DAYS, days - begin) * HOURS_PER_DAY
        origin = first + np.timedelta64(begin * HOURS_PER_DAY * 3600, "s")
        stamps = origin + np.arange(1, hours + 1, dtype=np.int64) * np.timedelta64(3600, "s")
        store_of, index_of = extractor._locate(stamps, origin)
        for position in np.unique(store_of):
            store = extractor._stores[int(position)]
            for t in np.unique(index_of[store_of == position] // store.spec.chunks[0]):
                for row, column, _, _ in extractor._layout(store.spec):
                    needed.setdefault(store.year, set()).add(store.spec.chunk_key((int(t), row, column)))
    counts = {"need": 0, "cached": 0, "absent": 0, "missing": 0}
    missing: dict[int, list[str]] = {}
    for year in sorted(needed):
        for key in sorted(needed[year]):
            counts["need"] += 1
            if cache.is_cached(year, key):
                counts["cached"] += 1
            elif cache.is_absent(year, key):
                counts["absent"] += 1
            else:
                counts["missing"] += 1
                missing.setdefault(year, []).append(key)
    (out_dir / "fetch_keys.json").write_text(json.dumps({"missing": missing, "counts": counts}), "utf-8")
    report = StoreFetcher(cache).budget(missing, sample_prefixes_per_year=sample)
    budget = {"counts": counts, "objects_to_fetch": report.objects_to_fetch, "bytes_known": report.bytes_known,
              "bytes_estimated": report.bytes_estimated, "free_disk_bytes": report.free_disk_bytes, "sample_prefixes_per_year": sample}
    (out_dir / "fetch_budget.json").write_text(json.dumps(budget, indent=1), "utf-8")
    return budget


def fetch_missing(out_dir: Path, cache_root: Path, *, workers: int = 32, progress=None) -> dict:
    """Fetch the chunks ``missing_chunks`` listed into the C: cache, over kept-alive connections where Stochastics has them.

    Resumable: a chunk already cached or recorded absent is skipped.

    Parameters
    ----------
    out_dir : pathlib.Path
        The grid's folder (``fetch_keys.json``).
    cache_root : pathlib.Path
        The C: chunk cache.
    workers : int, default 32
        Fetch threads.
    progress : callable, optional
        ``progress(done, count)``.

    Returns
    -------
    dict
        The fetch record, also written as ``fetch_result.json``.
    """
    from stochastics.gridded.aorc import AORC_BUCKET_URL
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.fetch import StoreFetcher

    try:
        from stochastics.gridded.fetch import KeptAliveObjectSource

        source = KeptAliveObjectSource(timeout=60.0, retries=8)
    except ImportError:
        source = None
    missing = {int(y): keys for y, keys in json.loads((out_dir / "fetch_keys.json").read_text("utf-8"))["missing"].items()}
    started = time.perf_counter()
    # The kept-alive source closes every thread's connection on leaving, so no socket waits for the garbage collector.
    with source if source is not None else contextlib.nullcontext():
        result = StoreFetcher(ChunkCache(cache_root), source=source, max_workers=workers).fetch(missing, progress)
    record = {"source": AORC_BUCKET_URL, "kept_alive": source is not None, "workers": workers,
              "chunks_requested": sum(len(v) for v in missing.values()), "fetched": result.fetched, "absent": result.absent,
              "skipped": result.skipped, "gb": round(result.bytes_fetched / 1e9, 3), "seconds": round(time.perf_counter() - started, 1)}
    (out_dir / "fetch_result.json").write_text(json.dumps(record, indent=1), "utf-8")
    return record


def refine_placements(out_dir: Path, member: str, wet: np.ndarray, record: dict) -> None:
    """Rewrite a member's placements so that none lands any mask cell on a cell without data.

    Parameters
    ----------
    out_dir : pathlib.Path
        The grid's folder.
    member : str
        The member's name.
    wet : numpy.ndarray
        ``(rows, columns)`` cells with data (``wet_cells`` among the sampled cells).
    record : dict
        The build record; the member's placement counts are updated in place.
    """
    from stochastics.geometry.grid import Grid
    from stochastics.geometry.mask import CellWeightMask
    from stochastics.domain.grow import layout as layout_mod

    path = out_dir / f"placements_{member}.npz"
    if "placements_on_data" in record["members"][member]:
        return
    g = record["grid"]
    grid = Grid(g["origin_x"], g["origin_y"], g["cell"], g["cell"], g["rows"], g["columns"], "EPSG:5070")
    geo = np.load(out_dir / "geometry.npz")
    mask = CellWeightMask(grid, geo[f"{member}_cells"].astype(np.int64), geo[f"{member}_weights"], float(geo[f"{member}_area"][0]))
    lay = layout_mod.layout(mask, geo[f"{member}_outside"].astype(np.float64), wet)
    lattice = lattice_placements(lay)
    np.savez(path, row_shift=lay.row_shift, column_shift=lay.column_shift, spill=lay.spill, home=lay.home, lattice=lattice)
    record["members"][member]["placements_on_data"] = int(lay.count)
    record["members"][member]["lattice_on_data"] = int(lattice.size)


def _reuse(out_dir: Path, path: Path, key: str, identity: dict, stored: dict, adopt_unstamped: bool) -> bool:
    """Return whether an existing product may be reused: it exists and its stored identity is today's.

    Raises
    ------
    ValueError
        If the product exists with another identity (the grid was replanned), or with none and ``adopt_unstamped`` is False.
    """
    if not path.exists():
        return False
    if stored.get(key) == identity[key]:
        return True
    if key not in stored and adopt_unstamped:
        print(f"[search_grid] adopting {path.name}, written before the identity check, as built from today's grid and placements", flush=True)
        stored[key] = identity[key]
        (out_dir / IDENTITY).write_text(json.dumps(stored, indent=1, sort_keys=True), "utf-8")
        return True
    why = ("was written before the identity check, so what it was built from is unknown" if key not in stored
           else "was built from another sampling map or other placements (the grid was replanned into this folder)")
    raise ValueError(f"{path} {why}; delete it and the products after it to rebuild"
                     + (", or pass adopt_unstamped=True if the grid has not changed since." if key not in stored else "."))


def _stamp(out_dir: Path, key: str, identity: dict, stored: dict) -> None:
    """Record a product's identity once it is written."""
    stored[key] = identity[key]
    (out_dir / IDENTITY).write_text(json.dumps(stored, indent=1, sort_keys=True), "utf-8")


def build_cubes(out_dir: Path, name: str, cache_root: Path, *, workers: int = 8, progress=NO_PROGRESS, adopt_unstamped: bool = False) -> dict:
    """Write the day totals and, for each member, its placement cube and outside-rain cube on its lattice placements.

    A product whose file exists is reused only when ``cube_identity.json`` records today's identity for it (``cube_identity``), so
    a build resumes but never pairs a replanned grid's placements with an earlier grid's cubes: such a file is refused.

    Parameters
    ----------
    out_dir : pathlib.Path
        The grid's folder.
    name : str
        The grid's name.
    cache_root : pathlib.Path
        The C: chunk cache; no other cache is read.
    workers : int, default 8
        Extraction workers.
    progress : Progress
        Counts days.
    adopt_unstamped : bool, default False
        Reuse a product written before the identity check as built from today's grid and placements, and record that identity.
        Only for a folder whose grid has not been replanned since.

    Returns
    -------
    dict
        Durations and file sizes, also merged into ``grid.json``.

    Raises
    ------
    ValueError
        If an existing product does not match today's grid and placements, or carries no identity and ``adopt_unstamped`` is False.
    """
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.mirror.extract import StormExtractor, read_sampling_map

    started = time.perf_counter()
    record = json.loads((out_dir / "grid.json").read_text("utf-8"))
    sampling_map = read_sampling_map(out_dir / f"{name}.shg4k")
    identity_path = out_dir / IDENTITY
    stored = json.loads(identity_path.read_text("utf-8")) if identity_path.exists() else {}
    identity = cube_identity(out_dir, record)
    day_path, flags_path = out_dir / "day_counts.npy", out_dir / "day_flags.csv"
    if not _reuse(out_dir, day_path, "day_counts", identity, stored, adopt_unstamped):
        with StormExtractor(ChunkCache(cache_root), sampling_map, duration_hours=sampling_map.band_count, workers=workers) as extractor:
            days = int((np.datetime64(LAST_DAY, "D") - np.datetime64(FIRST_DAY, "D")).astype(int)) + 1
            report = day_totals(extractor, FIRST_DAY, days, day_path, flags_path, sampled=sampling_map.source_index >= 0, progress=progress)
        record["day_totals"] = report | {"seconds": round(time.perf_counter() - started)}
        _stamp(out_dir, "day_counts", identity, stored)
    geo = np.load(out_dir / "geometry.npz")
    wet_path = out_dir / "wet.npy"
    if not _reuse(out_dir, wet_path, "wet", identity, stored, adopt_unstamped):
        np.save(wet_path, wet_cells(day_path) & geo["sampled"])
        _stamp(out_dir, "wet", identity, stored)
    wet = np.load(wet_path)
    record["wet_cells"] = int(wet.sum())
    for member in record["members"]:
        refine_placements(out_dir, member, wet, record)
    # The placements are final only after refinement, so the cubes' identities are taken here.
    identity = cube_identity(out_dir, record)
    for member in record["members"]:
        z = np.load(out_dir / f"placements_{member}.npz")
        on = z["lattice"]
        cells, weights = geo[f"{member}_cells"].astype(np.int64), geo[f"{member}_weights"].astype(np.float64)
        t0 = time.perf_counter()
        cube_path = out_dir / f"cube_{member}.npy"
        if not _reuse(out_dir, cube_path, f"cube_{member}", identity, stored, adopt_unstamped):
            placement_cube(day_path, cells, weights, None, z["row_shift"][on], z["column_shift"][on], cube_path, threads=workers,
                           progress=progress)
            _stamp(out_dir, f"cube_{member}", identity, stored)
        across_path = out_dir / f"outside_{member}.npy"
        if not _reuse(out_dir, across_path, f"outside_{member}", identity, stored, adopt_unstamped):
            outside_cube(day_path, cells, weights, geo[f"{member}_outside"], z["row_shift"][on], z["column_shift"][on], across_path,
                         threads=workers, progress=progress)
            _stamp(out_dir, f"outside_{member}", identity, stored)
        record["members"][member]["cube_seconds"] = round(time.perf_counter() - t0)
    record["build_seconds"] = round(time.perf_counter() - started)
    (out_dir / "grid.json").write_text(json.dumps(record, indent=1), "utf-8")
    return record
