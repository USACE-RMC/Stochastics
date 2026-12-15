"""The ``domain`` step: a SLAM or grown transposition domain built in the recipe, through ``stochastics.recipe.study.resolve_domain``.

The step makes no decision of its own: it gathers what the study's ``domain_source`` names (``sst_study.DomainSource``) into the
resolver's source and writes what the resolver returns, under ``domain/`` in the study's ``data_dir``:

``domain.geojson``      the outline in longitude and latitude, the study's ``domain`` (``SstStudy.built_domain``), which the
                        ``geometry`` step rasterizes on the catalog grid as it does a user polygon;
``domain_build.json``   the ``stochastics.domain-build`` record (a grown domain's carries its ``qualification``);
``region.npz``          a grown domain's valid placements (``DomainResult.valid_placement_region``) on its search grid, with the
                        regional (L-CV, t3, t4) of its sites and their annual maxima (``DomainResult.site_maxima``, sites by
                        years, NaN where a year holds no positive maximum; an empty array when the builder returned none), the
                        region whose Z chooses the regional parent's family. Its fields are frozen as ``stochastics.grow-region``
                        1.0 (``REGION_FORMAT``, ``REGION_VERSION``): ``format``, ``version``, the region (``origin``, ``cell``,
                        ``shape``, ``crs``, ``placement_indices``, ``anchor``, ``coverage_tolerance``), ``qualification``,
                        ``regional``, ``site_maxima``, ``weights`` (each site's record length, the weight of Hosking and Wallis's
                        equation 4.3, and 0 for a site whose ratios cannot be fitted), ``usable`` and ``site_count`` (the usable
                        sites). A reader refuses another major version; a field is added only with a new minor version.

**The catalog on a grown domain's placements.** A grown domain is a set of placements, not an outline to rasterize. The
``geometry`` step maps them onto the catalog grid (``catalog_placements``) and the measure reads those placements in place of the
valid placements of a rasterized domain, so every pair of the catalog's exact enumeration is a placement of the region. A placement
that would carry the watershed off the catalog grid or onto a cell without data is dropped and counted; nothing is added.

- ``slam``: ``SlamSource`` of the study's years (``stochastics.domain.season_days`` over SLAM's season) and the daily archive's
  ``read_rainyday_day``; the watershed is the study's GeoJSON.
- ``grow``: ``GrowSource`` of the search grid's layout and exceedance tables (``grow_domain.load_layout``, ``site_tables`` at
  ``domain.grow.rate``), with its spill against the hard barriers of ``domain.grow.barriers`` and the share of each footprint
  across the soft ones (``grow_domain.barrier_fields``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.study.sst_study import SstStudy

__all__ = ["RECORD", "REGION", "REGION_FORMAT", "REGION_VERSION", "catalog_placements", "outline_path", "read_region", "record_path", "region_path", "resolve", "run", "skip"]

RECORD = "domain_build.json"
"""The built domain's record, beside its outline."""

REGION = "region.npz"
"""A grown domain's placements on its search grid."""

REGION_FORMAT = "stochastics.grow-region"
"""The name of ``region.npz``'s contract."""

REGION_VERSION = "1.0"
"""The version of ``region.npz``'s contract; a reader refuses another major version."""

_SHIFT_TOLERANCE = 1e-9
"""How far, in catalog cells, a region placement's shift may sit from a whole number of catalog cells."""


def outline_path(study: SstStudy) -> Path:
    """Return where the step writes the domain's outline: the study's ``built_domain``.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    pathlib.Path
        ``domain/domain.geojson`` under ``data_dir``.
    """
    return study.built_domain


def record_path(study: SstStudy) -> Path:
    """Return where the step writes the domain-build record.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    pathlib.Path
        ``domain/domain_build.json`` under ``data_dir``.
    """
    return study.built_domain.parent / RECORD


def region_path(study: SstStudy) -> Path:
    """Return where the step writes a grown domain's placements.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    pathlib.Path
        ``domain/region.npz`` under ``data_dir``.
    """
    return study.built_domain.parent / REGION


def skip(study: SstStudy) -> str | None:
    """Return why the step has nothing to do: a user domain is the study's own polygon.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str or None
        The reason, or None when the domain is to be built.
    """
    if study.recipe.domain.method == "user":
        return "the study supplies its domain polygon (domain.method user)"
    return None


def _slam_source(study: SstStudy) -> Any:
    """Return the SLAM source of the study's daily archive over its years and SLAM's season."""
    from stochastics.domain import season_days
    from stochastics.exports.rainyday import day_file_name, read_rainyday_day
    from stochastics.recipe.study import SlamSource

    slam = study.recipe.domain.slam
    folder = Path(study.domain_source.slam_archive)
    if not folder.is_dir():
        raise ValueError(f"Study {study.name}: domain_source.slam_archive {folder} is not a folder of daily AORC files.")
    days = season_days(int(study.years[0]), int(study.years[1]), slam.season_start, slam.season_end)
    return SlamSource(days, lambda day: read_rainyday_day(folder / day_file_name("AORC", day)))


def _grow_source(study: SstStudy) -> tuple[Any, Any]:
    """Return the GROW source of the study's search grid and the basin outline in the grid's metres."""
    from stochastics.recipe.study import GrowSource

    from stochastics.study.sst_steps import grow_domain
    from stochastics.study.sst_steps.search_grid import LATTICE_KM

    source, grow = study.domain_source, study.recipe.domain.grow
    grid_dir, member = Path(source.grow_grid), str(source.grow_member)
    layout, outside, grid_record = grow_domain.load_layout(grid_dir, member)
    planned = grid_record["members"][member]
    lattice_km = float(planned.get("lattice_km", LATTICE_KM))
    if float(grow.lattice_km) != lattice_km:
        raise ValueError(f"Study {study.name}: domain.grow.lattice_km is {float(grow.lattice_km):g}, but the grid {grid_record['name']} holds "
                         f"its tables on a {lattice_km:g} km lattice; set domain.grow.lattice_km to {lattice_km:g}.")
    specs = study.grow_barrier_specs()
    scope = grow_domain.planned_scope(grid_record, member, specs[0], grid_dir)
    basin = grow_domain._outline(study.watershed)
    layout, soft_spill, barrier, soft_barrier = grow_domain.barrier_fields(layout, outside, specs, basin, scope)
    sites = grow_domain.site_tables(grid_dir, member, rate=float(grow.rate))
    years = [int(sites.years[0]), int(sites.years[-1])]
    # The level is read on the grid the catalog will be normalized by, over the whole search area; a study that does not
    # normalize (normal_grid.source none) gives no ratio, and its depths are read raw.
    normal = study.recipe.normal_grid
    ratio, normal_record = grow_domain.normal_ratio(grid_dir, layout, source=normal.source if grow.normalized else "none", atlas14=study.atlas14,
                                                    hours=float(study.recipe.critical_duration_hours), ari=float(normal.atlas14_return_period),
                                                    years=sites.years, share=float(grow.share))
    return GrowSource(layout, sites, basin=member, barrier=barrier, soft_barrier=soft_barrier, soft_spill=soft_spill, ratio=ratio,
                      normal_grid=normal_record, series=grow_domain.SERIES, years=years), basin


def resolve(study: SstStudy) -> Any:
    """Return the study's built domain from ``stochastics.recipe.study.resolve_domain``.

    Parameters
    ----------
    study : SstStudy
        A study whose ``domain.method`` is ``slam`` or ``grow``.

    Returns
    -------
    stochastics.recipe.study.DomainResult
        The domain; the resolver writes its record (and SLAM's GeoJSON) in the step's folder.
    """
    from stochastics.recipe.study import resolve_domain

    folder = outline_path(study).parent
    folder.mkdir(parents=True, exist_ok=True)
    if study.recipe.domain.method == "slam":
        return resolve_domain(study.recipe, aorc_source=_slam_source(study), watershed=Path(study.watershed), work_dir=folder)
    source, basin = _grow_source(study)
    return resolve_domain(study.recipe, aorc_source=source, watershed=basin, work_dir=folder)


def _write_outline(path: Path, polygon: Any, crs: str) -> None:
    """Write a shapely outline in ``crs`` as GeoJSON in longitude and latitude."""
    import shapely
    from pyproj import Transformer

    to_degrees = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    outline = shapely.transform(polygon, lambda xy: np.column_stack(to_degrees.transform(xy[:, 0], xy[:, 1])))
    feature = {"type": "Feature", "properties": {"source": "the domain step (stochastics.recipe.study.resolve_domain)"},
               "geometry": json.loads(shapely.to_geojson(outline))}
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}), "utf-8")


def run(study: SstStudy, progress) -> None:
    """Build the study's domain and write its outline, record and, for a grown domain, its placements.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress or None
        Unused: the build reports no count.

    Raises
    ------
    ValueError
        If the resolver refuses the domain or its source.
    """
    result = resolve(study)
    outline = outline_path(study)
    outline.parent.mkdir(parents=True, exist_ok=True)
    record_path(study).write_text(json.dumps(result.record, indent=1, allow_nan=False), "utf-8")
    region = result.valid_placement_region
    if region is None:
        if not outline.exists():  # SLAM's GeoJSON is the resolver's; any other outline is written here
            _write_outline(outline, result.polygon, "EPSG:4326")
        region_path(study).unlink(missing_ok=True)
        return
    from stochastics.domain.grow import homogeneity

    grid = region.grid
    _write_outline(outline, result.polygon, grid.crs)
    site_maxima = np.asarray(result.site_maxima if result.site_maxima is not None else np.empty((0, 0)), dtype=np.float64)
    ratios = homogeneity.site_ratios(site_maxima) if site_maxima.size else None
    usable = ratios.usable if ratios is not None else np.zeros(site_maxima.shape[0], dtype=bool)
    weights = np.where(usable, ratios.n, 0).astype(np.float64) if ratios is not None else np.zeros(site_maxima.shape[0])
    np.savez(region_path(study), format=np.array(REGION_FORMAT), version=np.array(REGION_VERSION), origin=np.array([grid.origin_x, grid.origin_y]), cell=np.array([grid.cell_width, grid.cell_height]),
             shape=np.array([grid.rows, grid.columns]), crs=np.array(grid.crs), placement_indices=region.placement_indices,
             anchor=np.array([region.anchor_row, region.anchor_column]), coverage_tolerance=np.array([region.coverage_tolerance]),
             regional=np.asarray(result.regional if result.regional is not None else (np.nan,) * 3, dtype=np.float64),
             site_maxima=site_maxima, weights=weights, usable=usable, site_count=np.array(int(usable.sum())),
             qualification=np.array(result.qualification or ""))


def read_region(path: Path) -> Any:
    """Return the placements ``run`` wrote for a grown domain.

    Parameters
    ----------
    path : pathlib.Path
        ``region.npz``.

    Returns
    -------
    stochastics.geometry.placements.ValidPlacementRegion
        The region on its search grid.
    """
    from stochastics.geometry.grid import Grid
    from stochastics.geometry.placements import ValidPlacementRegion

    data = np.load(path)
    (x, y), (width, height), (rows, columns) = data["origin"], data["cell"], data["shape"]
    grid = Grid(float(x), float(y), float(width), float(height), int(rows), int(columns), str(data["crs"]))
    anchor_row, anchor_column = (int(v) for v in data["anchor"])
    return ValidPlacementRegion(grid, data["placement_indices"].astype(np.int64), anchor_row, anchor_column, float(data["coverage_tolerance"][0]))


def catalog_placements(region: Any, watershed: Any, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Return a grown domain's placements as shifts of the watershed on the catalog grid, and how many were dropped.

    Each placement moves the basin by ``region.offset_of`` cells of the search grid; in metres that is the shift on the catalog
    grid, which must be a whole number of catalog cells. A shift that carries a watershed cell off the catalog grid or onto a cell
    without data (``valid`` False) is dropped. No placement is added, so every shift returned is one of the region's.

    Parameters
    ----------
    region : stochastics.geometry.placements.ValidPlacementRegion
        The grown domain's placements.
    watershed : stochastics.geometry.mask.CellWeightMask
        The watershed on the catalog grid.
    valid : numpy.ndarray
        ``(rows, columns)`` booleans: the catalog cells with data.

    Returns
    -------
    rows : numpy.ndarray
        Each kept placement's row shift, catalog cells, in the region's order.
    columns : numpy.ndarray
        Each kept placement's column shift.
    dropped : int
        The placements dropped.

    Raises
    ------
    ValueError
        If the grids' coordinate systems differ, or a placement's shift is not a whole number of catalog cells.
    """
    grid, catalog = region.grid, watershed.grid
    if str(grid.crs) != str(catalog.crs):
        raise ValueError(f"The grown domain's search grid is on {grid.crs}, the catalog grid on {catalog.crs}; build both on one projection.")
    indices = np.asarray(region.placement_indices, dtype=np.int64)
    shift = []
    for offsets, size, own in ((indices // grid.columns - region.anchor_row, grid.cell_height, catalog.cell_height),
                               (indices % grid.columns - region.anchor_column, grid.cell_width, catalog.cell_width)):
        cells = offsets * (float(size) / float(own))
        whole = np.rint(cells)
        if np.any(np.abs(cells - whole) > _SHIFT_TOLERANCE):
            raise ValueError(f"A grown domain's placement on its {float(size):g} m cells is not a whole number of catalog cells "
                             f"({float(own):g} m); build the search grid on a multiple of the catalog cell.")
        shift.append(whole.astype(np.int64))
    rows, columns = shift
    cell_rows, cell_columns = np.divmod(np.asarray(watershed.cell_indices, dtype=np.int64), catalog.columns)
    r = cell_rows[None, :] + rows[:, None]
    c = cell_columns[None, :] + columns[:, None]
    inside = (r >= 0) & (r < catalog.rows) & (c >= 0) & (c < catalog.columns)
    on_data = np.zeros(inside.shape, dtype=bool)
    on_data[inside] = np.asarray(valid, dtype=bool)[r[inside], c[inside]]
    keep = np.all(on_data, axis=1)
    return rows[keep], columns[keep], int(np.count_nonzero(~keep))
