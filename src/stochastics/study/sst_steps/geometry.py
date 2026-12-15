"""The ``geometry`` step: a study's basin, domain and sub-basin masks on the catalog grid.

A study with no sub-basins has one sub-basin, ``WHOLE_BASIN``, whose scale is ``BA``. The file is the one ``run_sst.save_geometry`` writes.

A polygon is read from a GeoPackage or a GeoJSON file by the Stochastics readers, as before; a shapefile, or any other vector file GDAL
reads, through pyogrio and shapely, each feature reprojected from the file's own CRS onto the catalog's EPSG:5070. The watershed is every
feature of its file together. Sub-basins are a folder of ``<name>.geojson`` files, or one file whose ``subbasin_field`` labels each feature.

A grown domain (``domain.method grow``) is measured on its own placements: the ``domain`` step's ``region.npz`` mapped onto the
catalog grid (``domain.catalog_placements``) is written as ``placement_rows`` and ``placement_columns``, with ``placements_dropped``,
the placements that would carry the basin off the catalog's data; the measure reads them in place of the valid placements of the
rasterized domain, which is still written for its area and maps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stochastics.study.sst_study import SstStudy

__all__ = ["CATALOG_CRS", "WHOLE_BASIN", "read_named_polygons", "read_polygon", "run", "shapefile_to_geojson", "skip", "subbasin_polygons",
           "watershed_arrays"]

WHOLE_BASIN = "Whole basin"
"""The one sub-basin of a study with no sub-basins."""

CATALOG_CRS = "EPSG:5070"
"""The catalog grid's projection, NAD83 / Conus Albers."""


def skip(study: SstStudy) -> str | None:
    """Return why the step has nothing to do: a study may supply its masks, with no polygons to read.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str or None
        The reason, or None when the masks are to be drawn.
    """
    if study.geometry_supplied:
        return "the study supplies its masks"
    return None


def _features(path: Path, field: str | None = None) -> tuple[list[str] | None, list]:
    """Return a vector file's labels in ``field`` (None without one) and its geometries on ``CATALOG_CRS``, as Stochastics polygons."""
    import shapely
    from pyogrio import raw
    from pyproj import Transformer
    from stochastics.catalog.readers import read_wkb_polygon

    meta, _, geometry, values = raw.read(path)
    if meta["crs"] is None:
        raise ValueError(f"{Path(path).name} declares no coordinate reference system; give it a .prj or a CRS.")
    names = None
    if field is not None:
        available = [str(name) for name in meta["fields"]]
        if field not in available:
            raise ValueError(f"{Path(path).name} has no field {field!r}; its fields are {available}.")
        names = [str(value) for value in values[available.index(field)]]
    project = Transformer.from_crs(meta["crs"], CATALOG_CRS, always_xy=True)
    polygons = []
    for wkb in geometry:
        if wkb is None:
            raise ValueError(f"A feature of {Path(path).name} has no geometry.")
        shape = shapely.transform(shapely.from_wkb(wkb), lambda xy: np.column_stack(project.transform(xy[:, 0], xy[:, 1])))
        polygons.append(read_wkb_polygon(shapely.to_wkb(shapely.force_2d(shape))))
    return names, polygons


def read_polygon(path: Path):
    """Return a polygon on the catalog's EPSG:5070 from a GeoPackage, a GeoJSON file, or a shapefile or other vector file, every feature together.

    Parameters
    ----------
    path : pathlib.Path
        The polygon file.

    Returns
    -------
    stochastics.geometry.polygon.Polygon
        The polygon.
    """
    from stochastics.catalog.readers import (
        read_geojson_polygon,
        read_geopackage_polygon,
    )
    from stochastics.geometry.polygon import Polygon

    suffix = Path(path).suffix.lower()
    if suffix == ".gpkg":
        return read_geopackage_polygon(path)
    if suffix in (".geojson", ".json"):
        return read_geojson_polygon(path)
    _, polygons = _features(Path(path))
    if not polygons:
        raise ValueError(f"{Path(path).name} holds no feature.")
    return Polygon([ring for polygon in polygons for ring in polygon.rings])


def read_named_polygons(path: Path, field: str) -> list[tuple[str, object]]:
    """Return each feature of a vector file as its label in ``field`` and its polygon on the catalog's EPSG:5070, in the file's order.

    Parameters
    ----------
    path : pathlib.Path
        A shapefile, GeoPackage, GeoJSON or other vector file of polygons.
    field : str
        The attribute that labels a feature.

    Returns
    -------
    list of tuple
        (label, ``stochastics.geometry.Polygon``) per feature.

    Raises
    ------
    ValueError
        If the file has no such field, declares no CRS, holds no feature, or labels two features alike or one not at all.
    """
    names, polygons = _features(Path(path), field)
    if not polygons:
        raise ValueError(f"{Path(path).name} holds no feature.")
    blank = [k for k, name in enumerate(names) if not name.strip() or name == "None"]
    if blank:
        raise ValueError(f"{Path(path).name}: features {blank} have no {field}.")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{Path(path).name} labels more than one feature {repeated} in {field}; each sub-basin needs its own label.")
    return list(zip(names, polygons, strict=True))


def subbasin_polygons(study: SstStudy, progress=None) -> list[tuple[str, object]]:
    """Return the study's sub-basins as (name, polygon): a folder's GeoJSON files by name, or a file's features by ``subbasin_field``.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the files of a folder.

    Returns
    -------
    list of tuple
        ``(name, polygon)`` per sub-basin.
    """
    if study.subbasins_file:
        return read_named_polygons(study.subbasins, study.subbasin_field)
    files = sorted(study.subbasins.glob("*.geojson"))
    out = []
    for k, file in enumerate(files):
        out.append((file.stem, read_polygon(file)))
        if progress is not None:
            progress.count(k + 1, len(files))
    return out


def shapefile_to_geojson(shapefile: Path, folder: Path, *, name_field: str = "name") -> list[str]:
    """Write each polygon of a shapefile as ``<name>.geojson`` in longitude and latitude: a study's ``subbasins`` folder.

    Parameters
    ----------
    shapefile : pathlib.Path
        The shapefile, in any projection its ``.prj`` declares.
    folder : pathlib.Path
        The folder written.
    name_field : str, default "name"
        The field that names a polygon.

    Returns
    -------
    list of str
        The names, in the file's order.

    Raises
    ------
    ValueError
        If two polygons have one name, which would leave one of them out.
    """
    import json

    import shapely
    from pyogrio import raw
    from pyproj import Transformer

    meta, _, geometry, fields = raw.read(shapefile)
    names = [str(n) for n in fields[list(meta["fields"]).index(name_field)]]
    if len(set(names)) != len(names):
        raise ValueError(f"{shapefile} names a polygon twice.")
    to_degrees = Transformer.from_crs(meta["crs"], "EPSG:4326", always_xy=True)
    folder.mkdir(parents=True, exist_ok=True)
    for name, wkb in zip(names, geometry, strict=True):
        polygon = shapely.transform(shapely.from_wkb(wkb), lambda xy: np.column_stack(to_degrees.transform(xy[:, 0], xy[:, 1])))
        document = {"type": "Feature", "properties": {"name": name}, "geometry": json.loads(shapely.to_geojson(polygon))}
        (folder / f"{name}.geojson").write_text(json.dumps(document), "utf-8")
    return names


def watershed_arrays(path: Path) -> dict[str, np.ndarray]:
    """Return the study's watershed record as the ``geometry.npz`` arrays the bundle reader turns into ``configuration.watershed``.

    Parameters
    ----------
    path : pathlib.Path
        The study's watershed file.

    Returns
    -------
    dict of str to numpy.ndarray
        ``watershed_name`` (the file's name), ``watershed_sha256`` (the SHA-256 of its bytes) and ``watershed_crs`` (the
        coordinate reference system the study reads it in), from ``stochastics.recipe.watershed.watershed_record``.
    """
    from stochastics.recipe.watershed import watershed_record

    return watershed_record(path).to_arrays()


def run(study: SstStudy, progress) -> None:
    """Rasterize the polygons and write the masks, with the watershed file's record (``watershed_arrays``).

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        Counts polygons.
    """
    from stochastics.geometry import rasterize
    from stochastics.study.sst_steps.measure import catalog_grid

    grid, valid = catalog_grid(study)  # the catalog's grid, or the one its sampling map lays before it is built
    domain = rasterize(read_polygon(study.domain), grid).restrict(valid)
    watershed = rasterize(read_polygon(study.watershed), grid)
    if study.subbasins is None:
        names, subs = [WHOLE_BASIN], [watershed]
    else:
        polygons = subbasin_polygons(study, progress)
        names, subs = [name for name, _ in polygons], [rasterize(polygon, grid) for _, polygon in polygons]
    arrays = {"names": np.array(names), **watershed_arrays(Path(study.watershed))}
    if study.recipe.domain.method == "grow":
        from stochastics.study.sst_steps import domain as domain_step

        rows, columns, dropped = domain_step.catalog_placements(domain_step.read_region(domain_step.region_path(study)), watershed, valid)
        if rows.size == 0:
            raise ValueError(f"Study {study.name}: no placement of the grown domain keeps the basin on the catalog's data.")
        arrays |= {"placement_rows": rows, "placement_columns": columns, "placements_dropped": np.array([dropped])}
        if dropped:
            print(f"[geometry] {study.name}: {dropped:,} of the grown domain's {rows.size + dropped:,} placements dropped: they carry "
                  "the basin off the catalog's data", flush=True)
    for key, mask in [("watershed", watershed), ("domain", domain), ("region_watershed", watershed)] + [(f"sub{i}", m) for i, m in enumerate(subs)]:
        arrays[f"{key}_cells"] = np.asarray(mask.cell_indices, dtype=np.int32)
        arrays[f"{key}_weights"] = np.asarray(mask.weights, dtype=np.float64)
        arrays[f"{key}_area"] = np.array([mask.total_area], dtype=np.float64)
    study.geometry.parent.mkdir(parents=True, exist_ok=True)
    np.savez(study.geometry, **arrays)
