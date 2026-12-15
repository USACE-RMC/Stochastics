"""NetCDF, RainyDay and STAC adapters for immutable materialized forcing.

The NetCDF profile preserves binary64 values and exact integer tick bounds beside
CF time coordinates. It is a transport contract, not a claim of HEC-HMS consumer
qualification. RainyDay's existing public writer is reused after strict admission.
Optional NetCDF dependencies load only when an export is requested.
"""

import json
from pathlib import Path

import numpy as np

from stochastics.contracts.materialized import MaterializedForcing, _publish_new
from stochastics.exports.stac import file_checksum
from stochastics.identity import canonical_json_bytes, datetime_from_ticks

__all__ = ["rainyday_day", "read_netcdf", "stac_item", "write_netcdf"]


def _unit_bytes(metadata):
    ids = [x.encode("utf-8") for x in metadata["unit_ids"]]
    if any(b"\x00" in x for x in ids):
        raise ValueError("NetCDF unit identifiers cannot contain NUL.")
    width = max(map(len, ids))
    return np.asarray(ids, dtype=f"S{width}").view("S1").reshape(len(ids), width)


def _cell_methods(metadata):
    return "time: sum" if metadata["variable"] == "precipitation" and metadata["units"] in {"mm", "in"} else "time: mean"


def _preflight(file, metadata, max_bytes):
    """Check the complete fixed-size transport schema before reading any array."""
    if file.groups or file.getncattr("Conventions") != "CF-1.10":
        raise ValueError("NetCDF profile conventions/groups differ.")
    dims = {"time": len(file.dimensions["time"]), "bounds": 2}
    schema = {"time": ("f8", ("time",)), "time_bounds": ("f8", ("time", "bounds")),
              "time_bounds_ticks": ("i8", ("time", "bounds"))}
    attrs = {"time": {"standard_name": "time", "units": None, "calendar": metadata["calendar"],
                       "bounds": "time_bounds", "axis": "T"}, "time_bounds": {},
             "time_bounds_ticks": {"description": "Exact .NET ticks since 0001-01-01; authoritative interval support"}}
    field_attrs = {"units": metadata["units"], "cell_methods": _cell_methods(metadata)}
    if metadata["layout"] == "unit-time":
        # Do not pad strings until their rectangular size has passed the budget.
        # A single long ID among many short IDs otherwise multiplies allocation.
        count = len(metadata["unit_ids"])
        width = max(len(x.encode("utf-8")) for x in metadata["unit_ids"])
        if count * width > max_bytes:
            raise ValueError("NetCDF unit identifier profile exceeds memory budget.")
        dims.update(unit=count, unit_id_strlen=width)
        schema["unit_id"] = ("S1", ("unit", "unit_id_strlen"))
        attrs["unit_id"] = {}
        field_dims = ("unit", "time")
    else:
        for name, units, axis in (("latitude", "degrees_north", "Y"), ("longitude", "degrees_east", "X")):
            dims[name] = len(metadata["coordinates"][name])
            schema[name] = ("f8", (name,))
            attrs[name] = {"standard_name": name, "units": units, "axis": axis}
        schema["crs"] = ("i4", ())
        attrs["crs"] = {"grid_mapping_name": "latitude_longitude", "epsg_code": metadata["crs"]}
        field_dims = ("time", "latitude", "longitude")
        field_attrs["grid_mapping"] = "crs"
    schema[metadata["variable"]] = ("f8", field_dims)
    attrs[metadata["variable"]] = field_attrs
    if set(file.dimensions) != set(dims) or set(file.variables) != set(schema):
        raise ValueError("NetCDF profile variable/dimension set differs.")
    if any(dim.isunlimited() or len(dim) != dims[name] for name, dim in file.dimensions.items()):
        raise ValueError("NetCDF profile dimension size differs.")
    size = len(canonical_json_bytes(metadata))
    for name, (dtype, dimensions) in schema.items():
        var = file.variables[name]
        if var.dtype != np.dtype(dtype) or var.dimensions != dimensions:
            raise ValueError("NetCDF profile variable dtype/dimensions differ.")
        if set(var.ncattrs()) != set(attrs[name]) or any(
                value is not None and var.getncattr(key) != value for key, value in attrs[name].items()):
            raise ValueError("NetCDF profile attributes differ.")
        size += int(np.prod(var.shape, dtype=object)) * np.dtype(dtype).itemsize
    if size > max_bytes:
        raise ValueError("NetCDF decoded profile exceeds memory budget.")


def _time(forcing):
    """Create CF seconds relative to the first interval without losing ticks."""
    bounds = forcing.time_bounds
    origin = int(bounds[0, 0])
    if origin % 10:
        raise ValueError("NetCDF origin requires microsecond-representable ticks.")
    offsets = bounds - origin
    seconds = offsets.astype(np.float64) / 10000000
    if not np.array_equal(np.rint(seconds * 10000000).astype(np.int64), offsets):
        raise ValueError("NetCDF time coordinates would lose tick precision.")
    return seconds, "seconds since " + datetime_from_ticks(origin).isoformat(sep=" ")


def write_netcdf(forcing, path):
    """Write exact materialized values, interval bounds, coordinates and identity.

    Parameters
    ----------
    forcing : stochastics.contracts.materialized.MaterializedForcing
        Validated immutable source artifact.
    path : str or pathlib.Path
        New NetCDF destination; existing artifacts are refused.

    Returns
    -------
    pathlib.Path
        The completed file.

    Raises
    ------
    ValueError
        If CF time encoding would lose precision.
    FileExistsError
        If the destination exists.
    """
    import netCDF4
    if not isinstance(forcing, MaterializedForcing):
        raise TypeError("forcing must be MaterializedForcing.")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    seconds, time_units = _time(forcing)
    metadata = forcing.metadata
    path.parent.mkdir(parents=True, exist_ok=True)
    # A sibling temporary file prevents a partial NetCDF from looking complete.
    import tempfile
    import os
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        with netCDF4.Dataset(temporary, "w", format="NETCDF4") as file:
            file.setncattr("Conventions", "CF-1.10")
            file.setncattr("stochastics_metadata", canonical_json_bytes(metadata).decode())
            file.setncattr("stochastics_fingerprint", forcing.fingerprint)
            file.createDimension("time", len(forcing.time_bounds))
            file.createDimension("bounds", 2)
            time = file.createVariable("time", "f8", ("time",))
            time[:] = seconds[:, 1]
            time.setncatts({"standard_name": "time", "units": time_units, "calendar": metadata["calendar"],
                           "bounds": "time_bounds", "axis": "T"})
            file.createVariable("time_bounds", "f8", ("time", "bounds"))[:] = seconds
            exact = file.createVariable("time_bounds_ticks", "i8", ("time", "bounds"))
            exact[:] = forcing.time_bounds
            exact.setncattr("description", "Exact .NET ticks since 0001-01-01; authoritative interval support")
            if metadata["layout"] == "unit-time":
                file.createDimension("unit", len(metadata["unit_ids"]))
                ids = _unit_bytes(metadata)
                file.createDimension("unit_id_strlen", ids.shape[1])
                file.createVariable("unit_id", "S1", ("unit", "unit_id_strlen"))[:] = ids
                dimensions = ("unit", "time")
            else:
                for name, units, axis in (("latitude", "degrees_north", "Y"), ("longitude", "degrees_east", "X")):
                    coordinate = metadata["coordinates"][name]
                    file.createDimension(name, len(coordinate))
                    var = file.createVariable(name, "f8", (name,))
                    var[:] = coordinate
                    var.setncatts({"standard_name": name, "units": units, "axis": axis})
                dimensions = ("time", "latitude", "longitude")
                crs = file.createVariable("crs", "i4")
                crs.setncatts({"grid_mapping_name": "latitude_longitude", "epsg_code": metadata["crs"]})
            var = file.createVariable(metadata["variable"], "f8", dimensions, fill_value=False)
            var[:] = forcing.values
            var.setncattr("units", metadata["units"])
            var.setncattr("cell_methods", _cell_methods(metadata))
            if metadata["layout"] == "geographic-grid":
                var.setncattr("grid_mapping", "crs")
        # Publish only a complete file, atomically and without replacing a winner.
        _publish_new(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def read_netcdf(path, *, recipe=None, max_bytes=268435456):
    """Read a materialized NetCDF and verify values, coordinates, support and identity.

    Parameters
    ----------
    path : str or pathlib.Path
        A file written under this profile.
    recipe : stochastics.recipe.Recipe, optional
        Original recipe to verify the event binding.
    max_bytes : int, default 268435456
        Maximum file bytes and total decoded profile bytes before arrays are read.

    Returns
    -------
    stochastics.contracts.materialized.MaterializedForcing
        The original immutable forcing snapshot.

    Raises
    ------
    ValueError
        For altered metadata/arrays, coordinate order or memory budget excess.
    """
    import netCDF4
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, (int, np.integer)) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    if Path(path).stat().st_size > max_bytes:
        raise ValueError("NetCDF file exceeds memory budget.")
    with netCDF4.Dataset(path) as file:
        file.set_auto_maskandscale(False)
        metadata = json.loads(file.getncattr("stochastics_metadata"))
        _preflight(file, metadata, max_bytes)
        var = file.variables[metadata["variable"]]
        bounds = file.variables["time_bounds_ticks"]
        size = int(np.prod(var.shape, dtype=object)) * 8 + int(np.prod(bounds.shape, dtype=object)) * 8
        if size > max_bytes:
            raise ValueError("NetCDF decoded arrays exceed memory budget.")
        forcing = MaterializedForcing(metadata, np.asarray(var[:]), np.asarray(bounds[:]))
        if forcing.fingerprint != file.getncattr("stochastics_fingerprint"):
            raise ValueError("NetCDF content fingerprint differs.")
        seconds, units = _time(forcing)
        time = file.variables["time"]
        if (time.getncattr("units") != units or time.getncattr("calendar") != metadata["calendar"]
                or time.getncattr("bounds") != "time_bounds" or not np.array_equal(time[:], seconds[:, 1])
                or not np.array_equal(file.variables["time_bounds"][:], seconds) or var.getncattr("units") != metadata["units"]):
            raise ValueError("NetCDF time support or units differ from immutable metadata.")
        if metadata["layout"] == "unit-time":
            if not np.array_equal(file.variables["unit_id"][:], _unit_bytes(metadata)):
                raise ValueError("NetCDF unit axis order differs.")
        else:
            if var.dimensions != ("time", "latitude", "longitude"):
                raise ValueError("NetCDF grid dimension order differs.")
            for name in ("latitude", "longitude"):
                if not np.array_equal(file.variables[name][:], metadata["coordinates"][name]):
                    raise ValueError("NetCDF coordinate order differs.")
            if file.variables["crs"].getncattr("epsg_code") != metadata["crs"]:
                raise ValueError("NetCDF CRS differs.")
    if recipe is not None:
        forcing.validate_recipe(recipe)
    return forcing


def rainyday_day(forcing):
    """Adapt one exact hourly geographic day to the existing RainyDay writer input.

    Parameters
    ----------
    forcing : stochastics.contracts.materialized.MaterializedForcing
        UTC precipitation in mm or mm h-1, with end stamps 00 through 23.

    Returns
    -------
    stochastics.exports.rainyday.DailyRainfall
        The exact binary32-compatible values and original ascending grid.

    Raises
    ------
    ValueError
        For missing hours, unsupported axes/clock/units or binary32 precision loss.
    """
    from stochastics.exports.rainyday import DailyRainfall
    metadata = forcing.metadata
    bounds = forcing.time_bounds
    if (metadata["layout"] != "geographic-grid" or metadata["variable"] != "precipitation"
            or metadata["timezone"] != "UTC" or metadata["units"] not in {"mm", "mm h-1"}
            or len(bounds) != 24 or np.any(bounds[:, 1] - bounds[:, 0] != 36000000000)
            or np.any(bounds[1:, 0] != bounds[:-1, 1]) or int(bounds[0, 1]) % 864000000000):
        raise ValueError("RainyDay requires exact UTC hourly precipitation, end stamps 00 through 23.")
    values = forcing.values.astype(np.float32)
    if not np.array_equal(values.astype(np.float64), forcing.values):
        raise ValueError("RainyDay binary32 export would lose value precision.")
    axes = metadata["coordinates"]
    return DailyRainfall(np.datetime64(datetime_from_ticks(int(bounds[0, 1])).date()),
                        np.asarray(axes["latitude"]), np.asarray(axes["longitude"]), values)


def stac_item(forcing, artifact_path, *, netcdf_path=None):
    """Describe checked immutable forcing assets as one STAC 1.0 Item.

    Parameters
    ----------
    forcing : stochastics.contracts.materialized.MaterializedForcing
        UTC forcing; unknown/local clocks cannot be labelled as UTC.
    artifact_path : str or pathlib.Path
        Existing archive, checked before recording its byte checksum.
    netcdf_path : str or pathlib.Path, optional
        Existing NetCDF, checked against the same content identity.

    Returns
    -------
    dict
        JSON-compatible item with sibling-relative asset hrefs and both hashes.

    Raises
    ------
    ValueError
        If the clock is unknown or an asset has a different identity.
    """
    metadata = forcing.metadata
    if metadata["timezone"] != "UTC":
        raise ValueError("STAC datetime requires an explicitly known UTC clock.")
    if netcdf_path is not None and Path(artifact_path).resolve().parent != Path(netcdf_path).resolve().parent:
        raise ValueError("STAC assets must be siblings of the item in one directory.")
    assets = {}
    for key, path, reader, media in (("forcing", artifact_path, MaterializedForcing.read, "application/zip"),
                                    ("netcdf", netcdf_path, read_netcdf, "application/x-netcdf")):
        if path is None:
            continue
        path = Path(path)
        if reader(path).fingerprint != forcing.fingerprint:
            raise ValueError("STAC asset identity differs from materialized forcing.")
        assets[key] = {"href": path.name, "type": media, "roles": ["data"],
                       "file:checksum": file_checksum(path), "stochastics:content_sha256": forcing.fingerprint}
    geometry, bbox = None, None
    if metadata["layout"] == "geographic-grid":
        axes = metadata["coordinates"]
        west, east = min(axes["longitude"]), max(axes["longitude"])
        south, north = min(axes["latitude"]), max(axes["latitude"])
        bbox = [west, south, east, north]
        geometry = {"type": "Polygon", "coordinates": [[[west, south], [east, south], [east, north],
                                                           [west, north], [west, south]]]}
    def stamp(ticks):
        if int(ticks) % 10:
            raise ValueError("STAC datetime cannot lose sub-microsecond tick support.")
        return datetime_from_ticks(int(ticks)).isoformat() + "Z"
    item = {"type": "Feature", "stac_version": "1.0.0", "id": forcing.fingerprint,
            "stac_extensions": ["https://stac-extensions.github.io/file/v2.1.0/schema.json"],
            "geometry": geometry, "properties": {"datetime": None,
                "start_datetime": stamp(forcing.time_bounds[0, 0]), "end_datetime": stamp(forcing.time_bounds[-1, 1]),
                "stochastics:recipe_fingerprint": metadata["recipe_fingerprint"],
                "stochastics:event_index": metadata["event_index"],
                "stochastics:unit_table_fingerprint": metadata["unit_table_fingerprint"],
                "stochastics:variable": metadata["variable"], "stochastics:units": metadata["units"],
                "stochastics:sources": metadata["source_fingerprints"]}, "links": [], "assets": assets}
    if bbox is not None:
        item["bbox"] = bbox
    return item
