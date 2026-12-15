"""NetCDF and STAC bind exact payloads, clocks and immutable artifact identity."""

import json

import numpy as np
import pytest

from contracts.test_materialized import product


@pytest.mark.parametrize("attribute,value", [("scale_factor", 2.), ("add_offset", 1.),
    ("missing_value", 6.5), ("_Unsigned", "true"), ("cell_methods", "time: mean")])
def test_netcdf_refuses_changed_decoder_semantics(tmp_path, attribute, value):
    from stochastics.exports.materialized import write_netcdf, read_netcdf
    import netCDF4
    path = write_netcdf(product(), tmp_path / "forcing.nc")
    with netCDF4.Dataset(path, "r+") as file:
        file["precipitation"].setncattr(attribute, value)
    with pytest.raises(ValueError, match="profile|attribute"):
        read_netcdf(path)


def test_netcdf_refuses_unbounded_auxiliary_variable_before_read(tmp_path):
    from stochastics.exports.materialized import write_netcdf, read_netcdf
    import netCDF4
    import tracemalloc
    path = write_netcdf(product(), tmp_path / "forcing.nc")
    with netCDF4.Dataset(path, "r+") as file:
        file.renameVariable("time", "old_time")
        file.createDimension("oversized", 1000000)
        var = file.createVariable("time", "f8", ("oversized",), compression="zlib")
        var.setncatts(file["old_time"].__dict__)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="profile|budget"):
            read_netcdf(path, max_bytes=1000000)
        assert tracemalloc.get_traced_memory()[1] < 1000000
    finally:
        tracemalloc.stop()


def test_stac_refuses_assets_from_different_directories(tmp_path):
    from stochastics.contracts.materialized import MaterializedForcing
    from stochastics.exports.materialized import stac_item, write_netcdf
    forcing = product()
    metadata = forcing.metadata
    metadata["timezone"] = "UTC"
    forcing = MaterializedForcing(metadata, forcing.values, forcing.time_bounds)
    archive = forcing.write(tmp_path / "a" / "forcing.npz")
    netcdf = write_netcdf(forcing, tmp_path / "b" / "forcing.nc")
    with pytest.raises(ValueError, match="sibling"):
        stac_item(forcing, archive, netcdf_path=netcdf)


def test_netcdf_bounds_padded_identifier_allocation(tmp_path):
    from stochastics.exports.materialized import write_netcdf, read_netcdf
    import netCDF4
    import tracemalloc
    path = write_netcdf(product(), tmp_path / "forcing.nc")
    with netCDF4.Dataset(path, "r+") as file:
        metadata = json.loads(file.stochastics_metadata)
        metadata["unit_ids"] = [str(i) for i in range(500)] + ["long" * 2500]
        file.stochastics_metadata = json.dumps(metadata)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="budget"):
            read_netcdf(path, max_bytes=100000)
        assert tracemalloc.get_traced_memory()[1] < 1000000
    finally:
        tracemalloc.stop()


def test_netcdf_roundtrip_and_independent_reader(tmp_path):
    from stochastics.exports.materialized import write_netcdf, read_netcdf
    h5netcdf = pytest.importorskip("h5netcdf")
    forcing = product()
    path = write_netcdf(forcing, tmp_path / "forcing.nc")
    restored = read_netcdf(path)
    assert restored.fingerprint == forcing.fingerprint
    with h5netcdf.File(path) as file:
        # The period-ending frame: value 0 is the dry start instant.
        np.testing.assert_array_equal(file.variables["precipitation"][:], [[0., 6.5, 6.5, 0.]])
        np.testing.assert_array_equal(file.variables["precipitation"][:], forcing.values)
        np.testing.assert_array_equal(file.variables["time_bounds_ticks"][:], forcing.time_bounds)
        assert file.variables["precipitation"].dimensions == ("unit", "time")
        assert file.variables["precipitation"].attrs["units"] == "in"
        assert file.variables["time"].attrs["calendar"] == "proleptic_gregorian"
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "r+") as file:
        file["precipitation"][0, 0] = 8.
    with pytest.raises(ValueError, match="fingerprint"):
        read_netcdf(path)


def test_stac_requires_known_clock_and_matching_artifacts(tmp_path):
    from stochastics.contracts.materialized import MaterializedForcing
    from stochastics.exports.materialized import stac_item, write_netcdf
    forcing = product()
    forcing.write(tmp_path / "forcing.npz")
    with pytest.raises(ValueError, match="UTC"):
        stac_item(forcing, tmp_path / "forcing.npz")
    metadata = forcing.metadata
    metadata["timezone"] = "UTC"
    utc = MaterializedForcing(metadata, forcing.values, forcing.time_bounds)
    utc.write(tmp_path / "utc.npz")
    write_netcdf(utc, tmp_path / "utc.nc")
    item = stac_item(utc, tmp_path / "utc.npz", netcdf_path=tmp_path / "utc.nc")
    pystac = pytest.importorskip("pystac")
    parsed = pystac.Item.from_dict(json.loads(json.dumps(item)))
    assert parsed.id == utc.fingerprint
    assert parsed.assets["forcing"].extra_fields["stochastics:content_sha256"] == utc.fingerprint
    with pytest.raises(ValueError, match="identity"):
        stac_item(utc, tmp_path / "forcing.npz")


def test_geographic_axis_order_and_rainyday_bridge(tmp_path):
    from stochastics.contracts.materialized import bind_forcing
    from stochastics.exports.materialized import write_netcdf, read_netcdf, rainyday_day
    from stochastics.exports.rainyday import write_rainyday_day, read_rainyday_day
    from stochastics.identity import dotnet_ticks
    from datetime import datetime
    from recipe.test_rainfall_generator import generate
    start = dotnet_ticks(datetime(2020, 1, 1)) - 36000000000
    edges = start + np.arange(25, dtype=np.int64) * 36000000000
    values = np.arange(96, dtype=np.float64).reshape(24, 2, 2)
    forcing = bind_forcing(generate(), 0, values, np.column_stack((edges[:-1], edges[1:])),
        variable="precipitation", units="mm h-1", unit_ids=["upper"], source_fingerprints={"input": "a" * 64},
        coordinates={"latitude": [40., 41.], "longitude": [-105., -104.]}, crs="EPSG:4326", timezone="UTC")
    write_netcdf(forcing, tmp_path / "grid.nc")
    restored = read_netcdf(tmp_path / "grid.nc")
    assert restored.fingerprint == forcing.fingerprint
    day = rainyday_day(forcing)
    np.testing.assert_array_equal(day.rainrate, values.astype(np.float32))
    write_rainyday_day(tmp_path / "day.nc", day)
    np.testing.assert_array_equal(read_rainyday_day(tmp_path / "day.nc").rainrate, day.rainrate)


@pytest.mark.parametrize("day", [0, 1, 2])
def test_original_noaa_payload_through_materialized_netcdf_stac(tmp_path, day):
    """Original bytes/axes/time; synthetic recipe binding is explicitly transport-only."""
    from catalog.test_original_aorc_workflow import original_window, FIXTURE
    from stochastics.contracts.materialized import bind_forcing, MaterializedForcing
    from stochastics.exports.materialized import write_netcdf, read_netcdf, stac_item, rainyday_day
    from recipe.test_rainfall_generator import generate
    h5netcdf = pytest.importorskip("h5netcdf")
    pystac = pytest.importorskip("pystac")
    values, (lat, lon, seconds), _ = original_window(day)
    sources = json.loads((FIXTURE / "provenance.json").read_text())
    ends = 621355968000000000 + seconds.astype(np.int64) * 10000000
    forcing = bind_forcing(generate(), 0, values.astype(np.float64), np.column_stack((ends - 36000000000, ends)),
        variable="precipitation", units="mm h-1", unit_ids=["upper"],
        source_fingerprints={obj["file"]: obj["sha256"] for obj in sources["objects"]},
        coordinates={"latitude": lat.tolist(), "longitude": lon.tolist()}, crs="EPSG:4326", timezone="UTC",
        provenance={"qualification": "original NOAA bytes; synthetic recipe context; transport only", "day_index": day})
    forcing.write(tmp_path / "original.npz")
    assert MaterializedForcing.read(tmp_path / "original.npz").fingerprint == forcing.fingerprint
    write_netcdf(forcing, tmp_path / "original.nc")
    with h5netcdf.File(tmp_path / "original.nc") as file:
        np.testing.assert_array_equal(file.variables["precipitation"][:], values.astype(np.float64))
        np.testing.assert_array_equal(file.variables["latitude"][:], lat)
        np.testing.assert_array_equal(file.variables["longitude"][:], lon)
        np.testing.assert_array_equal(file.variables["time_bounds_ticks"][:, 1], ends)
    assert read_netcdf(tmp_path / "original.nc").fingerprint == forcing.fingerprint
    np.testing.assert_array_equal(rainyday_day(forcing).rainrate, values)
    item = pystac.Item.from_dict(stac_item(forcing, tmp_path / "original.npz", netcdf_path=tmp_path / "original.nc"))
    assert item.properties["stochastics:sources"] == forcing.metadata["source_fingerprints"]


def test_installed_package_qualification_runs():
    """The wheel job's materialized qualification passes from the checkout too."""
    import importlib.util
    from pathlib import Path
    pytest.importorskip("h5netcdf")
    pytest.importorskip("pystac")
    script = Path(__file__).resolve().parents[2] / "verification" / "python" / "qualify_materialized.py"
    spec = importlib.util.spec_from_file_location("qualify_materialized", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    receipt = module.run()
    assert receipt["dense_payload_bytes"] == 8 * 1024 * 1024
