"""Run the SLAM-SIGSIM stage scripts on the synthetic fixture and record their outputs as the reference.

This script runs inside the throwaway container that ``README.md`` describes, never in the test suite. It
drives the four stage scripts of SLAM-SIGSIM (``1.PP2WAP.py``, ``2.AMC.py``, ``3.LMC.py``, ``4.CLMPV.py``)
the way the slam-plugin actions ``pp2wap``, ``amc``, ``lmc`` and ``clmpv`` do (one PP2WAP and one AMC run
per year, the in-domain gap fill before PP2WAP and LMC, the all-missing-year drop, the needed-day staging,
the LMC block loop and merge, the CLMPV grid reference and its in-basin fill), calling the plugin's own
helpers for every step that is not storage plumbing. The plugin module is imported with its cloud-compute
SDK imports stubbed, since no storage is used.

Usage (inside the container)::

    python run_slam_reference.py <slam sub_python dir> <slam-plugin src dir> <work dir> <output dir>

The outputs are ``slam_reference.npz`` (arrays) and ``slam_reference.json`` (digests, geometries,
attributes and the library versions of the run).
"""

from __future__ import annotations

import glob
import hashlib
import importlib.metadata
import json
import math
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import slam_fixture as fixture  # noqa: E402

PRECIPITATION_VARIABLE = "APCP_surface"
OUTPUT_FORMAT = "AORC.fixture.0000"
OUTPUT_KEY = "AORC.fixture.0000.24hr"
AM_KEY = "annual"
DURATION = 24
CLMPV_RUNS = (
    ("mean", "SIM", ("2", "4")),
    ("mean", "SIG", ("0.05", "0.25")),
    ("median", "SIM", ("3",)),
)


def _stub_sdk() -> None:
    """Register empty cloud-compute SDK modules so the plugin module imports without them."""
    package = types.ModuleType("cc")
    manager = types.ModuleType("cc.plugin_manager")
    manager.PluginManager = object
    manager.DataSourceOpInput = object
    store = types.ModuleType("cc.datastore_s3")
    store.S3DataStore = object
    sys.modules.update({"cc": package, "cc.plugin_manager": manager, "cc.datastore_s3": store})


def _digest(array: np.ndarray) -> str:
    """Return the SHA-256 of an array's little-endian C-order bytes, with its dtype and shape."""
    value = np.ascontiguousarray(array)
    value = value.astype(value.dtype.newbyteorder("<"))
    text = f"{value.dtype.str}{value.shape}".encode()
    return hashlib.sha256(text + value.tobytes()).hexdigest()


def _run(command: list[str], cwd: Path) -> None:
    """Run one stage script and fail loudly on a non-zero exit."""
    completed = subprocess.run(command, cwd=cwd)
    if completed.returncode != 0:
        raise RuntimeError(f"{command[1]} failed with return code {completed.returncode}")


def write_precipitation(directory: Path) -> list[Path]:
    """Write the fixture record as daily ``AORC.YYYYMMDD.nc`` files, as the aorc_to_daily_nc action does."""
    import xarray as xr

    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for year in fixture.YEARS:
        for index, day in enumerate(fixture.days(year)):
            values = fixture.daily_precipitation(year, index)
            time = fixture.stamps(year)[index * 24 : (index + 1) * 24]
            dataset = xr.Dataset(
                {PRECIPITATION_VARIABLE: (("time", "latitude", "longitude"), values)},
                coords={"time": time, "latitude": fixture.LATITUDE, "longitude": fixture.LONGITUDE},
            )
            path = directory / f"AORC.{str(day).replace('-', '')}.nc"
            dataset.to_netcdf(path, encoding={PRECIPITATION_VARIABLE: {"zlib": True, "complevel": 4}})
            written.append(path)
    return written


def _copy_shapefile(source: Path, destination: Path) -> None:
    """Copy the watershed shapefile sidecars the plugin stages (``WS.shp``, ``.shx``, ``.dbf``, ``.prj``)."""
    for extension in ("shp", "shx", "dbf", "prj"):
        shutil.copy2(source / f"WS.{extension}", destination / f"WS.{extension}")


def main(slam: Path, plugin_source: Path, work: Path, output: Path) -> None:
    """Run the four stages and write the reference files."""
    import dask
    import xarray as xr

    # The driver's own reads (the merge of the LMC blocks and the recording) run on dask's synchronous
    # scheduler, which only orders work, so a threaded HDF5 read cannot stall the run; the stage scripts run
    # in their own processes with dask's defaults, as the plugin runs them.
    dask.config.set(scheduler="synchronous")
    _stub_sdk()
    sys.path.insert(0, str(plugin_source))
    import plugin

    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    output.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    record: dict[str, object] = {"fixture_digest": fixture.record_digest()}

    precipitation = work / "precipitation"
    write_precipitation(precipitation)

    # geojson_to_shp
    shapefile = work / "watershed"
    geojson = work / "watershed.geojson"
    geojson.write_text(json.dumps(fixture.WATERSHED), encoding="utf-8")
    plugin.geojson_to_shapefile(str(geojson), str(shapefile / "WS.shp"), target_crs="EPSG:4326")

    # pp2wap: one year at a time, the in-domain gap fill first.
    wap = work / "wap"
    wap.mkdir()
    for year in fixture.YEARS:
        stage = work / "pp2wap"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        _copy_shapefile(shapefile, stage)
        for path in sorted(precipitation.glob(f"AORC.{year}*.nc")):
            shutil.copy2(path, stage / path.name)
        record[f"pp2wap_filled_files_{year}"] = plugin._fill_indomain_nan_gaps(str(stage), PRECIPITATION_VARIABLE,
                                                                               "AORC.*.nc")
        _run([sys.executable, str(slam / "1.PP2WAP.py"), PRECIPITATION_VARIABLE, "longitude", "latitude", "24",
              OUTPUT_FORMAT], stage)
        with xr.open_dataset(next(stage.glob("WS.*.PP2WAP.nc"))) as mask:
            arrays[f"pp2wap_mask_{year}"] = mask["basin"].values
            arrays[f"pp2wap_mask_latitude_{year}"] = mask["latitude"].values
            arrays[f"pp2wap_mask_longitude_{year}"] = mask["longitude"].values
        days = []
        for path in sorted(stage.glob("WAP.*.nc4")):
            with xr.open_dataset(path) as day:
                days.append(day["WAP"].values)
            shutil.copy2(path, wap / path.name)
        values = np.concatenate(days)
        record[f"pp2wap_wap_digest_{year}"] = _digest(values)
        record[f"pp2wap_wap_dtype_{year}"] = values.dtype.str
        arrays[f"pp2wap_wap_day0_{year}"] = days[0]

    # amc: one year at a time; Maximum is renamed Maxima as the plugin does.
    annual_maxima = work / "annual-maxima"
    annual_maxima.mkdir()
    for year in fixture.YEARS:
        stage = work / "amc"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        for path in sorted(wap.glob(f"WAP.{year}*.nc4")):
            shutil.copy2(path, stage / path.name)
        _run([sys.executable, str(slam / "2.AMC.py"), str(DURATION), str(year), "0101", "1231", AM_KEY, OUTPUT_KEY],
             stage)
        for path in stage.glob("*Maximum*.nc4"):
            renamed = path.with_name(path.name.replace("Maximum", "Maxima"))
            path.rename(renamed)
            shutil.copy2(renamed, annual_maxima / renamed.name)
            with xr.open_dataset(renamed, decode_times=False) as maxima:
                for name in ("WAP", "WAM_start", "WAM_end", "file_days"):
                    arrays[f"amc_{name}_{year}"] = maxima[name].values

    # lmc: drop all-missing years, stage the needed days, fill the gaps, run every block and merge.
    lmc = work / "lmc"
    lmc.mkdir()
    for path in sorted(annual_maxima.glob("*Maxima.*.nc4")):
        shutil.copy2(path, lmc / path.name)
    dropped = []
    for path in sorted(lmc.glob("*Maxima.*.nc4")):
        with xr.open_dataset(path) as maxima:
            values = maxima["WAP"].values
            years = [int(y) for y in np.atleast_1d(maxima["year"].values)]
        if np.all(~np.isfinite(values)):
            path.unlink()
            dropped.extend(years)
    record["lmc_dropped_years"] = dropped
    needed = set()
    for path in sorted(lmc.glob("*Maxima.*.nc4")):
        with xr.open_dataset(path) as maxima:
            starts = maxima["WAM_start"].values.astype("datetime64[ns]").ravel()
            ends = maxima["WAM_end"].values.astype("datetime64[ns]").ravel()
        for start, end in zip(starts, ends):
            if np.isnat(start) or np.isnat(end):
                continue
            day = start.astype("datetime64[D]")
            while day <= end.astype("datetime64[D]"):
                needed.add(f"AORC.{str(day).replace('-', '')}.nc")
                day = day + np.timedelta64(1, "D")
    record["lmc_needed_days"] = sorted(needed)
    for name in sorted(needed):
        shutil.copy2(precipitation / name, lmc / name)
    record["lmc_filled_files"] = plugin._fill_indomain_nan_gaps(str(lmc), PRECIPITATION_VARIABLE, "AORC.*.nc")
    _copy_shapefile(shapefile, lmc)
    maxima_glob = str(lmc / "*Maxima.*.nc4")
    with xr.open_mfdataset(glob.glob(maxima_glob)) as maxima:
        columns = np.unique(np.where(maxima["WAP"].values > 0)[2])
    blocks = max(1, math.ceil(columns.size / 15))
    record["lmc_blocks"] = blocks
    for block in range(blocks):
        _run([sys.executable, str(slam / "3.LMC.py"), str(block), str(DURATION), "latitude", "longitude",
              PRECIPITATION_VARIABLE, "AORC.", ".nc", OUTPUT_KEY], lmc)
    with xr.open_mfdataset(glob.glob(maxima_glob)) as maxima:
        for method in ("mean", "median"):
            pieces = sorted(glob.glob(str(lmc / f"LMCol.*.{method}.nc")))
            with xr.open_mfdataset(pieces) as moments:
                moments.reindex(longitude=maxima.longitude).to_netcdf(lmc / f"LMs.{OUTPUT_KEY}.{method}.nc")
    for method in ("mean", "median"):
        with xr.open_dataset(lmc / f"LMs.{OUTPUT_KEY}.{method}.nc") as moments:
            for name in ("l1", "lcv", "l3", "l4"):
                arrays[f"lmc_{method}_{name}"] = moments[name].values
    with xr.open_dataset(lmc / f"WSAM.{OUTPUT_KEY}.nc") as wsam:
        arrays["lmc_wsam_precipitation"] = wsam["precrate"].values
        arrays["lmc_wsam_hours"] = wsam["hours"].values
        arrays["lmc_wsam_latitude"] = wsam["latitude"].values
        arrays["lmc_wsam_longitude"] = wsam["longitude"].values
    with xr.open_dataset(lmc / "WS.0000.AORC.fixture.LMC.chunk0.nc") as mask:
        arrays["lmc_mask"] = mask["basin"].values

    # clmpv: one directory per run, the grid reference built and filled as the plugin does.
    for composite, mode, values in CLMPV_RUNS:
        label = f"clmpv_{composite}_{mode}"
        stage = work / label
        stage.mkdir()
        for path in lmc.glob("LMs.*.nc"):
            if path.name.endswith(f".{composite}.nc"):
                shutil.copy2(path, stage / path.name)
        shutil.copy2(lmc / f"WSAM.{OUTPUT_KEY}.nc", stage / f"WSAM.{OUTPUT_KEY}.nc")
        _copy_shapefile(shapefile, stage)
        first = sorted(precipitation.glob("*"))[0]
        with xr.open_dataset(first) as reference:
            reference.rename({PRECIPITATION_VARIABLE: "precrate"}).to_netcdf(stage / "ref.precip.nc")
        record[f"{label}_reference_filled"] = plugin._fill_ref_nan_in_basin(str(stage / "ref.precip.nc"), "precrate",
                                                                           str(stage / "WS.shp"))
        (stage / "values.txt").write_text("\n".join(values), encoding="utf-8")
        _run([sys.executable, str(slam / "4.CLMPV.py"), "0000", str(DURATION), composite, "AORC", "fixture", mode,
              str(stage / "values.txt")], stage)
        key = f"AORC.fixture.0000.{DURATION}hr.annual.{composite}"
        with xr.open_dataset(stage / f"CLMPVResult.{key}.nc") as result:
            for name in ("l1", "lcv", "l3", "l4", "l1pval", "lcvpval", "l3pval", "l4pval", "pval_sum"):
                arrays[f"{label}_{name}"] = result[name].values
        bootstrap = np.load(stage / f"LmomsTest.{key}.npy")
        record[f"{label}_bootstrap_digest"] = _digest(bootstrap)
        arrays[f"{label}_bootstrap_head"] = bootstrap[:, :20]
        with xr.open_dataset(stage / "WS.0000.AORC.fixture.CLMPV.nc") as mask:
            arrays[f"{label}_mask"] = mask["basin"].values
        if mode == "SIG":
            with xr.open_dataset(stage / f"TestResult.{key}.nc") as result:
                for name in ("l1pass", "lCVpass", "l3pass", "l4pass", "PassFlag", "PF_contig", "pass_count"):
                    arrays[f"{label}_{name}"] = result[name].values
        domains = {}
        for value in values:
            domains[value] = _domain(stage / f"TD.{key}.{mode}.{value}.shp")
            if mode == "SIM":
                with xr.open_dataset(stage / f"AnchorPoints.{key}.SIM.{value}.nc") as anchors:
                    arrays[f"{label}_{value}_anchor_pvals"] = anchors["anchor_pvals"].values
                    arrays[f"{label}_{value}_anchor_order"] = anchors["anchor_order"].values
        record[f"{label}_domains"] = domains

    _grid_steps(geojson, arrays, record)
    record["versions"] = _versions()
    np.savez_compressed(output / "slam_reference.npz", **arrays)
    (output / "slam_reference.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _grid_steps(geojson: Path, arrays: dict[str, np.ndarray], record: dict[str, object]) -> None:
    """Record aorc_to_daily_nc's clip and resample on the first fixture day, with the action's own expressions."""
    import geopandas as gpd
    import xarray as xr

    buffer_deg = 1.0
    resample_km = 40
    frame = gpd.read_file(geojson).to_crs(4326)
    minx, miny, maxx, maxy = frame.total_bounds
    minx, miny, maxx, maxy = minx - buffer_deg, miny - buffer_deg, maxx + buffer_deg, maxy + buffer_deg
    lats, lons = fixture.LATITUDE, fixture.LONGITUDE
    lat_idx = np.where((lats >= miny) & (lats <= maxy))[0]
    lon_idx = np.where((lons >= minx) & (lons <= maxx))[0]
    record["search_window"] = [int(lat_idx.min()), int(lat_idx.max()) + 1, int(lon_idx.min()), int(lon_idx.max()) + 1]
    day = xr.DataArray(fixture.daily_precipitation(fixture.YEARS[0], 0), dims=("time", "latitude", "longitude"),
                       coords={"time": fixture.stamps(fixture.YEARS[0])[:24], "latitude": lats, "longitude": lons})
    sub = day.isel(latitude=slice(int(lat_idx.min()), int(lat_idx.max()) + 1),
                   longitude=slice(int(lon_idx.min()), int(lon_idx.max()) + 1))
    native_deg = float(np.abs(np.diff(sub["latitude"].values)).mean())
    factor = max(1, int(round(float(resample_km) / (native_deg * 111.32))))
    record["coarsening_factor"] = factor
    for agg in ("mean", "sum", "max"):
        coarse = getattr(sub.coarsen(latitude=factor, longitude=factor, boundary="trim"), agg)()
        arrays[f"coarsen_{agg}"] = coarse.values
        arrays[f"coarsen_{agg}_latitude"] = coarse["latitude"].values
        arrays[f"coarsen_{agg}_longitude"] = coarse["longitude"].values


def _domain(path: Path) -> dict[str, object] | None:
    """Return one transposition-domain shapefile's geometry (WKT, every digit) and attributes."""
    import geopandas as gpd
    import shapely

    if not path.exists():
        return None
    frame = gpd.read_file(path)
    geometry = frame.geometry.iloc[0]
    attributes = {name: (value.item() if hasattr(value, "item") else value)
                  for name, value in frame.drop(columns="geometry").iloc[0].items()}
    return {"wkt": shapely.to_wkt(geometry, rounding_precision=-1), "attributes": attributes,
            "crs": frame.crs.to_string() if frame.crs else None}


def _versions() -> dict[str, str]:
    """Return the versions of the libraries the stages use."""
    import pyproj
    import rasterio
    import shapely

    names = ("numpy", "scipy", "pandas", "xarray", "dask", "numba", "netCDF4", "rasterio", "fiona", "shapely",
             "pyproj", "geopandas", "lmoments3", "statsmodels", "affine")
    versions = {name: importlib.metadata.version(name) for name in names}
    versions.update({"gdal": rasterio.__gdal_version__, "proj": pyproj.proj_version_str,
                     "geos": shapely.geos_version_string, "python": sys.version.split()[0]})
    return versions


if __name__ == "__main__":
    main(*(Path(argument) for argument in sys.argv[1:5]))
