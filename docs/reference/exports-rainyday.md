# stochastics.exports.rainyday

The RainyDay2 rainfall archive (`stochastics.forcing.rainyday-netcdf` 1.0, Section 11.2 of the
[data contracts](../contracts.md)): one NetCDF-4 file of hourly AORC rainfall per calendar day, which
RainyDay2 reads to build its storm catalogs. The module only formats; it samples nothing.

## Writing an archive

From the AORC data plane, over the grid window of a scan geometry:

<!-- snippet: skip reads the AORC archive over the network -->
```python
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.scan_geometry import read_geometry
from stochastics.exports.rainyday import export_rainyday_archive, rainyday_configuration

cache = ChunkCache("aorc-cache")
geometry = read_geometry("watershed.geometry")
written = export_rainyday_archive(cache, geometry, ["2019-07-01", "2019-07-02"], "rainyday-archive", "AORC")
configuration = rainyday_configuration("rainyday-archive", "AORC")
# {"RAINPATH": "rainyday-archive/AORC.*.nc",
#  "VARIABLES": {"rainname": "rainrate", "latname": "latitude", "longname": "longitude"}}
```

The cache must hold every chunk the window needs at the requested stamps (fetch them first, as for a
scan); reads never use the network. A stamp no store holds is written as the fill value -9999.0 at
every cell and listed in `WrittenDay.unseen_stamps`; a day without any stamp is refused.

From caller arrays, build one `DailyRainfall` per day (binary32 rates in mm h-1, 24 stamps on an
ascending latitude-longitude grid) and pass them to `write_rainyday_archive`. `rainrate_from_counts`
turns AORC int16 counts into those rates under the `legacy-float32` decode convention.

## File layout

| Item | Value |
|---|---|
| File | `<directory>/<prefix>.<YYYYMMDD>.nc`, NetCDF-4 (HDF5) |
| Dimensions | `time` (24), `latitude`, `longitude` |
| `time` | binary64, `units = "minutes since 1970-01-01 00:00:00"`, `calendar = "proleptic_gregorian"`; stamps 00 through 23 of the day |
| `latitude`, `longitude` | binary64 AORC coordinates over the grid window, ascending; `units` `degrees_north`, `degrees_east` |
| `rainrate` | binary32 `(time, latitude, longitude)`, `units = "mm h-1"`, `_FillValue = -9999.0`; chunks of one stamp, zlib level 4 with the byte shuffle by default |

An AORC stamp holds the rainfall of the hour that ends there, so its depth in mm is its mean rate in
mm h-1; the values are the decoded counts bit for bit. The file prefix may not hold a run of digits that
RainyDay2's file-name date pattern would read as the date.

## Determinism

The file records no creation or modification time: two writes of the same input give identical bytes
under the same netCDF4, netCDF-C and HDF5 libraries (the netCDF library writes its own version and the
HDF5 version into the hidden `_NCProperties` attribute, so a library upgrade can change the bytes but
never the values). Compression changes the bytes, never the values.

## Conformance

`tests/exports/fixtures/rainyday/` holds the evidence and the script that produced it:

- RainyDay2's `createfilelist`, `rainprop_setup`, `find_indices`, `findsubbox` and `readnetcdf` (its
  netCDF4 and xarray read paths), loaded verbatim from the HydroclimateExtremesGroup/RainyDay
  repository at commits 90d88d0 and 1b6397a, accept a two-day archive written by this module and read
  every value and stamp back bit for bit.
- The slam-plugin's `zarr_to_daily_netcdf` (commit acb2edd), the daily AORC NetCDF writer of the
  cloud-compute ecosystem, run on the same counts, writes the same dimensions, bitwise-equal
  coordinates and the same stamps. Its files follow its own layout, not this contract: the variable
  `APCP_surface` in binary64 with the store-declared decode, NaN as fill, `units = "kg/m^2"` and time
  in seconds. Every value of this module's archive is the binary32 conversion of the corresponding
  value there, and the missing cells coincide.

::: stochastics.exports.rainyday
