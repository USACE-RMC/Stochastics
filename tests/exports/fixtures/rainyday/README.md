# RainyDay2 archive fixtures

- `input.npz`: the AORC-shaped input. `counts` (int16, 48 stamps from `first_stamp` on a 10 by 12
  grid, with fill counts), `latitude` and `longitude` (binary64, one 120th of a degree apart),
  `window` (latitude start and stop, longitude start and stop of the exported window) and
  `absent_chunk` (the precipitation chunk the source reports absent). `tests/exports/test_rainyday.py`
  turns it into a 1980 store in a chunk cache with the synthetic-store helpers of
  `tests/gridded/conftest.py`.
- `slam-plugin-acb2edd/`: the two daily files that the slam-plugin's `zarr_to_daily_netcdf`
  (USACE cloud-compute slam-plugin, commit acb2edd) wrote from the same input, staged as a Zarr
  directory store, for 1980-05-01 and 1980-05-02.
- `evidence.json`: the record of `reference_run.py`: package and library versions, the reference
  writer's files, the comparison with this package's archive, and what RainyDay2's
  `createfilelist`, `rainprop_setup`, `find_indices`, `findsubbox` and `readnetcdf` returned on it at
  HydroclimateExtremesGroup/RainyDay commits 90d88d0 and 1b6397a.
- `reference_run.py`: the script that produced `slam-plugin-acb2edd/` and `evidence.json`.

## Reproducing the evidence

1. Write the input as a Zarr directory store `<work>/refin/bucket/1980.zarr` (every object of the
   synthetic store except `absent_chunk`, each at its store-relative key) and the archive of this
   package as `<work>/ours/AORC.19800501.nc` and `AORC.19800502.nc` with
   `export_rainyday_archive(cache, grid, ["1980-05-01", "1980-05-02"], <work>/ours, "AORC")`, the cache
   and grid built as in `_cache_from_fixture` of the tests.
2. Build a throwaway image with the reference writer's pinned environment:

   ```dockerfile
   FROM python:3.12-slim
   RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
   RUN python -m pip install --no-cache-dir "numpy==1.26.*" "pandas==2.2.*" "scipy==1.15.*" "xarray==2024.11.*" \
       "netCDF4==1.6.*" "numba==0.61.*" "rasterio==1.4.*" "fiona==1.10.*" "shapely==2.0.*" pyproj \
       "geopandas==1.1.3" "zarr>=2.16,<3" "fsspec>=2024.10.0" "dask[array]>=2024.11,<2025" matplotlib
   ```

3. Run, with the work directory, this directory and the read-only checkouts mounted:

   ```
   python -I /scripts/reference_run.py --work /work --input /scripts/input.npz \
       --slam /refs/slam/src/plugin.py --slam-commit acb2edd \
       --rainyday 90d88d0=/refs/rd90/Source/RainyDay_utilities_Py3/RainyDay_functions.py \
       --rainyday 1b6397a=/refs/rdhead/Source/RainyDay_utilities_Py3/RainyDay_functions.py
   ```

The public RainyDay2 repository named in older documents (`danielbwright/RainyDay2`) no longer
resolves; HydroclimateExtremesGroup/RainyDay is its current home.
