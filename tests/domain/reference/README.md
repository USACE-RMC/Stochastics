# SLAM reference outputs

`slam_reference.npz` and `slam_reference.json` are the outputs of SLAM-SIGSIM's own stage scripts on the
synthetic fixture of `tests/domain/slam_fixture.py`. `tests/domain/test_slam_parity.py` asserts that
`stochastics.domain`, run with `compatibility="slam-compatible"`, reproduces them: bit for bit except the last
digits of the sample L-moments, which the package computes with RMC.Numerics (the tolerances and their
reasons are in that test and in `docs/reference/domain.md`). The bootstrap digests in the JSON file are of
SLAM's own L-moment values and are therefore kept as a record, not compared.

## Sources

| Source | Commit | Licence |
|---|---|---|
| SLAM-SIGSIM (`https://github.com/blfitzgerald/SLAM-SIGSIM`), `sub_python/` | `1a55b2a2ec92b2dc492f69627312617bf1f9d85b` | MIT, Copyright (c) 2026 Benjamin FitzGerald |
| slam-plugin (`USACE-Cloud-Compute/slam-plugin`), `src/plugin.py` | `acb2eddc79e6f9eeb7765d0675ec3ffabf27fb8e` | MIT, Copyright (c) 2026 USACE Cloud Compute |

slam-plugin declares SLAM-SIGSIM as the submodule `lib/slam-sigsim` but commits no gitlink for it, so it
pins no commit; its image build clones the submodule's `main` branch. That branch held one commit,
`1a55b2a`, when the reference was made, and that is the commit the scripts ran from.

## How the reference was made

`Dockerfile` builds the throwaway image: `python:3.12-slim` with slam-plugin's library pins (its
`requirements.txt`, less the storage and SDK packages the stages never import) and the system `libexpat1`
that the GDAL bundled in the rasterio wheels needs. `run_slam_reference.py` runs inside it with the fixture
directory, the SLAM-SIGSIM `sub_python` directory and the slam-plugin `src` directory mounted read-only:

```
docker build -t slam-reference tests/domain/reference
docker run --rm \
  -v <checkout>/tests/domain:/fixture:ro \
  -v <SLAM-SIGSIM>/sub_python:/slam:ro \
  -v <slam-plugin>/src:/plugin:ro \
  -v <output>:/out \
  slam-reference python /fixture/reference/run_slam_reference.py /slam /plugin /tmp/work /out
```

The driver writes the fixture as daily `AORC.YYYYMMDD.nc` files (as slam-plugin's `aorc_to_daily_nc`
writes them), converts the GeoJSON watershed with the plugin's `geojson_to_shapefile`, and then runs the
four scripts as the plugin's `pp2wap`, `amc`, `lmc` and `clmpv` actions do, calling the plugin's own
helpers for the gap fills; only the object-store transfers are left out. CLMPV runs three times: the mean
composite in SIM mode (sizes 2 and 4) and in SIG mode (levels 0.05 and 0.25), and the median composite in
SIM mode (size 3). It also records the plugin's clip and resample of the first fixture day (buffer 1
degree, resample to 40 km). Rerunning the image reproduces both files value for value.

## Contents

`slam_reference.npz` holds the arrays SLAM wrote: the PP2WAP masks and the first day of each year's
watershed averages, every year's annual maxima, windows and `file_days` (as SLAM stores them: float64
nanoseconds and `YYYYMMDD` numbers), the LMC masks, L-moment fields and `WSAM` storms, and for each CLMPV
run its mask, p-values, the first 20 bootstrap trials, the SIM anchor picks or the SIG test arrays, and the
resampled day. `slam_reference.json` holds SHA-256 digests of the arrays too large to keep (each year's
full watershed averages and each run's full bootstrap; the digest covers the dtype, the shape and the
little-endian bytes), the fixture's digest, the counts the plugin logs, the domain outlines as WKT with
every digit and their shapefile attributes, and the library versions of the run:

| Library | Version |
|---|---|
| Python | 3.12.15 |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| pandas | 2.2.3 |
| xarray | 2024.11.0 |
| dask | 2024.12.1 |
| numba | 0.61.2 |
| netCDF4 | 1.6.5 |
| rasterio (GDAL) | 1.4.4 (3.10.3) |
| shapely (GEOS) | 2.0.7 (3.11.4) |
| pyproj (PROJ) | 3.8.0 (9.8.1) |
| geopandas | 1.1.3 |
| lmoments3 | 1.0.8 |
| statsmodels | 0.14.6 |
