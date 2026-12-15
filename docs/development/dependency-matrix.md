# Dependency matrix

`stochastics` requires NumPy, SciPy, numba and `pynumerics` (RMC.Numerics through pythonnet, on the .NET 10
runtime), and groups everything else into optional extras. Importing a module never starts .NET
(`tests/test_import_starts_no_dotnet.py` imports every module with pythonnet and `clr` refused; .NET starts at the first call into RMC.Numerics); a module that needs an extra loads it when the feature is first used and names the
extra in its `ImportError`. This page records which extra brings which library and the versions the gates ran
with on both platforms.

## RMC.Numerics: pynumerics

The package pins `pynumerics==2.3.0`, the RMC.Numerics 2.3.0 Python package: the one `Numerics.dll` it bundles,
the CoreCLR loader and the typed wrappers. Its `NUMERICS_SHA256` names the bundled assembly, and `tests/numerics`
asserts the loaded assembly is exactly those bytes. It installs from PyPI with the package, in the
Docker image as well. `PYNUMERICS_DLL_DIR` points the loader at another directory holding `Numerics.dll`.

## Extras

| Extra | Packages | What needs it | Linux | Windows |
|---|---|---|---|---|
| none (required) | numpy, scipy, numba, pynumerics (with the .NET 10 runtime installed beside Python) | every kernel | yes | yes |
| `gridded` | zstandard, pyarrow, psutil, pyproj | the AORC data plane (`stochastics.gridded`: fetch, decode, the FFT scan, candidates, products, basin scans), the command line, and compressed (version 3.0) catalog blobs (`stochastics.catalog.blob`, codecs `zstd-u16` and `zstd-f32`) | yes | yes |
| `catalogs` | hecdss, pyproj | the stormhub DSS reader (`stochastics.catalog.readers`); GeoJSON, GeoPackage and WKB polygons need neither | yes; the `hecdss` native library on Linux is to be verified before the DSS export ships | yes |
| `geo` | rasterio, rioxarray, xarray, shapely, pyogrio | the stormhub-compatible mirror (`stochastics.gridded.mirror`: masks, warps, centroids), with GDAL through the rasterio wheels | yes | yes |
| `domain` | rasterio, shapely, pyproj | the SLAM transposition domains (`stochastics.domain`): GDAL rasterize and vectorize through the rasterio wheels, GEOS smoothing, EPSG:6933 areas | yes | yes |
| `frequency` | pyarrow, shapely, pyproj, openpyxl | the precipitation-frequency data plane's table artifacts, equal-area projections, HUC-2 regions and the BestFit XLSX reader | yes | yes |
| `plots` | matplotlib | figures; the storm thumbnails of `stochastics.exports.thumbnails` (the STAC writer itself needs no extra) | yes | yes |
| `netcdf` | netCDF4 | the RainyDay2 rainfall archive (`stochastics.exports.rainyday`), written and read through the netCDF-C and HDF5 libraries bundled in the netCDF4 wheels | yes | yes |
| `test` | pytest, numpydoc, hypothesis, duckdb, h5netcdf, pystac, arch | the test suite and the docstring gate; duckdb, h5netcdf and pystac are the independent readers of the Parquet, netCDF and STAC exports, and arch the independent bootstrap | yes | yes |
| `bench` | pytest, pytest-benchmark | the micro-benchmarks under `benchmarks/` (`pytest benchmarks --benchmark-only`) | yes | yes |
| `docs` | mkdocs, mkdocs-material, pymdown-extensions, mkdocstrings, ruff | this site; `pymdownx.arithmatex` marks the mathematics, which MathJax (an exact version loaded by the page, `mkdocs.yml`) typesets | yes | yes |

Reading a credentialed AORC mirror (`stochastics.gridded.s3`, `stochastics gridded fetch --source s3`) needs no
extra: requests are signed with AWS Signature Version 4 from the standard library's `hmac` and `hashlib`, so
there is no `s3` extra and no botocore. Credentials come from the `AORC_S3_*` variables or a cloud-compute
`AORC` profile's `AORC_AWS_*` variables; an instance or task role is used by passing a credential provider
(a callable returning `S3Credentials`, which may wrap botocore when the caller has it).

The Linux gate (`docker/Dockerfile`, `python:3.11-slim`) and the CI test matrix (`.github/workflows/ci.yml`,
Ubuntu and Windows, CPython 3.11 to 3.14) install `.[gridded,catalogs,domain,frequency,geo,netcdf,plots,test]`, every
extra a test module imports, so the domain, RainyDay archive, thumbnail and stormhub-mirror tests run on both
platforms. The CI `package` job builds the wheel and the source distribution and installs the wheel into a clean
environment on both platforms (`scripts/check_installed_package.py`).

## Tested versions

The Windows column is a development environment; the Linux column is the Docker image's resolution of the
same extras on the same day.

| Package | Windows x64 (CPython 3.14.3) | Linux x86-64 (CPython 3.11, Docker) | Extra |
|---|---|---|---|
| numpy | 2.5.4 | 2.4.6 | required |
| scipy | 1.18.1 | 1.17.1 | required |
| zstandard | 0.25.0 | 0.25.0 | gridded |
| pyarrow | 26.0.0 | 26.0.0 | gridded, frequency |
| psutil | 7.2.2 | 7.2.2 | gridded |
| pyproj | 3.8.0 | 3.7.2 | gridded, catalogs, frequency |
| hecdss | 0.1.33 | 0.1.33 | catalogs |
| netCDF4 (netCDF-C 4.10.1, HDF5 2.2.0 bundled) | 1.7.5 | 1.7.5 | netcdf |
| shapely | 2.2.0 | 2.2.0 | frequency, geo |
| openpyxl | 3.1.5 | 3.1.5 | frequency |
| rasterio | 1.5.2 | 1.4.4 | domain, geo |
| xarray | 2026.9.0 | 2026.9.0 | geo |
| rioxarray | 0.23.0 | 0.19.0 | geo |
| pyogrio | 0.13.0 | 0.13.0 | geo |
| pandas (through xarray) | 3.0.6 | 3.1.0 | geo |
| matplotlib | not installed | 3.11.2 | plots |
| pytest | 9.1.1 | 9.1.1 | test |
| numpydoc | 1.11.0 | 1.11.0 | test |
| hypothesis | 6.170.0 | 6.170.0 | test |
| mkdocs | 1.6.1 | not installed | docs |
| mkdocs-material | 9.7.7 | not installed | docs |
| mkdocstrings-python | 2.0.9 | not installed | docs |
| ruff | 0.17.1 | not installed | docs |
| pythonnet | 3.1.0, through pynumerics | through pynumerics | required |

The table above is historical development evidence. The declared floors are qualified separately
with Python 3.11 on Windows and Ubuntu; `verification/python/requirements-floors.txt` pins
the direct packages used in that configuration. Floors are not a promise of bitwise equality
between every possible combination of transitive geospatial or numerical libraries.

The floors file is written from `pyproject.toml` by `scripts/release/min_constraints.py`, which pins every lower
bound of the core dependencies and the named extras, and refuses a dependency that has no lower bound;
`tests/test_release_scripts.py` fails when the committed file no longer matches the declared bounds:

```
python scripts/release/min_constraints.py --output verification/python/requirements-floors.txt
python -m pip install -c verification/python/requirements-floors.txt -e ".[gridded,catalogs,domain,frequency,geo,netcdf,plots,test]"
```

The supported floor changes are SciPy 1.11.2 (avoid the yanked 1.11.0), psutil 5.9.5
(Python 3.11 Windows wheel), Rasterio 1.4.4 (the coordinate/polygon regression contract),
Shapely 2.1.2 (the qualified geometry environment), pyogrio 0.7.2 (GeoPandas compatibility),
netCDF4 1.7.3 (avoid yanked binaries and an HDF5 collision after importing h5py 3.10 on Linux), pytest 8.1.1 (pytest-benchmark compatibility) and
pymdown-extensions 10.2 (Material compatibility), Ruff 0.17.1 (the existing pytest import-or-skip layout), and
numpydoc 1.9 (1.8 reads a summary verb that ends in "s", such as "Decompress" or "Assess", as third person).



Run the feature selections with `-p no:benchmark`; run `benchmarks/` separately with
pytest-benchmark enabled. Its plugin also processes failed ordinary tests, so combining the
benchmark plugin with the ordinary suite can obscure the original exception. Keep explicit
PROJ-version, off-platform bitwise, external-data and network skips in the receipts.

## Reproducibility across library releases

Pinned values that pass through `exp`, `log`, `pow`, `acos` or `cos` are bit for bit on Windows and within a few
ulps under glibc, which rounds some arguments differently in the last place. The FFT placement
scores and the scan products reproduce bit for bit only under the NumPy and SciPy releases that wrote them (FFT
round-off decides exact ties; see the [forcing scans guide](../guides/forcing-scans.md#reproducibility)), and each
scan checkpoint records the Python, NumPy, SciPy, pyarrow and stochastics versions that computed it.

## FFT reproducibility across SciPy releases

The FFT placement scores in `stochastics.gridded.placement` reproduce a reference
implementation that ran with Python 3.12, NumPy 2.4.6, and SciPy 1.15.2. To learn
whether newer releases change any result bits, the reference operation sequence ran in
both environments on identical saved inputs:

- 24 fields on a 748 by 465 grid, every value an exact multiple of 2^-27 mm (the
  `legacy-float32` accumulation unit), with dry areas and a uniform plateau;
- a 56 by 128 binary kernel and an FFT size of 810 by 600;
- the kernel spectrum `conj(rfft2(kernel, s))`, a batched `rfft2` of the fields, the
  in-place spectrum product, `irfft2`, the crop to the placement shape, and division by
  the kernel cell count, with three worker threads;
- the best placement of each field on the masked surface, taking the first maximum in
  row-major order.

| Quantity | Value |
|---|---|
| Environment A | legacy: Python 3.12.10, NumPy 2.4.6, SciPy 1.15.2 |
| Environment B | cp314: Python 3.14.3, NumPy 2.5.3, SciPy 1.18.1 |
| Surface values compared | 5,621,616 |
| Bit-identical fraction | 0.581819 |
| Largest absolute difference (mm) | 1.7053025658242404e-13 |
| Largest relative difference | 7.9275931283782e-16 |
| Best placements that agree | 24 of 24 |
| One batch of 24 equals 24 single-field runs (A, B) | yes, yes |
| Three worker threads equal one (A, B) | yes, yes |

Verdict: not bit-identical. 2,350,852 surface values differ; best placements agree in 24 of 24 fields.

Surface values agree to the largest relative difference shown, and best placements agree where the table says so. Records that must match published results bit for bit need an explicit comparison rule for rows whose best placement depends on an exact tie.
