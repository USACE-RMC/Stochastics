# Testing

The suite runs from a checkout with every extra installed. A default run reads no
network, starts no container and needs no data beyond the repository; it skips only the opt-ins below, tests held to
one platform, and nothing else.

## The test environment

```sh
python -m pip install -e ".[gridded,catalogs,domain,frequency,geo,netcdf,plots,test,docs]"
pytest -q -rs
```

The Linux image (`docker/Dockerfile`) installs the same set.

## Opt-ins

Each is off by default and named in the skip reason of the tests it gates.

- `STOCHASTICS_NETWORK_TESTS=1`: live reads of the public AORC archive and the NOAA Atlas 14 service.
- `STOCHASTICS_S3_EMULATOR=1`: credentialed mirror reads against moto's server in Docker (image `motoserver/moto:5.0.28`,
  or `STOCHASTICS_S3_EMULATOR_IMAGE`; `STOCHASTICS_S3_EMULATOR_HOST` when the tests run inside a container).

Each runs with one command, for example on Windows:

```powershell
$env:STOCHASTICS_S3_EMULATOR = "1"; pytest -q -rs tests/gridded/test_s3_emulator.py
```

## Platform-only tests

Some tests hold on one platform only: POSIX file modes, Windows file locking and sharing, and the bit-for-bit pins
recorded on the export platform (Windows) or under the GDAL and PROJ builds that recorded them. Elsewhere they skip
with a reason that says so.

## The skip allow-list

`tests/test_skip_reasons.py` reads every skip in the suite and fails on a reason outside its allow-list, and on an
opt-in this page does not name. A new skip is either one of the kinds above, added to the list with its kind, or a
test to fix. Tests that read data built on one machine (study catalogs, caches, published case-study records) live
with the studies that build that data, not here; this suite keeps fixture-scale versions of their checks.
