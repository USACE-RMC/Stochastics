# Catalog, geometry and preparation qualification

Use the package's catalog validation before preparing a simulation. A valid binary
file proves its content identity and integrity; it does not establish that storms
represent a basin's climate or that supplied exposure and occurrence rates are
scientifically appropriate. Preserve original validity masks: a cell with observed
zero rainfall is different from a cell with missing observations.

## Inspect and restore a preparation

`stochastics.transposition.prepared.read_prepared_manifest(path)` reads metadata
without decoding the cached numerical payloads. It rejects duplicate ZIP member
names (including aliases after NumPy removes `.npy`), an absent/unreadable manifest, and incompatible contract or algorithm
identifiers. It does **not** verify payload integrity. For execution, use
`load_prepared_bundle(path, catalog, watershed, region, sub_basin_masks)` with the
actual selected catalog and geometry; this checks the binding, member list, array
digests and restoration contracts. Malformed array records raise `ValueError`.
Rebuild explicitly after a refusal; do not silently reuse a stale cache.

The full loader materializes its arrays in memory. Metadata-only inspection does
not impose a universal byte budget on a full restoration. Select an appropriately
sized preparation for the available memory. This revision changes no file version,
sampling stream, estimator, seed, valid cache bytes or numeric tolerance.

## Reproduce the bounded checks

Install the development extras and the test-only readers in
`verification/python/requirements-geometry-readers.txt`. With the pinned local Numerics
package and .NET runtime installed, run:

```sh
python -m pytest tests/geometry tests/catalog tests/transposition tests/gridded/test_original_aorc_windows.py tests/gridded/test_independent_manifest.py tests/exports/test_independent_stac.py
```

The retained original NOAA objects under `tests/fixtures/aorc/bounded-2015` total
99,433 bytes. Their provenance file names the public HTTPS objects, retrieval
times and SHA-256 digests. Fixed windows from June 18–20, 2015 cover dry and wet
data. Tests compare decoded values, catalog payloads using a separate `struct`
reader, rolling sums using scalar/rational arithmetic, exact placement depths,
uniform placement coverage, and saved preparation restoration. No gaps are filled.
The dry window cannot resolve two depth strata: the expected refusal is checked,
and the one-stratum design is selected explicitly. Supplied exposure is a test
parameter, not an estimate from the six-day source chunk.

Analytic rectangles with holes, triangles and circular lenses anchor the geometry
tests. Shapely/GEOS independently checks the package's own polygon clipping.
GEOS is shared with the SLAM domain operations and cannot independently validate
those same operations. DuckDB reads event manifests written by PyArrow; h5netcdf
reads NetCDF written by netCDF4, checking values, units, calendar and timestamps.
The latter readers share the HDF5 storage backend. PySTAC parses generated discovery
documents; parsing alone does not certify a forcing contract or run a HEC model.

## Scope and remaining obligations

The original HEC producer references remain pinned in
`tests/exports/fixtures/hms/README.md`, `tests/exports/fixtures/dss/README.md`, and
`tests/exports/fixtures/rainyday/README.md`. They provide format/producer comparisons,
not independent routed-model acceptance. SLAM parity retains its source commits,
MIT notices, synthetic inputs and explicit corrected/compatible modes in
`tests/domain/reference/README.md` and the domain reference.

Materialized-forcing contract completion and HEC consumer/ownership decisions
remain separate prerequisites. Amazon object-storage authentication/emulator tests qualify their
declared local endpoint only; they do not establish paid-cloud scale. Short AORC
windows do not qualify complete-year catalogs, domain representativeness, uncertainty
coverage or basin predictive skill. Windows and Linux receipts and package-install
checks must be recorded separately at each accepted source snapshot.
