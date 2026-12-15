# Materialized forcing

Use a materialized artifact when the consumer needs forcing arrays and will not
apply a recipe kernel. It contains one variable for one routed event, or one
complete gathered chain group. It does not draw events, resample, fill missing
values, convert physical units, shift clocks or modify existing recipes.

Install the base package and .NET/Numerics runtime as described in the installation
guide. Add `hydrostochastics[netcdf]` for NetCDF; the standalone archive needs NumPy.

<!-- snippet: skip needs a study's recipe and prepared storm patterns -->
```python
from stochastics.apply.materialized import rainfall_event
from stochastics.contracts.materialized import MaterializedForcing
from stochastics.exports.materialized import write_netcdf

# recipe and prepared are the original, already-decided Mode 2 recipe and
# PreparedStormPatterns used to generate it. No new sampler is called here.
forcing = rainfall_event(recipe, 0, prepared, max_bytes=64 * 1024 * 1024)
forcing.write("event-0-precipitation.npz")
restored = MaterializedForcing.read("event-0-precipitation.npz", recipe=recipe)
assert restored.fingerprint == forcing.fingerprint
write_netcdf(restored, "event-0-precipitation.nc")
```

The archive and NetCDF writers refuse existing destination files. Preserve the
archive as the immutable source; filenames and ZIP metadata are not its semantic
identity. `values` and `time_bounds` cannot be made writable. `metadata` returns
an independent copy. `validate_recipe` checks the recipe, original event row,
grid and original recipe unit-table hashes without regenerating any decisions.
It also checks every original side-table content hash and, for a chain group,
the combined event-row content hash. A manifest fingerprint alone does not bind
those realized decisions.

## Choose an adapter

| Adapter | Original input | Output and constraints |
|---|---|---|
| `rainfall_event` | Prepared storm patterns | Mode 2 incremental rain, original units and window |
| `volume_event` | Prepared hydrographs | Primary flow, existing scaling mode |
| `sst_event` | Original catalog and prepared kernels | Existing placement/multiplier kernel, explicit sub-basin unit mapping and depth-unit declaration |
| `secondary_event` | Copula patterns or seasonal record plus series | Existing scale/gather kernel; seasonal record fingerprint is required |
| `chain_group` | Original `RecordSeries` | One named variable and complete group, original indices; explicit unit IDs must match record column IDs |
| `temperature_event` | Original temperature blocks and kernels | Daily Kelvin, original block dates and actual day count; no padding or event-date shift |

SST and temperature require an explicit forcing-unit table in kernel sub-basin
order. When the recipe embeds a unit table, its identity must match. A holder
whose recipe predates embedded units must supply the mapping explicitly; the
artifact records both the recipe table hash and field table hash, plus the kernel
binding fingerprint. Secondary sources likewise retain their own unit table.
This declaration is not an independently derived geospatial mapping.

Every adapter refuses model-held random slots and skipped events. The adapters
do not emit initial conditions, reservoir state or uncertainty interpretation.
Separate variables remain separate artifacts tied to the same recipe/event.
For chain groups the first event identifies the artifact and provenance lists all
member events and a hash of composed source indices. Do not treat yearly rows of
a continuous horizon as independently routed events.

## Time, geography and exports

Intervals use exact int64 .NET ticks in the proleptic Gregorian calendar. Their
ordering and gaps are preserved. Temperature uses the source daily block clock;
rainfall/flow use the recipe event clock. These are intentionally distinguishable.
Mode 2 rainfall follows the period-ending frame: value `k` of a prepared
storm grid is the depth over the step ending `k` steps after the event start, so its
bounds are `[start + (k - 1)Δt, start + kΔt]`, and value 0 (the start instant, always
dry) labels the step before the start. A storm-transposition event writes the storm's
first step at value `antecedent_offset_steps`, bounded
`[start + offset·Δt, start + (offset + 1)Δt]`, the interval a model routes at its
index `offset + 1`.
The clock is `unspecified` unless explicitly declared UTC; no browser/local-time
conversion occurs. A chain retains its record's UTC or local basis.

The generic `bind_forcing` API accepts already materialized finite float64 arrays,
original source hashes, explicit units and interval bounds. Unit-time layout is
`(unit, time)`; geographic layout is `(time, latitude, longitude)` with EPSG:4326
and strictly monotone axes. Geographic arrays may name all covered forcing units;
their spatial axes are the latitude/longitude coordinates. Missing values and
unsupported units are refused. It does not certify that caller-supplied values
were produced by a particular scientific model.

`write_netcdf` retains exact arrays and tick bounds beside time coordinates and
canonical metadata; `read_netcdf` checks both representations. Arbitrary HEC-HMS
NetCDF consumer conformance is not claimed. `rainyday_day` connects to the existing
`write_rainyday_day` interface only for an exact hourly UTC day with end stamps
00–23, ascending square geographic axes and lossless float32 values. Otherwise it
refuses; users must not interpolate or silently coerce inputs to bypass admission.

`stac_item` requires an explicitly UTC artifact, reads each supplied archive and
NetCDF to verify identical content, and records file multihash checksums alongside
the materialized content hash. Assets from different directories are refused.
Save the JSON beside its assets: hrefs are sibling
filenames. Unit-time artifacts without supplied geographic coordinates have null
STAC geometry; no location is guessed from unit names.

## Limits and verification

The default payload budget is 256 MiB. Adapters check dense-array bytes before
allocation; archive readers check total uncompressed member bytes before reading.
NetCDF readers bound the file size and complete decoded profile, validate every
variable's fixed dtype/dimensions and semantic attributes before reading arrays,
and refuse packing, masking or scale/offset attributes. Unit IDs use bounded
UTF-8 character arrays rather than variable-length strings.
These are payload limits, not a total-process RSS guarantee. Runtime/compiler
caches and pre-existing holder arrays are outside the budget. Process one event
at a time for large recipes. No cloud-scale throughput acceptance follows.

Tests cover literal arithmetic, exact replay of existing kernels, malformed
archives, altered member/metadata identities, time/unit/coordinate order,
immutable ownership and budget refusal. Pinned h5netcdf and PySTAC readers are
listed in `verification/python/requirements-materialized.txt`. h5netcdf is an
independent Python reader but shares the HDF5 backend with netCDF4. PySTAC parsing
is not an external consumer run or scientific validation. Original NOAA AORC
transport checks preserve source bytes/hashes; synthetic recipe context remains
explicit. Broader recipe, HEC, ownership and scientific qualifications remain
separate from this format contract.

See the [technical reference](../reference/materialized-forcing.md).
