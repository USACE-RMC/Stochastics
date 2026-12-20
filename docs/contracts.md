# Stochastics Data Contracts, Version 1.0

> `stochastics` owns these contracts together with their readers and writers. Sections 16 to 18, the watershed artifacts, are not part of
> this package.
>
> **Format identifiers.** Every contract name written into files, the Parquet key-value metadata key, the manifest
> and cache file names and the default cache directory are named `stochastics.*`.

Status: normative. Version 1.0, frozen 2026-09-12; the change log (Section 22) lists
the text revisions since then.

`stochastics` implements these contracts in four areas: the forcing data plane in
`stochastics.gridded` and `stochastics.catalog` (Sections 1 to 11), the frequency-curve
results in `stochastics.results` (Section 12), the precipitation-frequency artifacts and
records in `stochastics.frequency` (Sections 14, 15, 19 to 21 and
25 to 27), and storm transposition in `stochastics.transposition` and
`stochastics.sampling` (Sections 23, 24, 28 and 43); the event recipe and the routed responses are implemented
in `stochastics.recipe` and `stochastics.responses` (Sections 30 and 31), with the volume-frequency, secondary-source
and chain recipe columns of Section 34. The export adapters of Section 11
and the HEC-HMS text files of Section 35 are written by `stochastics.exports`, the forced-storms record
(Section 36) by `stochastics.gridded.assemble`, the isopercentile normalization record (Section 37) by
`stochastics.normalization`, the transposition-domain file (Section 38) by `stochastics.domain`, and the
arrival-rate calibration record (Section 39) by `stochastics.transposition.rate`. Section 13 is a retired
number, and Sections 16 to 18 are not part of this package.

These contracts define the artifacts those areas read or write, except the fixed-basin
forcing artifacts, which have [their own page](basin-forcing-contracts.md). They are
the durable interface: analysis workflows, future .NET readers, and third-party tools
build against this document, never against package internals.

---

## 0. Scope, versioning, and encoding rules

- Each contract has an identifier `stochastics.<area>.<name>` and a version
  `MAJOR.MINOR`. Every artifact embeds both. The historical area is
  `forcing`; the `results` area (Section 12), the `frequency` area
  (Sections 14, 15, 19 and 20) follow the same rules.
- The package is `stochastics` (distribution `hydrostochastics`). Section 29 lists the planned contracts.
  Within a contract version an identifier, metadata key, file name and cache directory name never change.
- A reader MUST reject an artifact whose MAJOR it does not implement, and MUST
  ignore unknown fields within a known MAJOR. A MINOR increment only adds
  optional fields or optional artifacts.
- The key words MUST, MUST NOT, SHOULD, and MAY follow RFC 2119.
- Binary data is little-endian. Text is UTF-8 without a byte-order mark, with
  LF line endings.
- JSON integers are JSON integers. JSON binary64 values are written as the
  shortest decimal string that parses back to the identical IEEE 754 value
  (Python `repr(float)`).
- Canonical JSON, which Sections 4.1, 6, 7.3, 9.6, 14.2, 16.2, 17, and 18 hash and Sections 7.3, 9.1, and 18 write, is the UTF-8 encoding of JSON
  text written under these rules, the text that Python's
  `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)`
  produces:
    - Object keys are sorted by Unicode code point (equivalently, by the bytes of
      their UTF-8 encoding).
    - No whitespace appears between tokens or before or after the value.
    - Non-ASCII characters are written unescaped. Strings escape only the
      quotation mark (`\"`), the reverse solidus (`\\`), and U+0000 through
      U+001F, as `\b`, `\t`, `\n`, `\f`, or `\r` where such an escape exists and
      otherwise as `\u00xx` with lowercase hexadecimal digits.
    - Integers are JSON integers, and binary64 values follow the shortest
      round-trip rule above.
    - NaN and infinities are forbidden.
- Timestamps are naive UTC, and JSON timestamps use `YYYY-MM-DDTHH:MM:SS`.
  Values mirrored from a source are the exception and carry a trailing `Z`: HTTP
  `Last-Modified` values (Sections 3.3 and 3.4) are written
  `YYYY-MM-DDTHH:MM:SSZ`, and stormhub-compatible item datetimes (Section 11.1)
  use `%Y-%m-%dT%H:%M:%SZ`. Hourly CSV columns use `YYYY-MM-DDTHH` where a
  contract says so.
- Artifacts carry no wall-clock timestamps, host names, or user names: rerunning
  a producer on identical inputs, with the same producer version and the same
  versions of the libraries that encode its files, MUST reproduce identical bytes.
  Text artifacts the producer formats itself (the CSV twins and the Section 8 scan
  products) are byte-identical across encoding-library versions; binary encodings
  such as Parquet record their writer's version and are byte-identical only within
  it.

### 0.1 Fixed hash constants

Six strings open the hash streams of identifiers and fingerprints. Files and caches hold those hashes, so the values
never change under a released contract version:

| Constant | Value | Opens |
|---|---|---|
| `CATALOG_CONTENT_SALT` | `stochastics.storm-catalog.v1` | the catalog content fingerprint (Section 9.3) |
| `CATALOG_RAINFALL_SALT` | `stochastics.storm-catalog.rainfall.v1` | the catalog rainfall fingerprint (Section 9.3) |
| `STRATIFICATION_SALT` | `stochastics.enumerated-depth-stratification.v1` | the stratification fingerprint (Section 23) |
| `EVENT_ID_CONTEXT` | `stochastics.event.v1` | the event identifier (Section 10) |
| `SCAN_ID_CONTRACT` | `stochastics.forcing.scan-checkpoint` | the scan identifier's `contract` member (Section 6) |
| `STATS_ID_CONTRACT` | `stochastics.forcing.stats-checkpoint` | the statistics run identity's `contract` member (Section 7) |

## 1. Source dataset: NOAA AORC v1.1, 1 km (informative)

- One Zarr v2 store per calendar year at
  `https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com/<YYYY>.zarr`
  (`s3://noaa-nws-aorc-v1-1-1km/<YYYY>.zarr`), anonymous, consolidated metadata
  in `.zmetadata`, chunk keys separated by `.`.
- `APCP_surface`: dimensions `(time, latitude, longitude)`, chunks
  `(144, 128, 256)`, dtype `<i2`, C order, zstd compression,
  `_FillValue = missing_value = -32767`,
  `scale_factor = 0.10000000149011612` (the binary32 value of 0.1),
  units `kg/m^2` (equivalently mm). Consumers of the fixed count decoder
  MUST reject conflicting units, scale, offset, fill count, or axis dimensions
  instead of applying the decoder to an incompatible store.
- `time`: binary64 seconds since 1970-01-01, proleptic Gregorian, one stamp per
  hour. `latitude` and `longitude`: binary64, ascending. Coordinate values are
  used verbatim; they are not an exact 1/120 degree lattice.
- The value at stamp `tau` is the precipitation accumulated over the hour
  `(tau - 1 h, tau]`.
- Verified 2026-09-12: stores 1979 (from 1979-02-01T00) through 2025 exist, and
  every time axis is gap-free and on whole hours. Stamp 2024-06-18T00 is present
  with every value missing.

AORC 2025 declares the -32767 missing count in `_FillValue` while its Zarr
`fill_value` is null. Both this encoding and the historical numeric Zarr fill
are supported; conflicting declarations are rejected.

## 2. Conventions registry

### 2.1 Decode conventions (`decode`)

For a stored count `k` that is not `-32767`:

| Token | Per-stamp value `v(k)` in mm | Integer accumulation unit | Physical value of an integer sum `S` |
|---|---|---|---|
| `legacy-float32` | the binary32 value nearest to `k * 0.10000000149011612` (product exact in binary64, then rounded to binary32, ties to even) | `2^-27` mm, stored as int64: `u(k) = v(k) * 2^27` is an exact integer for every int16 `k` | `S * 2^-27` mm, exact in binary64 while `abs(S) < 2^53` |
| `store-declared` | `k * 0.10000000149011612`, exact in binary64 | the count `k`, stored as int32 | `S * 0.10000000149011612` mm (binary64 product) |
| `exact-decimal` | `k / 10` | the count `k`, stored as int32 | `S / 10` mm (binary64 correctly rounded quotient) |

- `legacy-float32` reproduces xarray decoding followed by a float32 cast, the
  arithmetic of the published scan products that Section 8 describes. It is the
  default for scan products (Section 8) and for candidate-table selection
  columns (Section 5).
- A `legacy-float32` sum `S` may be carried in any exact integer representation.
  The `stochastics.gridded` modules keep two int32 running sums, of the counts
  `k` and of the residuals `r(k) = u(k) - 13421773 * k`, and
  `S = 13421773 * sum(k) + sum(r)`.
- `store-declared` reproduces stormhub 0.5.0 decoding, whose binary64 sums of
  these values are exact. It is REQUIRED for stormhub statistics mirrors
  (Section 7) and stormhub-compatible catalog blocks (Section 9.5).
- A missing count (`-32767`) contributes zero to every sum and is counted under
  Section 2.3. Values are never interpolated.

### 2.2 Window convention

A `D`-hour window with start `S` (a whole hour) covers the stamps
`S + 1 h, ..., S + D h`, written `(S, S + D h]`. Window sums are per-cell sums
over those stamps in the decode convention's integer unit.

### 2.3 Missing-data accounting

- A stamp is `unseen` when no store in the cache snapshot (Section 3.4) holds it.
- For a seen stamp, `n_nan` is the number of valid domain cells (Section 4) that
  hold the fill value.
- A stamp is `missing` when it is unseen or `n_nan` is at least the valid-cell
  count; it is `partial` when `0 < n_nan <` the valid-cell count.
- A window's `n_missing_stamps` and `n_partial_stamps` count its `D` stamps.
- Calendar-year counts attribute stamp `tau` to the year of `tau - 1 h`, over
  the stamps the year's windows read.

### 2.4 Units

Millimeters internally. Inches are `mm * 0.03937007874015748` (binary64
product; the stormhub constant).

### 2.5 Grid and index conventions

- A domain grid is the contiguous index window
  `[i0, i0 + H) x [j0, j0 + W)` of the AORC latitude and longitude arrays.
  Row `r` is latitude index `i0 + r` (row 0 is the southernmost row) and column
  `c` is longitude index `j0 + c`: a row-0-bottom, row-major convention.
- A kernel of shape `(h, w)` at placement `(r, c)` covers rows `r .. r + h - 1`
  and columns `c .. c + w - 1`; the placement names the kernel window's
  south-west cell.
- Index grids use `origin_x = lon[j0] - dx / 2`,
  `origin_y = lat[i0] - dy / 2`, the resolutions `dx`, `dy` of Section 4.2, and
  the CRS token `EPSG:4326`.

### 2.6 Kernel conventions (`kernel`)

- `stormhub-binary`: GDAL all-touched rasterization of the watershed polygon on
  the domain grid, cropped to its bounding window; weight 1 per touched cell;
  mean = sum / `|J|`; a placement is valid when every kernel cell is a valid
  domain cell.
- `area-fraction`: exact area fractions on the domain grid by the archive's own
  rasterizer arithmetic (`stochastics.geometry.rasterize._rasterize(..., cell_local=False)`:
  Sutherland-Hodgman clipping, cells closed at `min + size`, shoelace sums on the index
  coordinates, weight = area / cell area, the total the sequential sum of the clipped areas),
  computed in grid index coordinates: longitude `x` and latitude
  `y` map to `(x - origin_x) / dx` and `(y - origin_y) / dy` with the origin and
  resolutions of Section 2.5, so every cell is a unit square with integer corners.
  The map leaves area fractions unchanged and gives a cell that lies wholly inside a
  polygon a weight of exactly 1, which the cover rule's tolerance requires;
  fractions computed from longitude and latitude directly carry rounding errors
  near `1e-8`. A producer MUST reject a geometry in which a watershed weight or a
  restricted domain weight lies within `1e-10` of 1 without equaling 1. The kernel
  is the fraction grid cropped to its bounding window; mean = `sum(w * x) / sum(w)`;
  a placement is valid under the per-cell cover rule
  `w_shed <= w_dom + 1e-12` against the domain's fractional mask after erosion by
  the valid-cell grid.
  The name is historical: the convention was first defined by the reference
  `PolygonRasterizer`, which now takes cell-local areas (each clipped cell's shoelace
  sum relative to its lower-left corner, as `stochastics.geometry.rasterize` does), so
  its fractions differ from these by up to about `1e-11` of a cell on boundary cells.
  The convention is defined by the arithmetic above, so fingerprints
  and cached scan geometry recorded under it stay valid.

### 2.7 Placement lattices (`lattice`)

- `full`: every placement.
- `stride-4`: placements whose row and column indices are both multiples of 4
  (stormhub 0.5.0 `Transpose.valid_shifts`).

## 3. Chunk cache (`stochastics.forcing.chunk-cache` 1.0)

### 3.1 Root

`STOCHASTICS_CACHE_DIR` when set to a non-empty value; otherwise
`%LOCALAPPDATA%\stochastics\cache` on Windows and `$XDG_CACHE_HOME/stochastics`
(`~/.cache/stochastics` when `XDG_CACHE_HOME` is unset or empty) elsewhere. The AORC
dataset directory is `<root>/aorc-v1.1-1km/`.

### 3.2 Layout

```
<root>/aorc-v1.1-1km/
  stores.json                          store availability snapshot (3.4)
  <YYYY>.zarr/
    .zmetadata  .zgroup  .zattrs       verbatim store metadata objects
    time/.zarray  time/.zattrs  time/<k>
    latitude/...  longitude/...        verbatim coordinate objects, always complete
    APCP_surface/.zarray  APCP_surface/.zattrs
    APCP_surface/<t>.<y>.<x>           verbatim compressed chunks (only those fetched)
    .stochastics-manifest.json         object manifest (3.3)
```

- Object files MUST be byte-identical to the source objects.
- The tree is a valid partial Zarr v2 store. Generic Zarr readers treat an
  unfetched chunk as fill, so consumers MUST consult the manifest before trusting
  any region.

### 3.3 Object manifest

```json
{
  "contract": "stochastics.forcing.chunk-cache",
  "version": "1.0",
  "source": "https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com/1980.zarr",
  "objects": {
    "APCP_surface/28.0.0": {
      "size": 804,
      "etag": "\"bb5a682c428833ccd0cb5a2a7f7e502f\"",
      "last_modified": "2025-02-13T19:47:32Z",
      "sha256": "<64 lowercase hex>"
    }
  },
  "absent": ["APCP_surface/61.0.3"]
}
```

- `objects` keys are store-relative, `/`-separated. `absent` lists chunk keys the
  source answered with HTTP 404 and the error code `NoSuchKey`; by Zarr v2 semantics
  an absent chunk is entirely fill. Any other 404 (`NoSuchBucket`, a 404 without an
  error document, a root that does not serve the stores) is an error, never an
  absence: it is raised at once, without retry, and nothing is recorded absent. The
  anonymous and the credentialed object-storage sources apply the same rule.
- Before replacing an object, the cache durably writes a per-key `.pending` pin
  with its SHA-256. It then writes the bytes to a writer-unique
  `<key>.<token>.partial`, flushes, and atomically renames. A conflicting writer
  fails before replacing the bytes, and a stale reader refuses a pin that differs
  from its manifest. `flush` atomically publishes a merged manifest and removes
  committed pins. After an interrupted fetch, identical bytes can be retried;
  different bytes require eviction or an explicit administrative replacement.
  A per-store process lock serializes these changes, including manifest merges.
- A cached object is reusable when its size equals the manifest size; a verifying
  read also compares SHA-256.

### 3.4 Store availability snapshot

```json
{
  "contract": "stochastics.forcing.chunk-cache",
  "version": "1.0",
  "stores": {
    "1979": {"zmetadata_sha256": "<hex>", "etag": "\"...\"", "last_modified": "2023-12-15T01:04:32Z"},
    "2026": null
  }
}
```

- `null` records a probed store that did not exist: its `.zmetadata` answered HTTP 404
  with the error code `NoSuchKey` (Section 3.3).
- Scans read the snapshot entries for the years containing their requested stamps.
  A store absent when the snapshot was taken stays absent for scans of that year
  until an explicit refresh rewrites its entry. Snapshot writes merge disjoint
  years under a process lock.

### 3.5 Inputs fingerprint

A producer that reads the cache records `inputs_fingerprint`: the SHA-256 (lower
hex) of the UTF-8 lines `<year> <key> <sha256>` for every store object it read,
plus `<year> <key> absent` for every absent chunk it read as fill, each distinct
line once, sorted ascending and joined with LF.

### 3.6 Budget report

Before fetching, a fetcher MUST report: stores involved, chunk objects already
cached, chunk objects to fetch, bytes known from listings, bytes estimated,
bytes on disk under the root, and free disk space.

Explicit administrative cache replacement or eviction requires stopping readers
and constructing new cache instances afterward. A running scan consumes a pinned
snapshot; it does not follow administrative source changes. Normal acquisition
refuses changed bytes for an existing key.

## 4. Scan geometry (`stochastics.forcing.scan-geometry` 1.0)

### 4.1 Artifact

A directory `<name>.geometry/` holding `geometry.json` and `arrays.npz`.

`geometry.json`:

| Field | Meaning |
|---|---|
| `contract`, `version` | identifiers |
| `grid` | `lat_index0`, `lon_index0`, `rows`, `columns`, `lat_first`, `lon_first`, `resolution_x`, `resolution_y`, `crs` (`EPSG:4326`) |
| `domain`, `watershed` | source file name and SHA-256 of the source file bytes |
| `probe` | store year, first and last stamp (inclusive), stamp count |
| `kernels.stormhub-binary` | `row0`, `col0`, `rows`, `columns`, `cell_count`, `home_row`, `home_col`, `valid_full`, `valid_stride4` |
| `kernels.area-fraction` | `row0`, `col0`, `rows`, `columns`, `weight_sum`, `home_row`, `home_col`, `valid_full` |
| `watershed_centroid` | `lon`, `lat`: centroid of the watershed polygon |
| `arrays_sha256` | SHA-256 of `arrays.npz` |
| `fingerprint` | SHA-256 over the canonical JSON (Section 0) of every other field |

`domain` and `watershed` are objects with members `name` (the file name) and
`sha256`; `probe` has members `year`, `first_stamp`, `last_stamp` (both
`YYYY-MM-DDTHH:MM:SS`), and `stamp_count`; `watershed_centroid` has members `lon`
and `lat`. Each placement grid has the shape `(rows - h + 1, columns - w + 1)` of its
kernel `(h, w)`, and each kernel's home is a valid placement.

`arrays.npz`: `valid_cells` (bool, `rows x columns`), `kernel_stormhub_binary`
(bool), `kernel_area_fraction` (float64), `valid_stormhub_binary_full`,
`valid_stormhub_binary_stride4`, `valid_area_fraction_full` (bool placement
grids of each kernel's own placement shape).

`arrays.npz` is an uncompressed ZIP archive whose members are `.npy` files (format
version 1.0, no pickled objects) named `<array>.npy` in the order listed, each dated
1980-01-01T00:00:00 with host system 3 and permissions 0644, so `arrays_sha256` is
reproducible on every platform. `geometry.json` is written with sorted keys,
two-space indentation, and a final LF; only the fingerprint is computed over
canonical JSON.

The two kernels can have different bounding windows. Each kernel's placements
and home position refer to its own window.

### 4.2 Construction (normative for `stormhub-binary`)

The domain and watershed are GeoJSON files, each holding exactly one Polygon or
MultiPolygon feature in WGS 84 longitude and latitude.

1. Probe: store 1980, stamps 1980-05-01T00 through 1980-05-04T00 inclusive
   (73 stamps), latitude and longitude label-sliced (inclusive) to the domain
   polygon bounds. On ascending coordinates, label slicing selects indices
   `[searchsorted(min, left), searchsorted(max, right))`; the probe stamps are the
   store's time values in the inclusive range, and an unseen stamp contributes
   nothing.
2. Clip: rioxarray `clip([domain], all_touched=True, drop=True)`.
3. Valid cells: cells whose 73-stamp sum (skip missing, minimum count 1) is
   finite.
4. Kernel: GDAL all-touched mask of the watershed on the clipped grid transform
   (`transform(recalc=True)`), cropped to its bounding window; home = the
   window's position.
5. Valid placements: correlation of the valid-cell grid with the kernel equals
   `|J|`.

Resolutions `dx`, `dy` are those of the clipped grid transform (`dx` is the
transform's `a` term and `dy` its `e` term, both positive for ascending
coordinates); the watershed centroid is the centroid of the watershed geometry in
longitude and latitude. This construction requires GDAL (the `geo`
extra).

## 5. Candidate table (`stochastics.forcing.candidates` 1.0)

Parquet `<name>.candidates.parquet` (primary) and CSV `<name>.candidates.csv`
(twin), one row per hourly window start, ascending, no duplicates. Each file is
published atomically from a unique sibling partial. The pair is not a transaction;
simultaneous writers can leave files from different generations.

| Column | Parquet type | Meaning |
|---|---|---|
| `window_start` | timestamp, millisecond unit (Parquet has no seconds unit) | `S`, always a whole hour (CSV `YYYY-MM-DDTHH`) |
| `duration_h` | int16 | `D` |
| `n_missing_stamps` | int16 | Section 2.3 |
| `n_partial_stamps` | int16 | Section 2.3 |
| `home_mean_binary_mm` | float64 | `stormhub-binary` mean at its home placement |
| `best_mean_binary_mm`, `best_row_binary`, `best_col_binary` | float64, int32, int32 | `full`-lattice maximum and placement |
| `best_mean_binary_s4_mm`, `best_row_binary_s4`, `best_col_binary_s4` | float64, int32, int32 | `stride-4` maximum and placement |
| `home_mean_fraction_mm` | float64 | `area-fraction` mean at its home placement |
| `best_mean_fraction_mm`, `best_row_fraction`, `best_col_fraction` | float64, int32, int32 | `full`-lattice maximum under the `area-fraction` kernel |
| `n_valid_binary`, `n_valid_binary_s4`, `n_valid_fraction` | int32 | placements evaluated |

- Means come from FFT cross-correlation and agree with direct weighted sums
  within `1e-10` relative, measured against the larger of the direct value's
  magnitude and 1 mm (in-run gate). The placement of a maximum is the first
  maximum in row-major order of the computed surface. Maxima and home values come
  from FFT surfaces whose last bits depend on the FFT implementation, so where
  placements tie exactly, or where consecutive windows share an exactly equal best
  value, different FFT libraries can select different placements or windows. A
  candidate table or scan product reproduces bit for bit in the numerical
  environment that produced it.
- Metadata (Parquet key-value entry `stochastics`, JSON; CSV leading
  `# key: value` lines): `contract`, `version`, `decode`, `duration_h`,
  `geometry_fingerprint`, `inputs_fingerprint`, `generator`,
  `generator_version`, `first_start`, `last_start`.
- CSV floats use shortest round-trip decimals; integers are decimal.

## 6. Scan checkpoints (`stochastics.forcing.scan-checkpoint` 1.0)

- Work directory `<work_root>/<scan_id>/`, where `work_root` defaults to
  `<cache root>/work` and `scan_id` is the lower-hex SHA-256 of the canonical JSON
  (Section 0) of an object with exactly these members: `contract`
  (`SCAN_ID_CONTRACT`, the name the contract had when the identifier was defined), `version` (`"1.0"`),
  `geometry_fingerprint` (the Section 4.1 `fingerprint`), `decode` (a Section 2.1
  token), `duration_h` (the duration in hours, a JSON integer), and `first_start` and
  `last_start` (the first and last window starts, written `YYYY-MM-DDTHH:MM:SS`).
  Changing any input selects a different directory; partial state from other inputs is
  never reused.
- Per calendar year `Y`: `years/<Y>.parquet` (candidate rows whose window starts
  fall in `Y`) and `years/<Y>.json` (row count, per-year missing and partial
  stamp counts, in-run gate errors, and the year's input entry lines in Section
  3.5 form with their fingerprint). The JSON is written last, atomically; a year
  is complete only when both files exist, and rewriting a year removes its JSON
  first. This completion rule assumes one writer per work directory and year;
  simultaneous writers can mix their individually atomic Parquet and JSON files.
- A scan's `inputs_fingerprint` is computed over the union of every completed
  year's input entry lines, so it does not depend on the order in which years
  completed or on resume history.
- A window starting in year `Y` reads no stamp before `Y`, so years are
  independent. Resume recomputes incomplete years only, and the combined table
  MUST be byte-identical whatever the resume history.
- Year checkpoints record the versions of the numerical libraries that computed
  them, and a producer MUST NOT reuse a checkpoint recorded under different
  versions, since Section 5 results depend on them.
- A producer MUST NOT reuse a complete year whose input entry lines the cache no
  longer holds: every `<year> <key> <sha256>` line must name an object that its
  store's manifest (Section 3.3) records with that SHA-256, every
  `<year> <key> absent` line must name a chunk that the manifest records absent,
  and the stores whose `.zmetadata` the year read must be exactly the present
  stores among the years containing stamps of its windows, with matching
  `zmetadata_sha256`. The checks read manifests and the snapshot, never an object,
  and a year that fails them is refused with an error that names it. `scan_id`
  does not depend on the snapshot; a changed store within that year's stamp
  range invalidates its checkpoint, while probing an unrelated archive year does not.

## 7. stormhub statistics mirror (`stochastics.forcing.stormhub-stats` 1.0)

### 7.1 Statistics table

- A CSV with header `storm_date,min,mean,max,x,y`, at most one row per candidate
  start from the period-of-record start every `check_every_n_hours` (24) through
  the end date inclusive (stormhub `generate_date_range`).
- Computed with decode `store-declared`, kernel `stormhub-binary`, and lattice
  `stride-4` on the statistics grid: the bounding window of the valid
  transposition region (the union of the kernel's footprints at the scan
  geometry's valid `stride-4` placements) clipped from the domain grid with
  GDAL's all-touched rule, with the transform that rioxarray computes from that
  window's own coordinates. The window starts on a row and a column of the
  geometry's placement lattice, so its placements are `stride-4` placements of
  the geometry. Per-window validity: a placement is valid when every kernel cell
  is a region cell with at least one seen, non-missing stamp in the window.
- Placement: the maximum exact mean; ties go to the smallest column index, then
  the smallest row index (stormhub iteration order).
- `mean` = binary64 quotient of the exact kernel-cell sum (in mm) by `|J|`;
  `min`, `max` = extreme kernel-cell window sums in mm. Exactness holds while
  every partial sum stays below `2^26` mm.
- Printed values: `round(value_mm * 0.03937007874015748, 2)` (Python `round`),
  written with Python `str()`.
- `x`, `y`: centroid (longitude, latitude) of the `stormhub-binary` kernel
  polygonized with GDAL `shapes` on the statistics grid's transform and moved
  with shapely `affinity.translate` by the placement offset times the cell size,
  written with Python `str()`.
- Windows without a valid placement are omitted and listed in the producer's
  report.
- The table is written with CRLF line endings, as stormhub writes it: a mirrored
  file is an exception to the LF rule of Section 0. A producer writes rows in
  ascending start order; a stormhub build writes them in the order its workers
  finish, which matters for ranking ties (Section 7.2).

### 7.2 Ranking mirror

- Input: statistics rows in a caller-supplied order, threshold `tau` (1.0 in),
  duration `D` (72 h), buffer `B` (24 h).
- Algorithm (stormhub 0.5.0 `StormAnalyzer.rank_and_filter_storms`): keep rows
  with `mean >= tau`; order by `mean` descending with pandas
  `sort_values(kind="quicksort")` semantics; build the hourly availability array
  over `[min start, max start + D + B]` (stormhub `6819c65`, the commit
  storm-cloud-plugin `d754419` pins; stormhub before its commit `1213bad` used
  `[min start, max start)`); walk the ordered rows, keeping an event when its
  start and `start + D + B` are both available, then blocking
  `[start, start + D + B)`.
- Output CSV header `storm_date,mean,min,max,por_rank,annual_rank`, with CRLF
  line endings.
- Ties in `mean` are ordered by the sort implementation and the input order, so
  reproducing a specific build's ranking requires that build's statistics row
  order. A ranking of a producer's own Section 7.1 table uses that table's
  ascending start order.

Three ranking profiles exist. The default `stormhub-6819c65` reproduces stormhub
`6819c65` under its pinned NumPy 1.26.4, ties included: the quicksort is NumPy
1.26's portable introsort, which that NumPy runs on a CPU without AVX-512 (NumPy
1.26 on an AVX-512 CPU, and NumPy 2 on AVX2, order ties differently). `stormhub`
uses the shorter availability array of stormhub before `1213bad` and the
installed NumPy's quicksort. `strict` uses the extended array with chronological
tie order, independent of the statistics row order. Strict catalog construction
rejects shortened events and missing values in cells observed during an event.
It preserves the same nearest-neighbor spatial sampling and decoded values.
The selected profile is recorded in the CLI report and strict blob provenance.

### 7.3 Statistics checkpoints (`stochastics.forcing.stats-checkpoint` 1.0)

- Work directory `<work_root>/<stats_id>/`, where `work_root` defaults to
  `<cache root>/work` and `stats_id` is the lower-hex SHA-256 of the canonical
  JSON (Section 0) of an object with exactly these members: `contract`
  (`STATS_ID_CONTRACT`, the name the contract had when the identity was defined), `version` (`"1.0"`),
  `algorithm_revision` (a JSON integer: 1 for the rules of Sections 7.1, 7.3,
  and 7.4 in this text revision; a producer increases it whenever a change to
  those rules could change a year file), `geometry_fingerprint` (the Section 4.1
  `fingerprint`), `store_coordinates_sha256` (the SHA-256 of every latitude
  followed by every longitude, as little-endian binary64, of the store whose
  coordinates build the statistics grid: the lowest present store year that the
  windows read), `stores` (an object with one member per store year that the
  windows read, every year from the year of the first start plus one hour
  through the year of the last start plus `duration_h` hours, named by its four
  digits, whose value is that store's `zmetadata_sha256` in the store
  availability snapshot of Section 3.4, or `"absent"` for a store that the
  snapshot records absent), `duration_h` and `check_every_h` (JSON integers),
  `first_start` and `last_start` (the first window start and the last start
  that the interval reaches, written `YYYY-MM-DDTHH:MM:SS`), and `threshold_in`
  (the hourly flag threshold of Section 7.4 as text: its shortest round-trip
  decimal, Python `repr(float)`). Changing any input selects a different
  directory; in particular, a store of the range that becomes present, or whose
  consolidated metadata changes, selects a new directory.
- A statistics run reads only the stores of `stores`. Stores that the snapshot
  lists for other years are never read, so probing them changes neither a year
  file nor the inputs fingerprint.
- Per calendar year `Y` of window starts, one file `years/<Y>.json`: canonical
  JSON followed by one LF, written to a unique `years/<Y>.json.<token>.partial` and atomically
  renamed. A year is complete exactly when `years/<Y>.json` exists; a partial
  file is never read. A running year writes nothing until all of its windows are
  scored.
- Members of a year file: `contract`, `version`, `stats_id`, `identity` (the
  object hashed into `stats_id`), and `year`; `windows`, an object of arrays of
  equal length in ascending start order: `start` (`YYYY-MM-DDTHH`), `kernel_sum`
  (the exact kernel-cell sum at the best placement, in stored counts),
  `place_row` and `place_col` (the best placement on the domain grid, Section
  2.5), and `min_cell_sum` and `max_cell_sum` (the extreme kernel-cell sums, in
  counts); `omitted`, the starts without a valid placement, ascending; `flags`, an
  object of arrays of equal length in ascending stamp order: `stamp`
  (`YYYY-MM-DDTHH`), `flagged_cells`, `max_count`, `max_row`, and `max_col`
  (Section 7.4); and `input_entries` (the Section 3.5 lines of every object the
  year read, sorted and distinct) with their `inputs_fingerprint`.
- Every value, including the identity's `threshold_in`, is an integer or text,
  so a year file does not depend on the numerical environment that computed it. The Section 7.1 printed values and
  centroids and the Section 7.4 inches and coordinates are recomputed from it by
  the rules of those sections.
- Reuse rule: a producer MUST reuse a year only when the file's `stats_id`,
  `identity`, and `year` equal the run's; its window and omitted starts together
  list each of the year's window starts exactly once; every placement is a
  placement of the statistics grid; every window satisfies
  `min_cell_sum * |J| <= kernel_sum <= max_cell_sum * |J|`; every flag names a
  stamp that a window of the year reads, a count of at least the Section 7.4
  count threshold, and a region cell; the input entries reproduce their
  fingerprint; the input entries name the `.zmetadata` of exactly the stores
  that `stores` records present, with those digests; and every input entry
  line matches the cache: a `<year> <key> <sha256>` line names an object that
  its store's manifest (Section 3.3) records with that SHA-256, and a
  `<year> <key> absent` line a chunk that the manifest records absent. The
  cache checks read manifests, never objects. A file that fails a check MUST be
  refused with an error, never skipped, recomputed silently, or mixed in.
- A window starting in year `Y` reads no stamp before `Y`, so years are
  independent. The statistics table, the Section 7.4 report, and the inputs
  fingerprint (over the union of every year's input entry lines) MUST be
  byte-identical whatever the resume history or the number of workers. A stamp
  near the end of a year is read by two years; both record its flags, which MUST
  agree, and the report lists the stamp once.

### 7.4 Implausible hourly values of a statistics run (`stochastics.forcing.hourly-flags` 1.0)

- Threshold `T`, in inches per hour, finite and positive; 10 by default. A stored
  count `k` is flagged when the binary64 value
  `(k * 0.10000000149011612) * 0.03937007874015748` is at least `T` (Sections
  2.1 and 2.4); equivalently when `k >= k_T`, the smallest positive count that
  reaches `T` (`k_T = 2540` for 10 in), or never when no 16-bit count reaches
  `T` (`k_T = 32768`). The fill value is never flagged.
- A statistics run flags the counts of every stamp that its windows read (Section
  2.2) at the region cells of the statistics grid (Section 7.1). For each stamp
  with a flagged cell it records the number of flagged cells, the largest count,
  and the first cell in row-major order, rows counted from the south, that holds
  it. Values are reported, never removed or altered: the Section 7.1 table is
  identical at every threshold.
- Report `<stem>.stats-flags.csv` beside the statistics table, where `<stem>` is
  the table's file name without its last suffix; UTF-8 with LF line endings.
  Leading `# key: value` lines in sorted key order: `check_every_h`, `contract`,
  `count_threshold` (`k_T`), `duration_h`, `first_start`, `flagged_stamps`,
  `flagged_values`, `geometry_fingerprint`, `inputs_fingerprint` (the Section
  7.1 run's), `last_start` (both as in Section 7.3), `table` (`statistics`),
  `threshold_in`, and `version`. Then the header
  `stamp,first_window_start,last_window_start,flagged_cells,max_in,max_count,max_row,max_col,max_lon,max_lat`
  and one row per flagged stamp in ascending stamp order.
- `stamp` is written `YYYY-MM-DDTHH`; `first_window_start` and
  `last_window_start` are the earliest and latest window starts `S` of the run
  with `S < stamp <= S + D`; `max_in` is the inches of `max_count` by the rule
  above; `max_row` and `max_col` are domain-grid indices (Section 2.5); `max_lon`
  and `max_lat` are the store's coordinates of that cell. Floats, including
  `threshold_in`, use the shortest round-trip decimals; integers are decimal.

## 8. Scan products for published records (`stochastics.forcing.scan-products` 1.0)

The templates in Sections 8.1 through 8.4 are normative. Scan products are UTF-8
with LF line endings and use kernel `stormhub-binary` and, by default, decode
`legacy-float32` (Section 2.1). Values in inches and centroid coordinates in
degrees are written in fixed six-decimal notation (`%.6f`), integers are
decimal, window starts (including `{dmax_start}` and the rank-1 `storm_date`)
use `YYYY-MM-DDTHH`, and `{por_start_date}` uses `YYYY-MM-DD`.

Informative examples are the Duwamish scan products of 2026-09-11,
`observed_ams_duwamish.csv`, `transposed_max_duwamish.csv`, and
`scan_crosscheck_duwamish.csv`. They use decode `legacy-float32` and will be
released with the research paper whose case study they support.

Placeholders in braces are substituted; `{D}` is the duration in hours (72 in
every published record).

### 8.1 Common block `{conventions}`

```
# conventions: stormhub 0.5.0 mirror; all-touched binary masks; window (S, S+{D}h]; missing stamps zero-filled and counted; binary watershed mean; mm->in x 0.03937007874015748
# grid: {H}x{W} cells clipped to the transposition domain; watershed kernel {h}x{w}, |J|={J} cells; valid placements: {n_full} (every shift), {n_s4} (stormhub stride-4 lattice)
# source: s3://noaa-nws-aorc-v1-1-1km (anonymous); window starts {first_start}..{last_start} hourly
```

`{first_start}` and `{last_start}` use `YYYY-MM-DDTHH`.

### 8.2 `observed_ams_<slug>.csv`

```
# observed_ams_{slug}: watershed-average {D}-h AMS at the HOME position (the lambda-calibration anchors)
# generated by {generator} (deterministic; reruns must be byte-identical)
{conventions}
# {Y0} partial year (POR starts {por_start_date}): scanned, excluded; max home {D}-h depth {m0} in
year,ams_in,peak_window_start,n_missing_stamps,n_partial_stamps
{year},{ams_in},{peak_window_start},{n_missing},{n_partial}
```

- The partial-year line appears only when the first scanned year is partial.
- Rows cover full calendar years. `ams_in` is the maximum home-placement mean
  over the year's window starts (first maximum), in inches; missing and partial
  counts are the Section 2.3 calendar-year counts.
- Rows are in ascending year order.

### 8.3 `transposed_max_<slug>.csv`

```
# transposed_max_{slug}: declustered best-placement {D}-h series P*(t) by FFT cross-correlation over every valid placement
# generated by {generator} (deterministic; reruns must be byte-identical)
{conventions}
# BA_D_MAX_STAR_IN = {dmax_in} (window {dmax_start})
rank,window_start,p_star_in,p_star_strided_in,place_row,place_col,d_row,d_col,centroid_lon,centroid_lat
```

- The pool holds windows whose `full`-lattice maximum in inches is at least
  1.0. Declustering is greedy: order by value descending, then start ascending;
  keep a window unless an already-kept window lies within `D - 1` hours of it.
- `d_row`, `d_col` are the placement minus the home position;
  `centroid_lon = lon_c + d_col * (lon[1] - lon[0])` and
  `centroid_lat = lat_c + d_row * (lat[1] - lat[0])`, where `(lon_c, lat_c)` is
  the watershed centroid.
- `BA_D_MAX_STAR_IN` is the global maximum (first occurrence); it MUST equal the
  rank-1 row.
- Rows are in rank order, the declustering visiting order.

### 8.4 `scan_crosscheck_<slug>.csv`

```
# scan_crosscheck_{slug}: stormhub identification cross-checks (see FINDINGS for interpretation)
{conventions}
check,value,detail
{check},{value},"{detail}"
```

Rows in order; a group is omitted when its inputs are absent:

| Check | Value | Detail |
|---|---|---|
| `dmax_star_in` | `%.6f` | `global hourly best-placement max, window {dmax_start}` |
| `n_declustered_peaks` | integer | `pool >= 1.0 in, declustered {D} h` |
| `stormstats_windows_matched` | integer | `of {n_rows} candidate windows (24 h stride)` |
| `stormstats_median_absdiff_in` | `%.6f` | `strided-lattice P* vs storm-stats mean (theirs rounded to 0.01)` |
| `stormstats_p95_absdiff_in` | `%.6f` | empty |
| `stormstats_max_absdiff_in` | `%.6f` | `max relative {r} over windows >= 1.0 in` (`r` as `%.6f`) |
| `rank1_stormhub_mean_in` | `%.6f` | the rank-1 `storm_date` |
| `rank1_p_star_strided_in` | `%.6f` | `same window, same lattice (expect ~equal)` |
| `rank1_p_star_full_in` | `%.6f` | `every-shift lattice at the same window` |
| `ranked{N}_match_24h` | `%.6f` | `fraction of stormhub top-{N} with a declustered peak within 24 h` |
| `ranked{N}_match_48h` | `%.6f` | empty |
| `ranked{N}_median_offset_h` | `%.6f` | empty |
| `reference_c_geom_in` | `%.6f` | caller-supplied (published record: `4-km area-fraction sweep (trinity-dallas pins)`) |

- The storm-statistics group compares `stride-4` maxima with a stormhub
  `storm-stats.csv` at matching starts; the 95th percentile uses linear
  interpolation.
- The ranking group uses a stormhub `ranked-storms.csv` top `N` (1378 in the
  published record) and the distance in hours to the nearest declustered peak.
- Two strings are copied verbatim from the published record, where they refer to
  that record's own interpretation notes and diagnostics; they carry no further
  meaning under this contract. The header's `(see FINDINGS for interpretation)` is
  part of the template, and `4-km area-fraction sweep (trinity-dallas pins)` is the
  published record's caller-supplied `reference_c_geom_in` detail.

## 9. Catalog blob (`stochastics.forcing.catalog-blob` 1.2)

### 9.1 File layout

| Offset | Size | Content |
|---|---|---|
| 0 | 8 | magic `STORMCAT` (ASCII) |
| 8 | 4 | uint32 header length `L` in bytes |
| 12 | 4 | uint32, reserved, 0 |
| 16 | `L` | header JSON (canonical JSON, Section 0), then spaces (0x20) to the next multiple of 8 |
| `P` | rest | payload: every storm block (float32, C order) in catalog order, then the optional float64 grids and the optional data-valid mask at their header offsets, without alignment padding |

`P = 16 + ceil(L / 8) * 8`. Offsets inside the header are relative to `P`. A version 3.0 blob stores each
block as a zstd frame instead (Section 9.9); the preamble, the header and the grids are unchanged.

Catalog order is ascending `storm_date`, with ties broken by ascending source
rank, the storm's rank in the build it was selected from (for a stormhub build,
its rank directory name).

### 9.2 Header JSON

| Field | Meaning |
|---|---|
| `contract`, `version` | identifiers |
| `grid` | `origin_x`, `origin_y`, `cell_width`, `cell_height`, `rows`, `columns`, `crs_token` |
| `record_years`, `duration_hours`, `time_separation_hours` | binary64 |
| `arrival_rate` | object with `value` (binary64) and `source`, one of `record_count`, `calibrated`, `user_specified` |
| `nominal_occurrence`, `climatology_adjustment` | `null` or `{"offset": <int>, "count": <int>}` (float64, row-major) |
| `storms` | array in catalog order of `{storm_date, step_hours, exposure_years, source_basin_average_depth, source_row, source_column, footprint_row, footprint_column, steps, rows, columns, block_offset}`, plus the optional `source_rank` (1.1) |
| `data_valid` | (1.1, optional) `null` or `{"offset": <int>, "count": <int>}` (float64, row-major) |
| `content_fingerprint` | lower-hex SHA-256 of Section 9.3 |
| `metadata_sha256` | (1.2) lower-hex SHA-256 of the exact UTF-8 header bytes after replacing this field's 64-character digest with 64 ASCII zeroes |
| `data_valid_sha256` | (1.2) SHA-256 of the raw little-endian float64 data-valid payload, or `null` when no mask is present |
| `provenance` | `generator`, `generator_version`, `decode`, `resample` (`stormhub-nearest` or `area-weighted`), `selection`, `inputs_fingerprint`, `geometry_fingerprint` |

- `provenance.selection` is free-form text that says how the storms were chosen.
  It is informative and lies outside the Section 9.3 content fingerprint.
- `provenance.inputs_fingerprint` and `provenance.geometry_fingerprint` are
  `null` for a catalog that was not built from a chunk cache and a scan
  geometry, for example one written from a stormhub DSS build.
- `storms[].source_rank` (integer or `null`) is the storm's rank in the build it
  was selected from.
- A reader MAY load only the top `k` storms in this order: source basin-average depth descending, with ties broken by
  catalog order. The result is the catalog that `TruncateToTop(k)` derives from
  the full catalog, with its fingerprint. Because stormhub-compatible depths are
  rounded to 0.01 in, that selection equals the `k` smallest source ranks only
  when no tie in depth straddles the cutoff.
- `data_valid` marks each catalog grid cell 1.0 when it holds data in at least
  one storm and 0.0 when it is missing in every storm: the mask that
  `stochastics.catalog.readers.read_stormhub_catalog` returns for eroding
  transposition domains. `source_rank` and `data_valid` lie outside the Section
  9.3 content fingerprint.
- `provenance.resample` is provenance that a 1.0 loader need not interpret:
  `stormhub-nearest` is specified in Section 9.5, and `area-weighted` is reserved
  for a later minor version.

### 9.3 Content fingerprint

The canonical stream of `StormCatalog.content_fingerprint`. With
`String` = int32 byte length followed by UTF-8 bytes, `OptDoubles` = one presence
byte (0 or 1) followed, when present, by int32 length and raw float64 values, and
`Floats` = int32 length followed by raw float32 values:

1. `String` `CATALOG_CONTENT_SALT` (a fixed hash constant, Section 0.1)
2. float64 `origin_x`, `origin_y`, `cell_width`, `cell_height`; int32 `rows`,
   `columns`; `String` `crs_token`
3. float64 `record_years`, `arrival_rate`; int32 source (`record_count` 0,
   `calibrated` 1, `user_specified` 2)
4. float64 `duration_hours`, `time_separation_hours`
5. `OptDoubles` nominal occurrence; `OptDoubles` climatology adjustment
6. int32 storm count; per storm: int64 date ticks (100 ns since
   0001-01-01T00:00:00); float64 `step_hours`, `exposure_years`,
   `source_basin_average_depth`; int32 `source_row`, `source_column`,
   `footprint_row`, `footprint_column`, `steps`, `rows`, `columns`; `Floats` block

For `record_count` catalogs the rate is `storm_count / record_years`, the binary64
quotient.

**Selection weights.** A catalog in memory may carry per-storm selection weights
`s_j > 0` (`StormCatalog.with_selection_weights`): storm `j` is then selected with
probability `q_j = a_j s_j / sum(a s)`, `a_j = 1 / exposure_years_j`, and every storm keeps
its date, field and exposure. The content stream of a catalog with a weight other than 1
appends, after the storms and before any `Temperature.v1` tail (Section 9.8):

7. `String` `SelectionWeights.v1`; int32 storm count; the raw little-endian float64
   normalized weights in catalog order

The tail is part of `content_fingerprint` and `precipitation_fingerprint`, never of the
rainfall fingerprint. Weights that are all equal (bitwise, after validation: any constant is
the unweighted law) are the unweighted catalog before any normalization, whatever the
exposures, and so are weights that are all exactly 1 after it; such a catalog has no tail, so
it keeps its fingerprints bit for bit. The normalization is shared bit for bit with the
reference `StormCatalog`: with `raw = sum_j (1 / Y_j) * s_j` and `factor = sum a / raw`, both
sums sequential in catalog order, weights with `|factor - 1| <= 1e-12` are kept as given and any
others become `s_j * factor`. A weight that normalizes to zero or a subnormal is refused, and so are
weights that change the selection law of a catalog whose rate is `calibrated` (weight first, then calibrate). The
weights' source text is provenance, outside the
fingerprints. A blob has no place for weights: `write_catalog_blob` refuses a weighted
catalog, and the weights are applied to a loaded catalog.

### 9.4 Loader obligations

A loader MUST check the magic and contract version, read the blocks in bulk,
build the catalog (or recompute Section 9.3 directly), and raise an error, never
a warning, when the recomputed fingerprint differs from `content_fingerprint`.
For version 1.2, a reader MUST additionally verify `metadata_sha256` and, when
a data-valid mask exists, `data_valid_sha256`. The metadata digest includes the
final content fingerprint, provenance, source ranks, offsets and mask digest.
These integrity digests do not change the scientific catalog fingerprint or
stochastic seeds. Readers continue accepting 1.0 and 1.1 artifacts; those older
versions cannot provide the added provenance and mask-integrity assurance. For
version 3.0 a loader decodes each block's frame (Section 9.9) and recomputes the
fingerprints from the decoded binary32 values.

### 9.5 stormhub-compatible content

A blob that claims `resample = "stormhub-nearest"` holds exactly what
`stochastics.catalog.readers.read_stormhub_catalog` binds from a stormhub 0.5.0 build:
decode `store-declared`; per-storm blocks from rioxarray
`reproject(SHG, resolution=4000)` with nearest-neighbor resampling of the
domain-clipped hourly fields; lower-left SHG cell indices
`floor(min cell-center coordinate / 4000)`; missing cells as 0.0; the block
ends before the first stamp without data in any output cell, because stormhub
stops writing a storm's records at its first empty grid, and a window with a
stamp absent from its store is refused; depths `float32(mm / 25.4)`; source
basin-average depth = the Section 7 `mean`; source cell = the catalog grid cell
containing the Section 7 centroid projected to EPSG:5070.

In `float32(mm / 25.4)`, `mm` is the binary32 millimeter value that the build's
DSS record stores, widened to binary64; the division by 25.4 is performed in
binary64, and the quotient is cast to binary32 (round to nearest, ties to even).
This is the arithmetic of `stochastics.catalog.readers.read_stormhub_catalog`, distinct
from the Section 2.4 multiplication by `0.03937007874015748` that stormhub
statistics (Section 7) and the scan products (Section 8) use.

The reader binds only the records whose pathname C part is `PRECIPITATION`, so a
build file that also holds temperature records (the storm-cloud `convert-to-dss`
files) reads as its precipitation; a file without such a record is refused.

Temperature (AORC `TMP_2maboveground`) uses the precipitation's sampling map
(Section 9.6) unchanged, so it transposes with its storm. The field of window
start `S` holds, at step `t` (stamp `S + (t + 1) h`) and SHG cell `(r, c)`,
`k * 0.10000000149011612` kelvin in binary64, with `k` the count of the domain
cell the map samples, and NaN where the count is the fill value, the chunk is
recorded absent, or the cell samples no domain cell. Every stamp of the window is
a step: unlike a precipitation block, the field does not end at a stamp without
data. A stormhub build's `DEG C` record cells are `float32(kelvin - 273.15)`,
with the DSS undefined value for NaN (Section 11.1). Implementation:
`stochastics.gridded.mirror.extract.TemperatureExtractor`.

### 9.6 SHG sampling map (`stochastics.forcing.shg-sampling-map` 1.0)

Nearest-neighbor resampling copies one source cell into each output cell, and
which cell it copies depends on the grids and the reprojection, never on the
precipitation values. A sampling map records that correspondence once per
domain, so Section 9.5 blocks are gathered from cached chunks without GDAL.

- Directory `<name>.shg4k`, conventionally beside `<name>.geometry`, holding
  `shg4k.json` and `arrays.npz`.
- Construction: a raster of cell indices over the domain polygon's label window
  (Section 4.2), clipped in `EPSG:4326` with rioxarray
  `clip([domain], all_touched=True, drop=True)`, which MUST equal the scan
  geometry's grid; `band_count` identical float64 bands holding each domain-grid
  cell's index and NaN outside the polygon, the layout and no-data value of a
  storm window; rioxarray `reproject(SHG, resolution=4000)` with nearest-neighbor
  resampling, which MUST sample the same cells in every band. The domain file's
  SHA-256 MUST equal the geometry's. A MultiPolygon of one part is read as its
  Polygon; other MultiPolygons are refused, as stormhub refuses them.
- `arrays.npz` holds one member, `source_index`: int32 of shape
  `(rows, columns)` with row 0 at the south edge, each value the row-major index
  `row * grid.columns + column` (rows counted from the south) of the domain-grid
  cell that the 4-km cell samples, or -1 when it samples no cell inside the
  polygon.
- `shg4k.json` holds `contract`, `version`; `domain` (`name`, `sha256`); `grid`
  (the scan geometry's grid members, Section 4.1); `geometry_fingerprint`;
  `coordinates_sha256`, the SHA-256 of the grid's latitudes followed by its
  longitudes as little-endian binary64; `band_count`; `shg_grid` with
  `lower_left_x` and `lower_left_y` (`floor(min cell-center coordinate / 4000)`
  per axis), `rows`, `columns`, `cell_size` (4000), `transform` (the six affine
  terms of the reprojected north-up grid in meters), and `sampled_cells`;
  `environment`, the versions of GDAL, PROJ, and the Python packages that built
  the map; `arrays_sha256`; and `fingerprint`, the lower-hex SHA-256 of the
  canonical JSON of every other field. The file is written with sorted keys,
  two-space indentation, and a final LF.
- A reader MUST verify `arrays_sha256`, the recorded counts, and `fingerprint`,
  and extraction MUST refuse a store whose coordinates differ from
  `coordinates_sha256`.
- Maps built with different GDAL or PROJ releases can differ where
  nearest-neighbor sampling chooses between two source cells near their common
  edge, because warps use approximate coordinate transforms; `environment`
  records the releases. The published Duwamish map is cell-identical under GDAL
  3.8.4 and 3.12.4; only its transform differs, by at most 4.7e-9 m.

### 9.7 Implausible hourly values of a catalog blob (`stochastics.forcing.hourly-flags` 1.0)

- Threshold `T` in the blob's depth unit (inches for Section 9.5 content), finite
  and positive; 10 by default. A block value `v` (binary32) is flagged when its
  binary64 value is at least `T`; NaN is never flagged. Section 9.5 depths are
  `float32(mm / 25.4)`, not the Section 2.4 product, so a count at the boundary
  can be flagged in one of the Section 7.4 and 9.7 reports and not in the other.
- For each step of each storm with a flagged value, a report row records the
  storm's index in catalog order (from 0), its `storm_date` and `source_rank`,
  the step (from 0), the stamp `storm_date + (step + 1) * step_hours`, the number
  of flagged cells, the largest value, and the first cell in row-major order that
  holds it, as the catalog grid row and column (row 0 at the bottom:
  `footprint_row` plus the block row, `footprint_column` plus the block column)
  and that cell's centre, `origin_x + (column + 0.5) * cell_width` and
  `origin_y + (row + 0.5) * cell_height`, in the grid's CRS.
- Report `<stem>.catalog-flags.csv` beside `<stem>.catalog`; UTF-8 with LF line
  endings. Leading `# key: value` lines in sorted key order:
  `content_fingerprint` (Section 9.3), `contract`, `crs_token`, `flagged_steps`,
  `flagged_storms`, `flagged_values`, `storms`, `table` (`catalog`),
  `threshold_in`, and `version`. Then the header
  `storm_index,storm_date,source_rank,step,stamp,flagged_cells,max_in,max_row,max_col,center_x,center_y`
  and one row per flagged step, in catalog order and then step order. Times are
  written `YYYY-MM-DDTHH:MM:SS`, a null `source_rank` is empty, floats use the
  shortest round-trip decimals, and integers are decimal.
- The report depends only on the blob's header and blocks and the threshold:
  a producer that writes a blob MAY write the report from the blocks it writes,
  and a reader MUST obtain the identical report from an existing blob. A reader
  SHOULD verify the content fingerprint in the same pass. Reporting never changes
  a blob's bytes or fingerprint.

### 9.8 Version 2.0: daily-mean temperature blocks

Version 2.0 of the catalog blob adds one daily-mean 2-m air temperature block per storm. Everything
Sections 9.1 to 9.7 specify is unchanged: the storm entries, the grids, every precipitation byte at its
`block_offset` and the Section 9.3 content fingerprint are those of the same catalog written as 1.2 (the
precipitation catalog's identity; see "Temperature binding" below for the fingerprint of a catalog that carries the
temperature). A blob without temperature is written as 1.2 byte for byte as before. A reader of major version 1
MUST refuse 2.0, as Section 9.4 already requires; readers of this package accept major versions 1, 2 and 3
(Section 9.9, where the temperature blocks may be compressed).

**Calendar.** For a storm of date `S` and antecedent offset `A` hours (the antecedent offset the catalog serves), the event window starts at `E = S - A`, and the block starts at
`B`, 00:00 of the calendar day holding `E` (`blob.block_start`). Day `d` of the block is calendar day `B + d`:
the mean of the 24 hourly AORC `TMP_2maboveground` values stamped `B + (24 d + 1) h` through `B + 24 (d + 1) h`
(the hours that start on that day; AORC stamps a value at the end of its hour), summed in time order from 0.0 in
binary64, divided by 24 and rounded to binary32. Values are kelvin (`count * 0.10000000149011612`, Section 9.5's
temperature twin). A day with a missing hour in a cell is NaN in that cell; an output cell the sampling map
samples from no domain cell is NaN on every day. The block holds `min(days, floor(hours of archive after B / 24))`
days: `days` (default 21) unless the archive ends inside the window; a block that would start before the archive
is refused. Each model step takes the mean of the real day it starts in.

**Footprint.** The block is `(days, rows, columns)` on the storm's own footprint (its `rows` and `columns`),
sampled through the precipitation's sampling map, so the temperature transposes with its storm at the placement of
its precipitation.

**Byte layout** (offsets relative to `P`, Section 9.1). After the last precipitation block come the dense grids
and the data-validity grid (Section 9.1, unchanged), and immediately after the last of them, without padding, the
temperature blocks in catalog order: storm `j`'s block is `days_j * rows_j * columns_j` little-endian IEEE-754
binary32 values at `temperature.storms[j].offset`, value `[(d * rows_j + r) * columns_j + c]` the mean of day `d`
at footprint cell `(r, c)` (row 0 the footprint's bottom row, as in the depth block). The first block's offset is
the end of the last present grid (or of the last precipitation block when there is none); each next offset is the
previous one plus `4 * days * rows * columns`; the last block ends at the end of the file.

**Header.** The member `temperature` (required in 2.0, refused in 1.x), canonical JSON like the rest:

| Field | Type | Meaning |
|---|---|---|
| `variable` | string | `TMP_2maboveground` |
| `statistic` | string | `daily-mean` |
| `units` | string | `K` |
| `step_hours` | number | `24` |
| `antecedent_hours` | int ≥ 0 | `A` |
| `days` | int ≥ 1 | the configured window length; no block holds more |
| `fingerprint` | lower-hex SHA-256 | the temperature fingerprint (below) |
| `inputs_fingerprint` | lower-hex SHA-256 or `null` | Section 3.5 over the temperature chunks read |
| `generator`, `generator_version` | strings | the program that computed the blocks |
| `gap_fill` | string, optional | absent: a day with a missing hour is NaN at that cell; `hour-day-cell`: the blocks hold no NaN, filled in order (a day missing one hour is the mean of its 23 hours, `float32(sum / 23)`; a day missing more is linear in time between the cell's nearest filled days, `float32(v0 + (v1 - v0) * ((d - d0) / (d1 - d0)))` in binary64, or the nearer one at either end; a cell with no filled day takes the value of the nearest cell, by Euclidean grid distance, with a value that day, ties
broken as `scipy.ndimage.distance_transform_edt` returns its nearest indices). A day with all 24 hours is the mean above, bit for bit. A reader MUST refuse any other value |
| `storms` | array, one per storm in catalog order | `{"offset": <int>, "days": <int, 1 to days>, "start": "YYYY-MM-DDT00:00:00"}`; `start` equals `B` of the storm (a reader MUST check it) |

`metadata_sha256` (Section 9.2) covers the member like every other header byte.

**Temperature fingerprint.** The lower-hex SHA-256 of the canonical stream (Section 9.3 encodings: `String` =
int32 byte length then UTF-8; integers little-endian): `String` `stochastics.catalog.temperature.v1`; `String` the
content fingerprint (64 characters); int32 `antecedent_hours`; int32 `days`; int32 storm count; then per storm in
catalog order int64 ticks of `start` (100 ns since 0001-01-01), int32 `days_j`, int32 `rows_j`, int32
`columns_j`, int32 `days_j * rows_j * columns_j`, and the block's raw binary32 bytes. A loader of temperature MUST
recompute it (or verify the blob) and raise an error when it differs.

**Temperature binding.** A model takes the temperature block in its working unit, so a holder converts each value once: degrees Celsius `float32(float64(K) - 273.15)`,
degrees Fahrenheit `float32((float64(K) - 273.15) * 1.8 + 32)` (`CatalogTemperature.in_working_units`), with
`start` = the block's `start`. The full content fingerprint of a catalog whose every storm carries
temperature appends, after the storms and any selection weights, `String` `Temperature.v1` and per storm int64 `start` ticks, int32 days and
`Floats` block (Section 9.3); the rainfall fingerprint never includes it. `StormCatalog.content_fingerprint` of this
package mirrors it (`CatalogTemperature.attach`), so the expected fingerprint of a bound catalog is known
before binding. A model may refuse a non-finite temperature value; a holder resolves NaN cells (or
binds a catalog whose sub-basins never read them) before binding.

**Rebuild.** `stochastics gridded catalog-temperature` (and `catalog.blob.add_blob_temperature`) rewrites a 1.x blob
as 2.0, and `check_precipitation_identical` then checks that every precipitation and grid byte equals the
source's; `stochastics gridded catalog --temperature-days N` writes a 2.0 blob in one pass, byte for byte the same.
Both read cache roots in order (`--cache-dir`, then each `--read-cache-dir`, never written; `ChunkCache(read_roots=)`).

### 9.9 Version 3.0: compressed storm blocks

Version 3.0 stores every storm block, and every temperature block when the blob carries them, as one zstd frame,
losslessly. Everything a reader computes from a 3.0 blob (the decoded binary32 blocks, the Section 9.3 content
fingerprint, the Section 9.8 temperature fingerprint, the catalog and its top-`k` truncations) equals what it
computes from the 1.2 or 2.0 blob of the same storms, bit for bit; only the payload bytes, the offsets and the
members below differ. A writer writes 3.0 only when it is asked for a compressed codec; by default it writes 1.2
(2.0 with temperature) byte for byte as before. Readers of major versions 1 and 2 MUST refuse 3.0 (Section 0); the
readers of this package accept major versions 1, 2 and 3.

**Codec.** The header member `codec` (required in 3.0, refused in 1.x and 2.0) names the precipitation codec,
and every storm entry adds the members it needs:

| `codec` | Frame content | Storm entry adds | Decoded block |
|---|---|---|---|
| `zstd-u16` | `value_count` little-endian uint16 counts, C order | `encoded_bytes`, `scale` | `binary32(count) * scale`: `counts.astype(np.float32) * np.float32(scale)` |
| `zstd-f32` | the block's `value_count` raw little-endian binary32 values, C order | `encoded_bytes` | the values themselves |

`encoded_bytes` (integer, at least 1) is the frame's length; the `encoded_bytes` hold exactly one complete zstd
frame, and a reader MUST refuse any bytes after the frame's end or a frame that decodes to other than the block's
length. `scale` is a positive finite binary32 value written as
the JSON number of its binary64 widening; a reader MUST refuse a scale that is not exactly a binary32 value. The
decode is one IEEE-754 binary32 multiplication per value, rounded to nearest with ties to even (no fused or
extended-precision arithmetic), so every count from 0 to 65535 decodes to one binary32 value on every platform.

**Frames.** Each frame is a single zstd frame (RFC 8878) that declares its content size and carries the frame
checksum. A reader MUST check that the declared size is `2 * value_count` (`zstd-u16`) or `4 * value_count`
(`zstd-f32`) before decompressing, and MUST refuse a frame that does not decompress, fails its checksum or yields
another length. The writer of this package compresses each frame at zstd level 9, single-threaded; the level is not
part of the contract (any valid frame decodes), and the same producer version with the same `zstandard` release
reproduces identical bytes (Section 0).

**Byte layout** (offsets relative to `P`). The storm frames come first, in catalog order and contiguous from offset
0: `storms[j].block_offset` is the sum of the `encoded_bytes` of the storms before it. The dense grids and the
data-validity grid follow, raw float64 as in Section 9.1, at their header offsets, the first immediately after the
last frame. The temperature frames, when present, come last, in catalog order and contiguous, the first
immediately after the last grid (or the last frame), the last ending at the end of the file.

**Temperature.** In 3.0 the `temperature` member is optional; it has the Section 9.8 fields, and each
`temperature.storms[j]` adds `codec` (`zstd-u16` or `zstd-f32`), `encoded_bytes` and, for `zstd-u16`, `scale`. A
writer uses `zstd-u16` for a temperature block that is exactly counts times one binary32 scale and `zstd-f32`
otherwise; a block that holds NaN is always `zstd-f32`.

**Lossless writing.** A writer MUST NOT round. It writes a `zstd-u16` block only when its counts and scale decode
to the binary32 block bit for bit, so a block that holds NaN, an infinity, a negative value, `-0.0`, or a count
beyond 65535 is refused (an error naming the storm), never stored in another codec; and it decodes every frame it
writes and refuses the blob unless the result is the block, bit for bit. `zstd-f32` stores any block. Millimetre
depths decoded `legacy-float32` or `store-declared` from AORC counts (`float32(k * 0.10000000149011612)`, Section
2.1) are exactly counts times the binary32 scale factor. Section 9.5 inch depths (`float32(mm / 25.4)`) are not
counts times one binary32 scale, so a stormhub-compatible catalog compresses with `zstd-f32` (its writer refuses
`zstd-u16`).

**Fingerprints and integrity.** The Section 9.3 and 9.8 fingerprints hash the decoded binary32 values, so the codec
never changes them, and a loader MUST recompute them from decoded values (Section 9.4). `metadata_sha256` covers
`codec` and every `encoded_bytes` and `scale`; `data_valid_sha256` is unchanged (the mask stays raw float64). A zstd
frame cannot be read in part or memory-mapped: readers decode one whole block at a time. An on-demand reader (the
counterpart of mapping a float32 blob) keeps each block's frame location and decodes a block when it is read, into a
bounded cache of decoded blocks; it verifies the content in one pass that decodes each frame once, or, given the
fingerprint of an earlier verification of the unchanged file, binds it without decoding and relies on each frame's zstd
content checksum. Every frame MUST carry the checksum (its frame header's Content_Checksum_flag); a reader refuses a frame
without one, and every decode verifies it.

Implementation: `codec="zstd-u16"` or `codec="zstd-f32"` (with an optional `scale`, or a `ScaledBlock` per storm in a
stream) on `stochastics.catalog.blob.write_blob`, `write_blob_stream` and `write_catalog_blob`, and `recode_blob`,
which rewrites any blob in another codec with the same fingerprints (a float32 blob of this package, compressed and
recoded back, is its own bytes). A 3.0 blob gains temperature by recoding its float32 form.

## 10. Event manifest (`stochastics.forcing.event-manifest` 1.0)

Supersession: the event recipe (`stochastics.recipe` 1.0, Section 30) carries every sampling
decision this manifest carries, for every design, and this manifest remains a view derived from a
storm-transposition recipe (Section 30.8): the same columns, the same `event_id` (the recipe's
`draw_id`) and the same bytes for the same events. Readers of this contract are unaffected.

Parquet `<name>.events.parquet` (primary) and CSV twin, one row per distinct
event. Each file is published atomically from a unique sibling partial; the
pair is not a transaction, so simultaneous writers can leave a mixed pair.

| Column | Type | Meaning |
|---|---|---|
| `event_id` | string | lower-hex SHA-256 of: `String` `EVENT_ID_CONTEXT` (a fixed hash constant, Section 0.1), `String` catalog fingerprint, int32 `storm_index`, int32 `placement_index`, float64 `multiplier` |
| `storm_index` | int32 | catalog index (date-ascending catalog order) |
| `storm_date` | string | `YYYY-MM-DDTHH:MM:SS` |
| `placement_index` | int32 | flat index of the shifted watershed anchor cell (row-major) |
| `placement_row`, `placement_col` | int32 | the same placement decoded row-major |
| `multiplier` | float64 | intensity multiplier (1.0 for plain transposition) |
| `weight` | float64 | probability mass of the event under the design |
| `stratum` | string | design stratum label |
| `design` | string | `enumeration`, `stratified-is`, or `uniform-mc` |
| `catalog_fingerprint` | string | fingerprint of the bound catalog |
| `basin_average_depth` | float64 | `area-fraction` kernel depth, in the catalog's depth unit |
| `aep_annual` | float64 | `1 - exp(-lambda_basin * G(d))`, with `G` the design's exceedance probability at this event's depth |

- `enumeration`: weight = storm selection probability times `1 / |V_j|`; weights
  over a complete enumeration sum to 1.
- `stratified-is`: weight = `F * Z / q` under the reference importance-sampling
  algebra, self-normalized within stratum unless metadata says otherwise.
- `uniform-mc`: weight = `1 / N`.
- Metadata: `contract`, `version`, `lambda_basin`, `basin_hit_probability`,
  `depth_unit`, `normalization`, `generator`, `generator_version`.
- `basin_hit_probability` is the analyzer basin hit probability `p` used to
  compute `lambda_basin` (1.0 for spatial catalogs).
- `normalization` is `self-normalized-within-stratum` or `unnormalized`. Under
  `self-normalized-within-stratum`, the `stratified-is` weights of each stratum
  are rescaled by one common factor so that they sum to the stratum's
  probability mass; under `unnormalized`, each weight is `F * Z / q` as computed,
  without that rescaling.

## 11. Export adapters

Writers: `stochastics.exports.dss` (Section 11.1), `stochastics.exports.rainyday`
(Section 11.2) and `stochastics.exports.stac` (Section 11.3), with the storm thumbnails of
`stochastics.exports.thumbnails`. They format and convert units only; they sample nothing.

### 11.1 DSS grids (`stochastics.forcing.dss-export` 1.0)

- Layouts: `storm-cloud` (`<dir>/<YYYYMMDD>_<D>hr_st<k>_r<rank>.dss`, the rank
  written with at least three digits, the file names of the storm-cloud
  `convert-to-dss` action and the default of `export_storm`), `flat`
  (`<dir>/<YYYYMMDD>.dss`, one file per storm) and `stormhub-tree`
  (`<dir>/<rank>/<YYYYMMDD>.dss` plus `<dir>/<rank>/<rank>.json`). The date is that
  of the window start. An existing file or item is refused unless records are
  appended explicitly (`write_grids(append=True)`).
- One record per hourly stamp. Precipitation path
  `/SHG4K/<AOI>/PRECIPITATION/<start>/<end>/AORC/`, with start `ddMMMyyyy:HHMM`
  one hour before the stamp and end at the stamp (`ddMMMyyyy:2400` when the stamp
  is midnight), uppercase, with English month abbreviations whatever the locale.
- Grid type 420 (Albers with time reference); data type 1 (PER-CUM); units `MM`;
  cell size 4000; lower-left cell indices from the SHG origin; SRS name `WKT` and
  definition the stormhub `SHG_WKT` (definition type 0); null value 0; no time
  zone; data row 0 at the south edge.
- Temperature (AORC `TMP_2maboveground`, Section 9.5): one record per hourly stamp,
  after the precipitation records of the same file. Path
  `/SHG4K/<AOI>/TEMPERATURE/<stamp>//AORC/`, the stamp `ddMMMyyyy:HHMM` (midnight
  written `ddMMMyyyy:2400` of the previous day) and an empty E part. Data type 2
  (INST-VAL); units `DEG C`, the value `kelvin - 273.15` computed in binary64; every
  other header field as for precipitation. Temperature shares the precipitation's
  window start and SHG grid definition (lower-left cell, rows and columns), and is
  written for the precipitation block's steps only; a storm whose temperature
  covers fewer steps, or holds no data at one of those steps, is refused before
  anything is written. Every layout may carry temperature.
- Cells without data hold the DSS undefined value `-3.4028234663852886e38`, and
  every cell is stored as the binary32 value nearest its binary64 value. The header
  statistics are those of hecdss 0.1.29: maximum, minimum and mean over the cells
  with data; `floor(2 + 3.322 log10 n)` ranges with `n` the grid's cell count; a
  range-limit table of at most 15 entries (the undefined value, the minimum, limits
  evenly spaced over `ceil(max) - floor(min)`, the maximum); and, per limit, the
  count of stored cells, undefined ones included, at or above it.
- A grid without data at a stamp is refused: a stormhub build cannot write it and
  ends the storm there, so a precipitation block ends before it (Section 9.5).
- The `stormhub-tree` item is the storm item of Section 11.3, built by
  `stochastics.exports.stac.storm_item_document` and written as pystac writes it
  (two-space indentation, UTF-8, no final newline). It stands alone (no links, no
  `collection`, no thumbnail) and holds `properties.start_datetime` and
  `properties.end_datetime` (`%Y-%m-%dT%H:%M:%SZ`, the window start and the window
  start plus the duration), `properties["aorc:statistics"]` (`min`, `mean`, `max`,
  `units: "inches"`), a GeoJSON Point `geometry` (centroid longitude, latitude),
  stormhub's `AORC` asset, and the DSS file as an asset keyed by its file name
  (`href` `./<YYYYMMDD>.dss`, type `application/x-dss`, roles `["data"]`) carrying
  `file:checksum` and `file:size`. `aorc:transform` and `aorc:max_precip_location`
  are written when given (`transposition_shift`, `max_precipitation_location`), and
  the `bbox` is `item_bounds` when given, the point's bounds otherwise. The
  statistics, the centroid and these optional values are supplied by the caller; the
  item is validated in full before the DSS file is written.
- Sub-basin gage series (the `hms-gage-dss` materialization profile,
  `write_gage_series`): one regular time series per sub-basin, under
  `/<A>/<sub-basin>/PRECIP-INC//<n>HOUR/<F>/` (PER-CUM, units `MM` or `IN`) or
  `/<A>/<sub-basin>/TEMPERATURE//<n>HOUR/<F>/` (INST-VAL, units `DEG C` or `DEG F`),
  `n` one of 1, 2, 3, 4, 6, 8 and 12, the parts in the case given. Value `t` is
  stamped `window_start + (t + 1) * interval`; depths convert by the factor 25.4,
  kelvin to degrees Celsius as `value - 273.15` and degrees Celsius to Fahrenheit
  as `value * 9 / 5 + 32`; NaN is the DSS undefined value; values are binary64.
- Flow series (the `hms-flow-gage-dss` materialization profile, `write_flow_series`):
  the shared `write_gage_series(variable="flow")` entry point delegates to this same contract;
  `gage_pathname(..., "flow")` delegates to `flow_pathname`. The optional `data_type` argument defaults
  to `INST-VAL` for flow. Explicit `output_unit` must match the input unit's DSS label; conversion is refused.
  Precipitation/temperature keep their existing fixed types and end stamps, and reject incompatible
  `data_type` overrides. These additive entry points do not change existing profile bytes or clocks.
  One regular time series is written per location, the record an HEC-HMS flow gage names for a
  source element, under `/<A>/<location>/FLOW//<E>/<F>/` with `E` one of `<n>MIN`
  (`n` 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30), `<n>HOUR` (`n` 1, 2, 3, 4, 6, 8, 12) and
  `1DAY`, the spelling of HEC-HMS gage files (the DSS library stores `<n>Minute`,
  `<n>Hour`, `<n>Day`), and the parts in the case given. Units `CFS` or `M3/S` for the
  labels `cfs` and `m3/s`, no value converted. `INST-VAL` (the default, the data type
  of HEC-HMS's own flow gages): value `t` is the flow at `window_start + t * interval`,
  the start of step `t`, which is how a prepared hydrograph defines its step values.
  `PER-AVER`: value `t` is the mean over step `t`, stamped
  `window_start + (t + 1) * interval`, for records of step means (`stochastics.records`
  readers return step means). The window start lies on an interval boundary counted
  from midnight. NaN is the DSS undefined value; values are binary64 (HEC-HMS stores
  the values it enters itself as binary32). `flow_series_window` is the time window a
  gage variant and a run name: the first to the last stamp for `INST-VAL`, the window
  start to `window_start + steps * interval` for `PER-AVER`.
- Conformance: the fema-ffrd SSTImportanceSampling preprocessor reads a `flat`
  export (non-recursive `*.dss` glob; paths containing `PRECIPITATION` and `SHG`;
  fill `-3.4028235e38`), and `stochastics.catalog.readers.read_stormhub_catalog` binds a
  `stormhub-tree` export to the fingerprint of the catalog it was written from. The
  records (pathnames, every header field and the binary32 cells) equal those of
  stormhub 0.5.0 (`6819c65`) with hecdss 0.1.29 bit for bit
  (`tests/exports/fixtures/dss/`); the file bytes are not deterministic, because
  DSS records write times. Given the values of the three flow gages HEC-HMS 4.13 wrote
  in its routing verification project, `write_flow_series` stores records equal to
  HEC-HMS's in pathname, DSS blocks, data type, units, interval, times and every value
  bit for bit, and HEC's .NET `Hec.Dss` reads those gages as this package's reader does
  (`tests/exports/fixtures/hms-gage/`). In the same project HEC-HMS releases the
  `INST-VAL` gage of a source element at each instant from the run start on.

### 11.2 RainyDay2 rainfall archive (`stochastics.forcing.rainyday-netcdf` 1.0)

- One NetCDF-4 file per calendar day: `<dir>/<prefix>.<YYYYMMDD>.nc`, holding that
  day's AORC stamps (00 through 23) verbatim.
- Dimensions `time`, `latitude`, `longitude`; one-dimensional ascending coordinate
  variables `latitude` and `longitude` (binary64 AORC values over the scan-geometry
  grid window); `time` binary64 with `units = "minutes since 1970-01-01 00:00:00"`
  and `calendar = "proleptic_gregorian"`.
- Variable `rainrate` (float32, `time, latitude, longitude`), `units = "mm h-1"`:
  the hourly accumulation in mm per one hour under decode `legacy-float32`;
  missing values `-9999.0`, declared as `_FillValue`.
- RainyDay2 configuration: `RAINPATH = "<dir>/<prefix>.*.nc"`; the `VARIABLES`
  object maps the rainfall, latitude, and longitude names in that order to
  `rainrate`, `latitude`, `longitude`.
- The coordinate variables carry `units = "degrees_north"` and
  `"degrees_east"`; no other attribute is required. The storage of `rainrate`
  (chunking, compression) is not normative; its values are.
- A stamp that no store holds is written as `-9999.0` at every cell; a day without
  any stamp is refused.
- The file prefix holds no path separator, glob character or white space, and no
  run of digits that RainyDay2's `createfilelist` date pattern reads as the file
  date.
- The grid has at least two rows and two columns and is square in RainyDay2's
  sense: the mean absolute latitude step and the mean absolute longitude step are
  `numpy.isclose`.
- Writes are deterministic: no creation time is recorded, so the bytes depend only
  on the input and on the netCDF-C and HDF5 versions, which the file records in
  `_NCProperties`.
- Conformance: RainyDay2's `createfilelist`, `rainprop_setup`, and `readnetcdf`
  accept the archive (daily files, regular square grid, uniform time step); the
  record is HydroclimateExtremesGroup/RainyDay (the RainyDay2 code base) at
  `90d88d0` and `1b6397a`. The slam-plugin daily writer (`acb2edd`) writes another
  layout (`APCP_surface`, binary64 store-declared values, NaN fill); on the same
  counts every `rainrate` value is the binary32 conversion of its value
  (`tests/exports/fixtures/rainyday/`).

### 11.3 STAC metadata of a storm catalog (stormhub tree)

`stochastics.exports.stac.write_storm_catalog` writes a storm catalog's STAC tree (STAC 1.0.0) as a stormhub
0.5.0 build writes it, from values the caller supplies (`storm_catalog_documents` returns the documents). The
writer formats values; it computes no statistics, centroids or placements. The tree carries no contract
identifier.

- Documents: `catalog.json`; `hydro_domains/<id>.json`, one item per domain (the watershed, the transposition
  region and the valid transposition region: `hydro_domain:type`, `proj:epsg` 4326, the polygon, the polygon's
  bounds as `bbox`, and a `datetime` that is the caller's `created`, the current UTC time when omitted);
  `<D>hr-events/collection.json`; one item `<D>hr-events/<rank>/<rank>.json` per ranked storm, in rank order;
  and the GeoJSON summaries `<D>hr-events/transposed_watershed_centroids.geojson` (one feature per storm) and
  `<D>hr-events/max_precip_locations.geojson` (one feature per storm that has a largest-accumulation location,
  with its meteorological season).
- Collection: identifier `<D>hr-events`; the extent of its items (the union of their `bbox` values, and the
  earliest start to the latest end); the summary `aorc:statistics precip (inches)` with the smallest and
  largest storm mean; the assets `valid-transposition-region`, `watershed`, `ranked_storms`
  (`ranked-storms.csv`, unless the caller leaves it out), `transposed_watershed_centroids` and
  `max_precip_locations`; license `proprietary`; and a `Processing` link to the writer's source
  (`SOURCE_CODE_URL`), or to stormhub's when `STORMHUB_SOURCE_CODE_URL` is passed.
- Storm item (`stochastics.exports.stac.storm_item_document`): `id` the rank; `properties.start_datetime` and
  `end_datetime` (`%Y-%m-%dT%H:%M:%SZ`, the window `(start, start + D h]`) and `datetime` (the start);
  `aorc:statistics` (`min`, `mean` and `max` in inches, rounded to two decimals by the caller, and
  `units: "inches"`); `aorc:transform` (`a`, `b`, `c`, `d`, `e`, `f` of the placement translation) and
  `aorc:max_precip_location` (`latitude` and `longitude` rounded to four decimals), each written when given (a
  stormhub build always writes both); a Point geometry at the moved watershed centroid; `bbox` the valid
  transposition region's bounds in a catalog tree; the assets `AORC` (the Zarr store of the calendar year of the
  window end, `storage:platform: AWS`) and `thumbnail` (`<rank>.thumbnail.png`); the extensions projection 1.1.0
  and storage 1.0.0; and, in a catalog tree, the `root`, `collection` and `parent` links and the `collection`
  field. The `stormhub-tree` layout of Section 11.1 writes this item standalone, with no links and no
  thumbnail, and adds its DSS file as an export asset.
- Export assets (additions to stormhub's tree, absent unless given): files written from the catalog (HEC-DSS
  grids, HEC-HMS `.grid` and `.met` files, NetCDF archives, storms tables) are listed per storm on its item and
  catalog-wide on the collection, each with `file:checksum` (the SHA-256 multihash, `1220` followed by the hex
  digest) and `file:size`; the document then declares the file extension 2.1.0. A DSS asset has type
  `application/x-dss`, stormhub's title (the file name) and description, and roles `["data"]`. Thumbnails, the
  ranking table and the GeoJSON summaries carry no checksum.
- Identifiers (the watershed, the transposition region, the catalog) name files, so they hold no whitespace,
  no path separator and none of `: * ? " < > |`, and are not `.` or `..`. With `overwrite`, the writer replaces
  the tree's documents and removes the `<D>hr-events/<rank>/` directories (all-digit names, real directories
  only) of ranks the new tree does not list; nothing else is deleted. Without it, an existing document is refused
  and nothing is written.
- Encoding: STAC documents are written with two-space indentation in UTF-8 without escapes and with no final
  newline (pystac with orjson); the GeoJSON summaries with four-space indentation and no final newline.
- Conformance: with `source_code_url=STORMHUB_SOURCE_CODE_URL` the documents equal those of a tree written by
  stormhub `6819c65` key for key and value for value, and the files byte for byte, except the domain items'
  `datetime` (`tests/exports/fixtures/stac/`); the
  thumbnails (`stochastics.exports.thumbnails`, the `plots` extra) draw the same picture, whose bytes are not
  compared.

## 12. Frequency-curve results (`stochastics.results.frequency-curves` 1.2 and 1.3)

The routed products of one stochastic simulation run: per-target frequency curves
and, for storm-transposition runs, the per-event peak responses that join back to
the Section 10 event manifest. Two artifacts, each Parquet primary with a CSV twin.
Revision 1.1 admitted rainfall-frequency (screening) runs: `aep-at-level` rows carry
whichever annual-AEP reads the producing driver assembles (the Poisson composition
for transposition runs; the stratified total-probability estimate for
rainfall-frequency runs). Revision 1.2 requires the storm-transposition metadata
entries in every artifact, with sentinels for the drivers that bind no storm catalog
(Section 12.3). Readers accept major version 1.

### 12.1 Curves (`<name>.curves.parquet`)

One row per (recording target, axis, grid node).

| Column | Type | Meaning |
|---|---|---|
| `element` | string | the recording target's element name |
| `output_type` | string | the recorded output type (`Outflow`, `Elevation`, ...) |
| `axis` | string | `aep-at-level` (x = response level) or `level-at-aep` (x = annual AEP) |
| `x` | float64 | the grid ordinate: a level in the output's unit, or an annual AEP |
| `value` | float64 | the curve read at `x`: an annual AEP, or a level |
| `standard_error` | float64 | the delta-method standard error of the annual AEP (`aep-at-level` rows of single-pass runs; NaN elsewhere) |
| `p05`, `p25`, `p50`, `p75`, `p95` | float64 | ensemble percentile reads across realizations (full-uncertainty runs; NaN in single-pass runs) |
| `realization_count` | int32 | the number of knowledge-uncertainty realizations behind the row (1 for single-pass runs) |

- `aep-at-level` rows read `AEP(x) = 1 - exp(-lambda_basin * p_hat(x))` on the
  run's level grid; `level-at-aep` rows read levels at the run's log-spaced
  annual AEP grid.
- Row order: recording targets in run order; within a target, `aep-at-level`
  rows ascending in `x`, then `level-at-aep` rows descending in annual AEP.
  A run whose stored annual AEP grid ascends is reversed on write.
- In full-uncertainty runs the percentile columns are the Efron reads of the
  realization ensemble at each node. On `aep-at-level` rows `value` is the mean
  annual AEP across realizations at the level node. On `level-at-aep` rows
  revision 1.2 writes `value` as the sequential mean of the realizations' levels
  at the AEP node, a mean of quantiles rather than the expected-probability
  curve; revision 1.3 changes that read (Section 12.4).

### 12.2 Responses (`<name>.responses.parquet`)

One row per logged event, in event-log row order.

| Column | Type | Meaning |
|---|---|---|
| `event_id` | string | the Section 10 identity: lower-hex SHA-256 of `String` `EVENT_ID_CONTEXT` (a fixed hash constant, Section 0.1), `String` catalog fingerprint, int32 `storm_index`, int32 `placement_index`, float64 `multiplier` |
| `realization` | int32 | the knowledge-uncertainty realization index (0 in single-pass runs) |
| `peak__<element>__<output_type>` | float64 | one column per recording target: the event's harvested peak (NaN for skipped and failed events) |

- `event_id` joins the responses to a Section 10 manifest written from the same
  run's event log; identical (storm, placement, multiplier) draws share an
  `event_id` by design, so consumers joining one-to-one deduplicate on it or
  join on the row index.

### 12.3 Metadata (both artifacts)

Required: `contract`, `version`, `design` (the run's sampling-design or driver
serialization name, for example `UniformTranspositionDesign` or
`RainfallFrequencySimulation`), `strata_count`, `events_per_stratum`, `seed`
(the master PRNG seed), `unit_system`, `configuration_hash`, `generator`,
`generator_version`, `catalog_fingerprint` (the run's bound catalog),
`lambda_basin`, `basin_hit_probability`. The drivers that bind no storm catalog,
`RainfallFrequencySimulation` and `VolumeFrequencySimulation`, write the sentinels
`catalog_fingerprint = ""` and `lambda_basin = basin_hit_probability = nan`; every
other design writes the bound catalog's fingerprint and finite non-negative values.
Optional: `manifest_sha256` (SHA-256 of the companion Section 10 manifest parquet,
when one was written), and `flags`: a single-line JSON array of `{source, code, severity,
message}` records the producing stages raised (for a screening run: the watershed build's
assumption and review findings, reservoir-fit warnings, frequency diagnostics,
stress-test outcomes and the run's model warnings; severity `information`,
`assumption`, `review` or `warning`). Version 1.1 required the three storm-transposition entries
only when `design` contained `Transposition`; artifacts that version wrote for the
two catalog-free drivers omit them, and readers accept them.

### 12.4 Revision 1.3: the post-processor's curves

Revision 1.3 keeps the contract identifier, so major-version-1 readers continue to read it (a 1.2 reader such
as `stochastics.results.read_frequency_curves` reads a 1.3 artifact: the 1.2 columns come first, in their 1.2
order). It is written by the model-agnostic post-processor (`stochastics.postprocess.results`) from an event
recipe joined to routed responses (Sections 30 and 31), or from any event table the post-processor assembles.
Revision 1.2 artifacts stay what the 1.2 writer produces; `stochastics.postprocess.results.read_frequency_curves`
reads both, filling the 1.3 columns of a 1.2 artifact with NaN (zero for the integers).

Columns added after `realization_count`, in this order:

| Column | Type | Meaning |
|---|---|---|
| `lower`, `upper` | float64 | the attached uncertainty product's raw limits at the `level-at-aep` row (Beta limits at an input equivalent record length, the year-block bootstrap's percentile limits, or the circular jackknife's raw limits); NaN elsewhere |
| `lower_enforced`, `upper_enforced` | float64 | the enforced limits: running maxima from the most common AEP to the rarest, then the cap at the support maximum (bootstrap and jackknife) |
| `se_log_raw`, `se_log_enforced` | float64 | the jackknife's raw and enforced log-space standard errors |
| `ess_event` | float64 | on `aep-at-level` rows, the Kish effective sample size of the events exceeding the level (single pass) |
| `ess_annual` | float64 | the simulation effective years `P (1 - P) / SE^2`: Monte Carlo precision as independent synthetic years, not catalog information and not an equivalent record length (never the sample size of a Beta interval, never a stand-in for the ERL). Written on the `aep-at-level` rows of the water-year cell measure (`measure = water-year-cells`) and of the stratified measure read without an annualizing rate (`measure = stratified-annual` on the rainfall- and volume-frequency designs) where the estimate lies strictly between 0 and 1 and its standard error is finite and positive; NaN with flag bit 128 on every other row |
| `unaccounted_mass`, `non_exceeding_mass` | float64 | the target's masses (summed over realizations under full uncertainty) |
| `status` | int32 | the jackknife's status code at the row (0 elsewhere) |
| `flags` | int32 | a bitmask: 1 below support, 2 at the ceiling, 4 clamped interpolation, 8 atom, 16 saturated (Beta `N_eff` at or below the saturation threshold), 32 finite empirical endpoint, 64 support failure, 128 `ess_annual` unavailable (set on every row whose `ess_annual` is NaN), 256 plug-in bias (water-year cell measure: the second-order plug-in correction exceeds 5 % of the point estimate at the level; it describes the point estimate's simulation bias, never band coverage). Bit 16 is the event-scale Beta's and is never set by a 1.4 writer |
| `mean_of_levels` | float64 | full uncertainty: the realizations' sequential mean level at the AEP node (the number 1.2 wrote as `value`) |
| `expected` | float64 | full uncertainty: the expected-probability level (`UncertaintyAnalysisResults` mean curve) |
| `support_failure_fraction` | float64 | the share of realizations (or bootstrap replicates) that cannot read the node |

- A single pass writes its realization curve as `value`. Under full uncertainty the `aep-at-level` `value` is
  the realizations' mean AEP (non-finite members excluded node by node) and the `level-at-aep` `value` is the
  expected-probability level: the realizations' annual non-exceedance probabilities averaged at fixed
  magnitude, then inverted (`level_value_definition = expected-probability`). The percentile columns are Type-7
  percentiles over the finite members.
- At most one uncertainty product fills the limit columns: the products are side by side and never combined.
- Bit 128 marks `ess_annual` as not computed rather than a missing read: a reader treats a row's `ess_annual` as
  unavailable when the bit is set, and never interprets that NaN as an estimate. Since text revision 61 the
  water-year cell measure writes `ess_annual` on the rows it computes and clears the bit there; every other row,
  and every 1.3 artifact written before, keeps the bit. A 1.2 artifact read through the 1.3 reader has no 1.3
  columns and its filled `flags` are zero.
- Since text revision 62 the stratified measure read by its identity link (no annualizing rate: the
  fixed-quota rainfall- and volume-frequency designs, single pass) also writes `ess_annual` on its
  `aep-at-level` rows, `P (1 - P) / SE^2` with `SE` the row's stratified `standard_error`, and clears bit 128
  where it is finite; rows whose estimate is 0 or 1 or whose standard error is zero or NaN keep NaN and the
  bit. Every other column of those artifacts is unchanged. The storm-transposition read (with an annualizing
  rate), the other measures and full-uncertainty assemblies keep the bit on every row.
- For the water-year cell measure `standard_error` is the sampling error alone (the delta-method error of the
  cell estimator, or the spread of a water year's pseudo-years); it carries no knowledge uncertainty. Its weight
  diagnostics are a separate product (Section 44), never columns of this table.

Metadata required in 1.3 (besides the 1.2 keys, which 1.3 artifacts need not carry): `contract`, `version`
(`1.3`), `measure`, `exceedance`, `inversion` (`interpolated`, `atom` or `plotting-position`),
`uncertainty_method` (`none`, `beta-erl`, `year-block-bootstrap`, `realization-ensemble`, `circular-jackknife`; 1.5 adds
`storm-rate` and `parent-refit`, Section 12.6),
`method_version`, `ordinate_grid_sha256` (the level grids then the AEP grid as little-endian float64),
`events_sha256` (the event table's columns), `recipe_fingerprint` (empty for tables built without a recipe),
`numerics_version` and `numerics_sha256` (the loaded RMC.Numerics assembly), `ensemble_reader`,
`level_value_definition` (`realization`, `expected-probability` or `mean-of-levels`), `mode`, `generator`,
`generator_version`, `platform`. Optional: `responses_sha256`, `normalization`, `positions`,
`missing_event_policy`, `lambda_basin`, `realization_count`, `design`, and for the products `erl_years_input`,
`erl_provenance` and `n_eff_events` (Beta: required when `uncertainty_method = beta-erl`; the equivalent record
length is an input, never an estimate), `blocks_sha256`, `seeds_sha256`, `catalog_year_universe_sha256`, `seed`
(bootstrap), with `master_seed` and `seed_stream` beside it only when the seed was derived from the master seed
under the stream `postprocess:bootstrap`, `n_replicates`, `rate_policy` (bootstrap) and `delete_count` (jackknife).
Numbers other than integers are written as shortest round-trip text, and keys are sorted, as in 1.2; two writes of
the same table are byte for byte identical.

### 12.5 Revision 1.4: annual-scale Beta limits

Revision 1.4 keeps the 1.3 table, column for column, and changes the Beta metadata only. The Beta limits
(`uncertainty_method = beta-erl`) are the annual-scale order-statistic law: at AEP `p` the annual non-exceedance
probability is `Beta((n + 1)(1 - p), (n + 1) p)` with `n` the equivalent record length in years, and the limits
are the curve's own annual read at its 5 and 95 % points. Since text revision 79 each limit's AEP is computed from the
small side of the law (the quantile of `1 - U ~ Beta((n + 1) p, (n + 1)(1 - p))` where it is at most 1/2, else one
minus the quantile of `U`), never as one minus a number near one; a row whose limit AEP is not representable strictly
inside (0, 1) has status `unresolved_beta_quantiles` and NaN limits. Below an equivalent record length of 20, where
RMC.Numerics 2.3.0 cannot give an upper-quantile limit AEP under 1e-6 accurately, that limit is one minus the quantile
of `U` while it is at least 1e-9, and unresolved below. At a 90 % level the limits resolve down to an AEP of about
9.3e-5 at an equivalent record length of 45, 1.4e-4 at 30 and 4.3e-5 at 100. A 1.4 artifact records `version` `1.4`,
`erl_years_input` (required with `beta-erl`), `erl_provenance` and `beta_method`
(`annual-order-statistic-beta`), and never `n_eff_events`, `basin_hit_rate` or `hit_fraction`: the writer refuses
them. Flag bit 16 (saturated) is not set. The 1.4 reader reads 1.2, 1.3 and 1.4 artifacts, and a 1.3 artifact's
event-scale keys read back unchanged; a 1.2 or 1.3 reader reads a 1.4 artifact's columns.

### 12.6 Revision 1.5: the storm-rate interval and the parametric refit band

Water-year cell results from 0.1.1 include optional metadata for `normalization`, `count_law`,
`pseudo_years`, the effective Poisson `cell_rate` and any explicit `stratum_masses` (a compact
JSON array). The table schema is unchanged. Earlier results can lack these keys.

Revision 1.5 keeps the 1.3 table, column for column, and adds two values of `uncertainty_method`:

- **`storm-rate`**, the storm-count rate interval of an SST curve: at AEP `p`, with `Lambda_p = -ln(1 - p)`, the rate is
  `Gamma((n_p + 1) Lambda_p / c, rate (n_p + 1) / c)`, `n_p` the record length times the row's overlap factor, and the
  limits are the curve's own annual read at `1 - exp(-Lambda)` at its two-sided points. It records `erl_years_input` and
  `rate_c` (both required), `erl_provenance`, `rate_c_provenance`, `rate_method` (`storm-count-gamma-rate`), `overlap`
  (`true` or `false`) and `graded_aep_range` (`0.95,0.05`, the AEPs its coverage was graded on).
- **`parent-refit`**, a parametric curve's simulate-and-refit band: the parent's record of `record_years` whole years
  (the record length rounded, never below the record's years; `record_years_unrounded` beside it) drawn `replicates`
  times on the stream `seed_stream` and refitted at the parent's threshold. It records `record_years`, `replicates`,
  `seed_stream` and `parent_kind` (all required) and `master_seed`.

`erl_value` (`h-zero` or `with-h`) records which computed record length an interval read, and `erl_provenance` may read
`computed-h-zero`, `computed-with-h` or `stated`. `beta-erl` keeps its 1.4 meaning and is never relabelled. The 1.5 reader
reads 1.2 to 1.5 artifacts; a 1.2, 1.3 or 1.4 reader reads a 1.5 artifact's columns.

The per-event responses of Section 12.2 are complemented by the routed-response contract
(`stochastics.responses` 1.0, Section 31): one row per (event, recording target) keyed by the
recipe's positional `event_index`, with the harvested value, a routed, not-routed or failed
status, optional audit columns and the recipe fingerprint, which the join checks. Section 12.2
artifacts stay readable as a legacy form.

## 13. Retired section number

Section 13 held the change log from text revision 8 through text revision 11. Text
revision 12 added Sections 14 and 15 and moved the change log after them, leaving the
number 13 unassigned instead of renumbering the new sections. It stays unassigned, so
references to Sections 14 to 19 remain valid. No contract is specified here.

## 14. Atlas 14 point cache (`stochastics.frequency.atlas14-cache` 1.0)

Caches NOAA Atlas 14 precipitation frequency data server point payloads for
reproducible, offline-replayable acquisition. One directory per requested point.

### 14.1 Layout

`<cache-root>/atlas14/<fingerprint>/` holds exactly `mean.csv`, `uppr.csv`,
`lwr.csv`, and `manifest.json`. The three payloads are the server's response
bytes verbatim (they carry the server's own generation timestamps — mirrored
source values under the Section 0 exception; the cache identity never depends
on them). Payloads reporting a server error MUST NOT be cached. A producer holds
the point's lock file, `<cache-root>/atlas14/.locks/<fingerprint>.lock`, while it
reads the point again, fetches, and writes it, so concurrent first fetches of one
point, which the server stamps differently, leave one consistent set of payloads
and manifest. Lock files are operational state: never removed, holding no data.

### 14.2 Inputs fingerprint

The fingerprint is the SHA-256 hex digest of the canonical JSON of the request
inputs object `{"data", "latitude", "longitude", "series", "units"}`, with the
coordinates formatted as fixed four-decimal strings (finer than the roughly
30 arc-second source grids) and `data`, `series`, and `units` as the request
tokens (`depth`; `ams`, the annual maximum series and the only supported series;
`english` or `metric`). A partial-duration request is refused before any request
reaches the server.

### 14.3 Manifest

`manifest.json` is pretty JSON (sorted keys, two-space indent, trailing LF)
carrying `contract`, `version`, the `inputs` object of Section 14.2,
`fingerprint`, `payloads` (the SHA-256 hex digest of each payload file, keyed
`mean`/`uppr`/`lwr`), and `dataset` — the volume and version line, project
area, time-series type, and data type parsed from the mean payload's header,
recorded for reproducibility. Readers accept major version 1, MUST verify the
payload digests before use, and MUST refuse a manifest whose fingerprint
disagrees with the request inputs.

## 15. Depth-duration-frequency tables (`stochastics.frequency.ddf-table` 1.0)

The areal-averaged (or point) depth-duration-frequency table with its
published 90 percent bounds — the input the screening frequency fit consumes.

### 15.1 Table (`<name>.ddf.parquet` and `<name>.ddf.csv`)

A Parquet and CSV twin per the Section 12 recipe (Parquet 2.6, zstd, no
dictionary, the metadata JSON under the schema key `stochastics`; the CSV
twin repeats the metadata as leading `# key: value` lines, LF endings, floats
as Python `repr`). Columns, in order: `duration_hours` (float64),
`aep` (float64), `mean` (float64), `lower` (float64), `upper` (float64) —
depths in the requested units, `lower`/`upper` the published 90 percent
confidence limits averaged with the same weights as `mean` (averaging bounds
is a documented screening approximation, not the bounds of the average). Rows
are duration-major with durations ascending and AEPs descending (frequent to
rare) within each duration.

### 15.2 Metadata (both artifacts)

Every metadata value is a scalar, and the entries are written in sorted key order:
strings; JSON integers; and floats as their shortest round-trip decimal text (Python
`repr`), which the Parquet metadata JSON holds as a string. The metadata MUST include:

- `contract` and `version`;
- `units` (the point tables' depth units, `english` or `metric`) and `series` (`ams`);
- the vintage record, the `dataset` object of Section 14.3 flattened into one
  `dataset_<key>` string per member the payload headers carry:
  `dataset_volume_version`, `dataset_project_area`, `dataset_time_series_type`, and
  `dataset_data_type`. Each holds the distinct values of every sampled cell, sorted by
  code point and joined with `; `, so a boundary inside one Atlas 14 volume records
  that volume's values unchanged;
- the sampling provenance: `cell_size_degrees` (positive and finite), `cell_count` (a
  JSON integer), `weight_fingerprint`, and `boundary_source`.

`weight_fingerprint` is the lower-case hexadecimal SHA-256 of the ASCII bytes of a JSON
array written without whitespace whose elements are the normalized weights in cell
order, each a JSON string holding the weight formatted by `%.17g` (Python
`format(w, ".17g")`: 17 significant digits with trailing zeros removed). The recipe
predates the Section 0 rules and departs from them, using 17-digit strings rather than
shortest round-trip numbers; it stays fixed so that fingerprints recorded in existing
tables remain valid.

Additional keys MAY be added within major version 1. An additional float entry without
a finite value (NaN or an infinity) has no decimal form under Section 0, so it is
omitted, as Section 12.3 omits an optional entry that does not apply; tables written by
earlier producers may carry such an entry as the text `nan`, `inf`, or `-inf`, and
readers accept them.

## 19. Atlas 14 curve record (`stochastics.frequency.atlas14-curve` 1.0)

The provenance record of an Atlas 14 precipitation-frequency curve: the boundary, the
region, the sampled cells, the fitted row, the fit, the effective record length, the
estimate's settings, the areal-reduction preview and the findings. `atlas14_curve`,
`rerun_with_record_length` and `fit_sibling_duration` write it; `Atlas14Curve.record`
holds it.

### 19.1 Files

`Atlas14Curve.to_files(directory)` writes, into one directory:

| File | Contents |
|---|---|
| `atlas14-curve.json` | the record (Section 19.2): pretty JSON, sorted keys, two-space indent, non-ASCII characters unescaped, no NaN, trailing LF |
| `frequency-curve.json` | the curve model's `stochastics.frequency.curve` 1.0 JSON record (`FrequencyCurve.to_json`): the configuration, the estimate and the stored parameter sets, one-space indent, trailing LF |
| `atlas14.ddf.parquet`, `atlas14.ddf.csv` | the basin-average table at every duration (Section 15), `boundary_source` = `boundary.artifact` |
| `ddf.json`, `cells.geojson`, `tabular-results.json`, `parameter-sets.csv`, `frequency-plot.json` | the view documents (Section 20) |

`Atlas14Curve.from_files` reads `frequency-curve.json`, the record, the table and
`cells.geojson`. It MUST refuse a table whose `weight_fingerprint` the cell weights of
`cells.geojson` do not reproduce (the Section 15.2 recipe), and a directory without
`frequency-curve.json` (naming `frequency-curve.xml` when that is what it holds: an XML form the package does not read).

### 19.2 Fields

Depths are in in [US] or mm [SI], as `dataset.units` names. AEPs are annual exceedance
probabilities. Floats are JSON binary64 values (Section 0).

| Field | Type | Units | Meaning |
|---|---|---|---|
| `contract`, `version` | string | — | `stochastics.frequency.atlas14-curve`, `1.0` |
| `name` | string | — | The curve's display name; empty when none was given |
| `boundary.artifact` | string | — | How the record names the boundary file |
| `boundary.sha256` | string | — | SHA-256 hex of the CRS84 rings as JSON `[[x…], [y…]]` per ring, in ring order, sorted keys, no whitespace, NaN refused, Python's default ASCII escaping |
| `boundary.area_mi2`, `boundary.area_km2` | float | mi², km² | The boundary's area in CONUS Albers (EPSG:5070) |
| `boundary.vertex_count` | integer | — | Vertices over every ring, without closing vertices |
| `boundary.source_crs` | string | — | `OGC:CRS84` |
| `huc2.code`, `huc2.name`, `huc2.region` | string or null | — | The chosen two-digit HUC-2 code, its WBD name, and the `Huc2Region` member name (`LowerMississippi`), which the areal-reduction table reads; null outside regions 01–18 |
| `huc2.source` | string | — | `detected`, or `user` when the caller overrode detection |
| `huc2.detected_code` | string or null | — | What detection found (Section 21) |
| `huc2.detected_share` | float | fraction | The detected region's share of the boundary area, in [0, 1] |
| `huc2.warnings` | array of string | — | Straddle or outside-the-regions warnings |
| `estimate.method`, `estimate.draw_design` | string | — | The `FrequencyCurve` method and draw design, by their member names (`LinkedAsymptoticNormal`, `LatinHypercube`) |
| `estimate.estimation_method` | string | optional | Present only when `estimate.method` is `Bootstrap`: the bootstrap's refit (`MethodOfMoments`, `MaximumLikelihood` or `MethodOfLinearMoments`). A record of another method carries no such field, so its bytes are unchanged |
| `estimate.realizations`, `estimate.seed` | integer | — | Parameter sets drawn and the positive seed |
| `estimate.confidence_interval_width` | float | fraction | The interval the curve summarizes, for example 0.9 |
| `estimate.probability_ordinates` | string or array of float | AEP | `standard` for the curve model's 39-node ladder, otherwise the caller's ordinates |
| `estimate.warnings` | array of string | — | The estimate's warnings (a rerun records its own estimate's) |
| `dataset.volume_version`, `dataset.project_area` | string | — | The Atlas 14 vintage, as Section 15.2 flattens it |
| `dataset.series` | string | — | `Annual maximum` |
| `dataset.units` | string | — | `in` or `mm` |
| `cells.count` | integer | — | Sampled cells |
| `cells.size_degrees` | float | degrees | Cell size |
| `cells.weight_fingerprint` | string | — | The table's weight fingerprint (Section 15.2) |
| `cells.cached_at_start` | integer or null | — | Cells already in the Atlas 14 cache when the extraction started; null for a sibling duration or a rerun, which fetched nothing |
| `cells.downloaded` | integer | — | Cells fetched from the server (0 for a sibling or a rerun) |
| `ddf_row.duration_hours` | float | h | The fitted duration |
| `ddf_row.aeps`, `ddf_row.mean`, `ddf_row.lower`, `ddf_row.upper` | array of float | AEP, depth | The fitted row with its published 90 percent bounds, AEPs descending |
| `fit.xi`, `fit.alpha`, `fit.kappa` | float | depth, depth, — | The GEV location, scale and shape (Hosking κ) |
| `fit.rmse` | float | depth | Root-mean-square quantile error of the fit |
| `fit.point_count` | integer | — | Quantiles fitted |
| `fit.kappa_at_bound` | boolean | — | The shape reached its bound |
| `fit.minimum_aep`, `fit.maximum_aep` | float | AEP | The fitted range's rare and frequent ends |
| `fit.method` | string | — | `method of percentiles` |
| `erl.mode` | string | — | `solved` or `specified` |
| `erl.years` | float | years | The effective record length the estimate used |
| `erl.anchor_aep` | float | AEP | The AEP whose published 90 percent width the length matches |
| `erl.target_width`, `erl.achieved_width` | float | depth | The published 90 percent width at the anchor, and the stored ensemble's 5–95 percent spread there |
| `erl.clamped_at_minimum`, `erl.clamped_at_maximum` | boolean | — | Solved only: the solve clamped at [50, 5,000] years |
| `erl.invalid_draw_count`, `erl.solve_passes` | integer | — | Solved only: the solve's excluded draws and passes |
| `erl.diagnostics` | array of object | — | Solved only: the solve's per-AEP width diagnostics |
| `erl.warnings` | array of string | — | Solved only: the solve's warnings |
| `erl.width_curve` | array of [float, float] | years, depth | The anchor's 90 percent width at 40 log-spaced lengths over [50, 5,000], `[n, width]` in increasing n, drawn with the estimate's method, design, count and seed; empty for a bootstrap curve. A preview between nodes interpolates linearly in (ln n, ln width): log-log interpolation errs by at most 0.04 percent on Blakely, linear-in-ln n by up to 0.11 percent; read the exact width at the record's own length from `erl.achieved_width` |
| `erl.previous_years` | float | years | After a rerun only: the length the source curve used |
| `areal_reduction.region` | string or null | — | The region read; null outside regions 01–18 |
| `areal_reduction.table`, `areal_reduction.rule` | string | — | `NUREG/CR-7271`, `100-year` |
| `areal_reduction.factors` | array of object | — | `{hours, factor, warnings}` at 6, 12, 24, 48, 72 and 96 hours; empty without a region |
| `areal_reduction.fitted_hours` | float | h | The fitted duration |
| `areal_reduction.fitted_factor` | float or null | fraction | The factor at the fitted duration |
| `areal_reduction.fitted_family` | string or null | — | The duration family read, for example `3-day` |
| `areal_reduction.fitted_warnings` | array of string | — | The factor's warnings at the fitted duration |
| `findings` | array of object | — | `{kind, code, message, remediation}` warnings ordered by code, then message (Section 19.3) |
| `engine.package_version`, `engine.package_sha256` | string | — | The implementation that computed the record: the `stochastics` version and the SHA-256 of the `stochastics.frequency` package's `.py`, `.json` and `.geojson` files (each file's UTF-8 POSIX path relative to the package, a NUL byte, its bytes and a NUL byte, in path order). Records written before text revision 20 name the reference assembly's version and SHA-256 |
| `engine.numerics_version`, `engine.numerics_sha256` | string | — | The RMC.Numerics version of the loaded assembly (`2.3.0`; earlier records `2.2.0`, or `2.3.0-dev.3` for the interim locally built assembly) and the SHA-256 of the `Numerics.dll` the process loaded through `pynumerics`. Records written from text revision 20 to 26 name the `stochastics` version and a digest of the `stochastics.numerics` sources; earlier records the Numerics assembly's version and SHA-256 |
| `derived_from` | object | — | Reruns and siblings only: `record_sha256` (the source record's digest, the `boundary.sha256` recipe) and `duration_hours` (the source's fitted duration) |

### 19.3 Findings

`kind` is always `Warning`; information messages (the extrapolation note, the width
sentence) are composed by the consumer from `erl`, `dataset` and the version. The codes,
in their order:

| Code | Raised when |
|---|---|
| `record_length_clamped` | The solve clamped at a bound; the message ends in the solve's fixed phrase "the record length clamps at the minimum." or "…at the maximum." |
| `record_length_solve` | Any other solve warning |
| `kappa_at_bound` | The fitted shape reached its bound |
| `huc2_straddle` | The dominant region holds 98 percent of the area or less |
| `arf_region_unavailable` | The boundary lies outside regions 01–18 and the caller chose no region |
| `areal_reduction_hold` | The factor at the fitted duration carries a warning |

A rerun at a specified length drops the two record-length codes; a specified length
carries no solve warnings.

### 19.4 Compatibility

Readers MUST refuse another MAJOR and MUST ignore unknown fields. A MINOR increment adds
only optional fields. The record is not a canonical JSON artifact: its bytes are
deterministic for identical inputs, the same `engine` section and one C runtime (the cell
weights' cosine and the transcendentals of the fit come from the platform's C library), but no
identity hashes the file itself. A sibling's or a rerun's `derived_from.record_sha256` hashes its
source record, `engine` section included.

## 20. Frequency-curve view documents (1.0)

The documents a viewer draws for an Atlas 14 curve. Each JSON document carries
`contract` and `version` (`1.0`) at its top level and is written as the record is
(Section 19.1). Every value comes from the curve model or the record; a viewer computes
no science. No document carries colours: the chart names roles and layers, and the
viewer maps them to its own styles. Readers MUST refuse another MAJOR and ignore unknown
fields; a MINOR increment adds only optional fields.

### 20.1 Chart (`frequency-plot.json`, `stochastics.frequency.frequency-plot`)

A Plotly figure `{contract, version, data, layout, meta}` whose x axis is the standard
normal variate z = Φ⁻¹(1 − AEP).

| Field | Type | Units | Meaning |
|---|---|---|---|
| `data` | array of object | — | Scatter traces only, in draw order. Each `meta` holds `role`, `layer`, `label`, `units` and the trace's `aeps` |
| `data[].meta.role` | string | — | `ci_band` (two traces, `meta.band_edge` `lower` then `upper`, both labelled `<width>% confidence interval · <years> yr record` with the width in percent `%g` and the record length to one decimal), `arf_preview` (only with a factor), `mean`, `fit` (two traces, `meta.segment` `published` then `extrapolated`), `a14_lower`, `a14_upper`, `a14_whiskers`, `a14_mean` (with `meta.anchor_index`) |
| `data[].meta.layer` | string | — | The toggle group: `band`, `arf`, `mean`, `fit`, `a14b`, `a14` |
| `layout` | object | — | The axes (`xaxis` on z, `xaxis2` return periods, `yaxis` log depth), the `extrapolated_zone` and `published_limit` shapes at AEP 1E-3, and their two labels, each with `meta.role` |
| `meta.units`, `meta.duration_hours` | string, float | —, h | Depth units and the fitted duration |
| `meta.arf_factor` | float or null | fraction | The areal-reduction factor at the fitted duration |
| `meta.ci_width`, `meta.record_length`, `meta.realizations` | float, float, integer | fraction, years, — | The estimate's interval, record length and set count |
| `meta.method_label` | string | — | `linked-MVN`, `MVN` or `bootstrap` |
| `meta.cells_count` | integer | — | Sampled cells |
| `meta.series` | object | AEP, —, depth | `aeps`, `z`, `mode`, `mean`, `lo`, `hi` on the display grid: 161 nodes uniform in z from AEP 0.995 to 1E-8 merged with the curve model's 39-node ladder and the published AEPs, de-duplicated at eight significant digits, descending |
| `meta.a14` | object | AEP, —, depth | The published row: `aeps`, `z`, `mean`, `lower`, `upper`, `anchor_index` |
| `meta.views` | object | —, depth | `fit` (down to AEP 1E-5) and `full` (to 1E-8): `x_range`, `y_range` |
| `meta.ticks` | object | — | `fit`, `full`, `narrow_fit`, `narrow_full`: `{aep, z, label, return_period}` per tick |
| `meta.titles` | object | — | `wide` and `narrow` axis titles |
| `meta.readout_rows` | array of integer | — | Display-grid indices of the published AEPs |
| `meta.default_layers` | object | — | Per view, the layers shown by default |

Labels follow the formats of `format_aep` and `format_return_period`.

### 20.2 Tabular results (`tabular-results.json`, `stochastics.frequency.tabular-results`)

| Field | Type | Units | Meaning |
|---|---|---|---|
| `units`, `ci_width`, `arf_factor`, `realizations` | string, float, float or null, integer | —, fraction, fraction, — | As in Section 20.1 |
| `rows` | array of object | — | One per curve ordinate: `aep`, `return_period` (text), `mode`, `ci_lower`, `ci_upper`, `mean`, `arf_preview` (mean × factor, or null) |
| `comparison` | array of object | — | One per published AEP: `aep`, `return_period`, `a14_lower`, `a14_mean`, `a14_upper`, `fit` (the parent's quantile), `ci_lower`, `ci_upper` (the stored ensemble's 5 and 95 percent quantiles: always the 90 percent interval), `atlas14_width`, `fitted_width`, `ratio` (fitted over published) and `anchor` (boolean) |
| `tail` | array of object | — | The `rows` fields at AEP 1E-3 to 1E-8 by decades |
| `parameter_summary` | object | — | Per `location`, `scale`, `shape`: `min`, `max`, `mean`, `sd` (n − 1), `skew` (moment, n) over the valid stored sets |
| `parameter_preview` | array of [integer, float, float, float] | — | The first 100 valid stored sets, `[set, location, scale, shape]`, numbered from 1 |

Depths are in `units`; percentiles across sets are Type 7.

### 20.3 Parameter sets (`parameter-sets.csv`)

CSV with the header `set,location,scale,shape` and one row per valid stored set of the
curve model's ensemble, numbered from 1, values formatted `%.17g`, LF endings. The GEV
parameters are Hosking's (ξ, α, κ), in depth units. The CSV carries no contract fields;
its format is fixed within this version.

### 20.4 Cells (`cells.geojson`, `stochastics.frequency.cells`)

A GeoJSON FeatureCollection in CRS84 with `contract` and `version` beside `features`,
coordinates rounded to six decimals.

| Feature property | Type | Units | Meaning |
|---|---|---|---|
| `role` | string | — | `cell` (a square Polygon of the cell size around the cell centre) or `boundary` (the outline, last, when known) |
| `latitude`, `longitude` | float | degrees | The cell centre |
| `weight` | float | fraction | The cell's normalized averaging weight (Section 15.2) |
| `coverage` | float | fraction | The cell's share inside the boundary: the exact covered fraction, clipped at 1 (a full cell can read 1 + 2E-10 in binary floating point); not scaled to the best-covered cell, so a boundary with no full cell reads below 1 everywhere |
| `depth_1pct` | float | depth | The fitted duration's mean depth at AEP 0.01 |
| `depth_1pct_by_duration` | array of float | depth | Every duration's mean depth at AEP 0.01, in table order |
| `source` | string | — | `downloaded`, `cache`, or `reused` (a sibling duration) |

The `boundary` outline is simplified at 120 m in EPSG:5070 with topology preserved and
transformed back; it is for display only, and its rings are closed and exterior rings
counter-clockwise.

### 20.5 DDF view (`ddf.json`, `stochastics.frequency.ddf-view`)

| Field | Type | Units | Meaning |
|---|---|---|---|
| `durations_hours` | array of float | h | Ascending |
| `aeps` | array of float | AEP | Descending |
| `mean`, `lower`, `upper` | array of array of float | depth | Durations × AEPs, the published 90 percent bounds averaged as Section 15.1 states |
| `units` | string | — | `in` or `mm` |
| `dataset` | object | — | The table's flattened vintage entries (Section 15.2), sorted keys |
| `cell_count`, `weight_fingerprint` | integer, string | — | The sampling provenance |
| `fitted_duration_hours` | float | h | The row the curve was fitted to |

## 21. HUC-2 boundary asset

`stochastics.frequency.huc2` detects the HUC-2 region with a bundled layer, package
data rather than an exchange artifact: `frequency/data/wbd_huc2_conus.geojson` and its
provenance manifest `frequency/data/wbd_huc2_conus.json`. The one-off recorder is
`verification/python/tools/record_wbd_huc2.py`, which reads the network and is run by
hand.

The layer is a compact GeoJSON FeatureCollection (no whitespace), CRS84, one feature
per region 01–18, sorted by `huc2`, with properties `huc2` (two-digit code) and `name`
(the WBD region name). Each region is the USGS Watershed Boundary Dataset HU2 polygon,
generalized by the service at 0.001 degrees, simplified with topology preserved at 0.01
degrees, and rounded to four decimals. The WBD is public domain.

| Manifest field | Type | Units | Meaning |
|---|---|---|---|
| `source_url` | string | — | The map-service query endpoint |
| `retrieved_utc` | string | — | Retrieval time, ISO 8601 UTC |
| `layer` | string | — | The layer and the server generalization |
| `tolerance_degrees` | float | degrees | The local simplification tolerance |
| `feature_count` | integer | — | 18 |
| `sha256` | string | — | SHA-256 hex of the layer file's bytes |

The test suite checks the digest. Detection projects the boundary and the regions to
EPSG:5070 and picks the region holding the largest area share; at a share of 0.98 or
less it warns (the 0.01-degree simplification moves borders by about 1 km). The warning
says the boundary straddles regions when other regions hold at least as much of the
remaining area as lies outside every region, and otherwise that part of the boundary lies
outside regions 01–18 (a coastline or the national border); it states both shares. The asset carries no contract identifier: a regenerated layer is
a new package release, recorded in the change log with its new digest, and the manifest
fields above stay fixed; fields may only be added.

## 23. Prepared kernels cache (`stochastics.transposition.prepared-kernels` 1.3)

The prepared state of the storm-response
kernels, the exact enumeration, the enumerated-depth design and the analyzer's diagnostic sweep:
`stochastics.transposition.prepared.save_prepared` writes it, `load_prepared` restores the
kernels and the enumeration, `load_prepared_bundle` restores those, the design and the sweep,
`read_prepared_manifest` reads its manifest. The catalog stays separately bound (the catalog
blob, Section 9): the cache holds the derived state of `ResponseKernels.prepare`, optionally
the arrays of a whole-block `TranspositionEnumeration`, optionally (version 1.1) the
prepared tables of an `EnumeratedDepthDesign` cut from that enumeration, and optionally
(version 1.2) the analyzer's sweep products (`StormTranspositionAnalyzer.prepare_sweep`: the
per-storm best placements and depths, the point-depth maximum and the overlap diagnostic at one
alpha level count, the analyzer state), so a restore performs no time collapse,
no footprint filter, no depth enumeration, no cutting and no placement sweep. Seeds and event
counts are deliberately outside the cache. Version 1.1 added the design members and the
`has_design`, `design` and `design_fingerprint` manifest fields; version 1.2 adds the sweep
members and the `has_sweep` and `sweep_alpha_level_count` fields; version 1.3 adds the storms'
block scans (`storm_depth_scans`, `has_depth_scans`), so a restore lets the catalog validate
without reading a block; a 1.0, 1.1 or 1.2 file is a valid 1.3 file without the members it lacks.
`cached_prepared` keeps one file per binding fingerprint (23.3) in a folder,
`<binding fingerprint>.prepared.npz`.

### 23.1 File

One file, by convention `<name>.prepared.npz`: an uncompressed ZIP archive whose members are
`.npy` files (format version 1.0, no pickled objects) named `<member>.npy`, the arrays below
in the listed order and `manifest` last, each written with ZIP64 headers (a member may exceed
2 GiB) and dated 1980-01-01T00:00:00 with host system 3 and permissions 0644, so equal
preparations give identical bytes on every platform. The file is published by atomic
replacement of a sibling temporary file.

| Member | dtype | Shape | Meaning |
|---|---|---|---|
| `watershed_rows`, `watershed_columns` | int64 | `(n,)` | The watershed cells' grid rows and columns, in mask order |
| `watershed_weighted` | float64 | `(n,)` | The mask weights times the climatology adjustment at each cell (the weight alone without one) |
| `watershed_weight_sum` | float64 | `(1,)` | The plain weight sum (no climatology), summed in mask order |
| `watershed_bounding_box` | int64 | `(4,)` | `min_row, max_row, min_column, max_column` of the covered cells |
| `sub_basin_offsets` | int64 | `(s + 1,)` | CSR offsets of the sub-basin caches |
| `sub_basin_rows`, `sub_basin_columns` | int64 | `(sum of cells,)` | The sub-basin cells' rows and columns, by sub-basin |
| `sub_basin_weighted` | float64 | `(sum of cells,)` | The sub-basin weights times the climatology adjustment |
| `sub_basin_weight_sums` | float64 | `(s,)` | Each sub-basin's plain weight sum |
| `collapsed_offsets` | int64 | `(m + 1,)` | CSR offsets of the collapsed fields |
| `collapsed_values` | float64 | `(sum of footprint cells,)` | Each storm's block summed over time, step by step in time order, footprint-flat (row-major) |
| `placement_offsets` | int64 | `(m + 1,)` | CSR offsets of the composed placement sets |
| `placement_values` | int64 | `(sum of set sizes,)` | Each storm's composed placements, strictly increasing; an empty segment for a storm whose set is the region's own (`placement_shared`) |
| `placement_shared` | bool | `(m,)` | True for a storm whose footprint excludes nothing, whose set is the region's placement array by reference |
| `sub_basins_outside_watershed` | int64 | `(k,)` | The sub-basin indices whose bounding boxes escape the watershed's (a validation error) |
| `storms_without_placements` | int64 | `(k,)` | The storm indices whose composed sets are empty (a validation error) |
| `storm_depth_scans` | int64 | `(m,)` | Present with `has_depth_scans` (version 1.3): each storm's first invalid (NaN, infinite or negative) flat block index, or -1 |
| `enumeration_offsets` | int64 | `(m + 1,)` | Present with `has_enumeration`: the per-storm segment offsets |
| `enumeration_depths` | float64 | `(pairs,)` | The enumerated depths, ascending within each segment |
| `enumeration_placements` | int64 | `(pairs,)` | The placements parallel to the depths (ties ordered by placement) |
| `enumeration_best_depths` | float64 | `(m,)` | The per-storm best depths (NaN for an empty set) |
| `enumeration_best_placements` | int64 | `(m,)` | The per-storm best placements (-1 for an empty set) |
| `design_configuration` | float64 | `(3,)` | Present with `has_design`: the strata count K, the shallow and the deep tail mass |
| `design_tail_mass_targets`, `design_boundaries` | float64 | `(K - 1,)` | The tail-mass targets (descending) and the realized cut depths (ascending, enumerated pair depths) |
| `design_masses` | float64 | `(K,)` | The nominal stratum masses (stratum 0 absorbs the residual) |
| `design_pair_counts` | int64 | `(K,)` | The pairs per stratum |
| `design_member_offsets`, `design_member_values` | int64 | `(K + 1,)`, `(members,)` | CSR of each stratum's member storms (those with an in-band pair), ascending |
| `design_slice_bounds` | int64 | `(m, K + 1)` | Per storm, its positions into the enumeration arrays; columns s to s + 1 span its stratum-s pairs |
| `design_base_tables` | float64 | `(members,)` | Each stratum's cumulative conditional-mass selection table, parallel to its members (the member CSR's offsets) |
| `design_placement_offsets`, `design_placement_values` | int64 | `(members + 1,)`, `(sum,)` | CSR, by stratum then member, of the in-band placement lists (ascending); an empty segment for a shared list |
| `design_placement_shared` | bool | `(members,)` | True for a member whose band holds every placement of the storm: its list is the kernels' composed placement set by reference |
| `sweep_integers` | int64 | `(4,)` | Present with `has_sweep`: the alpha level count L, the storm and the placement attaining the empirical ceiling `C_geom` (-1 when no storm has a placement), and the storm attaining the point-depth maximum |
| `sweep_scalars` | float64 | `(2,)` | `C_geom` (the largest per-storm best depth) and the point-depth maximum `D_max` |
| `sweep_best_depths`, `sweep_best_placements` | float64, int64 | `(m,)` | Each storm's best-placement basin-average depth over its composed set (NaN for an empty set) and that placement (-1) |
| `sweep_valid_placement_counts` | int64 | `(m,)` | Each storm's composed placement count |
| `sweep_alpha_levels`, `sweep_alpha_values` | float64 | `(L,)` | The overlap diagnostic's levels (linear from the median to the maximum point depth) and estimates (NaN where no storm qualifies) |
| `sweep_alpha_qualifying_counts` | int64 | `(L,)` | The qualifying storms behind each estimate |
| `manifest` | uint8 | `(bytes,)` | The UTF-8 bytes of the canonical JSON manifest (Section 0) |

### 23.2 Manifest

| Field | Type | Meaning |
|---|---|---|
| `contract`, `version` | string | identifiers |
| `algorithm` | string | `passrain-collapse-v1`: the identity of the preparation arithmetic |
| `generator`, `generator_version` | string | `stochastics` and its version (readers do not check it) |
| `catalog_content_fingerprint` | string | The bound catalog's content fingerprint (Section 9.3) |
| `binding_fingerprint` | string | The binding identity of 23.3 |
| `storm_count`, `watershed_cell_count`, `placement_count`, `sub_basin_count` | integer | The counts the arrays are sized by |
| `has_enumeration` | boolean | Whether the enumeration members are present |
| `has_design` | boolean | Version 1.1: whether the design members are present (absent in 1.0 files: false); requires `has_enumeration` |
| `design` | object | With `has_design`: the design's configuration dictionary (`type` `EnumeratedDepthDesign`, `strata_count`, `shallow_tail_mass`, `deep_tail_mass`) |
| `design_fingerprint` | string | With `has_design`: the stratification fingerprint (SHA-256 of the `STRATIFICATION_SALT` (a fixed hash constant, Section 0.1) stream of the configuration, boundaries, masses and pair counts) |
| `has_sweep` | boolean | Version 1.2: whether the sweep members are present (absent in earlier files: false) |
| `sweep_alpha_level_count` | integer | With `has_sweep`: the alpha level count the sweep was built with (an analyzer binds the sweep only at that setting) |
| `has_depth_scans` | boolean | Version 1.3: whether `storm_depth_scans` is present (absent in earlier files: false). A reader that restores the scans makes them the storms' block-scan results, bound to the catalog by its content fingerprint, and refuses a scan that disagrees with one the storm already holds |
| `arrays` | object | Per array member: `dtype`, `shape` (a list) and `sha256` of its `.npy` bytes |

### 23.3 Binding fingerprint

The SHA-256 of a canonical little-endian stream (the appenders of
`stochastics.identity.CanonicalStream`): the string `stochastics.prepared-kernels.v1`
and the catalog content fingerprint (each as an int32 byte length followed by the UTF-8
bytes); the watershed mask as its cell count (int32), then each cell index (int64) with its
weight (double), then its total area (double); the placement region as its anchor row and
column (int64), its coverage tolerance (double), its placement count (int32) and its
placements (raw int64); the sub-basin count (int32) followed by each sub-basin mask as the
watershed. `stochastics.transposition.prepared.binding_fingerprint` computes it.

### 23.4 Reader obligations

A reader MUST reject a file whose `contract`, major `version` or `algorithm` differs, whose
`catalog_content_fingerprint` is not the fingerprint of the catalog it binds, whose
`binding_fingerprint` is not the fingerprint recomputed from the masks and region it binds,
whose member list differs from `arrays`, or whose any member does not reproduce its recorded
`dtype`, `shape` and `sha256`; it MUST then rebuild the preparation rather than reuse the
file. A restored placement set marked shared is the region's own placement array. A
restored enumeration's segments MUST hold exactly the restored placement sets (the same
placements per storm, in any order), and a writer MUST refuse an enumeration whose segments
do not hold the kernels' placement sets. A file with `has_design` MUST also have
`has_enumeration`; a reader MUST reject a stored design whose `design_configuration` differs from
the manifest's `design`, whose slice bounds are not the stored enumeration's cuts at the stored
boundaries, whose pair counts, members or masses are not the ones those slice bounds give (the
masses by the preparation's arithmetic, bit for bit), whose recomputed fingerprint is not
`design_fingerprint`, whose tables are not the ones its members and ratios build, or whose
placement lists are not each member's in-band placements in ascending order; a shared placement
list is the restored kernels' placement set. A reader MUST reject a stored sweep whose
`sweep_integers` alpha level count differs from the manifest's `sweep_alpha_level_count`, whose
arrays are not sized by the storm count and that level count, whose placement counts are not the
restored placement sets' sizes, whose best placement of a storm is not in that storm's set (or
whose storm without placements records a best pair), whose best depth does not re-evaluate bit for
bit on the restored kernels, or whose ceiling is not its storm's best pair; the overlap products
are taken as stored (they need the favorable-placement sweep). The tail-mass targets and the boundaries are taken
as stored (the targets pass through `exp` and `log`). A writer MUST store the design's own
enumeration, and every enumeration a writer stores or a design is cut from MUST reproduce the
kernels' depths (the implementation re-evaluates each storm's shallowest, deepest and best pair). The restored design is bound to the restored kernels and refuses to
prepare over another binding or after a configuration change (the cache is rebuilt instead); its
member ratios are rederived as the in-band count over the storm's placement count.

## 24. Storm pattern templates (`stochastics.transposition.pattern-templates` 1.0)

The portable storm pattern set: the specified sub-basin hyetographs a
rainfall-frequency recipe scales to sampled basin-average magnitudes. Under the event recipe
(Section 30) the sampling decisions are made in this package: it picks the pattern and computes the
scale factor from a pattern summary (each pattern's weight, eligible months and peak
critical-duration depth on the model's grid), and whoever holds the patterns (a model, or this package when it holds the templates) applies the scale.
`stochastics.transposition.templates.PatternTemplates.write` writes it, `PatternTemplates.read`
reads it; `PatternTemplates.from_storm_templates` builds it from the fixed-basin AORC templates of
the basin-forcing products and `PatternTemplates.from_historic_patterns` from extracted catalog
storms. The adapter that binds a file's templates to a basin model (checking the sub-basin
names and areas, converting millimetres and inches to the model's unit system) is outside this
contract.

### 24.1 File layout

One uncompressed ZIP archive (`.npz`) holding exactly three NumPy `.npy` (format 1.0, C order,
no pickled objects) members, each stored with the date 1980-01-01 00:00:00, create system 3 and
external attributes `0o644 << 16`, in this order:

| Member | dtype | shape | Content |
|---|---|---|---|
| `manifest.npy` | `uint8` | (bytes,) | the canonical JSON manifest (Section 0) |
| `values.npy` | `<f8` | (sub-basins, total steps) | row `s` is sub-basin `s`'s incremental depths, the templates' series concatenated in template order |
| `offsets.npy` | `<i8` | (templates + 1,) | template `i` spans columns `offsets[i]` to `offsets[i + 1]`; `offsets[0]` is 0 and the last is the column count |

Identical templates write identical bytes; the file carries no wall-clock time.

### 24.2 Manifest

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.transposition.pattern-templates`, `1.0` |
| `depth_units` | the declared units of every value (`mm` or `in` bind to a basin model) |
| `scaling_mode` | `entire_pattern` or `peak_duration_window`: where a sampled magnitude's common factor applies |
| `sub_basins` | per row of `values`, in order: `name` (distinct, nonblank) and `area_m2` (the physical area in square metres, or null when unknown) |
| `templates` | per template, in order: `name` (distinct), `start` (the first interval's start, naive UTC `YYYY-MM-DDTHH:MM:SS`), `step_hours` (one of 1/60, 5/60, 0.25, 0.5, 1, 6, 12 or 24), `interval` (its token: `one_minute`, `five_minute`, `fifteen_minute`, `thirty_minute`, `one_hour`, `six_hour`, `twelve_hour`, `one_day`), `steps`, `offset` (its first column), `weight` (positive, finite), `eligible_months` (twelve booleans, January first, at least one true) |
| `provenance` | the producer's JSON object (the AORC producer records `producer`, `duration_h` and `core_offset_h`) |
| `arrays` | per array member (`values`, `offsets`): its `dtype`, `shape` and the SHA-256 of its `.npy` bytes |

Values are finite and nonnegative. A reader MUST reject a file whose `contract` or major `version`
differs, whose member list is not exactly the three members, whose array member does not
reproduce its recorded `dtype`, `shape` and `sha256`, or whose offsets do not start at 0, increase
strictly, end at the column count, and agree with each template's `offset` and `steps`.

## 25. Parameter ensemble (`stochastics.numerics.parameter-ensemble` 1.0)

The interchange of a distribution's parameter sets: the ensemble a frequency curve imports in place
of its own sampler (`FrequencyCurve.estimate_ensemble`), a parameter-uncertainty product of
RMC-BestFit or another fitting tool, or the stored ensemble of an estimated curve.
`stochastics.frequency.ensemble.ParameterEnsemble` writes and reads every form.

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.numerics.parameter-ensemble`, `1.0` |
| `family` | the Numerics `UnivariateDistributionType` name (`GeneralizedExtremeValue`, `Gumbel`, `LogPearsonTypeIII`, ...) |
| `parameter_names` | the family's Numerics parameter names, in Numerics order (for the GEV `Xi`, `Alpha`, `Kappa`, Hosking's shape sign) |
| `values` | the parameter sets, one array of doubles per set in `parameter_names` order |
| `weights` | one finite, non-negative weight per set, or null for unweighted sets (digested with weight 0) |
| `source` | free provenance text (not hashed) |
| `base` | `LogNormal` and `LogPearsonTypeIII` only: the logarithm base the parameters are in (finite, greater than one); absent means 10, the Numerics default; not hashed. The other families' records hold no `base` |
| `digest` | the lower-hex SHA-256 the reference `FrequencyCurve` records as its `EnsembleDigest`: per set, the values in .NET `G17` text joined by `|`, then `;` and the weight in `G17` (0 for a set without a weight), then LF; the whole text hashed as UTF-8 |

The JSON form is one object with these fields (Section 0's rules for numbers; written with one-space
indentation and a final LF). The CSV form has a header row of the parameter names (and `Weight`
when the ensemble is weighted) and one row per set in shortest round-trip text; the Parquet form has
one float64 column per parameter (and `Weight`), with `contract`, `version`, `family`, `source` and
`digest` (and a log family's `base`) in the schema's key-value metadata. A reader of the JSON form MUST reject a record whose
`contract` differs or whose `version` is not `1.0`, whose `values` rows do not all hold `len(parameter_names)` finite numbers, or whose
recorded `digest` does not equal the digest of its sets and weights. A reader MUST evaluate a log family's sets in
the record's `base`, reading a record without one (every record written before the field) as base 10, and MUST
reject a `base` on any other family or a `base` that is not finite and greater than one. The CSV form carries no
base; its reader takes the base as an argument (default 10). A tabular parameter-set export
(RMC-BestFit's) is read through a per-family column map that accepts the Numerics names and their
common synonyms (`Location`, `Scale`, `Shape`, `Mu`, `Sigma`, `Gamma`, ...) and an optional `Weight`
column; that export's own layout is not part of this contract.

## 26. Frequency curve (`stochastics.frequency.curve` 1.0)

The JSON record of a `FrequencyCurve` (`stochastics.frequency.curve`): a parent distribution with
its knowledge-uncertainty configuration and, once estimated, its summary. It replaces an XML form; the Atlas 14 curve's files carry it as `frequency-curve.json` (Section 19.1).

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.frequency.curve`, `1.0` |
| `id`, `name`, `description` | the identity (a random UUID drawn at construction) and display members, outside the content hash |
| `variable`, `unit_system`, `duration_hours`, `depth_basis` | the quantity (`PrecipitationDepth`, `AverageFlow`, `Volume`, ...), `USCustomary` or `Metric`, the duration in hours, `Point` or `BasinAverage` |
| `parent` | the parent distribution: `family` (as in Section 25) and `parameters`, and for `LogNormal` and `LogPearsonTypeIII` `base`, the logarithm base, whatever its value (a record without it takes base 10) |
| `is_uncertain`, `method`, `draw_design` | whether the curve samples parameter uncertainty; `AsymptoticNormal`, `LinkedAsymptoticNormal` or `Bootstrap`; `SimpleRandom` or `LatinHypercube` |
| `effective_record_length`, `estimation_method`, `realizations`, `prng_seed`, `confidence_interval_width` | the sampler's settings: the record length in years (10 to 10,000; the width-matching solve's result, never a catalog equivalent record length), the bootstrap's estimation method, the number of parameter sets, the seed, the two-sided interval width |
| `probability_ordinates` | the annual exceedance probabilities of the summary, strictly decreasing, each in [1e-9, 0.999] (default the 39-node ladder from 0.99 to 1e-8) |
| `ensemble_imported`, `imported_ensemble`, `ensemble_digest` | whether the sets were imported; the imported ensemble as a Section 25 record (null otherwise); its digest (empty for a sampled ensemble) |
| `results` | null, or the estimate on the ordinates: `mode_curve`, `mean_curve` (null for a certain curve), `confidence_intervals` (rows of lower and upper), `parameter_sets` (the stored sets), NaN written as null |
| `estimation_warnings` | the estimate's warnings, in order |

The record is written with one-space indentation and a final LF. The content hash
(`FrequencyCurve.content_hash`) is the SHA-256 of the canonical JSON (Section 0) of the configuration
fields of this table (`variable` to `probability_ordinates`, with `ensemble_imported` and the imported
ensemble's digest), never of the identity, display or derived members; it is not a hash of an XML form. A reader MUST reject a record whose `contract` or `version`
differs (a record that names neither is read as 1.0), a record that declares an imported ensemble without one, or a recorded
`ensemble_digest` that does not match the imported sets; a missing configuration field takes the
curve default (`LinkedAsymptoticNormal`, `LatinHypercube`, 150 years, 10,000 sets, seed 12345, width
0.9).

### 26.1. Supplied magnitude table (`stochastics.frequency.tabular` 1.0)

The `TabularFrequencyCurve.to_json`/`from_json` record is a deliberate additive 1.0
contract in the existing frequency-record family. Its identifier is registered in
the persisted-format inventory even though this companion was introduced after
the package rename. No existing identifier or artifact is changed. The
[supplied magnitude reference](supplied-magnitude.md) specifies the qualified
Uniform and shared-standard-deviation base-10 LogNormal construction subset and
the explicit refusals; the general owner's distribution capabilities do not
broaden that supplied-input acceptance contract.

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.frequency.tabular`, `1.0`; the reader requires both exact values |
| `id`, `name`, `description` | persistent UUID and display members, excluded from scientific content identity |
| `variable`, `unit_system`, `duration_hours`, `depth_basis` | owner quantity, units, duration and depth-basis descriptors as in Section 26 |
| `curve.x_values` | strictly increasing representable non-exceedance nodes in (0, 1) |
| `curve.distributions` | one distribution record per node: family and parameters, including logarithm base when applicable |
| `source_aeps` | original floating-point exceedance nodes; the reader requires `1 - source_aeps` to equal `curve.x_values` exactly, preserving source AEPs without inverse reconstruction |
| `confidence_interval_width` | reporting-only two-sided interval width strictly between 0 and 1 |

The writer emits compact JSON with sorted keys, finite numeric values, and no
appended newline. A single caller-assigned percentile applies to every node.
The point curve is the co-monotonic median, not an expected E[F] mean curve; the
reporting interval uses percentiles `(1-width)/2` and `(1+width)/2`. The owner's
scientific content hash covers the descriptors and `curve` from `to_dict`, with
`id`, `name`, and `description` removed. It excludes reporting interval width
and the redundant original AEP representation. The raw numeric source
definition and raw editor text remain separate provenance artifacts; their
identity must not be represented as this scientific content hash. An uncertain
table carries no extension policy; the supplied facade refuses its extension.

## 27. Areal reduction table (`stochastics.frequency.arf-table` 1.0)

The bundled NUREG/CR-7271 areal-reduction factors (`frequency/data/nureg_cr7271_arf.json`) that
`stochastics.frequency.arf_table.estimate_factor` reads. It is derived from the digitized NUREG/CR-7271 table (`nureg_cr7271_arf.csv`), and a test pins the two together
value for value.

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.frequency.arf-table`, `1.0` |
| `source`, `derived_from`, `notes` | the publication, the digitization and the derivation, as text |
| `point_anchor_square_miles` | the area at and below which the factor is 1 (10 square miles) |
| `areas_square_miles` | the tabulated areas, ascending (400, 2,000 and 10,000) |
| `regions` | the eighteen HUC-2 regions in code order: `code` (`01` to `18`) and `name` (the `Huc2Region` member name) |
| `tables` | per table key (`average_ams_one_day`, `ten_year_one_day`, `hundred_year_one_day`, `hundred_year_two_day`, `hundred_year_three_day`): `duration_hours`, `return_period` and `factors`, one row of factors per region in region order, one factor per tabulated area |

A factor at an area interpolates linearly in the natural logarithm of the area from the point
anchor's factor of 1 through the tabulated areas, is 1 at or below the anchor and holds the largest
area's value beyond it (with a warning). A basin's duration curve takes the hundred-year tables: the
one-day factor at 6, 12 and 24 hours, the two-day at 48 and the three-day at 72 and 96 hours, linear
in duration between the nodes; a duration beyond 72 hours holds the three-day value, with a warning. The package reads only its bundled
record and refuses one whose `contract` or `version` differs; the shape (one row of factors per region, one
factor per tabulated area) and every value are pinned by its tests against that CSV.

## 28. Storm-transposition sampling products (`stochastics.sst.*` 1.1)

The portable products of the event samplers (`stochastics.sampling`): what a response model outside
the package needs to route sampled events and annualize their responses. Each product is a directory holding `manifest.json` (canonical
JSON, Section 0) and the uncompressed NumPy archives it names; the writers refuse a non-empty target
directory, and every archive is described in the manifest by `file`, `sha256` and per-column `shape`
and `dtype`, which the reader checks.

| Contract | Writer | Scope (`weight_scope`) | Archives |
|---|---|---|---|
| `stochastics.sst.preparation` | `export_preparation` | `iid-event` | `arrays.npz` (band and storm summaries, observed fixed-basin summaries when supplied) and optional `pairs-NNNNN.npz` chunks of every (storm, placement) pair's depth, band and nominal and proposal probabilities |
| `stochastics.sst.events` | `export_events` | `iid-event` | `arrays.npz` (one row per sampled event, the 18 columns of `EVENT_COLUMNS`) and `support.npz` (the selected pairs' support rows) |
| `stochastics.sst.annual-maxima` | `export_annual_maxima` | `annual-maximum` | `arrays.npz` (one row per year: pattern identities, the annual CDF probability, the uncensored GEV depth, the target depth and multiplier, the annual likelihood ratio and its logarithm; pair index -1 for an empty year) and `support.npz` |
| `stochastics.sst.parent-events` | `parent_strata.export_parent_events` | `iid-event`, `annual-maximum`, `fixed-quota-event` or `fixed-quota-annual` | `arrays.npz` (the 14 columns of `PARENT_COLUMNS`) and `support.npz` |

The manifest records `contract`, `version` (`1.1`; a reader also accepts `1.0`), `weight_scope`,
`arrival_rate`, `depth_units`, `critical_duration_hours`, the bands (index, nominal and proposal
probabilities, parent CDF bounds, catalog depth range, pair count), the parent (its interpretation, its
definition as XML text with CRLF line breaks, the resolved law and its threshold,
scale, hydrologic shape and upper endpoint, the reference and operative arrival rates, the no-event
probability), the storm multiplicities, the pair count, the catalog (fingerprint, record years, rates
and their source, exposure sum, durations and every storm's date, steps, exposure, source depth and
cell, and footprint), `identities` (the catalog, rainfall, metric, binding and sampling fingerprints
and the SHA-256 of the exposures, the parent and rate, and the proposal), `record_count`,
`provenance`, the observed-basin, calibration and diagnostics blocks of a preparation (non-finite
numbers written as `{"nonfinite": ...}`), and `semantics`, the text of the weights' meaning. A
selection-weighted catalog adds `selection_weight` to every storm and `selection_weight_source` to the
catalog, its weights join the hashed exposures identity, and a preparation adds the column
`storm_selection_weights` to `arrays.npz`; its pair masses are those of the law `q` (Section 9.3). A catalog
without weights writes none of these, byte for byte.

A reader MUST reject a product whose `contract` or `version` it does not know, whose `weight_scope`
is not its contract's, whose archive file escapes the directory or does not match its descriptor, or
whose columns differ from the versioned schema. The weights' scopes are distinct and never mixed:
IID event likelihoods annualize through consumer-owned Poisson counts at the manifest's
`arrival_rate` (`stochastics.sampling.annual.accumulate_years`), annual products carry one
draw per year, and fixed-quota rows carry their stratum's contribution. Source dates describe
patterns, not simulated occurrence times; observed basin statistics are never inferred from catalog
depths. Reading needs only Python and NumPy.

The event recipe (Section 30) adopts these weight scopes unchanged, adds `nominal-year` for
resampled-record chains, and carries the same sampled events as recipe rows; these products remain
readable, and their event arrays convert to and from a recipe (Section 30.8).

## 29. Event-recipe contract family

The materialized-forcing contract is specified in Section 41. The other contracts are the event recipe
and the routed responses in Sections 30 and 31 (with the recipe columns of Section 34), the standalone
forcing-unit, pattern-summary and random-slot documents in Section 32, and the prepared storm patterns in
Section 33.

| Contract | Content |
|---|---|
| `stochastics.forcing.materialized` 1.0 | Immutable variable arrays for a routed event or chain group; Section 41 |

## 30. Event recipe (`stochastics.recipe` 1.0)

The event recipe carries every sampling decision of one stochastic run, for every design: the frequency drivers
(rainfall and volume frequency), the storm-transposition designs (uniform, enumerated-depth, parametric, IID
events and annual maxima) and the resampled-record chains. A model routes its rows and returns routed responses
(Section 31); the post-processor joins the two on the positional `event_index`. `stochastics.recipe` writes and
reads it; the in-memory form is `stochastics.recipe.Recipe`, frozen structs of NumPy arrays with the same column
names and types.

### 30.1 Layout

A recipe is a directory. The writer refuses a non-empty directory, writes every member atomically, and writes
`recipe.json` last, so a directory holding `recipe.json` is complete.

| Member | Form | Rows |
|---|---|---|
| `recipe.json` | canonical JSON (Section 0), no trailing newline | the manifest (Section 30.6) |
| `events-NNNNN.parquet` | Parquet, one file per chunk, five-digit chunk numbers from `00000` | one per event |
| `realizations.parquet` | Parquet | one per realization (one in single-pass modes) |
| `strata.parquet` | Parquet | one per (realization, stratum) |
| `chains.parquet` | Parquet | one per resampled-record chain |
| `patterns.parquet` | Parquet | one per pattern summary the decisions were made against |
| `units.parquet` | Parquet | one per forcing unit |
| `slots.parquet` | Parquet | one per model-held random slot |
| `secondary-patterns-<hex>-<occurrence>.parquet` | Parquet, one per copula-linked secondary, named by its content token `<hex>#<occurrence>` with `#` written as `-` | one per pattern summary of that secondary's own hydrograph set |

Every fixed member is written, empty when unused; a secondary pattern member is written only for a secondary the
recipe stores, so a recipe without copula-linked secondaries has exactly the fixed members. Each Parquet file
carries the key-value metadata `contract` (`stochastics.recipe`), `version` (`1.0`), `recipe_fingerprint`, `member`
(`events`, `realizations`, `strata`, `chains`, `patterns`, `units` or `slots`, and `secondary_patterns:<token>` for
a secondary pattern member) and `chunk` (the chunk number, `-1` for the side tables), is written
with format version 2.6, zstd compression, no dictionary encoding and statistics, and carries no time stamp:
rewriting a recipe reproduces every file byte for byte with the same pyarrow version. Only the nullable column
kinds have nullable fields.

Column kinds: `int8`, `int32`, `int64`, `float64`; `string` and `binary` (nullable where marked `?`);
`float64[12]` and `bool[12]` (Arrow fixed-size lists; January first); `list<int32>` and `list<float64>`.
A reader MUST reject a file whose `contract` is not `stochastics.recipe` or whose major version it does not
implement, MUST ignore columns it does not know, and MUST reject a known column of another type.

### 30.2 Event rows

Rows are ordered by strictly increasing `event_index`. Core columns (every design):

| Column | Type | Meaning |
|---|---|---|
| `event_index` | int64 | `r * E + e` (realization r, E events per realization, event e); **the join key of the responses** |
| `realization_id` | int32 | r (0 in `PointEstimate` and `Predictive`) |
| `event_in_realization` | int32 | e |
| `stratum_id` | int32 | bin, stratum or parent band; -1 when unstratified |
| `weight` | float64 | the event's weight, read under the manifest's `weight_scope`; finite, non-negative |
| `log_weight` | float64 | the log importance ratio for `iid-event` and `annual-maximum` scopes; 0 otherwise |
| `status` | int8 | 0 route; 1 skipped, non-exceeding **mass** outside every stratum (the frequency drivers' skip AEP); 2 skipped, non-exceeding **sampled draw** that keeps its stratum (storm transposition's minimum depth; an empty synthetic year); 3 zero mass, weight 0, not routed (an empty band of a catalog bootstrap) |
| `month` | int8 | 1 to 12, the season the model's month logic reads; 0 (no season) only on a row that is not routed |
| `event_start` | int64 | naive .NET ticks of the window start: the anchor date `(anchor_year, month, anchor_day_of_month)` of the grid; 0 with month 0. A rainfall-frequency recipe with event dates writes its event date instead, and a storm-transposition recipe under the storm-date calendar its storm date less the antecedent offset (Section 30.15) |
| `year_id` | int32 | synthetic year of annual and chain structures; -1 otherwise |
| `block_id` | int32 | catalog-year block; -1 otherwise |
| `draw_id` | string, nullable | storm transposition: the Section 10 `event_id` of the row's storm, placement and multiplier under the manifest's `inputs.catalog_fingerprint`; null for the frequency drivers |

Column groups, each column optional unless the design requires it (Section 30.3):

| Group | Columns |
|---|---|
| Magnitude | `nonexceedance` (float64, p in [0, 1] or NaN), `magnitude` (float64, X = F⁻¹(p) before areal reduction), `areal_factor` (float64, positive), `target` (float64: rainfall frequency D = X · ARF; volume frequency the critical-duration mean flow V / (D_c · k_unit)) |
| Pattern | `pattern_id` (int32, a row of `patterns.parquet`), `scale_factor` (float64, λ = target / peak value) |
| Storm transposition | `storm_index`, `placement_index` (int32), `multiplier`, `raw_weight`, `basin_average_depth` (float64), `pair_index` (int64; -1 when unused) |
| Event date | `driver_date`, `driver_position` (int64), `driver_source` (int8), `resampled_date`, `temperature_date` (int64; -1 when the row has none) (Sections 30.11 and 30.15) |
| Realization-scoped values per event (`Predictive` only) | `curve_row` (int32), `seasonality` (float64[12]), `rate_scale`, `lambda_basin` (float64), `multiplicities_ref` (int64), `ku_group` (int32, at least 0) |

Column families, a prefix followed by a non-empty role, token or slot name: `chain__<role>` (int64, a
`chain_id` of `chains.parquet` or -1; roles `primary`, `secondary:<token>`, `met`); per copula-linked secondary
`u2__<token>` (float64 in (0, 1)), `target__<token>`, `scale_factor__<token>` (float64) and `pattern_id__<token>`
(int32, a row of that secondary's pattern member, Section 30.4); per model-held slot `u__<slot>` (float64 in (0, 1)), `seed__<slot>` (int32, at least 1),
`pct__<slot>` (float64 in [1e-12, 1 - 1e-12]) and `row__<slot>` (int32 below the slot's row count);
`variant__<record_id>` (int64, `Predictive` only); and `diag__<name>` (float64 diagnostics, such as the
conditional probabilities of a sampling product).

On a row that is not routed, the magnitude, pattern and storm columns may carry NaN or -1. A routed row carries
finite, non-negative values and valid identities.

`ku_group` names the knowledge-uncertainty draw an event of a `Predictive` recipe belongs to. The events of one
group share every realization-scoped value they carry: the other columns of that group, the `variant__` columns
and the realization-cadence `pct__` and `row__` slot columns. A `Predictive` recipe carrying any of those carries
`ku_group` too, and a reader refuses a recipe without it or with two values in one group (code `ku-group`, the
stable `stochastics.recipe.RecipeValidationError.code`). Like the other realization-scoped event columns,
`ku_group` belongs to `Predictive` recipes only (code `cadence`). A layout that draws per event gives each event its own group (`stochastics.knowledge.outer_loop.per_event_groups`); the
storm-transposition group-balanced layout (Section 30.3) gives G groups an equal share of every stratum.

### 30.3 Designs, scopes and modes

| `design` | Required event columns | Admitted `weight_scope` |
|---|---|---|
| `rainfall-frequency`, `volume-frequency` | the magnitude and pattern groups | `fixed-quota-event` |
| `sst-uniform`, `sst-enumerated-depth` | `storm_index`, `placement_index`, `multiplier`, `raw_weight`, `basin_average_depth` | `fixed-quota-event` |
| `sst-parametric` | `storm_index`, `placement_index`, `multiplier`, `basin_average_depth`, `target` | `fixed-quota-event`, `fixed-quota-annual`, `iid-event`, `annual-maximum` |
| `sst-iid` | `storm_index`, `placement_index`, `multiplier`, `basin_average_depth`, `pair_index` | `iid-event` |
| `sst-annual-maxima` | as `sst-iid` | `annual-maximum` |
| `chain-continuous`, `chain-inflow-events` | at least one `chain__` column | `nominal-year` |

Section 34 states the values and rules of the `volume-frequency` design, the column groups of secondary sources
and the two chain designs.

The weight scopes are those of Section 28 plus `nominal-year` (each synthetic year of a chain weighs one over the
number of years). Under `fixed-quota-event` the weights of each realization sum to 1 (absolute tolerance 1e-9)
for the frequency drivers, `sst-uniform` and every recipe declaring `self-normalized-within-stratum`; under that
normalization the weights of each stratum also sum to its mass. A zero-rate realization (a catalog bootstrap
replicate that drew no storm-bearing year: `lambda_basin` 0 in `realizations.parquet`) carries no events, so its
weights sum to 0 (every row `ZERO_MASS`, every stratum mass 0); in a `Predictive` recipe of balanced knowledge
groups the weights sum to the share of the groups whose `lambda_basin` is positive. `PointEstimate` and `Predictive` recipes hold
one realization; `FullUncertainty` recipes hold realizations 0 to R - 1.

**Cadence.** In `FullUncertainty` the realization-scoped values live in `realizations.parquet` and every event
of realization r uses row r. In `Predictive` each event carries the values of its knowledge draw (its
`ku_group`), so those values move into the event rows (the columns above, `variant__` columns and the
realization-cadence slots) and `realizations.parquet` holds one provenance row. `PointEstimate` recipes carry no
realization-cadence slot columns. A slot column belongs where its slot's cadence and the mode put it, and nowhere
else (code `cadence`). A `Predictive` recipe carries a realization-cadence slot column in its event rows only for
a model that accepts the slot's value per event: its random-slots declaration sets `per_event_seam` (Section
32.3) and the recipe records `inputs.per_event_seam` as `true` (code `cadence-seam`). A percentile or row slot is
never a stream: a recipe that records a derived stream under the name of a declared percentile or row slot is
refused (code `slot-stream-collision`). No event-cadence slot or slot group takes the name of a
knowledge-uncertainty stream (a row of the `knowledge` table of `stochastics.streams`, or a stream the run's
knowledge draws derive): the rainfall and volume generators refuse it with code `slot-stream-collision`, the
storm-transposition generators with `sst-slots`.

**Predictive assembly.** A `Predictive` pass whose events carry `lambda_basin` reads as the mean of its knowledge
groups' conditional annual curves (`stochastics.postprocess.assemble.predictive_mixture`): the events are grouped
by `ku_group` in order of first appearance, each group's weights are renormalized to its total and annualized
with its own rate, and the annual AEP at a level is the mean of the groups' annual AEPs weighted by the groups'
total weights. A reader refuses event rates without `ku_group` and two rates in one group. Grouping by the value
of the rate is not conforming: distinct draws can share a rate (every replicate of a uniform-exposure catalog
bootstrap has rate scale 1).

**Rainfall-frequency generator.** `stochastics.recipe.rainfall.generate_rainfall_frequency` emits
`rainfall-frequency` recipes in all three modes, drawn as the reference rainfall-frequency driver draws them:
`PointEstimate` and `Predictive` in the `stochastics-single-pass-v1` layout, `FullUncertainty` in the
`stochastics-full-uncertainty-v1` layout (one generator per realization and stream, seeded with entry r of the stream's
seed vector). The knowledge-uncertainty values come from `stochastics.knowledge.outer_loop.draw_knowledge`, one
draw per realization in `FullUncertainty` and one per event in `Predictive`. A `Predictive` recipe gives each
event its own knowledge draw (`ku_group` = `event_index`) and carries `curve_row` only for an uncertain curve
and `seasonality` only for a seasonality source; a `FullUncertainty` recipe carries them in
`realizations.parquet`, with the fixed areal factor and the fixed PMF where no source exists.
`configuration.knowledge` records the epistemic `scheme` (`LatinHypercube` or `MonteCarlo`) and the
areal-reduction and seasonality sources. The curve identity is the one Section 30.6 states; a
`FullUncertainty` recipe may carry the holder's level grids in its `assembly` block (Section 30.6), which the
generator records as supplied and never computes.

**Tail bin.** A rainfall- or volume-frequency recipe whose stratification draws its last bin over its full
mass records `"tail_bin": true` in `configuration.magnitude`; the key is absent otherwise, so recipes without it
are unchanged. The last stratum's `nonexceedance` values then lie in `[p_{K-1}, 1)` (at most `1 - 2**-53`) with
equal weights `pi_{K-1} / E_s`, whatever the within-bin rule; the strata table and every other row are those of
the same stratification without the key. A reader admits the last stratum's probabilities up to one only when the
key is present; a holder may bind the stratification without it (the same bins and masses).

**Storm-transposition generators.** `stochastics.recipe.sst.generate_sst_fixed_quota` emits the recipes of the
fixed-quota designs (`sst-uniform`, `sst-enumerated-depth`, and `sst-parametric` with or without parent strata)
through the event loop of the reference storm-transposition driver: E_s events per stratum, stratum-major,
drawn from the `Storms`, `Placements` and, when the design samples multipliers, `Multipliers` streams, in the
`stochastics-single-pass-v1` layout for `PointEstimate` and the `stochastics-full-uncertainty-v1` layout for `FullUncertainty`.
A fixed-quota recipe always declares `fixed-quota-event`; the parent-strata form declares the normalization
`unnormalized`, every other form `self-normalized-within-stratum`. Model-held slots are supplied in
`PointEstimate` and `FullUncertainty`, as event-cadence uniform or seed slots. In full uncertainty, realization r
draws each slot stream from a generator seeded with entry r of the stream's seed vector: one uniform, or one
`Next(1, int.MaxValue)` seed, per event, every event included. An exported event log records the parametric
target as `target_basin_average_depths` (recipe `target`).
`generate_sst_iid`, `generate_sst_annual_maxima`
and `generate_sst_parent_events` run the IID event, annual-maximum and parent-strata samplers, write their
Section 28 products with the existing writers, and convert them by Section 30.8; each recipe declares its
product's scope unchanged (`iid-event`, `annual-maximum`, or any of the four parent-strata scopes). Their uniforms
come from exactly one source. By default Stochastics derives them from the samplers' own streams, one per uniform
column in column order: `IndependentEvents:SeverityBands`, `IndependentEvents:Storms`,
`IndependentEvents:Placements` and `IndependentEvents:Magnitudes` (`INDEPENDENT_EVENT_STREAMS`);
`AnnualMaxima:Probabilities`, `AnnualMaxima:Storms` and `AnnualMaxima:Placements` (`ANNUAL_MAXIMA_STREAMS`); and
`ParentEvents:Strata`, `ParentEvents:Magnitudes` and `ParentEvents:Patterns` (`PARENT_EVENT_STREAMS`). With a
master seed and an event count (years for annual maxima) the layout is `stochastics-single-pass-v1` and column j is
`MersenneTwister(derive_seed(master_seed, name_j)).next_doubles(n)`. The annual CDF column lies in (0, 1): the values of
`AnnualMaxima:Probabilities` are the stream's `next_double` values with exact zeros discarded in stream order. A
fixed-quota parent-strata scope ignores column 0, so `ParentEvents:Strata` is not drawn there and the column holds
zeros. The manifest's `streams` lists the derived streams and the product provenance records the layout, the
streams and the SHA-256 of the uniforms. Caller-supplied uniforms are the explicit override: they take a master
seed as provenance and no event count, and give the recipe earlier releases wrote for them. With `years` in place of an event count, `generate_sst_iid` and the `iid-event` scope of
`generate_sst_parent_events` also decide the Poisson synthetic years: year y holds
`Poisson(λ).ppf(u_y)` events, λ the sampler's operative arrival rate and u_y the y-th `next_double` of
`MersenneTwister(derive_seed(master_seed, s))` with s = `IndependentEvents:YearCounts` or
`ParentEvents:YearCounts`; the events are drawn exactly as an event count equal to the counts' sum draws them, and
the recipe adds `year_id` (events fill years in row order), `counts.synthetic_years`, the stream in `streams` and
`configuration.poisson_years` (`stream`, `years`, `arrival_rate`, `events`, `counts_sha256`, the SHA-256 of the
little-endian int64 counts); years holding no event are refused. `lay_poisson_years` lays an existing single-pass
recipe over Poisson years instead, conditioned on its N events (the year counts are multinomial): Y =
`max(1, round(N / λ))` for the given rate λ, and row i goes to year `min(floor(u_i * Y), Y - 1)` with u_i the i-th
`next_double` of `MersenneTwister(derive_seed(master_seed, "PoissonYears.Assign"))`, the master seed defaulting to the
recipe's. It takes an `iid-event` recipe or a fixed-quota recipe of one stratum with unit raw weights, keeps every
event column and side table, adds `year_id`, `counts.synthetic_years` and the stream in `streams` (layout
`stochastics-single-pass-v1`, one uniform per event; a normative §8.1 row), and records
`configuration.poisson_years` in this form, in place of the fields above: `{"layout": "multinomial", "stream",
"stream_seed", "master_seed", "years", "events", "arrival_rate", "effective_rate": N / Y, "year_id_sha256"}`, the last
the SHA-256 of the little-endian int32 `year_id` column. A year may hold no event.

A one-stratum nominal fixed-quota source retains its forcing scope when laid over actual years.
New assignments update `annualization.lambda_basin` to the requested rate. For both Poisson
and other explicit arrival layouts, the joined analysis table uses `nominal-year` and reads
`arrival_rate` from the assignment block. This also handles earlier files that retained the
catalog rate. An integration layout (`water_year_cells`) has different semantics.

**Arrival-model years.** A count law other than Poisson (`stochastics.transposition.arrivals`: the families
`negative-binomial`, `binomial`, `empirical` and `water-year-coupled`) records `configuration.arrival_model` in place
of `configuration.poisson_years`; a Poisson model, or none, writes `poisson_years` exactly as above. The block opens
with the model's `provenance()` record: `family`, `parameters` (`{"shape"}` for the negative binomial, `{"trials"}`
for the binomial, `{"record_years"}` for the empirical family and `{"shapes", "class_masses"}` for the coupled one,
each number as G17 text), `uncertainty` (`conditional`), `fingerprint` (the SHA-256 of the model's `ArrivalModel`
element, Section 39) and, for the empirical and coupled families, `record_counts_sha256` (the little-endian int64
record counts), the coupled family adding `boundaries`, `reference_scale`, `activity` and `water_years_sha256`.
`generate_sst_iid(..., years=..., arrivals=...)` draws each year's count from the model on the year-count stream
(`IndependentEvents:YearCounts`) and adds `{"layout": "direct-year-counts", "stream", "years", "arrival_rate",
"events", "counts_sha256"}`. `lay_years(recipe, arrivals=...)` lays an existing recipe (accepted as by
`lay_poisson_years`) over Y = `max(1, round(N / lambda))` years of the model conditioned on its N events and adds
`{"layout", "streams", "stream_seeds", "master_seed", "years", "events", "arrival_rate", "effective_rate",
"year_id_sha256"}` with the layouts `dirichlet-multinomial` (negative binomial: Gamma(k, 1) year activities on the
proposed stream `ArrivalYears.Activity`, one uniform per year, then each event placed by cumulative activity on
`PoissonYears.Assign`), `hypergeometric` (binomial: a uniform N-subset of the Y n year slots by a partial shuffle on
the proposed stream `ArrivalYears.Slots`), `empirical-slots` (record years resampled on `ArrivalYears.Activity` with
rejection on the total, then a uniform N-subset of their slots on `ArrivalYears.Slots`; adds
`record_year_attempts` and `record_year_picks_sha256`) and `water-year-coupled` (each year's record water year by the
`EventDate.Year` draw of Section 30.11, the class activities on `ArrivalYears.Activity`, each coupled class's events
placed by its cumulative activity on `PoissonYears.Assign`; adds `water_year_draw` and `class_event_counts`). Every
stream used is recorded in `streams` (layout `stochastics-single-pass-v1`). The water-year-coupled layout draws from the
record water years in ascending order, whatever order they are given in. A recipe laid over water-year-coupled years
refuses per-event initial conditions (`add_initial_conditions` needs `per_year=True`, which repeats the same water
years bit for bit, and refuses a recipe whose `water_year_draw.synthetic_water_years_sha256` is not the hash of the
synthetic water years it draws). The arrival-model fit diagnostics write no recipe: `bootstrap_arrival_fits` draws
its year blocks from the PCG64 stream `ArrivalFit:Bootstrap` and `iid_mark_test` its parametric bootstrap from
`ArrivalFit:IidMarkTest` (`stochastics.random.generator(seed, stream)`), each recording its master seed and
stream. Rows of a fixed-quota or annual scope are never
IID Poisson event likelihoods: the Poisson year accumulation (`iid_poisson_log_weights`) accepts only `iid-event`
recipes that carry an arrival rate. The
generators refuse with these codes:

| Code | Refused |
|---|---|
| `fixed-quota-as-iid` | a fixed-quota recipe requested under `iid-event`; a recipe of a `fixed-quota-*` scope offered to the Poisson year accumulation; a stratified or weighted fixed-quota recipe offered to `lay_poisson_years` |
| `annual-as-iid` | a fixed-quota recipe requested under `annual-maximum`; an `annual-maximum` recipe offered to the Poisson year accumulation |
| `sst-weight-scope` | any other scope for a fixed-quota design; an unknown parent-strata scope; an `iid-event` recipe without an arrival rate offered to the Poisson year accumulation; any other scope, several realizations or a recipe already laid over years offered to `lay_poisson_years` |
| `sst-mode` | a `PointEstimate` or `Predictive` recipe of more than one realization; `Predictive` without a catalog or rate source; `Predictive` with one under `refuse_predictive_knowledge` |
| `sst-knowledge` | both a catalog and a rate source; a source in `PointEstimate`; `Predictive` with a source but without `knowledge_groups`; `knowledge_groups` outside `Predictive`; the catalog bootstrap with the parametric design |
| `sst-slots` | slots in `Predictive`; a realization-cadence percentile or row slot outside the fixed-quota generator's `FullUncertainty`, or the `FrequencyCurve` slot; any other slot that is not an event-cadence uniform or seed slot; a grouped seed slot; a group named like an independent slot; a slot stream named like a storm-transposition stream |
| `sst-binding` | kernels of another catalog; a storm step other than the grid's; a storm longer than the window at the antecedent offset; a parametric design whose depth unit or critical duration is not the grid's |
| `sst-sources` | an event sampler's uniforms from no source or two: caller uniforms with an event count or with years; derived streams without a master seed or without an event or year count; both events and years; years outside the `iid-event` scope |

**Catalog and rate knowledge uncertainty.** In `FullUncertainty` at most one of the year-block catalog bootstrap
(stream `Catalog.Uncertainty`) and the arrival-rate source (`PoissonRate.Uncertainty`) supplies each
realization's knowledge draw (`stochastics.knowledge.outer_loop.draw_knowledge`), as the driver does. A catalog
variant refreshes the design's realization state, its stratum masses (the realization's rows of
`strata.parquet`) and the replicate rate `lambda_basin = p · λ · rate_scale`; a rate draw sets
`lambda_basin = p · rate`. The realization rows carry `rate_scale`, `lambda_basin` and `multiplicities_ref`,
`chains.parquet` holds the catalog multisets, the knowledge stream joins `streams` and the source enters
`configuration`. The events of a stratum a catalog variant empties carry weight 0 and status 3. In `Predictive`
the two sources are a Stochastics extension that the driver refuses: `knowledge_groups` G draws, the `Storms`,
`Placements` and (when used) `Multipliers` tables drawn once over all events in the `stochastics-single-pass-v1` layout,
and the
group-balanced blocks: within each stratum, block g of E_s / G consecutive events is group g (`ku_group`), drawn
through group g's variant, its weights divided by G, so each stratum's mass is the mean of the groups' masses.
E_s must be a multiple of G (code `ku-groups`, raised as a `RecipeValidationError` with that code, like every
knowledge refusal escaping the storm-transposition generator). The events carry
`ku_group` and the realization-scoped columns the source sets, `configuration` records `knowledge_groups` and
`knowledge_layout` (`group-balanced-blocks`), and the mixture of the groups' conditional curves equals, to
rounding, the `FullUncertainty` mean over the same draws. With `refuse_predictive_knowledge` the generator refuses
instead (`sst-mode`).

**Model-held knowledge sources.** In `FullUncertainty` the fixed-quota generator also supplies the knowledge sources
the data holder resolves per realization, declared as realization-cadence slots of its random-slots table (Section
32.3): the percentile slots `StartingPool:{token}.Percentile` (an uncertain starting-pool curve),
`ReservoirSrf:{token}` (a fragility envelope), `JunctionRating:{token}` and `JunctionLoss:{token}` (junction
envelopes), and the row slots `StartingPool:{token}.Row` (a starting-pool curve ensemble, row count declared) and
`Parameters` (a parameter ensemble, row count and weights declared). They join the same knowledge draw as the
catalog or rate source: the percentile slots take their columns of the epistemic design over the consumers (each
slot name without `.Percentile`) in ordinal order, under the holder's scheme (`epistemic_scheme`: one Latin
hypercube at `Epistemic`, or `Epistemic:{consumer}` per consumer under Monte Carlo), clamped to
[1e-12, 1 - 1e-12]; each row slot takes one row per realization from its row-pick stream (`Parameters.Uncertainty`,
the weighted walk; `StartingPool:{token}.Uncertainty`, a uniform pick). The realization rows carry `pct__<slot>`
doubles and `row__<slot>` integers; `curve_row` stays -1, `areal_factor` 1 and `seasonality` zeros; the streams
join `streams` and `configuration` records `epistemic_scheme`. A seasonality source stays refused (storm dates fix
the months), as do these slots in `PointEstimate` and `Predictive` (code `sst-slots`).

**Cloud compute.** A cloud-compute run is the whole recipe: one planner decides it once, at one master seed, in
the layout of its mode, and its event jobs read their rows from per-block slices (Section 30.10). Every
design, mode, secondary, chain and knowledge source the whole run supports is therefore supported, and a planned
run equals the whole run bit for bit. The per-event layout `cc-per-event`, which gave every cloud-compute event
seeds of its own, is retired: a reader refuses a recipe naming it, non-null `cc_seeds` or a `configuration.cc_event`
record (code `retired-layout`), and the identifiers `cc-per-event`, `cc_seeds`, `cc_event` and `cc-seeds` are never
reused.

### 30.4 Side tables

`realizations.parquet`: `realization_id` (int32, strictly increasing), `curve_row` (int32, -1 for a certain
curve), `areal_factor` (float64, positive), `seasonality` (float64[12]), `rate_scale` (float64, catalog bootstrap
λ_b / λ, 1 otherwise), `lambda_basin` (float64, NaN when not storm transposition), `multiplicities_ref` (int64,
a `chain_id` holding a year multiset, or -1), and the families `variant__<record_id>` (int64), `pct__<slot>`
and `row__<slot>` at realization cadence.

`strata.parquet`: `realization_id`, `stratum_id` (int32), `mass` (float64, the stratum mass w_j or π_s),
`events` (int32, the number of event rows of that realization and stratum, every status counted), ordered by
(realization, stratum). It lists exactly the pairs the event rows use with a stratum of 0 or more.

`chains.parquet`: `chain_id` (int64, strictly increasing), `offset` (int64, the running sum of the lengths from
0), `length` (int32) and `source_index` (list of int32, the chain's record indices). Every `chain__`,
`variant__` and `multiplicities_ref` value of 0 or more names a `chain_id` of this table.

`patterns.parquet` (`stochastics.pattern-summary` 1.0 columns): `pattern_id` (int32, the row ordinal),
`pattern_key`, `kind` (`storm` or `hydrograph`), `weight` (positive), `eligible_months` (bool[12], at least one
true), `peak_value` (non-negative), `peak_start_step` (int32), `value_unit` (`in`, `mm`, `cfs` or `m3/s`) and
`content_hash` (64 lower-case hexadecimal characters).

`secondary-patterns-<hex>-<occurrence>.parquet` (member `secondary_patterns:<token>`, the `stochastics.pattern-summary`
1.0 columns, as `patterns.parquet`): the pattern summaries of the copula-linked secondary `<token>`, which its
`pattern_id__<token>` column indexes (Section 34.2). Its content SHA-256 (Section 30.7, computed with the member
name `patterns`) is recorded in `configuration.secondaries.declarations.<token>.pattern_table_sha256`. A recipe
MUST be refused for a `pattern_id__<token>` column, or a recorded `pattern_table_sha256` (a declared recipe
included), without the token's member (`secondary-patterns-missing`); a `pattern_id__<token>` value at or beyond
the member's row count (`pattern-reference`); a member whose content SHA-256 is not the recorded one
(`input-fingerprint`); a member that no `pattern_id__` column indexes in a materialized recipe
(`secondary-patterns-unused`); and an empty member or a key that is not a content token (`secondary-patterns`).
A reader MUST also refuse a manifest member `secondary_patterns:<token>` whose token is not a content token or
whose file is not the name its token gives (`member-metadata`), and checks the member's digests and metadata as
for every member.

`units.parquet` (`stochastics.forcing-units` 1.0 columns): `unit_id` (unique, non-empty), `name`, `kind`
(`subbasin`, `source`, `reservoir_pool` or `record_series`), `area` and `area_fraction` (float64; NaN where the
kind has none, finite for sub-basins), `geometry` (WKB, nullable), `crs` (nullable; required with a geometry)
and `declared_order` (int32, the row ordinal).

`slots.parquet` (`stochastics.random-slots` 1.0 columns): `slot` (the model's exact slot name, unique; Section
32.3), `kind`
(`uniform`, `seed`, `percentile`, `row`, `initial-condition` or `record`), `cadence` (`event` or `realization`;
`event` for the last two), `group` (nullable: slots of one comonotonic group share their values), `row_count`
(int32; -1 unless a row slot) and `row_weights` (list of float64, empty or one weight per row). Every slot column
names a declared slot of its kind (`ic__` an `initial-condition` slot, `pool__` a `record` slot, Section 30.11),
and a materialized recipe carries a column for every declared slot except `initial-condition` and `record` slots,
of which it may carry any subset (an absent column runs the configured value). Generators carry those two kinds
undrawn; `RandomSlotTable.from_declarations` loads a model's declaration rows (extra descriptive fields such as
`column`, `element_id`, `parameter` and `units` are checked and dropped).

### 30.5 Chunking

A `FullUncertainty` chunk holds whole realizations, contiguous and in order (64 per chunk by default); a
single-pass chunk holds contiguous whole strata (one chunk by default). Rows that join no stratum travel with
the rows before them. Every chunk carries the same columns. The post-processor assembles per realization, and a
within-stratum normalization is computed over the whole stratum, so a chunk never splits either.

### 30.6 Manifest (`recipe.json`)

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.recipe`, `1.0` |
| `design`, `mode`, `weight_scope`, `normalization` | Section 30.3; normalization `self-normalized-within-stratum` or `unnormalized` |
| `counts` | `realizations` (R), `events_per_realization` (E), `strata` (K, 0 when unstratified), `events_per_stratum` (integer or null), `synthetic_years` (integer or null) |
| `grid` | `time_step_hours`, `window_steps`, `critical_duration_hours` (a whole number of steps: the ratio to the step within 1e-6 relative of a whole number of at least one, the critical step count that whole number, never truncated), `antecedent_offset_steps`, `anchor_year`, `anchor_day_of_month` (1 to 28), `unit_system` (`USCustomary` or `Metric`), and `grid_fingerprint`, the SHA-256 of the canonical JSON of the seven fields |
| `seeds` | `master_seed` (integer in [0, 2^31)), `cc_seeds` (always null; the field is kept so every fingerprint is unchanged, and a reader refuses any other value, code `retired-layout`), `stream_layout` (`stochastics-single-pass-v1` for single-pass modes, `stochastics-full-uncertainty-v1` for `FullUncertainty`; the retired `cc-per-event` is refused, code `retired-layout`) |
| `streams` | the streams used: `name` (unique), `layout`, `consumer` |
| `configuration` | the generator's configuration (an object); the optional `watershed` block is Section 30.14 |
| `inputs` | input fingerprints: `grid_fingerprint` (equal to the grid's when present), `unit_table_fingerprint`, `pattern_table_sha256` and `slot_table_sha256` (when present and the table has rows, the content SHA-256 of Section 30.7 of the embedded table), `catalog_fingerprint`, `record_fingerprints`, `frequency_curve_content_hash` and `frequency_ensemble_sha256` (the curve identity below), and `per_event_seam` (a boolean, code `manifest` otherwise; the echo of the random-slots declaration's, Section 32.3) |
| `annualization` | null, or an object of finite non-negative `lambda_basin`, `basin_hit_probability` and `arrival_rate`; storm-transposition designs require `lambda_basin` or `arrival_rate` |
| `assembly` | absent, or (`FullUncertainty` only) an object holding `level_grids`: one entry per recording target in the holder's target order, each exactly `target` (the holder's target identity, a non-empty object) and `levels` (at least two finite, strictly increasing numbers), no target named twice (code `assembly`) |
| `generator`, `generator_version`, `numerics_version` | the producer, its version, the loaded RMC.Numerics version or null |
| `chunks` | per chunk in order: `file`, `rows`, `realization_first`, `realization_last`, `content_sha256`, `sha256` (the file bytes) |
| `members` | per side table: `file`, `rows`, `content_sha256`, `sha256`; the fixed members by name, a secondary pattern member as `secondary_patterns:<token>` |
| `recipe_fingerprint` | the SHA-256 of the canonical JSON of every field above except `chunks`, `members` and itself; an absent `assembly` is absent from the hashed object, so a recipe without the block keeps the fingerprint it had before the block existed |

Secondary pattern members are file records, outside the fingerprint like every member; the decisions bind them
through `pattern_table_sha256`. A recipe without them keeps the fingerprint and files it had before they existed.

**Curve identity.** `frequency_curve_content_hash` is the Stochastics content hash of the frequency curve the
decisions were drawn against: `FrequencyCurve.content_hash()` (Section 26) of a certain or an uncertain curve,
`TabularFrequencyCurve.content_hash()` of a tabular one, and in `PointEstimate` the content hash of a stored
point table's document (Section 30.9). A holder binds a `FrequencyCurve` by converting its own curve to the
Stochastics form and hashing that, never by a native hash: a holder computes it from its curve's
configuration (its parent, descriptors and uncertainty settings, and an imported ensemble's rows and weights).
A `Predictive` or
`FullUncertainty` recipe over an uncertain curve also records `frequency_ensemble_sha256`, the identity of the
stored ensemble its `curve_row` values index: an imported ensemble's `ensemble_digest`; for an ensemble the
curve drew, the SHA-256 of ASCII `stored-frequency-parameter-sets-v1` and a NUL byte, the little-endian uint64
row count, then per row the uint64 value count, the values, the fitness and the weight as little-endian float64,
where a drawn row's fitness is the .NET `double.NaN` bit pattern `0xFFF8000000000000` and its weight 0, as the
holder records them.

**Assembly block.** A `FullUncertainty` assembly evaluates every realization's level curve on one common grid
per target. When that grid is auto-ranged, it is placed from a scoping pass drawn at the master seed,
which a replay never re-derives; the `assembly.level_grids` block carries those grids, so the recipe replays on
its own. A holder may name each target by `element_token` (the element's content token), `output_type`,
`recording_mode` and `window_size`; a replay refuses a block naming other targets than the holder's, and grids
a caller supplies are an explicit override that is refused when it differs from the block unless the caller
asks to replace the recorded grids. Single-pass assemblies place their levels from their own routed outcomes and
carry no block.

Two recipes with equal `recipe_fingerprint` are equal decisions. A recipe captured from an exported event log records
the content SHA-256 of its event rows in `configuration.events_sha256`, so captures of different runs never
share a fingerprint. A **declared** recipe has no chunks (a consumer regenerates its rows with the pinned
generator); a **materialized** recipe holds R × E rows. The reader MUST check the contract and major version,
the recorded fingerprint, every file's `sha256` and `content_sha256`, and every member's `contract`, `version`,
`recipe_fingerprint`, `member` and `chunk` metadata, and MUST ignore unknown manifest fields.

### 30.7 Content hashes

A table's `content_sha256` is the SHA-256 of a canonical stream that does not depend on the Parquet writer:
`String` `stochastics.recipe.table.v1`, `String` the member name, int64 the row count, int32 the column count,
then per column in the table's canonical order (the fixed columns in contract order, then the families sorted
by name): `String` the name, `String` the kind, and the values. Scalar and fixed-width values are their
little-endian bytes row by row (booleans one byte each), strings and binaries an int32 byte length and the bytes
(-1 for a null), lists an int32 element count and the elements. `String` is an int32 UTF-8 byte length followed
by the bytes, as in Section 10.

For a `PreparedStormPatterns` storm, the summary's `content_hash` is SHA-256 over ASCII
`stochastics.pattern.v1`, the 64 ASCII characters of the grid fingerprint, the 64 ASCII characters of
the unit table content SHA-256, then little-endian float64 incremental depths in declared unit/step
order, without delimiters or additional lengths. Shapes are fixed by those grid/unit declarations.
The summary table's own content hash also binds its selection weight and month eligibility.

The point-estimate rainfall generator records `numerics_assembly_sha256` in manifest inputs and the
loaded assembly version in `numerics_version`. Optional `model_configuration_hash` is the data holder's
configuration SHA-256; a replay adapter requires and independently checks that identity before routing.

### 30.8 Views

The event manifest of Section 10 is derived from one realization of an `sst-uniform`, `sst-enumerated-depth` or
`sst-parametric` recipe (`stochastics.recipe.views.to_event_manifest`) with the catalog's storm dates and
column count: every row of the realization enters, repeated draws fold, and `aep_annual` is computed as
Section 10 defines it. The view keeps the legacy normalization label of its design: an `sst-parametric`
recipe, the parent-strata form included, maps to the `stratified-is` design, whose manifests read
`normalization = self-normalized-within-stratum`, while the parent-strata recipe itself declares `unnormalized`,
so existing manifest readers keep their label; the weights are the same values either way. The view of a recipe captured from an
exported event log
(`recipe_from_sst_event_log`) equals the manifest that `stochastics.results.manifest_from_event_log` builds from
that log, byte for byte once written. The arrays of a Section 28 product convert to and from a single-pass
recipe (`recipe_from_sst_product`, `to_sst_product`): identities, depths, the weight and its logarithm map onto
recipe columns, every other column travels as `diag__<name>`, and the product manifest (without its archive
descriptors), column order and dtypes travel in `configuration`, so the round trip returns identical arrays.

### 30.9 Stored rainfall point-table documents

PointEstimate rainfall recipes may embed either of two additive versioned
documents in manifest `inputs`. They are independent subcontracts; the enclosing
recipe remains `stochastics.recipe` 1.0. Historical digest-only recipes remain
valid. Neither document transfers parameter rows or introduces runtime ensemble
sampling.

| Input key | Contract / version | Statistic and exact nodes |
|---|---|---|
| `frequency_point_mean_document` | `stochastics.recipe.stored-point-mean` / `1.0` | the already stored expected-probability curve, inverse of E[F(x)]; original stored `aeps` and `values` |
| `frequency_point_table` | `stochastics.recipe.stored-point-table` / `1.0` | `statistic=co-monotonic-median`; original native `probabilities` (non-exceedance) and `values`; no reconstructed source AEPs |

Both record `unit_system`, positive `duration_hours`, `depth_basis` and the
holder's canonical `source_content_hash`. The expected document additionally
records `source_ensemble_sha256`, its exact `provenance` and `content_hash`.
Its provenance binds the little-endian binary64 original AEP/depth nodes and
None/NormalZ/None value/probability/extrapolation semantics. The median document
records those transforms explicitly as `x_transform=None`,
`probability_transform=NormalZ`, `extrapolation=None`; its complete descriptor,
source and node identity is bound by the recipe's `frequency_curve_content_hash`.
The manifest fingerprint covers each complete embedded document.

`StoredPointMean.from_document` checks exact fields, contract/version, table
provenance and content hash. `StoredPointMedian.from_document` checks exact
fields, contract/version/statistic/transforms and valid ordered nodes. The
checked holder binder compares each document with the exact original source;
rewriting a document's hashes cannot authorize replacement source content.
Neither the median nor the expected curve may be silently substituted for the
other. Shared Numerics applies the retained ICDF; every sampled probability
must stay inside table support and its declared stratum's existing inclusive
bounds. Magnitude/skip/materialization validation derives no random stream.

### 30.10 Recipe slices (`stochastics.recipe.slice-index` 1.0)

A cloud-compute run decides once and fans out. One planner job generates the whole recipe at one master seed and
writes it (Section 30.1); `stochastics.recipe.slices.write_slices(recipe, directory, *, events_per_slice=None,
rows_per_job=None, first_job_number=0)` then cuts its event rows into slices and writes the slice index last. The
slices are a derived view: concatenated in order, their rows are bit for bit the recipe's event rows, and the
recipe fingerprint is unchanged.

**Jobs.** A job is a contiguous run of `rows_per_job` rows, the rows one model run routes: one row by default,
one chain (`stochastics.apply.chains.chain_groups`: a horizon's rows, or the one row of an event window) for the
chain designs, whose chains must be contiguous rows of one size and whose `rows_per_job` must be a whole number of
chains (code `slice-groups`). Job j holds rows `[j · rows_per_job, min((j + 1) · rows_per_job, N))`, N the
recipe's rows, so there are `ceil(N / rows_per_job)` jobs. `first_job_number` is the number the cloud-compute run
gives job 0 (its first event number); the job of event number n is `n - first_job_number`. Rows the recipe does
not route (status other than 0) are jobs too: such a job routes nothing.

**Slices.** Slice s is `slice-<s>.parquet` (five-digit numbers) holding rows `[s · B, min((s + 1) · B, N))`, B the
`events_per_slice`, a whole number of jobs (code `slices` otherwise; by default 1,000 rows rounded up to whole
jobs), so a job lies in one slice. A slice file is written with the recipe's Parquet options and key-value
metadata: `contract` `stochastics.recipe`, `version`, the `recipe_fingerprint`, `member` `slice` and `chunk` the
slice number. The realization rows and every side table stay in the recipe directory, which an event job reads
without its event chunks (`read_recipe(directory, events=False)`).

**Index (`index.json`).** The canonical JSON of:

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.recipe.slice-index`, `1.0` |
| `recipe_fingerprint` | the fingerprint of the recipe the slices cut |
| `events` | N |
| `rows_per_job`, `jobs`, `first_job_number` | the job layout above |
| `events_per_slice` | B |
| `routed` | the rows of status 0 |
| `slices` | per slice in order: `file`, `rows`, `first_event`, `last_event`, `first_job`, `last_job`, `realization_first`, `realization_last`, `routed`, `content_sha256` (the canonical content SHA-256 of its rows, Section 30.7) and `sha256` (the file bytes) |
| `index_fingerprint` | the SHA-256 of the canonical JSON of every field above |

**Reading.** `read_slice_index(directory)` checks the contract, the major version, the index fingerprint and the
layout (code `contract`, `fingerprint`, `slice-index`). `read_slice(directory, number, *, recipe)` checks the slice
number (`slice-number`), that the index cuts this recipe (fingerprint and row count, `slice-recipe`), the file's
presence (`member-missing`), its byte and content SHA-256 (`member-digest`) and its metadata (`member-metadata`),
and returns a rows view (`stochastics.recipe.RecipeRows`): the slice's rows with the whole recipe's manifest and
side tables, which checks every row rule and every reference but not the rules only the whole run satisfies (the
event count, whole chunks, weight sums and stratum coverage). `read_job(directory, job, *, recipe)` narrows it to
one job (`slice-job` for a job outside the run); `Recipe.rows(start, stop)` gives the same view in memory
(`rows-range`). A view is refused where the whole run is needed: the response join and the post-processor, the
slice writer and re-chunking (code `rows-view`). `join_slices(directory, *, recipe)` rebuilds the whole recipe
from its slices, cut into the chunks the recipe records and checked against their content digests.

**Fan-in.** The responses of every job are joined with the planner's recipe (Section 31). A job that failed or
returned nothing leaves its rows' responses missing, read under the measure's missing-event policy with the
planned weights, for every weight rule, design and mode.

**Planner size.** A single-pass plan of more than 20,000,000 rows held as one chunk is refused (`check_plan_size`,
code `plan-size`); it is cut into whole-strata chunks first (`Recipe.rechunk(strata_per_chunk=...)`). A
`FullUncertainty` plan is always cut into whole realizations.

### 30.11 Coherent event dates and record-read initial conditions

(This section specifies the coherent event-date design.)
`stochastics.recipe.initial_conditions.add_initial_conditions` adds to a storm-transposition recipe,
after generation:

- **Event columns** (`event_date` group): `driver_date` int64 ticks (D, the event storm's `storm_date`),
  `driver_position` int64 (-1: no driver record), `driver_source` int8 (`DRIVER_SOURCES`: 0 synthetic, 1 record,
  2 pattern, 3 catalog; 3 here), `resampled_date` int64 ticks (D', the 00:00 of a state-record row). An unrouted
  row naming no storm (`storm_index` -1, the empty year of annual strata) keeps its uniform but reads no state:
  `driver_date` and `resampled_date` -1 and every state column `NaN`; a routed row naming no storm is refused
  (code `initial-conditions`).
- **State columns**: every chosen column of the state record (Section 40) under its own name,
  `ic__{token}.InitialDeficit`, `ic__{token}.InitialDischarge` and `pool__{token}` (binary64, event cadence), each
  the record's value at D'. `NaN` runs the holder's configured value. `columns=` chooses a subset: leave out the
  `pool__` of a reservoir that samples its starting pool (a model may refuse a `pool__` column for a reservoir with
  a starting-pool sampler; a recipe carrying `u__StartingPool:{token}` refuses `pool__{token}`).
- **Slots**: rows of kind `initial-condition` (slot `{token}.{Parameter}`, prefix `ic__`) or `record` (slot
  `{token}`, prefix `pool__`), cadence `event`, appended unless the model declared them (a declared slot must have
  that kind and cadence).
- **Resampled date.** Candidates are the record's complete rows (finite in every column that holds any finite
  value) whose season key lies in the window of D's key, across every record year, sorted by date. Mode
  `seasonal-kernel` (the default since 2026-10-26) = the leap-free day-of-year offsets k with a positive
  Epanechnikov cell mass P(k) = F((k + 1/2)/h(d)) - F((k - 1/2)/h(d)), F(t) = (2 + 3t - t^3)/4 on [-1, 1] (the
  Beta(2, 2) CDF at (t + 1)/2), h(d) = sqrt(5/3) w(d) the bandwidth of the record's seasonal half-width w(d) at D's
  key d (`stochastics.recipe.seasonal_window`: w(d) = clamp(min_k sqrt(3 epsilon) / G_k(d), w_min, w_max), smoothed,
  with the effective gradient G^2 = m'^2 / v + |v''| / (2 v) of each wetness index's K-harmonic seasonal mean m and
  interannual variance v, the deficit index taking every `InitialDeficit` column, a sub-basin's and a hydrologic
  response unit's `InitialDeficit[{hru-guid}]` alike; the technical reference page "Initial-condition resampling window"); a candidate at offset k carries P(k)/n_k, n_k the complete candidates at that offset, renormalized; D'
  is candidate `min(searchsorted(cumsum(p), u * sum(p), "right"), n - 1)`. Mode `season` = the calendar month of D
  (`SeasonWindow.month(0)`); mode `date` = leap-free day of year within `half_width` (default 14, configurable) of
  D's on the 365-day circle (`SeasonWindow.day_of_year`); both pick candidate `min(floor(u n), n - 1)`. In every
  mode 29 February counts as 28 February and the window wraps the year; one D' per event serves every column: every
  `ic__` and `pool__` value of an event is the state record's row at that event's `resampled_date`. An
  empty window is refused (code `initial-conditions`).
- **Stream** `EventDate.Window` (normative; `stochastics.streams.REGISTRY`):
  `derive_seed(master_seed, "EventDate.Window")`; `stochastics-single-pass-v1` draws one table of one uniform per event of the run, in event order;
  `stochastics-full-uncertainty-v1` seeds realization r's generator with the r-th entry of the stream's seed vector and
  draws one uniform per event of the realization. Every event consumes its uniform, routed or not; the uniforms
  depend on neither the record nor the chosen columns. The three modes share the stream and its layout; only the
  pick rule of the resampled date differs. No other stream moves. A recipe of any other layout
  (`stochastics-plan-v1`, whose plan holds no assignments for this stream) draws the single-pass table, and since text
  revision 86 records `stochastics-single-pass-v1`, the layout actually drawn, for the stream and in
  `event_dependence.seed.stream_layout` (before, it recorded the recipe's layout; the drawn values are unchanged).
- **One water year per synthetic year** (`per_year=True`, a single-pass recipe with every `year_id` in
  `[0, counts.synthetic_years)`). The record's complete water years are the October-to-September years, named by
  their ending year, that hold at least 365 complete rows. Stream `EventDate.Year` (a normative §8.1
  row): `derive_seed(master_seed, "EventDate.Year")`, one `next_double` per
  synthetic year, event-free years included; year y reads water year `min(floor(u_y * n), n - 1)` of the n ascending
  complete water years. Each event then draws from its window's candidates whose *anchor* lies in that water year,
  with the rule of its mode and its `EventDate.Window` uniform, the kernel's probabilities renormalized over them.
  The anchor of a candidate is the candidate moved back by its signed circular offset from D's key, in `[-182, 182]`
  and counted in leap-free days, so it always has D's key; a water year with no such candidate is refused (code
  `initial-conditions`). `configuration.event_dependence.per_year` = `{"stream": "EventDate.Year", "stream_seed",
  "water_years": [<int>, ...], "rule": <text>}`, `event_dependence.streams` adds the stream, and `streams` records it.
- **State pool** (`state_pool=`, `seasonal-kernel` only; `stochastics.recipe.state_pools`). A pool restricts the
  window's candidates to eligible record days: `gated` (every complete day but the `gate_days` after the state row
  of a storm of at least `gate_depth`), `storm-starts` (the last complete day before each storm of at least `floor`)
  or `storm-starts-depth` (the same, each event's pick also weighted by a Gaussian in ln depth of bandwidth
  `depth_bandwidth` around its `basin_average_depth`). With no pool day in the window the event reads the nearest
  pool day of its water year on the day-of-year circle (with a depth weight, the depth draw over the pool days up to
  `fallback_depth_days` = 30 days past the nearest), counted as a fallback. Under `per_year=True` the fallback keeps
  the year rule: its pool days are those whose anchor (as above, about the event's storm date D) lies in the event's
  water year, and a water year with no such pool day is refused (code `initial-conditions`). A depth-weighted pool must weigh depths
  in the recipe's `grid.depth_unit` (`in` or `mm`); a routed event's depth must be finite and non-negative; a dry
  event (depth 0) and an unrouted row take no depth weight. A pool built from another state record, or under
  another mode, is refused (code `initial-conditions`). The pool adds no stream: every event still consumes its
  `EventDate.Window` uniform. `configuration.event_dependence.state_pool` = `{"format": "stochastics.state-pool/1.0",
  "name", "settings": {<name>: <number>}, "depth_bandwidth", "depth_units", "days", "fingerprint",
  "fallback_events"[, "dry_events"]}`, `days` the eligible day count and `dry_events` written only when positive.
  The `fingerprint` is the SHA-256 of the ASCII canonical JSON (sorted keys, no spaces) of `{"format", "name",
  "record_fingerprint", "settings": {<name>: repr(float)}, "depth_bandwidth": repr(float), "days": <SHA-256 of the
  eligible flags as uint8>}`, a depth weight adding `depth_units` and `depths` (the SHA-256 of the little-endian
  float64 storm depths, NaN written as 0).
- **Manifest.** `configuration.event_dependence` = `{"mode": "seasonal-kernel" | "season" | "date",
  "driver_source": "catalog", "window": <window>, "records": {"state": {"record_id",
  "fingerprint", "form": "record", "format": "stochastics.state-record/1.0", "unit_system"}}, "slots": [{"column",
  "slot", "kind", "element_id", "token", "parameter", "units", "element_name"}], "streams": ["EventDate.Window"]}`;
  `inputs.record_fingerprints[<record_id>]` the record's fingerprint (`record_id` = `state-record:` plus its first
  twelve characters); `inputs.slot_table_sha256` the extended slot table's hash. `<window>` is
  `{"kind": "month" | "day_of_year", "half_width": <int>}` for `season` and `date`, and for `seasonal-kernel`
  `{"kind": "seasonal-kernel", "format": "stochastics.ic-window/1.2", "kernel": "epanechnikov", "bandwidth_factor":
  sqrt(5/3), "epsilon", "w_min", "w_max", "smoothing_days", "harmonic_setting": <int, the mean fits' K, default 4>,
  "variance_harmonic_setting": <int, the variance fits' K, default 2>, "groups": [<group>, ...] (the indices that
  set the window, in the order deficit, baseflow, pool; default ["deficit", "baseflow"]), "harmonics":
  {<group>: {"mean": K, "variance": K}} (one entry per group of `groups`), "record_fingerprint", "weights_sha256",
  "weights_source": <string>, "half_widths": [365 binary64, days, multiples of 0.001], "fingerprint"}`;
  `fingerprint` is the SHA-256 of the canonical JSON (sorted keys, no spaces, ASCII) of `{"format":
  "stochastics.ic-window/1.2", "record_fingerprint", "epsilon", "w_min", "w_max"` (shortest round-trip text),
  `"smoothing_days", "harmonics": <int>, "variance_harmonics": <int>, "groups": [...], "weights": [[column, text],
  ...] sorted (the columns of `groups` only), "weights_source"}`, and `weights_sha256` that of the weights list
  alone. The pool slots are read at the event's one `resampled_date` whether or not the pool index sets the window.
  A replay reads D' and the state values from the event columns; the block lets a generator reproduce them
  (`SeasonalKernelWindow.from_document` refuses a block whose fingerprint does not reproduce, a 1.0 block, which was
  derived under the mean-gradient rule with `harmonic_setting` `"bic"`, and a 1.1 block, derived with K = 4 variance
  fits and the pool index; such recipes still replay). The fingerprint hashes the derivation's inputs, not the
  half-width table, so `from_document` also refuses a block whose `half_widths` are not 365 finite values in
  `[w_min, w_max]` on the derivation's 0.001-day grid (each a whole multiple of 0.001 days): a table no derivation
  can give. The fingerprint and every block a derivation wrote are unchanged.

The event start (`event_start`, the anchor date) is unchanged: D and D' travel as data columns.

**Rainfall-frequency recipes with event dates** (since text revision 86). `add_initial_conditions(recipe, None,
record)` also takes a rainfall-frequency recipe generated with event dates (Section 30.15): D is each event's
`driver_date` (`driver_source` 0, synthetic), and D' is drawn around it by the same modes, windows, stream and layout
as above. Every event carries a driver date, so every event, routed or not, reads its state at its D'. The recipe gains
`resampled_date` and the state columns; its `driver_date`, `driver_position` and `driver_source` are the generator's,
and `configuration.event_dependence.driver_source` is `"synthetic"`. `per_year=True` and a depth-weighted state pool
are refused (code `initial-conditions`), as is a catalog given with such a recipe; a rainfall-frequency recipe without
event dates is refused as before. A recipe that already declares a record-read temperature (Section 30.15) is refused
in either design: the temperature is declared after the initial conditions, so it reads their D'.

### 30.12 Temperature co-transposition (storm-transposition recipes)

A storm-transposition event's temperature is its storm's daily-mean block (Section 9.8) at the precipitation's
placement: the application adds no decision, no column and no stream. A recipe declares it in the manifest
(`stochastics.recipe.temperature.with_temperature`, or `generate_sst_fixed_quota(..., temperature=...)`):

- `configuration.temperature`: `{"application": "co-transposed", "placement": "precipitation", "statistic":
  "daily-mean", "units": "K", "antecedent_hours": <int>, "days": <int>, "evapotranspiration": "hamon" | null}`,
  `days` the most calendar days a routed event's window spans, `ceil((E - B + window_steps * time_step_hours) /
  24 h)`;
- `inputs.temperature_fingerprint`: the Section 9.8 fingerprint of the blocks the holder must apply;
- `configuration.temperature.catalog_rate` (only when the recipe's catalog was re-rated after the blocks were
  written, `StormCatalog.with_arrival_rate`): `{"temperature_catalog_fingerprint": <the blocks' catalog>,
  "arrival_rate": <float>, "arrival_rate_source": <str>}`;
- `configuration.temperature.catalog_selection_weights` (only when the recipe's catalog was weighted after the blocks
  were written, `StormCatalog.with_selection_weights`): `{"temperature_catalog_fingerprint": <the blocks' catalog>,
  "selection_weights_sha256": <SHA-256 of the little-endian float64 weights>, "selection_weight_source": <str>}`.

The binding is checked against the storms (`CatalogTemperature.check_catalog`: the catalogs differ in their arrival
rate or selection weights alone, and a catalog with both changes carries both members). Recipes whose catalog is the
blocks' catalog carry neither member and are unchanged byte for byte.

A holder that binds the catalog with its temperature binds a catalog
whose content fingerprint includes it (Section 9.8, "Temperature binding"), and checks the recipe's
`inputs.catalog_fingerprint` against it: generate such a recipe on `temperature.attach(catalog, unit_system)` (its
decisions are those of the plain catalog; `StormCatalog.precipitation_fingerprint` is the plain catalog's identity).
The generator refuses (code `sst-temperature`) blocks whose `antecedent_hours` differs from
`antecedent_offset_steps * time_step_hours`, or any routed event whose storm holds fewer days than its window
spans. The event columns are those of the recipe without the declaration (their content hashes
are unchanged).

**Application** (`stochastics.apply.temperature`): for event `(j, p)`
and sub-basin mask `s` with cells `(r_i, c_i)` and plain area weights `w_i` (no climatology adjustment, no
multiplier), with `dr = p // C - anchor_row`, `dc = p % C - anchor_column` and the storm footprint origin
`(fr, fc)`,
`T_s[d] = (sum_i w_i * float64(T_j[d, r_i + dr - fr, c_i + dc - fc])) / W_s`, where the sum and
`W_s = sum_i w_i` run sequentially in mask order from 0.0 (the reference
`StormResponseKernels.WriteTransposedDailyTemperature`, matched bit for bit by the parity tests). Day `d` is the
real calendar day `B_j + d`. Hamon PET (inches per day; times 25.4 for millimetres) is
`k (N/12)^2 * 216.7 * 6.108 exp(17.27 c / (c + 237.3)) / (c + 273.15)` with `c = T_s[d] - 273.15` (0 for
`c <= 0`), `k = 0.0055` by default, and `N` the day length at the sub-basin latitude on the calendar day
of year of `B_j + d` days (`DateTime.DayOfYear`, 1 to 366). Temperatures in degrees are `c` (Celsius) or
`1.8 c + 32` (Fahrenheit). Means are bit-exact; PET agrees within 1e-12 relative across C libraries' `exp`.

### 30.13 Fragility capacities (`add_fragility`)

`stochastics.recipe.fragility.add_fragility` decides each fragility structure's capacity once per synthetic year,
shared by every event of the year (the breach-fragility sampling rule of RMC-TR-2026-02 §5). It needs a single-pass
recipe laid over synthetic years (`year_id`) and writes event-cadence columns whose value is constant within a
year:

| Column | Design | Value |
|---|---|---|
| `u__Fragility:{token}` | `independent`, `segment-downscale` | the year's capacity uniform, from stream `Fragility.Capacity:{token}` (one open-interval uniform `(k + 0.5) * 2**-32` per year, indexed by `year_id`) |
| `u__Fragility:{token}.{mode}` | `competing-risks` | the year's uniform of one failure mode, stream `Fragility.Capacity:{token}.{mode}` |
| `fragility_location__{segment}` | `segment-pick-one` | the year's breach site, `min(floor(u K), K - 1)` of the K sites in token order, stream `Fragility.Location:{segment}` |

`{token}` is the structure's content token `{sha256hex64}#{occurrence}`. For a model's reservoir it is the
reservoir's own content token, the one its `seed__ReservoirUncertainty:{token}` column carries.
`configuration.fragility` records the design and the structures.

`stochastics.fragility.response-curve` 1.0 stores a tabulated curve. Stand-alone derived curves
use version 0.1.1 with `contract`, `version`, `operation` (`de-morgan`, `sum` or `downscale`),
`sites` (one for a mode combination) and `curves` (the ordered source records, one for
downscaling). Reconstruct from the sources to preserve the between-node law. The ordinary
recipe path records its original mode tables and site counts, so no conversion of 1.0 inputs
is needed. A positive first probability gives a point mass at the first load.

**Consumers.** `stochastics.apply.fragility` turns the uniforms into trigger elevations
(`trigger_elevations`, through the structure's response-curve inverse with `CurveInversion` semantics) and reads
annual failure flags from routed peaks (`annual_failure_flags`) for actual years.
Water-year cells require integration of event failure indicators and reject the annual flag
reduction. A model's recipe replay reads
`u__Fragility:{token}` as an optional column. Each event's reservoir realization inverts the uniform through the
reservoir's own fragility curve in place of its per-event breach-capacity draw, and every other reservoir draw
keeps the event seed. A recipe without the column replays as before. A model holding one combined curve per
reservoir refuses the competing-risks columns and any `u__Fragility` column whose token names no reservoir
with a fragility curve, and it refuses a value that is NaN or outside (0, 1). The `segment-pick-one` and
`segment-downscale` designs apply to levee segments, whose columns are for models that represent them.

### 30.14 Watershed (`configuration.watershed`)

An optional configuration block that names the watershed a recipe was drawn for, so a reader can check that a recipe
belongs to the watershed it holds. It changes no sampling decision. A recipe without it reads, validates and
fingerprints as before; like every configuration member, the block is inside `recipe_fingerprint` (Section 30.6).

| Key | Content |
|---|---|
| `name` | the watershed's name: a non-empty string with no path separator (`/` or `\`). `compose_study_recipe` writes the study's watershed file name |
| `sha256` | the SHA-256 of the watershed geometry file's bytes, as the producer read it (for a shapefile, the `.shp`): 64 lower-case hexadecimal digits. It is the identity a scan geometry gives its watershed file (Section 4.1, `SourceFile`) |
| `crs` | the coordinate reference system the producer read the file's coordinates in, a non-empty string: `EPSG:4326` for GeoJSON (RFC 7946; a legacy `crs` member is not read), `EPSG:<srs_id>` for a GeoPackage's one feature layer, and the CRS another vector format declares (an authority code such as `EPSG:5070`, or WKT when it has none) |

The block holds exactly these three keys. A block that is not an object, lacks a key, holds another key, or holds a
value of the wrong form is refused when the manifest is built (code `watershed`), so a stored recipe is checked as it
is read. Written by `stochastics.recipe.watershed.with_watershed`, and by `compose_study_recipe` from the bundle's
geometry (Section 50) when it records the study's watershed.

The hash covers the file's bytes, not its geometry: rewriting the file without changing its polygons (another layer or
metadata in a GeoPackage, a reformatted GeoJSON) changes it, and a shapefile's `.prj` is not covered. A study geometry
written before the record existed carries none, and its recipes have no block until the geometry step runs again (its
step stamp does not change with the code, so a stored study keeps its geometry).

### 30.15 Event dates and the temperature record at the event date

(Since text revision 86; additive members of recipe version 1. A recipe that uses neither keeps every byte.)

**Rainfall-frequency event dates.** `generate_rainfall_frequency(..., event_dates=True)` gives each event a calendar
date on the grid's anchor year (2001 by default; a leap anchor year is refused, so no event falls on 29 February):
the month the `Seasonality` stream draws (from the configured weights, or from each knowledge draw's months under a
seasonality source), and the day
`1 + min(floor(u n), n - 1)` of that month's `n` days, `u` the event's uniform of the stream `EventDate.Day`
(`derive_seed(master_seed, "EventDate.Day")`; `stochastics-single-pass-v1` one table of one uniform per event in event order,
`stochastics-full-uncertainty-v1` one generator per realization seeded from the stream's seed vector, `stochastics-plan-v1` the
plan's natural-variability assignments). Every event consumes its uniform, routed or not; no other stream moves. The
date at 00:00 is written as `driver_date` (int64 ticks), with `driver_position` -1 and `driver_source` 0
(synthetic), and as the event's `event_start`. The manifest records `configuration.event_dates` = `{"day":
"uniform-in-month", "year": <the anchor year>}` and the stream `EventDate.Day` after the forcing streams.
Seasonal secondary chains (Section 34.2) start at `event_start`, so they now start at the event date; their pools are
keyed by the season of the chain's start under the event anchor (a calendar month), which the event date keeps, so the
chains are those of the undated recipe.

**The temperature record at the event date** (`stochastics.recipe.temperature.with_record_temperature`). The holder
reads the model's own temperature record, the series its deterministic runs read (hourly or daily, as it holds it),
and adjusts it to its units (lapse per elevation, daily extremes, temperature-driven ET) as a deterministic run does;
the recipe decides only the date, in the event column `temperature_date` (int64 ticks of a day at 00:00, -1 on a row
without one). With `Δ = temperature_date - day(driver_date)`, a whole number of days, the event's temperature is the
record over the event's own run window moved by Δ: the window starts at `temperature_date + (driver_date -
day(driver_date)) - antecedent_hours` (for storm transposition the storm date less its antecedent offset; for
rainfall frequency `temperature_date` itself, at the anchor time 00:00) and holds `window_steps` steps of
`time_step_hours`. `antecedent_hours` = `antecedent_offset_steps * time_step_hours` is recorded in the declaration,
and a holder whose own antecedent offset differs refuses the recipe.

| Design | `temperature_date` |
|---|---|
| storm transposition | the day of `driver_date`, the storm's `storm_date` (Δ = 0). A recipe without event-date columns gains `driver_date`, `driver_position` (-1) and `driver_source` (3, catalog) from its catalog; a recipe with initial conditions keeps them, and its `resampled_date` is not read |
| rainfall frequency with event dates | For a water-year cell restrict candidates to the assigned anchor year of Section 30.11. Use `resampled_date`, D' of Section 30.11, when the recipe has initial conditions: the starting states and the weather come from one day. Without them D' is drawn here on the stream `EventDate.Window` (the layout of Section 30.11) and written as `resampled_date` too: the candidates are the record's days d whose span (below, with t0 = d) the record covers, within the `date` window (`half_width`, default 14) or the `season` window of D, sorted by date, and the event takes candidate `min(floor(u n), n - 1)`; an unrouted event whose window holds no candidate keeps `resampled_date` and `temperature_date` -1 |

**Coverage.** With `t0` the moved window's start, `Δt` = `time_step_hours` and `n` = `window_steps`, the required
whole days of an event are

    [day(t0 - Δt), ceil_day(t0 + (n - 1) Δt))

where `day(x)` is the midnight at or before `x` and `ceil_day(x)` is `x` when `x` is a midnight and the next midnight
otherwise. The day before the window is the day a holder reads for its step-0 daily extremes and for the first-day
lookback of a Hamon evapotranspiration; the span ends with the day of the last step's start. The condition is: the
record's steps reach from at or before the span's first midnight to at or after its last, and every record step that
overlaps the span is valid; and, as the holder reads the record (it interpolates step temperatures between valid
samples and forms each day's extremes from its samples), a valid sample lies at or before `t0` and at or after
`t0 + (n - 1) Δt`, and every required day `d` holds a valid sample in `[d, d + 1 day)` and one in `(d, d + 1 day]`
(so a daily-stamped record holds the stamp of the midnight after the window). A routed event that fails it is refused (code `record-temperature`), naming the event,
its temperature date, the span and the record's extent; unrouted events are not checked. A drawn D' takes the same
span and condition for its candidates, and a date window with no candidate is refused when a routed event needs it.

**Manifest.** `configuration.temperature` = `{"application": "record-at-event-date", "statistic": "record",
"antecedent_hours": <binary64 hours>, "date": "driver-date" | "resampled-date"}`, with, when D' was drawn here,
`"date_draw": {"mode": "date" | "season", "half_width": <int, 0 for season>, "seed": {"master_seed", "stream_seed",
"stream_layout"}, "stream": "EventDate.Window"}` (and the stream recorded in `streams`); `inputs.record_fingerprints["temperature"]` = the
fingerprint of the record's calendar and validity as a `stochastics.chains.record.ChainRecord` (the SHA-256 of the
little-endian int64 calendar ticks, then one byte per step, 1 valid and 0 a gap). The holder checks it against the
record it holds. `"co-transposed"` (Section 30.12) is the other value of `configuration.temperature.application`; a
recipe declares at most one, and a recipe already carrying `temperature_date` is refused.

**Stream layout of `EventDate.Window`.** The stream is drawn as one table of one uniform per event, or one
generator per realization in `stochastics-full-uncertainty-v1`; a recipe of layout `stochastics-plan-v1` (whose plan holds no
assignments for this stream) draws the table, and both the stream record and the `seed` blocks record
`stochastics-single-pass-v1`, the layout actually drawn (also in Section 30.11).

**The storm-date calendar** (`stochastics.recipe.temperature.with_storm_dates`). Every storm-transposition event is a
catalog storm with its real `storm_date`. Under this calendar each event naming a storm starts at its storm date less
the antecedent offset: `event_start = driver_date - antecedent_hours` (ticks, the hours rounded to whole ticks), the
real start of its run window, and the holder runs the event from it, so every calendar input it reads (monthly
parameters, annual patterns, operations) is read on the storm's own dates, as a deterministic run of that window
reads them. The row's `month` stays its storm's month. A row naming no storm (the empty year of annual strata) keeps
its `event_start`. A recipe without event-date columns gains `driver_date`, `driver_position` (-1) and
`driver_source` (3) from its catalog. The manifest records `configuration.event_dates` = `{"day": "storm-date",
"antecedent_hours": <binary64 hours>}`; nothing is drawn and no stream moves. A holder checks each start against its
storm's date and its own antecedent offset. `with_record_temperature` declares it for a storm-transposition recipe
(the record is read on the storm's dates, so the calendar is too); a co-transposed recipe declares it with
`with_storm_dates` after `with_temperature`. A recipe already declaring its event dates is refused (code
`storm-dates`), as is a recipe of another design. Without it a storm-transposition event starts on its month's
anchor, as before.

**Order.** Initial conditions first, then the temperature and the storm-date calendar. Either design refuses initial
conditions on a recipe that already declares a record-read temperature or the storm-date calendar (code
`initial-conditions`).

## 31. Routed responses (`stochastics.responses` 1.0)

The responses a model returns for a recipe: one row per (event, recording target), keyed by the recipe's
`event_index`. `stochastics.responses` writes, reads and joins them; one table may span several Parquet files
(chunks) that carry the same metadata and columns.

| Column | Type | Meaning |
|---|---|---|
| `event_index` | int64 | the recipe's join key |
| `realization_id` | int32 | the recipe's realization; checked on join |
| `target_id` | string | the recording target, for example `<element name>/<output type>`, or `<element>/<variable>` for HEC-HMS |
| `value` | float64 | the harvested outcome, finite; NaN when missing, and always NaN under status 1. A reader refuses an infinite value (`column-domain`) |
| `status` | int8 | 0 routed; 1 not routed (the recipe's status was 1, 2 or 3); 2 failed |
| `aux__<name>` | float64 | optional per-event model outputs for audit (a sampled pool elevation, a breach latch) |

An (event, target) pair appears at most once. Key-value metadata: `contract` (`stochastics.responses`),
`version` (`1.0`), `recipe_fingerprint`, `model` (for example `hec-hms`), `model_identity`
(the SHA-256 of the model's release assembly, or the HMS version and project digest), `generator`,
`generator_version` and `targets`: the canonical JSON of an object mapping each target to at least `units` and
`harvest` (the harvest rule, for example `peak`). Every target of the rows is described there. Files are written
with the recipe's Parquet options and carry no time stamp. A reader MUST reject another contract or major
version and ignore unknown columns; it also accepts the **wide twin**: `event_index`, `realization_id`, one
`value__<target>` column per target, and `status__<target>` columns or one shared `status`. The results
responses artifact of Section 12.2 stays readable as a legacy form
(`stochastics.responses.legacy.responses_from_legacy`, which checks its `event_id` against the recipe's
`draw_id`).

### 31.1 The join

`stochastics.responses.join` refuses responses whose `recipe_fingerprint` differs from the recipe's, a response
for an event the recipe does not hold or in another realization, a repeated (event, target) pair, a routed or
failed response for an event the recipe skips, and a not-routed response for an event the recipe routes. It then
lays out one row per recipe event in ascending `event_index` (the insertion order the assembler's tie handling
depends on) and one column per target, and assigns each cell the channel it enters the assembler through:

| Recipe `status` | Response `status` | Channel |
|---|---|---|
| 0 | 0 with a value | routed: the value with its weight and stratum |
| 0 | 0 with NaN, 2, or no row | missing, under the run's missing-event policy (a missing row is refused when completeness is required) |
| 1 | 1 or no row | non-exceeding mass outside every stratum |
| 2 | 1 or no row | non-exceeding sampled draw that keeps its stratum |
| 3 | 1 or no row | none: zero mass |

The joined table carries the weights, log weights, years, blocks, strata with their masses, storm identities and
multipliers, the response statuses and values, and the recipe's `design`, `mode`, `weight_scope` and
`normalization`, from which the post-processor selects its measure.

## 32. Standalone table documents

Three contracts carry one table of the event recipe (Section 30.4) on its own: the forcing units
(Section 32.1), the pattern summary (Section 32.2) and the random slots (Section 32.3). The table is the
recipe's member table with the same columns, kinds and value rules, so its canonical content SHA-256 is the
Section 30.7 stream (`String` `stochastics.recipe.table.v1`, `String` the member name `units`, `patterns`
or `slots`, int64 the row count, int32 the column count, then each column in contract order), and a recipe
decided against a document records that same value in `inputs`.

### 32.0 Layout

A document is a directory. The writer refuses a non-empty directory, writes the Parquet member atomically,
and writes the manifest last, so a directory holding its manifest is complete.

| Contract | Manifest | Member | Member name |
|---|---|---|---|
| `stochastics.forcing-units` 1.0 | `forcing-units.json` | `units.parquet` | `units` |
| `stochastics.pattern-summary` 1.0 | `pattern-summary.json` | `patterns.parquet` | `patterns` |
| `stochastics.random-slots` 1.0 | `random-slots.json` | `slots.parquet` | `slots` |

The manifest is canonical JSON (Section 0), no trailing newline. The member is written with the Section 30.1
Parquet options (format version 2.6, zstd, no dictionary encoding, statistics, no time stamp) and carries the
key-value metadata `contract`, `version` (`1.0`), `document_fingerprint` and `member`. Every manifest holds
`contract`, `version`, `producer` (a JSON object whose `name` is a non-empty string; any other fields are the
producer's provenance, for example a model's SHA-256), the contract's fields below, `members` (the member name
mapped to `file`, `rows`, `content_sha256` (Section 30.7) and `sha256` (the file bytes)) and
`document_fingerprint`: the SHA-256 of the canonical JSON of every field except `members` and
`document_fingerprint`, with `producer` reduced to `{"name": producer.name}`. The producer's other fields are
provenance: a writer MAY record any, and the fingerprint never covers them, so two producers' builds that write
equal content write one fingerprint (and manifests that differ in their bytes).

A reader MUST reject a manifest or member of another `contract` or major `version` (`contract`); a manifest
that is not a JSON object or lacks a field (`manifest`); a missing manifest or member (`member-missing`); a
member whose bytes or content do not reproduce `sha256`, `content_sha256` and `rows` (`member-digest`); a
manifest whose decision fields do not reproduce `document_fingerprint` (`fingerprint`); a member whose
metadata names another `document_fingerprint` or member (`member-metadata`); and any rule of the table
(Section 30.4) or of the contract below. It MUST ignore unknown manifest fields and unknown columns. Rewriting
a document read back reproduces every file byte for byte with the same pyarrow version. Errors carry the
stable codes in parentheses (`stochastics.recipe.RecipeValidationError.code`).

### 32.1 Forcing units (`stochastics.forcing-units` 1.0)

Fields: `grid` (the Section 30.6 grid object with its `grid_fingerprint`) and `unit_table_fingerprint` (the
member's content SHA-256). The rows are `units.parquet` of Section 30.4, at least one (`empty`), in the
holder's declared order. Each sub-basin's `area_fraction` equals, bit for bit, its `area` divided by the sum
of the sub-basin areas accumulated in declared order from a zero accumulator, one binary64 addition per row
(`area-fraction`); sources and record series carry NaN `area_fraction`. A reader MUST reject a grid that does
not reproduce its `grid_fingerprint` (`grid`) and an `unit_table_fingerprint` that is not the rows' content
SHA-256 (`unit-table`). A recipe binds when its grid fingerprint, its embedded `units.parquet` content and any
recorded `inputs.unit_table_fingerprint` equal the document's (`binding` otherwise).

### 32.2 Pattern summary (`stochastics.pattern-summary` 1.0)

Fields: `grid`, `unit_table_fingerprint` (of the forcing units the storm patterns are prepared over) and
`pattern_table_sha256` (the member's content SHA-256). The rows are `patterns.parquet` of Section 30.4, at
least one (`empty`). A storm row's `value_unit` is the grid's depth unit (`in` under `USCustomary`, `mm` under
`Metric`) and a hydrograph row's its flow unit (`cfs`, `m3/s`) (`value-unit`); `peak_start_step + K <=
window_steps` with `K = critical_duration_hours / time_step_hours` (`peak-window`). A storm row's
`content_hash` is the `stochastics.pattern.v1` hash of Section 30.7: SHA-256 over ASCII
`stochastics.pattern.v1`, the 64 ASCII characters of `grid_fingerprint`, the 64 ASCII characters of
`unit_table_fingerprint`, then the prepared incremental depths as little-endian float64, units in declared
order, steps 0 to `window_steps - 1` within each unit, without delimiters or lengths. A summary produced from
prepared patterns is their own summary table, so a recipe decided against them records the same
`pattern_table_sha256`. A reader MUST reject a `pattern_table_sha256` that is not the rows' content SHA-256
(`pattern-table`). It binds to a forcing-units document when both grid fingerprints and both
`unit_table_fingerprint` values are equal, to prepared patterns when their grid, unit table and summary are
equal bit for bit, and to a recipe when its grid, its embedded pattern table and any recorded
`inputs.pattern_table_sha256` and `inputs.unit_table_fingerprint` are equal (`binding` otherwise).

### 32.3 Random slots (`stochastics.random-slots` 1.0)

Fields: `slot_table_sha256` (the member's content SHA-256) and `model_configuration_hash` (null or the
declaring model's configuration SHA-256, 64 lower-case hexadecimal characters). The rows are `slots.parquet`
of Section 30.4, possibly none. Slot names are the model's exact slot names: for example the
stream names of a model's uniform and seed slots (`StartingPool:{token}`, `ReservoirUncertainty:{token}`) and the
reserved names of its percentile slots (`ReservoirSrf:{token}`, `JunctionRating:{token}`,
`JunctionLoss:{token}`, `StartingPool:{token}.Percentile` for an uncertain-curve pool source, whose epistemic
column sorts at the consumer `StartingPool:{token}`, and `FrequencyCurve` for a tabular frequency curve of a
rainfall- or volume-frequency driver in `Predictive` or `FullUncertainty`, declared last, whose epistemic column is the curve's consumer `FrequencyCurve` and whose recipe carries
`pct__FrequencyCurve`, `curve_row` -1 and the table's `inputs.frequency_curve_content_hash` with no
`inputs.frequency_ensemble_sha256`) and row slots (`Parameters`, and `StartingPool:{token}.Row`
for a curve-ensemble pool source, whose rows are drawn from the stream `StartingPool:{token}.Uncertainty`), with
`{token}` the content token `{sha256hex64}#{occurrence}`; they are stored and compared as their UTF-8 bytes and
never interpreted. A percentile or row slot name is never the name of a stream (Section 30.3,
`slot-stream-collision`). A group is null or a non-empty string; the
slots of one group share one column of values, so they share `kind`, `cadence` and `row_count`
(`slot-group`). A reader MUST reject a `slot_table_sha256` that is not the rows' content SHA-256
(`slot-table`). A recipe binds when its embedded `slots.parquet` content and any recorded
`inputs.slot_table_sha256` equal the document's and, when both record one, its
`inputs.model_configuration_hash` equals the document's (`binding` otherwise).

`per_event_seam` (a boolean, optional, false when absent; `manifest` otherwise) declares that the model accepts
a realization-cadence slot's value per event. It appears in `random-slots.json`, and so in the document
fingerprint, only when true, so a declaration without it keeps its bytes. A recipe binds only when its
`inputs.per_event_seam` (absent reads false) equals the declaration's (`binding` otherwise), and a `Predictive`
recipe carries a realization-cadence slot column on its events only when it records `inputs.per_event_seam` as
`true` (Section 30.3, `cadence-seam`).

## 33. Prepared storm patterns (`stochastics.patterns` 1.0)

The prepared storm grids on a declared grid, with the units, the summary and the source series, extending the
Section 24 layout. One uncompressed ZIP archive holding exactly four NumPy `.npy` members (format 1.0, C
order, no pickled objects), each stored with the date 1980-01-01 00:00:00, create system 3 and external
attributes `0o644 << 16`, in this order:

| Member | dtype | shape | Content |
|---|---|---|---|
| `manifest.npy` | `uint8` | (bytes,) | the canonical JSON manifest |
| `values.npy` | `<f8` | (units, total steps) | the source series, as Section 24 `values` |
| `offsets.npy` | `<i8` | (patterns + 1,) | the source series' column offsets, as Section 24 `offsets` |
| `prepared.npy` | `<f8` | (patterns, units, `window_steps`) | P[i, s, t], pattern i's prepared incremental depth in unit s at step t, units in declared order |

Identical content writes identical bytes; the archive carries no wall-clock time.

Manifest fields: `contract`, `version` (`stochastics.patterns`, `1.0`); `producer` (Section 32.0); `grid`
(Section 30.6, `antecedent_offset_steps` 0); `units` (the forcing-unit rows of Section 32.1 as JSON objects,
`geometry` as lower-case hexadecimal WKB or null, sub-basins only) and `unit_table_fingerprint`; `patterns`
(the pattern-summary rows of Section 32.2 as JSON objects, `eligible_months` twelve booleans, storm rows only)
and `pattern_table_sha256`; `source`; `arrays` (per array member: `dtype`, `shape` and `content_sha256`);
`members` (per array member: `file` `<name>.npy` and `sha256`, the SHA-256 of its `.npy` bytes); and
`document_fingerprint`, the SHA-256 of the canonical JSON of every field except `members` and itself, with
`producer` reduced to its `name` (Section 32.0).

An array member's `content_sha256` does not depend on the `.npy` or ZIP writer: SHA-256 over `String`
`stochastics.patterns.array.v1`, `String` the member name, `String` the dtype (`<f8` or `<i8`), int32 the
number of dimensions, int64 each dimension, then the elements' little-endian bytes in C order.

`source` is `{"kind": "prepared"}` (the prepared grids are their own source: `values[s, i*n_w + t] = P[i, s,
t]` and `offsets[i] = i*n_w`) or `{"kind": "templates", ...}`, holding the Section 24 manifest fields
`depth_units` (the grid's depth unit), `scaling_mode`, `sub_basins` (the units' names in declared order, with
`area_m2`), `templates` (per pattern, in pattern order: `name` equal to its `pattern_key`, `start`,
`step_hours`, `interval`, `steps`, `offset`) and `provenance`, with each template's weight and eligible months
those of its pattern row; `values` and `offsets` then are exactly the Section 24 arrays. Version 1.0 records
the templates beside the grids and does not re-derive the grids from them.

A Section 24 template file converts to this archive through
`stochastics.pattern_preparation.patterns_archive_from_templates`, given the grid, the forcing units (the
templates' sub-basins in declared order) and the producer: each template becomes a direct entry aligned at its
start and is resampled onto the grid mass-conservatively (`stochastics.pattern_preparation`), which also gives the basin
average, peak window and month pools. The conversion does no unit conversion: the templates' depth unit must be
the grid's.

A reader MUST reject a file that is not a ZIP archive of exactly the four members (`archive`, or
`member-missing` for no file); a manifest that is not a JSON object or lacks a field (`manifest`); another
contract or major version (`contract`); a member that does not reproduce its `sha256` or `content_sha256`
(`member-digest`) or its `dtype` and `shape` (`member-shape`); a grid that does not reproduce its fingerprint
(`grid`); recorded units or patterns that do not reproduce `unit_table_fingerprint` or `pattern_table_sha256`
(`unit-table`, `pattern-table`); a pattern that is not a storm pattern (`pattern-kind`); and a source whose
series, offsets or template fields disagree with the grids or the pattern rows (`source`). It MUST then
recompute the summary from `prepared.npy`, the units and the grid (basin-average series Σ_s f_s P[i, s, t]
accumulated in declared order from zero, the earliest maximal K-step window, the `stochastics.pattern.v1`
hash; `stochastics.patterns.PreparedStormPatterns`) and reject the archive unless every `content_hash`
(`pattern-hash`), every `peak_value` and `peak_start_step` bit for bit (`pattern-peak`) and every other summary
value (`pattern-table`) equal the recorded rows; and reject a manifest whose decision fields do not reproduce
`document_fingerprint` (`fingerprint`). It MUST ignore unknown manifest fields. An archive binds to a
forcing-units document whose grid and unit table equal its own and to a pattern summary equal to its
recomputed summary (`binding` otherwise).

## 34. Mode 1, secondary and chain recipe columns (`stochastics.recipe` 1.0)

This section states, within the event recipe of Section 30, the values and rules of three producers: the
volume-frequency design (Section 34.1), the column groups of secondary sources added to a primary recipe (Section
34.2) and the two chain designs of the nonparametric drivers (Section 34.3). It introduces no contract and no
member other than the secondary pattern member of Section 30.4. The technical references are
[Volume-frequency recipes](reference/volume-recipes.md), [Secondary sources](reference/secondary-sources.md) and
[Nonparametric drivers](reference/nonparametric-drivers.md).

### 34.1 Volume-frequency design (`volume-frequency`)

`stochastics.recipe.volume.generate_volume_frequency` emits the decisions the reference volume-frequency driver
draws before it routes, in `PointEstimate` and `Predictive` (layout `stochastics-single-pass-v1`) and `FullUncertainty`
(layout `stochastics-full-uncertainty-v1`). The recipe declares `weight_scope` `fixed-quota-event` and the normalization
`self-normalized-within-stratum`; each bin is one stratum of `events_per_stratum` events. The required event
columns are the magnitude and pattern groups (Section 30.3), with these values:

| Column | Value |
|---|---|
| `nonexceedance`, `weight`, `stratum_id` | p and ω of the bin's within-bin rule (`MagnitudeStratification.sample_bin`, stream `Magnitude`, bin-major); the bin |
| `status` | 1 when `1 - p` exceeds the skip AEP (the weight stays non-exceeding mass), else 0 |
| `month`, `event_start` | the month drawn from the seasonality PMF (stream `Seasonality`); the naive .NET ticks of `(anchor_year, month, anchor_day_of_month)` |
| `magnitude` | X = F⁻¹(p), the curve quantile: a mean flow (curve variable `AverageFlow`, cfs or m3/s) or a volume (`Volume`, acre-feet or cubic metres) over the critical duration |
| `areal_factor` | 1 on every row |
| `target` | the target mean flow over the critical duration, below |
| `pattern_id` | the month-eligible weighted pick of `patterns.parquet` (stream `Patterns`) |
| `scale_factor` | λ = `target / peak_value` of the picked pattern, one binary64 division |
| `year_id`, `block_id`, `draw_id` | -1, -1, null |

**Target.** With D_c the grid's `critical_duration_hours`, the target is X for an `AverageFlow` curve and
V / (D_c · k_unit) for a `Volume` curve, the product D_c · k_unit evaluated first and then one division.
k_unit is the storage of one flow-hour (`stochastics.recipe.volume.storage_per_flow_hour`, the reference
`UnitConstants.StoragePerFlowHour`): under `USCustomary` the binary64 quotient 3600 / 43560 = 0.08264462809917356
acre-feet per cfs-hour, under `Metric` exactly 3600 cubic metres per (m3/s)-hour. The curve's unit system and
duration are the grid's. A certain curve contributes its parent; an uncertain curve contributes its tabulated mean
curve in `PointEstimate` and, in the knowledge-uncertainty modes, the ensemble row of each draw (`curve_row`, with
the curve identity of Section 30.6).

**Patterns and units.** `units.parquet` holds exactly one row, of kind `source`: the primary source the hydrographs
feed; the grid's `antecedent_offset_steps` is 0. Every `patterns.parquet` row is of kind `hydrograph`, its
`value_unit` the grid's flow unit (`cfs` under `USCustomary`, `m3/s` under `Metric`), its `peak_value` the positive
**peak-window mean flow** S / K_c (K_c = `critical_duration_hours / time_step_hours` steps, S the flow sum over the
earliest maximal K_c-step window of the prepared hydrograph, which starts at `peak_start_step`), and its
`content_hash` the `stochastics.pattern.v1` hash of Section 30.7 over the one source unit: SHA-256 over ASCII
`stochastics.pattern.v1`, the 64 ASCII characters of the grid fingerprint, the 64 ASCII characters of the unit
table content SHA-256, then the prepared flows as little-endian float64 in step order.
`stochastics.hydrograph_preparation` prepares the hydrographs and their summary. A summary row's weight is positive (Section 30.4), so a holder leaves out
zero-weight entries, which are never sampled; its pattern ordinals then equal its set's positions only when its set has
none.

**Scaling modes.** `configuration.scaling_mode` is `entire_pattern` or `peak_duration_window`: where the holder
applies λ. Both modes preserve the peak window, so the decisions do not depend on the mode. The apply kernel
`stochastics.apply.hydrograph.write_scaled_hydrograph` writes:
for every step t below `window_steps`, Y[t] = λ · P[t] (one binary64 multiplication) on every step under
`entire_pattern` and on the steps `peak_start_step <= t < peak_start_step + K_c` under `peak_duration_window`, the
other steps copied unchanged; nothing is written beyond the window. `write_volume_event` materializes one routed
event after checking that the recipe's grid, its unit and pattern tables and the recorded `unit_table_fingerprint`
and `pattern_table_sha256` equal the prepared hydrographs'; it refuses a declared recipe, another design, a
skipped event and an unknown `scaling_mode`.

**Manifest.** `configuration` records `magnitude`, `seasonality`, `scaling_mode`, `basis` (`AverageFlow` or
`Volume`), `critical_duration_hours` and `storage_per_flow_hour` (k_unit), and `knowledge` in the
knowledge-uncertainty modes. `inputs` records `grid_fingerprint`, `pattern_table_sha256`, `unit_table_fingerprint`,
`slot_table_sha256`, `frequency_curve_content_hash` (and `frequency_ensemble_sha256` for an uncertain curve in
`Predictive` and `FullUncertainty`), `numerics_assembly_sha256`, `model_configuration_hash` when given and
`per_event_seam` when true. The knowledge-uncertainty values follow the rainfall-frequency generator's rules
(Section 30.3): a `Predictive` recipe gives each event its own draw (`ku_group` = `event_index`) and carries
`curve_row` only for an uncertain curve and `seasonality` only for a seasonality source; a `FullUncertainty`
recipe carries them in `realizations.parquet`; a single-pass realization row holds `areal_factor` 1 and the
normalized PMF. Streams: `Magnitude`, `Seasonality`, `Patterns`, the model's event-cadence slot streams by their
own names, and the knowledge streams of `stochastics.knowledge.outer_loop.draw_knowledge`; no stream is new.

**Refusals.** The generator refuses a curve that is not a `FrequencyCurve` (tabular curves and stored point tables
are not supported by this design), a precipitation-depth curve, a curve whose unit system or duration is not the
grid's, an invalid curve or an uncertain one that is not estimated; units other than one `source` row; a non-zero
antecedent offset; patterns that are not hydrograph summaries in the grid's flow unit with a positive `peak_value`
and a peak window inside the event window; a month with positive seasonality weight (or drawn by a seasonality
realization) that no eligible pattern serves; knowledge-uncertainty sources or realization-cadence slots in
`PointEstimate`; an event-cadence slot that is not a uniform or seed slot, a grouped seed slot, a slot stream named
like a forcing stream; a frequency-curve identity outside the knowledge-uncertainty modes or for a curve without
an ensemble; and a scale factor that is not representable. A `Predictive` recipe of realization-cadence slots
whose model does not declare `per_event_seam` is refused with `cadence-seam` (Section 30.3). The generator adds no
secondary source; `add_secondaries` does (Section 34.2).

### 34.2 Secondary sources

`stochastics.recipe.secondaries.add_secondaries` adds the decisions of secondary inflow sources (a tributary, a
regulated release) to a materialized primary recipe that carries no column of their tokens. Each secondary is
named by its **content token** `{sha256hex64}#{occurrence}` (pattern `[0-9a-f]{64}#[0-9]+`), the model's seed
identity of the secondary element; a token appears once.

| Option | Event columns | Other records |
|---|---|---|
| copula-linked | `u2__<token>` (the conditional uniform, clamped to [1e-12, 1 - 1e-12]), `target__<token>` (the target mean flow over the secondary's critical duration), `pattern_id__<token>` (a row of the member `secondary_patterns:<token>`), `scale_factor__<token>` | the secondary pattern member (Section 30.4); the declaration records `pattern_table_sha256` |
| seasonal (`block` or `knn`) | `chain__secondary:<token>` (a `chain_id`, -1 on rows not routed) | the chains in `chains.parquet`; with record knowledge uncertainty a record variant `variant__<record_id>`; `inputs.record_fingerprints[<record_id>]` |
| as-is | none | none: the model replays its own series |

Copula-linked decisions are written on every row that has a month, routed or not, as the drivers draw them; a row
without a month carries NaN and -1. With p the primary row's `nonexceedance` and v, w independent uniforms:
`u2 = clamp(C.InverseCDF(p, clamp(v))[1])` for the bivariate copula C of RMC.Numerics (primary X, secondary Y);
the secondary's marginal G gives x₂ = G⁻¹(u2); the target is x₂ (basis `average_flow`) or x₂ / (D₂ · k_unit)
(basis `volume`, D₂ the secondary's critical duration, k_unit of Section 34.1); the pattern is the month pool's
pick of the secondary's own patterns at w; the scale factor is target / `peak_value`. Seasonal chains are drawn
for routed rows only: an event-window chain of `grid.window_steps` steps over the secondary's record (on the model
step), every candidate in the event month plus or minus the month tolerance for the whole window.

**Mode.** `mode` is `"default"`, the one mode; the recipe records it.

- copula-linked streams: `Secondary:{token}.Conditional` (v) and `Secondary:{token}.Patterns` (w): a table of one uniform per event from `MersenneTwister(derive_seed(master_seed, name))` in a single pass; in `FullUncertainty` realization r's generator seeded with `seed_vector(master_seed, name, R)[r]`, serial over its events
- seasonal chains: one **shared** chain per routed row: every `chain__secondary:<token>` column names the same `chain_id`; stream `Chain:secondary`, one generator seeded with `derive_seed(master_seed, "Chain:secondary")` consumed serially by the routed rows in `event_index` order across every realization
- neighbour rule (`knn`): the Lall-Sharma kernel with shared ties, k = round(√n) unless declared
- month tolerance: declared, else 1
- record variants: stream `Chain:secondary.Variant`, one generator seeded with `derive_seed(master_seed, "Chain:secondary.Variant")`, one variant per realization in order, or in `Predictive` one per `ku_group` in ascending order (per row without one)

**Record knowledge uncertainty.** A seasonal secondary declaring `variant_block_steps` resamples its record once per
knowledge-uncertainty draw into a month-aligned variant, an index map stored as a chain; the chains of that draw
index positions of the variant. In `FullUncertainty` the variant is the realization-cadence column
`variant__<record_id>` of `realizations.parquet`; in `Predictive` it is the event column `variant__<record_id>` with
`ku_group`, which is added as the event index when the recipe has none. Every row of a group, routed or not, names the group's
variant. `record_id` is the record's own identifier, else the token.

**Manifest.** The streams are appended to `streams` with the recipe's layout; `configuration.secondaries` records
`mode`, `declarations` (per token the option with its resolved settings: for a copula-linked secondary the family,
the copula and marginal parameters, the duration, the basis and `pattern_table_sha256`; for a seasonal one the
method, settings, month tolerance, variant block, `record_id` and record fingerprint) and the stream names; new
chains follow the primary's chain ids; the primary's chunk boundaries are kept.

**Refusals.** `add_secondaries` refuses a declared recipe; a token that is not a content token or appears twice; a
recipe already carrying a token's columns or one of the new stream names; a copula-linked secondary on any design
other than `volume-frequency` (it conditions on the flow-based primary event); record knowledge uncertainty in a
`PointEstimate` recipe; seasonal secondaries that do not share one record (fingerprint and `record_id`), method and
settings; a copula-linked
secondary whose patterns are not hydrograph summaries in the grid's flow unit with
positive `peak_value`, whose critical duration is not a whole number of steps within the window, or whose month
pool is empty for a drawn month; a routed row without a month, or a row with a month but no probability to condition on;
and a seasonal record whose step is not the model step, a `knn` record without features, or a variant block longer than the record.

### 34.3 Chain designs (`chain-inflow-events`, `chain-continuous`)

`stochastics.recipe.chain_drivers.generate_inflow_record_events` (design `chain-inflow-events`, column
`chain__primary`) and `generate_continuous_met` (design `chain-continuous`, column `chain__met`) resample a record
by date-index chains instead of drawing magnitudes: each row references a `chain_id` of `chains.parquet`, whose
`source_index` values are record indices (never values); the holder gathers every series of the record by them.
The methods are the block, stationary and Lall-Sharma k-nearest-neighbour chains of `stochastics.chains`. Every row
carries `stratum_id` -1, `status` 0, `log_weight` 0, `block_id` -1, a null `draw_id` and the weight **1 / Y** of
its synthetic year (Y = `counts.synthetic_years`); `year_id` in [0, Y) names the synthetic year, which the
`nominal-year` measure reads one maximum of. The manifest declares `weight_scope` `nominal-year`, the normalization
`unnormalized`, `counts.strata` 0 and `events_per_stratum` null.

| Structure | Driver | Rows and chains per realization | `year_id`, `month`, `event_start` | Season pool (default) |
|---|---|---|---|---|
| event windows | inflow only | one row and one chain of `window_steps` record steps per (synthetic year y, listed month m_w), row `y·W + w` | y; m_w; `(anchor_year, m_w, anchor_day_of_month)`, the same date every year | anchored at the window start for the whole window: month plus or minus 1 |
| horizons | both (the only one of `chain-continuous`) | one chain per horizon of H = `horizon_years` calendar years from `(anchor_year, m₀, 1)` to `(anchor_year + H, m₀, 1)` (the record step divides a day; leap days kept), H rows per horizon, row `h·H + j` | the row; m₀; `(anchor_year + j, m₀, 1)` | re-evaluated at every step: day of year plus or minus 15 |

A realization's weights therefore sum to W (the listed months) for event windows and to 1 for horizons. Y is a
whole number of horizons. The grid is the model's (its step divides the record step; its `window_steps` is the
chain length in grid steps) or, by default, the record step, the chain length, `anchor_year` 2001 and
`anchor_day_of_month` 15.

**Record knowledge uncertainty** is a year-block bootstrap of the record (blocks of `variant_block_steps`, default
365 days of steps, each start from the pool of its position's day of year, default plus or minus 15 days), kept in
`chains.parquet` as an index map over the record's own axis; the chains of its realization or group are drawn on
it, so their indices are positions that compose through the map. The cadence is per realization in
`FullUncertainty` (the realization-cadence column `variant__<record_id>`) and per `ku_group` in `Predictive` (one
group per horizon, or per synthetic year of event windows; event columns `variant__<record_id>` and `ku_group`),
recorded as `configuration.record_uncertainty.cadence` (`realization` or `ku_group`). `PointEstimate` refuses it,
`Predictive` requires it, and it requires a non-empty `record_id`. A `FullUncertainty` realization row carries
`curve_row` -1, `areal_factor` 1, a zero `seasonality`, `rate_scale` 1, `lambda_basin` NaN and
`multiplicities_ref` -1.

**Streams.** `Chain:<role>` (`Chain:primary`, `Chain:met`) seeds the chains and `Chain:<role>.Variant` the
variants, each recorded with layout `stochastics-single-pass-v1` or `stochastics-full-uncertainty-v1`. In a single pass chain c's
seed is `seed_vector(master_seed, "Chain:<role>", C)[c]`; in `FullUncertainty` realization r seeds a Mersenne
Twister with `seed_vector(master_seed, "Chain:<role>", R)[r]` and draws its C chain seeds with
`next_integers(1, 2³¹ - 1, C)`; variant g (a realization or group) is seeded with
`seed_vector(master_seed, "Chain:<role>.Variant", G)[g]`. Each chain runs its own Mersenne Twister. These streams
are package-only.

**Manifest.** `configuration` records the driver, role, method and settings, the season window and anchor,
`record_step_hours`, `record_id`, the kNN feature names, the structure (`chain_steps`, `years`, `anchor_year`, and
`months` with `anchor_day_of_month`, or `horizon_years`, `horizons` and `horizon_start_month`) and the
record-uncertainty settings; `inputs` records `grid_fingerprint` and `record_fingerprints` (the record identity, or
`record` without one, mapped to its chain-record fingerprint); `numerics_version` is set for the kNN method only.

**Helpers.** `source_indices(recipe, event_index, role=None)` returns a row's chain indices composed through its
record variant (the event column, else the realization's column): `v[i_k]` with a variant, `i_k` without; it refuses
a declared recipe, an unknown row or role, a row referencing no chain and several variant columns.
`step_year_ids(recipe, event_index, role=None)` returns the `year_id` of every step of a row's chain: step k, at the
first row's `event_start` plus k record steps (`configuration.record_step_hours`), belongs to the last row of that
chain and realization starting at or before it.

**Refusals.** The drivers refuse an unknown structure or method, a setting the method does not use or lacks, a
`knn` record without features, a block longer than the record, a mode other than the three or a realization count
other than 1 outside `FullUncertainty`, the structure-specific arguments of the other structure, a repeated or
invalid month, years that are not a whole number of horizons, a horizon record step that does not divide a day, a
record step that is not a whole multiple of the grid step, a grid whose `window_steps` is not the chain length, a
variant block longer than the record (or none given when the record step does not divide a day), and an empty
season pool on a step the chains visit.

## 35. HEC-HMS text files (`.grid`, `.met`, `.control` and `storms.csv`)

The text files a stochastic HEC-HMS run reads beside the DSS grids of Section 11.1. Writers:
`stochastics.exports.storms_csv` (Section 35.1), `stochastics.exports.hms_grid` (Section 35.2),
`stochastics.exports.hms_met` (Section 35.3) and `stochastics.exports.hms_gage` (Section 35.4). They format only and read no clock: every value comes from the
rows of a storm-transposition recipe (Section 30), the catalog grid, or the caller. None of these files
carries a contract identifier.

### 35.1 `storms.csv` and its companions

`storms_rows_from_recipe` takes every routed event (`status` 0) of a recipe, of one realization or of all, in
`event_index` order, joined to the catalog by `storm_index` and decoded by `placement_index`; the recipe's
events must carry `event_index`, `realization_id`, `status`, `event_start`, `weight`, `storm_index`,
`placement_index` and `multiplier`.

`storms.csv` is UTF-8 text: the header, then one row per event, lines separated by LF, fields joined by
commas without quoting, and no line break after the last row. Integers are decimal and doubles are Go's
`%v` text (the shortest round-trip digits, in exponent form `d.ddde+XX` when the decimal exponent is below
-4 or at least 6). The seven columns, in this order, are hms-mutator's (`bfd7459`), and hms-runner
(`6ebfd39`) keeps only rows of exactly seven fields:

| Column | Content |
|---|---|
| `event_number` | `event_index + 1` (the offset is a parameter), or with `numbering="exported"` the rank of the routed event across realizations (Section 46.1) |
| `storm_path` | the storm's DSS file name with its `.dss` suffix, supplied per catalog storm by the caller, storm-cloud names being `<YYYYMMDD>_<D>hr_st<k>_r<rank>.dss` with the rank written with at least three digits (`hms_grid.storm_file_name`) |
| `x`, `y` | the storm centre in the projection of the sidecar |
| `storm_type` | supplied per catalog storm, by default the third `_` field of `storm_path` |
| `storm_date` | `YYYYMMDD` of the event's window start, the recipe's `event_start` |
| `basin_path` | the antecedent basin path without `.basin`: one per row, or a template with the fields `storm_date`, `event_number`, `storm_index` and `realization` |

A text field is not empty and holds no comma or line break. The storm centre is measured from the
watershed's anchor cell, `(anchor_row, anchor_column)` of the valid-placement region the placements index
(`watershed_anchor`, required), whose flat index is the identity placement. A placement moves the watershed by
`placement - anchor` cells over a storm that stays where it fell, while HEC-HMS moves the storm by the
meteorologic centre minus the grid centre, so the centre written is the storm's own centre `C` moved by the
inverse: `C + (anchor_column - column) * cell_width` and `C + (anchor_row - row) * cell_height` with
`row, column = divmod(placement_index, columns)` (Section 10), in the grid's coordinates; the identity
placement writes `C`. `storm_center_rule` chooses `C`: `placement-cell-center` (the default) is the centre of
the storm's source-placement cell, `origin + (source_column + 0.5) * cell_width` and `origin + (source_row +
0.5) * cell_height` (the `.grid` storm centre; `source_placements`, one per storm, is required);
`grid-center-minus-offset` is a centre supplied per storm (`storm_centers`). The point is then projected with pyproj from the grid's CRS onto the storm-centre projection of
`storm_center_unit`: the contiguous-US Albers equal-area conic (NAD83, standard parallels 29.5 and 45.5,
origin 23 N 96 W) in US survey feet (`us-survey-foot`, storm-cloud-plugin's `.grid` projection)
or stormhub's metre SHG projection (`metre`, the unit of a model whose centres are SHG coordinates, such as
Duwamish). The unit is required: there is no default. Projected digits depend on the PROJ release and platform.

An optional nine-column form (`include_weight_columns`) appends `multiplier` and `weight`; hms-runner
`6ebfd39` does not read it. By default the event weight and the intensity multiplier go to
`<stem>.weights.csv` beside the table, in the same layout: the header `event_number,weight,multiplier` and
one row per event, `event_number` unique, `weight` the event weight under the recipe's weight scope and
`multiplier` the intensity multiplier, both as Go `%v` text.

The sidecar `<stem>.crs.json` is JSON with sorted keys, two-space indentation and a final LF. It holds
`format` and `version` (the contract, Section 49), `columns` (the table's columns), `coordinate_reference_system` (the WKT of the storm-centre projection),
`linear_unit` (`US survey foot` or `metre`), `axis_order` (`["x easting", "y northing"]`),
`storm_center_rule`, `source_coordinate_reference_system` (the catalog grid's CRS token), `event_number`
and `storm_date` (descriptions of the two columns) and, when the recipe is given, `recipe_fingerprint` and
`catalog_fingerprint`. A writer refuses a sidecar whose `columns` disagree with the table.

Conformance: the seven-column table equals the bytes of hms-mutator's `writeResultsToCSV` formatting
statements, and `go_float_text` equals Go's `%v` on a corpus of doubles (`tests/exports/fixtures/hms/`).

### 35.2 Grid Manager file (`.grid`)

`write_grid_file` writes the grids in the order given, in one of two schemas:

- `hms-4.11`, the schema of storm-cloud-plugin's `create-grid-file` action (`d754419`) and stormhub's
  `create_grid_file.py` (`6819c65`): LF line endings; a `Variant` block holding `DSS File Name` and `DSS
  Pathname`; `Reference Height Units`, `Reference Height` and `Use Lookup Table`; every block ending `End:`
  followed by a blank line; storm centres as Python's shortest round-trip text.
- `hms-4.13`, the schema HEC-HMS 4.13 writes: CRLF line endings; the manager and grid names repeated on an
  indented second line; the storm centre before the data source; `Filename` and `Pathname` without a variant;
  every block ending `End: ` with a trailing space; blocks separated by one blank line and no line break
  after the last block; storm centres as Java's `Double.toString` text.

The modified date (`d MMMM yyyy`, English month names) and time (`HH:mm:ss`) are the grid's own or the
caller's. A grid with a storm centre carries both coordinates.

`write_event_grid` writes hms-mutator's single-event grid from an `hms-4.11` catalog file (it refuses the
`hms-4.13` schema): every line outside a precipitation or temperature grid, in file order, without blank
lines and with each `End:` followed by a blank line; then the selected precipitation grid (by name or by its
1-based position among the precipitation grids with a storm centre) and the first temperature grid whose
name the selected name contains, both with `DSS File Name: data/<storm>.dss` (`Storm` by default); every line
ending CRLF. Prefixes are removed as prefixes, where hms-mutator trims a character set, so for a catalog
without temperature grids (and with names that survive its trim) the bytes are hms-mutator's.

Conformance (`tests/exports/fixtures/hms/`): `hms-4.11` equals storm-cloud-plugin's `build_grid_file` and
stormhub's writer byte for byte (with their recorded projected centres), `hms-4.13` reproduces the Trinity
River above Dallas HEC-HMS 4.13 file byte for byte, and the single-event grid equals hms-mutator's output.

### 35.3 Meteorologic model (`.met`) and control specification (`.control`)

`rewrite_met` and `rewrite_control` change the event's keys and keep every other byte, line endings
included; a call that changes nothing returns the source unchanged. In the `Precip Method Parameters`
block: `Precip Grid Name` (rewritten, never added); `Storm Center X-coordinate` and `Storm Center
Y-coordinate`, both or neither, written with six decimals (Go's `%f`); and, when a time shift is given,
`Time Shift Method` (`NORMALIZE` or `SPECIFIED`) and `Time Shift` (whole minutes, rewritten when present and
added only under `SPECIFIED`). A missing storm-centre or time-shift key is added before the block's `End:`
line, in the order X, Y, time shift, method, with the line ending of the line before it. By default the
temperature follows the precipitation: in the `Air Temperature Method Parameters` block, `Temperature Grid
Name` takes the precipitation grid name (rewritten, never added) and the time-shift keys take the
precipitation's; with `shift_temperature=False` the block is left alone, as hms-mutator leaves it, unless a
`temperature_grid_name` is given (hms-runner writes the storm name there). A model
without a precipitation block is refused.

`time_shift_minutes` is the grid start minus the control start in minutes, rounded half away from zero,
plus an optional additional offset: a grid that starts before the control window gets a negative shift. The
grid start is the start of the first DSS record (`hms_grid.grid_start_datetime`, part D of the pathname,
`2400` read as midnight ending the day).

`rewrite_control` writes `Start Date` (`d MMMM yyyy`) and `Start Time` (`HH:mm`) on every line holding them,
and `End Date` and `End Time` when an end is given; it adds no line, refuses a specification without a
`Start Date` line, and refuses an end before the start.

Conformance: on the fixtures, the rewritten lines equal hms-mutator's (`ReadMet`, `UpdateStormName`,
`UpdateStormCenter`, `UpdatePrecipTimeShift`, `ReadControl`, `AddHoursToStart`); hms-mutator also rebuilds
the file layout (a blank line before the precipitation block, block order, a final line break in the
control file), which carries no meaning and is not reproduced.

### 35.4 Gage file (`.gage`)

`write_gage_file` writes the time-series gage file of an HEC-HMS 4.13 project, in the layout HEC-HMS 4.13
writes: a `Gage Manager` block (the name, repeated on an indented line, `Version: 4.13`, `Filepath Separator`)
and one block per gage, in the order given: `Gage: <name>` and the name repeated on an indented line, `Gage
Type` (`Flow` or `Precipitation`, the two types whose layout the reference files show), an optional
`Description`, `Last Modified Date` (`d MMMM yyyy`) and `Last Modified Time` (`HH:mm:ss`) from the caller,
`Reference Height Units` and `Reference Height` (`Feet`, `32.808` by default, as HEC-HMS writes them; Java
number text), `Data Source Type` (`External DSS` for a record in an exported file, `Manual Entry` or
`Modifiable DSS`), `Filename` (relative to the project, with the project's separator), `Pathname` (D part
empty) and one `Variant` holding `Start Time`/`End Time` pairs (`d MMMM yyyy, HH:mm`, midnight as `00:00` of
its day) closed by `End Variant`. Five-space indents (seven inside the variant), blocks end with `End: ` (a
trailing space) and are joined by one blank line, CRLF line endings, no line break after the last block. Two
gages of one type may not share a name. A source element reads a flow gage through `Flow Method: GAGE_FLOW`
and `Flow Gage: <name>` in the basin model, which stays the caller's.

Conformance: the gage file of HEC-HMS 4.13's routing verification project (one precipitation and three
flow gages, `Manual Entry`) and an `External DSS` flow gage of the Trinity River above Dallas model are
reproduced byte for byte (`tests/exports/fixtures/hms-gage/`).

## 36. Forced-storms record (`stochastics.forcing.forced-storms` 1.0)

The record of a catalog built with forced storm dates (`stochastics gridded catalog --forced-dates`,
`stochastics.gridded.assemble`), written as `<name>.catalog-forced.json` beside the blob `<name>.catalog`
(`forced_storms_path`). The blob (Section 9, `stochastics.forcing.catalog-blob` 1.2) is unchanged byte for
byte: its free-text `provenance.selection` names the forced dates and the record's file name, and a catalog
built without forced dates has no record. The record binds to the blob by its content fingerprint.

A forced date is an exact window start (`YYYY-MM-DD`, the 00 hour; `YYYY-MM-DDTHH`; or `YYYY-MM-DDTHH:MM:SS`
on a whole hour) or an inclusive window `<first>/<last>`; dates are given as a comma list or a JSON array of
strings. Two forced dates that name the same start or the same window, in any of these layouts, are refused
as repeats. A window picks, among the storm-statistics rows (Section 7.1)
whose start lies in it, the row of the largest mean, ties going to the earliest start; only rows of the
statistics table are searched, and a date that admits no row is refused.

- `enter` (the default mode): every forced storm enters the catalog, and the ranking fills the remaining
  places of `top` in por_rank order, skipping a ranked storm that starts fewer than `separation_hours`
  (the duration plus the rank buffer) hours from a forced storm. More forced dates than `top`, forced starts
  closer than `separation_hours` to each other, or a ranking too short to fill are refused. A forced storm
  would have ranked when its window start is that of a storm of por_rank 1 to `top`, or lies fewer than
  `separation_hours` hours from one; it then displaces that ranked storm, which the fill leaves out, and counts
  in its place, so it is statistical. A storm that is not forced came from the ranking and always would have
  ranked, a fill storm past por_rank `top` included. The fixed-basin selection (`select_top_storms`) applies the
  same rule to the ranked windows of the basin depth. A forced storm keeps its por_rank when the
  ranking holds its start; the others take the ranking's largest rank plus their position among them in
  start order.
- `replace-candidates`: the statistics rows the forced dates admit are ranked as the `rank` command ranks
  (Section 7.2) and cut to por_rank 1 to `top`, as storm-cloud's `specific_dates` does; such storms are
  recorded as not forced and as would have ranked, with the forced date that admitted them.

Encoding: UTF-8 JSON with sorted keys, two-space indentation, shortest round-trip floats and a final LF,
written atomically. Fields:

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.forcing.forced-storms`, `1.0`; a reader accepts major version 1 and ignores unknown fields |
| `content_fingerprint` | the blob's content fingerprint (Section 9.3), 64 lower-case hexadecimal characters |
| `mode` | `enter` or `replace-candidates` |
| `forced_dates` | the dates as given |
| `window_rule` | the text of the window rule |
| `top` | the catalog size the build asked for, forced storms included |
| `separation_hours` | the duration plus the rank buffer, in hours |
| `arrival_rate_rule` | `statistical` or `record-count` (always `record-count` under `replace-candidates`) |
| `statistical_arrival_rate` | storms per year: `sum 1 / exposure_years` over the statistical storms, summed in catalog order |
| `storms` | one object per blob storm in catalog order: `storm_date` (`YYYY-MM-DDTHH:MM:SS`), `source_rank` (integer or null, the blob's), `forced` (bool), `forced_date` (text or null), `would_have_ranked` (bool), `statistical` (`not forced or would_have_ranked`) |

A statistical storm is one that rate and seasonality statistics count (`statistical_storm_mask`). Under the
`statistical` rule, a blob holding a forced storm that would not have ranked declares the statistical
arrival rate with source `user_specified`, so consumers of the operative rate leave those storms out; when
every forced storm would have ranked, under `record-count`, and under `replace-candidates` the blob keeps the
`record_count` rate. Under `statistical` a catalog without any statistical storm is refused. A reader refuses
another contract or major version and a missing or mistyped field; `statistical_storm_mask` refuses a record
whose storm dates differ from the catalog's.

## 37. Isopercentile normalization record (`stochastics.normalization.isopercentile` 2.0)

`stochastics.normalization.normalize_catalog` rescales transposed storms by a precipitation-frequency normal
grid `A` (one duration and one statistic of the annual maxima) at the new location over the observed location,
cell by cell, so a transposed depth keeps the percentile of its local climatology. The statistic is `quantile`,
a frequency depth at one annual exceedance probability (for example 72-hour 1-percent Atlas 14 depths, or an
AORC GEV quantile), or `mean-annual-maximum`, each cell's mean annual maximum (the first L-moment), the index of
the index-flood method (Dalrymple 1960; Hosking and Wallis 1997, section 1.3). A quantile grid keeps the
percentile exactly at its own AEP; the index keeps it at every AEP wherever the two locations share one growth
curve, and records no AEP. Only the values' ratios act on the storms: the statistic names the grid, and two grids
of the same values normalize a catalog to the same depths. The kernels read the storm at `c + d` under the fixed watershed cell
`c`; the producer factors the ratio exactly: each storm block is divided by `A` at its observed cells and
rounded to float32 once, and the catalog's `climatology_adjustment` (Section 9.2) is `A` itself, so every
kernel consumer samples normalized depths unchanged (relative error at most `2**-24` per cell). Under the
reciprocal direction the blocks are multiplied by `A` and the adjustment is `1 / A`. The normal grid lives on
the catalog grid, or on a wider grid aligned with it: the same cell sizes and CRS token, an origin a whole number
of cells from the catalog grid's origin (to a billionth of a cell), covering every catalog cell
(`read_normal_grid(..., margin_cells=m)` warps the raster onto the catalog grid widened by `m` cells on every
side). `normalize_catalog` reads `A` at the catalog's own cells, so a wider grid normalizes the catalog exactly as
its catalog window does; the cells beyond the catalog grid give the export helpers the normal depths of storm
cells moved off it. Every cell of the normal grid is positive and finite, and its fingerprint covers the whole
grid. A grid that is not aligned, or does not cover the catalog grid, is refused. A catalog that already carries a
climatology adjustment, or a calibrated arrival rate, is refused (normalize, then calibrate).

The record is the JSON object `IsopercentileNormalization.to_dict` returns, which a caller keeps with the
normalized catalog; `from_dict` refuses a missing or unknown field. Fields, in order (a version 1.0 record has
no `statistic`, its grid is a quantile, and it still reads and writes as 1.0):

| Field | Content |
|---|---|
| `contract` | `stochastics.normalization.isopercentile` |
| `producer`, `producer_version` | `isopercentile`, `2.0` (or `1.0`, read) |
| `applied_by` | `stochastics` or `hec_hms`: who applies the ratio to the storms the runoff model reads |
| `ratio_direction` | `destination_over_source` (the default, the HEC-HMS bias-grid reading) or `source_over_destination` |
| `normal_grid_fingerprint` | SHA-256 of the canonical stream (Section 9.3 framing): `String` `isopercentile`; float64 grid origin x and y, cell width and height; int32 rows and columns; `String` CRS; float64 duration; for a quantile grid float64 AEP, for a mean-annual-maximum grid float64 NaN (the quiet NaN `0x7FF8000000000000`) followed by `String` `mean-annual-maximum`; `String` units; int64 cell count; the flat row-major little-endian float64 values |
| `normal_grid_source`, `normal_grid_file_sha256` | the grid's source description and the SHA-256 of the file it was read from (or empty text) |
| `duration_hours` | the normal grid's duration |
| `statistic` | `quantile` or `mean-annual-maximum` (version 2.0 only) |
| `annual_exceedance_probability`, `normal_grid_units` | a quantile grid's AEP in (0, 1), `null` for a mean-annual-maximum grid; the depth units |
| `source_catalog_fingerprint`, `source_rainfall_fingerprint` | the content and rainfall fingerprints of the catalog before normalization |
| `normalized_catalog_fingerprint`, `normalized_rainfall_fingerprint` | the same of the normalized catalog |

Both appliers produce the same sampling catalog; they differ in the export. Under `stochastics`,
`normalized_storm_block` multiplies the unadjusted storm block by `A(x + m) / A(x)` (or the reciprocal) for the
storm's displacement `m`, on its observed footprint, and HEC-HMS applies no bias grid; a storm cell whose moved
position leaves the normal grid is refused by default (`outside_grid="refuse"`) or left unscaled under
`outside_grid="unit_ratio"`, so a normal grid wider than the catalog grid by the storms' reach keeps the default
refusal practical; under `hec_hms`, the
raw storm is exported and HEC-HMS receives the normal grid unchanged (`hms_bias_grid`, the normal grid's own
values on its own grid, a wider one included), and `require_bias_grid_file` refuses a staged file whose SHA-256
is not the record's. The staged file is the raster `read_normal_grid` warped, which HEC-HMS reads itself, while
the sampling catalog was normalized with the warped values; the two agree only as far as HEC-HMS's sampling of
the raster agrees with that warp. The ratio is applied
exactly once: `require_single_application` refuses `stochastics` with an HEC-HMS bias grid and `hec_hms`
without one; each export helper refuses a record of the other applier; `normalized_storm_block` refuses a
catalog that is not the record's source catalog; and `normalized_storm_block` and `hms_bias_grid` refuse a
normal grid that is not the record's.

**Scaled HEC-DSS grids.** Under `stochastics`, `normalized_shg_grids(grids, catalog, storm_index, displacement,
normal, record, *, outside_grid="refuse")` scales the unadjusted SHG precipitation grids of a catalog storm on its
footprint (as `stochastics.exports.dss.grids_from_extracted_storm` builds them) for the DSS export of Section 11.1.
Each cell with data, the binary64 AORC value `k · 0.10000000149011612` of a count `k`, becomes
`float64(float32(value)) · ratio`, with the cell's ratio from the same footprint computation
`normalized_storm_block` uses, so the result equals `normalized_storm_block` bit for bit on every cell with data
whenever the catalog block holds the extraction's binary32 millimetres; cells without data stay NaN; a cell
whose ratio is 1 writes the binary32 cell of the unscaled grids. Against the product of the binary64 AORC value
itself, the written binary32 cells differ by at most one binary32 step. A cell moved outside the normal grid is refused
under `outside_grid="refuse"` and left unscaled under `"unit_ratio"`. It refuses a record that HEC-HMS applies,
temperature grids (never scaled), a catalog that is neither the record's source nor its normalized catalog, a
normal grid that is not the record's, a catalog grid not made of whole 4-km SHG cells, grids that do not cover the
storm's footprint, and grids holding a value off the AORC count lattice (grids scaled already, which scaling
again would scale twice). That last refusal is a best-effort lattice check: grids scaled by an integer ratio,
or holding only zeros and NaN, pass it. The DSS writers stay formatting-only.

Effects (`tests/normalization/`, pinned in `fixtures/effect_pins.json`): exposure weights, valid placements
and the return-period caps at a fixed arrival rate are unchanged bit for bit; enumerated depths, depth strata
and a calibrated arrival rate change. The geometry ceiling `C_geom` is the largest normalized basin-average
depth, so it changes with the normalization (+4.7 to +7.6 percent in the package's Atlas 14 test matrix) and
is unchanged only for a spatially uniform normal grid. The source basin-average depths of the catalog are
kept as recorded.

## 38. Transposition-domain file (`stochastics.domain.transposition-domain` 1.0)

`stochastics.domain.write_domain_geojson` writes the transposition domains of one watershed that
`stochastics.domain.build_transposition_domains` draws (SLAM's similarity and significance domains,
[SLAM transposition domains](reference/domain.md)); `domain_geojson` returns the same document as a dictionary.
The package writes the file and has no reader for it.

The file is an RFC 7946 GeoJSON `FeatureCollection` in longitude and latitude (WGS 84), written as one line of
compact JSON (`json.dumps` with the separators `,` and `:`, non-ASCII characters escaped), UTF-8 with one LF at
the end on every platform. Coordinates are the outline's binary64 vertices in shortest round-trip text. The
members, in order:

| Member | Content |
|---|---|
| `type` | `FeatureCollection` |
| `format` | `stochastics.domain.transposition-domain` (a foreign member) |
| `format_version` | `1.0` (a foreign member) |
| `metadata` | optional, the run record `TranspositionDomainRun.metadata` (below) |
| `features` | one `Feature` per drawn domain, in the order given: `type`, `properties`, `geometry` (the outline's GeoJSON geometry) |

A similarity size whose outline is empty, or a significance level no anchor passed, has no feature. The feature
properties keep SLAM's attribute names:

| Mode | Properties |
|---|---|
| Similarity | `area_mult` (number, the target size as a multiple of the watershed's area), `area_km2` (number, the outline's area in EPSG:6933, square kilometres), `area_ratio` (number, `area_km2` over the watershed's EPSG:6933 area), `mode` = `SIM` |
| Significance | `GSL` (number, the significance level), `area` (number, the outline's planar area in square degrees), `original_polygons` (integer, the polygons the outline was merged from), `mode` = `SIG` |

The `metadata` member, when written, holds `compatibility` (`corrected` or `slam-compatible`), `mode`,
`composite` (`mean` or `median`), `duration_hours` (integer), `bootstrap` (the random stream, below),
`bootstrap_trials` (integer), `excluded_bootstrap_trials` (integer, the trials whose statistics were undefined and
set aside), `dropped_years` (the years whose maxima were all missing, ascending) and, only when the run used
another zero-cell rule than `kept-at-anchors` (the default, SLAM's), `zero_cells` (`kept` or `dropped`).

The `bootstrap` object names the draws behind the p-values. In the corrected behaviour (the default) the year
draws come from the stream `TranspositionDomain:Bootstrap` of the caller's seed, a signed 64-bit cloud-compute
seed folded as `stochastics.random.cc_stream_name` folds it: `generator(master, stream).integers(0, years,
size=(trials, years))`, with `master` the seed's low 31 bits (`split_cc_seed`) and `stream`
`TranspositionDomain:Bootstrap`, or `TranspositionDomain:Bootstrap#<high>` when the seed's high part is not zero;
the object is `{"generator": "PCG64", "master_seed": master, "stream": stream, "seed": seed}`. In the
SLAM-compatible behaviour the draws are NumPy's legacy `RandomState(42)` and the object is
`{"generator": "RandomState", "master_seed": 42, "stream": null, "seed": 42}`.

The two behaviours differ only where the domain reference page's table says (among them the first
annual-maximum window, missing stamps and hours, undefined bootstrap trials, the significance levels and pass
counts, and the bootstrap draws). A file whose
`metadata.compatibility` is `slam-compatible` reproduces the outlines and attributes of SLAM-SIGSIM's own scripts
within the bands that page records; a corrected file does not. A file written without `metadata` does not record
which behaviour drew it.

## 39. Arrival-rate calibration record (`stochastics.transposition.arrival-rate-calibration` 1.0)

`stochastics.transposition.rate.ArrivalRateCalibrator.calibrate` returns the frozen calibration of a storm
catalog's arrival rate against observed anchor depths, `ArrivalRateCalibration`; its record is the JSON object
`ArrivalRateCalibration.to_dict` returns and `from_dict` reads, in place of the reference XML artifact.
The summary dictionary of `stochastics.transposition.analyzer.calibrate_arrival_rate` carries it as `record`. The
fields, in the order `to_dict` writes them:

| Field | Content |
|---|---|
| `contract`, `version` | `stochastics.transposition.arrival-rate-calibration`, `1.0` |
| `calibrated_rate` | the calibrated arrival rate, storms per year (the median of the feasible per-anchor back-solves) |
| `catalog_arrival_rate` | the catalog's operative arrival rate at calibration |
| `catalog_fingerprint` | the original input catalog's content fingerprint at calibration time, before applying the new rate (Section 9.3) |
| `basin_hit_probability` | the thinning probability the back-solve used |
| `simulated_hits` | integer, the simulated basin hits (0 for exact enumeration) |
| `prng_seed` | integer, the calibration seed |
| `verification_years` | integer, the verification run length (0 for exact enumeration) |
| `method` | `exact_enumeration` or `monte_carlo` |
| `exceedance_convention` | `strict` or `inclusive` |
| `critical_duration_hours` | the critical duration, or `null` for whole-block depths |
| `depth_units`, `anchor_source_identity` | the declared depth unit and the observed source identity (text) |
| `context_fingerprint` | the calibration context identity (below), or empty text |
| `evaluated_pair_count` | integer, the pairs exact enumeration evaluated (0 for Monte Carlo) |
| `anchor_return_periods`, `anchor_depths` | arrays, the anchor return periods and observed depths |
| `anchor_severities`, `anchor_relative_standard_errors`, `anchor_rates` | arrays, per anchor: the severity, the binomial relative standard error of the back-solved rate (0 for exact enumeration) and the back-solved rate (infinite for an anchor of zero severity) |
| `anchor_feasible` | array of booleans, per anchor |
| `anchor_aep_residuals` | array, the model AEP minus the observed AEP at each anchor |
| `arrival_model` | written only for a count law other than Poisson: the calibrated model's `provenance()` record at the calibrated basin rate (Section 30.3, arrival-model years); absent for Poisson, so a Poisson record keeps every byte |
| `verification_return_periods`, `verification_residuals` | arrays, the verification read return periods and the quantile read minus the anchor depth |
| `messages` | array of text, the feasibility and diagnostic messages |

`from_dict` refuses a record whose `contract` differs or whose major version is not 1, and a record without
`calibrated_rate` or `catalog_arrival_rate`; every other field takes its default when absent
(`basin_hit_probability` 1, the counts and the seed 0, the arrays empty, `method` `monte_carlo`,
`exceedance_convention` `strict`, `critical_duration_hours` `null`, `depth_units` `catalog-depth-unit`,
`anchor_source_identity` `caller-supplied`, `context_fingerprint` empty), and unknown fields are ignored. The
method and convention also accept the reference member names (`ExactEnumeration`, `MonteCarlo`, `Strict`,
`Inclusive`).

The count law of a calibration is the analyzer's `arrival_model` (`ArrivalRateCalibrator.resolve_arrival_model`): a
calibrator without a model takes it, and a calibrator whose model names another law (family and count parameters;
the mean is solved) is refused, so a calibrated rate is never read through another link than the one that solved
it.

`ArrivalRateCalibration.apply_to(catalog)` derives a catalog carrying the calibrated rate under `calibrated`
provenance and refuses a catalog whose content fingerprint is not `catalog_fingerprint` (compared without
regard to letter case). `apply_to(analyzer, settings)` refuses unless `context_fingerprint` equals the context
fingerprint `settings` computes for the bound analyzer.

**Context fingerprint.** The lower-case hexadecimal SHA-256 of the UTF-8 text of the reference
`CalibrationContext` element, unformatted (`SaveOptions.DisableFormatting`), so a record calibrated by either
implementation applies on the other:

```
<CalibrationContext Pairs="{pairs}" HitProbability="{p}"><ArrivalRateCalibrator SimulatedHits="{n}"
 VerificationYears="{y}" PRNGSeed="{seed}" Method="{ExactEnumeration|MonteCarlo}"
 ExceedanceConvention="{Strict|Inclusive}"[ CriticalDurationHours="{d}"] DepthUnits="{units}"
 AnchorSourceIdentity="{source}"><Anchor T="{T}" Depth="{Q}" />...</ArrivalRateCalibrator>[<ArrivalModel
 Family="{family}" {attributes} />]<Domain><Cell Index="{i}" Weight="{w}" />...</Domain></CalibrationContext>
```

The `ArrivalModel` element is written only for a count law other than Poisson, so a Poisson context is the
reference one byte for byte. Its attributes carry the law without its mean: `Shape="{k}"` (negative binomial),
`Trials="{n}"` (binomial), `RecordYears="{years}" RecordCountsSha256="{sha}"` (empirical), and `Boundaries`,
`Shapes` (space-separated G17), `ReferenceScale`, `Activity`, `RecordCountsSha256` and `WaterYearsSha256`
(water-year-coupled).

The text is shown wrapped; it has no line breaks, and its attributes are separated by one space. `Pairs` is the
depth table's context fingerprint of the prepared kernels at the critical duration
(`stochastics.transposition.depth_table.context_fingerprint`, the `sst-pair-depth-v1` stream); `HitProbability`
is the analyzer's basin hit probability; the `Domain` cells are the transposition-domain mask's cell indices and
weights in mask order. An element without anchors is written self-closing (`<ArrivalRateCalibrator ... />`), and
`<Domain />` stands for a domain without cells. Integers are decimal text; every binary64 value is the .NET
`SerializationUtilities.FormatDouble` text, `ToString("G17", CultureInfo.InvariantCulture)`, whose non-finite
values are `NaN`, `Infinity` and `-Infinity` (the calibrator's validation refuses non-finite anchors and
durations, so a valid context holds none). Attribute text escapes `&`, `<`, `>` and `"` as entities, and carriage
return, line feed and tab as `&#xD;`, `&#xA;` and `&#x9;`.

## 40. Continuous-simulation state record (`stochastics.state-record` 1.0)

The daily model states an initial condition is resampled from: the continuous state record, read and
written here by `stochastics.records.states` (`read_state_record`, `write_state_record`).

- **Text.** UTF-8, LF. Lines: `# stochastics.state-record,1.0`; `# unit_system,USCustomary` (or `Metric`);
  `# interval_hours,24`; `# rows,<N>`; `# fingerprint,<sha256 hex64>`; one
  `# column,<name>,<kind>,<element_id>,<token>,<parameter>,<units>,"<element display name>"` per column (the
  display name double-quoted, embedded quotes doubled); the header `time,ticks,<name 1>,...`; then one row per day,
  `yyyy-MM-ddTHH:mm:ss` at 00:00, the same instant as int64 .NET ticks, and each value as G17 (`NaN` for NaN).
- **Columns.** `ic__{token}.InitialDeficit` (`initial-condition`, Deficit+Constant, in / mm),
  `ic__{token}.InitialDischarge` (`initial-condition`, Recession, cfs / m3/s), `pool__{token}` (`record`,
  `InitialElevation`, ft / m); `{token}` the owner's seed-identity content token. A column name is its recipe
  column (Section 30.11). `NaN` = the configured value. Since text revision 86 the parameters also name the canopy and
  per-unit states a model records: `InitialCanopyStorage` (in / mm) of a lumped sub-basin with a canopy, and, for a
  sub-basin run by hydrologic response units, one `ic__{token}.{stem}[{hru-guid}]` column per unit state, `{hru-guid}`
  the unit's identifier in the lower-case `D` form (`8-4-4-4-12` hexadecimal digits) and `{stem}` one of
  `InitialDeficit`, `InitialCanopyStorage`, `SnowWaterEquivalent`, `ColdContent`, `LiquidWater` (in / mm),
  `ColdContentAti` (deg F / deg C) and `MeltRateAti` (deg F-day / deg C-day), the last two for a temperature-index
  pack (`stochastics.records.states.HRU_STATE_STEMS`, `hru_state_parameter`). The text layout and the fingerprint are
  unchanged.
- **Fingerprint.** SHA-256 of the UTF-8 bytes `<format name>/1.0\n` (the name the first line declares), the unit-system name and `\n`, each
  column name and `\n` in order, then per row the little-endian int64 ticks and each value's little-endian binary64
  bits (a NaN as .NET `double.NaN`, `0xFFF8000000000000`, the bits `"NaN"` parses to). Element identifiers and names
  are excluded. A reader MUST refuse a record whose content does not reproduce the declared fingerprint.

## 41. Materialized forcing (`stochastics.forcing.materialized` 1.0)

One artifact stores one physical variable of one routed event or complete chain
group. It does not replace the recipe, alter decisions, resample, convert units or
materialize unsupported model-held slots. The implementation is
`stochastics.contracts.materialized`; deterministic applications and transport
adapters are `stochastics.apply.materialized` and `stochastics.exports.materialized`.

### 41.1 Archive and arrays

The ZIP archive has exactly `manifest.json`, `values.npy` and `time_bounds.npy`,
without duplicates. The reference writer stores uncompressed members with the
1980-01-01 ZIP timestamp. Readers accept other ZIP/NPY writers. NumPy object/pickle
payloads are forbidden. `values` is little-endian float64, finite and nonnegative
for precipitation/PET. `time_bounds` is little-endian int64 `(time, 2)`, exact .NET
ticks of ordered positive nonoverlapping intervals in the proleptic Gregorian
calendar. Gaps are retained; overlapping or reversed support is refused.

`unit-time` values have shape `(unit, time)`, with `unit_ids` selecting field table
rows in declared order. `geographic-grid` values have shape `(time, latitude,
longitude)`, strictly monotone finite axes in valid degree ranges and CRS
`EPSG:4326`. Unit geometry is retained as original hexadecimal WKB and CRS strings.
Nullable unit areas/fractions use JSON null and reconstruct the original NaNs for
the unchanged Section 30.7 table hash. Coordinates are never reordered implicitly.

### 41.2 Manifest and identity

The manifest includes exact contract/version (`1.0`; unknown versions refused),
recipe fingerprint, global event index, event start and existing single-row
content SHA-256, grid declaration, original recipe unit-table fingerprint, field
unit-table fingerprint and rows, selected unit IDs, variable/units, layout,
coordinates/CRS, calendar, `dotnet_ticks` encoding, interval support, clock
(`UTC` or `unspecified`), nonempty named source fingerprints and JSON provenance.
Field units can differ from a primary recipe's units for a secondary or explicit
record holder; the two identities are separate and both are retained.

`recipe_member_sha256` records the existing Section 30.7 content hashes of
realizations, strata, chains, patterns, units, slots and each secondary pattern
table (`secondary_patterns/<token>`). `recipe_group_content_sha256` is null for
single-event designs; chain designs bind the concatenated original event rows
sharing that event's realization and primary chain. These hashes cover realized
decisions excluded from the recipe manifest fingerprint and are rechecked by
`validate_recipe` and both readers' `recipe=` option.

Supported variables/units: precipitation `mm`, `in`, `mm h-1`; flow `m3/s`,
`ft3/s`, `cfs`; temperature `K`, `degC`, `degF`; PET `mm/day`, `in/day`.
These names do not trigger conversion. Caller-supplied materialized arrays retain
caller-declared provenance; a hash is not evidence of the truth of that declaration.

Each `arrays` record contains dtype, shape, SHA-256 of complete `.npy` bytes and
canonical `content_sha256`. Array content uses `CanonicalStream`: String
`stochastics.forcing.materialized.array.v1`, String member name, String dtype
(`<f8` or `<i8`), int32 rank, int64 dimensions, then C-order little-endian bytes.
String framing is the existing int32 UTF-8 length prefix. The artifact
`fingerprint` is SHA-256 of canonical JSON
`{"metadata": <manifest excluding arrays/fingerprint>, "arrays": <name: content hash>}`.
Thus writer metadata, compression and physical member hashes do not affect
content identity. All declared provenance is covered; metadata edits change identity.

### 41.3 Reader and application obligations

Readers check exact member membership, uncompressed-byte budget, physical hashes,
dtype/shape/content hashes, metadata validity and complete artifact fingerprint.
They reject missing data, unsupported versions/layouts/units, broken unit order,
nonfinite values and incompatible recipe/event identities. Optional `recipe=`
checks the original recipe binding after standalone validation. No reader runs a
sampler or an application kernel to regenerate missing data.

Dense adapters call existing scale/gather/transposition kernels with decided
indices and multipliers. They preserve original holder identities and require
explicit unit mapping when an older recipe carries no unit table. Model-held slots
and skipped events are refused. Temperature retains original daily block dates
and actual day count, rather than padding or shifting it to rainfall's event clock.
Chain products cover a whole chain group and retain membership and source-index hash.

### 41.4 Export profile and limitations

NetCDF retains exact float64 values and int64 tick bounds alongside CF-style
relative-second time and interval coordinates, variable units, axes and canonical
manifest/fingerprint. The reader checks both representations and refuses precision
loss or reordered axes. RainyDay admission requires an exact UTC hourly day and
lossless float32 values; it then uses the existing daily writer unchanged.
STAC verifies assets before publishing their byte multihashes and semantic identity,
uses explicit UTC interval dates, and never guesses a geography or timezone.
NetCDF global attributes `stochastics_metadata` and `stochastics_fingerprint`
carry the canonical manifest and artifact identity. STAC asset
`stochastics:content_sha256` carries the same identity; Item properties
`stochastics:recipe_fingerprint`, `stochastics:event_index`,
`stochastics:unit_table_fingerprint`, `stochastics:variable`, `stochastics:units`
and `stochastics:sources` retain their corresponding manifest values.

No new numerical or empirical scientific claim is made by this serialization
contract. Shared-kernel replay is regression evidence. Independent-reader tests
state shared HDF5 limitations. HEC consumer conformance, scientific generator
qualification, model-state slots and cloud-scale performance have separate scopes.

## 42. Fixed sampling plan (`stochastics.sampling.plan` 1.0)

This opt-in JSON document owns design identity, fixed KU/NV allocation and all
declared random assignments. Required top-level fields are `contract`, `version`,
`design_id`, `revision`, `master_seed`, `ku`, `nv`, `binding`, `streams`,
`software` and `identity`. The identity is SHA-256 of UTF-8 canonical JSON with
sorted keys, compact separators, Unicode retained and non-finite values refused,
excluding only `identity`. All assignment values and source bindings participate.

`ku` records count, method, named uniform columns, named source seeds,
population size and optional resampling indices. `nv` records per-stratum
counts and masses, method, named uniform/seed columns, and weight semantics.
NV row order is realization, stratum, sample. `streams` records each namespaced
positive-int32 seed, collision counter and generator. The namespace hashes the
contract/version/design/revision/master/key/counter; seed collisions are resolved
deterministically while constructing the complete fixed plan. `software` records
NumPy and Numerics versions and derivation identity. Readers consume the stored
assignments rather than regenerating them on another runtime.

The recipe stream layout is `stochastics-plan-v1`, with the complete document at
`inputs.sampling_plan`. Counts and master seed must agree. It cannot be attached
to a legacy layout. Sample identity is `<plan identity>:<zero-based event index>`;
CC job numbering remains a separate slice-index mapping. Existing identifiers,
default layouts and persisted recipe bytes are unchanged without opt-in.

MC/LHS percentile methods, seed-driven KU source semantics, bootstrap/jackknife
indices, weight authority, adapter limits and the reserved future KU proposal
contract are specified in [Fixed sampling plans](guides/sampling-plans.md).
File and object-store companions precede eventstore integration. Additional samples require
a new revision/identity; no plan append operation exists.

### 42.1 Job assignments (`stochastics.sampling.job-assignments` 1.0)

The optional `seeds.json` companion is written by
`stochastics.sampling.jobs.JobAssignments.from_recipe(recipe, slice_index)`.
It contains the complete immutable sampling `plan`, `run_seed` equal to that
plan's master seed, `recipe_fingerprint`, `slice_index_fingerprint`, a positive
`first_event_number`, and `assignments` in sample order. It requires one recipe
row per job. Existing recipe and slice formats are unchanged.

Assignment i records `event_number = first_event_number + i`, `event_index = i`,
its `realization_id`, `stratum_id`, `sample_id`, NV `uniforms` and `seeds`, and
KU `ku_uniforms` and `ku_source_seeds`. Values are copied from the existing plan;
no random number is generated. The KU source seed is run-level authority for
the existing source algorithm, not a newly derived per-realization seed.
Consumed KU row choices and transformed quantities remain in the authenticated
recipe side tables. Weights remain exactly the recipe weights.

`identity` is SHA-256 of canonical JSON excluding itself (sorted keys, compact
separators, UTF-8, no NaN/Infinity). Readers validate all fields, hash and values
against the embedded plan, then bind to the exact recipe, plan and slice-index
identities before selecting a job. The selected slice retains its existing byte
and content checksums. Event-cadence model slots are additionally compared with
their assigned plan values, including declared shared streams.

Any positive starting number is supported; it need not align with a realization
boundary. Realization membership follows sample position, never floor division
of the external job number. Reordered jobs and retries consume the same values.
Missing declared files, wrong numbering, foreign identities and legacy Go seed
documents are refused. Persistence does not overwrite another document.
These hashes establish content identity, not author authentication. The caller
must supply the intended recipe/index from its trusted run configuration.

The adapter is limited to existing fixed-plan generators (rainfall-frequency and
SST fixed quotas); plugin generation currently supports rainfall-frequency.
It adds no RNG, scientific correction, adaptive design, new KU method, eventstore,
or uncertainty-coverage claim. Native reservoir internals retain their existing
feature/item substream contract; this transport does not relocate that kernel.

## 43. Pair depth table cache (`stochastics.transposition.depth-table` 1.0)

The once-per-study file of a `stochastics.transposition.depth_table.TranspositionDepthTable`: the pair
table a transposition design, the IID sampler and the basin-parent fit read, built once by
`TranspositionDepthTable.create` and reused by every parent and rerun of a study.
`TranspositionDepthTable.save` writes it, `TranspositionDepthTable.load` restores it for kernels of the
same binding, and `TranspositionDepthTable.cached` keeps one file per binding in a folder. The catalog
and the kernels stay separately bound (Sections 9 and 23); the file holds no rainfall and evaluates
nothing on load.

### 43.1 File

One file, by convention `<context fingerprint>.depth-table.npz`: an uncompressed ZIP archive whose
members are `.npy` files (format version 1.0, no pickled objects) named `<member>.npy`, written in the
order `storm_indices` (int64), `placement_indices` (int64), `depths` (float64, catalog units),
`peak_start_hours` (float64) and `nominal_probabilities` (float64), one value per pair in catalog then
placement order, `storm_depth_scans` (int64, one per storm: its first invalid flat block index, or -1),
and `manifest` last (the canonical JSON of Section 0 as uint8). Each member carries
ZIP64 headers and is dated 1980-01-01T00:00:00 with host system 3 and permissions 0644, so equal
tables give identical bytes on every platform; the file is published by atomic replacement of a
sibling temporary file.

### 43.2 Manifest

| Field | Meaning |
|---|---|
| `contract`, `version` | `stochastics.transposition.depth-table`, `1.0` |
| `generator`, `generator_version` | `stochastics` and the package version |
| `method` | `exact` or `fft` (`DEPTH_METHODS`) |
| `critical_duration_hours` | the peak duration, or null for whole-block depths |
| `context_fingerprint` | the table's context fingerprint (catalog content, geometry, placement order, duration, method) |
| `metric_fingerprint` | the table's metric fingerprint (the rainfall fingerprint in place of the content fingerprint) |
| `catalog_content_fingerprint` | the bound catalog's content fingerprint (informational) |
| `pair_count` | the number of pairs |
| `arrays` | per member: `dtype`, `shape` and the SHA-256 of its `.npy` bytes |

### 43.3 Reader obligations

A reader validates the catalog and the kernels as `create` does, then refuses the file unless its
members are exactly the seven above, every array reproduces its recorded digest, the critical duration
and the method are the requested ones, the context fingerprint equals the one recomputed from the
caller's kernels, the pair indices are the kernels' catalog-then-placement pairs, the nominal
probabilities are bit for bit those the catalog gives, and the depths are finite and non-negative; it
then takes the block scans as the storms' scan results (refusing one that disagrees with a scan a storm
holds) and the metric fingerprint as the table's, both bound by the context fingerprint, so neither
the catalog validation nor a later rebinding reads a block. A
refused file is rebuilt explicitly, never silently reused; `cached` raises on one. The exact depths a
`fft` table evaluates for drawn pairs (`pair_peaks`) are kept in a separate file (Section 43.4). A
catalog re-rated by `StormCatalog.with_arrival_rate` has another content fingerprint and so another
file; in one process `TranspositionDepthTable.rebind` shares the depths, and the evaluated pairs, with
it instead.

### 43.4 Exact-pair cache (`stochastics.transposition.exact-pairs` 1.0)

An `fft` table evaluates the exact-order peak depth and start of each drawn pair with the exact
kernel (`pair_peaks`), reading the storm's catalog block. `TranspositionDepthTable.save_exact_pairs`
keeps those values beside the table, by convention in `<context fingerprint>.exact-pairs.npz`, and
`TranspositionDepthTable.cached` restores them with the table (`load_exact_pairs`), so a study
evaluates each drawn pair once. The file is written as in Section 43.1, with the members
`pair_indices` (int64, strictly increasing pair rows), `depths` and `peak_start_hours` (float64,
parallel to them), then `manifest`. The manifest holds `contract`, `version`, `generator`,
`generator_version`, `critical_duration_hours`, `context_fingerprint` (the table's), `pair_count`
(the table's), `evaluated_pairs` and `arrays` as in Section 43.2. A writer merges the rows already in
the file with its own, so the file accumulates the pairs the runs of the binding evaluate. Two writers saving at once may
drop each other's newest rows (the last replacement wins); a dropped row is evaluated again when
needed, never read wrong. A reader
refuses a file whose members are not exactly these four, whose arrays do not reproduce their digests,
whose context fingerprint is not the table's, whose pair rows are not strictly increasing rows of the
table, or whose depths are not finite and non-negative, and it refuses a row that differs bit for bit
from a value the table already holds. The values are deterministic for the binding, so a restored
row is the value the exact kernel gives, and a recipe built from it is bit for bit the recipe built
without the file.

## 44. Sampling diagnostics (`stochastics.sampling-diagnostics` 1.0)

Implemented by `stochastics.postprocess.diagnostics`. One Parquet file `<stem>.sampling-diagnostics.parquet`
holds the weight health of a run assembled with the water-year cell measure (`measure = water-year-cells`,
Section 12.4); it sits beside the results it diagnoses and is joined to them by key, never merged into them.

| Column | Type | Meaning |
|---|---|---|
| `cell` | int64 | the pseudo-year cell (`year_id` of the cell layout); -1 on the run row |
| `stratum` | int64 | the stratum within the cell; -1 on a whole-cell row and the run row |
| `events` | int64 | the events of the row |
| `weight_sum` | float64 | the sum of their relative weights |
| `ess` | float64 | the Kish effective sample size of the relative weights, `(sum w)^2 / sum w^2` |
| `ess_ratio` | float64 | `ess / events` |
| `max_weight_share` | float64 | the largest relative weight over `weight_sum` |
| `warning` | int64 | bits: 1 degenerate (`ess_ratio` below 0.05), 2 dominant (`max_weight_share` above 0.1 and above twice an equal share), 4 empty |

Rows are ordered by cell, each whole-cell row followed by its stratum rows in ascending stratum, then the run row.
Since text revision 63 the relative weights are those the measure reads. For a fixed-quota recipe they are
`weight * exp(log_weight - max log_weight)` within each stratum, or `raw_weight` under the ordinary normalization.
An `iid-event` recipe re-laid over cells is one stratum, with weights `exp(log_weight)`: its `stratum_id` names
drawn bins, and its `weight` repeats the likelihood ratio.
The schema metadata key `stochastics.sampling-diagnostics` holds a sorted JSON document with `contract`,
`version` (`1.0`), `measure`, `pseudo_years` and three join keys, each a 64-character lower-case hexadecimal
SHA-256: `results_sha256` (the results Parquet file), `events_sha256` (Section 12.4) and `recipe_fingerprint`.
The diagnostics describe the simulation's weights only: no catalog information, no equivalent record length.

### 44.1 Stratified runs without cells

Since text revision 62 the same product (still version `1.0`) diagnoses a single pass assembled with the
stratified measure (`measure = stratified-annual`), the fixed-quota magnitude designs of the rainfall- and
volume-frequency recipes. These designs lay no pseudo-year cells, so `cell` is -1 on every row: one row for
each magnitude bin `0 .. K-1` in ascending `stratum` (a declared bin without events is a row with `events = 0`
and warning bit 4), then the run row (`stratum = -1`). A row's weights are the events' relative weights
`weight * exp(log_weight - max log_weight)` over every event that enters a target; an event without a stratum
is refused. Within a bin the Kish size measures how unequal the within-bin weights are (an equal-weight rule
gives the event count); on the run row it measures how far the allocation departs from proportional
sampling. `pseudo_years` is 0. The metadata, join keys and column types are those above; a reader tells the two
layouts apart by `measure`.

## 45. Grown-domain region (`stochastics.grow-region` 1.0)

Implemented by `stochastics.study.sst_steps.domain`. The study's `domain` step writes `domain/region.npz` under
`data_dir` for a grown domain (`domain.method grow`); the `geometry` step reads its placements and the `parent` step
its sites (the regional storm-transposition parent). The file is an uncompressed NumPy `.npz` archive of these
arrays and nothing else (integer arrays are any signed integer type):

| Array | Type | Content |
|---|---|---|
| `format` | 0-d text | `stochastics.grow-region` |
| `version` | 0-d text | `1.0` |
| `origin` | float64 (2,) | the search grid's lower-left corner, x and y in the grid's metres |
| `cell` | float64 (2,) | its cell width and height, metres |
| `shape` | integer (2,) | its rows and columns |
| `crs` | 0-d text | its coordinate reference system |
| `placement_indices` | integer (P,) | the domain's valid placements as row-major flat indices of the shifted anchor cell, strictly increasing (`stochastics.geometry.placements.ValidPlacementRegion`) |
| `anchor` | integer (2,) | the anchor cell's row and column: the watershed's first covered cell in row-major order |
| `coverage_tolerance` | float64 (1,) | the region's coverage tolerance |
| `qualification` | 0-d text | the domain's qualification label; empty when the builder gave none |
| `regional` | float64 (3,) | the record-length-weighted regional L-CV, t3 and t4 of the domain's sites (Hosking and Wallis 1997, equation 4.3); NaN when there are none |
| `site_maxima` | float64 (S, Y) | each domain site's annual maxima over the record's water years, NaN where a year holds no positive maximum; (0, 0) when the builder returned no sites |
| `weights` | float64 (S,) | each site's record length, the weight of equation 4.3; 0 for a site whose ratios cannot be fitted |
| `usable` | bool (S,) | whether a site's ratios can be fitted |
| `site_count` | integer () | the usable sites |

A reader refuses another major version. A minor version may only add arrays. A file written before the contract
(without `format` and `version`) is read as 1.0 without the last three arrays.

## 53. Curve comparison (`stochastics.postprocess.curve-comparison` 1.0)

Implemented by `stochastics.postprocess.compare` (`compare_curves`, `write_curve_comparison`,
`read_curve_comparison`; on the command line `stochastics postprocess compare`). A comparison sets one run's
single-pass frequency curves (the *candidate*, usually an importance-sampling run) against another's (the
*reference*, usually the naive Monte Carlo run of the same law), node by node, with their Monte Carlo standard
errors. Each run is an assembly, a results table (Section 12, revisions 1.2 to 1.5) or its `.curves.parquet` file.
The comparison reports; it never passes or fails a run.

Files: `<stem>.comparison.parquet` (Parquet 2.6, zstd, no dictionary) and its CSV twin `<stem>.comparison.csv`,
written as the results artifacts are (Section 12): the metadata is a sorted JSON document under the schema key
`stochastics`, repeated in the CSV as `# key: value` header lines; floats in the CSV are shortest round-trip text.
Two writes of one comparison are byte-identical. No column holds a null; undefined reads are NaN.

| Column | Type | Meaning |
|---|---|---|
| `element`, `output_type` | string | the target, split at its last slash as in Section 12 |
| `axis` | string | `aep-at-level` (`x` is a level, ascending) or `level-at-aep` (`x` is an AEP, descending) |
| `x` | float64 | the node |
| `candidate`, `reference` | float64 | the runs' AEP (first axis) or level (second axis) at the node |
| `difference` | float64 | `candidate - reference` |
| `candidate_se`, `reference_se` | float64 | the runs' standard errors at the node |
| `difference_se` | float64 | `sqrt(candidate_se^2 + reference_se^2)`, the runs being independent |
| `z` | float64 | `difference / difference_se` at a supported node with a positive `difference_se`; NaN otherwise |
| `relative_difference` | float64 | `difference / reference`; NaN where the reference is 0 or not finite |
| `supported` | bool | the reference supports the node (below) and the candidate value is finite |
| `flags` | int32 | bits: 1 a run's value was interpolated from its own grid; 2 outside the candidate's grid or reach (its value NaN); 4 delta-method standard errors (every `level-at-aep` row); 8 outside the reference's grid or reach (its value NaN) |

Rows are grouped by target in the reference's order (or the order requested): the target's `aep-at-level` rows,
then its `level-at-aep` rows.

**Reads.** On the `aep-at-level` axis the nodes are the reference's level grid of the target, or a grid the caller
gives (finite, strictly ascending). A run's AEP and standard error are its own recorded values where the node is on
its grid; between nodes the AEP is interpolated linearly in level in log AEP (linearly where a bracketing AEP is 0)
and the standard error as the interpolated relative error times the interpolated AEP; outside its grid both are NaN.
On the `level-at-aep` axis the nodes are the reference's positive AEPs; a run's level is read from its own
level-at-AEP curve, linear in log AEP, and its standard error is the delta-method error
`(SE_AEP / AEP) * |dlevel / dln AEP|`, the relative AEP error read on the run's own `aep-at-level` curve at that level
and the slope the central difference of its level-at-AEP curve in log AEP over the nodes within its reach
(`numpy.gradient`). An AEP node where the
run's own level-at-AEP row carries the results flag bit 1 (below support) or 2 (at the ceiling), or between two nodes
either of which does, is outside that run's reach: the level there is the assembler's clamp to its sample's end, not
an estimate, so its value and error are NaN and the row carries bit 2 (candidate) or 8 (reference). A level that is
an estimate but whose AEP error cannot be read on the run's level grid keeps its value, with a NaN error.

**Support.** On the `aep-at-level` axis a node is supported when the reference's AEP is finite and positive and its
relative standard error is at most `max_reference_relative_se` (default 0.5); on the `level-at-aep` axis when the
node is within the reference's reach and the reference's relative AEP error at its own level is at most the same
bound. On both axes the candidate's value must also be finite. Unsupported nodes are kept.

**Refusals.** A `levels` mapping that names a target not compared; a FullUncertainty run (no Monte Carlo standard error); two runs whose metadata record different
`unit_system` values; a requested target either run lacks, or no common target; a non-finite or non-positive
`max_reference_relative_se` or `z_limit`; an invalid level grid. Recipe fingerprints are recorded, never compared: a
naive and an importance run are different recipes by design.

**Metadata.** `contract`, `version` (`1.0`), `generator`, `generator_version`, `targets` (a JSON list, in row order),
`max_reference_relative_se`, `z_limit` (the bound whose share the summary reports), and the fixed method labels
`difference` (`candidate-minus-reference`), `difference_standard_error` (`independent-runs`), `aep_interpolation`
(`log-aep-linear-in-level`) and `level_standard_error` (`delta-method`). Each run adds, prefixed `candidate_` or
`reference_`, whichever of these it records: `contract`, `version`, `mode`, `measure`, `design`,
`recipe_fingerprint`, `events_sha256`, `responses_sha256`, `ordinate_grid_sha256`, `unit_system`, `generator`,
`generator_version` (an assembly records `mode`, `measure`, `ordinate_grid_sha256` and a nonempty
`recipe_fingerprint`). A reader refuses another contract or major version; a minor version may only add columns at
the end and metadata keys.

**Summary** (computed, not stored): per target, over the supported `aep-at-level` rows, `supported_nodes`,
`supported_aep_min` and `supported_aep_max` (the reference's AEPs); and over the supported rows with a finite `z`
(both standard errors 0 leave none), `max_abs_z`, `rms_z` and `share_within_z_limit` (the share with
`|z| <= z_limit`). Each is NaN where no row qualifies.
## 46. Cloud-compute FFRD files: blocks, seeds and failure elevations

Implemented by `stochastics.exports.ffrd` and `stochastics.apply.fragility.failure_elevations`. Stochastics replaces
the seed generator and the fragility sampler but not the plugins that read their files, so it writes those files in
the replaced plugins' layouts, read from their sources: seed-generator-plugin `bedc5f7`
(`internal/compute/block-generator-model.go`, `seed-generator-model.go`, `internal/actions/block-all-seed-generation-action.go`)
and fragility-curve-plugin (`internal/actions/all-samples.go`, `internal/compute/model.go`). These files carry no
contract identifier of their own.

### 46.1 Event numbering

One numbering serves `blocks.json`, `seeds.json`, `failure_elevations` and `storms.csv` (Section 35.1,
`storms_rows_from_recipe(numbering=...)`). Every writer of this section takes it as a required argument, with no
default, so a caller states the numbering it gave `storms.csv`:

- `exported`: the routed events (status 0) of every realization, in `event_index`
  order, are numbered `1, 2, ...`. Every number names an event a runner computes.
- `event-index`: every row is numbered `event_index + 1`; unrouted rows keep numbers no runner produces. This is the
  numbering `storms.csv` used before and still uses by default.

The cloud-compute event identifier and the `event-data/<n>` folders of the downstream runners are this number.

### 46.2 `blocks.json`

A JSON array, written compact (no whitespace), of one object per synthetic year of each realization, with exactly
these members in this order: `realization_index` (`realization_id + 1`), `block_index` (`year_id + 1`, restarting at
1 in each realization), `block_event_count`, `block_event_start` and `block_event_end` (the event numbers, inclusive).
Every year of `counts.synthetic_years` is a block, realization by realization and year by year; an empty year is a
block of count 0 whose `block_event_end` is `block_event_start - 1` and whose start is the next block's start. The
numbered events must run through the realizations and years in order with consecutive numbers, so each block's range
is contiguous; a recipe without synthetic years, or a row of a realization outside `counts.realizations`, is
refused. Re-serialising a 108-block slice of the seed generator's own test data (`internal/testdata/blocks.json`,
with a zero-count block and a realization edge) reproduces it byte for byte (the test); the whole 20,000-block
file was checked the same way once, when the slice was cut. consequences-runner reads the file
(`actions/summarize-outputs.go`: the blocks of one realization, `block_event_start` to `block_event_end` and
`block_index`).

### 46.3 `seeds.json`

A JSON array, written compact, of one element per numbered event in number order: `{"seeds": {"<plugin>":
{"event_seed": e, "block_seed": b, "realization_seed": r}, ...}}`, the plugins in sorted order (Go writes a map
sorted) and the three members in that order. For each plugin the seeds derive from the recipe's master seed through
the package-only streams `CloudCompute:{plugin}/Event`, `CloudCompute:{plugin}/Block` and
`CloudCompute:{plugin}/Realization` (diagnostic rows of the stream registry, `stochastics.streams`; PCG64 through
`stochastics.random.generator`): each draws
`integers(0, 2**63 - 1, endpoint=True)` once per event in number order, once per block of Section 46.2 (empty blocks
included) and once per realization. An event carries its own event seed and the seeds of its block and realization,
the seed generator's cadence. The values are not the Go generator's (whose block source also ignores its configured
initial seed). Plugin keys hold letters, digits, `_`, `.` and `-`. Of the plugins Stochastics does not replace, none
read this file at the surveyed commits; it is written for any that does.

### 46.4 `failure_elevations`

The value of each routed event at each named location is `trigger_elevations` (Section 30.13): the year's capacity
uniform read through the structure's curve, so the events of one synthetic year share it. A trigger of `+inf` (the
structure cannot fail that year, or a `segment-pick-one` site not selected) has no readable elevation: it is written
as the structure's highest curve load (`no_failure="highest-load"`, converted to elevation for a sited percent-height
curve), or a caller's value per structure, or refused (`"refuse"`). Location names are non-empty, without commas,
quotes or line breaks, and distinct.

- `system-response/failure_elevations.csv`: the header `event_number,<location>,...` in location order, then one
  row per event, numbers as Go's `%v` (`go_float_text`), every line ending in LF (the last included), no quoting.
- `event-data/<n>/system-response/failure_elevations.json` per event: `{"results":[{"location":"<name>",
  "failure_elevation":<value>},...]}` in location order, compact, numbers as Go's `encoding/json`
  (`go_json_float_text`: shortest digits, exponent form below `1e-6` or from `1e21`, `1e-7` not `1e-07`).
- `system-response/failure_elevations.no-failure.json`: `numbering` and, per location, the event numbers that hold
  the no-failure value.

ras-runner reads the per-event JSON (`actions/link/update-breach-data.go`) and matches `location` to the HEC-RAS
structure's connection name exactly; ressim-runner copies it into the model folder for the model's own scripts.

## 47. HEC-HMS basin-file index and each event's basin file

Implemented by `stochastics.recipe.basin_files`. A basin file is a base basin model (a parameter set: transform and
loss parameters) hot-started at one date. Its initial deficits, canopy storages, baseflows, reach outflows and
reservoir elevations are one period-of-record run's values at that date (basin-record-gen-plugin `b72a54e`,
`actions/hot_start_basin_file.py`), shared by every parameter set at that date. Snow states are not in the basin
file; they come from dated grids named in the grid file. The index keys each file by **(date, base)**, so one
date index serves every parameter set, and an event's file is that of (its date, its parameter set).

- **Index.** `read_basin_index(directory)` reads every `.basin` file below a root.
  - A file described `POR Date - <ddMMMyyyy> |Basin - <base>` (basin-record-gen's
    `data/basinmodels/<YYYY-MM-DD>_<base>.basin`), or `Storm - <ddMMMyyyy> |Basin - <base>` (the Duwamish model's
    numbered pairs, 434 storms × 6 calibrated base models), takes its date and base from that line.
  - Otherwise a file named `<YYYY-MM-DD>_<base>.basin` takes them from its name.
  - The control specification is the file of the same stem, else `controlspecs/<YYYY-MM-DD>.control` beside the
    basin folder: basin-record-gen writes one control per date, shared by every base.
  - Two files for one date and base are refused, since a choice between them would need a draw of its own.
  - The index may carry `base_order`, the bases in their staged order: the parameter sets' order, which
    `add_parameter_sets` takes its labels from. Files alone give none; `read_basin_index(..., base_order=)` sets it.
  - The index file has the header `date,base,basin_path,control_path,base_order` and one row per file, sorted by
    date, base and path, with LF line breaks. `basin_index_sha256` is the SHA-256 of its bytes. Paths are relative to the root
    and `/`-separated; the basin path has no `.basin`.
- **Date.** By default an event's date is its `resampled_date` (`date_source="resampled-date"`). That is the
  starting-state date `add_initial_conditions` (Section 30.11) draws over a date-only state record of
  `BasinFileIndex.dates`, so no second draw of the date exists. An index of pairs built per storm is instead read at
  the catalog storm's calendar date (`date_source="storm-date"`, with `storm_dates`). There, `day_tolerance`
  (default 0) lets a storm whose own date has no file take the nearest date within that many days, the later one
  on a tie; each use is recorded as `day_offsets` (`storm_index`, `base`, `days`) with `day_tolerance` in the
  configuration member. A tolerance is refused with `resampled-date`, whose dates are the index's own.
- **Base.** The base is one of three:
  - the label of the event's parameter set (below), when the recipe carries parameter sets; every label must be
    a base of the index, and a separately named base is refused;
  - a base the caller names;
  - the index's only base.

  `add_basin_files` draws nothing.
- **Parameter sets** (`stochastics.recipe.parameter_sets`). A watershed calibrated to several events gives a small
  ensemble of transform and loss parameter sets. FFRD draws one set per event, uniformly, as hms-mutator drew one
  of its calibration events. The draw is recorded independently of any model, so every holder (HEC-HMS through
  the basin files, or another model) applies the same set to the same event:
  - `add_parameter_sets(recipe, labels)` writes the event column `parameter_set` (int32, event group
    `parameter_set`): the index into `labels` in the order given, -1 on an unrouted row;
  - it records the input `parameter_set_labels`, the configuration member `parameter_sets` (`labels`, `stream`,
    `seed`, `rule`) and the stream record `ParameterSet.Event`;
  - the set is `min(floor(u * n), n - 1)`, from one uniform per event in event order (an unrouted row consumes
    its uniform), in the recipe's stream layout, as `EventDate.Window` is, from the recipe's master seed unless
    another is given;
  - it is the event-cadence counterpart of the realization-cadence `Parameters` row slot (Section 30.3), and a
    recipe carrying `row__Parameters` is refused.
- **Event column.** `basin_file` (int32, event group `basin_file`) is the row in the index of the event's file, and
  -1 on an unrouted row. The index is recorded as the input `basin_index_sha256` and the configuration member
  `basin_files`: `index_sha256`, `files`, `date_source`, `bases`, `base` (`parameter-set` when the sets choose
  it), and `day_tolerance` with `day_offsets` when a tolerance is used.

  These are refused: a missing `resampled_date` or `storm_dates`, a base the index lacks, several bases with
  neither a named base nor parameter sets, a date and base no file holds, and a second call.
- **Storms table.** `basin_paths(recipe, index)` gives the `basin_path` of each routed event in `storms.csv` row
  order. hms-runner `6ebfd39` fetches `<basin-prefix>/<basin_path>.basin` and the control `<control-prefix>/<first
  "_" field of the basin file name>.control`. So `<YYYY-MM-DD>_<base>` reads its date's control, and a numbered pair
  reads `<n>.control`.

## 48. HEC-HMS per-storm and per-event grids, the bias grid key, and the Specified-Hyetograph model

Implemented by `stochastics.exports.hms_grid`, `stochastics.exports.dss` and `stochastics.exports.hms_met`; the
files of Section 35, and what hms-runner `6ebfd39` needs beyond them.

- **Storm names.** A storm name holds no `st`. hms-runner upper-cases every `st` in its copy of the storm's DSS
  file (`data/<name>.dss`) and in its grid filter, but writes the unchanged name into the meteorologic model
  (`ComputeSimulationAllPlacementsAction.java:189-194`, `MetFileManager.java`). The live Duwamish runs used names
  without it. The names are fixed-width, so no name contains another, since the runner selects rows and grids by
  substring.
  - `event_storm_name(event_number, storm_date)` gives `e<NNNNNN>_<YYYYMMDD>`: one storm, one DSS file and one
    runner invocation per event. This is the form for a catalog Stochastics normalized (`applied_by`
    `stochastics`, Section 37, the route of this release's studies), whose placements are each scaled for their
    own move (`A(x + m) / A(x)`), and for an event with its own temperature.
  - `catalog_storm_name(storm_index, storm_date)` gives `c<NNNNN>_<YYYYMMDD>`: one storm and one DSS file per
    catalog storm. One invocation then runs all of that storm's rows, each with its own centre, basin and control
    (lines 325-384). It is valid only where every placement uses the same grids: a catalog that is not normalized,
    or raw storms whose bias grid HEC-HMS applies (`applied_by` `hec_hms`, below).
  - Both names have two `_` fields, so `storms_rows_from_recipe` needs `storm_types` for them (its default reads
    the third field of a storm-cloud name); hms-runner does not read `storm_type`.
- **Storm grids.** hms-runner keeps, for the storm it runs, every grid that is neither precipitation nor
  temperature, and the precipitation and temperature grids whose `Grid:` line contains the storm name. Its
  meteorologic model must hold exactly one gridded precipitation and one gridded temperature block.
  `storm_grid_records` therefore gives each storm a `Precipitation` record carrying its storm centre and a
  `Temperature` record, both under the storm name and naming the DSS file `<dss_directory>/<storm name>.dss`,
  the runner's copy. It refuses a set of names one of which contains another, and under `name_form="hms-runner"`
  a name holding `st`. `runner_grid_name` shows the runner's upper-cased form.
- **Fixed line positions.** hms-runner overwrites lines 0 and 1 of the grid file with `Grid Manager: <model>` and
  `     Grid Manager: <model>`, and sets the control's end date (line 8) from its start date (line 6) by index.
  For hms-runner, write the grid file in the `hms-4.13` schema, whose line 1 is the repeated manager name; the
  `hms-4.11` schema puts `Version` on line 1, which the runner overwrites. A control specification keeps its
  start and end dates at lines 6 and 8 under `rewrite_control`, which rewrites lines in place and adds none.
  This was confirmed on a live Duwamish run (HEC-HMS 4.13-beta.6).
- **Per-event storm (v2).** An event whose temperature is its own (transposed and lapse-adjusted,
  `write_transposed_temperature_grids`) is its own storm: `event_storm_name` names it, and `export_event` writes
  one DSS file holding the catalog storm's
  precipitation records (`write_grids`, untransposed) followed by the event's daily temperature records (`PER-AVER`,
  `DEG C`, F part `EVENT<event_index>`); everything is checked before anything is written, and a failure removes the
  file.
- **Storm-centre unit.** `storm_center_unit` (and `storm_center_from_lonlat`'s `unit`) has no default: `us-survey-foot`
  for storm-cloud catalogs, `metre` for a model whose storm centres are SHG coordinates (Duwamish).
- **Bias grid.** `rewrite_met(..., bias_grid_name=)` rewrites the precipitation block's `Bias Grid Name:` (added before
  the block's `End:` when missing). It belongs to the `hec_hms` route of Section 37 only: the raw storm is exported
  and the grid named is the normal grid the catalog was divided by. A catalog normalized with `applied_by`
  `stochastics` (every storm already scaled per placement) gets no bias grid: no `Bias Grid Name` in its
  meteorologic model and no `Precipitation-Normal` block in its grid file, or the storms are scaled twice
  (`require_single_application`).
  - **The block** (`bias_grid_record(name, file_name)`, written by `write_grid_file` in either schema):
    `Grid: <name>`, `Grid Type: Precipitation-Normal`, the modified date and time, `Data Source Type: GeoTIFF`,
    `Filename: <file>` (for example `data\bias.tif`), and `End:`. It has no DSS pathname. hms-runner keeps a
    grid whose type contains `-Normal` with the other grids (`GridFileManager.java:22-26`). The meteorologic
    model names it in its precipitation block (`Bias Grid Name: <name>`, `rewrite_met(..., bias_grid_name=)`), and
    its first line must be the met name the project lists: HEC-HMS refuses another with ERROR 20398
    (`rewrite_met(..., meteorology_name=)`; the Duwamish project's `SST_normalized.met` says `SST normalized` and
    runs as `SST`).
  - The ratio direction is `depth(destination) = depth(source) x bias(destination) / bias(source)` per cell. It
    matched every sub-basin to 4.8e-7 in (the float32 GeoTIFF), while the other three candidate rules missed by
    1.2 to 12.7 in.
  - **The file** is a GeoTIFF of the normal grid the catalog was divided by: HEC-HMS cannot read the bundle's
    NumPy archive (`normal-grid/aorc-mean.npz`). The package writes no GeoTIFF. The caller stages one, and
    `require_bias_grid_file` checks it against the normalization record.
  - **What was run.** The block, the met keys and the ratio rule were confirmed live through hms-runner on the
    Duwamish model (HEC-HMS 4.13-beta.6), with a synthetic bias GeoTIFF on the storm's 4-km grid at shifts of 0,
    40 and 80 km. No study bundle of this release uses the `hec_hms` route, so no bundle's own normal grid has
    been run through it.
- **What the live runs measured.**
  - HEC-HMS's area-weighted in-basin mean `PRECIP-INC` is within 1.3% of the recipe's `basin_average_depth`. Its
    2-km cells each sample the 4-km catalog cell that holds them, while the recipe's mean is over the 4-km
    watershed cells. Against the moved storm computed on the model's own cells it agrees to 1.1e-14 in.
  - hms-runner exports excess precipitation for the first 72 hours only: it rewrites the control end to the
    start plus 72 hours. A longer storm group (a 143-hour v2 group) has hours 73 onward missing from that export,
    while the simulation DSS, the flows and the peak tables cover the whole window.
- **Specified Hyetograph.** HEC-HMS writes the method as `Precipitation Method: Specified Average`, with one
  `Subbasin: <name>` block per sub-basin whose `Gage:` names its precipitation gage. `rewrite_subbasin_gages` rewrites
  only those `Gage:` lines (refusing another precipitation method, an unknown sub-basin, and with `require_all` an
  unnamed one); `write_specified_hyetograph_met` writes such a model in the HEC-HMS 4.13 layout. The control window of
  a Mode 2 event is the window its gage series covers, `mode2_control_window(window_start, steps, interval_hours)`:
  `window_start` to `window_start + steps * interval`; a recession is covered by zero steps in the series.

## 54. Realization curves (`stochastics.postprocess.realization-curves` 1.0)

Implemented by `stochastics.postprocess.traces` (`write_realization_curves`, `read_realization_curves`). A
full-uncertainty run's results table (Section 12) holds its summaries. This file keeps the rest of the ensemble
beside it:

- every realization's own curve;
- every band level the assembly summarized: the fixed `p05` to `p95`, and any extra `band_percentiles` given to
  `assemble`;
- optionally the *computed* curve: the curves of a paired `PointEstimate` run over the same design and seed, with the
  same targets. That is the parent's point-estimate parameters, RMC-RFA's "Median only" curve. It is never the median
  of the realizations, which is the `p50` band.

Files: `<stem>.realizations.parquet` and its CSV twin `<stem>.realizations.csv`, written as the results artifacts
are. The metadata is a sorted JSON document under the schema key `stochastics`, repeated as `# key: value` lines in
the CSV. Two writes of one assembly are byte-identical.

| Column | Type | Meaning |
|---|---|---|
| `element`, `output_type` | string | the target, split at its last slash as in Section 12 |
| `series` | string | `realization`, `band` or `computed` |
| `realization_id` | int32 | the realization of a `realization` row; -1 otherwise |
| `percentile` | float64 | the band level in [0, 1] of a `band` row; NaN otherwise |
| `axis` | string | `aep-at-level` (`x` a level) or `level-at-aep` (`x` an AEP) |
| `x`, `value` | float64 | the node and the curve's value there (an AEP or a level) |

Rows are grouped by target in the assembly's order. Each target has, in this order:
- its realizations in order, each with its `aep-at-level` rows then its `level-at-aep` rows on the realization's own
  grids;
- its bands in ascending level, `level-at-aep` rows only, on the run's AEP grid;
- its computed curve's `aep-at-level` and `level-at-aep` rows, on the point run's grids.

A band is the realizations' level at each AEP node at that percentile, weighted by the realization weights as the
fixed bands are (`summarize_curves`, Type 7 for equal weights).

Metadata: `contract`, `version` (`1.0`), `generator`, `generator_version`, `mode` (`FullUncertainty`), `measure`,
`realization_count`, `targets` (a JSON list), `band_percentiles` (a JSON list, ascending), `ordinate_grid_sha256`
(Section 12) and `computed` (`none` or `point-estimate-run`). With a computed curve, the metadata adds
`computed_measure` and `computed_ordinate_grid_sha256`. The metadata adds `recipe_fingerprint` when the assembly
records one, plus any single-line entries the caller adds.

Refusals: a single-pass assembly; a computed run that is not `PointEstimate` or carries other targets. A reader
refuses another contract or major version. A minor version may only add columns at the end and metadata keys.

## 55. Empirical annual-maximum overlay (`stochastics.postprocess.empirical-overlay` 1.0)

Implemented by `stochastics.postprocess.overlay` (`empirical_overlay`, `write_empirical_overlay`,
`read_empirical_overlay`). The overlay holds a daily record's observed annual maxima and their plotting positions, to
draw over a simulated frequency curve. It compares; it is never an input to the curve. The overlay is built in four
steps:

1. The record is daily (`step_hours` 24), and one one-dimensional series of it is read (a flow, a stage or a pool).
2. Its trailing `days`-day means are taken over complete windows only; each window is dated by its last day and
   belongs to that day's year.
3. A year is used when at least `min_complete_fraction` (0.9) of its calendar days are valid and it holds a complete
   window. Its maximum is the largest window, the first of tied windows.
4. The used maxima are ranked by descending value, ties in year order. Rank `i` of `n` has AEP
   `(i - a) / (n + 1 - 2a)`, with `a` the plotting position's constant: `weibull` 0, `rfa-median` (RMC-RFA's
   median) 0.3, `gringorten` 0.44, `hazen` 0.5.

Years are water years (1 October to 30 September, named for the year they end in) or calendar years.

Files: `<stem>.overlay.parquet` and its CSV twin, written as the results artifacts are (Section 12), byte for byte
reproducible. One row per used year, in year order:

| Column | Type | Meaning |
|---|---|---|
| `year` | int64 | the year |
| `date_ticks` | int64 | the last day of the maximum's window, as naive .NET ticks |
| `value` | float64 | the maximum `days`-day mean, in the series' unit |
| `rank` | int64 | its descending rank |
| `aep` | float64 | its plotting position |

Metadata (under the schema key `stochastics`): `contract`, `version` (`1.0`), `name`, `units`, `days`, `year`,
`plotting_position`, `plotting_alpha`, `min_complete_fraction`, `record_id`, `skipped_years` (a JSON list) and
`statistic` (`trailing-mean`). A reader refuses another contract or major version.

## 50. Study bundle (input layout)

Read by `stochastics.recipe.study.read_study_bundle`. A study bundle is one study arm's folder as the study runner
leaves it; `compose_study_recipe` composes it into a routed recipe (Section 51). It is a layout of files the study
already writes, not a new format. `<tables>` is the first of `out/rainfall`, `tables` and the folder itself that holds
both `recipe.json` and `normalized_catalog.json`, unless the caller names it. Paths are relative to the folder.

| File | Needed | Content |
|---|---|---|
| `<tables>/recipe.json` | always | the resolved recipe: `recipe` (the study's choices as `recipe_record` writes them: the flat choices plus an `options` block, read by `SstOptions.from_record`), `arrival_rate` (the rate of the run, storms a year, positive and finite), `normal_grid` and `storm_weights` (a file name, empty under the non-seasonal law) |
| `<tables>/normalized_catalog.json` | a normal grid | `catalog`, the normalized blob's file name, under `folder` when the record gives one (the study step's overflow folder) and under `catalog/` otherwise (the only name read: `recipe.json`'s `catalog` is not opened); `normal_grid`, which must be `recipe.json`'s; `normalization`, the isopercentile record (Section 37), whose `normalized_catalog_fingerprint` must be the blob header's `content_fingerprint` |
| `catalog/<catalog>` | always | the normalized catalog blob (Section 9.2), mapped, in any codec (`float32`, `zstd-f32`, `zstd-u16`); its temperature blocks when it carries them. A study whose `normal_grid` is `none` writes no normalized blob or record: its catalog is `recipe.json`'s `catalog`, and the bundle carries no normalization |
| `<tables>/<storm_weights>` | storm law `seasonal` | `storm_index, storm_date, day_of_year, weight` after `#` comment lines: one row per catalog storm in catalog order, its `storm_date` (`YYYY-MM-DD`) the storm's own |
| `<tables>/met_lapse_rate.csv` | a lapse rate | `month, rate_K_per_km, standard_K_per_km, source`, months 1 to 12 in order; present only when the study estimated a lapse rate |
| `elevation/lapse-<hash>.json` | optional | the exact lapse rate (`LapseRate.to_dict`). The study keeps one per cache key (temperature, terrain, domain), so a rerun on rebuilt temperature leaves several: the one that agrees with the table within its four decimals (5.5e-8 K/m) is the rate applied and the one hashed. None agreeing, or several agreeing that differ, is refused. Without any, the table's rates (with its `filled` months) are applied |
| `elevation/elevation-<hash>.npz` | a lapse rate | the elevation grid (`ElevationGrid.save`) on the catalog grid, finite at every cell: a cell the DEM does not cover (open water, past the DEM's edge) takes its nearest covered cell's elevation, and the grid's `source` names that rule (`nearest-covered-cell`) and the count; one file. The DEM's own grid, NaN where it has none, is kept as `elevation/dem-<hash>.npz` for the lapse-rate estimate and is not read |
| `normal-grid/<normal_grid>.npz` | a normal grid | the grid the catalog was divided by: `values` on the catalog grid; rebuilt as a `NormalGrid` with the normalization record's duration, probability, units, source and file hash, its fingerprint must be the record's `normal_grid_fingerprint` |
| `<tables>/parametric.json` | `sampling.design` `parametric` | the study's pooled parent, design, layout and fit identity (Section 58), which a parametric arm restores; its hash goes to the record like every other file. `parametric_curves.csv` is not read |
| `geometry.npz` | always | the study's geometry: `names` (sub-basin names, distinct, none `basin`) and `<key>_cells`, `<key>_weights`, `<key>_area` for `watershed`, `domain`, `region_watershed` and each `sub<i>`, plus a grown domain's `placement_rows` and `placement_columns`; optionally the study's watershed record, `watershed_name`, `watershed_sha256` and `watershed_crs` (string scalars, all three or none; Section 30.14), which the geometry step writes from the study's watershed file |

Keys are paths relative to the bundle folder, resolved (a folder reached through a junction or link reads as its
target), or `outside/<file name>` outside it (a blob in an overflow folder), so the keys do not depend on the
machine; a relative `folder` is read from the bundle folder. The reader hashes every file it reads (SHA-256) except the blob, which is named by its content fingerprint
(`content_fingerprint:<hex>`); the hashes go to the recipe's record. A missing file the study's options need, a blob
other than the one recorded, weights out of storm order, lapse tables that disagree, or an elevation grid on another
grid is refused.

## 51. Composed study recipe (`stochastics.recipe.study-recipe` 1.0)

Written by `stochastics.recipe.study.compose_study_recipe` as the manifest member `configuration.study_recipe` of an
event recipe (Section 30) and of its routing view. The events are those of the package functions the composition
calls, in this order, and nothing else decides them:

1. the catalog: under the seasonal law `with_selection_weights` of the study's weights, then `with_arrival_rate`
   (source `user_specified` for a fixed rate, `calibrated` otherwise), then the temperature blocks attached;
2. `naive`: `generate_sst_fixed_quota` of the one-stratum uniform design, `round(rate * years)` events (or the given
   count); `importance`: `generate_sst_fixed_quota` of a `SiteMixtureDesign` over the study's critical-duration pair
   table, its axes the basin's and each sub-basin's pair depths (a sub-basin that is the watershed adds none). The
   basin table reads the watershed alone, so when the sub-basins do not partition the watershed (for example a
   sub-basin layer not clipped to its boundary) it is built on the watershed as its own one mask, with the same
   binding, and a sub-basin reaching outside the watershed has its axis read on its part inside;
3. `with_temperature` when the blob carries temperature (a study that co-transposes temperature its blob lacks is
   refused), with the elevation adjustment under SOP v2 when the bundle holds a lapse rate; then, `naive`,
   `lay_poisson_years` at the rate over `max(1, round(events / rate))` synthetic years;
4. with a state record, `add_initial_conditions` (Section 30.11): one record water year per synthetic year when the
   study's `initial_conditions.mode` is `per-year` (the importance recipe first laid over the record's water-year
   cells, `lay_cells`; a record without a complete water year is refused) unless the caller asks per event, per
   event otherwise; a basin-date record (below) supplies dates alone, in the storm's calendar month by default.
   Without a state record no date is drawn: each event starts from its storm's own date.

When the bundle's `geometry.npz` records the study's watershed, the recipe and its routing view carry
`configuration.watershed` (Section 30.14); a bundle without the record composes as before.

**SOP v2+ arm.** A study under `sampling.design` `parametric` composes the naive layout alone, from its
`parametric.json` (Section 58), restored and not refitted:

1. the catalog the step fitted: the study's at its law and rate (step 1 without the temperature blocks);
2. the checks that the record was fitted on this bundle and this study file. On the bundle: the catalog's content
   fingerprint and operative rate, and the critical-duration pair table's context fingerprint on the step's masks (the
   sub-basins, or the watershed alone when they do not partition it). On the parent: its fit (`basin_parent`) on that
   catalog, its kind (`catalog-pooled-gpd`), its rate (the design's reference rate), and the study's `parent`
   threshold, threshold source, season and change points. On the sampling: `below_threshold`, scope, bins, count and
   seed. On the design: its pattern pairing and neighbours, its pattern floor (the fit's `minimum_pattern_depth`) and
   its document round trip. Any that differs is refused, naming each;
3. the design (`ParametricTranspositionDesign.from_dict`) on that catalog re-rated to the parent's `arrival_rate`
   (`user_specified`), drawn by the recorded generator: `generate_sst_poisson_years` over `years` (default the
   study's; `events` refused) or, for annual strata, `generate_sst_fixed_quota` with `weight_scope`
   `fixed-quota-annual` and `events / bins` rows a stratum (`events` a positive multiple of `bins`; default the
   study's; `years` refused), at the holder's
   grid and master seed, with the recorded `below_threshold` and `storm_rate`. At the step's own grid, count and seed
   these are the step's recipe bit for bit (`recipe_fingerprint`);
4. steps 3 and 4 above, except that no `lay_poisson_years` follows (the Poisson generator lays its years) and annual
   strata refuse one water year per synthetic year.

The importance layout of the arm is refused.

The composer lays Poisson years only, so a study whose `arrivals.process` is another is refused, as is a fixed rate
other than `recipe.json`'s. The arm is the design's and storm law's (`sop-v2plus` parametric, else `sop-v2` seasonal
and `sop-v1` otherwise); the rate is the
study's, whichever `arrivals.rate` set it, and a fixed rate re-rates the catalog as `user_specified` where the example
scripts write `calibrated`, so a fixed-rate recipe's catalog fingerprint and `draw_id` differ from theirs. A holder's
`basin_hit_probability` is 1 and its `minimum_basin_depth` 0, and one master
seed drives every stream. The routing view of an importance recipe is `stochastics.recipe.importance.routing_recipe` of it: the same events under the uniform design's weights, which the holder routes. No stream is added.

| Member | Type | Content |
|---|---|---|
| `format` | string | `stochastics.recipe.study-recipe` |
| `version` | string | `1.0` |
| `arm` | string | `sop-v2plus` under `sampling.design` `parametric`, else `sop-v2` under the seasonal storm law, `sop-v1` otherwise |
| `layout` | string | `naive` or `importance` |
| `arrival_rate` | number | the study's rate, storms a year |
| `arrival_rate_kind` | string | `arrivals.rate`: `fixed`, `counted` or `calibrated` |
| `storm_law` | string | `seasonal` or `non-seasonal` |
| `synthetic_years` | integer or null | the naive layout's years (the recipe's count); null for importance and for the SOP v2+ arm's annual strata |
| `events` | integer | the event count |
| `design` | object or null | the importance design's document (Section 52), or the SOP v2+ arm's parametric design (`ParametricTranspositionDesign.to_dict`); null for the other naive arms |
| `temperature` | object | `declared` (bool), `lapse_adjusted` (bool: declared and adjusted), `evapotranspiration` (`hamon` or null) |
| `starting_states` | object or null | `record_fingerprint`, `basin_states` (bool), `per_year` (bool), `mode` (the window), `cells` (bool: laid over water-year cells); null without a state record |
| `normalization` | object or null | `normal_grid` (its name), `normal_grid_fingerprint`, `applied_by`, `ratio_direction` of the catalog's normalization |
| `master_seed` | integer | the master seed |
| `bundle` | object | each bundle file read (Section 50), by its relative path, to its SHA-256 or the blob's `content_fingerprint:<hex>` |
| `parametric` | object, SOP v2+ only | `generator` and `scope` (`poisson` or `annual`) as recorded, `fit_identity` (Section 58), `parent` (`kind`, `arrival_rate`, `threshold`), `masks` (`sub-basins` or `watershed`) and `study_recipe_fingerprint` (the step's `recipe_fingerprint`); absent for the other arms |

**Basin-date record.** `stochastics.recipe.initial_conditions.basin_state_record(dates)` makes the dates of a
model's basin files (a HEC-HMS model hot-started from a period-of-record run, one basin file per date) a state record
(Section 40): one record day per date, in date order, with one column `ic__basin-state.Ordinal` (kind
`initial-condition`, token `basin-state`, element `7e1d3c52-5b8f-5a3e-9c4d-2b6f0a9e8d11`, parameter `Ordinal`, units
`1`) holding the date's position in `dates`. The composer supplies no column of it (`add_initial_conditions(...,
columns=())`): an event gains `driver_date` and `resampled_date` (its drawn record day, 00:00) and no state column, and
the caller adds the basin file of that date and its base model after composing (`stochastics.recipe.basin_files.add_basin_files`, Section 47). Season
windows and one water year per synthetic year are read on it as on any state record, and refused where its dates
cannot support them.

A reader refuses another major version. A minor version may only add members.

## 52. Site-mixture design document

Written by `SiteMixtureDesign.to_dict` (the importance recipe's `configuration.design` and Section 51's `design`) and
read by `SiteMixtureDesign.from_dict(document, depth_table, axes)`:

| Member | Type | Content |
|---|---|---|
| `type` | string | `SiteMixtureDesign` |
| `mixture` | object | `SiteMixture.to_dict`: `type` `SiteMixture`, `version` `stochastics.site-mixture.v1`, `axes` (name to share, summing to one), `defensive`, `tops`, `band_shares`, `items`, `max_weight`, `fingerprint` |
| `depth_table_binding` | string | the pair table's context fingerprint |
| `depth_table_metrics` | string | the pair table's metric fingerprint |

The document holds no arrays. `from_dict` takes the pair table and the axis values again, refuses a table whose
fingerprints are not the recorded ones, rebuilds the mixture with the recorded shares, defensive share, tops and band
shares over the table's nominal law (`SiteMixture.from_dict`), and refuses it unless its fingerprint is the recorded
one, so a restored design draws exactly the recorded design's events.

## 56. Study step stamps (`stochastics.study.stamp` 2)

Implemented by `stochastics.study.sst_run`. Each finished step of a storm-transposition study writes
`recipe-stamps/<step>.json` under the study's `data_dir`, one JSON object:

| Key | Type | Content |
|---|---|---|
| `digest` | text | the SHA-256 hex digest below |
| `form` | integer | `2`; absent in form 1 |
| `legacy` | text | the step's form-1 digest, kept while the study's form-1 chain holds (a stamp carried from form 1 by `restamp` or a run, or a step rerun on inputs main would digest the same); the next step compares its own form-1 stamp with it |
| `gates` | list | the step's gate verdicts (`GateVerdict.to_dict`), present only when it graded any |

The form-2 digest is the SHA-256 of the UTF-8 JSON text, keys sorted, of `form` (2), `step` (the name), `version` (the
step's version), `before` (the digest of the last step before it that was not skipped, empty for the first), `reads` and
`settings`. `reads` lists each input outside the run as `[file name, size, SHA-256]`; a folder is
`[folder name, total size, SHA-256]`, the digest over its files in name order of each file's relative posix name, a
zero byte, its size in decimal, a zero byte, its SHA-256 in hex and a newline, in UTF-8.
`settings` are the step's choices with every path, a `Path` or the text of an absolute Windows or POSIX path, replaced
by its file name. A step is current when its stamp holds the digest of the study now, so a copy of a study to another
folder or volume keeps its stamps; the content of every input is still read, and an input whose content changes
reruns its step and those after it.

Form 1 (stamps without `form`) held each input's file name, size and modified time (`st_mtime_ns`) and the settings as
`str` writes them, full paths included. The runner still reads it: a form-1 stamp equal to the form-1 digest of the
study now is current, and a run or `restamp` (`sst_run --restamp`) rewrites it in form 2 without running the step. A
copy made before restamping changes the times, and the step reruns.

`recipe-stamps/_input_hashes.json` caches each input's SHA-256 by resolved path, with its size and modified time; it is
only a cache, and a missing or unreadable one is rebuilt.

## 49. HEC-HMS storms table (`stochastics.hms.storms-table` 1.0)

Implemented by `stochastics.exports.storms_csv`. The storms table is three files written together by
`write_storms_csv`, as Section 35.1 specifies them:

- `storms.csv`: hms-runner `6ebfd39`'s seven columns, `event_number,storm_path,x,y,storm_type,storm_date,basin_path`;
- `<stem>.weights.csv`: `event_number,weight,multiplier`;
- the sidecar `<stem>.crs.json`.

`storms.csv` cannot name its contract, because hms-runner keeps only rows of exactly seven fields. So the sidecar
names it: `format` `stochastics.hms.storms-table` and `version` `1.0`, beside the keys of Section 35.1. A sidecar
without them is a table written before this contract.

Version 1.0 freezes:

- **The layout.** The seven columns, their order and their text forms (Go `%v` doubles, LF, no quoting, no line break
  after the last row), the weights table and the sidecar keys, as Section 35.1 states them.
- **Event numbering.** The sidecar's `event_number` says which numbering the rows carry:
  - `event_index + <offset>` (the `event-index` numbering, the default);
  - the rank of the routed event across realizations, from 1 (`exported`). This is the numbering of `blocks.json`,
    `seeds.json` and `failure_elevations` (Section 46.1).
- **The storm centre.**
  - `x` and `y` are in the sidecar's `linear_unit`, which the caller states (there is no default).
  - HEC-HMS moves the storm by `(x, y)` minus the grid's storm centre, `+x` east and `+y` north.
  - For the identity placement, `(x, y)` is the storm's own centre.
- **Storm and basin paths.**
  - `storm_path` is the storm's DSS file name with `.dss`. hms-runner takes the storm name as `storm_path` without
    its last four characters, copies the DSS file and filters the grids under that name with every `st`
    upper-cased, but writes the unchanged name into the meteorologic model. So a table for hms-runner names its
    storms without `st` (`event_storm_name`, `catalog_storm_name`, Section 48). The table itself still accepts
    storm-cloud names, for consumers other than hms-runner.
  - `basin_path` is the basin model without `.basin` (Section 47, `basin_paths`). Its last `/` component, up to its
    first `_`, names the control specification.

**Confirmed live** on the Duwamish model through hms-runner (HEC-HMS 4.13-beta.6, action
`compute_simulation_all_placements_given_storm` run by storm name, the 7 December 2015 storm at three placements):

- the runner exited 0;
- HEC-HMS read the storm-centre keys as the runner rewrites them;
- the centres were in metres;
- the shift convention above held. For all 12 sub-basins of every event, `PRECIP-INC` totalled the independently
  computed depth of the moved storm to 1e-14 in, and with the sign reversed it missed by 2.6 to 3.2 in;
- the runner forced the temperature block to `NORMALIZE`, and HEC-HMS accepted it;
- basin and control names of the form `2015-12-07_2022_Mar` and `2015-12-07.control` resolved.

**Reading the results.** A reader of hms-runner's peak tables reads each target's units from its source rather
than assuming them. On Duwamish one sub-basin's `PRECIP-INC` came back in `MM` while the others were in `IN`.

A minor version may add sidecar keys. A reader refuses another major version.

## 57. GROW barrier identity (`layer_sha256`)

Implemented by `stochastics.domain.grow.barrier` and `stochastics.study.sst_steps.search_grid`. A search grid's `grid.json`
records each member's barrier as `members.<member>.barrier_spec`: `layer`, `field`, `codes`, `union_basin` when given,
and `layer_sha256`, the SHA-256 of the layer's content (`barrier.layer_sha256`): for each of the layer's files (a
shapefile's `.shp`, `.shx`, `.dbf`, `.prj` and `.cpg`, those present, in that order; any other layer its one file), its
lower-case suffix in ASCII, a zero byte, its bytes and a zero byte. Two barriers are the same when their layer digests,
fields, code sets and basin rules agree (`barrier.differences`); the layer's folder and file name do not count. The
domain step refuses a member whose `barrier_spec` holds no `layer_sha256`: every grid planned before 2026-11-25 is
re-planned (`search_grid.plan_grid`) before its studies' domain step runs again. The layer's path in `grid.json` is not
read for identity, so a moved grid needs no rewrite.

## 58. Study parametric curves (`parametric_curves.csv`, `parametric.json`)

Implemented by `stochastics.study.sst_steps.parametric`. A study whose recipe sets `sampling.design parametric` with
`parent.kind catalog-pooled-gpd` (the one parent the study runs it with) writes two tables among its tables, after the
`normalized_catalog` step and from the blob it wrote. A recipe of any other design skips the step, which removes both.

`parametric_curves.csv`, a commented CSV (Section 32): `# generator:`, `# curve:` (the parent's threshold `u` and rate,
the scope, `sampling.count` and `sampling.seed`) and `# standard_error_in:` lines, then the columns

| Column | Content |
|---|---|
| `scale` | `BA` for the basin, else a sub-basin's name from `geometry.npz` |
| `aep` | an AEP of `curves.csv`'s grid |
| `depth_in` | the parametric curve's critical-duration depth at that AEP, inches, 3 decimals; empty where the curve reads none |
| `standard_error_in` | its Monte Carlo standard error, inches, 4 decimals (`ParametricRainfallCurves.level_standard_error`); the parent's estimation uncertainty is not in it |

`parametric.json`, one JSON object, keys sorted, non-finite numbers `null`:

| Key | Content |
|---|---|
| `parent` | the resolved parent's record (`ParentResult.record`): kind, definition, threshold, arrival rate, storm rate, season, the basin-parent fit |
| `design` | `ParametricTranspositionDesign.to_dict`: bands `(0.5, 1.0)`, `minimum_pattern_depth` equal to `u`, pairing and neighbours, and under the annual scope the parent strata |
| `scope`, `count`, `seed` | `annual` or `poisson`, and the recipe's `sampling.count` and `sampling.seed` |
| `storm_rate` | the catalog's storm rate before re-rating to the parent's, that of the `empirical` rule below `u` |
| `recipe_fingerprint` | the generated recipe's manifest fingerprint (Section 30) |
| `fit_identity` | what the fit ran on: `catalog_content_fingerprint` and `catalog_operative_arrival_rate` (the catalog at the study's rate and storm law), `pair_table_context_fingerprint` (its FFT pair table at the critical duration) and `threshold_source` (`stated` or `score-test`); a routed recipe restores the design (`ParametricTranspositionDesign.from_dict`) and the parent, and refuses a refit that differs |
| `layout` | the generator and its arguments as passed: `generator` (`generate_sst_poisson_years` or `generate_sst_fixed_quota`), `scope`, `bins` (annual only), `years` or `events_per_stratum`, `master_seed`, `below_threshold`, `storm_rate` and `band_ends` |
| `deepest_pair_in`, `rate_share_above_deepest_pair`, `annual_probability_above_deepest_pair`, `sampled_share_above_deepest_pair` | as `ParametricRainfallCurves` names them |
| `scale_factors` | `ParametricRainfallCurves.scale_factors()`: the multipliers by AEP band; a diagnostic, never graded |
| `sub_basins` | `drawn`, or `not drawn: <the kernels' partition message>` when the study's sub-basins do not partition its watershed; the curves are then the basin's alone, and `parametric_curves.csv` holds no sub-basin row and says so in a `# sub-basins:` line |

Under the parametric design the `parent` step writes no `parent.csv` or `parent.json`; `parametric.json` holds the one
fit. The report draws the basin's parametric curve beside its nonparametric curve and tables every scale. No check reads
either table.

## 22. Change log

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-12-08 | The contracts as released with Stochastics 0.1.0 |
