# Storm catalogs from stormhub builds

[stormhub](https://github.com/fema-ffrd/stormhub) identifies storms in the AORC
precipitation archive and writes, for each storm, a STAC item and a HEC-DSS file of its
precipitation grids. `stochastics.catalog.readers.read_stormhub_catalog` reads such a
build into a `StormCatalog`, and `read_geopackage_polygon` reads the watershed and
transposition-domain polygons that go with it into `stochastics.geometry.Polygon` objects.
Neither needs a model.

These readers need the `catalogs` extra, which installs `hecdss` and `pyproj`. The
command is shown for PowerShell, run from the repository root:

```
.venv/Scripts/python -m pip install -e ".[catalogs]"
```

## The build layout the reader expects

Pass the reader the events directory of a build, such as `72hr-events`:

```
72hr-events/
├── 1/
│   ├── 1.json
│   └── 20151207.dss
├── 2/
│   ├── 2.json
│   └── 20061105.dss
└── ...
```

- Every directory with a numeric name is one storm, and the name is the storm's rank.
  Other entries in the events directory, such as CSV summaries, are ignored.
- Each rank directory must hold the STAC item `<rank>.json` and exactly one `*.dss`
  file. The DSS file is found by its extension, whatever its name. Other files, such as
  thumbnails, are ignored.
- From the STAC item, the reader uses `properties.start_datetime`, the
  `properties["aorc:statistics"]` values (`mean`, `min`, `max`, and `units`), and the
  point geometry, a longitude and latitude.
- From the DSS file, it reads every grid record: the values, the lower-left cell
  indices, the cell counts, the cell size, and the record's start time.

## Read a catalog

<!-- snippet: skip needs a stormhub catalog build on disk -->
```python
from stochastics.catalog.readers import read_stormhub_catalog

catalog, metadata, data_valid = read_stormhub_catalog(
    "stormhub-build/72hr-events", record_years=45.9)
print(len(catalog.storms), "storms at", catalog.arrival_rate, "per year")
print(catalog.content_fingerprint)
```

`record_years` is the length of the precipitation record in which the storms were
identified; a scan from February 1979 through December 2024 covers about 45.9 years.
The reader returns three values:

- **`catalog`**, the immutable `StormCatalog`. Storms are in date-ascending order, every
  storm's exposure years equal `record_years`, and every storm has one-hour time steps.
  The catalog grid is the smallest rectangle of DSS cells that covers every storm's
  extent, with the DSS cell size and the CRS token `crs_token`. Without an explicit
  `arrival_rate`, the arrival rate is the storm count divided by `record_years`.
- **`metadata`**, one dictionary per storm in catalog order, described below.
- **`data_valid`**, a boolean array of shape `(rows, columns)` on the catalog grid, row 0
  at the bottom, that marks which cells were ever observed. See
  [Missing data](#missing-data-zero-depth-and-the-validity-grid).

| Metadata key | Meaning |
|---|---|
| `rank` | stormhub rank of the storm |
| `storm_date` | Storm start, a naive `datetime.datetime` from the item's `start_datetime` (UTC for stormhub items) |
| `steps` | Number of DSS records read, one per time step |
| `extent` | DSS extent `(lower_left_x, lower_left_y, columns, rows)`, in cells counted from the projection origin |
| `cell_size` | DSS cell size, in CRS units |
| `mean`, `min`, `max` | The item's `aorc:statistics` values |
| `statistics_units` | Unit of those statistics, or an empty string |
| `source_xy` | The item's point location in `crs_token` coordinates |
| `source_row`, `source_column` | Catalog grid cell containing `source_xy`, not clamped to the grid |
| `fill_cells` | Number of DSS fill values replaced with zero depth, over every cell of every record |
| `dss_file` | Name of the storm's DSS file |

### Parameters worth knowing

| Parameter | Default | Purpose |
|---|---|---|
| `ranks` | every rank | Read only the listed ranks |
| `depth_unit` | `"in"` | `"in"` converts the DSS millimeters to inches; `"mm"` keeps millimeters |
| `duration_hours` | `72.0` | Storm duration used to identify the storms, stored as catalog metadata |
| `time_separation_hours` | `duration_hours` | Separation used to keep storms distinct, stored as catalog metadata |
| `crs_token` | `"EPSG:5070"` | CRS of the DSS grids: the catalog grid's token and the reprojection target for each item's location |
| `arrival_rate`, `arrival_rate_source` | `None`, `"record_count"` | Declare a `"calibrated"` or `"user_specified"` rate instead of the record-count default |
| `progress` | `None` | Called as `progress(done, total, rank)` after each storm |
| `quiet` | `True` | Sets the `hecdss` message level to 1 before reading, a setting that applies to the whole process |

Read a few ranks first while you set up a workflow:

<!-- snippet: skip needs a stormhub catalog build on disk -->
```python
subset, subset_metadata, subset_valid = read_stormhub_catalog(
    "stormhub-build/72hr-events", record_years=45.9, ranks=[1, 2, 3],
    progress=lambda done, total, rank: print(f"read {done} of {total} (rank {rank})"))
for row in subset_metadata:
    print(row["rank"], row["storm_date"], row["steps"], row["statistics_units"])
```

A subset still divides its storm count by `record_years`, so its arrival rate describes
only the storms that were read.

## Depth units

DSS grids store millimeters. The default `depth_unit="in"` divides them by 25.4, which
matches the inches of the STAC items' `aorc:statistics`; `depth_unit="mm"` keeps
millimeters. Each storm's `source_basin_average_depth`, by which storms are ranked for
truncation and strata, is the item's `aorc:statistics` mean in that statistic's own unit, whatever
`depth_unit` is. With `depth_unit="mm"`, do not compare that value with the depths in
the blocks.

## Missing data: zero depth and the validity grid

DSS grids mark undefined cells with a large negative fill value, and their records
declare that an undefined cell represents zero depth. The reader treats every value at
or below `-1e30` as fill and stores zero depth there, because a catalog has no
missing-data value. Two kinds of cells share that encoding:

- cells without observations, such as ocean cells or cells outside the area the AORC
  archive covers, which are fill in every record of every storm; and
- dry cells that a storm's file stores as fill.

`data_valid` separates them. A cell is False when no storm observed it: when it lies
outside every storm's extent, or when it is fill in every record of every storm that
covers it. Cells that are dry in only some storms stay True.

A never-observed cell reads as zero depth, which nothing downstream can tell apart from a
dry observation. If a placement put watershed weight on such cells, its basin-average depth
would average in zeros where nothing was ever measured. Remove those cells from the
transposition domain before computing placements:

<!-- snippet: skip needs a stormhub catalog build on disk -->
```python
from stochastics.catalog.readers import read_geopackage_polygon
from stochastics.geometry import rasterize, valid_placements

domain = rasterize(read_geopackage_polygon("TranspositionDomain.gpkg"), catalog.grid)
watershed = rasterize(read_geopackage_polygon("WatershedBoundary.gpkg"), catalog.grid)
region = valid_placements(watershed, domain.restrict(data_valid))
print(region.count, "valid placements on observed cells")
```

`restrict` returns a new domain mask without the never-observed cells, and
`valid_placements` then rejects every shift that would put watershed weight above the
coverage tolerance on one of them. In one build for a coastal watershed, the validity
grid marked 15,020 cells as never observed, and erosion removed 79 of the 3,520
placements.

When you create an analyzer, pass this `region` as the placement region and keep the full
`domain` as the domain mask, whose area the diagnostics report as the domain area. The analyzer
runs in pure Python on these objects:

<!-- snippet: skip needs a stormhub catalog build on disk -->
```python
from stochastics.geometry import rasterize, valid_placements
from stochastics.transposition.analyzer import StormTranspositionAnalyzer

domain = rasterize(read_geopackage_polygon("TranspositionDomain.gpkg"), catalog.grid)
watershed = rasterize(read_geopackage_polygon("WatershedBoundary.gpkg"), catalog.grid)
region = valid_placements(watershed, domain.restrict(data_valid))
analyzer = StormTranspositionAnalyzer()
analyzer.bind_storm_catalog(catalog)
analyzer.bind_geometry(watershed, domain, region)
```

The [depth-frequency analysis guide](analyzer.md) continues from there.

## Geometry files

Read the watershed boundary and the transposition domain that the build used:

- `read_geopackage_polygon(path, layer=None, target_crs="EPSG:5070")` reads every feature
  of one feature table into a single polygon. `layer` names the table and may be omitted
  when the file holds only one. The layer's `srs_id` is read as an EPSG code, and the
  rings are reprojected to `target_crs` with pyproj unless the two are equal.
- `read_geojson_polygon(path, source_crs="EPSG:4326", target_crs="EPSG:5070")` reads a
  FeatureCollection, a Feature, or a bare Polygon or MultiPolygon geometry. GeoJSON
  positions are longitude and latitude, and a legacy `crs` member in the file is
  ignored.
- `read_wkb_polygon(data)` reads one well-known-binary Polygon or MultiPolygon, as it is
  stored, without reprojection.

All three return a `stochastics.geometry.Polygon`. They remove a repeated closing vertex and consecutive duplicate vertices, wind
the exterior ring of every polygon part counter-clockwise and its holes clockwise, and
ignore altitudes, so every part of a multi-part feature keeps its area. Keep
`target_crs` equal to the catalog grid's CRS token, which for `read_stormhub_catalog` is
`crs_token`.

`read_geopackage_polygon` raises `FileNotFoundError` when `path` is not an existing file
and opens the GeoPackage read-only, so neither reader creates a file. It raises
`ValueError` for a malformed geometry blob (an unknown envelope indicator, or a header,
envelope or WKB cut short) and skips features whose blob is flagged empty.

## How the reader handles gaps and inconsistencies

The reader never invents data. It shortens a storm when data are missing at the end and
refuses the storm when data are missing anywhere else:

- **Trailing gaps shorten the storm.** A storm whose DSS records end early has fewer time
  steps and is not padded. A 72-hour catalog can hold a 71-step storm when the archive
  lacks that storm's final hour.
- **Interior gaps raise.** When the records' start times are not evenly spaced, the
  reader raises `ValueError`, because closing the gap would shift every later step.
- **The start must agree.** The first DSS record must start at the item's
  `start_datetime`, or the reader raises `ValueError`.
- **Grids must be consistent.** The reader raises `ValueError` when a file's records
  change extent, when storms have different cell sizes, or when a value other than fill
  is negative.
- **Every storm gets one-hour steps**, the AORC record interval. The step length is not
  read from the DSS records, so records that are not hourly raise `ValueError`: a
  precipitation record whose D-to-E span is not one hour, or records whose starts are not
  one hour apart.
- **One record per start.** Two records with the same start under different F parts
  raise `ValueError`.

Missing pieces raise `FileNotFoundError`: an events directory that does not exist or
holds no rank directories, a requested rank that is absent, a missing STAC item, or a
rank directory without exactly one DSS file.

## Validate the catalog

<!-- snippet: skip needs a stormhub catalog build on disk -->
```python
is_valid, messages = catalog.validate()
print(is_valid)
for message in messages:
    print(message)
```

`is_valid` is True when there are no errors, and `messages` lists the error and warning
messages. Warnings include a catalog with fewer than ten storms
per record year and an estimated size above 16 GiB.

## Reading time and memory

Reading converts every depth block to float32 in NumPy and hashes every depth value once for
the fingerprint. For one build of 1,378 storms, whose depth blocks occupy an estimated
8.29 GiB in memory, an earlier reader took about five minutes
(305 seconds) to read the files, copy the blocks and compute the fingerprint; the pure reader
has not yet been timed on that build. Read a large catalog once per process and reuse it, write
it to a [catalog blob](../reference/forcing-blob.md) for fast reloads, and use `ranks` to try a
workflow on a few storms first.
