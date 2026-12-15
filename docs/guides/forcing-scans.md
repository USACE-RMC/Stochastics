# Scanning watersheds

A scan reads the hourly AORC precipitation archive over a transposition domain and
scores every placement of a watershed inside that domain for every hourly window. Storm
catalogs and frequency analyses start from its results: for each window, the depth at the
watershed's own position and the heaviest depth any valid placement of the watershed
receives. The `stochastics gridded` command, also run as `python -m stochastics.gridded`,
works in four steps: build the scan geometry, fetch the archive chunks the scan reads,
scan, and write scan products. The same steps are available from Python in
`stochastics.gridded`.

## What a scan computes

A window of `D` hours that starts at hour `S` sums the hourly stamps `S + 1 h` through
`S + D h`. For every hourly start, a scan computes under two kernels:

- the watershed-average depth at the home placement, the watershed's own position;
- the largest watershed-average depth over every valid placement, and the placement that
  reaches it;
- for the binary kernel, the same maximum on the `stride-4` lattice, which keeps only
  placements whose row and column are multiples of 4, as stormhub does.

| Kernel | Cell weights | Mean |
|---|---|---|
| `stormhub-binary` | 1 for every grid cell the watershed polygon touches | Sum over the kernel cells divided by their count |
| `area-fraction` | The exact area fraction of each cell that the watershed covers, as `stochastics.geometry.rasterize` computes it | Weighted sum divided by the sum of the weights |

A placement is valid when the shifted watershed stays on valid cells of the domain. The
scan evaluates every placement of a window at once by FFT cross-correlation, and two
in-run gates compare the FFT means with direct weighted sums before any row is kept.

The rows form a candidate table, one row per window start, written as Parquet with a CSV
twin. Each file is atomically replaced; concurrent writes to the same pair are not a
two-file transaction. Scan products for a published record are written from the candidate
table: the observed annual-maximum series at the home placement, a declustered series of transposed
maxima, and cross-checks against a stormhub build.

## Inputs

- A transposition domain and a watershed, each a GeoJSON file holding one Polygon or
  MultiPolygon feature in WGS 84 longitude and latitude.
- A window duration in hours, and the first and last window starts written
  `YYYY-MM-DDTHH`.
- Disk space for the chunk cache. A scan downloads the archive chunks it reads once, and
  later scans of the same region reuse them.

Fetching, scanning, and writing products need the `gridded` extra. Building a scan
geometry also needs the `geo` extra; its area-fraction kernel is computed in Python. The `stats` and `sampling-map` commands also need the `geo` extra.
The `catalog` command also needs `pyproj`, from the `catalogs` extra.

## Building the scan geometry

```
stochastics gridded geometry --domain transposition-domain.geojson --watershed watershed-boundary.geojson --out duwamish.geometry --budget-only
```

The command probes the 1980 archive store, lists the chunks that the geometry construction
reads, and prints their download budget without fetching anything. Rerun it with `--yes`
in place of `--budget-only` to fetch those chunks and write the artifact:

```
Stores: 1980
Objects already cached or recorded absent: 0
Objects to fetch: 21
Bytes known from listings: 0.00 GB
Bytes estimated to fetch: 0.00 GB
Bytes on disk under the cache root: 0.00 GB
Free disk space: 664.37 GB
Fetched 21 of 21 objects (1 s).
Fetch complete: 21 objects fetched (0.00 GB), 0 absent at the source, 0 already cached, 1 s.
Wrote ...\duwamish.geometry (fingerprint a6cdea635ce25bf6261e8d1df42550eda2d6ab8a2856b8b6be5c5a4ef7c27b62).
Grid: 748 by 465 cells at latitude index 2751 and longitude index 706.
stormhub-binary kernel: 56 by 128 cells at (503, 211), 2397 cells, 92,121 valid placements, 5,808 on the stride-4 lattice.
area-fraction kernel: 56 by 128 cells at (503, 211), weight sum 2154.1796090240823, 90,838 valid placements.
```

The artifact is a directory holding `geometry.json` and `arrays.npz`: the domain grid and
its valid cells, both kernels with their home and valid placements, and a fingerprint that
every candidate table built from the geometry records.

## Fetching the archive

```
stochastics gridded fetch --geometry duwamish.geometry --first-start 1979-02-01T00 --last-start 2024-12-31T23 --duration 72 --budget-only
```

```
Caching the metadata and coordinates of 47 stores.
Stores: 1979, 1980, 1981, 1982, 1983, 1984, 1985, 1986, 1987, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025
Objects already cached or recorded absent: 21
Objects to fetch: 58,821
Bytes known from listings: 0.78 GB
Bytes estimated to fetch: 11.79 GB
Bytes on disk under the cache root: 0.01 GB
Free disk space: 663.78 GB
```

The report lists every yearly store the windows touch, including 2025, whose first stamps
the last windows of 2024 read. Review it, then rerun the command with `--yes` to download.
A download command given neither `--yes` nor `--budget-only` prints the report, fetches
nothing, and exits with status 2. Fetches are resumable: cached objects are skipped, and an
interrupted fetch continues where it stopped. `--workers` sets the number of concurrent
downloads (default 16), and `--cache-dir` chooses the cache root, which otherwise is
`STOCHASTICS_CACHE_DIR` or the platform cache directory. With `--workers 32`, this fetch
downloaded 58,821 objects, 11.49 GB, in 652 s.

## Scanning

```
stochastics gridded scan --geometry duwamish.geometry --first-start 1979-02-01T00 --last-start 2024-12-31T23 --duration 72 --report scan.json
```

A scan reads only the cache and never the network: before scanning, it checks that every
chunk its windows read is cached or recorded absent, and it stops with a message that gives
their number otherwise. The scan prints the number of year workers and the memory estimate,
a line as each calendar year finishes, and then the scan identifier, the work directory,
the candidate files, the inputs fingerprint, the largest in-run gate values, the scan time,
and the peak resident memory. `--decode` selects the decode convention (default
`legacy-float32`), and `--report` writes the printed quantities as JSON.

A failed in-run gate stops the scan with status 1. The year that failed keeps no
checkpoint, and years that finished keep theirs.

## Writing scan products

```
stochastics gridded products --geometry duwamish.geometry --candidates <work dir>\duwamish.72h.candidates.parquet --work-dir <work dir> --slug duwamish --generator scan_watershed_precip.py --storm-stats storm-stats.csv --ranked-storms ranked-storms.csv --ranked-top 1378 --reference-c-geom 15.860203723985673 --reference-c-geom-detail "basin-average ceiling" --reference-dir published
```

The command writes `observed_ams_duwamish.csv`, `transposed_max_duwamish.csv`, and
`scan_crosscheck_duwamish.csv` into `<work dir>\products`, or into `--out`. `--generator`
is the text of each product's "generated by" line. The stormhub files and the reference
ceiling add cross-check rows; without them the cross-check file holds only the scan's own
rows. A product that already exists is rewritten only when its bytes would not change, so a
rerun reports `reproduced`, and a product that would change raises an error instead.

With `--reference-dir`, each product is compared with the file of the same name in that
directory, and the command prints `identical to the reference file`, the number of lines
that differ, or `no reference file`, and exits with status 1 unless every product is
identical.

## Mirroring a stormhub build

A stormhub 0.5.0 build selects its storms differently from a scan. It scores one window every
24 hours on the `stride-4` lattice of its valid transposition region with store-declared values,
ranks those windows by their rounded means, and reprojects each selected storm onto 4-km cells of
the Standard Hydrologic Grid (SHG). Three commands repeat these steps from the chunk cache, so a
storm catalog can be selected and extracted without stormhub and checked against a stormhub build:

```
stochastics gridded stats --geometry duwamish.geometry --first-start 1979-02-01T00 --last-start 2024-12-31T00 --duration 72 --check-every 24 --out storm-stats.csv
stochastics gridded rank --stats storm-stats.csv --out ranked-storms.csv --duration 72
stochastics gridded sampling-map --geometry duwamish.geometry --domain transposition-domain.geojson
```

- `stats` writes `storm-stats.csv` in stormhub's layout: for each candidate start, the smallest,
  mean, and largest depth over the watershed at its best placement, in inches, and the watershed
  centroid moved to that placement. Window sums are exact integer sums, so equal means resolve in
  stormhub's own placement order. For the published Duwamish build the command reproduced all
  16,771 rows in about 4 minutes with 8 workers.
- `rank` applies stormhub's ranking: it keeps windows whose mean is at least 1.0 in, orders them by
  mean, and walks that order, keeping a window when its start and the hour 96 hours later are both
  unblocked and then blocking the 96 hours from its start. Windows with equal rounded means are
  ordered by the sort and by the row order of the statistics table. A stormhub build writes its
  rows in the order its workers finish, so a ranking reproduces a build's file only from that
  build's row order; `stats` writes rows in ascending start order.
- `sampling-map` runs stormhub's 4-km reprojection once, on a raster that holds each domain cell's
  own index, and writes `<name>.shg4k` beside the geometry. Extracting a storm then gathers cached
  values through the map with NumPy alone:
  `stochastics.gridded.mirror.extract.StormExtractor` returns each storm's hourly 4-km depths as
  the build's DSS records hold them. For the published Duwamish build, all 1,378 storms matched bit
  for bit.

The statistics and ranking tables use CRLF line endings, as stormhub writes them.

`catalog` completes the path from the archive to a storm catalog:

```
stochastics gridded catalog --geometry duwamish.geometry --storm-stats storm-stats.csv --ranked-storms ranked-storms.csv --top 1378 --record-years 45.915 --out duwamish.catalog
```

It selects the storms of rank 1 through `--top` in the ranking, takes each storm's source statistics
from the statistics table, extracts its hourly 4-km block from cached chunks through the sampling map
beside the geometry, and writes a catalog blob that `stochastics.catalog.blob.load_blob` loads into a
`StormCatalog`. Before it extracts anything it checks the selection, including that no window
start is ranked twice; the statistics rows, whose means must equal the ranking's means for the same starts;
the sampling map; the cache; that the output directory exists or can be created and accepts a new file; and
the free disk space. It extracts each storm once into temporary disk storage, then streams the staged
blocks into the catalog. Memory holds a few storms rather than the full catalog; peak free-space
requirements include both the staging data and final catalog. The blob's provenance records the SHA-256 of the ranking file as the
selection read it. An older blob of the same name that another program holds open against writing is refused
before any storm is extracted, but no check can foresee a program that opens it later, or one that permits
writing but not the rename: when the final rename is refused for about 20 s, the command keeps the
complete temporary catalog file and names its exact path in the error, so the storms need not be extracted
again. Catalogs from earlier published Duwamish and Kanawha builds have exactly the same content
fingerprints as the catalogs bound from those builds' DSS files: 1,378 storms each, in 156 s (8.9 GB) and
324 s (27 GB), with peak resident memory under 0.4 GB. Those are historical measurements; see the
formal Duwamish benchmark (`docs/benchmarks/sst-duwamish-s1-s2.md` in the repository) for the current
repeated measurements and comparison boundaries.

`--codec` sets how the storm blocks are stored. The default, `float32`, writes them raw, byte for byte as
before. `--codec zstd-f32` writes the compressed version 3.0 blob directly, the blob that
`stochastics.catalog.blob.recode_blob(..., codec="zstd-f32")` would make of the float32 build, with the same
content and precipitation fingerprints, so the float32 blob never has to be written. Use `zstd-f32` for AORC
catalogs: `zstd-u16` refuses their depths (see the [catalog blob reference](../reference/forcing-blob.md)).
The free-space check still sizes the staging data and an uncompressed blob.

## Work directories and resuming

A scan lives in the work directory `<work root>\<scan id>`. The work root defaults to
`<cache root>\work` and can be set with `--work-root`. The scan identifier hashes the
geometry fingerprint, the decode convention, the duration, and both window starts, so
scans with other inputs never share a directory.

Each calendar year writes `years\<year>.parquet` and `years\<year>.json` when it finishes.
Rerunning the same command after an interruption reuses the complete years and scans only
the others, and the combined candidate table is byte-identical whatever the interruption
history. A complete year is reused only while the cache still holds what it read: every
object its summary lists must be in the cache's manifests with the same SHA-256 (or still
recorded absent), and the stores that the cache's availability snapshot records present must
be exactly the stores it read. A year scan reads the metadata of every present store, so
probing a new store in a shared cache, or refreshing a store that had been absent, makes the
scan's complete years refuse with a message that names the year; remove that year's JSON file,
or pass another `--work-root`, to scan again. These checks read manifests and the snapshot
only, and the scan identifier and existing checkpoints are unchanged.

`stats` keeps its checkpoints under the same work root, which `--work-root` also sets, in a
directory named by the statistics run identifier. The identifier hashes the scan geometry
fingerprint, the archive coordinates, the availability of every store that the windows read (each
store's metadata digest, or its absence), the first and last window starts, `--duration`,
`--check-every`, `--flag-threshold`, and the revision of the statistics rules. A statistics run
reads only those stores, so stores probed later for other ranges never change it, while a store of
the range that becomes present selects a new work directory. Each calendar year of window starts
writes `years\<year>.json` when it completes. A year keeps only exact integers (kernel sums,
placements, extreme cell sums, and flagged counts) with the objects it read, so its checkpoint does
not depend on the NumPy or SciPy release, and rerunning the same command reuses the completed years
whose objects the cache's manifests still hold and writes a statistics table and flag report
byte-identical to those of an uninterrupted run. The run prints how many years it computed and
reused.

Ctrl+C stops a statistics run within one stamp read of each running year. The command prints one
line that says how many years are complete and where, and exits with status 1; the year that was
running writes nothing. A checkpoint of other inputs, or one that cannot be read or checked, stops
the run with a message that names the file, so checkpoints of different runs are never mixed.

For the published Duwamish build with 8 workers, a statistics run interrupted after 100 s kept
16 of its 46 years and returned 0.36 s after the interrupt. The rerun computed the other 30 years in
188 s with a peak resident memory of 2.07 GB and wrote a table byte-identical to the uninterrupted
run's, and a third run reused all 46 years in 5 s.

## Reporting implausible hourly values

The archive holds occasional single-hour values that no storm produces, such as a speckle of cells
with tens of inches in one hour. Such values pass unchanged into the statistics table and the
catalog blob, where one of them can set the catalog's largest point depth while barely moving the
storm's basin average. The pipeline reports these values and never removes them, because
filtering would change the published tables, blobs, and content fingerprints.

`stats` flags every value of the statistics region that reaches `--flag-threshold` inches in one
hour (default 10) while it reads the stamps, keeps the flags in its checkpoints, and writes
`<stem>.stats-flags.csv` beside the table (`storm-stats.stats-flags.csv` for `storm-stats.csv`),
or the file `--flags-out` names. Each row is one flagged stamp: the first and last window starts
that read it, the number of flagged cells, the largest value in inches and in stored counts, and
that cell's domain-grid row, column, longitude, and latitude.

`catalog` flags the 4-km block values of the storms it writes and writes
`<name>.catalog-flags.csv` beside the blob. Each row is one flagged step of one storm: the storm's
catalog index, date, and rank, the step and its stamp, the number of flagged cells, the largest
depth, and that cell's catalog grid row, column, and centre coordinates. The blob's bytes are the
same at every threshold. `quality` writes the same report for a blob that already exists:

```
stochastics gridded quality --blob trinity.catalog --out trinity.catalog-flags.csv --report quality.json
```

It reads one storm block at a time and checks the blob's content fingerprint in the same pass, so
its memory stays near the size of the largest block, and it never writes the blob. The printed
summary and the `--report` JSON give the number of flagged values, steps, and storms and the
largest flagged value with its storm and stamp.

For the 47.9 GB Trinity blob of 1,378 storms, `quality` verified the content fingerprint and wrote
the report in 63 s with a peak resident memory of 0.13 GB. One storm is flagged at the default
10 in: the storm of 2024-06-10 (catalog index 1360, source rank 1079), with 147 values in 20 of its
hourly steps, from 2024-06-10T13 through T23 and from 2024-06-12T00 through T12. Its largest value
is 47.24 in, one of 17 flagged cells at 2024-06-10T23. The 8.9 GB Duwamish blob verified in 9 s
with no flagged value.

`--flag-threshold` must be a finite positive number of inches. Each command checks the report's
location together with its product's before it reads anything, so a report that a spreadsheet
program holds open stops the command at once instead of after hours of work. If the report still
cannot be written once the table or blob is complete, `stats` and `catalog` succeed and print one
warning line: rerunning `stats` writes its report from the checkpoints, and the warning of
`catalog` gives the `quality` command that writes the blob's report.

## Adding temperature to a catalog

A snowmelt or temperature-dependent model needs each storm's air temperature beside its rainfall. `catalog-temperature`
rewrites an existing catalog blob (version 1.x) as version 2.0 with each storm's daily-mean AORC 2-m temperature over
its real calendar days, from the event window start (the storm date less `--antecedent-hours`) through up to
`--days` days, sampled through the storms' own 4-km sampling map so the temperature field transposes with its storm:

```text
stochastics gridded catalog-temperature --blob duwamish.catalog --sampling-map duwamish.sampling-map --cache-dir <work dir> --out duwamish.temperature.catalog --days 21
```

The copy's precipitation is the source's byte for byte, checked after writing. The command reads the
`TMP_2maboveground` chunks from `--cache-dir` (then each `--read-cache-dir`, never written). `catalog --temperature-days N`
writes the same 2.0 blob in one pass. The blob layout is [Data contracts](../contracts.md) Section 9.8; the Python
surface is [stochastics.gridded.temperature](../reference/forcing-temperature.md).

## Memory and year workers

A scan runs calendar years on worker threads. Each worker holds its own window sums,
decoded archive blocks, and transform and scoring buffers, and `scan_memory_estimate`
returns the per-worker estimate that the scan prints. By default the number of workers is
the smallest of 20, the number of logical processors, and the number of estimates that fit
in half of the available memory. `--year-workers` sets it directly, and `--batch-size`
(default 24) sets how many windows each worker transforms together: smaller batches need
less memory and scan slightly slower.

On a laptop the FFT stage is limited by memory bandwidth rather than by cores, so
throughput grows little beyond about 16 to 20 workers. Large domains reach the memory limit
first: a worker's estimate grows with the grid area and the FFT size.

Measured on a laptop with an Intel Core Ultra 9 185H processor (22 logical processors) and
64 GB of memory: the 72-hour Duwamish scan above, 402,504 windows over a 748 by 465 cell
grid, took 16.6 min with 20 year workers against the warm cache. Its estimate was 0.95 GB
per worker, and the peak resident memory of the scan was 17.5 GB. A larger domain reaches the
memory limit first: the 72-hour Kanawha scan over a 914 by 1,329 cell grid with a 329 by 304 cell
watershed kernel took 105.5 min with 12 year workers and batch size 8, under Python 3.12,
NumPy 2.4.6, and SciPy 1.15.2. Its estimate was 2.23 GB per worker, and its peak resident memory
was 21.9 GB.

## Reproducibility

FFT round-off decides exact ties. Where two placements of a window have exactly equal
means, or consecutive windows share an exactly equal best mean because a storm lies wholly
inside both, the last bits of the FFT library decide which placement or window the scan
reports, and declustering carries that choice into the scan products. Candidate tables and
scan products therefore reproduce bit for bit only in the numerical environment that wrote
them, with the same NumPy and SciPy releases. The [Dependency matrix](../development/dependency-matrix.md)
records how the surfaces of two SciPy releases differ.

Each year checkpoint records the Python, NumPy, SciPy, pyarrow, and stochastics versions
that computed it, and a scan refuses to reuse a checkpoint recorded under other NumPy or
SciPy versions. Pass another `--work-root` to scan the same inputs in a second environment.

The published Duwamish scan products reproduce byte for byte in a reference environment with
the NumPy and SciPy releases that produced them. A newer environment reports the same values
with different choices at exact ties. [Reproducing published scans](../development/reproducing-published-scans.md)
records both runs and every difference.

## Where the files are specified

The [forcing contracts](../contracts.md) specify every file a scan reads or writes:

| File | Contract section |
|---|---|
| Chunk cache, store availability snapshot, and budget report | Section 3, Chunk cache |
| `<name>.geometry` | Section 4, Scan geometry |
| `<name>.<D>h.candidates.parquet` and its CSV twin | Section 5, Candidate table |
| Work directories and year checkpoints | Section 6, Scan checkpoints |
| `observed_ams_<slug>.csv`, `transposed_max_<slug>.csv`, `scan_crosscheck_<slug>.csv` | Section 8, Scan products for published records |
| `storm-stats.csv`, `ranked-storms.csv` | Section 7, stormhub statistics mirror |
| Statistics work directories and year checkpoints | Section 7.3, Statistics checkpoints |
| `<stem>.stats-flags.csv` | Section 7.4, Implausible hourly values of a statistics run |
| `<name>.shg4k` | Section 9.6, SHG sampling map |
| `<name>.catalog` | Section 9, Catalog blob |
| `<name>.catalog-flags.csv` | Section 9.7, Implausible hourly values of a catalog blob |


## Reusing a catalog across desktop sessions

Catalog construction now extracts each selected storm once. A temporary file holds
the extracted blocks until the final blob is written; the extraction workers stay
alive for the catalog run. Allow space for the staged payload and final blob
(roughly twice the final payload during publication). Temporary staging is removed
when the command finishes or raises an exception.

The default ranking profile, `stormhub-6819c65`, reproduces the stormhub that
storm-cloud-plugin pins (`6819c65`), ties included, and ranks windows near the end
of the record. `rank --profile stormhub` reproduces stormhub before its commit
`1213bad`, which never ranks the latest start and the windows whose span reaches
it. `rank --profile strict` makes ties chronological and retains terminal
candidates. `catalog --profile strict` refuses shortened storms or missing values
within observed cells. These are explicit temporal/completeness choices; the
spatial sampling method is unchanged.
To reuse a catalog's preparation in later sessions, prepare and save it once with
`stochastics.transposition.prepared.save_prepared` (the prepared-kernels cache of
[contracts section 23](../contracts.md#23-prepared-kernels-cache-stochasticstranspositionprepared-kernels-13)),
then restore the kernels, the enumeration and a prepared design with `load_prepared_bundle`. A
restored bundle skips rasterization, placement construction, storm collapse and enumeration;
seeds and event counts can change without rebuilding it, while a change of catalog content,
geometry or preparation settings needs a new one.
