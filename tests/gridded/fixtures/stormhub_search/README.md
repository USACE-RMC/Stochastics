# stormhub storm search reference tables

`<case>/storm-stats.csv` and `<case>/ranked-storms.csv` are the statistics and ranking tables that
stormhub's own code wrote for four storm durations and search intervals.
`tests/gridded/test_stormhub_search_parity.py` computes the same tables with
`stochastics.gridded.mirror` from the same counts and polygons and compares the bytes.

## Reference

- stormhub 0.5.0 at commit `6819c65` (the `lib/stormhub` submodule of storm-cloud-plugin `d754419`),
  in the reference image described in `tests/exports/fixtures/stac/README.md` (storm-cloud's pinned
  dependencies on `python:3.12-slim`; `run.json` records every version).
- The functions run are those of `stormhub.met.storm_catalog.new_collection` that select storms,
  unchanged: `collect_event_stats` (one worker thread, so the rows are in date order), which calls
  `storm_search` for every start of `stormhub.utils.generate_date_range`, and
  `stormhub.met.analysis.StormAnalyzer(stats_csv, 0.1, duration).rank_and_save` (buffer 24 hours,
  stormhub's default).

## Inputs

The committed STAC parity inputs, `tests/exports/fixtures/stac/{inputs.npz, transposition.geojson,
watershed.geojson}`: 312 hourly stamps of 64 by 96 AORC-encoded cells with three storms, one of
them across the new year, and a corner that is never observed. As in the STAC reference, the
driver writes the counts into a local Zarr store, replaces `open_aorc_zarr` so that stormhub opens
that store as it opens the bucket, and replaces `valid_spaces_item` so that its own body runs on
the store's first 72 hours instead of 1980-05-01 of the bucket. The test gives the same counts to
`compute_storm_stats` through a chunk cache whose probe store (1980) holds the first 73 stamps.
`search.geometry` is the scan geometry `build_scan_geometry` builds from that cache and the two
polygons; it is committed so that the comparison also runs without the `geo` extra (xarray and
rioxarray), and the test rebuilds it and compares fingerprints wherever the extra is installed.

| Case | Duration (h) | Every (h) | Window starts | Ranked storms |
|---|---:|---:|---|---:|
| `d72-every24` | 72 | 24 | 2015-12-24T00 to 2016-01-03T00 (11) | 3 |
| `d48-every12` | 48 | 12 | 2015-12-24T00 to 2016-01-04T00 (23) | 3 |
| `d24-every6` | 24 | 6 | 2015-12-24T00 to 2016-01-05T00 (49) | 3 |
| `d6-every3` | 6 | 3 | 2015-12-24T00 to 2016-01-05T00 (97) | 7 |

## Command

```
docker run --rm -v <repository>/tests:/tests -w /tests/gridded/fixtures/stormhub_search \
    stormhub-stac-reference python stormhub_search_reference.py
```

The run takes about a minute and is deterministic; it rewrites the four case directories and
`run.json`, which records the SHA-256 of every table.

## Results

- **Statistics:** 179 of the 180 lines are byte-identical. The one other line, window
  2015-12-27T06 of `d24-every6`, has two placements whose kernel sums are equal (999 counts over the
  152 kernel cells). stormhub `6819c65` scores placements with `scipy.signal.fftconvolve` (its
  commit `93b94f2`), so the rounding of the transform decides between them; `compute_storm_stats`
  sums counts exactly and gives an equal sum to the first placement in the visiting order of
  stormhub's earlier loop. Both rows have the same smallest and mean depth (0.0 and 0.03 in); the
  largest depth and the centroid differ.
- **Ranking:** the default `stormhub-6819c65` profile writes stormhub `6819c65`'s ranking bytes in
  all four cases, from stormhub's own statistics and from the computed ones, and on the two T6
  tables below. The `strict` profile does too in these four cases. The `stormhub` profile
  reproduces stormhub before its commit `1213bad`, whose blocking array ends at the latest kept
  start, so a storm whose window and buffer reach past that start is never ranked; stormhub
  `6819c65` ranks it. Here that profile drops stormhub's rank 2 (2016-01-02T00, 2016-01-02T12,
  2016-01-03T00) in the first three cases and rank 6 (2016-01-04T15) in `d6-every3`.

## T6 tables and NumPy 1.26 ties

`t6-w1/` and `t6-w8/` are the tables stormhub `6819c65` wrote for the T6 benchmark store
(`benchmarks/suite/t6_stormhub_search.py`; 729 daily 72-hour windows) with one worker and with
eight worker threads; their SHA-256 values are the ones the T6 stormhub receipts record. The two
tables hold the same rows in different orders (stormhub writes rows as its workers finish), and
stormhub ranks their tied rounded means differently (rank 58 is 2015-11-04 from one, 2015-11-05
from the other). The default profile reproduces both rankings because it orders ties with NumPy
1.26's portable introsort, the `argsort(kind="quicksort")` that stormhub's pinned NumPy 1.26.4 runs
on a CPU without AVX-512; the installed NumPy 2 dispatches to a vectorized sort with another tie
order. `strict` differs from the one-worker ranking at rank 59 (2015-04-13 against 2015-04-14) and
agrees with the eight-thread one.

`numpy126_argsort.npz` holds 76 seeded tie-heavy arrays (0 to 5,000 elements, some with NaN, and
sorted, reversed and organ-pipe inputs) with the orders NumPy 1.26.4 computed for them in the
stormhub reference image, on a CPU whose widest extension is AVX2; `numpy126_argsort_reference.py`
writes it. `_numpy126_argsort` reproduces all 76.
