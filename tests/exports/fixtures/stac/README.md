# stormhub STAC reference tree

`reference/test-catalog/` is a storm catalog's STAC tree written by stormhub's own catalog,
collection and item construction. `tests/exports/test_stac.py` builds the same tree with
`stochastics.exports.stac` from the same values and compares every document key for key and value
for value, and every file byte for byte, excluding only the fields stormhub fills from the wall
clock.

## Reference

- stormhub 0.5.0 at commit `6819c65` (the `lib/stormhub` submodule of storm-cloud-plugin `d754419`):
  `stormhub/met/storm_catalog.py` (`new_catalog`, `new_collection`, `StormCatalog`,
  `StormCollection`, `storm_search`), `stormhub/met/aorc/aorc.py` (`AORCItem`, its statistics,
  transform, largest-accumulation location and thumbnail), `stormhub/hydro_domain.py` and
  `stormhub/utils.py`, called as the storm-cloud `process-storms` action calls them.
- The dependencies pinned by storm-cloud-plugin `d754419` (`constraints.txt`): pystac 1.10.0,
  shapely 2.0.5, geopandas 1.0.1, fiona 1.9.6, rasterio 1.3.10, rioxarray 0.18.1, xarray 2024.11.0,
  matplotlib 3.9.0, numpy 1.26.4, pandas 2.2.3, zarr 2.18.3, dask 2025.1.0, stac-geoparquet 0.7.0
  (with orjson 3.13.0, which pystac uses to write JSON), on `python:3.12-slim` (CPython 3.12.15).
  storm-cloud's constraints leave pyarrow unpinned and pyarrow 19 and later refuse numpy 1.26.4, so
  the image adds pyarrow 18.1.0; pyarrow takes no part in the JSON. `run.json` records every version.

## Inputs

`make_inputs.py` writes `inputs.npz` (312 hourly stamps from 2015-12-24T01 of 64 by 96 AORC cells,
int16 counts of `APCP_surface` in the AORC v1.1 encoding, with three storms and a corner never
observed), `transposition.geojson`, `watershed.geojson` and `config.json` (stormhub's catalog
configuration naming them).

## Command

The reference image is built from `reference.Dockerfile` with a build context holding
storm-cloud-plugin's `constraints.txt` and a copy of its `lib/stormhub` directory (`pyproject.toml`,
`README.md` and the `stormhub` package):

```
docker build -t stormhub-stac-reference -f reference.Dockerfile <context>
docker run --rm -v <this directory>:/work -w /work stormhub-stac-reference python stormhub_reference.py
```

`stormhub_reference.py` writes the counts into a local Zarr store and replaces the two functions that
read the AORC bucket: `open_aorc_zarr` opens that store as stormhub opens the bucket and declares
`EPSG:4326`, and `valid_spaces_item` runs its own body on the store's first 72 hours. It then calls
`new_catalog` and `new_collection` unchanged (72-hour storms, daily starts from 2015-12-24 to
2016-01-03, threshold 0.1 in, top 3 storms, one worker thread). It writes the tree to `reference/`
and `run.json`: the environment, the SHA-256 of every file written, and the per-storm values the
writer takes as inputs, namely the statistics and centroid texts from stormhub's `storm-stats.csv`,
the ranks from its `ranked-storms.csv`, and the placement shift and the location of the largest
accumulation from the items stormhub built.

The three ranked storms start 2015-12-29T00 (a window that ends at 2016-01-01T00, so its `AORC`
asset names 2016), 2016-01-02T00 and 2015-12-24T00.

## Fields excluded from the comparison

| Field | Why |
|---|---|
| `properties.datetime` of `hydro_domains/*.json` | stormhub writes the time it made the domain items (`datetime.now()`) |

Nothing else is excluded. Two host-dependent behaviours of stormhub happen to agree with the writer
in this run and are documented rather than excluded: the order of the collection's item links (the
order `os.scandir` returns the item directories; the writer uses rank order) and the item and
summary order of the GeoJSON files (the same). The thumbnails are kept for reference and are not
compared.

## Line endings

The files are compared byte for byte; `.gitattributes` keeps git from normalizing them.
