# stochastics.exports.stac

STAC metadata for a storm catalog, written as a stormhub 0.5.0 build publishes it through the
storm-cloud `process-storms` action, plus content hashes that tie each item to the files written
from it. `stochastics.exports.thumbnails` draws the optional storm thumbnails.

The writer formats values the caller supplies: the domains' polygons, and per storm its rank,
window start, statistics, moved watershed centroid, placement shift and location of the largest
accumulation. It computes none of them; `stochastics.gridded.mirror.stats` and
`stochastics.gridded.mirror.ranking` produce the statistics, centroids and ranks that stormhub
writes, rounded as stormhub rounds them.

## The tree

| Path | Document |
|---|---|
| `catalog.json` | the catalog: links to the three domain items and to the storm collection |
| `hydro_domains/<id>.json` | one item per domain: the polygon, `hydro_domain:type`, `proj:epsg` 4326 and a creation time |
| `<D>hr-events/collection.json` | the storm collection: extent, the summary `aorc:statistics precip (inches)` (smallest and largest storm mean), and assets for the valid transposition region, the watershed, `ranked-storms.csv` and the two GeoJSON summaries |
| `<D>hr-events/<rank>/<rank>.json` | one item per ranked storm (below) |
| `<D>hr-events/transposed_watershed_centroids.geojson` | one Point per storm at the moved watershed centroid, with its statistics |
| `<D>hr-events/max_precip_locations.geojson` | one Point per storm at the largest accumulation, with its statistics and meteorological season |

The files the tree references but does not write stay the caller's: `ranked-storms.csv`
(`write_ranked_storms`), the thumbnails (`write_storm_thumbnail`, `<rank>.thumbnail.png` beside the
item) and the export files.

## Storm items

| Field | Value |
|---|---|
| `id` | the period-of-record rank, as text |
| `properties.start_datetime`, `end_datetime` | the window start and the start plus the duration, `%Y-%m-%dT%H:%M:%SZ` |
| `properties.datetime` | the window start |
| `properties["aorc:statistics"]` | `min`, `mean`, `max` in inches, `units: "inches"` |
| `properties["aorc:transform"]` | the placement shift as an affine translation: `a = e = 1.0`, `b = d = 0.0`, `c`, `f` the shift in degrees |
| `properties["aorc:max_precip_location"]` | `latitude`, `longitude`, each rounded to four decimals |
| `geometry` | a Point at the moved watershed centroid |
| `bbox` | the bounds of the valid transposition region (not of the point) |
| `assets.AORC` | the AORC Zarr store of the window's last calendar year, with that year's span and `storage:platform: AWS` |
| `assets.thumbnail` | `<rank>.thumbnail.png`, role `thumbnail` |
| `stac_extensions` | projection 1.1.0 and storage 1.0.0, plus file 2.1.0 when export assets are present |

stormhub adds one `AORC` asset per calendar year of the window under the same key, so an item whose
window crosses the new year names only the later year; the writer reproduces that for parity.

`storm_item_document` builds one storm item. Inside a catalog it carries stormhub's `root`,
`collection` and `parent` links and the valid region's bounds; on its own (no `collection_id`) it
has no links and, without `bounds`, the point's bounds. `stochastics.exports.dss.export_storm` writes
its `stormhub-tree` items this way, with the DSS file as a checksummed asset (`write_storm_item`
writes an item in pystac's format). `aorc:transform` and `aorc:max_precip_location` are written when
their values are given: the placement shift comes from the statistics run, and the location of the
largest accumulation is supplied by the caller, since stormhub finds it on the native AORC grid
(the window sum clipped to the moved watershed with GDAL's all-touched rule), not on the extracted
SHG block.

## Parity with stormhub

The tests compare the writer with a tree that stormhub's own `new_catalog` and `new_collection`
wrote from committed inputs (`tests/exports/fixtures/stac/README.md` names the commit, the pinned
dependencies and the command). Every document is equal key for key and value for value, and every
file byte for byte, except one field that stormhub fills from the wall clock:

- `properties.datetime` of the three domain items (stormhub writes the time it made them; the writer
  writes `created`, or the current time when it is omitted).

Two defaults differ from stormhub by design: the collection's `Processing` link names this writer's
source (`SOURCE_CODE_URL`; pass `STORMHUB_SOURCE_CODE_URL` to name stormhub), and items are written
in rank order (stormhub lists them in the order its file system returns the item directories). The
writer serializes numbers with Python's `json`; stormhub's pystac serializes them with orjson, and
the two texts differ only for numbers that need an exponent (below `1e-4` or from `1e16` in
magnitude), which no field of a storm catalog holds.

## Content hashes

`ExportFile` lists a file written from the catalog as an asset with `file:checksum` (the SHA-256
multihash, `1220` followed by the hexadecimal digest) and `file:size` in bytes, from the STAC file
extension 2.1.0. Storm items take per-storm files (`StormItem.exports`, for example the storm's
HEC-DSS file); the collection takes catalog-wide files (`collection_exports`, for example the
HEC-HMS `.grid` file, the storms table or the NetCDF archives). `ExportFile.from_path` types a file
by its suffix (`EXPORT_MEDIA_TYPES`) and gives a DSS file stormhub's title and description. Export
assets are additions: without them the tree is stormhub's.

## Thumbnails

`write_storm_thumbnail` draws the picture of `AORCItem.aorc_thumbnail`: the accumulation in inches
on `Spectral_r` from 0 to 12 in, a colour bar labelled `Accumulation (Inches)`, the valid region and
the home watershed outlined in grey and the moved watershed in black, on a 5 by 5 inch figure. It
needs the `plots` extra. The PNG bytes depend on the matplotlib release and are not compared.

::: stochastics.exports.stac

::: stochastics.exports.thumbnails
