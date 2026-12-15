# stochastics.catalog.readers

The readers return the package's own objects.
`read_stormhub_catalog` reads a stormhub event tree (one directory per ranked storm with a STAC
item and a HEC-DSS file of AORC grids) into a [`StormCatalog`](catalog.md), with the per-storm
metadata and the grid of cells that were ever observed; it needs the `catalogs` extra (`hecdss`
and `pyproj`). It reads only the records whose C part is `PRECIPITATION`, so a storm file that
also holds stormhub's `TEMPERATURE` records (the storm-cloud `convert-to-dss` output) reads exactly
as its precipitation; the temperature grids of a storm come from
[`TemperatureExtractor`](forcing-mirror-extract.md). It binds one-hour steps, so it refuses
(`ValueError`) a precipitation record whose D-to-E span is not one hour, records whose starts are
not one hour apart, and two records with one start under different F parts. `read_geopackage_polygon`,
`read_geojson_polygon` and `read_wkb_polygon` read polygons into [`stochastics.geometry.Polygon`](geometry.md), and `read_geojson_rings` into NumPy
coordinate arrays; every reader removes closing and consecutive duplicate vertices and winds each
part's exterior counter-clockwise and its holes clockwise, and the GeoPackage and GeoJSON polygon
readers reproject with `pyproj` when the source and target CRS differ. `read_geopackage_polygon`
raises `ValueError` for a malformed geometry blob (an unknown envelope indicator, or a header,
envelope or WKB cut short) and skips features whose blob is flagged empty. The
[stormhub catalogs guide](../guides/stormhub-catalogs.md) walks through a build.

::: stochastics.catalog.readers
