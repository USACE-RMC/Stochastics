# stormhub temperature reference

`tests/gridded/test_mirror_temperature.py` compares `TemperatureExtractor` with the temperature that
stormhub writes to DSS, and `tests/catalog/test_readers_temperature.py` reads a stormhub file that
holds temperature records beside the precipitation records.

## Copied files

These files are copied byte for byte from `tests/exports/fixtures/dss/` at commit `75bf848`,
whose README names the reference, the image and the command:

`inputs.npz`, `domain.geojson`, `storm-a.dss`, `storm-a-records.json`, `storm-a-records.npz`,
`storm-a-grids.npz`, `storm-a-outcome.json`, `storm-b-records.json`, `storm-b-records.npz`,
`storm-b-outcome.json`.

stormhub 0.5.0 at commit `6819c65` (`stormhub/met/zarr_to_dss.py`, `noaa_zarr_to_dss`, with
storm-cloud-plugin `d754419`'s pinned dependencies and hecdss 0.1.29) wrote `storm-a.dss` (window
start 2015-12-31T20, 6 hours: 6 `PRECIPITATION` records, then 6 `TEMPERATURE` records in `DEG C`)
from the AORC-shaped counts of `inputs.npz`. `storm-a-grids.npz` holds, for each temperature record,
the kelvin field stormhub reprojected before subtracting 273.15 (`kelvin_<i>`). storm-b (start
2015-12-31T22) stopped after 5 precipitation records and wrote no temperature.

## Built file

`test-domain.shg4k` is the 4-km SHG sampling map of `domain.geojson` over the coordinates of
`inputs.npz` for 6-hour windows, written by `make_sampling_map.py` (run from this directory; it
needs the `geo` extra). Its `environment` field records the libraries that built it (GDAL 3.12.2,
PROJ 9.7.1, rasterio 1.5.2, rioxarray 0.23.0). The tests check that it gathers stormhub's
precipitation records of both storms bit for bit, and, where GDAL is installed, that this
environment rebuilds the same cells.
