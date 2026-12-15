# stochastics.gridded.mirror.extract

`StormExtractor` gathers stormhub-compatible precipitation blocks from the chunk cache through a
4-km SHG sampling map. `TemperatureExtractor` gathers the AORC 2-m air temperature
(`TMP_2maboveground`) of the same windows through the same map, in binary64 kelvin with NaN for
cells without data: stormhub clips, reprojects and writes temperature as it does precipitation, so
the field shares the storm's cells, lower-left SHG cell and footprint (one storm, one placement,
one field). `kelvin - 273.15` cast to binary32 equals the `DEG C` cells of stormhub's temperature
records bit for bit (`tests/gridded/test_mirror_temperature.py`, against stormhub 0.5.0 `6819c65`).
The temperature field keeps every stamp of the window; a stamp without data in any cell stays a
step of NaN, which a DSS writer must refuse or skip.

::: stochastics.gridded.mirror.extract
