"""Record readers for the date-index chain sampler: AORC basin series, USGS NWIS, GHCN-Daily and CSV.

A chain decision needs a record's calendar, validity and kNN features (``stochastics.chains.ChainRecord``);
a chain's consumer needs the values it gathers. Every reader here returns a ``RecordSeries`` holding
both: the gatherable series with per-series validity and units on one regular calendar, from which
``chain_record()`` derives the ``ChainRecord`` and ``gather()`` draws values by a chain's indices.

- ``aorc_basin_record``: the default record for any basin, from hourly AORC sub-basin precipitation
  and temperature (``stochastics.gridded.basin_series``), aggregated to the chain step;
  ``subdaily_indices`` gathers hourly values by a daily chain.
- ``read_nwis_daily``, ``read_nwis_instantaneous``, ``fetch_nwis``: USGS streamflow from RDB or
  WaterML-JSON files of the legacy water services, or GeoJSON of the USGS Water Data API
  (offline-first; the fetch is optional).
- ``read_nwis_peaks``, ``parse_nwis_peaks``, ``parse_nwis_daily_values``, ``parse_nwis_readings``: NWIS RDB
  text kept as reported, the annual peak file with its qualification codes (``PEAK_CODES``), daily values
  with their qualifiers, and instantaneous readings with their time-zone offsets.
- ``water_years``: the water year of each date.
- ``read_ghcn_daily``, ``fetch_ghcn_daily``: GHCN-Daily station precipitation and temperature
  extremes from ``.dly`` files.
- ``read_ghcn_stations``, ``read_ghcn_inventory``, ``fetch_ghcn_metadata``, ``nearest_stations``: the
  GHCN-Daily station list and inventory (``StationTable``, ``InventoryTable``) and the gauges nearest a
  point by geodesic distance.
- ``read_ghcn_csv_precipitation``, ``fetch_ghcn_station_csv``: a station's daily precipitation from its
  ``by_station`` CSV file onto a day axis.
- ``read_csv_record``: long or wide CSV tables with explicit units, step and time basis.
- ``align_records``: several records on their common calendar, for one shared chain.
- ``flood_seasonality``: declustered D-day flood events of a daily flow record counted by month,
  the input of a seasonality source.
- ``pool_duration``: monthly starting-pool percentiles of a daily pool record, rising and falling
  events and their high-pool tails excluded.

The readers never touch the network at import; only the ``fetch_*`` functions do, over HTTPS.
"""

from stochastics.records.align import align_records
from stochastics.records.aorc import KELVIN_OFFSET, aorc_basin_record, subdaily_indices
from stochastics.records.ghcn import (
    GHCN_BASE_URL,
    InventoryTable,
    StationTable,
    fetch_ghcn_daily,
    fetch_ghcn_metadata,
    fetch_ghcn_station_csv,
    nearest_stations,
    read_ghcn_csv_precipitation,
    read_ghcn_daily,
    read_ghcn_inventory,
    read_ghcn_stations,
)
from stochastics.records.nwis import (
    NWIS_BASE_URL,
    NWIS_PROFILES,
    PEAK_CODES,
    WATER_DATA_BASE_URL,
    NwisDailyValues,
    NwisPeak,
    NwisReadings,
    fetch_nwis,
    parse_nwis_daily_values,
    parse_nwis_peaks,
    parse_nwis_readings,
    read_nwis_daily,
    read_nwis_instantaneous,
    read_nwis_peaks,
)
from stochastics.records.pool_duration import (
    DEFAULT_PROBABILITIES,
    POOL_DURATION_CONTRACT,
    POOL_DURATION_VERSION,
    PoolDuration,
    pool_duration,
)
from stochastics.records.series import (
    DEPTH_UNITS,
    FLOW_UNITS,
    LENGTH_UNITS,
    TEMPERATURE_UNITS,
    TIME_BASES,
    RecordSeries,
    datetime64_to_ticks,
    ticks_to_datetime64,
    unit_system,
    water_years,
)
from stochastics.records.seasonality import (
    FLOOD_SEASONALITY_CONTRACT,
    FLOOD_SEASONALITY_VERSION,
    FloodSeasonality,
    flood_seasonality,
)
from stochastics.records.tables import read_csv_record

__all__ = [
    "DEFAULT_PROBABILITIES",
    "DEPTH_UNITS",
    "FLOOD_SEASONALITY_CONTRACT",
    "FLOOD_SEASONALITY_VERSION",
    "FLOW_UNITS",
    "GHCN_BASE_URL",
    "KELVIN_OFFSET",
    "LENGTH_UNITS",
    "NWIS_BASE_URL",
    "NWIS_PROFILES",
    "PEAK_CODES",
    "POOL_DURATION_CONTRACT",
    "POOL_DURATION_VERSION",
    "TEMPERATURE_UNITS",
    "TIME_BASES",
    "WATER_DATA_BASE_URL",
    "FloodSeasonality",
    "InventoryTable",
    "NwisDailyValues",
    "NwisPeak",
    "NwisReadings",
    "PoolDuration",
    "RecordSeries",
    "StationTable",
    "align_records",
    "aorc_basin_record",
    "datetime64_to_ticks",
    "fetch_ghcn_daily",
    "fetch_ghcn_metadata",
    "fetch_ghcn_station_csv",
    "fetch_nwis",
    "flood_seasonality",
    "nearest_stations",
    "parse_nwis_daily_values",
    "parse_nwis_peaks",
    "parse_nwis_readings",
    "pool_duration",
    "read_csv_record",
    "read_ghcn_csv_precipitation",
    "read_ghcn_daily",
    "read_ghcn_inventory",
    "read_ghcn_stations",
    "read_nwis_daily",
    "read_nwis_instantaneous",
    "read_nwis_peaks",
    "subdaily_indices",
    "ticks_to_datetime64",
    "unit_system",
    "water_years",
]
