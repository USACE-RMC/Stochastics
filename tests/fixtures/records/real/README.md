# Original provider responses

Fetched with `stochastics.records.fetch_nwis` and `fetch_ghcn_daily`; see `provenance.json` for
exact URLs, acquisition timestamps, byte lengths and SHA-256. All three data files are unmodified.
The NOAA file is the complete station response; tests select a bounded window after parsing.
USGS daily: 08057000, 2020-02-27 through 2020-03-02. Instantaneous: 2020-03-08 (DST transition).
NOAA: USW00003927, GHCN-Daily. Total original acquisition is below 5 MB.

These are public scientific records. Tests in the parent fixture directory remain synthetic
format examples. Derived CSV, duplicate and damaged inputs exist only in temporary test folders.
See `docs/guides/real-record-contracts.md` for units, provenance and applicability limits.
