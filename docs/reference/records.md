# Record readers

`stochastics.records` feeds the date-index chain sampler (`stochastics.chains`). A chain decision
needs only a record's calendar, validity and kNN features (the `ChainRecord`); its consumer needs
the values the chain gathers. Every reader returns a `RecordSeries` that holds both: the gatherable
series, each with its own validity mask and unit label, on one regular calendar of naive .NET ticks.
`chain_record()` derives the `ChainRecord` and `gather()` draws values by a chain's indices.

| Reader | Source | Step | Time basis |
|---|---|---|---|
| `aorc_basin_record(series, step_hours=24)` | hourly AORC basin and sub-basin series (`stochastics.gridded.basin_series`) | 1 h or calendar-aligned multiples | UTC, or local standard time with `utc_offset_hours` |
| `read_nwis_daily(path)` | USGS NWIS daily values: legacy RDB or WaterML JSON, or Water Data API `daily` GeoJSON | 1 day | local dates |
| `read_nwis_instantaneous(path, step_hours=1)` | USGS NWIS instantaneous values: legacy RDB (`tz_cd`) or WaterML JSON (ISO offsets), or Water Data API `continuous` GeoJSON (ISO offsets) | any step dividing a day | UTC |
| `read_ghcn_daily(path)` | GHCN-Daily `.dly` station file: `elements` from PRCP, TMAX, TMIN, SNOW, SNWD, TAVG (default PRCP, TMAX, TMIN) | 1 day | local dates |
| `read_csv_record(path, step_hours=..., units={series: label}, time_basis=...)` | wide or long CSV | declared | declared |
| `align_records([...])` | several records | their common step | their common basis (`local` when `allow_mixed_time_basis=True` merges UTC and local records) |

The readers parse files already on disk and never touch the network. `fetch_nwis` and
`fetch_ghcn_daily` are optional downloads through the package's HTTPS-only opener (one request for GHCN and
for the legacy NWIS profile; one query per window plus its pages for the Water Data profile, below), written
atomically to a file the readers then read. Nothing is fetched at import.

**NWIS endpoint profiles.** USGS [shuts down](https://waterdata.usgs.gov/blog/wdfn-waterservices-degradation/) the
legacy water services at `waterservices.usgs.gov` on 22 February 2027, and slows them down before that,
in favour of the USGS Water Data OGC API at `api.waterdata.usgs.gov`. `fetch_nwis(profile=...)`
reaches either: `"legacy"` (`NWIS_BASE_URL`; `/dv/` and `/iv/`, `format="rdb"` or
`"json"`, one request) and `"waterdata"` (the default, `WATER_DATA_BASE_URL`, `https://api.waterdata.usgs.gov/ogcapi/v1`;
`/collections/daily/items` and `/collections/continuous/items` with `f=json`, `limit` (`page_size`, default
10000, 1 to 50000), `monitoring_location_id` `<agency>-<site>` (`agency="USGS"` by default, 1 to 10
letters or digits), `parameter_code`, `statistic_id` for daily values and a `datetime` interval). The default
`format` is `"rdb"` under the legacy profile and `"json"` under the Water Data profile, which refuses any other.
The `"waterdata"` fetch issues one query per calendar year for continuous values (the API serves at most
three years per query), follows every `rel="next"` page on the same HTTPS host (a next link to another
scheme or host is refused; paging stops at the first page without features and is refused beyond 100,000
pages) and writes all features as one GeoJSON `FeatureCollection`. An `api_key` (an api.data.gov key) travels only in the `X-Api-Key`
request header ([API keys](https://api.waterdata.usgs.gov/docs/ogcapi/keys/)), never in a URL: `api_key`
parameters in next links are dropped before they are followed, and no raised message carries the key.
`base_url` overrides either profile's root. The readers recognise the format from the file: a
`FeatureCollection` is read through its features' `time`, `value` (a string, or `null` for a gap),
`parameter_code`, `statistic_id`, `time_series_id` (the `ts_id` selector), `monitoring_location_id`
(one location per file), `approval_status` (`approved_only` keeps `"Approved"`) and `qualifier` (a
string or a list, matched exactly by `exclude_qualifiers`). Daily `time` is the local date; continuous
`time` must carry a UTC offset. Units follow the parameter code as for the legacy files.

## Conventions

**Calendar.** A tick marks the start of its step's interval. An
hourly AORC value stamped at its interval end τ sits at τ − 1 h; a daily value of date d sits at
d 00:00. Calendars are regular; a gap is a step whose validity is false, never a missing tick.
Readers fill dates absent from a file as invalid steps.

**Time basis.** AORC is UTC. NWIS daily values are the site's local calendar days and GHCN-Daily days
are the observer's local days; their dates are kept as given, with no conversion (`time_basis="local"`).
NWIS instantaneous values carry their time zone and are converted to UTC. `align_records` refuses to
merge a UTC and a local record unless asked; to pair AORC with daily gauges, build the AORC record
with `utc_offset_hours` set to the gauge's standard UTC offset (−5 Eastern, −6 Central, −7 Mountain,
−8 Pacific), which relabels the hourly calendar in local standard time before daily aggregation, so
both records' days are local standard days. Daylight time is not applied (NWIS computes daily values
on the local standard day).

**Leap days.** 29 February is an ordinary step in every reader. Season conditioning maps it to
28 February through the chain sampler's leap-free day of year, so no record drops or duplicates it.

**Validity.** Each series has its own mask; `chain_record()` takes the conjunction over the governing
series (all of them by default) and the features. AORC hours are valid when the source holds the
stamp and every positive-support cell is observed; NWIS values when they are finite numbers (text
values such as `Ice`, the no-data value and a Water Data `null` are gaps; `approved_only` and `exclude_qualifiers`
refuse more); GHCN days when the value is not −9999 and the quality flag is blank (or listed in
`accept_quality_flags`); CSV cells when they are finite numbers and not one of the `missing` tokens (default
`""`, `NA`, `NaN`, `nan`, `null`, `-9999`). Any other text in a CSV cell is refused, not read as a gap, and
a timestamp absent from the file is a gap.

**Units.** Each series carries a label. `to_units("si")` and `to_units("us")` convert the recognized
ones exactly: depths per step `mm`/`in` (1 in = 25.4 mm), temperatures `degC`/`degF`
(F = 1.8 C + 32), flows `m3/s`/`cfs` (1 ft³ = 0.3048³ m³) and stages `m`/`ft`. Other labels are kept
as given. The AORC, NWIS and GHCN readers take a unit system, `units="si"` (default) or `"us"`
(`"metric"`, `"english"` and `"uscustomary"` are accepted aliases), and convert to it; `read_csv_record`
instead takes a required mapping of series name to unit label and converts nothing. AORC temperature is the
store's kelvin less 273.15. GHCN precipitation is read in tenths of a millimetre, snowfall and snow depth in
millimetres and temperatures in tenths of a degree Celsius. Snow depth (`SNWD`) carries the depth label, so
`aggregate` sums it like a per-step depth unless `how` says `mean`; pass `how={"snwd": "mean"}` (the
series' name) when aggregating it.

## Aggregation and antecedent totals

`aggregate(step_hours, how=None)` forms blocks aligned on whole multiples of the new step counted from
0001-01-01 (midnight for a daily step) and drops partial blocks at either end. A block is valid only
when every member step is. Depths are summed and everything else averaged unless `how` says
otherwise. The sum adds the members in time order from 0.0 and the mean divides it by the member
count, which is RMC.Numerics `TimeSeries.ConvertTimeInterval` (block sum and block average) bit for
bit; the test suite checks that equality through the Numerics assembly. Numerics carries no validity
mask and its output can carry an extra trailing block (the equality test drops it), so the record does its
own blocking and masking around the same arithmetic.

`with_antecedent_total(name, steps)` adds the sequential total of the `steps` steps before each step
(the current step excluded), valid only when all of them are; `aorc_basin_record(antecedent_steps=...)`
adds such totals of the basin precipitation and appends them to the default features.

## AORC as the default record

`aorc_basin_record` builds a record for any basin from the hourly series of
`extract_basin_series` (see the [chain records guide](../guides/chain-records.md)). It holds
`precipitation` and `temperature` with one column per sub-basin (labelled by name; one column
`basin` without sub-basins) and the one-dimensional `basin_precipitation` and `basin_temperature`,
which are the default kNN features. Every sub-basin and both variables are gathered by the same date
index, so spatial and cross-variable coherence is automatic.

These series are valid at the basin series' valid hours. Each sub-basin of the basin series also has
its own validity (`BasinSeries.subbasin_valid`, contract `stochastics.gridded.basin-series` 1.1): a
fill count in one sub-basin leaves the others observed. `subbasin_series=True` adds one
one-dimensional series per sub-basin and variable, `"<variable>:<sub-basin>"` (for example
`temperature:Upper`), each valid at its own sub-basin's valid hours, so a chain governed by one
sub-basin's series is not cut by a gap in another.

A daily chain keeps the hourly structure of the days it resamples: build an hourly record from the
same series and offset, and gather it through `subdaily_indices(chain, daily_record, hourly_record)`,
which is `chains.refine_indices` shifted to the hourly record's first tick.

## Readers in detail

**NWIS.** `read_nwis_daily` defaults to `parameter="00060"` (discharge) and `statistic="00003"` (mean);
`read_nwis_instantaneous` averages the valid readings that fall in each step `[t, t + step)`, steps aligned from
0001-01-01, and keeps a step only when it holds at least `min_readings` (default 1) readings. Parameters other
than 00060 (discharge) and 00065 (gauge height) need `parameter_units=`; their series are named `p<code>` and are
never converted. The record identity defaults to `usgs:<site>` (`<agency>:<number>` for a Water Data file).
Under the legacy profile `fetch_nwis` ignores `api_key`.

**NWIS text as reported.** Three parsers keep an RDB file's published codes instead of building a record.
`parse_nwis_peaks(text)` (and `read_nwis_peaks(path)`) reads the annual peak file into `NwisPeak` rows: the date as
written (`00` for an unknown month or day), the water year (an unknown month keeps the calendar year), the discharge
in cfs and the gage height in feet (NaN when blank) and the qualification codes (`PEAK_CODES` explains them).
`parse_nwis_daily_values(text)` reads the first value column of a daily file with each day's qualifier field
(`A:e`, ...), filling absent days with NaN; a day written twice keeps its later row. `parse_nwis_readings(texts)`
converts each instantaneous reading to UTC by its `tz_cd` code and keeps that offset (`NwisReadings`); several files
merge, a reading two files hold keeping the later file's value, and `standard_times()` shifts every reading to the
site's standard time (the smallest offset reported). Only rows whose agency field is `USGS` are read, and each parser
accepts one site. `water_years(dates, start_month=10)` names each date's water year by the calendar year in which it
ends; `start_month=1` gives the calendar year.

**GHCN-Daily `by_station` files.** `read_ghcn_csv_precipitation(path, days, units="in")` reads the `PRCP` lines of a
station's CSV file (gzip or plain) onto a caller's day axis: a value with a quality flag, or with measurement flag `P`
(missing, presumed zero), is missing, unlike `read_ghcn_daily`, which keeps a `P` value; the first of two values for
one day stands; inches are tenths of a millimetre times 1/254. `fetch_ghcn_station_csv` downloads one file,
`read_ghcn_stations(sort=False)` keeps the published list's order (grouped by country, not sorted) and
`fetch_ghcn_metadata(overwrite=False)` downloads only a missing metadata file.
`frequency.regional.annual_maxima_peak_months` forms calendar-year maxima of the moving n-day sum from such an axis, a
year counting when it is complete overall and in the gauge's peak months.

**Merging.** `align_records(records, prefix=True)` names each series `"<record_id>/<name>"` (record identities
must then be distinct and non-empty), keys each source as `"<record_id>:<key>"`, and joins the member identities
with `+` for the merged `record_id` unless one is given. The merged calendar is the intersection of the members'
calendars; each series keeps its own validity.

## Refusals

Every refusal raises `ValueError` (or `TypeError` for an argument of the wrong type) naming the offending input:

| Entry point | Refused |
|---|---|
| `RecordSeries` | an empty, non-integer or irregular calendar; a step that is not a positive whole number of ticks; an unknown time basis; a missing or empty unit label; a non-finite value at a valid step; a validity mask of the wrong shape; a default feature that is not one-dimensional |
| `aggregate` | a new step that is not a multiple of the current one or out of phase with the calendar; no whole block; a reduction other than `sum` or `mean` |
| `with_antecedent_total` | an unknown or two-dimensional series; a non-positive step count; an existing name |
| `read_nwis_daily`, `read_nwis_instantaneous` | a malformed RDB, JSON or GeoJSON file; no series or several series (or locations) in one file; a repeated date; an unknown time-zone abbreviation; an instantaneous time without an offset; a step that does not divide a day; an unknown parameter without `parameter_units` |
| `read_ghcn_daily` | unknown, empty or repeated elements; a file mixing stations; a malformed line; a requested element absent from the file; `end` before `start` |
| `read_csv_record` | an unknown form or time basis; a series without a unit; a non-ISO, repeated or off-grid timestamp; an offset timestamp without `time_basis="utc"`; a cell that is neither a number nor a missing token |
| `align_records` | fewer than two records; different steps or phases; UTC beside local records without `allow_mixed_time_basis=True`; colliding names; calendars that do not overlap |
| `subdaily_indices` | a fine step that does not divide the coarse one; a fine record out of phase with, starting after, or not covering the coarse record |
| `fetch_nwis`, `fetch_ghcn_daily` | a malformed site or station identifier or date; an unknown profile, service or format; a non-HTTPS URL or redirect (`InsecureRedirectError`, a `ValueError`); a Water Data page that is not a `FeatureCollection`, a next link to another host, more than 100,000 pages |

## Worked example

The [chain records guide](../guides/chain-records.md#an-offline-example) reads a small CSV record, adds an
antecedent total, aggregates it and resamples it offline; its code runs in the test suite
(`tests/docs/test_guide_examples.py`).

## Verification

| What | Tests |
|---|---|
| NWIS legacy files | `tests/records/test_readers.py::test_nwis_daily_values_land_on_local_dates_with_gaps`, `test_nwis_daily_values_convert_to_si_and_filter_qualifiers`, `test_nwis_readers_refuse_unknown_series`, `test_nwis_instantaneous_values_average_into_utc_hours`, `test_nwis_instantaneous_minimum_readings_and_step` |
| Water Data API files and fetches | `tests/records/test_waterdata.py` (`test_waterdata_daily_values_read_like_the_legacy_files`, `test_waterdata_continuous_values_average_into_utc_hours`, `test_waterdata_fetch_follows_pages_and_merges_one_feature_collection`, `test_waterdata_api_key_travels_only_in_the_header`, `test_waterdata_error_messages_never_carry_the_api_key`, `test_legacy_profile_is_the_default_and_unchanged`) |
| GHCN-Daily | `tests/records/test_readers.py::test_ghcn_daily_reads_elements_with_quality_flags_and_leap_day`, `test_ghcn_daily_units_bounds_and_errors` |
| CSV | `tests/records/test_readers.py::test_csv_wide_and_long_forms_read_the_same_record`, `test_csv_reader_refuses_off_grid_repeated_and_unlabelled_input` |
| AORC records | `tests/gridded/test_basin_series.py::test_aorc_record_converts_units_and_aggregates_days`, `test_a_gap_in_one_subbasin_leaves_the_other_valid`, `test_aorc_record_adds_per_subbasin_series_with_their_own_validity`, `test_end_to_end_one_knn_chain_gathers_hourly_rain_daily_temperature_and_inflow` |
| Aggregation against RMC.Numerics | `tests/records/test_series.py::test_aggregation_matches_numerics_convert_time_interval_bit_for_bit`, `test_daily_aggregation_sums_depths_and_averages_temperature_exactly`, `test_antecedent_total_excludes_the_current_step_and_respects_gaps` |
| Units and ticks | `tests/records/test_series.py::test_unit_conversion_is_exact_per_kind`, `test_tick_conversions_are_exact` |
| Alignment | `tests/records/test_align.py` (`test_alignment_intersects_calendars_and_keeps_each_validity`, `test_alignment_guards`, `test_alignment_of_mixed_bases_when_asked_and_name_collisions`) |
| Offline downloads | `tests/records/test_readers.py::test_fetches_build_https_requests_and_write_files_without_network` |

## References

- USGS Water Services (legacy NWIS daily and instantaneous values) and the USGS Water Data OGC API
  (`api.waterdata.usgs.gov`).
- Menne, M. J., et al. (2012). An overview of the Global Historical Climatology Network-Daily database. *Journal
  of Atmospheric and Oceanic Technology*, 29(7), 897-910.
- NOAA Office of Water Prediction, Analysis of Record for Calibration (AORC), version 1.1.

## API

::: stochastics.records
::: stochastics.records.series
::: stochastics.records.aorc
::: stochastics.records.nwis
::: stochastics.records.ghcn
::: stochastics.records.tables
::: stochastics.records.align
