# HEC-HMS grid, meteorologic, gage and storms files

Four modules write the text files a stochastic HEC-HMS run reads. They are formatting code: every
sampling decision comes from a recipe (`stochastics.recipe`), and no module draws a random number or
reads the clock.

| Module | Writes | Reference behaviour |
|---|---|---|
| `stochastics.exports.hms_grid` | the Grid Manager file (`.grid`) of a catalog; the single-event `.grid` | storm-cloud-plugin `create-grid-file` (d754419), stormhub `create_grid_file.py` (6819c65), HEC-HMS 4.13, hms-mutator `hms/grid.go` (bfd7459) |
| `stochastics.exports.hms_met` | the mutated meteorologic model (`.met`) and control specification (`.control`) | hms-mutator `hms/met.go`, `hms/control.go` (bfd7459), hms-runner `MetFileManager` (6ebfd39) |
| `stochastics.exports.storms_csv` | `storms.csv`, its weights table and its coordinate sidecar | hms-mutator `full-simulation-sst` (bfd7459), hms-runner `SSTTable` (6ebfd39) |
| `stochastics.exports.hms_gage` | the gage file (`.gage`): flow gages of source elements and precipitation gages over HEC-DSS records | HEC-HMS 4.13 (the routing verification project and the Trinity River above Dallas model) |

## The Grid Manager file

`write_grid_file(records, manager_name=..., modified=..., schema=...)` writes one block per
`GridRecord`, in the order given. The schema is a named parameter:

| | `"hms-4.11"` (default) | `"hms-4.13"` |
|---|---|---|
| Source | storm-cloud-plugin `build_grid_file`, stormhub `build_lines` | HEC-HMS 4.13 (the Trinity River above Dallas model) |
| Header | `Grid Manager:`, `Version: 4.11`, `Filepath Separator:` | the manager name repeated on an indented line, `Version: 4.13` |
| DSS source | `Variant` block with `DSS File Name` and `DSS Pathname` (seven-space indent), `Reference Height Units`, `Reference Height`, `Use Lookup Table` | `Filename` and `Pathname` |
| Storm centre | after `Use Lookup Table`, Python's shortest round-trip text | after the modified time, Java `Double.toString` text |
| Block end | `End:` then a blank line, after every block | `End: ` (trailing space); blocks joined by one blank line; no line break at the end |
| Line ending | LF | CRLF |

Dates are `d MMMM yyyy` in English and times `HH:mm:ss`, from the `modified` datetime the caller
passes (or a record's own `last_modified`). The `"hms-4.13"` schema is verified against the one
precipitation grid of the Trinity model; HEC-HMS 4.13 may write further keys for temperature grids,
which no reference file shows.

`storm_center_from_lonlat(longitude, latitude, unit=...)` projects a storm centre with pyproj, as
storm-cloud-plugin does; `unit` is required. `unit="us-survey-foot"` uses storm-cloud-plugin's Albers WKT
(NAD83, standard parallels 29.5 and 45.5, origin 23 N 96 W, US survey feet), byte for byte;
`unit="metre"` uses stormhub's `SHG_WKT`, the projection of the SHG grids written into HEC-DSS
(contracts Section 11.1).

### Which unit HEC-HMS expects

HEC-HMS transposes a gridded storm by the difference between the meteorologic model's storm centre
and the grid's storm centre, so both must be in one coordinate system: the model's. The sources differ by
model:

- storm-cloud-plugin (`create_grid_file.py`, `_ALBERS_CRS_WKT`) and stormhub
  (`met/dss_utils/create_grid_file.py`) write `.grid` storm centres in US survey feet;
- the same tools write the DSS grids in metres (stormhub `met/consts.py`, `SHG_WKT`, `UNIT["Meter",1.0]`;
  contracts Section 11.1 cell size 4000);
- hms-mutator's own example meteorologic model (comment at the end of `hms/met.go`) has a storm centre of
  `361986`, `2016990` for a Kanawha storm, which is consistent with metres.

The writers therefore take the unit as a required argument, with no default, and record it in the `storms.csv`
sidecar.

A live hms-runner run of the Duwamish model (HEC-HMS 4.13-beta.6, the tar's own 7 December 2015 storm at three
placements) settled the convention for a model in metres:

- HEC-HMS reads the storm-centre keys as hms-runner rewrites them, with the spaces stripped.
- The centres are in metres.
- The storm moves by the `storms.csv` `(x, y)` minus the grid's storm centre, `+x` east and `+y` north.
- For every sub-basin of every event, HEC-HMS's `PRECIP-INC` total equalled the independently computed depth of
  the moved storm to 1e-14 in. With the shift's sign reversed it missed by 2.6 to 3.2 in.

### The single-event grid

`write_event_grid(text, event_number=... | event_name=...)` reduces a catalog `.grid` to the grid of one
event, as hms-mutator's `GridFile.ToBytes` does after `UpdateDSSFile("Storm")`: the lines that belong to
no precipitation or temperature grid (blank lines dropped, a blank line after each `End:`), the selected
precipitation grid with `DSS File Name: data/Storm.dss`, then its temperature grid with the same DSS
file; CRLF throughout. `read_grid_events` lists the precipitation grids that carry a storm centre, in the
order hms-mutator's `SelectEventByIndex` numbers them from 1, with the start of the first record
(`DDMMMYYYY:HHMM`, an hour of `2400` read as `2359` as hms-mutator reads it).

hms-mutator strips its keys with Go's `strings.TrimLeft`, which removes a set of characters rather than
a prefix. The grid type `Temperature` then reads as `mperature`, so hms-mutator never recognizes a
temperature grid and copies every temperature grid of the catalog, unrenamed, among the other lines; a
grid named `dec_2013 storm` reads as `ec_2013 storm`. These writers strip the prefixes instead. On a
catalog without temperature grids the output is hms-mutator's byte for byte; with temperature grids it is
hms-mutator's with `TrimLeft` replaced by `TrimPrefix`. The temperature grid moves with the
precipitation: the same storm and placement give one field.

## The meteorologic model and control specification

`rewrite_met` changes these keys and keeps every other byte of the source, including its line endings:

| Block | Key | Value |
|---|---|---|
| `Precip Method Parameters` | `Precip Grid Name` | the storm's grid name; rewritten, never added |
| | `Storm Center X-coordinate`, `Storm Center Y-coordinate` | Go `%f`: six decimals; added before `End:` when absent |
| | `Time Shift` | whole minutes; added only with `SPECIFIED` |
| | `Time Shift Method` | `NORMALIZE` or `SPECIFIED`; added when absent |
| `Air Temperature Method Parameters` | `Temperature Grid Name` | the precipitation grid name (or `temperature_grid_name`); never added |
| | `Time Shift`, `Time Shift Method` | the precipitation's, by default (`shift_temperature=False` leaves them) |

`time_shift_minutes(control_start, grid_start)` is hms-mutator's
`math.Round(-(control_start - grid_start).Minutes())`, rounded half away from zero; a negative shift
moves the storm later. `read_control_start` reads `Start Date` and `Start Time` (`24:00` is midnight
ending that day) and `rewrite_control` writes a new start (and optionally end) as hms-mutator's
`AddHoursToStart` does: `d MMMM yyyy` and `HH:mm`, midnight as `00:00`.

hms-mutator rebuilds the whole file instead of editing it. The differences, none of which carry meaning
for HEC-HMS:

- it splits a `.met` on CRLF only, so an LF file becomes one line; here LF input stays LF;
- it writes the lines outside the precipitation and temperature blocks first, so a block that followed the
  precipitation block (evapotranspiration, for example) moves in front of it, and a blank line is added
  before the precipitation block;
- it drops a temperature block of two lines or fewer and never edits the temperature block;
- its control writer adds a line break after the last line.

hms-runner (6ebfd39, `MetFileManager.write`) rewrites the storm-centre lines differently: it splits the
line on spaces and joins the parts without them, writing `     StormCenterX-coordinate:361986.0`. Whether
HEC-HMS reads that key is unknown; these writers keep hms-mutator's spelling.

## storms.csv

`storms_rows_from_recipe` builds one `StormsRow` per routed recipe row (status 0), in `event_index`
order; `format_storms_csv`, `format_weights_csv` and `write_storms_csv` write them.

| Column | Value |
|---|---|
| `event_number` | `event_index + event_number_offset` (1 by default) |
| `storm_path` | the storm's DSS file name with `.dss`, by `storm_index`, supplied by the caller (`hms_grid.storm_file_name` names it as storm-cloud-plugin: `<YYYYMMDD>_<D>hr_st<k>_r<rank>.dss`) |
| `x`, `y` | the storm centre (see below), Go `%v` text |
| `storm_type` | the caller's storm type, or the third `_` field of `storm_path` |
| `storm_date` | `YYYYMMDD` of the event window start (`event_start`) |
| `basin_path` | a template with `storm_date`, `event_number`, `storm_index` and `realization`, or one path per row |

The file is hms-mutator's byte for byte: the header, each row preceded by LF, no quoting and no final
line break. Go's `%v` writes a double as its shortest round-trip digits, switching to `d.ddde+XX` when
the decimal exponent is below -4 or at least 6 (`2016990` is written `2.01699e+06`); `go_float_text`
reproduces it.

hms-runner 6ebfd39 keeps a row only when it splits into exactly seven fields (`model/SSTTable.java`
line 19) and leaves a null event otherwise, which fails when the event is read
(`ComputeSimulationAllPlacementsAction.java` line 154), so `storms.csv` holds those seven columns only.
hms-runner never reads `storm_type` or `storm_date`.

The event weight and intensity multiplier go to a weights table beside it, `<stem>.weights.csv`, written by
default (`write_weights_table=True`), in the same layout (LF, no quoting, no final line break, Go `%v`
doubles):

| Column | Value |
|---|---|
| `event_number` | the key into `storms.csv` |
| `weight` | the event's weight under the recipe's weight scope |
| `multiplier` | the intensity multiplier (1 for plain transposition) |

For an hms-runner that accepts more fields, `include_weight_columns=True` appends `multiplier` and `weight`
to `storms.csv` itself (nine columns).

The storm centre is measured from the watershed's anchor cell, `watershed_anchor` (the valid-placement
region's `anchor_row, anchor_column`; its flat index is the identity placement), which
`stochastics.geometry.watershed_anchor` returns from the watershed mask alone. A placement moves the
watershed by `placement - anchor` cells over a storm that stays where it fell, while HEC-HMS moves the storm
by the meteorologic centre minus the grid centre. The written centre is therefore the storm's own centre `C`
moved by the inverse, `C + (anchor - placement) * cell` in the grid's coordinates, with
`row, column = divmod(placement_index, grid.columns)` (contracts Section 10), then projected. The identity
placement writes `C` itself, so HEC-HMS does not move the storm. The two rules (`storm_center_rule`) differ
only in `C`:

- `"placement-cell-center"` (default): the centre of the cell of the storm's source placement
  (`source_placements`), which is the `.grid` storm centre the plugin writes;
- `"grid-center-minus-offset"`: a centre supplied per storm (`storm_centers`), for a `.grid` written with
  other storm centres.

`crs_sidecar` describes the coordinates (WKT, linear unit, axis order, rule, source CRS, the event-number
offset, the recipe and catalog fingerprints); `write_storms_csv` writes it as `<stem>.crs.json` beside
the table.

## The gage file

`write_gage_file(records, manager_name=..., modified=...)` writes one block per `GageRecord` in the
layout HEC-HMS 4.13 writes: the manager and gage names repeated on an indented line, `Gage Type`
(`Flow` or `Precipitation`), an optional `Description`, the modified date and time (the record's own
`last_modified`, else `modified`), `Reference Height Units: Feet` and `Reference Height: 32.808`
(HEC-HMS's defaults), `Data Source Type`, `Filename` and `Pathname`, and one `Variant` of
`Start Time`/`End Time` windows (`d MMMM yyyy, HH:mm`). Blocks end with `End: ` and are joined by a
blank line; lines end in CRLF and the last block has no line break.

A flow gage names a record of `stochastics.exports.dss.write_flow_series` (`External DSS` for an
exported file); its window is `flow_series_window` of the series, and a control specification
rewritten with `hms_met.rewrite_control` to the same start and end runs over exactly the written
values. The basin model's source element reads the gage through `Flow Method: GAGE_FLOW` and
`Flow Gage: <name>`; the basin model is the caller's. Temperature gages are not written: no reference
file shows their HEC-HMS 4.13 layout.

## Verification

The tests compare every writer with its reference writer's own output on committed inputs
(`tests/exports/fixtures/hms/`, whose README gives the commits and commands): storm-cloud-plugin's
`build_grid_file` and stormhub's `build_lines` run in `python:3.12-slim`, and hms-mutator's `hms`
package in `golang:1.23-alpine` through a small driver. The `.grid`, the single-event `.grid` and
`storms.csv` match byte for byte; the `.met` and `.control` match on every changed line, and the rest
of the difference is exactly the layout changes listed above. Storm-centre projections agree with the
reference to 1e-6 ft: PROJ 9.5.1 and 9.8.1 differ in the last digits, and so do Linux and Windows under
the same PROJ release, so the byte comparison of the `.grid` uses the reference run's own centres.

::: stochastics.exports
    options:
      members: false

::: stochastics.exports.hms_grid

::: stochastics.exports.hms_met

::: stochastics.exports.hms_gage

::: stochastics.exports.storms_csv
