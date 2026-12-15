# HEC-HMS text-format fixtures

The tests in `tests/exports/test_hms_grid.py`, `test_hms_met.py` and `test_storms_csv.py` compare the
writers of `stochastics.exports` with the output of the reference writers themselves. Every file here is
compared byte for byte, so `.gitattributes` keeps the CRLF and LF line endings as they are.

## Inputs (`source/`)

| File | Origin |
|---|---|
| `grid-entries.json` | written for these tests: storm-cloud-plugin `build_grid_file` entries (six grids, one without a storm centre) |
| `stormhub-dss-metadata.json` | written for these tests: stormhub `create_grid_file.py` metadata (three storms, out of rank order) |
| `SST.met` | written for these tests from the example at the end of hms-mutator `hms/met.go`, with `Time Shift Method: NORMALIZE` (hms-mutator refuses a model without it); CRLF |
| `Trinity_River_Abv_Dallas.grid`, `CWMS_Grid_Rain.met`, `2007_Mar_Jul.control` | copied byte for byte from the Trinity River above Dallas HEC-HMS 4.13 model of the reference repository (`HEC-HMS Models/Trinity River Abv Dallas/`) |
| `catalog-precipitation-only.grid` | written with `stochastics.exports.hms_grid.write_grid_file` (CRLF): two precipitation grids, the second ending its first record at `2400` |
| `hms-mutator-job.json`, `hms-mutator-job-precipitation-only.json` | the driver jobs: event selection, storm centre, control shift, storms rows and a corpus of doubles (as hexadecimal floats) |

## References (`reference/`) and how they were made

**storm-cloud-plugin d754419** (with stormhub 6819c65 under `lib/stormhub`):
`storm-cloud-catalog.grid`, `stormhub-T_Transpose.grid`, `reference-run.json`.

```
docker run --rm -v <this dir>/drivers:/driver:ro -v <this dir>/source:/fixtures/source:ro \
  -v <storm-cloud-plugin checkout>:/ref/storm-cloud-plugin:ro -v <out>:/out python:3.12-slim \
  sh -c "pip install pyproj==3.7.1 && python /driver/run_reference.py /fixtures/source /out"
```

`drivers/run_reference.py` imports `build_grid_file` and `_ALBERS_CRS_WKT` from the checkout's
`src/actions/create_grid_file.py` and loads stormhub's `met/dss_utils/create_grid_file.py` by path with its
logging module stubbed (it only configures logging). `reference-run.json` records Python 3.12.15,
pyproj 3.7.1 and PROJ 9.5.1, and the projected storm centres as hexadecimal floats. The same run under
pyproj 3.8.0 (PROJ 9.8.1) changes the last digits of some centres (`3640534.9280850254` becomes
`3640534.9280850207`), and Windows under PROJ 9.8.1 differs from Linux by one unit in the last place on
another, so the `.grid` byte comparison uses the recorded centres and the projection is compared to 1e-6 ft.

**hms-mutator bfd7459**: every `hms-mutator-*` file.

```
cp <hms-mutator checkout>/hms/{met,control,grid}.go drivers/go/hms/     # in a scratch copy of drivers/go
docker run --rm -v <scratch copy>:/driver:ro -v <this dir>:/fixtures:ro -v <out>:/out \
  -e GOFLAGS=-buildvcs=false -e GOCACHE=/tmp/gocache golang:1.23-alpine \
  sh -c "cd /driver && go run . /fixtures /out hms-mutator-job.json"
```

The driver (`drivers/go/main.go`, run with Go 1.23.12) calls the unchanged `hms` package as
`actions/single_stochastic_transposition.go` and `transposition/compute.go` do: `ReadGrid`,
`SelectEventByIndex`, `UpdateDSSFile("Storm")`, `ToBytes`; `ReadMet`, `UpdateStormName`,
`UpdateStormCenter` with `%f`, `ReadControl`, `AddHoursToStart`, `ToBytes`, `UpdatePrecipTimeShift`,
`WriteBytes`. The storms table and the `%v`/`%f` corpus use the formatting statements of
`writeResultsToCSV` (`actions/full_simulation_sst.go`) copied into the driver, because the `actions`
package links GDAL and the cloud-compute SDK.

| Reference | Job | Driver |
|---|---|---|
| `hms-mutator-event.grid`, `hms-mutator-SST.met`, `hms-mutator-event.control`, `hms-mutator-storms.csv`, `hms-mutator-run.json` | `hms-mutator-job.json` | unchanged |
| `hms-mutator-precipitation-only-*` | `hms-mutator-job-precipitation-only.json` | unchanged |
| `hms-mutator-prefix-trim-event.grid` | `hms-mutator-job.json` | `hms/grid.go` with every `strings.TrimLeft(` replaced by `strings.TrimPrefix(` |

hms-mutator's `strings.TrimLeft` removes a set of characters, so it reads the grid type `Temperature` as
`mperature` and never recognizes a temperature grid. The writers strip prefixes instead; the prefix-trim
reference is hms-mutator with that one change, and the precipitation-only reference shows the two agree
when no temperature grid is present.

## HEC-HMS model files copied verbatim (`source/`)

| File | Source | Used by |
|---|---|---|
| `duwamish_SST_normalized.met` | `production/hydrology/duwamish/SST_normalized.met` of the Duwamish HEC-HMS 4.12 model (`Duwamish_Hydrology.tar`, SHA-256 of the copy `c140d745cbf98656af474b024d8d45a4fa0c6ae3ce63a5839586d9a3b2076b00`), CRLF | `test_hms_storm_grids.py`: the `Bias Grid Name` key and a metre storm centre |
| `hms413-routing-verification-Met_2.met` | `HEC-HMS Models/HMS Verification/Routing_Verification/Met_2.met` of the reference repository (`450733d15`), written by HEC-HMS 4.13, CRLF | `test_hms_hyetograph.py`: the Specified Hyetograph (`Specified Average`) layout |
