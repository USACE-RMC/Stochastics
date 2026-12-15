# Real records and contract qualification

The offline qualification inputs in `tests/fixtures/records/real/` are original responses downloaded
from USGS and NOAA, not the hand-constructed examples in the parent fixture directory.
`provenance.json` records each exact source URL, UTC acquisition time, byte count and SHA-256.
Do not replace these files when the providers revise their records; acquire a new named snapshot.
The full NOAA station file is retained even though the checks read only February 2020.

`tests/fixtures/records/provider-snapshot/` adds unchanged responses acquired on
2026-10-28: five daily values from the current USGS OGC v1 endpoint for the same
station/date window, and NOAA's `2015.zarr/TMP_2maboveground/28.12.12` object.
Its separate manifest preserves URLs, acquisition times, lengths and hashes.
`tests/records/test_provider_snapshot.py` verifies the current endpoint's literal
observations and calendar, an explicitly derived missing-day refusal, and the
original temperature chunk's signed-count layout, Kelvin scale and bounded
assembly. The temperature metadata is the unchanged NOAA metadata retained in
`tests/fixtures/aorc/bounded-2015/`. These are provider/format checks; their short
windows do not establish annual completeness or climatological applicability.

USGS station 08057000 supplies five daily discharge observations spanning 29 February 2020 and
instantaneous observations on 8 March 2020. NOAA station USW00003927 supplies precipitation and
temperature. These stations are used to verify transport and calendar semantics; their combination
is not a calibrated watershed, a spatial precipitation field or a validated rainfall/runoff model.

## Run the checks

Install the package's `test` extra, which pins the independent reader to DuckDB 1.4.4, then run:

```text
python -m pytest tests/records tests/contracts tests/recipe tests/responses tests/test_results.py -q -rs
```

`tests/records/test_real_records.py` checks original-byte hashes, literal provider values, leap-day
retention, unit conversion, immutable arrays, CSV gaps and explicit multi-source alignment.
`tests/contracts/test_real_interchange.py` shows the complete public-API workflow: prepare the real
NOAA daily depths, write/read standalone forcing units, summary, patterns and random slots, generate
a recipe, round-trip its Parquet directory, round-trip observation-valued response rows and join by
event identity. DuckDB independently reads the Parquet columns and standalone tables. It does not
use the production PyArrow reader. The test-only unit geometry and uniform frequency curve are
synthetic; the response values are observed USGS discharge transported as test rows, not routed
outputs from the rainfall recipe. The analytic uniform quantiles verify scaling mechanics only.

The existing recipe, standalone-contract and response suites cover corruption and missing members,
major-version refusals, canonical content identity, deterministic rewrite, seed-slot binding, strict
joins, duplicate responses, failed/skipped events and legacy adapters. Mode 2 tests include the three
knowledge modes; SST tests cover fixed-quota, IID, parent and annual designs and refusal of fixed-quota
weights as IID Poisson input. Native captures establish parity with the pinned producer, whose
Numerics backend is shared. They do not supply independent real-basin scientific validation.

## Calendar, units and refusal rules

Daily USGS and NOAA dates remain local calendar dates. There is no browser-local timezone conversion.
Instantaneous NWIS offsets or RDB timezone codes are converted to UTC before hourly binning; the
spring daylight-saving day in the retained data is 23 consecutive UTC hours. Each bin is the mean
of its valid readings. Duplicate instants, including different offset spellings of the same UTC
instant, are refused before averaging and cannot satisfy `min_readings` twice. RDB inputs must name
one site/agency pair. Missing dates and rejected quality flags remain gaps. Nonfinite time steps
raise `ValueError` naming `step_hours` before integer tick conversion.

NOAA PRCP uses tenths of millimetres; TMIN/TMAX use tenths of degrees Celsius, following the
[GHCN-Daily format](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt). USGS discharge is cfs;
the SI check uses the exact definition 1 cubic foot = 0.028316846592 cubic metres with a 5e-16 relative
tolerance for floating-point reduction order. No hydrologic tolerance is introduced. Aligning records
requires equal steps/phases and rejects mixed UTC/local bases by default. An explicit override does
not shift either calendar and does not prove their observation intervals coincide.

See [record workflows](chain-records.md), [record API](../reference/records.md),
[interchange guide](contracts.md), [rainfall recipes](rainfall-recipes.md),
[SST events](sst-events.md), [postprocessing](postprocess.md) and the normative
[contracts](../contracts.md) for the complete APIs and supported limits.

## Scope of the evidence

The retained records support parsing and contract transport. Artificial corruption/duplicate/gap tests
are explicitly derived cases and never replace original bytes. They do not demonstrate precipitation
spatial representativeness, hydrologic applicability, an ERL estimator, calibrated uncertainty coverage,
paid cloud scale, or publication. Test durations measure the named small workloads; no production
throughput or memory-service-level guarantee follows. Package installation and the Windows/Linux
runs are recorded separately in the closeout receipts at their tested source snapshots.
