# Running studies and building curves from the command line

The `stochastics` command has four groups: `gridded` (the archive data plane), `postprocess` (frequency curves from
routed responses, and comparisons of runs), `study` (a storm-transposition study's rainfall analyses) and `frequency`
(a watershed's precipitation-frequency curve). This page covers `study` and `frequency`; `stochastics COMMAND --help`
lists every option.

## `stochastics study`

A study file names a basin's inputs, its folders and its recipe (see the storm-transposition study guides). The
study runs as an ordered list of steps. Each step is stamped with a digest of its inputs and settings, so a rerun
computes only the steps whose inputs changed.

```text
stochastics study steps
stochastics study plan  duwamish.study.json
stochastics study run   duwamish.study.json
stochastics study run   duwamish.study.json --steps erl tables --force
stochastics study run   duwamish.study.json --cancel-file duwamish.stop
```

- `steps` lists the steps in run order with their stages.
- `plan` prints each step's state in a run (`to run`, `current`, `skipped`, `not chosen`, with the reason) and runs
  nothing.
- `run` runs the steps that are not current and prints each step's state and time. `--steps` chooses steps by name,
  `--force` reruns them even when current, and `--cancel-file` names a file whose appearance stops the run between
  steps.

The command exits 0 when the run finished or the plan was listed, 2 when the study file or a step name is refused or
a step's settings or declared inputs cannot be read (all found by planning, before anything runs), and 3 when the run
was cancelled. A step that fails while it runs is not a refused input: its error is raised (exit status 1), and the
run's receipt records the failure.

## `stochastics frequency`

Each subcommand writes its curve's files into the `--out` directory. Atlas 14 and GHCN-Daily reads go through
`--cache-dir`, and `--offline` reads the cache only.

```text
stochastics frequency atlas14  --boundary basin.geojson --duration 72 --out a14
stochastics frequency atlas14  --boundary basin.geojson --duration 72 --record-length 80 --realizations 1000 --out a14
stochastics frequency dst      --boundary basin.geojson --duration 72 --out dst
stochastics frequency regional --boundary basin.geojson --duration 72 --out regional
stochastics frequency supplied --definition curve.json --duration 24 --units us --basis areal --out supplied
```

- `atlas14`: the areal NOAA Atlas 14 curve, its expected curve and its interval (`stochastics.frequency.atlas14_curve`).
  `--record-length` fixes the effective record length; without it the record length is solved from the Atlas 14
  interval at `--anchor-aep` (0.001). `--realizations` (10,000), `--seed` (12345), `--confidence` (0.9) and `--huc2`
  set the rest. `--method Bootstrap` (with `--estimation-method` and a `--record-length`) gives RRFT's literal Table 9
  estimate, the parametric bootstrap at an effective record length; the default is the linked asymptotic normal with
  Latin hypercube draws (`--draw-design`). It writes the curve model `frequency-curve.json`, the record `atlas14-curve.json`, the
  depth-duration table, the cells, the tabular results, the parameter sets and the chart document.
- `dst`: the same curve at the dam screening tool's fixed profile (`stochastics.frequency.dst_atlas14_curve`). It takes
  no setting, and the record's `dst_profile` section lists the settings used beside the statement of work's Table 9.
- `regional`: the screening regional curve from the nearest GHCN-Daily gauges (`stochastics.frequency.regional_curve`):
  `--count` gauges (20) with `--min-years` complete years (20), `--realizations` (1,000) and `--simulations` (500), the
  `--year` block (`water` or `calendar`). Durations are 24 to 96 hours; a sub-daily duration becomes 24 hours, with a
  notice.
- `supplied`: a user's curve from a JSON definition, a tabular curve or a parametric family with or without
  uncertainty (`stochastics.frequency.supplied.build_supplied_frequency`). It is validated, never fitted, and written as
  `frequency-curve.json`.

The command exits 0 when the curve was written and 2 when an input is refused or a read fails (an Atlas 14 cell
missing from an offline cache, too few qualifying gauges, a definition with unknown fields, or an estimate the curve
model refuses); the message names the problem. An unexpected error, such as an estimate that is not representable, is
raised.
