# The Nonparametric SST Report

`stochastics.study.report` draws a storm-transposition study's page from the tables its rainfall steps write. The study's
last step, `report` (`stochastics.study.sst_steps.report`), calls it. The report family needs no runoff engine and no network,
and the same tables always give the same bytes. The table contract is on the reference page
[The Nonparametric SST Report](../reference/sst-report.md); the study file and the run order are in
[Study runs](study-runs.md).

## A study through its page

`python -m stochastics.study.sst_run STUDY.json` runs the study's steps (`stochastics.study.sst_steps.STEPS`): the
rainfall steps, then `report`, which writes `basin_setup.json`, `run_inputs.json` and `report.html` under `out_dir`.
`load_study` reads the study file with `SstStudy.from_file` and reads its `checks` block into the report's thresholds,
so an unknown threshold is refused when the study loads. The command line takes `--dry-run`, `--steps NAME ...`, `--force`
and `--cancel-file`.

```{ .python notest="reads a machine-local study folder" }
from stochastics.study.sst_run import format_seconds, load_study, plan, run_study
from stochastics.study.sst_steps import STEPS

study = load_study("my-basin/study.json")
for outcome in plan(study, STEPS):                 # what a run would do, changing nothing
    print(outcome.name, outcome.state, outcome.reason)

for outcome in run_study(study):                   # the rainfall steps, then the page
    print(outcome.name, outcome.state, format_seconds(outcome.seconds))
```

A run that a gate stops still gets a page. `report` is marked `after_stop`, so it runs after the stop and draws the
early-exit page (`report.early_exit`), which names the gate, its value and the fix.

## Report thresholds

Every graded check of the page grades `pass`, `warn` or `fail` against a (warn, fail) pair of thresholds, or `na` when its
table is missing. A check shown for information only is listed but never graded. `CheckSettings` holds those pairs.
`from_dict` reads a study file's `checks` block and `from_file` reads a JSON file. Both refuse an unknown name and a value
that is not two numbers, and a check refuses limits in the wrong order when it grades:

```{ .python requires="stochastics" }
from dataclasses import asdict

from stochastics.study.report.nonparametric_sst_rules import CheckSettings

defaults = CheckSettings()
print(defaults.frequency_slope_percent, defaults.field_p, defaults.t_cap_years)

strict = CheckSettings.from_dict({"frequency_slope_percent": [3.0, 6.0]})
print(strict.frequency_slope_percent, len(asdict(strict)), "thresholds")

try:
    CheckSettings.from_dict({"slope": [3.0, 6.0]})
except ValueError as error:
    print("refused:", error)
```

When a low value is bad (a p-value, the share inside a range, the return-period cap), the warn limit is the larger
number: `field_p` warns under 0.10 and fails under 0.05.

`checks.verdict` reads the page's banner from its checks:
- red with any failed check;
- amber when a check could not be made (or none was), or with any warning;
- green only when every check was made and passed.

```{ .python requires="stochastics" }
from stochastics.study.report.checks import FAIL, NOT_AVAILABLE, PASS, WARN, Check, verdict


def check(status):
    """A one-off check with a given status."""
    return Check("example", "setup", "Example", status, "", "", "", "")


print(verdict([check(PASS), check(PASS)])[:2])
print(verdict([check(PASS), check(WARN)])[:2])
print(verdict([check(PASS), check(NOT_AVAILABLE)])[:2])
print(verdict([check(FAIL), check(PASS)])[:2])
```

The page primitives (`charts`, `tables`, `checks` and `page`) need only the standard library. Other report programs,
routed reports among them, draw their pages with them too.

## Drawing a page from a folder of tables

`nonparametric_sst.build_report(data_dir, recipe, setup, settings)` returns a complete HTML page. It reads
`basin_setup.json` (or a `BasinSetup` passed in) and the tables in `sst/rainfall/` or `rainfall/` under the folder.
`curves.csv` is the one table it requires: it says which measures exist, and the recipe picks its measure from them. Every
other table is optional; a missing one leaves its section off the page and grades its checks `na`.

The example writes the smallest folder the template reads, a basin-average curve of one measure, and grades it:

```{ .python requires="stochastics" }
import json
import math
from pathlib import Path

from stochastics.study.report import nonparametric_sst
from stochastics.study.report.checks import summary
from stochastics.study.sst import SstRecipe

folder = Path("example-basin")
(folder / "sst" / "rainfall").mkdir(parents=True, exist_ok=True)
(folder / "basin_setup.json").write_text(json.dumps(
    {"basin": "Example River above the dam", "short_name": "Example River", "record": "AORC",
     "record_period": "1980-2024", "record_years": 45}), "utf-8")
rows = ["variant,law,scale,aep,depth_in"]
rows += [f"aorc-mean-qc,seasonal,BA,{p},{2.0 + 1.2 * math.log(1.0 / p):.4f}"
         for p in (0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.002, 0.001)]
(folder / "sst" / "rainfall" / "curves.csv").write_text("\n".join(rows) + "\n", "utf-8")

data = nonparametric_sst.load(folder, SstRecipe())
print(data.variant, summary(data.checks))
page = nonparametric_sst.build_report(folder, SstRecipe())
Path("report.html").write_text(page, "utf-8")
```

The default recipe's `default` normal grid takes the Atlas 14 measure when the tables hold one and the AORC mean grid
otherwise, so this run reads `aorc-mean-qc`. With only a curve, every check is `na` and the banner reads "Not fully
assessed": a page never counts a check it could not make as passed. A recipe whose measure the tables do not hold is
refused with a `FileNotFoundError` that lists the measures `curves.csv` holds. What a hosting page needs in its head goes
in through `head=`.

## POT storm catalogs

The POT catalog stages and their rules are in `stochastics.study.sst_steps` (`hour_pass`, `pot_score`, `pot_build`,
`pot_ladder`): the selection line, the seasonal weights over the mass above the matched depth, and completeness by depth.
The POT Storm Catalog Report (`report.pot_catalog`, rules in `report.pot_catalog_rules`) draws them from `pot_score`'s
tables. RMC-BestFit's mean residual life and parameter stability are added by a routing model's own reports, since
BestFit is reached only through its runtime.
