# Comparing an importance run with its naive run

An importance-sampling design spends its events where the rare outcomes are, so it reaches small AEPs with far
fewer events than naive Monte Carlo. The check that it targets the same law is a comparison with a naive run of that
law: where the naive run has enough events to estimate a node, the two estimates must agree within their Monte Carlo
standard errors. `stochastics.postprocess.compare.compare_curves` makes that comparison, target by target and node by
node, and `write_curve_comparison` records it (contract `stochastics.postprocess.curve-comparison` 1.0,
[Section 53](../contracts.md#53-curve-comparison-stochasticspostprocesscurve-comparison-10)).

The comparison is a report, not a verdict. It never fails a run; it states the differences and their standard
errors, and leaves the judgement to the reader.

## 1. Two runs of one law

The example draws the response of each event from an Exponential(1) law, so the exact AEP at level `x` is
`exp(-x)`. The naive run weights 4,000 equal draws equally. The importance run draws from an Exponential(1/2)
proposal, which puts more of its 4,000 events in the tail, and weights each event by its likelihood ratio:

```python
import numpy as np

from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.compare import compare_curves
from stochastics.postprocess.table import EventTable

levels = np.linspace(0.0, 8.0, 33)
aeps = [0.5, 0.1, 0.01, 0.001]

rng = np.random.default_rng(7)
x = rng.exponential(1.0, 4000)
naive = assemble(EventTable.from_arrays(x, np.full(4000, 1 / 4000), targets=["Dam/Outflow"]),
                 measures.StratifiedAnnual(), aeps=aeps, levels=levels)

rng = np.random.default_rng(8)
y = rng.exponential(2.0, 4000)
ratio = np.exp(-y) / (0.5 * np.exp(-0.5 * y))
importance = assemble(EventTable.from_arrays(y, ratio / 4000, targets=["Dam/Outflow"]),
                      measures.StratifiedAnnual(weighted_errors=True), aeps=aeps, levels=levels)

comparison = compare_curves(importance, naive)
summary = comparison.summary()["Dam/Outflow"]
print(summary["supported_nodes"], round(summary["supported_aep_min"], 4), round(summary["max_abs_z"], 2))
```

```text
28 0.001 2.17
```

Both runs are assembled on the same level grid, so each node is read exactly; a run on another grid is
interpolated (log AEP, linear in level) and the row is flagged. The candidate (first argument) is the run under test;
the reference (second) is the naive run. Either may be an assembly, a results 1.3 table or a `.curves.parquet`
file.

## 2. What each row says

Every target has two blocks of rows. On the `aep-at-level` rows (`x` is the level) the values are the two runs'
AEPs and their recorded Monte Carlo standard errors; on the `level-at-aep` rows (`x` is the AEP) they are the two
runs' levels:

| Column | Meaning |
|---|---|
| `candidate`, `reference` | the two runs' values at the node |
| `difference` | candidate minus reference |
| `candidate_se`, `reference_se` | the runs' standard errors at the node |
| `difference_se` | `sqrt(candidate_se**2 + reference_se**2)`: the runs are independent |
| `z` | `difference / difference_se` at a supported node; NaN elsewhere |
| `supported` | the reference's AEP is positive, its relative standard error is at most `max_reference_relative_se` (0.5 by default), and the candidate's value is finite |
| `flags` | 1 interpolated, 2 outside the candidate's grid or reach, 4 delta-method errors, 8 outside the reference's grid or reach |

A level row at an AEP a run's curve never reaches (as at AEP 0.5 for an annual curve with a low storm rate) holds
no estimate of that run: the assembler clamps such a level to the sample's end and flags it below support or at the
ceiling. The comparison reads those flags, writes NaN there, flags the row 2 or 8, and never supports it. A level the
run does estimate but whose AEP error falls off its level grid keeps its value with a NaN standard error, unsupported.

The level rows' standard errors come from the delta method, `SE_level = SE_AEP / |dAEP/dlevel|`, with the slope taken
from each run's own level-at-AEP curve in log AEP. They are approximate where a curve is flat; the AEP rows are the
primary comparison.

A node the naive run does not support is kept, with a NaN `z`: past the naive run's last few events its estimate
says little, and that is exactly where the importance run is meant to work. `summary()` reports, per target, the
supported nodes and the AEP range they span; then, over the supported nodes with a finite `z` (a node where both
standard errors are 0, such as AEP 1 at the lowest level, has none), the largest `|z|`, the root-mean-square `z` and
the share with `|z|` at most `z_limit` (3 by default). Neighbouring nodes share events, so their `z` values are
correlated; read the share as a description, not as a test at a stated level.

```python
supported = np.asarray(comparison.table["supported"].to_pylist())
z = np.asarray(comparison.table["z"].to_pylist())
print(int(supported.sum()), bool(np.all(np.abs(z[supported]) < 3)))
```

```text
31 True
```

The 31 supported rows are the 28 AEP-axis nodes and three of the four level rows: at AEP 0.001 only about four of the naive run's
4,000 events lie in the tail, which leaves its relative standard error above 0.5.

## 3. Files and the command line

```python
import tempfile
from pathlib import Path

from stochastics.postprocess.compare import read_curve_comparison, write_curve_comparison

with tempfile.TemporaryDirectory() as folder:
    parquet, csv = write_curve_comparison(Path(folder) / "duwamish-v1", comparison)
    back = read_curve_comparison(parquet)
print(parquet.name, back.metadata["contract"], back.metadata["version"])
```

```text
duwamish-v1.comparison.parquet stochastics.postprocess.curve-comparison 1.0
```

Two writes of one comparison are byte-identical. The same comparison runs from the command line on two curves
artifacts (from `stochastics postprocess assemble`, or a plugin's frequency assembly):

```text
stochastics postprocess compare --candidate importance.curves.parquet --reference naive.curves.parquet --out cmp
```

It prints each target's summary and writes `cmp.comparison.parquet` and its CSV twin. `--target` (repeatable) picks
targets, and `--max-reference-relative-se` and `--z-limit` set the two thresholds. It exits 0 whatever the
differences are, and 2 when it refuses the inputs or cannot write the output.

## 4. What is refused

- A FullUncertainty curve: its rows summarize realizations and carry no Monte Carlo standard error. Compare
  single-pass runs.
- Runs that record different unit systems (`unit_system` in their metadata).
- A requested target that either run lacks, or two runs with no target in common.
- A level grid that is not finite and strictly ascending, and settings that are not finite and positive.

The comparison does not check that the two runs follow the same law: a naive and an importance run are different
recipes, so their recipe fingerprints differ by design. Both runs' fingerprints, measures and modes are kept in the
metadata (keys prefixed `candidate_` and `reference_`), so the reader can confirm which runs were compared.
