# Sampling diagnostics

An importance-sampled or stratified run is only as good as its weights. A frequency curve and its standard error can
look healthy while a few events carry most of the weight in one cell or stratum. The sampling-diagnostics product
(`stochastics.sampling-diagnostics` 1.0, [data contracts](../contracts.md) Section 44) reports the weight health of a
single pass, row by row, beside the frequency-curve results it describes and never inside them. The code is
`stochastics.postprocess.diagnostics` (`sampling_diagnostics`, `write_sampling_diagnostics`,
`read_sampling_diagnostics`) over `stochastics.sampling.cells.cell_diagnostics` and `stratum_diagnostics`.

## 1 Mathematical formulation

### Notation

| Symbol | Meaning |
|---|---|
| $`R`$ | the events of a row (a cell, a cell and stratum, a magnitude bin, or the run) |
| $`n = \lvert R \rvert`$ | the row's event count |
| $`w_e`$ | an event's relative weight, as the measure reads it |
| $`\mathrm{ESS}`$ | the Kish effective sample size |
| $`\hat P`$, $`\mathrm{SE}`$ | an annual exceedance estimate and its standard error |

### Row statistics

For the events $`R`$ of a row,

```math
W = \sum_{e \in R} w_e, \qquad
\mathrm{ESS} = \frac{W^2}{\sum_{e \in R} w_e^2}, \qquad
\rho = \frac{\mathrm{ESS}}{n}, \qquad
s_{\max} = \frac{\max_{e \in R} w_e}{W}. \qquad (1)
```

The Kish size [1] is the number of equally weighted events the row's weights are worth: $`n`$ for equal weights, 1 when
one weight carries everything. It is invariant to a common scale of the weights, so relative weights suffice. $`\rho`$
is its share of the events and $`s_{\max}`$ the largest single share.

### Warning bits

| Bit | Name | Condition | Meaning |
|---|---|---|---|
| 1 | degenerate | $`\rho \lt 0.05`$ | fewer than one event in twenty counts: the proposal is far from the target law in this row |
| 2 | dominant | $`s_{\max} \gt \max(0.1,\; 2/n)`$ | one event carries more than 10 % of the weight and more than twice an equal share |
| 4 | empty | $`n = 0`$ or $`W \le 0`$ | the row has no events, or no positive weight |

The dominance threshold $`2/n`$ keeps small rows from being flagged for ordinary sampling noise: with fewer than 20
events twice an equal share exceeds 0.1, so the bound is twice that share. A row may carry several bits.

### What to do about a warning

- **Degenerate.** The estimate in that row rests on a handful of events. Increase the row's events (a larger
  allocation to the cell or stratum), move the proposal toward the target law (a larger defensive share, a smaller
  depth exponent or tilt), or read the row's level with the self-normalized and ordinary estimators side by side; a
  gap of several standard errors confirms the problem.
- **Dominant.** A single event decides the row. Its ratio is large because the proposal under-samples the region it
  came from; a defensive share bounds such ratios. Check that the proposal covers the target law everywhere the
  response is non-zero.
- **Empty.** A declared magnitude bin or a cell without events or positive weight. The cell estimator already refuses
  a positive-mass cell without events and a positive-mass stratum with fewer than two; an empty bin of the stratified
  measure carries mass that no event represents. Give it events.

No bit means only that the weights are balanced. It does not mean the budget is large enough at a rare level; that
is the standard error's and the plug-in flag's role.

### Simulation effective years

The results beside the product carry, on their `aep-at-level` rows, the simulation effective years

```math
n_{\text{eff}}(x) = \frac{\hat P(x)\,\big(1 - \hat P(x)\big)}{\mathrm{SE}(x)^2}, \qquad (2)
```

(`ess_annual`), the number of independent plain Monte Carlo years whose binomial error equals the estimate's. It is
written for the [water-year cell measure](water-year-cells.md) and for the stratified measure read without an
annualizing rate ([magnitude stratification](magnitude-stratification.md#precision-reporting)), where $`\hat P`$ lies
strictly between 0 and 1 and $`\mathrm{SE}`$ is finite and positive; every other row holds NaN with flag bit 128.
$`n_{\text{eff}}`$ measures simulation precision only. It is not catalog information, not an equivalent record length,
and never the sample size of a Beta interval. At rare levels a good design gives $`n_{\text{eff}}`$ far above the event
count, which is the gain over plain sampling.

## 2 Numerical implementation

- **Rows of the water-year cell measure.** One row per pseudo-year cell ($`\text{stratum} = -1`$), each followed by
  one row per stratum present in that cell in ascending order, then the run row ($`\text{cell} = \text{stratum} = -1`$).
  The weights are those `WaterYearCells.inputs` gives the estimator: for a fixed-quota recipe
  $`w = \text{weight} \cdot e^{\ell - \max \ell}`$ under self-normalization, or `raw_weight` under the ordinary
  normalization; for an `iid-event` recipe re-laid over cells, one stratum with $`w = e^{\ell}`$ (shifted by $`\max \ell`$
  under self-normalization).
- **Rows of the stratified measure.** The fixed-quota magnitude designs (the rainfall- and volume-frequency recipes)
  lay no cells, so `cell` is $`-1`$ on every row: one row per magnitude bin $`0 \dots K - 1`$ (a declared bin without
  events is a row with $`n = 0`$ and bit 4), then the run row. The weights are
  $`\text{weight} \cdot e^{\ell - \max \ell}`$. Inside a bin the Kish size measures how unequal the within-bin weights
  are; on the run row it measures how far the allocation departs from proportional sampling.
- **Events read.** Only events that enter at least one target are counted (an event whose channel is none on every
  target carries no weight).
- **Degenerate values.** A row with $`W \le 0`$ has $`\mathrm{ESS} = 0`$ and $`s_{\max} = \mathrm{NaN}`$; a row with no
  events has $`\rho = \mathrm{NaN}`$.
- **Refusals.** A table of more than one realization; under the cell measure an event outside every pseudo-year;
  under the stratified measure an event without a stratum; a measure other than these two (`TypeError`); weights that
  are not finite and non-negative; a stratum at or above a declared `stratum_count`.
- **File.** `<stem>.sampling-diagnostics.parquet`, Parquet 2.6, zstd, no dictionary encoding, columns `cell`,
  `stratum`, `events`, `warning` (int64) and `weight_sum`, `ess`, `ess_ratio`, `max_weight_share` (float64). The
  schema metadata key `stochastics.sampling-diagnostics` holds a sorted JSON document with `contract`, `version`,
  `measure`, `pseudo_years` (0 for the stratified measure) and three join keys, each a 64-character lower-case
  hexadecimal SHA-256: `results_sha256` (the results file), `events_sha256` (the event table) and
  `recipe_fingerprint`. Two writes of the same diagnostics are byte for byte identical. The reader accepts major
  version 1.
- **Performance.** One pass over the events per row family; the product is small (one row per cell and stratum).

## 3 Parameters

| Symbol | Meaning | Valid range | US customary | SI | Argument |
|---|---|---|---|---|---|
| | the event table of one pass | single realization | — | — | `table` |
| | the measure the curves used | `WaterYearCells` or `StratifiedAnnual` | — | — | `measure` |
| $`w_e`$ | relative weights (direct use) | finite, non-negative | — | — | `weights` |
| | cell of each event (direct use) | non-negative integers | — | — | `cells` |
| | stratum of each event | non-negative integers | — | — | `strata` |
| $`K`$ | declared strata (stratified rows) | integer $`\ge`$ the largest stratum + 1 | — | — | `stratum_count` |
| | output stem | a path | — | — | `stem` |
| | join keys | 64-character lower-case hexadecimal | — | — | `results_sha256`, `events_sha256`, `recipe_fingerprint` |
| 0.05 | degenerate ratio threshold | fixed | — | — | (constant) |
| 0.1 | dominant share threshold | fixed | — | — | (constant) |

Every quantity of the product is dimensionless: counts, weight sums of probability mass or ratio, and shares. The
product carries no response values, so it reads the same in both unit systems.

## 4 Assumptions and limitations

- The diagnostics describe the simulation's weights only; they carry no catalog information and no equivalent record
  length.
- They are level-free: a row can be balanced overall while the few events above a rare level are not. The per-level
  Kish size of the exceeding events is `ess_event` in the results.
- Under the ordinary normalization the weights of different strata are exact ratios to different stratum laws, so the
  whole-cell and run rows pool weights of different meaning; read the stratum rows.
- The thresholds are fixed screening values, not statistical tests.

## 5 Validation

| Evidence | Kind | Where |
|---|---|---|
| A balanced cell (ESS 4) and a dominated cell (ESS $`103^2/10003`$, rel. $`10^{-14}`$) with bit 2 and a run row; a degenerate cell (one weight $`10^6`$ among 100) with bit 1 | closed form | `tests/sampling/test_cells.py` |
| Hand-computed bins: Kish sizes 3, 4 and 6.25, ratios 0.75, 1 and 0.78125, largest shares 0.5, 0.25 and 0.3 (rel. $`10^{-12}`$), bit 2 on the run row only; an empty declared bin with bit 4; refusal of a stratum beyond `stratum_count` | closed form | `tests/postprocess/test_postprocess_stratified_precision.py` |
| The stratified product's metadata (`stratified-annual`, `pseudo_years` 0) and run-row Kish size; refusals of ensembles and unassigned events; a rainfall-frequency recipe's bins and event count, and its `ess_annual` equal to (2) (rel. $`10^{-15}`$), NaN off the interior | closed form, regression | `tests/postprocess/test_postprocess_stratified_precision.py` |
| The cell product: 6 cell rows, 12 cell-and-stratum rows and one run row, the contract and join keys recorded, two writes byte for byte identical; `ess_annual` written without bit 128 where computed | regression | `tests/postprocess/test_postprocess_cells.py` |

## 6 References

1. L. Kish, *Survey Sampling*. New York, NY, USA: Wiley, 1965.
2. A. B. Owen, *Monte Carlo Theory, Methods and Examples*, 2013 (the effective sample size of importance sampling).
