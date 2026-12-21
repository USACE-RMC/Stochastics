# Frequency curves from routed responses

The post-processor (`stochastics.postprocess`) turns the weighted per-event responses of any model into annual
frequency curves. A model routes the events of a recipe and returns one response per (event, recording
target); the post-processor joins the two on the positional `event_index`, assembles every target under a
sampling measure (`measures.from_weight_scope` returns the one the recipe's weight scope selects), attaches an
uncertainty product if asked, and writes the frequency-curve results contract 1.3. This guide walks through each step on small worked examples; the
[reference](../reference/postprocess.md) documents every call and [Determinism](../determinism.md) the
reduction orders.

## 1. The event table

With a recipe and its responses on disk, one call joins them and refuses a pair that does not belong together
(codes `recipe-mismatch` for another recipe's fingerprint, `target-unknown`, `event-unknown`,
`realization-mismatch`, `status-conflict`, `duplicate-response`, and `response-missing` for an absent routed
response when `require_complete=True`):

```text
from stochastics.recipe.parquet import read_recipe
from stochastics.responses.parquet import read_responses
from stochastics.postprocess.table import EventTable

table = EventTable.from_recipe(read_recipe("run/recipe"), read_responses("run/responses.parquet"))
```

The examples below build tables from plain arrays instead, which is also how a model that writes no recipe is
read. Each cell carries the channel through which it enters the survival kernel: routed, missing, skipped as
non-exceeding mass (the rainfall and volume designs' frequent-event skip), skipped as a non-exceeding sampled
draw that keeps its stratum (the storm-transposition minimum depth), or zero mass:

| Channel | Recipe `status` | Response | Enters the kernel as |
|---|---|---|---|
| `CHANNEL_ROUTED` (0) | 0 route | routed, finite value | the value with its weight and stratum |
| `CHANNEL_MISSING` (1) | 0 route | failed, NaN, or no row | handled by the missing-event policy |
| `CHANNEL_SKIPPED_MASS` (2) | 1 | not routed or no row | non-exceeding mass outside every stratum |
| `CHANNEL_SKIPPED_DRAW` (3) | 2 | not routed or no row | a non-exceeding event that keeps its stratum |
| `CHANNEL_NONE` (4) | 3 | not routed or no row | nothing (zero mass) |

### Choosing the measure and the grids

| Recipe weight scope | `from_weight_scope` returns | Reads |
|---|---|---|
| `fixed-quota-event` | `StratifiedAnnual` | the stratified total-probability survival; with an annualizing rate, `AEP = 1 - exp(-lambda s)` |
| `iid-event` | `PoissonEvents` | the importance-weighted fraction of synthetic years whose maximum exceeds the level |
| `fixed-quota-annual` | `StratifiedAnnual` | annual stratum contributions with the identity link |
| `annual-maximum`, `nominal-year` | `AnnualMaximum` | weighted plotting positions of the years' maxima (Weibull by default; `positions="hazen"` or `"gringorten"`) |

Inspect the joined table's scope and the recipe layout. A one-stratum, unit-weight SST recipe
can be assigned to actual years by `lay_poisson_years` or `lay_years`. It retains its forcing scope
on disk. The joined table uses `nominal-year` and the layout's rate, including for earlier files
carrying a different catalog rate. Automatic assembly reads one maximum per realized year,
including years with no storms. For `lay_cells` use `WaterYearCells` or CLI `--measure auto`.

`EnumeratedPairs` (the exact Poisson composition over enumerated storm-placement pairs) is chosen explicitly.
Without `levels`, `assemble` builds a 100-node level grid over the observed range of each target (the drivers'
`Stratify` bin midpoints); without `aeps`, a 100-node grid from 0.99 to 1e-8 uniform in the standard-normal
variate, or, for a stratified or enumerated measure on a table with an annualizing rate, the storm-transposition
annual grid from 1e-4 to 0.5. `missing_event_policy` is `"renormalize_within_bin"` (the default: a missing
event's mass is shared among its stratum's routed events; a stratum whose surviving events all weigh zero
surrenders its mass to `unaccounted_mass`) or `"treat_as_non_exceeding"`; any other value is
refused. A `PointEstimate` or `Predictive` table is one pass and holds one realization; realization ensembles
belong to `FullUncertainty` tables.

## 2. A stratified single pass

Twelve events in two strata, the second holding a tenth of the probability mass, and one routed value missing:

```python
import numpy as np
from stochastics.postprocess.table import EventTable
from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble

values = np.array([12.0, 15.0, 9.0, 21.0, 18.0, np.nan, 40.0, 55.0, 47.0, 62.0, 51.0, 70.0])
strata = np.repeat([0, 1], 6)
weights = np.where(strata == 0, 0.9, 0.1) / 6.0
table = EventTable.from_arrays(values, weights, stratum_id=strata, targets=["Outlet/Outflow"])

curve = assemble(table, measures.StratifiedAnnual(), levels=[10.0, 20.0, 50.0], aeps=[0.5, 0.1, 0.01])
print(curve.aep_at_level[0].round(4).tolist())
print(curve.level_at_aep[0].round(2).tolist())
```

The missing value's mass is re-shared among its stratum's five surviving events (the default missing-event
policy), so each common event weighs 0.9/5: `AEP(10) = 4 * 0.18 + 0.1 = 0.82`, `AEP(20) = 0.18 + 0.1 = 0.28`
(only the common value 21 and the rare stratum exceed 20), and `AEP(50) = 0.1 * 4/6`. The
level at an AEP inverts the weighted survival in standard-normal Z space between the merged support points,
through an RMC.Numerics `OrderedPairedData` table read at the AEP itself; it equals the reference
`TotalProbabilityAssembler` bit for bit. `curve.standard_error` holds the stratified binomial Monte Carlo errors,
and `curve.ess_annual` the simulation effective years `P (1 - P) / SE^2` at each level: the number of plain
Monte Carlo years with the same error, a measure of the simulation's precision only (NaN where the estimate is 0
or 1).

A storm-transposition table carries its annualizing rate; the same measure then maps the per-storm survival
through `AEP = 1 - exp(-lambda s)` and reads levels at per-storm probabilities, exactly as the reference
storm-transposition driver does:

```python
linked = EventTable.from_arrays(values, weights, stratum_id=strata, lambda_basin=4.0)
annual = assemble(linked, measures.StratifiedAnnual(), levels=[20.0], aeps=[0.1])
print(annual.aep_at_level[0].round(4).tolist())  # 1 - exp(-4 * 0.28)
```

For the unlinked table above, the weight health of the run, one row per stratum and one for the run, is a
separate product beside the results:

```python
from stochastics.postprocess.diagnostics import sampling_diagnostics

health = sampling_diagnostics(table, measures.StratifiedAnnual())["columns"]
print(health["stratum"].tolist(), health["ess"].round(2).tolist())  # [0, 1, -1] [6.0, 6.0, 7.32]
```

Within a stratum the Kish size `ess` equals the event count when the within-bin weights are equal; on the run row
(`stratum = -1`) it shows how far the allocation departs from proportional sampling (here the rare stratum holds
half the events for a tenth of the mass). `write_sampling_diagnostics` writes it as
`<stem>.sampling-diagnostics.parquet` with the join keys of the results it belongs to.

### Importance-sampled years: ordinary or self-normalized

An IID design that draws events from a proposal instead of the nominal law (band or parent-bin proposals, the
pattern-depth tilt) gives every event its likelihood ratio `w = nominal / proposal`, and a synthetic year the
product of its events' ratios, `W_y = exp(sum log w)` (an empty year weighs one). Two estimators of the annual
exceedance probability read those years:

- **ordinary**, `p = (1/N) sum_y W_y 1(M_y > x)`: unbiased for any proposal that covers the target, with
  standard error `sd(W_y 1(M_y > x)) / sqrt(N)`. Its weights need not sum to `N`, so with a poor proposal the
  cumulative positions can pass 1 (the read is then clamped and flagged 4);
- **self-normalized**, `p = sum_y W_y 1(M_y > x) / sum_y W_y`: a ratio estimator, biased by `O(1/N)` but
  consistent, never outside `[0, 1]`, and usually of smaller variance when the weights vary a lot; its standard
  error is the delta-method `sqrt(sum_y W_y^2 (1(M_y > x) - p)^2) / sum_y W_y`.

`PoissonEvents(normalization="ordinary")` (the default) and `AnnualMaximum(normalization=...)` return the chosen
estimate in `aep_at_level` and the other in `aep_at_level_alternative`. Prefer the ordinary estimate when the
proposal is a deliberate tail design and the year count is large; report the self-normalized one beside it, and
treat a gap of several standard errors between the two as a sign that the proposal is too far from the target
law. A fixed-quota stratified design has unit raw weights within each stratum, so its two estimates are one
number, which `StratifiedAnnual` reads.

The self-normalized estimate is scale-free: it is read from the relative weights `exp(log W - max log W)`, so
adding a constant to every year log weight changes nothing and no weight overflows.
`stochastics.sampling.annual.self_normalized_exceedance(years, thresholds)` returns it on its own. The ordinary
estimate needs the weights `exp(log W)` themselves: `estimate_exceedance`, and either measure under
`normalization="ordinary"`, refuses (`ValueError`) year log weights whose weights overflow or all underflow to zero,
while `normalization="self-normalized"` still reads the curve.

A year's maximum is the largest value of the events assembly takes in it (every channel but none), negative
responses kept: a response such as a stage change can be negative in every event of a year, and that year's
maximum is then negative. A year with no event keeps the maximum 0.

`ess_event` is the Kish effective sample size `(sum w)^2 / sum w^2` of the units that exceed the level: events
under `StratifiedAnnual`, synthetic years under `PoissonEvents` and `AnnualMaximum`. Under plain Monte Carlo it is
the exceeding count; a value far below that count means a few heavy weights carry the read, and its standard
error deserves less trust than the formula suggests. A proposal that serves rare events well can still give
annual weights of large variance (years with several events multiply their ratios), so look at the effective
number of years too (`stochastics.sampling.annual.estimate_exceedance` returns `year_ess` over every year).

```python
from stochastics.sampling.annual import accumulate_years

rng = np.random.default_rng(913572)
counts = rng.poisson(2.0, 20000)
high = rng.random(int(counts.sum())) < 0.5  # proposal: half the events rare; nominal 0.1
log_ratio = np.where(high, np.log(0.1 / 0.5), np.log(0.9 / 0.5))
years = accumulate_years(counts, high.astype(float), log_ratio)
curve = measures.PoissonEvents().curve(years["maximum"], years["log_weight"], [0.5], [0.1])
truth = 1.0 - np.exp(-2.0 * 0.1)
print(bool(abs(curve.aep_at_level[0] - truth) < 5 * curve.standard_error[0]),
      bool(abs(curve.aep_at_level_alternative[0] - truth) < 0.01), bool(curve.ess_event[0] > 0))
```

[Importance sampling against plain Monte Carlo](../reference/sampling-verification.md) compares every design
with plain Monte Carlo on problems with a known truth. Two within-bin rules of the magnitude stratification are
quadrature conventions: `midpoint` and `uniform_in_variate` (the rainfall- and volume-frequency default) do not
draw the parent law inside a bin, so their AEP at a level inside a bin carries a systematic error that shrinks
only as the bins narrow (about 5 to 12 % at 20 Gumbel bins for `uniform_in_variate`); use
`uniform_in_probability` or `importance_weighted` when the AEP at a fixed level matters.

## 3. Realization ensembles

A full-uncertainty table holds one block of rows per realization. The curve's `value` reads are the mean AEP at
each level and the expected-probability level at each AEP (RMC.Numerics `UncertaintyAnalysisResults`: the
realizations' non-exceedance probabilities averaged at fixed levels, then inverted); the mean of the
realizations' levels, the bands and the excluded-member counts are in `summaries`:

```python
rng = np.random.default_rng(7)
realization = np.repeat(np.arange(8), 40)
full = EventTable.from_arrays(rng.gamma(2.0, 10.0 + realization, 320), np.full(320, 1 / 40),
                              realization_id=realization, mode="FullUncertainty")
ensemble = assemble(full, measures.StratifiedAnnual(), levels=[30.0], aeps=[0.1, 0.01])
print(ensemble.realization_count, sorted(ensemble.summaries)[:4])
print(bool(np.all(ensemble.summaries["p05"] <= ensemble.summaries["p95"])))
```

A realization with no routed event, or a lone routed event without mass, cannot read levels; it is excluded node by node and counted
in `nonfinite_levels` and `support_failure_fraction`, as the reference `FrequencyEnsembleResult` does.
A lone event holding mass, or two or more routed events all tied at one value, instead give that value at every AEP and remain in
ensemble summaries. For example, two outcomes of 4 with weights 0.5 each give levels `[4, 4]`
at AEPs `[0.5, 0.1]`; a single outcome still gives `[NaN, NaN]`.

## 4. Uncertainty products

Three products answer different questions and are never combined in one artifact.

**Beta limits at an equivalent record length given as an input.** The record length `n` (years) is required
and never estimated here. At AEP `p` the annual non-exceedance probability of the order statistic at that position
among `n` annual maxima is `Beta((n + 1)(1 - p), (n + 1) p)`; its 5 and 95 % points give the limits' AEPs, read back
through the curve's own annual read. The law is on the annual scale, so it needs no rate, no hit fraction and no
count law, and every measure reads it (enumerated pairs, the stratified measure, Poisson events, annual maxima and
the water-year cells):

```python
from stochastics.postprocess.uncertainty.beta import beta_limits_at_erl

depths = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0])
masses = np.array([0.3, 0.2, 0.2, 0.15, 0.1, 0.05])
pairs = EventTable.from_arrays(depths, masses, storm_id=np.arange(6), lambda_basin=2.0)
best = assemble(pairs, measures.EnumeratedPairs(), levels=[1.0], aeps=[0.5, 0.1])
limits = beta_limits_at_erl(best.realizations[0][0], measures.EnumeratedPairs(), erl_years=40.0,
                            aeps=[0.5, 0.1], erl_provenance="study input")
print(limits.statuses, [round(a, 4) for a in limits.aep_common])
```

**The year-block bootstrap.** Each replicate redraws the complete observed years with replacement and re-reads
the same responses under the reweighted measure, with no rerouting; the draws are the complete-year rainfall
bootstrap's Mersenne Twister stream. Pass the run's master seed and the seed of the draws is derived under the
stream `postprocess:bootstrap` (`derive_seed(master_seed, "postprocess:bootstrap")`), or pass `seed=` to use a
32-bit seed as given; one of the two, never both:

```python
from stochastics.postprocess.table import CatalogYears
from stochastics.postprocess.uncertainty.bootstrap import year_block_bootstrap

years = CatalogYears.from_storm_years([2000, 2001, 2002, 2003], [2000, 2000, 2001, 2002, 2003, 2003])
boot = year_block_bootstrap(pairs, measures.EnumeratedPairs(), years, levels=[1.0], aeps=[0.5, 0.1],
                            master_seed=2026, n_replicates=200)
print(boot.lower_enforced.tolist(), boot.upper_enforced.tolist())
print(boot.provenance["seed_stream"], boot.provenance["master_seed"], boot.provenance["seed"])
```

Under `PoissonEvents` a replicate reweights each event's mark by its year multiplicity `m` and divides by `E_f[m]`,
the mean multiplicity under the nominal mark law `f` over every catalog storm, so the replicate's mark law stays a
probability. `f` is uniform over the catalog storms unless the storms carry weights:
`CatalogYears.from_storm_years(complete_years, storm_years, storm_weights=...)` takes one finite, non-negative
weight per catalog storm in catalog order, at any positive scale (an exposure-weighted catalog's storm weights, for
example). `CatalogYears.from_history(history, catalog)` takes `f` from the catalog itself: its storm-selection law
`StormCatalog.selection_probabilities` (`q_j = a_j s_j / sum(a s)`, exposure rates and selection weights), uniform
only for a catalog of uniform exposure without selection weights. A storm outside the complete years has
multiplicity 0 in every replicate but still counts in `E_f[m]`. Replicate reads take each year's maximum as
assembly does, negative maxima included.

**The circular jackknife** deletes `d` consecutive complete years at a time (`d` of 3, 5 or 7) and applies the
frozen log-space algebra with its enforcement: `stochastics.postprocess.uncertainty.jackknife.circular_jackknife`.

## 5. Results 1.5

For the cell estimator the metadata records `normalization`, `count_law` and `pseudo_years`.
`cell_rate` gives the Poisson rate actually used, including an explicit measure override.
`lambda_basin` remains the table rate. An explicit `stratum_masses` override is stored as a
JSON array in ascending stratum order. Older results can lack these fields. Retain the source
recipe and estimation settings when comparing such files.

```python
import tempfile
from pathlib import Path
from stochastics.postprocess import results

table13 = results.curves_table(best, limits)
metadata = results.metadata_for(best, pairs, uncertainty=limits)
with tempfile.TemporaryDirectory() as folder:
    parquet, csv = results.write_frequency_curves(Path(folder) / "basin", table13, metadata)
    columns, read = results.read_frequency_curves(parquet)
print(read["version"], read["uncertainty_method"], read["erl_years_input"])
```

Revision 1.2 artifacts (the products of a model's stochastic run, converted from its results and
event log) are written and read by `stochastics.results`; its reader reads the 1.2 columns of a 1.5 artifact, and
the reader above reads 1.2 to 1.5. Version 1.5 keeps the 1.3 columns and adds the storm-rate and parent-refit products
(`docs/contracts.md` Section 12.6); since 1.4 its Beta metadata is annual-scale
(`erl_years_input`, `erl_provenance`, `beta_method`), and the event-scale keys of 1.3 (`n_eff_events`,
`basin_hit_rate`, `hit_fraction`) are no longer written. See [stochastics.results](../reference/results.md) for the columns and
the interpretation of each row.

The same steps run from the command line for a recipe directory and its responses:

```text
stochastics postprocess assemble --recipe run/recipe --responses run/responses.parquet --out run/basin
```

Options: `--target` (repeatable; every target by default), `--measure` (`auto`, the default, which applies
`from_weight_scope`; or `stratified-annual`, `annual-maximum`, `poisson-events`, `enumerated-pairs`),
`--missing-event-policy` and `--log-levels` (logarithmic level interpolation, for the stratified measure and,
under an explicit `--measure poisson-events`, the Poisson measure). The command writes curves without an
uncertainty product.

## Interpreting the results

- `aep-at-level` rows hold the annual exceedance probability of each level node with its Monte Carlo
  `standard_error` and `ess_event` (the Kish effective number of events exceeding the level); `level-at-aep` rows
  hold the level at each AEP node.
- `flags` explain a read: 1 below support, 2 at the ceiling, 4 clamped interpolation, 8 atom, 16 saturated
  (the event-scale Beta of 1.3 artifacts; not set by the annual-scale Beta), 32 finite empirical endpoint, 64 support failure, 128 `ess_annual` not computed, 256 plug-in bias
  (water-year cell measure). A read flagged 2
  lies at or beyond the largest routed response and an interval limit flagged 32 sits at it: the curve holds
  the support maximum there and does not extrapolate.
- `unaccounted_mass` is probability the table could not place (a stratum with no routed event under the
  renormalizing policy); a non-zero value means the curve is incomplete there.

## Refusals

| Call | Refused |
|---|---|
| `EventTable.from_recipe` | the join codes above |
| `EventTable.from_arrays` | values that are not one- or two-dimensional; mismatched shapes; an unknown mode or channel; descending `event_index`; negative or non-finite weights; infinite values; non-integer integer columns (`TypeError`) |
| `assemble` | an unknown `missing_event_policy` (whatever the measure); a `PointEstimate` or `Predictive` table holding more than one realization; an unknown target (`KeyError`); a stratified routed event without a stratum; a year outside the synthetic years; fewer than three years under `AnnualMaximum`; AEP nodes outside (0, 1); a missing cell under `EnumeratedPairs`; a `Predictive` table with event rates but no `ku_group`, two rates in one group, or a non-positive rate |
| `beta_limits_at_erl` | a missing, non-finite or non-positive `erl_years`; a level outside (0, 1); both or neither of `return_periods` and `aeps`; a measure other than the five |
| `year_block_bootstrap` | both or neither of `seed` and `master_seed`; a seed outside int32; a seed or master seed that is not an integer (`TypeError`); an unknown `rate_policy`; fewer than one replicate or year; a measure the replicates cannot reweight; an event without a block |
| `circular_jackknife` | a deletion count other than 3, 5 or 7 |
| `write_frequency_curves` | a table that is not the 1.3 schema; missing or malformed metadata; `beta-erl` without `erl_years_input`; the event-scale keys `n_eff_events`, `basin_hit_rate` or `hit_fraction` |

## Limits

- `ess_annual` is computed by the water-year cell measure and by the stratified measure read without an
  annualizing rate (the rainfall- and volume-frequency designs); it is NaN with flag 128 elsewhere, including the
  storm-transposition read. It is the simulation's effective years, a Monte Carlo precision, never catalog
  information or an equivalent record length.
- The Beta product's text statuses (for example `finite_empirical_endpoint`) are returned by the call and are not
  written to the `status` column, which carries the jackknife's codes only.
- The post-processor never estimates an equivalent record length; it is always an input.
