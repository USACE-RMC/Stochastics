# Rainfall- and volume-frequency recipes: what each generator takes and refuses

The rainfall-frequency (Mode 2: `generate_rainfall_frequency`, `generate_rainfall_single_quantile`) and
volume-frequency (Mode 1: `generate_volume_frequency`) generators refuse each input they do not support with a
`stochastics.recipe.RecipeValidationError`, a `ValueError` whose `code` names the limit. A caller can tell a
documented limit from a mistaken input by that code.

## Refused, by code

| Code | Generators | What is refused, and why |
|---|---|---|
| `antecedent-offset` | all three | A grid with `antecedent_offset_steps` above zero. The frequency drivers start each event at its first step; only storm-transposition recipes lead with an antecedent period. |
| `pool-rain` | Mode 2 | A forcing unit of kind `reservoir_pool`. Rain on a pool's surface is not a decision of the frequency designs: a model that rains on a pool applies it from the sub-basin rain. |
| `copula-secondary-design` | `add_secondaries` | A copula-linked secondary on a rainfall recipe. The copula conditions on the flow-based primary event of a volume-frequency recipe. |
| `point-estimate-curve` | Mode 1 | A `TabularFrequencyCurve` in `PointEstimate`. A tabular curve is percentile-driven, so it is taken in `Predictive` and `FullUncertainty`. Before this release it raised `TypeError`; it is now a `ValueError` subclass, so a caller that caught `TypeError` must catch `RecipeValidationError`. |
| `stored-point-curve` | Mode 1 | A `StoredPointMean` or `StoredPointMedian`. Those documents hold precipitation depths (contracts Section 30.9). |

Mode 1 `PointEstimate` takes a certain or an estimated uncertain `FrequencyCurve` of average flow or volume. An
uncertain curve is read through its tabulated mean curve. This is not RMC-RFA's "Median only" mode, which uses the
point-estimate parameters: give a certain curve for that.

A magnitude that the frequency curve cannot give finite and nonnegative at a sampled probability (in every mode of the
three generators, single-quantile `FullUncertainty` included) raises `UnrepresentableQuantileError` (from
`stochastics.recipe`, also `stochastics.apply.frequency`). It is a `ValueError` subclass with the message it always
had, so a caller that catches `ValueError` is unchanged.

## Taken

- **Zero-weight hydrographs.** A `HydrographEntry` with weight 0 is prepared, so its window and scale are checked, but
  it is never sampled. `HydrographPreparation.to_prepared` leaves it out of the summary, whose rows carry positive
  weights, and `unsampled` names it. The prepared patterns equal those of the same set without it.
- **Chunking.** `realizations_per_chunk` on both frequency generators cuts a `FullUncertainty` recipe into chunks of
  whole realizations. The default is 64, as in `Recipe.rechunk`. The decisions and the fingerprint do not depend on
  it. A single-pass recipe is refused the keyword, since it has one realization; `Recipe.rechunk` sets its strata per
  chunk.
- **RRFT realization counts.** RRFT's interface bounds R to 100 to 10,000 for single-quantile sampling
  (`RRFT_SINGLE_QUANTILE_REALIZATIONS`) and to 10 to 1,000 for full-uncertainty sampling
  (`RRFT_FULL_UNCERTAINTY_REALIZATIONS`). Outside them the two rainfall generators issue an `RrftBoundsWarning` and
  generate as asked: the bounds are an interface's, not a statistical requirement. The volume-frequency generator does
  not warn. The single-quantile AEP must lie within the
  curve's probability ordinates; that one is refused.
