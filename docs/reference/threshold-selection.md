# GPD threshold selection

`stochastics.transposition.threshold` chooses the threshold above which peaks follow a generalized Pareto
distribution (GPD), using the score test of a changing shape (Northrop and Coleman, 2014). A storm-transposition study
uses it to set the threshold of the catalog's fitted parent:
`parent: {kind: catalog-poisson-gpd, threshold: score-test, threshold_candidates: [...]}`.

## The test

Above a candidate $`u_0`$, the null hypothesis is one GPD with scale $`\sigma`$ and shape $`\xi`$. The alternative lets the
shape step to a new value at each later candidate $`u_1 \lt \dots \lt u_m`$, while the scale stays continuous. The scores of
the $`m`$ shape steps, adjusted for the fitted $`\sigma`$ and $`\xi`$, form the statistic

```math
S = U^\top V^{-1} U \sim \chi^2_m \quad \text{under the null}, \qquad (1)
```

where $`U`$ is the efficient score of the steps and $`V`$ is its variance. The threshold is the lowest candidate whose
$`p`$ reaches 0.10 (`P_LINE`).

Values within a year are not independent: a storm's placements repeat one depth, and storms cluster in time. The fit
is therefore an independence likelihood, and $`V`$ is a sandwich of scores summed by block, each block being one year
(Chandler and Bate, 2007). A block counts once, however many values it holds.

Values are counted in bins of width $`w`$. Bin $`i`$ holds $`((i-1)w,\, iw]`$, so a candidate on an edge counts strict
exceedances. The open last bin holds every deeper value and is read as right-censored at its lower edge.

## Example

```python
import numpy as np
from stochastics.transposition.threshold import score_test_threshold

rng = np.random.default_rng(4)
low = rng.uniform(0.6, 1.5, 180)                   # not GPD
high = 1.5 + rng.pareto(5.0, 180) * 2.0            # GPD above 1.5 in (shape 0.2, scale 0.4)
depths = np.round(np.r_[low, high], 2)
years = np.arange(depths.size) % 45                # each storm's year index

selection = score_test_threshold(depths, years, [0.7, 1.0, 1.5, 2.0, 2.5], bin_width=0.01, block_count=45)
print(selection.threshold)                         # the lowest candidate whose p reaches 0.10
record = selection.to_dict()                       # what a study records under threshold_selection
```

`binned_counts`, `fit_binned_gpd`, `score_test`, `threshold_path` and `select_threshold` are the steps underneath,
for tables already counted, such as the pooled (storm, placement) depths of a POT catalog build. With `weights`, each
value counts by its weight (pooled pairs at their pair probabilities, as the [basin-average parent](basin-parent.md)
uses it); the weights are rescaled to mean one, so a common factor changes nothing.

## Limits

- **The test needs many years.** The sandwich variance comes from the blocks. On 45 years with eight storms a year it
  rejects a true GPD about 20 % of the time at the nominal 10 % line; on 12 years, about 60 %. Read a selection on fewer
  than about 30 complete years as unreliable.
- A segment between candidates (or above the last) that holds fewer than `MIN_SEGMENT_VALUES` (five) values leaves
  its step unidentified: every candidate below it has an undefined $`p`$ (NaN, recorded as `null`) and is never
  selected.
- The threshold is data-chosen. `catalog-poisson-gpd` then fits its parent at that threshold as if it were fixed
  (L-moments of the exact values), so the uncertainty of the choice is not carried into the parent's limits. The
  record keeps the selection and its path (`threshold_selection`), and the method remains experimental.
- When no candidate reaches the line, the study refuses the parent and lists the path. Add higher candidates, or state
  the threshold.

## References

- Northrop, P. J., and Coleman, C. L. (2014). Improved threshold diagnostic plots for extreme value analyses.
  *Extremes*, 17(2), 289–303. doi:10.1007/s10687-014-0183-z
- Chandler, R. E., and Bate, S. (2007). Inference for clustered data using the independence loglikelihood.
  *Biometrika*, 94(1), 167–183. doi:10.1093/biomet/asm015

::: stochastics.transposition.threshold
