# kNN pattern pairing

A parametric storm-transposition event draws a basin-average magnitude $`d`$ from its parent and scales a catalog
(storm, placement) pair to it ([Parametric storm transposition](parametric-sst.md)). Pattern pairing decides which
pairs may carry $`d`$ [1]; the `knn` rule resamples the catalog's patterns by nearest neighbours on a severity axis, in
the manner of nearest-neighbour resampling of hydrologic records [2]. This page states the `knn` rule (`stochastics.sampling.pattern_pairing`, the default of a new
`ParametricTranspositionDesign`), its optional tilts and diagnostics, and the `rank-band` alternative.

## Mathematical formulation

### Notation

| Symbol | Meaning |
|---|---|
| $`j`$ | A pair of the depth table: storm $`s(j)`$ at a placement |
| $`D_j`$ | The pair's critical-duration basin-average depth |
| $`\ell_j = \ln D_j`$ | The pair's severity |
| $`p_j`$ | The pair's nominal probability (exposure-weighted storm times uniform placement) |
| $`c_{s}`$ | Multiplicity of storm $`s`$ in a bootstrap multiset (1 without one) |
| $`m_j`$ | The pair's donor mass |
| $`d`$ | A target magnitude |
| $`K`$ | The distinct storms every donor set holds at least (`pattern_neighbours`) |
| $`N_K(d)`$ | The donor set of $`d`$ |
| $`M(d)`$ | The donor mass of $`N_K(d)`$ |
| $`\gamma`$, $`h_j`$ | Depth-tilt exponent and site-tilt ratio |

### Donor masses

```math
m_j = p_j\, \frac{c_{s(j)}}{\max_s c_s}\, \mathbf 1[D_j > D_{\min}], \qquad (1)
```

$`D_{\min}`$ being the strict eligibility cutoff `minimum_pattern_depth` (default 0, which excludes every dry pair). A
pair of zero mass, being dry, below the cutoff, or of a storm absent from the multiset, is never a donor. These are
the pair weights of `SstEventSampler` (`donor_masses`).

### The donor set

The distance of pair $`j`$ from $`d`$ is $`|\ln d - \ell_j|`$. With $`\delta_s(d) = \min_{j: s(j) = s,\, m_j \gt 0} |\ln d - \ell_j|`$ the distance of storm $`s`$'s nearest eligible pair, the radius and the donor set are

```math
r_K(d) = \delta_{(K)}(d), \qquad N_K(d) = \{\, j : m_j > 0,\ |\ln d - \ell_j| \le r_K(d) \,\}, \qquad (2)
```

$`\delta_{(K)}`$ the $`K`$-th smallest storm distance. $`N_K(d)`$ is the smallest set of pairs taken in order of distance that
holds at least $`K`$ distinct storms, every pair tied at the boundary distance included, so it can hold more than $`K`$
storms. $`K`$ counts storms, not pairs, because one storm can have thousands of placements at nearly one severity. A
target above the deepest eligible pair, or below the shallowest (a zero target included), is clamped to that end of
the axis, where the order by distance is the order by severity, so its donor set holds the top or the bottom $`K`$
storms. The set is deterministic and does not depend on the order of the table.

### The pattern law

```math
q(j \mid d) = \frac{m_j\, \mathbf 1[j \in N_K(d)]}{M(d)}, \qquad M(d) = \sum_{i \in N_K(d)} m_i, \qquad (3)
```

with $`\sum_j q(j \mid d) = 1`$ for every $`d`$. This is the target model, not a proposal: the parametric model states that a
magnitude's pattern is a severity-near catalog pattern drawn by its nominal mass. An event drawn from (3) carries no
pattern weight; its log conditional ratio is exactly 0 and its weight is the parent-magnitude weight alone.

A consumer that uses kNN as a proposal against the unconditional pair law $`p`$ instead forms the marginal
$`q(j) = \sum_d g(d)\, q(j \mid d)`$ over its own law $`g`$ of magnitudes from `conditional_mass` and `donor_set`; its ratio
$`p(j)/q(j)`$ exists only when every pair of positive $`p`$ is a donor of some magnitude $`g`$ reaches.

### Tilts inside the donor set

Under parent strata the draw can be tilted within the same set, by depth or by site:

```math
q_\gamma(j \mid d) = \frac{m_j D_j^{\gamma}}{\sum_{i \in N_K(d)} m_i D_i^{\gamma}}, \qquad
q_h(j \mid d) = \frac{m_j h_j}{\sum_{i \in N_K(d)} m_i h_i}, \qquad (4)
```

$`h_j`$ the ratio of a `SiteMixture` over the table's pairs ([Site-mixture importance sampling](site-mixture.md)). The two
tilts are exclusive. The row records the conditional ratio

```math
r_j(d) = \frac{q(j \mid d)}{q_{\text{tilt}}(j \mid d)}, \qquad (5)
```

in `raw_weight` and inside its event weight, the ordinary importance-sampling ratio [3], so the reweighted draws
recover (3), never $`p`$. The magnitudes are
unchanged by a tilt.

### Rank-band pairing

Under `rank-band` (the rule of the reference `SstEventSampler` and of every recipe recorded without
`pattern_pairing`) the eligible pairs sorted by depth fill bands of the requested nominal mass, and a magnitude whose
event survival lies in a band's matched parent interval takes its pattern from that band. A magnitude far above the
deepest band still takes any pattern of that band, so its scale factor grows with the band's width as well as with the
magnitude; kNN keeps the patterns of a rare magnitude near the deepest storms.

## Numerical implementation

- **Index.** `PatternPairing` sorts the eligible pairs by severity once (stable, ties by pair index) and each storm's
  severities, $`O(n \log n)`$ for $`n`$ pairs.
- **Windows.** For each target (in parallel) the compiled `donor_windows` finds each storm's nearest pair by a binary
  search of its sorted severities, takes the $`K`$-th smallest distance as the radius and finds the contiguous window
  of the global axis within it by two binary searches: $`O(S \log n)`$ for $`S`$ storms, independent of the window's size.
  Distances below and above the target use the same expressions in both kernels, so a storm lies in the window exactly
  when its nearest distance does not exceed the radius.
- **Draws.** `donor_draws` walks the events in window order, so a window shared by many events (every target above the
  deepest pair shares one) builds its normalized compensated (Kahan) cumulative tables once, nominal and tilted. A
  uniform in $`[0, 1)`$ selects the first entry above it. The depth tilt is evaluated as
  $`m_j \exp(\gamma \ell_j - \max \gamma \ell)`$ over the window so it cannot overflow.
- **Unresolvable shares.** Each cumulative table must increase strictly. A donor whose share of its window's mass (or
  tilted mass) adds nothing in double precision is refused with a message naming the target, its depth, the window's
  pair count and the share, rather than being silently undrawable; reconcile the exposures or the tilt, or exclude the
  pair.
- **Checks.** `conditional_probabilities` recomputes $`q(j \mid d)`$ and the proposal for given pairs and refuses a pair
  that is not a donor of its target; `conditional_mass` returns $`M(d)`$ as a Kahan sum in axis order.
- **Diagnostics.** Recipes carry `diag__donor_pair_count` and `diag__donor_storm_count`, the size of each row's donor
  set in pairs and in distinct storms (NaN for a row without a kNN pattern, an empty year or a catalog event); the
  parent-strata and event-sampler batches carry `donor_pair_count` and `donor_storm_count`. The replay columns are
  rank-band's.
- **Configuration.** A kNN design records `pattern_pairing` and `pattern_neighbours` in `to_dict`; a rank-band design
  writes neither key, so its recorded configurations and recipes are unchanged. A site tilt is recorded by its
  fingerprint.

## Parameters

| Symbol | Meaning | Valid range | US customary | SI | Python argument |
|---|---|---|---|---|---|
| | Pairing rule | `knn`, `rank-band` | | | `pattern_pairing` |
| $`K`$ | Distinct storms of every donor set | whole, $`1 \le K \le`$ storms with an eligible pair | storms | storms | `pattern_neighbours` (default 50) |
| $`D_{\min}`$ | Strict eligibility cutoff | $`\ge 0`$ | in | mm | `minimum_pattern_depth` |
| $`\gamma`$ | Depth tilt | finite; parent strata; not with a site tilt | dimensionless | dimensionless | `pattern_depth_exponent` |
| $`h`$ | Site tilt | a `SiteMixture` over the table's pairs; kNN with parent strata | dimensionless | dimensionless | `pattern_tilt` |
| $`d`$ | Target magnitude | finite, $`\ge 0`$ | in | mm | `targets` |

## Assumptions and limitations

- Severity is the basin-average depth at the parent's critical duration; two patterns of equal basin depth are
  equally near whatever their spatial or temporal shape, sub-basin distribution or season.
- $`K`$ is a modelling choice: a small $`K`$ keeps patterns close in severity and repeats few storms, a large $`K`$ draws on
  more storms at more distant severities. No rule chooses it.
- Above the deepest pair every target shares the top $`K`$ storms and is scaled past the catalog; nothing bounds the
  scale factor.
- A tilted pattern's ratio depends on the event's magnitude, so it is read from the row, never recomputed per pair
  (`compute_raw_weight` refuses).
- kNN draws the magnitude first: the per-event storm, placement and multiplier draws of the fixed-quota driver loop are
  refused under it (`sample_paired_events` draws a stratum's events).

## Validation

- `tests/sampling/test_pattern_pairing.py`: donor sets equal a brute-force search over a hand-built table for every
  $`K`$ and target, with every tie at the boundary, at least $`K`$ storms, one storm's many placements counted once and
  the top and bottom $`K`$ storms out of range; $`\sum_j q(j \mid d) = 1`$ and $`M(d)`$ at $`10^{-15}`$; untilted draws have a
  zero log ratio and recover (3) within six binomial standard errors over 200,000 draws; tilted draws match (4) at
  $`10^{-13}`$ and reweight to (3), not to $`p`$; selection is independent of batch order; a share of $`10^{-20}`$ is refused
  by name.
- `tests/recipe/test_knn_pattern_pairing.py`: kNN is the default and is recorded; a rank-band recipe regenerates bit
  for bit from a configuration without the key; kNN rows lie in their donor sets with unit raw weights, equal weights
  within a uniform-in-probability stratum and only the donor diagnostics added; a depth tilt records its ratio; the
  IID sampler pairs by kNN; recipes record the supplied pair-depth digest; and kNN's median scale factor at AEPs below
  0.01 is less than half rank-band's on the synthetic catalog.
- `tests/recipe/test_site_tilt_recipes.py`: the site tilt's ratio in annual strata and Poisson years and the agreement
  of tilted and untilted exceedances ([Parametric storm transposition](parametric-sst.md#validation)).

These are internal-consistency checks on hand-built and synthetic tables; no external benchmark applies.

## References

1. D. B. Wright, G. Yu, and J. F. England, "Six decades of rainfall and flood frequency analysis using stochastic
   storm transposition: Review, progress, and prospects," *Journal of Hydrology*, vol. 585, 124816, 2020,
   doi:10.1016/j.jhydrol.2020.124816.
2. U. Lall and A. Sharma, "A nearest neighbor bootstrap for resampling hydrologic time series," *Water Resources
   Research*, vol. 32, no. 3, pp. 679-693, 1996.
3. A. B. Owen, *Monte Carlo Theory, Methods and Examples*, 2013.
