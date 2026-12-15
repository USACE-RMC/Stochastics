# Site-mixture importance sampling

A storm-transposition study reads its rare floods at many sites: every sub-basin's average precipitation, the
headwater flows and the outlet. Sampling the storms by basin severity spends the events on basin-wide storms, so
the large sub-basins under the main storm tracks are estimated well and the small or edge sub-basins poorly: few
sampled storms put their rain in such a sub-basin's tail. This page states a proposal that spends the events on
every site's tail, so the precision is about the same at every site, and the two ways it is used: drawing the
catalog's storm-placement pairs directly (nonparametric SST) and tilting the pattern a parametric magnitude is paired
with (parametric SST). The code is `stochastics.sampling.site_mixture` (the proposal),
`stochastics.transposition.importance` (the nonparametric design), the `tilt` and `pattern_tilt` arguments of
`stochastics.sampling.pattern_pairing.PatternPairing`, `stochastics.sampling.parent_strata.SstParentSampler` and
`stochastics.transposition.designs.ParametricTranspositionDesign` (the parametric tilt), and
`stochastics.recipe.importance` (the routing view).

## Notation

| Symbol | Meaning |
|---|---|
| $`j`$ | an item: a storm-placement pair of the catalog |
| $`p_j`$ | its nominal (target) mass, $`\sum_j p_j = 1`$ |
| $`k`$ | a severity axis: a site (a sub-basin, the basin) and the items' depths there |
| $`v_{jk}`$ | item $`j`$'s severity on axis $`k`$ |
| $`b_k(j)`$, $`\pi_{kb}`$ | item $`j`$'s band on axis $`k`$ and the band's nominal mass |
| $`s_b`$ | a component's share of draws in band $`b`$ ($`\sum_b s_b = 1`$) |
| $`\alpha_k`$ | axis $`k`$'s share of the non-defensive draws ($`\sum_k \alpha_k = 1`$) |
| $`\delta`$ | the defensive share of the target law |
| $`h_j`$ | the proposal-to-target ratio $`q_j / p_j`$ |

## Mathematical formulation

**Bands.** Each axis is cut into severity bands by the nominal mass strictly below an item. With survival tops
$`t_1 \lt t_2 \lt \dots`$ (by default $`10^{-3}, 10^{-2}, 10^{-1}`$), the band edges on that mass are $`1 - t_i`$, so the
default bands hold nominal masses 0.9, 0.09, 0.009 and 0.001. Items of one value (for example every dry pair of a
sub-basin) form a tie group, which stays in the band of the mass strictly below it; a band can therefore be empty.

**The mixture.** Component $`k`$ draws its bands in the shares $`s_b`$ and, within a band, the items by their nominal
law. Its density ratio to the target is

```math
g_k(j) = \frac{s_{b_k(j)}}{\pi_{k, b_k(j)}}, \qquad \sum_j p_j \, g_k(j) = \sum_b s_b = 1. \qquad (1)
```

An empty band's share passes to the axis's other bands in proportion to their shares, so equation (1) holds
exactly. The proposal is the defensive mixture

```math
q_j = p_j h_j, \qquad h_j = \delta + (1 - \delta) \sum_k \alpha_k g_k(j), \qquad \sum_j q_j = 1. \qquad (2)
```

**Weights.** An event drawn from $`q`$ carries the importance weight

```math
w_j = \frac{p_j}{q_j} = \frac{1}{h_j} \le \frac{1}{\delta}, \qquad (3)
```

the balance-heuristic weight of the deterministic mixture of the components [1], [2]; the defensive share bounds
it [3]. An estimate of an exceedance $`P = \sum_j p_j \mathbf{1}(x_j \gt q)`$ from $`n`$ draws is the self-normalized
share

```math
\hat P = \frac{\sum_e w_e \mathbf{1}(x_e > q)}{\sum_e w_e}, \qquad
\mathop{\mathrm{Var}} \hat P \approx \frac{1}{n} \sum_j p_j \frac{\left(\mathbf{1}(x_j > q) - P\right)^2}{h_j}, \qquad (4)
```

and the water-year cell estimator ([technical reference](water-year-cells.md)) reads it per cell under the Poisson
link $`1 - e^{-\lambda \hat P_c}`$ or the annual identity link.

**Nonparametric SST.** The items are the catalog's pairs, $`p_j`$ the uniform design's law (each storm by its exposure
rate times its selection weight, each placement uniformly over the storm's composed set), and the axes the
critical-duration depths of the basin and of every sub-basin at each pair. `SiteMixtureDesign` draws a storm from the
storm marginal $`q(s) = \sum_{j \in s} q_j`$ and a placement from $`q(j \mid s) = q_j / q(s)`$, and gives the event the
raw weight (3).

**Parametric SST.** The magnitude $`d`$ comes from the parent (stratified as usual); the pattern is drawn from the
magnitude's kNN donor set $`N_K(d)`$ ([parametric SST](parametric-sst.md)). The target pattern law is
$`m_j / M(d)`$ on $`N_K(d)`$. The site tilt draws instead

```math
q_{\text{tilt}}(j \mid d) = \frac{m_j h_j}{\sum_{i \in N_K(d)} m_i h_i}, \qquad
r_j(d) = \frac{m_j / M(d)}{q_{\text{tilt}}(j \mid d)}, \qquad (5)
```

with the axes the pairs' sub-basin shares of their basin depth ($`S_{jk} / D_j`$, since entire-pattern scaling makes a
sub-basin's depth $`d \, S_{jk} / D_j`$), and the row carries the conditional ratio $`r_j(d)`$ in its raw weight and
inside its event weight. The tilt leaves the magnitudes as they are. The magnitude is importance-sampled by the
parent strata: fixed quotas per annual stratum (`generate_sst_fixed_quota(..., weight_scope="fixed-quota-annual")`),
or for Poisson years an IID proposal $`a_b`$ over the strata of the event law
(`generate_sst_poisson_years(..., proposal_probabilities=...)`). A Poisson-year event then carries the full likelihood
ratio $`(\pi_b / a_b) \, r_j(d)`$ in `log_weight`, its count staying Poisson at the parent's rate.

## Numerical implementation

- **Building the mixture.** `SiteMixture.build` reads one axis at a time (a mapping may load each axis on access), so
  44 axes over 16 million pairs need one axis in memory beside the running sum of $`h`$. Each axis is one stable sort.
  The ratio is divided by its computed mean $`\sum_j p_j h_j`$ (analytically 1; a departure beyond $`10^{-9}`$ is refused)
  so the proposal sums to one in floating point.
- **Band edges.** A tie group's mass below is compared with an edge at a relative tolerance of $`10^{-12}`$, so the
  floating-point sum of equal masses lands in the band its exact sum would.
- **Draws.** The pair proposal is one cumulative table; a uniform's item is the first entry above it, so items of
  zero mass are never drawn. The nonparametric design keeps the storm marginal and one within-storm cumulative table
  per storm. The parametric tilt runs in the compiled donor kernel: the donor windows are walked in order, each
  window's nominal and tilted cumulative tables are built once, and the draw is the first tilted entry above the
  uniform, the same arithmetic as the depth-exponent tilt.
- **Routing.** A model may check a nonparametric event's weights against its bound design. `routing_recipe` returns
  the same events (storms, placements, depths, months, statuses, synthetic years, initial-condition and slot
  columns) under the uniform design's weights; the responses are joined back to the site-mixture recipe by
  `event_index`, whose weights the post-processor reads. A model reads a parametric recipe's conditional ratio
  and does not recompute it. A parametric recipe whose years only group independent draws (Poisson years, or annual
  strata of one draw a row) is re-laid over the water-year cells with `lay_cells(..., replace_years=True)`. Its
  routing view (`routing_recipe`) lays one event a year in row order, the layout year-based checks take, and
  keeps every other column, the weights included.
- **Identity.** The mixture's fingerprint is the SHA-256 of its version, nominal law, every axis's name, share and
  values, the defensive share, the tops and the band shares. A parametric design records the tilt by that identity
  (`to_dict()["pattern_tilt"]`) only when one is set, so every untilted configuration and product is unchanged;
  `from_dict` requires the recorded tilt to be supplied again.

## Parameters

| Parameter | Meaning | Default | Range |
|---|---|---|---|
| `defensive` ($`\delta`$) | share of draws from the target law; bounds the weight by $`1/\delta`$ | 0.1 | $`[0, 1)`$ |
| `shares` ($`\alpha_k`$) | each axis's share of the other draws | equal | non-negative, summing to 1 |
| `tops` | survival tops of the bands | $`10^{-3}, 10^{-2}, 10^{-1}`$ | strictly increasing in $`(0, 1)`$ |
| `band_shares` ($`s_b`$) | each component's draws over its bands, lowest first | 0.1, 0.5, 0.3, 0.1 | one per band, summing to 1 |

Depths are in the catalog's units (inches or millimetres); the mixture is dimensionless.

## Assumptions and limitations

- The axes rank the pairs; the proposal improves the sites whose tail the axes describe. Sub-basin precipitation
  responds to the sub-basin's own rain alone, so its axis describes it exactly. A routed flow at a headwater follows
  its sub-basin's rain closely; an interior flow, a junction or a reservoir pool also depends on routing, operations
  and state, which no rainfall axis describes.
- The axis shares trade precision between sites: equalizing the worst site costs some precision at the easy ones.
- Catalog knowledge uncertainty (the catalog bootstrap) is not supported by the nonparametric design: the mixture is
  built over one catalog's pairs.
- The parametric tilt acts within kNN donor sets only; a rank-band parametric design refuses it, as it refuses a tilt
  together with a depth exponent.
- The weights (3) are exact likelihood ratios of two normalized laws, so the cells read them with the ordinary
  estimator (`normalization="ordinary"`: $`\hat P_c = n_c^{-1} \sum_e w_e \mathbf{1}(x_e \gt q)`$), which is
  unbiased. The self-normalized share (4) has a bias of order $`1/n_c`$: tail events are oversampled and carry weights
  below one, so it reads high. On the Upper Trinity catalog at 222 events a cell it was +1.9 % at AEP 0.01, several
  standard errors (below).

## Validation

| What | Kind | Where |
|---|---|---|
| Bands with ties and tolerance, exact normalization (1)–(2), the weight bound (3), sampling, identity, lazy axes, refusals | unit tests with hand-computed values | `tests/sampling/test_site_mixture.py` |
| The design's draws follow the pair proposal; the weighted events recover the nominal depth law; binding refusals; the routing view keeps every column but the weights | unit tests against exact finite laws | `tests/transposition/test_site_mixture_design.py` |
| Cell-laid site-mixture recipes recover the exact Poisson exceedance through `estimate_cells` | consistency with an exact finite law | `tests/recipe/test_site_mixture_cells.py` |
| The kNN tilt (5): a flat tilt is the untilted draw exactly, the tilted probabilities, reweighting recovers the donor law | unit tests | `tests/sampling/test_pattern_tilt.py` |
| Tilted annual and Poisson-year parametric recipes: ratios recorded, magnitudes unchanged, tilted and untilted sub-basin exceedances agree | consistency | `tests/recipe/test_site_tilt_recipes.py` |
| The Poisson-year magnitude proposal (bins follow it, full likelihood ratios, the weighted exceedance agrees with nominal draws); re-laying Poisson-year and annual-strata recipes over cells; the parametric routing view | unit tests and consistency | `tests/recipe/test_parametric_cells.py` |
| Upper Trinity nonparametric rainfall: exact predicted ratios (4) over the full pair law and 200 real importance replicates per design, against the 2,000-year naive baseline | numerical verification on a real catalog | `verification/python/sst_site_mixture_rainfall.py`, receipt `verification/python/receipts/sst_site_mixture_rainfall.json` |
| Upper Trinity parametric rainfall (Atlas 14 as Poisson years and annual strata, Poisson–GPD): magnitude strata with and without the site tilt, 200 replicates per design, against the 2,000-year naive baseline | numerical verification on a real catalog | `verification/python/sst_parametric_importance_rainfall.py`, receipt `verification/python/receipts/sst_parametric_importance_rainfall.json` |

**Upper Trinity, sub-basin average precipitation.** The catalog's 15,991,560 storm-placement pairs, the basin and its
43 sub-basins (72-hour depths), 9.996 storms a year, 45 water-year cells. Each design is read at every site's exact
AEP 0.01 and 0.001 depth by 200 independent importance replicates under the ordinary estimator; the ratio is the
replicates' standard error over that of a naive run of 2,000 synthetic years, and $`|z|`$ compares the replicates' mean
with the exact AEP.

| Design | Events | Worst site, AEP 0.01 / 0.001 | Median site | Basin | Largest $`\lvert z \rvert`$ (self-normalized) |
|---|---|---|---|---|---|
| Plain sampling | 20,000 | 1.06 / 1.07 | 0.98 / 0.98 | 0.99 / 0.98 | 2.77 (2.77) |
| Basin bands ($`\delta`$ 0.2) | 20,000 | 0.42 / 0.29 | 0.22 / 0.13 | 0.11 / 0.12 | 2.01 (4.14) |
| Site mixture, minimax shares ($`\delta`$ 0.1) | 10,000 | 0.18 / 0.12 | 0.16 / 0.10 | 0.12 / 0.08 | 2.13 (8.32) |
| Site mixture, minimax shares ($`\delta`$ 0.1) | 20,000 | 0.13 / 0.08 | 0.11 / 0.07 | 0.08 / 0.07 | 3.41 (5.17) |

The site mixture is about flat across the sites (worst within 20 % of the median) and roughly three times as precise
as the basin bands at the worst site; its largest weight is 5.2 and its median Kish size a quarter of the events. One
of the 88 site-AEP cells at 20,000 events reaches $`|z| = 3.41`$ (Lewisville S020, AEP 0.01; 2.6 at the next), about
what the largest of 88 correlated cells gives by chance; the self-normalized read of the same replicates is biased.

**Upper Trinity, parametric parents.** The same catalog, sites and grading, with three parents: the Atlas 14 GEV
times the areal reduction factor as Poisson years and in annual strata (one event a year), and the Poisson–GPD
point process. Each design stratifies the magnitude in 40 normal-scale bins; Poisson years are stratified on the
event law (event non-exceedance 0.5 to $`1 - 10^{-6}`$) and reach the annual exceedance through the Poisson link, and the
Poisson–GPD events below the threshold enter as an exact finite catalog sum (at most 0.09 % of the rate at these
levels). The tilted designs add the site tilt (5) inside the kNN donor sets ($`\delta`$ 0.1, band shares (0.05, 0.25,
0.35, 0.35), minimax axis shares; mixture weight at most 6.67). The rows are composed from the package members in
the parent sampler's order and match `sample_fixed_quota_bin` bit for bit on test rows; nothing is routed. Ratios
are against the 2,000-year naive baseline (the annual mode's naive column is a 20,000-year run, one event a year).

| Parent | Design | Events | Worst sub-basin, AEP 0.01 / 0.001 | Median | Basin | Largest $`\lvert z \rvert`$ | Kish size |
|---|---|---|---|---|---|---|---|
| Atlas 14, Poisson years | magnitude strata | 10,000 | 1.19 / 0.41 | 0.27 / 0.13 | 0.02 / 0.02 | 2.23 | 796 |
| | strata and site tilt | 10,000 | 0.32 / 0.19 | 0.22 / 0.10 | 0.06 / 0.03 | 2.21 | 504 |
| | strata and site tilt | 20,000 | 0.22 / 0.15 | 0.16 / 0.07 | 0.05 / 0.02 | 2.49 | 1,010 |
| Atlas 14, annual strata | plain, 20,000 years | 20,000 | 0.36 / 0.34 | 0.32 / 0.32 | 0.33 / 0.32 | 2.43 | 20,000 |
| | magnitude strata | 10,000 | 0.35 / 0.23 | 0.22 / 0.12 | 0.05 / 0.02 | 2.87 | 5,363 |
| | strata and site tilt | 10,000 | 0.22 / 0.11 | 0.19 / 0.09 | 0.08 / 0.03 | 2.26 | 4,352 |
| | strata and site tilt | 20,000 | 0.16 / 0.08 | 0.14 / 0.06 | 0.05 / 0.02 | 2.14 | 8,695 |
| Poisson–GPD | magnitude strata | 10,000 | 0.79 / 1.32 | 0.33 / 0.24 | 0.06 / 0.01 | 2.59 | 796 |
| | strata and site tilt | 10,000 | 0.30 / 0.32 | 0.25 / 0.14 | 0.08 / 0.03 | 2.57 | 570 |
| | strata and site tilt | 20,000 | 0.22 / 0.25 | 0.18 / 0.10 | 0.06 / 0.02 | 2.81 | 1,136 |

Magnitude strata alone make the basin precise but leave small sub-basins near or above the baseline (Joe Pool S010
and Trinity River S010; the Poisson–GPD design fails at Trinity River S010 at 10,000 events): which donor pattern
lands on a small sub-basin is still plain sampling. The tilt brings every sub-basin to a third of the baseline or
better at 10,000 events, at some cost at the basin. Poisson-year weights spread more than annual ones (largest weight
about 100 times the mean, Kish size about 5 % of the events) because one event's weight carries the stratum mass
of the event law; the cells still pass. The design search predicted each ratio from a pilot of 10⁶ rows; the
predictions were within 10 % in the annual mode but up to 42 % optimistic at AEP 0.001 in the Poisson modes, so the
measured replicates, not the pilot, are the result. The full tables, the design search and the predictions are in `verification/python/sst_parametric_importance_rainfall.py` and its receipt
`verification/python/receipts/sst_parametric_importance_rainfall.json`.

**Upper Trinity, routed flows.** The chosen designs were routed through the Upper Trinity model (45 record
water years, per-year initial conditions) and read with the water-year cell estimator under the ordinary normalization.
They were graded at the four headwater outflows and the Dallas floodway outlet, peak and 3-day flow. Reservoir pools
and interior flows are confounded by reservoir operations and state, and were reported only. Agreement is judged
against naive runs of about 100,000 events, the smallest that reads AEP 0.001 reliably:

| Mode | Design | Events | Worst SE over the 2,000-year baseline, AEP 0.01 / 0.001 | Largest graded $`\lvert z \rvert`$ |
|---|---|---|---|---|
| Nonparametric | site mixture | 20,000 | 0.44 / 0.15 | 3.66 (Bridgeport Inflow, AEP 0.005) |
| Atlas 14, annual strata | strata and site tilt | 10,000 | 0.34 / 0.26 | 1.98 |
| Atlas 14, Poisson years | strata (defensive bins) and site tilt | 10,000 | 0.91 / 1.18 | 2.82 |

In the Poisson-year mode the bin proposal mixes a tenth of the nominal bin masses into the equal shares, which bounds
a bin's weight by 10. With equal bins alone, the lowest bin (half the event mass) carried a weight of 20 on 2.5 % of the
draws, and the frequent end of the smallest headwater read low ($`|z|`$ up to 4.3 at AEP 0.5).

The Poisson-year importance runs first read Bridgeport Inflow and Elm Fork J010 at AEP 0.001 about twice the naive
run's value. A second, independent naive run of 100,000 events sided with importance sampling at Elm Fork J010, so
the first naive tail there was a low draw. At Bridgeport Inflow the importance runs remain two to three standard errors
above the two naive runs pooled. The annual strata depart from the Poisson years above about the 2-year flow, because
an annual year routes only its largest storm; the two layouts converge at AEP 0.01 and rarer. The routed runs, their
comparisons and the report are made by the study harness.

**Dummy dam breaches.** Every dam was given a fragility curve stepping from 0 to 0.10 over the 0.1 ft below normal
pool, with a piping breach at its capacity. Its annual probability of failure was read from the no-breach pools,
integrating each year's failure probability exactly over the capacity law. The importance designs agree with the
100,000-event naive runs at every dam ($`|z| \le 2.6`$; system 0.598 against 0.600 nonparametric, 0.595 against 0.599
Atlas 14). Reading the APF from breach latches that only two to eleven events share biases it low through the concave
Poisson link. A breach recording target that counts failures per location is planned.

## References

1. E. Veach and L. J. Guibas, "Optimally combining sampling techniques for Monte Carlo rendering," in *Proc. 22nd
   Annu. Conf. Computer Graphics and Interactive Techniques (SIGGRAPH '95)*, 1995, pp. 419–428,
   doi: 10.1145/218380.218498.
2. A. Owen and Y. Zhou, "Safe and effective importance sampling," *J. Amer. Statist. Assoc.*, vol. 95, no. 449,
   pp. 135–143, 2000, doi: 10.1080/01621459.2000.10473909.
3. T. Hesterberg, "Weighted average importance sampling and defensive mixture distributions," *Technometrics*,
   vol. 37, no. 2, pp. 185–194, 1995, doi: 10.1080/00401706.1995.10484303.
