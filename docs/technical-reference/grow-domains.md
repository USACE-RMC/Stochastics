# GROW transposition domains

GROW (homogeneous region growth, `stochastics.domain.grow`) decides which placements of a basin's mask belong to its
storm-transposition domain. The how-to is the guide [Growing a transposition domain](../guides/grow-domains.md);
the API is [stochastics.domain.grow](../reference/grow.md).

The method follows Hosking and Wallis (1997): form a region from site characteristics, test the region formed with
the heterogeneity measure, and fit the regional distribution. The region is grown round one target, the basin, as a
region of influence (Burn 1990). Two limits come from storm-transposition practice and apply before any statistic is
read: storms are not moved across a major orographic barrier (Schreiner and Riedel 1978; World Meteorological
Organization 2009), and a moved storm is not rescaled by more than a stated ratio.

**Status: experimental.** The rule was graded against lines fixed before the runs (section 5). It passes every line
on one synthetic field and every line but one on the other, where a homogeneous region is kept whole in 67.8 % of
worlds and more than 70 % had to be shown. By the verdict rule set beforehand the domain method is not qualified:
`domain.method: grow` is refused without `domain.experimental: true`, and the domain and the regional parent read on
it are labelled `unqualified`. The coverage of the parent's 90 % bounds is shown above 85 % on both fields.

## 1. Mathematical formulation

**Placements and hard barriers.** A placement $`p`$ shifts the basin's cell-weight mask $`\{(c, w_c)\}`$ by a whole
number of cells. A hard barrier $`B`$ (a closed region of published units, opened by one cell where the basin crosses
it) gives each grid cell its fraction $`o_c`$ outside $`B`$, and each placement its spill share

```math
s_p = \frac{\sum_c w_c\, o_{c + p}}{\sum_c w_c}. \qquad (1)
```

A placement with $`s_p \gt s_{\max}`$ (default 0.10) is behind a wall. The region within the walls, $`A`$, is the set of
placements with $`s_p \le s_{\max}`$ that are 8-connected to the basin's own placement through such placements. At
$`s_{\max} = 0.1`$ a 50 % difference across a divide moves a basin average by at most about 5 %. With several hard
barriers a placement must lie inside each: $`o_c`$ is the largest of the barriers' fractions. The reference disc $`R`$ is
the one basin area of placements nearest the basin, by distance through $`A`$; it is always in the domain.

**Sites and samples.** Sites are the placements on a lattice anchored at the basin. Each keeps its $`\lambda Y`$
largest declustered 72-hour basin-average depths over $`Y`$ water years ($`\lambda`$ events a year), their water months,
the share of each event's depth that fell on its wettest day, and storm-width readings at the lags $`h`$ (the mean
over the four neighbours at lag $`h`$ of the log ratio of the neighbour's depth to the site's, each over its own
threshold). A site's sample for the frequency statistics is its annual-maximum series $`x_{i,1}, \dots, x_{i,n_i}`$.

**The similarity surface.** Three storm characteristics are read on each site's own record and a fourth, the level,
on the catalog's normal grid; none is an L-moment ratio of the annual maxima, so the region is formed on one set of
quantities and tested on another (Hosking and Wallis 1997, section 4.1.2). Each reading is averaged over the sites within the walls inside a disc of
$`a`$ basin areas (default 2) round the site, which is written with a tilde below; the basin's own value, subscript
$`b`$, is the averaged reading at its own site. Each distance is in units of its tolerance:

```math
\begin{aligned}
d^{\text{season}}_i &= \frac{\tfrac12 \sum_{m=1}^{12} |\tilde f_{i,m} - \tilde f_{b,m}|}{t_{\text{season}}}, &
d^{\text{width}}_i &= \frac{|\ln (\tilde L_i / \tilde L_b)|}{\ln t_{\text{width}}},
\\ d^{\text{day}}_i &= \frac{|\tilde q_i - \tilde q_b|}{t_{\text{day}}}, &
d^{\text{level}}_i &= \frac{|\ln \rho_i|}{\ln t_{\text{level}}}.
\end{aligned} \qquad (2)
```

$`f_{i,m}`$ is the share of the site's storms in water month $`m`$, so the season distance is the share of storms that
fall in other months than the basin's. $`L_i`$ is the storm correlation length, from $`\ln r = -h / L`$ fitted through
the origin at the lags. $`q_i`$ is the mean wettest-day share. The level depends on the depths the catalog will hold:

- **Normalized depths** (the default). $`\rho_i = N_b / N_i`$ is the normalization ratio, the factor a storm moved from
  the site to the basin is multiplied by: $`N_i`$ is the mean over the site's footprint of the normal grid the catalog
  is normalized by, and $`N_b`$ the same at the basin. The tolerance is the ratio cap, $`t_{\text{level}} = c`$ (default
  1.25), so a site is a candidate only where $`1/c \le \rho_i \le c`$. The level is read on a normal grid or not at
  all: a call that gives no ratio reads no level and no cap, and so does one with the cap removed.
- **Raw depths.** $`\rho_i = \tilde m_b / \tilde m_i`$, the basin's mean annual maximum over the site's on the record
  itself, and $`t_{\text{level}} = 1.10`$: the mean annual maximum within 10 % of the basin's.

**Why the level belongs in the surface.** Hosking and Wallis (1997, section 4.1.2) keep the at-site statistics, the
L-moment ratios of the frequency data, for testing a region, and form it from site characteristics. Their own
regions for U.S. precipitation totals are formed from location, elevation, the mean annual precipitation and two
measures of seasonality (their chapter 9, after Guttman 1993). The level is a characteristic of that kind. Under
the index-flood model a site's quantile function is $`Q_i(F) = \mu_i\, q(F)`$: homogeneity says the growth curve $`q`$ is
common and leaves the index $`\mu_i`$ free. The level compares the index at two places. It is not a measure of
dispersion or of shape, and the test cannot see it: $`t`$, $`t_3`$ and $`t_4`$ are ratios, unchanged when a site's sample is
multiplied by any constant, so $`V`$ and $`H_1`$ of equation (6) read the same whatever the sites' levels are.

What the level is read on decides how far it is independent of the test:

- NOAA Atlas 14 is a published precipitation-frequency climatology fitted to gauge records. It is known before the
  storm record is opened, so it is a site characteristic in the strict sense. Its 100-year depth is the index times
  the growth factor at an annual exceedance probability of 0.01, so it also brings each place's published growth
  curve into the forming of the region, from a source independent of the record tested.
- The mean annual maximum of the record itself (the normal grid `aorc-mean`, read where Atlas 14 does not reach, and
  the level of raw depths) is a statistic of the same sample as the L-CV. In a skewed sample a large year raises both
  the mean and the L-CV, so screening on this mean removes a little of the spread $`H_1`$ measures. The mean is taken
  over a footprint and then over a disc of $`a`$ basin areas, which leaves little of one site's sampling error in it,
  and section 5 measures what remains: the rate at which homogeneous worlds read $`H_1 \ge 1`$ when the level is read
  on their own record.

Removing the level changes nothing in $`H_1`$, in the regional L-moment ratios or in the regional parent, which are
all free of scale. It changes the catalog. Storm transposition moves depths, not growth factors. A catalog of
normalized depths multiplies a storm moved from site $`i`$ by $`\rho_i`$, and over the Duwamish domain grown with no
cap $`\rho`$ runs from 0.44 to 2.37 (section 5.6): without the cap a domain can hold storms from a climate with half
or twice the basin's rainfall, rescaled to fit. A catalog of raw depths carries a level difference straight into the
basin's frequency curve, and a region of wetter sites with the basin's L-CV passes $`H_1`$. The level is kept because
it guards the one assumption of transposition that the heterogeneity measure cannot test.

Where the caller gives each site's mean footprint elevation $`z_i`$, a fifth distance $`|z_i - z_b| / t_z`$
($`t_z`$ = 500 m) is read. A site's dissimilarity is its largest distance,

```math
D_i = \max_k d^k_i, \qquad (3)
```

and a site within the walls is a **candidate** when $`D_i \le 1`$.

**Soft barriers and the order of joining.** A soft barrier does not make a site a non-candidate. It lengthens the
way across it: with $`s^{\text{soft}}_i`$ the share of the site's footprint across the soft barrier and $`\pi`$ the
penalty (default 1),

```math
J_i = D_i + \pi\, s^{\text{soft}}_i. \qquad (4)
```

The candidates join the region in order of their cost distance from the reference disc. A step between 8-connected
candidate sites $`i`$ and $`j`$ of length $`\ell_{ij}`$ (one lattice spacing, or $`\sqrt 2`$ of it) costs

```math
c_{ij} = \ell_{ij} \left( 1 + \tfrac12 (J_i + J_j) \right), \qquad (5)
```

and a site's cost $`C_i`$ is the cheapest path to it from any reference site, through candidates only. The sites sorted
by $`C_i`$ define a nested family of regions $`G_1 \subset G_2 \subset \dots \subset G_N`$, $`G_n`$ the first $`n`$ sites:
each is connected, holds the basin, stops at the walls, passes round a patch of unlike storms and need not be centred
on the basin. A candidate no path reaches is left out. This is the region of influence of Burn (1990) with the
distance of equation (5) in place of a Euclidean distance in attribute space, and the best-first growth of the SLAM
method (`stochastics.domain`).

**The heterogeneity test.** For a region $`G`$ with site L-moment ratios $`t^{(i)}`$ (L-CV), $`t_3^{(i)}`$, $`t_4^{(i)}`$ and
record lengths $`n_i`$, Hosking and Wallis's measure is

```math
V = \left[ \frac{\sum_{i \in G} n_i\, (t^{(i)} - t^R)^2}{\sum_{i \in G} n_i} \right]^{1/2}, \qquad
H_1 = \frac{V - \mu_V}{\sigma_V}, \qquad (6)
```

with $`t^R`$ the record-length-weighted regional L-CV, and $`\mu_V`$, $`\sigma_V`$ the mean and standard deviation of $`V`$
over simulated homogeneous regions: every site drawn at its own record length from the four-parameter kappa
distribution fitted to the regional $`(1, t^R, t_3^R, t_4^R)`$. $`H_2`$ and $`H_3`$ are the same construction on the
distance in $`(t, t_3)`$ and $`(t_3, t_4)`$. A region is acceptably homogeneous for $`H_1 \lt 1`$, possibly heterogeneous for
$`1 \le H_1 \lt 2`$ and definitely heterogeneous from 2 (Hosking and Wallis 1997, section 4.3).

Lattice sites a few kilometres apart share their storms, and intersite correlation lowers $`V`$'s spread under
independence and so biases $`H`$ (Hosking and Wallis 1997, section 4.3.6; Castellarin, Burn and Brath 2008). The
simulated regions therefore carry the sites' dependence: the draws are joined by a Gaussian copula whose correlation
matrix is the sites' correlation in normal scores, repaired to positive definite (`homogeneity.regional_test`,
`correlated=True`).

**The domain and its envelope.** The family is tested on a ladder of $`r`$ sizes (default 12), equal shares of the
reachable candidates, $`n_k = \mathop{\mathrm{round}}(k N / r)`$, none below the reference disc, from the largest down to
the first with $`H_1 \lt h_a`$ (default 1). The edge is then placed between that region and the one refused before it
by $`b`$ bisections (default 3). A region that cannot be tested (too few sites the test can use, or a measure that
is not a number) is passed over on the ladder and counted as refused in a bisection; either way the domain can only
be smaller for it. The **domain** is the largest region accepted. The **envelope** is the largest region
tested with $`H_1 \lt h_e`$ (default 2). When no region is accepted the domain is the reference disc and the record says
so (`domain.accepted` false).

Every placement of the native grid takes the answer of its nearest lattice site; a placement behind a wall is left
out, the reference disc is added, and the domain is the 8-connected component that holds the basin's own placement.

**The screen.** The discordancy $`D_i`$ of each tested site (Hosking and Wallis 1997, equation 3.3, critical values of
their Table 3.1) is reported for the whole candidate region and for the domain. A discordant site is not removed on
$`D_i`$ alone (their section 3.2).

**The regional parent.** The domain's regional distribution is the GEV fitted to the record-length-weighted regional
L-moment ratios of all its sites, with mean 1 (the regional L-moment algorithm, Hosking and Wallis 1997, section
6.2). Its growth factor at annual exceedance probability $`p`$ is $`q(p)`$. Hosking and Wallis's $`Z`$ for the GEV is
reported; it does not choose the family. The bounds follow their section 6.4: regions are simulated from the fitted
GEV at the sites' record lengths and dependence, the algorithm is run on each, and with $`r_{(\cdot)}`$ the quantiles
of the ratio of simulated estimate to truth the 90 % bounds are

```math
\left[ \frac{q(p)}{r_{0.95}},\ \frac{q(p)}{r_{0.05}} \right]. \qquad (7)
```

**The sites simulated, and what joins them.** Hosking and Wallis simulate every site of the region, joined by a
multivariate normal distribution with the sites' correlation (a Gaussian copula). Basin-average storm depths on a
lattice depart from that picture in two ways, and each makes such bounds too narrow; section 5 measures by how much.

*Overlapping footprints.* A site's depth is the mean over a footprint of one basin area, so the footprints of
neighbouring lattice sites overlap and their annual maxima are in part the same rain. The number of sites then
overstates the record, and with more sites than years their correlation matrix cannot be estimated. The bounds are
therefore simulated on the domain's sites one basin side apart, in rows and columns counted from the basin's own
site: every $`\mathop{\mathrm{round}}(\sqrt{A_b} / \Delta)`$-th lattice site, $`A_b`$ the basin's area and $`\Delta`$ the
lattice spacing (`build.bound_sites`). Their footprints do not overlap, and what joins them is the storms' own
extent and the year's weather. The ratios $`r`$ these sites give are applied to the growth curve of all the domain's
sites, as equation (7) is written. The curve of all the sites is at least as accurate as the curve of the spaced
ones, so the bounds err on the wide side. A domain too small to hold a second such site is simulated as the basin's
own site alone, and its bounds are those of one footprint's record.

*Dependence in the upper tail.* Under a Gaussian copula the largest values of two sites coincide no more often than
their correlation implies for middling values, and in the limit not at all: it has no tail dependence. Annual maxima
of sites a basin side apart often come from the same large storm, and a wet year is wet across the region. The
spaced sites are therefore joined by a t copula (Demarta and McNeil 2005). With $`\mathbf z \sim N(\mathbf 0, P)`$ and
an independent $`s \sim \chi^2_\nu`$, drawn once for each simulated year and shared by every site,

```math
u_i = T_\nu\!\left( \frac{z_i}{\sqrt{s / \nu}} \right), \qquad x_i = Q(u_i), \qquad (8)
```

where $`T_\nu`$ is the Student t distribution function and $`Q`$ the fitted GEV's quantile function. A small $`s`$ makes
the year large in size at every site together; $`\nu \to \infty`$ is the Gaussian copula. The correlation is read
from Kendall's tau over each pair's common years, $`P_{ij} = \sin(\pi \tau_{ij} / 2)`$, which holds for a t copula of
any $`\nu`$ where the correlation of normal scores does not (Lindskog, McNeil and Schmock 2003), and the matrix is made
positive definite by raising its eigenvalues below $`10^{-6}`$ to that floor and rescaling to a unit diagonal
(Rebonato and Jäckel 1999; `homogeneity.rank_correlation`). The degrees of freedom maximize the pairwise log
likelihood

```math
\ell(\nu) = \sum_{i<j} \sum_{y} \ln c_\nu\big( u_{i,y},\, u_{j,y};\, P_{ij} \big), \qquad (9)
```

over the fixed grid 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100 and $`\infty`$, with $`u_{i,y}`$ the site's rank in year $`y`$
over $`n_i + 1`$ and $`c_\nu`$ the density of the bivariate t copula, the Gaussian copula's at $`\infty`$
(`homogeneity.copula_freedom`). Equation (9) is a composite likelihood (Lindsay 1988; Varin, Reid and Firth 2011):
it uses only the bivariate margins, which a record of a few dozen years can estimate. The joint density of twenty or
more sites cannot be used on 45 years: with as many correlations as the record has values, it reads a small $`\nu`$
in data that are Gaussian. The record names the sites simulated, their spacing, the copula and $`\nu`$
(`parent.simulated_sites`, `parent.spacing_km`, `parent.copula`, `parent.freedom`).

The heterogeneity test keeps its own simulation as described above: thinned sites and a Gaussian copula. A shared
yearly scale moves every site's L-CV together, and $`V`$ measures their spread about the regional mean, so the test is
less exposed to it than the growth curve is; section 5 gives the rates at which homogeneous worlds are refused.

**What the search controls.** $`H_1`$ chooses the size of the domain, so the search is a sequence of tests and its
error rates are those of the sequence, not of one test. The family $`G_1 \subset \dots \subset G_N`$ is fixed by the
walls, the similarity surface and the cost distance before any L-moment ratio of the annual maxima is read. The
hypotheses "$`G_n`$ is homogeneous" are nested: if a region is homogeneous, so is every region inside it. For nested
hypotheses tested in a fixed order from the largest, each at its own level, the closure principle (Marcus, Peritz
and Gabriel 1976) gives the family-wise error without a correction for the number of regions tested. With $`G_m`$ the
largest region on the ladder that is homogeneous, the domain can be smaller than $`G_m`$ only if the search reaches
$`G_m`$ and refuses it, so

```math
\Pr(\text{domain} \subsetneq G_m) \;\le\; \Pr\!\big(H_1(G_m) \ge h_a \mid G_m \text{ homogeneous}\big) = \alpha(h_a), \qquad (10)
```

whatever the number of rungs and bisections; a bisection only tries regions larger than one already accepted.
$`\alpha(1)`$ is 0.16 where $`H_1`$ is standard normal under homogeneity, and the record gives its simulated value for
the family at hand as one less `selection.whole_kept`.

The other error, keeping sites that differ, is not set by $`h_a`$. It is the power of $`H_1`$, which depends on the size
of the difference, the share of the sites that carry it and the record length, and is low for moderate differences
and for strongly skewed parents (Viglione, Laio and Claps 2007). Every region tested above the true edge is one more
chance of accepting a region that holds sites that differ, which is why the family is tested on a short ladder and
not at every size. Region-of-influence methods have used a homogeneity test as the stopping rule of the growth since
Zrinji and Burn (1994); the domain it gives is the largest region the test does not refuse, which is a weaker
statement than a region shown to be homogeneous. Section 5 measures the power.

**What the domain's $`H_1`$ is worth.** The domain is the first region accepted, so its $`H_1`$ is below $`h_a`$ by
construction. Under a homogeneous family the $`H_1`$ reported is not standard normal: nothing at or above $`h_a`$ is ever
reported, and its mean lies below zero. It is the statistic of a region chosen by the same statistic (Fithian, Sun
and Taylor 2014), and it cannot be read on Hosking and Wallis's scale as evidence that the domain is homogeneous.

The record therefore reads the domain's $`H_1`$ a second time, against the search itself (`build.selection`). The whole
family is simulated homogeneous: every site that any region of the search can be tested on is drawn at its own years
from one kappa distribution, fitted to the regional L-moment ratios of the largest region, through a Gaussian
copula. These sites outnumber the years, so their pair correlations in normal scores, $`r_{ij}`$, form a matrix of rank
below the number of years, and regions simulated from it vary together more than the sites do. The mean over the
pairs in the same distance bin, $`\bar r_{ij}`$, removes that, and with it any dependence that does not follow
distance alone. The correlation used lies between the two (Schäfer and Strimmer 2005),

```math
r^{*}_{ij} = w\, \bar r_{ij} + (1 - w)\, r_{ij}, \qquad
w = \min\!\left( 1,\ \frac{\sum_{i<j} (1 - r_{ij}^2)^2 / (n_{ij} - 1)}{\sum_{i<j} (r_{ij} - \bar r_{ij})^2} \right), \qquad (11)
```

with $`n_{ij}`$ the pair's common years: the weight of the distance mean is the share of the pairs' departure from it
that sampling error accounts for (`homogeneity.shrunk_correlation`, made positive definite as above). In each
simulated world $`w`$ the $`V`$ of every region is computed and standardized over the worlds, and the search is run as it
is run on the record: the same ladder, acceptance and bisections, through the same function (`build.search`). Let $`H^{(w)}_{\text{sel}}`$ be the $`H_1`$ of the region world
$`w`$ stops at, $`+\infty`$ where it accepts none, over $`M`$ worlds. The selection-aware value is the normal score of the
domain's $`H_1`$ among them,

```math
H_1^{\text{sel}} = \Phi^{-1}\!\left( \frac{\#\{w : H^{(w)}_{\text{sel}} < H_1\}
+ \tfrac12\, \#\{w : H^{(w)}_{\text{sel}} = H_1\} + \tfrac12}{M + 1} \right). \qquad (12)
```

Under a homogeneous family $`H_1^{\text{sel}}`$ is standard normal whatever the search did, so the readings of 1 and 2
mean on it what they mean on the $`H_1`$ of one region fixed in advance. Where the family is kept whole and $`H_1`$ is
well below $`h_a`$, little was selected and $`H_1^{\text{sel}}`$ is close to $`H_1`$. Where $`H_1`$ cut the family and the
bisections placed the edge, the domain's $`H_1`$ sits just under $`h_a`$ and $`H_1^{\text{sel}}`$ reads near or above 1: a
domain grown to the edge of acceptance holds at its fringe about as much heterogeneity as the test lets through, and
the record says so. Where no region is accepted there is no domain $`H_1`$ to read: the record holds no
`h1_selected` and no `cut_p`, and the refusal itself is the signal.

Two shares are read from the same worlds. `whole_kept` is the share that keep the largest region, one less the
$`\alpha`$ of equation (10). `cut_p` is the share whose domain is no larger than the one found: the significance of the
cut, with the domain's size as the statistic. A small `cut_p` says the sites left out were left out for cause. A
large one says a homogeneous family is cut this far often, and the domain may be smaller than it need be.

These worlds take the family's order as fixed. The storm characteristics behind the order are read on the same
record as the annual maxima, so the order is not strictly independent of the L-CVs. Section 5 measures what that
leaves, in synthetic worlds where the storm record is drawn anew and the whole rule is run on each.

**What the search does to the parent.** The regional L-moment ratios are fitted on the region the search chose.
Under homogeneity the search chooses on the spread of the sites' L-CV about their mean, which says little about the
mean itself, so the choice is not expected to bias the growth curve; where the family is not homogeneous the fringe
the test let through does. The bounds of equation (7) are for the region taken as given and do not carry the
search. Section 5 gives the parent's bias, its error and the coverage of its bounds with the search in the loop,
for the worlds the search kept whole beside the worlds it cut.

**Where the method departs from Hosking and Wallis.** Each departure is argued where it is introduced; they are
gathered here.

1. *The region is grown round one target, not clustered.* Their section 4.1 forms regions by cluster analysis of site
   characteristics. A transposition domain is the region of one basin, so it is grown as a region of influence (Burn
   1990; Zrinji and Burn 1994; Gaál, Kyselý and Szolgay 2008), on site characteristics as they require.
2. *The level is one of the characteristics*, read on the catalog's normal grid (their section 4.1.2 and the
   argument above).
3. *$`H_1`$ is a stopping rule.* They test a region once it is formed and adjust it by judgement (their section 4.4).
   Here the test chooses among nested regions fixed beforehand, which equation (10) covers, and the domain's own $`H_1`$
   is read again against the search (equation 12).
4. *The simulated regions are correlated.* Their $`H`$ assumes independent sites and they note the bias of correlation
   (their section 4.3.6); lattice sites are strongly correlated, so the simulation carries it (Castellarin, Burn and
   Brath 2008).
5. *No site is removed on discordancy.* $`D_i`$ is reported, as their section 3.2 advises against removal on $`D_i`$
   alone; the walls, the tolerances and $`H_1`$ decide membership.
6. *The family is fixed.* Their chapter 5 chooses the family by $`Z`$. The parent is the GEV, the annual law of a
   Poisson process of generalized Pareto exceedances, which is how the catalog's storms are counted; $`Z`$ is reported.
7. *The bounds are simulated on spaced sites joined by a t copula* (equations 8 and 9), where their section 6.4
   simulates every site through a multivariate normal.

**Stability.** The rule is run again on $`B`$ subsamples (default 100) of a share $`\phi`$ (default 0.8) of the water
years, drawn without replacement so no year is tied. A placement's **membership** is the share of subsamples whose
domain holds it.

**What sets each edge.** For each of eight bearing sectors the record counts the lattice sites along the domain's
edge by what holds them out: a wall, the ratio cap, a tolerance (and which), the edge of the data, a break in the
candidates, or $`H_1`$. The sector's edge is set by the largest count. A site held out by $`H_1`$ that lies across a soft
barrier is counted apart (`H1 at the soft barrier`).

**What normalization does and does not do.** Dividing a site's depths by a fixed normal changes its scale and leaves
its L-moment ratios as they were. Normalization therefore makes the level alike and does nothing to the growth
curve: $`H_1`$ reads the same on raw and normalized depths. Removing the walls, the cap and the similarity surface
(`walls=False`, `similarity=False`) leaves $`H_1`$ alone to bound the domain, which shows what each constrains
(section 5).

## 2. Numerical implementation

- The spill shares of every shift are computed at once, one slice window per mask cell (`layout.layout`); the
  distances through $`A`$ are shortest paths by Dijkstra's algorithm over the 8-connected placements
  (`layout.geodesic_km`).
- Exceedance tables keep a peak when its 72-hour window is larger than every window up to three days before and no
  smaller than any up to three days after, so of tied windows the earliest is the peak
  (`exceedances.exceedance_tables`, the tie rule of `stochastics.gridded.decluster`).
- A characteristic is read on any set of water years from per-year sums (`similarity.Summaries`), so the subsamples
  of the membership do not reread the tables. The smoothing is a sparse matrix of ones over the sites within the
  radius (`similarity.smoothing`).
- The order of joining is one multi-source Dijkstra run from the reference sites (`similarity.join_order`); ties in
  cost are broken by site index, the cost rounded to a millimetre.
- **Test sites.** A region's test reads at most `homogeneity_sites` sites (default 100). Sites are thinned by halving
  levels anchored at the basin: level $`2j`$ keeps the sub-lattice of stride $`2^j`$, and an odd level keeps the
  checkerboard of the even level below it (`similarity.thinned_sites`). The level is the first at which the largest
  region holds no more than the cap, and every smaller region of the family is tested at that level, so a smaller
  region's test sites are a subset of a larger one's and $`H_1`$ does not jump between rungs because the tested set
  changed. The level is lowered only when a region would be tested on fewer than half the cap, so the sites a region
  is tested on depend on the region alone, never on the regions tested before it. A lattice of
  half the spacing holds the same sites two levels up, so two lattices test the same sites wherever both are thinned.
- **The search read against itself.** The rule and its replay walk the family through one function
  (`build.search`). The replay simulates the union of the sites of every region the search can test: the rungs and
  every midpoint a bisection between two neighbouring rungs can reach (`similarity.search_sizes`, 89 regions at the
  defaults). One set of $`M`$ = `homogeneity_simulations` worlds serves every region (`homogeneity.nested_null`), so
  the dependence between the $`H_1`$ of overlapping regions is the family's own. It is run once, on the whole record,
  not on the subsamples, and costs about as much as three of the search's own tests.
- The L-moments, the kappa and GEV fits, the Cholesky factor, the eigenvalues, Kendall's tau, the normal, Student t,
  binomial and gamma functions and the random draws (the multivariate normal and the multivariate t of equation 8)
  are RMC.Numerics (`stochastics.domain.grow.homogeneity`). A simulated region the kappa
  cannot be fitted to is dropped and counted. SciPy remains for what Numerics does not hold: the sparse matrices, the
  shortest paths, the image filters (the labels of connected cells, the running maximum of the declustering) and the
  nearest-neighbour searches.
- Every draw is a named stream of the build's `master_seed` (`domain.grow.seed` in a study;
  `stochastics.random.generator`):
  `region.homogeneity/...` for the simulated regions (`.../search/<m>` for the worlds of the search),
  `grow/subsample/<b>` for the subsamples of years. The Numerics generator gives a uniform of exactly zero once in
  $`2^{32}`$ outputs, and the sampler reads it as a standard normal of −38.5, which a correlated draw spreads over the
  sites of its year. A simulation whose generator would give one is drawn from the next seed of its stream in its place
  (`.../<m>/again`); at 80 sites and 45 years that is four regional tests in ten thousand. The same
  settings and seed give a byte-identical `record`, and the record names its placements by their SHA-256
  (`domain.placements_sha256`).
- The domain handed to a catalog is the set of kept placement indices (`layout.placement_region`), never a polygon
  rasterized again.
- A study names its barriers in `domain.grow.barriers`, each with `layer`, `field`, `codes`, `kind` (`hard` or
  `soft`) and `union_basin`. The search grid is planned on the first; every barrier is opened only where the basin
  crosses it (`build.buffer_barrier`, scope `local`). A search grid records its barrier with its layer's SHA-256
  (`barrier.layer_sha256`), and the domain step refuses a grid planned on another barrier, so the strip a grid
  sampled is the strip the build reads.
- A study opts in to the method with `domain.experimental: true` (`recipe.options.DomainSettings`); without it a grown
  domain is refused, and with it the build record and the regional parent's record carry `experimental: true` and
  `qualification: "unqualified"`. `stochastics.study.sst_steps.grow_domain.run`, which builds a domain outside a
  study file, asks for no opt-in and writes the same two labels; `stochastics.domain.grow.build.record` itself does not.
- The study's domain step writes the build record as `stochastics.domain-build` 2.0 (`domain_build.json`) and the
  region as `stochastics.grow-region` 1.0 (`region.npz`, [Data contracts](../contracts.md) Section 45): the
  placements, the qualification, the regional ratios, the sites' annual maxima and their record-length weights, which
  the regional parent reads.
- `diagnostics.diagnose` scores any set of placements (a SLAM domain, a hand-drawn polygon) on the same measures:
  the placements behind a hard barrier, $`H_1`$, $`H_2`$, $`H_3`$, the discordancy, each characteristic's distance from the
  basin, the normalization ratios, the effective number of independent sites and a Mann-Kendall test of the regional
  series.

## 3. Parameters

| Symbol | Setting | Meaning | Default |
|---|---|---|---|
| | `barriers` | the barrier units, each `hard` or `soft` | none |
| $`s_{\max}`$ | `share` | largest footprint share across a hard barrier | 0.10 |
| | `normalized` | the catalog's depths are normalized (the level is the ratio on its normal grid) | true |
| $`c`$ | `ratio_cap` | largest normalization ratio, and one over the smallest; `null` removes it | 1.25 |
| $`t_{\text{season}}`$ | `tolerance_season` | share of storms in other months | 0.10 |
| $`t_{\text{width}}`$ | `tolerance_width` | ratio of storm correlation lengths | 1.25 |
| $`t_{\text{day}}`$ | `tolerance_day_share` | difference in the wettest day's share of the 72-hour depth | 0.10 |
| $`t_{\text{level}}`$ | `tolerance_level` | ratio of mean annual maxima, raw depths only | 1.10 |
| $`\pi`$ | `soft_penalty` | cost added per unit of footprint across a soft barrier | 1 |
| $`a`$ | `smoothing_areas` | the disc each characteristic is averaged over, basin areas | 2 |
| $`r`$ | `rungs` | regions of the family tested | 12 |
| $`b`$ | `refinements` | bisections that place the edge | 3 |
| $`h_a`$ | `h_accept` | the domain is the largest region with $`H_1`$ below this | 1 |
| $`h_e`$ | `h_envelope` | the envelope is the largest region with $`H_1`$ below this | 2 |
| | `homogeneity_sites` | most sites a region is tested on | 100 |
| | `homogeneity_simulations` | simulated regions behind $`H`$, $`Z`$, the search's null and the parent's bounds | 500 |
| $`B`$ | `sampling_resamples` | subsamples of water years behind the membership | 100 |
| $`\phi`$ | `subsample` | share of the years in each subsample | 0.8 |
| $`\lambda`$ | `rate` | events a year each site keeps | 10 |
| | `lattice_km` | site spacing, a whole number of cells | 8 km |
| | `seed` | the seed of every draw (`master_seed` in `build.Settings`) | 0 |

`build.Settings` also holds `tolerance_elevation_m` (500 m, read only where elevations are given), `sectors` (8) and
the switches `walls` and `similarity`, which a study leaves on.

**The ratio cap's default.** The default was chosen on the hand-drawn domains of six earlier studies. They are not
published, so the figures of this paragraph are the reason for the choice and cannot be checked from this repository;
section 5.6 shows the cap at work on three basins whose inputs are public. On those six domains the normalization
ratio ran from 0.50 to 2.10, and the heterogeneity of the cells inside a cap rose with the cap wherever the ratio was
read on a 100-year precipitation-frequency grid (at one study $`H_1`$ of 1.3, 2.1, 4.2 and 6.8 at caps of 1.1, 1.25,
1.5 and none). A cap of 1.5 left $`H_1`$ between 2 and 4 on three of the six; at 1.25 every study read 3 or below. No
cap alone gave $`H_1 \lt 1`$ on all six, so the cap is the outer guard and $`H_1`$ decides inside it. A study can set
another cap or remove it.

Depths enter the test only as ratios, so the unit system does not matter.

## 4. Assumptions and limitations

- **A hard barrier is stated, not found.** GROW never crosses one and never tests whether it should. Its units must
  be a closed region (an open crest line leaks round its ends). The demonstration of section 5 shows why it is
  needed: at a basin below a major crest, $`H_1`$ alone accepted a domain across the crest.
- **$`H_1`$ tests the L-CV.** $`H_2`$ and $`H_3`$ have little power (Hosking and Wallis 1997, section 4.3.5), and a record of
  a few decades cannot show two tails the same. A difference confined to the shape of the upper tail is not
  detected.
- **$`H_1 \lt 1`$ accepts a region; it does not prove sameness.** A minority of sites with a moderately different
  growth curve can remain in the domain. Section 5 gives how large a difference is left out, how often, and what the
  remainder costs the regional growth factor.
- **A homogeneous region is refused at the test's own rate.** By construction $`H_1 \ge 1`$ in about one homogeneous
  region in six, and the domain is then smaller than it could be (equation 10). Section 5 gives the area lost.
- **The domain's $`H_1`$ is low by construction.** Read `selection.h1_selected` beside it (equation 12). That value
  takes the family's order as fixed and the kappa and Gaussian-copula worlds as the null; it is a reading against
  exact homogeneity of the whole family, not an estimate of how much heterogeneity the domain holds.
- **The record is taken as stationary** over its water years, and the tolerances and the test read one duration,
  72 hours.
- **The parent's bounds are for the region taken as given.** They carry the sampling error of the regional
  L-moments with the sites' dependence; they do not carry the choice of the region. They are simulated from the
  fitted GEV, so they do not carry a wrong family either.
- **The bounds' dependence is estimated from the record.** The t copula's degrees of freedom are read from a few
  dozen years: data joined by a Gaussian copula read a finite $`\nu`$ about three times in four, which widens their
  bounds, and a record that happens to hold no large storm reads a light tail and a short upper bound (section 5).
- **A domain of a few basin areas has wide bounds.** They are simulated on the sites one basin side apart, one site
  where the domain holds no second, and so do not credit what the overlapping sites between them add.
- **The level is read on the catalog's normal grid, over the search area.** A study's own normal grid is built on
  its domain, after the domain step. The domain step therefore reads the same source over the whole search grid
  (`sst_steps.grow_domain.normal_ratio`): Atlas 14 at the study's duration and return period where it covers every
  placement within the walls, otherwise the mean annual maximum of the record by cell. The frequency grid of
  `aorc-ari` is fitted on the domain, so the mean stands in for it here. A study with `normal_grid.source: none`
  holds raw depths and is built on them. The record names what was read (`normal_grid`). A caller of `build` passes
  the ratio of any normal grid, and with none no level is read.
- **Elevation is an input of `build` only.** The study step does not read a terrain model.
- `prepare` refuses a reference disc holding fewer than four lattice sites (a basin too small for its lattice) and
  sites off the lattice.
- A hand-drawn study domain is never an input; `record` takes one only to draw it beside the result.

## 5. Verification

The rule is checked in two ways: on synthetic worlds whose truth is planted, where a claim can be tested, and on
three study basins, where it can only be shown. The lines below, their null hypotheses, their pass values and their
sample sizes were fixed in writing before the graded runs; no line was regraded after them. A line that failed is
reported as failed.

### 5.1 Design

**The worlds.** `synthetic_env` draws a storm record of 45 water years: storms with centres uniform over the region,
a footprint of random length, a log-normal magnitude, a month from a seasonal cycle, and more storms everywhere in a
wet year. Each lattice site keeps its largest storm depths, and every kept depth is mapped through the field's own
exceedance rate, known in closed form, to one generalized Pareto law. A record is then a random sample of one
Poisson process of generalized Pareto exceedances whose sites share their wet years, their large storms and the
dependence of neighbours, and the true growth curve is known exactly (`planted_growth`). The geometry is planted too:
a square basin, an ellipse of like climate around it (the soft barrier) and a north-south divide (the hard barrier).
Two fields are run: `kanawha-like` (a basin 176 km a side, the divide 360 km east of its centre, a parent with shape
$`k = 0.03`$) and `upper-trinity-like` (128 km a side, a narrower ellipse, the divide 160 km west of the centre, a
heavier tail, $`k = -0.075`$). World $`i`$ takes the seed $`41{,}000{,}000 + i`$ for its storm record and for the rule.
Every arm of a world runs the whole rule on that record: the similarity surface, the order, the ladder, the search,
the parent and its bounds.

**The arms.** The homogeneous arm (no planted difference) runs on 2,000 worlds a field. Thirteen arms run on the
first 500. In four, the half of the sites farthest from the basin takes another growth curve at the same mean annual
maximum: its 1 % growth factor is multiplied by $`1.05^{s}`$ for a step of $`s = 1, 2, 3, 4`$; two more step a quarter
of the sites by 2 and by 4. In three, the outer half is stepped by two tolerances in the storm season, the storm
width or the level. The homogeneous world and the step of 2 are repeated on a lattice of twice the spacing, and the
homogeneous world and the level step on raw depths. Two arms repeat the first 100 worlds with 30 subsamples of
years. Arms are paired by record.

**How a line is graded.** Each graded line is a requirement, and its null hypothesis is that the requirement fails.
The line passes only when that null is rejected at the 5 % level, one-sided: a share by the exact binomial test, a
mean by its one-sided 95 % normal bound over worlds, an invariant by holding in every world. A line with several
parts passes when every part does (an intersection-union test, Berger 1982, which needs no correction for
multiplicity). A run too small to reject the null fails the line. Where a rate is compared with a nominal rate the
limit is 1.5 times the nominal (the liberal criterion of Bradley 1978).

**The verdict rule**, also fixed beforehand. The domain method is qualified only if lines 1, 3, 4, 5, 6, 7, 9 and 11
pass on both fields and the four lines of the study basins hold. The parent's bounds are graded apart from it, by
line 9b: failing there labels the bounds approximate and does not fail the domain method.

### 5.2 The graded lines of the domain method

| Line | Requirement | Passes when | `kanawha-like` | `upper-trinity-like` |
|---|---|---|---|---|
| 1 | The domain holds the basin's placement and its reference disc | every build, and every subsample | 8,700 of 8,700, pass | 8,700 of 8,700, pass |
| 3 | No placement behind the hard barrier is in a domain | none in any build | 0 in 8,700 builds, pass | 0 in 8,700 builds, pass |
| 4a | A homogeneous region is kept whole in more than 70 % of worlds | a share at or below 0.70 rejected: from 1,435 of 2,000 | 1,628 of 2,000 (81.4 %), pass | 1,356 of 2,000 (67.8 %), **fail** |
| 4b | A homogeneous world keeps more than 90 % of the region on average | lower 95 % bound of the mean above 90 % | mean 92.5 %, bound 91.7 %, pass | mean 90.6 %, bound 89.7 %, **fail** |
| 5 | With a planted step in the growth curve, the domain's 1 % growth factor is within 3 % of the truth on average and closer than the reference disc's | section 5.3 | pass at every step | pass at every step |
| 6 | A step of two tolerances in the season joins in fewer than 1 % of worlds | a rate at or above 0.01 rejected: at most 1 of 500 | 0 of 500, pass | 0 of 500, pass |
| 6 | The same, in the storm width | as above | 0 of 500, pass | 0 of 500, pass |
| 6 | The same, in the level | as above | 0 of 500, pass | 0 of 500, pass |
| 7 | Domains on 16 km and 32 km lattices share at least 90 % of their placements in more than 90 % of pairs, homogeneous worlds | a share at or below 0.90 rejected: from 462 of 500 | 488 of 500 (97.6 %), pass | 483 of 500 (96.6 %), pass |
| 7 | The same, with a step of 2 in the growth curve | as above | 484 of 500 (96.8 %), pass | 465 of 500 (93.0 %), pass |
| 9 | The parent's growth factor is within 3 % of the truth on average, 10 % AEP | both one-sided 95 % bounds inside ±3 %; mean error (bounds) | −0.03 % (−0.07 to +0.01), pass | −0.01 % (−0.07 to +0.04), pass |
| 9 | 2 % AEP | as above | −0.34 % (−0.44 to −0.23), pass | −0.57 % (−0.72 to −0.41), pass |
| 9 | 1 % AEP | as above | −0.48 % (−0.62 to −0.34), pass | −0.84 % (−1.05 to −0.64), pass |
| 11 | In homogeneous worlds the selection-aware $`H_1`$ is 1 or more no more often than 1.5 times its nominal rate | a rate at or above 23.8 % rejected | 299 of 2,000 (15.0 %), pass | 356 of 2,000 (17.8 %), pass |
| 11 | The same, 2 or more | a rate at or above 3.41 % rejected | 47 of 2,000 (2.4 %), pass | 48 of 2,000 (2.4 %), pass |
| 11 | The cut probability is 0.16 or less | a rate at or above 24 % rejected | 283 of 2,000 (14.2 %), pass | 371 of 2,000 (18.6 %), pass |
| 11 | The cut probability is 0.05 or less | a rate at or above 7.5 % rejected | 102 of 2,000 (5.1 %), pass | 118 of 2,000 (5.9 %), pass |
| 11 | The search cut the region | a rate at or above 1.5 times the rate its own null worlds give (23.3 and 23.2 %) rejected | 293 of 2,000 (14.7 %), pass | 376 of 2,000 (18.8 %), pass |

**Verdict.** Line 4 fails on `upper-trinity-like`, so the domain method is **not qualified**. A grown domain is
experimental in this release: `domain.method: grow` is refused without `domain.experimental: true`, and the domain
record and the regional parent read on it carry `qualification: "unqualified"` and `experimental: true`. Every other
graded line passes on both fields.

**What failed.** A world with no planted difference loses part of its region in two ways, and on the second field
the two together exceed what line 4 allows.

| Homogeneous worlds | `kanawha-like` | `upper-trinity-like` |
|---|---|---|
| Region kept whole | 81.4 % | 67.8 % |
| The search cut the region ($`H_1 \ge 1`$ on the whole region) | 14.7 % | 18.8 % |
| The search kept the region, and the season tolerance had removed a site | 4.0 % | 13.4 % |
| Whole-region $`H_1`$: mean, standard deviation | −0.19, 1.17 | −0.03, 1.17 |
| Whole-region $`H_1 \ge 2`$ | 4.2 % | 5.5 % |
| Share of the region kept where the search cut: mean (quartiles) | 49 % (17, 50, 78 %) | 53 % (23, 56, 82 %) |
| No region passed (the domain is the reference disc) | 2.2 % | 1.8 % |
| Regions tested a build, mean | 2.3 | 2.6 |

A statistic with a standard normal distribution is 1 or more in 15.9 % of samples, so the search refuses a
homogeneous region at about the rate its acceptance value implies. $`H_1`$ of the whole region has a standard
deviation of 1.17 on both fields, wider than the unit one it is read against; on the first field its mean of −0.19
offsets that, on the second it does not. When the search refuses, what it keeps is spread from almost none of the
region to almost all of it: half on average, under a quarter in 31 and 27 % of the cut worlds and over three
quarters in 29 and 30 %.
The second loss is the similarity surface: the share of storms by month is read from 45 years, and in 16.8 % of the
second field's homogeneous worlds a site's reading lies a tolerance from the basin's by chance (0.6 % of the sites
on average); in 13.4 % that is the only loss. Neither is an error of placement: lines 1, 3 and 6 hold in every
world. The cost is
area. At a basin like the second field, one homogeneous region in three comes back smaller than it could be, and
one in five is cut by the search, to half its size on average, which widens the parent's bounds and, where the
search cut, biases the parent low by 2 to 3 % at the 1 % AEP (section 5.5).

The selection-aware readings of line 11 behave as designed: in homogeneous worlds they signal at close to their
nominal rates (15.9, 2.3, 16 and 5 %), which also answers how much the dependence of the joining order on the
record costs: on these fields, within the limit of 1.5 times nominal. A world with no accepted region has no
reading; the first four rows of line 11 count it as a signal, as fixed beforehand (44 and 36 of the 2,000 worlds).
Of the worlds with a reading, the selection-aware $`H_1`$ is 1 or more in 255 and 320 and 2 or more in 3 and 12.

### 5.3 A planted difference in the growth curve

The half of the sites farthest from the basin has a 1 % growth factor $`1.05^{s}`$ times the basin's. Line 5 asks
whether the domain's regional growth factor at the 1 % AEP stays within 3 % of the basin's true one on average
(5a), and whether its squared error is below that of the reference disc alone, world by world (5b). Both pass at
every step on both fields.

| Step $`s`$ | Field | Mean error of the domain (95 % bounds) | Mean gain in squared error over the reference disc (lower 95 % bound) | RMSE: domain / reference disc / every candidate pooled | Search cut the region | Stepped sites left out, mean |
|---|---|---|---|---|---|---|
| 1 | `kanawha-like` | +0.57 % (+0.22 to +0.92) | 0.0044 (0.0036) | 4.8 / 8.2 / 4.2 % | 46 % | 34 % |
| 1 | `upper-trinity-like` | +0.53 % (+0.03 to +1.04) | 0.0124 (0.0103) | 6.8 / 13.1 / 5.7 % | 37 % | 26 % |
| 2 | `kanawha-like` | +0.04 % (−0.36 to +0.43) | 0.0038 (0.0030) | 5.4 / 8.2 / 6.0 % | 92 % | 84 % |
| 2 | `upper-trinity-like` | +0.88 % (+0.30 to +1.45) | 0.0109 (0.0088) | 7.9 / 13.1 / 7.2 % | 72 % | 57 % |
| 3 | `kanawha-like` | −0.26 % (−0.65 to +0.12) | 0.0039 (0.0031) | 5.3 / 8.2 / 8.4 % | 99.6 % | 96 % |
| 3 | `upper-trinity-like` | +0.39 % (−0.22 to +0.99) | 0.0103 (0.0083) | 8.2 / 13.1 / 9.3 % | 97 % | 86 % |
| 4 | `kanawha-like` | −0.35 % (−0.73 to +0.03) | 0.0040 (0.0033) | 5.2 / 8.2 / 11.1 % | 100 % | 98 % |
| 4 | `upper-trinity-like` | +0.05 % (−0.56 to +0.67) | 0.0101 (0.0083) | 8.3 / 13.1 / 11.8 % | 99 % | 94 % |

This is the power of the search, with the whole rule in the loop. A difference of 5 % in the 1 % growth factor on
half the region is found in under half of the worlds; 10 % is found in 92 % of worlds on the first field and 72 % on
the second; 15 % and more is found in nearly all. What is not found stays in the domain: at a step of 1 two thirds
to three quarters of the stepped sites remain. The growth factor is still within 1 % of the truth on average,
because the search removes the stepped sites in the worlds where they would cost most, and the error of the domain
is well below that of the reference disc at every step. Pooling every candidate without a test has a bias of
+1.9, +4.5, +7.3 and +10.2 % at the four steps. Against that alternative the test costs error where the difference
is small (step 1 on both fields, step 2 on the second) and gains from 10 % on the first field and 15 % on the
second. A smaller stepped share (a quarter of
the sites) is found less often: 91 and 62 % of worlds at a step of 2 on the two fields.

The selection-aware readings have little power of their own against these differences: with a step of 2 the
selection-aware $`H_1`$ of an accepted domain is 1 or more in 41 and 48 % of the worlds that have one (198 of 478 and
233 of 483) and 2 or more in about 1 % (3 and 5). Counting the 22 and 17 worlds with no accepted region as signals,
as line 11 does, the shares are 44 and 50 %, and 5 and 4 %. The readings are a caution on the domain's own $`H_1`$
and not a second test.

A step of two tolerances in a storm characteristic never joined beyond the smoothing radius (line 6: 0 of 500
worlds for each characteristic, both fields). Within that radius the smoothed reading admits some stepped sites:
0.6 and 0.1 % of them for the season, 4.3 and 3.8 % for the width, none for the level.

**Raw depths** (not graded). With `normalized=False` the level is the record's own mean annual maximum within 10 %.
That reading is noisy on 45 years where the tail is heavy. In homogeneous worlds it removed a site in 12 % of the
first field's worlds and 81 % of the second's (0.5 and 9.6 % of the sites), and a level step of two tolerances joined
beyond the smoothing radius in 3.4 and 25 % of worlds. Reading the level on the same sample as the L-CV also lowers
$`H_1`$ a little, as section 1 anticipates: on the same 500 worlds of the second field its mean is −0.25 on raw depths
against −0.07, and it is 1 or more in 13.4 % against 19.6 %. The first field, where the raw level removes few sites,
shows no such difference (−0.21 against −0.20, and 15.2 % against 15.8 %). The normalized reading, on a grid that is
not the sample's, is the one the lines above grade.

### 5.4 Lattice spacing and subsamples

Line 7 (above) compares the domains of a 16 km and a 32 km lattice in the same world: they share 98.5 and 97.9 % of
their placements on average in homogeneous worlds and 96.5 and 95.8 % with a step of 2.

The membership of section 1 is reported, not graded. In 100 homogeneous worlds a field, each with 30 subsamples of
the years, the share of placements whose membership lies between 0.1 and 0.9 has a median of 2 % on the first
field and 12 % on the second, a mean of 21 and 25 %, and a 90th percentile of 80 and 78 %. The domain is stable
under subsampling in most worlds and unsettled over most of its area in the worlds where $`H_1`$ is near 1, where a
subsample tips the search between the whole region and a cut one. With a step of 2 the mean is 35 and 43 %. A
membership map with a wide unsettled band is the sign of such a world.

### 5.5 The regional parent and its bounds

Line 9 (above) is the parent's bias with the search in the loop: under 1 % at every AEP. Its root-mean-square
error at the 10, 2 and 1 % AEP is 1.2, 3.0 and 3.9 % on the first field and 1.5, 4.3 and 5.7 % on the second.

The bounds are graded apart from the domain method (line 9b): the share of worlds whose 90 % bounds hold the true
growth factor must be shown above 85 %, which needs 1,727 of 2,000.

| Field | AEP | Bounds hold the truth | Truth above the upper bound | Truth below the lower bound | Mean half-width | Gaussian copula on the same sites: holds the truth, half-width |
|---|---|---|---|---|---|---|
| `kanawha-like` | 10 % | 1,864 of 2,000 (93.2 %), pass | 4.9 % | 1.9 % | 2.1 % | 86.3 %, 1.7 % |
| `kanawha-like` | 2 % | 1,810 of 2,000 (90.5 %), pass | 7.9 % | 1.6 % | 5.0 % | 83.0 %, 4.0 % |
| `kanawha-like` | 1 % | 1,795 of 2,000 (89.8 %), pass | 8.7 % | 1.6 % | 6.4 % | 81.9 %, 5.2 % |
| `upper-trinity-like` | 10 % | 1,869 of 2,000 (93.5 %), pass | 4.2 % | 2.4 % | 2.6 % | 84.5 %, 2.0 % |
| `upper-trinity-like` | 2 % | 1,787 of 2,000 (89.4 %), pass | 7.9 % | 2.8 % | 6.7 % | 78.1 %, 5.2 % |
| `upper-trinity-like` | 1 % | 1,755 of 2,000 (87.8 %), pass | 9.5 % | 2.8 % | 8.7 % | 77.7 %, 6.8 % |

Line 9b passes on both fields. The bounds are therefore stated as 90 % bounds whose coverage is shown above 85 %;
they are not shown to cover 90 % at the 2 and 1 % AEP, where the measured coverage is 87.8 to 90.5 %. Three things
qualify them.

- *The misses are one-sided.* At the 2 and 1 % AEP the truth lies above the upper bound three to six times as often
  as below the lower one. A record that holds no large storm gives a light fitted tail, and bounds simulated from the fitted law
  cannot reach the true one.
- *The t copula is what brings the coverage up.* On the same sites a Gaussian copula covers 78 to 82 % at the 1 %
  AEP, with bounds about a fifth narrower. The estimated degrees of freedom have quartiles of 8, 10 and 15 on the
  first field and 10, 15 and 20 on the second; the Gaussian copula is chosen in 1.4 and 0.8 % of worlds (27 and 16
  of 2,000), and 3.1 and 1.8 % of domains (62 and 36) hold one bound site, where there is no copula to estimate. The
  score's `gaussian_share` counts both kinds of world (4.5 and 2.6 %).
- *The bounds do not carry the search.* In the worlds the search kept whole the bounds hold the truth at the 1 %
  AEP in 91.0 and 89.0 % and the parent's bias is −0.2 and −0.4 %. In the worlds it cut (293 and 376 of 2,000) the
  coverage is 82.3 and 82.4 %, the bias −1.9 and −2.7 % and the error half again as large (5.5 and 7.8 % against 3.5
  and 5.0 %). A domain the search cut (`selection.cut_p` below 1) is in the second group, and its bounds should be read
  as too narrow.

### 5.6 Three study basins

The rule was built on three basins with 45 water years (1980 to 2024) of hourly gridded precipitation, default
settings, 100 subsamples of 80 % of the years and the same seed: the Kanawha River basin (hard barrier: the Ohio
region, hydrologic units 0501 to 0514), the upper Trinity River basin (hard barrier: the Cross Timbers and Texas
Blackland Prairies, EPA level III ecoregions 29 and 32) and the Duwamish and Green River basin (hard barrier:
hydrologic units 1708 to 1711, west of the Cascade crest, which bounds the basin on the east). The level is read on
NOAA Atlas 14 at the 100-year return period for the first two and on the record's mean annual maximum for the third,
which Atlas 14 does not cover. Four lines were fixed for them before the builds.

| Line | Requirement | Result |
|---|---|---|
| 1 | The domain holds the basin's placement and its reference disc, in the build and in every subsample | holds on all three, 100 subsamples each |
| 2 | Same inputs and seed give the same domain on Windows and on Linux | identical `placements_sha256` (`48b57161…911ebcd`), Duwamish 8 km |
| 3 | No placement behind the hard barrier is in the domain | 0 on all three |
| 7 | The Duwamish domains on 4 km and 8 km lattices share at least 90 % of their placements | 840 of 927 placements in either (90.6 %); one pair, a check and not a test |

| Basin, lattice | Lattice sites | Domain, km² | $`H_1`$ / $`H_2`$ / $`H_3`$ | Selection-aware $`H_1`$ | Edges set by (of 8 directions) | Growth factor at the 1 % AEP (90 % bounds) | Bounds: sites, $`\nu`$ | Membership between 0.1 and 0.9, of placements ever in |
|---|---|---|---|---|---|---|---|---|
| Kanawha, 8 km | 15,340 | 517,728 | +0.33 / +2.29 / +2.55 | +0.47 | wall 8 | 1.708 (1.588 to 1.855) | 8, 15 | 195 of 10,984 |
| Upper Trinity, 8 km | 21,790 | 114,960 | −0.19 / +0.52 / +0.26 | −0.08 | wall 8 | 2.221 (1.787 to 2.702) | 2, 3 | 0 of 2,210 |
| Duwamish, 8 km | 2,955 | 35,216 | −0.30 / −1.53 / −1.55 | −0.21 | wall 4, width 2, ratio cap 2 | 2.022 (1.682 to 2.386) | 14, 3 | 574 of 1,292 |
| Duwamish, 4 km | 11,793 | 35,456 | −0.37 / −1.42 / −1.47 | −0.24 | wall 4, width 2, ratio cap 2 | 2.021 (1.716 to 2.381) | 11, 3 | 596 of 1,308 |

Three things in this table are limits, not results to rely on. At the Kanawha the domain passes on $`H_1`$ while
$`H_2`$ and $`H_3`$ read above 2: the sites' L-CVs agree and their L-skewness and L-kurtosis do not, which the rule
does not test (section 4). At the upper Trinity the walls leave a domain of seven basin areas (114,960 km² around a
basin of 15,708 km²), the bounds are simulated on two sites, and the 90 % bounds of the 1 % growth factor span 1.79 to
2.70. At the Duwamish 44 % of the placements that were ever in a subsample's domain are in between 10 and 90 % of
them: the edge set by the storm width and the ratio cap moves with the years drawn, and the membership should be read
beside the domain there.

**Limits removed** (8 km lattice; not graded). Each row is the default build with one setting changed. Two of the
switches remove more than one limit: `walls` off removes the hard barrier and the ratio cap with it, and `similarity`
off removes the surface, and with it the level and its cap.

| Basin | Build | Domain, km² | Envelope, km² | $`H_1`$ | Selection-aware $`H_1`$ | Placements of the domain across the hard barrier | Edges set by |
|---|---|---|---|---|---|---|---|
| Kanawha | defaults | 517,728 | 517,728 | +0.33 | +0.47 | 0 | wall 8 |
| Kanawha | raw depths, level within 10 % | 402,704 | 402,704 | −0.21 | −0.05 | 0 | wall 7, level 1 |
| Kanawha | no ratio cap | 550,000 | 550,000 | +0.80 | +0.96 | 0 | wall 8 |
| Kanawha | ratio cap 1.5 | 550,000 | 550,000 | +0.80 | +0.96 | 0 | wall 8 |
| Kanawha | no similarity surface, level or cap | 505,328 | 561,936 | +0.90 | +1.10 | 0 | wall 7, $`H_1`$ 1 |
| Kanawha | no hard barrier, no cap | 277,968 | 605,248 | +0.85 | +1.10 | 3,607 | $`H_1`$ 8 |
| Upper Trinity | defaults | 114,960 | 114,960 | −0.19 | −0.08 | 0 | wall 8 |
| Upper Trinity | raw depths; no cap; cap 1.5 | 114,960 | 114,960 | −0.19 | −0.08 | 0 | wall 8 |
| Upper Trinity | no similarity surface, level or cap | 114,960 | 114,960 | −0.17 | −0.06 | 0 | wall 8 |
| Upper Trinity | no hard barrier, no cap | 420,416 | 465,104 | +0.87 | +1.11 | 12,416 | season 4, $`H_1`$ 4 |
| Duwamish | defaults | 35,216 | 35,216 | −0.30 | −0.21 | 0 | wall 4, width 2, ratio cap 2 |
| Duwamish | raw depths, level within 10 % | 25,328 | 25,328 | −1.24 | −1.56 | 0 | level 4, wall 4 |
| Duwamish | no ratio cap | 152,432 | 152,432 | −0.04 | +0.15 | 0 | wall 4, width 3, data edge 1 |
| Duwamish | ratio cap 1.5 | 117,232 | 117,232 | −1.03 | −1.27 | 0 | wall 4, width 2, data edge 1, ratio cap 1 |
| Duwamish | no similarity surface, level or cap | 180,720 | 184,704 | +0.82 | +1.02 | 0 | wall 5, data edge 3 |
| Duwamish | no hard barrier, no cap | 236,016 | 236,016 | +0.56 | +0.66 | 3,306 | width 6, data edge 2 |

What the rows show:

- **$`H_1`$ alone does not stop at a divide.** With no hard barrier every basin's domain crosses it (3,607, 12,416 and
  3,306 placements across) and still reads $`H_1 \lt 1`$. At the Duwamish that domain holds placements east of the
  Cascade crest, whose storms cannot reach the basin. The test compares the dispersion of the L-CV and has no
  knowledge of where a storm can go.
- **Normalization by a fixed grid does not make a region homogeneous.** With the cap removed the Duwamish domain grows
  from 35,216 to 152,432 km² and still reads $`H_1 \lt 1`$: the L-moment ratios do not change when a site is rescaled
  (section 1), so the test cannot refuse a placement whose storms would be multiplied by 2.4, or by 0.44, on the way
  to the basin (the range of the ratio over that domain). The cap is what holds the level.
- **The similarity surface holds the storm type.** The build without it has no level and no cap either, so it is
  read against the build with no cap: the Duwamish domain grows from 152,432 to 180,720 km², and the Kanawha and
  Duwamish domains read a selection-aware $`H_1`$ above 1 (+1.10 and +1.02) where the builds with no cap read +0.96
  and +0.15.
- **Where the walls are close the other limits do not bind.** The upper Trinity domain is the same in five of the six
  builds. Its $`H_1`$ differs in the third decimal between them (−0.192 and −0.193), because the simulation's draws
  follow the order of the sites.

### 5.7 What the verification covers

- Two fields, one family of planted law (generalized Pareto exceedances of a storm field with Gaussian footprints),
  45-year records, the 72-hour duration, lattices of 16 and 32 km. The simulations inside the rule (a kappa parent,
  a Gaussian copula) are not the law the worlds are drawn from, so the lines test the rule under the
  misspecification it meets in use, on these fields only.
- The planted differences are steps: one growth curve on the basin's side, another on the outer half or quarter. A
  gradient across the region, or a difference confined to the shape of the upper tail, was not planted.
- The level is graded on an exact reading. In the graded arms the level is the planted ratio itself, with no
  sampling error and no smoothing, so line 6's result for the level (0 of 500) shows the tolerance applied and not
  that a level read from a record holds. A level read on the record's own mean annual maximum, as the normal grid is
  where no precipitation-frequency atlas covers the basin (the Duwamish here), is nearest the raw-depth arms, which
  are not graded: there a site is removed in 12 and 81 % of homogeneous worlds and a level step of two tolerances
  joins in 3.4 and 25 % (section 5.3).
- The study basins show the rule at work on real records; they test only the four lines of section 5.6.
- The 17,400 builds were written by three revisions of the code, in runs stopped and restarted three times from the
  rows already written. The revisions differ in four things: how the driver runs its worker processes; how a
  simulated region's L-moments are computed (one call for the sites with every year, the same routine on the same
  values); the redraw of a simulation whose generator gives a zero uniform (section 2); and the reading of a measure
  that is not a number as a region that could not be tested, where it had been a refusal (no region tested in any
  graded build has one). The rows written so far were scored once before the end (19 and 22 of the 2,000 records),
  and no line, null, pass value, sample size, seed or stopping rule was changed on that reading or after it. Rows of
  37 records computed again across the revisions, 276 rows, are identical. Replaying the generator for every seed
  shows which builds read such a uniform: 10 of the 17,400. Eight of them were written before the redraw and were
  computed again with it; none changed its domain, and every count in the tables of this section is the same with
  those eight rows either way.
- The code of this release is a fourth revision in one respect: a simulated region's L-moments cross to the
  library in its public call for many samples (`pynumerics.statistics.column_linear_moments`), which returns the
  bits of one call a site. 60 graded rows of 8 records computed again with it, four of them records that reach a
  zero uniform, are identical.
- One reported value is not reproducible to the last bit. `selection.null_h1_mean`, the mean $`H_1`$ the null worlds'
  searches stop at, moves in its twelfth significant figure with the number of threads the linear algebra library
  runs (the graded runs ran one). No count, test or line reads it, and the build record holds it to six decimals.

## 6. References

- Berger, R.L. (1982), Multiparameter hypothesis testing and acceptance sampling, *Technometrics* 24(4), 295-300.
  doi:10.1080/00401706.1982.10487790.
- Bradley, J.V. (1978), Robustness?, *British Journal of Mathematical and Statistical Psychology* 31(2), 144-152.
  doi:10.1111/j.2044-8317.1978.tb00581.x.
- Burn, D.H. (1990), Evaluation of regional flood frequency analysis with a region of influence approach, *Water
  Resources Research* 26(10), 2257-2265. doi:10.1029/WR026i010p02257.
- Castellarin, A., Burn, D.H., Brath, A. (2008), Homogeneity testing: how homogeneous do heterogeneous
  cross-correlated regions seem?, *Journal of Hydrology* 360(1-4), 67-76. doi:10.1016/j.jhydrol.2008.07.014.
- Demarta, S., McNeil, A.J. (2005), The t copula and related copulas, *International Statistical Review* 73(1),
  111-129. doi:10.1111/j.1751-5823.2005.tb00254.x.
- Fithian, W., Sun, D., Taylor, J. (2014), Optimal inference after model selection, arXiv:1410.2597.
- Foufoula-Georgiou, E. (1989), A probabilistic storm transposition approach for estimating exceedance probabilities
  of extreme precipitation depths, *Water Resources Research* 25(5), 799-815. doi:10.1029/WR025i005p00799.
- Gaál, L., Kyselý, J., Szolgay, J. (2008), Region-of-influence approach to a frequency analysis of heavy
  precipitation in Slovakia, *Hydrology and Earth System Sciences* 12(3), 825-839. doi:10.5194/hess-12-825-2008.
- Guttman, N.B. (1993), The use of L-moments in the determination of regional precipitation climates, *Journal of
  Climate* 6(12), 2309-2325. doi:10.1175/1520-0442(1993)006<2309:TUOLMI>2.0.CO;2.
- Hosking, J.R.M. (1990), L-moments: analysis and estimation of distributions using linear combinations of order
  statistics, *Journal of the Royal Statistical Society B* 52(1), 105-124. doi:10.1111/j.2517-6161.1990.tb01775.x.
- Hosking, J.R.M., Wallis, J.R. (1997), *Regional Frequency Analysis: An Approach Based on L-Moments*, Cambridge
  University Press.
- Lindsay, B.G. (1988), Composite likelihood methods, *Contemporary Mathematics* 80, 221-239.
  doi:10.1090/conm/080/999014.
- Lindskog, F., McNeil, A., Schmock, U. (2003), Kendall's tau for elliptical distributions, in *Credit Risk:
  Measurement, Evaluation and Management*, Physica-Verlag, 149-156. doi:10.1007/978-3-642-59365-9_8.
- Marcus, R., Peritz, E., Gabriel, K.R. (1976), On closed testing procedures with special reference to ordered
  analysis of variance, *Biometrika* 63(3), 655-660. doi:10.1093/biomet/63.3.655.
- Rebonato, R., Jäckel, P. (1999), The most general methodology to create a valid correlation matrix for risk
  management and option pricing purposes, *Journal of Risk* 2(2), 17-27. doi:10.21314/JOR.2000.023.
- Schäfer, J., Strimmer, K. (2005), A shrinkage approach to large-scale covariance matrix estimation and implications
  for functional genomics, *Statistical Applications in Genetics and Molecular Biology* 4(1), article 32.
  doi:10.2202/1544-6115.1175.
- Schreiner, L.C., Riedel, J.T. (1978), *Probable Maximum Precipitation Estimates, United States East of the 105th
  Meridian*, Hydrometeorological Report No. 51, NOAA.
- U.S. Geological Survey and USDA Natural Resources Conservation Service (2013), *Federal Standards and Procedures for
  the National Watershed Boundary Dataset (WBD)*, Techniques and Methods 11-A3.
- Varin, C., Reid, N., Firth, D. (2011), An overview of composite likelihood methods, *Statistica Sinica* 21(1),
  5-42.
- Viglione, A., Laio, F., Claps, P. (2007), A comparison of homogeneity tests for regional frequency analysis,
  *Water Resources Research* 43(3), W03428. doi:10.1029/2006WR005095.
- World Meteorological Organization (2009), *Manual on Estimation of Probable Maximum Precipitation (PMP)*,
  WMO-No. 1045.
- Wright, D.B., Yu, G., England, J.F. (2020), Six decades of rainfall and flood frequency analysis using stochastic
  storm transposition: review, progress, and prospects, *Journal of Hydrology* 585, 124816.
  doi:10.1016/j.jhydrol.2020.124816.
- Zrinji, Z., Burn, D.H. (1994), Flood frequency analysis for ungauged sites using a region of influence approach,
  *Journal of Hydrology* 153(1-4), 1-21. doi:10.1016/0022-1694(94)90184-8.
