# Magnitude stratification

The formulation, its assumptions and the verification record are on the technical reference page [Magnitude stratification](../technical-reference/magnitude-stratification.md).

`stochastics.sampling.stratify` holds `MagnitudeStratification`, the stratified magnitude sampler
of the RMC 2022 stratified-sampling routine (unpublished; no public reference), implemented in Python on RMC.Numerics. It cuts the non-exceedance range `[1 - max_aep, 1 - min_aep]` into exhaustive bins of
equal width on an importance variate (the standard normal by default, the Gumbel reduced
variate, probability itself, or log10 probability) through
`pynumerics.sampling.stratify_probabilities` ([Numerics](numerics.md)), and samples within a bin by one of four rules
(`WITHIN_BIN_RULES`: uniform in the variate, uniform in probability, the midpoint, or
importance-weighted by the within-bin density). The post-processor's bins and the parametric
design's magnitude strata are this object.

It reproduces the R routine's CSVs (`tests/fixtures/inputs/simulation/stratified_*.csv`) at the
verification's tolerances.

The bin weights are exact, but only `uniform_in_probability` and `importance_weighted` draw the parent law
inside a bin. `uniform_in_variate` (equal weights on probabilities uniform in the variate) and `midpoint` are
quadrature conventions: at a level inside a bin their estimate of the exceedance probability carries a systematic
error, exact at the bin edges and shrinking roughly with the square of the bin width. At the screening
configuration (20 Gumbel bins, 0.99 to 1e-8) the exact expectation of the `uniform_in_variate` estimate departs
from the true exceedance by up to 13 % between edges (5 to 12 % at the verification levels), and the midpoint
step function by up to about 40 %; in level space the error is much smaller. [Importance sampling against plain
Monte Carlo](sampling-verification.md) measures all four rules.

The exhaustive end bins weigh all the mass beyond the range, but the rules draw inside it, so reads inside the
last bin, and at and below `min_aep`, are biased under every rule. `tail_bin=True` draws the last bin over its full
mass (uniformly in probability up to one, equal weights); `MagnitudeStratification.with_tail_bin` builds the
stratification whose interior bins tile `[inner_min_aep, max_aep]` with the tail beyond, at the same bin count. The
flag is recorded in `to_dict` only when set, and the XML element (`to_xml`) is that of the same bins.

```python
import numpy as np
from stochastics.sampling.stratify import MagnitudeStratification

strata = MagnitudeStratification(min_aep=1e-8, max_aep=0.99, number_of_bins=20, scale="normal")
strata.initialize()
uniforms = np.random.default_rng(7).random(100)
probabilities, weights = strata.sample_bin(5, uniforms)  # one uniform per event
```

::: stochastics.sampling.stratify
