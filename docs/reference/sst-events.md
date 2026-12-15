# SST samplers and products

## Diagnostic joint-law projection

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.sampling.inspection import SamplingProjection, create_preview_sampler

sampler = create_preview_sampler(kernels, depth_units="mm")
projection = SamplingProjection(sampler)
actual_bands = projection.bands
pairs = projection.pair_page(offset=0, limit=100, storm_index=0)
overview = projection.placement_page(offset=0, limit=100)
# Allocation-only edit: reuse the existing depths and prepared geometry.
edited = create_preview_sampler(
    kernels, depth_units="mm", depth_table=sampler.depth_table,
    band_probability_ends=sampler.band_probability_ends,
    proposal_probabilities=[b.nominal_probability for b in actual_bands],
)
```

Preview uses plain SST: no parent, whole-block totals, zero minimum pattern depth,
default multiplicities and requested quantile ends `[0.8, 0.99, 1.0]`. Endpoints
are editable. Proposal `None` uses the **actual** nominal masses after ties; empty
bands can occur. The sampler requires positive allocations for every nonempty
band, zero for empty bands, and a sum of one; invalid allocations are rejected.

Pair rows expose original pair/storm/native placement indices, anchor row/column,
depth/band, joint nominal/proposal probabilities and the actual IID event ratio.
These probabilities follow the sampler's conditional tables directly, so
`p = q * event_likelihood_ratio`. Depth units and context identity come from the
sampler. Dry valid pairs retain mass under plain SST. Conditional exclusions have
band `-1`, zero joint mass and NaN ratio, rather than a fabricated weight.

Placement pages enumerate flat grid indices, including domain exclusions, and sum
joint probabilities across storms. `geometry_valid=False` marks domain exclusions;
true geometry with zero valid pairs means the selected storm footprints supply no
pair. `dry_pair_count` distinguishes supported dry pairs from these exclusions.
Selected-storm masses remain **joint**, never renormalized by storm. A marginal
overview cell has no event likelihood ratio. Output and additional working arrays
are bounded; the existing sampler/table can remain resident. Pages beyond the end
return no rows; invalid indices or oversized/nonpositive limits are rejected.

::: stochastics.sampling
    options:
      members: false

::: stochastics.sampling.inspection

`stochastics.sampling` holds the stochastic-storm-transposition samplers in pure Python: the
basin-average rainfall parents (`parent`), the IID event sampler (`events`), kNN pattern pairing
(`pattern_pairing`), the parent-strata sampler (`parent_strata`), the portable products (`products`), the external Poisson consumer
(`annual`) and the magnitude stratification ([`stratify`](magnitude-stratification.md)): the classes
`RainfallParentDefinition`, `RainfallEventParent`, `SstEventSampler`, `SstSampledEvent`,
`SstSamplingBand`, `SstFixedQuotaEventMetadata` and `SstParentSampler`, with the storm scaler of
[`stochastics.transposition.scaling`](transposition.md#pattern-scaling-and-the-storm-scaler).
The [guide](../guides/sst-events.md) walks through the workflow; [Determinism](../determinism.md)
lists the reduction orders.

Conventions:

- Shapes use the hydrologic sign (positive for heavy upper tails); the stored Numerics distributions keep
  `kappa = -shape`. A definition resolves at a catalog's operative rate (a bootstrap multiset moves a
  record-count rate to its exposure sum): an annual GEV maps to its Poisson-GPD event margin
  ([`poisson_gpd_from_gev`](analyzer.md) with the shape preserved), a POT GPD keeps its threshold and
  requires its reference rate to equal the operative rate within 1e-12, and a generic annual law
  inverts its CDF at `exp(-lambda s)`. Interpretation tokens are `INTERPRETATIONS` (in code
  order); `interpretation_name` gives the PascalCase name.
- Samplers take caller-supplied uniforms only, never a random stream: one event takes a band, a
  storm, a placement and a magnitude uniform, in `[0, 1)`. `SstEventSampler.sample_rows` is the
  vectorized sampler: its table searches are a binary search over the rows, and its
  parent quantiles evaluate one value at a time through `math`, so every row equals the scalar draw bit
  for bit; `sample` gives the same event as an `SstSampledEvent`.
- The bands, the proposal table and each band's storm table are Kahan-compensated
  tables (`proposal_cumulative`, `storm_cumulative(b)`, `storm_probabilities(b)`, `band_groups(b)`).
  A band's matched parent interval is its cumulative mass interval; ties stay together, so a band may
  be empty. The context fingerprint hashes the sampler's identity stream byte for byte, the parent's
  `XElement` text included (`RainfallParentDefinition.to_xml`).
- `SstParentSampler` composes a parametric event sampler's bands with a `MagnitudeStratification`:
  fixed-quota rows keep the stratification's quadrature (integration weights), IID rows draw a bin
  and a probability uniformly within it (likelihood ratios); the conditional pattern proposal is the
  nominal pair mass times `depth ** pattern_depth_exponent`. Annual scopes map a non-exceedance
  `F` to the event survival `-log(F) / lambda`, with the empty-year atom or the continuous GEV below
  the threshold.
- Errors follow the package's exception mapping: a missing argument raises `TypeError`, an invalid one
  `ValueError` (with the Python argument name), a call in the wrong state `RuntimeError`, an unsupported
  option `NotImplementedError`. A missing value (a plain sampler's survival, an empty band's depth range, a generic parent's GPD scale
  and shape) is .NET's negative quiet NaN here too.
- The products (`stochastics.sst.events`, `stochastics.sst.preparation`,
  `stochastics.sst.annual-maxima`, `stochastics.sst.parent-events`, version 1.1) keep their
  contracts and their bytes (`tests/sampling/test_product_pins.py` pins their digests under a frozen clock;
  `numpy.savez` dates each member). The parent's formatted `XElement` text keeps CRLF line breaks on every
  platform, so the writer's bytes are the same on Linux and Windows. `events` re-exports the product
  functions under their published names.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
import numpy as np
from stochastics.sampling.events import SstEventSampler
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.transposition.depth_table import TranspositionDepthTable

table = TranspositionDepthTable.create(kernels, 24.0)  # peak 24-hour depths of every pair
parent = RainfallParentDefinition.annual_gev(80.0, 20.0, 0.1, 24.0, "mm")
sampler = SstEventSampler(table, "mm", [0.8, 0.99, 1.0], parent, [0.4, 0.4, 0.2])
uniforms = np.random.default_rng(2107).random((10_000, 4))
rows = sampler.sample_rows(*uniforms.T)  # (10 000, 18), EVENT_COLUMNS
```

## Parents

::: stochastics.sampling.parent

## Event sampler

::: stochastics.sampling.events

## Pattern pairing

::: stochastics.sampling.pattern_pairing

## Parent strata

::: stochastics.sampling.parent_strata

## Products

::: stochastics.sampling.products

## External Poisson consumer

::: stochastics.sampling.annual

## Water-year cells

The estimator, its cell layout and its diagnostics ([technical reference](../technical-reference/water-year-cells.md)).

::: stochastics.sampling.cells

::: stochastics.recipe.cells

## Site-mixture importance sampling

The proposal, the nonparametric design and the routing view
([technical reference](../technical-reference/site-mixture.md)). The parametric site tilt is the ``tilt`` argument
of ``PatternPairing.select`` and the ``pattern_tilt`` argument of ``SstParentSampler`` and
``ParametricTranspositionDesign``.

::: stochastics.sampling.site_mixture

::: stochastics.transposition.importance

::: stochastics.recipe.importance

## Observed POT parent fitting

::: stochastics.gridded.pot
