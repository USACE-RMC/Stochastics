# Remaining numerical contracts — predeclared protocol

Declared on 2026-10-28 before executing these new cases. Existing qualification
is retained. This protocol adds external targets for original public contracts
in #119, #128 and #130; it changes no numerical algorithm, tolerance or dependency.

## Reference independence

Use installed SciPy distributions, recording the runtime version in every XML
case. No Numerics/Stochastics helper supplies an expected target. The categorical
parents below are literal finite laws, fixed before calling production code.
SciPy `rv_discrete` supplies their CDF/inverse and `binom` supplies recovery bounds.
Zero-mass slots are omitted from the external distribution's support.

- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_discrete.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.uniform.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gumbel_r.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.loguniform.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genextreme.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genpareto.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson.html

## #130: selection with conditional ratios and multiplicities

Three storms have exposure years [40,20,8]. Select members in reordered catalog
order [2,0,1]. Compare these exact parents, in member-slot order:

| Case | Ratios by member slot | Multiplicities by catalog index | Parent probabilities |
|---|---|---|---|
| plain reordered | none | none | [5/8,1/8,1/4] |
| conditional | [1/5,1/2,1/4] | none | [1/2,1/4,1/4] |
| multiplicity | none | [2,0,3] | [15/17,2/17,0] |
| combined | [1/5,1/2,1/4] | [2,0,3] | [3/4,1/4,0] |
| leading zero | [1/5,1/2,1/4] | [2,3,0] | [0,2/5,3/5] |

Compare normalized cumulative output with the external CDF (absolute 2e-14).
Use 10000 PCG64 uniforms, seed 2026102813, compare every selected slot exactly
with external inverse CDF and each count with SciPy binomial confidence interval
0.999999. Exact CDF endpoints keep their existing strictly-greater engineering
tests. Also compare uniform placement selection on IDs [9,2,17,4] against a
literal four-category parent with the same draws. These are distribution and
contract checks, not bootstrap-UQ acceptance or full likelihood validation of
downstream samplers. Ignoring ratios, applying multiplicities in member order,
or selecting zero-mass members must fail these checks.

## #119: importance scales, rules and full-mass tail bins

Four scales: standard Normal, standard right Gumbel, Uniform(0,1) and
log10-uniform. Eight bins span non-exceedance probabilities [.01,.9999].
For each scale, all four rules and tail_bin false/true, use within-bin uniforms
[.125,.375,.625,.875]. Test every bin. An additional log10-uniform case starts
at zero, with offset one, for all four rules and both tail settings.

Normal/Gumbel/Uniform edges come from external quantiles, equally spaced on
that variate, then external CDFs. Log-space probability edges/draws come from
SciPy loguniform; the zero-origin variant operates on p+1. Exhaustive first/last
bin masses retain the declared added tails. Equal weights, probability midpoints
and batch normalization are engineering arithmetic applied to independent
probabilities/densities. For log-space density, use the reciprocal external
proposal PDF divided by the log10 bin width; other densities use external PDFs.
The full-mass last bin uses an external uniform over [lower,1) regardless of rule.

Probability, density and weight tolerances: relative 2e-10, absolute 2e-12.
These retain the established bounded-scale accuracy and allow distribution
rounding across the supported native runtimes. No tolerance is fitted to results.
Check all bin weights sum to one. Wrong transforms, omitted density weighting,
midpoint/variate confusion or truncated tail draws must fail.

This qualifies bounded transform/density/draw contracts, not finite-sample
unbiasedness of self-normalized estimates, coverage, or hydrologic applicability.
The existing no-tail end-bin convention remains bounded draws with exhaustive
mass; no omitted-tail unbiasedness is inferred.

## #128: direct inverse conversion and rate shift

Start from an external GEV with location 10 mm, scale 3 mm and hydrologic shapes
[-.2,0,.2]; SciPy's GEV shape is the negative of hydrologic shape, GPD shape the
same. Inverse conversions use annual rates [.2,1,5,20], both preserve_shape
settings. For declared event survivals [.05,.25,.5,.9,.99], generate annual CDFs
with SciPy Poisson P(N=0), then external GEV quantiles. Evaluate the recovered
GPD survival at those quantiles and compare with the declared survivals. Compare
the returned threshold with external GEV quantile at P(N=0 | mean=rate).

Rate shifts use from rates [.2,1,5] and to rates [.1,2,20], the same shapes and
external original GEV quantiles at [.1,.3,.6,.9,.99]. External log-CDF values
identify the original Poisson zero-count intensities; SciPy Poisson P(N=0) at
the rate-ratio-scaled intensities supplies the shifted CDF target. Do not call
the production forward conversion to generate inputs or expected outputs.

Probability/threshold tolerances: relative 2e-10, absolute 2e-12, as in the
retained conversion protocol. Shape signs, reversed rate ratios and incorrect
scale/location transformations must fail. Tiny nonzero shape policies, other
public annualization/error functions and real-catalog calibration applicability
remain separately assessed, not silently accepted by these cases.

## Execution and failure handling

Freeze protocol/test/source hashes before execution and retain separate Windows
and Linux logs, XML actual/expected arrays, versions and skips. Tests qualify
existing behavior and may pass initially; do not introduce a numerical change
just to manufacture a red test. Any failure gets source-backed diagnosis.
Scientific corrections require explicit approval; keep a demonstrated failure
visible and continue independent cases. Existing product suites are not repeated.

## Preserved execution findings and fixture-domain correction

The first Windows launcher mistakenly set an absent DOTNET_ROOT to an empty
string, making the runtime search the worktree. Its failure receipt is retained;
the launcher now leaves the existing Windows runtime discovery unchanged.

The initial Linux execution established that the proposed max_aep=1 offset case
is outside MagnitudeStratification's public domain: validate explicitly requires
0 < max_aep < 1. This is an invalid verification input, not a demonstrated
numerical defect. Preserve those eight failed attempts. Those eight cases now
assert the documented refusal and are labeled engineering-only in the XML.
The 32 supported scale/rule/tail combinations retain their original inputs,
external targets and tolerances unchanged. The private zero-origin transform is
not claimed qualified through this public API. No production change is made.
