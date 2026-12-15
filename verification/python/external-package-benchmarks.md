# External-package benchmark protocol (2026-10-28)

Declared before execution. This protocol qualifies only the named numerical
claims. Refusal, identity, caching, conservation and transport remain engineering
checks. It does not accept UQ coverage, climatology or hydrological applicability.

## External references and independence

- SciPy `stats.genpareto`, `stats.genextreme`, `stats.poisson` and `stats.rv_discrete`:
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genpareto.html
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genextreme.html
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson.html
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_discrete.html
  The reference calls SciPy's distribution implementations, not Numerics or a
  handwritten copy of Stochastics' mapping or weighted-search functions.
- Shapely/GEOS intersection:
  https://shapely.readthedocs.io/en/stable/reference/shapely.intersection.html
  GEOS supplies polygon/cell overlap independently of Stochastics' own clipping.
  This independence does not extend to the GEOS-backed SLAM domain builder.

Reference runtime for this execution: SciPy 1.18.1; Shapely/GEOS exact installed
versions are retained in execution receipts. Inputs live as literal test cases,
and frozen source/test hashes plus XML/log artifacts identify the executed cases.

## Predeclared cases and acceptance

1. Poisson-GPD/GEV conversion: threshold 5 mm, scale 3 mm, hydrologic tail shape
   -0.2, 0, +0.2, and annual event rates 0.2, 1, 5, 20. Thresholds are external GPD
   quantiles at 0.05, 0.25, 0.5, 0.9, 0.99. Compare the converted GEV's SciPy CDF
   with SciPy Poisson probability of zero exceedances using the original SciPy
   GPD survival. SciPy GPD c=hydrologic shape; SciPy GEV c=-hydrologic shape.
   Absolute tolerance 2e-12, relative 2e-10; include the zero-shape limit.
2. Annualization: rates 0.01, 1, 20 and per-event exceedances 0, 1e-10, 0.01,
   0.5, 1. Compare production AEP with SciPy Poisson survival at zero;
   relative 2e-10, absolute 2e-14. Inverse comparisons exclude zero probability.
3. Weighted selection: three literal storms with exposure 40, 20, 8 years;
   categorical parent probabilities 1/8, 1/4, 5/8. Compare selection with SciPy
   rv_discrete quantiles on 99 interior probabilities excluding exact cumulative
   boundaries. Require exact category equality. Boundary conventions are tested
   separately as engineering contracts, since production uses strictly-greater
   cumulative search while SciPy's inverse uses left-continuous quantiles.
4. Known-parent categorical recovery: same declared categorical parent, 10000
   independent uniforms from NumPy PCG64 seed 20261028. Require each recovered
   count to lie inside the SciPy binomial interval at confidence 0.999999, with
   n=10000 and its declared parent probability. This is one recovery design,
   not an interval-coverage study.
5. Geometry: retain `test_holed_polygon_cell_intersections_against_geos` at scales
   1, 4, 0.125 and its recorded translations, absolute area-fraction tolerance
   1e-14. Other hand-enumerated geometry tests are engineering checks unless
   separately supported by a qualifying reference.

Do not relax a tolerance after observing output. A failure requires diagnosis
and, for a demonstrated scientific defect, a reviewed correction before
changing production scientific behavior. Retain unsupported claims as gaps.

## Additional cases declared before their execution

6. Inclusive step survival and inverse: SciPy `rv_discrete` on depths [1, 3, 8]
   mm with masses [1/8, 1/4, 5/8]. Compare inclusive survival at 0, 1, 2, 3,
   7, 8, 9 using SciPy survival immediately below the query. Compare inverse
   tails at 0.1, 0.5, 0.7, 0.9 with SciPy ppf(1-tail). Require exact depths
   and probability error <= 1e-14. Exact cumulative boundaries retain separate
   engineering tests for the declared inverse convention.
7. Response kernels and integer-duration peaks: a triangular basin with vertices
   (0,0), (2,0), (0,2) on a 4-by-5 unit planar grid; GEOS supplies the 2-by-2
   overlap kernel. Three hourly rainfall fields are the consecutive values
   1..60 in row-major order (mm/hour). SciPy signal.correlate supplies spatial
   and temporal valid correlations, independently of the production compiled
   gather/rolling-window path. Compare all valid placements for total 3-hour
   depths and maximum 2-hour depths; also repeat at step lengths 0.5 and 2
   hours, with durations scaled accordingly. Relative tolerance 2e-12, absolute
   2e-12 mm covers rounding of these small exactly representable inputs.
   References: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html
   and the GEOS intersection documentation above. This does not qualify
   fractional-duration windows, climatology adjustments or geographic CRS.
8. Hazard strata: standard Normal and standard right Gumbel, eight exhaustive
   strata from CDF 0.01 to 0.9999. External SciPy normal/gumbel_r quantiles and
   CDF define equally spaced variate edges. Compare bounds and the
   uniform-in-probability draws at uniforms [0.125, 0.5, 0.875] using external
   SciPy uniform ppf. The existing exhaustive convention adds the omitted lower
   and upper probability tails to the end-bin weights while retaining bounded
   draws; verify that contract against external CDF masses. This does not claim
   unbiased recovery of either omitted tail. Probability/weight absolute tolerance 2e-12; variate
   relative/absolute tolerance 2e-10. This qualifies those bounded laws, not
   quadrature unbiasedness, self-normalized finite-sample bias or UQ coverage.
   https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gumbel_r.html
9. Complete case 2's inverse check against the independently computed SciPy AEP:
   skip zero per-event probability; compare the recovered declared per-event
   probability with relative tolerance 2e-8 and absolute 2e-12. The larger
   inverse tolerance allows amplification when AEP approaches 1 at rate 20;
   no production output was inspected to choose this bound.

### Fixture correction retained after the first additional-case run

The first case 7 run incorrectly passed rates directly to `CatalogStorm`, whose
documented input is incremental depth per step (`catalog/storm.py`, module
contract). The 0.5-hour and 2-hour cases failed by exactly the step conversion;
the hourly case passed. Convert the declared rates to incremental depths at the
production input boundary, while SciPy integrates the original rates. Preserve
the first failure receipt. The physical benchmark, external reference, acceptance tolerances
and production implementation are unchanged. This is a test-fixture unit repair,
not a scientific behavior correction or a relaxed criterion.

## Further predeclared recovery cases

10. Arrival-rate calibration: one-cell responses [1, 3, 8] mm, exposure years
    [40, 20, 8], known categorical probabilities [1/8, 1/4, 5/8], and known
    annual rate 0.5. SciPy discrete survival at thresholds 2 and 5 and SciPy
    Poisson survival generate the two annual probabilities, independently of
    production calibration. Start the supplied catalog at rate 2. Recover 0.5
    with relative/absolute tolerance 2e-12 for exact calibration; for Monte Carlo
    use 100000 simulated hits, seed 20261029 and relative error <= 0.02. The
    criterion addresses recovery at this parent, not general calibration accuracy.
11. Finite design recovery: four one-cell storms at depths 1, 2, 3, 4 mm, equal
    exposures 40 years. Known parent gives probability 0.25 to each storm.
    Uniform and enumerated-depth designs with one/two strata each receive 10000
    independent PCG64 uniforms per stratum (seed 20261030). Accumulate declared
    stratum weights across selected categories. Each recovered probability must
    be within 0.02 absolute of 0.25; this conservative bound is fixed before the
    run. This does not qualify the parametric multiplier or adaptive designs.
12. Extend case 7 to a 1.5-step duration, retaining the same tolerances. SciPy
    zero-order interpolation represents each interval's constant rainfall rate;
    SciPy integrate.quad integrates it over candidate starts [0, .5, 1, 1.5]
    steps, split at step boundaries. Maximize the external integrals. These are
    all possible breakpoints for a 1.5-step window on the three-step record;
    neither production rolling windows nor production depth tables supply targets.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html
13. Parametric transposition: the four equal-exposure one-cell storms from case
    11, POT GPD threshold 10 mm, scale 2 mm, shape -0.2/0/+0.2, rate 2 and one-hour
    duration. Two alignment bands [0, .5] and [.5, 1]. At within-band uniforms
    .125, .375, .625, .875, external SciPy uniform quantiles followed by GPD ppf
    give the expected delivered depths. Require stratum masses [.5, .5] within
    1e-14 and depths within relative/absolute 2e-12. This verifies band
    conditioning and whole-pattern multiplication against an external parent;
    it does not establish finite-sample unbiasedness of self-normalized weights.
