# Fixed sampling plan benchmarks

Freeze these criteria before executing the statistical cases. Engineering
checks separately cover schema, identity, weights, replay, scheduling, retries,
and stratum occupancy. No interval-coverage claim is made.

## References and conventions

- McKay, Beckman and Conover (1979), Technometrics 21(2), 239–245,
  [sampling definitions](https://doi.org/10.1080/00401706.1979.10489755).
- [SciPy LatinHypercube](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.LatinHypercube.html):
  strength-one marginal occupancy, one point in each half-open probability cell.
- SciPy `stats.norm`, `stats.uniform`, `stats.rv_discrete` supply external
  distribution targets and inverse transforms. RMC.Numerics supplies production
  LHS; an implementation is not an independent verification of itself.

## Predeclared recovery cases

For each supported KU method (`MonteCarlo`, `LatinHypercube`), build a plan
named `normal-parent`, revision 1, master seed 20261028, 10000 KU draws,
one NV draw per KU, unit stratum mass. KU columns `x` and `y` are independent
inputs. Transform x with external SciPy Normal(location=2, scale=3).
Require absolute mean error <= 0.13 and variance error <= 0.55. Require
absolute sample correlation between the two uniform columns <= 0.06.
These are conservative, predeclared finite-sample diagnostics, not universal
unbiasedness, efficiency or coverage certification.

For NV MC and LHS independently, draw 10000 observations within each of two
KU realizations (same design name/revision/seed, KU method MC). Apply SciPy's
categorical inverse for support [1, 3, 8], masses [0.125, 0.25, 0.625].
For each realization require every recovered category probability within
0.025 of its declared value. Require the absolute correlation between the
two KU realizations' NV uniform columns <= 0.06. No cross-realization design
reuse is permitted. This checks bounded recovery against a known parent;
it does not compare independently rewritten algorithms.

Retain exact SciPy/NumPy/Numerics versions, plan identities, generator commands,
JUnit actual/expected measurements, inputs and output hashes separately for
Windows and Linux. Do not change bounds after observing results.

Bootstrap is ordinary sampling with replacement of N whole observational
units, N draws per replicate. Jackknife deletes each unit once. Neither method
uses LHS. Their index/allocation contracts are engineering tests here; scientific
coverage remains a separate, unaccepted obligation.
