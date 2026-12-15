# Numerical and postprocessing qualification

Use this page with the [postprocessing guide](postprocess.md),
[estimator reference](../technical-reference/estimators.md),
[Numerics API](../reference/numerics.md) and
[rainfall UQ guide](sst-rainfall-uq-workflow.md). Numerical agreement establishes
the calculation at the tested inputs. It does not establish real-basin predictive
validity, catalog representativeness, or confidence-interval coverage.

## Reproduce the independent checks

### Match evidence to the claim

Software contracts close on appropriate functional, regression and integration
validation: correct values and metadata, error handling, persistence, replay and
compatibility. They do not acquire an additional scientific-validation requirement
merely because the package serves scientific applications.

Numerical or statistical correctness requires a published journal/textbook result,
a trusted external software package with a documented parameterization crosswalk,
or recovery against a declared known parent. A second handwritten implementation
in another function or language is not independent verification. Same-backend comparisons, and production enumeration versus production sampling
are compatibility or consistency checks. Conservation and stratum-occupancy checks
establish their stated contracts, not scientific applicability or coverage.

Before observing results, record the exact claim, publication equation/table or
package/version, units and conventions, reference inputs, acceptance rule and
tolerance rationale. Preserve immutable artifacts, commands and SHA-256 hashes.
Check that an external reference does not invoke the production backend. Recovery
declares the parent and generating mechanism, observational unit and sample size,
seeds, recovered quantities and acceptance bounds. Coverage additionally declares
repetitions, nominal coverage and a Monte Carlo acceptance interval. Neither
recovery nor integration fidelity establishes watershed applicability.

The command below includes engineering, parity and scientific tests. Classify each
test by its actual assertions and reference; the directory or test name does not
grant independent-verification status. Exact-table arithmetic authored for a test
is a contract check unless its scientific target has the qualifying provenance
above. Keep any unsupported scientific claim open with a specific next action.

Install the package's test extras and the pinned, test-only reference environment:

```text
python -m pip install -r verification/python/requirements-numerical-references.txt
python -m pytest tests/numerics tests/postprocess tests/catalog/test_bootstrap.py tests/catalog/test_independent_uncertainty.py tests/sampling tests/uncertainty
```

The package still requires its pinned `pynumerics` wrapper and .NET 10 runtime.
The reference file pins SciPy 1.17.1, arch 8.0.0 and DuckDB 1.4.4. These are
verification dependencies; this file does not redefine supported runtime floors.
Record the complete environment, source/native hashes and command results for
each operating system. Native parity shares Numerics and is explicitly separate
from the independent checks below.

## Distribution and special-function conventions

`GeneralizedExtremeValue(location, scale, shape)` uses Hosking's location, scale and
shape. **SciPy `genextreme(c=kappa, loc=xi, scale=alpha)` has the same shape sign**;
the often-used extreme-value shape convention has the opposite sign. The GPD
comparison instead uses `genpareto(c=-kappa, loc=xi, scale=alpha)`.
For `KappaFour(xi, alpha, kappa, hondo)`, SciPy takes `kappa4(hondo, kappa, loc=xi,
scale=alpha)`. These mappings are tested at both positive and negative shapes
and at the Gumbel/exponential limits where applicable.

`LogNormal` and `LogPearsonTypeIII` default to log base 10; their parameters are
in that log space. The lognormal reference uses `s=sigma*log(base)` and
`scale=base**mu`. Log-Pearson density includes the `1/(x*log(base))` Jacobian.
`LnNormal.from_log_parameters` uses natural-log parameters; its ordinary
constructor uses arithmetic mean and standard deviation. Poisson `pdf` is
discrete probability mass, and its quantile is an integer.

The independent suite compares CDF, density, quantile and logarithmic/tail forms,
normal special functions, incomplete Beta and its inverse, and cancellation-sensitive
`expm1`/`log1p`. Distribution tolerances are `2e-8` relative for quantiles and
`2e-7` for density/log/tail values with small absolute floors; special functions
use the tighter explicit tolerances in the tests. These allowances cover distinct
published numerical algorithms and do not authorize changing native parity tolerances.
The tests cover finite interior probabilities 0.001 through 0.999, not arbitrary
extreme tails or every ill-conditioned parameter combination.

Sources: [SciPy GEV conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genextreme.html)
and [SciPy distributions](https://docs.scipy.org/doc/scipy/reference/stats.html).

## Measures, errors and results

Choose the measure from the sampling design. `iid-event` uses independent
Poisson years and full event likelihood ratios; `fixed-quota-event` uses
stratified probability contributions. `EnumeratedPairs` integrates exact pair
mass and reports zero Monte Carlo standard error for that fixed table. It is
not an IID event stream. An exact-table error of zero does not remove model or
catalog uncertainty. Missing, skipped and zero-occurrence channels retain their
separate meanings in the event table and survival kernel.

For independent years, ordinary IS standard error is the sample standard
deviation of `W*I(M>x)` divided by `sqrt(N)`. Self-normalized error uses weighted
indicator residuals about its own ratio estimate. Kish ESS is `(sum W)^2/sum W^2`;
it is a weight diagnostic, not an equivalent record length. Error helpers require
finite vectors and nonnegative finite weights. Log-weight ESS permits `-inf`
for zero mass, but refuses NaN and positive infinity. Zero-weight ESS is zero;
standard errors require at least two years and a finite positive total weight.
Columns at risk of squaring overflow or underflow use NumPy's stable `hypot`
reduction on centered terms and weighted residuals. This preserves representable
small tail errors next to large weights. Normal-range evaluation order remains
unchanged, and self-normalized error remains invariant to common weight scale.
Near unit exceedance probability, complementary mass is accumulated directly to
avoid subtractive cancellation. The annual estimator likewise uses
a stable norm when its standard-error terms risk squaring overflow/underflow.

The independent Poisson/exponential world uses NumPy's generator, with analytic
annual AEP `1-exp(-lambda*exp(-x/scale))`. It includes empty years. Sixty thousand
years are checked at five fixed thresholds within six binomial standard deviations.
Exact finite-state checks verify weighted errors, strict ties, Poisson
annualization, scenario mixtures, strata, grid transforms and ordered limits.
Predictive mixtures average conditional **annual probabilities** before inversion;
they do not average arrival rates first. Full-uncertainty expected-probability
levels and means of realization levels remain distinct outputs.

Results 1.3 writes `ess_annual=NaN` with flag 128 to state unavailability, except on the rows of the
water-year cell measure and of the stratified rainfall- and volume-frequency reads, where it is the
simulation's effective years (Monte Carlo precision).
No annual tail ESS or ERL estimator is introduced. The original NOAA
USW00003927 bytes and acquisition hashes are retained under
`tests/fixtures/records/real`. The real-record check selects only complete
calendar years with finite daily precipitation, derives observed annual maxima,
assembles empirical exceedances, and reads numeric results with DuckDB.
It makes no claim that those observed years are IID or that daily maxima model
multi-day storm rainfall. Synthetic table IDs carry no invented observations.

## Uncertainty mechanics and applicability

The postprocessor's year-block bootstrap resamples complete **year units** with
replacement; it is ordinary IID resampling of those year units. The arch
`IIDBootstrap` reference uses its own RNG. Their streams are not expected to match;
sample-mean variance and zero-year probability are compared against all 27
possible draws of a three-year example. Bands use Type-7 percentile interpolation
and an explicit confidence level (the production default is 90%).

The circular delete-d jackknife deletes every consecutive wrapped block of
`d=3,5,7` years. It is not arch's `CircularBlockBootstrap`, which resamples
wrapped blocks with replacement. The jackknife's deleted sets are checked by
enumeration; delete-one influence is a diagnostic. Neither check demonstrates
confidence coverage. See [arch IID bootstrap](https://arch.readthedocs.io/en/latest/bootstrap/generated/arch.bootstrap.IIDBootstrap.html)
and [circular block bootstrap](https://arch.readthedocs.io/en/latest/bootstrap/generated/arch.bootstrap.CircularBlockBootstrap.html).

`StormCatalogSource` draws from the **observation years** (`observation_years`,
by default the `ceil(record_years)` years from the earliest storm year), the
zero-storm years included. Its exposure-weighted rate scaling and multinomial law
are checked; without declared observation years the default window is an
assumption about the record, not an observation history.
`CompleteYearRainfallBootstrap` and the postprocessor require the explicit
complete-year history, retain zero-storm years and refuse ineligible histories.
`PoissonRateSource` draws positive rates from the declared distribution; matching
that distribution does not justify its use for a particular catalog.

Beta limits require an externally supplied ERL and provenance; SciPy verifies
the stated Beta probability transform only. Existing failed or unqualified
rainfall-bootstrap and jackknife applicability claims remain in force. Catalog
uncertainty, Beta intervals, year-bootstrap intervals, jackknife intervals and
complete-year rainfall-bootstrap scientific acceptance require independent
coverage/representativeness evidence beyond this numerical qualification.
