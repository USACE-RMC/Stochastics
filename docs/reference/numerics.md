# Numerics

The package computes every numerical primitive with [RMC.Numerics](https://github.com/USACE-RMC/Numerics),
the USACE Risk Management Center's numerical library, and calls it directly through the
[`pynumerics`](https://github.com/USACE-RMC/Numerics/tree/main/python/pynumerics) wrappers: there is no
package layer in between. `pynumerics` loads `Numerics.dll` (the RMC.Numerics release the
[dependency matrix](../development/dependency-matrix.md) pins) once per process and owns the CoreCLR
loader, the bit-exact array marshaling and the typed wrappers. `tests/numerics` checks the loaded assembly's
identity (its version and SHA-256).

The .NET 10 runtime must be installed beside Python (see the installation notes in the README).

Rules for contributors:

- Survey `pynumerics`, and RMC.Numerics behind it, before writing any numerical helper. A missing
  primitive is added to RMC.Numerics, or a missing wrapper to `pynumerics`, never reproduced in Python.
- Prefer the array overloads: a NumPy array passed to `inverse_cdf`, `cdf`, `ccdf`, `pdf`, `standard_z` or
  `Linear.interpolate` crosses into .NET once and Numerics evaluates each element in turn, the same
  values as a scalar loop at a fraction of the cost. Scalar calls bind the `double` overload once per
  object, but each still crosses the runtime boundary (about 2 to 5 microseconds).
- An ensemble held as parameter rows crosses as rows: `parameter_set_quantile_table` (many quantiles of
  many rows in one call), `parameter_set_validity` and `parameter_set_distributions` (one .NET
  distribution per row, ready for `UncertaintyAnalysisResults`).
- The wrappers raise `ValueError`, `ArithmeticError`, `RuntimeError` and `NotImplementedError` for the .NET
  argument and arithmetic exceptions, with the Numerics message.
- The `pynumerics` distributions are mutable; a record that keeps one holds its `frozen()` copy, which
  is read-only, hashable and equal to any distribution of its family with bitwise-equal parameters.
- Configurations and records keep the snake-case spellings of the Numerics enumerations
  (`"normal_z"`, `"log10_uniform"`); the `pynumerics` enums resolve them, and writers record
  `member.name.lower()`.
- The Mersenne Twister of `stochastics.random` is a NumPy reproduction kept for hot loops (it fills whole
  arrays without crossing the runtime per draw); a test holds it to `Numerics.Sampling.MersenneTwister`
  value for value.

## Conventions

The vocabulary is Numerics': `inverse_cdf` is `InverseCDF`, `ccdf` is `CCDF`, `inverse_ccdf` the
survival-space quantile, and the constructor and property names follow the families' documented
parameters.

| Family | Constructor | Numerics parameters |
|---|---|---|
| `GeneralizedExtremeValue` | `location, scale, shape` | `Xi, Alpha, Kappa` (Hosking κ; the hydrologic, Coles, shape is `-shape`) |
| `GeneralizedPareto` | `location, scale, shape` | `Xi, Alpha, Kappa` (Hosking κ) |
| `Gumbel` | `location, scale` | `Xi, Alpha` |
| `Normal` | `mean, standard_deviation` | `Mu, Sigma` |
| `LogNormal` | `mean_of_log, standard_deviation_of_log, base=10` | `Mu, Sigma` of `log10 X` |
| `LnNormal` | `mean, standard_deviation` | `Mean, StandardDeviation` of `X` |
| `PearsonTypeIII` | `mean, standard_deviation, skew` | `Mu, Sigma, Gamma` |
| `LogPearsonTypeIII` | `mean_of_log, standard_deviation_of_log, skew_of_log, base=10` | `Mu, Sigma, Gamma` of `log10 X` |
| `KappaFour` | `location, scale, shape, shape2` | `Xi, Alpha, Kappa, Hondo` |
| `Uniform` | `minimum, maximum` | `Min, Max` |
| `Poisson` | `rate` | `Lambda` |
| `Beta` | `alpha, beta` | `Alpha, Beta` |

## Parameter ensembles

A `ParameterEnsemble` holds parameter rows of one family with optional weights and the SHA-256
digest recorded for an imported ensemble (`FrequencyCurve.ensemble_digest`):
each row's values in .NET `G17` text joined by `|`, then `;` and the weight in `G17`, then a
newline, hashed as UTF-8; rows without weights digest with weight zero, the `ParameterSet`
default. `equal_weight(prng_seed)` reproduces the equal-weight resample of
`FrequencyCurve.Estimate(IList<ParameterSet>)` (the cumulative-weight walk with a Mersenne
Twister seeded by `PRNGSeed`; equal weights keep the rows).

The JSON product is the `stochastics.numerics.parameter-ensemble` contract, version 1.0 (the contract
name predates the module's move to `stochastics.frequency.ensemble` and is unchanged):

| Key | Content |
|---|---|
| `contract`, `version` | `"stochastics.numerics.parameter-ensemble"`, `"1.0"` |
| `family` | the Numerics `UnivariateDistributionType` name |
| `parameter_names` | the family's Numerics parameter names, in order |
| `values` | the rows, one array of doubles per parameter set |
| `weights` | the row weights, or `null` |
| `source` | free text |
| `base` | `LogNormal` and `LogPearsonTypeIII` only (`LOG_BASE_FAMILIES`): the logarithm base the rows are evaluated in, finite and greater than one; a record without it is in base 10 (`DEFAULT_LOG_BASE`, the Numerics default); not part of the digest. The other families' records hold no `base` |
| `digest` | the ensemble digest of the rows and weights |

`ParameterEnsemble(..., base=...)` sets the base of a log family (default 10) and refuses a base on any other
family; the rows' distributions, `equal_weight` resamples and equality carry it. `to_json` and `to_parquet` write the base;
a CSV or XLSX table carries none, so `from_bestfit(..., base=...)` takes it as an argument (default 10). The full
rule is [contracts Section 25](../contracts.md#25-parameter-ensemble-stochasticsnumericsparameter-ensemble-10).

`from_bestfit` reads a CSV or XLSX parameter-set table with a header row through the per-family
column map `BESTFIT_COLUMNS` (for the GEV, `Xi`/`Location`, `Alpha`/`Scale`, `Kappa`/`Shape`,
plus an optional `Weight` column); `from_curve_xml` reads the imported ensemble of a
serialized `FrequencyCurve` and checks it against the curve's `EnsembleDigest`.

::: stochastics.frequency.ensemble
