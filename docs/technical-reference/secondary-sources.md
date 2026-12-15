# Secondary sources

`stochastics.recipe.secondaries.add_secondaries` adds the decisions of secondary inflow sources to a primary
event recipe: a copula-linked magnitude with its own pattern and scale factor, or a seasonal date-index chain over
the source's record with optional record knowledge uncertainty. The reference page
[Secondary sources](../reference/secondary-sources.md) lists the streams, columns, recipe members and refusals;
the [user guide](../guides/secondary-sources.md) runs an example.

## Mathematical formulation

**Copula-linked secondary.** Let $`C`$ be a bivariate copula on the primary's non-exceedance $`U_1`$ and the
secondary's $`U_2`$. Given the primary event's $`p`$, the secondary's probability is the conditional inverse at an
independent uniform $`v`$,

```math
C_{2 \mid 1}(u_2 \mid p) = \frac{\partial C(p, u_2)}{\partial p}, \qquad
u_2 = \mathop{\mathrm{clamp}}\!\Big(C_{2 \mid 1}^{-1}\big(\mathop{\mathrm{clamp}}(v) \mid p\big)\Big), \qquad (1)
```

$`\mathop{\mathrm{clamp}}(x) = \min(\max(x, 10^{-12}), 1 - 10^{-12})`$. The secondary magnitude is
$`x_2 = G^{-1}(u_2)`$ for its marginal $`G`$, and its target mean flow over its own critical duration $`D_2`$ is

```math
\bar q_2 = \begin{cases} x_2 & \text{average-flow basis}\\ x_2 / (D_2 \, k_{\text{unit}}) & \text{volume basis} \end{cases} \qquad (2)
```

with $`k_{\text{unit}}`$ of [Mode 1](volume-frequency.md#mathematical-formulation), equation 1. The pattern is the
first of the event month's pool of the secondary's own patterns whose cumulative normalized weight exceeds an
independent uniform $`w`$, and the scale factor is $`\lambda_2 = \bar q_2 / \bar P`$ with $`\bar P`$ the pattern's
peak-window mean flow over $`D_2`$. The dependence between sources is therefore the copula's between the two
magnitudes; the patterns are independent given the month.

**Seasonal secondary.** The source's routed window is gathered from its record by an event-window chain of
length $`L`$ (the recipe's window) whose candidates lie in the event month plus or minus $`m`$ months for the whole
window (`SeasonWindow.month(m)`, event anchor): a block chain or a nearest-neighbour chain of
[Date-index chains](date-index-chains.md), equations 2, 4 and 5. One chain per routed event is
shared by every seasonal secondary, so the sources keep the record's joint behaviour.

**Record knowledge uncertainty.** With `variant_block_steps` $`L_v`$ the record is resampled once per knowledge draw
into a month-aligned variant $`v`$ ([Date-index chains](date-index-chains.md), record variants) and the event chain
indexes the variant: the record step of chain step $`k`$ is $`v[i_k]`$. `FullUncertainty` draws one variant per
realization and `Predictive` one per `ku_group`.

## Numerical implementation

- The conditional inverse is RMC.Numerics `BivariateCopula.InverseCDF`: closed form for the Normal, Clayton,
  Frank and Ali-Mikhail-Haq families, through the Student-t quantile for the Student-t copula, and a Brent solve
  of $`C_{2 \mid 1}(u_2 \mid p) = v`$ for the Gumbel and Joe families.
- Streams `Secondary:<token>.Conditional` and `Secondary:<token>.Patterns` (copula-linked), `Chain:secondary`
  (seasonal), `Chain:secondary.Variant` (variants),
  laid out as the recipe's layout. Every event draws the copula streams, routed or not; unrouted events consume
  no chain draws.
- The copula and the marginal are cloned privately; the copula's attached marginals are never read.

## Parameters

| Argument | Meaning | Range | Units (US / SI) |
|---|---|---|---|
| `copula` ($`C`$) | bivariate copula | parameter within the family's bounds; Student-t $`\nu \gt 2`$ | dimensionless |
| `marginal` ($`G`$) | secondary magnitude distribution | any RMC.Numerics univariate distribution | cfs / m³/s or acre-ft / m³ |
| `critical_duration_hours` ($`D_2`$) | secondary critical duration | whole steps within the window | h |
| `basis` | `average_flow` or `volume` | | |
| $`m`$ (month tolerance) | seasonal pool half-width | 0 to 5 | months |
| $`L_v`$ (`variant_block_steps`) | record variant block length | 1 to the record length | steps |

## Assumptions and limitations

- Copula-linked secondaries condition on a flow-based primary event and require a `volume-frequency` recipe; the
  reference rainfall driver refuses them.
- The copula parameters are fixed across realizations (no copula parameter uncertainty).
- A seasonal secondary can only reproduce flows the record holds, and its dependence on the primary is through the
  shared month (and, in the default mode, the shared chain), not through magnitude.
- The record is regridded to the model step by its holder.

## Verification

| Evidence | Kind | Where |
|---|---|---|
| Default-mode shared chains, recipe validity, Parquet round trips, refusals, the guide's example | regression | `tests/recipe/test_secondaries.py`, `tests/recipe/test_secondary_patterns.py` |
| The chain kernels against independent implementations | numerical verification | [Date-index chains](date-index-chains.md#verification) |

**Scientific validation of the joint behaviour of sources is unqualified.**

## References

- Genest, C., and MacKay, J. (1986). The joy of copulas: bivariate distributions with uniform marginals. *The
  American Statistician*, 40(4), 280-283.
- Joe, H. (2014). *Dependence Modeling with Copulas*. CRC Press.
- Lall, U., and Sharma, A. (1996). A nearest neighbor bootstrap for resampling hydrologic time series. *Water
  Resources Research*, 32(3), 679-693.
