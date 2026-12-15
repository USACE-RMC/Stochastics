# Volume-frequency recipes (Mode 1)

`stochastics.recipe.volume.generate_volume_frequency` decides every event of a flow-based stochastic
simulation: a stratified flow or volume magnitude, a month, a hydrograph pattern eligible in that month, and the
factor that scales the pattern to the magnitude's mean flow over the critical duration. The decisions are those
of the reference `VolumeFrequencySimulation` driver in all three modes. The reference page
[Volume-frequency recipes and hydrograph preparation](../reference/volume-recipes.md) lists the recipe columns,
streams and preparation rules; the [user guide](../guides/volume-recipes.md) runs an example.

## Mathematical formulation

With $`K`$ bins of $`M`$ events, event $`e`$ of bin $`j`$ takes its non-exceedance probability $`p_e`$ and weight $`w_e`$
from the [magnitude stratification](magnitude-stratification.md), its month $`m_e`$ and pattern $`k_e`$ by the
season-first rules (3) and (4) of the [rainfall-frequency page](rainfall-frequency.md#mathematical-formulation),
and its magnitude $`X_e = F_r^{-1}(p_e)`$ from the curve of its knowledge draw $`r`$.

**Target mean flow.** The curve is either an average-flow curve over $`D_c`$ or a volume curve:

```math
\bar q_e = \begin{cases}
X_e & \text{average-flow curve}\\[2pt]
\dfrac{X_e}{D_c \, k_{\text{unit}}} & \text{volume curve}
\end{cases}, \qquad
k_{\text{unit}} = \begin{cases}
3600 / 43560 \ \text{acre-ft per cfs-hour} & \text{US customary}
\\ 3600 \ \text{m}^3 \text{ per (m}^3\text{/s)-hour} & \text{metric}
\end{cases} \qquad (1)
```

($`D_c k_{\text{unit}}`$ is evaluated first, then the division).

**Hydrograph preparation.** A pattern's samples $`(t_i, y_i)`$ are resampled onto the model grid by linear
interpolation in hours from the pattern origin $`t_0`$, with missing values read as zero and the end values held:

```math
P[k] = \mathop{\mathrm{Linear}}(h, y)\!\left(\frac{\mathop{\mathrm{AddHours}}(t_0, k \Delta t) - t_0}{\text{ticks per hour}}\right),
\qquad h_i = \frac{t_i - t_0}{\text{ticks per hour}}. \qquad (2)
```

The peak window is the first maximizing start of the rolling $`K_c`$-step sum,

```math
s_0 = \sum_{t < K_c} P[t], \qquad s_\tau = s_{\tau-1} + P[\tau + K_c - 1] - P[\tau - 1], \qquad
\tau^\ast = \min \arg\max_\tau s_\tau, \qquad (3)
```

and the pattern's peak-window mean flow is $`\bar P = s_{\tau^\ast} / K_c`$.

**Scale factor and scaled hydrograph.**

```math
\lambda_e = \bar q_e / \bar P_{k_e}, \qquad
Y[t] = \begin{cases}
\lambda_e P[t] & \texttt{entire\_pattern}, \text{ or } \tau^\ast \le t < \tau^\ast + K_c
\\ P[t] & \text{otherwise.}
\end{cases} \qquad (4)
```

Both scaling modes give the peak window the mean flow $`\bar q_e`$, so $`\lambda_e`$ does not depend on the mode; the
modes differ outside the window exactly as in Mode 2.

## Numerical implementation

The streams (`Magnitude`, `Seasonality`, `Patterns`), the two stream layouts, the knowledge draws
(`FrequencyCurve.Uncertainty`, `Seasonality.Uncertainty`, `Epistemic`) and the skip rule are those of
[Mode 2](rainfall-frequency.md#numerical-implementation). The interpolation is RMC.Numerics
`Linear.Interpolate`; the rolling sum keeps the first strictly larger sum, so ties go to the earliest window.
The summary's `content_hash` binds the grid, the unit table and the prepared ordinates as little-endian float64.

## Parameters

| Symbol or argument | Meaning | Range | Units (US / SI) |
|---|---|---|---|
| `curve` ($`F`$) | average-flow or volume frequency curve over $`D_c`$ | `AverageFlow` or `Volume` | cfs / m³/s, or acre-ft / m³ |
| $`D_c`$ | critical duration | whole number of steps within the window | h |
| $`k_{\text{unit}}`$ | storage of one flow-hour | $`3600/43560`$ or $`3600`$ | acre-ft per cfs-h / m³ per (m³/s)-h |
| pattern ordinates $`P`$, $`\bar P`$, $`\bar q`$ | flows | $`P \ge 0`$, $`\bar P \gt 0`$ | cfs / m³/s |
| $`\lambda`$ | scale factor | finite, non-negative | dimensionless |

The magnitude stratification, seasonality and pattern parameters are those of
[Mode 2](rainfall-frequency.md#parameters).

## Assumptions and limitations

- One primary source; the mean flow over $`D_c`$ is assumed to be the magnitude that governs the response, the
  pattern carrying the rest of the hydrograph's shape and volume.
- Zero-weight pattern entries are left out of the summary, so pattern ordinals agree with the holder's set positions
  only when the set has none. Tabular curves are refused in this generator.
- Copula-linked and resampled-record secondary sources are added by
  [`add_secondaries`](secondary-sources.md), not by this function.
- A volume-frequency recipe is consumed by a holder that applies `stochastics.apply.hydrograph.write_volume_event`.

## Verification

| Evidence | Kind | Where |
|---|---|---|
| Decisions, slots, modes, refusals, Parquet round trip | regression | `tests/recipe/test_volume_generator.py`, `tests/test_hydrograph_preparation.py`, `tests/apply/test_hydrograph_apply.py` |
| The within-bin rules against plain Monte Carlo | numerical verification | [Importance sampling against plain Monte Carlo](../reference/sampling-verification.md) (the Mode 2 magnitude problem; the stratification is shared) |

**Scientific validation on observed flow or volume frequency is unqualified.**

## References

- Smith, C. H. (2018). A robust and efficient stochastic simulation framework for estimating reservoir
  stage-frequency curves with uncertainty bounds. ANCOLD.
- Nathan, R., and Weinmann, E. (2013). *Australian Rainfall and Runoff Discussion Paper: Monte Carlo Simulation
  Techniques*. Engineers Australia.
