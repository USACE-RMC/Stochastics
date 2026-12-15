# Volume-frequency recipes (Mode 1)

The formulation, its assumptions and the verification record are on the technical reference page [Volume-frequency recipes (Mode 1)](../technical-reference/volume-frequency.md).

`stochastics.recipe.volume.generate_volume_frequency` emits the sampling decisions of volume-frequency
simulation as a `stochastics.recipe` 1.0 recipe of design `volume-frequency`.
`stochastics.hydrograph_preparation` prepares hydrograph patterns and their summaries, and
`stochastics.apply.hydrograph` scales them. The [user guide](../guides/volume-recipes.md) shows a complete run.

## Per-event algorithm

For bins `j = 0..K-1` with `M` events each (`E = K M` per realization):

1. **Magnitude.** Bin `j`'s `M` uniforms (the stream `Magnitude`, bin-major) go through
   `MagnitudeStratification.sample_bin`, which returns the non-exceedance probabilities `p` and weights `ω` of the
   within-bin rule:

    | Rule | `p` | `ω` |
    |---|---|---|
    | `uniform_in_variate` | uniform in the scale's variate between the bin's variate bounds | bin mass / M |
    | `uniform_in_probability` | uniform in probability between the bin's bounds | bin mass / M |
    | `midpoint` | the bin's midpoint (`StratificationBin.midpoint`) | bin mass / M |
    | `importance_weighted` | uniform in the variate | the within-bin density `dp/dv` of each draw, self-normalized over the bin's batch (summed in draw order) to the bin mass |

    The scales (`normal`, `gumbel`, `uniform`, `log10_uniform`) are RMC.Numerics `Stratify` importance
    distributions. An event with `1 - p` above the skip AEP gets `status = 1`: its weight is non-exceeding mass and it
    is not routed; later draws do not shift.
2. **Month.** `month = min{i : u < F_i}` over the cumulative seasonality `F_i = Σ_{k≤i} w_k / Σ w` (declared order,
   `F_12 = 1`), with `u` from the stream `Seasonality`. `event_start` is the .NET ticks of
   `(anchor_year, month, anchor_day_of_month)` (2001 and 15 by default).
3. **Pattern.** Within the month's pool (eligible patterns with positive weight, in pattern order) the first pattern
   whose cumulative normalized weight exceeds `u` from the stream `Patterns`, else the pool's last pattern.
4. **Target mean flow** (`VolumeFrequencySimulation.ToTargetMeanFlow`): $`\bar q = X`$ for an average-flow
    curve and $`\bar q = V / (D_c\,k_{\text{unit}})`$ for a volume curve, where $`X, V = F^{-1}(p)`$,
    with `k_unit = UnitConstants.StoragePerFlowHour`: `3600 / 43560` acre-feet per cfs-hour (US customary) or
    `3600` cubic metres per m3/s-hour (metric). `F^{-1}` is the RMC.Numerics inverse CDF of the curve (the parent for
    a certain curve, the tabulated mean curve for an uncertain curve in `PointEstimate`, the realization's ensemble
    row in the knowledge-uncertainty modes).
5. **Scale factor.** `λ = q̄ / peak_value`, one IEEE division, where `peak_value` is the pattern's peak-window mean
   flow `S / K_c` (`S` the peak-window flow sum, `K_c = D_c / Δt` steps). Both scaling modes preserve the peak
   window, so `λ` does not depend on the mode.

Event columns: `nonexceedance = p`, `weight = ω`, `stratum_id = j`, `magnitude = F^{-1}(p)`, `areal_factor = 1`,
`target = q̄`, `pattern_id`, `scale_factor = λ`, `month`, `event_start`, `status`.

## Hydrograph preparation

For an entry resolved to samples `(t_i, y_i)` (a window entry keeps the base-record samples with
`start ≤ t_i ≤ end`, from its own base record or the default one), the prepared ordinate at step `k` is

```math
P[k] = \mathop{\mathrm{Linear}}(h, y)\big((\mathop{\mathrm{AddHours}}(t_0, k\,\Delta t) - t_0)/\text{TicksPerHour}\big),\qquad h_i = (t_i - t_0)/\text{TicksPerHour}
```

with missing `y_i` read as zero, the end values held outside the samples (RMC.Numerics `Linear.Interpolate`), a
single sample filling the grid. The peak window is found by a rolling sum: `s_0 = Σ_{t<K_c} P[t]`,
`s_τ = s_{τ-1} + P[τ+K_c-1] - P[τ-1]`, keeping the first strictly larger sum (ties to the earliest window). Refusals:
negative ordinates, a zero peak window, an empty extraction window, a window entry without a base record, a set
without a positive weight sum.

The summary row (`stochastics.pattern-summary` 1.0, kind `hydrograph`) holds `peak_value = S / K_c`,
`peak_start_step = τ*`, `value_unit` `cfs` or `m3/s`, and `content_hash = SHA-256("stochastics.pattern.v1" ‖
grid_fingerprint ‖ unit_table_fingerprint ‖ P as little-endian float64)`.

## Apply kernel

```math
Y[t] = \begin{cases}\lambda P[t] & \texttt{entire\_pattern}, \text{ or } \tau^* \le t < \tau^* + K_c\\ P[t] & \text{otherwise}\end{cases}
```

for `t < n_w`; steps beyond the window are not written. Refusals: a negative or nonfinite factor, a short
destination, a window outside the ordinates.

## Modes and streams

| Mode | Layout | Natural-variability streams | Knowledge draws |
|---|---|---|---|
| `PointEstimate` | `stochastics-single-pass-v1` | one table of `E` uniforms per stream from `MersenneTwister(derive_seed(seed, name))` | none |
| `Predictive` | `stochastics-single-pass-v1` | as `PointEstimate` | one per event (`ku_group = event_index`) |
| `FullUncertainty` | `stochastics-full-uncertainty-v1` | per realization a generator seeded from `seed_vector(seed, name, R)` | one per realization |

Streams: `Magnitude`, `Seasonality`, `Patterns`; the model's event slots by their own names (seed slots draw
`Next(1, int.MaxValue)`); the knowledge streams `FrequencyCurve.Uncertainty`, `Seasonality.Uncertainty`,
`Epistemic` (or `Epistemic:{consumer}`) and the row-slot streams through `stochastics.knowledge.draw_knowledge`. Every name is a row of `stochastics.streams.REGISTRY`.

## Parameters and units

| Parameter | Unit |
|---|---|
| `curve` | cfs or m3/s (average flow), acre-feet or cubic metres (volume), over `D_c` hours |
| `grid.time_step_hours`, `grid.critical_duration_hours` | hours; `D_c` an integral multiple of the step within the window (the ratio within 1e-6 relative of a whole number, which is the critical step count) |
| pattern flows, `peak_value`, `target` | cfs or m3/s |
| `scale_factor` | dimensionless |

Assumptions: one primary source; the hydrograph summaries were prepared on the declared grid; zero-weight entries
are left out of the summary (they are never sampled, so pattern ordinals agree with the holder's set positions only when the
set has none).

## Verification

Unit tests: `tests/recipe/test_volume_generator.py` (decisions, slots, every mode, refusals, the Parquet round trip),
`tests/test_hydrograph_preparation.py` and `tests/apply/test_hydrograph_apply.py`.

## References

- Smith, C.H. (2018). A robust and efficient stochastic simulation framework for estimating reservoir
  stage-frequency curves with uncertainty bounds. ANCOLD.
- Nathan, R., and Weinmann, E. (2013). Australian Rainfall and Runoff Discussion Paper: Monte Carlo Simulation
  Techniques. Engineers Australia.

::: stochastics.recipe.volume

::: stochastics.hydrograph_preparation

::: stochastics.apply.hydrograph
