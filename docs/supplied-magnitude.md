# Supplied magnitude uncertainty and explicit support extension

`stochastics.frequency.supplied.build_supplied_frequency` accepts certain tables,
parametric distributions and their existing estimated/imported ensembles, and a
bounded subset of magnitude-uncertain tables. It does not infer uncertainty from
deterministic depths or assign uncertainty to an AEP.

```python
from stochastics.frequency.supplied import build_supplied_frequency

definition = {
    "kind": "tabular",
    "uncertainty": {"mode": "magnitude", "confidence_interval_width": 0.9},
    "rows": [
        {"aep": 0.99, "distribution": {"family": "Uniform", "parameters": [2, 4]}},
        {"aep": 0.1, "distribution": {"family": "Uniform", "parameters": [5, 8]}},
        {"aep": 1e-8, "distribution": {"family": "Uniform", "parameters": [12, 18]}},
    ],
}
curve = build_supplied_frequency(definition, duration_hours=72, unit_system="us", basis="point")
```

Each row supplies an uncertainty distribution of precipitation magnitude. The
owner `TabularFrequencyCurve` wraps `UncertainPairedData`: X is the exact
representable non-exceedance node `1 - aep`, and Y is its Numerics distribution.
One caller-assigned percentile is applied at every row, giving a co-monotonic
curve. The point estimate is the median, **not** an expected E[F] mean curve.
Preview lower/upper curves use `(1-width)/2` and `(1+width)/2`; no Monte Carlo
sampling or additional seed is introduced by construction or preview.

The supplied facade deliberately supports these coherent families only:

| Family | Ordered parameters | Required coherence |
| --- | --- | --- |
| Uniform | Minimum depth, maximum depth | `0 <= minimum < maximum`; both endpoint sequences strictly increase with rarity |
| LogNormal | Mean log10 depth, standard deviation of log10 depth | Means strictly increase with rarity; every row uses the same positive standard deviation |

These restrictions establish ordered nonnegative quantiles for every common
percentile. Mixed families, unequal lognormal standard deviations, Normal
magnitude distributions (which permit negative rainfall), arbitrary per-node
families, crossing percentile curves and probability-side uncertainty are
refused. Bounds/parameters are supplied evidence, not confidence intervals
converted into an assumed distribution. The general owner has wider native
capabilities; this facade does not claim to qualify every native combination.

`TabularFrequencyCurve.to_json`/`from_json` use
`stochastics.frequency.tabular` / `1.0` and retain original binary floating-point
AEP values without reconstructing them from non-exceedance nodes, per-row distributions, descriptors and reporting
interval width. Display identity is excluded from scientific content identity.
JSON source definitions and raw editor text remain separate artifacts; the
curve JSON is a native-ready scientific representation, not the raw source.

## Certain-table extension

Only a certain table can opt in to `extension`:

```json
{
  "kind": "tabular",
  "rows": [{"aep": 0.5, "depth": 5}, {"aep": 0.01, "depth": 10}],
  "uncertainty": {"mode": "none"},
  "extension": {"mode": "normal_z", "frequent_aep": 0.99, "rare_aep": 1e-8}
}
```

The bounds must be representable interior AEPs containing the entire raw support.
Numerics' existing end-segment extrapolator evaluates the explicit outer nodes
in depth/NormalZ coordinates. A new empirical table contains those boundary
nodes and every original node, with the original transforms and `None`
extrapolation. No surrogate is fitted. The original-range interpolation is
unchanged; extension-interval interpolation matches the owner extrapolator to
floating-point tolerance. Negative/nonfinite depths and contracting bounds are
refused. No universal tail limit is invented.

Call `preview_supplied_frequency(curve, definition=definition)` to show the raw
rows, extension onset and requested bounds, with a separate SHA-256 of the exact
numeric source definition. The curve content hash also covers descriptors and
the actual bounded scientific support. Required rainfall coverage (0.9 to
1e-8) is a preview assessment, while execution checks the actual sampled range,
which can reach 0.99. Missing/unsupported tails never become qualified support
merely because the underlying empirical implementation holds an endpoint.

Uncertain-table extension is refused: the native uncertain-table owner does not
carry an extrapolation policy. Supply actual outer uncertainty nodes instead.
