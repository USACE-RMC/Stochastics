# Fragility and system response

Structures that can fail (dams, levees and the breach sites of a levee segment) are described by response curves:
the probability of failure as a function of the load, read as the distribution of the structure's capacity. A
recipe draws each structure's capacity once per synthetic year, and the trigger kernel reads it back as a trigger
load for each routed event. The method follows the RMC report on system-response sampling (RMC-TR-2026-02).

| Step | Module | What it does |
|---|---|---|
| Curves | `stochastics.fragility.curves` | The response-curve record (contract `stochastics.fragility.response-curve` 1.0 for tables and 1.1 for compositions), its capacity inverse, and the combinations: failure modes at one location (`combine_modes`), a segment curve spread over its breach sites (`downscale`) and the SQRA step (`sqra_step`) |
| Readers | `stochastics.fragility.readers` | The cloud-compute fragility plugin's JSON and CSV (`read_plugin_curves`), System-Response output (`read_system_response`) and the system-response-function XML (`read_response_function_xml`) |
| Draws | `stochastics.recipe.fragility` | `add_fragility`: one capacity uniform per structure and synthetic year, in one of four designs (`FRAGILITY_DESIGNS`: `independent`, `competing-risks`, `segment-pick-one`, `segment-downscale`) |
| Triggers | `stochastics.apply.fragility` | `trigger_elevations` (each event's trigger load), `governing_modes`, `annual_failure_flags`, and `failure_elevations` for the cloud-compute runners |
| Files | `stochastics.exports.ffrd` | `write_failure_elevations`: the fragility plugin's table and per-event JSON ([Files other FFRD plugins read](ffrd-files.md)) |

## What a shared annual capacity means

Each structure draws its capacity once per synthetic year from its own `Fragility.Capacity:<token>`
stream. Compare every event peak with that same capacity. Adding another structure leaves existing
streams unchanged. A fresh capacity for every event gives repeated chances to encounter a weak structure.

A tabulated curve is linear between nodes. Failure probability is zero below the first load.
A positive first probability places an atom at that load. A uniform above the last probability gives an
infinite trigger. On a plateau the inverse returns the first load reaching the requested probability.

For independent modes at one location, combine the probabilities **at the queried load**.
For an equal-load segment with $`K`$ independent sites, use the per-site probability on the right.

```math
F_{\rm modes}(x)=1-\prod_j\bigl(1-F_j(x)\bigr),
\qquad
F_{\rm site}(x)=1-\bigl(1-F_{\rm segment}(x)\bigr)^{1/K}.
```

For a tabulated segment curve, invert at $`1-(1-U)^K`$ with an independent annual uniform
$`U`$ for each site. The package evaluates composed curves from their components and inverts
the resulting monotone function. Evaluating the formula only at the knots and then interpolating
can introduce substantial error on a coarse table.

| Unit linear curve at a load of 0.5 | Failure probability |
|---|---:|
| One segment | 0.500000 |
| Each of two independent sites | 0.292893 |
| At least one of those sites | 0.500000 |
| Either of two independent unit-linear failure modes | 0.750000 |

With unequal site loads, use each site's own maximum over the year. Use `competing-risks` when the
identity of the first failure mode matters. A `segment-pick-one` draw selects one site for the year
and uses the original segment curve there. Applying a downscaling formula to a binary breach flag
leaves the flag unchanged.

## Actual years and integration cells

Use `annual_failure_flags` for actual synthetic years. With importance-sampled storms, use the
full year likelihood ratio when averaging these flags. For [water-year cells](../guides/water-year-cells.md),
the rows are conditional integration samples. Compare each load to `trigger_elevations`, take the
union over structures **within each event**, and integrate those indicators with `estimate_cells`.
Annual flags reject cell layouts.

When upgrading, regenerate the trigger elevations and reroute any hydraulic runs affected by
multi-site, multi-mode or lower-endpoint changes. Original mode tables can be reused. A flattened
table of previously combined probabilities cannot recover the individual mode laws.

## API

::: stochastics.fragility
    options:
      members: false

::: stochastics.fragility.curves

::: stochastics.fragility.readers

::: stochastics.recipe.fragility

::: stochastics.apply.fragility
