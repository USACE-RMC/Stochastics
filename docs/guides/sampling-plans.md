# Fixed sampling plans

Stochastics can allocate all randomness before a run starts. Opt into
`stochastics.sampling.plan` 1.0 with `sampling_plan` on
`generate_rainfall_frequency` or `generate_sst_fixed_quota`:

```python
settings = {"design_id": "basin-study", "revision": 1,
            "ku_method": "LatinHypercube", "nv_method": "MonteCarlo"}
# Add sampling_plan=settings to your existing generator call.
# Save the resulting recipe; it embeds the complete plan in manifest.inputs.
```

Use `SamplingPlan.from_document(recipe.manifest.inputs["sampling_plan"])`
to obtain the immutable plan, `plan.write("plan.json")` to save it, and
`SamplingPlan.read("plan.json")` to replay it in the same generator call.
The input identities, allocation, master seed and declared streams must match.
An existing different plan file is never overwritten. To add observations,
create a new revision and output path; a running design cannot be extended.

Each sample has a stable `plan.sample_id(event_index)`. Scheduling, batch
size, retry order and job numbering do not enter its random assignment.
Recipes and their slices retain the complete-run identity. Consumers receive
already assigned values and seeds; they do not recreate a Go RNG sequence.
The generators' own stream layouts remain the default when `sampling_plan` is omitted.

The plan's API is `stochastics.sampling.plan` and its binding to a generator call
`stochastics.recipe.sampling_plan` ([reference](../reference/recipe.md#stochasticsrecipesampling_plan)).

## Methods and weights

### Per-event jobs and seeds.json

After generating a recipe with the fixed plan, create its slice index and the
Stochastics-owned assignment companion:

<!-- snippet: setup
from pynumerics.distributions import GeneralizedExtremeValue
from stochastics.frequency.curve import FrequencyCurve
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.sampling.stratify import MagnitudeStratification

grid = GridDeclaration(time_step_hours=1.0, window_steps=6, critical_duration_hours=3.0)
units = ForcingUnitTable({"unit_id": ["upper", "lower"], "name": ["Upper", "Lower"], "kind": ["subbasin", "subbasin"],
                          "area": [30.0, 10.0], "area_fraction": [0.75, 0.25], "declared_order": [0, 1],
                          "geometry": [None, None], "crs": [None, None]})
patterns = PreparedStormPatterns(grid, units, [[[0.2, 0.6, 1.0, 0.4, 0.1, 0.0], [0.1, 0.5, 0.9, 0.5, 0.2, 0.0]]],
                                 pattern_keys=["only"], weights=[1.0], eligible_months=[[True] * 12])
curve = FrequencyCurve.from_distribution(GeneralizedExtremeValue(2.0, 0.6, -0.1), "PrecipitationDepth", "USCustomary", 3.0)
recipe = generate_rainfall_frequency(curve=curve, magnitude=MagnitudeStratification(1e-4, 0.99, 4), grid=grid,
                                     patterns=patterns.summary, units=units, events_per_bin=2, master_seed=11, seasonality=[1] * 12,
                                     sampling_plan=settings)
-->

```python
from stochastics.recipe.slices import write_slices
from stochastics.sampling.jobs import JobAssignments

index = write_slices(recipe, "slices", first_job_number=2, rows_per_job=1)
jobs = JobAssignments.from_recipe(recipe, index)
jobs.write("seeds.json")
# A worker receives the recipe side tables, slice index and the assignment file.
rows = JobAssignments.read("seeds.json").read_job(
    "slices", 2, recipe=recipe, index=index)
```

Job 2 receives sample 0. Starting at 1, 2 or another positive number changes
only job labels, never randomness or weights. The file stores the plan's NV
seeds/uniforms and KU assignments, and binds them to the exact recipe and slices.
Retry and scheduling order cannot change values. A different run or revised
plan needs a new output path. Raw legacy `event_seed`/`realization_seed` files
are not this versioned contract and are refused.

The plugin planner can publish `seeds_json` alongside `recipe` and
`recipe_slices`. Each `export-event` declares that file plus `recipe_slices`
and its positive CC `event_index`. A missing declared assignment is an error.
One row per job is required for this adapter; existing multirow slice workflows
remain available without it. See contracts section 42.1 for the exact schema.

KU and NV support ordinary Monte Carlo and randomized Latin hypercube
percentiles. NV receives a separate randomization for each KU realization and
each fixed-quota stratum. In an LHS column of length N, every half-open
probability cell `[j/N, (j+1)/N)` occurs once. This is the marginal design of
[McKay, Beckman and Conover (1979)](https://doi.org/10.1080/00401706.1979.10489755).

The existing magnitude and SST samplers transform supplied uniforms and retain
their existing weights. The plan's stratum masses are allocation metadata;
they are not likelihood ratios. A fixed-quota recipe remains fixed-quota,
including its normalization rule. LHS observations are never relabeled IID
Poisson events. Proposal probabilities and conditional ratios remain with the
bound sampling design and the generated recipe.

Percentile-capable KU sources use the plan's MC/LHS columns. Weighted ensemble
rows use those columns against the stored categorical weights, even when draw
count equals ensemble size. This is the new opt-in contract; legacy row mapping
is unchanged. Existing seed-driven sources (for example Dirichlet seasonality
and catalog bootstrap) receive explicit run-level source seeds and retain
their documented source method. An LHS setting does not turn those sources
into an LHS procedure. Catalog bootstrap explicitly requires MC.

The lower-level `build_sampling_plan` also supports `Bootstrap` (N whole
observational units sampled with replacement, N draws per replicate) and
`Jackknife` (delete each unit once). Both record their indices; neither uses
LHS. They are index contracts, not confidence-interval coverage claims.

New KU stratified/importance methods are reserved for a future plan version.
That extension must declare target and proposal measures, absolute-continuity
requirements, sample allocation, and the complete likelihood ratio at the KU
level; it must not reuse NV weights or adapt a running plan. It is unsupported
in version 1.0. Eventstore integration is also outside this file/recipe contract.

## Supported adapters and qualification

The opt-in generators support PointEstimate and FullUncertainty. Predictive,
volume/chain drivers and secondary-source expansion retain their existing
interfaces and have no plan adapter yet. Use the default layout for them.
The plugin accepts plan settings or a plan file for Mode 2, with an optional
plan-file output through its existing file and object-store interface. No claim of
live AWS deployment acceptance follows from local store tests.

Qualification separates replay/schema/occupancy/weight tests from bounded
known-parent recovery against SciPy. The protocol is in
`verification/python/fixed-plan-benchmarks.md`; numerical observations and
platform receipts accompany each executed run. UQ coverage and scientific
applicability require their own studies.
