# Run a rainfall uncertainty workflow

The repository example `examples/sst_rainfall_uq_workflow.py` constructs a small, explicitly
synthetic observation record, prepares rainfall products, runs complete-year uncertainty methods,
and exports all arrays and refusal states. It then reloads the bundle in a separate Python process.
Everything runs on the pure-Python `stochastics` catalog, kernels and uncertainty modules, so no
.NET runtime is involved; the whole product is byte-identical to the one the reference
implementation writes (the cross-check `test_the_workflow_example_product_is_byte_identical`). This is a
conditional computational example; rainfall uncertainty coverage remains unqualified.

## Execute the example

Run from the repository root with the package installed (`pip install -e .`); only NumPy is needed:

```powershell
.venv\Scripts\python -B examples/sst_rainfall_uq_workflow.py `
  --mode synthetic --output tmp/rainfall-uq-example-new `
  --replicates 256 --seed 73
```

Choose a **new** output directory for each run. The example refuses to replace
existing results. It writes:

| File | Contents |
| --- | --- |
| `rainfall-uq.zip` | Original input arrays, exact curves, all year draws, roots, candidates, adjacent KS diagnostics, fitted-parent rows and metadata |
| `export-receipt.json` | Bundle SHA-256, array count and omitted object-handle (`native`) paths |
| `summary.json` | Availability, failure/status counts, intervals and selected sample sizes |
| `standalone-reload.json` | Independent reload result, read-only array check and the same summary |
| `workflow-failure.json`, if needed | Execution exception and traceback; earlier artifacts remain preserved |

A successful program exit means the workflow exported and reloaded its
products. It does **not** mean every root, interval or parent ensemble was
available. Read the statuses in `summary.json` and retain the raw rows in
the bundle. Failed refits and unavailable intervals are ordinary reported
scientific states; the example never retries or filters them.

A run with the command above (Windows, CPython 3.14) completed in 1.6 seconds of
process wall time, the reload included. It retained 23 of 256 failed coupled refits and 32 of
256 parametric support failures, the counts the run reports; both aggregate
interval products were correctly unavailable. The separate reload reproduced the summary with
read-only arrays. This verifies execution and failure retention, not coverage
qualification; timing depends on the local runtime and hardware.

## Inspect the visible construction

The script's `synthetic_observations` function uses source seed 730 to generate
16 independent Poisson-count years at rate 3, with iid exponential excesses
above a fixed 5 mm threshold and scale 5 mm. This yields 44 original storms and
an observed zero-event year, 2006. Every generated mark is recorded. Completeness
is known from this explicit synthetic construction, rather than inferred from
the selected storm dates.

`build_synthetic_product` shows the substantive inputs and calls in order:

1. Build a declared one-cell planar grid, individual one-hour storm blocks and
   their original dates and scalar magnitudes. The physical payload is float32;
   original scalar marks remain float64. No unit conversion is applied.
2. Declare every complete observed year, including the zero year, using the
   same source identity and fixed detection threshold. Build the one-cell basin's
   cell-weight mask, valid placements and response kernels.
3. Prepare an exact one-hour rainfall curve at record-count rate, query
   strict depth exceedance and atom-aware annual quantiles, and export complete
   year contributions.
4. Run the ordinary n-of-n complete-year bootstrap. Then run both replacement
   m-out-of-n sampling and without-replacement year subsets at the fixed
   gamma candidates, retaining their own m-year exposure and occurrence rate.
5. Read normalized intensity and annual-AEP roots at depth 10 mm. Repeat
   adjacent-geometric KS selection for intensity in each sampling mode, keeping
   all candidates, comparisons and minimizers. Subset selection remains a
   conditional heuristic.
6. Prepare the original-storm fixed-threshold Poisson–GPD parent with one
   original scalar per catalog storm. Its fixed-basin hit probability is 1;
   occurrence is not thinned twice. Run both coupled complete-year refits and
   source-matched parametric refits at the same observation exposure.

The root assumption evidence describes the synthetic independent-year count
law and its finite positive variance at the selected threshold. Finite empirical
atoms do not establish smooth inverse-quantile conditions. The example therefore
also requests depth and log-depth roots **without** declaring a smooth slope,
and retains those applicability refusals. It does not manufacture smoothness
evidence to obtain a numeric interval.

Fitted-parent mean annual CDFs use every required refit. One unavailable refit
makes the aggregate unavailable, with NaN arrays and an explicit status. The
mean of quantiles is never substituted for the mean annual CDF. Original-year
draws, counts, rates, fit parameters, warnings and raw diagnostic laws remain
available for inspection. See [fitted rainfall parents](../reference/fitted-rainfall-parents.md)
and [the uncertainty API](../reference/uq.md) for these contracts.

## Reload without recomputation

The first run performs this check automatically in a new process. It is also
runnable independently on another machine with the Python package and NumPy:

```powershell
$receipt = Get-Content tmp/rainfall-uq-example-new/export-receipt.json -Raw | ConvertFrom-Json
.venv\Scripts\python -B examples/sst_rainfall_uq_workflow.py `
  --reload $receipt.path --sha256 $receipt.sha256
```

If the bundle was copied, pass its current path instead of `receipt.path`,
retaining the original digest. The reload reports `native_runtime_loaded=false`
and `arrays_read_only=true`, verifies the external SHA-256 and internal payload
hashes, and displays the same availability and failure summary. It does not
recompute rainfall or reconstruct executable objects.

For direct array access in a separate Python process:

<!-- snippet: skip reads the receipt a run of the workflow script writes -->
```python
import json
from pathlib import Path
from stochastics.uncertainty.products import load_rainfall_product

receipt = json.loads(Path("tmp/rainfall-uq-example-new/export-receipt.json").read_text())
product = load_rainfall_product(receipt["path"], expected_sha256=receipt["sha256"])
print(product["exact_point"]["annual_exceedance"])
print(product["fitted_parents"]["coupled_year"]["fit_status"])
print(product["smaller_samples"]["without_replacement"]["selection"]["adjacent_ks"])
```

Object handles (`native`) are deliberately omitted from portable export. Nested arrays,
raw NaNs, original observation metadata and fingerprints are retained.
See [portable rainfall products](../reference/rainfall-products.md).

## Real catalogs

The synthetic record above is not a substitute for a real catalog. Real catalogs such as Duwamish,
Trinity or Kanawha need explicit observation-completeness evidence before complete-year
resampling or parent refitting can run; without it those methods report themselves unavailable
rather than guessing. Neither the example nor the package estimates an equivalent record length.
