# stochastics.uncertainty.exact_curve

Exact annual rainfall products preserve every depth atom. The module holds
`ExactRainfallMeasure` and `ExactRainfallFrequencyCurve`: the strict and inclusive tails are
compensated sums of the nominal pair masses from the deepest atom down, in the order .NET's
`Array.Sort` leaves tied depths (`sort_with_items`), the operative catalog rate annualizes them once,
and the generalized annual and event inverses return support depths without interpolation. `fingerprint` is the
SHA-256 of the measure's canonical stream.
The functions take the pure `ResponseKernels`; reuse a prepared depth table where available:

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.catalog import observation
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty import exact_curve

kernels = ResponseKernels(catalog, watershed, region).prepare()
history = observation.make_observation_history(catalog, observation_year_records)
curve = exact_curve.prepare_exact_rainfall_curve(
    kernels, depth_units="mm", critical_duration_hours=72,
    depth_table=prepared_depth_table, history=history,
)
tails = exact_curve.evaluate_rainfall_curve(curve, [100., 150., 200.])
quantiles = exact_curve.rainfall_quantiles(curve, [0.01, 0.001, 0.0001])
years = exact_curve.rainfall_contributions(curve, [100., 150., 200.], by="year")
```

Each observation-year record declares `year`, `coverage` (`complete`, `partial`, or `unobserved`), `source_identity`, `spatial_support_fingerprint`, and `validity_evidence`. Partial years also provide original-clock `observed_start` and `observed_end_exclusive`. Declare intervening gaps explicitly. Complete observed empty years remain zero-contribution rows. Storms with partial support are refused by the complete-year export.

`tail_numerator` contains sums of exposure mass times conditional placement survival; `exposure_mass` is separate. Later resampling methods must recompute normalization and the appropriate rate. These exports supply no uncertainty intervals, and the package never estimates an equivalent record length.

`critical_duration_hours=None` requests original whole-block depths. A duration longer than any storm is refused. Metadata identifies units, duration, physical/probability fingerprints, the observation history, finite maximum depth, annual zero mass and qualification scope. Strict exceedance is the default; inclusive annual exceedance at zero is one, including empty years. Annual quantiles use the complete support and never interpolate across atoms.

`observation.observation_history_metadata` and `observation.restore_observation_history` (in
`stochastics.catalog.observation`) preserve history through JSON with fingerprint validation. `iter_rainfall_support` exports the full support in bounded chunks.

::: stochastics.uncertainty.exact_curve
