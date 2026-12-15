# Keeping every realization of a full-uncertainty run

A full-uncertainty run gives one frequency curve per realization of the uncertain inputs. The results table
(`stochastics.postprocess.results`) keeps their summaries: the mean AEP, the expected level and the bands at the 5th,
25th, 50th, 75th and 95th percentiles. `stochastics.postprocess.traces` keeps the rest
(contract `stochastics.postprocess.realization-curves` 1.0,
[Section 54](../contracts.md#54-realization-curves-stochasticspostprocessrealization-curves-10)):

- every realization's curve;
- bands at any other percentiles;
- the *computed* curve of a paired point-estimate run.

## Bands at the percentiles you need

`assemble` takes extra band levels. They are summarized beside the fixed five, weighted as those are:

```python
import numpy as np

from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import EventTable

rng = np.random.default_rng(5)
r = np.repeat(np.arange(20), 50)
table = EventTable.from_arrays(rng.gamma(2.0, 4.0 + 0.2 * r), np.full(1000, 1 / 50), realization_id=r,
                               mode="FullUncertainty", targets=["Dam/Outflow"])
full = assemble(table, measures.StratifiedAnnual(), aeps=[0.1, 0.01], levels=np.linspace(0, 60, 31),
                band_percentiles=(0.025, 0.975))
print(sorted(name for name in full.summaries if name.startswith(("p", "percentile_")))[:3])
```

```text
['p05', 'p25', 'p50']
```

The results table keeps its fixed `p05` to `p95` columns; the extra bands go to the realization-curves file.

## The realization curves, and the computed curve

The computed curve is the curve of a point-estimate run over the same design and seed, which uses the parent's
point-estimate parameters (RMC-RFA's "Median only" curve). It is not the median of the realizations: that is the
`p50` band.

```python
import tempfile
from pathlib import Path

from stochastics.postprocess.traces import read_realization_curves, write_realization_curves

point_table = EventTable.from_arrays(rng.gamma(2.0, 6.0, 1000), np.full(1000, 1 / 1000), targets=["Dam/Outflow"])
point = assemble(point_table, measures.StratifiedAnnual(), aeps=[0.1, 0.01], levels=np.linspace(0, 60, 31))

with tempfile.TemporaryDirectory() as folder:
    parquet, csv = write_realization_curves(Path(folder) / "run", full, computed=point)
    curves = read_realization_curves(parquet)
print(curves.realization_count, curves.band_percentiles[0], curves.band_percentiles[-1], curves.metadata["computed"])
one = curves.realization("Dam/Outflow", 3)
print(one["aeps"].tolist(), one["level_at_aep"].shape)
```

```text
20 0.025 0.975 point-estimate-run
[0.1, 0.01] (2,)
```

`band(target, percentile)` returns a band's AEP nodes and levels, and `computed(target)` returns the computed curve,
or None when no point-estimate run was attached. Two writes of one assembly are byte-identical.
