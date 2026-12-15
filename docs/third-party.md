# Acknowledgements and third-party code

Stochastics builds on the work of several open projects. This page names each one, what this package takes from
it, and the licence that applies. The package itself is under the Zero-Clause BSD licence. Where code is ported,
the source's copyright line and licence text stand in the header of every file that holds that code, and ship as
text files beside those modules; where only a
method or a behaviour is reimplemented, no code from the project is included and the project is credited here and
in the module that implements the method.

## Code ported, with its licence

| Project | What is ported | Licence | Where the licence text stands |
|---|---|---|---|
| [SLAM-SIGSIM](https://github.com/blfitzgerald/SLAM-SIGSIM) (Benjamin FitzGerald) | The SLAM transposition-domain stages: precipitation-to-water-availability, the moving-window aggregation, the L-moment homogeneity measures and the domain modes (`stochastics.domain`) | MIT | The headers of `_kernels.py`, `domains.py`, `similarity.py`, `watershed.py`, `stages.py` and `pipeline.py`; `src/stochastics/domain/LICENSES/SLAM-SIGSIM.txt` |
| [slam-plugin](https://github.com/USACE-Cloud-Compute/slam-plugin) (USACE Cloud Compute) | The helpers that run around the SLAM stages: the AORC-to-daily conversion and the domain pipeline (`stochastics.domain`) | MIT | The headers of `grid.py`, `stages.py` and `pipeline.py`; `src/stochastics/domain/LICENSES/slam-plugin.txt` |
| [NumPy](https://numpy.org) 1.26 | The portable introsort's move order, transcribed so the stormhub ranking reproduces stormhub's tie order (`stochastics.gridded.mirror.ranking`) | BSD-3-Clause | The header of `ranking.py`; `src/stochastics/gridded/mirror/LICENSES/numpy-BSD-3.txt` |
| [.NET runtime](https://github.com/dotnet/runtime) (.NET Foundation and Contributors) | The introsort of `Array.Sort(keys, items)` for double keys, replayed move for move so a sort of tied keys keeps the runtime's order (`stochastics._dotnet.introsort`) | MIT | The headers of `introsort.py` and `introsort_kernel.py`; `src/stochastics/_dotnet/LICENSES/dotnet-runtime-MIT.txt` |

The two SLAM licence texts are carried verbatim, copyright year included (2026 in both), as the upstream
repositories publish them at SLAM-SIGSIM `1a55b2a2` and slam-plugin `acb2eddc`.

## Methods and behaviour reimplemented (no code included)

| Project | What this package reimplements | Licence of the project |
|---|---|---|
| [stormhub](https://github.com/fema-ffrd/stormhub) (FEMA FFRD; also [Dewberry/stormhub](https://github.com/Dewberry/stormhub)) | The storm search, ranking and catalog semantics of stormhub 0.5.0, from its observed and documented behaviour (`stochastics.gridded.mirror`), and the STAC item layout (`stochastics.exports.stac`) | MIT |
| [storm-cloud-plugin](https://github.com/USACE-Cloud-Compute/storm-cloud-plugin) (USACE Cloud Compute) | The cloud-compute storm-catalog workflow that runs stormhub, now the stochastics plugin's catalog actions | no licence file published |
| [RainyDay](https://github.com/HydroclimateExtremesGroup/RainyDay) (Hydroclimate Extremes Group) | Stochastic storm transposition as RainyDay defines it, and its archive format (`stochastics.exports.rainyday`); the differences are listed in [RainyDay differences](reference/rainyday-differences.md) | MIT |
| [Importance-Sampling-for-SST](https://github.com/fema-ffrd/Importance-Sampling-for-SST) (FEMA FFRD) | The valid-centroid-region construction of the transposition domain (`stochastics.geometry.placements`), as the idea behind a raster rule | MIT |

## Cloud-compute plugins this package replaces

The [stochastics plugin](https://github.com/USACE-Cloud-Compute/stochastics-plugin) runs this package in place of
the following plugins, whose behaviour it reproduces; no code from them is included in Stochastics.
[The replaced cloud-compute plugins](migration/cloud-compute-plugins.md) maps each one to the package calls.

| Plugin | Replaced by | Licence of the plugin |
|---|---|---|
| [seed-generator-plugin](https://github.com/USACE-Cloud-Compute/seed-generator-plugin) | the recipe's seeds and the plugin's `seeds.json` and `blocks.json` | MIT |
| [hms-mutator-plugin](https://github.com/USACE-Cloud-Compute/hms-mutator-plugin) | the HEC-HMS writers (`stochastics.exports`) and the plugin's export action | MIT |
| [slam-plugin](https://github.com/USACE-Cloud-Compute/slam-plugin) | `stochastics.domain` (ported, above) | MIT |
| [storm-cloud-plugin](https://github.com/USACE-Cloud-Compute/storm-cloud-plugin) | the stormhub mirror and the plugin's catalog actions | no licence file published |
| [fragility-curve-plugin](https://github.com/USACE-Cloud-Compute/fragility-curve-plugin) | `stochastics.fragility` and the recipe's fragility draws | MIT |
| frequency-curve aggregation of routed responses (no plugin of the chain did it) | the post-processor (`stochastics.postprocess`) and the plugin's `assemble-frequency` action | not applicable |

## Data and numerical libraries

Stochastics calls [RMC.Numerics](https://github.com/USACE-RMC/Numerics) through `pynumerics` for its distributions,
percentiles, root finding and ensemble summaries, and reads NOAA's [AORC](https://registry.opendata.aws/noaa-nws-aorc/)
precipitation and temperature and NOAA Atlas 14 precipitation-frequency estimates. The literature each method follows
is cited on its [technical-reference](technical-reference/index.md) page and in the module that implements it.
