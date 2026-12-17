# Stochastics

[![CI](https://github.com/USACE-RMC/Stochastics/actions/workflows/ci.yml/badge.svg)](https://github.com/USACE-RMC/Stochastics/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/1491855732.svg)](https://zenodo.org/badge/latestdoi/1491855732)
[![License: 0BSD](https://img.shields.io/badge/License-0BSD-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](#supported-python-versions)
[![.NET runtime](https://img.shields.io/badge/.NET%20runtime-10-blue.svg)](#installation)

***Stochastics*** is a free and open-source Python package for stochastic rainfall forcing in flood simulation, developed by the U.S. Army Corps of Engineers Risk Management Center (USACE-RMC). It builds storm catalogs from the NOAA Analysis of Record for Calibration (AORC) archive, prepares stochastic storm transposition designs with exact placement depths and importance weights, reports extrapolation limits, calibrates storm arrival rates, prepares precipitation-frequency inputs (NOAA Atlas 14 depths, areal reduction, GEV fitting, expected curves), and produces forcing uncertainty products such as complete-year bootstraps, circular jackknives and Beta intervals. Stochastics never routes a basin: HEC-HMS, HEC-RAS, HEC-ResSim, or any other model consumes its products. The package is Python on NumPy, SciPy and numba, takes its numerical primitives (distributions, stratification, Latin hypercube designs, percentiles, root finding, the ensemble summaries) from [RMC.Numerics](https://github.com/USACE-RMC/Numerics) itself through the `pynumerics` package, keeps geospatial and archive libraries behind optional extras, and runs on Linux and Windows. The distribution is `hydrostochastics`, the import package and command `stochastics`. Its scope is every stochastic sampling decision of a flood simulation, for any runoff model.

> **Alpha release.** Stochastics 0.1.0 is an alpha: the methods are verified and documented, but the Python
> interface, the command line and the study file may still change between 0.x releases. In a study, experimental
> methods (GROW transposition domains among them) are refused unless you opt in; GROW's direct interface,
> `stochastics.domain.grow`, runs without the opt-in. See the [changelog](CHANGELOG.md).

## Installation

Stochastics requires Python 3.11 or later and the .NET 10 runtime (the runtime only, not the SDK), which
runs RMC.Numerics. Install the runtime once per machine:

- Windows: `winget install Microsoft.DotNet.Runtime.10`
- Ubuntu and Debian: `sudo apt-get install -y dotnet-runtime-10.0` (or Microsoft's `dotnet-install.sh --runtime dotnet --channel 10.0`)
- elsewhere: the [.NET download page](https://dotnet.microsoft.com/download/dotnet/10.0); set `DOTNET_ROOT` when the runtime is not in its default location

Then install the package from PyPI; its `pynumerics` dependency installs with it:

```
python -m pip install hydrostochastics
```

Importing the package never starts .NET; the first call into RMC.Numerics does.

The core install needs NumPy, SciPy, numba and `pynumerics`. Optional extras add the data planes:

| Extra | Adds |
|---|---|
| `gridded` | AORC archive access, the FFT placement scan and the `stochastics` command line |
| `catalogs` | stormhub DSS, GeoPackage and GeoJSON catalog readers |
| `geo` | GDAL-backed geometry (stormhub-compatible masks, warps, centroids) |
| `domain` | SLAM transposition domains (GDAL rasterize and vectorize, GEOS smoothing) |
| `frequency` | the precipitation-frequency data plane (Atlas 14, HUC-2 regions, equal-area projections) |
| `plots` | figures |
| `netcdf` | the RainyDay2 rainfall archive writer and reader |

For example, `python -m pip install "hydrostochastics[gridded,frequency]"`. The [dependency matrix](docs/development/dependency-matrix.md) lists every extra and the versions tested on each platform.

## Quick Start

Enumerate the exact basin-average depth of every storm at every valid transposition of a watershed, and read an annual exceedance probability under uniform transposition:

```python
from datetime import datetime

import numpy as np

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.geometry import CellWeightMask, Polygon, rasterize, valid_placements
from stochastics.transposition import ResponseKernels

# A 40 x 40 grid of 4-km cells in NAD83 / Conus Albers, a square watershed and a domain covering the grid.
grid = make_grid(0.0, 0.0, 4000.0, 4000.0, rows=40, columns=40, crs_token="EPSG:5070")
watershed = rasterize(Polygon.from_arrays([60e3, 100e3, 100e3, 60e3], [60e3, 60e3, 100e3, 100e3]), grid)
domain = CellWeightMask(grid, range(grid.rows * grid.columns), [1.0] * (grid.rows * grid.columns), 1600.0)

# Twenty synthetic 72-hour storms (hourly depths in inches) observed over a 40-year record.
rng = np.random.default_rng(42)
rows, columns = np.mgrid[0:40, 0:40]
storms = []
for k in range(20):
    r0, c0, peak = rng.uniform(10, 30), rng.uniform(10, 30), rng.uniform(2.0, 8.0)
    field = peak * np.exp(-((rows - r0) ** 2 + (columns - c0) ** 2) / 50.0)
    block = (np.repeat(field[None], 72, axis=0) / 72.0).astype(np.float32)
    storms.append(make_storm(block, footprint_row=0, footprint_column=0, step_hours=1.0,
                             storm_date=datetime(1980 + 2 * k, 9, 1), source_row=0, source_column=0,
                             source_basin_average_depth=float(field.mean()), exposure_years=40.0))
catalog = make_catalog(grid, storms, record_years=40.0, duration_hours=72.0, time_separation_hours=72.0)

# Exact basin-average depths of every storm at every valid placement of the watershed.
kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain)).prepare()
per_storm = [kernels.enumerate_basin_average_depths(i) for i in range(len(storms))]
depths = np.concatenate(per_storm)
print(f"{depths.size} storm-placement pairs; largest basin-average depth {depths.max():.2f} in")

# Uniform transposition: each storm equally likely, each placement equally likely within its storm.
p = np.mean([np.mean(d >= 3.0) for d in per_storm])
print(f"annual exceedance probability of 3 in: {1.0 - np.exp(-catalog.arrival_rate * p):.4f}")
```

```
19220 storm-placement pairs; largest basin-average depth 5.73 in
annual exceedance probability of 3 in: 0.0289
```

The [guides](docs/index.md) cover real catalogs: scanning the AORC archive, reading stormhub catalogs, the depth-frequency analyzer with arrival-rate calibration, event sampling, precipitation frequency and the rainfall uncertainty workflow.

## Documentation

**[User Guide and API Documentation](docs/index.md)** - guides, reference pages, and the published data contracts.

| Section | Topics |
|---------|--------|
| [Guides](docs/guides/analyzer.md) | stormhub catalogs, depth-frequency analysis, SST event sampling, AORC forcing scans, basin forcing, precipitation frequency, the rainfall uncertainty workflow |
| [Storm catalogs](docs/reference/catalog.md) | Catalog storms, storm catalogs, fingerprints, the catalog blob format, stormhub and GeoPackage readers |
| [Storm transposition](docs/reference/transposition.md) | Geometry and rasterization, valid placements, response kernels, exact enumeration, depth tables, sampling designs, the analyzer and arrival-rate calibration |
| [Precipitation frequency](docs/reference/frequency.md) | Atlas 14 extraction, areal reduction, GEV fitting, record-length matching, expected curves, frequency-curve models |
| [Uncertainty](docs/reference/uncertainty.md) | Exact rainfall curves, complete-year bootstrap, circular jackknife, smaller samples, Beta intervals, fitted parents |
| [AORC archive](docs/reference/forcing.md) | Fetch, decode, accumulation, the FFT placement scan, candidates, products, basin forcing |
| [Determinism](docs/determinism.md) | Random streams, seeding, and the reduction order that makes results bitwise reproducible |
| [Data contracts](docs/contracts.md) | The product file formats and their versions |

## Supported Python Versions

| Python | Linux | Windows |
|--------|-------|---------|
| 3.11 | yes | yes |
| 3.12 | yes | yes |
| 3.13 | yes | yes |
| 3.14 | yes | yes |

Continuous integration, run on every pull request into main and on manual dispatch, runs the full test suite in parallel workers on Ubuntu 24.04 and Windows Server 2025 for every version above, plus a Linux container gate. The merge criterion is the same suite run locally on Windows and in the Docker image.

## Verification

The test suite checks analytical solutions, independent implementations (R and Python benchmarks of the chain samplers), plain Monte Carlo with a known truth for every sampling design, published worked examples and tables, and the stormhub catalog workflow. Products and recipes are pinned byte for byte, and every random stream is reproducible from one master seed on Linux and Windows. The [technical reference](https://usace-rmc.github.io/Stochastics/technical-reference/) labels each piece of evidence by what it shows.

## Acknowledgements

Stochastics stands on the work of several open projects, and replaces a set of cloud-compute plugins whose behaviour
it reproduces:

- **[stormhub](https://github.com/fema-ffrd/stormhub)** (FEMA FFRD, MIT): the storm search, ranking and catalog
  semantics that `stochastics.gridded.mirror` reimplements, and the STAC layout of the catalog exports.
- **[RainyDay](https://github.com/HydroclimateExtremesGroup/RainyDay)** (Hydroclimate Extremes Group, MIT): stochastic
  storm transposition as RainyDay defines it, and its archive format.
- **[SLAM-SIGSIM](https://github.com/blfitzgerald/SLAM-SIGSIM)** (Benjamin FitzGerald, MIT) and
  **[slam-plugin](https://github.com/USACE-Cloud-Compute/slam-plugin)** (USACE Cloud Compute, MIT): the SLAM
  transposition domains, ported into `stochastics.domain` with their licences.
- **[Importance-Sampling-for-SST](https://github.com/fema-ffrd/Importance-Sampling-for-SST)** (FEMA FFRD, MIT): the
  valid-centroid-region construction of the transposition domain.
- **The plugins the [stochastics plugin](https://github.com/USACE-Cloud-Compute/stochastics-plugin) replaces:**
  [seed-generator-plugin](https://github.com/USACE-Cloud-Compute/seed-generator-plugin),
  [hms-mutator-plugin](https://github.com/USACE-Cloud-Compute/hms-mutator-plugin),
  [slam-plugin](https://github.com/USACE-Cloud-Compute/slam-plugin),
  [storm-cloud-plugin](https://github.com/USACE-Cloud-Compute/storm-cloud-plugin),
  [fragility-curve-plugin](https://github.com/USACE-Cloud-Compute/fragility-curve-plugin) and the frequency-curve
  aggregator.
- **[RMC.Numerics](https://github.com/USACE-RMC/Numerics)** (0BSD): every distribution, percentile, root finder and
  ensemble summary.

What each project contributed, what was ported and what was only reimplemented, and the licence of each, are on the
[Acknowledgements and third-party code](docs/third-party.md) page.

## Support

USACE-RMC is committed to maintaining and supporting the package with regular updates, bug fixes, and enhancements.

The repository includes a test suite of several thousand tests that also serve as usage examples for the classes and functions in the package.

## Contributing

Contributions are welcome. Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on bug reports, feature requests, and pull requests, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for the code of conduct.

## Citation

If you use Stochastics, please cite it using the metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button reads it).

## License

See [LICENSE](LICENSE) for details. This software is provided by USACE-RMC under the Zero-Clause BSD (0BSD) license.

## Use of AI tools

The code and documentation of Stochastics were developed with assistance from AI coding tools. Every change was reviewed, tested and verified by the maintainers, including against independent reference outputs: published tables, R and SciPy implementations, analytical solutions and the reference C# implementation's golden files. Responsibility for the software, its methods and its results rests with USACE-RMC.
