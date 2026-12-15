"""T10: throughput of temperature co-transposition and initial-condition resampling at Trinity scale.

A synthetic catalog on the Trinity catalog grid (275 by 439 cells of 4 km, every storm on the full extent, 72-hour
precipitation blocks, 21-day temperature blocks), a 2,900-cell watershed split into 43 sub-basins, and a 45-year
daily state record of 91 slots (43 deficits, 43 baseflows, 5 pools). It times, and appends to a timings CSV:

- ``recipe-generate``: ``generate_sst_fixed_quota`` with the temperature declaration (uniform design);
- ``temperature-materialize``: ``materialize_temperature`` of every routed event (daily means and Hamon PET);
- ``ic-window``: ``derive_seasonal_kernel_window`` (the seasonal-kernel window of the record, once per study);
- ``ic-sample``: ``add_initial_conditions`` in ``seasonal-kernel`` (the window supplied), ``date`` and ``season``
  mode.

    python benchmarks/suite/t10_temperature_ic.py --events 20000 --storms 20 --timings <csv>
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta

import numpy as np

from stochastics._timings import TimingLog
from stochastics.apply.temperature import materialize_temperature
from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.identity import dotnet_ticks
from stochastics.recipe import GridDeclaration
from stochastics.recipe.initial_conditions import add_initial_conditions
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.recipe.seasonal_window import derive_seasonal_kernel_window
from stochastics.records.states import StateColumn, StateRecord
from stochastics.transposition.designs import UniformTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels

ROWS, COLUMNS = 275, 439


def build(storms: int, rng: np.random.Generator):
    """Return the catalog, kernels, temperature, latitudes and state record."""
    grid = Grid(-332000.0, 416000.0, 4000.0, 4000.0, rows=ROWS, columns=COLUMNS, crs="EPSG:5070")
    catalog_storms, blocks = [], []
    for j in range(storms):
        date = datetime(1980, 1, 1) + timedelta(hours=int(rng.integers(0, 45 * 8760)))
        rain = rng.random((72, ROWS, COLUMNS), dtype=np.float32)
        catalog_storms.append(CatalogStorm(rain, 0, 0, 1.0, date, 100, 200, 5.0, 45.915))
        blocks.append((270.0 + 30.0 * rng.random((21, ROWS, COLUMNS))).astype(np.float32))
    catalog = StormCatalog(grid, catalog_storms, 45.915, 72.0, 72.0)
    rows0, cols0, side = 120, 200, 54  # a 54 x 54 block: 2,916 cells
    cells = np.array([(rows0 + r) * COLUMNS + cols0 + c for r in range(side) for c in range(side)])
    weights = rng.uniform(0.5, 1.0, cells.size)
    groups = np.array_split(np.arange(cells.size), 43)
    subs = [CellWeightMask(grid, cells[g], weights[g], float(weights[g].sum())) for g in groups]
    watershed = CellWeightMask(grid, cells, weights, float(weights.sum()))
    domain = CellWeightMask(grid, np.arange(ROWS * COLUMNS), np.ones(ROWS * COLUMNS), float(ROWS * COLUMNS))
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain), subs).prepare()
    temperature = CatalogTemperature.from_arrays(catalog, blocks, antecedent_hours=0, days=21)
    days = 16_437  # 1980-01-01 through 2024-12-31
    ticks = np.array([dotnet_ticks(datetime(1980, 1, 1) + timedelta(days=d)) for d in range(days)])
    guid = "00000000-0000-4000-8000-000000000010"
    columns = ([StateColumn(f"ic__{k:064x}#0.InitialDeficit", "initial-condition", guid, f"{k:064x}#0",
                            "InitialDeficit", "in", f"SB{k}") for k in range(43)]
               + [StateColumn(f"ic__{k:064x}#0.InitialDischarge", "initial-condition", guid, f"{k:064x}#0",
                              "InitialDischarge", "cfs", f"SB{k}") for k in range(43)]
               + [StateColumn(f"pool__{k + 200:064x}#0", "record", guid, f"{k + 200:064x}#0", "InitialElevation", "ft",
                              f"R{k}") for k in range(5)])
    phase = 2.0 * np.pi * np.arange(days) / 365.25
    record = StateRecord("USCustomary", columns, ticks,
                         {column.name: np.sin(phase + 0.1 * k) + rng.random(days) for k, column in enumerate(columns)})
    return catalog, kernels, temperature, rng.uniform(31.0, 34.0, 43), record


def main() -> None:
    """Run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", type=int, default=20000)
    parser.add_argument("--storms", type=int, default=20)
    parser.add_argument("--timings", default=None)
    arguments = parser.parse_args()
    log = TimingLog(arguments.timings)
    started = time.time()
    catalog, kernels, temperature, latitudes, record = build(arguments.storms, np.random.default_rng(10))
    log.record("t10-build", started, time.time(), items=arguments.storms, notes="synthetic catalog, kernels, record")
    grid = GridDeclaration(1.0, 14 * 24, 72.0, unit_system="USCustomary")
    with log.stage("recipe-generate", items=arguments.events, notes="uniform design, temperature declared"):
        recipe = generate_sst_fixed_quota(UniformTranspositionDesign(), catalog, kernels, grid=grid,
                                          events_per_stratum=arguments.events, master_seed=2026,
                                          temperature=temperature)
    with log.stage("temperature-materialize", items=recipe.events().rows,
                   notes="43 sub-basins x 21 days per event, daily means + Hamon PET") as stage:
        begun = time.perf_counter()
        forcing = materialize_temperature(recipe, kernels, temperature, latitudes=latitudes)
        stage["notes"] += f"; {1e6 * (time.perf_counter() - begun) / max(forcing.event_index.size, 1):.1f} us/event"
    with log.stage("ic-window", items=len(record.columns), notes="seasonal-kernel window, 91 columns, 45 years"):
        window = derive_seasonal_kernel_window(record)
    with log.stage("ic-sample-seasonal-kernel", items=recipe.events().rows,
                   notes="91 slots, 45-year daily record, window supplied"):
        add_initial_conditions(recipe, catalog, record, window=window)
    for mode in ("date", "season"):
        with log.stage(f"ic-sample-{mode}", items=recipe.events().rows, notes="91 slots, 45-year daily record"):
            add_initial_conditions(recipe, catalog, record, mode=mode)
    print(f"done: {recipe.events().rows} events")


if __name__ == "__main__":
    main()
