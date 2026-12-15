"""Post-processor replicates hold a mean above what the measure's count law holds at that bound, and empty cell replicates read zero."""

from __future__ import annotations

import numpy as np

from stochastics.postprocess import measures
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read
from stochastics.postprocess.uncertainty.bootstrap import year_block_bootstrap
from stochastics.transposition.arrivals import BinomialArrivals, EmpiricalYearArrivals

YEARS = [2000, 2001, 2002, 2003, 2004, 2005]
STORM_YEARS = [2000, 2000, 2001, 2002, 2002, 2002, 2004, 2005, 2005]
LEVELS = np.array([0.5, 1.0, 2.0, 4.0])
AEPS = np.array([0.6, 0.3, 0.1])


def _table(rate: float) -> tuple[EventTable, CatalogYears]:
    rng = np.random.default_rng(3)
    storms = np.repeat(np.arange(len(STORM_YEARS)), 3)
    values = np.round(rng.gamma(1.5, 2.0, storms.size), 3)
    table = EventTable.from_arrays(values, np.full(storms.size, 1.0 / storms.size), lambda_basin=rate, storm_id=storms,
                                   targets=["t"])
    return table, CatalogYears.from_storm_years(YEARS, STORM_YEARS)


def test_an_empirical_measure_at_its_record_mean_bootstraps_without_failing() -> None:
    model = EmpiricalYearArrivals(2.0, [1, 2, 3])
    table, years = _table(2.0)
    result = year_block_bootstrap(table, measures.EnumeratedPairs(arrivals=model), years, levels=LEVELS, aeps=AEPS,
                                  seed=5, n_replicates=60)
    assert bool(np.all(result.rates <= 2.0 * (1 + 1e-12)))
    assert bool(np.any(np.isfinite(result.level_at_aep)))


def test_a_binomial_measure_holds_the_replicate_mean_at_its_trials() -> None:
    model = BinomialArrivals(2.0, 3.0)
    table, years = _table(2.9)
    context = ReplicateContext.build(table, measures.StratifiedAnnual(arrivals=model), years, 0)
    heavy = np.zeros(len(YEARS), dtype=np.int64)
    heavy[YEARS.index(2002)] = len(YEARS)
    _, _, rate, _ = replicate_read(context, heavy, len(YEARS), LEVELS, AEPS)
    assert rate == 3.0


def test_a_cell_replicate_without_a_cell_reads_zero_levels() -> None:
    cells = np.repeat(np.arange(4), 6)
    values = np.random.default_rng(2).gamma(2.0, 1.5, cells.size)
    table = EventTable.from_arrays(values, np.ones(cells.size), lambda_basin=2.0, year_id=cells, stratum_id=np.full(cells.size, -1),
                                   synthetic_years=4, targets=["t"], cell_pseudo_years=1,
                                   cell_water_years=[2000, 2001, 2002, 2003])
    years = CatalogYears.from_storm_years(YEARS, STORM_YEARS)
    context = ReplicateContext.build(table, measures.WaterYearCells(), years, 0)
    only_2005 = np.zeros(len(YEARS), dtype=np.int64)
    only_2005[YEARS.index(2005)] = len(YEARS)
    aep, level, _, ceiling = replicate_read(context, only_2005, len(YEARS), LEVELS, AEPS)
    assert aep.tolist() == [0.0] * LEVELS.size and level.tolist() == [0.0] * AEPS.size and ceiling == 0.0


def test_catalog_years_of_a_water_year_history_place_storms_in_their_water_years() -> None:
    from datetime import datetime

    from stochastics.catalog.catalog import StormCatalog
    from stochastics.catalog.observation import make_observation_history
    from stochastics.catalog.storm import CatalogStorm
    from stochastics.geometry import Grid

    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    dates = [datetime(2000, 11, 5), datetime(2001, 3, 1), datetime(2001, 10, 2)]
    storms = [CatalogStorm(np.ones((2, 1, 1), dtype=np.float32), 0, 0, 1.0, d, 0, 0, 2.0, 2.0) for d in dates]
    catalog = StormCatalog(grid, storms, 2.0, 1.0, 1.0)
    rows = [dict(year=y, coverage="complete", source_identity="a", spatial_support_fingerprint="m", validity_evidence="v")
            for y in (2001, 2002)]
    years = CatalogYears.from_history(make_observation_history(catalog, rows), catalog)
    assert years.years.tolist() == [2001, 2002] and years.storm_counts.tolist() == [2, 1]
