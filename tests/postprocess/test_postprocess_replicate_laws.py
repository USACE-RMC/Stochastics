"""Post-processor replicate reads under a count law, under a weighted mark law, and over water-year cells."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_rate, replicate_read
from stochastics.postprocess.uncertainty.bootstrap import year_block_bootstrap
from stochastics.postprocess.uncertainty.jackknife import circular_jackknife
from stochastics.transposition.arrivals import NegativeBinomialArrivals

YEARS = [2000, 2001, 2002, 2003, 2004, 2005]
STORM_YEARS = [2000, 2000, 2001, 2002, 2002, 2002, 2004, 2005, 2005]
LEVELS = np.array([0.5, 1.0, 2.0, 4.0, 7.0])
AEPS = np.array([0.6, 0.3, 0.1, 0.04])
MULTIPLICITIES = np.array([2, 0, 1, 1, 0, 2])


def _pairs(rng_seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs of the nine catalog storms: three placements each, depths and masses."""
    rng = np.random.default_rng(rng_seed)
    storms = np.repeat(np.arange(len(STORM_YEARS)), 3)
    values = np.round(rng.gamma(1.5, 2.0, storms.size), 3)
    weights = np.full(storms.size, 1.0 / storms.size)
    return values, weights, storms


def _rebuilt_pairs(values, weights, storms, years: CatalogYears, multiplicities):
    """The replicate as an explicit table: each pair repeated by its storm year's multiplicity."""
    block = years.block_of_storm()[storms]
    m = np.where(block >= 0, multiplicities[np.maximum(block, 0)], 0)
    return np.repeat(values, m), np.repeat(weights, m)


@pytest.mark.parametrize("make", [lambda nb: measures.EnumeratedPairs(arrivals=nb),
                                  lambda nb: measures.StratifiedAnnual(arrivals=nb)], ids=["pairs", "stratified"])
def test_a_replicate_under_a_count_law_is_the_measure_rebuilt_from_its_events(make) -> None:
    values, weights, storms = _pairs()
    years = CatalogYears.from_storm_years(YEARS, STORM_YEARS)
    nb = NegativeBinomialArrivals(1.0, 1.4)
    table = EventTable.from_arrays(values, weights, lambda_basin=1.5, storm_id=storms, targets=["t"])
    measure = make(nb)
    context = ReplicateContext.build(table, measure, years, 0)
    aep, level, rate, _ = replicate_read(context, MULTIPLICITIES, len(YEARS), LEVELS, AEPS)
    v, w = _rebuilt_pairs(values, weights, storms, years, MULTIPLICITIES)
    rebuilt = measures.EnumeratedPairs(arrivals=nb).curve(v, w / w.sum(), rate, LEVELS, AEPS)
    np.testing.assert_allclose(aep, rebuilt.aep_at_level, rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(level, rebuilt.level_at_aep)
    # The Poisson read of the same replicate differs: the count law is honoured, not annualized away.
    poisson = replicate_read(ReplicateContext.build(table, make(None), years, 0), MULTIPLICITIES, len(YEARS),
                             LEVELS, AEPS)[0]
    assert not np.allclose(aep, poisson)


def test_a_poisson_events_replicate_under_a_count_law_reweights_years_by_its_count_likelihood() -> None:
    rng = np.random.default_rng(7)
    events = 60
    year_id = rng.integers(0, 20, events)
    storms = rng.integers(0, len(STORM_YEARS), events)
    values = rng.gamma(2.0, 2.0, events)
    nb = NegativeBinomialArrivals(3.0, 2.0)
    table = EventTable.from_arrays(values, np.ones(events), lambda_basin=3.0, storm_id=storms, year_id=year_id,
                                   synthetic_years=20, weight_scope="iid-event", targets=["t"])
    years = CatalogYears.from_storm_years(YEARS, STORM_YEARS)
    measure = measures.PoissonEvents(proposal_arrivals=nb, target_arrivals=nb)
    context = ReplicateContext.build(table, measure, years, 0)
    aep, _, rate, _ = replicate_read(context, MULTIPLICITIES, len(YEARS), LEVELS, AEPS)
    # Direct: each year's log weight is its events' marks reweighted by m / E_f[m], plus log P_b(n) - log P(n) under
    # the negative binomial at the replicate's and the table's means.
    block = years.block_of_storm()[storms]
    m = np.where(block >= 0, MULTIPLICITIES[np.maximum(block, 0)], 0).astype(float)
    mean = years.mark_law_mean(MULTIPLICITIES)
    counts = np.bincount(year_id, minlength=20)
    with np.errstate(divide="ignore"):
        logs = np.bincount(year_id, weights=np.log(m) - math.log(mean), minlength=20)
    logs += np.log(nb.with_mean(rate).count_pmf(counts)) - np.log(nb.with_mean(3.0).count_pmf(counts))
    weights = np.where(np.isfinite(logs), np.exp(logs - logs[np.isfinite(logs)].max()), 0.0)
    maxima = np.full(20, -np.inf)
    np.maximum.at(maxima, year_id, values)
    expected = [float(weights[maxima > x].sum() / weights.sum()) for x in LEVELS]
    np.testing.assert_allclose(aep, expected, rtol=1e-12, atol=1e-15)


def test_the_replicate_rate_scales_by_the_mark_laws_mass() -> None:
    values, weights, storms = _pairs()
    f = np.linspace(0.5, 2.0, len(STORM_YEARS))
    weighted = CatalogYears.from_storm_years(YEARS, STORM_YEARS, storm_weights=f)
    table = EventTable.from_arrays(values, weights, lambda_basin=1.5, storm_id=storms, targets=["t"])
    context = ReplicateContext.build(table, measures.EnumeratedPairs(), weighted, 0)
    n = len(YEARS)
    block = weighted.block_of_storm()
    mass = sum(MULTIPLICITIES[block[j]] * f[j] for j in range(f.size) if block[j] >= 0)
    expected = 1.5 * (mass / n) / (f[block >= 0].sum() / n)
    assert replicate_rate(context, MULTIPLICITIES, n) == pytest.approx(expected, rel=1e-13)
    # Without weights the rate is today's storm-count rate, bit for bit.
    plain = ReplicateContext.build(table, measures.EnumeratedPairs(), CatalogYears.from_storm_years(YEARS, STORM_YEARS),
                                   0)
    counts = np.array([STORM_YEARS.count(y) for y in YEARS], dtype=float)
    assert replicate_rate(plain, MULTIPLICITIES, n) == 1.5 * (float(np.dot(MULTIPLICITIES, counts)) / n) / (
        counts.sum() / n)


# -- water-year cells -------------------------------------------------------------------------------------------

PSEUDO = 2


def _cells_table(*, strata: bool, seed: int = 5, ordinary: bool = False):
    """A cell-laid table over the six record water years, two pseudo-years each."""
    rng = np.random.default_rng(seed)
    per_cell = 12
    cells = np.repeat(np.arange(len(YEARS) * PSEUDO), per_cell)
    values = rng.gamma(2.0, 1.5, cells.size)
    stratum = (np.tile(np.arange(per_cell) % 3, len(YEARS) * PSEUDO) if strata else np.full(cells.size, -1))
    weight = rng.uniform(0.5, 1.5, cells.size) if strata else np.ones(cells.size)
    raw = rng.uniform(0.6, 1.4, cells.size) if ordinary else None
    table = EventTable.from_arrays(values, weight, lambda_basin=2.5, year_id=cells, stratum_id=stratum,
                                   synthetic_years=len(YEARS) * PSEUDO, targets=["t"], raw_weight=raw,
                                   cell_pseudo_years=PSEUDO, cell_water_years=YEARS)
    return table, values, weight, stratum, cells, raw


def _rebuilt_cells(values, weight, stratum, cells, raw, multiplicities):
    """The replicate as an explicit table: each drawn water year's pseudo-years copied, renumbered in draw order."""
    out = {"values": [], "weight": [], "stratum": [], "cells": [], "raw": []}
    position = 0
    for water, m in enumerate(multiplicities.tolist()):
        for _ in range(m):
            for k in range(PSEUDO):
                rows = cells == water * PSEUDO + k
                out["values"].append(values[rows])
                out["weight"].append(weight[rows])
                out["stratum"].append(stratum[rows])
                out["cells"].append(np.full(int(rows.sum()), position * PSEUDO + k))
                if raw is not None:
                    out["raw"].append(raw[rows])
            position += 1
    return {k: (np.concatenate(v) if v else None) for k, v in out.items()}, position


@pytest.mark.parametrize("count_law", ["poisson", "annual"])
@pytest.mark.parametrize("normalization", ["self-normalized", "ordinary"])
@pytest.mark.parametrize("strata", [False, True], ids=["one-stratum", "strata"])
def test_a_cell_replicate_is_the_curve_of_the_resampled_cells(count_law, normalization, strata) -> None:
    ordinary = normalization == "ordinary"
    table, values, weight, stratum, cells, raw = _cells_table(strata=strata, ordinary=ordinary)
    years = CatalogYears.from_storm_years(YEARS, STORM_YEARS)
    measure = measures.WaterYearCells(pseudo_years=PSEUDO, count_law=count_law, normalization=normalization)
    context = ReplicateContext.build(table, measure, years, 0)
    aep, level, rate, _ = replicate_read(context, MULTIPLICITIES, len(YEARS), LEVELS, AEPS)
    rebuilt, drawn = _rebuilt_cells(values, weight, stratum, cells, raw, MULTIPLICITIES)
    rebuilt_measure = measures.WaterYearCells(pseudo_years=PSEUDO, count_law=count_law, normalization=normalization,
                                              rate=rate if count_law == "poisson" else None)
    expected = rebuilt_measure.curve(rebuilt["values"], rebuilt["weight"], np.zeros(rebuilt["values"].size),
                                     rebuilt["stratum"], rebuilt["cells"], drawn * PSEUDO, LEVELS, AEPS,
                                     raw_weights=rebuilt["raw"])
    np.testing.assert_allclose(aep, expected.aep_at_level, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(level, expected.level_at_aep, rtol=1e-12, atol=1e-15)
    assert math.isnan(rate) if count_law == "annual" else rate == pytest.approx(
        replicate_rate(context, MULTIPLICITIES, len(YEARS)), rel=0)


@pytest.mark.parametrize("count_law", ["poisson", "annual"])
def test_identity_multiplicities_are_the_assembled_cell_curve(count_law) -> None:
    table, *_ = _cells_table(strata=True)
    years = CatalogYears.from_storm_years(YEARS, STORM_YEARS)
    measure = measures.WaterYearCells(pseudo_years=PSEUDO, count_law=count_law)
    curve = assemble(table, measure, levels=LEVELS, aeps=AEPS).realizations[0][0]
    context = ReplicateContext.build(table, measure, years, 0)
    aep, level, _, _ = replicate_read(context, np.ones(len(YEARS), dtype=np.int64), len(YEARS), LEVELS, AEPS)
    np.testing.assert_allclose(aep, curve.aep_at_level, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(level, curve.level_at_aep, rtol=1e-12, atol=1e-15)


def test_the_cell_bootstrap_and_jackknife_run_and_are_deterministic_by_seed() -> None:
    table, *_ = _cells_table(strata=True)
    years = CatalogYears.from_storm_years(YEARS, STORM_YEARS)
    measure = measures.WaterYearCells(pseudo_years=PSEUDO)
    a = year_block_bootstrap(table, measure, years, levels=LEVELS, aeps=AEPS, seed=11, n_replicates=40)
    b = year_block_bootstrap(table, measure, years, levels=LEVELS, aeps=AEPS, seed=11, n_replicates=40)
    np.testing.assert_array_equal(a.level_at_aep, b.level_at_aep)
    assert a.provenance["measure"] == "water-year-cells"
    jack = circular_jackknife(table, measure, years, aeps=AEPS, d=3, experimental=True)
    assert jack.deletions.shape == (len(YEARS), AEPS.size)


def test_a_cell_whose_water_year_is_not_a_complete_year_is_refused() -> None:
    table, *_ = _cells_table(strata=False)
    years = CatalogYears.from_storm_years(YEARS[:-1], [y for y in STORM_YEARS if y != 2005])
    with pytest.raises(ValueError, match="water year"):
        ReplicateContext.build(table, measures.WaterYearCells(pseudo_years=PSEUDO), years, 0)
