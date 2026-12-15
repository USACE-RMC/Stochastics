"""Water-year blocks and fractional blocks of partial years in the complete-year resamplers, checked against brute force."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import CatalogObservationHistory, CatalogObservationYear
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import Grid
from stochastics.geometry.mask import CellWeightMask
from stochastics.geometry.placements import valid_placements
from stochastics.transposition.arrivals import NegativeBinomialArrivals, record_count_law
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty.batched import BatchedRainfallReplicates
from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve, ExactRainfallMeasure
from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife
from stochastics.uncertainty.laws import RecordStorms

GRID = np.array([0.0, 1.0, 3.0, 6.0, 9.0])
AEPS = np.array([0.9, 0.5, 0.2, 0.05])
PARTIAL_FIRST = (datetime(2000, 3, 1), datetime(2000, 10, 1))   # 214 of the 366 days of water year 2000
PARTIAL_LAST = (datetime(2006, 10, 1), datetime(2007, 1, 1))    # 92 of the 365 days of water year 2007
FRACTIONS = {2000: 214 / 366, 2007: 92 / 365}
RECORD = 6 + FRACTIONS[2000] + FRACTIONS[2007]

STORM_DATES = [datetime(2000, 4, 2), datetime(2000, 8, 9), datetime(2000, 11, 5), datetime(2001, 2, 1),
               datetime(2001, 7, 4), datetime(2001, 12, 1), datetime(2002, 5, 5), datetime(2003, 1, 9),
               datetime(2003, 10, 15), datetime(2004, 3, 3), datetime(2004, 9, 20), datetime(2005, 6, 6),
               datetime(2005, 11, 11), datetime(2006, 4, 4), datetime(2006, 10, 20), datetime(2006, 12, 5)]
DEPTHS = [2.0, 5.5, 1.0, 7.5, 3.0, 4.0, 0.5, 8.5, 2.5, 6.0, 1.5, 9.5, 3.5, 4.5, 6.5, 2.2]


def _curve(*, partial: bool, arrivals=None, exposure: float | None = None) -> ExactRainfallFrequencyCurve:
    """Two-placement storms (one wet, one at half depth) over water years 2001-2006, and partial 2000 and 2007."""
    chosen = [i for i, d in enumerate(STORM_DATES) if partial or datetime(2000, 10, 1) <= d < datetime(2006, 10, 1)]
    exposure = exposure if exposure is not None else RECORD if partial else 6.0
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    storms = [CatalogStorm(np.array([[[DEPTHS[i], DEPTHS[i] / 2]]], dtype=np.float32), 0, 0, 1.0, STORM_DATES[i], 0, 0,
                           float(np.float32(DEPTHS[i])), exposure) for i in chosen]
    catalog = StormCatalog(grid, storms, exposure, 1.0, 1.0)
    mask = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    kernels = ResponseKernels(catalog, mask, valid_placements(mask, domain)).prepare()
    years = [CatalogObservationYear(y, "complete", "archive-v1", "mask-v1", "audited", start_month=10) for y in range(2001, 2007)]
    if partial:
        years.append(CatalogObservationYear(2000, "partial", "archive-v1", "mask-v1", "audited", *PARTIAL_FIRST, start_month=10))
        years.append(CatalogObservationYear(2007, "partial", "archive-v1", "mask-v1", "audited", *PARTIAL_LAST, start_month=10))
    history = CatalogObservationHistory(catalog, years)
    return ExactRainfallFrequencyCurve(TranspositionDepthTable.create(kernels), "in", history, arrivals=arrivals)


def _brute(curve: ExactRainfallFrequencyCurve, boot, multiplicities: list[int], fractions: dict) -> ExactRainfallMeasure:
    """The replicate as an explicit list: every drawn year's storms repeated, the rate their count over the drawn years."""
    table = curve.depth_table
    history = curve.history
    years = list(boot.years)
    depths, masses = [], []
    counts = np.bincount(table.storm_indices)
    storms = 0
    for i, storm in enumerate(table.catalog.storms):
        m = multiplicities[years.index(history.year_of_ticks(storm.storm_date_ticks))]
        storms += m
        for pair in np.flatnonzero(table.storm_indices == i):
            depths += [float(table.depths[pair])] * m
            masses += [1.0 / counts[i]] * m
    drawn = sum(m * fractions.get(y, 1.0) for m, y in zip(multiplicities, years, strict=True))
    order = np.argsort(depths, kind="stable")
    return ExactRainfallMeasure(np.array(depths)[order], np.array(masses)[order] / storms, storms / drawn)


def _draw(boot, multiplicities: list[int]) -> list[int]:
    return [y for m, y in zip(multiplicities, boot.years, strict=True) for _ in range(m)]


def test_water_year_blocks_hold_each_storm_in_the_water_year_it_starts_in() -> None:
    curve = _curve(partial=False)
    boot = CompleteYearRainfallBootstrap(curve, "record_count")
    assert boot.years == tuple(range(2001, 2007))
    # The storm of 5 November 2000 is in water year 2001, that of 15 October 2003 in 2004.
    by_year = {y: [] for y in boot.years}
    for storm, index in zip(curve.depth_table.catalog.storms, boot.blocks.storm_years, strict=True):
        by_year[boot.years[index]].append(storm.storm_date)
    assert datetime(2000, 11, 5) in by_year[2001] and datetime(2003, 10, 15) in by_year[2004]
    for multiplicities in ([2, 0, 1, 1, 0, 2], [1, 1, 1, 1, 1, 1], [0, 3, 0, 0, 3, 0]):
        replicate = boot.resample(_draw(boot, multiplicities))
        brute = _brute(curve, boot, multiplicities, {})
        assert replicate.arrival_rate == pytest.approx(brute.rate, rel=1e-15)
        for x in GRID.tolist():
            assert replicate.annual_exceedance_probability(x) == pytest.approx(brute.annual_exceedance_probability(x),
                                                                               rel=1e-12, abs=1e-15)
    # The seeded run reads the same replicates (the year contributions follow the water years too).
    result = boot.run(15, 9, GRID)
    rows = result.copy_depth_rows()
    for r, draw in enumerate(result.copy_sampled_year_rows().tolist()):
        np.testing.assert_allclose(rows[r], boot.resample(draw).copy_depth_rows(GRID), rtol=1e-12, atol=1e-15)


def test_a_partial_history_is_refused_unless_its_years_are_fractional_blocks() -> None:
    curve = _curve(partial=True)
    with pytest.raises(ValueError, match="partial"):
        CompleteYearRainfallBootstrap(curve, "record_count")
    with pytest.raises(ValueError, match="partial_years"):
        CompleteYearRainfallBootstrap(curve, "record_count", partial_years="other")


def test_fractional_blocks_resample_partial_years_with_their_observed_share() -> None:
    curve = _curve(partial=True)
    boot = CompleteYearRainfallBootstrap(curve, "record_count", partial_years="fractional")
    assert boot.years == tuple(range(2000, 2008)) and boot.observation_year_count == 8
    assert boot.blocks.year_fractions == pytest.approx([FRACTIONS[2000], 1, 1, 1, 1, 1, 1, FRACTIONS[2007]], rel=1e-15)
    # The identity draw is the catalog: its rate is the storms over the record's observed years.
    identity = boot.resample(list(boot.years))
    assert identity.arrival_rate == pytest.approx(curve.arrival_rate, rel=1e-12)
    for x in GRID.tolist():
        assert identity.annual_exceedance_probability(x) == pytest.approx(curve.annual_exceedance_probability(x),
                                                                          rel=1e-12, abs=1e-15)
    for multiplicities in ([2, 0, 1, 1, 0, 2, 1, 1], [0, 1, 1, 1, 1, 1, 1, 2], [3, 0, 0, 0, 0, 0, 0, 5]):
        replicate = boot.resample(_draw(boot, multiplicities))
        brute = _brute(curve, boot, multiplicities, FRACTIONS)
        assert replicate.arrival_rate == pytest.approx(brute.rate, rel=1e-13)
        assert replicate.exposure_sum == pytest.approx(brute.rate, rel=1e-13)
        for x in GRID.tolist():
            assert replicate.annual_exceedance_probability(x) == pytest.approx(brute.annual_exceedance_probability(x),
                                                                               rel=1e-12, abs=1e-15)
    assert boot.blocks.law_record["partial_years"] == "fractional"


def test_fractional_blocks_need_the_record_to_be_the_observed_years() -> None:
    # A catalog stating 0.01 year more than its history observes.
    stretched = _curve(partial=True, exposure=RECORD + 0.01)
    with pytest.raises(ValueError, match="observed years"):
        CompleteYearRainfallBootstrap(stretched, "record_count", partial_years="fractional")


def test_the_batched_read_and_the_jackknife_take_fractional_blocks() -> None:
    curve = _curve(partial=True)
    boot = CompleteYearRainfallBootstrap(curve, "record_count", partial_years="fractional")
    rng = np.random.default_rng(4)
    multiplicities = np.stack([np.bincount(rng.integers(0, 8, 8), minlength=8) for _ in range(20)])
    batched = BatchedRainfallReplicates(boot.blocks)
    aep = batched.exceedance(multiplicities, 8, GRID)
    quantiles = batched.quantiles(multiplicities, 8, AEPS)
    for r, m in enumerate(multiplicities.tolist()):
        replicate = boot.resample(_draw(boot, m))
        np.testing.assert_allclose(aep[r], replicate.copy_depth_rows(GRID)[:, 3], rtol=1e-12, atol=1e-15)
        np.testing.assert_array_equal(quantiles[r], replicate.quantiles(AEPS))
    jack = CircularYearRainfallJackknife(curve, "record_count", experimental=True, partial_years="fractional")
    deletion = jack.delete(0, 3)
    kept = [y for y in jack.years if y not in (2000, 2001, 2002)]
    assert deletion.arrival_rate == pytest.approx(
        sum(1 for s in curve.depth_table.catalog.storms if curve.history.year_of_ticks(s.storm_date_ticks) in kept)
        / sum(FRACTIONS.get(y, 1.0) for y in kept), rel=1e-13)
    # The deletion summaries' retained years are the kept blocks' observed years, as the bootstrap's.
    _, retained, _, summaries = jack.evaluate_deletions(AEPS, 3)
    for row, years in zip(summaries, retained, strict=True):
        assert row[0] == pytest.approx(math.fsum(FRACTIONS.get(int(y), 1.0) for y in years), rel=1e-15)
    assert any(row[0] != len(years) for row, years in zip(summaries, retained, strict=True))


def test_a_record_pairs_with_the_complete_water_years_and_its_start_month() -> None:
    curve = _curve(partial=True, arrivals=NegativeBinomialArrivals(1.0, 2.0))
    water_years = np.arange(2001, 2007)
    rng = np.random.default_rng(6)
    storm_years = rng.choice(water_years, 25, p=rng.dirichlet(np.full(6, 0.4)))
    record = RecordStorms(water_years=water_years, storm_water_years=storm_years, storm_depths=rng.gamma(2.0, 3.0, 25))
    boot = CompleteYearRainfallBootstrap(curve, "record_count", partial_years="fractional", count_law="refit", record=record)
    # A draw of only the partial years has no record storm: the Poisson boundary.
    only_partial = boot.resample([2000, 2000, 2000, 2007, 2007, 2007, 2007, 2007])
    assert only_partial.count_model is None and boot.blocks.law_record["poisson_boundary"] == 1
    # A replicate refits on its complete water years' record counts (the years drawn here all hold record storms).
    counts = np.bincount(np.searchsorted(water_years, storm_years), minlength=6)
    multiplicities = [1, *[2 if c > 0 else 0 for c in counts.tolist()], 1]
    _, _, _, _, rate, measure = boot.blocks.reweight(_draw(boot, multiplicities))
    direct = record_count_law("negative-binomial", rate, record_counts=np.repeat(counts, multiplicities[1:7]))
    assert measure.count_model.shape == direct.shape
    calendar = RecordStorms(water_years=water_years, storm_water_years=storm_years, storm_depths=record.storm_depths,
                            start_month=1)
    with pytest.raises(ValueError, match="start month"):
        CompleteYearRainfallBootstrap(curve, "record_count", partial_years="fractional", count_law="refit", record=calendar)
    assert math.isfinite(rate)
