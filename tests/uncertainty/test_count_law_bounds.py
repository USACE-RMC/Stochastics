"""A replicate's mean above what its count law holds (an empirical record's mean, binomial trials) is held at that bound."""

from __future__ import annotations

import numpy as np
import pytest
from uncertainty_world import complete_year_world

from stochastics.transposition.arrivals import BinomialArrivals, EmpiricalYearArrivals, record_count_law
from stochastics.uncertainty.batched import BatchedRainfallReplicates
from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
from stochastics.uncertainty.laws import RecordStorms, SeasonalRefit
from uncertainty.test_count_laws import _curve, _record

AEPS = np.array([0.9, 0.5, 0.2, 0.05])
GRID = np.array([0.0, 2.0, 10.0])


def _heavy_draw(boot) -> list[int]:
    """Every draw on the year with the most catalog storms: the replicate's rate is the largest a draw can make."""
    counts = np.bincount(np.asarray(boot.blocks.storm_years), minlength=boot.observation_year_count)
    year = boot.years[int(np.argmax(counts))]
    return [year] * boot.observation_year_count


@pytest.mark.parametrize("policy", ["fixed-shape", "refit"])
def test_an_empirical_replicate_above_its_record_mean_is_held_at_it(policy: str) -> None:
    record = _record()
    counts = np.bincount(np.searchsorted(record.water_years, record.storm_water_years), minlength=record.water_years.size)
    curve = _curve(EmpiricalYearArrivals(1.0, counts))
    boot = CompleteYearRainfallBootstrap(curve, "record_count", count_law=policy, record=record)
    draw = _heavy_draw(boot)
    replicate = boot.resample(draw)
    model = replicate.count_model
    assert replicate.arrival_rate == pytest.approx(model.mean, rel=1e-12)
    assert model.mean <= float(model.record_counts.mean()) * (1 + 1e-12)
    # The batched read is the same replicate.
    m = np.bincount([boot.years.index(y) for y in draw], minlength=boot.observation_year_count)[None, :]
    batched = BatchedRainfallReplicates(boot.blocks)
    np.testing.assert_array_equal(batched.quantiles(m, m.shape[1], AEPS)[0], replicate.quantiles(AEPS))
    np.testing.assert_allclose(batched.exceedance(m, m.shape[1], GRID)[0], replicate.copy_depth_rows(GRID)[:, 3],
                               rtol=1e-12, atol=1e-15)


def test_a_binomial_replicate_above_its_trials_is_held_at_them() -> None:
    curve = _curve(BinomialArrivals(1.0, 2.0))
    boot = CompleteYearRainfallBootstrap(curve, "record_count", count_law="fixed-shape")
    replicate = boot.resample(_heavy_draw(boot))
    assert replicate.count_model.mean <= 2.0 and replicate.arrival_rate == replicate.count_model.mean


def test_the_held_counts_are_per_read_and_named() -> None:
    record = _record()
    counts = np.bincount(np.searchsorted(record.water_years, record.storm_water_years), minlength=record.water_years.size)
    boot = CompleteYearRainfallBootstrap(_curve(EmpiricalYearArrivals(1.0, counts)), "record_count",
                                         count_law="fixed-shape")
    boot.resample(_heavy_draw(boot))
    assert boot.blocks.law_record["mean_held_at_bound"] >= 1


def test_the_fingerprint_names_the_refit_inputs() -> None:
    record = _record()
    model = record_count_law("water-year-coupled", 1.0, storm_water_years=record.storm_water_years,
                             storm_depths=record.storm_depths, water_years=record.water_years,
                             class_boundaries=record.class_boundaries)
    curve = _curve(model)
    a = CompleteYearRainfallBootstrap(curve, "record_count", record=record)
    shifted = RecordStorms(water_years=record.water_years, storm_water_years=record.storm_water_years,
                           storm_depths=record.storm_depths, storm_days=record.storm_days + 1.0,
                           class_boundaries=record.class_boundaries, start_month=1)
    assert CompleteYearRainfallBootstrap(curve, "record_count", record=shifted).fingerprint != a.fingerprint


def test_a_coupled_record_with_other_class_boundaries_is_refused() -> None:
    record = _record()
    model = record_count_law("water-year-coupled", 1.0, storm_water_years=record.storm_water_years,
                             storm_depths=record.storm_depths, water_years=record.water_years,
                             class_boundaries=record.class_boundaries)
    other = RecordStorms(water_years=record.water_years, storm_water_years=record.storm_water_years,
                         storm_depths=record.storm_depths, storm_days=record.storm_days, class_boundaries=(4.0, 8.0), start_month=1)
    with pytest.raises(ValueError, match="class_boundaries"):
        CompleteYearRainfallBootstrap(_curve(model), "record_count", record=other)


def test_the_seasonal_refit_fingerprint_names_the_storm_days() -> None:
    from uncertainty.test_count_laws import _seasonal_world

    catalog, record, seasonal, _ = _seasonal_world()
    curve = _curve(catalog=catalog)
    a = CompleteYearRainfallBootstrap(curve, "record_count", selection_weights="refit", record=record, seasonal=seasonal)
    moved = SeasonalRefit(threshold=seasonal.threshold, storm_days=seasonal.storm_days + 3.0, harmonics=1)
    b = CompleteYearRainfallBootstrap(curve, "record_count", selection_weights="refit", record=record, seasonal=moved)
    assert a.fingerprint != b.fingerprint
    assert complete_year_world() is not None
