"""The batched replicate read equals the sequential one on random replicates, under every law and selection policy."""

from __future__ import annotations

import numpy as np
import pytest
from uncertainty_world import complete_year_world

from stochastics.transposition.arrivals import EmpiricalYearArrivals, record_count_law
from stochastics.uncertainty.batched import BatchedRainfallReplicates
from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
from uncertainty.test_count_laws import _curve, _record, _seasonal_world

GRID = np.array([0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0])
AEPS = np.array([0.95, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.005])


def _multiplicities(count: int, seed: int = 21) -> np.ndarray:
    n = len(complete_year_world().history.complete_years)
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(count)])


def _cases():
    record = _record()
    years = record.water_years
    nb = record_count_law("negative-binomial", 1.0, storm_water_years=record.storm_water_years, water_years=years)
    counts = np.bincount(np.searchsorted(years, record.storm_water_years), minlength=years.size)
    coupled = record_count_law("water-year-coupled", 1.0, storm_water_years=record.storm_water_years,
                               storm_depths=record.storm_depths, water_years=years,
                               class_boundaries=record.class_boundaries)
    catalog, seasonal_record, seasonal, _ = _seasonal_world()
    weighted = complete_year_world().catalog.with_selection_weights(np.linspace(0.5, 2.0, 13), "test-weights")
    return {
        "poisson": (_curve(), {}),
        "negative-binomial-refit": (_curve(nb), {"count_law": "refit", "record": record}),
        "negative-binomial-fixed-shape": (_curve(nb), {"count_law": "fixed-shape"}),
        "empirical-refit": (_curve(EmpiricalYearArrivals(1.0, counts)), {"count_law": "refit", "record": record}),
        "coupled-refit": (_curve(coupled), {"count_law": "refit", "record": record}),
        "coupled-fixed-shape": (_curve(coupled), {"count_law": "fixed-shape", "record": record}),
        "selection-fixed": (_curve(catalog=weighted), {"selection_weights": "fixed"}),
        "selection-refit": (_curve(catalog=catalog), {"selection_weights": "refit", "record": seasonal_record,
                                                       "seasonal": seasonal}),
    }


@pytest.mark.parametrize("name", list(_cases()))
def test_the_batched_read_is_the_sequential_read(name: str) -> None:
    curve, laws = _cases()[name]
    boot = CompleteYearRainfallBootstrap(curve, "record_count", **laws)
    multiplicities = _multiplicities(25)
    n = multiplicities.shape[1]
    batched = BatchedRainfallReplicates(boot.blocks)
    aep = batched.exceedance(multiplicities, n, GRID)
    quantiles = batched.quantiles(multiplicities, n, AEPS)
    for r, m in enumerate(multiplicities.tolist()):
        draw = [boot.years[i] for i, k in enumerate(m) for _ in range(k)]
        replicate = boot.resample(draw)
        np.testing.assert_allclose(aep[r], replicate.copy_depth_rows(GRID)[:, 3], rtol=1e-12, atol=1e-15)
        np.testing.assert_array_equal(quantiles[r], replicate.quantiles(AEPS))


def test_the_inclusive_convention_and_an_empty_replicate() -> None:
    curve, _ = _cases()["poisson"]
    boot = CompleteYearRainfallBootstrap(curve, "record_count")
    multiplicities = _multiplicities(6)
    n = multiplicities.shape[1]
    empty_years = [i for i, y in enumerate(boot.years) if boot.blocks.storm_years.count(i) == 0]
    if empty_years:
        row = np.zeros(n, dtype=np.int64)
        row[empty_years[0]] = n
        multiplicities = np.vstack([multiplicities, row])
    batched = BatchedRainfallReplicates(boot.blocks)
    aep = batched.exceedance(multiplicities, n, GRID, "inclusive")
    for r, m in enumerate(multiplicities.tolist()):
        draw = [boot.years[i] for i, k in enumerate(m) for _ in range(k)]
        replicate = boot.resample(draw)
        np.testing.assert_allclose(aep[r], replicate.copy_depth_rows(GRID, "inclusive")[:, 3], rtol=1e-12, atol=1e-15)
        np.testing.assert_array_equal(batched.quantiles(multiplicities[r:r + 1], n, AEPS)[0], replicate.quantiles(AEPS))


def test_a_seeded_run_of_quantiles_is_the_resample_of_each_draw() -> None:
    curve, laws = _cases()["negative-binomial-refit"]
    boot = CompleteYearRainfallBootstrap(curve, "record_count", **laws)
    draws, quantiles = boot.run_quantiles(30, 4, AEPS)
    assert np.array_equal(draws, boot.run(30, 4, [0.0]).copy_sampled_year_rows())
    for r, draw in enumerate(draws.tolist()):
        np.testing.assert_array_equal(quantiles[r], boot.resample(draw).quantiles(AEPS))


@pytest.mark.parametrize("name", ["poisson", "coupled-refit", "selection-refit"])
def test_chunked_bisection_steps_read_the_same_quantiles(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import stochastics.uncertainty.batched as batched_module

    # Arrange: replicates split across chunks of three (most steps cross a chunk boundary) against one chunk.
    curve, laws = _cases()[name]
    boot = CompleteYearRainfallBootstrap(curve, "record_count", **laws)
    multiplicities = _multiplicities(20, seed=5)
    n = multiplicities.shape[1]
    whole = BatchedRainfallReplicates(boot.blocks).quantiles(multiplicities, n, AEPS)

    # Act
    monkeypatch.setattr(batched_module, "_REPLICATE_CHUNK", 3)
    chunked = BatchedRainfallReplicates(boot.blocks).quantiles(multiplicities, n, AEPS)

    # Assert
    np.testing.assert_array_equal(chunked, whole)
