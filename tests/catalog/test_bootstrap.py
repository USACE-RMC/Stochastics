"""``StormCatalogSource`` and ``PoissonRateSource``: the year-block bootstrap and the distributional rate.

The configuration round trip is the dictionary round trip (``to_dict`` / ``from_dict``), the pinned-selection test
double overrides ``_sample_year_selection``, and the degenerate family is Numerics' ``Deterministic``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.bootstrap import PoissonRateSource, StormCatalogSource
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import Grid
from pynumerics.distributions import Deterministic, LnNormal, Mixture, Normal, Uniform
from stochastics.random import MersenneTwister

GRID = Grid(0.0, 0.0, 1.0, 1.0, 2, 2, "TEST")


def make_shared_year_catalog() -> StormCatalog:
    """Two storms in 2000, one in 2003, one in 2001, with non-uniform exposure, years out of order."""
    def make(date: datetime, exposure_years: float) -> CatalogStorm:
        return CatalogStorm(np.full((2, 2, 2), 0.5, dtype=np.float32), 0, 0, 1.0, date, 0, 0, 1.0, exposure_years)

    storms = [make(datetime(2000, 4, 2), 40.0), make(datetime(2000, 9, 14), 150.0),
              make(datetime(2003, 6, 30), 40.0), make(datetime(2001, 8, 21), 33.0)]
    return StormCatalog(GRID, storms, 40.0, 48.0, 24.0)


OBSERVED = (2000, 2001, 2002, 2003)
"""The shared-year catalog's declared observation years: 2002 is observed and empty."""


class PinnedSelectionSource(StormCatalogSource):
    """Pins every realization's year selection to one vector, through the production materialization."""

    def __init__(self, selection: Sequence[int]) -> None:
        super().__init__(OBSERVED)
        self._selection = list(selection)

    def _sample_year_selection(self, random: MersenneTwister, selection: np.ndarray) -> None:
        assert len(self._selection) == selection.size
        selection[:] = self._selection


def bits(value: float) -> int:
    """Return the bit pattern of one double."""
    return int(np.array([value], dtype=np.float64).view(np.uint64)[0])


# -- StormCatalogSource ------------------------------------------------------------------------------

def test_initialize_universe_and_multiplicities() -> None:
    source = StormCatalogSource(OBSERVED)
    source.initialize(make_shared_year_catalog(), count=200, seed=7)
    assert source.year_universe.tolist() == [2000, 2001, 2002, 2003]
    assert source.realization_count == 200
    totals = set()
    for b in range(200):
        row = source.multiplicities(b)
        assert row.size == 4
        assert row[0] == row[1], b
        # Four draws over four years, the empty 2002 among them: the storm years take at most four.
        assert row[0] + row[2] + row[3] <= 4, b
        totals.add(int(row[0] + row[2] + row[3]))
    assert totals >= {2, 3, 4}


def test_rate_scale_identity_selection_exactly_one() -> None:
    source = PinnedSelectionSource([0, 1, 2, 3])
    source.initialize(make_shared_year_catalog(), count=3, seed=11)
    for b in range(3):
        assert source.multiplicities(b).tolist() == [1, 1, 1, 1]
        assert bits(source.rate_scale(b)) == bits(1.0)


def test_rate_scale_pinned_selection_closed_form() -> None:
    catalog = make_shared_year_catalog()
    source = PinnedSelectionSource([0, 0, 3, 2])
    source.initialize(catalog, count=1, seed=11)
    assert source.multiplicities(0).tolist() == [2, 2, 1, 0]
    expected = (2 / 40.0 + 2 / 150.0 + 1 / 40.0) / catalog.exposure_sum
    assert bits(source.rate_scale(0)) == bits(expected)


def test_initialize_deterministic_and_prefix_consistent() -> None:
    catalog = make_shared_year_catalog()
    first, second, longer, reseeded = (StormCatalogSource(OBSERVED) for _ in range(4))
    first.initialize(catalog, count=20, seed=42)
    second.initialize(catalog, count=20, seed=42)
    longer.initialize(catalog, count=40, seed=42)
    reseeded.initialize(catalog, count=20, seed=43)
    any_different = False
    for b in range(20):
        assert first.multiplicities(b).tolist() == second.multiplicities(b).tolist()
        assert first.multiplicities(b).tolist() == longer.multiplicities(b).tolist()
        assert first.rate_scale(b) == longer.rate_scale(b)
        any_different |= first.multiplicities(b).tolist() != reseeded.multiplicities(b).tolist()
    assert any_different


def test_draws_follow_the_mersenne_twister_stream() -> None:
    # Realization b reads the b-th block of |universe| Next(|universe|) draws from one stream.
    catalog = make_shared_year_catalog()
    source = StormCatalogSource(OBSERVED)
    source.initialize(catalog, count=5, seed=2027721718)
    random = MersenneTwister(2027721718)
    years = [storm.storm_date.year for storm in catalog.storms]
    for b in range(5):
        counts = {year: 0 for year in OBSERVED}
        for _ in range(4):
            counts[OBSERVED[random.next_int(4)]] += 1
        assert source.multiplicities(b).tolist() == [counts[year] for year in years]


def test_guards_initialize_and_access() -> None:
    source = StormCatalogSource()
    with pytest.raises(TypeError):
        source.initialize(None, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        source.initialize(make_shared_year_catalog(), 0, 1)
    with pytest.raises(RuntimeError):
        source.multiplicities(0)
    with pytest.raises(RuntimeError):
        source.rate_scale(0)
    source.initialize(make_shared_year_catalog(), 2, 1)
    with pytest.raises(ValueError):
        source.multiplicities(2)
    with pytest.raises(ValueError):
        source.rate_scale(-1)
    with pytest.raises(ValueError, match="no storms"):
        source.initialize(StormCatalog(GRID, [], 40.0, 48.0, 24.0), 1, 1)


def test_configuration_validate_round_trip_clone() -> None:
    source = StormCatalogSource()
    assert source.validate() == (True, [])
    restored = StormCatalogSource.from_dict(source.to_dict())
    assert restored.to_dict() == source.to_dict() == {"type": "StormCatalogSource"}
    with pytest.raises(TypeError):
        StormCatalogSource.from_dict(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StormCatalogSource.from_dict({"type": "PoissonRateSource"})
    source.initialize(make_shared_year_catalog(), 2, 1)
    assert source.clone().realization_count == 0
    assert "realization_count=2" in repr(source)


def test_a_selection_outside_the_universe_is_refused() -> None:
    # A negative year index is refused; NumPy would wrap it to the last year.
    for selection in ([0, -1, 2, 3], [0, 1, 2, 4]):
        with pytest.raises(ValueError, match="outside"):
            PinnedSelectionSource(selection).initialize(make_shared_year_catalog(), count=1, seed=11)


def test_views_are_read_only() -> None:
    source = StormCatalogSource()
    source.initialize(make_shared_year_catalog(), 2, 1)
    for array in (source.year_universe, source.multiplicities(0)):
        with pytest.raises(ValueError):
            array[0] = 0


# -- PoissonRateSource -------------------------------------------------------------------------------

def test_initialize_draws_deterministic_rates() -> None:
    degenerate = PoissonRateSource(Deterministic(12.5))
    first = PoissonRateSource(Uniform(5.0, 10.0))
    second = PoissonRateSource(Uniform(5.0, 10.0))
    reseeded = PoissonRateSource(Uniform(5.0, 10.0))
    degenerate.initialize(count=4, seed=3)
    first.initialize(count=50, seed=42)
    second.initialize(count=50, seed=42)
    reseeded.initialize(count=50, seed=43)
    assert degenerate.realization_count == 4
    assert all(degenerate.rate(i) == 12.5 for i in range(4))
    any_different = False
    for i in range(50):
        assert 5.0 <= first.rate(i) <= 10.0
        assert first.rate(i) == second.rate(i)
        any_different |= first.rate(i) != reseeded.rate(i)
    assert any_different


def test_draws_are_the_inverse_cdf_of_the_stream() -> None:
    distribution = LnNormal(7.25, 1.5)
    source = PoissonRateSource(distribution)
    source.initialize(count=8, seed=45361165)
    random = MersenneTwister(45361165)
    for i in range(8):
        assert bits(source.rate(i)) == bits(distribution.inverse_cdf(random.next_double()))


def test_initialize_non_positive_draw_throws() -> None:
    with pytest.raises(ValueError, match="finite positive rates"):
        PoissonRateSource(Uniform(-2.0, -1.0)).initialize(count=3, seed=5)
    with pytest.raises(ValueError, match="Realization 0"):
        PoissonRateSource(Normal(-10.0, 1.0)).initialize(count=1, seed=5)


def test_guards_validation_and_access() -> None:
    empty = PoissonRateSource()
    is_valid, messages = empty.validate()
    assert not is_valid
    assert any("arrival-rate distribution" in message for message in messages)
    with pytest.raises(RuntimeError, match="invalid"):
        empty.initialize(1, 1)
    with pytest.raises(ValueError):
        PoissonRateSource(Deterministic(1.0)).initialize(0, 1)
    source = PoissonRateSource(Deterministic(1.0))
    with pytest.raises(RuntimeError):
        source.rate(0)
    source.initialize(2, 1)
    with pytest.raises(ValueError):
        source.rate(2)
    with pytest.raises(ValueError):
        source.rate(-1)
    with pytest.raises(TypeError):
        PoissonRateSource("Uniform")  # type: ignore[arg-type]


def test_configuration_round_trip_and_clone() -> None:
    source = PoissonRateSource(Uniform(20.0, 25.0))
    restored = PoissonRateSource.from_dict(source.to_dict())
    assert restored.distribution is not None
    assert restored.to_dict() == source.to_dict() == {
        "type": "PoissonRateSource", "distribution": {"family": "Uniform", "parameters": [20.0, 25.0]}}
    restored.initialize(5, 9)
    source.initialize(5, 9)
    for i in range(5):
        assert source.rate(i) == restored.rate(i)
    with pytest.raises(TypeError):
        PoissonRateSource.from_dict(None)  # type: ignore[arg-type]
    assert PoissonRateSource.from_dict({"type": "PoissonRateSource"}).distribution is None
    clone = source.clone()
    assert clone.realization_count == 0
    assert clone.distribution == source.distribution
    with pytest.raises(ValueError, match="no configuration record"):
        PoissonRateSource(Mixture([0.5, 0.5], [Normal(1.0, 1.0), Normal(2.0, 1.0)])).to_dict()
    degenerate = PoissonRateSource.from_dict(PoissonRateSource(Deterministic(1.0)).to_dict())
    assert degenerate.distribution == Deterministic(1.0)


def test_assigning_a_distribution_discards_the_draws() -> None:
    source = PoissonRateSource(Uniform(5.0, 10.0))
    source.initialize(3, 1)
    distribution = source.distribution
    source.distribution = distribution
    assert source.realization_count == 3
    source.distribution = Uniform(5.0, 10.0)
    assert source.realization_count == 0
    assert "realization_count=0" in repr(source)


# -- the complete observation years ------------------------------------------------------------------

def _sparse_catalog(record_years: float = 40.0) -> StormCatalog:
    """Twenty storms, one in every other year from 1980, over a 40-year record (twenty observed empty years)."""
    storms = [CatalogStorm(np.full((2, 2, 2), 0.5, dtype=np.float32), 0, 0, 1.0, datetime(1980 + 2 * i, 6, 1), 0, 0,
                           1.0, record_years) for i in range(20)]
    return StormCatalog(GRID, storms, record_years, 48.0, 24.0)


def test_the_bootstrap_resamples_every_observed_year_empty_ones_included() -> None:
    # A complete-year bootstrap of 20 one-storm years among 40: the storm count is Binomial-like with standard
    # deviation sqrt(40 * 0.5 * 0.5) = 3.16, so the rate scale (count / 20) has standard deviation about 0.158.
    source = StormCatalogSource()
    source.initialize(_sparse_catalog(), count=2000, seed=12345)
    assert source.observation_year_count == 40
    assert source.year_universe.tolist() == list(range(1980, 2020))
    scales = np.array([source.rate_scale(b) for b in range(2000)])
    assert 0.14 < float(scales.std()) < 0.175
    assert abs(float(scales.mean()) - 1.0) < 0.02
    counts = np.array([int(source.multiplicities(b).sum()) for b in range(2000)])
    np.testing.assert_allclose(scales, counts / 20.0, rtol=1e-12)


def test_declared_observation_years_set_the_universe() -> None:
    source = StormCatalogSource(observation_years=range(1975, 2025))
    source.initialize(_sparse_catalog(50.0), count=3, seed=1)
    assert source.observation_year_count == 50
    assert source.year_universe.tolist() == list(range(1975, 2025))
    assert source.to_dict() == {"type": "StormCatalogSource", "observation_years": list(range(1975, 2025))}
    restored = StormCatalogSource.from_dict(source.to_dict())
    assert restored.to_dict() == source.to_dict() and source.clone().to_dict() == source.to_dict()


def test_a_record_shorter_than_the_storm_span_is_refused_naming_the_remedy() -> None:
    # The storms span 1980..2018 (39 calendar years); a 38-year record (a water-year count, say) cannot hold them.
    with pytest.raises(ValueError, match="shorter than the 39 calendar years") as refused:
        StormCatalogSource().initialize(_sparse_catalog(38.0), 1, 1)
    message = str(refused.value)
    assert "StormCatalogSource(observation_years=...)" in message
    with pytest.raises(ValueError, match="observation_years"):
        StormCatalogSource().initialize(_sparse_catalog(1e-12), 1, 1)


def test_the_observation_years_must_hold_every_storm_year() -> None:
    with pytest.raises(ValueError, match="observation years"):
        StormCatalogSource(observation_years=range(1990, 2030)).initialize(_sparse_catalog(), 1, 1)
    # A partial final year is one block: a 40.5-year record resamples 41 years.
    partial = StormCatalogSource()
    partial.initialize(_sparse_catalog(40.5), 1, 1)
    assert partial.observation_year_count == 41
    with pytest.raises(ValueError, match="record_years"):
        # A 30-year record cannot hold storms spread over 39 calendar years.
        StormCatalogSource().initialize(_sparse_catalog(30.0), 1, 1)
