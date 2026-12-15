"""The parametric curve's simulate-and-refit band: draw the parent's record, refit it, read the spread of the refits."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.transposition.basin_parent import fit_point_process
from stochastics.uncertainty import parent_band as P

AEPS = np.array([0.5, 0.2, 0.1, 0.04, 0.02, 0.01])
POOLED = P.ParentLaw(threshold=2.0, components=((1.0, 6.0, 0.8, 0.1),))
SEASONAL = P.ParentLaw(threshold=2.0, components=((0.6, 4.0, 0.7, 0.05), (0.4, 2.5, 1.1, 0.12)))


def width(band: P.ParentBandResult, k: int) -> float:
    return float(band.upper[k] - band.lower[k])


def test_the_record_is_rounded_to_whole_years_and_never_below_the_record():
    assert P.band_record_years(116.3, 45) == 116
    assert P.band_record_years(116.5, 45) == 117
    assert P.band_record_years(30.0, 45) == 45
    with pytest.raises(ValueError, match="record_years"):
        P.band_record_years(float("nan"), 45)


def test_the_refit_is_the_point_process_fitter_on_the_simulated_record():
    # Arrange
    rng = np.random.default_rng(1)
    values, seasons = P.simulate_record(SEASONAL, 60, rng)

    # Act
    components = P.refit(SEASONAL, values, seasons, 60)

    # Assert
    expected = fit_point_process(values, np.ones(values.size), seasons, SEASONAL.threshold, 60.0, SEASONAL.fractions)
    assert components == expected


def test_the_simulated_record_counts_follow_the_parents_rates():
    rng = np.random.default_rng(2)
    values, seasons = P.simulate_record(SEASONAL, 4000, rng)
    assert np.all(values > SEASONAL.threshold)
    assert np.bincount(seasons, minlength=2) / 4000 == pytest.approx([4.0, 2.5], rel=0.05)


def test_negative_binomial_counts_are_over_dispersed():
    law = P.ParentLaw(threshold=2.0, components=((1.0, 6.0, 0.8, 0.1),), count_shape=2.0)
    rng = np.random.default_rng(3)
    per_year = P.simulate_counts(law, 0, 20000, rng)
    assert per_year.mean() == pytest.approx(6.0, rel=0.03)
    assert per_year.var() == pytest.approx(6.0 + 6.0 ** 2 / 2.0, rel=0.08)
    plain = P.simulate_counts(POOLED, 0, 20000, np.random.default_rng(3))
    assert plain.var() == pytest.approx(6.0, rel=0.05)


def test_the_same_stream_gives_the_same_band():
    first = P.parent_band(POOLED, record_years=80, record=45, aeps=AEPS, replicates=40, master_seed=7, kind="catalog-pooled-gpd")
    second = P.parent_band(POOLED, record_years=80, record=45, aeps=AEPS, replicates=40, master_seed=7, kind="catalog-pooled-gpd")
    np.testing.assert_array_equal(first.realizations, second.realizations)
    assert first.provenance["stream"] == "ParentBand/catalog-pooled-gpd/draws"


def test_the_width_falls_as_one_over_root_n():
    small = P.parent_band(POOLED, record_years=60, record=45, aeps=AEPS, replicates=300, master_seed=11, kind="catalog-pooled-gpd")
    large = P.parent_band(POOLED, record_years=960, record=45, aeps=AEPS, replicates=300, master_seed=11, kind="catalog-pooled-gpd")
    # 16 times the record: a quarter of the width, within the noise of 300 refits.
    assert width(small, 2) / width(large, 2) == pytest.approx(4.0, rel=0.25)


def test_the_band_collapses_onto_the_parent_as_n_grows():
    band = P.parent_band(POOLED, record_years=50000, record=45, aeps=AEPS, replicates=30, master_seed=13, kind="catalog-pooled-gpd")
    point = P.annual_quantiles(POOLED.components_as_fit(), POOLED, AEPS)
    np.testing.assert_allclose(band.lower, point, rtol=0.03)
    np.testing.assert_allclose(band.upper, point, rtol=0.03)
    np.testing.assert_allclose(band.expected_aeps, AEPS, rtol=0.05)


def test_the_band_holds_numbered_realizations_and_brackets_the_point():
    band = P.parent_band(SEASONAL, record_years=80, record=45, aeps=AEPS, replicates=50, master_seed=17, kind="catalog-pooled-gpd")
    assert band.realizations.shape[1] == AEPS.size and band.realizations.shape[0] + band.failures == 50
    assert np.array_equal(band.groups, np.arange(band.realizations.shape[0]))
    assert np.all(band.lower <= band.point) and np.all(band.point <= band.upper)
    assert band.provenance["record_years"] == 80 and band.provenance["uncertainty_method"] == "parent-refit"
