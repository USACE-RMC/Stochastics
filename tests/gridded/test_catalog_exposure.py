"""Input contracts of the catalog exposure; bad input is refused at entry."""
import numpy as np
import pytest


def call(depths, **options):
    from stochastics.gridded.catalog_exposure import analyze_catalog_exposure
    args = dict(arrival_rate=3., return_periods=[10.], source_fingerprint="hand catalog")
    args.update(options)
    return analyze_catalog_exposure(depths, **args)


DEPTHS = np.array([[0., 2., 6., 9.], [0., 1., 7., 8.], [0., 1., 3., 5.]])


def test_depths_must_be_a_finite_nonnegative_storm_by_placement_array():
    for bad in (DEPTHS[0], DEPTHS[:, :0], np.where(DEPTHS == 9, np.nan, DEPTHS), -DEPTHS):
        with pytest.raises(ValueError, match="storm by placement"):
            call(bad)


def test_rate_periods_and_identity_are_checked():
    for rate in (0., -1., np.nan, True, "3"):
        with pytest.raises(ValueError, match="arrival_rate"):
            call(DEPTHS, arrival_rate=rate)
    for periods in ([], [1.], [0.5, 10.], [np.inf], [[10., 20.]]):
        with pytest.raises(ValueError, match="return_periods"):
            call(DEPTHS, return_periods=periods)
    for identity in ("", "  ", None):
        with pytest.raises(ValueError, match="source_fingerprint"):
            call(DEPTHS, source_fingerprint=identity)


def test_interval_settings_are_checked():
    for level in (0., 1., np.nan):
        with pytest.raises(ValueError, match="confidence_level"):
            call(DEPTHS, effective_event_count=3., confidence_level=level)
    for count in (0., -2., np.nan, True):
        with pytest.raises(ValueError, match="effective_event_count"):
            call(DEPTHS, effective_event_count=count)
    for fraction in (0., 1.5, np.nan):
        with pytest.raises(ValueError, match="hit_fraction"):
            call(DEPTHS, effective_event_count=3., hit_fraction=fraction)
    with pytest.raises(ValueError, match="requires effective_event_count"):
        call(DEPTHS, hit_fraction=0.05)
