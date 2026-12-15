"""Catalog exposure through the pure wrapper: hand values, and SERRA's Beta limits on SERRA's top-hat storms.

The same tests as the retired ``tests/parity/test_catalog_exposure_native.py``, on
``stochastics.gridded.catalog_exposure`` (which runs on ``uncertainty.beta_intervals``), without equivalent
record years or effective exceedances, which the package does not provide. The expected Beta
limits come from ``serra_anchors.txt``, which ``verification/python/sst-forcing-uq/serra_anchors.py`` produces by
running the unmodified ``sstuq`` package on one of its own worlds.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from inputs import FIXTURES_ROOT

from stochastics.gridded.catalog_exposure import analyze_catalog_exposure

ANCHORS = FIXTURES_ROOT / "sst-forcing-uq" / "serra_anchors.txt"
DEPTHS = np.array([[0., 2., 6., 9.], [0., 1., 7., 8.], [0., 1., 3., 5.]])


def period(rate, survival):
    """Return period whose annual quantile is the first depth with event survival at most ``survival``."""
    return 1. / -np.expm1(-rate * survival)


def test_hand_catalog_shares_hit_fraction_and_exceedances():
    # Depth 5 has four pairs above it (9, 8, 7, 6): storm shares 2/4, 2/4 and 0.
    result = analyze_catalog_exposure(DEPTHS, arrival_rate=3., return_periods=[period(3., 4.5 / 12)],
                                      source_fingerprint="hand catalog")
    assert result["status"] == ["available"]
    assert result["depth"][0] == 5.
    assert result["exceeding_storms"][0] == 2
    assert result["hit_fraction"][0] == pytest.approx(0.5)
    assert result["independent_exceedances"][0] == pytest.approx(2.)
    assert result["basin_hit_rate"][0] == pytest.approx(1.5)
    assert result["storm_count"] == 3 and result["pair_count"] == 12 and result["maximum_depth"] == 9.
    assert "intervals" not in result


def test_an_effective_count_adds_limits():
    result = analyze_catalog_exposure(DEPTHS, arrival_rate=3., return_periods=[period(3., 4.5 / 12)],
                                      source_fingerprint="hand catalog", effective_event_count=1.5)
    limits = result["intervals"]
    assert limits["target_probability"][0] == pytest.approx(0.25)
    assert limits["hit_fraction_rule"] == "severity_weighted_at_each_depth"
    assert limits["qualification"] == "no_coverage_evidence_for_real_storm_catalogs"
    assert limits["lower"][0] <= limits["point"][0] <= limits["upper"][0]
    assert limits["point"][0] == result["depth"][0]


def test_duplicating_placements_changes_nothing():
    periods = [period(3., 4.5 / 12), period(3., 7.5 / 12)]
    single = analyze_catalog_exposure(DEPTHS, arrival_rate=3., return_periods=periods, source_fingerprint="hand")
    doubled = analyze_catalog_exposure(np.hstack([DEPTHS, DEPTHS]), arrival_rate=3., return_periods=periods,
                                       source_fingerprint="hand")
    for key in ("depth", "hit_fraction", "independent_exceedances"):
        np.testing.assert_allclose(doubled[key], single[key], rtol=1e-14)


def test_top_hat_storms_reproduce_serra_hit_rate_and_beta_limits():
    ledger = json.loads(ANCHORS.read_text(encoding="utf-8"))["ledger"]
    storm_depths = np.asarray(ledger["depths"])
    tiles, years = ledger["tile_count"], ledger["year_count"]
    placements = np.zeros((len(storm_depths), tiles))
    placements[np.arange(len(storm_depths)), np.arange(len(storm_depths)) % tiles] = storm_depths
    for case in ledger["catalog_beta"]:
        result = analyze_catalog_exposure(
            placements, arrival_rate=len(storm_depths) / years, return_periods=1. / np.asarray(case["aeps"]),
            source_fingerprint="SERRA anchor world on twenty placements", effective_event_count=case["n_events"])
        np.testing.assert_allclose(result["hit_fraction"], ledger["p_hit"], rtol=1e-13)
        np.testing.assert_allclose(result["basin_hit_rate"], ledger["effective_rate"], rtol=1e-12)
        np.testing.assert_allclose(result["intervals"]["lower_probability"], case["p_lower"], atol=1e-9)
        np.testing.assert_allclose(result["intervals"]["upper_probability"], case["p_upper"], atol=1e-9)


def test_a_supplied_hit_fraction_is_used_at_every_depth():
    result = analyze_catalog_exposure(DEPTHS, arrival_rate=3., return_periods=[period(3., 4.5 / 12)],
                                      source_fingerprint="hand catalog", effective_event_count=3., hit_fraction=0.8)
    assert result["intervals"]["hit_fraction_rule"] == "supplied_constant"
    assert result["intervals"]["hit_fraction"][0] == 0.8
    assert result["hit_fraction"][0] == pytest.approx(0.5)


def test_beyond_the_catalog_no_exposure_is_reported():
    result = analyze_catalog_exposure(DEPTHS, arrival_rate=3., return_periods=[1e6], source_fingerprint="hand",
                                      effective_event_count=3.)
    assert result["status"] == ["beyond_catalog_support"]
    assert result["depth"][0] == 9. and np.isnan(result["hit_fraction"][0])
    assert result["intervals"]["status"] == ["beyond_catalog_support"]
    assert np.isnan(result["intervals"]["lower"][0]) and np.isnan(result["intervals"]["upper"][0])
