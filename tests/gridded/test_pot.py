"""Observed POT fitting uses fixed-basin exposure and declustered local peaks only."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from stochastics.gridded.basin import BasinScanResult
from stochastics.gridded.pot import fit_observed_pot


def _scan(depths, start="2000-01-01"):
    starts = np.datetime64(start, "h") + np.arange(len(depths)).astype("timedelta64[h]")
    return BasinScanResult(SimpleNamespace(basin=SimpleNamespace(fingerprint="fixed-basin")), starts,
        {24: np.asarray(depths)}, np.array([2000]), np.array([False]), np.array([[1000.0]]), None,
        (), (), "observed-fixture", Path("unused"))


def test_fit_uses_only_observed_peaks_and_valid_hour_exposure():
    depths = np.zeros(1000)
    depths[::25] = np.arange(1, 41)
    depths[10:20] = np.nan
    result = fit_observed_pot([_scan(depths)], duration_h=24, target_arrival_rate=20 * 8765.82 / 990)
    assert result["exposure_years"] == pytest.approx(990 / 8765.82)
    assert result["event_count"] == 20
    assert result["threshold_mm"] == 20.5
    np.testing.assert_array_equal(result["peaks_mm"], np.arange(40, 20, -1))
    assert result["arrival_rate"] == pytest.approx(20 / result["exposure_years"])
    assert result["fit_scope"] == "observed-fixed-basin"
    assert result["scale_mm"] > 0


def test_overlap_foreign_basin_incomplete_selection_and_catalog_input_reject():
    scan = _scan(np.arange(1000, dtype=float))
    with pytest.raises(ValueError, match="overlap"):
        fit_observed_pot([scan, scan], duration_h=24, target_arrival_rate=200)
    with pytest.raises(TypeError, match="BasinScanResult"):
        fit_observed_pot([np.arange(1000)], duration_h=24, target_arrival_rate=200)
    with pytest.raises(ValueError, match="peaks|separated"):
        fit_observed_pot([scan], duration_h=24, target_arrival_rate=10000)


def test_the_threshold_fit_is_the_numerics_known_location_maximum_likelihood():
    # Peaks at GPD plotting-position quantiles over a 10 mm base: the Numerics fit at the threshold reaches the
    # SciPy floc=0 maximum to its Nelder-Mead tolerance (relative 1e-8 in the log-likelihood).
    from scipy.stats import genpareto

    n = 60
    depths = np.zeros(25 * (n + 5))
    peaks = 10.0 + genpareto.ppf((np.arange(1, n + 6) - 0.4) / (n + 5.2), 0.15, scale=8.0)
    depths[::25] = np.random.default_rng(3).permutation(peaks)
    result = fit_observed_pot([_scan(depths)], duration_h=24, target_arrival_rate=n * 8765.82 / len(depths))
    excess = result["peaks_mm"] - result["threshold_mm"]
    shape, _, scale = genpareto.fit(excess, floc=0)
    assert result["scale_mm"] == pytest.approx(scale, rel=1e-3)
    assert result["hydrologic_shape"] == pytest.approx(shape, abs=1e-3)
    loglik = np.sum(genpareto.logpdf(excess, result["hydrologic_shape"], scale=result["scale_mm"]))
    assert loglik == pytest.approx(np.sum(genpareto.logpdf(excess, shape, scale=scale)), rel=1e-7)
    assert result["fit_method"] == "RMC.Numerics GeneralizedPareto maximum likelihood, location fixed at the threshold"
