"""Tests for the frequency view documents the Studio draws."""
from statistics import NormalDist

import numpy as np
import pytest

from stochastics.frequency.views import (display_grid, ensemble_parameters, ensemble_quantiles, format_aep,
                                           format_return_period, gev_quantiles, plot_spec, tabular_results)


def test_the_display_grid_matches_the_prototype(blakely_curve):
    """204 nodes from 0.995 to 1E-8 including every ladder and published AEP."""
    grid = display_grid(blakely_curve.record["ddf_row"]["aeps"])
    assert len(grid) == 204
    assert grid[0] == pytest.approx(0.995) and grid[-1] == pytest.approx(1e-8)
    assert all(a > b for a, b in zip(grid, grid[1:]))
    for aep in blakely_curve.record["ddf_row"]["aeps"]:
        assert any(abs(g - aep) <= aep * 1e-8 for g in grid)


def test_the_labels_match_the_prototype():
    """The implementations of fmtAep and fmtT give the prototype's own examples."""
    assert [format_aep(a) for a in (0.5, 0.04, 0.001, 0.0631, 1e-4, 6.31e-4, 1e-8)] == \
        ["0.5", "0.04", "0.001", "0.0631", "1E-4", "6.31E-4", "1E-8"]
    assert [format_return_period(a) for a in (0.99, 0.9, 0.5, 0.2, 0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-8)] == \
        ["1.01", "1.11", "2", "5", "10", "100", "1,000", "10,000", "10⁵", "10⁸"]


def test_the_quantiles_match_the_gev_twin(blakely_curve):
    """The exprel form reproduces the GEV distribution's quantile (the sampled form) on stored sets at 1e-12."""
    from pynumerics.distributions import GeneralizedExtremeValue

    parameters = ensemble_parameters(blakely_curve.curve)[:100]
    for aep in (0.5, 0.01, 1e-8):
        mine = gev_quantiles(parameters, aep)
        twin = [GeneralizedExtremeValue(*row).inverse_cdf(1.0 - aep) for row in parameters.tolist()]
        np.testing.assert_allclose(mine, twin, rtol=1e-12)


def test_the_quantiles_are_the_numerics_inverse_cdf_bit_for_bit(blakely_curve):
    """One ParameterSetQuantiles call returns each set's GEV InverseCDF(1 - AEP) exactly; invalid sets give NaN."""
    from pynumerics.distributions import GeneralizedExtremeValue

    parameters = ensemble_parameters(blakely_curve.curve)[:200]
    for aep in (0.999, 0.5, 0.01, 1e-8):
        twin = [GeneralizedExtremeValue(*row).inverse_cdf(1.0 - aep) for row in parameters.tolist()]
        assert gev_quantiles(parameters, aep).tolist() == twin
    mixed = np.array([[4.0, 1.0, -0.1], [4.0, -1.0, 0.0], [4.0, 1.0, 0.0]])
    values = gev_quantiles(mixed, 0.01)
    assert np.isnan(values[1]) and values[2] == GeneralizedExtremeValue(4.0, 1.0, 0.0).inverse_cdf(0.99)
    assert gev_quantiles(np.empty((0, 3)), 0.01).shape == (0,)


def test_the_ensemble_is_the_curves_stored_ensemble(blakely_curve):
    """ensemble_parameters returns the stored ensemble's rows; a curve without one returns no rows."""
    from stochastics.frequency.curve import FrequencyCurve

    stored = blakely_curve.curve.stored_ensemble
    parameters = ensemble_parameters(blakely_curve.curve)
    assert parameters.shape == (stored.size, 3)
    assert parameters.tobytes() == np.asarray(stored.values, dtype=np.float64).tobytes()
    assert ensemble_parameters(FrequencyCurve()).shape == (0, 3)


def test_every_trace_and_shape_carries_a_role_and_every_trace_a_layer(blakely_curve):
    """Roles drive styling and layers drive the legend; the Studio refuses an unroled trace."""
    spec = plot_spec(blakely_curve)
    roles = {t["meta"]["role"] for t in spec["data"]}
    assert roles == {"a14_mean", "a14_lower", "a14_upper", "a14_whiskers", "fit", "ci_band", "mean", "arf_preview"}
    layers = {t["meta"]["role"]: t["meta"]["layer"] for t in spec["data"]}
    assert layers == {"ci_band": "band", "arf_preview": "arf", "mean": "mean", "fit": "fit", "a14_lower": "a14b",
                      "a14_upper": "a14b", "a14_whiskers": "a14b", "a14_mean": "a14"}
    series = spec["meta"]["series"]
    assert len(series["aeps"]) == len(series["z"]) == len(series["mode"]) == len(series["mean"]) == 204
    assert spec["meta"]["a14"]["anchor_index"] == 8 and spec["meta"]["units"] == "in"
    assert {s["meta"]["role"] for s in spec["layout"]["shapes"]} == {"published_limit", "extrapolated_zone"}
    assert all(t["type"] == "scatter" for t in spec["data"])
    assert not any("color" in str(t.get("line", {})) for t in spec["data"])


def test_x_is_the_standard_normal_variate_of_non_exceedance(blakely_curve):
    """Traces are drawn against z = Φ⁻¹(1 − AEP); ticks carry AEP and 1-in-T labels."""
    spec = plot_spec(blakely_curve)
    fit = next(t for t in spec["data"] if t["meta"]["role"] == "fit" and t["meta"]["segment"] == "published")
    aeps = fit["meta"]["aeps"]
    assert fit["x"][0] == pytest.approx(NormalDist().inv_cdf(1 - aeps[0]), abs=1e-12)
    ticks = spec["meta"]["ticks"]["full"]
    assert [t["label"] for t in ticks][:3] == ["0.99", "0.9", "0.5"]
    assert ticks[-1]["label"] == "1E-8" and ticks[-1]["return_period"] == "10⁸"


def test_the_fit_is_split_at_the_published_limit_and_meets_there(blakely_curve):
    """The solid published segment and the dashed extrapolation share the 1/1,000 node."""
    spec = plot_spec(blakely_curve)
    segments = {t["meta"]["segment"]: t for t in spec["data"] if t["meta"]["role"] == "fit"}
    assert segments["published"]["meta"]["aeps"][-1] == pytest.approx(0.001)
    assert segments["extrapolated"]["meta"]["aeps"][0] == pytest.approx(0.001)
    assert segments["extrapolated"]["line"]["dash"] == "7px,5px"
    assert "dash" not in segments["published"]["line"]


def test_the_comparison_rows_match_atlas14_at_the_anchor(blakely_curve):
    """At the anchor the fitted and published 90% widths agree (the record-length solve)."""
    table = tabular_results(blakely_curve)
    anchor = next(r for r in table["comparison"] if r["anchor"])
    assert anchor["aep"] == pytest.approx(0.001)
    assert anchor["fitted_width"] == pytest.approx(anchor["atlas14_width"], rel=1e-3)
    assert len(table["rows"]) == 39 and [r["aep"] for r in table["tail"]] == [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    assert set(table["parameter_summary"]) == {"location", "scale", "shape"}
    assert table["parameter_preview"][0][0] == 1 and len(table["parameter_preview"]) == 100


def test_the_quantile_spread_uses_type_7_percentiles(blakely_curve):
    """ensemble_quantiles is numpy's default (Type 7) percentile of the per-set quantiles."""
    parameters = ensemble_parameters(blakely_curve.curve)
    spread = ensemble_quantiles(blakely_curve.curve, [0.01], (0.05, 0.95), parameters=parameters)
    expected = np.percentile(gev_quantiles(parameters, 0.01), [5.0, 95.0])
    assert spread[0].tolist() == expected.tolist()


def test_the_quantile_spread_at_many_aeps_is_the_per_aep_spread_bitwise(blakely_curve):
    """One ParameterSetQuantiles call for every AEP gives the per-AEP gev_quantiles spread bit for bit."""
    parameters = ensemble_parameters(blakely_curve.curve)
    aeps = [0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.002, 1e-3, 1e-4, 1e-6, 1e-8]
    spread = ensemble_quantiles(blakely_curve.curve, aeps, (0.05, 0.5, 0.95), parameters=parameters)
    expected = np.array([np.percentile(gev_quantiles(parameters, a), [5.0, 50.0, 95.0]) for a in aeps])
    assert spread.view(np.int64).tolist() == expected.view(np.int64).tolist()
    assert ensemble_quantiles(blakely_curve.curve, [], (0.05, 0.95), parameters=parameters).shape == (0,)


def test_the_median_aep_sits_at_positive_zero():
    """z at AEP 0.5 is written 0.0, not -0.0."""
    import math

    from stochastics.frequency.views import _z

    assert math.copysign(1.0, _z(0.5)) == 1.0


def test_the_normal_transforms_keep_their_recorded_bits(blakely_curve):
    """The display grid and its z values (``Normal.StandardZ`` and ``StandardCDF``) keep the recorded bits.

    The values were recorded from the standard library's ``NormalDist`` (the same AS241 algorithm), which these
    transforms replaced bit for bit. The z values go through the C runtime's ``log``, so they are pinned where
    they were recorded (Windows); the grid, rounded to eight significant digits, is pinned everywhere.
    """
    import hashlib

    from blakely_pins import ON_EXPORT_PLATFORM
    from stochastics.frequency.views import _z

    grid_sha256 = "9fc289270f161607471e468eb02ca21a50208ebfcf5dc030c34200452bb8c033"
    z_sha256 = "528a0279aa48c3f853d2092a7173ec14b3de2d1a94264082fd8c5c1c162003fb"
    grid = np.asarray(display_grid(blakely_curve.record["ddf_row"]["aeps"]))
    assert hashlib.sha256(grid.tobytes()).hexdigest() == grid_sha256
    z = _z(grid)
    assert [_z(float(a)) for a in grid] == z.tolist()
    if ON_EXPORT_PLATFORM:
        assert hashlib.sha256(z.tobytes()).hexdigest() == z_sha256
