"""Behavioral tests of the Layer 1 analyzer facade on a synthetic point catalog.

The objects are the ``stochastics`` catalog and masks and the facade is ``stochastics.transposition.analyzer``
(the ``create_analyzer`` / ``run_analyzer`` / ``compute_diagnostics`` / ``calibrate_arrival_rate`` surface). The
record of a calibration is a JSON dictionary.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.geometry import Polygon, rasterize
from stochastics.transposition import analyzer as analyzer_mod
from stochastics.transposition.rate import CALIBRATION_CONTRACT


@pytest.fixture(scope="module")
def point_world():
    """A four-storm single-cell catalog with its one-cell watershed/domain masks."""
    grid = make_grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")
    depths = [1.0, 2.0, 3.0, 4.0]
    storms = [
        make_storm(np.full((1, 1, 1), depth, dtype=np.float32), 0, 0, 1.0, datetime(2000 + i, 1, 1), 0, 0, depth, 40.0)
        for i, depth in enumerate(depths)
    ]
    cat = make_catalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    polygon = Polygon.from_arrays(np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0]))
    mask = rasterize(polygon, grid)
    return cat, mask


def _make(point_world, **kwargs):
    """Create a small bound analyzer over the point world."""
    cat, mask = point_world
    settings = dict(basin_hit_probability=0.2, events_per_stratum=2000,
                    synthetic_years=3000, min_annual_aep=1e-3, max_annual_aep=0.4,
                    aep_grid_nodes=40, seed=20260911)
    settings.update(kwargs)
    return analyzer_mod.create_analyzer(cat, mask, mask, **settings)


def test_run_produces_capped_monotone_reads(point_world):
    """Both reads come back on the grid, monotone and capped at the ceiling."""
    result = analyzer_mod.run_analyzer(_make(point_world))
    grid = result["annual_aep_grid"]
    assert grid.shape == (40,)
    assert np.all(np.diff(grid) > 0)

    per_storm = result["per_storm_depths"]
    ams = result["ams_depths"]
    assert per_storm.shape == ams.shape == (40,)
    assert np.all(np.diff(per_storm) <= 1e-12)
    assert np.all(np.diff(ams) <= 1e-12)

    diagnostics = result["diagnostics"]
    assert result["max_annual_maximum"] <= diagnostics["c_geom"]
    assert np.all(result["sorted_annual_maxima"][:-1] <= result["sorted_annual_maxima"][1:])
    assert result["basin_rate"] == pytest.approx(0.2 * 2.0, abs=0.0)
    assert diagnostics["p_hit_geometric"] == pytest.approx(1.0)
    assert diagnostics["storm_count"] == 4
    assert np.isnan(diagnostics["flat_tail_onset_aep"]) or 0.0 < diagnostics["flat_tail_onset_aep"] <= 0.4


def test_runs_are_deterministic(point_world):
    """Two runs of identically configured analyzers are bit-identical."""
    first = analyzer_mod.run_analyzer(_make(point_world))
    second = analyzer_mod.run_analyzer(_make(point_world))
    np.testing.assert_array_equal(first["per_storm_depths"], second["per_storm_depths"])
    np.testing.assert_array_equal(first["ams_depths"], second["ams_depths"])
    np.testing.assert_array_equal(first["sorted_annual_maxima"], second["sorted_annual_maxima"])


def test_geometry_only_diagnostics_match_run(point_world):
    """The on-demand diagnostics agree with the run-attached table."""
    bound = _make(point_world)
    standalone = analyzer_mod.compute_diagnostics(bound)
    attached = analyzer_mod.run_analyzer(bound)["diagnostics"]
    assert standalone["c_geom"] == attached["c_geom"]
    assert standalone["t_cap_point"] == attached["t_cap_point"]
    assert np.isnan(standalone["flat_tail_onset_aep"])
    np.testing.assert_array_equal(standalone["per_storm_best_depths"],
                                  attached["per_storm_best_depths"])


def test_calibration_freezes_artifact(point_world):
    """The calibration back-solves feasible anchors and freezes a serializable artifact."""
    bound = _make(point_world, basin_hit_probability=1.0)
    calibration, summary = analyzer_mod.calibrate_arrival_rate(
        bound, np.array([5.0, 10.0]), np.array([2.5, 3.5]), method="MonteCarlo",
        simulated_hits=20000, verification_years=1000, seed=7)

    assert summary["lambda_hat"] > 0.0
    assert summary["anchor_feasible"].all()
    expected = -np.log1p(-1.0 / summary["anchor_return_periods"]) / summary["anchor_severities"]
    np.testing.assert_allclose(summary["anchor_rates"], expected, rtol=1e-14)
    assert summary["verification_residuals"].shape == (2,)
    assert summary["record"]["contract"] == CALIBRATION_CONTRACT

    applied = calibration.apply_to(bound.catalog)
    assert float(applied.arrival_rate) == pytest.approx(summary["lambda_hat"], abs=0.0)


def test_exact_calibration_exports_context_and_atom_convention(point_world):
    bound = _make(point_world, basin_hit_probability=1.0)
    _, summary = analyzer_mod.calibrate_arrival_rate(
        bound, [10.0], [3.0], method="ExactEnumeration", exceedance_convention="Inclusive",
        critical_duration_hours=1.0, depth_units="mm", anchor_source_identity="observed:hourly:strict")
    assert summary["method"] == "ExactEnumeration"
    assert summary["exceedance_convention"] == "Inclusive"
    assert summary["evaluated_pair_count"] == 4
    assert summary["anchor_severities"].tolist() == [.5]
    assert summary["anchor_relative_standard_errors"].tolist() == [0]
    assert abs(summary["anchor_aep_residuals"][0]) < 1e-15
    assert len(summary["context_fingerprint"]) == 64
