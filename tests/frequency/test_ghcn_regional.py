"""``frequency.ghcn_regional.regional_curve`` on the recorded Blakely GHCN-Daily fixture (no network)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from stochastics.frequency import ghcn_regional
from stochastics.frequency.areal import read_crs84_rings, sampling_cells
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.ghcn_regional import (
    CONTRACT,
    FIXED_INTERVAL_FACTORS,
    STAGES,
    InsufficientGaugesError,
    RegionalInputError,
    RegionalCurve,
    fixed_interval_factor,
    regional_curve,
    watershed_centroid,
)
from stochastics.frequency.regional import annual_maxima_ndays, regional_screening
from stochastics.records import ghcn
from stochastics.records.ghcn import nearest_stations, read_ghcn_daily, read_ghcn_inventory, read_ghcn_stations

HERE = Path(__file__).resolve().parent
BLAKELY = HERE / "assets" / "blakely-watershed-boundary.geojson"
GHCN = HERE / "fixtures" / "ghcn" / "blakely"
FAST = {"realizations": 100, "simulations": 40}
"""Reduced test and bootstrap sizes for the tests that do not need the defaults."""


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail any download: every test replays the recorded fixture."""
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network")
    monkeypatch.setattr(ghcn_regional, "fetch_ghcn_daily", refuse)
    monkeypatch.setattr(ghcn_regional, "fetch_ghcn_metadata", refuse)


@pytest.fixture(scope="module")
def default_run() -> RegionalCurve:
    """The 72-hour regional curve at the defaults (20 gauges, 1,000 realizations, 500 simulations)."""
    return regional_curve(BLAKELY, duration_hours=72.0, cache_dir=GHCN, offline=True)


def _step_by_step(days: int, realizations: int, simulations: int):
    """Run the library steps the facade composes, one by one."""
    cells = sampling_cells(read_crs84_rings(BLAKELY))
    longitude, latitude = watershed_centroid(cells)
    candidates = nearest_stations(read_ghcn_stations(GHCN / "ghcnd-stations.txt"),
                                  read_ghcn_inventory(GHCN / "ghcnd-inventory.txt"), longitude, latitude,
                                  count=60, min_years=20)
    sites, rows = [], []
    for row, identifier in enumerate(candidates.ids):
        if len(sites) == 20:
            break
        maxima = annual_maxima_ndays(read_ghcn_daily(GHCN / "all" / f"{identifier}.dly", elements=("PRCP",),
                                                     units="us"), days=days)
        if maxima.years.size >= 20:
            sites.append(replace(maxima, values=maxima.values * FIXED_INTERVAL_FACTORS[days]))
            rows.append(row)
    used = candidates._take(np.asarray(rows), np.asarray(candidates.distance_m)[rows])
    return regional_screening(sites, watershed=cells, duration_days=days, locations=used, distribution="GEV",
                              simulations=simulations, realizations=realizations, master_seed=12345)


def test_the_facade_equals_the_step_by_step_library_calls_bitwise() -> None:
    # Arrange
    reference = _step_by_step(3, **FAST)

    # Act
    result = regional_curve(BLAKELY, duration_hours=72.0, cache_dir=GHCN, offline=True, **FAST)

    # Assert
    assert json.dumps(result.curve.to_dict(), sort_keys=True) == json.dumps(reference.curve.to_dict(), sort_keys=True)
    assert json.dumps(result.screening.to_dict(), sort_keys=True) == json.dumps(reference.to_dict(), sort_keys=True)


def test_the_default_run_uses_twenty_gauges_and_a_gev_growth_curve(default_run) -> None:
    # Arrange
    record = default_run.record

    # Act
    depths = record["expected_curve"]["depths"]

    # Assert
    assert len(default_run.gages) == 20 and default_run.notices == ()
    assert record["contract"] == CONTRACT and record["duration_days"] == 3 and record["units"] == "in"
    assert default_run.homogeneity["distribution"] == "GEV" and default_run.screening.family == "GeneralizedExtremeValue"
    assert record["bootstrap"]["realizations"] == 1000 and record["bootstrap"]["failed"] == 0
    assert all(np.isfinite([default_run.homogeneity["h1"], default_run.homogeneity["h2"], default_run.homogeneity["h3"]]))
    assert all(later > earlier for earlier, later in zip(depths, depths[1:]))
    assert [g["distance_km"] for g in default_run.gages] == sorted(g["distance_km"] for g in default_run.gages)
    assert all(g["record_years"] >= 20 for g in default_run.gages)
    assert sum(g["weight"] for g in default_run.gages) == pytest.approx(1.0, abs=1e-12)
    json.dumps(record, allow_nan=False)


def test_the_curve_is_the_same_record_type_atlas14_returns(default_run) -> None:
    # Arrange / Act
    restored = FrequencyCurve.from_dict(default_run.curve.to_dict())

    # Assert: a FrequencyCurve with its imported ensemble and estimate.
    assert isinstance(default_run.curve, FrequencyCurve)
    assert default_run.curve.imported_ensemble is not None and default_run.curve.results.mean_curve is not None
    assert default_run.curve.to_dict()["contract"] == "stochastics.frequency.curve"
    assert np.array_equal(restored.results.mean_curve, default_run.curve.results.mean_curve)


def test_the_fixed_interval_factor_scales_the_index_only(default_run) -> None:
    # Arrange
    unadjusted = regional_curve(BLAKELY, duration_hours=72.0, cache_dir=GHCN, offline=True,
                                fixed_interval_adjustment=False, **FAST)
    adjusted = regional_curve(BLAKELY, duration_hours=72.0, cache_dir=GHCN, offline=True, **FAST)

    # Act
    ratio = adjusted.screening.point_index / unadjusted.screening.point_index

    # Assert
    assert ratio == pytest.approx(1.03, rel=1e-12)
    assert adjusted.screening.regional_average[1:] == pytest.approx(unadjusted.screening.regional_average[1:],
                                                                    rel=1e-12)
    assert adjusted.record["fixed_interval"] == {"applied": True, "factor": 1.03,
                                                 "source": "NOAA Atlas 14 Volume 9 (Perica et al., 2013), Table 4.5.1"}


@pytest.mark.parametrize("hours", [6.0, 12.0])
def test_a_sub_daily_duration_becomes_24_hours_with_a_notice(hours) -> None:
    # Arrange
    daily = regional_curve(BLAKELY, duration_hours=24.0, cache_dir=GHCN, offline=True, **FAST)

    # Act
    coerced = regional_curve(BLAKELY, duration_hours=hours, cache_dir=GHCN, offline=True, **FAST)

    # Assert
    assert coerced.record["duration_hours"] == 24.0 and coerced.record["request"]["duration_hours"] == hours
    assert len(coerced.notices) == 1 and "uses 24 hours" in coerced.notices[0]
    assert json.dumps(coerced.curve.to_dict(), sort_keys=True) == json.dumps(daily.curve.to_dict(), sort_keys=True)


def test_too_few_qualifying_gauges_is_refused_with_guidance() -> None:
    # Arrange / Act / Assert: only a handful of the recorded stations span 110 years.
    with pytest.raises(InsufficientGaugesError, match="Widen the search .* Atlas 14 or a user-defined curve"):
        regional_curve(BLAKELY, duration_hours=72.0, cache_dir=GHCN, offline=True, min_years=110, **FAST)


def test_fewer_gauges_than_requested_gives_a_notice() -> None:
    # Arrange / Act: twenty-one stations were recorded and twenty qualify, so a search of twenty finds nineteen.
    result = regional_curve(BLAKELY, duration_hours=72.0, cache_dir=GHCN, offline=True, search_limit=20, **FAST)

    # Assert
    assert len(result.gages) == 19
    assert result.notices and "Only 19 of the 20 requested gauges" in result.notices[0]
    assert any(not entry["used"] for entry in result.record["search"]["searched"])


@pytest.mark.parametrize(("arguments", "error", "message"), [
    ({"duration_hours": 36.0}, RegionalInputError, "duration_hours must be one of"),
    ({"duration_hours": 1.0}, RegionalInputError, "duration_hours must be one of"),
    ({"duration_hours": "72"}, TypeError, "duration_hours must be a number"),
    ({"duration_hours": 72.0, "unit_system": "metric"}, RegionalInputError, "unit_system"),
    ({"duration_hours": 72.0, "count": 4}, RegionalInputError, "count must be at least 5"),
    ({"duration_hours": 72.0, "min_years": 5}, RegionalInputError, "min_years must be at least 10"),
])
def test_arguments_are_checked_before_anything_is_read(tmp_path, arguments, error, message) -> None:
    # Arrange / Act / Assert
    with pytest.raises(error, match=message):
        regional_curve(BLAKELY, cache_dir=tmp_path, offline=True, **arguments)


def test_offline_without_a_cache_names_what_is_missing(tmp_path) -> None:
    # Arrange / Act / Assert
    with pytest.raises(FileNotFoundError, match="station list and inventory are not cached"):
        regional_curve(BLAKELY, duration_hours=72.0, cache_dir=tmp_path, offline=True)


def test_progress_walks_the_stages_in_order() -> None:
    # Arrange
    stages: list[str] = []

    # Act
    regional_curve(BLAKELY, duration_hours=48.0, cache_dir=GHCN, offline=True,
                   progress=lambda stage, completed, total: stages.append(stage), **FAST)

    # Assert
    assert list(dict.fromkeys(stages)) == list(STAGES)


def test_the_files_round_trip(tmp_path) -> None:
    # Arrange
    result = regional_curve(BLAKELY, duration_hours=96.0, cache_dir=GHCN, offline=True, **FAST)

    # Act
    paths = result.to_files(tmp_path)
    gages = json.loads(paths["gages.json"].read_text(encoding="utf-8"))
    curve = FrequencyCurve.from_json(paths["frequency-curve.json"])

    # Assert
    assert (gages["contract"], gages["version"]) == ("stochastics.frequency.regional-gages", "1.0")
    assert gages["gages"] == json.loads(json.dumps(list(result.gages)))
    assert json.loads(paths["regional-curve.json"].read_text(encoding="utf-8"))["duration_hours"] == 96.0
    assert np.array_equal(curve.results.mean_curve, result.curve.results.mean_curve)


def test_fixed_interval_factor_and_centroid_guards() -> None:
    # Arrange / Act / Assert
    assert [fixed_interval_factor(d) for d in (1, 2, 3, 4)] == [1.12, 1.04, 1.03, 1.02]
    with pytest.raises(ValueError, match="days must be one of"):
        fixed_interval_factor(5)
    with pytest.raises(TypeError, match="SamplingCells"):
        watershed_centroid([(0.0, 0.0)])


def test_the_recorded_fixture_is_the_ghcn_daily_format() -> None:
    # Arrange / Act
    stations = ghcn.read_ghcn_stations(GHCN / "ghcnd-stations.txt")
    provenance = json.loads((GHCN / "provenance.json").read_text(encoding="utf-8"))

    # Assert
    assert len(stations) >= 21 and len(provenance["searched"]) == 21
    assert sorted(path.stem for path in (GHCN / "all").glob("*.dly")) == sorted(provenance["searched"])


def test_an_unreadable_boundary_is_a_typed_input_error(tmp_path) -> None:
    # Arrange: a point is no watershed
    boundary = tmp_path / "point.geojson"
    boundary.write_text(json.dumps({"type": "Point", "coordinates": [-84.9, 31.4]}), encoding="utf-8")

    # Act / Assert
    with pytest.raises(RegionalInputError, match="boundary"):
        regional_curve(boundary, duration_hours=72.0, cache_dir=GHCN, offline=True, **FAST)
    assert issubclass(RegionalInputError, ValueError) and issubclass(InsufficientGaugesError, ValueError)
