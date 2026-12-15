"""stochastics.domain.pipeline: the run's argument checks and its reading of missing values."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("shapely")
pytest.importorskip("pyproj")

from domain import slam_fixture as fixture  # noqa: E402
from stochastics.domain import (  # noqa: E402
    TRANSPOSITION_DOMAIN_FORMAT,
    TRANSPOSITION_DOMAIN_VERSION,
    build_transposition_domains,
    read_watershed,
    write_domain_geojson,
)
from stochastics.exports.rainyday import FILL_VALUE  # noqa: E402

YEARS = fixture.YEARS[:4]


class _Day:
    def __init__(self, rainrate: np.ndarray, latitude: np.ndarray = fixture.LATITUDE) -> None:
        self.latitude = latitude
        self.longitude = fixture.LONGITUDE
        self.rainrate = rainrate


def _days() -> list[np.datetime64]:
    return [day for year in YEARS for day in fixture.days(year)]


def _reader(fill: bool):
    def read(day: np.datetime64) -> _Day:
        year = int(str(day)[:4])
        values = fixture.daily_precipitation(year, int((day - np.datetime64(f"{year}-01-01")) / np.timedelta64(1, "D")))
        if fill:
            values[np.isnan(values)] = np.float32(FILL_VALUE)
        return _Day(values)
    return read


def test_the_archive_fill_value_is_read_as_missing() -> None:
    watershed = read_watershed(fixture.WATERSHED)
    with_nan = build_transposition_domains(_days(), _reader(False), watershed, mode="none", trials=50, seed=11)
    with_fill = build_transposition_domains(_days()[::-1], _reader(True), watershed, mode="none", trials=50, seed=11)
    np.testing.assert_array_equal(with_nan.p_values.total, with_fill.p_values.total)
    np.testing.assert_array_equal(with_nan.bootstrap.values, with_fill.bootstrap.values)
    assert with_nan.similarity == () and with_nan.significance is None
    assert with_nan.filled_days["pp2wap"] == 1 and with_nan.dropped_years == ()


def test_corrected_run_records_its_stream_and_writes_the_identified_geojson(tmp_path) -> None:
    watershed = read_watershed(fixture.WATERSHED)
    run = build_transposition_domains(_days(), _reader(False), watershed, mode="SIG", values=[0.25, 0.05],
                                      trials=200, seed=2**31 + 9)
    assert run.metadata == {"compatibility": "corrected", "mode": "SIG", "composite": "mean", "duration_hours": 24,
                            "bootstrap": {"generator": "PCG64", "master_seed": 9,
                                          "stream": "TranspositionDomain:Bootstrap#1", "seed": 2**31 + 9},
                            "bootstrap_trials": 200, "excluded_bootstrap_trials": 0, "dropped_years": []}
    path = write_domain_geojson(tmp_path / "domain.geojson", run.significance.domains, metadata=run.metadata)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["format"] == TRANSPOSITION_DOMAIN_FORMAT == "stochastics.domain.transposition-domain"
    assert document["format_version"] == TRANSPOSITION_DOMAIN_VERSION == "1.0"
    assert document["metadata"] == run.metadata
    assert [feature["properties"]["GSL"] for feature in document["features"]] == [0.25, 0.05]
    # Corrected AMC forms the window that starts at the first stamp, so a maximum can move there.
    slam = build_transposition_domains(_days(), _reader(False), watershed, mode="none",
                                       compatibility="slam-compatible", trials=20)
    for corrected, compatible in zip(run.annual_maxima, slam.annual_maxima):
        np.testing.assert_array_equal(np.isnan(corrected.depth), np.isnan(compatible.depth))
        moved = ~np.isnan(corrected.depth) & (corrected.depth != compatible.depth)
        assert np.all(corrected.depth[moved] > compatible.depth[moved])
        assert np.all(corrected.window_start[moved] == fixture.stamps(corrected.year)[0])


def test_run_checks_its_arguments() -> None:
    watershed = read_watershed(fixture.WATERSHED)
    read = _reader(False)
    with pytest.raises(ValueError, match="mode"):
        build_transposition_domains(_days(), read, watershed, mode="BOTH", seed=1)
    with pytest.raises(ValueError, match="value"):
        build_transposition_domains(_days(), read, watershed, mode="SIM", seed=1)
    with pytest.raises(ValueError, match="composite"):
        build_transposition_domains(_days(), read, watershed, mode="none", composite="mode", seed=1)
    with pytest.raises(ValueError, match="repeat"):
        build_transposition_domains(_days() + _days()[:1], read, watershed, mode="none", seed=1)
    with pytest.raises(ValueError, match="at least one day"):
        build_transposition_domains([], read, watershed, mode="none", seed=1)
    with pytest.raises(ValueError, match="single string"):
        build_transposition_domains("2001-01-01", read, watershed, mode="none", seed=1)
    with pytest.raises(ValueError, match="seed is required"):
        build_transposition_domains(_days(), read, watershed, mode="none")
    with pytest.raises(ValueError, match="fixed bootstrap seed"):
        build_transposition_domains(_days(), read, watershed, mode="none", seed=1, compatibility="slam-compatible")
    with pytest.raises(ValueError, match="compatibility"):
        build_transposition_domains(_days(), read, watershed, mode="none", seed=1, compatibility="slam")

    def shifted(day: np.datetime64) -> _Day:
        values = read(day)
        return values if day == _days()[0] else _Day(values.rainrate, fixture.LATITUDE + 1.0)

    with pytest.raises(ValueError, match="grid"):
        build_transposition_domains(_days(), shifted, watershed, mode="none", seed=1)


def test_a_slam_compatible_run_refuses_a_record_with_a_missing_day() -> None:
    # SLAM forms its windows over stamp positions, so a missing day would join hours a day apart.
    watershed = read_watershed(fixture.WATERSHED)
    days = [day for day in _days() if day != np.datetime64("2002-01-05")]
    with pytest.raises(ValueError, match="2002-01-04 and 2002-01-06"):
        build_transposition_domains(days, _reader(False), watershed, mode="none", trials=20,
                                    compatibility="slam-compatible")


def test_a_slam_compatible_run_ignores_gaps_outside_the_season() -> None:
    # Only the season's days form windows; a gap before the season is harmless.
    watershed = read_watershed(fixture.WATERSHED)
    days = [day for day in _days() if day != np.datetime64("2002-01-02")]
    run = build_transposition_domains(days, _reader(False), watershed, mode="none", trials=20,
                                      season_start="0103", compatibility="slam-compatible")
    assert run.compatibility == "slam-compatible"


def test_a_zero_cell_rule_other_than_slams_is_recorded_in_the_run_metadata() -> None:
    watershed = read_watershed(fixture.WATERSHED)
    default = build_transposition_domains(_days(), _reader(False), watershed, mode="none", trials=20, seed=4)
    dropped = build_transposition_domains(_days(), _reader(False), watershed, mode="none", trials=20, seed=4,
                                          zero_cells="dropped")
    assert "zero_cells" not in default.metadata and default.zero_cells == "kept-at-anchors"
    assert dropped.metadata == {**default.metadata, "zero_cells": "dropped"}
    with pytest.raises(ValueError, match="zero_cells"):
        build_transposition_domains(_days(), _reader(False), watershed, mode="none", seed=4, zero_cells="kept-all")


def test_season_days_lists_each_years_season_and_refuses_an_empty_or_reversed_one() -> None:
    from stochastics.domain import season_days

    days = season_days(2000, 2001, "0228", "0301")
    assert [str(day) for day in days] == ["2000-02-28", "2000-02-29", "2000-03-01", "2001-02-28", "2001-03-01"]
    assert all(day.dtype == np.dtype("datetime64[D]") for day in days)
    assert len(season_days(2001, 2001, "0101", "1231")) == 365
    for arguments, message in (((2000, 2000, "0301", "0228"), "season_end precedes"),
                               ((2000, 2000, "1301", "1231"), "not a month and day"),
                               ((2000, 2000, "01x1", "1231"), "not a month and day"),
                               ((2001, 2000, "0101", "1231"), "last_year precedes"),
                               ((2001, 2001, "0230", "0231"), "no day of the season")):
        with pytest.raises(ValueError, match=message):
            season_days(*arguments)
