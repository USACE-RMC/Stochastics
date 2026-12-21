"""Regression checks for resampled mass, record exposure and forcing layout."""

import hashlib
import json

import numpy as np
import pytest

from stochastics.study.sst_steps import bootstrap, forcing, kernels, pot_fit, pot_score, pot_series


def test_resamples_read_an_empty_draw_as_nan_and_require_a_finite_tally():
    years = np.array([[1., 1., 2., 0.], [0., 2., 0., 1.], [0., 0., 0., 0.]])
    curves = bootstrap.replicate_survival(years, [[1, 1, 1], [0, 3, 0]])
    np.testing.assert_allclose(curves, [[6 / 7, 3 / 7, 1 / 7], [1., 1 / 3, 1 / 3]])
    assert np.isnan(bootstrap.replicate_survival(years, [[0, 0, 3]])).all()
    with pytest.raises(ValueError, match="whole draw counts"):
        bootstrap.replicate_survival(years, [[0, .5, 3]])
    tally = years[None, :, None, :]
    pooled = tally.sum(axis=1, keepdims=True)
    assert bootstrap.gate_tally(tally, pooled) == 0.
    for bad in [np.nan, np.inf, -1.]:
        corrupt = tally.copy()
        corrupt[0, 0, 0, :2] = [bad, 50.]
        with pytest.raises(RuntimeError, match="finite"):
            bootstrap.gate_tally(corrupt, pooled)
        with pytest.raises(RuntimeError, match="finite"):
            bootstrap.gate_tally(tally, corrupt)
    with pytest.raises(RuntimeError, match="positive"):
        bootstrap.gate_tally(tally * 0., pooled * 0.)


def test_windows_propagate_missing_values_and_short_peak_records_are_refused():
    data = np.array([[1.], [2.], [np.nan], [0.], [1.]])
    for kernel in [kernels.window_sums, kernels.window_sums.py_func]:
        np.testing.assert_array_equal(kernel(data, 2)[:, 0], [3., np.nan, np.nan, np.nan])
    depths = np.zeros((40, 1))
    depths[::4, 0] = np.arange(1, 11)
    with pytest.raises(ValueError, match="15 peaks"):
        pot_series.home_events(depths, 0, 2)


@pytest.mark.parametrize("opening,first,rest", [(True, 10, 1), (False, 10, 1), (True, 0, 1), (True, 0, 0)])
def test_dispersion_uses_every_complete_water_year_in_the_record(monkeypatch, opening, first, rest):
    # Isolate the calendar read from the independent GPD ladder.
    monkeypatch.setattr(pot_fit, "ladder", lambda *args, **kwargs: [])
    monkeypatch.setattr(pot_series, "threshold_path", lambda *args: [])
    counts = [first] + [rest] * 44
    dates = [np.datetime64("1979-04-11")] * int(opening)
    dates.extend(np.datetime64(f"{1980 + i}-01-15") + np.timedelta64(8 * j, "D") for i, n in enumerate(counts) for j in range(n))
    dates.append(np.datetime64("2024-11-01"))
    stream = dict(hist_72=None, sampled=np.array([0]), event_site_72=np.zeros(len(dates), int),
                  event_start_72=(np.array(dates) - np.datetime64(pot_score.FIRST_DAY)).astype(int) * 24,
                  event_depth_72=np.full(len(dates), 5.))
    _, rows = pot_score.threshold_tables(stream, years=pot_score.START_DAYS / 365.25, placements=100)
    if sum(counts):
        assert rows[0][2] == pytest.approx(np.var(counts, ddof=1) / np.mean(counts))
    else:
        assert rows == []


def _record(tmp_path, labels=("A", "B"), **changes):
    ticks = forcing.TICKS_AT_UNIX_EPOCH + np.arange(4, dtype=np.int64) * forcing.TICKS_PER_HOUR
    arrays = dict(values_0=[[1., 4.], [np.nan, 6.], [3., 7.], [8., 9.]],
                  values_1=[[20., 40.], [np.nan, 70.], [40., 60.], [50., 70.]],
                  valid_0=np.ones(4, bool), valid_1=np.ones(4, bool), calendar_ticks=ticks)
    path = tmp_path / "forcing.npz"
    np.savez(path, **{**arrays, **changes})
    names = ["precipitation", "temperature"]
    meta = dict(arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), step_hours=1., time_basis="utc",
                series=names, columns={name: labels for name in names}, fingerprint="synthetic",
                units=dict(precipitation="in", temperature="degF"))
    path = path.with_suffix(".json")
    path.write_text(json.dumps(meta), encoding="utf-8")
    return forcing.load_record(path)


@pytest.mark.parametrize("changes", [dict(labels=["A"]), dict(labels=["A", "A"]),
                                    dict(calendar_ticks=np.arange(2) * forcing.TICKS_PER_HOUR),
                                    dict(calendar_ticks=np.arange(4.) * forcing.TICKS_PER_HOUR),
                                    dict(valid_0=[True]), dict(valid_1=[1, 2, 1, 1]), dict(values_1=np.ones((4, 1)))])
def test_a_matching_digest_does_not_excuse_invalid_layout(tmp_path, changes):
    with pytest.raises(ValueError):
        _record(tmp_path, **changes)


def test_forcing_fills_only_missing_components_and_scales_areas(tmp_path):
    record = _record(tmp_path)
    np.testing.assert_array_equal(record.precipitation[1], [0., 6.])
    np.testing.assert_array_equal(record.temperature[1], [30., 70.])
    np.testing.assert_allclose(record.basin_average(dict(A=1e308, B=1e308)), [2.5, 3., 5., 8.5])
    for a, b in [(2., -1.), (0., 0.), (1., np.inf)]:
        with pytest.raises(ValueError, match="weights"):
            record.basin_average(dict(A=a, B=b))
    masked = _record(tmp_path, valid_0=[1, 0, 1, 1], valid_1=[1, 0, 1, 1])
    np.testing.assert_array_equal(masked.precipitation[1], [0., 0.])
    np.testing.assert_array_equal(masked.temperature[1], [30., 50.])
