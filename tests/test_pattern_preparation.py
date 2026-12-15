"""Unit tests of ``stochastics.pattern_preparation``: the raw-to-prepared storm-pattern twin.

These tests pin the contract: the refusals, the interval rules, the alignment origins, the month pools,
the conversion to ``PreparedStormPatterns``, and the Section 24 conversion.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from contracts import _fixtures as fx

from stochastics.contracts import PatternsArchive
from stochastics.identity import dotnet_ticks
from stochastics.pattern_preparation import (
    DepthSeries,
    PatternEntry,
    accumulate_depths,
    month_pools,
    patterns_archive_from_templates,
    prepare_storm_patterns,
)
from stochastics.recipe import ForcingUnitTable
from stochastics.transposition.templates import PatternTemplate, PatternTemplates

HOUR = 36_000_000_000
"""Ticks per hour."""

INTERVAL_HOURS = {"OneMinute": 1.0 / 60.0, "FiveMinute": 5.0 / 60.0, "FifteenMinute": 15.0 / 60.0,
                  "ThirtyMinute": 30.0 / 60.0, "OneHour": 1.0, "SixHour": 6.0, "TwelveHour": 12.0, "OneDay": 24.0,
                  "SevenDay": 168.0}
"""The interval in hours of each supported step (NaN for any other interval)."""


def hourly(values: list[float], start: int = 0) -> DepthSeries:
    """An hourly series from a tick start."""
    return DepthSeries.regular(start, 1.0, values)


def xml_ticks(text: str) -> int:
    """The ticks of a round-trip date text (seven fractional digits)."""
    whole, _, fraction = text.partition(".")
    return dotnet_ticks(datetime.strptime(whole, "%Y-%m-%dT%H:%M:%S")) + int(fraction or "0")


def xml_series(element: ElementTree.Element) -> DepthSeries:
    """A serialized time series as a depth series."""
    ordinates = element.findall("SeriesOrdinate")
    return DepthSeries([xml_ticks(o.get("Index")) for o in ordinates], [float(o.get("Value")) for o in ordinates],
                       INTERVAL_HOURS.get(element.get("TimeInterval"), math.nan))


def xml_pattern_set(configuration: str) -> tuple[list[PatternEntry], dict[str, DepthSeries]]:
    """The entries and base records of the storm pattern set in a serialized driver configuration."""
    root = ElementTree.fromstring(configuration)
    (pattern_set,) = root.iter("StormPatternSet")
    entries = []
    for element in pattern_set.findall("StormPatternEntry"):
        months = element.get("EligibleMonths")
        flags = (tuple(str(m) in months.split(";") for m in range(1, 13)) if months else (True,) * 12)
        series = {s.get("SubBasin"): xml_series(s.find("TimeSeries")) for s in element.findall("SubBasinSeries")}
        window = None
        if element.get("WindowStart") is not None:
            window = (xml_ticks(element.get("WindowStart")), xml_ticks(element.get("WindowEnd")))
        entries.append(PatternEntry(element.get("Name", ""), series=series or None, window=window,
                                    weight=float(element.get("Weight", "1")), eligible_months=flags))
    records = {r.get("SubBasin"): xml_series(r.find("TimeSeries")) for r in pattern_set.findall("BaseRecord")}
    return entries, records


class TestDepthSeries:
    def test_regular_series_add_the_exact_step_ticks(self) -> None:
        # Arrange / Act
        series = DepthSeries.regular(5, 5.0 / 60.0, [1.0, 2.0, 3.0])

        # Assert
        assert series.index_ticks.tolist() == [5, 3_000_000_005, 6_000_000_005]
        assert series.declared_interval_hours == 5.0 / 60.0
        assert not series.values.flags.writeable

    def test_an_unsupported_step_is_refused(self) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValueError, match="supported regular interval"):
            DepthSeries.regular(0, 2.0, [1.0])

    @pytest.mark.parametrize(("ticks", "values", "declared"), [
        ([0, 1], [1.0], math.nan), ([[0]], [[1.0]], math.nan), ([0], [1.0], 0.0), ([0], [1.0], math.inf)])
    def test_malformed_series_are_refused(self, ticks, values, declared) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValueError):
            DepthSeries(ticks, values, declared)

    def test_intervals_follow_the_previous_sample_and_the_first_repeats_the_next_spacing(self) -> None:
        # Arrange
        series = DepthSeries([0, HOUR, 3 * HOUR], [1.0, 1.0, 1.0])

        # Act / Assert
        assert [series.interval_hours(i) for i in range(3)] == [1.0, 1.0, 2.0]

    @pytest.mark.parametrize(("declared", "expected"), [(math.nan, 1.0), (6.0, 6.0)])
    def test_a_single_sample_covers_its_declared_interval_or_one_hour(self, declared, expected) -> None:
        # Arrange / Act / Assert
        assert DepthSeries([0], [1.0], declared).interval_hours(0) == expected


def previous_frame(series: DepthSeries, start: int, n: int, dt: float) -> list[float]:
    """A period-beginning resampling, the frame before the period-ending one: a sample stamped
    ``s`` covered ``[s, s + h)`` and step ``k`` covered ``[k dt, (k + 1) dt)``; only for regular series, whose
    previous and next spacings agree. An aligned sample (its interval and its offset from the start whole steps, in
    ticks) adds its value itself to its step, as the period-ending frame does."""
    result = [0.0] * n
    step_ticks = round(dt * HOUR)
    for i, value in enumerate(series.values.tolist()):
        if math.isnan(value) or value == 0.0:
            continue
        offset = int(series.index_ticks[i]) - start
        if series.interval_ticks(i) == step_ticks and offset % step_ticks == 0:
            if 0 <= offset // step_ticks < n:
                result[offset // step_ticks] += value
            continue
        a = float(int(series.index_ticks[i]) - start) / float(HOUR)
        h = series.interval_hours(i)
        b = a + h
        if b <= 0.0 or a >= n * dt or h <= 0.0:
            continue
        for k in range(max(math.floor(a / dt), 0), min(math.ceil(b / dt), n)):
            o = min(b, k * dt + dt) - max(a, k * dt)
            if o > 0.0:
                result[k] += value * o / h
    return result


class TestAccumulateDepths:
    def test_step_zero_is_dry_and_step_k_is_the_period_ending_at_k_steps(self) -> None:
        # Arrange: hourly depths stamped at the end of their hour, 1 h through 12 h, onto a 6 h grid.
        series = DepthSeries.regular(HOUR, 1.0, [1.0] * 12)

        # Act / Assert: (0, 6 h] is step 1 and (6 h, 12 h] step 2; step 0, the start instant, holds nothing.
        assert accumulate_depths(series, 0, 3, 6.0).tolist() == [0.0, 6.0, 6.0]

    def test_a_sample_stamped_at_or_before_the_start_is_pre_run_rain(self) -> None:
        # Arrange
        series = DepthSeries.regular(-HOUR, 1.0, [7.0, 5.0, 1.0, 2.0])

        # Act / Assert
        assert accumulate_depths(series, 0, 3, 1.0).tolist() == [0.0, 1.0, 2.0]

    def test_the_arithmetic_places_a_finer_shifted_series(self) -> None:
        # Arrange: half-hour depths stamped at 20, 50 and 80 minutes onto a 0.75 h grid: a = (s - start) + (dt - h).
        series = DepthSeries.regular(HOUR // 3, 0.5, [1.0, 2.0, 4.0])
        expected = [0.0, 0.0, 0.0]
        for value, tick in zip([1.0, 2.0, 4.0], series.index_ticks.tolist(), strict=True):
            start = float(tick) / float(HOUR) + (0.75 - 0.5)
            end = start + 0.5
            for k in range(max(math.floor(start / 0.75), 1), min(math.ceil(end / 0.75), 3)):
                overlap = min(end, k * 0.75 + 0.75) - max(start, k * 0.75)
                if overlap > 0.0:
                    expected[k] += value * overlap / 0.5

        # Act
        depths = accumulate_depths(series, 0, 3, 0.75)

        # Assert
        assert depths.tolist() == expected and depths[0] == 0.0 and expected[1] > 0.0

    @pytest.mark.parametrize(("step", "seed"), [(1.0, 1), (0.25, 2), (6.0, 3), (5.0 / 60.0, 4)])
    def test_equal_resolution_matches_the_previous_frame_bit_for_bit_apart_from_step_zero(self, step, seed) -> None:
        # Arrange
        rng = np.random.default_rng(seed)
        values = np.round(rng.uniform(0.0, 2.0, 40), 3)
        values[rng.uniform(size=40) < 0.2] = 0.0
        start = dotnet_ticks(datetime(2001, 3, 15))
        series = DepthSeries.regular(start - 2 * round(step * HOUR), step, values.tolist())

        # Act
        depths = accumulate_depths(series, start, 30, step)

        # Assert
        expected = previous_frame(series, start, 30, step)
        expected[0] = 0.0
        assert depths.tobytes() == np.array(expected).tobytes()

    @pytest.mark.parametrize("minutes", [5, 10, 15, 20, 30, 60, 120, 180, 360, 720, 1440])
    def test_aligned_record_passes_its_values_through(self, minutes) -> None:
        # Arrange: v * h / h is not v at 6 to 24 h (0.05 at 6 h, 0.4 at 24 h), and at 5, 10 and 20 min the float overlap
        # splits or loses depth; an aligned record, decided in ticks, keeps every value.
        hours = minutes / 60.0
        values = [(i % 300 + 1) / 100.0 for i in range(1, 20000)]
        step_ticks = minutes * 60 * 10_000_000
        series = DepthSeries(np.arange(1, len(values) + 1, dtype=np.int64) * step_ticks, np.array(values))

        # Act
        depths = accumulate_depths(series, 0, len(values) + 1, hours)

        # Assert
        assert depths[0] == 0.0 and depths[1:].tolist() == values

    def test_misaligned_record_keeps_the_prorated_split(self) -> None:
        # Arrange: hourly depths stamped half an hour off the hourly grid.
        series = DepthSeries.regular(HOUR + HOUR // 2, 1.0, [0.4, 0.2])

        # Act
        depths = accumulate_depths(series, 0, 4, 1.0)

        # Assert: each value is halved between its two steps, as before.
        assert depths.tolist() == [0.0, 0.4 * 0.5 / 1.0, 0.4 * 0.5 / 1.0 + 0.2 * 0.5 / 1.0, 0.2 * 0.5 / 1.0]

    def test_total_depth_inside_the_window_is_conserved(self) -> None:
        # Arrange
        series = DepthSeries.regular(HOUR // 3, 0.25, [0.1, 0.4, 0.0, 0.7, 0.2])

        # Act
        depths = accumulate_depths(series, 0, 6, 0.75)

        # Assert
        assert math.isclose(depths.sum(), 1.4, rel_tol=1e-15)

    def test_missing_values_and_samples_outside_the_window_contribute_nothing(self) -> None:
        # Arrange
        series = DepthSeries([-2 * HOUR, 0, HOUR, 2 * HOUR, 3 * HOUR], [5.0, 5.0, math.nan, 1.0, 5.0])

        # Act / Assert
        assert accumulate_depths(series, 0, 3, 1.0).tolist() == [0.0, 0.0, 1.0]

    def test_no_series_and_an_empty_series_give_zeros(self) -> None:
        # Arrange / Act / Assert
        assert accumulate_depths(None, 0, 3, 1.0).tolist() == [0.0] * 3
        assert accumulate_depths(DepthSeries([], []), 0, 2, 1.0).tolist() == [0.0] * 2

    def test_a_negative_step_count_is_refused(self) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValueError, match="step_count"):
            accumulate_depths(None, 0, -1, 1.0)


class TestPatternEntry:
    @pytest.mark.parametrize("changes", [
        dict(series=None, window=None), dict(window=(0, HOUR)), dict(series={}),
        dict(series={"A": DepthSeries([], [])}), dict(series={"A": hourly([-1.0])}),
        dict(series={"A": hourly([math.nan])}), dict(weight=-1.0), dict(weight=math.inf),
        dict(eligible_months=(False,) * 12), dict(eligible_months=(True,) * 11)])
    def test_invalid_entries_are_refused(self, changes) -> None:
        # Arrange
        fields = dict(series={"A": hourly([1.0])}, window=None, weight=1.0, eligible_months=(True,) * 12)
        fields.update(changes)

        # Act / Assert
        with pytest.raises(ValueError):
            PatternEntry("e", **fields)

    def test_a_window_must_end_after_it_starts(self) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValueError, match="end after"):
            PatternEntry("w", window=(HOUR, HOUR))


class TestMonthPools:
    def test_zero_weights_and_ineligible_entries_leave_the_pool(self) -> None:
        # Arrange
        months = [[True] * 12, [True] * 12, [m == 0 for m in range(12)]]

        # Act
        pools = month_pools([1.0, 0.0, 3.0], months)

        # Assert
        assert pools[0][0].tolist() == [0, 2] and pools[0][1].tolist() == [0.25, 1.0]
        assert pools[1][0].tolist() == [0] and pools[1][1].tolist() == [1.0]

    def test_the_last_bound_is_exactly_one(self) -> None:
        # Arrange / Act
        _, cumulative = month_pools([0.1, 0.2, 0.3], [[True] * 12] * 3)[0]

        # Assert
        assert cumulative[-1] == 1.0
        assert cumulative[1] == 0.1 / 0.6000000000000001 + 0.2 / 0.6000000000000001

    def test_mismatched_lengths_are_refused(self) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValueError):
            month_pools([1.0], [[True] * 12, [True] * 12])


class TestPrepareStormPatterns:
    def test_direct_entries_put_the_earliest_first_interval_at_index_one(self) -> None:
        # Arrange
        entry = PatternEntry("e", series={"A": hourly([1.0], start=2 * HOUR), "B": hourly([1.0], start=HOUR)})

        # Act
        prepared = prepare_storm_patterns([entry], [("A", 1.0), ("B", 1.0)], time_step_hours=1.0,
                                          window_steps=3, critical_duration_hours=1.0)

        # Assert: the origin is B's first stamp less its interval; index 0 is the dry start instant.
        assert prepared.values[0].tolist() == [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
        assert prepared.peak_depths.tolist() == [0.5] and prepared.peak_start_steps.tolist() == [1]

    def test_window_entries_align_at_the_window_start(self) -> None:
        # Arrange
        record = hourly([1.0, 2.0, 3.0, 4.0])
        entry = PatternEntry("w", window=(HOUR // 2, 2 * HOUR))

        # Act
        prepared = prepare_storm_patterns([entry], [("A", 1.0)], time_step_hours=0.5, window_steps=4,
                                          critical_duration_hours=0.5, base_records={"A": record})

        # Assert: the samples stamped 1 h and 2 h cover (0, 1 h] and (1 h, 2 h]; the half hour before the 0.5 h
        # start is dropped.
        assert prepared.values[0, 0].tolist() == [0.0, 1.0, 1.5, 1.5]

    def test_a_window_covers_its_start_exclusive_and_its_end_inclusive(self) -> None:
        # Arrange
        record = hourly([1.0, 2.0, 3.0, 4.0])
        entry = PatternEntry("w", window=(HOUR, 3 * HOUR))

        # Act
        prepared = prepare_storm_patterns([entry], [("A", 1.0)], time_step_hours=1.0, window_steps=3,
                                          critical_duration_hours=1.0, base_records={"A": record})

        # Assert: the sample stamped at the window start is rain before the window.
        assert prepared.values[0, 0].tolist() == [0.0, 3.0, 4.0]
        assert prepared.peak_start_steps.tolist() == [2]

    def test_the_peak_window_is_searched_over_the_intervals_after_the_start_instant(self) -> None:
        # Arrange: a three-hour burst and a six-hour critical duration; the windows at 0 and 1 hold the same depth.
        entry = PatternEntry("burst", series={"A": hourly([0.5, 1.0, 0.5])})

        # Act
        prepared = prepare_storm_patterns([entry], [("A", 1.0)], time_step_hours=1.0, window_steps=24,
                                          critical_duration_hours=6.0)

        # Assert
        assert prepared.values[0, 0].tolist()[:5] == [0.0, 0.5, 1.0, 0.5, 0.0]
        assert prepared.peak_depths.tolist() == [2.0] and prepared.peak_start_steps.tolist() == [1]

    def test_the_basin_average_is_area_weighted_in_declared_order(self) -> None:
        # Arrange
        entry = PatternEntry("e", series={"A": hourly([2.0, 0.0]), "B": hourly([0.0, 4.0])})

        # Act
        prepared = prepare_storm_patterns([entry], [("A", 3.0), ("B", 1.0)], time_step_hours=1.0,
                                          window_steps=3, critical_duration_hours=1.0)

        # Assert
        assert prepared.area_fractions.tolist() == [0.75, 0.25]
        assert prepared.peak_depths.tolist() == [1.5] and prepared.peak_start_steps.tolist() == [1]

    def test_sampling_reads_the_month_pool(self) -> None:
        # Arrange
        entries = [PatternEntry("a", series={"A": hourly([1.0])}, weight=1.0),
                   PatternEntry("b", series={"A": hourly([1.0])}, weight=3.0,
                                eligible_months=tuple(m < 6 for m in range(12)))]
        prepared = prepare_storm_patterns(entries, [("A", 1.0)], time_step_hours=1.0, window_steps=2,
                                          critical_duration_hours=1.0)

        # Act / Assert
        assert [prepared.sample_index(1, u) for u in (0.0, 0.2499, 0.25, 0.9999)] == [0, 0, 1, 1]
        assert prepared.sample_index(7, 0.9) == 0
        with pytest.raises(ValueError, match="month"):
            prepared.sample_index(13, 0.5)

    @pytest.mark.parametrize(("arguments", "match"), [
        (dict(time_step_hours=0.0), "time step"), (dict(window_steps=0), "event window"),
        (dict(critical_duration_hours=1.5), "integral multiple"),
        (dict(critical_duration_hours=2.0), "event window's intervals"), (dict(window_steps=1), "event window's"),
        (dict(sub_basins=[]), "sub-basin"), (dict(sub_basins=[("A", 0.0)]), "positive drainage"),
        (dict(sub_basins=[("B", 1.0)]), "does not cover"), (dict(entries=[]), "at least one"),
        (dict(entries=[PatternEntry("z", series={"A": hourly([1.0, 1.0])}, weight=0.0)]), "positive sum"),
        (dict(entries=[PatternEntry("d", series={"A": hourly([0.0, 0.0])})]), "zero peak"),
        (dict(entries=[PatternEntry("w", window=(0, HOUR))]), "base records")])
    def test_unsupported_inputs_are_refused(self, arguments, match) -> None:
        # Arrange
        fields = dict(entries=[PatternEntry("e", series={"A": hourly([1.0, 2.0])})], sub_basins=[("A", 1.0)],
                      time_step_hours=1.0, window_steps=2, critical_duration_hours=1.0)
        fields.update(arguments)

        # Act / Assert
        with pytest.raises(ValueError, match=match):
            prepare_storm_patterns(fields.pop("entries"), fields.pop("sub_basins"), **fields)

    @pytest.mark.parametrize(("records", "match"), [
        ({"A": hourly([1.0, 1.0], start=10 * HOUR)}, "no samples"), ({"A": hourly([math.inf, 1.0])}, "infinite"),
        ({"A": hourly([math.nan, 1.0])}, "nonfinite"), ({"B": hourly([1.0])}, "needs a base record")])
    def test_bad_base_records_are_refused(self, records, match) -> None:
        # Arrange
        entry = PatternEntry("w", window=(0, 2 * HOUR))

        # Act / Assert
        with pytest.raises(ValueError, match=match):
            prepare_storm_patterns([entry], [("A", 1.0)], time_step_hours=1.0, window_steps=2,
                                   critical_duration_hours=1.0, base_records=records)

    def test_the_conversion_refuses_another_grid_or_other_units(self) -> None:
        # Arrange
        prepared = prepare_storm_patterns([PatternEntry("e", series={"Upper": hourly([1.0] * 8),
                                                                     "Lower": hourly([2.0] * 8)})],
                                          [("Upper", 30.0), ("Lower", 10.0)], time_step_hours=1.0,
                                          window_steps=8, critical_duration_hours=2.0)

        # Act / Assert
        assert prepared.to_prepared(fx.grid(), fx.units()).summary["peak_value"].tolist() == [2.5]
        with pytest.raises(ValueError, match="grid"):
            prepared.to_prepared(fx.grid(critical_duration_hours=3.0), fx.units())
        swapped = ForcingUnitTable({"unit_id": ["b", "a"], "name": ["Lower", "Upper"], "kind": ["subbasin"] * 2,
                                    "area": [10.0, 30.0], "area_fraction": [0.25, 0.75], "geometry": [None] * 2,
                                    "crs": [None] * 2, "declared_order": [0, 1]})
        with pytest.raises(ValueError, match="units"):
            prepared.to_prepared(fx.grid(), swapped)


class TestTemplatesToArchive:
    @staticmethod
    def templates(**changes) -> PatternTemplates:
        """Two templates over the fixture units, at two steps."""
        entries = (PatternTemplate("first", datetime(2001, 5, 1, 2), 0.5,
                                   {"Upper": [0.1, 0.3, 0.6, 0.2], "Lower": [0.0, 0.4, 0.4, 0.1]}, 2.0),
                   PatternTemplate("second", datetime(2001, 7, 9), 1.0,
                                   {"Upper": [0.5, 0.0, 0.9], "Lower": [0.2, 0.2, 0.2]}, 1.0,
                                   tuple(m in (5, 6, 7) for m in range(12))))
        fields = dict(templates=entries, sub_basin_names=("Upper", "Lower"), depth_units="in")
        fields.update(changes)
        return PatternTemplates(**fields)

    def test_templates_convert_to_an_archive_that_round_trips(self, tmp_path: Path) -> None:
        # Arrange
        grid = fx.grid()
        expected = prepare_storm_patterns(
            [PatternEntry(t.name, series={n: DepthSeries.regular(dotnet_ticks(t.start), t.step_hours, t.series[n])
                                          for n in ("Upper", "Lower")}, weight=t.weight,
                          eligible_months=t.eligible_months) for t in self.templates().templates],
            [("Upper", 30.0), ("Lower", 10.0)], time_step_hours=1.0, window_steps=8, critical_duration_hours=2.0)

        # Act
        archive = patterns_archive_from_templates(self.templates(), grid, fx.units(), fx.PRODUCER)
        archive.write(tmp_path / "patterns.npz")
        restored = PatternsArchive.read(tmp_path / "patterns.npz")

        # Assert
        assert restored.prepared.values.tobytes() == expected.values.tobytes()
        assert restored.prepared.summary["peak_value"].tobytes() == expected.peak_depths.tobytes()
        assert restored.sources is not None and [t.name for t in restored.sources.templates] == ["first", "second"]
        assert restored.prepared.values[0, 0].tolist()[:3] == [0.0, 0.4, 0.8]

    @pytest.mark.parametrize(("changes", "match"), [
        (dict(depth_units="mm"), "depth unit"), (dict(sub_basin_names=("Lower", "Upper")), "declared order")])
    def test_templates_that_do_not_fit_the_grid_or_units_are_refused(self, changes, match) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValueError, match=match):
            patterns_archive_from_templates(self.templates(**changes), fx.grid(), fx.units(), fx.PRODUCER)

    def test_other_objects_are_refused(self) -> None:
        # Arrange / Act / Assert
        with pytest.raises(TypeError):
            patterns_archive_from_templates(object(), fx.grid(), fx.units(), fx.PRODUCER)


class TestWindowCoverage:
    """The window coverage rule: depth after an n-step window's n - 1 intervals."""

    def test_a_direct_pattern_of_n_intervals_loses_its_last_on_an_n_step_window(self) -> None:
        # Arrange: three hourly intervals ending at 1, 2 and 3 h; the origin is 0 h, the start of the first.
        entry = PatternEntry("storm", series={"A": hourly([1.0, 2.0, 3.0], HOUR)})

        # Act
        short = prepare_storm_patterns([entry], [("A", 1.0)], time_step_hours=1.0, window_steps=3,
                                       critical_duration_hours=1.0)
        fits = prepare_storm_patterns([entry], [("A", 1.0)], time_step_hours=1.0, window_steps=4,
                                      critical_duration_hours=1.0)

        # Assert: a three-step window holds two intervals, so the third (3 of the 6 depth) is dropped.
        assert short.values[0, 0].tolist() == [0.0, 1.0, 2.0]
        assert short.warnings == (
            "Warning: Storm pattern entry 'storm' runs past the end of the event window in sub-basin 'A': the window "
            "holds 2 hours of rainfall after its start instant (one interval per step after the first), and 3 of its "
            "6 depth falls after that and is dropped, and its peak critical-duration window is located on the "
            "retained part; lengthen the event window or trim the pattern.",)
        assert fits.warnings == ()

    def test_a_partly_retained_interval_reports_its_dropped_share(self) -> None:
        # Arrange: a two-hour interval (1 h, 3 h] on a half-hour grid of five steps (two retained hours).
        series = DepthSeries([HOUR, 3 * HOUR], [4.0, 8.0])
        entry = PatternEntry("", series={"B": series, "A": series})

        # Act
        prepared = prepare_storm_patterns([entry], [("A", 1.0), ("B", 1.0)], time_step_hours=0.5, window_steps=5,
                                          critical_duration_hours=0.5)

        # Assert: the origin is -1 h; the window keeps (-1 h, 1 h], so all of the 3 h sample is dropped; sub-basins in
        # ordinal order.
        assert [w.split("'")[1] for w in prepared.warnings] == ["A", "B"]
        assert all(w.startswith("Warning: Storm pattern entry 1 runs past") for w in prepared.warnings)
        assert "and 8 of its 12 depth falls after that" in prepared.warnings[0]

    def test_a_window_entry_is_measured_from_its_window_start(self) -> None:
        # Arrange: hourly base depths stamped 0 .. 5 h; the window [0, 4 h] covers (0, 4 h].
        records = {"A": hourly([9.0, 1.0, 2.0, 3.0, 4.0, 5.0])}
        entry = PatternEntry("w", window=(0, 4 * HOUR))

        # Act
        prepared = prepare_storm_patterns([entry], [("A", 1.0)], time_step_hours=1.0, window_steps=3,
                                          critical_duration_hours=1.0, base_records=records)

        # Assert: the 0 h sample is rain before the window; 1 and 2 h are kept, 3 and 4 h (7 of 19) dropped.
        assert len(prepared.warnings) == 1
        assert "holds 2 hours of rainfall" in prepared.warnings[0]
        assert "and 7 of its 19 depth falls after that" in prepared.warnings[0]
