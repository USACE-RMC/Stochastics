"""``records.align.align_records``: the common calendar, per-series validity and the guards."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.records import RecordSeries, align_records

DAY = 864_000_000_000
JAN_2000 = 630822816000000000


def daily(name: str, first_day: int, days: int, record_id: str, time_basis: str = "local", gaps=()) -> RecordSeries:
    values = np.arange(days, dtype=np.float64) + first_day
    values[list(gaps)] = np.nan
    return RecordSeries(JAN_2000 + (first_day + np.arange(days)) * DAY, 24.0, {name: values}, {name: "mm"},
                        time_basis=time_basis, record_id=record_id, default_features=(name,))


def test_alignment_intersects_calendars_and_keeps_each_validity() -> None:
    # Arrange: days 0-9 with a gap on day 3, and days 2-14 with a gap on day 8
    first = daily("rain", 0, 10, "a", gaps=[3])
    second = daily("flow", 2, 13, "b", gaps=[6])

    # Act
    merged = align_records([first, second])
    chain_record = merged.chain_record()

    # Assert
    np.testing.assert_array_equal(merged.calendar_ticks, JAN_2000 + np.arange(2, 10) * DAY)
    assert merged.names == ("a/rain", "b/flow") and merged.record_id == "a+b"
    assert merged.default_features == ("a/rain", "b/flow")
    np.testing.assert_array_equal(merged.valid["a/rain"], np.arange(2, 10) != 3)
    np.testing.assert_array_equal(merged.valid["b/flow"], np.arange(2, 10) != 8)
    np.testing.assert_array_equal(chain_record.valid, ~np.isin(np.arange(2, 10), [3, 8]))
    np.testing.assert_array_equal(merged["b/flow"][:2], [2.0, 3.0])


def test_alignment_without_prefix_and_with_an_explicit_identity() -> None:
    # Act
    merged = align_records([daily("rain", 0, 5, "a"), daily("flow", 0, 5, "b")], prefix=False, record_id="set")

    # Assert
    assert merged.names == ("rain", "flow") and merged.record_id == "set"


@pytest.mark.parametrize(("records", "match"), [
    (lambda: [daily("rain", 0, 5, "a")], "at least two"),
    (lambda: [daily("rain", 0, 5, "a"), daily("flow", 0, 5, "b", time_basis="utc")], "mix time bases"),
    (lambda: [daily("rain", 0, 5, "a"), daily("flow", 0, 5, "a")], "distinct"),
    (lambda: [daily("rain", 0, 5, "a"), daily("flow", 7, 5, "b")], "do not overlap"),
    (lambda: [daily("rain", 0, 5, "a"), daily("flow", 0, 5, "b").shifted(-6, "local")], "phase"),
    (lambda: [daily("rain", 0, 48, "a"), RecordSeries(JAN_2000 + np.arange(48) * DAY // 24, 1.0, {"x": np.ones(48)},
                                                       {"x": "mm"}, time_basis="local", record_id="h")], "one step"),
])
def test_alignment_guards(records, match: str) -> None:
    # Act / Assert
    with pytest.raises(ValueError, match=match):
        align_records(records())


def test_alignment_of_mixed_bases_when_asked_and_name_collisions() -> None:
    # Arrange
    local = daily("rain", 0, 5, "a")
    utc = daily("rain", 0, 5, "b", time_basis="utc")

    # Act
    merged = align_records([local, utc], allow_mixed_time_basis=True)

    # Assert
    assert merged.time_basis == "local"
    with pytest.raises(ValueError, match="collide"):
        align_records([local, utc], prefix=False, allow_mixed_time_basis=True)
    with pytest.raises(TypeError):
        align_records([local, object()])


def test_default_identity_joins_the_members_of_an_iterator() -> None:
    merged = align_records(r for r in (daily("rain", 0, 5, "a"), daily("flow", 0, 5, "b")))
    assert merged.record_id == "a+b"
