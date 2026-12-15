"""``chains.record.ChainRecord``: validation, read-only storage, the fingerprint and record variants."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from chains._records import TICKS_PER_DAY, daily_calendar
from stochastics.chains import ChainRecord


def test_record_holds_read_only_copies() -> None:
    # Arrange
    calendar = daily_calendar(2000, 1)
    features = np.arange(calendar.size, dtype=np.float64)

    # Act
    record = ChainRecord(calendar, 24.0, features=features, record_id="gauge")
    features[0] = 99.0

    # Assert
    assert record.length == calendar.size
    assert record.feature_count == 1
    assert record.features[0, 0] == 0.0
    assert record.valid.all()
    assert record.step_ticks == TICKS_PER_DAY
    np.testing.assert_array_equal(record.feature_weights, [1.0])
    with pytest.raises(ValueError):
        record.calendar_ticks[0] = 0
    assert "gauge" in repr(record)


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"calendar_ticks": [0]}, "at least two"),
    ({"calendar_ticks": [0.0, 1.0]}, "integer"),
    ({"step_hours": 0.0}, "step_hours"),
    ({"step_hours": 1e-12}, "whole number of ticks"),
    ({"step_hours": 12.0}, "advance by exactly"),
    ({"valid": np.zeros(366, dtype=bool)}, "at least one"),
    ({"valid": np.ones(3, dtype=bool)}, "valid"),
    ({"features": np.ones((366, 0))}, "features"),
    ({"features": np.full(366, np.nan)}, "finite"),
    ({"feature_weights": [1.0]}, "requires features"),
    ({"features": np.ones((366, 2)), "feature_weights": [1.0, 0.0]}, "positive"),
])
def test_validation_names_the_offending_argument(kwargs: dict, match: str) -> None:
    # Arrange
    arguments = {"calendar_ticks": daily_calendar(2000, 1), "step_hours": 24.0}
    arguments.update(kwargs)

    # Act / Assert
    with pytest.raises(ValueError, match=match):
        ChainRecord(**arguments)


def test_record_id_must_be_text() -> None:
    # Arrange / Act / Assert
    with pytest.raises(TypeError, match="record_id"):
        ChainRecord(daily_calendar(2000, 1), 24.0, record_id=3)


def test_features_at_gaps_may_be_missing_and_fingerprint_as_canonical_nan() -> None:
    # Arrange
    calendar = daily_calendar(2000, 1)
    valid = np.ones(calendar.size, dtype=bool)
    valid[5] = False
    first = np.ones(calendar.size)
    second = np.ones(calendar.size)
    first[5] = np.nan
    second[5] = 7.0

    # Act
    a = ChainRecord(calendar, 24.0, valid=valid, features=first)
    b = ChainRecord(calendar, 24.0, valid=valid, features=second)

    # Assert
    assert a.fingerprint == b.fingerprint


def test_fingerprint_is_the_documented_byte_layout() -> None:
    # Arrange
    calendar = np.array([10, 20, 30], dtype=np.int64) * TICKS_PER_DAY
    valid = np.array([True, False, True])
    features = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    record = ChainRecord(calendar, 24.0 * 10, valid=valid, features=features)
    expected_rows = features.copy()
    expected_rows[1] = np.frombuffer(np.uint64(0x7FF8000000000000).tobytes(), dtype=np.float64)[0]

    # Act
    expected = hashlib.sha256(calendar.astype("<i8").tobytes() + bytes([1, 0, 1])
                              + expected_rows.astype("<f8").tobytes()).hexdigest()

    # Assert
    assert record.fingerprint == expected
    assert ChainRecord(calendar, 240.0).fingerprint != expected


def test_variant_record_reads_validity_and_features_through_the_map() -> None:
    # Arrange
    calendar = daily_calendar(2000, 1)
    features = np.arange(calendar.size, dtype=np.float64)
    record = ChainRecord(calendar, 24.0, features=features)
    mapping = np.roll(np.arange(calendar.size), 3)

    # Act
    variant = record.variant(mapping)

    # Assert
    np.testing.assert_array_equal(variant.calendar_ticks, calendar)
    np.testing.assert_array_equal(variant.features[:, 0], features[mapping])
    with pytest.raises(ValueError, match="index_map"):
        record.variant(mapping[:-1])
    with pytest.raises(ValueError, match="index_map"):
        record.variant(mapping + calendar.size)


def test_variant_refuses_a_map_into_a_gap() -> None:
    # Arrange
    calendar = daily_calendar(2000, 1)
    valid = np.ones(calendar.size, dtype=bool)
    valid[0] = False
    record = ChainRecord(calendar, 24.0, valid=valid)

    # Act / Assert
    with pytest.raises(ValueError, match="valid"):
        record.variant(np.zeros(calendar.size, dtype=np.int64))
