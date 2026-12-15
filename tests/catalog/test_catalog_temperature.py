"""Catalogs carrying co-transposed temperature: the reference fingerprint rule, attachment and units."""

from __future__ import annotations

import pickle
from datetime import datetime

import numpy as np
import pytest

from apply.test_temperature_apply import World


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world."""
    return World()


def test_temperature_enters_the_content_fingerprint_only_when_present(world: World) -> None:
    """A catalog without temperature keeps its fingerprint; the rainfall fingerprint never moves."""
    # Arrange
    plain = world.catalog
    # Act
    us = world.temperature.attach(plain, "USCustomary")
    si = world.temperature.attach(plain, "Metric")
    # Assert
    assert plain.content_fingerprint == world.temperature.content_fingerprint and not plain.has_temperature
    assert us.has_temperature and si.has_temperature
    assert len({plain.content_fingerprint, us.content_fingerprint, si.content_fingerprint}) == 3
    assert plain.rainfall_fingerprint == us.rainfall_fingerprint == si.rainfall_fingerprint
    assert us.validate()[0]


def test_working_units_convert_from_kelvin_in_binary64(world: World) -> None:
    """Celsius is K - 273.15 and Fahrenheit 1.8 (K - 273.15) + 32, each rounded to float32 once."""
    # Arrange
    kelvin = world.blocks[0].astype(np.float64)
    # Act
    us = world.temperature.attach(world.catalog, "USCustomary")
    # Assert
    storm = us.storms[0]
    expected = ((kelvin - 273.15) * 1.8 + 32.0).astype(np.float32).reshape(-1)
    assert np.array_equal(storm.temperature_block.view(np.uint32), expected.view(np.uint32))
    assert storm.temperature_days == 3 and storm.temperature_start == datetime(2015, 12, 30)
    assert world.temperature.in_working_units("Metric")[1].dtype == np.float32


def test_mixed_or_non_finite_temperature_fails_validation(world: World) -> None:
    """Every storm or none; a NaN temperature is an error."""
    # Arrange
    storms = list(world.catalog.storms)
    one = storms[0].with_temperature(np.zeros(3 * 6 * 8), 3, datetime(2015, 12, 30))
    mixed = world.catalog._derive([one, storms[1]], None, "record_count")
    nan_block = np.zeros(2 * 4 * 5)
    nan_block[3] = np.nan
    both = world.catalog._derive([one, storms[1].with_temperature(nan_block, 2, datetime(2016, 2, 28))], None,
                                 "record_count")
    # Act and Assert
    valid, messages = mixed.validate()
    assert not valid and "a catalog carries temperature for every storm or for none" in messages[0]
    assert mixed.content_fingerprint == world.catalog.content_fingerprint  # not every storm: not hashed
    valid, messages = both.validate()
    assert not valid and any("non-finite value at flat index 3" in message for message in messages)
    with pytest.raises(ValueError, match="00:00"):
        storms[0].with_temperature(np.zeros(3 * 6 * 8), 3, datetime(2015, 12, 30, 6))
    with pytest.raises(ValueError, match="length"):
        storms[0].with_temperature(np.zeros(5), 3, datetime(2015, 12, 30))


def test_temperature_survives_pickling_truncation_and_cloning(world: World) -> None:
    """The temperature travels with its storm."""
    # Arrange
    warm = world.temperature.attach(world.catalog, "Metric")
    # Act
    copy = pickle.loads(pickle.dumps(warm))
    top = warm.truncate_to_top(2)
    clone = warm.storms[1].clone()
    # Assert
    assert copy.content_fingerprint == warm.content_fingerprint
    assert top.has_temperature and top.content_fingerprint == warm.content_fingerprint
    assert clone.has_temperature and clone.temperature_block is warm.storms[1].temperature_block
