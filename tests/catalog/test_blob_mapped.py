"""Memory-mapped catalog loading, lazy temperature and re-rated temperature bindings.

``load_blob(mapped=True)`` maps the blob read-only and builds storms whose blocks are views of the mapping; a
file-backed ``CatalogTemperature`` attaches without holding converted blocks; a catalog re-rated after its
temperature was written (``with_arrival_rate``) still carries the temperature, checked against the rate-independent
identity, and the recipe declaration records the rate change. Every fingerprint and value equals the eager path's.
"""

from __future__ import annotations

import mmap
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from catalog.test_blob_temperature import _write_both
from stochastics.catalog import StormCatalog
from stochastics.catalog.blob import load_blob
from stochastics.catalog.temperature import CatalogTemperature

UNITS = ("USCustomary", "Metric")


def _root(array: np.ndarray) -> object:
    """Return the buffer at the bottom of an array's view chain."""
    while isinstance(array, np.ndarray) and array.base is not None:
        array = array.base
    return array.obj if isinstance(array, memoryview) else array


@pytest.mark.parametrize("top", [None, 1])
def test_mapped_load_equals_eager_load(tmp_path: Path, top: int | None) -> None:
    """Every fingerprint, block byte, storm entry and the validity mask equal the eager load's; nothing is copied."""
    # Arrange
    _, warm = _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    # Act
    eager, eager_storms, eager_valid = load_blob(path, top=top)
    mapped, mapped_storms, mapped_valid = load_blob(path, top=top, mapped=True)
    # Assert
    assert mapped.content_fingerprint == eager.content_fingerprint
    assert mapped.rainfall_fingerprint == eager.rainfall_fingerprint
    assert mapped_storms == eager_storms
    assert np.array_equal(mapped_valid, eager_valid)
    for a, b in zip(eager.storms, mapped.storms, strict=True):
        assert a.block.tobytes() == b.block.tobytes()
        assert isinstance(_root(b.block), mmap.mmap)
        assert not b.block.flags.writeable
    if top is None:
        assert mapped.content_fingerprint == warm.content_fingerprint


@pytest.mark.parametrize("unit_system", UNITS)
def test_file_backed_attach_is_lazy_and_bit_identical(tmp_path: Path, unit_system: str) -> None:
    """Attaching mapped kelvin converts on read: values and fingerprints equal the converted (in-memory) attach."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    plain, _, _ = load_blob(path, mapped=True)
    mapped_temperature = CatalogTemperature.from_blob(path)
    held = CatalogTemperature.from_arrays(plain, [np.asarray(b) for b in mapped_temperature._blocks],
                                          antecedent_hours=mapped_temperature.antecedent_hours,
                                          days=mapped_temperature.days)
    # Act
    lazy = mapped_temperature.attach(plain, unit_system)
    eager = held.attach(plain, unit_system)
    # Assert
    assert lazy.content_fingerprint == eager.content_fingerprint
    assert lazy.precipitation_fingerprint == eager.precipitation_fingerprint == plain.content_fingerprint
    assert lazy.rainfall_fingerprint == plain.rainfall_fingerprint
    for a, b in zip(eager.storms, lazy.storms, strict=True):
        assert b._temperature is None and b._temperature_source is not None
        assert a.temperature_block.tobytes() == b.temperature_block.tobytes()
        assert not b.temperature_block.flags.writeable
    assert mapped_temperature.attaches(lazy, unit_system)
    assert not mapped_temperature.attaches(eager, unit_system)
    assert not mapped_temperature.attaches(lazy, "Metric" if unit_system == "USCustomary" else "USCustomary")
    assert lazy.validate() == eager.validate()
    restored = pickle.loads(pickle.dumps(lazy))
    assert restored.content_fingerprint == lazy.content_fingerprint


def test_attach_hashes_only_the_temperature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Attaching continues the kept precipitation stream: no precipitation block is hashed again."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    plain, _, _ = load_blob(path, mapped=True)
    temperature = CatalogTemperature.from_blob(path)
    expected = CatalogTemperature.from_arrays(plain, [np.asarray(b) for b in temperature._blocks],
                                              antecedent_hours=temperature.antecedent_hours,
                                              days=temperature.days).attach(plain, "Metric")
    calls = []
    original = type(plain.storms[0])._byte_view

    def counting(self):
        calls.append(self)
        return original(self)

    monkeypatch.setattr(type(plain.storms[0]), "_byte_view", counting)
    # Act
    warm = temperature.attach(plain, "Metric")
    # Assert
    assert warm.content_fingerprint == expected.content_fingerprint
    assert calls == []
    assert warm.precipitation_fingerprint == plain.content_fingerprint
    assert calls == []


@pytest.mark.parametrize("unit_system", UNITS)
def test_rerated_catalog_carries_its_temperature(tmp_path: Path, unit_system: str) -> None:
    """A calibrated-rate catalog attaches the blob's temperature: the same content as re-rating the attached one."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    plain, _, _ = load_blob(path, mapped=True)
    temperature = CatalogTemperature.from_blob(path)
    rerated = plain.with_arrival_rate(0.731, "calibrated")
    # Act
    warm = temperature.attach(rerated, unit_system)
    # Assert
    other_route = temperature.attach(plain, unit_system).with_arrival_rate(0.731, "calibrated")
    assert warm.arrival_rate == 0.731 and warm.arrival_rate_source == "calibrated"
    assert warm.content_fingerprint == other_route.content_fingerprint
    assert warm.precipitation_fingerprint == rerated.content_fingerprint != temperature.content_fingerprint
    twice = rerated.with_arrival_rate(1.25, "user_specified")
    assert temperature.attach(twice, unit_system).arrival_rate == 1.25


def test_rerated_binding_without_lineage_is_recomputed(tmp_path: Path) -> None:
    """A re-rated catalog rebuilt without its lineage (a pickle round trip) binds through the recomputed identity;
    a catalog with other storms is still refused."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    plain, _, _ = load_blob(path)
    temperature = CatalogTemperature.from_blob(path)
    rerated = plain.with_arrival_rate(0.5, "calibrated")
    rebuilt = StormCatalog(plain.grid, plain.storms, plain.record_years, plain.duration_hours,
                           plain.time_separation_hours, arrival_rate=0.5, arrival_rate_source="calibrated")
    # Act / Assert
    assert rebuilt.content_fingerprint == rerated.content_fingerprint
    assert temperature.attach(rebuilt, "Metric").arrival_rate == 0.5
    truncated = plain.truncate_to_top(1)
    with pytest.raises(ValueError, match="belongs to the catalog"):
        temperature.check_catalog(truncated)


def test_precipitation_fingerprint_is_kept_not_recomputed(tmp_path: Path) -> None:
    """The precipitation fingerprint of a catalog with temperature is the constructor's stream point."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    plain, _, _ = load_blob(path)
    temperature = CatalogTemperature.from_blob(path)
    warm = temperature.attach(plain, "USCustomary")
    # Act
    rebuilt = pickle.loads(pickle.dumps(warm))
    # Assert
    assert rebuilt.precipitation_fingerprint == warm.precipitation_fingerprint == plain.content_fingerprint
    assert rebuilt._fingerprint(rainfall_only=False, temperature=False) == plain.content_fingerprint
    assert datetime(2015, 12, 7) in [storm.storm_date for storm in warm.storms]


def test_a_pickled_catalog_keeps_its_lineage_to_the_temperature(tmp_path: Path) -> None:
    """A weighted catalog cannot be recomputed at another rate; its lineage to the blocks survives a pickle."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    plain, _, _ = load_blob(path)
    temperature = CatalogTemperature.from_blob(path)
    weighted = plain.with_selection_weights([1.0, 3.0], source="fit")
    # Act
    restored = pickle.loads(pickle.dumps(weighted))
    # Assert
    assert restored.content_fingerprint == weighted.content_fingerprint
    expected = temperature.attach(weighted, "Metric").content_fingerprint
    assert temperature.attach(restored, "Metric").content_fingerprint == expected


def test_attaches_is_false_for_another_storm_count(tmp_path: Path) -> None:
    """A catalog with other storms holds no block of this object, and nothing is read to say so."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    plain, _, _ = load_blob(path, mapped=True)
    temperature = CatalogTemperature.from_blob(path)
    # Act / Assert
    assert not temperature.attaches(plain.truncate_to_top(1), "Metric")


def test_a_file_backed_attach_refuses_an_unknown_unit_system(tmp_path: Path) -> None:
    """The refusal is the in-memory path's."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    plain, _, _ = load_blob(path, mapped=True)
    # Act / Assert
    with pytest.raises(ValueError, match="unit_system"):
        CatalogTemperature.from_blob(path).attach(plain, "Kelvin")
