"""Trusted loads of a verified blob: ``load_blob(verified_fingerprint=...)``, ``CatalogTemperature.from_blob``
with a verified fingerprint, and ``StormCatalog.with_verified_fingerprints``."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from stochastics.gridded.assemble import StormBlock
from stochastics.geometry import Grid
from stochastics.catalog.blob import (
    BlobIntegrityError,
    BlobProvenance,
    TemperatureLayout,
    load_blob,
    read_blob_header,
    write_blob,
    write_blob_stream,
)
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.temperature import CatalogTemperature

PROVENANCE = BlobProvenance(selection="the receipt fixture catalog")


def _storms() -> tuple[Grid, list[StormBlock]]:
    """Return a two-storm catalog on a 3 x 4 grid, in catalog order."""
    grid = Grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs="EPSG:5070")
    first = StormBlock(datetime(2015, 12, 7), (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3)),
                       footprint_row=0, footprint_column=1, source_row=2, source_column=3,
                       source_basin_average_depth=15.91, exposure_years=45.915)
    second = StormBlock(datetime(2016, 1, 2), np.array([[[1.5, 2.5]]], dtype=np.float32), footprint_row=1,
                        footprint_column=0, source_row=0, source_column=0, source_basin_average_depth=3.5)
    return grid, [first, second]


def _write(tmp_path: Path, *, data_valid: bool = True) -> Path:
    """Write the fixture as a 2.0 blob with finite kelvin blocks; with or without a data-validity grid."""
    grid, storms = _storms()
    mask = np.ones((3, 4), dtype=bool) if data_valid else None
    if mask is not None:
        mask[2, 3] = False
    plain = write_blob(tmp_path / "plain.blob", grid, storms, 45.915, provenance=PROVENANCE,
                       time_separation_hours=24.0, data_valid=mask)
    kelvin = [270.0 + np.arange(18, dtype=np.float64).reshape((3, 2, 3)) / 8.0,
              280.0 + np.arange(4, dtype=np.float64).reshape((2, 1, 2)) / 4.0]
    path = tmp_path / "warm.blob"
    write_blob_stream(path, grid, plain.storms, [storm.block for storm in storms], 45.915, provenance=PROVENANCE,
                      time_separation_hours=24.0, data_valid=mask,
                      temperature=TemperatureLayout(antecedent_hours=6, days=3, storm_days=(3, 2)),
                      temperature_blocks=kelvin)
    return path


def _verified(path: Path) -> tuple[StormCatalog, np.ndarray]:
    """The verified chain of the SST harness: map, re-rate, attach the temperature in degrees F."""
    plain, _, data_valid = load_blob(path, mapped=True)
    rated = plain.with_arrival_rate(0.83, "calibrated")
    return CatalogTemperature.from_blob(path).attach(rated, "USCustomary"), data_valid


def _trusted(path: Path, content: str, temperature: str) -> tuple[StormCatalog, np.ndarray]:
    """The same chain bound from receipt fingerprints, before the derived identities are bound."""
    plain, _, data_valid = load_blob(path, mapped=True, verified_fingerprint=content)
    rated = plain.with_arrival_rate(0.83, "calibrated")
    return CatalogTemperature.from_blob(path, verified_fingerprint=temperature).attach(rated, "USCustomary"), data_valid


@pytest.mark.parametrize("data_valid", [True, False], ids=["mask", "derived-mask"])
def test_the_trusted_chain_gives_the_verified_catalog_without_hashing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      data_valid: bool) -> None:
    """Load, re-rate, attach and bind the receipt: the verified catalog, and no block hashed on the way."""
    # Arrange
    path = _write(tmp_path, data_valid=data_valid)
    header = read_blob_header(path)
    expected, expected_valid = _verified(path)
    receipt = (expected.content_fingerprint, expected.precipitation_fingerprint, expected.rainfall_fingerprint)

    # Act
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a trusted load hashed the catalog")

    with monkeypatch.context() as patch:
        patch.setattr(StormCatalog, "_precipitation_stream", refuse)
        patch.setattr(StormCatalog, "_precipitation_fingerprint_at", refuse)
        deferred, valid = _trusted(path, header.content_fingerprint, header.temperature.fingerprint)
        catalog = deferred.with_verified_fingerprints(receipt[0], receipt[1])
        identities = (catalog.content_fingerprint, catalog.precipitation_fingerprint)

    # Assert
    assert identities == receipt[:2]
    assert catalog.rainfall_fingerprint == receipt[2]
    assert (catalog.arrival_rate, catalog.arrival_rate_source) == (0.83, "calibrated")
    assert catalog.has_temperature
    np.testing.assert_array_equal(valid, expected_valid)
    for mine, theirs in zip(catalog.storms, expected.storms, strict=True):
        np.testing.assert_array_equal(mine.block, theirs.block)
        np.testing.assert_array_equal(mine.temperature_block, theirs.temperature_block)
        assert mine.temperature_start == theirs.temperature_start


def test_a_deferred_chain_computes_the_verified_fingerprints_on_first_use(tmp_path: Path) -> None:
    """Without the receipt's derived identities, the trusted chain hashes lazily to the same fingerprints."""
    # Arrange
    path = _write(tmp_path)
    header = read_blob_header(path)
    expected, _ = _verified(path)

    # Act
    catalog, _ = _trusted(path, header.content_fingerprint, header.temperature.fingerprint)

    # Assert
    assert "deferred" in repr(catalog)
    assert catalog.content_fingerprint == expected.content_fingerprint
    assert catalog.precipitation_fingerprint == expected.precipitation_fingerprint
    assert catalog._changes_since(header.content_fingerprint) == ("arrival-rate",)
    assert expected._changes_since(header.content_fingerprint) == ("arrival-rate",)


def test_the_trusted_loads_refuse_a_header_that_differs_from_the_receipt(tmp_path: Path) -> None:
    """A different content or temperature fingerprint is refused, and the trusted load is mapped and whole."""
    # Arrange
    path = _write(tmp_path)
    header = read_blob_header(path)
    zeros = "0" * 64

    # Act / Assert
    with pytest.raises(BlobIntegrityError, match="verify the file again"):
        load_blob(path, mapped=True, verified_fingerprint=zeros)
    with pytest.raises(BlobIntegrityError, match="verify the file again"):
        CatalogTemperature.from_blob(path, verified_fingerprint=zeros)
    with pytest.raises(ValueError, match="mapped=True, top=None"):
        load_blob(path, verified_fingerprint=header.content_fingerprint)
    with pytest.raises(ValueError, match="mapped=True, top=None"):
        load_blob(path, mapped=True, top=1, verified_fingerprint=header.content_fingerprint)


def test_with_verified_fingerprints_refuses_identities_that_contradict_the_catalog(tmp_path: Path) -> None:
    """A computed fingerprint must equal the verified one, and the strings are SHA-256 hex digests."""
    # Arrange
    plain, _, _ = load_blob(_write(tmp_path), mapped=True)

    # Act / Assert
    assert plain.with_verified_fingerprints(plain.content_fingerprint).content_fingerprint == plain.content_fingerprint
    with pytest.raises(ValueError, match="differs from the verified"):
        plain.with_verified_fingerprints("0" * 64)
    with pytest.raises(ValueError, match="hexadecimal"):
        plain.with_verified_fingerprints("XYZ")
    with pytest.raises(ValueError, match="without temperature"):
        plain.with_verified_fingerprints(plain.content_fingerprint, "0" * 64)


def test_a_verified_rainfall_fingerprint_is_bound_shared_and_checked(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """The receipt's rainfall fingerprint is bound without hashing, carried to a re-rated catalog, and refused when it
    contradicts one the catalog already computed."""
    # Arrange
    path = _write(tmp_path)
    header = read_blob_header(path)
    expected, _ = _verified(path)
    receipt = (expected.content_fingerprint, expected.precipitation_fingerprint, expected.rainfall_fingerprint)

    # Act
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a trusted load hashed the catalog")

    with monkeypatch.context() as patch:
        patch.setattr(StormCatalog, "_precipitation_stream", refuse)
        patch.setattr(StormCatalog, "_precipitation_fingerprint_at", refuse)
        deferred, _ = _trusted(path, header.content_fingerprint, header.temperature.fingerprint)
        catalog = deferred.with_verified_fingerprints(*receipt)
        rainfall = catalog.rainfall_fingerprint
        rerated = catalog.with_arrival_rate(0.5, "user_specified").rainfall_fingerprint

    # Assert
    assert rainfall == rerated == receipt[2]
    with pytest.raises(ValueError, match="rainfall fingerprint .* differs from the verified"):
        expected.with_verified_fingerprints(receipt[0], receipt[1], "0" * 64)
    with pytest.raises(ValueError, match="rainfall_fingerprint must be 64"):
        deferred.with_verified_fingerprints(receipt[0], receipt[1], "XYZ")
