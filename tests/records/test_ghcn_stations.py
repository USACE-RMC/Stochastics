"""GHCN-Daily station metadata: the fixed-width station and inventory files, and nearest-station selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stochastics.records import (
    InventoryTable,
    StationTable,
    fetch_ghcn_metadata,
    nearest_stations,
    read_ghcn_inventory,
    read_ghcn_stations,
)

# Columns per the GHCN-Daily readme: ID 1-11, LATITUDE 13-20, LONGITUDE 22-30, ELEVATION 32-37, STATE 39-40,
# NAME 42-71, GSN FLAG 73-75, HCN/CRN FLAG 77-79, WMO ID 81-85.
STATIONS = (
    "USW00013904  30.1831  -97.6797  146.0 TX AUSTIN-BERGSTROM INTL AP           HCN 72254\n"
    "ACW00011604  17.1167  -61.7833   10.1    ST JOHNS COOLIDGE FLD                       \n"
    "AQC00914000 -14.3167 -170.7667 -999.9 AS AASUFOU                                     \n"
)
# ID 1-11, LATITUDE 13-20, LONGITUDE 22-30, ELEMENT 32-35, FIRSTYEAR 37-40, LASTYEAR 42-45.
INVENTORY = (
    "USW00013904  30.1831  -97.6797 TMAX 1942 2026\n"
    "USW00013904  30.1831  -97.6797 PRCP 1942 2026\n"
    "ACW00011604  17.1167  -61.7833 PRCP 1949 1949\n"
)


def _station_line(identifier: str, latitude: float, longitude: float, name: str) -> str:
    return f"{identifier:11} {latitude:8.4f} {longitude:9.4f} {100.0:6.1f}    {name:30}" + " " * 14


def _inventory_line(identifier: str, latitude: float, longitude: float, element: str, first: int, last: int) -> str:
    return f"{identifier:11} {latitude:8.4f} {longitude:9.4f} {element:4} {first:4d} {last:4d}"


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_fixed_width_parse(tmp_path: Path) -> None:
    # Arrange
    stations_file = tmp_path / "ghcnd-stations.txt"
    stations_file.write_text(STATIONS, encoding="utf-8")
    inventory_file = tmp_path / "ghcnd-inventory.txt"
    inventory_file.write_text(INVENTORY, encoding="utf-8")

    # Act
    stations = read_ghcn_stations(stations_file)
    inventory = read_ghcn_inventory(inventory_file)

    # Assert: stable-sorted by id; the missing elevation -999.9 is NaN; names are stripped
    assert isinstance(stations, StationTable) and isinstance(inventory, InventoryTable)
    assert stations.ids == ("ACW00011604", "AQC00914000", "USW00013904") and len(stations) == 3
    np.testing.assert_array_equal(stations.latitude, [17.1167, -14.3167, 30.1831])
    np.testing.assert_array_equal(stations.longitude, [-61.7833, -170.7667, -97.6797])
    np.testing.assert_array_equal(stations.elevation_m, [10.1, np.nan, 146.0])
    assert stations.names == ("ST JOHNS COOLIDGE FLD", "AASUFOU", "AUSTIN-BERGSTROM INTL AP")
    assert stations.distance_m is None
    assert inventory.ids == ("ACW00011604", "USW00013904", "USW00013904")
    assert inventory.elements == ("PRCP", "PRCP", "TMAX")
    np.testing.assert_array_equal(inventory.first_year, [1949, 1942, 1942])
    np.testing.assert_array_equal(inventory.last_year, [1949, 2026, 2026])
    assert inventory.first_year.dtype == np.int64
    with pytest.raises(AttributeError):
        stations.ids = ()  # type: ignore[misc]
    assert not stations.latitude.flags.writeable


def test_parse_refusals(tmp_path: Path) -> None:
    # Arrange
    duplicate = _write(tmp_path / "dup.txt", [_station_line("USW00000001", 30.0, -97.0, "A")] * 2)
    malformed = _write(tmp_path / "bad.txt", ["USW00000001  thirty   -97.0000  100.0    A"])
    bad_inventory = _write(tmp_path / "inv.txt", [_inventory_line("USW00000001", 30.0, -97.0, "PRCP", 2000, 1990)])

    # Act / Assert
    with pytest.raises(ValueError, match="twice"):
        read_ghcn_stations(duplicate)
    with pytest.raises(ValueError, match="line 1"):
        read_ghcn_stations(malformed)
    with pytest.raises(ValueError, match="precedes"):
        read_ghcn_inventory(bad_inventory)


def _region(tmp_path: Path) -> tuple[StationTable, InventoryTable]:
    # Four stations on the 30 N parallel east of -97: B and C mirror each other about the target meridian, so they
    # tie in distance; D is farthest; A is nearest but holds no PRCP; E has PRCP with too short a span.
    rows = [("USC0000000A", 30.0, -97.01, "A"), ("USC0000000C", 30.0, -96.9, "C"), ("USC0000000B", 30.0, -97.1, "B"),
            ("USC0000000D", 30.0, -96.5, "D"), ("USC0000000E", 30.0, -97.02, "E")]
    stations = read_ghcn_stations(_write(tmp_path / "s.txt", [_station_line(*row) for row in rows]))
    inventory = read_ghcn_inventory(_write(tmp_path / "i.txt", [
        _inventory_line("USC0000000A", 30.0, -97.01, "TMAX", 1900, 2020),
        _inventory_line("USC0000000B", 30.0, -97.1, "PRCP", 1950, 2020),
        _inventory_line("USC0000000C", 30.0, -96.9, "PRCP", 1950, 2020),
        _inventory_line("USC0000000D", 30.0, -96.5, "PRCP", 2001, 2020),
        _inventory_line("USC0000000E", 30.0, -97.02, "PRCP", 2010, 2020),
    ]))
    return stations, inventory


def test_nearest_order_and_ties(tmp_path: Path) -> None:
    # Arrange
    stations, inventory = _region(tmp_path)

    # Act
    nearest = nearest_stations(stations, inventory, -97.0, 30.0, count=20, min_years=20)
    first_two = nearest_stations(stations, inventory, -97.0, 30.0, count=2, min_years=20)

    # Assert: B and C tie (mirrored), broken by id; D (20 years, 2001-2020 inclusive) qualifies; A and E do not
    assert nearest.ids == ("USC0000000B", "USC0000000C", "USC0000000D")
    assert nearest.distance_m[0] == nearest.distance_m[1]
    assert np.all(np.diff(nearest.distance_m) >= 0)
    assert first_two.ids == ("USC0000000B", "USC0000000C")
    assert nearest.names == ("B", "C", "D")


def test_min_years_filter(tmp_path: Path) -> None:
    # Arrange
    stations, inventory = _region(tmp_path)

    # Act
    strict = nearest_stations(stations, inventory, -97.0, 30.0, min_years=21)
    loose = nearest_stations(stations, inventory, -97.0, 30.0, min_years=1)
    temperature = nearest_stations(stations, inventory, -97.0, 30.0, element="TMAX", min_years=100)

    # Assert: the span is last - first + 1 years
    assert strict.ids == ("USC0000000B", "USC0000000C")
    assert loose.ids == ("USC0000000E", "USC0000000B", "USC0000000C", "USC0000000D")
    assert temperature.ids == ("USC0000000A",)
    with pytest.raises(ValueError, match="count"):
        nearest_stations(stations, inventory, -97.0, 30.0, count=0)
    with pytest.raises(ValueError, match="min_years"):
        nearest_stations(stations, inventory, -97.0, 30.0, min_years=0)
    with pytest.raises(ValueError, match="latitude"):
        nearest_stations(stations, inventory, -97.0, 91.0)
    with pytest.raises(ValueError, match="longitude"):
        nearest_stations(stations, inventory, float("nan"), 30.0)
    with pytest.raises(TypeError, match="stations"):
        nearest_stations(inventory, inventory, -97.0, 30.0)  # type: ignore[arg-type]


def test_geodesic_distance_hand_value(tmp_path: Path) -> None:
    # Arrange: Austin-Bergstrom from a point in Dallas, checked against pyproj's WGS84 inverse directly
    pyproj = pytest.importorskip("pyproj")
    stations_file = tmp_path / "ghcnd-stations.txt"
    stations_file.write_text(STATIONS, encoding="utf-8")
    inventory_file = tmp_path / "ghcnd-inventory.txt"
    inventory_file.write_text(INVENTORY, encoding="utf-8")
    stations, inventory = read_ghcn_stations(stations_file), read_ghcn_inventory(inventory_file)

    # Act
    nearest = nearest_stations(stations, inventory, -96.797, 32.7767, count=1)

    # Assert
    _, _, expected = pyproj.Geod(ellps="WGS84").inv(-96.797, 32.7767, -97.6797, 30.1831)
    assert nearest.ids == ("USW00013904",)
    assert nearest.distance_m[0] == expected
    assert 295_000.0 < expected < 305_000.0


def test_fetch_metadata_without_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    import stochastics.records._common as common

    seen = []

    def fake_open(request, timeout):
        seen.append(request.full_url)
        return _Response(b"payload")

    monkeypatch.setattr(common, "open_https", fake_open)

    # Act
    stations, inventory = fetch_ghcn_metadata(tmp_path / "meta")

    # Assert: the metadata files sit beside the per-station directory, not inside it
    assert seen == ["https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt",
                    "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt"]
    assert stations == tmp_path / "meta" / "ghcnd-stations.txt" and stations.read_bytes() == b"payload"
    assert inventory == tmp_path / "meta" / "ghcnd-inventory.txt"
    fetch_ghcn_metadata(tmp_path / "other", base_url="https://example.org/ghcn/daily/")
    assert seen[-1] == "https://example.org/ghcn/daily/ghcnd-inventory.txt"


class _Response:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None
