"""Tests for the storm thumbnail: file name, picture size and colour, and argument checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from stochastics.exports.thumbnails import THUMBNAIL_SCALE_MAXIMUM, thumbnail_file_name, write_storm_thumbnail

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a small accumulation grid in millimetres with its coordinates, NaN outside a corner."""
    longitude = -96.2 + (np.arange(40) + 0.5) / 120.0
    latitude = 38.1 + (np.arange(30) + 0.5) / 120.0
    rows, columns = np.meshgrid(np.arange(30), np.arange(40), indexing="ij")
    grid = 300.0 * np.exp(-((rows - 15) ** 2 + (columns - 20) ** 2) / 60.0)
    grid[:3, :4] = np.nan
    return grid, longitude, latitude


def _rings(longitude: np.ndarray, latitude: np.ndarray) -> dict[str, list[tuple[float, float]]]:
    """Return the three outlines of a thumbnail inside the grid."""
    def box(west: int, south: int, east: int, north: int) -> list[tuple[float, float]]:
        points = [(longitude[west], latitude[south]), (longitude[east], latitude[south]),
                  (longitude[east], latitude[north]), (longitude[west], latitude[north])]
        return points + points[:1]

    return {"valid_region": box(1, 1, 38, 28), "watershed": box(5, 5, 12, 10),
            "transposed_watershed": box(16, 12, 23, 17)}


def test_file_name_is_stormhubs() -> None:
    # Act / Assert
    assert thumbnail_file_name("12") == "12.thumbnail.png"
    assert THUMBNAIL_SCALE_MAXIMUM == 12.0
    with pytest.raises(ValueError):
        thumbnail_file_name("a/b")


def test_thumbnail_is_a_png(tmp_path: Path) -> None:
    # Arrange
    pytest.importorskip("matplotlib")
    grid, longitude, latitude = _grid()

    # Act
    path = write_storm_thumbnail(tmp_path / "1" / thumbnail_file_name("1"), accumulation=grid, longitude=longitude,
                                 latitude=latitude, units="mm", **_rings(longitude, latitude))

    # Assert
    data = path.read_bytes()
    assert data[:8] == PNG_SIGNATURE
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert 300 < width < 600 and 300 < height < 600


@pytest.mark.parametrize("changes", [
    {"units": "cm"}, {"scale_maximum": 0.0}, {"scale_maximum": True}, {"scale_maximum": np.True_},
    {"scale_maximum": np.float64(np.nan)}, {"scale_maximum": "12"}, {"longitude": np.zeros(40)},
    {"accumulation": np.zeros((3, 3))}, {"watershed": [(0.0, 0.0), (1.0, 1.0)]},
])
def test_thumbnail_refuses_malformed_arguments(changes: dict, tmp_path: Path) -> None:
    # Arrange
    grid, longitude, latitude = _grid()
    arguments = {"accumulation": grid, "longitude": longitude, "latitude": latitude, **_rings(longitude, latitude)}
    arguments.update(changes)

    # Act / Assert
    with pytest.raises(ValueError):
        write_storm_thumbnail(tmp_path / "t.png", **arguments)



@pytest.mark.parametrize("scale_maximum", [np.float32(12.0), np.float64(12.0), np.int64(12)])
def test_thumbnail_accepts_numpy_scale_maximum(scale_maximum: object, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: matplotlib refused, so the call stops at the drawing, after every argument check.
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    grid, longitude, latitude = _grid()

    # Act / Assert: the argument checks pass; only the missing extra stops the call.
    with pytest.raises(ImportError):
        write_storm_thumbnail(tmp_path / "t.png", accumulation=grid, longitude=longitude, latitude=latitude,
                              units="mm", scale_maximum=scale_maximum, **_rings(longitude, latitude))
