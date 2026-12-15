"""stochastics.domain.watershed: GeoJSON in, SLAM's all-touched cell mask out."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("shapely")
pytest.importorskip("pyproj")

import shapely  # noqa: E402
from shapely.geometry import MultiPolygon, Polygon, box  # noqa: E402

from stochastics.domain import Watershed, WatershedMask, read_watershed, watershed_mask  # noqa: E402
from stochastics.domain.watershed import equal_area_square_kilometres  # noqa: E402

LATITUDE = 30.0 + 0.5 * np.arange(8)
LONGITUDE = -100.0 + 0.5 * np.arange(10)
SQUARE = {"type": "Polygon", "coordinates": [[[-98.9, 31.1], [-97.9, 31.1], [-97.9, 32.1], [-98.9, 32.1], [-98.9, 31.1]]]}


def test_reads_every_geojson_shape(tmp_path) -> None:
    feature = {"type": "Feature", "properties": {}, "geometry": SQUARE}
    collection = {"type": "FeatureCollection", "features": [feature, feature]}
    path = tmp_path / "watershed.geojson"
    path.write_text(json.dumps(collection), encoding="utf-8")
    assert len(read_watershed(path).geometries) == 2
    assert len(read_watershed(str(path)).geometries) == 2
    assert read_watershed(feature).geometries[0].equals(shapely.geometry.shape(SQUARE))
    assert read_watershed(SQUARE).bounds == (-98.9, 31.1, -97.9, 32.1)
    multi = {"type": "MultiPolygon", "coordinates": [SQUARE["coordinates"]]}
    assert isinstance(read_watershed(multi).geometries[0], MultiPolygon)


def test_accepts_only_longitude_latitude() -> None:
    named = dict(SQUARE, crs={"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}})
    assert read_watershed(named).geometries
    projected = dict(SQUARE, crs={"type": "name", "properties": {"name": "EPSG:3857"}})
    with pytest.raises(ValueError, match="EPSG:3857"):
        read_watershed(projected)
    with pytest.raises(ValueError, match="named crs"):
        read_watershed(dict(SQUARE, crs="EPSG:4326"))


@pytest.mark.parametrize("document", [
    {"type": "Point", "coordinates": [0, 0]},
    {"type": "FeatureCollection", "features": []},
    {"type": "Feature", "geometry": None},
    {"coordinates": []},
])
def test_refuses_what_is_not_a_polygon(document) -> None:
    with pytest.raises(ValueError):
        read_watershed(document)


def test_refuses_other_sources() -> None:
    with pytest.raises(TypeError, match="GeoJSON"):
        read_watershed([])


def test_watershed_validates_its_geometries() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Watershed(())
    with pytest.raises(ValueError, match="Polygon"):
        Watershed((shapely.geometry.Point(0, 0),))
    with pytest.raises(ValueError, match="longitudes and latitudes"):
        Watershed((box(0, 0, 200, 1),))


def test_watershed_round_trips_through_geojson() -> None:
    watershed = read_watershed(SQUARE)
    again = read_watershed(watershed.to_geojson())
    assert again.geometries[0].equals_exact(watershed.geometries[0], 0)


def test_equal_area_matches_the_ellipsoidal_area() -> None:
    from pyproj import Geod

    square = box(-98.0, 35.0, -97.0, 36.0)
    expected = abs(Geod(ellps="WGS84").geometry_area_perimeter(square)[0]) / 1e6
    assert equal_area_square_kilometres([square]) == pytest.approx(expected, rel=1e-6)
    assert equal_area_square_kilometres([square, square, Polygon()]) == pytest.approx(2 * expected, rel=1e-6)
    assert Watershed((square,)).area_square_kilometres == equal_area_square_kilometres([square])


def test_mask_burns_every_touched_cell_and_crops_to_the_bounds() -> None:
    mask = watershed_mask(read_watershed(SQUARE), LATITUDE, LONGITUDE)
    # Cell centres inside [-98.9, -97.9] x [31.1, 32.1] are the crop; every cell is touched.
    np.testing.assert_array_equal(mask.latitude, [31.5, 32.0])
    np.testing.assert_array_equal(mask.longitude, [-98.5, -98.0])
    np.testing.assert_array_equal(mask.values, np.ones((2, 2)))
    assert mask.cell_count == 4
    np.testing.assert_array_equal(mask.flat_indices, [0, 1, 2, 3])
    full = watershed_mask(read_watershed(SQUARE), LATITUDE, LONGITUDE, crop=False)
    assert full.shape == (8, 10)
    # A polygon edge touches the cells of rows 2 to 4 and columns 2 to 4 (cell edges at 0.25 offsets).
    assert full.cell_count == 9


def test_mask_drops_cells_missing_or_negative_at_any_stamp() -> None:
    precipitation = np.ones((3, LATITUDE.size, LONGITUDE.size), dtype=np.float32)
    precipitation[1, 3, 3] = np.nan
    precipitation[2, 4, 4] = -1.0
    mask = watershed_mask(read_watershed(SQUARE), LATITUDE, LONGITUDE, precipitation)
    np.testing.assert_array_equal(mask.values, [[np.nan, 1.0], [1.0, np.nan]])
    with pytest.raises(ValueError, match="shape"):
        watershed_mask(read_watershed(SQUARE), LATITUDE, LONGITUDE, precipitation[:, :-1])


def test_mask_refuses_a_missed_grid_and_bad_arguments() -> None:
    far = read_watershed({"type": "Polygon", "coordinates": [[[10, 10], [11, 10], [11, 11], [10, 10]]]})
    with pytest.raises(ValueError, match="cover no grid"):
        watershed_mask(far, LATITUDE, LONGITUDE)
    with pytest.raises(TypeError, match="Watershed"):
        watershed_mask(SQUARE, LATITUDE, LONGITUDE)
    with pytest.raises(ValueError, match="latitude"):
        watershed_mask(read_watershed(SQUARE), [31.0], LONGITUDE)


def test_mask_record_validates_its_arrays() -> None:
    with pytest.raises(ValueError, match="shape"):
        WatershedMask(np.ones((2, 2)), [0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="1.0 inside"):
        WatershedMask(np.zeros((1, 2)), [0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="no cell"):
        WatershedMask(np.full((1, 2), np.nan), [0.0], [0.0, 1.0])
    mask = WatershedMask([[1.0, np.nan]], [0.0], [0.0, 1.0])
    assert not mask.values.flags.writeable


@pytest.mark.parametrize(("latitude", "longitude", "name"), [
    (LATITUDE[::-1].copy(), LONGITUDE, "latitude"),
    (LATITUDE, LONGITUDE[::-1].copy(), "longitude"),
    (np.r_[LATITUDE[:3], LATITUDE[2:]], LONGITUDE, "latitude"),
])
def test_mask_refuses_axes_that_do_not_strictly_ascend(latitude: np.ndarray, longitude: np.ndarray,
                                                        name: str) -> None:
    # A descending axis would rasterize the watershed onto the mirrored rows: refused, never shifted.
    with pytest.raises(ValueError, match=f"{name} must strictly ascend"):
        watershed_mask(read_watershed(SQUARE), latitude, longitude)
