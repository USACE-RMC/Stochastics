"""Barriers to transposition: the permitted polygon and ecoregion labels."""

from __future__ import annotations

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")
pytest.importorskip("pyogrio")
pytest.importorskip("pyproj")

from stochastics.geometry import Polygon  # noqa: E402
from stochastics.domain.grow import barrier  # noqa: E402

KM = 1000.0
"""One kilometre, the side of every synthetic cell."""


def box(min_x: float, min_y: float, max_x: float, max_y: float):
    """A shapely box given in kilometres, in metres."""
    return shapely.box(min_x * KM, min_y * KM, max_x * KM, max_y * KM)


def write_layer(path, boxes, codes, field: str, crs: str) -> None:
    """Write one polygon per box with its code to a shapefile."""
    from pyogrio.raw import write

    write(str(path), shapely.to_wkb(np.array(boxes, dtype=object)), [np.array(codes, dtype=object)], [field],
          driver="ESRI Shapefile", geometry_type="Polygon", crs=crs)


def test_the_permitted_polygon_drops_small_parts_fills_small_holes_and_winds_its_rings():
    # Arrange: a 10 km square with a 4 km2 lake and a 0.25 km2 gap, and a 0.25 km2 island beside it
    square = shapely.Polygon(shapely.box(0, 0, 10 * KM, 10 * KM).exterior,
                             [box(2, 2, 4, 4).exterior, box(6, 6, 6.5, 6.5).exterior])
    geometry = shapely.MultiPolygon([square, box(12, 0, 12.5, 0.5)])

    # Act
    permitted = barrier.permitted_polygon(geometry, min_part_km2=1.0)

    # Assert: the square's outer ring counter-clockwise, the lake clockwise, nothing else
    assert isinstance(permitted, Polygon)
    assert [ring.signed_area > 0.0 for ring in permitted.rings] == [True, False]
    assert permitted.area == pytest.approx((100.0 - 4.0) * KM * KM)
    assert not permitted.contains(3 * KM, 3 * KM) and permitted.contains(6.25 * KM, 6.25 * KM)


def test_read_units_keeps_only_the_named_codes_reprojected_from_the_declared_crs(tmp_path):
    # Arrange: three one-degree cells in longitude and latitude; two are named
    path = tmp_path / "units.shp"
    cells = [shapely.box(-122.0, 47.0, -121.0, 48.0), shapely.box(-121.0, 47.0, -120.0, 48.0),
             shapely.box(-120.0, 47.0, -119.0, 48.0)]
    write_layer(path, cells, ["1711", "1702", "1708"], "huc4", "EPSG:4326")
    from pyproj import Transformer

    to_albers = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    centres = [to_albers.transform(longitude, 47.5) for longitude in (-121.5, -120.5, -119.5)]

    # Act
    units = barrier.read_units(path, field="huc4", codes=["1711", "1708"])

    # Assert
    assert [units.contains(shapely.Point(x, y)) for x, y in centres] == [True, False, True]
    with pytest.raises(ValueError, match="1709"):
        barrier.read_units(path, field="huc4", codes=["1711", "1709"])


def test_label_returns_the_containing_polygons_field_and_empty_outside(tmp_path):
    # Arrange: two neighbouring ecoregions in the target CRS
    path = tmp_path / "ecoregions.shp"
    write_layer(path, [box(0, 0, 10, 10), box(10, 0, 20, 10)], ["2", "4"], "US_L3CODE", "EPSG:5070")

    # Act
    labels = barrier.label(np.array([5.0, 15.0, 25.0]) * KM, np.array([5.0, 5.0, 5.0]) * KM, path, field="US_L3CODE")

    # Assert
    assert labels.tolist() == ["2", "4", ""]


def test_units_of_reads_the_named_units_and_joins_the_basin_only_when_asked(tmp_path):
    # Arrange: two 10 km cells, one named, and a basin straddling the named cell's east side
    path = tmp_path / "units.shp"
    write_layer(path, [box(0, 0, 10, 10), box(10, 0, 20, 10)], ["A", "B"], "code", "EPSG:5070")
    basin = box(8, 4, 12, 6)
    spec = {"layer": str(path), "field": "code", "codes": ["A"]}

    # Act
    alone = barrier.units_of(spec, basin)
    joined = barrier.units_of(spec | {"union_basin": True}, basin)

    # Assert
    assert alone.area == pytest.approx(100.0 * KM * KM)
    assert joined.area == pytest.approx((100.0 + 4.0) * KM * KM)


def _layer(folder, codes, crs="EPSG:5070"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "WBDHU4.shp"
    write_layer(path, [box(0, 0, 10, 10), box(10, 0, 20, 10)], codes, "huc4", crs)
    return path


def test_two_barriers_are_the_same_when_their_layer_content_field_codes_and_basin_rule_agree(tmp_path):
    # Arrange: the layer planned on, and a byte-for-byte copy of it in another folder
    planned_layer = _layer(tmp_path / "a", ["1711", "1708"])
    copy = tmp_path / "b"
    copy.mkdir()
    for part in planned_layer.parent.iterdir():
        (copy / part.name).write_bytes(part.read_bytes())
    planned = barrier.identified({"layer": str(planned_layer), "field": "huc4", "codes": ["1711", "1708"]})
    moved = str(copy / "WBDHU4.shp")

    # Act / Assert: the folder and the codes' order do not matter; a code, the field or the basin rule does
    assert barrier.differences(planned, {"layer": moved, "field": "huc4", "codes": ["1708", "1711"], "union_basin": False}) == []
    assert barrier.differences(planned, {"layer": moved, "field": "huc4", "codes": ["1708"]}) == ["codes"]
    assert barrier.differences(planned, {"layer": moved, "field": "huc2", "codes": ["1711", "1708"], "union_basin": True}) == [
        "field", "union_basin"]


def test_two_layers_of_one_file_name_but_other_content_are_two_barriers(tmp_path):
    # Arrange: WBDHU4.shp in two folders, the second with other unit codes in its attribute table
    planned = barrier.identified({"layer": str(_layer(tmp_path / "a", ["1711", "1708"])), "field": "huc4", "codes": ["1711"]})
    other = _layer(tmp_path / "b", ["1711", "1709"])

    # Act
    differ = barrier.differences(planned, {"layer": str(other), "field": "huc4", "codes": ["1711"]})

    # Assert
    assert differ == ["layer"]


def test_a_planned_barrier_without_its_layer_digest_is_refused_with_the_remedy(tmp_path):
    # Arrange: a barrier recorded before the layer's digest was
    layer = str(_layer(tmp_path / "a", ["1711", "1708"]))

    # Act / Assert
    with pytest.raises(ValueError, match="layer_sha256.*re-plan"):
        barrier.differences({"layer": layer, "field": "huc4", "codes": ["1711"]}, {"layer": layer, "field": "huc4", "codes": ["1711"]})


def test_a_layers_digest_covers_its_shapefile_companions(tmp_path):
    # Arrange
    layer = _layer(tmp_path / "a", ["1711", "1708"])
    before = barrier.layer_sha256(layer)

    # Act: change only the attribute table
    dbf = layer.with_suffix(".dbf")
    dbf.write_bytes(dbf.read_bytes()[:-1] + bytes(1))

    # Assert
    assert barrier.layer_sha256(layer) != before


def test_a_layers_digest_finds_companions_whose_names_differ_only_in_case(tmp_path):
    # Arrange: a shapefile whose attribute table is named in lower case
    layer = _layer(tmp_path / "a", ["1711", "1708"])
    dbf = layer.with_suffix(".dbf")
    lower = dbf.with_name(dbf.name.lower())
    dbf.rename(lower)
    before = barrier.layer_sha256(layer)

    # Act: change only that table
    lower.write_bytes(lower.read_bytes()[:-1] + bytes(1))

    # Assert
    assert barrier.layer_sha256(layer) != before
