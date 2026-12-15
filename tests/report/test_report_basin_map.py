"""The package's basin map: rating classes, the map document built from a study's own polygons, and deterministic SVG bytes."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from stochastics.study.report import basin_map as M

LON, LAT = -97.0, 32.5
"""The south-west corner of the toy watershed, degrees."""


def _square(lon: float, lat: float, size: float) -> list[list[float]]:
    """Return a closed square ring in longitude and latitude, counter-clockwise."""
    return [[lon, lat], [lon + size, lat], [lon + size, lat + size], [lon, lat + size], [lon, lat]]


def _feature_file(path: Path, rings: dict[str, list[list[float]]], field: str = "name") -> Path:
    """Write one GeoJSON FeatureCollection of polygons, each labelled in ``field``."""
    features = [{"type": "Feature", "properties": {field: name}, "geometry": {"type": "Polygon", "coordinates": [ring]}} for name, ring in rings.items()]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), "utf-8")
    return path


@pytest.fixture
def toy(tmp_path: Path) -> dict[str, Path]:
    """A watershed of two sub-basins, west and east halves, a sub-basin folder of the same, and a domain around them."""
    watershed = _feature_file(tmp_path / "watershed.geojson", {"basin": _square(LON, LAT, 0.2)})
    west = [[LON, LAT], [LON + 0.1, LAT], [LON + 0.1, LAT + 0.2], [LON, LAT + 0.2], [LON, LAT]]
    east = [[LON + 0.1, LAT], [LON + 0.2, LAT], [LON + 0.2, LAT + 0.2], [LON + 0.1, LAT + 0.2], [LON + 0.1, LAT]]
    subbasins = _feature_file(tmp_path / "subbasins.geojson", {"West": west, "East": east}, field="code")
    folder = tmp_path / "subbasins"
    folder.mkdir()
    _feature_file(folder / "West.geojson", {"West": west})
    _feature_file(folder / "East.geojson", {"East": east})
    domain = _feature_file(tmp_path / "domain.geojson", {"domain": _square(LON - 1.0, LAT - 1.0, 2.2)})
    return {"watershed": watershed, "subbasins": subbasins, "folder": folder, "domain": domain}


@pytest.mark.parametrize(("error", "letter"), [
    (0.0, "E"), (5.0, "E"), (-5.0, "E"), (5.0000001, "G"), (10.0, "G"), (-10.0, "G"),
    (10.0000001, "F"), (20.0, "F"), (-20.0, "F"), (20.0000001, "P"), (-250.0, "P"),
    (None, "–"), (math.nan, "–"), (math.inf, "–"),
])
def test_a_rating_class_bound_belongs_to_the_better_class(error, letter):
    # Act / Assert
    assert M.rating_class(error)[1] == letter


def test_the_map_document_is_built_from_a_studys_own_polygons_north_up(toy):
    pytest.importorskip("pyproj")
    pytest.importorskip("pyogrio")

    # Act
    document = M.map_document(toy["watershed"], toy["subbasins"], "code", toy["domain"])

    # Assert: the sub-basins in the file's order, the domain kept, no basin-model layers.
    assert list(document["subbasins"]) == ["West", "East"]
    assert document["domain"] and document["lakes"] == [] and document["elements"] == {} and document["gages"] == []
    assert document["units"] == "US survey feet" and "+proj=tmerc" in document["crs"]
    xs = [x for ring in document["boundary"] for x, _ in ring]
    ys = [y for ring in document["boundary"] for _, y in ring]
    # The watershed is 0.2 degrees wide at 32.6 N and 0.2 degrees tall, in feet, centred on the projection's origin.
    width = 0.2 * math.radians(1.0) * 6_371_000 * math.cos(math.radians(LAT + 0.1)) / (1200 / 3937)
    height = 0.2 * math.radians(1.0) * 6_371_000 / (1200 / 3937)
    assert max(xs) - min(xs) == pytest.approx(width, rel=0.01)
    assert max(ys) - min(ys) == pytest.approx(height, rel=0.01)
    assert abs(max(xs) + min(xs)) < 0.01 * width and abs(max(ys) + min(ys)) < 0.01 * height
    # North up: the western half lies west of the eastern half, and every coordinate is a whole foot.
    west_x = max(x for ring in document["subbasins"]["West"] for x, _ in ring)
    east_x = min(x for ring in document["subbasins"]["East"] for x, _ in ring)
    assert west_x == pytest.approx(east_x, abs=2)
    assert all(isinstance(v, int) for ring in document["boundary"] for point in ring for v in point)


def test_a_folder_of_subbasins_is_named_by_its_files_and_a_basin_alone_is_its_own_subbasin(toy):
    pytest.importorskip("pyproj")
    pytest.importorskip("pyogrio")

    # Act
    folder = M.map_document(toy["watershed"], toy["folder"])
    alone = M.map_document(toy["watershed"])

    # Assert
    assert sorted(folder["subbasins"]) == ["East", "West"]
    assert alone["subbasins"] == {"watershed": alone["boundary"]} and "domain" not in alone


def test_the_same_polygons_give_the_same_document_and_the_same_svg_bytes(toy):
    pytest.importorskip("pyproj")
    pytest.importorskip("pyogrio")

    # Arrange
    metrics = (("rec", "Record"), ("a14", "Atlas 14"))
    phases = (("p50", "0.5"), ("p10", "0.1"))
    ratings = {"West": {"rec": {"p50": 3.0, "p10": -12.0}}, "East": {"a14": {"p50": 25.0}}}

    # Act
    first = M.map_document(toy["watershed"], toy["subbasins"], "code", toy["domain"])
    second = M.map_document(toy["watershed"], toy["subbasins"], "code", toy["domain"])
    svg = [M.basin_map_svg(json.loads(json.dumps(d)), ratings={}, subbasin_ratings=ratings, metrics=metrics, phases=phases, tab_titles=("Reference", "AEP"),
                           note="A note.", id_prefix="qm") for d in (first, second)]

    # Assert
    assert json.dumps(first) == json.dumps(second)
    assert svg[0] == svg[1]
    assert 'class="sb s-recp50-e s-recp10-f s-a14p50-n s-a14p10-n"' in svg[0]
    assert 'class="sb s-recp50-n s-recp10-n s-a14p50-p s-a14p10-n"' in svg[0]
    assert '<span>Reference</span>' in svg[0] and '<p class="note">A note.</p>' in svg[0]
    assert 'id="qm-m-rec" checked' in svg[0] and 'id="qm-ph-p50" checked' in svg[0]
    assert "Gage key" not in svg[0] and "USGS stream gage" not in svg[0]


def test_a_basin_only_map_draws_the_domain_outline_and_fits_both(toy):
    pytest.importorskip("pyproj")
    pytest.importorskip("pyogrio")

    # Arrange
    document = M.map_document(toy["watershed"], domain=toy["domain"])

    # Act
    plain = M.basin_map_svg(document)
    outlined = M.basin_map_svg(document, show_domain=True)

    # Assert: the domain is drawn only on request, under the watershed, with its legend entry, and the map's scale shrinks to fit it.
    assert 'class="dm"' not in plain and "Transposition domain" not in plain
    assert outlined.index('class="dm"') < outlined.index('class="wb"') and "Transposition domain</li>" in outlined
    assert re.search(r">(\d+) mi<", plain).group(1) != re.search(r">(\d+) mi<", outlined).group(1)


def test_the_scale_bar_takes_the_longest_round_length_that_fits():
    # Arrange: a watershed 100 miles wide.
    feet = 100 * 5280
    document = {"boundary": [[[0, 0], [feet, 0], [feet, feet], [0, feet]]], "subbasins": {}}

    # Act
    block = M.basin_map_svg(document)

    # Assert: three tenths of 100 miles is 30, so the bar is 20 miles.
    assert ">20 mi<" in block
