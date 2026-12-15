"""The Atlas 14 step reads a sub-basin from one polygon file of named features as well as from a folder of GeoJSON files."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from stochastics.study.sst_steps import atlas14


def _square(x0: float, y0: float, size: float) -> list[list[float]]:
    return [[x0, y0], [x0, y0 + size], [x0 + size, y0 + size], [x0 + size, y0], [x0, y0]]  # clockwise on purpose


def test_a_sub_basin_of_one_named_file_is_read_as_its_own_rings_in_degrees(tmp_path):
    # Arrange: two named features in one GeoJSON file, the second the one asked for
    path = tmp_path / "areas.geojson"
    features = [{"type": "Feature", "properties": {"name": name}, "geometry": {"type": "Polygon", "coordinates": [_square(x0, 40.0, 0.5)]}}
                for name, x0 in (("USGS 1", -105.0), ("USGS 2", -104.0))]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), "utf-8")
    study = SimpleNamespace(watershed=tmp_path / "basin.geojson", subbasins=path, subbasins_file=True, subbasin_field="name")

    # Act
    rings = atlas14.boundary(study, "USGS 2")

    # Assert: one exterior ring, counter-clockwise, its corners the feature's to within the reprojection round trip
    assert len(rings) == 1
    x, y = rings[0]
    assert x.size == 4 and np.allclose(sorted(set(np.round(x, 6))), [-104.0, -103.5]) and np.allclose(sorted(set(np.round(y, 6))), [40.0, 40.5])
    signed = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert signed > 0
