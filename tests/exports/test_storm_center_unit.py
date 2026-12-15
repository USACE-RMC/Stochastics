"""The storm-centre unit is required wherever a centre is written.

storm-cloud catalogs write storm centres in US survey feet; the Duwamish HEC-HMS model writes them in metres, as SHG
coordinates (``SST_normalized.met``: ``Storm Center X-coordinate: -1950000``). A default would place one of the two
silently in the wrong unit, so no writer has one.
"""

from __future__ import annotations

import pytest

from stochastics.exports.hms_grid import storm_center_from_lonlat
from stochastics.exports.storms_csv import crs_sidecar, storms_rows_from_recipe


def test_no_writer_has_a_default_unit() -> None:
    with pytest.raises(TypeError, match="unit"):
        storm_center_from_lonlat(-122.0, 47.4)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="storm_center_unit"):
        crs_sidecar(source_crs="EPSG:5070")  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="storm_center_unit"):
        storms_rows_from_recipe(None, grid=None, storm_paths=[], basin_path="b",  # type: ignore[call-arg]
                                watershed_anchor=(0, 0))


def test_metre_centres_are_the_shg_coordinates_of_the_duwamish_model() -> None:
    pytest.importorskip("pyproj")
    from pyproj import Transformer

    from stochastics.exports.hms_grid import STORM_CENTER_UNITS

    # Arrange: the Duwamish model's own storm centre, an SHG (EPSG:5070) point in metres.
    x, y = -1950000.0, 2926000.0

    # Act: the transformation storms_rows_from_recipe applies from an EPSG:5070 catalog grid in metres.
    to_hms = Transformer.from_crs("EPSG:5070", STORM_CENTER_UNITS["metre"], always_xy=True)
    metres = to_hms.transform(x, y)
    feet = Transformer.from_crs("EPSG:5070", STORM_CENTER_UNITS["us-survey-foot"], always_xy=True).transform(x, y)

    # Assert: metres leave the model's centre where it is; feet would move it by a factor of 3.28.
    assert metres == pytest.approx((x, y), abs=1e-6)
    assert feet[0] == pytest.approx(x / 0.304800609601219, rel=1e-9)


def test_the_sidecar_names_the_unit_given() -> None:
    assert crs_sidecar(source_crs="EPSG:5070", storm_center_unit="metre")["linear_unit"] == "metre"
    assert crs_sidecar(source_crs="EPSG:5070", storm_center_unit="us-survey-foot")["linear_unit"] == "US survey foot"
    with pytest.raises(ValueError, match="unit"):
        crs_sidecar(source_crs="EPSG:5070", storm_center_unit="feet")
