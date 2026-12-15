"""Tests for HUC-2 detection against the bundled simplified WBD layer."""
import hashlib
import json
from importlib.resources import files
from pathlib import Path

import pytest

from stochastics.frequency.huc2 import detect_huc2, region_for_code

ASSETS = Path(__file__).resolve().parent / "assets"
BLAKELY = ASSETS / "blakely-watershed-boundary.geojson"
GRAPEVINE = ASSETS / "grapevine-boundary.geojson"


def test_blakely_is_in_the_lower_mississippi_region():
    """Blakely Mountain Dam's watershed lies wholly in region 08."""
    detection = detect_huc2(BLAKELY)
    assert detection.code == "08"
    assert detection.region == "LowerMississippi"
    assert detection.share > 0.99


def test_blakely_does_not_warn_that_it_straddles_regions():
    """A share above 98% reads as wholly inside: the simplified layer moves borders by about 1 km."""
    detection = detect_huc2(BLAKELY)
    assert detection.share < 0.999
    assert detection.warnings == ()


def test_a_boundary_split_across_regions_warns_that_it_straddles():
    """A boundary well across a region border names the dominant region and its share."""
    from stochastics.frequency.areal import read_crs84_rings

    x, y = read_crs84_rings(BLAKELY)[0]
    shifted = [(x + 1.2, y)]  # about 57% in region 08
    detection = detect_huc2(shifted)
    assert detection.share <= 0.98
    assert any("straddles" in w for w in detection.warnings)


def test_grapevine_is_in_the_texas_gulf_region():
    """Grapevine's watershed lies in region 12."""
    assert detect_huc2(GRAPEVINE).code == "12"


def test_a_boundary_outside_the_conterminous_regions_has_no_region():
    """Outside 01–18 there is no region, with a warning that no areal-reduction table exists."""
    ring = ([-150.0, -149.9, -149.9, -150.0], [61.0, 61.0, 61.1, 61.1])
    detection = detect_huc2([ring])
    assert detection.code is None and detection.region is None
    assert any("areal-reduction" in w for w in detection.warnings)


def test_a_user_override_names_the_region_without_a_share():
    """A chosen code gives the asset's name and the ``Huc2Region`` member, with no measured share."""
    chosen = region_for_code("12")
    assert (chosen.code, chosen.region, chosen.share, chosen.warnings) == ("12", "TexasGulf", None, ())
    assert chosen.name


def test_an_unknown_region_code_is_refused_naming_the_valid_codes():
    """Only the 18 conterminous region codes are accepted."""
    with pytest.raises(ValueError, match="01, 02"):
        region_for_code("19")


def test_the_asset_provenance_matches_its_bytes():
    """The committed asset's checksum matches its manifest."""
    data = files("stochastics.frequency") / "data"
    manifest = json.loads((data / "wbd_huc2_conus.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((data / "wbd_huc2_conus.geojson").read_bytes()).hexdigest()
    assert digest == manifest["sha256"]


def test_a_coastal_boundary_reports_its_share_outside_the_regions_not_a_straddle():
    """A boundary partly over the Gulf lies in one region; the rest is outside the layer, not in another region."""
    import numpy as np

    from stochastics.frequency.huc2 import detect_huc2

    ring = (np.array([-94.9, -94.7, -94.7, -94.9]), np.array([28.9, 28.9, 29.3, 29.3]))
    detection = detect_huc2([ring])
    assert detection.code == "12"
    assert len(detection.warnings) == 1
    warning = detection.warnings[0]
    assert "straddles" not in warning
    assert "lies outside HUC-2 regions 01–18" in warning and "12 holds 18.7%" in warning
