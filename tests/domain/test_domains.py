"""stochastics.domain.domains: the SIG test pieces, the SIM checks and GeoJSON out."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("shapely")
pytest.importorskip("pyproj")

from shapely.geometry import Polygon, box  # noqa: E402

from stochastics.domain import (  # noqa: E402
    SignificanceDomain,
    SimilarityDomain,
    SimilarityPValues,
    WatershedMask,
    domain_geojson,
    significance_domains,
    similarity_domains,
    write_domain_geojson,
)
from stochastics.domain.domains import _dilation_kernel, _flood_from, _rejects_any, _surviving  # noqa: E402

LATITUDE = 30.0 + 0.5 * np.arange(6)
LONGITUDE = -100.0 + 0.5 * np.arange(7)
MASK = WatershedMask(np.ones((2, 2)), LATITUDE[2:4], LONGITUDE[2:4])


def _p_values(total: np.ndarray, each: np.ndarray | None = None) -> SimilarityPValues:
    each = total / 4 if each is None else each
    return SimilarityPValues(l_location=each, l_coefficient_of_variation=each, l_skewness=each, l_kurtosis=each,
                             total=total, tested=~np.isnan(total))


def test_benjamini_hochberg_rejection() -> None:
    p_values = np.array([0.04, 0.5, 0.03, 0.9])
    # Sorted 0.03, 0.04, 0.5, 0.9 against 0.05 * k / 4: 0.0125, 0.025, 0.0375, 0.05 -> nothing rejected.
    assert not _rejects_any(p_values, 0.05)
    assert _rejects_any(p_values, 0.25)
    assert not _rejects_any(np.array([]), 0.05)
    kept, xs, ys = _surviving(np.array([0.0, 0.01, 0.4, np.nan, 0.6]), np.arange(5.0), np.arange(5.0) + 10, 0.05)
    np.testing.assert_array_equal(kept, [0.4, 0.6])
    np.testing.assert_array_equal(xs, [2.0, 4.0])
    np.testing.assert_array_equal(ys, [12.0, 14.0])


def test_flood_marks_the_start_and_its_connected_passes() -> None:
    grid = np.array([[1.0, 1.0, np.nan, 1.0], [np.nan, 0.0, np.nan, 1.0], [1.0, np.nan, 1.0, 1.0]])
    marked = _flood_from(grid.copy(), 1, 1)
    expected = np.array([[-1.0, -1.0, np.nan, 0.0], [np.nan, -1.0, np.nan, 0.0], [0.0, np.nan, 0.0, 0.0]])
    np.testing.assert_array_equal(marked, expected)


def test_dilation_kernel_origin_is_clamped() -> None:
    kernel, origin = _dilation_kernel(np.array([[1.0, np.nan, np.nan, 1.0]]))
    np.testing.assert_array_equal(kernel, [[True, False, False, True]])
    assert origin == (0, 1)
    assert _dilation_kernel(np.full((2, 2), np.nan)) == (pytest.approx(np.ones((1, 1))), (0, 0))


def test_significance_with_no_passing_anchor_draws_nothing() -> None:
    total = np.full((LATITUDE.size, LONGITUDE.size), np.nan)
    total[1:4, 2:5] = 0.0
    test = significance_domains(_p_values(total), LATITUDE, LONGITUDE, MASK, [0.05])
    assert test.domains[0].geometry is not None  # the home anchor alone is always a placement
    assert test.pass_flag.sum() == 0
    assert np.nansum(test.pass_count) == MASK.cell_count
    assert domain_geojson(test.domains)["features"][0]["properties"]["mode"] == "SIG"


def test_significance_checks_its_arguments() -> None:
    total = np.ones((LATITUDE.size, LONGITUDE.size))
    with pytest.raises(ValueError, match="levels"):
        significance_domains(_p_values(total), LATITUDE, LONGITUDE, MASK, [])
    with pytest.raises(ValueError, match="levels"):
        significance_domains(_p_values(total), LATITUDE, LONGITUDE, MASK, [1.5])
    with pytest.raises(TypeError, match="SimilarityPValues"):
        significance_domains(total, LATITUDE, LONGITUDE, MASK, [0.05])
    with pytest.raises(ValueError, match="grid"):
        significance_domains(_p_values(total), LATITUDE[:-1], LONGITUDE, MASK, [0.05])
    stray = WatershedMask(np.ones((2, 2)), LATITUDE[2:4] + 0.1, LONGITUDE[2:4])
    with pytest.raises(ValueError, match="north-west corner"):
        significance_domains(_p_values(total), LATITUDE, LONGITUDE, stray, [0.05])


def test_similarity_grows_on_a_uniform_surface_and_runs_dry() -> None:
    total = np.full((LATITUDE.size, LONGITUDE.size), np.nan)
    total[2:4, 2:4] = 1.0
    domains = similarity_domains(_p_values(total), LATITUDE, LONGITUDE, MASK, 3000.0, [100.0, 1.0, 200.0])
    # Sizes run in ascending order; the anchors run out during 100, so 200 is skipped.
    assert [domain.size_multiplier for domain in domains] == [1.0, 100.0]
    assert not domains[0].heap_exhausted and domains[1].heap_exhausted
    assert np.nanmax(domains[1].anchor_order) == 4
    with pytest.raises(ValueError, match="size_multipliers"):
        similarity_domains(_p_values(total), LATITUDE, LONGITUDE, MASK, 3000.0, [0.0])
    with pytest.raises(ValueError, match="positive"):
        similarity_domains(_p_values(total), LATITUDE, LONGITUDE, MASK, -1.0, [1.0])


def test_geojson_out(tmp_path) -> None:
    similar = SimilarityDomain(size_multiplier=2.0, geometry=box(-98, 31, -97, 32), area_square_kilometres=1.5,
                               area_ratio=2.25, anchor_p_values=np.zeros((1, 1)), anchor_order=np.zeros((1, 1)),
                               heap_exhausted=False)
    empty = SimilarityDomain(size_multiplier=4.0, geometry=Polygon(), area_square_kilometres=0.0, area_ratio=0.0,
                             anchor_p_values=np.zeros((1, 1)), anchor_order=np.zeros((1, 1)), heap_exhausted=True)
    missing = SignificanceDomain(significance_level=0.05, geometry=None, area_square_degrees=0.0, original_polygons=0)
    document = domain_geojson([similar, empty, missing])
    assert len(document["features"]) == 1
    feature = document["features"][0]
    assert feature["properties"] == {"area_mult": 2.0, "area_km2": 1.5, "area_ratio": 2.25, "mode": "SIM"}
    assert feature["geometry"]["type"] == "Polygon"
    path = write_domain_geojson(tmp_path / "out" / "domain.geojson", [similar])
    assert json.loads(path.read_text(encoding="utf-8")) == domain_geojson([similar])
    assert path.read_text(encoding="utf-8").endswith("}\n")
    with pytest.raises(TypeError, match="SimilarityDomain"):
        domain_geojson([similar.geometry])


def test_significance_levels_are_independent_unless_slam_compatible() -> None:
    each = np.random.RandomState(0).random_sample((LATITUDE.size, LONGITUDE.size)) ** 2 * 0.5
    p_values = SimilarityPValues(each, each, each, each, total=4 * each, tested=np.ones(each.shape, dtype=bool))
    both = significance_domains(p_values, LATITUDE, LONGITUDE, MASK, [0.25, 0.05])
    alone = significance_domains(p_values, LATITUDE, LONGITUDE, MASK, [0.05])
    np.testing.assert_array_equal(both.pass_flag[1], alone.pass_flag[0])
    np.testing.assert_array_equal(both.pass_count[1], alone.pass_count[0])
    chained = significance_domains(p_values, LATITUDE, LONGITUDE, MASK, [0.25, 0.05], compatibility="slam-compatible")
    np.testing.assert_array_equal(chained.pass_flag[0], both.pass_flag[0])
    # SLAM tests 0.05 only on the anchors 0.25 kept, which here passes fewer anchors.
    assert chained.pass_flag[1].sum() < both.pass_flag[1].sum()
    with pytest.raises(ValueError, match="compatibility"):
        significance_domains(p_values, LATITUDE, LONGITUDE, MASK, [0.05], compatibility="SLAM")


def test_domains_refuse_a_descending_latitude() -> None:
    total = np.ones((LATITUDE.size, LONGITUDE.size))
    north_up = LATITUDE[::-1].copy()
    with pytest.raises(ValueError, match="latitude must strictly ascend"):
        significance_domains(_p_values(total), north_up, LONGITUDE, MASK, [0.05])
    with pytest.raises(ValueError, match="latitude must strictly ascend"):
        similarity_domains(_p_values(total), north_up, LONGITUDE, MASK, 3000.0, [1.0])


@pytest.mark.parametrize("compatibility", ["corrected", "slam-compatible"])
def test_cells_covered_256_times_stay_in_the_domain_unless_slam_compatible(
        compatibility: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: a 16 x 16 watershed whose every placement passes, so many cells are covered 256 times.
    import rasterio.features

    latitude = 30.0 + 0.5 * np.arange(31)
    longitude = -100.0 + 0.5 * np.arange(31)
    mask = WatershedMask(np.ones((16, 16)), latitude[15:], longitude[:16])
    seen = []
    shapes = rasterio.features.shapes

    def capture(source, **kwargs):
        seen.append(np.array(source))
        return shapes(source, **kwargs)

    monkeypatch.setattr(rasterio.features, "shapes", capture)

    # Act
    test = significance_domains(_p_values(np.ones((31, 31))), latitude, longitude, mask, [0.05],
                                compatibility=compatibility)

    # Assert: SLAM's uint8 cast wraps a count of 256 to 0 and drops the cell; the corrected mode keeps it.
    count = np.nan_to_num(test.pass_count[0])  # the orientation of the rasterized grid
    wrapped = int(np.count_nonzero(count == 256))
    assert wrapped > 0
    dropped = int(np.count_nonzero((count > 0) & (seen[0] == 0)))
    assert dropped == (wrapped if compatibility == "slam-compatible" else 0)
