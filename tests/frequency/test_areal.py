"""Tests for the mask-weighted Atlas 14 areal averaging."""

from __future__ import annotations

import hashlib
import math
import pathlib

import numpy as np
import pytest

from stochastics.frequency.areal import areal_average, read_crs84_rings
from stochastics.frequency.atlas14 import PointDdfTable

ASSETS = pathlib.Path(__file__).resolve().parent / "assets"
BLAKELY_BOUNDARY = ASSETS / "blakely-watershed-boundary.geojson"


def make_point(latitude: float, longitude: float, value: float, *, spread: float = 1.0,
               metadata: dict[str, str] | None = None) -> PointDdfTable:
    """Build a constant synthetic point table with distinct mean and bounds."""
    durations = (24.0, 48.0)
    aeps = (0.5, 0.01)
    shape = (len(durations), len(aeps))
    fill = tuple(tuple(float(value) for _ in range(shape[1])) for _ in range(shape[0]))
    low = tuple(tuple(float(value - spread) for _ in range(shape[1])) for _ in range(shape[0]))
    high = tuple(tuple(float(value + spread) for _ in range(shape[1])) for _ in range(shape[0]))
    return PointDdfTable(latitude=latitude, longitude=longitude, series="ams", units="english",
                         durations_hours=durations, aeps=aeps, mean=fill, upper=high, lower=low,
                         metadata=metadata if metadata is not None else {"volume_version": "synthetic"},
                         fingerprint="synthetic")


def rectangle(lon0: float, lon1: float, lat0: float, lat1: float):
    """Build one counter-clockwise rectangle ring pair (no closing vertex)."""
    xs = np.array([lon0, lon1, lon1, lon0], dtype=np.float64)
    ys = np.array([lat0, lat0, lat1, lat1], dtype=np.float64)
    return [(xs, ys)]


def test_two_cell_weights_are_cosine_corrected_shoelace_fractions():
    """A rectangle over one full and one half cell weighs them 2:1 after the
    equal-latitude cosine correction, and depths average accordingly."""
    served: dict[tuple[float, float], float] = {}

    def fetch(latitude: float, longitude: float) -> PointDdfTable:
        value = 3.0 if longitude < 1.0 else 6.0
        served[(latitude, longitude)] = value
        return make_point(latitude, longitude, value)

    table = areal_average(rectangle(0.0, 1.5, 0.0, 1.0), fetch, cell_size_degrees=1.0)
    assert len(table.weights) == 2
    # Both centers sit at latitude 0.5, so the cosine correction cancels: 1.0 and 0.5 normalize to 2/3 and 1/3
    assert table.weights == pytest.approx((2.0 / 3.0, 1.0 / 3.0))
    assert table.mean[0, 0] == pytest.approx(2.0 / 3.0 * 3.0 + 1.0 / 3.0 * 6.0)
    assert served, "the fetcher was never called"


def test_cosine_correction_downweights_higher_latitude_cells():
    """Two equal-fraction cells at different latitudes weigh by cos(latitude)."""
    def fetch(latitude: float, longitude: float) -> PointDdfTable:
        return make_point(latitude, longitude, 10.0 if latitude < 50.0 else 20.0)

    table = areal_average(rectangle(0.0, 1.0, 49.0, 51.0), fetch, cell_size_degrees=1.0)
    low, high = math.cos(math.radians(49.5)), math.cos(math.radians(50.5))
    expected_low = low / (low + high)
    assert table.weights == pytest.approx((expected_low, 1.0 - expected_low))
    assert table.mean[0, 0] == pytest.approx(expected_low * 10.0 + (1.0 - expected_low) * 20.0)


def test_the_weight_fingerprint_follows_the_documented_recipe():
    """Contracts Section 15.2 states the recipe as implemented: the
    SHA-256 of a whitespace-free JSON array of ``"%.17g"`` strings, one per weight in cell order."""
    table = areal_average(rectangle(0.0, 1.5, 0.0, 1.0), lambda lat, lon: make_point(lat, lon, 3.0),
                          cell_size_degrees=1.0)
    text = "[" + ",".join('"%.17g"' % weight for weight in table.weights) + "]"
    assert text == '["0.66666666666666663","0.33333333333333331"]'
    assert table.weight_fingerprint == hashlib.sha256(text.encode("ascii")).hexdigest()


def test_bounds_average_with_the_same_weights():
    """Mean, lower, and upper all use one weight vector (bounds != bound of average)."""
    def fetch(latitude: float, longitude: float) -> PointDdfTable:
        return make_point(latitude, longitude, 5.0, spread=2.0)

    table = areal_average(rectangle(0.0, 2.0, 0.0, 1.0), fetch, cell_size_degrees=1.0)
    assert np.allclose(table.mean, 5.0)
    assert np.allclose(table.lower, 3.0)
    assert np.allclose(table.upper, 7.0)
    assert table.weight_fingerprint


def test_axis_mismatch_names_the_offending_cell():
    """A point whose axes differ from the first is refused with its location."""
    calls: list[float] = []

    def fetch(latitude: float, longitude: float) -> PointDdfTable:
        calls.append(longitude)
        point = make_point(latitude, longitude, 4.0)
        if len(calls) > 1:
            object.__setattr__(point, "aeps", (0.5, 0.002))
        return point

    with pytest.raises(ValueError, match="disagrees with"):
        areal_average(rectangle(0.0, 2.0, 0.0, 1.0), fetch, cell_size_degrees=1.0)


def test_provenance_records_every_sampled_vintage():
    # Regression: the table recorded the first sampled cell's dataset
    # only, so a boundary straddling two Atlas 14 volumes averaged both and named one. Each
    # entry holds the distinct values of every sampled cell, sorted and joined with "; ".
    west = {"volume_version": "NOAA Atlas 14 Volume 9 Version 2", "project_area": "Southeastern States",
            "data_type": "Precipitation depth", "time_series_type": "Annual maximum"}
    east = {"volume_version": "NOAA Atlas 14 Volume 8 Version 2", "project_area": "Midwestern States",
            "data_type": "Precipitation depth"}

    def fetch(latitude: float, longitude: float) -> PointDdfTable:
        return make_point(latitude, longitude, 4.0, metadata=west if longitude < 1.0 else east)

    table = areal_average(rectangle(0.0, 2.0, 0.0, 1.0), fetch, cell_size_degrees=1.0)

    assert dict(table.dataset) == {
        "data_type": "Precipitation depth",
        "project_area": "Midwestern States; Southeastern States",
        "time_series_type": "Annual maximum",
        "volume_version": "NOAA Atlas 14 Volume 8 Version 2; NOAA Atlas 14 Volume 9 Version 2",
    }
    # One vintage records its values unchanged, whatever the cell order.
    single = areal_average(rectangle(0.0, 2.0, 0.0, 1.0), lambda lat, lon: make_point(lat, lon, 4.0, metadata=west),
                           cell_size_degrees=1.0)
    assert dict(single.dataset) == dict(sorted(west.items()))


def test_boundary_coordinates_must_be_longitude_latitude_degrees(tmp_path):
    # Regression: ring pairs in projected metres were rasterized on a
    # degree grid spanning their extent, so a 2 km square asked for about 1.6e9 cells and the call
    # never returned. Coordinates outside longitude and latitude ranges are refused before any
    # rasterization or point request.
    def fetch(latitude: float, longitude: float) -> PointDdfTable:
        raise AssertionError("a projected boundary reached the point fetcher")

    projected = rectangle(500000.0, 500010.0, 4000000.0, 4000010.0)
    with pytest.raises(ValueError, match="longitude/latitude degrees"):
        areal_average(projected, fetch, cell_size_degrees=0.05)
    unfinished = [(np.array([0.0, 1.0, float("nan")]), np.array([0.0, 0.0, 1.0]))]
    with pytest.raises(ValueError, match="finite"):
        areal_average(unfinished, fetch, cell_size_degrees=0.05)
    # A GeoJSON file without a crs member is read as degrees, so its coordinates are checked too.
    target = tmp_path / "albers.geojson"
    target.write_text('{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": '
                      '[[[500000, 4000000], [500010, 4000000], [500010, 4000010], [500000, 4000000]]]}}',
                      encoding="utf-8")
    with pytest.raises(ValueError, match="longitude/latitude degrees"):
        areal_average(target, fetch, cell_size_degrees=0.05)


def test_blakely_staged_boundary_rings_load():
    """The committed CRS84 boundary loads with its closing vertices dropped."""
    rings = read_crs84_rings(BLAKELY_BOUNDARY)
    assert len(rings) >= 1
    xs, ys = rings[0]
    assert len(xs) > 100
    assert not (xs[0] == xs[-1] and ys[0] == ys[-1])
    assert -95.0 < xs.mean() < -92.0
    assert 34.0 < ys.mean() < 35.0


def test_rings_are_oriented_by_role_whatever_the_file_winding(tmp_path):
    # Regression: the rasterizer is winding-signed, and the reader passed
    # rings through as written, so a clockwise part of a multi-part boundary was subtracted and
    # silently dropped. Each ring is oriented by its GeoJSON role: exteriors
    # counter-clockwise, holes clockwise.
    ccw = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    cw_part = [[2, 0], [2, 1], [3, 1], [3, 0], [2, 0]]
    hole_ccw = [[2.25, 0.25], [2.75, 0.25], [2.75, 0.75], [2.25, 0.75], [2.25, 0.25]]
    target = tmp_path / "mixed.geojson"
    target.write_text('{"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": '
                      f'[[{ccw}], [{cw_part}, {hole_ccw}]]}}}}', encoding="utf-8")

    rings = read_crs84_rings(target)

    def signed_area(ring):
        xs, ys = ring
        return 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
    assert [signed_area(ring) for ring in rings] == pytest.approx([1.0, 1.0, -0.25])


def test_a_mixed_winding_multipart_boundary_keeps_every_part(tmp_path):
    ccw = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    cw_part = [[2, 0], [2, 1], [3, 1], [3, 0], [2, 0]]
    target = tmp_path / "mixed.geojson"
    target.write_text('{"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": '
                      f'[[{ccw}], [{cw_part}]]}}}}', encoding="utf-8")

    table = areal_average(target, lambda lat, lon: make_point(lat, lon, 10.0 if lon < 1.5 else 20.0),
                          cell_size_degrees=1.0)

    assert len(table.weights) == 2 and table.mean[0, 0] == pytest.approx(15.0)


def test_projected_geojson_is_refused(tmp_path):
    """A projected crs member is refused, pointing at the reprojecting readers."""
    target = tmp_path / "projected.geojson"
    target.write_text('{"type": "FeatureCollection", "crs": {"type": "name", "properties": '
                      '{"name": "EPSG:5070"}}, "features": [{"type": "Feature", "geometry": '
                      '{"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}}]}',
                      encoding="utf-8")
    with pytest.raises(ValueError, match="EPSG:5070"):
        read_crs84_rings(target)


def test_invalid_cell_size_is_refused():
    """Non-positive cell sizes are rejected before any computation."""
    with pytest.raises(ValueError, match="cell_size_degrees"):
        areal_average(rectangle(0.0, 1.0, 0.0, 1.0), lambda lat, lon: None, cell_size_degrees=0.0)  # type: ignore[arg-type,return-value]


def test_the_cell_plan_reproduces_the_blakely_weights_without_fetching():
    """sampling_cells gives the committed 153 cells and weight fingerprint, and fetches nothing."""
    from stochastics.frequency.areal import sampling_cells

    from blakely_pins import BLAKELY_WEIGHT_FINGERPRINT, ON_EXPORT_PLATFORM

    cells = sampling_cells(read_crs84_rings(BLAKELY_BOUNDARY))
    assert len(cells.latitudes) == 153
    if ON_EXPORT_PLATFORM:  # the weights carry the C runtime's cos (blakely_pins)
        assert cells.weight_fingerprint == BLAKELY_WEIGHT_FINGERPRINT
    assert max(cells.coverage) == 1.0 and abs(sum(cells.weights) - 1.0) < 1e-12
    # Cell-local clipped areas: the 80 cells wholly inside the boundary read exactly 1 (absolute
    # absolute-coordinate arithmetic left them up to 1 + 2.04e-10), and no partial cell exceeds 1.
    assert sum(f == 1.0 for f in cells.fractions) == 80
    assert all(0.0 < f <= 1.0 for f in cells.fractions)


def test_progress_counts_every_cell_and_starts_at_zero():
    """Progress reports (0, n) and then each completed cell."""
    seen = []
    rings = rectangle(-94.0, -93.9, 34.5, 34.6)
    table = areal_average(rings, lambda lat, lon: make_point(lat, lon, 1.0), progress=lambda c, t: seen.append((c, t)))
    total = len(table.weights)
    assert seen[0] == (0, total)
    assert seen[-1] == (total, total)
    assert [c for c, _ in seen] == list(range(total + 1))


def test_coverage_is_the_cell_share_inside_the_boundary():
    """A boundary covering a fifth of one cell reads coverage 0.2, not 1 (contracts Section 20.4)."""
    from stochastics.frequency.areal import sampling_cells

    cells = sampling_cells(rectangle(-93.99, -93.98, 34.5, 34.55))
    assert len(cells.coverage) == 1
    assert cells.coverage[0] == pytest.approx(0.2, rel=1e-9)
    assert cells.coverage[0] == cells.fractions[0]


def test_sampling_cells_weigh_a_fully_covered_cell_exactly_one():
    # A boundary of whole Atlas 14 cells near (-94, 34): every cell it covers lies wholly inside it, so its
    # fraction is exactly 1. Shoelace sums on absolute degree coordinates miss that by about 1e-8.
    from stochastics.frequency.areal import sampling_cells

    size = 1.0 / 120.0
    x0, y0 = -94.0 * 120.0, 34.0 * 120.0
    xs = np.array([x0 + 2, x0 + 7, x0 + 7, x0 + 2, x0 + 2]) * size
    ys = np.array([y0 + 3, y0 + 3, y0 + 9, y0 + 9, y0 + 3]) * size
    cells = sampling_cells([(xs, ys)], cell_size_degrees=size)
    fractions = np.asarray(cells.fractions)
    full = fractions > 0.5
    assert int(full.sum()) == 30
    assert np.all(fractions[full] == 1.0)
    assert np.all(np.asarray(cells.coverage)[full] == 1.0)
