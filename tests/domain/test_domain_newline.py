"""The transposition-domain GeoJSON has the same bytes on every platform."""

from stochastics.domain.domains import write_domain_geojson


def test_domain_geojson_ends_with_lf_only(tmp_path):
    path = tmp_path / "domains.geojson"
    write_domain_geojson(path, [])
    data = path.read_bytes()
    assert data.endswith(b"\n")
    assert b"\r" not in data
