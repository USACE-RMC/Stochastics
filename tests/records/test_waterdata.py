"""NWIS readers and fetch on the USGS Water Data API profile: hand-written GeoJSON fixtures, no network."""

from __future__ import annotations

import io
import json
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

from stochastics.records import (
    NWIS_BASE_URL,
    NWIS_PROFILES,
    WATER_DATA_BASE_URL,
    fetch_nwis,
    read_nwis_daily,
    read_nwis_instantaneous,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "records"
DAILY = FIXTURES / "waterdata_daily_06752000.json"
CONTINUOUS = FIXTURES / "waterdata_continuous_06752000.json"
DAY = 864_000_000_000
HOUR = 36_000_000_000
FEB_27_2020 = 637183584000000000
CUBIC_FOOT = 0.3048 ** 3


def test_profiles_name_both_service_roots() -> None:
    # Assert
    assert NWIS_PROFILES == {"legacy": NWIS_BASE_URL, "waterdata": WATER_DATA_BASE_URL}
    assert WATER_DATA_BASE_URL == "https://api.waterdata.usgs.gov/ogcapi/v1"


def test_waterdata_daily_values_read_like_the_legacy_files() -> None:
    # Arrange / Act
    record = read_nwis_daily(DAILY, units="us")
    legacy = read_nwis_daily(FIXTURES / "nwis_dv_06752000.rdb", units="us")

    # Assert: the same days, gaps and values as the legacy fixtures; 1 March (null, ICE) and 2 March
    # (absent) are gaps; the statistic 00001 and parameter 00065 features are not selected
    assert record.time_basis == "local" and record.step_hours == 24.0
    assert record.calendar_ticks[0] == FEB_27_2020 and record.length == 6
    np.testing.assert_array_equal(record.valid["discharge"], [True, True, True, False, False, True])
    np.testing.assert_array_equal(record["discharge"][[0, 1, 2, 5]], [45.2, 46.0, 47.5, 50.0])
    np.testing.assert_array_equal(record.calendar_ticks, legacy.calendar_ticks)
    np.testing.assert_array_equal(record.valid["discharge"], legacy.valid["discharge"])
    assert record["discharge"].tobytes() == legacy["discharge"].tobytes()
    assert record.record_id == "usgs:06752000" and record.sources["site"] == "06752000"
    assert record.units["discharge"] == "cfs"


def test_waterdata_daily_values_filter_approval_qualifiers_and_series() -> None:
    # Arrange / Act
    si = read_nwis_daily(DAILY)
    approved = read_nwis_daily(DAILY, approved_only=True)
    measured = read_nwis_daily(DAILY, exclude_qualifiers=("ESTIMATED",))
    maximum = read_nwis_daily(DAILY, statistic="00001", units="us")
    stage = read_nwis_daily(DAILY, parameter="00065", units="us")

    # Assert
    assert si["discharge"][0] == 45.2 * CUBIC_FOOT and si.units["discharge"] == "m3/s"
    np.testing.assert_array_equal(approved.valid["discharge"], [True, True, True, False, False, False])
    np.testing.assert_array_equal(measured.valid["discharge"], [True, True, False, False, False, True])
    assert maximum.length == 1 and maximum["discharge"][0] == 51.0
    assert stage["gage_height"][0] == 3.12 and stage.units["gage_height"] == "ft"
    with pytest.raises(ValueError, match="no series for parameter 00010"):
        read_nwis_daily(DAILY, parameter="00010", parameter_units="degC")
    with pytest.raises(ValueError, match="statistic 00008"):
        read_nwis_daily(DAILY, statistic="00008")


def test_waterdata_documents_with_several_series_or_locations_are_refused(tmp_path: Path) -> None:
    # Arrange
    document = json.loads(DAILY.read_text(encoding="utf-8"))
    twin = json.loads(json.dumps(document["features"][0]))
    twin["properties"]["time_series_id"] = "999"
    twin["properties"]["time"] = "2020-03-04"
    several = tmp_path / "several.json"
    several.write_text(json.dumps(dict(document, features=[*document["features"], twin])), encoding="utf-8")
    elsewhere = json.loads(json.dumps(twin))
    elsewhere["properties"].update(time_series_id="150379", monitoring_location_id="USGS-06741510")
    places = tmp_path / "places.json"
    places.write_text(json.dumps(dict(document, features=[*document["features"], elsewhere])), encoding="utf-8")
    odd = json.loads(json.dumps(document))
    odd["features"][0]["properties"]["qualifier"] = 7
    bad_qualifier = tmp_path / "qualifier.json"
    bad_qualifier.write_text(json.dumps(odd), encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="ts_id="):
        read_nwis_daily(several)
    chosen = read_nwis_daily(several, ts_id="999", units="us")
    assert chosen.length == 1 and chosen["discharge"][0] == 45.2
    with pytest.raises(ValueError, match="several monitoring locations"):
        read_nwis_daily(places)
    with pytest.raises(ValueError, match="qualifier"):
        read_nwis_daily(bad_qualifier)


def test_waterdata_continuous_values_average_into_utc_hours() -> None:
    # Arrange / Act
    record = read_nwis_instantaneous(CONTINUOUS, units="us")
    legacy = read_nwis_instantaneous(FIXTURES / "nwis_iv_06752000.json", units="us")
    strict = read_nwis_instantaneous(CONTINUOUS, units="us", min_readings=2)
    approved = read_nwis_instantaneous(CONTINUOUS, units="us", approved_only=True)

    # Assert: 05:00Z and 05:30Z average to 15; 06:30Z is a null gap; 02:00-06:00 is 08:00Z; 07:00Z holds
    # no reading; the record equals the legacy reading of the same values
    start = FEB_27_2020 + 10 * DAY + 5 * HOUR
    assert record.time_basis == "utc" and record.calendar_ticks[0] == start
    np.testing.assert_array_equal(record.valid["discharge"], [True, True, False, True])
    np.testing.assert_array_equal(record["discharge"][[0, 1, 3]], [15.0, 30.0, 40.0])
    assert record["discharge"].tobytes() == legacy["discharge"].tobytes()
    np.testing.assert_array_equal(strict.valid["discharge"], [True, False, False, False])
    np.testing.assert_array_equal(approved.valid["discharge"], [True, False, False, False])


def test_waterdata_continuous_values_need_an_offset(tmp_path: Path) -> None:
    # Arrange
    document = json.loads(CONTINUOUS.read_text(encoding="utf-8"))
    document["features"][0]["properties"]["time"] = "2020-03-08T05:00:00"
    naive = tmp_path / "naive.json"
    naive.write_text(json.dumps(document), encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="UTC offset"):
        read_nwis_instantaneous(naive)


class _Response(io.BytesIO):
    """A context-manager response holding fixed bytes."""

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _page(features: list, next_href: str | None = None) -> bytes:
    """Return one Water Data API page in the published layout."""
    links = [{"rel": "self", "type": "application/geo+json", "href": "https://api.waterdata.usgs.gov/x"}]
    if next_href:
        links.append({"rel": "next", "type": "application/geo+json", "href": next_href})
    return json.dumps({"type": "FeatureCollection", "features": features, "numberReturned": len(features),
                       "links": links}).encode("utf-8")


def test_waterdata_fetch_follows_pages_and_merges_one_feature_collection(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: the daily fixture served as two pages joined by a next link
    import stochastics.records._common as common

    features = json.loads(DAILY.read_text(encoding="utf-8"))["features"]
    second = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items?f=json&offset=3&limit=3"
    seen = []

    def fake_open(request, timeout):
        seen.append(request.full_url)
        return _Response(_page(features[:3], second) if len(seen) == 1 else _page(features[3:]))

    monkeypatch.setattr(common, "open_https", fake_open)

    # Act
    path = fetch_nwis("06752000", "2020-02-27", "2020-03-03", tmp_path / "dv.json", page_size=3)
    record = read_nwis_daily(path, units="us")

    # Assert
    first = urllib.parse.urlsplit(seen[0])
    assert f"{first.scheme}://{first.netloc}{first.path}" == f"{WATER_DATA_BASE_URL}/collections/daily/items"
    assert urllib.parse.parse_qs(first.query) == {
        "f": ["json"], "monitoring_location_id": ["USGS-06752000"], "parameter_code": ["00060"],
        "datetime": ["2020-02-27/2020-03-03"], "limit": ["3"], "statistic_id": ["00003"]}
    assert seen[1] == second and len(seen) == 2
    merged = json.loads(path.read_text(encoding="utf-8"))
    assert merged["type"] == "FeatureCollection" and merged["features"] == features
    np.testing.assert_array_equal(record["discharge"], read_nwis_daily(DAILY, units="us")["discharge"])


def test_waterdata_fetch_splits_continuous_queries_by_year_and_guards_links(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    import stochastics.records._common as common

    seen = []
    pages = {"leave": _page([{"properties": {}}], "https://example.org/next")}

    def fake_open(request, timeout):
        seen.append(request.full_url)
        return _Response(pages.get("mode", _page([])))

    monkeypatch.setattr(common, "open_https", fake_open)

    # Act
    fetch_nwis("06752000", "2019-12-30", "2021-01-02", tmp_path / "iv.json", service="iv", profile="waterdata",
               api_key="KEY")

    # Assert: three calendar-year windows in UTC, no statistic, and no key in any URL
    windows = [urllib.parse.parse_qs(urllib.parse.urlsplit(url).query) for url in seen]
    assert [w["datetime"][0] for w in windows] == [
        "2019-12-30T00:00:00Z/2019-12-31T23:59:59Z", "2020-01-01T00:00:00Z/2020-12-31T23:59:59Z",
        "2021-01-01T00:00:00Z/2021-01-02T23:59:59Z"]
    assert all("statistic_id" not in w and "api_key" not in w for w in windows)
    assert not any("KEY" in url for url in seen)
    assert urllib.parse.urlsplit(seen[0]).path == "/ogcapi/v1/collections/continuous/items"
    assert json.loads((tmp_path / "iv.json").read_text(encoding="utf-8"))["features"] == []
    pages["mode"] = pages["leave"]
    with pytest.raises(ValueError, match="leaves"):
        fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "x.json", profile="waterdata")
    with pytest.raises(ValueError, match="GeoJSON only"):
        fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "x", profile="waterdata", format="rdb")
    with pytest.raises(ValueError, match="profile"):
        fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "x", profile="beta")
    with pytest.raises(ValueError, match="HTTPS"):
        fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "x", profile="waterdata",
                   base_url="http://api.waterdata.usgs.gov/ogcapi/v1")
    with pytest.raises(ValueError, match="end must not precede"):
        fetch_nwis("06752000", "2020-01-02", "2020-01-01", tmp_path / "x", profile="waterdata")
    with pytest.raises(ValueError, match="page_size"):
        fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "x", profile="waterdata", page_size=0)


def test_waterdata_api_key_travels_only_in_the_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: the first page's next link echoes the key as a query parameter, as a server might
    import stochastics.records._common as common

    key = "SECRET-KEY-123"
    second = f"https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items?offset=1&api_key={key}&f=json"
    seen = []

    def fake_open(request, timeout):
        seen.append((request.full_url, request.get_header("X-api-key"), request.get_header("User-agent")))
        return _Response(_page([{"properties": {}}], second) if len(seen) == 1 else _page([]))

    monkeypatch.setattr(common, "open_https", fake_open)

    # Act
    fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "dv.json", profile="waterdata", api_key=key)
    fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "anonymous.json", profile="waterdata")

    # Assert: the header on every keyed request, the key in no URL, the echoed parameter dropped
    assert [header for _, header, _ in seen] == [key, key, None]
    assert all(key not in url and "api_key" not in url for url, _, _ in seen)
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(seen[1][0]).query) == {"offset": ["1"], "f": ["json"]}
    assert all(agent.startswith("stochastics/") for _, _, agent in seen)


def test_waterdata_error_messages_never_carry_the_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: a next link to another host that embeds the key outside any api_key parameter, then a page
    # that is not a FeatureCollection
    import stochastics.records._common as common

    key = "SECRET-KEY-123"
    pages = [_page([{"properties": {}}], f"https://example.org/{key}/next?api_key={key}")]

    def fake_open(request, timeout):
        return _Response(pages[0])

    monkeypatch.setattr(common, "open_https", fake_open)

    # Act / Assert
    with pytest.raises(ValueError, match="leaves") as leaving:
        fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "x.json", profile="waterdata", api_key=key)
    pages[0] = json.dumps({"type": "Feature", "note": key}).encode("utf-8")
    with pytest.raises(ValueError, match="not a FeatureCollection") as odd:
        fetch_nwis("06752000", "2020-01-01", "2020-01-02", tmp_path / "x.json", profile="waterdata", api_key=key)
    for raised in (leaving.value, odd.value):
        assert key not in str(raised) and key not in repr(raised.args)


def test_legacy_profile_requests_are_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    import stochastics.records._common as common

    seen = []
    monkeypatch.setattr(common, "open_https", lambda request, timeout: seen.append(request.full_url) or
                        _Response(b"payload"))

    # Act
    fetch_nwis("06752000", "2020-01-01", "2020-12-31", tmp_path / "iv.json", service="iv", format="json",
               profile="legacy")
    fetch_nwis("06752000", "2020-01-01", "2020-12-31", tmp_path / "dv.rdb", profile="legacy")

    # Assert
    assert seen == ["https://waterservices.usgs.gov/nwis/iv/?format=json&sites=06752000&startDT=2020-01-01"
                    "&endDT=2020-12-31&parameterCd=00060",
                    "https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites=06752000&startDT=2020-01-01"
                    "&endDT=2020-12-31&parameterCd=00060&statCd=00003"]
