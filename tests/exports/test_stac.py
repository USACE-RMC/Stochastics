"""Tests for the STAC writer: a stormhub-built catalog tree reproduced key for key and byte for byte, and the exports."""

from __future__ import annotations

import datetime
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stochastics.exports.stac import (
    AORC_BASE_URL,
    FILE_EXTENSION,
    SOURCE_CODE_URL,
    STORMHUB_SOURCE_CODE_URL,
    ExportFile,
    HydroDomain,
    StormItem,
    file_checksum,
    meteorological_season,
    storm_catalog_documents,
    storm_collection_id,
    storm_item_document,
    write_storm_catalog,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "stac"
REFERENCE = FIXTURES / "reference" / "test-catalog"
RUN = json.loads((FIXTURES / "run.json").read_text(encoding="utf-8"))
CONFIG = json.loads((FIXTURES / "config.json").read_text(encoding="utf-8"))
DOMAIN_DATETIME = re.compile(r'"datetime": "[0-9T:.\-]+Z"')
CREATED = datetime.datetime(2026, 1, 2, 3, 4, 5, 678901)
# The only fields stormhub fills from the wall clock or the host; everything else is compared exactly.
WALL_CLOCK_FIELDS = ("hydro_domains/*.json: properties.datetime",)
REFERENCE_FILES = {"catalog.json", "hydro_domains/test-watershed.json", "hydro_domains/test-transposition.json",
                   "hydro_domains/test-transposition_valid.json", "72hr-events/collection.json", "72hr-events/1/1.json",
                   "72hr-events/2/2.json", "72hr-events/3/3.json",
                   "72hr-events/transposed_watershed_centroids.geojson", "72hr-events/max_precip_locations.geojson"}


def _geometry(name: str) -> dict[str, Any]:
    """Return the polygon of a committed one-feature GeoJSON file."""
    document = json.loads((FIXTURES / f"{name}.geojson").read_text(encoding="utf-8"))
    return document["features"][0]["geometry"]


def _domains() -> tuple[HydroDomain, HydroDomain, HydroDomain]:
    """Return the three domains of the reference catalog, as a caller would describe them."""
    watershed = CONFIG["watershed"]
    region = CONFIG["transposition_region"]
    valid = json.loads((REFERENCE / "hydro_domains" / "test-transposition_valid.json").read_text(encoding="utf-8"))
    return (HydroDomain(watershed["id"], "watershed", _geometry("watershed"), "Watershed", watershed["description"]),
            HydroDomain(region["id"], "transposition_region", _geometry("transposition"), "Transposition Region",
                        region["description"]),
            HydroDomain(f"{region['id']}_valid", "valid_transposition_region", valid["geometry"],
                        "Valid Transposition Region", f"Valid transposition region for {watershed['id']} watershed"))


def _storms(**overrides: Any) -> list[StormItem]:
    """Return the ranked storms of the reference run, from stormhub's own tables and items."""
    storms = []
    for storm in RUN["storms"]:
        location = storm["max_precip_location"]
        storms.append(StormItem(
            rank=storm["rank"], start=datetime.datetime.strptime(storm["storm_date"], "%Y-%m-%dT%H"),
            statistics=tuple(float(storm["statistics_text"][key]) for key in ("min", "mean", "max")),
            centroid=tuple(float(text) for text in storm["centroid_text"]),
            transposition_shift=(storm["transform"]["c"], storm["transform"]["f"]),
            max_precipitation_location=(location["longitude"], location["latitude"]), **overrides))
    return storms


def _documents(**overrides: Any) -> dict[str, dict[str, Any]]:
    """Return the writer's tree for the reference catalog, with stormhub's Processing link."""
    watershed, region, valid = _domains()
    arguments = {"catalog_id": RUN["catalog_id"], "description": RUN["catalog_description"], "watershed": watershed,
                 "transposition_region": region, "valid_transposition_region": valid,
                 "duration_hours": RUN["parameters"]["storm_duration"], "storms": _storms(), "created": CREATED,
                 "source_code_url": STORMHUB_SOURCE_CODE_URL}
    arguments.update(overrides)
    return storm_catalog_documents(**arguments)


def _without_wall_clock(path: str, document: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a document without the fields stormhub fills from the wall clock."""
    copy = json.loads(json.dumps(document))
    if path.startswith("hydro_domains/"):
        del copy["properties"]["datetime"]
    return copy


def test_reference_run_is_the_documented_one() -> None:
    # Arrange
    packages = RUN["packages"]

    # Act
    stored = {name: hashlib.sha256((FIXTURES / "reference" / name).read_bytes()).hexdigest() for name in RUN["files"]}

    # Assert
    assert RUN["stormhub_commit"].startswith("6819c65")
    assert packages["pystac"] == "1.10.0" and packages["shapely"] == "2.0.5"
    assert stored == RUN["files"]
    assert [storm["rank"] for storm in RUN["storms"]] == [1, 2, 3]
    for storm in RUN["storms"]:
        assert storm["geometry"]["coordinates"] == [float(text) for text in storm["centroid_text"]]


def test_tree_lists_the_files_stormhub_writes() -> None:
    # Arrange
    written = {path.relative_to(REFERENCE).as_posix() for path in REFERENCE.rglob("*")
               if path.is_file() and path.suffix in (".json", ".geojson")}

    # Act
    documents = _documents()

    # Assert
    assert written == REFERENCE_FILES
    assert set(documents) == REFERENCE_FILES


@pytest.mark.parametrize("path", sorted(REFERENCE_FILES))
def test_documents_equal_stormhub_key_for_key(path: str) -> None:
    # Arrange
    reference = json.loads((REFERENCE / path).read_text(encoding="utf-8"))

    # Act
    document = _documents()[path]

    # Assert
    assert _without_wall_clock(path, document) == _without_wall_clock(path, reference)
    assert json.dumps(document) == json.dumps(json.loads(json.dumps(document)))


@pytest.mark.parametrize("path", sorted(REFERENCE_FILES))
def test_files_equal_stormhub_byte_for_byte(path: str, tmp_path: Path) -> None:
    # Arrange
    reference = (REFERENCE / path).read_bytes().decode("utf-8")

    # Act
    write_storm_catalog(tmp_path, **{"catalog_id": RUN["catalog_id"], "description": RUN["catalog_description"],
                                     "watershed": _domains()[0], "transposition_region": _domains()[1],
                                     "valid_transposition_region": _domains()[2], "duration_hours": 72,
                                     "storms": _storms(), "created": CREATED,
                                     "source_code_url": STORMHUB_SOURCE_CODE_URL})
    written = (tmp_path / path).read_bytes().decode("utf-8")

    # Assert
    if path.startswith("hydro_domains/"):
        assert '"datetime": "2026-01-02T03:04:05.678901Z"' in written
        reference = DOMAIN_DATETIME.sub('"datetime": ""', reference)
        written = DOMAIN_DATETIME.sub('"datetime": ""', written)
    assert written == reference


def test_wall_clock_fields_are_the_only_exclusions() -> None:
    # Arrange
    documents = _documents()

    # Act
    differing = sorted(path for path in REFERENCE_FILES
                       if documents[path] != json.loads((REFERENCE / path).read_text(encoding="utf-8")))

    # Assert
    assert WALL_CLOCK_FIELDS == ("hydro_domains/*.json: properties.datetime",)
    assert differing == ["hydro_domains/test-transposition.json", "hydro_domains/test-transposition_valid.json",
                         "hydro_domains/test-watershed.json"]


def test_window_across_the_new_year_names_the_last_year_as_stormhub_does() -> None:
    # Arrange
    documents = _documents()

    # Act
    across = documents["72hr-events/1/1.json"]
    within = documents["72hr-events/3/3.json"]

    # Assert
    assert across["properties"]["end_datetime"] == "2016-01-01T00:00:00Z"
    assert across["assets"]["AORC"]["href"] == f"{AORC_BASE_URL}/2016.zarr"
    assert within["assets"]["AORC"]["href"] == f"{AORC_BASE_URL}/2015.zarr"


def test_default_processing_link_names_this_writer() -> None:
    # Arrange
    documents = _documents(source_code_url=SOURCE_CODE_URL)

    # Act
    link = documents["72hr-events/collection.json"]["links"][0]

    # Assert
    assert link == {"rel": "Processing", "href": SOURCE_CODE_URL, "type": "text/html", "title": "Source Code",
                    "Description": "Source code used to generate STAC objects"}


def test_storms_are_written_in_rank_order_whatever_the_input_order() -> None:
    # Arrange
    storms = list(reversed(_storms()))

    # Act
    documents = _documents(storms=storms)

    # Assert
    assert documents == _documents()


def test_optional_assets_and_location_can_be_left_out() -> None:
    # Arrange
    storms = [StormItem(rank=storm.rank, start=storm.start, statistics=storm.statistics, centroid=storm.centroid,
                        transposition_shift=storm.transposition_shift, thumbnail=False) for storm in _storms()]

    # Act
    documents = _documents(storms=storms, aorc_base_url=None, ranked_storms=False)

    # Assert
    item = documents["72hr-events/1/1.json"]
    assert item["assets"] == {}
    assert "aorc:max_precip_location" not in item["properties"]
    assert documents["72hr-events/max_precip_locations.geojson"]["features"] == []
    assert "ranked_storms" not in documents["72hr-events/collection.json"]["assets"]


def test_max_precipitation_location_is_rounded_as_stormhub_rounds_it() -> None:
    # Arrange
    storm = _storms()[0]
    unrounded = StormItem(rank=1, start=storm.start, statistics=storm.statistics, centroid=storm.centroid,
                          transposition_shift=storm.transposition_shift,
                          max_precipitation_location=(-95.77916666666667, 38.42083333333333))

    # Act
    item = _documents(storms=[unrounded])["72hr-events/1/1.json"]

    # Assert
    assert item["properties"]["aorc:max_precip_location"] == {"latitude": 38.4208, "longitude": -95.7792}


def test_export_assets_carry_checksum_and_size(tmp_path: Path) -> None:
    # Arrange
    data = tmp_path / "20151229_72hr_st1_r001.dss"
    data.write_bytes(b"not a real DSS file")
    grid = tmp_path / "catalog.grid"
    grid.write_bytes(b"Grid Manager: test-catalog\n")
    storms = _storms()
    storms[0] = StormItem(rank=1, start=storms[0].start, statistics=storms[0].statistics, centroid=storms[0].centroid,
                          transposition_shift=storms[0].transposition_shift,
                          max_precipitation_location=storms[0].max_precipitation_location,
                          exports=(ExportFile.from_path(data, f"../../data/{data.name}"),))

    # Act
    documents = _documents(storms=storms, collection_exports=(ExportFile.from_path(grid, "../catalog.grid"),))

    # Assert
    item = documents["72hr-events/1/1.json"]
    expected = "1220" + hashlib.sha256(b"not a real DSS file").hexdigest()
    assert item["assets"][data.name] == {
        "href": "../../data/20151229_72hr_st1_r001.dss", "type": "application/x-dss", "title": data.name,
        "description": "DSS file containing meteorological data for storm period.",
        "file:checksum": expected, "file:size": 19, "roles": ["data"]}
    assert item["stac_extensions"][-1] == FILE_EXTENSION
    assert list(item["assets"]) == ["AORC", "thumbnail", data.name]
    collection = documents["72hr-events/collection.json"]
    assert collection["assets"]["catalog.grid"]["file:checksum"] == file_checksum(grid)
    assert collection["assets"]["catalog.grid"]["type"] == "text/plain"
    assert collection["stac_extensions"] == [FILE_EXTENSION]
    assert documents["72hr-events/2/2.json"]["stac_extensions"] == _documents()["72hr-events/2/2.json"][
        "stac_extensions"]


def test_netcdf_export_is_typed_by_suffix(tmp_path: Path) -> None:
    # Arrange
    archive = tmp_path / "aorc.20151229.nc"
    archive.write_bytes(b"\x89HDF")

    # Act
    asset = ExportFile.from_path(archive, f"../{archive.name}").asset()

    # Assert
    assert asset["type"] == "application/netcdf"
    assert asset["file:size"] == 4
    assert "title" not in asset


def test_write_refuses_to_overwrite(tmp_path: Path) -> None:
    # Arrange
    watershed, region, valid = _domains()
    arguments = {"catalog_id": "test-catalog", "description": "d", "watershed": watershed,
                 "transposition_region": region, "valid_transposition_region": valid, "duration_hours": 72,
                 "storms": _storms(), "created": CREATED}
    write_storm_catalog(tmp_path, **arguments)

    # Act
    with pytest.raises(FileExistsError):
        write_storm_catalog(tmp_path, **arguments)
    path = write_storm_catalog(tmp_path, overwrite=True, **arguments)

    # Assert
    assert path == tmp_path / "catalog.json"


def test_created_defaults_to_the_current_time() -> None:
    # Arrange
    before = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

    # Act
    documents = _documents(created=None)

    # Assert
    stamp = documents["hydro_domains/test-watershed.json"]["properties"]["datetime"]
    assert stamp.endswith("Z")
    assert datetime.datetime.fromisoformat(stamp[:-1]) >= before.replace(microsecond=0)


@pytest.mark.parametrize(("month", "season"), [(1, "Winter"), (2, "Winter"), (3, "Spring"), (5, "Spring"),
                                               (6, "Summer"), (8, "Summer"), (9, "Autumn"), (11, "Autumn"),
                                               (12, "Winter")])
def test_meteorological_season(month: int, season: str) -> None:
    # Act / Assert
    assert meteorological_season(month) == season


def test_collection_id() -> None:
    # Act / Assert
    assert storm_collection_id(24) == "24hr-events"
    with pytest.raises(ValueError):
        storm_collection_id(0)


@pytest.mark.parametrize("changes", [
    {"rank": 0}, {"rank": True}, {"start": datetime.datetime(2015, 1, 1, 0, 30)},
    {"start": datetime.datetime(2015, 1, 1, tzinfo=datetime.timezone.utc)}, {"statistics": (1.0, 2.0)},
    {"statistics": (1.0, float("nan"), 3.0)}, {"centroid": (1.0,)}, {"centroid": "ab"},
    {"transposition_shift": (0.0, float("inf"))}, {"thumbnail": 1}, {"exports": ("file",)},
])
def test_storm_item_refuses_malformed_values(changes: dict[str, Any]) -> None:
    # Arrange
    values = {"rank": 1, "start": datetime.datetime(2015, 1, 1), "statistics": (1.0, 2.0, 3.0),
              "centroid": (-96.0, 38.0), "transposition_shift": (0.0, 0.0)}
    values.update(changes)

    # Act / Assert
    with pytest.raises(ValueError):
        StormItem(**values)


def test_storm_item_accepts_numpy_values() -> None:
    # Act
    storm = StormItem(rank=np.int64(2), start=np.datetime64("2015-12-29T00"),
                      statistics=np.array([1.0, 2.5, 3.0]), centroid=np.array([-96.0, 38.0]),
                      transposition_shift=(np.float64(0.25), 0.0))

    # Assert
    assert storm.rank == 2 and storm.start == datetime.datetime(2015, 12, 29)
    assert storm.aorc_statistics() == {"min": 1.0, "mean": 2.5, "max": 3.0, "units": "inches"}


def test_hydro_domain_refuses_malformed_geometry() -> None:
    # Arrange
    ring = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]

    # Act / Assert
    HydroDomain("a", "watershed", {"type": "Polygon", "coordinates": [ring]}, "Watershed", "d")
    with pytest.raises(ValueError):
        HydroDomain("a", "watershed", {"type": "Point", "coordinates": [0.0, 0.0]}, "Watershed", "d")
    with pytest.raises(ValueError):
        HydroDomain("a", "watershed", {"type": "Polygon", "coordinates": [ring[:-1]]}, "Watershed", "d")
    with pytest.raises(ValueError):
        HydroDomain("a b", "watershed", {"type": "Polygon", "coordinates": [ring]}, "Watershed", "d")
    with pytest.raises(ValueError):
        HydroDomain("a", "basin", {"type": "Polygon", "coordinates": [ring]}, "Watershed", "d")


def test_catalog_refuses_misplaced_domains_and_duplicate_ranks() -> None:
    # Arrange
    watershed, region, valid = _domains()
    storms = _storms()

    # Act / Assert
    with pytest.raises(ValueError, match="domain has type"):
        _documents(watershed=region, transposition_region=watershed)
    with pytest.raises(ValueError, match="distinct"):
        _documents(storms=[storms[0], storms[0]])
    with pytest.raises(ValueError, match="at least one storm"):
        _documents(storms=[])
    with pytest.raises(TypeError):
        _documents(storms=[{"rank": 1}])
    with pytest.raises(ValueError, match="AORC"):
        StormItem(rank=1, start=storms[0].start, statistics=storms[0].statistics, centroid=storms[0].centroid,
                  transposition_shift=(0.0, 0.0),
                  exports=(ExportFile("AORC", __file__, "x", "text/plain"),))


def test_export_file_needs_a_known_suffix_or_a_media_type(tmp_path: Path) -> None:
    # Arrange
    unknown = tmp_path / "storm.bin"
    unknown.write_bytes(b"")

    # Act / Assert
    with pytest.raises(ValueError, match="media type"):
        ExportFile.from_path(unknown, "storm.bin")
    assert ExportFile("storm", unknown, "storm.bin", "application/octet-stream").asset()["file:size"] == 0
    with pytest.raises(ValueError):
        ExportFile("storm", unknown, "storm.bin", "application/octet-stream", roles=())


def test_standalone_storm_item_has_no_links_and_the_point_bounds() -> None:
    # Arrange
    storm = StormItem(rank=4, start=datetime.datetime(2015, 12, 29), statistics=(1.0, 2.0, 3.0),
                      centroid=(-96.0, 38.5), thumbnail=False)

    # Act
    item = storm_item_document(storm, duration_hours=72, aorc_base_url=None)

    # Assert
    assert item["links"] == [] and "collection" not in item
    assert item["bbox"] == [-96.0, 38.5, -96.0, 38.5]
    assert "aorc:transform" not in item["properties"]
    assert list(item["properties"]) == ["start_datetime", "end_datetime", "aorc:statistics", "datetime"]
    assert item["assets"] == {}
    with pytest.raises(TypeError):
        storm_item_document({"rank": 4}, duration_hours=72)
    with pytest.raises(ValueError, match="bounds"):
        storm_item_document(storm, duration_hours=72, bounds=[0.0, 0.0, float("nan"), 1.0])
    with pytest.raises(ValueError, match="duration_hours"):
        storm_item_document(storm, duration_hours=0)


def test_catalog_items_are_the_single_item_documents() -> None:
    # Arrange
    documents = _documents()
    storm = _storms()[1]
    valid = _domains()[2]

    # Act
    item = storm_item_document(storm, duration_hours=72, collection_id="72hr-events", bounds=valid.bounds)

    # Assert
    assert item == documents["72hr-events/2/2.json"]


def test_overwrite_removes_rank_directories_of_storms_no_longer_listed(tmp_path: Path) -> None:
    # Arrange: a three-storm tree, a caller file and a non-numeric directory beside the rank directories.
    watershed, region, valid = _domains()
    arguments = {"catalog_id": "test-catalog", "description": "d", "watershed": watershed,
                 "transposition_region": region, "valid_transposition_region": valid, "duration_hours": 72,
                 "created": CREATED}
    write_storm_catalog(tmp_path, storms=_storms(), **arguments)
    events = tmp_path / "72hr-events"
    (events / "3" / "3.thumbnail.png").write_bytes(b"png")
    (events / "ranked-storms.csv").write_text("rank\n", encoding="utf-8")
    (events / "notes").mkdir()
    (events / "notes" / "keep.txt").write_text("keep", encoding="utf-8")

    # Act: rewrite with the first two storms only.
    write_storm_catalog(tmp_path, storms=_storms()[:2], overwrite=True, **arguments)

    # Assert: the stale rank directory is gone (readers scan rank directories); nothing else is touched.
    assert not (events / "3").exists()
    assert (events / "1" / "1.json").is_file() and (events / "2" / "2.json").is_file()
    assert (events / "ranked-storms.csv").is_file()
    assert (events / "notes" / "keep.txt").is_file()



def test_overwrite_from_a_generator_keeps_the_storms_it_writes(tmp_path: Path) -> None:
    # Arrange
    watershed, region, valid = _domains()
    arguments = {"catalog_id": "test-catalog", "description": "d", "watershed": watershed,
                 "transposition_region": region, "valid_transposition_region": valid, "duration_hours": 72,
                 "created": CREATED}
    write_storm_catalog(tmp_path, storms=_storms(), **arguments)

    # Act
    write_storm_catalog(tmp_path, storms=(storm for storm in _storms()[:2]), overwrite=True, **arguments)

    # Assert
    assert sorted(child.name for child in (tmp_path / "72hr-events").iterdir() if child.is_dir()) == ["1", "2"]


def test_sub_second_numpy_start_is_refused() -> None:
    # Arrange
    arguments = {"rank": 1, "statistics": (0.1, 1.0, 2.0), "centroid": (-89.5, 30.5)}

    # Act / Assert: a half-second past the hour is not a whole hour, whatever the datetime64 unit.
    with pytest.raises(ValueError, match="whole hour"):
        StormItem(start=np.datetime64("2015-12-29T00:00:00.500"), **arguments)
    with pytest.raises(ValueError, match="whole hour"):
        StormItem(start=np.datetime64("2015-12-29T00:00:00.000000001"), **arguments)
    assert StormItem(start=np.datetime64("2015-12-29T00:00:00.000"), **arguments).start == datetime.datetime(
        2015, 12, 29)



@pytest.mark.parametrize("character", list(':*?"<>|'))
def test_identifiers_refuse_windows_reserved_characters(character: str) -> None:
    # Arrange
    watershed, _, _ = _domains()

    # Act / Assert: the identifier names hydro_domains/<identifier>.json.
    with pytest.raises(ValueError, match="identifier"):
        HydroDomain(f"w{character}1", "watershed", watershed.geometry, "Watershed", "d")

