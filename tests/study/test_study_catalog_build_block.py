"""The study file's catalog_build block: a study that builds its own catalog from the AORC archive."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_study import CatalogBuild, SstStudy


def write_study(tmp_path, **extra):
    document = {"name": "basin", "basin": {"basin": "Test Basin", "short_name": "Test", "record": "AORC", "record_period": "1980-2024",
                                           "record_years": 45},
                "watershed": "watershed.geojson", "domain": "domain.geojson", "data_dir": "data", "out_dir": "out"} | extra
    path = tmp_path / "study.json"
    path.write_text(json.dumps(document), "utf-8")
    return path


def test_a_study_that_builds_its_catalog_needs_no_catalog_and_lays_its_sampling_map_in_the_archive_folder(tmp_path):
    study = SstStudy.from_file(write_study(tmp_path, catalog_build={"method": "archive-top", "stormhub": "hub"}))
    assert isinstance(study.catalog_build, CatalogBuild)
    assert study.catalog == tmp_path / "data" / "catalog" / "basin.catalog"
    assert study.sampling_map == tmp_path / "data" / "archive" / "basin.shg4k"
    assert study.catalog_build.stormhub == tmp_path / "hub"


def test_the_top_is_ten_storms_a_record_year_rounded_down():
    build = CatalogBuild("archive-top")
    assert build.record_years == pytest.approx(16771 / 365.25)
    assert build.top == 459
    assert CatalogBuild("archive-top", storms_per_year=30).top == 1377


def test_a_study_without_catalog_stormhub_or_build_is_still_refused(tmp_path):
    with pytest.raises(ValueError, match="catalog_build"):
        SstStudy.from_file(write_study(tmp_path))


def test_a_build_and_a_stormhub_folder_together_are_refused(tmp_path):
    with pytest.raises(ValueError, match="give one"):
        SstStudy.from_file(write_study(tmp_path, stormhub="hub", catalog_build={"method": "pot-groups"}))


@pytest.mark.parametrize("block, match", [({"method": "top-30"}, "method"), ({"method": "pot-groups", "threshold": "low"}, "threshold"),
                                          ({"method": "pot-groups", "threshold": -1.0}, "threshold"), ({"method": "archive-top", "workers": 0}, "workers"),
                                          ({"method": "archive-top", "first_start": "1979-02-01"}, "first_start"),
                                          ({"method": "archive-top", "colour": "red"}, "Unknown catalog_build keys")])
def test_a_bad_block_is_refused_naming_its_key(tmp_path, block, match):
    with pytest.raises(ValueError, match=match):
        SstStudy.from_file(write_study(tmp_path, catalog_build=block))


def test_a_stated_threshold_in_inches_is_accepted():
    assert CatalogBuild("pot-groups", threshold=1.25).threshold == 1.25


def test_further_cache_roots_resolve_against_the_study_file(tmp_path):
    study = SstStudy.from_file(write_study(tmp_path, catalog_build={"method": "pot-groups", "read_cache_dirs": ["other-cache"]}))
    assert study.catalog_build.read_cache_dirs == (tmp_path / "other-cache",)


def test_the_temperature_floor_defaults_to_the_fetch_floor_and_can_be_set_alone():
    # The temperature staging check may run nearer a full disk than the precipitation fetch; the fetch's floor enters its digest, this one
    # enters none, so setting it reruns nothing.
    from stochastics.study.sst_study import CatalogBuild

    assert CatalogBuild(method="pot-groups").temperature_floor_gb == 40.0
    assert CatalogBuild(method="pot-groups", min_free_gb=30.0).temperature_floor_gb == 30.0
    assert CatalogBuild(method="pot-groups", temperature_min_free_gb=15.0).temperature_floor_gb == 15.0
    with pytest.raises(ValueError, match="temperature_min_free_gb"):
        CatalogBuild(method="pot-groups", temperature_min_free_gb=-1.0)
