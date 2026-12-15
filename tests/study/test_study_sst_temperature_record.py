"""The record's hourly temperature of a study with no record series of its own: the masks' means of the AORC 2-m temperature, the gate on
the disk, the cached artifact and the meteorology step's record rows."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stochastics")
pytest.importorskip("zstandard")

from gridded.conftest import build_synthetic_store, put_synthetic_store  # noqa: E402
from met_fixture import VARIANT, install  # noqa: E402
from met_fixture import study as met_study  # noqa: E402

from stochastics.gridded.cache import ChunkCache  # noqa: E402
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR  # noqa: E402
from stochastics.gridded.fetch import SourceObject, StoreFetcher  # noqa: E402
from stochastics.recipe.options import TemperatureSettings  # noqa: E402
from stochastics.study import sst_run  # noqa: E402
from stochastics.study.setup import BasinSetup  # noqa: E402
from stochastics.study.sst import SstRecipe  # noqa: E402
from stochastics.study.sst_steps import STEPS, common, met, temperature_record  # noqa: E402
from stochastics.study.sst_steps.geometry import WHOLE_BASIN  # noqa: E402
from stochastics.study.sst_study import BASIN_SCALE, SstStudy  # noqa: E402

LATITUDE = 32.0 + 0.01 * np.arange(8)
LONGITUDE = -97.0 + 0.01 * np.arange(10)
CHUNKS = (12, 4, 5)
"""Twelve hours by four rows by five columns: the toy store is two tiles by two."""

STORES = {1979: ("1979-09-30T22", 30), 1980: ("1979-10-02T04", 30)}
"""Each store's first stamp and stamps: the second joins the first hour to hour, as the AORC years do."""

COLUMNS = 4
STEP = {s.name: s for s in STEPS}
OFF = SstRecipe(normal_grid="none", temperature=TemperatureSettings(mode="none", pet="none"))


def support(cell: int) -> tuple[int, int]:
    """Return the 1-km row and column the toy catalog cell reads: cells spread over all four tiles."""
    return cell // COLUMNS * 2 + 1, cell % COLUMNS * 2 + 1


def counts(year: int) -> np.ndarray:
    """Return a store's temperature counts, varied by hour, row and column; 1979 misses one cell at its fourth stamp and every cell at its tenth."""
    stamps = STORES[year][1]
    t, y, x = np.meshgrid(np.arange(stamps), np.arange(LATITUDE.size), np.arange(LONGITUDE.size), indexing="ij")
    values = (2700 + 3 * t + 5 * y + 7 * x + (40 if year == 1980 else 0)).astype(np.int16)
    if year == 1979:
        values[3, *support(0)] = FILL_VALUE
        values[9] = FILL_VALUE
    return values


def kelvin(year: int, index: int, cell: int) -> float:
    """Return a catalog cell's kelvin at a store index, NaN where missing."""
    value = counts(year)[index, *support(cell)]
    return np.nan if value == FILL_VALUE else float(value) * SCALE_FACTOR


def fahrenheit(k):
    return (np.asarray(k) - 273.15) * 1.8 + 32.0


def store_objects() -> dict[int, dict[str, bytes]]:
    return {year: build_synthetic_store(year, first, np.zeros_like(counts(year)), LATITUDE, LONGITUDE, chunks=CHUNKS, temperature_counts=counts(year))
            for year, (first, _) in STORES.items()}


def write_cache(root, *, chunks: bool = True) -> dict[int, dict[str, bytes]]:
    """Write the toy stores into a chunk cache; without ``chunks`` the temperature chunks are left out, as a study that must fetch them."""
    objects = store_objects()
    cache = ChunkCache(root)
    snapshot = {}
    for year, store in objects.items():
        missing = [] if chunks else [key for key in store if key.startswith("TMP_2maboveground/") and not key.split("/")[1].startswith(".")]
        snapshot[year] = put_synthetic_store(cache, year, store, missing=missing)
    cache.write_snapshot(snapshot)
    return objects


class Source:
    """A store source that serves the toy objects and counts the temperature chunks it served; ``None`` serves nothing."""

    def __init__(self, objects=None) -> None:
        self.objects, self.served = objects, []

    def get(self, year, key):
        if self.objects is None:
            raise AssertionError(f"No object should be fetched; asked for {year} {key}.")
        self.served.append((year, key))
        return SourceObject(key, self.objects[year].get(key), "", "")

    def list_objects(self, year, prefix):
        return {key: (len(data), "", "") for key, data in self.objects[year].items() if key.startswith(prefix)}


def make_study(tmp_path, names=(WHOLE_BASIN,), cells=([0, 1],), weights=([0.75, 0.25],), watershed=None, **options) -> SstStudy:
    tmp_path.mkdir(parents=True, exist_ok=True)
    catalog = tmp_path / "study.catalog"
    catalog.write_bytes(b"blob")
    study = SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-1980", 1), tmp_path / "basin.geojson", tmp_path / "domain.geojson",
                     tmp_path / "data", tmp_path / "out", catalog=catalog, geometry=tmp_path / "geometry.npz", recipe=SstRecipe(normal_grid="none"),
                     years=(1980, 1980), aorc_cache=tmp_path / "cache", **options)
    shed_cells, shed_weights = watershed or (np.concatenate(cells), np.concatenate(weights))
    arrays = {"names": np.array(names), "watershed_cells": np.asarray(shed_cells, dtype=np.int32), "watershed_weights": np.asarray(shed_weights, dtype=np.float64)}
    for i in range(len(names)):
        arrays[f"sub{i}_cells"] = np.asarray(cells[i], dtype=np.int32)
        arrays[f"sub{i}_weights"] = np.asarray(weights[i], dtype=np.float64)
        arrays[f"sub{i}_area"] = np.array([1.0])
    np.savez(study.geometry, **arrays)
    return study


@pytest.fixture
def offline(monkeypatch):
    """Place the toy catalog cells on the toy store and fetch through ``Source``; returns the sources made."""
    made = []

    def centres(study, cells):
        rows, columns = np.array([support(int(c)) for c in cells]).T
        return LONGITUDE[columns], LATITUDE[rows]

    def fetcher(study, cache):
        source = Source(getattr(study, "_objects", None))
        made.append(source)
        return StoreFetcher(cache, source)

    monkeypatch.setattr(temperature_record, "cell_centres", centres)
    monkeypatch.setattr(temperature_record, "_fetcher", fetcher)
    return made


def test_the_step_is_skipped_with_temperature_off_or_a_supplied_series(tmp_path, monkeypatch):
    # Arrange
    off = make_study(tmp_path / "off")
    off = replace(off, recipe=OFF)
    supplied = make_study(tmp_path / "series", record_series=tmp_path / "record.json")
    met_only = make_study(tmp_path / "met", met_record=tmp_path / "met.json")
    own = make_study(tmp_path / "own", temperature=tmp_path / "t.catalog")

    # Act / Assert
    assert temperature_record.skip(off) == "the recipe sets temperature none"
    assert "supplies its record series" in temperature_record.skip(supplied)
    assert "supplies its met_record" in temperature_record.skip(met_only)
    assert temperature_record.skip(own) is None
    assert STEP["temperature_record"].skip(own) is None
    assert STEP["temperature_record"].skip(off) == "the recipe sets temperature none"
    assert STEP["temperature_record"].version == 1


def test_a_sub_basin_is_the_mask_weighted_mean_of_its_cells_by_hand(tmp_path, offline):
    # Arrange: one basin of cells 0 and 1 weighted 3 to 1.
    study = make_study(tmp_path)
    write_cache(study.aorc_cache)

    # Act
    verdicts = temperature_record.run(study)
    found = temperature_record.load(study)

    # Assert: the first hour ends at 01:00 on 1 October (1979 store index 2); hours join the stores and the columns are the masks'.
    assert [v.grade for v in verdicts] == ["pass"]
    assert found.subbasins == (WHOLE_BASIN,)
    assert found.stamps()[0] == np.datetime64("1979-10-01T01:00", "s")
    assert found.temperature.shape == (28 + 30, 1)
    expected = fahrenheit(0.75 * kelvin(1979, 2, 0) + 0.25 * kelvin(1979, 2, 1))
    assert found.temperature[0, 0] == pytest.approx(expected, abs=1e-9)
    later = fahrenheit(0.75 * kelvin(1980, 5, 0) + 0.25 * kelvin(1980, 5, 1))
    assert found.temperature[28 + 5, 0] == pytest.approx(later, abs=1e-9)


def test_a_missing_cell_is_left_out_and_a_missing_hour_is_interpolated(tmp_path, offline):
    # Arrange
    study = make_study(tmp_path)
    write_cache(study.aorc_cache)

    # Act
    temperature_record.run(study)
    found = temperature_record.load(study)

    # Assert: store index 3 lacks cell 0, so the hour is cell 1 alone; index 9 lacks every cell, so it lies halfway between its neighbours.
    assert found.temperature[1, 0] == pytest.approx(fahrenheit(kelvin(1979, 3, 1)), abs=1e-9)
    assert found.temperature[7, 0] == pytest.approx((found.temperature[6, 0] + found.temperature[8, 0]) / 2, abs=1e-9)
    assert found.missing_hours == (1,)


def test_the_basin_is_its_own_watershed_mask_not_the_sub_basins_mean(tmp_path, offline):
    # Arrange: sub-basins of cells 0 and 5 in a watershed of cells 0, 5 and 10, which no sub-basin holds.
    study = make_study(tmp_path, names=("a", "b"), cells=([0], [5]), weights=([1.0], [1.0]), watershed=([0, 5, 10], [1.0, 1.0, 1.0]))
    write_cache(study.aorc_cache)

    # Act
    temperature_record.run(study)
    found = temperature_record.load(study)

    # Assert
    assert found.subbasins == ("a", "b", BASIN_SCALE)
    hour = 30
    own = fahrenheit(np.mean([kelvin(1980, 2, c) for c in (0, 5, 10)]))
    assert found.temperature[hour, 2] == pytest.approx(own, abs=1e-9)
    assert found.temperature[hour, 2] != pytest.approx(found.temperature[hour, :2].mean(), abs=1e-6)


def test_the_artifact_is_reused_when_current_and_nothing_is_read_again(tmp_path, offline, monkeypatch):
    # Arrange
    study = make_study(tmp_path)
    write_cache(study.aorc_cache)
    temperature_record.run(study)
    arrays, _ = temperature_record.artifact_paths(study)
    written = arrays.stat().st_mtime_ns
    monkeypatch.setattr(temperature_record, "_year_means", lambda *a, **k: pytest.fail("the record was formed again"))

    # Act
    verdicts = temperature_record.run(study)

    # Assert
    assert "current" in verdicts[0].detail
    assert arrays.stat().st_mtime_ns == written


def test_chunks_the_cache_lacks_are_fetched_a_year_at_a_time_and_dropped(tmp_path, offline, monkeypatch):
    # Arrange: the study's cache holds the stores' metadata but no temperature chunk; each eviction notes the chunks the other year holds.
    study = make_study(tmp_path)
    object.__setattr__(study, "_objects", write_cache(study.aorc_cache, chunks=False))
    evictions, evict = [], ChunkCache.evict

    def noted(cache, year):
        held = {other: len(list(cache.store_dir(other).glob("TMP_2maboveground/*.*"))) for other in STORES}
        evictions.append((cache.root, year, held))
        evict(cache, year)

    monkeypatch.setattr(ChunkCache, "evict", noted)
    budget = StoreFetcher.budget
    monkeypatch.setattr(StoreFetcher, "budget", lambda self, *a, **k: replace(budget(self, *a, **k), free_disk_bytes=10**15))  # not this disk's

    # Act
    verdicts = temperature_record.run(study)

    # Assert: the chunks were fetched into the staging cache, one year in flight at a time; the study's cache gained none, and the
    # staging folder is gone.
    def chunks(cache, year):
        return [k for k in cache.cached_keys(year) if k.startswith("TMP_2maboveground/") and not k.split("/")[1].startswith(".")]

    served = [key for source in offline for _, key in source.served if key.startswith("TMP_2maboveground/")]
    assert verdicts[0].grade == "pass" and "fetched a year at a time" in verdicts[0].detail
    assert sorted(set(served)) == [f"TMP_2maboveground/{t}.0.0" for t in range(3)]  # the one tile of cells 0 and 1, never the others
    assert len(served) == 6  # each year's three time chunks of the record's hours
    assert [(year, held) for _, year, held in evictions] == [(1979, {1979: 3, 1980: 0}), (1980, {1979: 0, 1980: 3})]
    assert all(root == study.work / temperature_record.STAGING / "cache" for root, _, _ in evictions)
    assert chunks(ChunkCache(study.aorc_cache), 1979) == chunks(ChunkCache(study.aorc_cache), 1980) == []
    assert not (study.work / temperature_record.STAGING).exists()
    fetched = temperature_record.load(study).temperature
    other = make_study(tmp_path / "cached")
    write_cache(other.aorc_cache)
    temperature_record.run(other)
    assert np.array_equal(fetched, temperature_record.load(other).temperature)


def test_a_fetch_that_would_not_fit_defers_the_record_and_meteorology_runs_without_it(tmp_path, offline, monkeypatch):
    # Arrange: chunks to fetch, a disk that holds less than the floor, and an earlier run's record that is no longer current.
    from stochastics.gridded.fetch import BudgetReport

    study = make_study(tmp_path, temperature=tmp_path / "t.catalog")
    object.__setattr__(study, "_objects", write_cache(study.aorc_cache, chunks=False))
    monkeypatch.setattr(StoreFetcher, "budget", lambda self, keys, *a: BudgetReport((1979, 1980), 0, sum(map(len, keys.values())), 10**9,
                                                                                     10**9, 0, 5 * 10**9))
    (tmp_path / "t.catalog").write_bytes(b"t")
    arrays, description = temperature_record.artifact_paths(study)
    arrays.parent.mkdir(parents=True, exist_ok=True)
    arrays.write_bytes(b"stale")
    description.write_text("{}", "utf-8")
    monkeypatch.setattr(met, "run", lambda study, progress=None: None)

    # Act
    verdicts = temperature_record.run(study)
    outcomes = sst_run.run_study(study, [STEP["temperature_record"], STEP["meteorology"]], emit=lambda *a, **k: None)

    # Assert: a warning that retries, nothing fetched, the stale record and the staging folder gone, and meteorology run without the record side
    assert [(v.gate, v.check, v.grade, v.retry) for v in verdicts] == [("inputs", "temperature-record-chunks", "warn", True)]
    assert verdicts[0].value < temperature_record.DEFAULT_FLOOR_GB
    assert "deferred" in verdicts[0].detail
    assert temperature_record.load(study) is None and not arrays.exists() and not description.exists()
    assert not (study.work / temperature_record.STAGING).exists()
    assert [o.state for o in outcomes] == ["ran", "ran"]
    assert not any(key.startswith("TMP_2maboveground/0") for source in offline for _, key in source.served)


def test_temperature_off_leaves_every_later_digest_as_it_was(tmp_path):
    # Arrange: a study with temperature off, its step list with and without the new step.
    study = make_study(tmp_path)
    off = replace(study, recipe=OFF)
    without = [s for s in STEPS if s.name != "temperature_record"]

    def digests(steps):
        before, out = "", {}
        for step in steps:
            if sst_run._skip(step, off):
                continue
            before = out[step.name] = sst_run._digest(step, off, before, sst_run._Hashes(off))
        return out

    # Act / Assert
    assert digests(STEPS) == digests(without)


def test_meteorology_writes_the_record_rows_from_the_formed_temperature(tmp_path, monkeypatch):
    # Arrange: the met fixture's study with no record series and a formed record; the basin is warmer than either sub-basin.
    install(monkeypatch)
    study = met_study(tmp_path)
    study.subbasin_areas = {"Sub_A": 1.0, "Sub_B": 3.0}
    hours = 24 * (366 * 4 + 365 * 13)
    stamps = np.datetime64("2000-01-01T01:00", "s") + np.arange(hours) * np.timedelta64(3600, "s")
    season = 15.0 * np.sin(2 * np.pi * (stamps.astype("datetime64[D]").astype(int) % 365) / 365.0)
    temperature = np.column_stack([50.0 + season, 54.0 + season, 70.0 + season])
    temperature_record._write(study, stamps[0], ("Sub_A", "Sub_B", BASIN_SCALE), temperature, "f" * 64, {}, (0, 0, 0))

    # Act
    met.write_variant(study, VARIANT)

    # Assert
    rows = common.read_commented_csv(study.tables / f"met_monthly_{VARIANT}.csv")
    sources = {r["source"] for r in rows}
    assert {"por_climate", "por_storms", "same_dates"} <= sources
    climate = {(r["region"], int(r["month"])): r for r in rows if r["source"] == "por_climate"}
    assert float(climate[(BASIN_SCALE, 7)]["t28_f"]) - float(climate[("West", 7)]["t28_f"]) == pytest.approx(20.0, abs=1e-3)
    assert climate[(BASIN_SCALE, 7)]["pet28_in"] != ""
    quantiles = common.read_commented_csv(study.tables / f"met_quantiles_{VARIANT}.csv")
    assert {"por_climate", "por_storms", "same_dates"} <= {r["source"] for r in quantiles}


def test_without_a_formed_record_the_meteorology_tables_hold_no_record_rows(tmp_path, monkeypatch):
    # Arrange
    install(monkeypatch)
    study = met_study(tmp_path)

    # Act
    met.write_variant(study, VARIANT)

    # Assert
    rows = common.read_commented_csv(study.tables / f"met_monthly_{VARIANT}.csv")
    assert not {r["source"] for r in rows} & {"por_climate", "por_storms", "same_dates"}


def test_a_supplied_series_wins_over_a_formed_record(tmp_path, monkeypatch):
    # Arrange
    study = SimpleNamespace(record_series=tmp_path / "record.json", data_dir=tmp_path)

    met_only = SimpleNamespace(met_record=tmp_path / "met.json", record_series=None, data_dir=tmp_path)
    monkeypatch.setattr(met, "load_record", lambda path: path.name)

    # Act / Assert: a supplied record wins over a formed one, met_record first.
    assert met.record_temperature(study) == "record.json"
    assert met.record_temperature(met_only) == "met.json"
    assert met.record_temperature(SimpleNamespace(met_record=tmp_path / "met.json", record_series=tmp_path / "record.json")) == "met.json"
