"""AORC 2-m temperature and the hourly basin series: decode, exact weighted means, validity, products, records."""

from __future__ import annotations

import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "records"


def _basin():
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.scan_geometry import GeometryGrid

    return BasinDefinition(GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1.0, 1.0), [[1.0, 1.0], [0.0, 0.0]], np.ones((2, 2)),
                           {"A": [[1.0, 0.0], [0.0, 0.0]], "B": [[0.0, 1.0], [0.0, 0.0]]})


def _cache(tmp_path, synthetic_store, synthetic_cache, stamps=30, chunk_t=12, seed=None, temperature=True):
    """A cache with one 1980 store of precipitation and temperature counts on a 2 x 2 grid."""
    from stochastics.gridded.cache import ChunkCache

    cache = ChunkCache(tmp_path / "cache")
    rng = np.random.default_rng(seed)
    if seed is None:
        rain = np.zeros((stamps, 2, 2), dtype=np.int16)
        rain[5:8, 0, 0] = 100
        rain[5:8, 0, 1] = 200
        temp = np.full((stamps, 2, 2), 2700, dtype=np.int16)
        temp[:, 0, 0] = 2931 + np.arange(stamps)
        temp[7, 0, 1] = -32767
    else:
        rain = rng.integers(0, 40, size=(stamps, 2, 2)).astype(np.int16)
        temp = (2600 + rng.integers(0, 200, size=(stamps, 2, 2))).astype(np.int16)
    objects = synthetic_store(1980, "1980-01-01T00", rain, np.array([0.5, 1.5]), np.array([0.5, 1.5]),
                              chunks=(chunk_t, 2, 2), temperature_counts=temp if temperature else None)
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects)})
    return cache, rain, temp


def test_recorded_temperature_metadata_validates_and_a_tiny_chunk_decodes_to_hand_computed_kelvin() -> None:
    # Arrange
    from stochastics.gridded.aorc import ArraySpec, validate_precipitation_spec, validate_temperature_spec
    from stochastics.gridded.conventions import SCALE_FACTOR
    from stochastics.gridded.decode import decode_chunk

    recorded = json.loads((FIXTURES / "aorc_2015_tmp_metadata.json").read_text(encoding="utf-8"))
    zarray, zattrs = recorded["zarray"], recorded["zattrs"]
    spec = ArraySpec("TMP_2maboveground", (2, 2, 3), (2, 2, 3), zarray["dtype"], zarray["fill_value"],
                     zarray["compressor"]["id"], zarray["dimension_separator"], zattrs)

    # Act
    validate_temperature_spec(spec)
    counts = decode_chunk((FIXTURES / "aorc_tmp_chunk.zst").read_bytes(), spec)
    kelvin = counts[0, 0, 0] * SCALE_FACTOR

    # Assert: 2931 counts are 293.1000043675... K, the correctly rounded binary64 product of the count and
    # the store's binary32 scale factor; no offset is declared
    assert "add_offset" not in zattrs and zattrs["units"] == "K"
    assert counts[0, 0, 0] == 2931 and counts[0, 1, 1] == -32767
    assert kelvin == float(Fraction(2931) * Fraction(0.10000000149011612))
    assert abs(kelvin - 293.1000043675) < 1e-9
    with pytest.raises(ValueError, match="units"):
        validate_precipitation_spec(spec)


def test_temperature_validator_refuses_an_offset_or_other_units() -> None:
    # Arrange
    from stochastics.gridded.aorc import ArraySpec, validate_temperature_spec

    attributes = {"_ARRAY_DIMENSIONS": ["time", "latitude", "longitude"], "missing_value": -32767,
                  "scale_factor": 0.10000000149011612, "units": "K"}

    def spec(**changes):
        return ArraySpec("TMP_2maboveground", (2, 2, 2), (2, 2, 2), "<i2", -32767, "zstd", ".",
                         {**attributes, **changes})

    # Act / Assert
    validate_temperature_spec(spec())
    with pytest.raises(ValueError, match="add_offset"):
        validate_temperature_spec(spec(add_offset=273.15))
    with pytest.raises(ValueError, match="units"):
        validate_temperature_spec(spec(units="degC"))


def test_plan_lists_temperature_tiles_beside_precipitation(tmp_path, synthetic_store, synthetic_cache) -> None:
    # Arrange
    from stochastics.gridded.basin_series import plan_basin_series

    cache, _, _ = _cache(tmp_path, synthetic_store, synthetic_cache)

    # Act
    both = plan_basin_series(_basin(), "1980-01-01T00", "1980-01-02T05", cache=cache)
    rain = plan_basin_series(_basin(), "1980-01-01T00", "1980-01-01T11", cache=cache, variables="precipitation")

    # Assert
    assert both == {1980: ["APCP_surface/0.0.0", "APCP_surface/1.0.0", "APCP_surface/2.0.0",
                           "TMP_2maboveground/0.0.0", "TMP_2maboveground/1.0.0", "TMP_2maboveground/2.0.0"]}
    assert rain == {1980: ["APCP_surface/0.0.0"]}
    with pytest.raises(ValueError, match="variables"):
        plan_basin_series(_basin(), "1980-01-01T00", "1980-01-01T11", cache=cache, variables=["wind"])


def test_extraction_gives_exact_area_weighted_series_and_validity(tmp_path, synthetic_store, synthetic_cache) -> None:
    # Arrange
    from stochastics.gridded.basin_series import extract_basin_series
    from stochastics.gridded.conventions import SCALE_FACTOR

    cache, rain, temp = _cache(tmp_path, synthetic_store, synthetic_cache)

    # Act
    series = extract_basin_series(_basin(), "1980-01-01T00", "1980-01-02T05", cache=cache)

    # Assert: equal cell weights make every mean exact: (a + b) / 2 counts, scaled once
    assert series.hours == 30 and series.subbasin_names == ("A", "B")
    assert series.units == {"precipitation": "mm", "temperature": "K"}
    hour = np.arange(30)
    expected_temp = (2931 + hour + 2700) / 2 * SCALE_FACTOR
    valid_temp = hour != 7
    np.testing.assert_array_equal(series.valid["temperature"], valid_temp)
    assert series.valid["precipitation"].all()
    np.testing.assert_array_equal(series.basin_values["temperature"][valid_temp], expected_temp[valid_temp])
    assert np.isnan(series.basin_values["temperature"][7])
    np.testing.assert_array_equal(series.subbasin_values["temperature"][valid_temp, 0],
                                  ((2931 + hour) * SCALE_FACTOR)[valid_temp])
    np.testing.assert_array_equal(series.basin_values["precipitation"][5:8], np.full(3, 150 * SCALE_FACTOR))
    np.testing.assert_array_equal(series.subbasin_values["precipitation"][5:8, 1], np.full(3, 200 * SCALE_FACTOR))
    assert series.end_stamps[0] == np.datetime64("1980-01-01T00", "s")
    assert any(key.startswith("TMP_2maboveground/") for _, key, _ in series.input_entries)


def test_unseen_stamps_are_invalid_and_products_round_trip(tmp_path, synthetic_store, synthetic_cache) -> None:
    # Arrange
    from stochastics.gridded.basin_series import extract_basin_series, read_basin_series, write_basin_series

    cache, _, _ = _cache(tmp_path, synthetic_store, synthetic_cache)

    # Act: the store ends at 1980-01-02T05, so the last two requested stamps are unseen
    series = extract_basin_series(_basin(), "1980-01-02T00", "1980-01-02T07", cache=cache)
    write_basin_series(series, tmp_path / "series")
    restored = read_basin_series(tmp_path / "series")

    # Assert
    np.testing.assert_array_equal(series.valid["precipitation"], [True] * 6 + [False] * 2)
    assert restored.fingerprint == series.fingerprint
    np.testing.assert_array_equal(restored.end_stamps, series.end_stamps)
    np.testing.assert_array_equal(restored.subbasin_values["temperature"], series.subbasin_values["temperature"])
    assert restored.basin.fingerprint == series.basin.fingerprint
    document = json.loads((tmp_path / "series.json").read_text(encoding="utf-8"))
    assert document["contract"] == "stochastics.gridded.basin-series" and document["version"] == "1.1"
    damaged = dict(document, decode_convention="exact-decimal")
    (tmp_path / "series.json").write_text(json.dumps(damaged), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        read_basin_series(tmp_path / "series")


def test_aorc_record_converts_units_and_aggregates_days(tmp_path, synthetic_store, synthetic_cache) -> None:
    # Arrange
    from stochastics.gridded.basin_series import extract_basin_series
    from stochastics.records import KELVIN_OFFSET, aorc_basin_record

    cache, _, _ = _cache(tmp_path, synthetic_store, synthetic_cache)
    series = extract_basin_series(_basin(), "1980-01-01T00", "1980-01-02T05", cache=cache)

    # Act
    hourly = aorc_basin_record(series, step_hours=1.0)
    daily = aorc_basin_record(series, units="us", antecedent_steps=(1,))

    # Assert: hourly ticks are interval starts (the end stamp less one hour)
    assert hourly.dates[0] == np.datetime64("1979-12-31T23:00")
    assert hourly.columns["precipitation"] == ("A", "B")
    np.testing.assert_array_equal(hourly["basin_temperature"], series.basin_values["temperature"] - KELVIN_OFFSET)
    assert hourly.default_features == ("basin_precipitation", "basin_temperature")
    # one whole UTC day (1 January 1980), invalid for temperature because of the missing 07Z cell
    assert daily.length == 1 and daily.dates[0] == np.datetime64("1980-01-01T00:00")
    assert daily.units["basin_precipitation"] == "in" and daily.units["basin_temperature"] == "degF"
    expected = 0.0
    for value in series.basin_values["precipitation"][1:25] / 25.4:
        expected += value
    assert daily["basin_precipitation"][0] == expected
    assert not daily.valid["basin_temperature"][0]
    assert daily.default_features[-1] == "basin_precipitation_antecedent_1"
    with pytest.raises(TypeError):
        aorc_basin_record(object())


def test_end_to_end_one_knn_chain_gathers_hourly_rain_daily_temperature_and_inflow(
        tmp_path, synthetic_store, synthetic_cache) -> None:
    # Arrange: 20 days of hourly AORC fields and a daily inflow gauge on the same UTC days
    from stochastics.gridded.basin_series import extract_basin_series
    from stochastics.chains import DateIndexChainSampler, SeasonWindow, chain_generator
    from stochastics.records import RecordSeries, align_records, aorc_basin_record, subdaily_indices

    cache, _, _ = _cache(tmp_path, synthetic_store, synthetic_cache, stamps=20 * 24 + 1, chunk_t=48, seed=11)
    series = extract_basin_series(_basin(), "1980-01-01T00", "1980-01-21T00", cache=cache)
    hourly = aorc_basin_record(series, step_hours=1.0)
    daily = aorc_basin_record(series)
    days = daily.length
    inflow = RecordSeries(daily.calendar_ticks[0] + np.arange(days + 3) * daily.step_ticks, 24.0,
                          {"discharge": 100.0 + np.arange(days + 3)}, {"discharge": "m3/s"}, record_id="usgs:1",
                          default_features=("discharge",))
    record = align_records([daily, inflow])

    # Act
    sampler = DateIndexChainSampler(record.chain_record(), SeasonWindow.none())
    chain = sampler.knn(int(record.calendar_ticks[0]), 40, chain_generator(2024, "met"))
    gathered = record.gather(chain)
    fine = hourly.gather(subdaily_indices(chain, record, hourly), names=["basin_precipitation", "precipitation"])

    # Assert: one index drives every site and variable, and the hourly pattern sums to the gathered day
    assert record.length == days and record.chain_record().feature_count == 3
    source = chain.indices
    np.testing.assert_array_equal(gathered["usgs:1/discharge"], inflow["discharge"][source])
    np.testing.assert_array_equal(gathered["aorc/temperature"], daily["temperature"][source])
    for k, index in enumerate(source):
        total = 0.0
        for value in fine["basin_precipitation"][24 * k: 24 * k + 24]:
            total += value
        assert total == gathered["aorc/basin_precipitation"][k] == daily["basin_precipitation"][index]
    assert fine["precipitation"].shape == (40 * 24, 2)


def _rewrite(stem: Path, arrays: dict, **changes) -> None:
    """Rewrite a basin-series pair with other arrays and descriptor fields, re-sealing both digests."""
    from stochastics.gridded._basin_artifacts import digest
    from stochastics.gridded._files import canonical_json_bytes

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    stem.with_suffix(".npz").write_bytes(buffer.getvalue())
    document = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    document.pop("fingerprint")
    document.update(changes, arrays_sha256=hashlib.sha256(buffer.getvalue()).hexdigest())
    document["fingerprint"] = digest(document)
    stem.with_suffix(".json").write_bytes(canonical_json_bytes(document))


def _arrays(stem: Path) -> dict:
    """Return every array of a saved basin-series pair."""
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def test_a_gap_in_one_subbasin_leaves_the_other_valid(tmp_path, synthetic_store, synthetic_cache) -> None:
    # Arrange: cell (0, 1), all of sub-basin B, holds a fill count at hour 7 for temperature only
    from stochastics.gridded.basin_series import extract_basin_series
    from stochastics.gridded.conventions import SCALE_FACTOR

    cache, _, _ = _cache(tmp_path, synthetic_store, synthetic_cache)

    # Act
    series = extract_basin_series(_basin(), "1980-01-01T00", "1980-01-02T05", cache=cache)

    # Assert: the basin series and its validity are as before; sub-basin A keeps hour 7, B loses it
    hour = np.arange(30)
    temperature = series.subbasin_valid["temperature"]
    assert temperature.shape == (30, 2) and temperature.dtype == np.bool_
    assert temperature[:, 0].all()
    np.testing.assert_array_equal(temperature[:, 1], hour != 7)
    assert series.subbasin_valid["precipitation"].all()
    assert not series.valid["temperature"][7] and np.isnan(series.basin_values["temperature"][7])
    assert series.subbasin_values["temperature"][7, 0] == (2931 + 7) * SCALE_FACTOR
    assert np.isnan(series.subbasin_values["temperature"][7, 1])
    masked = series.basin_masked_subbasin_values("temperature")
    assert np.isnan(masked[7]).all()
    np.testing.assert_array_equal(masked[hour != 7], series.subbasin_values["temperature"][hour != 7])
    with pytest.raises(KeyError, match="wind"):
        series.basin_masked_subbasin_values("wind")


@pytest.mark.parametrize("name", ["basin_series_1_0_partial_gap", "basin_series_1_0_unseen"])
def test_version_1_0_documents_read_with_their_recorded_fingerprints(tmp_path, name: str) -> None:
    # Arrange: pairs written by the version 1.0 writer (main 69ebb1f), before per-sub-basin validity
    from stochastics.gridded.basin_series import read_basin_series, write_basin_series

    recorded = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))

    # Act
    series = read_basin_series(FIXTURES / name)
    write_basin_series(series, tmp_path / "again")
    again = read_basin_series(tmp_path / "again")

    # Assert: the 1.0 fingerprint formula is unchanged, the sub-basin validity is the basin validity, and
    # a 1.1 rewrite keeps the series fingerprint
    assert recorded["version"] == "1.0"
    assert series.fingerprint == recorded["series_fingerprint"]
    for variable in series.variables:
        np.testing.assert_array_equal(series.subbasin_valid[variable],
                                      np.repeat(series.valid[variable][:, None], 2, axis=1))
        np.testing.assert_array_equal(series.basin_masked_subbasin_values(variable),
                                      series.subbasin_values[variable])
    assert again.fingerprint == series.fingerprint
    rewritten = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))
    assert rewritten["version"] == "1.1" and rewritten["series_fingerprint"] == recorded["series_fingerprint"]


def test_extraction_reproduces_the_version_1_0_arrays(tmp_path, synthetic_store, synthetic_cache) -> None:
    # Arrange: the same synthetic store the 1.0 fixtures were extracted from
    from stochastics.gridded.basin_series import extract_basin_series, read_basin_series

    cache, _, _ = _cache(tmp_path, synthetic_store, synthetic_cache)
    partial = read_basin_series(FIXTURES / "basin_series_1_0_partial_gap")
    unseen = read_basin_series(FIXTURES / "basin_series_1_0_unseen")

    # Act
    gap = extract_basin_series(_basin(), "1980-01-01T00", "1980-01-02T05", cache=cache)
    clean = extract_basin_series(_basin(), "1980-01-02T00", "1980-01-02T07", cache=cache)

    # Assert: bit for bit the 1.0 basin series and validity, and the 1.0 sub-basin series as the masked
    # view; without a partial sub-basin gap the sub-basin arrays themselves are unchanged
    for new, old in ((gap, partial), (clean, unseen)):
        for variable in old.variables:
            assert new.basin_values[variable].tobytes() == old.basin_values[variable].tobytes()
            assert new.valid[variable].tobytes() == old.valid[variable].tobytes()
            assert new.basin_masked_subbasin_values(variable).tobytes() == old.subbasin_values[variable].tobytes()
    for variable in unseen.variables:
        assert clean.subbasin_values[variable].tobytes() == unseen.subbasin_values[variable].tobytes()
        assert clean.subbasin_valid[variable].tobytes() == unseen.subbasin_valid[variable].tobytes()
    assert gap.subbasin_values["temperature"].tobytes() != partial.subbasin_values["temperature"].tobytes()


def test_version_1_1_pairs_hold_and_check_the_subbasin_validity(tmp_path, synthetic_store, synthetic_cache) -> None:
    # Arrange
    from stochastics.gridded.basin_series import (
        BASIN_SERIES_VERSION,
        extract_basin_series,
        read_basin_series,
        write_basin_series,
    )

    cache, _, _ = _cache(tmp_path, synthetic_store, synthetic_cache)
    series = extract_basin_series(_basin(), "1980-01-01T00", "1980-01-02T05", cache=cache)
    stem = tmp_path / "series"

    # Act
    write_basin_series(series, stem)
    restored = read_basin_series(stem)
    arrays = _arrays(stem)

    # Assert
    assert BASIN_SERIES_VERSION == "1.1"
    np.testing.assert_array_equal(arrays["temperature_subbasin_valid"], series.subbasin_valid["temperature"])
    for variable in series.variables:
        np.testing.assert_array_equal(restored.subbasin_valid[variable], series.subbasin_valid[variable])
        np.testing.assert_array_equal(restored.subbasin_values[variable], series.subbasin_values[variable])
    assert restored.fingerprint == series.fingerprint
    missing = {key: value for key, value in arrays.items() if key != "temperature_subbasin_valid"}
    _rewrite(stem, missing)
    with pytest.raises(ValueError, match="lacks the temperature_subbasin_valid"):
        read_basin_series(stem)
    flipped = dict(arrays, temperature_subbasin_valid=np.ones_like(arrays["temperature_subbasin_valid"]))
    _rewrite(stem, flipped)
    with pytest.raises(ValueError, match="inconsistent"):
        read_basin_series(stem)
    _rewrite(stem, missing, version="1.0")  # the same arrays declared 1.0 read with the derived validity
    legacy = read_basin_series(stem)
    assert not legacy.subbasin_valid["temperature"][7].any()


def test_aorc_record_adds_per_subbasin_series_with_their_own_validity(tmp_path, synthetic_store,
                                                                       synthetic_cache) -> None:
    # Arrange
    from stochastics.gridded.basin_series import extract_basin_series
    from stochastics.records import KELVIN_OFFSET, aorc_basin_record

    cache, _, _ = _cache(tmp_path, synthetic_store, synthetic_cache)
    series = extract_basin_series(_basin(), "1980-01-01T00", "1980-01-02T05", cache=cache)

    # Act
    plain = aorc_basin_record(series, step_hours=1.0)
    split = aorc_basin_record(series, step_hours=1.0, subbasin_series=True)
    daily = aorc_basin_record(series, subbasin_series=True)

    # Assert: the default record keeps its series; the split series carry the sub-basin validity
    assert plain.names == ("precipitation", "basin_precipitation", "temperature", "basin_temperature")
    assert split.names[4:] == ("precipitation:A", "precipitation:B", "temperature:A", "temperature:B")
    assert not plain.valid["temperature"][7] and not split.valid["temperature:B"][7]
    assert split.valid["temperature:A"].all()
    assert split["temperature:A"][7] == series.subbasin_values["temperature"][7, 0] - KELVIN_OFFSET
    assert split.units["temperature:A"] == "degC" and split.units["precipitation:B"] == "mm"
    assert daily.valid["temperature:A"][0] and not daily.valid["temperature:B"][0]
    assert not daily.valid["basin_temperature"][0]
    with pytest.raises(TypeError, match="subbasin_series"):
        aorc_basin_record(series, subbasin_series=1)
