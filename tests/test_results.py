"""Frequency-curve results contract tests: tables, metadata, companion files, and the manifest builder."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from stochastics import results as results_module
from stochastics.gridded import manifest

FINGERPRINT = "96cd0cf2e415d08c6b9606352d500c4fc01e54ae287c0e7afd013a0db8a15cee"


def _target(element: str = "Outlet", realizations: int = 1) -> dict[str, object]:
    levels = np.array([10.0, 20.0, 30.0])
    aeps = np.array([0.5, 0.1, 0.01, 0.001])
    rng = np.random.default_rng(7)
    return {
        "element": element,
        "output_type": "Outflow",
        "levels": levels,
        "exceedance_probabilities": aeps,
        "standard_errors": np.array([0.01, 0.005, 0.001]),
        "aep_curves": [np.sort(rng.uniform(size=3))[::-1] for _ in range(realizations)],
        "level_curves": [np.sort(rng.uniform(10.0, 30.0, size=4)) for _ in range(realizations)],
        "realization_count": realizations,
    }


def _results(realizations: int = 1, targets: int = 1) -> dict[str, object]:
    return {
        "mode": "Simple",
        "realization_count": realizations,
        "event_count": 12,
        "failed_event_count": 0,
        "elapsed_seconds": 0.5,
        "configuration_hash": "abc123",
        "catalog_fingerprint": FINGERPRINT,
        "warnings": [],
        "targets": [_target(f"Element-{index}", realizations) for index in range(targets)],
    }


def _metadata(**overrides: object) -> dict[str, object]:
    document: dict[str, object] = {
        "contract": results_module.RESULTS_CONTRACT,
        "version": results_module.RESULTS_CONTRACT_VERSION,
        "catalog_fingerprint": FINGERPRINT,
        "design": "UniformTranspositionDesign",
        "strata_count": 1,
        "events_per_stratum": 12,
        "seed": 42,
        "lambda_basin": 22.178353,
        "basin_hit_probability": 1.0,
        "unit_system": "USCustomary",
        "configuration_hash": "abc123",
        "generator": "test",
        "generator_version": "0.0",
    }
    document.update(overrides)
    return document


def _log(rows: int = 6, realizations: int = 1) -> dict[str, object]:
    rng = np.random.default_rng(11)
    per = rows // realizations
    return {
        "realization_indices": np.repeat(np.arange(realizations, dtype=np.int32), per),
        "event_indices": np.tile(np.arange(per, dtype=np.int32), realizations),
        "bin_indices": np.zeros(rows, dtype=np.int32),
        "months": np.full(rows, 6, dtype=np.int32),
        "storm_indices": np.array([0, 1, 0, 2, 1, 0], dtype=np.int32)[:rows],
        "placement_indices": np.array([5, 9, 5, 14, 9, 7], dtype=np.int32)[:rows],
        "multipliers": np.ones(rows, dtype=np.float64),
        "raw_weights": np.ones(rows, dtype=np.float64),
        "weights": np.full(rows, 1.0 / per, dtype=np.float64),
        "basin_average_depths": rng.uniform(1.0, 9.0, size=rows),
        "skipped": np.zeros(rows, dtype=bool),
        "failed": np.zeros(rows, dtype=bool),
        "target_element_names": ["Outlet", "Confluence"],
        "target_output_types": ["Outflow", "Outflow"],
        "outcomes": [rng.uniform(100.0, 900.0, size=rows), rng.uniform(50.0, 400.0, size=rows)],
    }


STORM_DATES = ["2001-06-01T12:00:00", "2005-07-02T00:00:00", "2010-09-03T06:00:00"]


# ---------------------------------------------------------------------------
# curves_table
# ---------------------------------------------------------------------------

def test_curves_table_single_pass_layout_and_values() -> None:
    results = _results()
    table = results_module.curves_table(results)
    assert table.schema.equals(results_module.CURVES_SCHEMA)
    target = results["targets"][0]
    levels = np.asarray(target["levels"])
    aeps = np.asarray(target["exceedance_probabilities"])
    assert table.num_rows == len(levels) + len(aeps)
    axis = table.column("axis").to_pylist()
    assert axis[: len(levels)] == ["aep-at-level"] * len(levels)
    assert axis[len(levels):] == ["level-at-aep"] * len(aeps)
    x = table.column("x").to_numpy()
    np.testing.assert_array_equal(x[: len(levels)], levels)
    np.testing.assert_array_equal(x[len(levels):], aeps)
    value = table.column("value").to_numpy()
    np.testing.assert_array_equal(value[: len(levels)], target["aep_curves"][0])
    np.testing.assert_array_equal(value[len(levels):], target["level_curves"][0])
    errors = table.column("standard_error").to_numpy()
    np.testing.assert_array_equal(errors[: len(levels)], target["standard_errors"])
    assert np.isnan(errors[len(levels):]).all()
    assert np.isnan(table.column("p50").to_numpy()).all()
    assert table.column("realization_count").to_pylist() == [1] * table.num_rows


def test_curves_table_full_uncertainty_mean_and_percentiles() -> None:
    results = _results(realizations=3)
    table = results_module.curves_table(results)
    target = results["targets"][0]
    levels = np.asarray(target["levels"])
    stacked = np.stack(target["aep_curves"])
    expected_mean = (stacked[0] + stacked[1] + stacked[2]) / 3.0
    value = table.column("value").to_numpy()[: len(levels)]
    np.testing.assert_array_equal(value, expected_mean)
    p95 = table.column("p95").to_numpy()[: len(levels)]
    np.testing.assert_allclose(p95, np.percentile(stacked, 95, axis=0), rtol=0, atol=0)
    assert np.isnan(table.column("standard_error").to_numpy()).all()


def test_ensemble_percentiles_are_the_numerics_type_seven_bit_for_bit() -> None:
    # The per-node percentiles are Statistics.Percentile over each node's finite members, not NumPy's linear method, whose
    # interpolation is written differently above the midpoint and can differ by an ulp.
    from pynumerics.statistics import percentile

    curves = np.random.default_rng(29).lognormal(3.0, 0.4, (200, 31))
    curves[5, 3], curves[9, 3], curves[:, 30] = np.nan, np.inf, np.nan
    rows = results_module._percentile_rows(list(curves))
    for row, k in zip(rows, (0.05, 0.25, 0.5, 0.75, 0.95), strict=True):
        for node in range(30):
            column = curves[:, node]
            assert row[node] == percentile(column[np.isfinite(column)], k)
        assert np.isnan(row[30])


def test_curves_table_reverses_ascending_aep_grids() -> None:
    results = _results()
    target = results["targets"][0]
    target["exceedance_probabilities"] = np.asarray(
        target["exceedance_probabilities"])[::-1].copy()
    target["level_curves"] = [np.asarray(curve)[::-1].copy()
                              for curve in target["level_curves"]]
    table = results_module.curves_table(results)
    level_rows = np.asarray(table.column("axis").to_pylist()) == "level-at-aep"
    x = table.column("x").to_numpy()[level_rows]
    assert np.all(np.diff(x) < 0)
    reference = results_module.curves_table(_results())
    for name in results_module.CURVES_SCHEMA.names:
        left = table.column(name).to_numpy(zero_copy_only=False)
        right = reference.column(name).to_numpy(zero_copy_only=False)
        np.testing.assert_array_equal(left, right)


def test_curves_table_rejects_empty_targets() -> None:
    results = _results()
    results["targets"] = []
    with pytest.raises(ValueError, match="no recording targets"):
        results_module.curves_table(results)
    results = _results()
    results["targets"][0]["aep_curves"] = []
    with pytest.raises(ValueError, match="retains no realization curves"):
        results_module.curves_table(results)


# ---------------------------------------------------------------------------
# responses_table
# ---------------------------------------------------------------------------

def test_responses_table_columns_and_unrouted_nan() -> None:
    log = _log()
    log["skipped"][1] = True
    log["failed"][3] = True
    table = results_module.responses_table(log, FINGERPRINT)
    assert table.schema.names == ["event_id", "realization",
                                  "peak__Outlet__Outflow", "peak__Confluence__Outflow"]
    identifiers = manifest.event_ids(FINGERPRINT, log["storm_indices"],
                                     log["placement_indices"], log["multipliers"])
    assert table.column("event_id").to_pylist() == identifiers.tolist()
    peaks = table.column("peak__Outlet__Outflow").to_numpy()
    assert np.isnan(peaks[[1, 3]]).all()
    routed = np.ones(len(peaks), dtype=bool)
    routed[[1, 3]] = False
    np.testing.assert_array_equal(peaks[routed], np.asarray(log["outcomes"][0])[routed])


def test_responses_table_rejects_empty() -> None:
    log = _log()
    for key, value in log.items():
        if isinstance(value, np.ndarray):
            log[key] = value[:0]
    with pytest.raises(ValueError, match="no rows"):
        results_module.responses_table(log, FINGERPRINT)


# ---------------------------------------------------------------------------
# manifest_from_event_log
# ---------------------------------------------------------------------------

def test_manifest_from_event_log_folds_duplicates_and_composes_aep() -> None:
    log = _log()
    depths = np.array([3.0, 5.0, 3.0, 9.0, 5.0, 1.0])
    log["basin_average_depths"] = depths
    lambda_basin = 22.0
    table, metadata = results_module.manifest_from_event_log(
        log, catalog_fingerprint=FINGERPRINT, storm_dates=STORM_DATES, grid_columns=4,
        lambda_basin=lambda_basin, design="uniform-mc", depth_unit="in",
        generator="test", generator_version="0.0")
    # rows 0 and 2 are the same (storm, placement, multiplier); row 4 repeats row 1
    assert table.num_rows == 4
    weights = np.asarray(table.column("weight").to_numpy())
    np.testing.assert_allclose(weights, [2.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
    assert abs(float(weights.sum()) - 1.0) < 1e-12
    # weak-inequality exceedance over ALL six log rows, then the Poisson composition
    exceedance = np.array([(np.asarray(log["weights"]) * (depths >= depth)).sum()
                           for depth in [3.0, 5.0, 9.0, 1.0]])
    expected = 1.0 - np.exp(-lambda_basin * np.minimum(exceedance, 1.0))
    np.testing.assert_allclose(table.column("aep_annual").to_numpy(), expected, rtol=1e-15)
    rows = table.column("placement_row").to_pylist()
    cols = table.column("placement_col").to_pylist()
    placements = table.column("placement_index").to_pylist()
    assert all(p == r * 4 + c for p, r, c in zip(placements, rows, cols))
    assert metadata["normalization"] == "unnormalized"
    assert metadata["lambda_basin"] == lambda_basin


def test_manifest_from_event_log_labels_stratified_is_normalization() -> None:
    log = _log()
    _table, metadata = results_module.manifest_from_event_log(
        log, catalog_fingerprint=FINGERPRINT, storm_dates=STORM_DATES, grid_columns=4,
        lambda_basin=22.0, design="stratified-is", depth_unit="in",
        generator="test", generator_version="0.0")
    # The event log carries exact per-stratum masses for the importance design: the
    # contract's self-normalized-within-stratum reading, never unnormalized.
    assert metadata["normalization"] == "self-normalized-within-stratum"


def test_manifest_from_event_log_round_trips_through_writer(tmp_path: Path) -> None:
    log = _log()
    table, metadata = results_module.manifest_from_event_log(
        log, catalog_fingerprint=FINGERPRINT, storm_dates=STORM_DATES, grid_columns=4,
        lambda_basin=22.0, design="uniform-mc", depth_unit="in",
        generator="test", generator_version="0.0")
    parquet_path, csv_path = manifest.write_event_manifest(tmp_path / "toy", table, metadata)
    columns, read_metadata = manifest.read_event_manifest(parquet_path)
    assert len(columns["event_id"]) == table.num_rows
    assert read_metadata["lambda_basin"] == 22.0
    assert csv_path.read_text(encoding="utf-8").count("\n") == table.num_rows + 8 + 1


def test_manifest_from_event_log_rejects_bad_input() -> None:
    log = _log(rows=6, realizations=2)
    with pytest.raises(ValueError, match="more than one realization"):
        results_module.manifest_from_event_log(
            log, catalog_fingerprint=FINGERPRINT, storm_dates=STORM_DATES, grid_columns=4,
            lambda_basin=22.0, design="uniform-mc", depth_unit="in",
            generator="test", generator_version="0.0")
    log = _log()
    with pytest.raises(ValueError, match="no storm date"):
        results_module.manifest_from_event_log(
            log, catalog_fingerprint=FINGERPRINT, storm_dates=STORM_DATES[:2], grid_columns=4,
            lambda_basin=22.0, design="uniform-mc", depth_unit="in",
            generator="test", generator_version="0.0")


# ---------------------------------------------------------------------------
# writers and readers
# ---------------------------------------------------------------------------

def test_write_frequency_curves_round_trip_and_determinism(tmp_path: Path) -> None:
    table = results_module.curves_table(_results(targets=2))
    metadata = _metadata(manifest_sha256=FINGERPRINT)
    parquet_path, csv_path = results_module.write_frequency_curves(
        tmp_path / "toy", table, metadata)
    assert parquet_path.name == "toy.curves.parquet"
    assert csv_path.name == "toy.curves.csv"
    columns, read_metadata = results_module.read_frequency_curves(parquet_path)
    np.testing.assert_array_equal(columns["x"], table.column("x").to_numpy())
    assert read_metadata["lambda_basin"] == 22.178353
    assert read_metadata["manifest_sha256"] == FINGERPRINT
    first_parquet = parquet_path.read_bytes()
    first_csv = csv_path.read_bytes()
    results_module.write_frequency_curves(tmp_path / "toy", table, metadata)
    assert parquet_path.read_bytes() == first_parquet
    assert csv_path.read_bytes() == first_csv
    header = first_csv.decode("utf-8").splitlines()
    assert header[len(read_metadata)] == ",".join(results_module.CURVES_SCHEMA.names)


def test_concurrent_writers_of_one_stem_both_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Regression: every writer staged its artifact in the one fixed
    # "<name>.partial" file, so two writers of one stem shared it: the first rename took the
    # other's staged file away and the second writer failed. Each writer reserves its own
    # partial, so both complete and the published twins are whole.
    import threading

    import pyarrow.parquet as pq

    table = results_module.curves_table(_results(targets=2))
    metadata = _metadata()
    reference_parquet, reference_csv = results_module.write_frequency_curves(tmp_path / "reference", table, metadata)
    # Hold each writer after it stages its Parquet file until the other has staged too.
    barrier = threading.Barrier(2, timeout=30)
    write_table = pq.write_table

    def staged_write_table(*args: object, **kwargs: object) -> None:
        write_table(*args, **kwargs)
        barrier.wait()

    monkeypatch.setattr(results_module.pq, "write_table", staged_write_table)
    errors: list[BaseException] = []

    def write() -> None:
        try:
            results_module.write_frequency_curves(tmp_path / "shared", table, metadata)
        except BaseException as error:  # collected and asserted below
            errors.append(error)

    writers = [threading.Thread(target=write) for _ in range(2)]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(timeout=60)
    assert not errors, errors
    assert (tmp_path / "shared.curves.parquet").read_bytes() == reference_parquet.read_bytes()
    assert (tmp_path / "shared.curves.csv").read_bytes() == reference_csv.read_bytes()
    assert not list(tmp_path.glob("*.partial"))


def test_write_responses_round_trip(tmp_path: Path) -> None:
    log = _log()
    table = results_module.responses_table(log, FINGERPRINT)
    parquet_path, _csv_path = results_module.write_responses(
        tmp_path / "toy", table, _metadata())
    columns, metadata = results_module.read_responses(parquet_path)
    np.testing.assert_array_equal(columns["peak__Outlet__Outflow"],
                                  table.column("peak__Outlet__Outflow").to_numpy())
    assert metadata["contract"] == results_module.RESULTS_CONTRACT
    digest = results_module.file_sha256(parquet_path)
    assert len(digest) == 64 and digest == results_module.file_sha256(parquet_path)


def test_files_sha256_hashes_the_ordered_digests(tmp_path: Path) -> None:
    first, second = tmp_path / "a.bin", tmp_path / "b.bin"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    a, b = results_module.file_sha256(first), results_module.file_sha256(second)
    assert results_module.files_sha256([first]) == a
    assert results_module.files_sha256([first, second]) == hashlib.sha256(f"{a}\n{b}".encode("ascii")).hexdigest()
    assert results_module.files_sha256([second, first]) != results_module.files_sha256([first, second])
    with pytest.raises(ValueError, match="at least one file"):
        results_module.files_sha256([])


def test_writers_reject_wrong_layouts(tmp_path: Path) -> None:
    curves = results_module.curves_table(_results())
    with pytest.raises(ValueError, match="responses layout"):
        results_module.write_responses(tmp_path / "toy", curves, _metadata())
    responses = results_module.responses_table(_log(), FINGERPRINT)
    with pytest.raises(ValueError, match="curves schema"):
        results_module.write_frequency_curves(tmp_path / "toy", responses, _metadata())
    bad = pa.table({"event_id": pa.array(["a"], type=pa.string()),
                    "realization": pa.array([0], type=pa.int32()),
                    "notpeak": pa.array([1.0], type=pa.float64())})
    with pytest.raises(ValueError, match="peak__"):
        results_module.write_responses(tmp_path / "toy", bad, _metadata())


def test_metadata_validation_errors(tmp_path: Path) -> None:
    table = results_module.curves_table(_results())
    incomplete = _metadata()
    del incomplete["seed"]
    with pytest.raises(ValueError, match="lacks"):
        results_module.write_frequency_curves(tmp_path / "toy", table, incomplete)
    with pytest.raises(ValueError, match="contract"):
        results_module.write_frequency_curves(
            tmp_path / "toy", table, _metadata(contract="something-else"))
    with pytest.raises(ValueError, match="manifest_sha256"):
        results_module.write_frequency_curves(
            tmp_path / "toy", table, _metadata(manifest_sha256="short"))
    with pytest.raises(ValueError, match="finite"):
        results_module.write_frequency_curves(
            tmp_path / "toy", table, _metadata(lambda_basin=float("nan")))


def test_every_design_carries_the_transposition_entries(tmp_path: Path) -> None:
    # Regression: contract 1.1 required the storm-transposition entries
    # only when the design name contained "Transposition", which exempted EnumeratedDepthDesign,
    # and a minor version made required fields conditional. Version 1.2 requires them in every
    # artifact: transposition designs carry real values, the non-transposition drivers carry
    # the documented sentinels.
    table = results_module.curves_table(_results())
    enumerated = _metadata(design="EnumeratedDepthDesign")
    del enumerated["catalog_fingerprint"]
    with pytest.raises(ValueError, match="catalog_fingerprint"):
        results_module.write_frequency_curves(tmp_path / "enumerated", table, enumerated)
    sentinels = {"catalog_fingerprint": "", "lambda_basin": float("nan"), "basin_hit_probability": float("nan")}
    parquet, _ = results_module.write_frequency_curves(
        tmp_path / "rainfall", table, _metadata(design="RainfallFrequencySimulation", **sentinels))
    _, metadata = results_module.read_frequency_curves(parquet)
    assert metadata["version"] == "1.2" and metadata["catalog_fingerprint"] == ""
    assert np.isnan(metadata["lambda_basin"]) and np.isnan(metadata["basin_hit_probability"])
    # A driver without a catalog carries only the sentinels; a design with one carries real values.
    with pytest.raises(ValueError, match="sentinel"):
        results_module.write_frequency_curves(tmp_path / "a", table, _metadata(design="RainfallFrequencySimulation"))
    with pytest.raises(ValueError, match="finite"):
        results_module.write_frequency_curves(
            tmp_path / "b", table, _metadata(design="EnumeratedDepthDesign", lambda_basin=float("nan")))
    with pytest.raises(ValueError, match="catalog"):
        results_module.write_frequency_curves(
            tmp_path / "c", table, _metadata(design="ParametricTranspositionDesign", catalog_fingerprint=""))
    rainfall = _metadata(design="VolumeFrequencySimulation", **sentinels)
    del rainfall["lambda_basin"]
    with pytest.raises(ValueError, match="lambda_basin"):
        results_module.write_frequency_curves(tmp_path / "d", table, rainfall)


def test_read_rejects_foreign_parquet(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    plain = pa.table({"x": pa.array([1.0])})
    path = tmp_path / "plain.parquet"
    pq.write_table(plain, str(path))
    with pytest.raises(ValueError, match="no stochastics metadata"):
        results_module.read_frequency_curves(path)
