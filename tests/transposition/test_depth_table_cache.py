"""The once-per-study pair table: in-process reuse, the kept block scan and the checked depth-table cache file.

A table built once is reused by every parent and run of a study: designs, samplers and the parametric curves accept a
prepared ``TranspositionDepthTable`` (rebound, never trusted, when the kernels are another object of the same
binding), the catalog's block scan runs once per storm however many tables are built, and ``save``/``load``/``cached``
persist the table to a ``stochastics.transposition.depth-table`` file keyed by its context fingerprint, refusing a file
of another binding, duration or method and a corrupted one.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import zipfile
from datetime import datetime

import numpy as np
import pytest

import stochastics.catalog.storm as storm_module
from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid
from stochastics.recipe import GridDeclaration
from stochastics.recipe.parametric import parametric_rainfall_curves
from stochastics.sampling.events import create_event_sampler
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.basin_parent import fit_basin_parent
from stochastics.transposition.depth_table import DEPTH_TABLE_CONTRACT, TranspositionDepthTable
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.prepared import cached_prepared, load_prepared, save_prepared

PARENT = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
MAGNITUDE = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=10, scale="uniform",
                                    rule="uniform_in_probability")
GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")


def _design(method: str = "fft") -> ParametricTranspositionDesign:
    """A parametric design over the synthetic catalog's parent with ten magnitude strata."""
    return ParametricTranspositionDesign(PARENT, "mm", (0.5, 1.0), magnitude=MAGNITUDE, depth_method=method, pattern_pairing="rank-band")


def _curves(design: ParametricTranspositionDesign, kernels: ResponseKernels):
    """The annual-strata curves of a design."""
    return parametric_rainfall_curves(design, kernels.catalog, kernels, grid=GRID, scope="annual", master_seed=11,
                                      events_per_stratum=40, aeps=(0.3, 0.1, 0.02))


def _same_run(left, right) -> None:
    """Assert two parametric runs are bit-identical: every recipe column, every value and every curve."""
    a, b = left.recipe.events().columns, right.recipe.events().columns
    assert list(a) == list(b)
    for name in a:
        left_column, right_column = np.asarray(a[name]), np.asarray(b[name])
        if left_column.dtype == object:
            assert left_column.tolist() == right_column.tolist(), name
        else:
            assert left_column.tobytes() == right_column.tobytes(), name
    assert left.values.tobytes() == right.values.tobytes()
    assert np.asarray(left.curves.level_at_aep).tobytes() == np.asarray(right.curves.level_at_aep).tobytes()


def _same_table(left: TranspositionDepthTable, right: TranspositionDepthTable) -> None:
    """Assert two tables hold the same arrays bit for bit and the same identities."""
    for name in ("storm_indices", "placement_indices", "depths", "peak_start_hours", "nominal_probabilities"):
        assert getattr(left, name).tobytes() == getattr(right, name).tobytes(), name
    assert (left.method, left.critical_duration_hours) == (right.method, right.critical_duration_hours)
    assert (left.context_fingerprint, left.metric_fingerprint) == (right.context_fingerprint, right.metric_fingerprint)


@pytest.fixture(scope="module")
def kernels() -> ResponseKernels:
    """The synthetic catalog's prepared kernels."""
    return parametric_kernels()


@pytest.fixture(scope="module")
def table(kernels: ResponseKernels) -> TranspositionDepthTable:
    """The FFT table at the critical duration."""
    return TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")


# -- in-process reuse ---------------------------------------------------------------------------------------------


def test_a_bound_table_gives_the_run_a_fresh_build_gives(kernels, table):
    # Arrange
    bound = _design()
    bound.bind_depth_table(table)

    # Act
    fresh, reused = _curves(_design(), kernels), _curves(bound, kernels)

    # Assert
    _same_run(fresh, reused)


def test_a_table_bound_to_equal_content_kernels_is_rebound_and_gives_the_same_run(kernels, table):
    # Arrange: another kernels object over a clone of the catalog (the same content)
    other = ResponseKernels(kernels.catalog.clone(), kernels.watershed, kernels.placement_region,
                            kernels.sub_basin_masks).prepare()
    bound = _design()
    bound.bind_depth_table(table)

    # Act
    fresh, reused = _curves(_design(), other), _curves(bound, other)

    # Assert
    _same_run(fresh, reused)


def test_a_design_refuses_a_table_of_another_binding(table):
    # Arrange: kernels of another catalog
    other = parametric_kernels(seed=4)
    design = _design()
    design.bind_depth_table(table)

    # Act / Assert
    with pytest.raises(ValueError, match="rainfall, geometry"):
        design.prepare(other.catalog, other)


def test_a_design_refuses_a_table_at_another_duration(kernels):
    # Arrange
    design = _design()
    design.bind_depth_table(TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS - 1.0))

    # Act / Assert
    with pytest.raises(ValueError, match="critical duration"):
        design.prepare(kernels.catalog, kernels)


def test_rebinding_to_the_same_kernels_returns_the_table(kernels, table):
    # Act / Assert
    assert table.rebind(kernels) is table


def test_the_sampler_and_the_fit_reuse_a_supplied_table(kernels, table):
    # Act
    fresh = create_event_sampler(kernels, depth_units="mm", critical_duration_hours=CRITICAL_DURATION_HOURS,
                                 band_probability_ends=(0.5, 1.0), parent=PARENT, pattern_pairing="rank-band")
    reused = create_event_sampler(kernels, depth_units="mm", critical_duration_hours=CRITICAL_DURATION_HOURS,
                                  band_probability_ends=(0.5, 1.0), parent=PARENT, depth_table=table, pattern_pairing="rank-band")
    fit_fresh = fit_basin_parent(kernels, threshold=1.0, depth_units="mm",
                                 critical_duration_hours=CRITICAL_DURATION_HOURS)
    fit_reused = fit_basin_parent(table, threshold=1.0, depth_units="mm")

    # Assert
    assert reused.depth_table is table
    _same_table(fresh.depth_table, reused.depth_table)
    assert fit_fresh.to_dict() == fit_reused.to_dict()


# -- the block scan runs once -------------------------------------------------------------------------------------


def test_the_block_scan_runs_once_per_storm_however_many_tables_are_built(monkeypatch):
    # Arrange: count the compiled scans
    calls = []
    scan = storm_module._first_invalid_depth

    def counting(flat):
        calls.append(flat.size)
        return scan(flat)

    monkeypatch.setattr(storm_module, "_first_invalid_depth", counting)
    kernels = parametric_kernels(storms=12)
    storms = len(kernels.catalog.storms)
    rerated = kernels.catalog.with_arrival_rate(0.5, "user_specified")
    rerated_kernels = ResponseKernels(rerated, kernels.watershed, kernels.placement_region,
                                      kernels.sub_basin_masks).prepare()

    # Act
    first = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS)
    TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    first.rebind(rerated_kernels)
    kernels.catalog.validate()
    rerated.validate()

    # Assert
    assert len(calls) == storms


def test_an_invalid_block_is_refused_on_every_call():
    # Arrange
    block = np.ones((2, 1, 2), dtype=np.float32)
    block[1, 0, 1] = -1.0
    storm = CatalogStorm(block, 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 2.0, 10.0)
    catalog = StormCatalog(Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST"), [storm], 10.0, 2.0, 1.0)

    # Act
    first, second = storm.validate(), storm.validate()
    copy = storm.clone().validate()

    # Assert
    assert first == second == copy
    assert not first[0] and "flat index 3" in first[1][0]
    assert not catalog.validate()[0] and not catalog.validate()[0]
    basin = CellWeightMask(catalog.grid, [0], [1.0], 1.0)
    with pytest.raises(ValueError, match="must be valid"):
        TranspositionDepthTable.create(ResponseKernels(catalog, basin, _placements(basin)))


def _placements(basin: CellWeightMask):
    """The placements of a one-cell basin over the two-cell grid."""
    from stochastics.geometry import valid_placements

    domain = CellWeightMask(basin.grid, [0, 1], [1.0, 1.0], 2.0)
    return valid_placements(basin, domain)


# -- the cache file -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["exact", "fft"])
def test_a_saved_table_loads_bit_for_bit_and_gives_the_same_run(kernels, tmp_path, method):
    # Arrange
    built = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method=method)
    path = tmp_path / "table.npz"

    # Act
    manifest = built.save(path)
    loaded = TranspositionDepthTable.load(path, kernels, CRITICAL_DURATION_HOURS, method)
    design = _design(method)
    design.bind_depth_table(loaded)

    # Assert
    assert manifest["contract"] == DEPTH_TABLE_CONTRACT
    assert manifest["context_fingerprint"] == built.context_fingerprint
    _same_table(built, loaded)
    _same_run(_curves(_design(method), kernels), _curves(design, kernels))


def test_equal_tables_save_to_identical_bytes(kernels, table, tmp_path):
    # Act
    table.save(tmp_path / "a.npz")
    TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft").save(tmp_path / "b.npz")

    # Assert
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()


def test_a_cache_of_another_binding_duration_or_method_is_refused(kernels, table, tmp_path):
    # Arrange
    path = tmp_path / "table.npz"
    table.save(path)
    other = parametric_kernels(seed=4)

    # Act / Assert
    with pytest.raises(ValueError, match="context fingerprint"):
        TranspositionDepthTable.load(path, other, CRITICAL_DURATION_HOURS, "fft")
    with pytest.raises(ValueError, match="critical duration"):
        TranspositionDepthTable.load(path, kernels, CRITICAL_DURATION_HOURS - 1.0, "fft")
    with pytest.raises(ValueError, match="method"):
        TranspositionDepthTable.load(path, kernels, CRITICAL_DURATION_HOURS, "exact")


def test_a_rerated_catalog_refuses_the_cache_of_its_parent(kernels, table, tmp_path):
    # Arrange: the content fingerprint binds the rate, so a cache is per catalog content (rebind shares the depths)
    path = tmp_path / "table.npz"
    table.save(path)
    rerated = ResponseKernels(kernels.catalog.with_arrival_rate(0.5, "user_specified"), kernels.watershed,
                              kernels.placement_region, kernels.sub_basin_masks).prepare()

    # Act / Assert
    with pytest.raises(ValueError, match="context fingerprint"):
        TranspositionDepthTable.load(path, rerated, CRITICAL_DURATION_HOURS, "fft")


def _rewrite(path, member: str, edit) -> None:
    """Rewrite one member of a cache archive through ``edit(bytes) -> bytes``, keeping the others."""
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: archive.read(info.filename) for info in archive.infolist()}
    members[member] = edit(members[member])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def test_a_corrupted_array_is_refused(kernels, table, tmp_path):
    # Arrange: flip the last byte of the depths
    path = tmp_path / "table.npz"
    table.save(path)
    _rewrite(path, "depths.npy", lambda payload: payload[:-1] + bytes([payload[-1] ^ 0xFF]))

    # Act / Assert
    with pytest.raises(ValueError, match="digest"):
        TranspositionDepthTable.load(path, kernels, CRITICAL_DURATION_HOURS, "fft")


def test_a_consistently_rewritten_array_is_refused_by_the_structure_checks(kernels, table, tmp_path):
    # Arrange: change a nominal probability and record the new digest in the manifest
    path = tmp_path / "table.npz"
    table.save(path)
    with zipfile.ZipFile(path) as archive:
        payload = archive.read("nominal_probabilities.npy")
        manifest_payload = archive.read("manifest.npy")
    array = np.load(io.BytesIO(payload))
    array[0] *= 2.0
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, array, version=(1, 0), allow_pickle=False)
    manifest_array = np.load(io.BytesIO(manifest_payload))
    manifest = json.loads(bytes(manifest_array).decode("utf-8"))
    manifest["arrays"]["nominal_probabilities"]["sha256"] = hashlib.sha256(buffer.getvalue()).hexdigest()
    encoded = io.BytesIO()
    np.lib.format.write_array(encoded, np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8),
                              version=(1, 0), allow_pickle=False)
    _rewrite(path, "nominal_probabilities.npy", lambda _: buffer.getvalue())
    _rewrite(path, "manifest.npy", lambda _: encoded.getvalue())

    # Act / Assert
    with pytest.raises(ValueError, match="nominal probabilities"):
        TranspositionDepthTable.load(path, kernels, CRITICAL_DURATION_HOURS, "fft")


def test_a_file_that_is_not_a_cache_is_refused(kernels, tmp_path):
    # Arrange
    path = tmp_path / "table.npz"
    path.write_bytes(b"not a zip archive")

    # Act / Assert
    with pytest.raises(ValueError, match="not a depth-table cache"):
        TranspositionDepthTable.load(path, kernels, CRITICAL_DURATION_HOURS, "fft")


def test_cached_builds_once_and_then_loads(kernels, tmp_path):
    # Act
    first, first_loaded = TranspositionDepthTable.cached(kernels, CRITICAL_DURATION_HOURS, tmp_path, method="fft")
    second, second_loaded = TranspositionDepthTable.cached(kernels, CRITICAL_DURATION_HOURS, tmp_path, method="fft")
    exact, exact_loaded = TranspositionDepthTable.cached(kernels, CRITICAL_DURATION_HOURS, tmp_path, method="exact")

    # Assert
    assert (first_loaded, second_loaded, exact_loaded) == (False, True, False)
    _same_table(first, second)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        f"{t.context_fingerprint}.depth-table.npz" for t in (first, exact))


# -- the prepared kernels: cached once, rebound for a re-rated catalog, restored without reading a block ----------


def _second_process(kernels: ResponseKernels) -> StormCatalog:
    """The catalog as another process loads it: equal content, storms that have scanned nothing."""
    return pickle.loads(pickle.dumps(kernels.catalog))


def _same_preparation(left: ResponseKernels, right: ResponseKernels) -> None:
    """Assert two prepared kernels hold the same state bit for bit."""
    storms = len(left.catalog.storms)
    for j in range(storms):
        assert left.collapsed_field(j).tobytes() == right.collapsed_field(j).tobytes()
        assert left.valid_placements(j).tobytes() == right.valid_placements(j).tobytes()
    for s in range(len(left.sub_basin_masks)):
        for a, b in zip(left.sub_basin_cells(s), right.sub_basin_cells(s), strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert np.asarray(left.watershed_weighted).tobytes() == np.asarray(right.watershed_weighted).tobytes()


def test_cached_kernels_restore_the_fresh_preparation_and_read_no_block(kernels, tmp_path, monkeypatch):
    # Arrange: a cold run prepares and writes both caches
    cold, cold_loaded = cached_prepared(kernels.catalog, kernels.watershed, kernels.placement_region,
                                        kernels.sub_basin_masks, tmp_path)
    table, _ = TranspositionDepthTable.cached(cold, CRITICAL_DURATION_HOURS, tmp_path, method="fft")
    catalog = _second_process(kernels)
    reads = []
    block_reader = CatalogStorm._array

    def counting(storm):
        reads.append(storm)
        return block_reader(storm)

    monkeypatch.setattr(CatalogStorm, "_array", counting)

    # Act: a warm run restores the kernels and the table and validates the catalog
    warm, warm_loaded = cached_prepared(catalog, kernels.watershed, kernels.placement_region,
                                        kernels.sub_basin_masks, tmp_path)
    loaded, table_loaded = TranspositionDepthTable.cached(warm, CRITICAL_DURATION_HOURS, tmp_path, method="fft")
    valid = catalog.validate()[0]

    # Assert
    assert (cold_loaded, warm_loaded, table_loaded, valid) == (False, True, True, True)
    assert reads == []
    _same_preparation(kernels, warm)
    _same_table(table, loaded)
    assert loaded.metric_fingerprint == table.metric_fingerprint


def test_a_restored_block_scan_that_disagrees_with_the_storm_is_refused(kernels, tmp_path):
    # Arrange: record an invalid index for the first storm, whose own scan found none
    path = tmp_path / "kernels.prepared.npz"
    save_prepared(kernels, path)
    with zipfile.ZipFile(path) as archive:
        payload = archive.read("storm_depth_scans.npy")
        manifest_payload = archive.read("manifest.npy")
    scans = np.load(io.BytesIO(payload))
    scans[0] = 0
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, scans, version=(1, 0), allow_pickle=False)
    manifest = json.loads(bytes(np.load(io.BytesIO(manifest_payload))).decode("utf-8"))
    manifest["arrays"]["storm_depth_scans"]["sha256"] = hashlib.sha256(buffer.getvalue()).hexdigest()
    encoded = io.BytesIO()
    np.lib.format.write_array(encoded, np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8),
                              version=(1, 0), allow_pickle=False)
    _rewrite(path, "storm_depth_scans.npy", lambda _: buffer.getvalue())
    _rewrite(path, "manifest.npy", lambda _: encoded.getvalue())

    # Act / Assert
    with pytest.raises(ValueError, match="disagrees"):
        load_prepared(path, kernels.catalog, kernels.watershed, kernels.placement_region, kernels.sub_basin_masks)


def test_a_cached_kernel_file_of_another_catalog_or_corrupted_is_refused(kernels, tmp_path):
    # Arrange
    _, _ = cached_prepared(kernels.catalog, kernels.watershed, kernels.placement_region, kernels.sub_basin_masks,
                           tmp_path)
    (path,) = tmp_path.iterdir()
    other = parametric_kernels(seed=4)

    # Act / Assert
    with pytest.raises(ValueError, match="catalog fingerprint"):
        load_prepared(path, other.catalog, kernels.watershed, kernels.placement_region, kernels.sub_basin_masks)
    _rewrite(path, "collapsed_values.npy", lambda payload: payload[:-1] + bytes([payload[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="does not match its manifest record"):
        cached_prepared(kernels.catalog, kernels.watershed, kernels.placement_region, kernels.sub_basin_masks,
                        tmp_path)


def test_rerated_kernels_share_the_preparation_and_route_as_freshly_prepared_ones(kernels, table):
    # Arrange
    rerated = kernels.catalog.with_arrival_rate(0.5, "user_specified")
    fresh = ResponseKernels(rerated, kernels.watershed, kernels.placement_region, kernels.sub_basin_masks).prepare()

    # Act
    shared = kernels.with_catalog(rerated)
    rebound, reference = table.rebind(shared), table.rebind(fresh)

    # Assert
    assert shared.catalog is rerated and shared.shares_preparation(kernels)
    assert kernels.with_catalog(kernels.catalog) is kernels
    _same_preparation(fresh, shared)
    _same_table(reference, rebound)
    design, reference_design = _design(), _design()
    design.bind_depth_table(table)
    _same_run(_curves(reference_design, fresh), _curves(design, shared))


def test_rebinding_kernels_to_another_storm_set_is_refused(kernels):
    # Act / Assert
    with pytest.raises(ValueError, match="storm objects"):
        kernels.with_catalog(parametric_kernels(seed=4).catalog)


def _save_in_two_threads(monkeypatch, module, save) -> tuple[list[BaseException], set[str]]:
    """Run ``save`` in two threads that both finish writing their partial before either publishes it.

    Returns the errors the threads raised and the names of the partials they published.
    """
    import threading

    barrier = threading.Barrier(2, timeout=30)
    publish = module.replace_with_retry

    partials: set[str] = set()

    def held(source, destination):
        partials.add(source.name)
        barrier.wait()
        publish(source, destination)

    monkeypatch.setattr(module, "replace_with_retry", held)
    errors: list[BaseException] = []

    def run():
        try:
            save()
        except BaseException as error:  # noqa: BLE001 - collected for the assertion
            errors.append(error)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors, partials


def test_two_threads_saving_the_same_table_both_publish_it(kernels, table, tmp_path, monkeypatch):
    # Arrange
    import stochastics.transposition.depth_table as depth_table_module

    path = tmp_path / "table.npz"

    # Act
    errors, partials = _save_in_two_threads(monkeypatch, depth_table_module, lambda: table.save(path))

    # Assert: each thread wrote its own partial, so both published and no partial is left
    assert errors == [] and len(partials) == 2
    loaded = TranspositionDepthTable.load(path, kernels, CRITICAL_DURATION_HOURS, table.method)
    assert np.array_equal(loaded.depths, table.depths)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["table.npz"]


def test_two_threads_saving_the_same_kernels_both_publish_them(kernels, tmp_path, monkeypatch):
    # Arrange
    import stochastics.transposition.prepared as prepared_module

    path = tmp_path / "kernels.npz"

    # Act
    errors, partials = _save_in_two_threads(monkeypatch, prepared_module, lambda: save_prepared(kernels, path))

    # Assert
    assert errors == [] and len(partials) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kernels.npz"]


# -- the exact-pair cache -------------------------------------------------------------------------------------------


def test_saved_exact_pairs_are_restored_bit_for_bit_and_read_no_block(kernels, tmp_path, monkeypatch):
    # Arrange: a cold run evaluates drawn pairs and keeps them beside the table
    cold, _ = TranspositionDepthTable.cached(kernels, CRITICAL_DURATION_HOURS, tmp_path, method="fft")
    pairs = np.array([5, 3, 400, 3, cold.pair_count - 1], dtype=np.int64)
    depths, starts = cold.pair_peaks(pairs)
    manifest = cold.save_exact_pairs()
    catalog = _second_process(kernels)
    warm_kernels, _ = cached_prepared(catalog, kernels.watershed, kernels.placement_region, kernels.sub_basin_masks,
                                      tmp_path)
    reads = []
    block_reader = CatalogStorm._array

    def counting(storm):
        reads.append(storm)
        return block_reader(storm)

    # Act: a warm run restores the table and its evaluated pairs
    TranspositionDepthTable.cached(warm_kernels, CRITICAL_DURATION_HOURS, tmp_path, method="fft")  # prepared caches
    monkeypatch.setattr(CatalogStorm, "_array", counting)
    warm, _ = TranspositionDepthTable.cached(warm_kernels, CRITICAL_DURATION_HOURS, tmp_path, method="fft")
    again, again_starts = warm.pair_peaks(pairs)

    # Assert
    assert manifest["evaluated_pairs"] == 4 and manifest["context_fingerprint"] == cold.context_fingerprint
    assert reads == []
    assert again.tobytes() == depths.tobytes() and again_starts.tobytes() == starts.tobytes()


def test_saving_exact_pairs_merges_with_the_file_and_gives_identical_bytes(kernels, tmp_path):
    # Arrange: two tables of one binding evaluate different pairs
    first = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    second = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    first.pair_peaks([1, 2])
    second.pair_peaks([2, 7])
    path = tmp_path / "pairs.exact-pairs.npz"

    # Act
    first.save_exact_pairs(path)
    merged = second.save_exact_pairs(path)
    third = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    third.pair_peaks([7, 2, 1])
    other = tmp_path / "other.exact-pairs.npz"
    third.save_exact_pairs(other)

    # Assert: the file holds the union, written the same way whatever order the pairs were evaluated in
    assert merged["evaluated_pairs"] == 3
    assert path.read_bytes() == other.read_bytes()


def test_an_exact_pair_file_of_another_binding_or_altered_is_refused(kernels, table, tmp_path):
    # Arrange
    other = TranspositionDepthTable.create(kernels, 1.0, method="fft")
    other.pair_peaks([0, 1])
    foreign = tmp_path / "foreign.exact-pairs.npz"
    other.save_exact_pairs(foreign)
    fresh = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    fresh.pair_peaks([0, 1])
    own = tmp_path / "own.exact-pairs.npz"
    fresh.save_exact_pairs(own)
    with zipfile.ZipFile(own) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    altered = dict(members)
    depths = np.load(io.BytesIO(members["depths.npy"]))
    buffer = io.BytesIO()
    np.save(buffer, depths + 1.0)
    altered["depths.npy"] = buffer.getvalue()
    corrupt = tmp_path / "corrupt.exact-pairs.npz"
    with zipfile.ZipFile(corrupt, "w") as archive:
        for name, payload in altered.items():
            archive.writestr(name, payload)

    # Act / Assert
    with pytest.raises(ValueError, match="another binding"):
        fresh.load_exact_pairs(foreign)
    with pytest.raises(ValueError, match="digest"):
        fresh.load_exact_pairs(corrupt)
    with pytest.raises(ValueError, match="not an exact-pair cache"):
        fresh.load_exact_pairs(tmp_path / "missing.npz")


def test_a_held_pair_that_disagrees_with_the_file_is_refused(kernels, tmp_path):
    # Arrange: a valid file whose value of a pair differs from what the table evaluated
    table = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    table.pair_peaks([4])
    path = tmp_path / "pairs.exact-pairs.npz"
    table.save_exact_pairs(path)
    mismatched = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    depth, start = mismatched.pair_peak(4)
    mismatched._exact[4] = (depth * (1.0 + 1e-15), start)

    # Act / Assert
    with pytest.raises(ValueError, match="pair 4 disagrees"):
        mismatched.load_exact_pairs(path)


def test_exact_pairs_need_an_fft_table_and_a_destination(kernels):
    # Arrange
    exact = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="exact")
    fft = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")

    # Act / Assert
    with pytest.raises(ValueError, match="already exact"):
        exact.save_exact_pairs("unused.npz")
    with pytest.raises(ValueError, match="give a path"):
        fft.save_exact_pairs()


def test_a_rebound_table_shares_the_evaluated_pairs(kernels, table):
    # Arrange
    rated = kernels.with_catalog(kernels.catalog.with_arrival_rate(3.5, "user_specified"))
    table.pair_peaks([9, 11])

    # Act
    rebound = table.rebind(rated)

    # Assert
    assert rebound._exact is table._exact


def test_a_refused_exact_pair_file_adds_no_value(kernels, tmp_path):
    # Arrange: a valid file of pairs 1 and 4; the table holds a different value of pair 4 only
    source = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    source.pair_peaks([1, 4])
    path = tmp_path / "pairs.exact-pairs.npz"
    source.save_exact_pairs(path)
    table = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    depth, start = table.pair_peak(4)
    table._exact[4] = (depth * (1.0 + 1e-15), start)

    # Act
    with pytest.raises(ValueError, match="pair 4 disagrees"):
        table.load_exact_pairs(path)

    # Assert
    assert 1 not in table._exact


class _NoIteration(dict):
    """A dict that refuses iteration, so a lookup that walks every key fails."""

    def keys(self):
        raise AssertionError("pair_peaks walked every evaluated pair")

    def __iter__(self):
        raise AssertionError("pair_peaks walked every evaluated pair")


def test_pair_peaks_looks_up_evaluated_pairs_without_walking_them(kernels):
    # Arrange: a table whose evaluated pairs could be study-sized
    table = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    depths, starts = table.pair_peaks([3, 5, 8])
    table._exact = _NoIteration(table._exact)

    # Act: known pairs and a new one
    again = table.pair_peaks([5, 3, 8, 3])[0]
    table.pair_peaks([9])

    # Assert
    np.testing.assert_array_equal(again, depths[[1, 0, 2, 0]])
