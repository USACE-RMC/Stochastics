"""The prepared-kernels cache: bitwise restoration, deterministic bytes, and every refusal of a stale file.

A restored preparation reproduces every depth, hyetograph and placement set without preprocessing,
keeps the geometric array sharing of full-footprint storms, restores the stored enumeration and the
stored enumerated-depth design (whose event loops reproduce a fresh design's across modes, seeds and
event counts, and which refuses to re-prepare over another binding or configuration), reads version
1.0 files, and refuses a stale binding, a tampered member, another catalog, another contract and a
missing member.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import EnumeratedDepthDesign, UniformTranspositionDesign
from stochastics.transposition.enumeration import TranspositionEnumeration
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.prepared import (
    PREPARATION_ALGORITHM,
    PREPARED_CONTRACT,
    PREPARED_CONTRACT_VERSION,
    binding_fingerprint,
    load_prepared,
    load_prepared_bundle,
    read_prepared_manifest,
    save_prepared,
)
from transposition.test_designs import (
    assert_runs_bitwise,
    drive,
    make_domain,
    make_toy_catalog,
    make_watershed,
)

GRID = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=3, crs="TEST")


def make_binding(climatology: bool = False) -> tuple[StormCatalog, CellWeightMask, CellWeightMask, list[CellWeightMask]]:
    """Three storms (two full-grid, one clipped) on a 1 by 3 strip with a one-cell watershed."""
    storms = [
        CatalogStorm(np.array([[[1.0, 2.0, 3.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 2.0, 10.0),
        CatalogStorm(np.array([[[2.0, 3.0, 4.0]], [[1.0, 1.0, 1.0]]], dtype=np.float32), 0, 0, 1.0,
                     datetime(2001, 1, 1), 0, 0, 3.0, 10.0),
        CatalogStorm(np.array([[[1.0, 3.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2002, 1, 1), 0, 0, 2.0, 10.0),
    ]
    adjustment = np.array([1.0, 0.5, 2.0]) if climatology else None
    catalog = StormCatalog(GRID, storms, 10.0, 1.0, 1.0, climatology_adjustment=adjustment)
    watershed = CellWeightMask(GRID, [0], [1.0], 1.0)
    domain = CellWeightMask(GRID, [0, 1, 2], [1.0, 1.0, 1.0], 3.0)
    return catalog, watershed, domain, [watershed]


def make_kernels(climatology: bool = False) -> ResponseKernels:
    catalog, watershed, domain, sub_basins = make_binding(climatology)
    return ResponseKernels(catalog, watershed, valid_placements(watershed, domain), sub_basins).prepare()


def test_restore_preserves_kernels_and_enumeration_without_repreparing(tmp_path: Path) -> None:
    kernels = make_kernels(climatology=True)
    enumeration = TranspositionEnumeration.enumerate(kernels)
    path = tmp_path / "strip.prepared.npz"
    manifest = save_prepared(kernels, path, enumeration)
    assert manifest["contract"] == PREPARED_CONTRACT and manifest["version"] == PREPARED_CONTRACT_VERSION
    assert manifest["algorithm"] == PREPARATION_ALGORITHM and manifest["has_enumeration"]
    assert manifest["binding_fingerprint"] == binding_fingerprint(kernels)
    assert manifest["catalog_content_fingerprint"] == kernels.catalog.content_fingerprint
    assert read_prepared_manifest(path) == manifest

    catalog, watershed, domain, sub_basins = make_binding(climatology=True)
    region = valid_placements(watershed, domain)
    restored, restored_enumeration = load_prepared(path, catalog, watershed, region, sub_basins)
    assert restored.is_prepared and restored.catalog is catalog and restored.placement_region is region
    assert restored.watershed_weight_sum == kernels.watershed_weight_sum
    assert restored.watershed_bounding_box == kernels.watershed_bounding_box
    assert restored.watershed_weighted.tobytes() == kernels.watershed_weighted.tobytes()
    for j in range(3):
        assert restored.valid_placements(j).tolist() == kernels.valid_placements(j).tolist()
        assert restored.collapsed_field(j).tobytes() == kernels.collapsed_field(j).tobytes()
        assert restored.enumerate_basin_average_depths(j, 1.7).tobytes() == kernels.enumerate_basin_average_depths(j, 1.7).tobytes()
        for placement in kernels.valid_placements(j):
            assert restored.basin_average_depth(j, int(placement), 1.0) == kernels.basin_average_depth(j, int(placement), 1.0)
            assert restored.transposed_hyetograph(j, int(placement), 0).tobytes() == kernels.transposed_hyetograph(j, int(placement), 0).tobytes()
    assert restored.sub_basin_weight_sums.tolist() == kernels.sub_basin_weight_sums.tolist()
    assert restored.sub_basins_outside_watershed == () and restored.storms_without_placements == ()
    assert restored_enumeration is not None
    assert restored_enumeration.sorted_depths.tobytes() == enumeration.sorted_depths.tobytes()
    assert restored_enumeration.sorted_placements.tolist() == enumeration.sorted_placements.tolist()
    assert restored_enumeration.per_storm_best_placements.tolist() == enumeration.per_storm_best_placements.tolist()
    assert restored_enumeration.exceedance_mass(2.5) == enumeration.exceedance_mass(2.5)
    table = TranspositionDepthTable.from_enumeration(restored, restored_enumeration)
    direct = TranspositionDepthTable.create(kernels)
    assert table.depths.tolist() == direct.depths.tolist() and table.context_fingerprint == direct.context_fingerprint


def test_restore_preserves_placement_array_references(tmp_path: Path) -> None:
    kernels = make_kernels()
    path = tmp_path / "strip.prepared.npz"
    save_prepared(kernels, path)
    catalog, watershed, domain, sub_basins = make_binding()
    region = valid_placements(watershed, domain)
    restored, enumeration = load_prepared(path, catalog, watershed, region, sub_basins)
    assert enumeration is None
    assert kernels.valid_placements(0) is kernels.placement_region.placement_indices
    assert restored.valid_placements(0) is region.placement_indices
    assert restored.valid_placements(1) is region.placement_indices
    assert restored.valid_placements(2) is not region.placement_indices
    assert restored.valid_placements(2).tolist() == kernels.valid_placements(2).tolist() == [0, 1]
    assert not restored.valid_placements(2).flags.writeable


def _restore_state(kernels: ResponseKernels, valid_placements_by_storm: list[list[int] | None]) -> dict[str, object]:
    """The saved state ``ResponseKernels._restore`` reads, taken from prepared kernels, with chosen placement sets."""
    return {
        "watershed_rows": kernels._rows, "watershed_columns": kernels._columns,
        "watershed_weighted": kernels._weighted, "watershed_weight_sum": kernels._weight_sum,
        "watershed_bounding_box": list(kernels._box),
        "sub_basin_rows": list(kernels._sub_rows), "sub_basin_columns": list(kernels._sub_columns),
        "sub_basin_weighted": list(kernels._sub_weighted),
        "sub_basin_weight_sums": kernels._sub_weight_sums,
        "collapsed": list(kernels._collapsed), "valid_placements": valid_placements_by_storm,
        "sub_basins_outside_watershed": [], "storms_without_placements": [],
    }


@pytest.mark.parametrize("bad_set", [[1, 0], [1, 1]])
def test_restore_refuses_a_placement_set_that_is_not_strictly_ascending(bad_set: list[int]) -> None:
    kernels = make_kernels()
    catalog, watershed, domain, sub_basins = make_binding()
    region = valid_placements(watershed, domain)

    # The prepared state restores; a reordered or duplicated set is refused, naming its storm.
    good = ResponseKernels._restore(catalog, watershed, region, sub_basins, _restore_state(kernels, [None, None, [0, 1]]))
    assert good.valid_placements(2).tolist() == [0, 1]
    with pytest.raises(ValueError, match="valid-placement set of storm 2 is not strictly ascending"):
        ResponseKernels._restore(catalog, watershed, region, sub_basins, _restore_state(kernels, [None, None, bad_set]))


def test_cache_bytes_are_deterministic(tmp_path: Path) -> None:
    kernels = make_kernels()
    first, second = tmp_path / "a.npz", tmp_path / "b.npz"
    save_prepared(kernels, first)
    save_prepared(make_kernels(), second)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        infos = archive.infolist()
        assert all(info.compress_type == zipfile.ZIP_STORED and info.date_time == (1980, 1, 1, 0, 0, 0) for info in infos)
        assert all(info.create_system == 3 and info.external_attr == 0o644 << 16 for info in infos)
        assert infos[-1].filename == "manifest.npy"
    assert not list(tmp_path.glob("*.partial"))


def test_stale_binding_and_tampering_are_refused(tmp_path: Path) -> None:
    kernels = make_kernels()
    enumeration = TranspositionEnumeration.enumerate(kernels)
    path = tmp_path / "strip.prepared.npz"
    save_prepared(kernels, path, enumeration)
    catalog, watershed, domain, sub_basins = make_binding()
    region = valid_placements(watershed, domain)

    narrower = valid_placements(watershed, CellWeightMask(GRID, [0, 1], [1.0, 1.0], 2.0))
    with pytest.raises(ValueError, match="binding mismatch"):
        load_prepared(path, catalog, watershed, narrower, sub_basins)
    with pytest.raises(ValueError, match="binding mismatch"):
        load_prepared(path, catalog, watershed, region, None)
    other_catalog = catalog.with_arrival_rate(5.0, "calibrated")
    with pytest.raises(ValueError, match="catalog fingerprint mismatch"):
        load_prepared(path, other_catalog, watershed, region, sub_basins)

    # Tamper with one array member: the digest check refuses it.
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: archive.read(info.filename) for info in archive.infolist()}
    tampered = tmp_path / "tampered.npz"
    data = bytearray(members["collapsed_values.npy"])
    data[-1] ^= 0x01
    members["collapsed_values.npy"] = bytes(data)
    with zipfile.ZipFile(tampered, "w", zipfile.ZIP_STORED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    with pytest.raises(ValueError, match="does not match its manifest record"):
        load_prepared(tampered, catalog, watershed, region, sub_basins)

    # A missing member.
    missing = tmp_path / "missing.npz"
    with zipfile.ZipFile(missing, "w", zipfile.ZIP_STORED) as archive:
        for name, payload in members.items():
            if name != "enumeration_depths.npy":
                archive.writestr(name, payload)
    with pytest.raises(ValueError, match="missing"):
        load_prepared(missing, catalog, watershed, region, sub_basins)

    # Another contract, another major version, another algorithm.
    manifest = read_prepared_manifest(path)
    for field, value, message in (("contract", "other", "has contract"), ("version", "2.0", "major version"),
                                  ("algorithm", "other", "algorithm")):
        edited = dict(manifest)
        edited[field] = value
        bad = tmp_path / f"bad-{field}.npz"
        with zipfile.ZipFile(bad, "w", zipfile.ZIP_STORED) as archive:
            for name, payload in members.items():
                if name == "manifest.npy":
                    buffer = __import__("io").BytesIO()
                    np.lib.format.write_array(buffer, np.frombuffer(json.dumps(edited).encode("utf-8"), dtype=np.uint8),
                                              version=(1, 0), allow_pickle=False)
                    payload = buffer.getvalue()
                archive.writestr(name, payload)
        with pytest.raises(ValueError, match=message):
            load_prepared(bad, catalog, watershed, region, sub_basins)
    with pytest.raises(ValueError, match="not a prepared-kernels cache"):
        read_prepared_manifest(tmp_path / "absent.npz")
    plain = tmp_path / "plain.npz"
    np.savez(plain, x=np.zeros(3))
    with pytest.raises(ValueError, match="no manifest member"):
        read_prepared_manifest(plain)


def test_save_checks_its_arguments(tmp_path: Path) -> None:
    kernels = make_kernels()
    with pytest.raises(TypeError, match="kernels"):
        save_prepared(None, tmp_path / "x.npz")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="enumeration"):
        save_prepared(kernels, tmp_path / "x.npz", enumeration="no")  # type: ignore[arg-type]
    other = make_kernels(climatology=True)
    with pytest.raises(ValueError, match="another catalog"):
        save_prepared(kernels, tmp_path / "x.npz", TranspositionEnumeration.enumerate(other))
    with pytest.raises(TypeError, match="kernels"):
        binding_fingerprint(None)  # type: ignore[arg-type]
    unprepared = ResponseKernels(kernels.catalog, kernels.watershed, kernels.placement_region, kernels.sub_basin_masks)
    assert binding_fingerprint(unprepared) == binding_fingerprint(kernels)
    assert binding_fingerprint(other) != binding_fingerprint(kernels)
    save_prepared(unprepared, tmp_path / "nested" / "x.npz")
    assert unprepared.is_prepared and (tmp_path / "nested" / "x.npz").exists()


def test_cache_refuses_a_foreign_enumeration_and_extra_members(tmp_path: Path) -> None:
    kernels = make_kernels()
    catalog, watershed, domain, sub_basins = make_binding()
    wider = CellWeightMask(GRID, [0, 1], [1.0, 1.0], 2.0)
    other = ResponseKernels(catalog, wider, valid_placements(wider, domain))
    foreign = TranspositionEnumeration.enumerate(other)
    with pytest.raises(ValueError, match="another binding"):
        save_prepared(kernels, tmp_path / "x.npz", foreign)
    path = tmp_path / "strip.prepared.npz"
    save_prepared(kernels, path)
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: archive.read(info.filename) for info in archive.infolist()}
    extra = tmp_path / "extra.npz"
    with zipfile.ZipFile(extra, "w", zipfile.ZIP_STORED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
        archive.writestr("surplus.npy", members["watershed_rows.npy"])
    region = valid_placements(watershed, domain)
    with pytest.raises(ValueError, match="member list differs"):
        load_prepared(extra, catalog, watershed, region, sub_basins)


# -- the enumerated-depth design (contract 1.1) ------------------------------------------------------

def _rewrite(path: Path, target: Path, edit_manifest=None, edit_member=None) -> None:
    """Copy a cache file, editing its manifest dictionary or one member's bytes."""
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: archive.read(info.filename) for info in archive.infolist()}
    if edit_member is not None:
        name, transform = edit_member
        members[name] = transform(members[name])
    if edit_manifest is not None:
        manifest = read_prepared_manifest(path)
        edit_manifest(manifest)
        buffer = io.BytesIO()
        np.lib.format.write_array(buffer, np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8),
                                  version=(1, 0), allow_pickle=False)
        members["manifest.npy"] = buffer.getvalue()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def _toy_binding() -> tuple[StormCatalog, CellWeightMask, object]:
    """The enumerated-design tests' toy catalog with its watershed and region."""
    watershed = make_watershed()
    return (make_toy_catalog(), watershed, valid_placements(watershed, make_domain()))


@pytest.mark.parametrize(("strata", "shallow", "deep"), [(1, 0.5, 1e-6), (3, 0.4, 0.02), (4, 0.4, 0.02)])
def test_restored_design_reproduces_driver_runs_across_modes_seeds_and_counts(tmp_path: Path, strata: int,
                                                                           shallow: float, deep: float) -> None:
    catalog, watershed, region = _toy_binding()
    kernels = ResponseKernels(catalog, watershed, region).prepare()
    design = EnumeratedDepthDesign(strata, shallow, deep)
    path = tmp_path / "toy.prepared.npz"
    manifest = save_prepared(kernels, path, design=design)
    assert design.is_prepared and not design.is_restored
    assert manifest["version"] == "1.3" and manifest["has_enumeration"] and manifest["has_design"]
    assert manifest["design"] == design.to_dict()
    assert manifest["design_fingerprint"] == design.stratification.fingerprint

    fresh_catalog, fresh_watershed, fresh_region = _toy_binding()
    bundle = load_prepared_bundle(path, fresh_catalog, fresh_watershed, fresh_region)
    restored = bundle.design
    assert restored is not None and restored.is_restored and restored.is_prepared
    assert restored.stratification.fingerprint == design.stratification.fingerprint
    assert restored.enumeration is bundle.enumeration
    for s in range(strata):
        assert restored.base_tables[s].tobytes() == design.base_tables[s].tobytes()
        assert restored.member_ratios[s].tobytes() == design.member_ratios[s].tobytes()
        for slot, j in enumerate(restored.stratification.storms_in_stratum(s).tolist()):
            assert restored.placement_lists[s][slot].tolist() == design.placement_lists[s][slot].tolist()
            assert (restored.placement_lists[s][slot] is bundle.kernels.valid_placements(j)) == (
                design.placement_lists[s][slot] is kernels.valid_placements(j))
    for uncertain in (False, True):
        for seed in (17, 42):
            for count in (6, 12):
                expected = drive(EnumeratedDepthDesign(strata, shallow, deep), catalog, kernels, 3, count, seed,
                                 uncertain)
                replay = drive(restored, fresh_catalog, bundle.kernels, 3, count, seed, uncertain)
                assert_runs_bitwise(expected, replay, f"{uncertain}/{seed}/{count}")


def test_restored_design_refuses_another_binding_or_configuration(tmp_path: Path) -> None:
    catalog, watershed, region = _toy_binding()
    kernels = ResponseKernels(catalog, watershed, region).prepare()
    path = tmp_path / "toy.prepared.npz"
    save_prepared(kernels, path, design=EnumeratedDepthDesign(3, 0.4, 0.02))
    bundle = load_prepared_bundle(path, catalog, watershed, region)
    restored = bundle.design
    assert restored is not None
    restored.prepare(catalog, bundle.kernels)
    with pytest.raises(RuntimeError, match="rebuild"):
        restored.prepare(catalog, ResponseKernels(catalog, watershed, region).prepare())
    clone = restored.clone()
    assert clone.is_restored and clone.is_prepared
    restored.strata_count = 2
    assert not restored.is_prepared
    with pytest.raises(RuntimeError, match="rebuild"):
        restored.prepare(catalog, bundle.kernels)
    kernels_only, enumeration = load_prepared(path, catalog, watershed, region)
    assert enumeration is not None and kernels_only.is_prepared
    resaved = tmp_path / "resaved.npz"
    save_prepared(bundle.kernels, resaved, design=clone)
    assert resaved.read_bytes() == path.read_bytes()


def test_design_cache_bytes_are_deterministic_and_version_1_0_files_load(tmp_path: Path) -> None:
    catalog, watershed, region = _toy_binding()
    first, second = tmp_path / "a.npz", tmp_path / "b.npz"
    save_prepared(ResponseKernels(catalog, watershed, region), first, design=EnumeratedDepthDesign(3, 0.4, 0.02))
    save_prepared(ResponseKernels(catalog, watershed, region), second, design=EnumeratedDepthDesign(3, 0.4, 0.02))
    assert first.read_bytes() == second.read_bytes()
    plain = tmp_path / "plain.npz"
    kernels = ResponseKernels(catalog, watershed, region).prepare()
    save_prepared(kernels, plain, TranspositionEnumeration.enumerate(kernels))
    legacy = tmp_path / "legacy.npz"

    def as_1_0(manifest: dict) -> None:
        manifest["version"] = "1.0"
        del manifest["has_design"]

    _rewrite(plain, legacy, edit_manifest=as_1_0)
    bundle = load_prepared_bundle(legacy, catalog, watershed, region)
    assert bundle.design is None and bundle.enumeration is not None
    assert read_prepared_manifest(legacy)["version"] == "1.0"


def test_design_cache_refuses_tampering_and_mismatches(tmp_path: Path) -> None:
    catalog, watershed, region = _toy_binding()
    kernels = ResponseKernels(catalog, watershed, region).prepare()
    path = tmp_path / "toy.prepared.npz"
    save_prepared(kernels, path, design=EnumeratedDepthDesign(3, 0.4, 0.02))

    def flip(payload: bytes) -> bytes:
        data = bytearray(payload)
        data[-1] ^= 0x01
        return bytes(data)

    def edit(field: str, value: object) -> object:
        return lambda manifest: manifest.__setitem__(field, value)

    cases = [
        ("member", ("design_base_tables.npy", flip), None, "does not match its manifest record"),
        ("config", None, edit("design", {"type": "EnumeratedDepthDesign", "strata_count": 4,
                                         "shallow_tail_mass": 0.4, "deep_tail_mass": 0.02}), "configuration"),
        ("fingerprint", None, edit("design_fingerprint", "0" * 64), "fingerprint"),
        ("orphan", None, edit("has_enumeration", False), "needs the stored enumeration"),
        ("undeclared", None, edit("has_design", False), "does not list"),
    ]
    for label, member, manifest_edit, message in cases:
        target = tmp_path / f"{label}.npz"
        _rewrite(path, target, edit_manifest=manifest_edit, edit_member=member)
        with pytest.raises(ValueError, match=message):
            load_prepared_bundle(target, catalog, watershed, region)
    with pytest.raises(TypeError, match="EnumeratedDepthDesign"):
        save_prepared(kernels, tmp_path / "x.npz", design=UniformTranspositionDesign(1))  # type: ignore[arg-type]
    design = EnumeratedDepthDesign(2, 0.4, 0.4)
    design.prepare(catalog, kernels)
    other = TranspositionEnumeration.enumerate(kernels)
    save_prepared(kernels, tmp_path / "same.npz", other, design=design)
    altered = TranspositionEnumeration(catalog, other.segment_offsets, other.sorted_depths, other.sorted_placements,
                                       other.per_storm_best_depths + 1.0, other.per_storm_best_placements)
    with pytest.raises(ValueError, match="another binding"):
        save_prepared(kernels, tmp_path / "x.npz", altered, design=design)
    fresh = ResponseKernels(catalog, watershed, region).prepare()
    save_prepared(fresh, tmp_path / "rebound.npz", design=design)
    assert design.is_prepared and not design.is_restored
    assert load_prepared_bundle(tmp_path / "rebound.npz", catalog, watershed, region).design is not None
    # An equal enumeration of another catalog object cannot seed the design: the design sweeps and the arrays agree.
    twin_catalog, twin_watershed, twin_region = _toy_binding()
    twin = TranspositionEnumeration.enumerate(ResponseKernels(twin_catalog, twin_watershed, twin_region).prepare())
    save_prepared(fresh, tmp_path / "twin.npz", twin, design=EnumeratedDepthDesign(2, 0.4, 0.4))
    assert (tmp_path / "twin.npz").read_bytes() == (tmp_path / "rebound.npz").read_bytes()


def test_a_forged_design_with_recomputed_digests_is_refused(tmp_path: Path) -> None:
    catalog, watershed, region = _toy_binding()
    kernels = ResponseKernels(catalog, watershed, region).prepare()
    path = tmp_path / "toy.prepared.npz"
    save_prepared(kernels, path, design=EnumeratedDepthDesign(3, 0.4, 0.02))
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: archive.read(info.filename) for info in archive.infolist()}

    def forge(name: str, change, message: str) -> None:
        array = np.load(io.BytesIO(members[f"{name}.npy"]))
        forged = change(array.copy())
        buffer = io.BytesIO()
        np.lib.format.write_array(buffer, forged, version=(1, 0), allow_pickle=False)
        payload = buffer.getvalue()

        def edit(manifest: dict) -> None:
            manifest["arrays"][name] = {"dtype": str(forged.dtype), "shape": list(forged.shape),
                                        "sha256": hashlib.sha256(payload).hexdigest()}

        target = tmp_path / f"forged-{name}.npz"
        _rewrite(path, target, edit_manifest=edit, edit_member=(f"{name}.npy", lambda _: payload))
        with pytest.raises(ValueError, match=message):
            load_prepared_bundle(target, catalog, watershed, region)

    def shift_last(values: np.ndarray) -> np.ndarray:
        values[-1] += 1
        return values

    def nudge_last(values: np.ndarray) -> np.ndarray:
        values[-1] = np.nextafter(values[-1], np.inf)
        return values

    assert members["design_placement_values.npy"] and np.load(io.BytesIO(members["design_placement_values.npy"])).size
    forge("design_placement_values", shift_last, "in-band set")
    forge("design_base_tables", nudge_last, "selection table")
    forge("design_masses", nudge_last, "nominal masses")
    forge("design_slice_bounds", lambda bounds: shift_last(bounds.ravel()).reshape(bounds.shape), "slice bounds")


def test_a_sweep_over_other_weights_with_the_same_placements_is_refused(tmp_path: Path) -> None:
    catalog, watershed, region = _toy_binding()
    kernels = ResponseKernels(catalog, watershed, region).prepare()
    reweighted = CellWeightMask(watershed.grid, watershed.cell_indices, [1.0, 0.1, 0.1, 1.0], watershed.total_area)
    other = ResponseKernels(catalog, reweighted, valid_placements(reweighted, make_domain())).prepare()
    assert all(other.valid_placements(j).tolist() == kernels.valid_placements(j).tolist() for j in range(5))
    foreign = TranspositionEnumeration.enumerate(other)
    with pytest.raises(ValueError, match="another binding"):
        EnumeratedDepthDesign(3, 0.4, 0.05).prepare(catalog, kernels, foreign)
    with pytest.raises(ValueError, match="another binding"):
        save_prepared(kernels, tmp_path / "x.npz", foreign)
    with pytest.raises(ValueError, match="another binding"):
        TranspositionDepthTable.from_enumeration(kernels, foreign)


def test_a_storm_without_placements_round_trips_with_its_nan_best_depth(tmp_path: Path) -> None:
    catalog, watershed, region = _toy_binding()
    storms = list(catalog.storms) + [CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.0,
                                                  datetime(2016, 1, 1), 0, 0, 2.0, 40.0)]
    clipped = StormCatalog(catalog.grid, storms, 40.0, 72.0, 24.0)
    kernels = ResponseKernels(clipped, watershed, region).prepare()
    assert kernels.valid_placements(5).size == 0
    enumeration = TranspositionEnumeration.enumerate(kernels)
    assert math.isnan(enumeration.per_storm_best_depths[5])
    with pytest.raises(ValueError, match="no valid placement"):
        EnumeratedDepthDesign(2, 0.4, 0.4).prepare(clipped, kernels, enumeration)
    path = tmp_path / "clipped.npz"
    save_prepared(kernels, path, enumeration)
    restored = load_prepared_bundle(path, clipped, watershed, region).enumeration
    assert restored is not None and math.isnan(restored.per_storm_best_depths[5])
    assert np.array_equal(restored.per_storm_best_depths, enumeration.per_storm_best_depths, equal_nan=True)


def test_sweep_round_trips_and_binds_to_an_analyzer(tmp_path: Path) -> None:
    from stochastics.transposition.analyzer import StormTranspositionAnalyzer

    catalog, watershed, domain, sub_basins = make_binding()
    region = valid_placements(watershed, domain)
    kernels = ResponseKernels(catalog, watershed, region, sub_basins).prepare()
    analyzer = StormTranspositionAnalyzer(alpha_level_count=7, events_per_stratum=100, synthetic_years=100,
                                          min_annual_aep=0.01)
    analyzer.bind_prepared_kernels(kernels, domain)
    sweep = analyzer.prepare_sweep()
    path = tmp_path / "sweep.npz"
    manifest = save_prepared(kernels, path, sweep=sweep)
    assert manifest["has_sweep"] and manifest["sweep_alpha_level_count"] == 7 and manifest["version"] == "1.3"
    bundle = load_prepared_bundle(path, catalog, watershed, region, sub_basins)
    assert bundle.sweep is not None and bundle.design is None
    restored = StormTranspositionAnalyzer(alpha_level_count=7, events_per_stratum=100, synthetic_years=100,
                                          min_annual_aep=0.01)
    restored.bind_prepared_kernels(bundle.kernels, domain)
    restored.bind_sweep(bundle.sweep)
    fresh = analyzer.compute_diagnostics()
    again = restored.compute_diagnostics()
    assert again.per_storm_best_depths.tolist() == fresh.per_storm_best_depths.tolist()
    assert again.alpha_values.tolist() == pytest.approx(fresh.alpha_values.tolist(), nan_ok=True)
    assert again.c_geom_empirical == fresh.c_geom_empirical
    assert restored.run().diagnostics.c_geom_placement_index == fresh.c_geom_placement_index
    # A sweep that does not fit the kernels is refused at save time; a tampered one at load time.
    other = StormTranspositionAnalyzer(alpha_level_count=7)
    other.bind_storm_catalog(catalog.truncate_to_top(2))
    other.bind_geometry(watershed, domain)
    with pytest.raises(ValueError, match="storms"):
        save_prepared(kernels, tmp_path / "bad.npz", sweep=other.prepare_sweep())
    with pytest.raises(TypeError):
        save_prepared(kernels, tmp_path / "bad.npz", sweep="sweep")  # type: ignore[arg-type]

    def flip(payload: bytes) -> bytes:
        data = bytearray(payload)
        data[-1] ^= 0x01
        return bytes(data)

    for label, member, manifest_edit, message in (
            ("depth", ("sweep_best_depths.npy", flip), None, "does not match its manifest record"),
            ("alpha", None, lambda m: m.__setitem__("sweep_alpha_level_count", 8), "alpha level count"),
            ("undeclared", None, lambda m: m.__setitem__("has_sweep", False), "does not list")):
        target = tmp_path / f"{label}.npz"
        _rewrite(path, target, edit_manifest=manifest_edit, edit_member=member)
        with pytest.raises(ValueError, match=message):
            load_prepared_bundle(target, catalog, watershed, region, sub_basins)
    # A forged best depth with recomputed digests fails the re-evaluation against the kernels.
    with zipfile.ZipFile(path) as archive:
        depths = np.load(io.BytesIO(archive.read("sweep_best_depths.npy"))).copy()
    depths[0] = np.nextafter(depths[0], np.inf)
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, depths, version=(1, 0), allow_pickle=False)
    payload = buffer.getvalue()

    def recompute(manifest: dict) -> None:
        manifest["arrays"]["sweep_best_depths"] = {"dtype": str(depths.dtype), "shape": list(depths.shape),
                                                   "sha256": hashlib.sha256(payload).hexdigest()}

    forged = tmp_path / "forged.npz"
    _rewrite(path, forged, edit_manifest=recompute, edit_member=("sweep_best_depths.npy", lambda _: payload))
    with pytest.raises(ValueError, match="re-evaluate"):
        load_prepared_bundle(forged, catalog, watershed, region, sub_basins)
