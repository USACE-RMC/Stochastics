"""The prepared-kernels cache: prepared state, an optional enumeration, design and sweep in one integrity-checked NPZ.

The counterpart of ``StormPreparationBundle`` for the kernels, the
enumeration, the enumerated-depth design and the analyzer's diagnostic sweep (contract
``stochastics.transposition.prepared-kernels`` 1.3, the "Prepared kernels cache" section of the
data contracts). The catalog stays separately bound: the cache holds the derived state of
``ResponseKernels.prepare`` (the mask caches, the collapsed fields, the composed placement sets),
when given the arrays of a ``TranspositionEnumeration``, when given the prepared tables of an
``EnumeratedDepthDesign`` (its stratification, base tables and in-band placement lists: the reference
design's persistence), and when given the analyzer's ``SweepCache`` (the per-storm best placements
and depths, the point-depth maximum and the overlap diagnostic: the reference bundle's analyzer state),
beside a manifest that names the catalog's content fingerprint, the binding fingerprint of the
masks and region, the preparation algorithm, the design's configuration and fingerprint, the
sweep's alpha level count, and the SHA-256 of every array member. ``load_prepared`` and
``load_prepared_bundle`` perform no collapse, no enumeration, no cutting and no placement sweep:
they refuse a file whose contract, catalog, binding or array digests do not match what the caller
supplies, so a stale cache is rebuilt explicitly, never silently reused. A restored design is
marked restored and refuses to prepare over another binding or configuration; a restored sweep is
checked against the restored kernels' placement sets and best pairs. Version 1.3 also stores every
storm's block scan (its first invalid flat index, or -1), which a restore gives the storms, so the
catalog validates without reading a block. Version 1.0 to 1.2 files (no design, sweep or scan members)
remain readable. ``cached_prepared`` keeps one file per binding fingerprint in a folder.

The binding fingerprint is the SHA-256 of a canonical little-endian stream
(``identity.CanonicalStream``): the magic ``stochastics.prepared-kernels.v1``, the catalog
content fingerprint, the watershed (cell count, then each cell index as int64 with its weight
as a double, then the total area), the placement region (anchor row and column as int64, the
coverage tolerance, the placement count and the placements as int64), and the sub-basin masks
(their count, then each mask as the watershed). Seeds and event counts are deliberately
outside it, as they are outside the reference bundle's.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import secrets
import threading
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.lib.format

from stochastics._platform import replace_with_retry
from stochastics._version import __version__
from stochastics.catalog.catalog import StormCatalog
from stochastics.geometry.mask import CellWeightMask
from stochastics.geometry.placements import ValidPlacementRegion
from stochastics.identity import CanonicalStream, canonical_json_bytes
from stochastics.transposition.analyzer import SweepCache
from stochastics.transposition.designs import EnumeratedDepthDesign, EnumeratedDepthStratification
from stochastics.transposition.enumeration import TranspositionEnumeration, _check_enumeration_binding
from stochastics.transposition.kernels import ResponseKernels

__all__ = [
    "PREPARATION_ALGORITHM",
    "PREPARED_CONTRACT",
    "PREPARED_CONTRACT_VERSION",
    "PreparedBundle",
    "binding_fingerprint",
    "cached_prepared",
    "load_prepared",
    "load_prepared_bundle",
    "read_prepared_manifest",
    "save_prepared",
]

PREPARED_CONTRACT: str = "stochastics.transposition.prepared-kernels"
"""The contract identifier of the prepared-kernels cache."""

PREPARED_CONTRACT_VERSION: str = "1.3"
"""The contract version this module writes; the reader accepts major version 1."""

PREPARATION_ALGORITHM: str = "passrain-collapse-v1"
"""The identity of the preparation arithmetic (the time collapse, the footprint filter, the depth gather)."""

_BINDING_MAGIC = "stochastics.prepared-kernels.v1"
_MANIFEST_MEMBER = "manifest"
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_ZIP_CREATE_SYSTEM = 3
_ZIP_EXTERNAL_ATTR = 0o644 << 16
_KERNEL_ARRAYS = ("watershed_rows", "watershed_columns", "watershed_weighted", "watershed_weight_sum",
                  "watershed_bounding_box", "sub_basin_offsets", "sub_basin_rows", "sub_basin_columns",
                  "sub_basin_weighted", "sub_basin_weight_sums", "collapsed_offsets", "collapsed_values",
                  "placement_offsets", "placement_values", "placement_shared", "sub_basins_outside_watershed",
                  "storms_without_placements")
_ENUMERATION_ARRAYS = ("enumeration_offsets", "enumeration_depths", "enumeration_placements",
                       "enumeration_best_depths", "enumeration_best_placements")
_DESIGN_ARRAYS = ("design_configuration", "design_tail_mass_targets", "design_boundaries", "design_masses",
                  "design_pair_counts", "design_member_offsets", "design_member_values", "design_slice_bounds",
                  "design_base_tables", "design_placement_offsets", "design_placement_values",
                  "design_placement_shared")
_SCAN_ARRAY = "storm_depth_scans"
_CACHE_SUFFIX = ".prepared.npz"
_SWEEP_ARRAYS = ("sweep_integers", "sweep_scalars", "sweep_best_depths", "sweep_best_placements",
                 "sweep_valid_placement_counts", "sweep_alpha_levels", "sweep_alpha_values",
                 "sweep_alpha_qualifying_counts")


@dataclass(frozen=True)
class PreparedBundle:
    """The objects a prepared-kernels cache restores.

    Parameters
    ----------
    kernels : ResponseKernels
        The restored prepared kernels.
    enumeration : TranspositionEnumeration or None
        The restored enumeration, or None when the cache holds none.
    design : EnumeratedDepthDesign or None
        The restored prepared enumerated-depth design (marked restored), or None.
    sweep : stochastics.transposition.analyzer.SweepCache or None
        The restored analyzer sweep products (for ``StormTranspositionAnalyzer.bind_sweep``), or None.
    """

    kernels: ResponseKernels
    enumeration: TranspositionEnumeration | None
    design: EnumeratedDepthDesign | None
    sweep: SweepCache | None = None


def _stream_mask(stream: CanonicalStream, mask: CellWeightMask) -> None:
    """Append a mask: the cell count, each cell index with its weight, the total area."""
    stream.int32(mask.count)
    cells = mask.cell_indices
    weights = mask.weights
    for i in range(mask.count):
        stream.int64(int(cells[i]))
        stream.float64(float(weights[i]))
    stream.float64(mask.total_area)


def binding_fingerprint(kernels: ResponseKernels) -> str:
    """Hash the preparation binding of a kernel composition: catalog identity, masks and region.

    Parameters
    ----------
    kernels : ResponseKernels
        The kernels (prepared or not).

    Returns
    -------
    str
        The 64-character lower-case hexadecimal SHA-256 of the canonical binding stream.
    """
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
    stream = CanonicalStream()
    stream.text(_BINDING_MAGIC)
    stream.text(kernels.catalog.content_fingerprint)
    _stream_mask(stream, kernels.watershed)
    region = kernels.placement_region
    stream.int64(region.anchor_row)
    stream.int64(region.anchor_column)
    stream.float64(region.coverage_tolerance)
    stream.int32(region.count)
    stream.raw(region.placement_indices.astype("<i8").tobytes())
    stream.int32(len(kernels.sub_basin_masks))
    for mask in kernels.sub_basin_masks:
        _stream_mask(stream, mask)
    return stream.hexdigest()


def _csr(parts: Iterable[np.ndarray], dtype: type) -> tuple[np.ndarray, np.ndarray]:
    """Return the int64 offsets and the concatenated values of a jagged array."""
    arrays = [np.asarray(part, dtype=dtype) for part in parts]
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    for i, part in enumerate(arrays):
        offsets[i + 1] = offsets[i] + part.size
    values = np.concatenate(arrays) if arrays else np.zeros(0, dtype=dtype)
    return (offsets, values.astype(dtype, copy=False))


def _kernel_arrays(kernels: ResponseKernels) -> dict[str, np.ndarray]:
    """Return the prepared state of kernels as the contract's named arrays."""
    storm_count = len(kernels.catalog.storms)
    sub_basin_count = len(kernels.sub_basin_masks)
    caches = [kernels.sub_basin_cells(s) for s in range(sub_basin_count)]
    sub_offsets, sub_rows = _csr([cache[0] for cache in caches], np.int64)
    _, sub_columns = _csr([cache[1] for cache in caches], np.int64)
    _, sub_weighted = _csr([cache[2] for cache in caches], np.float64)
    collapsed_offsets, collapsed_values = _csr([kernels.collapsed_field(j) for j in range(storm_count)], np.float64)
    region = kernels.placement_region.placement_indices
    shared = np.array([kernels.valid_placements(j) is region for j in range(storm_count)], dtype=bool)
    placement_offsets, placement_values = _csr([np.zeros(0, dtype=np.int64) if shared[j] else kernels.valid_placements(j)
                                                for j in range(storm_count)], np.int64)
    return {
        "watershed_rows": np.asarray(kernels.watershed_rows, dtype=np.int64),
        "watershed_columns": np.asarray(kernels.watershed_columns, dtype=np.int64),
        "watershed_weighted": np.asarray(kernels.watershed_weighted, dtype=np.float64),
        "watershed_weight_sum": np.array([kernels.watershed_weight_sum], dtype=np.float64),
        "watershed_bounding_box": np.array(kernels.watershed_bounding_box, dtype=np.int64),
        "sub_basin_offsets": sub_offsets,
        "sub_basin_rows": sub_rows,
        "sub_basin_columns": sub_columns,
        "sub_basin_weighted": sub_weighted,
        "sub_basin_weight_sums": np.asarray(kernels.sub_basin_weight_sums, dtype=np.float64),
        "collapsed_offsets": collapsed_offsets,
        "collapsed_values": collapsed_values,
        "placement_offsets": placement_offsets,
        "placement_values": placement_values,
        "placement_shared": shared,
        "sub_basins_outside_watershed": np.array(kernels.sub_basins_outside_watershed, dtype=np.int64),
        "storms_without_placements": np.array(kernels.storms_without_placements, dtype=np.int64),
        # Each storm's block scan (its first invalid flat index, or -1); kept on the storm by prepare, so no block is
        # read again here.
        _SCAN_ARRAY: np.array([storm._block_scan() for storm in kernels.catalog.storms], dtype=np.int64),
    }


def _enumeration_arrays(enumeration: TranspositionEnumeration) -> dict[str, np.ndarray]:
    """Return the enumeration's arrays as the contract's named arrays."""
    return {
        "enumeration_offsets": np.asarray(enumeration.segment_offsets, dtype=np.int64),
        "enumeration_depths": np.asarray(enumeration.sorted_depths, dtype=np.float64),
        "enumeration_placements": np.asarray(enumeration.sorted_placements, dtype=np.int64),
        "enumeration_best_depths": np.asarray(enumeration.per_storm_best_depths, dtype=np.float64),
        "enumeration_best_placements": np.asarray(enumeration.per_storm_best_placements, dtype=np.int64),
    }


def _design_arrays(design: EnumeratedDepthDesign, kernels: ResponseKernels) -> dict[str, np.ndarray]:
    """Return a prepared enumerated-depth design's tables as the contract's named arrays."""
    stratification = design.stratification
    assert stratification is not None
    strata = stratification.strata_count
    members = [stratification.storms_in_stratum(s) for s in range(strata)]
    member_offsets, member_values = _csr(members, np.int64)
    _, tables = _csr(list(design.base_tables), np.float64)
    lists: list[np.ndarray] = []
    shared: list[bool] = []
    for s in range(strata):
        for slot, j in enumerate(members[s].tolist()):
            placements = design.placement_lists[s][slot]
            is_shared = placements is kernels.valid_placements(j)
            shared.append(is_shared)
            lists.append(np.zeros(0, dtype=np.int64) if is_shared else placements)
    placement_offsets, placement_values = _csr(lists, np.int64)
    storm_count = len(kernels.catalog.storms)
    return {
        "design_configuration": np.array([strata, stratification.shallow_tail_mass, stratification.deep_tail_mass],
                                         dtype=np.float64),
        "design_tail_mass_targets": np.asarray(stratification.tail_mass_targets, dtype=np.float64),
        "design_boundaries": np.asarray(stratification.realized_boundaries, dtype=np.float64),
        "design_masses": np.asarray(stratification.stratum_masses, dtype=np.float64),
        "design_pair_counts": np.asarray(stratification.stratum_pair_counts, dtype=np.int64),
        "design_member_offsets": member_offsets,
        "design_member_values": member_values,
        "design_slice_bounds": np.array([stratification.slice_bounds(j) for j in range(storm_count)],
                                        dtype=np.int64).reshape(storm_count, strata + 1),
        "design_base_tables": tables,
        "design_placement_offsets": placement_offsets,
        "design_placement_values": placement_values,
        "design_placement_shared": np.array(shared, dtype=bool),
    }


def _sweep_arrays(sweep: SweepCache) -> dict[str, np.ndarray]:
    """Return the analyzer's sweep products as the contract's named arrays."""
    return {
        "sweep_integers": np.array([sweep.alpha_level_count, sweep.c_geom_storm_index, sweep.c_geom_placement_index,
                                    sweep.point_depth_max_storm_index], dtype=np.int64),
        "sweep_scalars": np.array([sweep.c_geom, sweep.point_depth_max], dtype=np.float64),
        "sweep_best_depths": np.asarray(sweep.best_depths, dtype=np.float64),
        "sweep_best_placements": np.asarray(sweep.best_placements, dtype=np.int64),
        "sweep_valid_placement_counts": np.asarray(sweep.valid_placement_counts, dtype=np.int64),
        "sweep_alpha_levels": np.asarray(sweep.alpha_levels, dtype=np.float64),
        "sweep_alpha_values": np.asarray(sweep.alpha_values, dtype=np.float64),
        "sweep_alpha_qualifying_counts": np.asarray(sweep.alpha_qualifying_counts, dtype=np.int64),
    }


def _same_enumeration(first: TranspositionEnumeration, second: TranspositionEnumeration) -> bool:
    """Return whether two enumerations hold bit-identical arrays (NaN best depths of empty storms included)."""
    return first is second or all(
        a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        for a, b in zip(_enumeration_arrays(first).values(), _enumeration_arrays(second).values(), strict=True))


def _array_bytes(array: np.ndarray) -> bytes:
    """Return the ``.npy`` bytes of an array (format 1.0, no pickled objects): what the digest covers."""
    buffer = io.BytesIO()
    numpy.lib.format.write_array(buffer, np.ascontiguousarray(array), version=(1, 0), allow_pickle=False)
    return buffer.getvalue()


def save_prepared(kernels: ResponseKernels, path: str | os.PathLike[str],
                  enumeration: TranspositionEnumeration | None = None,
                  design: EnumeratedDepthDesign | None = None, sweep: SweepCache | None = None) -> dict[str, Any]:
    """Write prepared kernels (and optionally their enumeration, design and sweep) to a prepared-kernels cache file.

    The file is an uncompressed ZIP archive of ``.npy`` members (format 1.0, no pickled objects,
    ZIP64 headers so a member may exceed 2 GiB), each dated 1980-01-01T00:00:00 with host system 3
    and permissions 0644, so equal preparations give identical bytes on every platform; it is
    published by atomic replacement of a sibling temporary file.

    Parameters
    ----------
    kernels : ResponseKernels
        The kernels; prepared here when needed.
    path : str or os.PathLike
        The destination file (the ``.npz`` extension is the convention).
    enumeration : TranspositionEnumeration, optional
        The whole-block enumeration of the same kernels to store beside them.
    design : stochastics.transposition.designs.EnumeratedDepthDesign, optional
        An enumerated-depth design to store prepared, with its enumeration. A design not prepared
        over these very kernels is prepared over them here (rebinding it, from the given enumeration
        when that one is of the same catalog object), as the reference bundle prepares its design.
    sweep : stochastics.transposition.analyzer.SweepCache, optional
        The analyzer's sweep products over these kernels (``StormTranspositionAnalyzer.prepare_sweep``)
        to store beside them; its per-storm counts and best pairs are checked against the kernels.

    Returns
    -------
    dict
        The manifest written into the file.

    Raises
    ------
    TypeError
        If the arguments are not of the expected types.
    ValueError
        If the enumeration does not belong to the kernels' catalog or its pair count differs
        from the kernels' placement sets, the design was cut from another enumeration, or the
        sweep does not fit the kernels.
    RuntimeError
        If the design was restored from a cache over another binding.
    """
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
    kernels.prepare()
    arrays = _kernel_arrays(kernels)
    if enumeration is not None:
        if not isinstance(enumeration, TranspositionEnumeration):
            raise TypeError(f"enumeration must be a TranspositionEnumeration; got {type(enumeration).__name__}.")
        if enumeration.catalog.content_fingerprint != kernels.catalog.content_fingerprint:
            raise ValueError("enumeration: the enumeration belongs to another catalog.")
        _check_enumeration_binding(kernels, enumeration, "enumeration")
    if design is not None:
        if not isinstance(design, EnumeratedDepthDesign):
            raise TypeError(f"design must be an EnumeratedDepthDesign; got {type(design).__name__}.")
        # An equal enumeration of another catalog object cannot seed the design; it then sweeps, and the arrays compare.
        seed = enumeration if enumeration is not None and enumeration.catalog is kernels.catalog else None
        design.prepare(kernels.catalog, kernels, seed)
        design_enumeration = design.enumeration
        assert design_enumeration is not None
        if enumeration is None:
            enumeration = design_enumeration
        elif not _same_enumeration(enumeration, design_enumeration):
            raise ValueError("design: the design was cut from another enumeration than the one given.")
    if enumeration is not None:
        arrays.update(_enumeration_arrays(enumeration))
    if design is not None:
        arrays.update(_design_arrays(design, kernels))
    if sweep is not None:
        if not isinstance(sweep, SweepCache):
            raise TypeError(f"sweep must be a SweepCache; got {type(sweep).__name__}.")
        _check_sweep(kernels, sweep, "sweep")
        arrays.update(_sweep_arrays(sweep))
    manifest: dict[str, Any] = {
        "contract": PREPARED_CONTRACT,
        "version": PREPARED_CONTRACT_VERSION,
        "algorithm": PREPARATION_ALGORITHM,
        "generator": "stochastics",
        "generator_version": __version__,
        "catalog_content_fingerprint": kernels.catalog.content_fingerprint,
        "binding_fingerprint": binding_fingerprint(kernels),
        "storm_count": len(kernels.catalog.storms),
        "watershed_cell_count": kernels.watershed.count,
        "placement_count": kernels.placement_region.count,
        "sub_basin_count": len(kernels.sub_basin_masks),
        "has_enumeration": enumeration is not None,
        "has_design": design is not None,
        "has_sweep": sweep is not None,
        "has_depth_scans": True,
        "arrays": {},
    }
    if design is not None:
        assert design.stratification is not None
        manifest["design"] = design.to_dict()
        manifest["design_fingerprint"] = design.stratification.fingerprint
    if sweep is not None:
        manifest["sweep_alpha_level_count"] = sweep.alpha_level_count
    members: dict[str, bytes] = {}
    for name, array in arrays.items():
        payload = _array_bytes(array)
        members[name] = payload
        manifest["arrays"][name] = {"dtype": str(array.dtype), "shape": list(array.shape),
                                    "sha256": hashlib.sha256(payload).hexdigest()}
    members[_MANIFEST_MEMBER] = _array_bytes(np.frombuffer(canonical_json_bytes(manifest), dtype=np.uint8))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Unique per process, thread and call: two writers of one destination never share a partial.
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.{threading.get_ident()}."
                                      f"{secrets.token_hex(8)}.partial")
    try:
        with open(temporary, "wb") as handle:
            with zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED) as archive:
                for name, payload in members.items():
                    info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE_TIME)
                    info.create_system = _ZIP_CREATE_SYSTEM
                    info.external_attr = _ZIP_EXTERNAL_ATTR
                    with archive.open(info, "w", force_zip64=True) as member:
                        member.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        replace_with_retry(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return manifest


def _load_members(path: Path, *, manifest_only: bool = False) -> dict[str, np.ndarray]:
    """Read an unambiguous NPZ, optionally decoding only its manifest; never allow pickle."""
    try:
        with zipfile.ZipFile(path) as container:
            names = container.namelist()
            if len(names) != len(set(names)):
                raise ValueError("duplicate archive members")
            container.fp.seek(0)  # NumPy reads the signature; ZIP64 directories leave another signature at EOF.
            with np.load(container.fp, allow_pickle=False) as archive:
                if len(archive.files) != len(set(archive.files)):
                    raise ValueError("duplicate normalized array members")
                selected = ([_MANIFEST_MEMBER] if _MANIFEST_MEMBER in archive.files else []) if manifest_only else archive.files
                return {name: np.array(archive[name]) for name in selected}
    except (OSError, EOFError, ValueError, zipfile.BadZipFile) as error:
        raise ValueError(f"{path} is not a prepared-kernels cache: {error}") from error


def read_prepared_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read the manifest without decoding payload arrays or restoring the kernels.

    This inspects metadata only; it does not verify payload digests or certify that the
    cache can be restored. Use ``load_prepared_bundle`` for full integrity checks.

    Parameters
    ----------
    path : str or os.PathLike
        The cache file.

    Returns
    -------
    dict
        The manifest: contract, version, algorithm, generator, the catalog content and binding
        fingerprints, the counts, ``has_enumeration``, ``has_design`` (with ``design`` and
        ``design_fingerprint``), ``has_sweep`` (with ``sweep_alpha_level_count``) and the array records.

    Raises
    ------
    ValueError
        If the file is not a cache of this contract's major version.
    """
    source = Path(path)
    members = _load_members(source, manifest_only=True)
    return _manifest_of(source, members)


def _manifest_of(source: Path, members: dict[str, np.ndarray]) -> dict[str, Any]:
    """Parse and check the manifest member."""
    if _MANIFEST_MEMBER not in members:
        raise ValueError(f"{source} has no manifest member; it is not a prepared-kernels cache.")
    try:
        manifest = json.loads(bytes(members[_MANIFEST_MEMBER].astype(np.uint8)).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{source} has an unreadable manifest: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("contract") != PREPARED_CONTRACT:
        raise ValueError(f"{source} has contract {manifest.get('contract') if isinstance(manifest, dict) else None!r}; "
                         f"expected {PREPARED_CONTRACT!r}.")
    version = manifest.get("version")
    if not isinstance(version, str) or version.split(".")[0] != PREPARED_CONTRACT_VERSION.split(".")[0]:
        raise ValueError(f"{source} has version {version!r}; this reader implements major version 1.")
    if manifest.get("algorithm") != PREPARATION_ALGORITHM:
        raise ValueError(f"{source} was prepared by algorithm {manifest.get('algorithm')!r}; expected "
                         f"{PREPARATION_ALGORITHM!r}. Rebuild the preparation.")
    return manifest


def load_prepared(path: str | os.PathLike[str], catalog: StormCatalog, watershed: CellWeightMask,
                  placement_region: ValidPlacementRegion, sub_basin_masks: Iterable[CellWeightMask] | None = None,
                  ) -> tuple[ResponseKernels, TranspositionEnumeration | None]:
    """Restore prepared kernels (and the stored enumeration) from a cache that matches the given binding.

    The catalog's content fingerprint and the binding fingerprint recomputed from the supplied
    masks and region must equal the manifest's, every array must reproduce its recorded digest,
    and the restored arrays must fit the catalog and masks; otherwise the cache is refused and
    the caller rebuilds explicitly. A stored design is checked but not returned
    (``load_prepared_bundle`` returns it).

    Parameters
    ----------
    path : str or os.PathLike
        The cache file.
    catalog : stochastics.catalog.StormCatalog
        The freshly loaded catalog the cache was prepared for.
    watershed : stochastics.geometry.CellWeightMask
        The watershed mask.
    placement_region : stochastics.geometry.ValidPlacementRegion
        The geometric placement region.
    sub_basin_masks : iterable of stochastics.geometry.CellWeightMask, optional
        The sub-basin masks, in the order they were prepared with.

    Returns
    -------
    kernels : ResponseKernels
        The restored prepared kernels.
    enumeration : TranspositionEnumeration or None
        The restored enumeration, or None when the cache holds none.

    Raises
    ------
    ValueError
        If the file is not a cache of this contract, or its catalog, binding, digests or array
        shapes disagree with the supplied objects.
    """
    bundle = load_prepared_bundle(path, catalog, watershed, placement_region, sub_basin_masks)
    return (bundle.kernels, bundle.enumeration)


def load_prepared_bundle(path: str | os.PathLike[str], catalog: StormCatalog, watershed: CellWeightMask,
                         placement_region: ValidPlacementRegion,
                         sub_basin_masks: Iterable[CellWeightMask] | None = None) -> PreparedBundle:
    """Restore prepared kernels, the stored enumeration, design and sweep from a cache of the given binding.

    The checks of ``load_prepared`` apply; a stored design must also reproduce its manifest
    configuration and fingerprint, its slice bounds must partition the stored enumeration, and
    its tables and placement lists must fit its members. The restored design is prepared over the
    restored kernels and marked restored: preparing it over other kernels, or after a
    configuration change, raises ``RuntimeError`` (rebuild the cache instead). A stored sweep must
    be sized by the catalog and its manifest alpha level count, its placement counts must be the
    restored placement sets' sizes, and each storm's best pair must re-evaluate to its stored depth.

    Parameters
    ----------
    path : str or os.PathLike
        The cache file.
    catalog : stochastics.catalog.StormCatalog
        The freshly loaded catalog the cache was prepared for.
    watershed : stochastics.geometry.CellWeightMask
        The watershed mask.
    placement_region : stochastics.geometry.ValidPlacementRegion
        The geometric placement region.
    sub_basin_masks : iterable of stochastics.geometry.CellWeightMask, optional
        The sub-basin masks, in the order they were prepared with.

    Returns
    -------
    PreparedBundle
        The restored kernels, enumeration (or None), design (or None) and sweep (or None).

    Raises
    ------
    ValueError
        If the file is not a cache of this contract, or its catalog, binding, digests, array
        shapes, design or sweep disagree with the supplied objects.
    """
    source = Path(path)
    members = _load_members(source)
    manifest = _manifest_of(source, members)
    masks = () if sub_basin_masks is None else tuple(sub_basin_masks)
    fresh = ResponseKernels(catalog, watershed, placement_region, masks)
    if manifest.get("catalog_content_fingerprint") != catalog.content_fingerprint:
        raise ValueError(f"{source}: catalog fingerprint mismatch; rebuild the preparation.")
    if manifest.get("binding_fingerprint") != binding_fingerprint(fresh):
        raise ValueError(f"{source}: preparation binding mismatch (masks, region or sub-basins changed); rebuild the "
                         "preparation.")
    has_enumeration = bool(manifest.get("has_enumeration"))
    has_design = bool(manifest.get("has_design", False))
    has_sweep = bool(manifest.get("has_sweep", False))
    has_scans = bool(manifest.get("has_depth_scans", False))
    if has_design and not has_enumeration:
        raise ValueError(f"{source}: a stored design needs the stored enumeration; rebuild the preparation.")
    records = manifest.get("arrays")
    expected = (set(_KERNEL_ARRAYS) | ({_SCAN_ARRAY} if has_scans else set())
                | (set(_ENUMERATION_ARRAYS) if has_enumeration else set())
                | (set(_DESIGN_ARRAYS) if has_design else set()) | (set(_SWEEP_ARRAYS) if has_sweep else set()))
    if not isinstance(records, dict) or set(records) != expected:
        raise ValueError(f"{source}: the manifest does not list the contract's arrays; rebuild the preparation.")
    present = set(members) - {_MANIFEST_MEMBER}
    if present != expected:
        missing = sorted(expected - present)
        extra = sorted(present - expected)
        raise ValueError(f"{source}: the member list differs from the manifest (missing {missing}, extra {extra}); "
                         "rebuild the preparation.")
    for name in expected:
        record = records[name]
        array = members[name]
        if (not isinstance(record, dict)
                or str(array.dtype) != record.get("dtype") or list(array.shape) != record.get("shape")
                or hashlib.sha256(_array_bytes(array)).hexdigest() != record.get("sha256")):
            raise ValueError(f"{source}: the member {name!r} does not match its manifest record; rebuild the "
                             "preparation.")
    storm_count = len(catalog.storms)
    sub_offsets = members["sub_basin_offsets"]
    collapsed_offsets = members["collapsed_offsets"]
    placement_offsets = members["placement_offsets"]
    shared = members["placement_shared"]
    if (sub_offsets.shape != (len(masks) + 1,) or collapsed_offsets.shape != (storm_count + 1,)
            or placement_offsets.shape != (storm_count + 1,) or shared.shape != (storm_count,)
            or members["watershed_weight_sum"].shape != (1,)):
        raise ValueError(f"{source}: the prepared counts do not match the catalog and masks; rebuild the preparation.")

    state: dict[str, object] = {
        "watershed_rows": members["watershed_rows"],
        "watershed_columns": members["watershed_columns"],
        "watershed_weighted": members["watershed_weighted"],
        "watershed_weight_sum": float(members["watershed_weight_sum"][0]),
        "watershed_bounding_box": members["watershed_bounding_box"],
        "sub_basin_rows": _split(members["sub_basin_rows"], sub_offsets),
        "sub_basin_columns": _split(members["sub_basin_columns"], sub_offsets),
        "sub_basin_weighted": _split(members["sub_basin_weighted"], sub_offsets),
        "sub_basin_weight_sums": members["sub_basin_weight_sums"],
        "collapsed": _split(members["collapsed_values"], collapsed_offsets),
        "valid_placements": [None if shared[j] else part
                             for j, part in enumerate(_split(members["placement_values"], placement_offsets))],
        "sub_basins_outside_watershed": members["sub_basins_outside_watershed"],
        "storms_without_placements": members["storms_without_placements"],
    }
    kernels = ResponseKernels._restore(catalog, watershed, placement_region, masks, state)
    if has_scans:
        scans = members[_SCAN_ARRAY]
        if scans.dtype != np.int64 or scans.shape != (storm_count,):
            raise ValueError(f"{source}: the block scans do not match the catalog's storms; rebuild the preparation.")
        try:
            for storm, index in zip(catalog.storms, scans.tolist(), strict=True):
                storm._restore_block_scan(index)
        except ValueError as error:
            raise ValueError(f"{source}: {error} Rebuild the preparation.") from error
    enumeration = None
    if has_enumeration:
        enumeration = TranspositionEnumeration(catalog, members["enumeration_offsets"], members["enumeration_depths"],
                                               members["enumeration_placements"], members["enumeration_best_depths"],
                                               members["enumeration_best_placements"])
        _check_enumeration_binding(kernels, enumeration, f"{source}: the stored enumeration")
    design = None
    if has_design:
        assert enumeration is not None
        design = _restore_design(source, manifest, members, kernels, enumeration)
    sweep = None
    if has_sweep:
        sweep = _restore_sweep(source, manifest, members, kernels)
    return PreparedBundle(kernels, enumeration, design, sweep)


def cached_prepared(catalog: StormCatalog, watershed: CellWeightMask, placement_region: ValidPlacementRegion,
                    sub_basin_masks: Iterable[CellWeightMask] | None, directory: str | os.PathLike[str],
                    ) -> tuple[ResponseKernels, bool]:
    """Restore prepared kernels from a cache folder, or prepare them and write their cache there.

    The file is ``<binding fingerprint>.prepared.npz`` (Section 23.3: the catalog content fingerprint, the masks and
    the region), one per binding, so a changed catalog or geometry never finds another binding's file. A file that
    exists is restored with every check of ``load_prepared`` (decoding no storm block: the collapsed fields,
    placement sets, mask caches and block scans are read from the file); one that fails a check raises rather than
    being rebuilt over. A catalog derived by a rate or selection-weight change has another content fingerprint and so
    another file: prepare its kernels from the base catalog's with ``ResponseKernels.with_catalog`` instead.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog.
    watershed : stochastics.geometry.CellWeightMask
        The watershed mask.
    placement_region : stochastics.geometry.ValidPlacementRegion
        The geometric placement region.
    sub_basin_masks : iterable of stochastics.geometry.CellWeightMask or None
        The sub-basin masks, in order.
    directory : str or os.PathLike
        The cache folder (created when missing).

    Returns
    -------
    tuple
        ``(kernels, loaded)``: the prepared kernels and whether they were restored from the folder.

    Raises
    ------
    ValueError
        As ``ResponseKernels.prepare`` and ``load_prepared`` raise.
    """
    masks = () if sub_basin_masks is None else tuple(sub_basin_masks)
    fresh = ResponseKernels(catalog, watershed, placement_region, masks)
    path = Path(directory) / f"{binding_fingerprint(fresh)}{_CACHE_SUFFIX}"
    if path.exists():
        return load_prepared(path, catalog, watershed, placement_region, masks)[0], True
    fresh.prepare()
    save_prepared(fresh, path)
    return fresh, False


def _check_sweep(kernels: ResponseKernels, sweep: SweepCache, name: str) -> None:
    """Check sweep products against prepared kernels: the counts, the best pairs re-evaluated, the ceiling."""
    catalog = kernels.catalog
    storm_count = len(catalog.storms)
    if sweep.best_depths.size != storm_count:
        raise ValueError(f"{name}: the sweep holds {sweep.best_depths.size} storms; the kernels bind {storm_count}.")
    for j in range(storm_count):
        placements = kernels.valid_placements(j)
        if int(sweep.valid_placement_counts[j]) != placements.size:
            raise ValueError(f"{name}: the sweep's placement count of storm {j} is not the kernels' placement set size.")
        best_placement = int(sweep.best_placements[j])
        best_depth = float(sweep.best_depths[j])
        if placements.size == 0:
            if best_placement != -1 or not math.isnan(best_depth):
                raise ValueError(f"{name}: storm {j} has no placement, yet the sweep records a best pair.")
            continue
        position = int(np.searchsorted(placements, best_placement))
        if position >= placements.size or int(placements[position]) != best_placement:
            raise ValueError(f"{name}: the sweep's best placement of storm {j} is not in its placement set.")
        depth = kernels.basin_average_depth(j, best_placement, 1.0)
        if depth.hex() != best_depth.hex():
            raise ValueError(f"{name}: the sweep's best depth of storm {j} does not re-evaluate on these kernels.")
    storm = sweep.c_geom_storm_index
    if storm < -1 or storm >= storm_count or sweep.point_depth_max_storm_index < -1 or sweep.point_depth_max_storm_index >= storm_count:
        raise ValueError(f"{name}: the sweep's storm indices are outside the catalog.")
    if storm >= 0 and (sweep.c_geom.hex() != float(sweep.best_depths[storm]).hex()
                       or sweep.c_geom_placement_index != int(sweep.best_placements[storm])):
        raise ValueError(f"{name}: the sweep's ceiling is not its storm's best pair.")


def _restore_sweep(source: Path, manifest: dict[str, Any], members: dict[str, np.ndarray],
                   kernels: ResponseKernels) -> SweepCache:
    """Restore the stored sweep products over the restored kernels."""
    integers = members["sweep_integers"]
    scalars = members["sweep_scalars"]
    if integers.shape != (4,) or scalars.shape != (2,):
        raise ValueError(f"{source}: the stored sweep is malformed; rebuild the preparation.")
    alpha_count = int(integers[0])
    if manifest.get("sweep_alpha_level_count") != alpha_count:
        raise ValueError(f"{source}: the stored sweep's alpha level count differs from the manifest's; rebuild the "
                         "preparation.")
    storm_count = len(kernels.catalog.storms)
    if (members["sweep_best_depths"].shape != (storm_count,) or members["sweep_best_placements"].shape != (storm_count,)
            or members["sweep_valid_placement_counts"].shape != (storm_count,)
            or members["sweep_alpha_levels"].shape != (alpha_count,) or members["sweep_alpha_values"].shape != (alpha_count,)
            or members["sweep_alpha_qualifying_counts"].shape != (alpha_count,)):
        raise ValueError(f"{source}: the stored sweep is not sized by the catalog and its alpha level count; rebuild "
                         "the preparation.")
    try:
        sweep = SweepCache(alpha_level_count=alpha_count, c_geom=float(scalars[0]), c_geom_storm_index=int(integers[1]),
                           c_geom_placement_index=int(integers[2]), best_depths=members["sweep_best_depths"],
                           best_placements=members["sweep_best_placements"],
                           valid_placement_counts=members["sweep_valid_placement_counts"],
                           point_depth_max=float(scalars[1]), point_depth_max_storm_index=int(integers[3]),
                           alpha_levels=members["sweep_alpha_levels"], alpha_values=members["sweep_alpha_values"],
                           alpha_qualifying_counts=members["sweep_alpha_qualifying_counts"])
        _check_sweep(kernels, sweep, f"{source}: the stored sweep")
    except ValueError as error:
        raise ValueError(f"{error} Rebuild the preparation.") from error
    return sweep


def _split(values: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    """Return the segments of a CSR pair."""
    return [values[int(offsets[i]):int(offsets[i + 1])] for i in range(offsets.size - 1)]


def _restore_design(source: Path, manifest: dict[str, Any], members: dict[str, np.ndarray], kernels: ResponseKernels,
                    enumeration: TranspositionEnumeration) -> EnumeratedDepthDesign:
    """Restore the stored enumerated-depth design over the restored kernels and enumeration."""
    configuration = members["design_configuration"]
    if configuration.shape != (3,) or configuration[0] != int(configuration[0]) or configuration[0] < 1:
        raise ValueError(f"{source}: the stored design configuration is malformed; rebuild the preparation.")
    strata = int(configuration[0])
    shallow = float(configuration[1])
    deep = float(configuration[2])
    if manifest.get("design") != EnumeratedDepthDesign(strata, shallow, deep).to_dict():
        raise ValueError(f"{source}: the stored design differs from the manifest's configuration; rebuild the "
                         "preparation.")
    member_offsets = members["design_member_offsets"]
    if member_offsets.shape != (strata + 1,) or int(member_offsets[-1]) != members["design_member_values"].size:
        raise ValueError(f"{source}: the stored design members are malformed; rebuild the preparation.")
    stored_members = _split(members["design_member_values"], member_offsets)
    try:
        stratification = EnumeratedDepthStratification._from_parts(
            enumeration, strata, shallow, deep, members["design_tail_mass_targets"], members["design_boundaries"],
            members["design_masses"], members["design_pair_counts"], stored_members, members["design_slice_bounds"],
            str(manifest.get("design_fingerprint")))
    except ValueError as error:
        raise ValueError(f"{source}: {error} Rebuild the preparation.") from error
    member_count = int(member_offsets[-1])
    placement_offsets = members["design_placement_offsets"]
    shared = members["design_placement_shared"]
    tables = members["design_base_tables"]
    if (tables.shape != (member_count,) or placement_offsets.shape != (member_count + 1,)
            or shared.shape != (member_count,) or int(placement_offsets[-1]) != members["design_placement_values"].size):
        raise ValueError(f"{source}: the stored design tables are malformed; rebuild the preparation.")
    entries = _split(members["design_placement_values"], placement_offsets)
    base_tables = _split(tables, member_offsets)
    placement_lists: list[list[np.ndarray]] = []
    position = 0
    for s in range(strata):
        lists = []
        for j in stored_members[s].tolist():
            if shared[position]:
                if entries[position].size:
                    raise ValueError(f"{source}: a shared design placement list carries values; rebuild the "
                                     "preparation.")
                lists.append(kernels.valid_placements(j))
            else:
                lists.append(entries[position])
            position += 1
        placement_lists.append(lists)
    try:
        return EnumeratedDepthDesign._from_parts(kernels, stratification, base_tables, placement_lists)
    except ValueError as error:
        raise ValueError(f"{source}: {error} Rebuild the preparation.") from error
