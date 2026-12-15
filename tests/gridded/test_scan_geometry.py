"""Tests for the scan geometry artifact: validation, the array archive, geometry.json, fingerprints, and reading."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.lib.format
import pytest

pytest.importorskip("zstandard")

from stochastics.gridded.decode import DomainWindow
from stochastics.gridded.scan_geometry import (
    ARRAY_NAMES,
    GEOMETRY_CONTRACT,
    GEOMETRY_CONTRACT_VERSION,
    GEOMETRY_SUFFIX,
    BinaryKernel,
    FractionKernel,
    GeometryGrid,
    GeometryProbe,
    ScanGeometry,
    SourceFile,
    geometry_name,
    read_geometry,
    write_geometry,
)

EXPECTED_ARRAYS_SHA256 = "81db00e73d4014135678c1cb336cf07d966a248bca5411bf33dd663f15d3d58e"
EXPECTED_FINGERPRINT = "696c732e4ed99d8bcb37cd5d72144d64c4175b906f3dccf957771bffd2dab604"
DOMAIN_SHA256 = hashlib.sha256(b"transposition domain").hexdigest()
WATERSHED_SHA256 = hashlib.sha256(b"watershed boundary").hexdigest()
BINARY_MASK = np.array([[True, True, False], [False, True, True]])
FRACTION_WEIGHTS = np.array([[0.0, 0.25, 0.5], [0.75, 1.0, 1.0], [0.125, 1.0, 0.0]])


def _valid_cells() -> np.ndarray:
    """Return a 6 by 8 valid-cell grid with three invalid cells."""
    valid = np.ones((6, 8), dtype=bool)
    valid[0, 0] = valid[2, 6] = valid[5, 7] = False
    return valid


def _brute_force_placements(valid: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Return the placements whose every support cell lies on a valid cell, by direct iteration."""
    height, width = support.shape
    placements = np.zeros((valid.shape[0] - height + 1, valid.shape[1] - width + 1), dtype=bool)
    for row in range(placements.shape[0]):
        for column in range(placements.shape[1]):
            placements[row, column] = bool(np.all(valid[row : row + height, column : column + width][support]))
    return placements


def _on_stride4(placements: np.ndarray) -> np.ndarray:
    """Return the placements restricted to rows and columns that are multiples of 4."""
    lattice = np.zeros(placements.shape, dtype=bool)
    lattice[::4, ::4] = True
    return placements & lattice


VALID = _valid_cells()
BINARY_FULL = _brute_force_placements(VALID, BINARY_MASK)
BINARY_S4 = _on_stride4(BINARY_FULL)
FRACTION_FULL = _brute_force_placements(VALID, FRACTION_WEIGHTS > 0.0)
GRID = GeometryGrid(lat_index0=2751, lon_index0=706, rows=6, columns=8, lat_first=42.9241495, lon_first=-124.116902,
                    resolution_x=0.008332999999993262, resolution_y=0.008333000000000368)


def _lattice_point(row: int, column: int) -> np.ndarray:
    """Return a stormhub-binary placement grid that marks one placement."""
    point = np.zeros(BINARY_FULL.shape, dtype=bool)
    point[row, column] = True
    return point


def _parts(**overrides: Any) -> dict[str, Any]:
    """Return the constructor arguments of a small valid scan geometry, with overrides applied."""
    parts: dict[str, Any] = {
        "grid": GRID,
        "domain": SourceFile("transposition-domain.geojson", DOMAIN_SHA256),
        "watershed": SourceFile("bassin-versant-é.geojson", WATERSHED_SHA256),
        "probe": GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73),
        "valid_cells": VALID,
        "binary": BinaryKernel(BINARY_MASK, 2, 2, BINARY_FULL, BINARY_S4),
        "fraction": FractionKernel(FRACTION_WEIGHTS, 1, 2, 4.625, FRACTION_FULL),
        "watershed_centroid": (-121.85252820446269, 47.29225952959413),
    }
    parts.update(overrides)
    return parts


def _geometry(**overrides: Any) -> ScanGeometry:
    """Return a small valid scan geometry, with constructor arguments overridden."""
    return ScanGeometry(**_parts(**overrides))


def _arrays(geometry: ScanGeometry) -> dict[str, np.ndarray]:
    """Return a geometry's arrays keyed by archive name, in archive order."""
    return dict(zip(ARRAY_NAMES, (geometry.valid_cells, geometry.binary.mask, geometry.fraction.weights,
                                  geometry.binary.valid_full, geometry.binary.valid_stride4, geometry.fraction.valid_full)))


def _fingerprint(document: dict[str, Any]) -> str:
    """Return the SHA-256 of the canonical JSON of a document without its fingerprint, using only the standard library."""
    body = {key: value for key, value in document.items() if key != "fingerprint"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _edit(directory: Path, change: Callable[[dict[str, Any]], None], refingerprint: bool = True) -> None:
    """Apply a change to a written geometry.json, recording a matching fingerprint unless told otherwise."""
    path = directory / "geometry.json"
    document = json.loads(path.read_bytes().decode("utf-8"))
    change(document)
    if refingerprint:
        document["fingerprint"] = _fingerprint(document)
    path.write_bytes((json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def _setter(*keys: str, value: Any) -> Callable[[dict[str, Any]], None]:
    """Return a change that sets one nested geometry.json field."""

    def change(document: dict[str, Any]) -> None:
        target = document
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value

    return change


def _rewrite_archive(directory: Path, members: dict[str, np.ndarray]) -> None:
    """Replace arrays.npz with other members, then record its digest and a matching fingerprint."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, array in members.items():
            with archive.open(f"{name}.npy", "w") as member:
                numpy.lib.format.write_array(member, np.ascontiguousarray(array), version=(1, 0), allow_pickle=False)
    data = buffer.getvalue()
    (directory / "arrays.npz").write_bytes(data)
    _edit(directory, _setter("arrays_sha256", value=hashlib.sha256(data).hexdigest()))


def _flip_a_valid_cells_byte(directory: Path) -> None:
    """Flip one payload byte of the valid_cells member and leave the recorded digest unchanged."""
    path = directory / "arrays.npz"
    data = bytearray(path.read_bytes())
    position = bytes(data).find(VALID.tobytes())
    assert position > 0
    data[position] ^= 1
    path.write_bytes(bytes(data))


def test_contract_constants() -> None:
    """The artifact carries the contract identifier, version 1.0, and the six arrays in contract order."""
    assert (GEOMETRY_CONTRACT, GEOMETRY_CONTRACT_VERSION, GEOMETRY_SUFFIX) == (
        "stochastics.forcing.scan-geometry", "1.0", ".geometry")
    assert ARRAY_NAMES == ("valid_cells", "kernel_stormhub_binary", "kernel_area_fraction",
                           "valid_stormhub_binary_full", "valid_stormhub_binary_stride4", "valid_area_fraction_full")


def test_round_trip_restores_every_field_and_array(tmp_path: Path) -> None:
    """A written geometry reads back with equal fields, identical arrays, and the same fingerprint."""
    geometry = _geometry()
    directory = write_geometry(tmp_path / "duwamish.geometry", geometry)
    assert directory == tmp_path / "duwamish.geometry"
    assert sorted(entry.name for entry in directory.iterdir()) == ["arrays.npz", "geometry.json"]
    restored = read_geometry(str(directory))
    assert (restored.grid, restored.domain, restored.watershed, restored.probe) == (
        geometry.grid, geometry.domain, geometry.watershed, geometry.probe)
    assert restored.watershed_centroid == geometry.watershed_centroid
    assert (restored.binary.home, restored.fraction.home, restored.fraction.weight_sum) == ((2, 2), (1, 2), 4.625)
    originals = _arrays(geometry)
    for name, array in _arrays(restored).items():
        assert (array.dtype, array.shape, array.tobytes()) == (originals[name].dtype, originals[name].shape,
                                                               originals[name].tobytes()), name
        assert not array.flags.writeable
    assert restored.document() == geometry.document()
    assert restored.fingerprint == geometry.fingerprint


def test_two_writes_give_identical_bytes(tmp_path: Path) -> None:
    """Writing equal geometries twice, or again over an artifact, gives identical files and leaves no partial file."""
    first = write_geometry(tmp_path / "a" / "duwamish.geometry", _geometry())
    second = write_geometry(str(tmp_path / "b" / "duwamish.geometry"), _geometry())
    for name in ("geometry.json", "arrays.npz"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    archive = (first / "arrays.npz").read_bytes()
    write_geometry(first, _geometry())
    assert (first / "arrays.npz").read_bytes() == archive
    assert not list(tmp_path.rglob("*.partial"))


def test_array_archive_uses_the_fixed_zip_layout(tmp_path: Path) -> None:
    """Members are stored .npy version 1.0 files in contract order with a fixed date, host system, and permissions."""
    geometry = _geometry()
    data = geometry.arrays_bytes()
    assert (write_geometry(tmp_path / "duwamish.geometry", geometry) / "arrays.npz").read_bytes() == data
    assert geometry.arrays_sha256 == hashlib.sha256(data).hexdigest()
    arrays = _arrays(geometry)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        assert [info.filename for info in infos] == [f"{name}.npy" for name in ARRAY_NAMES]
        assert [info.header_offset for info in infos] == sorted(info.header_offset for info in infos)
        for info, (name, array) in zip(infos, arrays.items()):
            assert (info.date_time, info.create_system, info.external_attr) == ((1980, 1, 1, 0, 0, 0), 3, 0o644 << 16)
            assert (info.compress_type, info.flag_bits, info.extra) == (zipfile.ZIP_STORED, 0, b"")
            assert (info.create_version, info.extract_version, info.compress_size) == (20, 20, info.file_size)
            local = struct.unpack("<4sHHHHH", data[info.header_offset : info.header_offset + 14])
            assert local == (b"PK\x03\x04", 20, 0, 0, 0, 33), name
            member = archive.read(info)
            header_length = struct.unpack("<H", member[8:10])[0]
            header = member[10 : 10 + header_length].decode("latin1")
            descriptor = "|b1" if array.dtype == np.bool_ else "<f8"
            assert member[:8] == b"\x93NUMPY\x01\x00" and (10 + header_length) % 64 == 0 and header.endswith("\n")
            assert header.rstrip() == f"{{'descr': '{descriptor}', 'fortran_order': False, 'shape': {array.shape}, }}"
            assert member[10 + header_length :] == array.tobytes()


def test_geometry_json_literal_and_independent_fingerprint(tmp_path: Path) -> None:
    """geometry.json matches a literal; its fingerprint and archive digest recompute with hashlib and json alone."""
    geometry = _geometry()
    directory = write_geometry(tmp_path / "duwamish.geometry", geometry)
    expected = "\n".join([
        "{",
        f'  "arrays_sha256": "{EXPECTED_ARRAYS_SHA256}",',
        '  "contract": "stochastics.forcing.scan-geometry",',
        '  "domain": {',
        '    "name": "transposition-domain.geojson",',
        f'    "sha256": "{DOMAIN_SHA256}"',
        "  },",
        f'  "fingerprint": "{EXPECTED_FINGERPRINT}",',
        '  "grid": {',
        '    "columns": 8,',
        '    "crs": "EPSG:4326",',
        '    "lat_first": 42.9241495,',
        '    "lat_index0": 2751,',
        '    "lon_first": -124.116902,',
        '    "lon_index0": 706,',
        '    "resolution_x": 0.008332999999993262,',
        '    "resolution_y": 0.008333000000000368,',
        '    "rows": 6',
        "  },",
        '  "kernels": {',
        '    "area-fraction": {',
        '      "col0": 2,',
        '      "columns": 3,',
        '      "home_col": 2,',
        '      "home_row": 1,',
        '      "row0": 1,',
        '      "rows": 3,',
        '      "valid_full": 19,',
        '      "weight_sum": 4.625',
        "    },",
        '    "stormhub-binary": {',
        '      "cell_count": 4,',
        '      "col0": 2,',
        '      "columns": 3,',
        '      "home_col": 2,',
        '      "home_row": 2,',
        '      "row0": 2,',
        '      "rows": 2,',
        '      "valid_full": 25,',
        '      "valid_stride4": 3',
        "    }",
        "  },",
        '  "probe": {',
        '    "first_stamp": "1980-05-01T00:00:00",',
        '    "last_stamp": "1980-05-04T00:00:00",',
        '    "stamp_count": 73,',
        '    "year": 1980',
        "  },",
        '  "version": "1.0",',
        '  "watershed": {',
        '    "name": "bassin-versant-é.geojson",',
        f'    "sha256": "{WATERSHED_SHA256}"',
        "  },",
        '  "watershed_centroid": {',
        '    "lat": 47.29225952959413,',
        '    "lon": -121.85252820446269',
        "  }",
        "}",
        "",
    ])
    assert (directory / "geometry.json").read_bytes() == expected.encode("utf-8")
    document = json.loads(expected)
    assert document["fingerprint"] == _fingerprint(document) == geometry.fingerprint
    assert document["arrays_sha256"] == hashlib.sha256((directory / "arrays.npz").read_bytes()).hexdigest()
    assert geometry.document() == document


REJECTIONS: list[tuple[str, Callable[[Path], None], str]] = [
    ("other-contract", lambda d: _edit(d, _setter("contract", value="stochastics.forcing.other")), "contract"),
    ("major-version-2", lambda d: _edit(d, _setter("version", value="2.0")), "version"),
    ("tampered-array-byte", _flip_a_valid_cells_byte, "arrays_sha256"),
    ("edited-count", lambda d: _edit(d, _setter("kernels", "stormhub-binary", "valid_full", value=24)), "valid_full"),
    ("edited-cell-count", lambda d: _edit(d, _setter("kernels", "stormhub-binary", "cell_count", value=5)), "cell_count"),
    ("edited-home", lambda d: _edit(d, _setter("kernels", "area-fraction", "home_col", value=3)), "home_col"),
    ("edited-kernel-rows", lambda d: _edit(d, _setter("kernels", "area-fraction", "rows", value=2)), "rows"),
    ("edited-weight-sum", lambda d: _edit(d, _setter("kernels", "area-fraction", "weight_sum", value=4.5)),
     "weight_sum"),
    ("edited-grid-rows", lambda d: _edit(d, _setter("grid", "rows", value=7)), "valid_cells"),
    ("missing-member", lambda d: _rewrite_archive(d, {name: array for name, array in _arrays(_geometry()).items()
                                                      if name != "valid_stormhub_binary_stride4"}),
     "valid_stormhub_binary_stride4"),
    ("inconsistent-placement-shape",
     lambda d: _rewrite_archive(d, {**_arrays(_geometry()), "valid_area_fraction_full": FRACTION_FULL[:, :-1]}),
     "valid_full"),
    ("member-of-another-type", lambda d: _rewrite_archive(d, {**_arrays(_geometry()), "valid_cells": VALID.astype(np.uint8)}),
     "valid_cells"),
    ("missing-field", lambda d: _edit(d, lambda document: document["probe"].pop("stamp_count")), "stamp_count"),
    ("stale-fingerprint", lambda d: _edit(d, _setter("domain", "name", value="another-domain.geojson"), refingerprint=False),
     "fingerprint"),
]


@pytest.mark.parametrize(("tamper", "message"), [(tamper, message) for _, tamper, message in REJECTIONS],
                         ids=[name for name, _, _ in REJECTIONS])
def test_read_geometry_rejects_inconsistent_artifacts(tmp_path: Path, tamper: Callable[[Path], None], message: str) -> None:
    """Another contract or major version, a changed archive, a disagreeing count, shape, or home, and a stale fingerprint fail."""
    directory = write_geometry(tmp_path / "duwamish.geometry", _geometry())
    tamper(directory)
    with pytest.raises(ValueError, match=message):
        read_geometry(directory)


def test_read_geometry_accepts_a_newer_minor_version_and_fingerprints_its_unknown_fields(tmp_path: Path) -> None:
    """Version 1.3 with unknown fields reads, and the recorded fingerprint must cover those fields."""
    geometry = _geometry()
    directory = write_geometry(tmp_path / "duwamish.geometry", geometry)

    def newer(document: dict[str, Any]) -> None:
        document["version"] = "1.3"
        document["provenance"] = {"builder": "a later producer", "inputs": ["domain", "watershed"]}
        document["grid"]["unit"] = "degree"

    _edit(directory, newer)
    assert read_geometry(directory).document() == geometry.document()
    document = json.loads((directory / "geometry.json").read_bytes().decode("utf-8"))
    without_unknown = {key: value for key, value in document.items() if key != "provenance"}
    _edit(directory, _setter("fingerprint", value=_fingerprint(without_unknown)), refingerprint=False)
    with pytest.raises(ValueError, match="fingerprint"):
        read_geometry(directory)


def test_read_geometry_ignores_extra_archive_members(tmp_path: Path) -> None:
    """Members beyond the six arrays are ignored."""
    geometry = _geometry()
    directory = write_geometry(tmp_path / "duwamish.geometry", geometry)
    _rewrite_archive(directory, {**_arrays(geometry), "notes": np.arange(4)})
    restored = _arrays(read_geometry(directory))
    assert all(np.array_equal(restored[name], array) for name, array in _arrays(geometry).items())


def test_read_and_write_need_the_suffix_and_both_files(tmp_path: Path) -> None:
    """Paths must end with .geometry, and a missing geometry.json or arrays.npz raises FileNotFoundError."""
    geometry = _geometry()
    with pytest.raises(ValueError, match=r"\.geometry"):
        write_geometry(tmp_path / "duwamish", geometry)
    assert not (tmp_path / "duwamish").exists()
    with pytest.raises(ValueError, match=r"\.geometry"):
        read_geometry(tmp_path)
    with pytest.raises(FileNotFoundError):
        read_geometry(tmp_path / "absent.geometry")
    for name in ("geometry.json", "arrays.npz"):
        directory = write_geometry(tmp_path / f"without-{name}.geometry", geometry)
        (directory / name).unlink()
        with pytest.raises(FileNotFoundError, match=name):
            read_geometry(directory)


INVALID_PARTS: list[tuple[str, Callable[[], object]]] = [
    ("grid-without-rows", lambda: GeometryGrid(2751, 706, 0, 8, 42.9, -124.1, 0.0083, 0.0083)),
    ("grid-negative-index", lambda: GeometryGrid(-1, 706, 6, 8, 42.9, -124.1, 0.0083, 0.0083)),
    ("grid-float-rows", lambda: GeometryGrid(2751, 706, 6.0, 8, 42.9, -124.1, 0.0083, 0.0083)),
    ("grid-bool-index", lambda: GeometryGrid(True, 706, 6, 8, 42.9, -124.1, 0.0083, 0.0083)),
    ("grid-nan-first-latitude", lambda: GeometryGrid(2751, 706, 6, 8, float("nan"), -124.1, 0.0083, 0.0083)),
    ("grid-zero-resolution", lambda: GeometryGrid(2751, 706, 6, 8, 42.9, -124.1, 0.0, 0.0083)),
    ("grid-negative-resolution", lambda: GeometryGrid(2751, 706, 6, 8, 42.9, -124.1, 0.0083, -0.0083)),
    ("grid-empty-crs", lambda: GeometryGrid(2751, 706, 6, 8, 42.9, -124.1, 0.0083, 0.0083, crs="")),
    ("source-empty-name", lambda: SourceFile("", DOMAIN_SHA256)),
    ("source-directory-in-name", lambda: SourceFile("inputs/domain.geojson", DOMAIN_SHA256)),
    ("source-upper-case-digest", lambda: SourceFile("domain.geojson", DOMAIN_SHA256.upper())),
    ("probe-minutes-only", lambda: GeometryProbe(1980, "1980-05-01T00:00", "1980-05-04T00:00:00", 73)),
    ("probe-space-separator", lambda: GeometryProbe(1980, "1980-05-01 00:00:00", "1980-05-04T00:00:00", 73)),
    ("probe-impossible-date", lambda: GeometryProbe(1980, "1980-02-30T00:00:00", "1980-05-04T00:00:00", 73)),
    ("probe-last-before-first", lambda: GeometryProbe(1980, "1980-05-04T00:00:00", "1980-05-01T00:00:00", 73)),
    ("probe-no-stamps", lambda: GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 0)),
    ("probe-three-digit-year", lambda: GeometryProbe(980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73)),
    ("binary-integer-mask", lambda: BinaryKernel(BINARY_MASK.astype(np.uint8), 2, 2, BINARY_FULL, BINARY_S4)),
    ("binary-empty-mask", lambda: BinaryKernel(np.zeros((2, 3), dtype=bool), 2, 2, BINARY_FULL, BINARY_S4)),
    ("binary-negative-row0", lambda: BinaryKernel(BINARY_MASK, -1, 2, BINARY_FULL, BINARY_S4)),
    ("binary-stride4-off-lattice", lambda: BinaryKernel(BINARY_MASK, 2, 2, BINARY_FULL, BINARY_FULL)),
    ("binary-stride4-not-subset", lambda: BinaryKernel(BINARY_MASK, 2, 2, BINARY_FULL, BINARY_S4 | _lattice_point(0, 0))),
    ("binary-stride4-shape", lambda: BinaryKernel(BINARY_MASK, 2, 2, BINARY_FULL, BINARY_S4[:, :-1])),
    ("fraction-negative-weight",
     lambda: FractionKernel(np.where(FRACTION_WEIGHTS == 0.25, -0.25, FRACTION_WEIGHTS), 1, 2, 4.125, FRACTION_FULL)),
    ("fraction-nan-weight", lambda: FractionKernel(np.where(FRACTION_WEIGHTS == 0.5, np.nan, FRACTION_WEIGHTS), 1, 2, 4.625,
                                               FRACTION_FULL)),
    ("fraction-no-positive-weight", lambda: FractionKernel(np.zeros((3, 3)), 1, 2, 0.0, FRACTION_FULL)),
    ("fraction-float32-weights", lambda: FractionKernel(FRACTION_WEIGHTS.astype(np.float32), 1, 2, 4.625, FRACTION_FULL)),
    ("fraction-inexact-weight-sum", lambda: FractionKernel(FRACTION_WEIGHTS, 1, 2, np.nextafter(4.625, 5.0), FRACTION_FULL)),
    ("valid-cells-shape", lambda: _geometry(valid_cells=VALID[:, :-1])),
    ("valid-cells-type", lambda: _geometry(valid_cells=VALID.astype(np.uint8))),
    ("binary-placement-shape",
     lambda: _geometry(binary=BinaryKernel(BINARY_MASK, 2, 2, BINARY_FULL[:, :-1], BINARY_S4[:, :-1]))),
    ("binary-window-outside-grid", lambda: _geometry(binary=BinaryKernel(BINARY_MASK, 5, 2, BINARY_FULL, BINARY_S4))),
    ("binary-home-not-valid", lambda: _geometry(binary=BinaryKernel(BINARY_MASK, 1, 4, BINARY_FULL, BINARY_S4))),
    ("binary-home-cell-invalid", lambda: _geometry(binary=BinaryKernel(BINARY_MASK, 0, 0, BINARY_FULL | _lattice_point(0, 0),
                                                                        BINARY_S4 | _lattice_point(0, 0)))),
    ("fraction-home-not-valid", lambda: _geometry(fraction=FractionKernel(FRACTION_WEIGHTS, 1, 4, 4.625, FRACTION_FULL))),
    ("fraction-placement-shape", lambda: _geometry(fraction=FractionKernel(FRACTION_WEIGHTS, 1, 2, 4.625, FRACTION_FULL[:-1]))),
    ("centroid-nan", lambda: _geometry(watershed_centroid=(float("nan"), 47.0))),
    ("centroid-one-value", lambda: _geometry(watershed_centroid=(-121.8,))),
    ("grid-of-another-type", lambda: _geometry(grid="EPSG:4326")),
]


@pytest.mark.parametrize("build", [build for _, build in INVALID_PARTS], ids=[name for name, _ in INVALID_PARTS])
def test_invalid_parts_raise_value_error(build: Callable[[], object]) -> None:
    """Every constraint on the grid, source files, probe, kernels, placements, and centroid raises ValueError."""
    with pytest.raises(ValueError):
        build()


def test_grid_shape_window_and_index_origin() -> None:
    """The grid window spans the index ranges, and the index origin is half a cell before the first centers."""
    assert GRID.shape == (6, 8)
    assert GRID.window == DomainWindow(2751, 2757, 706, 714)
    assert GRID.window.shape == GRID.shape
    assert GRID.index_origin == (-124.116902 - 0.008332999999993262 / 2, 42.9241495 - 0.008333000000000368 / 2)
    assert GRID.crs == "EPSG:4326"


def test_kernel_properties_count_cells_and_placements() -> None:
    """Kernel shapes, homes, cell counts, and placement counts follow from the arrays."""
    geometry = _geometry()
    binary, fraction = geometry.binary, geometry.fraction
    assert (binary.shape, binary.home, binary.cell_count) == ((2, 3), (2, 2), 4)
    assert (binary.n_valid_full, binary.n_valid_stride4) == (int(BINARY_FULL.sum()), int(BINARY_S4.sum())) == (25, 3)
    assert (fraction.shape, fraction.home, fraction.n_valid_full, fraction.weight_sum) == ((3, 3), (1, 2), 19, 4.625)


def test_parts_hold_read_only_copies_and_python_numbers() -> None:
    """Constructors copy arrays read-only and store NumPy scalars as Python numbers."""
    mask = BINARY_MASK.copy()
    kernel = BinaryKernel(mask, np.int64(2), np.intp(2), BINARY_FULL, BINARY_S4)
    mask[0, 0] = False
    assert kernel.mask[0, 0] and not kernel.mask.flags.writeable and type(kernel.row0) is int
    grid = GeometryGrid(np.int64(1), np.int32(2), np.int64(3), np.int64(4), np.float64(1.5), np.float32(2.5), 0.25, 0.5)
    assert all(type(value) is int for value in (grid.lat_index0, grid.lon_index0, grid.rows, grid.columns))
    assert all(type(value) is float for value in (grid.lat_first, grid.lon_first, grid.resolution_x, grid.resolution_y))
    geometry = _geometry(watershed_centroid=[np.float64(-121.5), 47])
    assert geometry.watershed_centroid == (-121.5, 47.0) and type(geometry.watershed_centroid[1]) is float
    assert all(not array.flags.writeable and array.flags.c_contiguous for array in _arrays(geometry).values())
    assert json.loads(json.dumps(geometry.document())) == geometry.document()


def test_source_file_from_path_records_the_name_and_digest(tmp_path: Path) -> None:
    """A source file is described by its final path component and the SHA-256 of its bytes."""
    path = tmp_path / "watershed-boundary.geojson"
    path.write_bytes(b'{"type": "FeatureCollection", "features": []}\n')
    source = SourceFile.from_path(str(path))
    assert source == SourceFile("watershed-boundary.geojson", hashlib.sha256(path.read_bytes()).hexdigest())
    assert SourceFile.from_path(path) == source
    with pytest.raises(FileNotFoundError):
        SourceFile.from_path(tmp_path / "missing.geojson")


def test_geometry_name_strips_the_suffix() -> None:
    """The geometry name is the directory name without .geometry; other names raise ValueError."""
    assert geometry_name("C:/x/duwamish.geometry") == "duwamish"
    assert geometry_name(Path("work") / "kanawha.geometry") == "kanawha"
    for path in ("C:/x/duwamish", "C:/x/duwamish.geometry.json", ".geometry", "duwamish.GEOMETRY"):
        with pytest.raises(ValueError):
            geometry_name(path)


def test_geometry_grid_latitudes_step_from_the_first_row_by_the_resolution() -> None:
    grid = GeometryGrid(3, 5, 4, 2, 30.0, -100.0, 0.25, 0.125)
    assert grid.latitudes.tolist() == [30.0, 30.125, 30.25, 30.375]
    assert grid.latitudes.dtype == np.float64
