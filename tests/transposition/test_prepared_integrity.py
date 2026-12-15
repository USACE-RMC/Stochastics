"""Independent archive corruption checks for the public prepared-cache readers."""

import io
import json
import struct
import zipfile

import numpy as np
import pytest

from stochastics.geometry import valid_placements
from stochastics.transposition.prepared import load_prepared, read_prepared_manifest, save_prepared
from transposition.test_prepared import make_binding, make_kernels


def _npy(array):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def test_manifest_inspection_does_not_decode_payload_arrays(tmp_path):
    """Metadata inspection must remain possible without allocating/decoding payloads."""
    path = tmp_path / "cache.npz"
    expected = save_prepared(make_kernels(), path)
    with zipfile.ZipFile(path) as archive:
        manifest = archive.read("manifest.npy")
    payload = io.BytesIO()
    np.save(payload, np.array([None], dtype=object), allow_pickle=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.npy", manifest)
        archive.writestr("collapsed_values.npy", payload.getvalue())
    assert read_prepared_manifest(path) == expected
    catalog, watershed, domain, masks = make_binding()
    with pytest.raises(ValueError):
        load_prepared(path, catalog, watershed, valid_placements(watershed, domain), masks)


def test_zip64_directory_remains_readable(tmp_path):
    """Large-cache ZIP64 directory layout must work without a multi-gigabyte fixture."""
    path = tmp_path / "cache.npz"
    expected = save_prepared(make_kernels(), path)
    raw = path.read_bytes()
    position = raw.rfind(b"PK\x05\x06")
    end = list(struct.unpack("<4s4H2IH", raw[position:position + 22]))
    _, _, _, _, count, size, offset, _ = end
    zip64 = struct.pack("<4sQ2H2I4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, count, count, size, offset)
    locator = struct.pack("<4sIQI", b"PK\x06\x07", 0, position, 1)
    end[3] = end[4] = 0xffff
    end[5] = end[6] = 0xffffffff
    path.write_bytes(raw[:position] + zip64 + locator + struct.pack("<4s4H2IH", *end) + raw[position + 22:])
    with np.load(path, allow_pickle=False) as archive:
        assert "manifest" in archive.files
    assert read_prepared_manifest(path) == expected
    catalog, watershed, domain, masks = make_binding()
    restored, _ = load_prepared(path, catalog, watershed, valid_placements(watershed, domain), masks)
    np.testing.assert_array_equal(restored.collapsed_field(0), make_kernels().collapsed_field(0))


@pytest.mark.parametrize("duplicate", ["manifest.npy", "collapsed_values.npy"])
@pytest.mark.parametrize("alias", [False, True])
def test_duplicate_members_are_ambiguous_and_refused(tmp_path, duplicate, alias):
    path = tmp_path / "cache.npz"
    save_prepared(make_kernels(), path)
    with zipfile.ZipFile(path, "a") as archive:
        if alias:
            archive.writestr(duplicate.removesuffix(".npy"), archive.read(duplicate))
        else:
            with pytest.warns(UserWarning, match="Duplicate name"):
                archive.writestr(duplicate, archive.read(duplicate))
    catalog, watershed, domain, masks = make_binding()
    with pytest.raises(ValueError, match="duplicate"):
        load_prepared(path, catalog, watershed, valid_placements(watershed, domain), masks)
    with pytest.raises(ValueError, match="duplicate"):
        read_prepared_manifest(path)


@pytest.mark.parametrize("record", [None, [], "invalid", 4])
def test_malformed_array_records_raise_documented_value_error(tmp_path, record):
    path = tmp_path / "cache.npz"
    manifest = save_prepared(make_kernels(), path)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest["arrays"]["collapsed_values"] = record
    members["manifest.npy"] = _npy(np.frombuffer(json.dumps(manifest).encode(), dtype=np.uint8))
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    catalog, watershed, domain, masks = make_binding()
    with pytest.raises(ValueError, match="manifest record"):
        load_prepared(path, catalog, watershed, valid_placements(watershed, domain), masks)
