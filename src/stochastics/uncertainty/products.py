"""Portable rainfall result arrays and provenance, with no native runtime on reload.

The bundle retains raw failed rows and nonfinite values. It performs no rainfall
calculation or qualification. Native handles named ``native`` are omitted with
their paths recorded; all other unsupported objects are refused. Arrays use the
NumPy format without pickle, and every stored payload has an integrity digest.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

__all__ = ["save_rainfall_product", "load_rainfall_product"]

# Stable file-format identifier (contracts Section 0.1).
_FORMAT = "stochastics-rainfall-product-v1"


def _json_bytes(value):
    """Encode an unambiguous finite JSON envelope for hashing and storage."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _digest(data):
    """Return the SHA-256 digest of the exact stored bytes."""
    return hashlib.sha256(data).hexdigest()


def _write_entry(archive, name, payload):
    """Use fixed archive timestamps so an unchanged product exports identically."""
    entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    entry.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(entry, payload)


def _pack(value, arrays, omitted, location):
    """Encode a result tree with explicit array and container tags."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError(f"object arrays are unsupported at {location}")
        name = f"arrays/{len(arrays)}.npy"
        stream = io.BytesIO()
        np.save(stream, value, allow_pickle=False)
        payload = stream.getvalue()
        arrays[name] = payload
        return {"kind": "array", "name": name, "sha256": _digest(payload)}
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"unsupported nonstring key at {location}")
            if key == "native":
                omitted.append(f"{location}.native")
            else:
                items.append([key, _pack(item, arrays, omitted, f"{location}.{key}")])
        return {"kind": "dict", "items": items}
    if isinstance(value, (list, tuple)):
        return {"kind": "list", "items": [_pack(item, arrays, omitted, f"{location}[{i}]")
                                           for i, item in enumerate(value)]}
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"kind": "float", "value": str(value)}
    raise TypeError(f"unsupported object at {location}: {type(value).__name__}")


def _unpack(value, archive, used):
    """Verify and restore one tree node without evaluating code or extracting files."""
    if not isinstance(value, dict):
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise ValueError("Invalid rainfall product node")
    kind = value.get("kind")
    if kind == "dict":
        items = value["items"]
        if any(not isinstance(key, str) or key == "native" for key, _ in items):
            raise ValueError("Invalid dictionary key")
        if len({key for key, _ in items}) != len(items):
            raise ValueError("Duplicate dictionary keys")
        return {key: _unpack(item, archive, used) for key, item in items}
    if kind == "list":
        return [_unpack(item, archive, used) for item in value["items"]]
    if kind == "float" and value["value"] in ("nan", "inf", "-inf"):
        return float(value["value"])
    if kind == "array":
        name = value["name"]
        if name in used or not name.startswith("arrays/") or not name.endswith(".npy"):
            raise ValueError("Invalid or duplicate array reference")
        payload = archive.read(name)
        if _digest(payload) != value["sha256"]:
            raise ValueError(f"Array digest mismatch: {name}")
        result = np.load(io.BytesIO(payload), allow_pickle=False)
        if not isinstance(result, np.ndarray) or result.dtype.hasobject:
            raise ValueError("Invalid array payload")
        result.setflags(write=False)
        used.add(name)
        return result
    raise ValueError("Invalid rainfall product node kind")


def save_rainfall_product(product, path):
    """Save result arrays, failure states and metadata as one immutable bundle.

    Parameters
    ----------
    product : dict
        Native facade result with arrays and Python scalar/container metadata.
        Handles under the reserved key native are omitted and recorded. No
        other field is discarded; unsupported types and object arrays fail.
    path : str or pathlib.Path
        New output file in an existing directory. Existing files are refused.

    Returns
    -------
    dict
        Absolute path, full-file SHA-256, format version, array count and the
        paths of omitted native handles. The digest verifies later transport.

    Notes
    -----
    The file is published atomically on the same filesystem without overwriting
    an existing product. Qualification labels are preserved, never inferred.
    """
    if not isinstance(product, dict):
        raise TypeError("product must be a dictionary")
    destination = Path(path).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    arrays, omitted = {}, []
    payload = _pack(product, arrays, omitted, "$")
    manifest = {"format": _FORMAT, "payload": payload,
                "payload_sha256": _digest(_json_bytes(payload)), "omitted_native_handles": omitted}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".rainfall-", delete=False) as stream:
            temporary = Path(stream.name)
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                _write_entry(archive, "manifest.json", _json_bytes(manifest))
                for name, data in arrays.items():
                    _write_entry(archive, name, data)
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"path": str(destination), "sha256": digest, "format": _FORMAT,
            "array_count": len(arrays), "omitted_native_handles": omitted}


def load_rainfall_product(path, *, expected_sha256=None):
    """Reload a verified rainfall product without starting the .NET runtime.

    Parameters
    ----------
    path : str or pathlib.Path
        Product bundle written by save_rainfall_product.
    expected_sha256 : str or None, default None
        Optional full-file digest supplied by the export receipt. Internal
        array and metadata digests are always checked.

    Returns
    -------
    dict
        Original arrays, scalars and metadata with read-only NumPy arrays.
        Native runtime handles are absent; unavailable values remain present.

    Notes
    -----
    Integrity checks do not authenticate the author or establish scientific
    validity. No serialized Python object is executed or unpickled.
    """
    with Path(path).open("rb") as stream:
        if expected_sha256 is not None:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
                raise ValueError("Product file digest mismatch")
            stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive entries")
            manifest = json.loads(archive.read("manifest.json"))
            if manifest.get("format") != _FORMAT:
                raise ValueError("Unsupported rainfall product format")
            payload = manifest["payload"]
            if _digest(_json_bytes(payload)) != manifest["payload_sha256"]:
                raise ValueError("Product payload digest mismatch")
            used = set()
            product = _unpack(payload, archive, used)
            if used | {"manifest.json"} != set(names) or not isinstance(product, dict):
                raise ValueError("Unexpected product entries or root type")
            return product
