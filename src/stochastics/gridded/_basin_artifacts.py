"""Versioned, digest-checked basin products; JSON is the atomic completion marker."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from stochastics.gridded._files import canonical_json_bytes, sha256_file, write_atomically


def _plain(value):
    """Copy immutable mappings and tuples into canonical JSON container types."""
    if isinstance(value,Mapping):
        return {key:_plain(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [_plain(item) for item in value]
    return value


def digest(document):
    """Hash canonical metadata."""
    return hashlib.sha256(canonical_json_bytes(_plain(document))).hexdigest()


def write_product(path, kind, metadata, arrays):
    """Commit arrays followed by a self-checking metadata marker."""
    path = Path(path)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    data = buffer.getvalue()
    document = dict(_plain(metadata), contract="stochastics.forcing." + kind, version="1.0",
                    arrays_sha256=hashlib.sha256(data).hexdigest())
    document["fingerprint"] = digest(document)
    write_atomically(path.with_suffix(".npz"), data)
    write_atomically(path.with_suffix(".json"), canonical_json_bytes(document))
    return document["fingerprint"]


def read_product(path, kind):
    """Read a complete supported product, refusing damaged metadata or arrays."""
    path = Path(path)
    document = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    fingerprint = document.pop("fingerprint", None)
    if (document.get("contract") != "stochastics.forcing." + kind
            or str(document.get("version", "")).split(".")[0] != "1"
            or digest(document) != fingerprint):
        raise ValueError(f"Invalid {kind} checkpoint metadata: {path}")
    if sha256_file(path.with_suffix(".npz")) != document["arrays_sha256"]:
        raise ValueError(f"Invalid {kind} checkpoint array digest: {path}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    document["fingerprint"] = fingerprint
    return document, arrays
