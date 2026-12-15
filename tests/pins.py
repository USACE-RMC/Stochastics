"""Digest pins: product and record outputs proven byte-identical to the reference-backed implementation.

The outputs of each case were compared byte for byte with those of the reference-backed implementation and then
recorded as SHA-256 digests in a JSON file per group (each case's files, or the canonical text of its values), on
the export platform; the pin tests recompute the outputs and compare digests.

Floats under another C runtime round some library functions differently, so
the digests are compared on the export platform (Windows) only; elsewhere the pin tests run every writer and
check that each case writes the pinned set of files, which keeps the cases exercised in the Linux image. A case
marked portable (an output derived from its inputs alone, such as a refusal message) is compared everywhere. A
case marked PROJ-bound (a summary carrying PROJ-derived values: a boundary's projected area, the HUC-2 shares, the
areal-reduction factor fitted from the area and every depth it scales) is compared exactly only under the PROJ
build it was recorded with, ``RECORDING_PROJ``: another build projects the boundary an ulp apart (CPython 3.11's
last pyproj wheel bundles PROJ 9.5.1), so on the export platform under another build the case runs and then skips
its comparison with a visible reason. Set
``STOCHASTICS_WRITE_PINS=1`` to rewrite a pin file after a deliberate change of its outputs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ON_EXPORT_PLATFORM = sys.platform == "win32"
"""Windows, the platform the pins were recorded on."""

WRITING = os.environ.get("STOCHASTICS_WRITE_PINS") == "1"
"""Whether this run rewrites the pin files instead of comparing them."""

RECORDING_PROJ = "9.8.1"
"""The PROJ build (pyproj 3.8.0) the PROJ-bound pins were recorded with."""


def _proj_version() -> str | None:
    """Return the PROJ build pyproj binds, or None without pyproj."""
    try:
        import pyproj
    except ImportError:
        return None
    return pyproj.proj_version_str


PROJ_VERSION = _proj_version()
"""The PROJ build of this environment (None without pyproj)."""

ON_RECORDING_PROJ = PROJ_VERSION == RECORDING_PROJ
"""Whether this environment's PROJ build is the one the PROJ-bound pins were recorded with."""


def _plain(value: Any) -> Any:
    """Return a JSON-ready copy: arrays as nested lists, NumPy scalars as Python numbers, tuples as lists."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    return value


def canonical(value: Any) -> str:
    """Return the canonical JSON text of a value: sorted keys, shortest round-trip floats, NaN as a string."""
    return json.dumps(_plain(value), sort_keys=True, allow_nan=True)


def value_digest(value: Any) -> str:
    """Return the SHA-256 of a value's canonical text."""
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def directory_digests(folder: Path) -> dict[str, str]:
    """Return the SHA-256 of every file under a folder, keyed by its forward-slash relative path."""
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


class PinFile:
    """The digests of one group, compared with (or, when writing, recorded into) a JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.pins: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        self.found: dict[str, Any] = {}

    def check(self, name: str, digests: Any, *, portable: bool = False, detail: Any = None,
              proj_bound: bool = False) -> None:
        """Compare (or record) the digests of one case.

        Parameters
        ----------
        name : str
            The case's key in the pin file.
        digests : object
            A digest string or a mapping of names to digests.
        portable : bool, default False
            Whether the case's output depends on no floating-point library, so its digests are
            compared on every platform.
        detail : object, optional
            Shown with a mismatch (the canonical text of a small value, or the digests of a summary's
            parts), so a run on another machine says which part moved.
        proj_bound : bool, default False
            Whether the case's output carries PROJ-derived values, so its digests are compared exactly
            only under ``RECORDING_PROJ``; under another PROJ build the case skips its comparison with a
            visible reason after running.
        """
        self.found[name] = digests
        if WRITING:
            return
        if name not in self.pins:
            pytest.fail(f"{name} has no pin in {self.path.name}; record it with STOCHASTICS_WRITE_PINS=1")
        if proj_bound and not portable and ON_EXPORT_PLATFORM and not ON_RECORDING_PROJ:
            pytest.skip(f"{name}: its PROJ-derived values were recorded under PROJ {RECORDING_PROJ}; "
                        f"this environment runs PROJ {PROJ_VERSION}, so they compare exactly only under the recording build")
        if ON_EXPORT_PLATFORM or portable:
            assert digests == self.pins[name], name if detail is None else f"{name}: {canonical(detail)}"
        else:
            assert (set(digests) == set(self.pins[name])) if isinstance(digests, dict) else True, name

    def write(self) -> None:
        """Write the recorded digests (merged over the existing ones) when writing is on."""
        if WRITING and self.found:
            merged = {**self.pins, **self.found}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(merged, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def pin_file(path: Path) -> Any:
    """Return a module-scoped fixture function yielding the ``PinFile`` of ``path``, written at teardown.

    Parameters
    ----------
    path : pathlib.Path
        The group's pin file.

    Returns
    -------
    callable
        The fixture function.
    """
    @pytest.fixture(scope="module")
    def pins() -> Any:
        if WRITING and not ON_EXPORT_PLATFORM:
            pytest.skip("the pins are recorded on the export platform (Windows)")
        handle = PinFile(path)
        yield handle
        handle.write()

    return pins
