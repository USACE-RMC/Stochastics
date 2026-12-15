"""The committed input fixtures shared across test directories: geometry, catalog blobs and kernel cases."""

from __future__ import annotations

import json
from pathlib import Path

FIXTURES_ROOT = Path(__file__).resolve().parent / "fixtures" / "inputs"
"""The directory of the committed input fixtures and the scripts that make them."""

CATALOG_FIXTURES = FIXTURES_ROOT / "catalogs"
"""The directory of the committed catalog blobs."""


def load_geometry_fixtures() -> dict:
    """Return the parsed ``fixtures/inputs/geometry.json``."""
    return json.loads((FIXTURES_ROOT / "geometry.json").read_text(encoding="utf-8"))


def load_catalog_fixtures() -> dict:
    """Return the parsed ``fixtures/inputs/catalogs/catalogs.json`` listing of the committed catalog blobs."""
    return json.loads((CATALOG_FIXTURES / "catalogs.json").read_text(encoding="utf-8"))


def load_kernels_fixtures() -> dict:
    """Return the parsed ``fixtures/inputs/kernels.json``: the masks, durations and multipliers of the kernel cases."""
    return json.loads((FIXTURES_ROOT / "kernels.json").read_text(encoding="utf-8"))
