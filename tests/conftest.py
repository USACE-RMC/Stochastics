"""Shared pytest configuration: the committed input fixtures, exposed as session fixtures (``tests/inputs.py``)."""

from __future__ import annotations

import pytest
from inputs import load_catalog_fixtures, load_geometry_fixtures, load_kernels_fixtures


@pytest.fixture(scope="session")
def geometry_fixtures() -> dict:
    """The parsed ``fixtures/inputs/geometry.json``."""
    return load_geometry_fixtures()


@pytest.fixture(scope="session")
def catalog_fixtures() -> dict:
    """The parsed ``fixtures/inputs/catalogs/catalogs.json`` listing of the committed catalog blobs."""
    return load_catalog_fixtures()


@pytest.fixture(scope="session")
def kernels_fixtures() -> dict:
    """The parsed ``fixtures/inputs/kernels.json``."""
    return load_kernels_fixtures()
