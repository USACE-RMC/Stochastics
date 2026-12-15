"""Fixtures shared by the recipe tests."""

from __future__ import annotations

import importlib

import pytest

PINNED_GENERATOR_VERSION = "0.2.0"
"""The package version the recipe identity pins were recorded under.

A recipe's manifest records its generator's version, so every recipe fingerprint moves with a release. The pins hold
the recipes' decisions and content still across releases; the tests that check them generate under this version.
"""

_GENERATORS = ("chain_drivers", "rainfall", "single_quantile", "sst", "volume")
"""The recipe generator modules that write ``stochastics.__version__`` into a manifest."""


@pytest.fixture
def pinned_generator_version(monkeypatch: pytest.MonkeyPatch) -> str:
    """Generate recipes under the version their identity pins were recorded at."""
    for name in _GENERATORS:
        monkeypatch.setattr(importlib.import_module(f"stochastics.recipe.{name}"), "__version__",
                            PINNED_GENERATOR_VERSION)
    return PINNED_GENERATOR_VERSION
