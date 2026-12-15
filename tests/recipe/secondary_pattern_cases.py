"""Recipes without secondary pattern summaries, and the fingerprints they had before the member existed.

``recipe-identities-without-secondary-patterns.json`` (in ``data/``) was recorded by ``record_identities`` from
the recipe code as it stood before recipes could carry secondary pattern summaries: per platform, every recipe
below written to a directory, with its recipe fingerprint, the SHA-256 of ``recipe.json`` and of every file, the
content SHA-256 of every member, and the directory listing. The test of the member regenerates the same recipes
and compares, so a recipe that carries no secondary pattern summaries is proven unchanged by the member. The three
``sst-*`` cases, on the synthetic parametric catalog, were added later; they pin the storm-transposition streams of
the uniform, enumerated-depth and parent-strata designs across platforms.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow
import recipe_fixtures as fx
from secondary_world import TICKS_PER_DAY, hydrograph_patterns, primary_recipe

from stochastics.chains import ChainRecord
from stochastics.recipe import ForcingUnitTable, GridDeclaration, Recipe
from stochastics.recipe.parquet import write_recipe

IDENTITY_FILE = Path(__file__).parent / "data" / "recipe-identities-without-secondary-patterns.json"
"""The identities recorded before the secondary pattern member existed."""

_TOKEN_B = "b" * 64 + "#0"
_TOKEN_C = "c" * 64 + "#1"
_ORIGIN = 630822816000000000  # 2000-01-01


def _rainfall_point() -> Recipe:
    """A Mode 2 point-estimate rainfall-frequency recipe from the generator."""
    from pynumerics.distributions import Uniform

    from stochastics.frequency.curve import FrequencyCurve
    from stochastics.patterns import PreparedStormPatterns
    from stochastics.recipe.rainfall import generate_rainfall_frequency
    from stochastics.sampling.stratify import MagnitudeStratification

    grid = GridDeclaration(1.0, 4, 2.0)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    prepared = PreparedStormPatterns(grid, units, [[[0.0, 1.0, 1.0, 0.0]]], pattern_keys=["pulse"], weights=[1.0],
                                     eligible_months=[[True] * 12])
    return generate_rainfall_frequency(
        curve=FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 2.0),
        magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint"), grid=grid, patterns=prepared.summary,
        units=units, events_per_bin=2, master_seed=12345, seasonality=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])


def _sst(design: str, mode: str, realizations: int, unit_system: str) -> Callable[[], Recipe]:
    """Return a builder of a storm-transposition recipe on the synthetic parametric catalog.

    ``uniform`` is the uniform design, ``enumerated`` the enumerated-depth design with the catalog bootstrap, and
    ``parent`` the parametric design with parent strata (six uniform-in-probability bins).
    """
    def build() -> Recipe:
        from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels

        from stochastics.catalog.bootstrap import StormCatalogSource
        from stochastics.recipe.sst import generate_sst_fixed_quota
        from stochastics.sampling.parent import RainfallParentDefinition
        from stochastics.sampling.stratify import MagnitudeStratification
        from stochastics.transposition.designs import (
            EnumeratedDepthDesign,
            ParametricTranspositionDesign,
            UniformTranspositionDesign,
        )

        kernels = parametric_kernels()
        knowledge = None
        if design == "uniform":
            chosen = UniformTranspositionDesign(3)
        elif design == "enumerated":
            chosen = EnumeratedDepthDesign(3, 0.1, 0.05)
            knowledge = StormCatalogSource(sorted({storm.storm_date.year for storm in kernels.catalog.storms}))
        else:
            parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
            magnitude = MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform",
                                                rule="uniform_in_probability")
            chosen = ParametricTranspositionDesign(parent, "mm", (0.5, 0.9, 1.0), magnitude=magnitude,
                                                   pattern_pairing="rank-band")
        grid = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system=unit_system)
        return generate_sst_fixed_quota(chosen, kernels.catalog, kernels, grid=grid, events_per_stratum=4,
                                        master_seed=20261022, mode=mode, realizations=realizations,
                                        catalog_uncertainty=knowledge)
    return build


def volume_primary(mode: str = "PointEstimate", realizations: int = 1) -> Recipe:
    """A hand-built volume-frequency primary recipe (the secondary-source tests' world)."""
    rng = np.random.default_rng(7)
    p = rng.random((realizations, 24))
    months = 1 + (np.arange(realizations * 24) * 5) % 12
    eligible = np.ones((4, 12), dtype=bool)
    eligible[1:, :6] = False
    patterns = hydrograph_patterns(np.arange(1, 5, dtype=float), eligible, 100.0 + 50.0 * np.arange(4), np.zeros(4))
    return primary_recipe(probabilities=p, months=months, skipped=p < 0.1, mode=mode,
                          grid=GridDeclaration(24.0, 10, 48.0), patterns=patterns, master_seed=4242)


def shared_record() -> ChainRecord:
    """Four daily years of two gamma features."""
    values = np.random.default_rng(3).gamma(0.6, 3.0, (4 * 365, 2))
    calendar = _ORIGIN + np.arange(values.shape[0], dtype=np.int64) * TICKS_PER_DAY
    return ChainRecord(calendar, 24.0, features=values, record_id="tributaries")


def _seasonal(mode: str, realizations: int, secondary_mode: str) -> Callable[[], Recipe]:
    """Return a builder of a primary recipe with seasonal secondaries only (no secondary pattern summaries)."""
    def build() -> Recipe:
        from stochastics.recipe.secondaries import SeasonalSecondary, add_secondaries

        variant = None if mode == "PointEstimate" else 365
        shared = shared_record()
        secondaries = [SeasonalSecondary(_TOKEN_B, "knn", shared, variant_block_steps=variant),
                       SeasonalSecondary(_TOKEN_C, "knn", shared, variant_block_steps=variant)]
        return add_secondaries(volume_primary(mode, realizations), secondaries, mode=secondary_mode)
    return build


CASES: dict[str, Callable[[], Recipe]] = {
    "fixture-mode2": fx.mode2_recipe,
    "fixture-full-uncertainty": fx.full_uncertainty_recipe,
    "rainfall-point": _rainfall_point,
    "sst-uniform-point": _sst("uniform", "PointEstimate", 1, "USCustomary"),
    "sst-enumerated-full": _sst("enumerated", "FullUncertainty", 3, "USCustomary"),
    "sst-parent-full": _sst("parent", "FullUncertainty", 3, "Metric"),
    "volume-primary": volume_primary,
    "volume-seasonal-default-full": _seasonal("FullUncertainty", 3, "default"),
}
"""Every recipe whose identity is pinned, by name."""


def identity(recipe: Recipe, folder: Path) -> dict[str, Any]:
    """Write a recipe and return its identity: fingerprints, file and content hashes and the listing.

    Parameters
    ----------
    recipe : Recipe
        The recipe.
    folder : pathlib.Path
        A new directory to write it into.

    Returns
    -------
    dict
        ``recipe_fingerprint``, ``manifest_sha256``, ``files`` (name to byte SHA-256) and ``content`` (member or
        chunk file name to content SHA-256).
    """
    manifest = write_recipe(folder, recipe)
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.iterdir())}
    content = {record.file: record.content_sha256 for record in manifest.chunks}
    content.update({record.file: record.content_sha256 for record in manifest.members.values()})
    return {"recipe_fingerprint": recipe.fingerprint, "manifest_sha256": files["recipe.json"], "files": files,
            "content": dict(sorted(content.items()))}


def platform_key() -> str:
    """Return the platform key of the identity file (``win32`` or ``linux``)."""
    return "win32" if sys.platform == "win32" else "linux"


def record_identities() -> dict[str, Any]:
    """Return this platform's identities of every case (used once, before the member existed).

    Returns
    -------
    dict
        ``pyarrow`` (the writer's version) and ``cases`` (name to identity).
    """
    with tempfile.TemporaryDirectory() as directory:
        cases = {name: identity(build(), Path(directory) / name) for name, build in CASES.items()}
    return {"pyarrow": pyarrow.__version__, "cases": cases}


if __name__ == "__main__":
    print(json.dumps({platform_key(): record_identities()}, indent=1, sort_keys=True))
