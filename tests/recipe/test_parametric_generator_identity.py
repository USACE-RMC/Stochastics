"""The parametric storm-transposition generators keep their recipes bit for bit.

``generate_sst_fixed_quota`` and ``generate_sst_poisson_years`` over a ``ParametricTranspositionDesign`` are pinned
across pattern pairings (kNN and rank-band), scaling modes (entire pattern and peak-duration window), with and
without parent strata, a site tilt, a pattern-depth exponent, a parent-bin proposal and the empirical below-threshold
events. Each case's manifest fingerprint, event-table and strata-table SHA-256 are recorded in
``data/parametric-generator-identities.json``, measured on Windows (the parent quantiles are transcendental). On
every platform each row's basin-average depth equals the design's scalar ``evaluate_basin_depth`` of that row, bit
for bit.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
IDENTITIES = Path(__file__).parent / "data" / "parametric-generator-identities.json"


def _annual() -> RainfallParentDefinition:
    return RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")


def _pot(kernels) -> RainfallParentDefinition:
    rate = float(kernels.catalog.operative_arrival_rate)
    return RainfallParentDefinition.pot_gpd(1.0, 0.7, 0.05, rate, CRITICAL_DURATION_HOURS, "mm")


def _magnitude() -> MagnitudeStratification:
    return MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform",
                                   rule="uniform_in_probability")


def _design(kernels, *, parent: str = "annual", pairing: str = "knn", scaling: str = "entire_pattern",
            magnitude: bool = True, **options) -> ParametricTranspositionDesign:
    definition = _annual() if parent == "annual" else _pot(kernels)
    return ParametricTranspositionDesign(definition, "mm", (0.5, 0.9, 1.0), scaling_mode=scaling,
                                         magnitude=_magnitude() if magnitude else None, pattern_pairing=pairing,
                                         pattern_neighbours=5, **options)


def _tilt(kernels) -> SiteMixture:
    from stochastics.transposition.depth_table import TranspositionDepthTable
    table = TranspositionDepthTable.create(kernels, CRITICAL_DURATION_HOURS, method="fft")
    share = (np.asarray(table.placement_indices, dtype=float) % 3.0 + 1.0) / 3.0
    return SiteMixture.build(table.nominal_probabilities, {"axis": share}, defensive=0.2, tops=(0.1, 0.3),
                             band_shares=(0.1, 0.4, 0.5))


def _fixed(kernels, design, scope: str = "fixed-quota-annual", below: str = "zero-event"):
    return generate_sst_fixed_quota(design, kernels.catalog, kernels, grid=GRID, events_per_stratum=40,
                                    master_seed=5, weight_scope=scope, below_threshold=below)


def _years(kernels, design, below: str = "zero-event", proposal=None, storm_rate=None):
    return generate_sst_poisson_years(design, kernels.catalog, kernels, grid=GRID, years=150, master_seed=7,
                                      below_threshold=below, proposal_probabilities=proposal, storm_rate=storm_rate)


def _cases() -> dict[str, Callable]:
    """Each case's recipe builder over the shared kernels."""
    return {
        "fixed-annual-knn": lambda k: _fixed(k, _design(k)),
        "fixed-annual-knn-window": lambda k: _fixed(k, _design(k, scaling="peak_duration_window")),
        "fixed-annual-knn-tilt": lambda k: _fixed(k, _design(k, pattern_tilt=_tilt(k))),
        "fixed-annual-rank-band": lambda k: _fixed(k, _design(k, pairing="rank-band")),
        "fixed-annual-rank-band-exponent": lambda k: _fixed(k, _design(k, pairing="rank-band",
                                                                       pattern_depth_exponent=1.0)),
        "fixed-event-knn": lambda k: _fixed(k, _design(k), scope="fixed-quota-event"),
        "fixed-event-rank-band-bands": lambda k: _fixed(k, _design(k, pairing="rank-band", magnitude=False),
                                                        scope="fixed-quota-event"),
        "fixed-event-rank-band-bands-window": lambda k: _fixed(
            k, _design(k, pairing="rank-band", magnitude=False, scaling="peak_duration_window"),
            scope="fixed-quota-event"),
        "fixed-annual-knn-empirical": lambda k: _fixed(k, _design(k), below="empirical"),
        "years-knn": lambda k: _years(k, _design(k)),
        "years-knn-window": lambda k: _years(k, _design(k, scaling="peak_duration_window")),
        "years-knn-tilt": lambda k: _years(k, _design(k, pattern_tilt=_tilt(k))),
        "years-knn-proposal": lambda k: _years(k, _design(k), proposal=[0.1, 0.1, 0.1, 0.2, 0.2, 0.3]),
        "years-knn-empirical": lambda k: _years(k, _design(k), below="empirical",
                                                storm_rate=3.0 * float(k.catalog.operative_arrival_rate)),
        "years-knn-no-strata": lambda k: _years(k, _design(k, magnitude=False)),
        "years-rank-band-no-strata-window": lambda k: _years(k, _design(k, pairing="rank-band", magnitude=False,
                                                                        scaling="peak_duration_window")),
        "years-pot-knn": lambda k: _years(k, _design(k, parent="pot")),
        "years-pot-knn-no-strata": lambda k: _years(k, _design(k, parent="pot", magnitude=False)),
    }


def identity(recipe) -> list[str]:
    """Return the manifest fingerprint and the event and strata tables' content SHA-256."""
    strata = recipe.strata.content_sha256 if recipe.strata is not None else ""
    return [recipe.manifest.fingerprint, recipe.events().content_sha256, strata]


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels (60 storms, two sub-basins)."""
    return parametric_kernels()


@pytest.fixture(scope="module")
def pinned() -> dict[str, list[str]]:
    """The recorded identities."""
    return json.loads(IDENTITIES.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", sorted(_cases()))
@pytest.mark.usefixtures("pinned_generator_version")
def test_a_parametric_recipe_keeps_its_identity(kernels, pinned, case: str) -> None:
    # Arrange / Act
    recipe = _cases()[case](kernels)
    # Assert
    if platform.system() == "Windows":
        assert identity(recipe) == pinned[case]


@pytest.mark.parametrize("case", ["fixed-annual-knn-window", "fixed-event-rank-band-bands-window",
                                  "years-knn-window", "years-rank-band-no-strata-window", "fixed-annual-knn-tilt",
                                  "years-knn-empirical"])
def test_each_rows_depth_is_the_scalar_evaluation_of_that_row(kernels, case: str) -> None:
    # Arrange
    recipe = _cases()[case](kernels)
    events = recipe.events()
    design = ParametricTranspositionDesign.from_dict(recipe.manifest.configuration["design"],
                                                     pattern_tilt=_tilt(kernels)
                                                     if "pattern_tilt" in recipe.manifest.configuration["design"]
                                                     else None)
    design.prepare(kernels.catalog, kernels)
    parent_rows = (np.asarray(events["stratum_id"]) >= 0) & (np.asarray(events["storm_index"]) >= 0)
    scratch = np.zeros(design.depth_scratch_length)
    # Act
    expected = [design.evaluate_basin_depth(kernels, int(s), int(p), float(m), scratch) for s, p, m in
                zip(np.asarray(events["storm_index"])[parent_rows], np.asarray(events["placement_index"])[parent_rows],
                    np.asarray(events["multiplier"])[parent_rows])]
    # Assert
    actual = np.asarray(events["basin_average_depth"])[parent_rows]
    np.testing.assert_array_equal(actual.view(np.uint64), np.asarray(expected, dtype=float).view(np.uint64))


if __name__ == "__main__":  # pragma: no cover - records the identities on the reference platform
    shared = parametric_kernels()
    recorded = {name: identity(build(shared)) for name, build in sorted(_cases().items())}
    IDENTITIES.write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")
