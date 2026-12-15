"""Restoring a site mixture and its design from their recorded documents (``to_dict``), bit for bit.

``SiteMixture.from_dict`` rebuilds the mixture from its recorded parameters over the same nominal law and axes and
refuses a document whose identity the rebuild does not reproduce; ``SiteMixtureDesign.from_dict`` does the same over a
depth table and checks the table binding the document records.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from apply.test_temperature_apply import World

from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.importance import SiteMixtureDesign
from transposition.test_site_mixture_design import _sub_basin_depths

GRID = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world with three sub-basins."""
    return World()


@pytest.fixture(scope="module")
def table(world: World) -> TranspositionDepthTable:
    """The whole-block pair table of the world."""
    return TranspositionDepthTable.create(world.kernels, None)


@pytest.fixture(scope="module")
def axes(world: World, table: TranspositionDepthTable) -> dict[str, np.ndarray]:
    """The basin and sub-basin axes."""
    return {"basin": table.depths, **_sub_basin_depths(world, table)}


def _shares(names, *, first: float) -> dict[str, float]:
    """Shares over the sorted names: ``first`` to the first name, the rest shared equally."""
    ordered = sorted(names)
    rest = (1.0 - first) / (len(ordered) - 1)
    return {name: (first if i == 0 else rest) for i, name in enumerate(ordered)}


@pytest.fixture(scope="module")
def mixture(table: TranspositionDepthTable, axes: dict[str, np.ndarray]) -> SiteMixture:
    """A mixture with unequal shares and steep bands."""
    shares = _shares(axes, first=0.4)
    return SiteMixture.build(table.nominal_probabilities, axes, shares=shares, defensive=0.2, tops=(0.05, 0.2),
                             band_shares=(0.2, 0.4, 0.4))


# -- SiteMixture -------------------------------------------------------------------------------------------------------

def test_mixture_round_trips_through_json(table, axes, mixture):
    # Arrange
    document = json.loads(json.dumps(mixture.to_dict()))
    # Act
    restored = SiteMixture.from_dict(document, table.nominal_probabilities, axes)
    # Assert
    assert restored.fingerprint == mixture.fingerprint
    assert restored.to_dict() == mixture.to_dict()
    assert np.array_equal(restored.ratio, mixture.ratio)
    u = np.linspace(0.0, 0.999, 257)
    assert np.array_equal(restored.sample(u), mixture.sample(u))


@pytest.mark.parametrize("edit", [
    lambda d: d.__setitem__("defensive", 0.3),
    lambda d: d.__setitem__("tops", [0.05, 0.25]),
    lambda d: d.__setitem__("band_shares", [0.3, 0.3, 0.4]),
    lambda d: d.__setitem__("axes", _shares(d["axes"], first=0.6)),
    lambda d: d.__setitem__("fingerprint", "0" * 64),
])
def test_mixture_refuses_a_document_the_rebuild_does_not_reproduce(table, axes, mixture, edit):
    # Arrange
    document = copy.deepcopy(mixture.to_dict())
    edit(document)
    # Act / Assert
    with pytest.raises(ValueError, match="fingerprint"):
        SiteMixture.from_dict(document, table.nominal_probabilities, axes)


@pytest.mark.parametrize("edit, message", [
    (lambda d: d.__setitem__("type", "Other"), "type"),
    (lambda d: d.__setitem__("version", "stochastics.site-mixture.v0"), "version"),
    (lambda d: d.__setitem__("items", 3), "items"),
    (lambda d: d.pop("defensive"), "defensive"),
])
def test_mixture_refuses_a_malformed_document(table, axes, mixture, edit, message):
    # Arrange
    document = copy.deepcopy(mixture.to_dict())
    edit(document)
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        SiteMixture.from_dict(document, table.nominal_probabilities, axes)


def test_mixture_refuses_other_axes(table, axes, mixture):
    # Arrange
    last = sorted(axes)[-1]
    other = {**axes, last: axes[last] * 2.0 + 1.0}
    # Act / Assert
    with pytest.raises(ValueError, match="fingerprint"):
        SiteMixture.from_dict(mixture.to_dict(), table.nominal_probabilities, other)


def test_mixture_refuses_a_missing_axis(table, axes, mixture):
    # Arrange
    fewer = {k: v for k, v in axes.items() if k != "basin"}
    # Act / Assert
    with pytest.raises(ValueError, match="axes"):
        SiteMixture.from_dict(mixture.to_dict(), table.nominal_probabilities, fewer)


# -- SiteMixtureDesign -------------------------------------------------------------------------------------------------

def test_design_round_trips_and_generates_the_same_recipe(world, table, axes, mixture):
    # Arrange
    design = SiteMixtureDesign(mixture, table)
    document = json.loads(json.dumps(design.to_dict()))
    # Act
    restored = SiteMixtureDesign.from_dict(document, table, axes)
    # Assert
    assert restored.to_dict() == design.to_dict()
    first = generate_sst_fixed_quota(design, world.catalog, world.kernels, grid=GRID, events_per_stratum=64,
                                     master_seed=11)
    second = generate_sst_fixed_quota(restored, world.catalog, world.kernels, grid=GRID, events_per_stratum=64,
                                      master_seed=11)
    assert first.manifest.to_json_bytes() == second.manifest.to_json_bytes()
    for name in first.events().names:
        a, b = np.asarray(first.events()[name]), np.asarray(second.events()[name])
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), name


@pytest.mark.parametrize("key", ["depth_table_binding", "depth_table_metrics"])
def test_design_refuses_another_table_binding(table, axes, mixture, key):
    # Arrange
    document = SiteMixtureDesign(mixture, table).to_dict()
    document[key] = "0" * 64
    # Act / Assert
    with pytest.raises(ValueError, match="table"):
        SiteMixtureDesign.from_dict(document, table, axes)


def test_design_refuses_another_type(table, axes, mixture):
    # Arrange
    document = SiteMixtureDesign(mixture, table).to_dict()
    document["type"] = "UniformTranspositionDesign"
    # Act / Assert
    with pytest.raises(ValueError, match="SiteMixtureDesign"):
        SiteMixtureDesign.from_dict(document, table, axes)


def test_design_refuses_a_non_table(axes, mixture):
    # Act / Assert
    with pytest.raises(TypeError, match="TranspositionDepthTable"):
        SiteMixtureDesign.from_dict({"type": "SiteMixtureDesign"}, object(), axes)
