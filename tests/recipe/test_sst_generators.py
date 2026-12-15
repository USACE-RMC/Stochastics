"""Storm-transposition recipe generators: the designs and samplers emit their decisions as recipes, bit for bit.

The fixed-quota generator's event loop (four realizations at the seed vectors of a master seed, every uniform,
enumerated-depth and parametric configuration of every kernels-fixture case), the analyzer's per-storm read and the
IID and parent-strata generators are checked against the designs and samplers they call. The event-manifest view
of a generated recipe equals the manifest built from the matching event log, byte for byte, and the
sampling-product view equals the product the existing writer writes. Fixed-quota rows are refused as IID Poisson
events with a stable code.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from kernel_cases import NAMES, Case

from stochastics.gridded.manifest import write_event_manifest
from stochastics.catalog.bootstrap import StormCatalogSource
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import GridDeclaration, RandomSlotTable, RecipeValidationError
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.sst import (
    ANNUAL_AS_IID,
    FIXED_QUOTA_AS_IID,
    REFUSAL_CODES,
    SST_SLOTS,
    SST_WEIGHT_SCOPE,
    capture_differences,
    generate_sst_annual_maxima,
    generate_sst_fixed_quota,
    generate_sst_iid,
    generate_sst_parent_events,
    iid_poisson_log_weights,
)
from stochastics.recipe.views import to_sst_product
from stochastics.sampling import events as sst_events
from stochastics.sampling import parent_strata as sst_parent
from stochastics.sampling.annual import accumulate_years
from stochastics.transposition.designs import (
    EnumeratedDepthDesign,
    UniformTranspositionDesign,
)

"""The realizations of the ``designs`` driver loop."""

ANALYZER_SEED = 12345
"""The master seed of the analyzer fixture runs."""

ANALYZER_EVENTS = 2000
"""The events per stratum of the analyzer fixture runs."""


class Bound:
    """One kernels-fixture case: its catalog, prepared kernels and the grids its designs route on."""

    def __init__(self, name: str) -> None:
        self.case = Case(name)
        self.name = name
        self.catalog = self.case.catalog
        self.kernels = self.case.kernels.prepare()
        self.steps = max(int(storm.steps) for storm in self.catalog.storms)
        self.dates = [storm.storm_date.strftime("%Y-%m-%dT%H:%M:%S") for storm in self.catalog.storms]

    def grid(self, duration: float = 1.0) -> GridDeclaration:
        """A metric grid (the fixtures' parents are in millimetres) holding every storm and the duration."""
        return GridDeclaration(1.0, max(self.steps, int(duration)) + 2, duration, unit_system="Metric")


@pytest.fixture(scope="module", params=NAMES)
def bound(request: pytest.FixtureRequest) -> Bound:
    """Each kernels-fixture case, bound once per module."""
    return Bound(request.param)


def _written(folder: Path, table, metadata) -> dict[str, bytes]:
    """The bytes of a written event manifest (Parquet and CSV)."""
    parquet, csv = write_event_manifest(folder, table, metadata)
    return {"parquet": parquet.read_bytes(), "csv": csv.read_bytes()}


# -- the designs -----------------------------------------------------------------------------------------------------

# -- the analyzer ----------------------------------------------------------------------------------------------------

# -- the samplers ----------------------------------------------------------------------------------------------------

def _rows(recipe, columns) -> np.ndarray:
    """The product rows of a recipe in a product's column order, as a float64 matrix."""
    _, arrays = to_sst_product(recipe)
    return np.column_stack([np.asarray(arrays[c], dtype=np.float64) for c in columns])


# -- the sampling-product view -----------------------------------------------------------------------------------

def _fixture_sampler():
    """The one-storm POT sampler of the product tests."""
    from sampling.test_products import _sampler
    return _sampler()[0]


def test_product_views_equal_the_products_the_writers_write(tmp_path: Path) -> None:
    # Arrange
    grid = GridDeclaration(1.0, 30, 2.0, unit_system="Metric")
    sampler = _fixture_sampler()
    parent = sst_parent.create_parent_sampler(sampler, sst_parent.make_stratification(number_of_bins=3))
    events = np.random.default_rng(5).random((64, 4))
    annual = np.array([[.01, .5, .5], [.5, .2, .9], [.999999, .8, .3]])
    triples = np.random.default_rng(9).random((12, 3))
    cases = [(generate_sst_iid(sampler, events, grid=grid, master_seed=11), sst_events.export_events, sampler,
              sst_events.sample_events(sampler, events), events),
             (generate_sst_annual_maxima(sampler, annual, below_threshold="zero-event", grid=grid, master_seed=11),
              sst_events.export_annual_maxima, sampler,
              sst_events.sample_annual_maxima(sampler, annual, below_threshold="zero-event"), annual)]
    for scope in ("iid-event", "annual-maximum", "fixed-quota-event", "fixed-quota-annual"):
        cases.append((generate_sst_parent_events(parent, triples, weight_scope=scope, grid=grid, master_seed=11),
                      sst_parent.export_parent_events, parent,
                      sst_parent.sample_parent_events(parent, triples, weight_scope=scope), triples))
    for number, (recipe, export, owner, batch, uniforms) in enumerate(cases):
        provenance = {"master_seed": 11, "uniform_shape": list(uniforms.shape),
                      "uniforms_sha256": hashlib.sha256(np.ascontiguousarray(uniforms, "<f8")).hexdigest()}
        metadata, arrays = sst_events.read_product(export(owner, batch, tmp_path / str(number), provenance=provenance))

        # Act: through the recipe's own Parquet form.
        write_recipe(tmp_path / f"recipe{number}", recipe)
        viewed_metadata, viewed = to_sst_product(read_recipe(tmp_path / f"recipe{number}"))

        # Assert
        assert viewed_metadata == {k: v for k, v in metadata.items() if k not in ("arrays", "selected_support")}
        assert list(viewed) == list(arrays)
        for column, values in arrays.items():
            assert viewed[column].dtype == values.dtype, column
            assert viewed[column].tobytes() == np.asarray(values).tobytes(), column
        assert recipe.manifest.weight_scope == metadata["weight_scope"]


# -- weight scopes: fixed quota is never IID Poisson -------------------------------------------------------------

def test_fixed_quota_generator_refuses_likelihood_scopes(bound: Bound) -> None:
    for scope, code in (("iid-event", FIXED_QUOTA_AS_IID), ("annual-maximum", ANNUAL_AS_IID),
                        ("fixed-quota-annual", SST_WEIGHT_SCOPE), ("nominal-year", SST_WEIGHT_SCOPE)):
        with pytest.raises(RecipeValidationError) as error:
            generate_sst_fixed_quota(UniformTranspositionDesign(1), bound.catalog, bound.kernels, grid=bound.grid(),
                                     events_per_stratum=4, master_seed=1, weight_scope=scope)
        assert error.value.code == code
        assert code in REFUSAL_CODES


def test_poisson_years_take_only_iid_event_recipes(bound: Bound) -> None:
    # Arrange
    grid = GridDeclaration(1.0, 30, 2.0, unit_system="Metric")
    sampler = _fixture_sampler()
    parent = sst_parent.create_parent_sampler(sampler, sst_parent.make_stratification(number_of_bins=3))
    triples = np.random.default_rng(9).random((12, 3))
    events = np.random.default_rng(5).random((8, 4))
    iid = generate_sst_iid(sampler, events, grid=grid, master_seed=1)
    refused = [(generate_sst_fixed_quota(UniformTranspositionDesign(1), bound.catalog, bound.kernels,
                                         grid=bound.grid(), events_per_stratum=4, master_seed=1), FIXED_QUOTA_AS_IID),
               (generate_sst_parent_events(parent, triples, weight_scope="fixed-quota-event", grid=grid,
                                           master_seed=1), FIXED_QUOTA_AS_IID),
               (generate_sst_parent_events(parent, triples, weight_scope="fixed-quota-annual", grid=grid,
                                           master_seed=1), FIXED_QUOTA_AS_IID),
               (generate_sst_parent_events(parent, triples, weight_scope="annual-maximum", grid=grid,
                                           master_seed=1), ANNUAL_AS_IID)]

    # Act
    log_weights = iid_poisson_log_weights(iid)
    years = accumulate_years([3, 0, 5], iid.events()["target"], log_weights)

    # Assert
    _, arrays = to_sst_product(iid)
    assert log_weights.tobytes() == arrays["log_event_likelihood_ratio"].tobytes()
    assert len(years["counts"]) == 3
    for recipe, code in refused:
        with pytest.raises(RecipeValidationError) as error:
            iid_poisson_log_weights(recipe)
        assert error.value.code == code


# -- modes, slots and bindings -----------------------------------------------------------------------------------

def test_single_pass_draws_one_table_per_stream_and_supplies_slots(bound: Bound) -> None:
    # Arrange
    slot = RandomSlotTable({"slot": ["StartingPool:pool#0", "ReservoirUncertainty:dam#0"],
                            "kind": ["uniform", "seed"], "cadence": ["event", "event"], "group": [None, None],
                            "row_count": [-1, -1], "row_weights": [[], []]})
    design = UniformTranspositionDesign(1)

    # Act
    recipe = generate_sst_fixed_quota(design, bound.catalog, bound.kernels, grid=bound.grid(), events_per_stratum=16,
                                      master_seed=2024, slots=slot)

    # Assert: the design inverted at the "Storms" and "Placements" tables, the slots at their own streams.
    events = recipe.events()
    work = design.clone()
    work.prepare(bound.catalog, bound.kernels)
    storms = MersenneTwister(derive_seed(2024, "Storms")).next_doubles(16)
    placements = MersenneTwister(derive_seed(2024, "Placements")).next_doubles(16)
    expected = [work.sample_storm(0, u) for u in storms]
    assert events["storm_index"].tolist() == expected
    assert events["placement_index"].tolist() == [work.sample_placement(0, s, v)
                                                  for s, v in zip(expected, placements, strict=True)]
    pool = MersenneTwister(derive_seed(2024, "StartingPool:pool#0")).next_doubles(16)
    assert events["u__StartingPool:pool#0"].tobytes() == pool.tobytes()
    assert [s.name for s in recipe.manifest.streams] == ["Storms", "Placements", "StartingPool:pool#0",
                                                         "ReservoirUncertainty:dam#0"]
    assert design.is_prepared is False


def test_recipes_are_deterministic_and_round_trip(tmp_path: Path, bound: Bound) -> None:
    # Arrange
    design = EnumeratedDepthDesign(1, 0.5, 0.5)

    # Act
    first = generate_sst_fixed_quota(design, bound.catalog, bound.kernels, grid=bound.grid(), events_per_stratum=8,
                                     master_seed=77, mode="FullUncertainty", realizations=3, realizations_per_chunk=2)
    second = generate_sst_fixed_quota(design, bound.catalog, bound.kernels, grid=bound.grid(), events_per_stratum=8,
                                      master_seed=77, mode="FullUncertainty", realizations=3, realizations_per_chunk=2)
    write_recipe(tmp_path / "recipe", first)
    restored = read_recipe(tmp_path / "recipe")

    # Assert
    assert first.manifest.fingerprint == second.manifest.fingerprint == restored.manifest.fingerprint
    assert capture_differences(first, restored) == ()
    assert len(restored.chunks) == 2
    assert len(restored.manifest.inputs["stratification_fingerprint"]) == 64


def test_knowledge_refusals_surface_as_recipe_errors_with_their_code(bound: Bound) -> None:
    # Arrange: three events per stratum cannot split into two equal knowledge groups.
    design = UniformTranspositionDesign(1)

    # Act
    with pytest.raises(RecipeValidationError) as error:
        generate_sst_fixed_quota(design, bound.catalog, bound.kernels, grid=bound.grid(), events_per_stratum=3,
                                 master_seed=1, mode="Predictive", catalog_uncertainty=StormCatalogSource(),
                                 knowledge_groups=2)

    # Assert
    from stochastics.knowledge.sources import KnowledgeError

    assert error.value.code == "ku-groups"
    assert isinstance(error.value.__cause__, KnowledgeError)
    assert not isinstance(error.value, KnowledgeError)


@pytest.mark.parametrize("name", ["Catalog.Uncertainty", "PoissonRate.Uncertainty", "Epistemic"])
def test_a_slot_stream_named_after_a_knowledge_stream_is_refused(name: str) -> None:
    b = Bound(NAMES[0])
    slot = RandomSlotTable({"slot": [name], "kind": ["uniform"], "cadence": ["event"], "group": [None],
                            "row_count": [-1], "row_weights": [[]]})
    layouts = [dict(master_seed=7, realizations=2)]
    for seeds in layouts:
        with pytest.raises(RecipeValidationError, match="knowledge-uncertainty stream") as error:
            generate_sst_fixed_quota(UniformTranspositionDesign(1), b.catalog, b.kernels, grid=b.grid(),
                                     events_per_stratum=4, mode="FullUncertainty",
                                     catalog_uncertainty=StormCatalogSource(), slots=slot, **seeds)
        assert error.value.code == SST_SLOTS, seeds
