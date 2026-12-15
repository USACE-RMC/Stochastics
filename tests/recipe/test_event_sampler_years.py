"""Poisson synthetic years of the IID recipes.

``generate_sst_iid`` and ``generate_sst_parent_events`` (``iid-event`` scope) take ``years`` in place of ``events``:
the year counts come from their own streams (``IndependentEvents:YearCounts``, ``ParentEvents:YearCounts``) at the
sampler's operative arrival rate, the events are drawn exactly as ``events=counts.sum()`` draws them, and the recipe
adds ``year_id`` and ``counts.synthetic_years`` for the post-processor's ``PoissonEvents`` measure. These tests pin
the counts against the Numerics Poisson inverse CDF of the derived uniforms, the unchanged event draws, the
assembled curves and every refusal.
"""

from __future__ import annotations

import numpy as np
import pytest
from kernel_cases import NAMES
from pynumerics.distributions import Poisson
from recipe.test_sst_generators import Bound, _fixture_sampler

from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import PoissonEvents
from stochastics.postprocess.table import EventTable
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import EventStatus, RecipeValidationError
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.sst import (
    INDEPENDENT_EVENT_STREAMS,
    INDEPENDENT_YEAR_COUNT_STREAM,
    PARENT_EVENT_STREAMS,
    PARENT_YEAR_COUNT_STREAM,
    SST_SOURCES,
    generate_sst_iid,
    generate_sst_parent_events,
    poisson_year_counts,
)
from stochastics.responses import ResponseMetadata, ResponseStatus, ResponseTable, RoutedResponses
from stochastics.sampling import parent_strata as sst_parent
from stochastics.streams import resolve

LEVELS = np.linspace(0.0, 400.0, 41)
"""The level grid of the assembled curves."""

AEPS = [0.5, 0.2, 0.1]
"""The AEP grid of the assembled curves."""

TARGET = {"basin/depth": {"units": "mm", "harvest": "peak"}}
"""The one routed target of the toy responses."""


@pytest.fixture(scope="module")
def bound() -> Bound:
    """The first kernels-fixture case."""
    return Bound(NAMES[0])


def _same(left: object, right: object) -> bool:
    """Return whether two columns are equal, floats by their bits."""
    a, b = np.asarray(left), np.asarray(right)
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return a.shape == b.shape and a.astype(np.float64).tobytes() == b.astype(np.float64).tobytes()
    return a.shape == b.shape and bool(np.array_equal(a, b))


def _responses(recipe) -> RoutedResponses:
    """The routed response of a recipe's rows: the basin-average depth (or the target depth) as the outcome."""
    events = recipe.events()
    value = events["basin_average_depth"] if "basin_average_depth" in events.names else events["target"]
    routed = events["status"] == EventStatus.ROUTE
    columns = {"event_index": events["event_index"], "realization_id": events["realization_id"],
               "target_id": np.array(["basin/depth"] * events.rows, dtype=object),
               "value": np.where(routed, value, np.nan),
               "status": np.where(routed, ResponseStatus.ROUTED, ResponseStatus.NOT_ROUTED).astype(np.int8)}
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="test", model_identity="a" * 64,
                                targets=TARGET, generator="stochastics", generator_version="0.3.0")
    return RoutedResponses(metadata, ResponseTable(columns))


def _expected_counts(rate: float, years: int, seed: int) -> np.ndarray:
    """The year counts by hand: the Numerics Poisson inverse CDF of the stream's first ``years`` uniforms."""
    return np.asarray(Poisson(rate).inverse_cdf(MersenneTwister(seed).next_doubles(years)), dtype=np.float64).astype(np.int64)


def _parent(sampler: object) -> object:
    """A three-bin parent-strata sampler over the fixture's IID sampler."""
    return sst_parent.create_parent_sampler(sampler, sst_parent.make_stratification(number_of_bins=3))


# -- whole runs --------------------------------------------------------------------------------------------------

def test_poisson_years_add_year_ids_and_keep_every_event_draw(bound: Bound) -> None:
    # Arrange
    sampler, grid = _fixture_sampler(), bound.grid(2.0)
    counts = _expected_counts(sampler.arrival_rate, 25, derive_seed(17, INDEPENDENT_YEAR_COUNT_STREAM))

    # Act
    recipe = generate_sst_iid(sampler, grid=grid, master_seed=17, years=25)
    plain = generate_sst_iid(sampler, grid=grid, master_seed=17, events=int(counts.sum()))

    # Assert: the counts are the stream's Poisson inverse CDF; the event draws are those of events=sum.
    assert np.array_equal(poisson_year_counts(sampler, 25, master_seed=17), counts)
    a, b = recipe.events(), plain.events()
    assert all(_same(a[k], b[k]) for k in b.columns if k != "year_id")
    assert np.array_equal(a["year_id"], np.repeat(np.arange(25), counts))
    assert np.array_equal(b["year_id"], np.full(b.rows, -1))
    assert recipe.manifest.counts.synthetic_years == 25 and plain.manifest.counts.synthetic_years is None
    names = [s.name for s in recipe.manifest.streams]
    assert names == list(INDEPENDENT_EVENT_STREAMS) + [INDEPENDENT_YEAR_COUNT_STREAM]
    assert [s.name for s in plain.manifest.streams] == list(INDEPENDENT_EVENT_STREAMS)
    years = recipe.manifest.configuration["poisson_years"]
    assert (years["stream"], years["years"], years["events"]) == (INDEPENDENT_YEAR_COUNT_STREAM, 25, counts.sum())
    assert years["arrival_rate"] == sampler.arrival_rate
    assert "poisson_years" not in plain.manifest.configuration


def test_poisson_years_assemble_as_the_consumer_laid_years(bound: Bound, tmp_path) -> None:
    # Arrange: the recipe's own years, against the same counts laid over the events by hand.
    sampler, grid = _fixture_sampler(), bound.grid(2.0)
    recipe = generate_sst_iid(sampler, grid=grid, master_seed=23, years=30)
    write_recipe(tmp_path / "recipe", recipe)
    restored = read_recipe(tmp_path / "recipe")
    plain = generate_sst_iid(sampler, grid=grid, master_seed=23, events=recipe.events().rows)
    counts = poisson_year_counts(sampler, 30, master_seed=23)

    # Act
    own = assemble(EventTable.from_recipe(restored, _responses(restored)), PoissonEvents(), levels=LEVELS, aeps=AEPS)
    table = EventTable.from_recipe(plain, _responses(plain))
    laid = table.__class__(**{**table.__dict__, "year_id": np.repeat(np.arange(30, dtype=np.int32), counts),
                              "synthetic_years": 30})
    by_hand = assemble(laid, PoissonEvents(), levels=LEVELS, aeps=AEPS)

    # Assert
    assert restored.fingerprint == recipe.fingerprint
    assert restored.manifest.counts.synthetic_years == 30
    for name in ("aep_at_level", "level_at_aep", "standard_error"):
        assert _same(getattr(own.realizations[0][0], name), getattr(by_hand.realizations[0][0], name)), name


def test_parent_iid_years_use_their_own_stream(bound: Bound) -> None:
    # Arrange
    parent, grid = _parent(_fixture_sampler()), bound.grid(2.0)
    rate = parent.aligned_sampler.arrival_rate  # type: ignore[attr-defined]
    counts = _expected_counts(rate, 12, derive_seed(8, PARENT_YEAR_COUNT_STREAM))

    # Act
    recipe = generate_sst_parent_events(parent, weight_scope="iid-event", grid=grid, master_seed=8, years=12)
    plain = generate_sst_parent_events(parent, weight_scope="iid-event", grid=grid, master_seed=8,
                                       events=int(counts.sum()))

    # Assert
    a, b = recipe.events(), plain.events()
    assert all(_same(a[k], b[k]) for k in b.columns if k != "year_id")
    assert np.array_equal(a["year_id"], np.repeat(np.arange(12), counts))
    assert [s.name for s in recipe.manifest.streams] == list(PARENT_EVENT_STREAMS) + [PARENT_YEAR_COUNT_STREAM]
    assert np.array_equal(poisson_year_counts(parent, 12, master_seed=8), counts)


def test_the_year_count_streams_are_normative_forcing_rows() -> None:
    for name in (INDEPENDENT_YEAR_COUNT_STREAM, PARENT_YEAR_COUNT_STREAM):
        spec = resolve(name)
        assert (spec.pattern, spec.table, spec.status) == (name, "forcing", "normative")
    assert resolve(INDEPENDENT_YEAR_COUNT_STREAM + "#4").pattern == "{name}#{high}"


# -- refusals ----------------------------------------------------------------------------------------------------

def test_poisson_year_refusals(bound: Bound) -> None:
    sampler, grid = _fixture_sampler(), bound.grid(2.0)
    parent = _parent(sampler)
    cases = [
        dict(master_seed=3, years=4, events=2),
        dict(master_seed=3, years=4, uniforms=np.full((2, 4), 0.5)),
        dict(years=4),
    ]
    for kwargs in cases:
        uniforms = kwargs.pop("uniforms", None)
        with pytest.raises(RecipeValidationError) as error:
            generate_sst_iid(sampler, uniforms, grid=grid, **kwargs)  # type: ignore[arg-type]
        assert error.value.code == SST_SOURCES, kwargs
    with pytest.raises(RecipeValidationError) as error:
        generate_sst_parent_events(parent, weight_scope="annual-maximum", grid=grid, master_seed=3, years=4)
    assert error.value.code == SST_SOURCES
    with pytest.raises(TypeError):
        poisson_year_counts(sampler, 4)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        poisson_year_counts(sampler, 0, master_seed=1)


def test_poisson_years_without_an_event_are_refused(bound: Bound) -> None:
    # Arrange: a master seed whose first year count is zero.
    sampler, grid = _fixture_sampler(), bound.grid(2.0)
    seed = next(s for s in range(1000) if poisson_year_counts(sampler, 1, master_seed=s)[0] == 0)

    # Act / Assert
    with pytest.raises(ValueError, match="hold no event"):
        generate_sst_iid(sampler, grid=grid, master_seed=seed, years=1)
