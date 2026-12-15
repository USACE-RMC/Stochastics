"""The Stochastics-derived event-sampler streams and the fixed-quota run sizes.

The event-sampler generators derive their uniforms from the ``IndependentEvents:*``, ``AnnualMaxima:*`` and
``ParentEvents:*`` streams in the recipe layout; caller-supplied uniforms stay the explicit override, unchanged. The
chain streams are normative rows of the registry, a fixed-quota run holds the prepared strata times the quota, and
the catalog bootstrap is refused with the parametric design.
"""

from __future__ import annotations

import numpy as np
import pytest
from kernel_cases import NAMES, PARAMETRIC_BAND_ENDS, parametric_parent
from recipe.test_sst_generators import Bound, _fixture_sampler

from stochastics.catalog.bootstrap import StormCatalogSource
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import RecipeValidationError
from stochastics.recipe.sst import (
    ANNUAL_MAXIMA_STREAMS,
    INDEPENDENT_EVENT_STREAMS,
    PARENT_EVENT_STREAMS,
    SST_KNOWLEDGE,
    SST_SOURCES,
    fixed_quota_events_per_realization,
    generate_sst_annual_maxima,
    generate_sst_fixed_quota,
    generate_sst_iid,
    generate_sst_parent_events,
)
from stochastics.recipe.views import to_sst_product
from stochastics.sampling import parent_strata as sst_parent
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.streams import PROPOSED_STREAMS, resolve
from stochastics.transposition.designs import (
    EnumeratedDepthDesign,
    ParametricTranspositionDesign,
    UniformTranspositionDesign,
)


def _designs(bound: Bound) -> dict[str, tuple[object, float]]:
    """The fixed-quota designs: unit raw weights, and parent strata with unit and tilted pattern weights."""
    parent, _, hours = parametric_parent(bound)  # type: ignore[arg-type]
    ends = PARAMETRIC_BAND_ENDS
    magnitude = MagnitudeStratification(min_aep=0.01, max_aep=0.9, number_of_bins=3, scale="uniform",
                                        rule="uniform_in_probability")
    importance = MagnitudeStratification(min_aep=0.001, max_aep=0.9, number_of_bins=3, scale="normal",
                                         rule="importance_weighted")
    return {"uniform": (UniformTranspositionDesign(1), 1.0),
            "enumerated": (EnumeratedDepthDesign(2, 0.5, 0.5), 1.0),
            "parametric": (ParametricTranspositionDesign(parent, "mm", ends, pattern_pairing="rank-band"), hours),
            "parent-strata": (ParametricTranspositionDesign(parent, "mm", ends, magnitude=magnitude, pattern_pairing="rank-band"), hours),
            "parent-strata-importance": (ParametricTranspositionDesign(parent, "mm", ends, magnitude=importance, pattern_pairing="rank-band"),
                                         hours),
            "parent-strata-importance-tilted": (ParametricTranspositionDesign(
                parent, "mm", ends, magnitude=importance.clone(), pattern_depth_exponent=1.0, pattern_pairing="rank-band"), hours),
            "parent-strata-tilted": (ParametricTranspositionDesign(parent, "mm", ends, magnitude=magnitude.clone(),
                                                                   pattern_depth_exponent=1.0, pattern_pairing="rank-band"), hours)}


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


def _strata(bound: Bound, design: object) -> int:
    """The prepared design's stratum count."""
    work = design.clone()  # type: ignore[attr-defined]
    work.prepare(bound.catalog, bound.kernels)
    return int(work.stratum_count)


def _columns(master: int, names: tuple[str, ...], count: int) -> np.ndarray:
    """The derived uniforms of the recipe layout, column j from stream names[j]."""
    return np.column_stack([MersenneTwister(derive_seed(master, n)).next_doubles(count) for n in names])


def test_iid_streams_are_the_derived_default_and_uniforms_stay_the_override(bound: Bound) -> None:
    # Arrange
    sampler, grid = _fixture_sampler(), bound.grid(2.0)
    uniforms = _columns(17, INDEPENDENT_EVENT_STREAMS, 12)

    # Act
    derived = generate_sst_iid(sampler, grid=grid, master_seed=17, events=12)
    override = generate_sst_iid(sampler, uniforms, grid=grid, master_seed=17)

    # Assert: derived equals the override of the same values; the override records no stream.
    a, b = derived.events(), override.events()
    assert all(_same(a[k], b[k]) for k in a.columns)
    assert override.manifest.streams == ()
    assert [s.name for s in derived.manifest.streams] == list(INDEPENDENT_EVENT_STREAMS)
    assert all(resolve(s.name).status == "normative" for s in derived.manifest.streams)
    assert derived.manifest.seeds.master_seed == 17 and derived.manifest.seeds.stream_layout == "stochastics-single-pass-v1"
    product = to_sst_product(derived)[0]["provenance"]
    assert product["streams"] == list(INDEPENDENT_EVENT_STREAMS) and product["uniform_shape"] == [12, 4]
    assert to_sst_product(override)[0]["provenance"] == {"master_seed": 17, "uniform_shape": [12, 4],
                                                         "uniforms_sha256": product["uniforms_sha256"]}


def test_annual_maxima_streams_are_the_derived_default(bound: Bound) -> None:
    # Arrange
    sampler, grid = _fixture_sampler(), bound.grid(2.0)

    # Act
    derived = generate_sst_annual_maxima(sampler, below_threshold="zero-event", grid=grid, master_seed=41, years=9)

    # Assert
    expected = _columns(41, ANNUAL_MAXIMA_STREAMS, 9)
    override = generate_sst_annual_maxima(sampler, expected, below_threshold="zero-event", grid=grid, master_seed=41)
    assert all(_same(derived.events()[k], override.events()[k]) for k in derived.events().columns)
    assert [s.name for s in derived.manifest.streams] == list(ANNUAL_MAXIMA_STREAMS)


def test_annual_probabilities_discard_exact_zeros_in_stream_order() -> None:
    # Arrange: a generator whose stream holds two exact zeros.
    from stochastics.recipe.sst import _positive_doubles

    class Stream:
        """A scripted next_doubles stream."""

        def __init__(self, values: list[float]) -> None:
            self.values = values

        def next_doubles(self, count: int) -> np.ndarray:
            taken, self.values = self.values[:count], self.values[count:]
            return np.array(taken)

    # Act
    values = _positive_doubles(Stream([0.5, 0.0, 0.25, 0.0, 0.75, 0.125]), 4)  # type: ignore[arg-type]

    # Assert
    assert values.tolist() == [0.5, 0.25, 0.75, 0.125]


def test_parent_streams_cover_the_iid_and_fixed_quota_scopes(bound: Bound) -> None:
    # Arrange
    grid = bound.grid(2.0)
    parent = sst_parent.create_parent_sampler(_fixture_sampler(), sst_parent.make_stratification(number_of_bins=3))

    # Act
    iid = generate_sst_parent_events(parent, weight_scope="iid-event", grid=grid, master_seed=8, events=6)
    quota = generate_sst_parent_events(parent, weight_scope="fixed-quota-event", grid=grid, master_seed=8, events=6)

    # Assert
    expected = _columns(8, PARENT_EVENT_STREAMS, 6)
    override = generate_sst_parent_events(parent, expected, weight_scope="iid-event", grid=grid, master_seed=8)
    assert all(_same(iid.events()[k], override.events()[k]) for k in iid.events().columns)
    blocked = expected.copy()
    blocked[:, 0] = 0.0
    quota_override = generate_sst_parent_events(parent, blocked, weight_scope="fixed-quota-event", grid=grid,
                                                master_seed=8)
    assert all(_same(quota.events()[k], quota_override.events()[k]) for k in quota.events().columns)
    assert [s.name for s in quota.manifest.streams] == list(PARENT_EVENT_STREAMS[1:])
    assert all(resolve(s.name).status == "normative" for s in iid.manifest.streams)
    assert not {spec.pattern for spec in PROPOSED_STREAMS} & {s.name for s in iid.manifest.streams}  # none proposed


def test_event_sampler_source_refusals(bound: Bound) -> None:
    sampler, grid = _fixture_sampler(), bound.grid(2.0)
    uniforms = _columns(3, INDEPENDENT_EVENT_STREAMS, 2)
    for kwargs in (dict(master_seed=3), dict()):
        with pytest.raises(RecipeValidationError) as error:
            generate_sst_iid(sampler, grid=grid, **kwargs)  # type: ignore[arg-type]
        assert error.value.code == SST_SOURCES, kwargs
    with pytest.raises(RecipeValidationError):
        generate_sst_iid(sampler, uniforms, grid=grid, master_seed=3, events=2)
    with pytest.raises(TypeError):
        generate_sst_iid(sampler, uniforms, grid=grid)


def test_the_chain_streams_resolve_to_normative_rows() -> None:
    for name in ("Chain:primary", "Chain:primary.Variant", "Chain:met", "Chain:met.Variant", "Chain:secondary",
                 "Chain:secondary.Variant"):
        spec = resolve(name)
        assert spec.pattern == name and spec.status == "normative" and spec.table == "forcing", name


def test_the_catalog_bootstrap_is_refused_with_the_parametric_design(bound: Bound) -> None:
    design, hours = _designs(bound)["parametric"]
    with pytest.raises(RecipeValidationError) as error:
        generate_sst_fixed_quota(design, bound.catalog, bound.kernels, grid=bound.grid(hours),  # type: ignore[arg-type]
                                 events_per_stratum=1, master_seed=7, mode="FullUncertainty", realizations=2,
                                 catalog_uncertainty=StormCatalogSource())
    assert error.value.code == SST_KNOWLEDGE


def test_fixed_quota_events_per_realization_is_the_prepared_strata_times_the_quota(bound: Bound) -> None:
    for name, (design, duration) in _designs(bound).items():
        count = fixed_quota_events_per_realization(design, bound.catalog, bound.kernels, 3)
        assert count == _strata(bound, design) * 3, name
        recipe = generate_sst_fixed_quota(design, bound.catalog, bound.kernels, grid=bound.grid(duration),
                                          events_per_stratum=3, master_seed=17)
        assert recipe.manifest.counts.events_per_realization == count, name
    with pytest.raises(ValueError, match="events_per_stratum"):
        fixed_quota_events_per_realization(UniformTranspositionDesign(1), bound.catalog, bound.kernels, 0)
