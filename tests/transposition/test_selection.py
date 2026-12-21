"""``transposition.selection``: the max-normalized cumulative tables, the strictly-greater search, the placement draw.

The tables' contract is also tested through the designs (in ``test_designs.py``); these tests pin the four table forms, their identity and
collapse properties, the binary search against ``numpy.searchsorted(side="right")`` and the literal placement
arithmetic directly.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import Grid
from stochastics.transposition.selection import build_selection_table, sample_placement, search_cumulative

GRID = Grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")


def make_catalog(exposure_years: list[float]) -> StormCatalog:
    """A single-cell catalog with the given exposure windows."""
    storms = [CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1 + i), 0, 0, 1.0,
                           years) for i, years in enumerate(exposure_years)]
    return StormCatalog(GRID, storms, 40.0, 72.0, 24.0)


EXPOSURE = [40.0, 150.0, 40.0, 33.0, 12.0, 90.0]


def reference_table(catalog: StormCatalog, members: list[int], ratios: list[float] | None = None,
                    multiplicities: list[int] | None = None) -> list[float]:
    """Readable scalar loops, value by value."""
    weights = []
    for k, j in enumerate(members):
        years = catalog.storms[j].exposure_years
        weight = (1.0 if multiplicities is None else float(multiplicities[j])) / years
        if ratios is not None:
            weight = weight * ratios[k]
        weights.append(weight)
    max_rate = 0.0
    for weight in weights:
        max_rate = max(max_rate, weight)
    if multiplicities is not None and max_rate <= 0.0:
        return [0.0] * len(members)
    running, table = 0.0, []
    for weight in weights:
        running += weight / max_rate
        table.append(running)
    return table


def bits(values: object) -> list[int]:
    """Return float64 bit patterns."""
    return np.asarray(values, dtype=np.float64).view(np.uint64).tolist()


def test_plain_table_matches_the_scalar_loop_and_equal_exposure_is_integers() -> None:
    catalog = make_catalog(EXPOSURE)
    members = [0, 2, 3, 5]
    assert bits(build_selection_table(catalog, members)) == bits(reference_table(catalog, members))
    uniform = make_catalog([40.0] * 5)
    assert build_selection_table(uniform, [0, 1, 2, 3, 4]).tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_identity_multiset_and_unit_ratios_reproduce_the_plain_table() -> None:
    catalog = make_catalog(EXPOSURE)
    members = [1, 3, 4, 5]
    plain = build_selection_table(catalog, members)
    ones = [1] * len(EXPOSURE)
    assert bits(build_selection_table(catalog, members, multiplicities=ones)) == bits(plain)
    assert bits(build_selection_table(catalog, members, member_ratios=[1.0] * 4)) == bits(plain)
    ratios = [0.5, 0.25, 1.0, 0.125]
    with_ratios = build_selection_table(catalog, members, member_ratios=ratios)
    assert bits(with_ratios) == bits(reference_table(catalog, members, ratios))
    assert bits(build_selection_table(catalog, members, member_ratios=ratios, multiplicities=ones)) == bits(with_ratios)


def test_multiset_tables_weight_by_multiplicity_and_flatten_zeros() -> None:
    catalog = make_catalog(EXPOSURE)
    members = [0, 1, 2, 3]
    multiplicities = [2, 0, 3, 1, 5, 0]
    table = build_selection_table(catalog, members, multiplicities=multiplicities)
    assert bits(table) == bits(reference_table(catalog, members, multiplicities=multiplicities))
    assert table[1] == table[0]
    for i in range(400):
        assert search_cumulative(table, (i + 0.5) / 400 * table[-1]) != 1
    ratios = [0.5, 1.0, 0.25, 0.75]
    both = build_selection_table(catalog, members, member_ratios=ratios, multiplicities=multiplicities)
    assert bits(both) == bits(reference_table(catalog, members, ratios, multiplicities))
    zeros = build_selection_table(catalog, [1, 5], multiplicities=multiplicities)
    assert zeros.tolist() == [0.0, 0.0]
    assert build_selection_table(catalog, [1, 5], member_ratios=[1.0, 1.0], multiplicities=multiplicities).tolist() \
        == [0.0, 0.0]


def test_numpy_integer_members_and_arguments_are_checked() -> None:
    catalog = make_catalog(EXPOSURE)
    assert bits(build_selection_table(catalog, np.array([0, 2], dtype=np.int32))) == bits(
        build_selection_table(catalog, [0, 2]))
    assert build_selection_table(catalog, []).size == 0
    with pytest.raises(TypeError):
        build_selection_table("catalog", [0])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_selection_table(catalog, [0.5])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        build_selection_table(catalog, [6])
    with pytest.raises(ValueError):
        build_selection_table(catalog, [-1])
    with pytest.raises(ValueError):
        build_selection_table(catalog, [0, 1], member_ratios=[1.0])
    with pytest.raises(ValueError):
        build_selection_table(catalog, [0, 1], multiplicities=[1, 1])


def test_search_is_the_strictly_greater_binary_search() -> None:
    table = [1.0, 2.0, 2.0, 3.0, 5.0]
    assert search_cumulative(table, 0.0) == 0
    assert search_cumulative(table, 1.0) == 1
    assert search_cumulative(table, 1.5) == 1
    assert search_cumulative(table, 2.0) == 3
    assert search_cumulative(table, 4.999) == 4
    assert search_cumulative(table, 5.0) == 4
    assert search_cumulative(table, 7.0) == 4
    assert search_cumulative(table, math.nan) == 4
    assert search_cumulative([0.0, 0.0], 0.0) == 1
    with pytest.raises(ValueError):
        search_cumulative([], 0.5)
    rng = np.random.default_rng(20260709)
    for _ in range(50):
        cumulative = np.cumsum(rng.integers(0, 4, size=rng.integers(1, 30)).astype(np.float64))
        for target in rng.uniform(-1.0, cumulative[-1] + 1.0, size=20):
            expected = min(int(np.searchsorted(cumulative, target, side="right")), cumulative.size - 1)
            assert search_cumulative(cumulative, float(target)) == expected


def test_placement_draw_is_the_clamped_floor() -> None:
    placements = np.array([3, 8, 13, 21], dtype=np.int64)
    assert sample_placement(placements, 0.0) == 3
    assert sample_placement(placements, 0.2499999) == 3
    assert sample_placement(placements, 0.25) == 8
    assert sample_placement(placements, 0.9999999) == 21
    assert sample_placement(placements, 1.0) == 21
    assert sample_placement(placements, 7.5) == 21
    assert sample_placement(placements, -0.1) == 3
    assert isinstance(sample_placement(placements, 0.5), int)
    for uniform in np.linspace(0.0, 1.0, 101):
        assert sample_placement(placements, float(uniform)) == placements[min(int(uniform * 4), 3)]
    with pytest.raises(ValueError):
        sample_placement([], 0.5)
    with pytest.raises(ValueError):
        sample_placement(placements, math.nan)
    with pytest.raises(ValueError):
        sample_placement(placements, -0.5)


@pytest.mark.parametrize("bad", [-1., .5, np.inf, np.nan])
def test_selection_multiplicities_are_discrete_nonnegative_counts(bad):
    with pytest.raises(ValueError, match="multiplicities"):
        build_selection_table(make_catalog([1., 1.]), [0, 1], multiplicities=[bad, 1.])


@pytest.mark.parametrize("bad", [-1., 1.1, np.nan, np.inf])
def test_selection_rejects_ratios_outside_the_conditional_probability_domain(bad):
    with pytest.raises(ValueError, match="member_ratios"):
        build_selection_table(make_catalog([1., 1.]), [0, 1], member_ratios=[bad, 1.])


def test_a_zero_ratio_leaves_its_member_unselectable():
    assert build_selection_table(make_catalog([1., 1.]), [0, 1], member_ratios=[0., 1.]).tolist() == [0., 1.]


def test_selection_refuses_nonfinite_rates_and_retains_empty_draws():
    catalog = make_catalog([.5, 1.])
    with pytest.raises(ValueError, match="finite"):
        build_selection_table(catalog, [0, 1], multiplicities=[1e308, 1.])
    assert build_selection_table(catalog, [0, 1], multiplicities=[0, 0]).tolist() == [0., 0.]
