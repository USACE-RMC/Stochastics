"""``StormCatalogStratification``: contiguous depth-rank strata, exposure-mass shares, the multiset form.

Covers the module's behaviour (argument errors raise ``TypeError`` and ``ValueError``), and adds the depth-rank order's
``double.CompareTo`` rules and the read-only views.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.catalog.stratification import StormCatalogStratification, depth_rank_order
from stochastics.geometry import Grid

GRID = Grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")


def make_catalog(depths: list[float], exposure_years: list[float] | None = None) -> StormCatalog:
    """A single-cell catalog whose storms carry the given ranking depths and exposure windows (40 by default)."""
    storms = []
    for i, depth in enumerate(depths):
        block = np.array([[[depth]]], dtype=np.float32)
        years = 40.0 if exposure_years is None else exposure_years[i]
        storms.append(CatalogStorm(block, 0, 0, 1.0, datetime(2000, 1, 1) + timedelta(days=i), 0, 0, depth, years))
    return StormCatalog(GRID, storms, 40.0, 72.0, 24.0)


def bits(value: float) -> int:
    """Return the bit pattern of one double."""
    return int(np.array([value], dtype=np.float64).view(np.uint64)[0])


DEPTHS = [5.0, 9.0, 1.0, 7.0, 3.0, 8.0, 2.0, 6.0, 4.0, 10.0]


def test_partition_contiguous_ranks_with_remainder_up() -> None:
    strat = StormCatalogStratification(make_catalog(DEPTHS), 3)
    assert strat.strata_count == 3
    assert [strat.storms_in_stratum(s).size for s in range(3)] == [3, 3, 4]
    assert strat.storms_in_stratum(0).tolist() == [2, 4, 6]
    assert strat.storms_in_stratum(1).tolist() == [0, 7, 8]
    assert strat.storms_in_stratum(2).tolist() == [1, 3, 5, 9]
    for s in range(3):
        for storm in strat.storms_in_stratum(s):
            assert strat.stratum_of_storm[storm] == s


def test_masses_uniform_exposure_are_count_shares() -> None:
    strat = StormCatalogStratification(make_catalog(DEPTHS), 3)
    assert strat.stratum_masses[0] == pytest.approx(0.3, abs=1e-15)
    assert strat.stratum_masses[1] == pytest.approx(0.3, abs=1e-15)
    assert strat.stratum_masses[2] == pytest.approx(0.4, abs=1e-15)
    total = 0.0
    for mass in strat.stratum_masses:
        total += mass
    assert total == 1.0


def test_masses_non_uniform_exposure_are_exposure_shares() -> None:
    catalog = make_catalog([1.0, 2.0, 3.0, 4.0], [40.0, 40.0, 40.0, 150.0])
    strat = StormCatalogStratification(catalog, 2)
    a, a_hist = 1.0 / 40.0, 1.0 / 150.0
    expected_lower = (a + a) / catalog.exposure_sum
    assert strat.stratum_masses[0] == pytest.approx(expected_lower, abs=1e-15)
    assert strat.stratum_masses[1] == 1.0 - expected_lower
    assert strat.stratum_masses[1] == pytest.approx((a + a_hist) / catalog.exposure_sum, abs=1e-15)
    assert strat.stratum_masses[0] + strat.stratum_masses[1] == 1.0


def test_ties_break_by_catalog_index() -> None:
    strat = StormCatalogStratification(make_catalog([5.0, 5.0, 5.0, 5.0]), 2)
    assert strat.storms_in_stratum(0).tolist() == [0, 1]
    assert strat.storms_in_stratum(1).tolist() == [2, 3]


def test_ends_single_stratum_and_one_per_storm() -> None:
    single = StormCatalogStratification(make_catalog([3.0, 1.0, 2.0]), 1)
    assert single.stratum_masses[0] == 1.0
    assert single.storms_in_stratum(0).tolist() == [0, 1, 2]
    each = StormCatalogStratification(make_catalog([3.0, 1.0, 2.0]), 3)
    assert each.storms_in_stratum(0).tolist() == [1]
    assert each.storms_in_stratum(1).tolist() == [2]
    assert each.storms_in_stratum(2).tolist() == [0]


def test_arguments_are_validated() -> None:
    with pytest.raises(TypeError):
        StormCatalogStratification(None, 1)  # type: ignore[arg-type]
    catalog = make_catalog([1.0, 2.0])
    with pytest.raises(ValueError, match=r"\[1, 2\]"):
        StormCatalogStratification(catalog, 0)
    with pytest.raises(ValueError):
        StormCatalogStratification(catalog, 3)
    with pytest.raises(ValueError, match="holds no storms"):  # not "must lie in [1, 0]"
        StormCatalogStratification(make_catalog([]), 1)
    strat = StormCatalogStratification(catalog, 2)
    with pytest.raises(ValueError):
        strat.storms_in_stratum(-1)
    with pytest.raises(ValueError):
        strat.storms_in_stratum(2)


def test_multiset_identity_multiplicities_bit_identical_to_base() -> None:
    exposure = [40.0, 150.0, 40.0, 33.0, 40.0, 71.0, 40.0, 40.0, 12.0, 90.0]
    catalog = make_catalog(DEPTHS, exposure)
    baseline = StormCatalogStratification(catalog, 3)
    identity = StormCatalogStratification(catalog, 3, [1] * len(DEPTHS))
    assert identity.strata_count == baseline.strata_count
    for s in range(3):
        assert identity.storms_in_stratum(s).tolist() == baseline.storms_in_stratum(s).tolist()
        assert bits(identity.stratum_masses[s]) == bits(baseline.stratum_masses[s]), s
    assert identity.stratum_of_storm.tolist() == baseline.stratum_of_storm.tolist()


def test_multiset_multiplicities_weight_sizes_and_masses() -> None:
    catalog = make_catalog([1.0, 2.0, 3.0, 4.0])
    strat = StormCatalogStratification(catalog, 2, [3, 1, 0, 2])
    assert strat.storms_in_stratum(0).tolist() == [0]
    assert strat.storms_in_stratum(1).tolist() == [1, 3]
    assert strat.stratum_of_storm[2] == -1
    assert strat.stratum_masses[0] == pytest.approx(0.5, abs=1e-15)
    assert bits(strat.stratum_masses[1]) == bits(1.0 - strat.stratum_masses[0])
    assert strat.stratum_masses[0] + strat.stratum_masses[1] == 1.0
    dominant = StormCatalogStratification(catalog, 3, [100, 1, 1, 1])
    assert all(dominant.storms_in_stratum(s).size > 0 for s in range(3))
    total = 0.0
    for mass in dominant.stratum_masses:
        total += mass
    assert total == 1.0


def test_multiset_dominant_mid_and_deep_storms_leave_no_stratum_empty() -> None:
    catalog = make_catalog([1.0, 2.0, 3.0])
    for multiplicities in ([1, 100, 1], [1, 1, 100]):
        strat = StormCatalogStratification(catalog, 3, multiplicities)
        assert [strat.storms_in_stratum(s).tolist() for s in range(3)] == [[0], [1], [2]]
        assert strat.stratum_of_storm.tolist() == [0, 1, 2]
        assert all(mass > 0.0 for mass in strat.stratum_masses)
        total = 0.0
        for mass in strat.stratum_masses:
            total += mass
        assert total == 1.0


def test_multiset_arguments_are_validated() -> None:
    catalog = make_catalog([1.0, 2.0, 3.0])
    with pytest.raises(TypeError):
        StormCatalogStratification(catalog, 1, [1.5, 1, 1])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="length"):
        StormCatalogStratification(catalog, 1, [1, 1])
    with pytest.raises(ValueError, match="negative"):
        StormCatalogStratification(catalog, 1, [1, -1, 1])
    with pytest.raises(ValueError, match="positive"):
        StormCatalogStratification(catalog, 1, [0, 0, 0])
    with pytest.raises(ValueError, match="positive-multiplicity"):
        StormCatalogStratification(catalog, 3, [5, 5, 0])


def test_multiset_accepts_numpy_integer_multiplicities() -> None:
    catalog = make_catalog([1.0, 2.0, 3.0, 4.0])
    from_list = StormCatalogStratification(catalog, 2, [3, 1, 0, 2])
    from_array = StormCatalogStratification(catalog, 2, np.array([3, 1, 0, 2], dtype=np.int32))
    assert from_array.stratum_of_storm.tolist() == from_list.stratum_of_storm.tolist()
    assert from_array.stratum_masses.tobytes() == from_list.stratum_masses.tobytes()


def test_depth_rank_order_follows_double_compare_to() -> None:
    catalog = make_catalog([2.0, math.nan, 0.0, -0.0, 1.0, math.nan])
    # NaN sorts below every number; negative zero equals zero; ties by index.
    assert depth_rank_order(catalog).tolist() == [1, 5, 2, 3, 4, 0]
    with pytest.raises(TypeError):
        depth_rank_order("catalog")  # type: ignore[arg-type]


def test_views_are_read_only() -> None:
    strat = StormCatalogStratification(make_catalog(DEPTHS), 2)
    for array in (strat.stratum_masses, strat.stratum_of_storm, strat.storms_in_stratum(0)):
        with pytest.raises(ValueError):
            array[0] = 0
    assert "strata_count=2" in repr(strat)
