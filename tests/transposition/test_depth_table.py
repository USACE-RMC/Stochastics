"""``TranspositionDepthTable``: fractional peaks, exposure-weighted masses, survivals, reuse, rebinding.

Covers the module's behaviour on
its asymmetric two-storm, two-placement fixture (peak-duration depths differ from block totals,
pair mass includes exposure and placement, strict and inclusive survivals, the context fingerprint
depends on the duration, a duration beyond a block is refused, row copies), the whole-block reuse
of a saved enumeration (the bundle-backed ``FromPreparation`` of the C#, here
``from_enumeration``) and the lightweight rebinding after rate and exposure edits. The Duwamish
five-atom measure of the ``TranspositionDepthTable`` verification is checked through its survivals
at the anchor depths; its calibrated rates belong to the arrival-rate calibrator's tests.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import EXCEEDANCE_CONVENTIONS, TranspositionDepthTable, context_fingerprint
from stochastics.transposition.enumeration import TranspositionEnumeration
from stochastics.transposition.kernels import ResponseKernels


def make_kernels() -> ResponseKernels:
    """An asymmetric two-storm, two-placement fixture."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    storms = [
        CatalogStorm(np.array([[[0, 2]], [[10, 0]], [[8, 0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1),
                     0, 0, 18.0, 10.0),
        CatalogStorm(np.array([[[4, 0]], [[4, 0]], [[0, 6]]], dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1),
                     0, 0, 8.0, 20.0),
    ]
    catalog = StormCatalog(grid, storms, 40.0, 3.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    return ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()


def test_fractional_peaks_and_exposure_weighted_pair_mass() -> None:
    kernels = make_kernels()
    table = TranspositionDepthTable.create(kernels, 1.5)
    assert table.depths.tolist() == [14.0, 2.0, 6.0, 6.0]
    assert table.peak_start_hours.tolist() == [1.0, 0.0, 0.0, 1.5]
    assert table.storm_indices.tolist() == [0, 0, 1, 1] and table.placement_indices.tolist() == [0, 1, 0, 1]
    assert table.nominal_probabilities[0] == pytest.approx(1.0 / 3, abs=1e-15)
    assert table.nominal_probabilities[3] == pytest.approx(1.0 / 6, abs=1e-15)
    assert float(table.nominal_probabilities.sum()) == pytest.approx(1.0, abs=1e-15)
    assert table.survival(6.0, "strict") == pytest.approx(1.0 / 3, abs=1e-15)
    assert table.survival(6.0, "inclusive") == pytest.approx(2.0 / 3, abs=1e-15)
    assert table.survival(6.0) == table.survival(6.0, "strict")
    assert table.survivals([6.0, 14.0, 100.0], "inclusive").tolist() == [table.survival(6.0, "inclusive"),
                                                                         table.survival(14.0, "inclusive"), 0.0]
    assert table.context_fingerprint != TranspositionDepthTable.create(kernels).context_fingerprint
    with pytest.raises(ValueError, match="critical_duration_hours"):
        TranspositionDepthTable.create(kernels, 4.0)
    assert table.copy_rows(1, 2).tolist() == [[0.0, 1.0, 2.0, 0.0, 1.0 / 3], [1.0, 0.0, 6.0, 0.0, 1.0 / 6]]
    assert table.copy_rows(4, 0).shape == (0, 5)
    assert table.critical_duration_hours == 1.5 and table.pair_count == 4 and table.catalog is kernels.catalog
    assert table.kernels is kernels
    assert EXCEEDANCE_CONVENTIONS == ("strict", "inclusive")
    assert "pairs=4" in repr(table)


def test_whole_block_reuses_the_existing_enumeration() -> None:
    kernels = make_kernels()
    enumeration = TranspositionEnumeration.enumerate(kernels)
    restored = TranspositionDepthTable.from_enumeration(kernels, enumeration)
    direct = TranspositionDepthTable.create(kernels)
    assert restored.depths.tolist() == direct.depths.tolist()
    assert restored.placement_indices.tolist() == direct.placement_indices.tolist()
    assert restored.storm_indices.tolist() == direct.storm_indices.tolist()
    assert restored.nominal_probabilities.tobytes() == direct.nominal_probabilities.tobytes()
    assert restored.peak_start_hours.tolist() == [0.0] * 4
    assert restored.context_fingerprint == direct.context_fingerprint
    duration = TranspositionDepthTable.from_enumeration(kernels, enumeration, 3.0)
    assert duration.depths.tolist() == direct.depths.tolist()
    assert duration.critical_duration_hours == 3.0
    with pytest.raises(ValueError, match="exactly covers"):
        TranspositionDepthTable.from_enumeration(kernels, enumeration, 1.5)
    with pytest.raises(TypeError, match="enumeration"):
        TranspositionDepthTable.from_enumeration(kernels, None)
    other = make_kernels()
    other_catalog = other.catalog.with_arrival_rate(3.0, "calibrated")
    other_kernels = ResponseKernels(other_catalog, other.watershed, other.placement_region)
    with pytest.raises(ValueError, match="another catalog"):
        TranspositionDepthTable.from_enumeration(other_kernels, enumeration)


def test_lightweight_rebinding_preserves_rainfall_metrics() -> None:
    kernels = make_kernels()
    original = TranspositionDepthTable.create(kernels, 1.5)
    rated = kernels.catalog.with_arrival_rate(3.0, "calibrated")
    rated_kernels = ResponseKernels(rated, kernels.watershed, kernels.placement_region)
    rebound = original.rebind(rated_kernels)
    assert kernels.catalog.rainfall_fingerprint == rated.rainfall_fingerprint
    assert kernels.catalog.content_fingerprint != rated.content_fingerprint
    assert original.metric_fingerprint == rebound.metric_fingerprint
    assert original.context_fingerprint != rebound.context_fingerprint
    assert rebound.depths is original.depths
    assert rebound.nominal_probabilities is original.nominal_probabilities
    assert rebound.kernels is rated_kernels and rebound.catalog is rated

    storms = [CatalogStorm(s.block, s.footprint_row, s.footprint_column, s.step_hours, s.storm_date, s.source_row,
                           s.source_column, s.source_basin_average_depth, 20.0) for s in kernels.catalog.storms]
    equal = StormCatalog(kernels.catalog.grid, storms, 40.0, 3.0, 1.0, arrival_rate=3.0, arrival_rate_source="calibrated")
    rebound = original.rebind(ResponseKernels(equal, kernels.watershed, kernels.placement_region))
    assert rebound.depths is original.depths
    assert rebound.nominal_probabilities.tolist() == [0.25] * 4
    assert original.metric_fingerprint == rebound.metric_fingerprint


def test_rebind_refuses_changed_rainfall_or_geometry() -> None:
    kernels = make_kernels()
    table = TranspositionDepthTable.create(kernels)
    grid = kernels.catalog.grid
    changed = [CatalogStorm(s.block * np.float32(2.0), s.footprint_row, s.footprint_column, s.step_hours, s.storm_date,
                            s.source_row, s.source_column, s.source_basin_average_depth, s.exposure_years)
               for s in kernels.catalog.storms]
    rainfall = StormCatalog(grid, changed, 40.0, 3.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    with pytest.raises(ValueError, match="recompute the pair metrics"):
        table.rebind(ResponseKernels(rainfall, kernels.watershed, kernels.placement_region))
    narrower = valid_placements(kernels.watershed, CellWeightMask(grid, [0], [1.0], 1.0))
    with pytest.raises(ValueError, match="recompute the pair metrics"):
        table.rebind(ResponseKernels(kernels.catalog, kernels.watershed, narrower))
    with pytest.raises(TypeError, match="kernels"):
        table.rebind(None)  # type: ignore[arg-type]


def test_create_refuses_invalid_kernels_and_depths() -> None:
    kernels = make_kernels()
    with pytest.raises(TypeError, match="kernels"):
        TranspositionDepthTable.create(None)  # type: ignore[arg-type]
    grid = kernels.catalog.grid
    bad = CatalogStorm(np.array([[[1.0, -1.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 10.0)
    invalid = StormCatalog(grid, [bad], 40.0, 3.0, 1.0)
    with pytest.raises(ValueError, match="must be valid"):
        TranspositionDepthTable.create(ResponseKernels(invalid, kernels.watershed, kernels.placement_region))
    for duration in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="critical_duration_hours"):
            TranspositionDepthTable.create(kernels, duration)
    with pytest.raises(ValueError, match="threshold"):
        TranspositionDepthTable.create(kernels).survival(math.nan)
    with pytest.raises(ValueError, match="convention"):
        TranspositionDepthTable.create(kernels).survival(1.0, "at-or-above")
    with pytest.raises(ValueError, match="start"):
        TranspositionDepthTable.create(kernels).copy_rows(3, 2)
    with pytest.raises(ValueError, match="one-dimensional"):
        TranspositionDepthTable.create(kernels).survivals([[1.0]])


def test_constructor_checks_the_arrays() -> None:
    kernels = make_kernels()
    with pytest.raises(ValueError, match="depths must be one-dimensional with 2 pairs"):
        TranspositionDepthTable(kernels, None, [0, 1], [0, 1], [1.0], [0.0, 0.0], [0.5, 0.5])
    with pytest.raises(ValueError, match="storm_indices"):
        TranspositionDepthTable(kernels, None, [[0]], [0], [1.0], [0.0], [1.0])
    with pytest.raises(TypeError, match="kernels"):
        TranspositionDepthTable(None, None, [0], [0], [1.0], [0.0], [1.0])  # type: ignore[arg-type]
    table = TranspositionDepthTable(kernels, 2.0, [0], [0], [1.0], [0.0], [1.0])
    assert table.pair_count == 1 and table.critical_duration_hours == 2.0
    for array in (table.depths, table.storm_indices, table.placement_indices, table.peak_start_hours,
                  table.nominal_probabilities):
        assert not array.flags.writeable


def test_context_fingerprint_is_the_documented_stream() -> None:
    import hashlib
    import struct

    kernels = make_kernels()
    catalog = kernels.catalog
    digest = hashlib.sha256()
    digest.update(("sst-pair-depth-v1:piecewise-constant-peak-v1:" + catalog.content_fingerprint).encode("utf-8"))
    digest.update(struct.pack("<d", 1.5))
    digest.update(struct.pack("<q", 1))
    digest.update(struct.pack("<q", 0))
    digest.update(struct.pack("<q", 0))
    digest.update(struct.pack("<q", 0))
    digest.update(struct.pack("<d", 1.0))
    for j in range(2):
        placements = kernels.valid_placements(j)
        digest.update(struct.pack("<q", placements.size))
        for placement in placements:
            digest.update(struct.pack("<q", int(placement)))
    assert context_fingerprint(kernels, 1.5) == digest.hexdigest()
    metric = context_fingerprint(kernels, 1.5, rainfall_only=True)
    assert metric != context_fingerprint(kernels, 1.5)
    assert context_fingerprint(kernels, None) != context_fingerprint(kernels, 1.5)
    with pytest.raises(TypeError, match="kernels"):
        context_fingerprint(None, None)  # type: ignore[arg-type]


@pytest.mark.parametrize("unit_factor", [1.0, 25.4])
def test_duwamish_five_atom_measure_reproduces_the_anchor_survivals(unit_factor: float) -> None:
    """The depth-table half of the Duwamish verification: the five-atom measure's inclusive survivals at the
    anchor depths equal the matched exceedance counts over the 4,741,698-pair prepared artifact."""
    counts = [4741698 - 77718, 77718 - 72050, 72050 - 35571, 35571 - 34804, 34804]
    depths = [5.0, 5.68, 6.0, 6.72, 7.0]
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    storms = [CatalogStorm(np.array([[[d * unit_factor]]], dtype=np.float32), 0, 0, 72.0,
                           datetime(2000, 1, 1) + timedelta(days=i), 0, 0, d * unit_factor, 4741698.0 / counts[i])
              for i, d in enumerate(depths)]
    catalog = StormCatalog(grid, storms, 45.0, 72.0, 24.0, arrival_rate=30.0, arrival_rate_source="user_specified")
    mask = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, mask, valid_placements(mask, mask))
    table = TranspositionDepthTable.create(kernels, 72.0)
    assert table.depths.tolist() == [float(np.float32(d * unit_factor)) for d in depths]
    total = sum(counts)
    for anchor, expected in ((5.729912418876124, 72050), (6.742044292828803, 34804),
                             (5.623649823726919, 77718), (6.7107556135291455, 35571)):
        assert table.survival(anchor * unit_factor, "inclusive") == pytest.approx(expected / total, rel=1e-12)
    assert table.survival(5.0 * unit_factor, "inclusive") == pytest.approx(1.0, abs=1e-15)
    assert table.survival(float(table.depths[-1]), "strict") == 0.0


def test_from_enumeration_refuses_an_enumeration_of_another_binding() -> None:
    kernels = make_kernels()
    grid = kernels.catalog.grid
    wider = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    other = ResponseKernels(kernels.catalog, wider, valid_placements(wider, CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)))
    foreign = TranspositionEnumeration.enumerate(other)
    assert foreign.pair_count != TranspositionEnumeration.enumerate(kernels).pair_count
    with pytest.raises(ValueError, match="another binding"):
        TranspositionDepthTable.from_enumeration(kernels, foreign)


def test_survival_never_skips_a_nan_depth() -> None:
    kernels = make_kernels()
    table = TranspositionDepthTable(kernels, None, [0, 0, 1, 1], [0, 1, 0, 1], [1.0, math.nan, 3.0, 4.0], [0.0] * 4,
                                    [0.25] * 4)
    assert table.survival(3.0, "strict") == 0.5
    assert table.survival(3.0, "inclusive") == 0.75
    assert table.survival(10.0, "strict") == 0.25


def test_nominal_probabilities_follow_the_linq_maximum_with_nan_rates() -> None:
    from stochastics.transposition.depth_table import _linq_max, _nominal_probabilities

    assert _linq_max([math.nan, 2.0, math.nan, 1.0]) == 2.0
    assert math.isnan(_linq_max([math.nan, math.nan]))
    assert _linq_max([1.0, 3.0, 2.0]) == 3.0
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="T")
    storms = [CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 10.0),
              CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 1.0, math.nan)]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    mass = _nominal_probabilities(catalog, np.array([0, 1]), np.array([1, 1]))
    # The total of the normalized rates includes the NaN rate, so every mass is NaN.
    assert math.isnan(mass[0]) and math.isnan(mass[1])
