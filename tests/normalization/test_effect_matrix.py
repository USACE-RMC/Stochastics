"""What isopercentile normalization changes, over (duration, AEP) cases of recorded Atlas 14 normal grids.

Unchanged bit for bit: the exposure weights, the valid placements and the return-period caps (with the
record-count rate). Changed, quantified and pinned in ``fixtures/effect_pins.json``: the enumerated depths,
the depth strata, the geometry ceiling ``C_geom`` (the largest normalized depth: it moves with the depths,
so it is pinned rather than held) and the calibrated arrival rate. Preserved: the depths at the identity
(home) placement, and cell by cell the ratio of every transposed depth to the local normal depth (the
isopercentile property). A spatially uniform normal grid of a power of two changes nothing at all.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import numpy as np
import pytest

from normalization import effects
from normalization import scenario as sc
from stochastics.normalization import (
    NormalGrid,
    hms_bias_grid,
    isopercentile_ratio,
    normalize_catalog,
    normalized_storm_block,
    storm_displacement,
)
from stochastics.transposition.enumeration import pair_weights

CASES = [pytest.param(d, p, id=effects.case_key(d, p)) for d, p in sc.MATRIX]

FLOAT32_RELATIVE = 2.0 ** -23
"""The bound on a normalized depth's relative departure from the exact ratio: one float32 rounding of the
divided block (half an ulp, ``2**-24``) plus the float64 kernel sums, well inside ``2**-23``."""


@lru_cache(maxsize=None)
def measured(duration_hours: float, aep: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run each case once per session."""
    return effects.measure(duration_hours, aep)


def pins() -> dict[str, Any]:
    """Return the pinned changes."""
    return json.loads(effects.PINS.read_text(encoding="utf-8"))


def bits(values: object) -> list[int]:
    """Return float64 bit patterns."""
    return np.asarray(values, dtype=np.float64).view(np.uint64).tolist()


# -- unchanged, bit for bit -----------------------------------------------------------------------------

@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_exposure_weights_are_unchanged(duration_hours: float, aep: float) -> None:
    before, after = measured(duration_hours, aep)
    assert bits(before["enumeration"].exposure_rates) == bits(after["enumeration"].exposure_rates)
    assert before["kernels"].catalog.exposure_sum == after["kernels"].catalog.exposure_sum
    counts = np.array([len(before["kernels"].valid_placements(j)) for j in range(len(sc.STORMS))], dtype=np.int64)
    assert bits(pair_weights(counts)) == bits(pair_weights(np.array(
        [len(after["kernels"].valid_placements(j)) for j in range(len(sc.STORMS))], dtype=np.int64)))


@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_valid_placements_are_unchanged(duration_hours: float, aep: float) -> None:
    before, after = measured(duration_hours, aep)
    for j in range(len(sc.STORMS)):
        assert before["kernels"].valid_placements(j).tolist() == after["kernels"].valid_placements(j).tolist()
    assert bits(before["diagnostics"].per_storm_valid_placement_counts) == bits(
        after["diagnostics"].per_storm_valid_placement_counts)


@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_return_period_caps_are_unchanged(duration_hours: float, aep: float) -> None:
    before, after = measured(duration_hours, aep)
    for name in ("return_period_cap_point", "weighted_return_period_cap", "exposure_window_return_period_cap",
                 "aep_min_point", "weighted_floor_aep", "basin_hit_probability_geometric", "basin_rate",
                 "max_storm_exposure_years", "beta_ceiling_mean", "beta_ceiling_median"):
        assert bits(getattr(before["diagnostics"], name)) == bits(getattr(after["diagnostics"], name)), name


# -- changed, quantified and pinned ------------------------------------------------------------------------

@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_enumerated_depths_change_as_pinned(duration_hours: float, aep: float) -> None:
    before, after = measured(duration_hours, aep)
    pinned = pins()[effects.case_key(duration_hours, aep)]
    summary = effects.changes(before, after)
    for name in ("pair_depth_ratio_min", "pair_depth_ratio_max", "normalized_sorted_depths_sha256"):
        assert summary[name] == pinned[name], name
    assert summary["pair_depth_ratio_min"] < 0.95 and summary["pair_depth_ratio_max"] > 1.04
    ratio = np.concatenate(after["depths"]) / np.concatenate(before["depths"])
    assert not bool(np.all(ratio == 1.0))


@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_strata_change_as_pinned(duration_hours: float, aep: float) -> None:
    before, after = measured(duration_hours, aep)
    summary = effects.changes(before, after)
    pinned = pins()[effects.case_key(duration_hours, aep)]
    for side in ("before", "after"):
        for name in ("strata_boundaries", "strata_pair_counts", "strata_masses", "max_depth"):
            assert summary[side][name] == pinned[side][name], (side, name)
    assert summary["before"]["strata_boundaries"] != summary["after"]["strata_boundaries"]
    assert summary["before"]["strata_pair_counts"] != summary["after"]["strata_pair_counts"]


@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_geometry_ceiling_moves_with_the_depths_as_pinned(duration_hours: float, aep: float) -> None:
    before, after = measured(duration_hours, aep)
    summary = effects.changes(before, after)
    pinned = pins()[effects.case_key(duration_hours, aep)]
    for side in ("before", "after"):
        for name in ("c_geom", "c_geom_storm", "c_geom_placement"):
            assert summary[side][name] == pinned[side][name], (side, name)
    assert summary["after"]["c_geom"] == summary["after"]["max_depth"]
    assert summary["after"]["c_geom"] > summary["before"]["c_geom"]


@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_calibrated_rate_changes_as_pinned(duration_hours: float, aep: float) -> None:
    before, after = measured(duration_hours, aep)
    summary = effects.changes(before, after)
    pinned = pins()[effects.case_key(duration_hours, aep)]
    for side in ("before", "after"):
        assert summary[side]["calibrated_rate"] == pinned[side]["calibrated_rate"], side
        assert summary[side]["anchor_severities"] == pinned[side]["anchor_severities"], side
    assert summary["before"]["calibrated_rate"] != summary["after"]["calibrated_rate"]


# -- preserved ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_home_placement_depths_are_preserved(duration_hours: float, aep: float) -> None:
    before, after = measured(duration_hours, aep)
    region = before["kernels"].placement_region
    anchor = sc.GRID.flat_index(region.anchor_row, region.anchor_column)
    for j in range(len(sc.STORMS)):
        assert anchor in before["kernels"].valid_placements(j)
        raw = before["kernels"].basin_average_depth(j, anchor, 1.0)
        normalized = after["kernels"].basin_average_depth(j, anchor, 1.0)
        assert abs(normalized - raw) <= FLOAT32_RELATIVE * raw
    summary = effects.changes(before, after)
    assert summary["home_placement_relative_change_max"] == pins()[effects.case_key(duration_hours, aep)][
        "home_placement_relative_change_max"]


@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_every_transposed_cell_keeps_its_percentile_of_the_local_normal(duration_hours: float, aep: float) -> None:
    catalog = sc.make_catalog()
    normal = sc.normal_grid(duration_hours, aep)
    result = normalize_catalog(catalog, normal, applied_by="stochastics")
    kernels = sc.make_kernels(catalog)
    region = kernels.placement_region
    values = normal.values
    for j, storm in enumerate(catalog.storms):
        rows = storm.footprint_row + np.arange(storm.footprint_rows)[:, None]
        columns = storm.footprint_column + np.arange(storm.footprint_columns)[None, :]
        source = rows * sc.GRID.columns + columns
        for placement in kernels.valid_placements(j)[::5]:
            move = storm_displacement(region, int(placement))
            block = normalized_storm_block(catalog, j, move, normal, result.record, outside_grid="unit_ratio")
            moved_rows, moved_columns = rows + move[0], columns + move[1]
            inside = ((moved_rows >= 0) & (moved_rows < sc.GRID.rows) & (moved_columns >= 0)
                      & (moved_columns < sc.GRID.columns))
            destination = (moved_rows * sc.GRID.columns + moved_columns)[inside]
            transposed_share = block[:, inside] / values[destination]
            observed_share = storm.block[:, inside].astype(np.float64) / values[source[inside]]
            assert np.allclose(transposed_share, observed_share, rtol=1e-15, atol=0.0)


@pytest.mark.parametrize(("duration_hours", "aep"), CASES)
def test_exported_storms_reproduce_the_sampled_depths_on_either_side(duration_hours: float, aep: float) -> None:
    catalog = sc.make_catalog()
    normal = sc.normal_grid(duration_hours, aep)
    ours = normalize_catalog(catalog, normal, applied_by="stochastics")
    theirs = normalize_catalog(catalog, normal, applied_by="hec_hms")
    sampled = sc.make_kernels(ours.catalog)
    raw = sc.make_kernels(catalog)
    region = raw.placement_region
    watershed = sc.make_watershed()
    cells = watershed.cell_indices
    bias = hms_bias_grid(normal, theirs.record)
    for j, storm in enumerate(catalog.storms):
        for placement in raw.valid_placements(j)[::7]:
            placement = int(placement)
            move = storm_displacement(region, placement)
            # The cell of the observed footprint each watershed cell reads at this placement.
            rows = cells // sc.GRID.columns - move[0] - storm.footprint_row
            columns = cells % sc.GRID.columns - move[1] - storm.footprint_column
            source = (rows + storm.footprint_row) * sc.GRID.columns + columns + storm.footprint_column
            ours_block = normalized_storm_block(catalog, j, move, normal, ours.record, outside_grid="unit_ratio")
            ours_depth = float(ours_block.sum(axis=0)[rows, columns].mean())
            # HEC-HMS applies its bias grid to the unadjusted storm: the same ratio, from the unchanged grid.
            hms_ratio = bias[cells] / bias[source]
            hms_depth = float((storm.block.astype(np.float64).sum(axis=0)[rows, columns] * hms_ratio).mean())
            depth = sampled.basin_average_depth(j, placement, 1.0)
            assert abs(ours_depth - depth) <= FLOAT32_RELATIVE * depth
            assert abs(hms_depth - depth) <= FLOAT32_RELATIVE * depth
            assert np.array_equal(hms_ratio, isopercentile_ratio(normal, cells, source))


def test_a_uniform_power_of_two_grid_changes_nothing() -> None:
    catalog = sc.make_catalog()
    uniform = NormalGrid(sc.GRID, np.full(sc.GRID.shape, 8.0), 72.0, 0.01, "in")
    before = effects.run(catalog)
    after = effects.run(normalize_catalog(catalog, uniform, applied_by="stochastics").catalog)
    assert bits(before["enumeration"].sorted_depths) == bits(after["enumeration"].sorted_depths)
    assert before["diagnostics"].c_geom_empirical == after["diagnostics"].c_geom_empirical
    assert bits(before["strata"].realized_boundaries) == bits(after["strata"].realized_boundaries)
    assert before["calibration"].calibrated_rate == after["calibration"].calibrated_rate


def test_the_pins_cover_the_matrix() -> None:
    assert sorted(pins()) == sorted(effects.case_key(d, p) for d, p in sc.MATRIX)
