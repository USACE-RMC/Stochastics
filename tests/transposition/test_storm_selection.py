"""Historic storm selection: the significance threshold, the max-min diversity rule, the catalog adapter."""

from __future__ import annotations

import json
import math
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.storm_selection import (
    StormCandidate,
    basin_scan_annual_maxima,
    catalog_annual_maxima,
    catalog_storm_candidates,
    select_diverse_storms,
    select_historic_storms,
    significance_threshold,
)

# -- significance --------------------------------------------------------------------------------------------------


def test_empirical_threshold_is_the_weibull_quantile() -> None:
    # n = 19 places the 0.9 quantile exactly on the 18th order statistic: 18 / (19 + 1) = 0.9.
    maxima = [float(v) for v in range(19, 0, -1)]
    threshold = significance_threshold(maxima)
    assert threshold.depth == pytest.approx(18.0, rel=1e-14)
    assert threshold.method == "empirical" and threshold.zero_years == 0 and threshold.record_years == 19.0
    # Between order statistics the quantile interpolates linearly in probability: n = 24, p = 0.9 sits at
    # position 22.5, halfway between the 22nd and 23rd values.
    assert significance_threshold(np.arange(1.0, 25.0) * 2.0).depth == pytest.approx(45.0, rel=1e-14)


def test_short_records_hold_the_largest_maximum_and_note_it() -> None:
    threshold = significance_threshold([3.0, 1.0, 2.0, 4.0])
    assert threshold.depth == 4.0 and "largest annual maximum" in threshold.details["note"]


def test_gev_lmoments_threshold_matches_the_closed_form_quantile() -> None:
    from pynumerics.distributions import GeneralizedExtremeValue

    sample = [31.2, 45.0, 27.9, 52.3, 38.8, 61.0, 33.4, 41.7, 29.5, 47.6, 36.1, 55.9, 40.2, 34.8, 44.4]
    threshold = significance_threshold(sample, method="gev_lmoments")
    gev = GeneralizedExtremeValue(threshold.details["location"], threshold.details["scale"],
                                  threshold.details["shape_hosking"])
    assert threshold.depth == pytest.approx(gev.inverse_cdf(0.9), rel=1e-14)
    kappa = threshold.details["shape_hosking"]
    closed = (threshold.details["location"]
              + threshold.details["scale"] / kappa * (1.0 - (-math.log(0.9)) ** kappa))
    assert threshold.depth == pytest.approx(closed, rel=1e-10)
    with pytest.raises(ValueError, match="zero depth"):
        significance_threshold(sample + [0.0], method="gev_lmoments")


@pytest.mark.parametrize("maxima, kwargs, match", [
    ([1.0, 2.0], {}, "three"),
    ([1.0, 2.0, -1.0], {}, "nonnegative"),
    ([1.0, 2.0, 3.0], {"return_period": 1.0}, "exceed 1"),
    ([1.0, 2.0, 3.0], {"method": "hazen"}, "method"),
])
def test_threshold_refusals(maxima: list[float], kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        significance_threshold(maxima, **kwargs)


# -- diversity -----------------------------------------------------------------------------------------------------


def candidate(storm_id: int, depth: float, wet: float, east: float, month: int) -> StormCandidate:
    """A candidate with its centroid offset east of the basin."""
    return StormCandidate(storm_id, depth, wet, (east, 0.0), month, label=f"storm {storm_id}")


def flat_threshold(depth: float, years: float = 40.0) -> object:
    """A significance threshold of a fixed depth (40 equal years at that depth give it exactly)."""
    return significance_threshold([depth] * int(years), record_years=years)


def test_first_storm_is_the_deepest_significant_and_ties_break_by_identifier() -> None:
    storms = [candidate(3, 90.0, 24.0, 0.0, 5), candidate(1, 90.0, 24.0, 0.0, 5), candidate(2, 10.0, 24.0, 0.0, 5)]
    result = select_diverse_storms(storms, flat_threshold(50.0), count=1)
    assert [s.candidate.storm_id for s in result.selected] == [1]
    assert result.selected[0].reason == "deepest significant" and math.isnan(result.selected[0].diversity_score)


def test_greedy_max_min_matches_a_hand_computation() -> None:
    # Duration span ln(4); centroid span 3; season normalized by 6 months.
    storms = [candidate(0, 100.0, 12.0, 0.0, 1), candidate(1, 95.0, 12.0, 0.0, 7), candidate(2, 90.0, 48.0, 3.0, 1),
              candidate(3, 85.0, 24.0, 1.0, 1), candidate(4, 30.0, 48.0, 3.0, 7)]
    result = select_diverse_storms(storms, flat_threshold(50.0), count=3)
    assert [s.candidate.storm_id for s in result.selected] == [0, 2, 1]
    second, third = result.selected[1], result.selected[2]
    assert dict(second.components) == pytest.approx({"duration": 1.0, "centroid": 1.0, "season": 0.0})
    assert second.diversity_score == pytest.approx(2.0 / 3.0, rel=1e-15)
    # Storm 1 is a season apart from storm 0 (1/3) and from storm 2 it is 1 + 1 + 1 over 3.
    assert third.diversity_score == pytest.approx(1.0 / 3.0, rel=1e-15)
    assert all(s.significant and s.reason.endswith("significant") for s in result.selected)
    assert result.significant_count == 4 and result.candidate_count == 5


def test_weights_change_the_choice() -> None:
    storms = [candidate(0, 100.0, 12.0, 0.0, 1), candidate(1, 95.0, 12.0, 0.0, 7), candidate(2, 90.0, 48.0, 3.0, 1)]
    by_season = select_diverse_storms(storms, flat_threshold(50.0), count=2,
                                      weights={"duration": 0.0, "centroid": 0.0, "season": 1.0})
    assert [s.candidate.storm_id for s in by_season.selected] == [0, 1]
    with pytest.raises(ValueError, match="Unknown weight"):
        select_diverse_storms(storms, flat_threshold(50.0), weights={"size": 1.0})
    with pytest.raises(ValueError, match="nonnegative"):
        select_diverse_storms(storms, flat_threshold(50.0), weights={"duration": 0.0, "centroid": 0.0, "season": 0.0})


def test_too_few_significant_storms_are_filled_by_depth_and_flagged() -> None:
    storms = [candidate(i, depth, 24.0, 0.0, 6) for i, depth in enumerate([80.0, 40.0, 70.0, 20.0, 30.0, 60.0])]
    result = select_diverse_storms(storms, flat_threshold(65.0), count=5)
    assert [s.candidate.storm_id for s in result.selected] == [0, 2, 5, 1, 4]
    assert [s.significant for s in result.selected] == [True, True, False, False, False]
    assert result.selected[2].reason == "filled by depth rank (not significant)"
    assert result.selected[2].significance_ratio == pytest.approx(60.0 / 65.0, rel=1e-15)
    assert any("filled by depth rank" in w for w in result.warnings)


def test_short_record_and_too_few_candidates_warn() -> None:
    storms = [candidate(0, 80.0, 24.0, 0.0, 6)]
    result = select_diverse_storms(storms, flat_threshold(50.0, years=12.0), count=5)
    assert len(result.selected) == 1
    assert any("shorter than the 20-year minimum" in w for w in result.warnings)
    assert any("Only 1 candidate" in w for w in result.warnings)
    quiet = select_diverse_storms(storms, flat_threshold(50.0, years=12.0), count=1, minimum_record_years=10.0)
    assert quiet.warnings == ()


def test_to_dict_is_json_ready() -> None:
    storms = [candidate(0, 100.0, 12.0, 0.0, 1), candidate(1, 95.0, 12.0, 0.0, 7)]
    document = select_diverse_storms(storms, flat_threshold(50.0), count=2).to_dict()
    text = json.dumps(document, allow_nan=False)
    assert json.loads(text)["storms"][0]["diversity_score"] is None
    assert document["threshold"]["depth"] == 50.0 and document["storms"][1]["significance_ratio"] == 1.9


@pytest.mark.parametrize("kwargs, match", [({"count": 0}, "count"), ({"count": True}, "count")])
def test_selection_refusals(kwargs: dict, match: str) -> None:
    storms = [candidate(0, 100.0, 12.0, 0.0, 1)]
    with pytest.raises(ValueError, match=match):
        select_diverse_storms(storms, flat_threshold(50.0), **kwargs)
    with pytest.raises(ValueError, match="distinct"):
        select_diverse_storms(storms * 2, flat_threshold(50.0))
    with pytest.raises(ValueError, match="At least one"):
        select_diverse_storms([], flat_threshold(50.0))


@pytest.mark.parametrize("kwargs", [{"depth": -1.0}, {"wet_hours": 0.0}, {"month": 13}, {"centroid_offset": (1.0,)}])
def test_candidate_refusals(kwargs: dict) -> None:
    fields = {"storm_id": 0, "depth": 1.0, "wet_hours": 1.0, "centroid_offset": (0.0, 0.0), "month": 1}
    fields.update(kwargs)
    with pytest.raises(ValueError):
        StormCandidate(**fields)


# -- catalog adapter -----------------------------------------------------------------------------------------------

GRID = Grid(0.0, 0.0, 2.0, 2.0, rows=9, columns=9, crs="TEST")
"""A 9 by 9 grid of 2-unit cells; the watershed is the centre cell (4, 4)."""


def spike_storm(row: int, column: int, depth: float, wet_steps: tuple[int, int], date: datetime,
                background: float = 0.0, steps: int = 8) -> CatalogStorm:
    """A whole-grid storm: ``depth`` at one cell spread evenly over the wet steps, plus a uniform background."""
    block = np.full((steps, GRID.rows, GRID.columns), background / steps, dtype=np.float32)
    first, last = wet_steps
    block[first:last + 1, row, column] += np.float32(depth / (last - first + 1))
    return CatalogStorm(block, 0, 0, 1.0, date, row, column, depth, 30.0)


def make_kernels(storms: list[CatalogStorm], record_years: float = 30.0) -> ResponseKernels:
    """Kernels over the centre-cell watershed with every grid cell a valid domain cell."""
    watershed = CellWeightMask(GRID, [GRID.flat_index(4, 4)], [1.0], 4.0)
    domain = CellWeightMask(GRID, range(GRID.cell_count), [1.0] * GRID.cell_count, 4.0 * GRID.cell_count)
    catalog = StormCatalog(GRID, storms, record_years, len(storms) / record_years, 24.0)
    return ResponseKernels(catalog, watershed, valid_placements(watershed, domain), [watershed]).prepare()


def test_catalog_candidates_read_depth_wet_period_centroid_and_month() -> None:
    storms = [spike_storm(4, 7, 40.0, (2, 5), datetime(1990, 3, 1), background=1.0),
              spike_storm(1, 4, 25.0, (0, 1), datetime(1991, 8, 9))]
    # A storm whose footprint (the lower-left 3 by 3 cells) misses the watershed is never read: no transposition.
    corner = np.zeros((8, 3, 3), dtype=np.float32)
    corner[2, 1, 1] = 90.0
    storms.append(CatalogStorm(corner, 0, 0, 1.0, datetime(1992, 5, 5), 1, 1, 90.0, 30.0))
    kernels = make_kernels(storms)
    native = catalog_storm_candidates(kernels, 2.0)
    radius = math.sqrt(4.0 / math.pi)
    first, second = native
    assert [c.storm_id for c in native] == [0, 1]
    assert {c.placement_index for c in native} == {GRID.flat_index(4, 4)}
    # At the native placement the centre cell holds only the background (1/8 a step): 2 steps = 0.25.
    assert first.depth == pytest.approx(0.25, rel=1e-6)
    expected_east = ((40.0 * 7 + 81.0 * 4) / 121.0 - 4.0) * 2.0 / radius
    assert first.centroid_offset[0] == pytest.approx(expected_east, rel=1e-6)
    assert first.centroid_offset[1] == pytest.approx(0.0, abs=1e-6)
    assert first.month == 3 and first.label == "1990-03-01" and first.wet_hours > 0.0
    assert second.centroid_offset == pytest.approx((0.0, -3.0 * 2.0 / radius), rel=1e-6)
    # The second storm is dry over the basin: depth zero, and a dry hyetograph's wet period is one step.
    assert second.depth == 0.0 and second.wet_hours == 1.0
    maxima, _ = catalog_annual_maxima(kernels, 2.0)
    assert maxima.size == 30 and maxima[0] == pytest.approx(0.25, rel=1e-6) and np.count_nonzero(maxima) == 1


def test_catalog_annual_maxima_zero_fill_and_selection() -> None:
    dates = [datetime(1990 + i, 1 + (5 * i) % 12, 10) for i in range(12)]
    storms = [spike_storm(4, 4, 10.0 + 3.0 * i, (1, 1 + i % 4), dates[i]) for i in range(12)]
    storms.append(spike_storm(4, 4, 5.0, (0, 0), datetime(1995, 2, 1)))
    kernels = make_kernels(storms, record_years=25.0)
    maxima, record_years = catalog_annual_maxima(kernels, 1.0)
    assert record_years == 25.0 and maxima.size == 25 and np.count_nonzero(maxima == 0.0) == 13
    result = select_historic_storms(kernels, 1.0)
    threshold = significance_threshold(maxima, record_years=25.0)
    assert result.threshold.depth == pytest.approx(threshold.depth, rel=1e-15)
    # 13 zero years and the twelve storm years: the 0.9 quantile sits 0.4 of the way from 18.5 to 22.
    assert threshold.depth == pytest.approx(18.5 + 0.4 * 3.5, rel=1e-12)
    assert [s.candidate.storm_id for s in result.selected] == [8, 4, 9, 10, 5]
    assert [s.significant for s in result.selected] == [True, True, False, False, False]
    assert result.settings["placement"] == "native"
    assert all(s.candidate.placement_index == GRID.flat_index(4, 4) for s in result.selected)
    assert any("filled by depth rank" in w for w in result.warnings)


def test_basin_scan_annual_maxima_reads_eligible_years() -> None:
    scan = SimpleNamespace(plan=SimpleNamespace(durations_h=(24, 72)), eligible_years=np.array([True, False, True]),
                           basin_maxima_mm=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    assert basin_scan_annual_maxima(scan, 72).tolist() == [2.0, 6.0]
    with pytest.raises(ValueError, match="not scanned"):
        basin_scan_annual_maxima(scan, 48)
