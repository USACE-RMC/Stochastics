"""The circular jackknife by reweighting: the complete-year jackknife's deletions, rows and influence."""

from __future__ import annotations

import numpy as np
import pytest
from uncertainty_world import complete_year_world

from stochastics.postprocess import measures
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty import jackknife


def _pairs():
    """The complete-year world's pair table and year universe."""
    curve = complete_year_world().curve
    depth_table = curve.depth_table
    table = EventTable.from_arrays(depth_table.depths, depth_table.nominal_probabilities,
                                   storm_id=depth_table.storm_indices, lambda_basin=curve.arrival_rate)
    years = CatalogYears.from_storm_years(curve.history.complete_years,
                                          [s.storm_date.year for s in depth_table.catalog.storms])
    return table, years


def test_jackknife_columns_and_refusals() -> None:
    table, years = _pairs()
    result = jackknife.circular_jackknife(table, measures.EnumeratedPairs(), years, aeps=[0.5, 0.1, 0.02], d=5, experimental=True)
    assert result.rows.shape == (3, 10) and len(result.statuses) == 3
    np.testing.assert_array_equal(result.column("aep"), [0.5, 0.1, 0.02])
    assert bool(np.all(result.column("upper_enforced")[np.isfinite(result.column("upper_enforced"))]
                       <= result.maximum))
    with pytest.raises(ValueError):
        jackknife.circular_jackknife(table, measures.EnumeratedPairs(), years, aeps=[0.5], d=1, experimental=True)
