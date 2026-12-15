"""The water-year cell measure in the post-processor: assembly, the results columns it fills, and its diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pyarrow.parquet as pq
import pytest

from stochastics.postprocess import errors
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.diagnostics import (
    SAMPLING_DIAGNOSTICS_CONTRACT,
    SAMPLING_DIAGNOSTICS_VERSION,
    read_sampling_diagnostics,
    sampling_diagnostics,
    write_sampling_diagnostics,
)
from stochastics.postprocess.measures import WaterYearCells
from stochastics.postprocess.results import curves_table
from stochastics.postprocess.table import EventTable
from stochastics.sampling.cells import estimate_cells

RATE = 3.0
THETAS = np.array([1.0, 2.0, 4.0])


def _table(per_pseudo_year: int = 400, pseudo_years: int = 2, seed: int = 1) -> tuple[EventTable, np.ndarray]:
    """Two strata per pseudo-year (split at the median of the cell's law), cells laid as ``lay_cells`` lays them."""
    rng = np.random.default_rng(seed)
    cells = THETAS.size * pseudo_years
    year_id = np.repeat(np.arange(cells), per_pseudo_year)
    strata = np.tile(np.repeat([0, 1], per_pseudo_year // 2), cells)
    u = rng.random(year_id.size)
    u = np.where(strata == 0, 0.5 * u, 0.5 + 0.5 * u)
    theta = THETAS[year_id // pseudo_years]
    values = -theta * np.log1p(-u)
    weight = np.full(year_id.size, 0.5 / (per_pseudo_year // 2) / cells)
    table = EventTable.from_arrays(values, weight, targets=["outlet/peak"], stratum_id=strata, year_id=year_id,
                                   lambda_basin=RATE, synthetic_years=cells)
    return table, values


def test_the_measure_reproduces_the_cell_estimator_through_assemble() -> None:
    # Arrange
    table, values = _table()
    levels = np.array([1.0, 3.0, 6.0])
    measure = WaterYearCells(pseudo_years=2)

    # Act
    curve = assemble(table, measure, levels=levels, aeps=np.array([0.2, 0.05]))

    # Assert: the same arithmetic as estimate_cells with the layout's inputs
    year_id = np.asarray(table.year_id)
    expected = estimate_cells(year_id, values, levels, strata=np.asarray(table.stratum_id),
                              stratum_masses=np.array([0.5, 0.5]), rate=RATE,
                              groups=year_id[np.unique(year_id, return_index=True)[1]] // 2)
    np.testing.assert_allclose(curve.aep_at_level[0], expected.probability, rtol=1e-12)
    np.testing.assert_allclose(curve.standard_error[0], expected.standard_error, rtol=1e-12)
    np.testing.assert_allclose(curve.ess_annual[0], expected.ess_annual, rtol=1e-12)
    assert curve.measure == "water-year-cells"


def test_the_level_read_inverts_the_curve() -> None:
    # Arrange: a fine level grid, so the read AEP at the returned level is the requested AEP
    table, _ = _table(per_pseudo_year=2000)
    levels = np.linspace(0.0, 20.0, 401)

    # Act
    curve = assemble(table, WaterYearCells(pseudo_years=2), levels=levels, aeps=np.array([0.5, 0.1, 0.02]))

    # Assert
    read = np.interp(curve.level_at_aep[0], levels, curve.aep_at_level[0])
    np.testing.assert_allclose(read, [0.5, 0.1, 0.02], rtol=0.02)


def test_results_rows_carry_ess_annual_without_the_unavailable_flag() -> None:
    # Arrange
    table, _ = _table()
    curve = assemble(table, WaterYearCells(pseudo_years=2), levels=np.array([1.0, 3.0, 1e6]), aeps=np.array([0.1]))

    # Act
    rows = curves_table(curve).to_pydict()

    # Assert: interior levels carry ess_annual and drop bit 128; the level nobody exceeds keeps NaN and bit 128
    at_level = [i for i, axis in enumerate(rows["axis"]) if axis == "aep-at-level"]
    ess = [rows["ess_annual"][i] for i in at_level]
    flags = [rows["flags"][i] for i in at_level]
    assert all(math.isfinite(x) for x in ess[:2]) and math.isnan(ess[2])
    assert not flags[0] & errors.FLAG_ESS_ANNUAL_UNAVAILABLE
    assert flags[2] & errors.FLAG_ESS_ANNUAL_UNAVAILABLE
    np.testing.assert_allclose(ess[:2], curve.ess_annual[0][:2], rtol=1e-15)


def test_a_thin_budget_sets_the_plugin_bias_flag() -> None:
    # Arrange: 4 events a stratum, rate 8: the concave link's correction is large at the frequent levels
    table, _ = _table(per_pseudo_year=8)
    curve = assemble(table, WaterYearCells(pseudo_years=2, rate=8.0), levels=np.array([0.5, 2.0]),
                     aeps=np.array([0.5]))

    # Act
    rows = curves_table(curve).to_pydict()

    # Assert: the flag marks exactly the levels whose relative correction exceeds 5 %
    at_level = [i for i, axis in enumerate(rows["axis"]) if axis == "aep-at-level"]
    expected = curve.relative_plugin_correction[0] > 0.05
    flagged = np.array([bool(rows["flags"][i] & errors.FLAG_PLUGIN_BIAS) for i in at_level])
    assert np.array_equal(flagged, expected) and expected.any()


def test_annual_law_ignores_the_rate() -> None:
    # Arrange: one event a year
    table, values = _table()
    curve = assemble(table, WaterYearCells(pseudo_years=2, count_law="annual"), levels=np.array([2.0]),
                     aeps=np.array([0.5]))

    # Assert
    year_id = np.asarray(table.year_id)
    cell_share = [np.mean(values[year_id == c] > 2.0) for c in range(6)]
    assert curve.aep_at_level[0][0] == pytest.approx(np.mean(cell_share), rel=1e-12)


def test_missing_responses_are_refused() -> None:
    # Arrange
    table, values = _table()
    values = values.copy()
    values[3] = math.nan
    broken = EventTable.from_arrays(values, np.asarray(table.weight), targets=["outlet/peak"],
                                    stratum_id=np.asarray(table.stratum_id), year_id=np.asarray(table.year_id),
                                    lambda_basin=RATE, synthetic_years=6)

    # Act / Assert
    with pytest.raises(ValueError, match="missing"):
        assemble(broken, WaterYearCells(pseudo_years=2), levels=np.array([1.0]), aeps=np.array([0.5]))


def test_the_diagnostics_product_round_trips_and_joins_its_results(tmp_path) -> None:
    # Arrange
    table, _ = _table()
    diagnostics = sampling_diagnostics(table, WaterYearCells(pseudo_years=2))

    # Act
    path = write_sampling_diagnostics(tmp_path / "run", diagnostics, results_sha256="a" * 64,
                                      events_sha256="b" * 64, recipe_fingerprint="c" * 64)
    columns, metadata = read_sampling_diagnostics(path)

    # Assert: one row per pseudo-year cell, per cell and stratum, and the run; the join keys are recorded
    assert metadata["contract"] == SAMPLING_DIAGNOSTICS_CONTRACT
    assert metadata["version"] == SAMPLING_DIAGNOSTICS_VERSION
    assert metadata["results_sha256"] == "a" * 64 and metadata["events_sha256"] == "b" * 64
    assert set(columns) >= {"cell", "stratum", "events", "weight_sum", "ess", "ess_ratio", "max_weight_share",
                            "warning"}
    assert int(np.sum(np.asarray(columns["cell"]) == -1)) == 1
    assert pq.read_table(path).num_rows == 6 + 12 + 1
    assert write_sampling_diagnostics(tmp_path / "again", diagnostics, results_sha256="a" * 64,
                                      events_sha256="b" * 64, recipe_fingerprint="c" * 64).read_bytes() \
        == path.read_bytes()


def test_the_ordinary_measure_reads_exact_ratios_with_the_given_stratum_masses() -> None:
    # Arrange: unit exact ratios (plain stratified draws), two strata of mass one half each
    table, values = _table()
    ratios = EventTable.from_arrays(values, np.ones(values.size), targets=["outlet/peak"],
                                    stratum_id=np.asarray(table.stratum_id), year_id=np.asarray(table.year_id),
                                    lambda_basin=RATE, synthetic_years=table.synthetic_years,
                                    raw_weight=np.ones(values.size))
    levels = np.array([1.0, 3.0, 6.0])
    measure = WaterYearCells(pseudo_years=2, normalization="ordinary", stratum_masses=(0.5, 0.5))

    # Act
    curve = assemble(ratios, measure, levels=levels, aeps=np.array([0.2, 0.05]))

    # Assert: the ordinary estimate with the same layout; with unit ratios it equals the self-normalized one
    year_id = np.asarray(table.year_id)
    groups = year_id[np.unique(year_id, return_index=True)[1]] // 2
    expected = estimate_cells(year_id, values, levels, strata=np.asarray(table.stratum_id), stratum_masses=[0.5, 0.5],
                              rate=RATE, groups=groups, normalization="ordinary")
    plain = estimate_cells(year_id, values, levels, strata=np.asarray(table.stratum_id), stratum_masses=[0.5, 0.5],
                           rate=RATE, groups=groups)
    np.testing.assert_allclose(curve.aep_at_level[0], expected.probability, rtol=1e-12)
    np.testing.assert_allclose(expected.probability, plain.probability, rtol=1e-12)


def test_the_ordinary_measure_needs_raw_weights_and_matching_masses() -> None:
    # Arrange
    table, values = _table()
    ratios = EventTable.from_arrays(values, np.asarray(table.weight), targets=["outlet/peak"],
                                    stratum_id=np.asarray(table.stratum_id), year_id=np.asarray(table.year_id),
                                    lambda_basin=RATE, synthetic_years=table.synthetic_years,
                                    raw_weight=np.ones(values.size))
    # Act / Assert
    with pytest.raises(ValueError, match="raw_weight"):
        assemble(table, WaterYearCells(pseudo_years=2, normalization="ordinary"), levels=np.array([1.0]),
                 aeps=np.array([0.2]))
    with pytest.raises(ValueError, match="stratum_masses"):
        assemble(ratios, WaterYearCells(pseudo_years=2, normalization="ordinary", stratum_masses=(1.0,)),
                 levels=np.array([1.0]), aeps=np.array([0.2]))
    with pytest.raises(ValueError, match="normalization"):
        WaterYearCells(normalization="exact")


@pytest.mark.parametrize(("arguments", "message"), [({"rate": -1.0}, "rate must be finite and positive"),
                                                    ({"rate": 2.0, "count_law": "annual"}, "annual count law"),
                                                    ({"stratum_masses": (0.5, math.nan)}, "stratum_masses must")])
def test_the_measure_refuses_a_malformed_rate_or_masses(arguments, message) -> None:
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        WaterYearCells(**arguments)
