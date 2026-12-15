"""The stratified measure's precision reporting: simulation effective years and the sampling diagnostics.

The fixed-quota designs (the rainfall- and volume-frequency recipes) read the annual curve as a stratified sum,
``P(x) = sum_k P_k p_k(x)``, with the binomial variance ``sum_k P_k^2 p_k (1 - p_k) / (M_k - 1)``. The expectations
below are worked by hand from those two forms on small layouts.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import recipe_fixtures as fx
from stochastics.postprocess import errors
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.diagnostics import (
    read_sampling_diagnostics,
    sampling_diagnostics,
    write_sampling_diagnostics,
)
from stochastics.postprocess.measures import StratifiedAnnual
from stochastics.postprocess.results import curves_table
from stochastics.postprocess.table import EventTable
from stochastics.recipe import EventStatus
from stochastics.responses import ResponseMetadata, ResponseStatus, ResponseTable, RoutedResponses
from stochastics.sampling.cells import CELL_WARNING_DOMINANT, CELL_WARNING_EMPTY, stratum_diagnostics


def _two_bins() -> EventTable:
    """Masses 0.6 and 0.4, four events each, responses 1..4 and 5..8."""
    weights = np.r_[np.full(4, 0.15), np.full(4, 0.1)]
    return EventTable.from_arrays(np.arange(1.0, 9.0), weights, stratum_id=np.repeat([0, 1], 4),
                                  targets=["Dam/Outflow"], design="rainfall-frequency")


def test_stratified_rows_carry_the_simulation_effective_years() -> None:
    # Arrange: at x = 2.5, P = 0.6 (1/2) + 0.4 = 0.7 and Var = 0.36 (1/4) / 3 = 0.03, so P (1 - P) / Var = 7;
    # at x = 6.5, P = 0.2 and Var = 0.16 (1/4) / 3, so 12; nothing exceeds 10 and everything exceeds 0
    table = _two_bins()

    # Act
    curve = assemble(table, StratifiedAnnual(), levels=np.array([0.0, 2.5, 6.5, 10.0]), aeps=np.array([0.5]))

    # Assert
    np.testing.assert_allclose(curve.aep_at_level[0], [1.0, 0.7, 0.2, 0.0], rtol=1e-12)
    np.testing.assert_allclose(curve.ess_annual[0][1:3], [7.0, 12.0], rtol=1e-12)
    assert math.isnan(curve.ess_annual[0][0]) and math.isnan(curve.ess_annual[0][3])


def test_results_clear_the_unavailable_flag_only_where_ess_annual_is_computed() -> None:
    # Arrange
    table = _two_bins()
    curve = assemble(table, StratifiedAnnual(), levels=np.array([0.0, 2.5, 6.5, 10.0]), aeps=np.array([0.5]))

    # Act
    rows = curves_table(curve).to_pydict()

    # Assert: the interior levels drop bit 128; the ends and every level-at-aep row keep it
    flags = np.asarray(rows["flags"])
    axis = np.asarray(rows["axis"])
    at_level = flags[axis == "aep-at-level"]
    assert [bool(f & errors.FLAG_ESS_ANNUAL_UNAVAILABLE) for f in at_level] == [True, False, False, True]
    assert bool(np.all(flags[axis == "level-at-aep"] & errors.FLAG_ESS_ANNUAL_UNAVAILABLE))
    np.testing.assert_allclose(np.asarray(rows["ess_annual"])[axis == "aep-at-level"][1:3], [7.0, 12.0],
                               rtol=1e-12)


def test_ess_annual_leaves_every_other_column_unchanged() -> None:
    # Arrange
    table = _two_bins()
    levels, aeps = np.array([0.0, 2.5, 6.5, 10.0]), np.array([0.5, 0.1])

    # Act
    with_ess = curves_table(assemble(table, StratifiedAnnual(), levels=levels, aeps=aeps)).to_pydict()
    without = curves_table(assemble(table, StratifiedAnnual(standard_errors=False), levels=levels,
                                    aeps=aeps)).to_pydict()

    # Assert: without standard errors nothing is computed and every row keeps bit 128
    assert bool(np.all(np.isnan(without["ess_annual"])))
    assert bool(np.all(np.asarray(without["flags"]) & errors.FLAG_ESS_ANNUAL_UNAVAILABLE))
    for name in with_ess:
        if name in ("ess_annual", "flags", "standard_error"):
            continue
        np.testing.assert_array_equal(np.asarray(with_ess[name]), np.asarray(without[name]), err_msg=name)
    np.testing.assert_array_equal(np.asarray(with_ess["flags"]) | errors.FLAG_ESS_ANNUAL_UNAVAILABLE,
                                  np.asarray(without["flags"]))


def test_a_linked_stratified_curve_keeps_ess_annual_unavailable() -> None:
    # Arrange: the storm-transposition read (an annualizing rate) is outside this change
    table = EventTable.from_arrays(np.arange(1.0, 9.0), np.full(8, 0.125), stratum_id=np.repeat([0, 1], 4),
                                   lambda_basin=2.0)

    # Act
    curve = assemble(table, StratifiedAnnual(), levels=np.array([2.5]), aeps=np.array([0.5]))

    # Assert
    assert curve.ess_annual is None


def test_stratum_diagnostics_by_hand() -> None:
    # Arrange: bin 0 weights 0.1, 0.1, 0.1, 0.3 (Kish 0.36 / 0.12 = 3); bin 1 four of 0.1 (Kish 4); the run's
    # eight weights sum to 1 with squares 0.16, so Kish 6.25, and its largest share 0.3 exceeds max(0.1, 2/8)
    weights = np.array([0.1, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1, 0.1])
    strata = np.repeat([0, 1], 4)

    # Act
    columns = stratum_diagnostics(weights, strata)

    # Assert: one row a stratum, then the run; no cell layout, so cell is -1 throughout
    assert columns["cell"].tolist() == [-1, -1, -1]
    assert columns["stratum"].tolist() == [0, 1, -1]
    assert columns["events"].tolist() == [4, 4, 8]
    np.testing.assert_allclose(columns["weight_sum"], [0.6, 0.4, 1.0], rtol=1e-12)
    np.testing.assert_allclose(columns["ess"], [3.0, 4.0, 6.25], rtol=1e-12)
    np.testing.assert_allclose(columns["ess_ratio"], [0.75, 1.0, 0.78125], rtol=1e-12)
    np.testing.assert_allclose(columns["max_weight_share"], [0.5, 0.25, 0.3], rtol=1e-12)
    assert columns["warning"].tolist() == [0, 0, CELL_WARNING_DOMINANT]


def test_stratum_diagnostics_list_an_empty_declared_stratum() -> None:
    # Act
    columns = stratum_diagnostics(np.full(4, 0.25), np.array([0, 0, 2, 2]), stratum_count=3)

    # Assert
    assert columns["stratum"].tolist() == [0, 1, 2, -1]
    assert columns["events"].tolist() == [2, 0, 2, 4]
    assert columns["warning"][1] == CELL_WARNING_EMPTY
    with pytest.raises(ValueError, match="stratum_count"):
        stratum_diagnostics(np.full(4, 0.25), np.array([0, 0, 2, 2]), stratum_count=2)


def test_the_diagnostics_product_of_a_stratified_run(tmp_path) -> None:
    # Arrange
    table = _two_bins()

    # Act
    diagnostics = sampling_diagnostics(table, StratifiedAnnual())
    path = write_sampling_diagnostics(tmp_path / "run", diagnostics, results_sha256="a" * 64,
                                      events_sha256="b" * 64, recipe_fingerprint="c" * 64)
    columns, metadata = read_sampling_diagnostics(path)

    # Assert
    assert metadata["measure"] == "stratified-annual" and metadata["pseudo_years"] == 0
    assert columns["cell"].tolist() == [-1, -1, -1] and columns["stratum"].tolist() == [0, 1, -1]
    np.testing.assert_allclose(columns["ess"], [4.0, 4.0, 1.0 / (4 * 0.15 ** 2 + 4 * 0.1 ** 2)], rtol=1e-12)


def test_stratified_diagnostics_refuse_ensembles_and_unassigned_events() -> None:
    # Arrange
    ensemble = EventTable.from_arrays(np.arange(1.0, 9.0), np.full(8, 0.25), realization_id=np.repeat([0, 1], 4),
                                      mode="FullUncertainty")
    unassigned = EventTable.from_arrays(np.arange(1.0, 5.0), np.full(4, 0.25), stratum_id=np.array([0, 0, -1, 1]))

    # Act / Assert
    with pytest.raises(ValueError, match="single pass"):
        sampling_diagnostics(ensemble, StratifiedAnnual())
    with pytest.raises(ValueError, match="stratum"):
        sampling_diagnostics(unassigned, StratifiedAnnual())


def test_a_mode2_recipe_reports_its_precision_and_bins() -> None:
    # Arrange: the bounded Mode 2 recipe joined to responses
    recipe = fx.mode2_recipe()
    events = recipe.events()
    n = events.rows
    status = np.where(events["status"] == EventStatus.ROUTE, ResponseStatus.ROUTED, ResponseStatus.NOT_ROUTED)
    columns = {"event_index": events["event_index"], "realization_id": events["realization_id"],
               "target_id": np.array(["Dam/Outflow"] * n, dtype=object),
               "value": np.where(status == 0, 100.0 + np.arange(n), np.nan), "status": status.astype(np.int8)}
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="example-model", model_identity="a" * 64,
                                targets={"Dam/Outflow": {"units": "cfs", "harvest": "peak"}}, generator="stochastics",
                                generator_version="0.3.0")
    table = EventTable.from_recipe(recipe, RoutedResponses(metadata, ResponseTable(columns)))

    # Act
    curve = assemble(table, StratifiedAnnual(), level_nodes=12)
    diagnostics = sampling_diagnostics(table, StratifiedAnnual())

    # Assert: ess_annual is P (1 - P) / SE^2 wherever the estimate is interior with a positive error
    p, se = curve.aep_at_level[0], curve.standard_error[0]
    interior = (p > 0) & (p < 1) & np.isfinite(se) & (se > 0)
    np.testing.assert_allclose(curve.ess_annual[0][interior], p[interior] * (1 - p[interior]) / se[interior] ** 2,
                               rtol=1e-15)
    assert bool(np.all(np.isnan(curve.ess_annual[0][~interior])))
    strata = np.unique(np.asarray(events["stratum_id"]))
    assert diagnostics["columns"]["stratum"].tolist() == [*strata.tolist(), -1]
    assert int(diagnostics["columns"]["events"][-1]) == n
