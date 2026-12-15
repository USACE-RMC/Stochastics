"""The post-processor's event table: the join with a recipe, the channel matrix, the adapters and side tables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import recipe_fixtures as fx
from stochastics.postprocess.table import (
    CHANNEL_MISSING,
    CHANNEL_NONE,
    CHANNEL_ROUTED,
    CHANNEL_SKIPPED_DRAW,
    CHANNEL_SKIPPED_MASS,
    CatalogYears,
    EventTable,
    YearTable,
)
from stochastics.recipe import EventStatus
from stochastics.recipe.views import recipe_from_sst_event_log
from stochastics.responses import ResponseMetadata, ResponseStatus, ResponsesValidationError, ResponseTable, \
    RoutedResponses
from stochastics.responses.legacy import responses_from_event_log

TARGETS = {"Dam/Outflow": {"units": "cfs", "harvest": "peak"}}


def _responses(recipe, *, fingerprint: str | None = None, **changes: Any) -> RoutedResponses:
    """One target's responses for every event of a recipe: routed rows valued, skipped rows not routed."""
    events = recipe.events()
    n = events.rows
    status = np.where(events["status"] == EventStatus.ROUTE, ResponseStatus.ROUTED, ResponseStatus.NOT_ROUTED)
    columns: dict[str, Any] = {
        "event_index": events["event_index"], "realization_id": events["realization_id"],
        "target_id": np.array(["Dam/Outflow"] * n, dtype=object),
        "value": np.where(status == 0, 100.0 + np.arange(n), np.nan), "status": status.astype(np.int8)}
    columns.update(changes)
    metadata = ResponseMetadata(recipe_fingerprint=fingerprint or recipe.fingerprint, model="example-model",
                                model_identity="a" * 64, targets=TARGETS, generator="stochastics",
                                generator_version="0.3.0")
    return RoutedResponses(metadata, ResponseTable(columns))


# -- the join ------------------------------------------------------------------------------------------------------

def test_from_recipe_keeps_the_manifest_identity_and_the_event_order() -> None:
    # Arrange
    recipe = fx.mode2_recipe()

    # Act
    table = EventTable.from_recipe(recipe, _responses(recipe))

    # Assert
    assert table.targets == ("Dam/Outflow",)
    assert table.recipe_fingerprint == recipe.fingerprint
    assert (table.design, table.mode, table.weight_scope) == ("rainfall-frequency", "PointEstimate",
                                                              "fixed-quota-event")
    np.testing.assert_array_equal(table.event_index, np.arange(6))
    np.testing.assert_array_equal(table.channel[:, 0], [CHANNEL_ROUTED, CHANNEL_SKIPPED_MASS] + [CHANNEL_ROUTED] * 4)
    np.testing.assert_array_equal(table.stratum_mass, [0.8, 0.8, 0.8, 0.2, 0.2, 0.2])
    assert np.isnan(table.values[1, 0]) and table.values[0, 0] == 100.0


def test_from_recipe_refuses_responses_of_another_recipe() -> None:
    # Arrange
    recipe = fx.mode2_recipe()

    # Act / Assert
    with pytest.raises(ResponsesValidationError) as caught:
        EventTable.from_recipe(recipe, _responses(recipe, fingerprint="b" * 64))
    assert caught.value.code == "recipe-mismatch"


def test_from_recipe_refuses_a_realization_mismatch() -> None:
    # Arrange
    recipe = fx.full_uncertainty_recipe()
    realizations = recipe.events()["realization_id"].copy()
    realizations[0] = 2

    # Act / Assert
    with pytest.raises(ResponsesValidationError) as caught:
        EventTable.from_recipe(recipe, _responses(recipe, realization_id=realizations))
    assert caught.value.code == "realization-mismatch"


def test_from_recipe_carries_full_uncertainty_realizations() -> None:
    # Arrange
    recipe = fx.full_uncertainty_recipe(realizations=3, events=4)

    # Act
    table = EventTable.from_recipe(recipe, _responses(recipe))

    # Assert
    np.testing.assert_array_equal(table.realizations, [0, 1, 2])
    assert table.realization_rows(1) == slice(4, 8)
    assert table.realization_lambda is None and np.isnan(table.realization_rate(1))


@pytest.mark.parametrize(("recipe_status", "response_status", "value", "channel"), [
    (0, 0, 5.0, CHANNEL_ROUTED),
    (0, 0, np.nan, CHANNEL_MISSING),
    (0, 2, np.nan, CHANNEL_MISSING),
    (2, 1, np.nan, CHANNEL_SKIPPED_DRAW),
    (3, 1, np.nan, CHANNEL_NONE),
])
def test_status_matrix_maps_each_pair_to_its_channel(recipe_status: int, response_status: int, value: float,
                                                     channel: int) -> None:
    # Arrange: the storm-transposition fixture's first row takes the statuses under test (the analytic skip,
    # recipe status 1, belongs to the Mode 2 recipe of the first test).
    log = fx.sst_log()
    if recipe_status == 2:
        log["skipped"] = np.array([True, False, False, False, False, False])
    if recipe_status == 3:
        log["skipped"] = np.array([True, False, False, False, False, False])
        log["weights"] = np.array([0.0, 0.2, 0.2, 0.2, 0.2, 0.2])
    recipe = recipe_from_sst_event_log(log, design="sst-uniform", grid=fx.GRID, catalog_fingerprint=fx.FINGERPRINT,
                                       lambda_basin=2.0, master_seed=1, generator="stochastics",
                                       generator_version="0.3.0")
    responses = responses_from_event_log(log, recipe, model="engine", model_identity="a" * 64, generator="stochastics",
                                         generator_version="0.3.0")
    table = responses.table.columns
    statuses = np.asarray(table["status"]).copy()
    values = np.asarray(table["value"]).copy()
    statuses[0] = response_status
    values[0] = value
    edited = RoutedResponses(responses.metadata, ResponseTable({**table, "status": statuses, "value": values}))

    # Act
    joined = EventTable.from_recipe(recipe, edited)

    # Assert
    assert joined.channel[0, 0] == channel
    assert joined.lambda_basin == 2.0


# -- arrays and an exported event log --------------------------------------------------------------------------------

def test_from_arrays_marks_nan_routed_cells_missing_and_clears_values_outside_routed_cells() -> None:
    # Act
    table = EventTable.from_arrays([1.0, np.nan, 3.0, 4.0], [0.25] * 4,
                                   channel=[CHANNEL_ROUTED, CHANNEL_ROUTED, CHANNEL_SKIPPED_MASS, CHANNEL_ROUTED])

    # Assert
    np.testing.assert_array_equal(table.channel[:, 0], [CHANNEL_ROUTED, CHANNEL_MISSING, CHANNEL_SKIPPED_MASS,
                                                        CHANNEL_ROUTED])
    assert np.isnan(table.values[2, 0])
    assert table.missing_count().tolist() == [1]


@pytest.mark.parametrize(("change", "message"), [
    ({"event_index": [0, 2, 1]}, "strictly ascending"),
    ({"realization_id": [0, 1, 0]}, "contiguous"),
    ({"weight": [0.5, -0.1, 0.6]}, "non-negative"),
    ({"channel": [0, 7, 0]}, "channel codes"),
    ({"mode": "Other"}, "mode"),
])
def test_from_arrays_refuses_each_violated_rule(change: dict[str, Any], message: str) -> None:
    # Arrange
    arguments: dict[str, Any] = {"values": [1.0, 2.0, 3.0], "weight": [0.2, 0.3, 0.5]}
    arguments.update(change)

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        EventTable.from_arrays(**arguments)


@pytest.mark.parametrize(("skip_channel", "expected"), [("mass", CHANNEL_SKIPPED_MASS), ("draw", CHANNEL_SKIPPED_DRAW)])
def test_from_event_log_maps_skips_to_the_driver_channel(skip_channel: str, expected: int) -> None:
    # Arrange
    log = fx.sst_log(rows=6, realizations=2)
    log["skipped"] = np.array([False, True, False, False, False, True])
    log["failed"] = np.array([False, False, True, False, False, False])
    log["weights"] = np.array([1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 0.0])

    # Act
    table = EventTable.from_event_log(log, skip_channel=skip_channel, mode="FullUncertainty")

    # Assert
    assert table.targets == ("Outlet/Outflow", "Confluence/Outflow")
    np.testing.assert_array_equal(table.event_index, np.arange(6))
    assert table.channel[1, 0] == expected
    assert table.channel[2, 1] == CHANNEL_MISSING
    assert table.channel[5, 0] == (CHANNEL_SKIPPED_MASS if skip_channel == "mass" else CHANNEL_NONE)
    np.testing.assert_array_equal(table.realizations, [0, 1])


def test_from_event_log_refuses_an_unknown_skip_channel() -> None:
    with pytest.raises(ValueError, match="skip_channel"):
        EventTable.from_event_log(fx.sst_log(), skip_channel="other")


def test_target_column_accepts_ids_and_indices_and_refuses_unknown_ones() -> None:
    # Arrange
    table = EventTable.from_arrays(np.ones((2, 2)), [0.5, 0.5], targets=["a", "b"])

    # Act / Assert
    assert table.target_column("b") == 1 and table.target_column(0) == 0
    with pytest.raises(KeyError):
        table.target_column("c")
    with pytest.raises(KeyError):
        table.target_column(2)


def test_columns_are_read_only() -> None:
    table = EventTable.from_arrays([1.0], [1.0])
    with pytest.raises(ValueError):
        table.weight[0] = 2.0


# -- side tables ---------------------------------------------------------------------------------------------------

def test_year_table_reads_the_declared_count_or_the_largest_year() -> None:
    # Arrange
    declared = EventTable.from_arrays([1.0, 2.0], [1.0, 1.0], year_id=[0, 3], synthetic_years=6)
    inferred = EventTable.from_arrays([1.0, 2.0], [1.0, 1.0], year_id=[0, 3])

    # Act / Assert
    assert YearTable.from_table(declared).years == 6
    assert YearTable.from_table(inferred).years == 4
    with pytest.raises(ValueError):
        YearTable.from_table(EventTable.from_arrays([1.0], [1.0]))
    with pytest.raises(ValueError):
        YearTable.from_table(EventTable.from_arrays([1.0], [1.0], year_id=[5], synthetic_years=3))


def test_catalog_years_counts_storms_per_complete_year_and_blocks_storms() -> None:
    # Act
    years = CatalogYears.from_storm_years([2001, 2002, 2003, 2005], [2001, 2001, 2003, 2004, 2005])

    # Assert
    np.testing.assert_array_equal(years.storm_counts, [2, 0, 1, 1])
    np.testing.assert_array_equal(years.block_of_storm(), [0, 0, 2, -1, 3])
    assert years.count == 4
    with pytest.raises(ValueError):
        CatalogYears(np.array([2002, 2001]), np.array([0, 0]), np.array([], dtype=np.int64))


def test_catalog_years_from_history_carry_the_catalogs_nominal_mark_law() -> None:
    # The nominal mark law of the catalog storms is its selection law q_j = a_j s_j / sum(a s): non-uniform exposure
    # (10 and 20 years) and selection weights both move it off uniform, so E_f[m] must read it.
    from stochastics.catalog.observation import CatalogObservationHistory, CatalogObservationYear
    from transposition.test_depth_table import make_kernels

    catalog = make_kernels().catalog
    history = CatalogObservationHistory(catalog, [CatalogObservationYear(y, "complete", "archive-v1", "mask-v1",
                                                                         "audited") for y in (2000, 2001, 2002)])
    for source in (catalog, catalog.with_selection_weights([1.0, 3.0], source="fit")):
        years = CatalogYears.from_history(history, source)
        q = source.selection_probabilities
        np.testing.assert_array_equal(years.storm_weights, q)
        m = np.array([2, 0, 1])
        assert years.mark_law_mean(m) == pytest.approx(q[0] * 2 + q[1] * 0)
