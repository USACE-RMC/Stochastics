"""Routed responses: the table, its Parquet form, the legacy adapters and the join with a recipe."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import recipe_fixtures as fx
from stochastics.recipe import EventStatus
from stochastics.recipe.views import recipe_from_sst_event_log
from stochastics.responses import (
    ResponseMetadata,
    ResponseStatus,
    ResponsesValidationError,
    ResponseTable,
    RoutedResponses,
    join,
)
from stochastics.responses.join import (
    CHANNEL_MISSING,
    CHANNEL_NONE,
    CHANNEL_ROUTED,
    CHANNEL_SKIPPED_DRAW,
    CHANNEL_SKIPPED_MASS,
    RESPONSE_ABSENT,
)
from stochastics.responses.legacy import responses_from_event_log, responses_from_legacy, target_id
from stochastics.responses.parquet import read_responses, write_responses
from stochastics.results import responses_table

TARGETS = {"Dam/Outflow": {"units": "cfs", "harvest": "peak"}, "Dam/Elevation": {"units": "ft", "harvest": "peak"}}


def _metadata(recipe, **overrides: Any) -> ResponseMetadata:
    fields: dict[str, Any] = dict(recipe_fingerprint=recipe.fingerprint, model="example-model",
                                  model_identity="a" * 64, targets=TARGETS, generator="stochastics",
                                  generator_version="0.3.0")
    fields.update(overrides)
    return ResponseMetadata(**fields)


def _responses(recipe, *, drop: int | None = None, **changes: Any) -> RoutedResponses:
    """Long responses for every event and both targets: routed rows valued, skipped rows not routed."""
    events = recipe.events()
    n = events.rows
    status = np.where(events["status"] == EventStatus.ROUTE, ResponseStatus.ROUTED, ResponseStatus.NOT_ROUTED)
    outflow = np.where(status == 0, 100.0 + np.arange(n), np.nan)
    columns: dict[str, Any] = {
        "event_index": np.concatenate([events["event_index"]] * 2),
        "realization_id": np.concatenate([events["realization_id"]] * 2),
        "target_id": np.array(["Dam/Outflow"] * n + ["Dam/Elevation"] * n, dtype=object),
        "value": np.concatenate([outflow, outflow / 10.0]),
        "status": np.concatenate([status, status]).astype(np.int8),
        "aux__pool_elevation": np.concatenate([np.linspace(500, 510, n)] * 2),
    }
    columns.update(changes)
    if drop is not None:
        keep = np.ones(2 * n, dtype=bool)
        keep[drop] = False
        columns = {k: np.asarray(v)[keep] for k, v in columns.items()}
    return RoutedResponses(_metadata(recipe), ResponseTable(columns))


# -- the table ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("changes", "code"), [
    ({"status": np.array([0, 3])}, "column-domain"),
    ({"value": np.array([1.0, 2.0]), "status": np.array([0, 1])}, "column-domain"),
    ({"event_index": np.array([4, 4]), "target_id": np.array(["A/Outflow", "A/Outflow"], dtype=object)},
     "duplicate-response"),
    ({"target_id": np.array(["", "A"], dtype=object)}, "column-domain"),
    ({"event_index": np.array([-1, 0])}, "column-domain"),
])
def test_response_table_refuses_each_violated_rule(changes: dict[str, Any], code: str) -> None:
    columns: dict[str, Any] = {"event_index": np.array([0, 1]), "realization_id": np.array([0, 0]),
                               "target_id": np.array(["A/Outflow", "A/Outflow"], dtype=object),
                               "value": np.array([1.0, np.nan]), "status": np.array([0, 1])}
    columns.update(changes)
    with pytest.raises(ResponsesValidationError) as error:
        ResponseTable(columns)
    assert error.value.code == code


def test_metadata_requires_a_fingerprint_and_described_targets() -> None:
    recipe = fx.mode2_recipe()
    with pytest.raises(ResponsesValidationError, match="recipe_fingerprint"):
        _metadata(recipe, recipe_fingerprint="abc")
    with pytest.raises(ResponsesValidationError, match="units"):
        _metadata(recipe, targets={"Dam/Outflow": {"harvest": "peak"}})
    with pytest.raises(ResponsesValidationError) as error:
        RoutedResponses(_metadata(recipe, targets={"Dam/Outflow": TARGETS["Dam/Outflow"]}),
                        _responses(recipe).table)
    assert error.value.code == "target-undeclared"


# -- Parquet ------------------------------------------------------------------------------------------------------

def test_parquet_round_trip_is_byte_identical_and_chunks_concatenate(tmp_path: Path) -> None:
    # Arrange
    recipe = fx.mode2_recipe()
    responses = _responses(recipe)
    half = responses.table.rows // 2

    # Act
    digest = write_responses(tmp_path / "all.responses.parquet", responses)
    restored = read_responses(tmp_path / "all.responses.parquet")
    again = write_responses(tmp_path / "again.responses.parquet", restored)
    write_responses(tmp_path / "a.parquet", RoutedResponses(responses.metadata, responses.table.take(slice(0, half))))
    write_responses(tmp_path / "b.parquet", RoutedResponses(responses.metadata,
                                                            responses.table.take(slice(half, None))))
    chunked = read_responses([tmp_path / "a.parquet", tmp_path / "b.parquet"])

    # Assert
    assert digest == again
    assert restored.table.equals(responses.table)
    assert restored.metadata.to_strings() == responses.metadata.to_strings()
    assert chunked.table.equals(responses.table)


def test_reader_accepts_the_wide_twin(tmp_path: Path) -> None:
    # Arrange
    import pyarrow as pa
    import pyarrow.parquet as pq
    recipe = fx.mode2_recipe()
    events = recipe.events()
    status = np.where(events["status"] == 0, 0, 1).astype(np.int8)
    outflow = np.where(status == 0, 100.0 + np.arange(events.rows), np.nan)
    table = pa.table({"event_index": events["event_index"], "realization_id": events["realization_id"],
                      "value__Dam/Outflow": outflow, "value__Dam/Elevation": outflow / 10.0, "status": status},
                     metadata=_metadata(recipe).to_strings())
    pq.write_table(table, tmp_path / "wide.parquet")

    # Act
    responses = read_responses(tmp_path / "wide.parquet")

    # Assert
    assert responses.table.target_ids == ("Dam/Outflow", "Dam/Elevation")
    joined = join(recipe, responses)
    np.testing.assert_array_equal(joined.values[:, 0], np.where(status == 0, outflow, np.nan))


def test_reader_refuses_another_contract_and_mixed_chunk_metadata(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    recipe = fx.mode2_recipe()
    responses = _responses(recipe)
    write_responses(tmp_path / "a.parquet", responses)
    write_responses(tmp_path / "b.parquet", RoutedResponses(_metadata(recipe, model="hec-hms"), responses.table))
    with pytest.raises(ResponsesValidationError) as error:
        read_responses([tmp_path / "a.parquet", tmp_path / "b.parquet"])
    assert error.value.code == "chunk-metadata"
    strings = _metadata(recipe).to_strings()
    strings["version"] = "2.0"
    pq.write_table(pa.table({"event_index": [0]}, metadata=strings), tmp_path / "future.parquet")
    with pytest.raises(ResponsesValidationError) as error:
        read_responses(tmp_path / "future.parquet")
    assert error.value.code == "contract"


# -- the join -----------------------------------------------------------------------------------------------------

def test_join_lays_out_values_weights_strata_and_channels() -> None:
    # Arrange: event 1 is an analytic skip (recipe status 1).
    recipe = fx.mode2_recipe()

    # Act
    joined = join(recipe, _responses(recipe))

    # Assert
    assert joined.targets == ("Dam/Outflow", "Dam/Elevation")
    assert joined.values.shape == (6, 2)
    np.testing.assert_array_equal(joined.channel[:, 0], [CHANNEL_ROUTED, CHANNEL_SKIPPED_MASS, 0, 0, 0, 0])
    assert np.isnan(joined.values[1]).all()
    np.testing.assert_array_equal(joined.stratum_mass, [0.8] * 3 + [0.2] * 3)
    np.testing.assert_array_equal(joined.tiebreak, np.arange(6))
    np.testing.assert_array_equal(joined.weight, recipe.events()["weight"])
    assert joined.weight_scope == "fixed-quota-event" and joined.mode == "PointEstimate"
    np.testing.assert_array_equal(joined.storm_id, -1)
    assert np.isnan(joined.multiplier).all()
    np.testing.assert_array_equal(joined.missing_count(), [0, 0])


def test_join_reads_failed_nan_and_absent_responses_as_missing() -> None:
    # Arrange: event 0 fails on the outflow, event 2's outflow is NaN, event 3 has no outflow row at all.
    recipe = fx.mode2_recipe()
    base = _responses(recipe)
    status = base.table["status"].copy()
    value = base.table["value"].copy()
    status[0] = ResponseStatus.FAILED
    value[2] = np.nan
    responses = _responses(recipe, status=status, value=value, drop=3)

    # Act
    joined = join(recipe, responses)

    # Assert
    np.testing.assert_array_equal(joined.channel[:, 0], [CHANNEL_MISSING, CHANNEL_SKIPPED_MASS, CHANNEL_MISSING,
                                                         CHANNEL_MISSING, CHANNEL_ROUTED, CHANNEL_ROUTED])
    assert joined.response_status[3, 0] == RESPONSE_ABSENT
    assert np.isnan(joined.values[[0, 2, 3], 0]).all()
    np.testing.assert_array_equal(joined.missing_count(), [3, 0])
    with pytest.raises(ResponsesValidationError) as error:
        join(recipe, responses, require_complete=True)
    assert error.value.code == "response-missing"


def test_join_maps_every_recipe_status_to_its_channel() -> None:
    # Arrange: a captured storm-transposition recipe with a minimum-depth skip and an empty-band zero mass.
    log = fx.sst_log()
    log["skipped"] = np.array([False, True, False, True, True, True])
    log["weights"] = np.array([0.25, 0.25, 0.25, 0.0, 0.25, 0.0])
    recipe = recipe_from_sst_event_log(log, design="sst-uniform", grid=fx.GRID, catalog_fingerprint=fx.FINGERPRINT,
                                       lambda_basin=2.0, master_seed=1, generator="stochastics",
                                       generator_version="0.3.0")
    responses = responses_from_event_log(log, recipe, model="engine", model_identity="b" * 64, generator="stochastics",
                                         generator_version="0.3.0")

    # Act
    joined = join(recipe, responses)

    # Assert
    assert recipe.events()["status"].tolist() == [0, 2, 0, 3, 2, 3]
    np.testing.assert_array_equal(joined.channel[:, 0], [CHANNEL_ROUTED, CHANNEL_SKIPPED_DRAW, CHANNEL_ROUTED,
                                                         CHANNEL_NONE, CHANNEL_SKIPPED_DRAW, CHANNEL_NONE])
    np.testing.assert_array_equal(joined.storm_id, log["storm_indices"])
    np.testing.assert_array_equal(joined.values[[0, 2], 0], log["outcomes"][0][[0, 2]])
    assert joined.targets == (target_id("Outlet", "Outflow"), target_id("Confluence", "Outflow"))


@pytest.mark.parametrize(("make", "code"), [
    (lambda r: RoutedResponses(_metadata(r, recipe_fingerprint="0" * 64), _responses(r).table), "recipe-mismatch"),
    (lambda r: _responses(r, event_index=np.concatenate([np.arange(6), np.arange(6) + 1])), "event-unknown"),
    (lambda r: _responses(r, realization_id=np.ones(12, dtype=np.int32)), "realization-mismatch"),
    (lambda r: _responses(r, status=np.zeros(12, dtype=np.int8),
                          value=np.arange(12, dtype=float)), "status-conflict"),
    (lambda r: _responses(r, status=np.ones(12, dtype=np.int8), value=np.full(12, np.nan)), "status-conflict"),
])
def test_join_refuses_mismatched_pairs(make, code: str) -> None:
    recipe = fx.mode2_recipe()
    with pytest.raises(ResponsesValidationError) as error:
        join(recipe, make(recipe))
    assert error.value.code == code


def test_join_refuses_duplicates_and_unknown_targets() -> None:
    recipe = fx.mode2_recipe()
    events = recipe.events()
    with pytest.raises(ResponsesValidationError) as error:
        _responses(recipe, event_index=np.concatenate([events["event_index"], events["event_index"]]),
                   target_id=np.array(["Dam/Outflow"] * 12, dtype=object))
    assert error.value.code == "duplicate-response"
    with pytest.raises(ResponsesValidationError) as error:
        join(recipe, _responses(recipe), targets=["Dam/Storage"])
    assert error.value.code == "target-unknown"
    narrowed = join(recipe, _responses(recipe), targets=["Dam/Elevation"])
    assert narrowed.values.shape == (6, 1)


def test_join_over_a_full_uncertainty_recipe_keeps_realizations_and_their_strata() -> None:
    recipe = fx.full_uncertainty_recipe()
    responses = _responses(recipe)
    joined = join(recipe, responses)
    np.testing.assert_array_equal(joined.realization_id, np.repeat(np.arange(3), 4))
    np.testing.assert_array_equal(joined.stratum_mass, 1.0)
    np.testing.assert_array_equal(joined.strata_events, [4, 4, 4])


def test_legacy_results_responses_join_through_the_draw_identity() -> None:
    # Arrange: the results responses artifact (contracts Section 12.2) of the same run as the recipe.
    log = fx.sst_log()
    log["skipped"][4] = True
    log["failed"][2] = True
    recipe = recipe_from_sst_event_log(log, design="sst-uniform", grid=fx.GRID, catalog_fingerprint=fx.FINGERPRINT,
                                       lambda_basin=2.0, master_seed=1, generator="stochastics",
                                       generator_version="0.3.0")
    table = responses_table(log, fx.FINGERPRINT)
    columns = {name: table.column(name).to_numpy(zero_copy_only=False) for name in table.column_names}

    # Act
    responses = responses_from_legacy(columns, recipe, model="engine", model_identity="c" * 64, generator="stochastics",
                                      generator_version="0.3.0")
    joined = join(recipe, responses)

    # Assert
    np.testing.assert_array_equal(joined.channel[:, 0], [CHANNEL_ROUTED, CHANNEL_ROUTED, CHANNEL_MISSING,
                                                         CHANNEL_ROUTED, CHANNEL_SKIPPED_DRAW, CHANNEL_ROUTED])
    assert joined.response_status[2, 0] == ResponseStatus.FAILED
    np.testing.assert_array_equal(joined.values[[0, 1, 3, 5], 1], log["outcomes"][1][[0, 1, 3, 5]])
    columns["event_id"] = columns["event_id"][::-1].copy()
    with pytest.raises(ResponsesValidationError) as error:
        responses_from_legacy(columns, recipe, model="engine", model_identity="c" * 64, generator="stochastics",
                              generator_version="0.3.0")
    assert error.value.code == "draw-id"


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_response_table_refuses_an_infinite_value(value: float) -> None:
    # The value is the harvested outcome or NaN when missing; an overflowed outcome is refused at the table, not
    # left to fail later in the assembler.
    for status in (0, 2):
        columns = {"event_index": np.array([0, 1]), "realization_id": np.array([0, 0]),
                   "target_id": np.array(["A/Outflow", "A/Outflow"], dtype=object),
                   "value": np.array([value, np.nan]), "status": np.array([status, 1])}
        with pytest.raises(ResponsesValidationError) as error:
            ResponseTable(columns)
        assert error.value.code == "column-domain" and "finite or NaN" in str(error.value)
