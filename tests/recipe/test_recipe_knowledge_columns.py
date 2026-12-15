"""The recipe's knowledge-uncertainty rules: ``ku_group``, the per-event seam and the slot-stream collision."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import recipe_fixtures as fx
from stochastics.recipe import RandomSlotTable, Recipe, RecipeValidationError, StreamRecord

POOL = "StartingPool:" + "cd" * 32 + "#1.Percentile"
POOL_ROW_STREAM = "StartingPool:" + "cd" * 32 + "#1.Uncertainty"
POOL_ROW_SLOT = "StartingPool:" + "cd" * 32 + "#1.Row"


def _slots(cadence: str = "realization", kind: str = "percentile", name: str = "Parameters") -> RandomSlotTable:
    return RandomSlotTable({"slot": [fx.POOL_SLOT, name], "kind": ["uniform", kind], "cadence": ["event", cadence],
                            "group": [None, None], "row_count": np.array([-1, 3 if kind == "row" else -1], np.int32),
                            "row_weights": [np.zeros(0), np.zeros(0)]})


def _build(events: dict[str, Any], slots: RandomSlotTable | None = None, **manifest: Any) -> Recipe:
    return Recipe.build(fx.manifest(**manifest), events, strata=fx.mode2_strata(), patterns=fx.patterns(),
                        slots=slots if slots is not None else fx.slots())


def _events(**changes: Any) -> dict[str, Any]:
    columns = fx.mode2_events()
    columns.update(changes)
    return columns


SEAM = {"grid_fingerprint": fx.GRID.fingerprint, "per_event_seam": True}


def test_predictive_knowledge_columns_need_ku_group() -> None:
    # Arrange
    events = _events(lambda_basin=np.full(6, 2.0), rate_scale=np.ones(6))

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        _build(events, mode="Predictive")
    assert error.value.code == "ku-group"
    recipe = _build(_events(lambda_basin=np.full(6, 2.0), rate_scale=np.ones(6), ku_group=np.zeros(6, np.int32)),
                    mode="Predictive")
    assert recipe.events()["ku_group"].dtype == np.int32


def test_a_realization_cadence_slot_column_needs_ku_group_and_the_seam() -> None:
    # Arrange
    values = {"pct__Parameters": np.linspace(0.1, 0.6, 6)}

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        _build(_events(ku_group=np.arange(6, dtype=np.int32), **values), _slots(), mode="Predictive")
    assert error.value.code == "cadence-seam"
    with pytest.raises(RecipeValidationError) as error:
        _build(_events(**values), _slots(), mode="Predictive", inputs=SEAM)
    assert error.value.code == "ku-group"
    _build(_events(ku_group=np.arange(6, dtype=np.int32), **values), _slots(), mode="Predictive", inputs=SEAM)
    rows = {"row__Parameters": np.array([0, 1, 2, 0, 1, 2], np.int32)}
    with pytest.raises(RecipeValidationError) as error:
        _build(_events(ku_group=np.arange(6, dtype=np.int32), **rows), _slots(kind="row"), mode="Predictive")
    assert error.value.code == "cadence-seam"


def test_events_of_one_group_share_every_knowledge_value() -> None:
    # Arrange: groups 0 and 1, the rate differs inside group 1.
    groups = np.array([0, 0, 0, 1, 1, 1], np.int32)

    # Act / Assert
    _build(_events(ku_group=groups, lambda_basin=np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0])), mode="Predictive")
    with pytest.raises(RecipeValidationError) as error:
        _build(_events(ku_group=groups, lambda_basin=np.array([2.0, 2.0, 2.0, 3.0, 3.0, 4.0])), mode="Predictive")
    assert error.value.code == "ku-group"
    with pytest.raises(RecipeValidationError) as error:
        _build(_events(ku_group=groups, seasonality=np.vstack([np.eye(12)[0]] * 5 + [np.eye(12)[1]])),
               mode="Predictive")
    assert error.value.code == "ku-group"
    with pytest.raises(RecipeValidationError) as error:
        _build(_events(ku_group=-groups), mode="Predictive")
    assert error.value.code == "column-domain"


def test_ku_group_belongs_to_predictive_recipes_and_the_seam_is_a_boolean() -> None:
    with pytest.raises(RecipeValidationError) as error:
        _build(_events(ku_group=np.zeros(6, np.int32)))
    assert error.value.code == "cadence"
    with pytest.raises(RecipeValidationError) as error:
        fx.manifest(inputs={"per_event_seam": "yes"})
    assert error.value.code == "manifest"


def test_a_percentile_slot_is_never_also_a_derived_stream() -> None:
    # Arrange: the uncertain-curve pool's percentile slot, on a FullUncertainty-like Predictive recipe's events.
    slots = _slots(name=POOL)
    events = _events(ku_group=np.arange(6, dtype=np.int32), **{"pct__" + POOL: np.linspace(0.1, 0.6, 6)})
    row_pick = StreamRecord(POOL_ROW_STREAM, "stochastics-single-pass-v1", "PoolCurveSource row pick")
    named_like_the_slot = StreamRecord(POOL, "stochastics-single-pass-v1", "a stream named like the slot")

    # Act / Assert: the row-pick stream has its own name; any stream named like a percentile slot is refused.
    _build(events, slots, mode="Predictive", inputs=SEAM)
    _build(events, slots, mode="Predictive", inputs=SEAM, streams=(row_pick,))
    with pytest.raises(RecipeValidationError) as error:
        _build(events, slots, mode="Predictive", inputs=SEAM, streams=(named_like_the_slot,))
    assert error.value.code == "slot-stream-collision"


def test_a_row_slot_is_never_also_a_derived_stream() -> None:
    # Arrange: the curve-ensemble pool's row slot, its rows drawn from the row-pick stream of another name.
    slots = _slots(kind="row", name=POOL_ROW_SLOT)
    events = _events(ku_group=np.arange(6, dtype=np.int32),
                     **{"row__" + POOL_ROW_SLOT: np.array([0, 1, 2, 0, 1, 2], np.int32)})
    row_pick = StreamRecord(POOL_ROW_STREAM, "stochastics-single-pass-v1", "PoolCurveSource row pick")
    named_like_the_slot = StreamRecord(POOL_ROW_SLOT, "stochastics-single-pass-v1", "a stream named like the slot")

    # Act / Assert: the row-pick stream beside its row slot is accepted; a stream named like the row slot is refused.
    _build(events, slots, mode="Predictive", inputs=SEAM, streams=(row_pick,))
    with pytest.raises(RecipeValidationError) as error:
        _build(events, slots, mode="Predictive", inputs=SEAM, streams=(named_like_the_slot,))
    assert error.value.code == "slot-stream-collision"
    assert "row slot" in str(error.value)


