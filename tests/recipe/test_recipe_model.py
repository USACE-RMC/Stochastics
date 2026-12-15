"""The recipe in memory: manifest and table validation, cross-table rules, chunking and fingerprints."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import recipe_fixtures as fx
from stochastics.gridded.manifest import event_id
from stochastics.recipe import (
    ChainTable,
    ChunkRecord,
    EventStatus,
    ForcingUnitTable,
    GridDeclaration,
    MemberRecord,
    PatternSummaryTable,
    RandomSlotTable,
    RealizationTable,
    Recipe,
    RecipeChunk,
    RecipeCounts,
    RecipeManifest,
    RecipeValidationError,
    SeedDeclaration,
    StrataTable,
    StreamRecord,
    draw_ids,
)
from stochastics.recipe.schema import CORE_COLUMNS, RECIPE_CONTRACT, RECIPE_VERSION

GRID_FINGERPRINT = "d48dd2c62c9946c1db423995a7802b0db661e9759a60b32775eb3a1d9706e392"
"""The pinned fingerprint of ``fx.GRID``; it moves only if the grid declaration's canonical JSON changes."""


def _code(error: pytest.ExceptionInfo[RecipeValidationError]) -> str:
    return error.value.code


# -- the grid and the manifest -----------------------------------------------------------------------------------

def test_grid_fingerprint_is_the_sha256_of_its_canonical_json_and_stable() -> None:
    # Arrange
    grid = fx.GRID

    # Act
    document = grid.to_document()

    # Assert
    assert grid.fingerprint == GRID_FINGERPRINT
    assert document["grid_fingerprint"] == grid.fingerprint
    assert GridDeclaration.from_document(document) == grid
    assert grid.depth_unit == "in"
    assert GridDeclaration(1.0, 72, 24.0, unit_system="Metric").depth_unit == "mm"


@pytest.mark.parametrize("overrides", [
    {"time_step_hours": 0.0}, {"time_step_hours": float("nan")}, {"window_steps": 0},
    {"critical_duration_hours": 2.5}, {"critical_duration_hours": 100.0}, {"antecedent_offset_steps": 72},
    {"anchor_day_of_month": 29}, {"anchor_year": 0}, {"unit_system": "Imperial"},
])
def test_grid_refuses_out_of_domain_fields(overrides: dict[str, Any]) -> None:
    # Arrange
    fields = dict(time_step_hours=1.0, window_steps=72, critical_duration_hours=24.0)
    fields.update(overrides)

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        GridDeclaration(**fields)
    assert _code(error) == "grid"


@pytest.mark.parametrize(("step", "duration", "steps"), [(0.1, 0.3, 3), (0.0833333, 6.0, 72), (1 / 12, 6.0, 72)])
def test_grid_takes_a_duration_within_the_step_tolerance(step: float, duration: float, steps: int) -> None:
    """A duration within 1e-6 relative of a whole step count is accepted and counted."""
    grid = GridDeclaration(time_step_hours=step, window_steps=100, critical_duration_hours=duration)
    assert grid.critical_steps == steps


def test_grid_refuses_a_duration_beyond_the_step_tolerance() -> None:
    with pytest.raises(RecipeValidationError):
        GridDeclaration(time_step_hours=0.1, window_steps=100, critical_duration_hours=0.30001)


def test_grid_document_with_a_wrong_fingerprint_is_refused() -> None:
    document = fx.GRID.to_document()
    document["grid_fingerprint"] = "0" * 64
    with pytest.raises(RecipeValidationError, match="grid_fingerprint"):
        GridDeclaration.from_document(document)


@pytest.mark.parametrize(("overrides", "code"), [
    ({"design": "mode-3"}, "manifest"),
    ({"mode": "Simple"}, "manifest"),
    ({"weight_scope": "iid-event"}, "manifest"),
    ({"normalization": "both"}, "manifest"),
    ({"counts": RecipeCounts(2, 6)}, "counts"),
    ({"seeds": SeedDeclaration("stochastics-full-uncertainty-v1", master_seed=1)}, "seeds"),
    ({"design": "sst-uniform"}, "manifest"),
    ({"configuration": {"bad": float("nan")}}, "manifest-json"),
    ({"inputs": {"grid_fingerprint": "0" * 64}}, "manifest"),
    ({"generator": ""}, "manifest"),
    ({"streams": (StreamRecord("A", "stochastics-single-pass-v1", "x"),
                  StreamRecord("A", "stochastics-single-pass-v1", "y"))}, "streams"),
])
def test_manifest_refuses_invalid_or_inconsistent_fields(overrides: dict[str, Any], code: str) -> None:
    with pytest.raises(RecipeValidationError) as error:
        fx.manifest(**overrides)
    assert _code(error) == code


@pytest.mark.parametrize(("kwargs", "code"), [
    ({"stream_layout": "per-thread", "master_seed": 1}, "seeds"),
    ({"stream_layout": "stochastics-single-pass-v1"}, "seeds"),
    ({"stream_layout": "stochastics-single-pass-v1", "master_seed": 2 ** 31}, "seeds"),
])
def test_seed_declaration_refuses_missing_or_malformed_seeds(kwargs: dict[str, Any], code: str) -> None:
    with pytest.raises(RecipeValidationError) as error:
        SeedDeclaration(**kwargs)
    assert _code(error) == code


def test_counts_refuse_non_positive_sizes() -> None:
    for args in ((0, 1), (1, 0), (1, 1, -1), (True, 1)):
        with pytest.raises(RecipeValidationError, match="counts"):
            RecipeCounts(*args)  # type: ignore[arg-type]


def test_manifest_document_round_trips_and_ignores_unknown_fields() -> None:
    # Arrange
    manifest = fx.manifest(seeds=SeedDeclaration("stochastics-single-pass-v1", master_seed=5), numerics_version="2.2.0")
    document = json.loads(manifest.to_json_bytes())
    document["future_field"] = {"added": "in 1.1"}
    document["version"] = "1.1"

    # Act
    restored = RecipeManifest.from_document(document)

    # Assert
    assert restored.fingerprint == manifest.fingerprint
    assert restored.to_json_bytes() == manifest.to_json_bytes()
    assert document["contract"] == RECIPE_CONTRACT and RECIPE_VERSION == "1.0"


@pytest.mark.parametrize(("change", "code"), [
    ({"contract": "stochastics.forcing.event-manifest"}, "contract"),
    ({"version": "2.0"}, "contract"),
    ({"recipe_fingerprint": "0" * 64}, "fingerprint"),
    ({"design": "volume-frequency"}, "fingerprint"),
])
def test_manifest_document_refuses_another_contract_major_or_a_tampered_fingerprint(change: dict[str, Any],
                                                                                    code: str) -> None:
    document = json.loads(fx.manifest().to_json_bytes())
    document.update(change)
    with pytest.raises(RecipeValidationError) as error:
        RecipeManifest.from_document(document)
    assert _code(error) == code


def test_manifest_document_with_a_missing_field_is_refused() -> None:
    document = json.loads(fx.manifest().to_json_bytes())
    del document["counts"]
    with pytest.raises(RecipeValidationError, match="lacks 'counts'"):
        RecipeManifest.from_document(document)


def test_fingerprint_excludes_the_written_files_and_tracks_every_decision_field() -> None:
    # Arrange
    manifest = fx.manifest()

    # Act
    with_files = manifest.with_files([ChunkRecord("events-00000.parquet", 6, 0, 0, "a" * 64, "b" * 64)],
                                     {"strata": MemberRecord("strata.parquet", 2, "c" * 64, "d" * 64)})
    changed = fx.manifest(configuration={"within_bin_rule": "Midpoint", "bins": 2})

    # Assert
    assert with_files.fingerprint == manifest.fingerprint
    assert changed.fingerprint != manifest.fingerprint
    assert fx.manifest(seeds=SeedDeclaration("stochastics-single-pass-v1", master_seed=12346)).fingerprint \
        != manifest.fingerprint


def test_manifest_fingerprint_is_pinned() -> None:
    # The pin moves only when the manifest's canonical JSON changes; that is a contract change.
    assert fx.manifest().fingerprint == "852f08ecfdfcc83be8900bb8d8ef8a2b92b1bb887e7906c4f930c8136ef26ce6"


def _full_manifest(**overrides: Any) -> RecipeManifest:
    """A full-uncertainty manifest of two realizations; keyword arguments replace fields."""
    return fx.manifest(mode="FullUncertainty", counts=RecipeCounts(2, 6, 2, 3),
                       seeds=SeedDeclaration("stochastics-full-uncertainty-v1", master_seed=12345), **overrides)


LEVEL_GRIDS = {"level_grids": [{"target": {"element_token": "a#0", "output_type": "Elevation"},
                                "levels": [1.0, 2.5, 4.0]},
                               {"target": {"element_token": "b#0", "output_type": "Outflow"},
                                "levels": [0.0, 1e-3, 7.25]}]}


def test_assembly_level_grids_round_trip_and_enter_the_fingerprint_only_when_present() -> None:
    # Arrange
    plain = _full_manifest()

    # Act
    carried = _full_manifest(assembly=LEVEL_GRIDS)
    restored = RecipeManifest.from_document(json.loads(carried.to_json_bytes()))

    # Assert
    assert "assembly" not in plain.to_document()
    assert plain.level_grids is None
    assert carried.fingerprint != plain.fingerprint
    assert restored.fingerprint == carried.fingerprint
    assert restored.to_json_bytes() == carried.to_json_bytes()
    (target, levels), _ = restored.level_grids
    assert target == {"element_token": "a#0", "output_type": "Elevation"}
    assert levels.tolist() == [1.0, 2.5, 4.0] and not levels.flags.writeable
    document = json.loads(plain.to_json_bytes())
    assert RecipeManifest.from_document(document).fingerprint == plain.fingerprint


@pytest.mark.parametrize("assembly", [
    [],
    {"level_grids": []},
    {"level_grids": LEVEL_GRIDS["level_grids"], "bins": 3},
    {"level_grids": [{"target": {}, "levels": [1.0, 2.0]}]},
    {"level_grids": [{"target": {"element_token": "a"}, "levels": [1.0]}]},
    {"level_grids": [{"target": {"element_token": "a"}, "levels": [1.0, 1.0]}]},
    {"level_grids": [{"target": {"element_token": "a"}, "levels": [2.0, 1.0]}]},
    {"level_grids": [{"target": {"element_token": "a"}, "levels": [1.0, True]}]},
    {"level_grids": [{"target": {"element_token": "a"}, "levels": [1.0, 2.0], "units": "ft"}]},
    {"level_grids": [{"target": {"element_token": "a"}, "levels": [1.0, 2.0]},
                     {"target": {"element_token": "a"}, "levels": [3.0, 4.0]}]},
])
def test_assembly_refuses_malformed_level_grids(assembly: Any) -> None:
    with pytest.raises(RecipeValidationError) as error:
        _full_manifest(assembly=assembly)
    assert _code(error) == "assembly"


def test_assembly_belongs_to_full_uncertainty_recipes() -> None:
    with pytest.raises(RecipeValidationError, match="FullUncertainty") as error:
        fx.manifest(assembly=LEVEL_GRIDS)
    assert _code(error) == "assembly"


# -- the event chunk ---------------------------------------------------------------------------------------------

def _chunk(**changes: Any) -> RecipeChunk:
    columns = fx.mode2_events()
    for name, value in changes.items():
        if value is None:
            columns.pop(name)
        else:
            columns[name] = value
    return RecipeChunk(columns)


@pytest.mark.parametrize(("changes", "code"), [
    ({"event_index": np.array([0, 2, 1, 3, 4, 5])}, "event-order"),
    ({"event_index": np.array([0, 1, 1, 3, 4, 5])}, "event-order"),
    ({"status": np.array([0, 4, 0, 0, 0, 0])}, "column-domain"),
    ({"status": np.array([0, 3, 0, 0, 0, 0])}, "zero-mass-weight"),
    ({"weight": np.array([-0.1, 0.2, 0.2, 0.2, 0.2, 0.2])}, "column-domain"),
    ({"weight": np.array([np.nan, 0.2, 0.2, 0.2, 0.2, 0.2])}, "column-domain"),
    ({"log_weight": np.array([np.inf, 0, 0, 0, 0, 0])}, "column-domain"),
    ({"month": np.array([0, 6, 7, 8, 8, 9])}, "column-domain"),
    ({"month": np.array([6, 13, 7, 8, 8, 9])}, "column-domain"),
    ({"stratum_id": np.array([-2, 0, 0, 1, 1, 1])}, "column-domain"),
    ({"draw_id": ["X" * 64] + [None] * 5}, "column-domain"),
    ({"nonexceedance": np.array([1.5, 0.2, 0.5, 0.9, 0.95, 0.99])}, "column-domain"),
    ({"areal_factor": np.zeros(6)}, "column-domain"),
    ({"pattern_id": np.array([-1, 0, 0, 1, 0, 1])}, "column-domain"),
    ({f"u__{fx.POOL_SLOT}": np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.5])}, "column-domain"),
    ({"seed__X": np.array([0, 1, 1, 1, 1, 1])}, "column-domain"),
    ({"pct__X": np.full(6, 1e-13)}, "column-domain"),
    ({"u2__tok": np.full(6, 1.0)}, "column-domain"),
    ({"chain__primary": np.full(6, -2)}, "column-domain"),
    ({"weather": np.zeros(6)}, "column-unknown"),
    ({"chain__": np.zeros(6, dtype=np.int64)}, "column-unknown"),
    ({"status": None}, "column-missing"),
    ({"month": np.array([6.5, 6, 7, 8, 8, 9])}, "column-dtype"),
    ({"stratum_id": np.array([0, 0, 0, 1, 1, 2 ** 40])}, "column-range"),
    ({"draw_id": [1] * 6}, "column-dtype"),
    ({"weight": np.zeros(5)}, "column-length"),
    ({"event_index": np.zeros((6, 1), dtype=np.int64)}, "column-shape"),
])
def test_chunk_refuses_each_violated_rule(changes: dict[str, Any], code: str) -> None:
    with pytest.raises(RecipeValidationError) as error:
        _chunk(**changes)
    assert _code(error) == code


def test_chunk_admits_the_unrouted_sentinels_only_on_rows_that_are_not_routed() -> None:
    # Arrange: row 1 is an analytic skip, so it may carry month 0, start 0 and pattern -1.
    columns = fx.mode2_events()
    columns["month"] = np.array([6, 0, 7, 8, 8, 9], dtype=np.int8)
    columns["event_start"] = columns["event_start"].copy()
    columns["event_start"][1] = 0
    columns["pattern_id"] = np.array([0, -1, 0, 1, 0, 1])
    columns["target"] = np.array([0.9, np.nan, 1.8, 3.6, 4.5, 6.3])

    # Act
    chunk = RecipeChunk(columns)

    # Assert
    assert chunk["month"][1] == 0
    with pytest.raises(RecipeValidationError):
        columns["event_start"][1] = 5
        RecipeChunk(columns)


def test_chunk_columns_are_read_only_and_canonically_ordered() -> None:
    # Arrange
    columns = fx.mode2_events()
    reordered = dict(reversed(list(columns.items())))

    # Act
    chunk = RecipeChunk(reordered)

    # Assert
    assert chunk.names[:12] == tuple(spec.name for spec in CORE_COLUMNS)
    assert chunk.names[-1] == f"u__{fx.POOL_SLOT}"
    assert chunk.content_sha256 == RecipeChunk(columns).content_sha256
    with pytest.raises(ValueError):
        chunk["weight"][0] = 1.0


def test_content_hash_sees_every_bit() -> None:
    # Arrange
    columns = fx.mode2_events()
    other = dict(columns)
    other["log_weight"] = np.array([-0.0, 0, 0, 0, 0, 0])

    # Act / Assert
    assert RecipeChunk(columns).content_sha256 != RecipeChunk(other).content_sha256
    assert RecipeChunk(columns).equals(RecipeChunk(dict(columns)))
    assert not RecipeChunk(columns).equals(RecipeChunk(other))


# -- the side tables ---------------------------------------------------------------------------------------------

def test_chain_table_is_a_csr_index_with_lookup() -> None:
    # Arrange
    table = ChainTable.from_csr([3, 7], [0, 2, 5], [4, 5, 0, 1, 2])

    # Act / Assert
    np.testing.assert_array_equal(table.chain(7), [0, 1, 2])
    np.testing.assert_array_equal(table["offset"], [0, 2])
    np.testing.assert_array_equal(table["length"], [2, 3])
    with pytest.raises(KeyError):
        table.chain(4)
    with pytest.raises(RecipeValidationError, match="chain-csr"):
        ChainTable.from_csr([1], [0, 3], [1, 2])
    with pytest.raises(RecipeValidationError, match="chain-csr"):
        ChainTable({"chain_id": [1], "offset": [1], "length": [1], "source_index": [[0]]})
    with pytest.raises(RecipeValidationError, match="chain-csr"):
        ChainTable.from_csr([2, 1], [0, 1, 2], [0, 0])


def test_strata_table_requires_ordered_keys_and_finite_masses() -> None:
    with pytest.raises(RecipeValidationError, match="strata-order"):
        StrataTable({"realization_id": [0, 0], "stratum_id": [1, 0], "mass": [0.5, 0.5], "events": [1, 1]})
    with pytest.raises(RecipeValidationError, match="column-domain"):
        StrataTable({"realization_id": [0], "stratum_id": [0], "mass": [np.inf], "events": [1]})


def test_pattern_unit_and_slot_tables_check_their_rules() -> None:
    patterns = fx.patterns().columns
    with pytest.raises(RecipeValidationError, match="pattern-ids"):
        PatternSummaryTable({**patterns, "pattern_id": np.array([1, 0], dtype=np.int32)})
    with pytest.raises(RecipeValidationError, match="column-domain"):
        PatternSummaryTable({**patterns, "eligible_months": np.zeros((2, 12), dtype=bool)})
    units = fx.units().columns
    with pytest.raises(RecipeValidationError, match="unit-ids"):
        ForcingUnitTable({**units, "unit_id": ["a", "a", "b"]})
    with pytest.raises(RecipeValidationError, match="column-domain"):
        ForcingUnitTable({**units, "crs": [None, None, None]})
    with pytest.raises(RecipeValidationError, match="column-domain"):
        ForcingUnitTable({**units, "area": np.array([np.nan, 70.0, np.nan])})
    slots = fx.slots().columns
    with pytest.raises(RecipeValidationError, match="column-domain"):
        RandomSlotTable({**slots, "kind": ["row"]})
    rows = RandomSlotTable({**slots, "kind": ["row"], "row_count": np.array([3], dtype=np.int32),
                            "row_weights": [np.array([1.0, 2.0, 1.0])]})
    assert rows.lookup()[fx.POOL_SLOT]["row_count"] == 3


# -- the recipe --------------------------------------------------------------------------------------------------

def test_mode2_recipe_builds_into_whole_strata_chunks() -> None:
    # Act
    recipe = fx.mode2_recipe()

    # Assert
    assert recipe.materialized
    assert [chunk.rows for chunk in recipe.chunks] == [3, 3]
    assert recipe.events().rows == 6
    assert recipe.fingerprint == recipe.manifest.fingerprint
    assert EventStatus(int(recipe.events()["status"][1])) is EventStatus.SKIPPED_MASS


def test_rechunking_keeps_the_rows_and_the_fingerprint() -> None:
    # Arrange
    recipe = fx.full_uncertainty_recipe(realizations=5, events=3)

    # Act
    one = recipe.rechunk(realizations_per_chunk=1)
    every = recipe.rechunk(realizations_per_chunk=64)

    # Assert
    assert [c.realization_range for c in one.chunks] == [(r, r) for r in range(5)]
    assert len(every.chunks) == 1
    assert one.fingerprint == recipe.fingerprint == every.fingerprint
    assert one.events().equals(recipe.events()) and every.events().equals(recipe.events())
    with pytest.raises(RecipeValidationError, match="chunking"):
        recipe.rechunk(realizations_per_chunk=0)


def test_declared_recipe_holds_no_rows() -> None:
    recipe = Recipe.build(fx.manifest(), None, strata=fx.mode2_strata(), slots=fx.slots())
    assert not recipe.materialized
    with pytest.raises(RecipeValidationError, match="declared"):
        recipe.events()


def _build(events: dict[str, Any] | None = None, **tables: Any) -> Recipe:
    arguments: dict[str, Any] = dict(strata=fx.mode2_strata(), patterns=fx.patterns(), slots=fx.slots())
    arguments.update(tables)
    manifest = arguments.pop("manifest", fx.manifest())
    return Recipe.build(manifest, events if events is not None else fx.mode2_events(), **arguments)


def _events(**changes: Any) -> dict[str, Any]:
    columns = fx.mode2_events()
    columns.update(changes)
    return columns


@pytest.mark.parametrize(("make", "code"), [
    (lambda: _build(manifest=fx.manifest(counts=RecipeCounts(1, 7, 2, 3))), "event-count"),
    (lambda: _build(_events(event_in_realization=np.array([0, 1, 2, 3, 4, 6], dtype=np.int32))), "event-index"),
    (lambda: _build(_events(weight=np.array([0.3, 0.3, 0.2, 0.1, 0.05, 0.1]))), "weight-sum"),
    (lambda: _build(strata=StrataTable({"realization_id": [0], "stratum_id": [0], "mass": [1.0], "events": [6]})),
     "strata-coverage"),
    (lambda: _build(strata=StrataTable({"realization_id": [0, 0], "stratum_id": [0, 1], "mass": [0.8, 0.2],
                                        "events": [2, 4]})), "strata-events"),
    (lambda: _build(strata=StrataTable({"realization_id": [0, 0], "stratum_id": [0, 1], "mass": [0.7, 0.3],
                                        "events": [3, 3]})), "strata-mass"),
    (lambda: _build(strata=StrataTable.empty()), "strata-missing"),
    (lambda: _build(_events(pattern_id=np.array([0, 1, 0, 2, 0, 1]))), "pattern-reference"),
    (lambda: _build(_events(**{"chain__primary": np.zeros(6, dtype=np.int64)})), "chain-reference"),
    (lambda: _build(_events(**{"u__Other": np.full(6, 0.5)})), "slot-undeclared"),
    (lambda: _build(_events(**{f"seed__{fx.POOL_SLOT}": np.ones(6, dtype=np.int32)})), "slot-kind"),
    (lambda: _build(slots=RandomSlotTable.empty()), "slot-undeclared"),
    (lambda: _build({k: v for k, v in fx.mode2_events().items() if not k.startswith("u__")}), "slot-missing"),
    (lambda: _build({k: v for k, v in fx.mode2_events().items() if k != "scale_factor"}), "design-columns"),
    (lambda: _build(_events(curve_row=np.zeros(6, dtype=np.int32))), "cadence"),
    (lambda: _build(manifest=fx.manifest(inputs={"pattern_table_sha256": "0" * 64})), "input-fingerprint"),
    (lambda: _build(realizations=RealizationTable({**RealizationTable.single().columns,
                                                   "realization_id": np.array([1], dtype=np.int32)})),
     "realization-rows"),
])
def test_recipe_refuses_each_cross_table_violation(make: Any, code: str) -> None:
    with pytest.raises(RecipeValidationError) as error:
        make()
    assert _code(error) == code


def test_predictive_recipes_carry_realization_scoped_values_per_event() -> None:
    # Arrange: Predictive moves the curve row and a realization-cadence percentile slot onto every event.
    slot_table = RandomSlotTable({"slot": [fx.POOL_SLOT, "Parameters"], "kind": ["uniform", "percentile"],
                                  "cadence": ["event", "realization"], "group": [None, None],
                                  "row_count": np.array([-1, -1], dtype=np.int32),
                                  "row_weights": [np.zeros(0), np.zeros(0)]})
    events = _events(curve_row=np.arange(6, dtype=np.int32), ku_group=np.arange(6, dtype=np.int32),
                     **{"pct__Parameters": np.linspace(0.1, 0.6, 6)})
    seam = {"grid_fingerprint": fx.GRID.fingerprint, "per_event_seam": True}

    # Act
    recipe = _build(events, slots=slot_table, manifest=fx.manifest(mode="Predictive", inputs=seam))

    # Assert
    assert "curve_row" in recipe.events()
    with pytest.raises(RecipeValidationError) as error:
        _build(events, slots=slot_table)
    assert _code(error) == "cadence"


def test_full_uncertainty_recipe_checks_realization_cadence_and_variant_chains() -> None:
    # Arrange
    recipe = fx.full_uncertainty_recipe()
    realizations = dict(recipe.realizations.columns)

    # Act / Assert
    assert recipe.manifest.mode == "FullUncertainty"
    with pytest.raises(RecipeValidationError) as error:
        replace(recipe, realizations=RealizationTable({**realizations, "variant__gage-1": np.full(3, 99)}))
    assert _code(error) == "chain-reference"
    with pytest.raises(RecipeValidationError) as error:
        replace(recipe, realizations=RealizationTable({k: v for k, v in realizations.items()
                                                       if not k.startswith("pct__")}))
    assert _code(error) == "slot-missing"
    with pytest.raises(RecipeValidationError) as error:
        replace(recipe, chunks=(recipe.chunks[1], recipe.chunks[0]))
    assert _code(error) == "chunking"


def test_comonotonic_slot_groups_share_their_values() -> None:
    # Arrange
    second = "StartingPool:aa#0"
    slot_table = RandomSlotTable({"slot": [fx.POOL_SLOT, second], "kind": ["uniform", "uniform"],
                                  "cadence": ["event", "event"], "group": ["StartingPools", "StartingPools"],
                                  "row_count": np.array([-1, -1], dtype=np.int32),
                                  "row_weights": [np.zeros(0), np.zeros(0)]})
    shared = fx.mode2_events()[f"u__{fx.POOL_SLOT}"]

    # Act
    recipe = _build(_events(**{f"u__{second}": shared}), slots=slot_table)

    # Assert
    assert f"u__{second}" in recipe.events()
    with pytest.raises(RecipeValidationError) as error:
        _build(_events(**{f"u__{second}": np.full(6, 0.5)}), slots=slot_table)
    assert _code(error) == "slot-group"


def test_chain_designs_require_a_chain_column() -> None:
    manifest = fx.manifest(design="chain-inflow-events", weight_scope="nominal-year", normalization="unnormalized",
                           counts=RecipeCounts(1, 6))
    events = {k: v for k, v in fx.mode2_events().items() if k not in ("u__" + fx.POOL_SLOT,)}
    events["stratum_id"] = np.full(6, -1)
    with pytest.raises(RecipeValidationError) as error:
        Recipe.build(manifest, events, patterns=fx.patterns())
    assert _code(error) == "design-columns"
    chains = ChainTable.from_csr([0], [0, 2], [0, 1])
    recipe = Recipe.build(manifest, {**events, "chain__primary": np.zeros(6, dtype=np.int64)}, chains=chains,
                          patterns=fx.patterns())
    assert recipe.chains.rows == 1


def test_draw_ids_are_the_event_manifest_identities_and_are_checked() -> None:
    # Arrange
    storms, placements, multipliers = np.array([0, 2]), np.array([5, 14]), np.array([1.0, 1.25])

    # Act
    identities = draw_ids(fx.FINGERPRINT, storms, placements, multipliers)

    # Assert
    assert identities == [event_id(fx.FINGERPRINT, 0, 5, 1.0), event_id(fx.FINGERPRINT, 2, 14, 1.25)]
    from stochastics.recipe.views import recipe_from_sst_event_log
    recipe = recipe_from_sst_event_log(fx.sst_log(), design="sst-uniform", grid=fx.GRID,
                                       catalog_fingerprint=fx.FINGERPRINT, lambda_basin=2.0, master_seed=1,
                                       generator="stochastics", generator_version="0.3.0")
    events = dict(recipe.events().columns)
    events["draw_id"] = np.array(list(events["draw_id"][1:]) + [events["draw_id"][0]], dtype=object)
    with pytest.raises(RecipeValidationError) as error:
        Recipe.build(recipe.manifest, events, strata=recipe.strata)
    assert _code(error) == "draw-id"


def test_build_requires_a_realization_table_for_full_uncertainty() -> None:
    recipe = fx.full_uncertainty_recipe()
    with pytest.raises(RecipeValidationError) as error:
        Recipe.build(recipe.manifest, recipe.events(), strata=recipe.strata)
    assert _code(error) == "realization-rows"
    assert SeedDeclaration("stochastics-full-uncertainty-v1", master_seed=1).to_document()["cc_seeds"] is None
