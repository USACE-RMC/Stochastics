"""Real NOAA pattern/USGS observation transport; independent DuckDB Parquet decoding.

The declared one-unit geometry and uniform frequency curve are synthetic test inputs.
Observed flow rows test transport only: they are NOT simulated responses to the recipes.
"""

from pathlib import Path

import numpy as np
import pytest

import recipe_fixtures as fx

from stochastics.contracts import (
    ForcingUnitsDocument,
    PatternsArchive,
    PatternSummaryDocument,
    RandomSlotsDocument,
)
from stochastics.frequency.curve import FrequencyCurve
from pynumerics.distributions import Uniform
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RandomSlotTable
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.records import read_ghcn_daily, read_nwis_daily
from stochastics.responses import ResponseMetadata, ResponseTable, RoutedResponses, join
from stochastics.responses.parquet import read_responses, write_responses
from stochastics.sampling.stratify import MagnitudeStratification

REAL = Path(__file__).resolve().parents[1] / "fixtures/records/real"


def test_real_records_through_standalone_contracts_recipe_and_response_parquet(tmp_path):
    duckdb = pytest.importorskip("duckdb")  # the test extra pins it
    rain = read_ghcn_daily(REAL / "USW00003927.dly", elements=("PRCP",),
                           start="2020-02-01", end="2020-02-29")
    flow = read_nwis_daily(REAL / "usgs-daily.rdb", units="us")
    grid = GridDeclaration(24.0, 29, 24.0, unit_system="Metric")
    units = ForcingUnitTable({"unit_id": ["station"], "name": ["Station test support"],
                             "kind": ["subbasin"], "area": [1.0], "area_fraction": [1.0],
                             "geometry": [None], "crs": [None], "declared_order": [0]})
    prepared = PreparedStormPatterns(grid, units, rain["prcp"].reshape(1, 1, 29),
                                    pattern_keys=["NOAA-Feb2020"], weights=[1.0],
                                    eligible_months=[[True] * 12])
    assert prepared.summary["peak_value"].tolist() == [42.2]
    assert prepared.summary["peak_start_step"].tolist() == [11]
    producer = {"name": "real-record-interchange-test", "source": "fixtures/records/real/provenance.json"}
    unit_doc = ForcingUnitsDocument(grid, units, producer)
    unit_doc.write(tmp_path / "units")
    unit_doc = ForcingUnitsDocument.read(tmp_path / "units")
    summary = PatternSummaryDocument.from_prepared(prepared, producer)
    summary.write(tmp_path / "summary")
    summary = PatternSummaryDocument.read(tmp_path / "summary", units=unit_doc)
    PatternsArchive(prepared, producer).write(tmp_path / "patterns.zip")
    archive = PatternsArchive.read(tmp_path / "patterns.zip", units=unit_doc, summary=summary)
    np.testing.assert_array_equal(archive.prepared.values, prepared.values)
    slots = RandomSlotTable({"slot": ["observational-test-seed"], "kind": ["seed"],
                             "cadence": ["event"], "group": [None], "row_count": [-1], "row_weights": [[]]})
    slot_doc = RandomSlotsDocument(slots, producer)
    slot_doc.write(tmp_path / "slots")
    slot_doc = RandomSlotsDocument.read(tmp_path / "slots")
    recipe = generate_rainfall_frequency(
        curve=FrequencyCurve.from_distribution(Uniform(10, 20), "PrecipitationDepth", "Metric", 24),
        magnitude=MagnitudeStratification(.1, .9, 5, "uniform", "midpoint"), grid=grid,
        patterns=summary.summary, units=unit_doc.units, slots=slot_doc, events_per_bin=1,
        master_seed=12345, seasonality=[1] * 12)
    write_recipe(tmp_path / "recipe", recipe)
    restored = read_recipe(tmp_path / "recipe")
    assert restored.fingerprint == recipe.fingerprint
    summary.check_recipe(restored)
    event = restored.events()
    # Uniform(10,20) at midpoint probabilities .18,.34,.50,.66,.82: analytic expected depths.
    np.testing.assert_allclose(event["target"], [11.8, 13.4, 15, 16.6, 18.2], rtol=1e-15)
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="observation-transport-test",
                                model_identity="a" * 64, targets={"observed": {"units": "cfs", "harvest": "peak"}},
                                generator="test", generator_version="1")
    table = ResponseTable({"event_index": event["event_index"], "realization_id": event["realization_id"],
                           "target_id": ["observed"] * 5, "value": flow["discharge"], "status": [0] * 5})
    responses = RoutedResponses(metadata, table)
    write_responses(tmp_path / "observed.parquet", responses)
    restored_responses = read_responses(tmp_path / "observed.parquet")
    joined = join(restored, restored_responses, require_complete=True)
    np.testing.assert_array_equal(joined.values[:, 0], [4950, 4660, 3370, 2060, 1820])
    with duckdb.connect() as db:
        assert db.execute("select value from read_parquet(?) order by event_index",
                          [str(tmp_path / "observed.parquet")]).fetchall() == [(4950,), (4660,), (3370,), (2060,), (1820,)]
        chunks = [str(tmp_path / "recipe" / item.file) for item in restored.manifest.chunks]
        rows = db.execute("select target, scale_factor from read_parquet(?) order by event_index", [chunks]).fetchall()
        np.testing.assert_allclose(rows, np.column_stack((event["target"], event["target"] / 42.2)), rtol=1e-15)
        # Every standalone table is decoded by an independent Parquet implementation.
        for folder in ("units", "summary", "slots"):
            files = list((tmp_path / folder).glob("*.parquet"))
            assert len(files) == 1
            assert db.execute("select count(*) from read_parquet(?)", [str(files[0])]).fetchone()[0] == 1


def test_real_observations_survive_legacy_adapters_and_manifest_views(tmp_path):
    from stochastics.recipe.views import recipe_from_sst_event_log, to_event_manifest
    from stochastics.responses.legacy import responses_from_event_log, responses_from_legacy
    from stochastics.results import responses_table

    # Synthetic event identities surround real observation values; this is adapter qualification,
    # not a real SST run. The original source file remains unchanged.
    observed = read_nwis_daily(REAL / "usgs-daily.rdb", units="us")["discharge"]
    log = fx.sst_log(rows=5)
    log["outcomes"] = [observed, observed]
    recipe = recipe_from_sst_event_log(log, design="sst-uniform", grid=fx.GRID,
                                       catalog_fingerprint=fx.FINGERPRINT, lambda_basin=2.0,
                                       master_seed=1, generator="observation-transport-test", generator_version="1")
    write_recipe(tmp_path / "legacy", recipe)
    recipe = read_recipe(tmp_path / "legacy")
    manifest, _ = to_event_manifest(recipe, storm_dates=fx.STORM_DATES, grid_columns=4)
    assert len(manifest) > 0
    legacy = responses_table(log, fx.FINGERPRINT)
    columns = {name: legacy.column(name).to_numpy(zero_copy_only=False) for name in legacy.column_names}
    kwargs = dict(model="engine", model_identity="c" * 64, generator="observation-transport-test", generator_version="1")
    for responses in (responses_from_event_log(log, recipe, **kwargs), responses_from_legacy(columns, recipe, **kwargs)):
        actual = join(recipe, responses, require_complete=True)
        np.testing.assert_array_equal(actual.values[:, 0], [4950, 4660, 3370, 2060, 1820])
