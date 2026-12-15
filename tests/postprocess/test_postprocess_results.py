"""Results 1.3: the table, byte-identical writes, a 1.2 reader on 1.3 files, fingerprints and the command line."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import recipe_fixtures as fx
from stochastics import results as results_12
from stochastics.cli.main import main
from stochastics.postprocess import measures
from stochastics.postprocess import results as results_13
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty import beta, bootstrap, jackknife
from stochastics.recipe import EventStatus
from stochastics.recipe.parquet import write_recipe
from stochastics.responses import ResponseMetadata, ResponseStatus, ResponseTable, RoutedResponses
from stochastics.responses.parquet import write_responses


def _single() -> tuple[Any, EventTable]:
    rng = np.random.default_rng(4)
    table = EventTable.from_arrays(rng.gamma(2.0, 4.0, (40, 2)), np.full(40, 1 / 40), stratum_id=np.repeat([0, 1], 20),
                                   targets=["Dam/Outflow", "Dam/Elevation"], design="rainfall-frequency")
    return assemble(table, measures.StratifiedAnnual(), aeps=[0.5, 0.1, 0.01], level_nodes=10), table


def _full() -> tuple[Any, EventTable]:
    rng = np.random.default_rng(5)
    r = np.repeat(np.arange(4), 30)
    table = EventTable.from_arrays(rng.gamma(2.0, 4.0 + r, 120), np.full(120, 1 / 30), realization_id=r,
                                   mode="FullUncertainty", targets=["Outlet/Outflow"])
    return assemble(table, measures.StratifiedAnnual(), aeps=[0.5, 0.1, 0.01], level_nodes=10), table


def test_table_layout_keeps_the_12_columns_first() -> None:
    curve, _ = _single()
    table = results_13.curves_table(curve)
    assert table.schema.names[:len(results_12.CURVES_SCHEMA)] == results_12.CURVES_SCHEMA.names
    assert table.schema.names[len(results_12.CURVES_SCHEMA):] == list(results_13.RESULTS_13_COLUMNS)
    columns = table.to_pydict()
    assert columns["axis"].count("aep-at-level") == 20 and columns["axis"].count("level-at-aep") == 6
    assert columns["element"][0] == "Dam" and columns["output_type"][0] == "Outflow"
    level_rows = [x for x, axis in zip(columns["x"], columns["axis"]) if axis == "level-at-aep"][:3]
    assert level_rows == [0.5, 0.1, 0.01]


def test_full_uncertainty_rows_carry_expected_and_mean_of_levels() -> None:
    curve, _ = _full()
    columns = results_13.curves_table(curve).to_pydict()
    level = [i for i, axis in enumerate(columns["axis"]) if axis == "level-at-aep"]
    assert [columns["value"][i] for i in level] == [columns["expected"][i] for i in level]
    assert all(math.isfinite(columns["mean_of_levels"][i]) for i in level)
    assert all(columns["realization_count"][i] == 4 for i in level)


def test_two_writes_are_byte_identical_and_a_12_reader_reads_13(tmp_path: Path) -> None:
    curve, table = _single()
    metadata = results_13.metadata_for(curve, table, generator_version="0.3.0")
    first = results_13.write_frequency_curves(tmp_path / "a", results_13.curves_table(curve), metadata)
    second = results_13.write_frequency_curves(tmp_path / "b", results_13.curves_table(curve), metadata)
    for x, y in zip(first, second):
        assert x.read_bytes() == y.read_bytes()
    columns, read_metadata = results_12.read_frequency_curves(first[0])
    assert read_metadata["version"] == "1.5" and "lower" in columns
    columns_13, metadata_13 = results_13.read_frequency_curves(first[0])
    assert metadata_13["ordinate_grid_sha256"] == results_13.ordinate_grid_sha256(curve.levels, curve.aeps)
    assert metadata_13["events_sha256"] == results_13.events_sha256(table)
    assert metadata_13["level_value_definition"] == "realization"
    np.testing.assert_array_equal(columns_13["x"], columns["x"])


def test_a_13_artifact_with_event_scale_beta_metadata_still_reads(tmp_path: Path) -> None:
    # A 1.3 artifact written before the annual-scale Beta keeps its event-scale keys and reads unchanged.
    curve, table = _single()
    metadata = {**results_13.metadata_for(curve, table), "version": "1.3", "uncertainty_method": "beta-erl",
                "erl_years_input": 20.0, "erl_provenance": "input", "n_eff_events": 40.0}
    document = {k: (repr(v) if isinstance(v, float) else v) for k, v in metadata.items()}
    parquet, _ = results_13._results._write_artifact(tmp_path / "old13", "curves", results_13.curves_table(curve),
                                                     dict(sorted(document.items())), checker=dict)
    _, read = results_13.read_frequency_curves(parquet)
    assert read["version"] == "1.3" and read["n_eff_events"] == 40.0


def test_a_12_artifact_reads_with_the_13_columns_filled(tmp_path: Path) -> None:
    from test_results import _results, _metadata  # noqa: PLC0415  (the 1.2 writer's own fixtures)
    table = results_12.curves_table(_results())
    parquet, _ = results_12.write_frequency_curves(tmp_path / "old", table, _metadata())
    columns, metadata = results_13.read_frequency_curves(parquet)
    assert metadata["version"] == "1.2"
    assert bool(np.all(np.isnan(columns["expected"]))) and bool(np.all(columns["flags"] == 0))


def test_one_uncertainty_product_fills_the_limit_columns() -> None:
    rates = 2.0
    depths = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0])
    masses = np.array([0.3, 0.2, 0.2, 0.15, 0.1, 0.05])
    table = EventTable.from_arrays(depths, masses, lambda_basin=rates, storm_id=[0, 1, 2, 3, 4, 5],
                                   targets=["Basin/Depth"])
    curve = assemble(table, measures.EnumeratedPairs(), levels=[1.0, 2.0], aeps=[0.5, 0.1, 0.02])
    limits = beta.beta_limits_at_erl(curve.realizations[0][0], measures.EnumeratedPairs(), erl_years=20.0,
                                     aeps=[0.5, 0.1, 0.02])
    columns = results_13.curves_table(curve, limits).to_pydict()
    level = [i for i, axis in enumerate(columns["axis"]) if axis == "level-at-aep"]
    assert [columns["lower"][i] for i in level] == limits.lower.tolist()
    metadata = results_13.metadata_for(curve, table, uncertainty=limits)
    assert metadata["uncertainty_method"] == "beta-erl" and metadata["erl_years_input"] == 20.0
    assert metadata["beta_method"] == "annual-order-statistic-beta"
    for gone in ("n_eff_events", "basin_hit_rate", "hit_fraction"):
        assert gone not in metadata
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2000, 2001, 2001, 2002, 2002])
    boot = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0, 2.0],
                                          aeps=[0.5, 0.1, 0.02], seed=3, n_replicates=20)
    columns = results_13.curves_table(curve, boot).to_pydict()
    assert [columns["lower_enforced"][i] for i in level] == boot.lower_enforced.tolist()
    with pytest.raises(ValueError, match="never"):
        results_13.curves_table(curve, [limits, boot])
    years5 = CatalogYears.from_storm_years([2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007],
                                           [2000, 2001, 2002, 2003, 2004, 2005])
    jack = jackknife.circular_jackknife(table, measures.EnumeratedPairs(), years5, aeps=[0.5, 0.1, 0.02], d=3, experimental=True)
    columns = results_13.curves_table(curve, jack).to_pydict()
    assert [columns["status"][i] for i in level] == jack.rows[:, 9].astype(int).tolist()


def test_metadata_checks_refuse_contract_violations(tmp_path: Path) -> None:
    curve, table = _single()
    metadata = results_13.metadata_for(curve, table)
    for key, value in (("uncertainty_method", "other"), ("level_value_definition", "other"), ("version", "1.2"),
                       ("version", "1.3")):
        with pytest.raises(ValueError):
            results_13.write_frequency_curves(tmp_path / "x", results_13.curves_table(curve), {**metadata, key: value})
    with pytest.raises(ValueError, match="erl_years_input"):
        results_13.write_frequency_curves(tmp_path / "x", results_13.curves_table(curve),
                                          {**metadata, "uncertainty_method": "beta-erl"})
    beta_metadata = {**metadata, "uncertainty_method": "beta-erl", "erl_years_input": 20.0}
    for retired in ("n_eff_events", "basin_hit_rate", "hit_fraction"):
        with pytest.raises(ValueError, match=retired):
            results_13.write_frequency_curves(tmp_path / "x", results_13.curves_table(curve),
                                              {**beta_metadata, retired: 1.0})
    incomplete = dict(metadata)
    del incomplete["events_sha256"]
    with pytest.raises(ValueError, match="lacks"):
        results_13.write_frequency_curves(tmp_path / "x", results_13.curves_table(curve), incomplete)


def test_command_line_assembles_a_recipe_and_its_responses(tmp_path: Path) -> None:
    recipe = fx.mode2_recipe()
    write_recipe(tmp_path / "recipe", recipe)
    events = recipe.events()
    n = events.rows
    status = np.where(events["status"] == EventStatus.ROUTE, ResponseStatus.ROUTED, ResponseStatus.NOT_ROUTED)
    columns = {"event_index": events["event_index"], "realization_id": events["realization_id"],
               "target_id": np.array(["Dam/Outflow"] * n, dtype=object),
               "value": np.where(status == 0, 100.0 + np.arange(n), np.nan), "status": status.astype(np.int8)}
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="example-model", model_identity="a" * 64,
                                targets={"Dam/Outflow": {"units": "cfs", "harvest": "peak"}}, generator="stochastics",
                                generator_version="0.3.0")
    write_responses(tmp_path / "responses.parquet", RoutedResponses(metadata, ResponseTable(columns)))
    status_code = main(["postprocess", "assemble", "--recipe", str(tmp_path / "recipe"), "--responses",
                        str(tmp_path / "responses.parquet"), "--out", str(tmp_path / "curves")])
    assert status_code == 0
    read, read_metadata = results_13.read_frequency_curves(tmp_path / "curves.curves.parquet")
    assert read_metadata["recipe_fingerprint"] == recipe.fingerprint
    assert read_metadata["responses_sha256"] == results_12.file_sha256(tmp_path / "responses.parquet")
    assert read_metadata["measure"] == "stratified-annual"
    assert main(["postprocess"]) == 2


def _depth_responses(recipe: Any) -> RoutedResponses:
    """Responses that are each routed row's basin depth."""
    events = recipe.events()
    n = events.rows
    status = np.where(np.asarray(events["status"]) == EventStatus.ROUTE, ResponseStatus.ROUTED,
                      ResponseStatus.NOT_ROUTED)
    columns = {"event_index": events["event_index"], "realization_id": events["realization_id"],
               "target_id": np.array(["basin/depth"] * n, dtype=object),
               "value": np.where(status == ResponseStatus.ROUTED, np.asarray(events["basin_average_depth"]), np.nan),
               "status": status.astype(np.int8)}
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="test", model_identity="a" * 64,
                                targets={"basin/depth": {"units": "in", "harvest": "peak"}}, generator="stochastics",
                                generator_version="0.3.0")
    return RoutedResponses(metadata, ResponseTable(columns))


def test_command_line_reads_self_normalized_stratum_weights_with_their_ratio_variance(tmp_path: Path) -> None:
    # A site-mixture recipe's rows in one stratum carry unequal importance weights; the binomial form of equal
    # weights reports a naive run's standard errors for it (a 100-year importance smoke run showed SE / AEP 0.29,
    # 0.70 and 0.99 at AEP 0.1, 0.02 and 0.01, the 100-year binomial value). The rows are self-normalized to the
    # stratum mass, so each stratum is a ratio estimate read by its linearized variance.
    from apply.test_temperature_apply import World  # noqa: PLC0415
    from stochastics.recipe import GridDeclaration  # noqa: PLC0415
    from stochastics.recipe.sst import generate_sst_fixed_quota  # noqa: PLC0415
    from stochastics.sampling.site_mixture import SiteMixture  # noqa: PLC0415
    from stochastics.transposition.depth_table import TranspositionDepthTable  # noqa: PLC0415
    from stochastics.transposition.importance import SiteMixtureDesign  # noqa: PLC0415

    world = World()
    depths = TranspositionDepthTable.create(world.kernels, None)
    mixture = SiteMixture.build(depths.nominal_probabilities, {"basin": depths.depths}, defensive=0.2,
                                tops=(0.05, 0.2), band_shares=(0.2, 0.3, 0.5))
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    recipe = generate_sst_fixed_quota(SiteMixtureDesign(mixture, depths), world.catalog, world.kernels, grid=grid,
                                      events_per_stratum=200, master_seed=19)
    responses = _depth_responses(recipe)
    write_recipe(tmp_path / "recipe", recipe)
    write_responses(tmp_path / "responses.parquet", responses)
    assert main(["postprocess", "assemble", "--recipe", str(tmp_path / "recipe"), "--responses",
                 str(tmp_path / "responses.parquet"), "--out", str(tmp_path / "curves")]) == 0
    read, _ = results_13.read_frequency_curves(tmp_path / "curves.curves.parquet")
    table = EventTable.from_recipe(recipe, responses)
    weights = np.asarray(table.weight)
    assert weights.max() > 1.5 * weights[weights > 0].min()
    assert table.normalization == "self-normalized-within-stratum"
    weighted = results_13.curves_table(assemble(table, measures.StratifiedAnnual(
        weighted_errors="self-normalized"))).to_pydict()
    binomial = results_13.curves_table(assemble(table, measures.StratifiedAnnual())).to_pydict()
    np.testing.assert_allclose(np.asarray(read["standard_error"]), np.asarray(weighted["standard_error"]),
                               rtol=1e-12, equal_nan=True)
    assert not np.allclose(np.asarray(weighted["standard_error"]), np.asarray(binomial["standard_error"]),
                           equal_nan=True)


def test_command_line_keeps_the_binomial_error_of_equal_weights() -> None:
    from stochastics.cli.postprocess import _measure  # noqa: PLC0415

    table = EventTable.from_arrays(np.arange(1.0, 9.0), np.full(8, 0.125), stratum_id=np.repeat([0, 1], 4),
                                   year_id=np.tile([0, 1], 4), synthetic_years=2)
    assert _measure("auto", table, "renormalize_within_bin", False).weighted_errors is False
    unequal = EventTable.from_arrays(np.arange(1.0, 9.0), np.array([0.1, 0.2, 0.3, 0.4] * 2) / 2,
                                     stratum_id=np.repeat([0, 1], 4), year_id=np.tile([0, 1], 4), synthetic_years=2)
    assert _measure("stratified-annual", unequal, "renormalize_within_bin", False).weighted_errors == "self-normalized"
    other = dataclasses.replace(unequal, normalization="unnormalized")
    assert _measure("stratified-annual", other, "renormalize_within_bin", False).weighted_errors is True


def test_rows_the_kernel_does_not_bin_leave_equal_weights_binomial() -> None:
    # A zero-mass row in a stratum and skipped-mass rows outside every stratum are not binned: they do not make the
    # stratum's weights unequal.
    from stochastics.cli.postprocess import _measure  # noqa: PLC0415
    from stochastics.postprocess import survival  # noqa: PLC0415

    channel = np.array([survival.CHANNEL_ROUTED] * 4 + [survival.CHANNEL_NONE] + [survival.CHANNEL_SKIPPED_MASS] * 2)
    table = EventTable.from_arrays(np.arange(1.0, 8.0), np.array([0.25] * 4 + [0.0, 0.1, 0.3]),
                                   stratum_id=np.array([0] * 5 + [-1, -1]), channel=channel,
                                   year_id=np.array([0, 1, 0, 1, 0, 1, 0]), synthetic_years=2)
    assert _measure("stratified-annual", table, "renormalize_within_bin", False).weighted_errors is False


def test_ess_annual_is_flagged_unavailable_on_every_row_without_it(tmp_path: Path) -> None:
    from stochastics.postprocess import errors  # noqa: PLC0415

    curve, table = _single()
    columns = results_13.curves_table(curve).to_pydict()
    flags = np.asarray(columns["flags"])
    ess = np.asarray(columns["ess_annual"])
    assert errors.FLAG_ESS_ANNUAL_UNAVAILABLE == 128
    # The stratified identity-link read computes ess_annual on its interior aep-at-level rows (text revision 62);
    # bit 128 marks exactly the rows left NaN, every level-at-aep row among them.
    np.testing.assert_array_equal(np.isnan(ess), (flags & errors.FLAG_ESS_ANNUAL_UNAVAILABLE) > 0)
    level = np.asarray(columns["axis"]) == "level-at-aep"
    assert bool(np.all(np.isnan(ess[level]))) and bool(np.any(np.isfinite(ess[~level])))
    curve_flags = np.concatenate([curve.flags[t] for t in range(len(curve.targets))])  # AEPs already descending
    np.testing.assert_array_equal(flags[level] & ~errors.FLAG_ESS_ANNUAL_UNAVAILABLE, curve_flags)
    assert not any(bool(np.any(f & errors.FLAG_ESS_ANNUAL_UNAVAILABLE)) for f in curve.flags)
    parquet, _ = results_13.write_frequency_curves(tmp_path / "c", results_13.curves_table(curve),
                                                   results_13.metadata_for(curve, table))
    read, _ = results_13.read_frequency_curves(parquet)
    np.testing.assert_array_equal(np.asarray(read["flags"]), flags)


def test_target_ids_split_at_the_last_slash() -> None:
    # Element names are user text and may hold a slash; output types never do.
    from stochastics.responses.legacy import target_id  # noqa: PLC0415

    assert results_13._split(target_id("Reach A/B", "Outflow")) == ("Reach A/B", "Outflow")
    assert results_13._split("Junction-1") == ("Junction-1", "")


def test_the_storm_rate_and_parent_refit_products_record_their_inputs() -> None:
    from stochastics.postprocess.results import _checked_metadata

    base = {key: "x" for key in ("contract", "version", "measure", "exceedance", "inversion", "method_version", "ordinate_grid_sha256",
                                 "events_sha256", "recipe_fingerprint", "numerics_version", "numerics_sha256", "ensemble_reader", "mode",
                                 "generator", "generator_version", "platform")}
    base |= {"contract": "stochastics.results.frequency-curves", "version": "1.5", "level_value_definition": "realization"}
    rate = base | {"uncertainty_method": "storm-rate", "erl_years_input": 116.3, "rate_c": 1.16, "overlap": True}
    assert _checked_metadata(rate)["rate_c"] == "1.16" and _checked_metadata(rate)["overlap"] == "true"
    with pytest.raises(ValueError, match="rate_c"):
        _checked_metadata(base | {"uncertainty_method": "storm-rate", "erl_years_input": 116.3})
    refit = base | {"uncertainty_method": "parent-refit", "record_years": 116, "replicates": 200, "seed_stream": "ParentBand/k/draws",
                    "parent_kind": "catalog-pooled-gpd"}
    assert _checked_metadata(refit)["record_years"] == 116
    with pytest.raises(ValueError, match="parent_kind"):
        _checked_metadata({k: v for k, v in refit.items() if k != "parent_kind"})


def test_weights_a_rounding_apart_are_equal() -> None:
    from stochastics.cli.postprocess import _measure  # noqa: PLC0415

    weights = np.full(8, 0.125)
    weights[3] = np.nextafter(0.125, 1.0)
    table = EventTable.from_arrays(np.arange(1.0, 9.0), weights, stratum_id=np.zeros(8, dtype=np.int64),
                                   year_id=np.tile([0, 1], 4), synthetic_years=2)
    assert _measure("stratified-annual", table, "renormalize_within_bin", False).weighted_errors is False
