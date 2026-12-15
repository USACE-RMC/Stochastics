"""Portable SST products keep IID, annual and fixed-quota weight scopes and observed/catalog depth scopes explicit.

The product writers and readers of ``stochastics.sampling.products`` over the IID and parent-strata samplers.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import datetime
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest


from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.geometry import CellWeightMask, valid_placements
from pynumerics.distributions import Normal
from stochastics.sampling import events as sst_events
from stochastics.sampling import parent_strata as sst_parent
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.transposition.kernels import ResponseKernels


def _sampler() -> tuple[sst_events.SstEventSampler, ResponseKernels]:
    """The one-storm fixture: one storm over three placements, the first dry, a POT parent at rate 2."""
    grid = make_grid(0, 0, 1, 1, rows=1, columns=3, crs_token="TEST")
    storm = make_storm(np.array([[[0, 2, 8]], [[0, 2, 8]]], dtype=np.float32), 0, 0, 1, datetime(2000, 1, 1), 0, 0, 16,
                       10)
    catalog = make_catalog(grid, [storm], 10, 2, 1, arrival_rate=2, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2], [1.0, 1.0, 1.0], 3.0)
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain), [basin]).prepare()
    parent = sst_events.make_parent("pot-gpd", threshold=10, scale=2, shape=0, arrival_rate=2,
                                    critical_duration_hours=2, depth_units="mm")
    return sst_events.create_event_sampler(kernels, depth_units="mm", critical_duration_hours=2,
                                           band_probability_ends=[.2, .8, 1], parent=parent,
                                           proposal_probabilities=[.4, .6, 0], pattern_pairing="rank-band"), kernels


def _reload_without_engine(folder: object, check: str = "") -> None:
    """Read a product in a fresh process and confirm no .NET runtime was loaded."""
    code = ("from stochastics.sampling.events import read_product; import sys; m,a=read_product(sys.argv[1]); "
            "assert 'clr' not in sys.modules" + check)
    subprocess.run([sys.executable, "-c", code, str(folder)], check=True, capture_output=True, text=True)


# -- sst_events --------------------------------------------------------------------------------------

def test_event_batch_exports_complete_likelihood_and_fresh_process_reload(tmp_path) -> None:
    sampler, _ = _sampler()
    uniforms = np.random.default_rng(1021).random((2048, 4))
    batch = sst_events.sample_events(sampler, uniforms)
    np.testing.assert_allclose(batch["event_likelihood_ratio"],
                               batch["nominal_band_probability"] / batch["proposal_band_probability"])
    np.testing.assert_allclose(batch["nominal_pair_probability"],
                               batch["proposal_pair_probability"] * batch["event_likelihood_ratio"])
    assert np.all(batch["conditional_likelihood_ratio"] == 1)
    assert np.all(batch["target_depth"] >= 10)
    assert batch["storm_index"].dtype == np.dtype("int32")
    folder = tmp_path / "events"
    sst_events.export_events(sampler, batch, folder, provenance={"seed": 1021})
    manifest, arrays = sst_events.read_product(folder)
    assert manifest["weight_scope"] == "iid-event"
    assert manifest["arrival_rate"] == 2
    assert manifest["record_count"] == 2048
    np.testing.assert_array_equal(arrays["log_event_likelihood_ratio"], batch["log_event_likelihood_ratio"])
    _reload_without_engine(folder, "; assert m['record_count']==2048")
    with pytest.raises(FileExistsError):
        sst_events.export_events(sampler, batch, folder)


def test_preparation_exports_chunked_weights_and_layered_identities(tmp_path) -> None:
    sampler, _ = _sampler()
    folder = tmp_path / "prepared"
    sst_events.export_preparation(sampler, folder, pair_chunk_size=2)
    manifest, arrays = sst_events.read_product(folder)
    assert manifest["contract"] == "stochastics.sst.preparation"
    assert manifest["excluded_dry_shape_probability"] == pytest.approx(1 / 3)
    assert manifest["observed_basin_summary"]["status"] == "not-supplied"
    assert manifest["catalog"]["source_depth_interpretation"] == "catalog-selection-score"
    assert manifest["catalog"]["arrival_rate_source"] == "UserSpecified"
    assert manifest["catalog"]["storms"][0]["date"] == "2000-01-01T00:00:00.0000000"
    assert manifest["parent"]["interpretation"] == "PotGpd"
    assert len(manifest["pair_chunks"]) == 2
    chunks = list(sst_events.iter_pair_chunks(folder))
    assert sum(len(c["depth"]) for c in chunks) == 3
    assert sum(c["nominal_pair_probability"].sum() for c in chunks) == pytest.approx(1)
    assert sum(c["proposal_pair_probability"].sum() for c in chunks) == pytest.approx(1)
    for chunk in chunks:
        eligible = chunk["band_index"] >= 0
        np.testing.assert_allclose(chunk["nominal_pair_probability"][eligible],
                                   chunk["proposal_pair_probability"][eligible] * chunk["event_likelihood_ratio"][eligible])
    assert manifest["transposed_depth_summary"]["maximum"] == 16
    assert arrays["storm_maximum_transposed_depth"].tolist() == [16]
    assert arrays["band_nominal_probability"].sum() == 1
    assert set(manifest["identities"]) >= {"rainfall", "metrics", "exposures", "parent_rate", "proposal",
                                           "catalog_legacy"}
    assert manifest["parent"]["upper_endpoint"] is None
    assert manifest["parent"]["upper_unbounded"] is True
    with (folder / manifest["pair_chunks"][0]["file"]).open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        list(sst_events.iter_pair_chunks(folder))


def test_portable_reader_rejects_path_escape_and_scope_corruption(tmp_path) -> None:
    sampler, _ = _sampler()
    folder = tmp_path / "events"
    batch = sst_events.sample_events(sampler, np.full((4, 4), .5))
    sst_events.export_events(sampler, batch, folder)
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["weight_scope"] = "annual-maximum"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="scope"):
        sst_events.read_product(folder)
    manifest["weight_scope"] = "iid-event"
    manifest["arrays"]["file"] = "../foreign.npz"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="file"):
        sst_events.read_product(folder)


def test_scaling_exports_subbasin_hyetographs() -> None:
    sampler, kernels = _sampler()
    batch = sst_events.sample_events(sampler, np.array([[.9, .5, .5, .7]]))
    result = sst_events.scale_event(kernels, sampler.depth_table, int(batch["pair_index"][0]),
                                    float(batch["target_depth"][0]))
    assert result["subbasin_depths"].shape == (1, 2)
    assert result["global_peak_depth"] == pytest.approx(batch["target_depth"][0])
    assert result["subbasin_depths"].sum() == pytest.approx(batch["target_depth"][0])
    with pytest.raises(ValueError, match="scaling mode"):
        sst_events.scale_event(kernels, sampler.depth_table, 0, 5.0, scaling_mode="entire_pattern")


def test_preparation_accepts_numpy_calibration_and_preserves_nonfinite_diagnostics(tmp_path) -> None:
    sampler, _ = _sampler()
    folder = tmp_path / "summary"
    sst_events.export_preparation(sampler, folder, include_pairs=False,
                                  calibration={"anchor_depths": np.array([10.0, 12.0])},
                                  diagnostics={"ceiling_return_period": np.inf})
    manifest, _ = sst_events.read_product(folder)
    assert manifest["calibration"]["anchor_depths"] == [10.0, 12.0]
    assert manifest["diagnostics"]["ceiling_return_period"] == {"nonfinite": "positive-infinity"}


def test_event_writer_rejects_wrong_band_binding_and_broken_scaling(tmp_path) -> None:
    sampler, _ = _sampler()
    batch = sst_events.sample_events(sampler, np.full((4, 4), .5))
    batch["band_index"][:] = 0
    with pytest.raises(ValueError, match="band"):
        sst_events.export_events(sampler, batch, tmp_path / "wrong-band")
    batch = sst_events.sample_events(sampler, np.full((4, 4), .5))
    batch["multiplier"][:] = -1
    with pytest.raises(ValueError, match="depth|multiplier"):
        sst_events.export_events(sampler, batch, tmp_path / "bad-scale")


def test_portable_conditioning_keeps_tiny_positive_wet_mass(tmp_path) -> None:
    grid = make_grid(0, 0, 1, 1, rows=1, columns=1, crs_token="TEST")
    storms = [make_storm(np.full((2, 1, 1), depth, dtype=np.float32), 0, 0, 1, datetime(2000 + j, 1, 1), 0, 0,
                         2 * depth, exposure)
              for j, (depth, exposure) in enumerate([(0, 1), (2, 1e18)])]
    catalog = make_catalog(grid, storms, 10, 2, 1, arrival_rate=2, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, basin)).prepare()
    parent = sst_events.make_parent("pot-gpd", threshold=10, scale=2, shape=0, arrival_rate=2,
                                    critical_duration_hours=2, depth_units="mm")
    sampler = sst_events.create_event_sampler(kernels, parent=parent, depth_units="mm", critical_duration_hours=2,
                                              band_probability_ends=[1], pattern_pairing="rank-band")
    folder = tmp_path / "tiny-wet"
    sst_events.export_preparation(sampler, folder)
    manifest, _ = sst_events.read_product(folder)
    chunks = list(sst_events.iter_pair_chunks(folder))
    assert manifest["eligible_shape_probability"] == pytest.approx(1e-18, rel=1e-12, abs=0)
    np.testing.assert_array_equal(chunks[0]["nominal_pair_probability"], [0, 1])


def test_observed_and_point_summaries_keep_quality_and_distinct_scope(tmp_path) -> None:
    sampler, _ = _sampler()
    scan = SimpleNamespace(
        fingerprint="observed-source",
        plan=SimpleNamespace(durations_h=[2], first_start="2000-01-01", last_start="2000-01-02"),
        quality=(MappingProxyType({"incomplete_hours": 1}),), input_entries=({"source_sha256": "source-pin"},),
        starts=np.array(["2000-01-01", "2000-01-02"], dtype="datetime64[h]"), years=np.array([2000]),
        eligible_years=np.array([False]), basin_maxima_mm=np.array([[12.0]]),
        cell_maxima_mm=np.array([[[13.0, 14.0]]]), depths_mm={2: np.array([12.0, np.nan])})
    sst_events.export_preparation(sampler, tmp_path / "observed", observed_scan=scan, include_pairs=False)
    manifest, arrays = sst_events.read_product(tmp_path / "observed")
    assert manifest["observed_basin_summary"]["interpretation"] == "observed-fixed-basin"
    assert manifest["observed_basin_summary"]["complete_year_count"] == 0
    assert manifest["transposed_depth_summary"]["maximum"] == 16
    np.testing.assert_array_equal(arrays["observed_cell_annual_maxima_mm"], scan.cell_maxima_mm)
    np.testing.assert_array_equal(arrays["observed_basin_depth_2h_mm"], scan.depths_mm[2])


def test_rate_and_proposal_edits_reuse_the_metric_layer(tmp_path) -> None:
    sampler, kernels = _sampler()
    changed = kernels.catalog.with_arrival_rate(3, "calibrated")
    new_kernels = ResponseKernels(changed, kernels.watershed, kernels.placement_region).prepare()
    parent = sst_events.make_parent("annual-gev", location=20, scale=2, shape=0, critical_duration_hours=2,
                                    depth_units="mm")
    variant = sst_events.create_event_sampler(new_kernels, depth_units="mm", critical_duration_hours=2,
                                              band_probability_ends=[.2, .8, 1], parent=parent,
                                              proposal_probabilities=[.5, .5, 0], depth_table=sampler.depth_table, pattern_pairing="rank-band")
    sst_events.export_preparation(sampler, tmp_path / "base", include_pairs=False)
    sst_events.export_preparation(variant, tmp_path / "variant", include_pairs=False)
    base, _ = sst_events.read_product(tmp_path / "base")
    modified, _ = sst_events.read_product(tmp_path / "variant")
    assert base["identities"]["metrics"] == modified["identities"]["metrics"]
    assert base["identities"]["rainfall"] == modified["identities"]["rainfall"]
    assert base["identities"]["parent_rate"] != modified["identities"]["parent_rate"]
    assert base["identities"]["proposal"] != modified["identities"]["proposal"]
    assert modified["arrival_rate"] == modified["parent"]["arrival_rate"] == 3
    with pytest.raises(ValueError, match="duration"):
        sst_events.create_event_sampler(new_kernels, depth_units="mm", critical_duration_hours=1,
                                        band_probability_ends=[1], depth_table=sampler.depth_table, pattern_pairing="rank-band")


def test_direct_annual_sampling_labels_weights_and_handles_the_empty_year_atom(tmp_path) -> None:
    sampler, kernels = _sampler()
    uniforms = np.array([[.01, .5, .5], [.5, .2, .9], [.999999, .8, .3]])
    annual = sst_events.sample_annual_maxima(sampler, uniforms, below_threshold="zero-event")
    values = annual["arrays"]
    assert annual["weight_scope"] == "annual-maximum"
    np.testing.assert_array_equal(values["annual_likelihood_ratio"], 1)
    assert values["target_depth"][0] == 0
    assert values["pair_index"][0] == -1
    np.testing.assert_allclose(values["target_depth"][1:], 10 + 2 * np.log(2 / -np.log(uniforms[1:, 0])))
    assert values["band_index"][-1] == 1
    result = sst_events.scale_event(kernels, sampler.depth_table, int(values["pair_index"][-1]),
                                    values["target_depth"][-1])
    assert result["global_peak_depth"] == pytest.approx(values["target_depth"][-1])
    sst_events.export_annual_maxima(sampler, annual, tmp_path / "annual")
    manifest, restored = sst_events.read_product(tmp_path / "annual")
    assert manifest["weight_scope"] == "annual-maximum"
    np.testing.assert_array_equal(restored["target_depth"], values["target_depth"])
    with pytest.raises(ValueError, match="schema|columns"):
        sst_events.export_events(sampler, values, tmp_path / "wrong-scope")
    uncensored = sst_events.sample_annual_maxima(sampler, uniforms, below_threshold="scale")
    assert 0 < uncensored["arrays"]["target_depth"][0] < 10
    assert uncensored["arrays"]["pair_index"][0] >= 0


# -- sst_parent --------------------------------------------------------------------------------------

def test_all_export_families_reject_the_wrong_parent_context(tmp_path) -> None:
    source, kernels = _sampler()
    wrong_parent = sst_events.make_parent("pot-gpd", threshold=1000, scale=2, shape=0, arrival_rate=2,
                                          critical_duration_hours=2, depth_units="mm")
    wrong = sst_events.create_event_sampler(kernels, depth_units="mm", critical_duration_hours=2,
                                            band_probability_ends=[.2, .8, 1], parent=wrong_parent,
                                            proposal_probabilities=[.4, .6, 0], depth_table=source.depth_table, pattern_pairing="rank-band")
    with pytest.raises(ValueError, match="sampling context"):
        sst_events.export_events(wrong, sst_events.sample_events(source, np.full((4, 4), .5)), tmp_path / "wrong-iid")
    with pytest.raises(ValueError, match="sampling context"):
        sst_events.export_annual_maxima(
            wrong, sst_events.sample_annual_maxima(source, np.full((4, 3), .5), below_threshold="zero-event"),
            tmp_path / "wrong-annual")
    magnitude = sst_parent.make_stratification(number_of_bins=3)
    first = sst_parent.create_parent_sampler(source, magnitude)
    other = sst_parent.create_parent_sampler(wrong, magnitude)
    for scope in ["iid-event", "annual-maximum", "fixed-quota-event", "fixed-quota-annual"]:
        batch = sst_parent.sample_parent_events(first, np.full((6, 3), .5), weight_scope=scope)
        with pytest.raises(ValueError, match="sampling context"):
            sst_parent.export_parent_events(other, batch, tmp_path / scope)


@pytest.mark.parametrize("scope", ["iid-event", "annual-maximum", "fixed-quota-event", "fixed-quota-annual"])
def test_reader_reconstructs_the_parent_law_and_support(tmp_path, scope: str) -> None:
    source, _ = _sampler()
    sampler = sst_parent.create_parent_sampler(source, sst_parent.make_stratification(number_of_bins=3))
    batch = sst_parent.sample_parent_events(sampler, np.full((6, 3), .5), weight_scope=scope)
    folder = tmp_path / "product"
    sst_parent.export_parent_events(sampler, batch, folder)
    manifest_path = folder / "manifest.json"
    metadata = json.loads(manifest_path.read_text())
    metadata["parent"]["threshold"] = 1000
    manifest_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="parent|quantile"):
        sst_events.read_product(folder)
    batch["arrays"]["band_index"][0] = 100000
    with pytest.raises(ValueError, match="support|identit"):
        sst_parent.export_parent_events(sampler, batch, tmp_path / "bad-support")


@pytest.mark.parametrize("annual", [False, True])
def test_original_export_readers_reconstruct_parent_quantiles(tmp_path, annual: bool) -> None:
    sampler, _ = _sampler()
    if annual:
        batch = sst_events.sample_annual_maxima(sampler, np.full((3, 3), .5), below_threshold="zero-event")
        sst_events.export_annual_maxima(sampler, batch, tmp_path / "data")
    else:
        batch = sst_events.sample_events(sampler, np.full((3, 4), .5))
        sst_events.export_events(sampler, batch, tmp_path / "data")
    path = tmp_path / "data" / "manifest.json"
    meta = json.loads(path.read_text())
    meta["parent"]["threshold"] = 1000
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="parent|quantile"):
        sst_events.read_product(tmp_path / "data")


def test_conditional_probability_provenance_and_empty_annual_atom(tmp_path) -> None:
    source, kernels = _sampler()
    source = sst_events.create_event_sampler(kernels, depth_units="mm", critical_duration_hours=2,
                                             band_probability_ends=[1], parent=source.parent.definition, pattern_pairing="rank-band")
    sampler = sst_parent.create_parent_sampler(source, sst_parent.make_stratification(number_of_bins=3))
    batch = sst_parent.sample_parent_events(sampler, np.full((6, 3), .5))
    for name in ["conditional_nominal_probability", "conditional_proposal_probability"]:
        batch["arrays"][name] *= .8
    with pytest.raises(ValueError, match="Conditional probabilities"):
        sst_parent.export_parent_events(sampler, batch, tmp_path / "bad-probability")
    batch = sst_parent.sample_parent_events(sampler, np.full((6, 3), .5), weight_scope="fixed-quota-annual")
    batch["arrays"]["parent_probability"][0] = 1e-10
    with pytest.raises(ValueError, match="Empty annual"):
        sst_parent.export_parent_events(sampler, batch, tmp_path / "bad-atom")


@pytest.mark.parametrize("composed", [False, True])
def test_generic_parent_replay_exports_and_reloads(tmp_path, composed: bool) -> None:
    source, kernels = _sampler()
    parent = RainfallParentDefinition.annual_distribution(Normal(100, 10), 2, "mm")
    aligned = sst_events.create_event_sampler(kernels, depth_units="mm", critical_duration_hours=2,
                                              band_probability_ends=[1], parent=parent, depth_table=source.depth_table, pattern_pairing="rank-band")
    folder = tmp_path / "generic"
    if composed:
        sampler = sst_parent.create_parent_sampler(aligned, sst_parent.make_stratification(number_of_bins=3))
        batch = sst_parent.sample_parent_events(sampler, np.random.default_rng(92301).random((30, 3)))
        sst_parent.export_parent_events(sampler, batch, folder)
    else:
        batch = sst_events.sample_events(aligned, np.random.default_rng(92302).random((30, 4)))
        sst_events.export_events(aligned, batch, folder)
    metadata, _ = sst_events.read_product(folder)
    assert metadata["parent"]["resolved_law"] == "annual-cdf-quantile-adapter"
    assert "parent_depths" in metadata["selected_support"]["columns"]
    _reload_without_engine(folder)


def test_legacy_v1_product_remains_readable_with_analytic_checks(tmp_path) -> None:
    sampler, _ = _sampler()
    folder = tmp_path / "legacy"
    sst_events.export_events(sampler, sst_events.sample_events(sampler, np.full((3, 4), .5)), folder)
    path = folder / "manifest.json"
    metadata = json.loads(path.read_text())
    metadata["version"] = "1.0"
    metadata.pop("selected_support")
    path.write_text(json.dumps(metadata))
    restored, arrays = sst_events.read_product(folder)
    assert restored["version"] == "1.0" and len(arrays["pair_index"]) == 3
    metadata["parent"]["threshold"] = 1000
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="parent|quantile"):
        sst_events.read_product(folder)


def test_parent_proposals_export_components_and_preserve_physical_depth(tmp_path) -> None:
    aligned, kernels = _sampler()
    aligned = sst_events.create_event_sampler(kernels, depth_units="mm", critical_duration_hours=2,
                                              band_probability_ends=[1], parent=aligned.parent.definition,
                                              depth_table=aligned.depth_table, pattern_pairing="rank-band")
    sampler = sst_parent.create_parent_sampler(aligned, sst_parent.make_stratification(number_of_bins=3),
                                               pattern_depth_exponent=1)
    uniforms = np.random.default_rng(92241).random((2400, 3))
    batch = sst_parent.sample_parent_events(sampler, uniforms, proposal_probabilities=[.4, .4, .2])
    a = batch["arrays"]
    np.testing.assert_allclose(a["combined_weight"], a["parent_weight"] * a["conditional_likelihood_ratio"])
    assert np.any(a["conditional_likelihood_ratio"] != 1)
    assert np.any(a["parent_weight"] != 1)
    for i in range(10):
        scaled = sst_events.scale_event(kernels, aligned.depth_table, int(a["pair_index"][i]), float(a["target_depth"][i]))
        assert scaled["global_peak_depth"] == pytest.approx(a["target_depth"][i])
    folder = tmp_path / "iid"
    sst_parent.export_parent_events(sampler, batch, folder)
    meta, arrays = sst_events.read_product(folder)
    assert meta["weight_scope"] == "iid-event"
    np.testing.assert_array_equal(arrays["combined_weight"], a["combined_weight"])
    _reload_without_engine(folder, "; assert m['weight_scope']=='iid-event'")


def test_fixed_quota_and_annual_products_cannot_masquerade_as_iid(tmp_path) -> None:
    aligned, _ = _sampler()
    sampler = sst_parent.create_parent_sampler(aligned, sst_parent.make_stratification(number_of_bins=3))
    uniforms = np.random.default_rng(92242).random((90, 3))
    for scope in ["fixed-quota-event", "fixed-quota-annual", "annual-maximum"]:
        batch = sst_parent.sample_parent_events(sampler, uniforms, weight_scope=scope)
        folder = tmp_path / scope
        sst_parent.export_parent_events(sampler, batch, folder)
        m, a = sst_events.read_product(folder)
        assert m["weight_scope"] == scope
        if scope.startswith("fixed-quota"):
            assert a["parent_weight"].sum() == pytest.approx(1)
    bad = sst_parent.sample_parent_events(sampler, uniforms)
    bad["arrays"]["combined_weight"][0] *= 2
    with pytest.raises(ValueError, match="weight"):
        sst_parent.export_parent_events(sampler, bad, tmp_path / "invalid")


# -- a selection-weighted catalog --------------------------------------------------------------------

def _weighted_sampler(weights: list[float] | None, multiplicities: list[int] | None) -> sst_events.SstEventSampler:
    """Two storms of unequal exposure over three placements, the first of each dry, under a declared rate."""
    grid = make_grid(0, 0, 1, 1, rows=1, columns=3, crs_token="TEST")
    storms = [make_storm(np.array([[[0, depth, 2 * depth]]], dtype=np.float32), 0, 0, 1,
                         datetime(2000, 1, 1 + j), 0, 0, depth, years)
              for j, (depth, years) in enumerate(((3.0, 10.0), (5.0, 20.0)))]
    catalog = make_catalog(grid, storms, 10, 1, 1, arrival_rate=2, arrival_rate_source="user_specified")
    if weights is not None:
        catalog = catalog.with_selection_weights(weights, source="fit")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2], [1.0, 1.0, 1.0], 3.0)
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain), [basin]).prepare()
    return sst_events.create_event_sampler(kernels, depth_units="mm", critical_duration_hours=None,
                                           band_probability_ends=[1.0], storm_multiplicities=multiplicities, pattern_pairing="rank-band")


def test_preparation_pair_masses_are_the_weighted_multiset_law(tmp_path) -> None:
    """The nominal pair masses of a weighted catalog under multiplicities are ``q_j m_j`` renormalized over the pairs."""
    # Arrange
    sampler = _weighted_sampler([1.0, 6.0], [2, 1])
    catalog = sampler.depth_table.catalog
    folder = tmp_path / "weighted"
    # Act
    sst_events.export_preparation(sampler, folder, pair_chunk_size=2)
    manifest, arrays = sst_events.read_product(folder)
    # Assert: the rates 1/10 and 6/20, multiplicities 2 and 1, give the shares 0.4 and 0.6.
    pairs = list(sst_events.iter_pair_chunks(folder))
    storm = np.concatenate([chunk["storm_index"] for chunk in pairs])
    nominal = np.concatenate([chunk["nominal_pair_probability"] for chunk in pairs])
    assert math.fsum(nominal) == pytest.approx(1.0, abs=1e-14)
    assert math.fsum(nominal[storm == 0]) == pytest.approx(0.4, abs=1e-14)
    np.testing.assert_array_equal(arrays["storm_selection_weights"], catalog.selection_weights)
    assert [s["selection_weight"] for s in manifest["catalog"]["storms"]] == catalog.selection_weights.tolist()
    assert manifest["catalog"]["selection_weight_source"] == "fit"


def test_preparation_identity_of_the_exposures_binds_the_weights(tmp_path) -> None:
    """Weights that change the masses change the exposures identity; unit weights leave the product as it was."""
    # Arrange
    sst_events.export_preparation(_weighted_sampler(None, None), tmp_path / "plain", include_pairs=False)
    sst_events.export_preparation(_weighted_sampler([1.0, 1.0], None), tmp_path / "unit", include_pairs=False)
    sst_events.export_preparation(_weighted_sampler([1.0, 6.0], None), tmp_path / "tilted", include_pairs=False)
    # Act
    plain, plain_arrays = sst_events.read_product(tmp_path / "plain")
    unit, _ = sst_events.read_product(tmp_path / "unit")
    tilted, _ = sst_events.read_product(tmp_path / "tilted")
    # Assert
    assert (tmp_path / "plain" / "manifest.json").read_bytes() == (tmp_path / "unit" / "manifest.json").read_bytes()
    assert plain["identities"]["exposures"] != tilted["identities"]["exposures"]
    assert "storm_selection_weights" not in plain_arrays
    assert "selection_weight" not in plain["catalog"]["storms"][0]
    assert "selection_weight_source" not in plain["catalog"]
