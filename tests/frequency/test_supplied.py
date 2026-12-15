"""Supplied precipitation uses shared Numerics quantiles and explicit uncertainty."""

import copy
import importlib

import numpy as np
import pytest

from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.tabular import EmpiricalDistribution
from pynumerics.distributions import create_distribution

FAMILIES = {
    "GeneralizedExtremeValue": [4.0, 1.0, -0.1],
    "GeneralizedPareto": [4.0, 1.0, -0.1],
    "Gumbel": [4.0, 1.0],
    "Normal": [5.0, 1.0],
    "LogNormal": [0.5, 0.2],
    "LnNormal": [5.0, 1.0],
    "PearsonTypeIII": [5.0, 1.0, 0.2],
    "LogPearsonTypeIII": [0.5, 0.2, 0.1],
    "KappaFour": [4.0, 1.0, -0.1, 0.0],
}
ROWS = [{"aep": 0.9, "depth": 3.0}, {"aep": 0.1, "depth": 8.0}, {"aep": 1e-8, "depth": 20.0}]


@pytest.fixture
def supplied():
    return importlib.import_module("stochastics.frequency.supplied")


def build(supplied, definition, **kwargs):
    return supplied.build_supplied_frequency(definition, duration_hours=72.0, unit_system="us", basis="areal", **kwargs)


def tabular(rows=ROWS):
    return {"kind": "tabular", "rows": copy.deepcopy(rows), "uncertainty": {"mode": "none"}}


def parametric(family="GeneralizedExtremeValue"):
    return {"kind": "parametric", "family": family, "parameters": FAMILIES[family], "uncertainty": {"mode": "none"}}


def test_supplied_public_boundary_exists():
    assert importlib.util.find_spec("stochastics.frequency.supplied") is not None, "supplied facade is missing"


def test_table_preview_retains_source_nodes_and_has_no_uncertainty(supplied):
    curve = build(supplied, tabular(), name="Supplied")
    assert isinstance(curve.parent_distribution, EmpiricalDistribution)
    preview = supplied.preview_supplied_frequency(FrequencyCurve.from_json(curve.to_json()))
    assert preview["source_rows"] == ROWS
    assert preview["mean_depths"] is None and preview["lower_depths"] is None and preview["upper_depths"] is None
    assert preview["parameter_sets"] is None
    assert preview["coverage"]["complete"]
    assert preview["aeps"][0] == 0.9 and preview["aeps"][-1] == 1e-8
    for row in ROWS:
        assert preview["mode_depths"][preview["aeps"].index(row["aep"])] == row["depth"]
    assert preview["mode_depths"][preview["aeps"].index(0.5)] == pytest.approx(5.5, abs=1e-14)
    assert preview["definition_sha256"] == curve.content_hash()
    assert str(curve.depth_basis.value) == "BasinAverage"


def test_short_table_preview_never_clamps_outside_source_support(supplied):
    rows = [{"aep": 0.5, "depth": 3.0}, {"aep": 0.1, "depth": 8.0}]
    preview = supplied.preview_supplied_frequency(build(supplied, tabular(rows)))
    assert not preview["coverage"]["complete"]
    assert min(preview["aeps"]) == 0.1 and max(preview["aeps"]) == 0.5
    assert preview["source_rows"] == rows
    assert any("coverage" in warning.lower() for warning in preview["warnings"])


@pytest.mark.parametrize("family", FAMILIES)
def test_catalog_certain_families_and_imported_rows_match_numerics(supplied, family):
    catalog = supplied.supplied_frequency_catalog()
    entry = next(item for item in catalog["families"] if item["name"] == family)
    parent = create_distribution(family, FAMILIES[family])
    assert [parameter["name"] for parameter in entry["parameters"]] == list(parent.parameter_names)
    definition = parametric(family)
    curve = build(supplied, definition)
    preview = supplied.preview_supplied_frequency(curve)
    np.testing.assert_array_equal(preview["mode_depths"], parent.inverse_cdf(1 - np.array(preview["aeps"])))
    assert preview["coverage"]["complete"] and preview["mean_depths"] is None
    definition["uncertainty"] = {"mode": "imported", "parameter_sets": [FAMILIES[family], FAMILIES[family]],
                               "weights": [1.0, 2.0]}
    imported = build(supplied, definition)
    restored = FrequencyCurve.from_json(imported.to_json())
    assert imported.imported_ensemble == restored.imported_ensemble
    assert imported.content_hash() == restored.content_hash()
    assert restored.imported_ensemble.values.tolist() == definition["uncertainty"]["parameter_sets"]
    assert restored.imported_ensemble.weights.tolist() == [1.0, 2.0]
    assert supplied.preview_supplied_frequency(restored)["parameter_sets"] is not None


def test_catalog_estimated_methods_are_exercised_and_reproducible(supplied):
    catalog = supplied.supplied_frequency_catalog()
    for entry in catalog["families"]:
        for method in entry["uncertainty_methods"]:
            for design in method["draw_designs"]:
                definition = parametric(entry["name"])
                definition["uncertainty"] = {
                    "mode": "estimate", "method": method["name"], "draw_design": design,
                    "effective_record_length": 150.0, "realizations": 100, "seed": 12345,
                    "confidence_interval_width": 0.9, "estimation_method": "MaximumLikelihood",
                }
                first = build(supplied, definition)
                second = build(supplied, definition)
                assert first.content_hash() == second.content_hash()
                assert first.stored_ensemble == second.stored_ensemble
                preview = supplied.preview_supplied_frequency(first)
                assert preview["mean_depths"] is not None and len(preview["parameter_sets"]) == 100
                assert np.all(np.array(preview["lower_depths"]) < np.array(preview["upper_depths"]))


@pytest.mark.parametrize("field,value,diagnostic", [
    ("rows", [], "rows"), ("rows", [{"aep": 0.5, "depth": 1.0}], "rows"),
    ("aep", True, r"rows\[1\].aep"), ("aep", "0.1", r"rows\[1\].aep"),
    ("aep", 0.0, r"rows\[1\].aep"), ("aep", 1.0, r"rows\[1\].aep"),
    ("aep", float("nan"), r"rows\[1\].aep"), ("aep", 0.95, r"rows\[1\].aep"),
    ("depth", False, r"rows\[1\].depth"), ("depth", "8", r"rows\[1\].depth"),
    ("depth", float("inf"), r"rows\[1\].depth"), ("depth", -1, r"rows\[1\].depth"),
    ("depth", 10**400, r"rows\[1\].depth"),
    ("depth", 2.0, r"rows\[1\].depth"),
])
def test_table_row_diagnostics_are_field_addressed(supplied, field, value, diagnostic):
    definition = tabular()
    if field == "rows":
        definition["rows"] = value
    else:
        definition["rows"][1][field] = value
    with pytest.raises(ValueError, match=diagnostic):
        build(supplied, definition)


def test_uncertain_table_and_unsupported_method_are_refused(supplied):
    definition = tabular()
    definition["uncertainty"] = {"mode": "estimate"}
    with pytest.raises(ValueError, match="uncertainty.mode"):
        build(supplied, definition)
    definition = parametric("Normal")
    definition["uncertainty"] = {"mode": "estimate", "method": "LinkedAsymptoticNormal"}
    with pytest.raises(ValueError, match="uncertainty.method"):
        build(supplied, definition)


@pytest.mark.parametrize("parameters,diagnostic", [
    ([4.0, True, -0.1], r"parameters\[1\]"),
    ([4.0, -1.0, -0.1], "parameters"),
    ([4.0, float("inf"), -0.1], r"parameters\[1\]"),
    ([4.0, 1.0], "parameters"),
    ([-5.0, 1.0, -0.1], "mode_depths"),
])
def test_parameter_input_and_negative_precipitation_are_refused(supplied, parameters, diagnostic):
    definition = parametric()
    definition["parameters"] = parameters
    with pytest.raises(ValueError, match=diagnostic):
        build(supplied, definition)


@pytest.mark.parametrize("uncertainty,diagnostic", [
    ({"mode": "imported", "parameter_sets": [[4.0, True, -0.1]]}, r"parameter_sets\[0\]\[1\]"),
    ({"mode": "imported", "parameter_sets": [[4.0, -1.0, -0.1]]}, r"parameter_sets\[0\]"),
    ({"mode": "imported", "parameter_sets": [[4.0, 1.0, -0.1]], "weights": [-1.0]}, r"weights\[0\]"),
    ({"mode": "imported", "parameter_sets": [[4.0, 1.0, -0.1]], "weights": [True]}, r"weights\[0\]"),
    ({"mode": "imported", "parameter_sets": [[4.0, 1.0, -0.1]], "weights": []}, "weights"),
])
def test_import_validation_never_discards_bad_rows(supplied, uncertainty, diagnostic):
    definition = parametric()
    definition["uncertainty"] = uncertainty
    with pytest.raises(ValueError, match=diagnostic):
        build(supplied, definition)


def test_definition_hash_covers_descriptors_and_ignores_display_names(supplied):
    definition = parametric()
    original = build(supplied, definition)
    renamed = build(supplied, definition, name="Renamed")
    assert original.content_hash() == renamed.content_hash()
    for kwargs in ({"duration_hours": 24.0}, {"unit_system": "si"}, {"basis": "point"}):
        options = {"duration_hours": 72.0, "unit_system": "us", "basis": "areal", **kwargs}
        changed = supplied.build_supplied_frequency(definition, **options)
        assert changed.content_hash() != original.content_hash()


def test_validation_diagnostics_expose_the_field_without_parsing_text(supplied):
    definition = tabular()
    definition["rows"][1]["depth"] = -1.0
    with pytest.raises(ValueError) as caught:
        build(supplied, definition)
    assert isinstance(caught.value, supplied.SuppliedFrequencyValidationError)
    assert caught.value.field == "definition.rows.1.depth"
    assert caught.value.message


def test_deterministic_definition_refuses_unrequested_ensemble_settings(supplied):
    definition = tabular()
    definition["uncertainty"]["parameter_sets"] = [[4.0, 1.0, -0.1]]
    with pytest.raises(ValueError, match="uncertainty.parameter_sets"):
        build(supplied, definition)


@pytest.mark.parametrize("kind,field", [
    ("tabular", "family"), ("tabular", "source"), ("parametric", "rows"), ("parametric", "parameters_typo"),
])
def test_unsupported_definition_fields_are_refused(supplied, kind, field):
    definition = tabular() if kind == "tabular" else parametric()
    definition[field] = "unexpected"
    with pytest.raises(supplied.SuppliedFrequencyValidationError) as caught:
        build(supplied, definition)
    assert caught.value.field == f"definition.{field}"


def test_extra_source_row_field_is_not_silently_discarded(supplied):
    definition = tabular()
    definition["rows"][1]["upper_depth"] = 9.0
    with pytest.raises(supplied.SuppliedFrequencyValidationError) as caught:
        build(supplied, definition)
    assert caught.value.field == "definition.rows.1.upper_depth"


def test_the_static_catalog_names_are_the_numerics_parameter_names() -> None:
    from pynumerics.distributions import FAMILIES

    from stochastics.frequency.supplied import supplied_frequency_catalog

    for family in supplied_frequency_catalog()["families"]:
        assert tuple(p["name"] for p in family["parameters"]) == FAMILIES[family["name"]].parameter_names
