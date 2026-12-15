"""Tests for the ddf-table artifact and the frequency curve adapter."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from stochastics.frequency import curves
from stochastics.frequency.areal import ArealDdfTable

ASSETS = pathlib.Path(__file__).resolve().parent / "assets"


def make_table() -> ArealDdfTable:
    """Build a small synthetic areal table with distinct bound surfaces."""
    durations = (24.0, 48.0)
    aeps = (0.5, 0.01, 0.001)
    mean = np.array([[4.0, 8.0, 11.0], [5.0, 9.5, 13.0]])
    return ArealDdfTable(
        durations_hours=durations, aeps=aeps, mean=mean, lower=mean * 0.8, upper=mean * 1.25,
        units="english", series="ams", cell_size_degrees=0.05,
        cell_latitudes=(34.5, 34.55), cell_longitudes=(-93.2, -93.15),
        weights=(0.6, 0.4), weight_fingerprint="f" * 64,
        dataset={"volume_version": "NOAA Atlas 14 Volume 9 Version 2"})


def test_ddf_artifact_round_trip_bitwise(tmp_path):
    """Write then read reproduces every column bitwise with the metadata intact."""
    table = make_table()
    parquet, csv = curves.write_ddf_table(tmp_path / "blakely", table,
                                          boundary_source="gis/watershed-boundary.geojson")
    assert parquet.name == "blakely.ddf.parquet"
    assert csv.name == "blakely.ddf.csv"
    columns, metadata = curves.read_ddf_table(parquet)
    assert metadata["contract"] == curves.DDF_CONTRACT
    assert metadata["version"] == curves.DDF_CONTRACT_VERSION
    assert metadata["units"] == "english"
    assert metadata["cell_count"] == 2
    assert metadata["boundary_source"] == "gis/watershed-boundary.geojson"
    assert metadata["dataset_volume_version"] == "NOAA Atlas 14 Volume 9 Version 2"
    # duration-major rows, AEP descending within each duration
    assert columns["duration_hours"].tolist() == [24.0, 24.0, 24.0, 48.0, 48.0, 48.0]
    assert columns["aep"].tolist() == [0.5, 0.01, 0.001, 0.5, 0.01, 0.001]
    assert columns["mean"].tolist() == [4.0, 8.0, 11.0, 5.0, 9.5, 13.0]
    assert np.array_equal(columns["lower"], columns["mean"] * 0.8)
    assert np.array_equal(columns["upper"], columns["mean"] * 1.25)
    # the CSV twin repeats the metadata as leading comment lines
    text = csv.read_text(encoding="utf-8")
    assert f"# contract: {curves.DDF_CONTRACT}\n" in text
    assert text.count("\n") == 6 + len(metadata) + 1  # rows + header + metadata lines


def test_a_float_without_a_finite_value_is_omitted_not_written_as_text(tmp_path):
    # Regression: a NaN metadata value was written as the string
    # "nan" (and an infinity as "inf"), which no decimal-float reader parses as intended. An
    # optional entry without a finite value is omitted, as the results recipe omits an
    # optional entry that does not apply, and the required cell size must be positive and finite.
    import dataclasses

    parquet, csv = curves.write_ddf_table(
        tmp_path / "optional", make_table(), boundary_source="gis/watershed-boundary.geojson",
        extra_metadata={"refit_deviation": float("nan"), "depth_ceiling": float("inf"), "screening_margin": 0.25})
    _, metadata = curves.read_ddf_table(parquet)
    assert "refit_deviation" not in metadata and "depth_ceiling" not in metadata
    assert metadata["screening_margin"] == "0.25"
    text = csv.read_text(encoding="utf-8")
    assert "# refit_deviation:" not in text and "# depth_ceiling:" not in text
    assert "# screening_margin: 0.25\n" in text
    undefined_cell = dataclasses.replace(make_table(), cell_size_degrees=float("nan"))
    with pytest.raises(ValueError, match="cell_size_degrees"):
        curves.write_ddf_table(tmp_path / "required", undefined_cell, boundary_source="b")
    assert not list(tmp_path.glob("required*"))


def test_an_artifact_carrying_the_earlier_nan_text_still_reads(tmp_path):
    """Artifacts written before undefined floats were omitted carry ``"nan"``; they stay readable."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    arrow = pa.table({"duration_hours": pa.array([24.0]), "aep": pa.array([0.5]),
                      "mean": pa.array([4.0]), "lower": pa.array([3.0]), "upper": pa.array([5.0])})
    document = {"contract": curves.DDF_CONTRACT, "version": "1.0", "units": "english", "series": "ams",
                "cell_size_degrees": "0.05", "cell_count": 1, "weight_fingerprint": "f" * 64,
                "boundary_source": "b", "refit_deviation": "nan"}
    path = tmp_path / "earlier.ddf.parquet"
    pq.write_table(arrow.replace_schema_metadata({"stochastics": json.dumps(document, sort_keys=True)}), str(path))
    columns, metadata = curves.read_ddf_table(path)
    assert metadata["refit_deviation"] == "nan"
    assert columns["mean"].tolist() == [4.0]


def test_read_refuses_foreign_contract(tmp_path):
    """A frequency reader refuses a results-contract artifact loudly."""
    import pyarrow as pa

    arrow = pa.table({"duration_hours": pa.array([24.0]), "aep": pa.array([0.5]),
                      "mean": pa.array([4.0]), "lower": pa.array([3.0]), "upper": pa.array([5.0])})
    curves._write_twin(tmp_path / "foreign", "ddf", arrow, {"contract": "another.contract", "version": "1.0"})
    with pytest.raises(ValueError, match="contract"):
        curves.read_ddf_table(tmp_path / "foreign.ddf.parquet")


def test_fit_gev_matches_the_blakely_pins_bitwise():
    """The adapter reproduces the committed Blakely fit exactly (the Blakely verification's pins)."""
    lines = [line for line in (ASSETS / "blakely_areal_curve_72h.csv").read_text().splitlines()
             if line and not line.startswith("#")]
    header = lines[0].split(",")
    aep_index = header.index("aep")
    reduced_index = header.index("reduced_basin_average_in")
    aeps = [float(line.split(",")[aep_index]) for line in lines[1:]]
    depths = [float(line.split(",")[reduced_index]) for line in lines[1:]]
    fit = curves.fit_gev(aeps, depths)
    # the verification suite's exact regression pins (PrecipitationFrequencyVerification), reproduced here
    assert fit["xi"].hex() == (3.398002483276013).hex()
    assert fit["alpha"].hex() == (1.1729046705527353).hex()
    assert fit["kappa"].hex() == (-0.07542649796081152).hex()
    assert fit["point_count"] == 14
    assert not fit["kappa_at_bound"]
    assert fit["package_version"]
    assert len(fit["package_sha256"]) == 64


def test_the_adapters_name_the_implementation():
    """package_version and package_sha256 carry the package version and the frequency sources' digest."""
    from stochastics import __version__
    from stochastics.frequency._provenance import source_digest

    identity = {"package_version": __version__, "package_sha256": source_digest("stochastics.frequency")}
    fit = curves.fit_gev([0.5, 0.1, 0.01, 0.001], [4.4, 6.5, 12.3, 17.5])
    assert {key: fit[key] for key in identity} == identity
    assumed = curves.assumed_record_length()
    assert {key: assumed[key] for key in identity} == identity


def test_solve_round_trip_identity_and_determinism():
    """Feeding the sampler's own width back recovers the record length, twice."""
    fitted = {"xi": 4.0, "alpha": 1.0, "kappa": -0.1}
    aeps = [0.5, 0.01, 0.001]
    # synthetic bounds from the expected spread at 75 years: use the
    # solve itself as the reference by first computing widths through diagnostics
    probe = curves.solve_equivalent_record_length(
        fitted, aeps, [3.0, 6.0, 8.0], [5.0, 10.0, 14.0], realizations=2000)
    implied = {row["aep"]: row["implied_width"] for row in probe["diagnostics"]}
    # now feed the implied widths at the solved length back as published bounds
    centers = {0.5: 4.4, 0.01: 8.3, 0.001: 10.5}
    lower = [centers[a] - implied[a] / 2.0 for a in aeps]
    upper = [centers[a] + implied[a] / 2.0 for a in aeps]
    first = curves.solve_equivalent_record_length(fitted, aeps, lower, upper, realizations=2000)
    second = curves.solve_equivalent_record_length(fitted, aeps, lower, upper, realizations=2000)
    assert first["record_length"] == pytest.approx(probe["record_length"], rel=1e-3)
    assert first["record_length"].hex() == second["record_length"].hex()
    assert first["assumed"] is False
    assert len(first["diagnostics"]) == 3
    assert first["solve_passes"] in (1, 2)


def test_assumed_record_length_reports_assumed():
    """The bounds-free fallback carries the fallback constant and the flag."""
    assumed = curves.assumed_record_length()
    assert assumed["record_length"] == 150.0
    assert assumed["assumed"] is True


def test_expected_curve_matches_a_direct_curve_model_estimate():
    """The adapter's expected curve equals a directly built curve-model estimate bitwise,
    at the model's default sampler; the plain-draw kernel (expected.expected_curve) stays callable."""
    from stochastics.frequency.curve import FrequencyCurve
    from stochastics.frequency.enums import DepthBasis, FrequencyVariable, UnitSystem
    from stochastics.frequency.expected import expected_curve as kernel_expected_curve
    from pynumerics.distributions import GeneralizedExtremeValue

    fitted = {"xi": 4.0, "alpha": 1.0, "kappa": -0.1}
    result = curves.expected_curve(fitted, 100.0, realizations=1500, seed=321)
    model = FrequencyCurve.from_distribution(GeneralizedExtremeValue(4.0, 1.0, -0.1),
                                             FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY,
                                             24.0, DepthBasis.POINT)
    defaults = FrequencyCurve()
    model.is_uncertain = True
    model.method = defaults.method
    model.draw_design = defaults.draw_design
    model.effective_record_length = 100.0
    model.realizations = 1500
    model.prng_seed = 321
    model.estimate()
    assert model.method.value == "LinkedAsymptoticNormal" and model.draw_design.value == "LatinHypercube"
    assert result["output_aeps"] == [float(a) for a in model.probability_ordinates]
    assert [v.hex() for v in result["mean_depths"]] == [float(v).hex() for v in model.results.mean_curve]
    assert result["failed_realizations"] == model.results.parameter_sets.shape[0] - model.stored_ensemble.size
    kernel = kernel_expected_curve(GeneralizedExtremeValue(4.0, 1.0, -0.1), 100.0, 1500, 321)
    assert len(kernel.mean_depths) == len(result["mean_depths"])


def test_expected_curve_keeps_the_callers_aep_order():
    """Results follow the caller's AEP order although the model estimates in decreasing order."""
    fitted = {"xi": 4.0, "alpha": 1.0, "kappa": -0.1}
    descending = curves.expected_curve(fitted, 100.0, realizations=500, seed=7, output_aeps=[0.1, 0.01, 0.001])
    shuffled = curves.expected_curve(fitted, 100.0, realizations=500, seed=7, output_aeps=[0.01, 0.001, 0.1])
    assert shuffled["output_aeps"] == [0.01, 0.001, 0.1]
    assert shuffled["mean_depths"] == [descending["mean_depths"][1], descending["mean_depths"][2],
                                       descending["mean_depths"][0]]
    with pytest.raises(ValueError, match="distinct"):
        curves.expected_curve(fitted, 100.0, realizations=500, seed=7, output_aeps=[0.1, 0.01, 0.01])


def test_depth_units_travel_from_the_fit_through_the_expected_curve():
    """Regression: the fit and the expected curve carry the
    table's depth units, so the simulation seam can convert instead of guessing."""
    fit = curves.fit_gev([0.5, 0.1, 0.01, 0.001], [4.4, 6.5, 12.3, 17.5], units="english")
    assert fit["units"] == "in"
    expected = curves.expected_curve(fit, 100.0, realizations=500, seed=7)
    assert expected["units"] == "in"
    assert curves.fit_gev([0.5, 0.1, 0.01], [4.4, 6.5, 12.3])["units"] is None
    with pytest.raises(ValueError, match="units"):
        curves.fit_gev([0.5, 0.1, 0.01], [4.4, 6.5, 12.3], units="cubits")


def test_expected_curve_extrapolation_gate_round_trips():
    """The opt-in extrapolation gate surfaces through the adapter."""
    fitted = {"xi": 4.0, "alpha": 1.0, "kappa": -0.1}
    with pytest.raises(Exception, match="allowExtrapolationBeyondFit|extrapolation"):
        curves.expected_curve(fitted, 100.0, realizations=1000, seed=7,
                              fitted_minimum_aep=0.001, fitted_maximum_aep=0.5)
    allowed = curves.expected_curve(fitted, 100.0, realizations=1000, seed=7,
                                    allow_extrapolation_beyond_fit=True,
                                    fitted_minimum_aep=0.001, fitted_maximum_aep=0.5)
    assert any("0.001" in warning for warning in allowed["warnings"])
    assert math.isfinite(allowed["maximum_refit_relative_deviation"])
    # Regression: without the fitted range the gate cannot run, and the
    # result says so rather than extrapolating to the ladder's 1e-8 end silently.
    unchecked = curves.expected_curve(fitted, 100.0, realizations=1000, seed=7)
    assert any("No fitted AEP range" in warning for warning in unchecked["warnings"])
    assert not any("No fitted AEP range" in warning for warning in allowed["warnings"])


def test_the_solve_takes_the_sampler_by_name():
    """method and draw_design reach the options; the same names reproduce bit for bit; unknown names fail."""
    fit = curves.fit_gev([0.5, 0.1, 0.01, 0.001], [4.4, 6.5, 12.3, 17.5])
    arguments = ([0.5, 0.1, 0.01, 0.001], [3.9, 5.6, 9.8, 12.2], [4.9, 7.4, 15.1, 24.3])
    plain = curves.solve_equivalent_record_length(fit, *arguments, realizations=1000,
                                                  method="AsymptoticNormal", draw_design="SimpleRandom")
    linked = curves.solve_equivalent_record_length(fit, *arguments, realizations=1000,
                                                   method="LinkedAsymptoticNormal", draw_design="SimpleRandom")
    again = curves.solve_equivalent_record_length(fit, *arguments, realizations=1000,
                                                  method="LinkedAsymptoticNormal", draw_design="SimpleRandom")
    assert not (plain["clamped_at_minimum"] or plain["clamped_at_maximum"])
    assert linked["record_length"] != plain["record_length"]
    assert linked["record_length"] == again["record_length"]
    with pytest.raises(ValueError, match="LinkedAsymptoticNormal"):
        curves.solve_equivalent_record_length(fit, *arguments, method="Linked")