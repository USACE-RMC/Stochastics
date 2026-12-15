"""End-to-end screening pipeline on the recorded Blakely fixture set.

The exit gate of the boundary-only national path: staged watershed boundary in,
areal-averaged Atlas 14 table with bounds out (offline, from the recorded
fixture cache), reproduced bitwise against the committed benchmark CSV, then
fitted, record-length-solved from the real published 1000-yr interval, and
carried to the expected curve — deterministically.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from blakely_pins import ON_EXPORT_PLATFORM, fitted_value_matches, table_values_match
from stochastics.frequency import areal_average, fetch_point_table
from stochastics.frequency import curves

ASSETS = pathlib.Path(__file__).resolve().parent / "assets"
FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "atlas14" / "blakely"
BOUNDARY = ASSETS / "blakely-watershed-boundary.geojson"
COMMITTED = ASSETS / "blakely_atlas14_current.ddf.csv"
STUDY_POINT_CURVE = ASSETS / "blakely_point_curve_atlas14_72h.csv"


def offline_fetch(latitude: float, longitude: float):
    """Replay a recorded point from the committed fixture cache."""
    return fetch_point_table(latitude, longitude, cache_dir=FIXTURES, offline=True)


def read_committed() -> tuple[dict[float, dict[str, dict[float, float]]], list[str]]:
    """Read the committed benchmark CSV into {duration: {column: {aep: value}}}."""
    lines = [line for line in COMMITTED.read_text(encoding="utf-8").splitlines() if line]
    metadata = [line for line in lines if line.startswith("#")]
    rows = [line for line in lines if not line.startswith("#")]
    header = rows[0].split(",")
    table: dict[float, dict[str, dict[float, float]]] = {}
    for row in rows[1:]:
        values = dict(zip(header, (float(cell) for cell in row.split(","))))
        per_duration = table.setdefault(values["duration_hours"], {"mean": {}, "lower": {}, "upper": {}})
        for column in ("mean", "lower", "upper"):
            per_duration[column][values["aep"]] = values[column]
    return table, metadata


def test_pipeline_reproduces_the_committed_table_bitwise():
    """Boundary -> areal table matches the committed benchmark float-for-float (on Windows, where it was
    recorded; within the table's off-platform ulps elsewhere: ``blakely_pins``)."""
    table = areal_average(BOUNDARY, offline_fetch, cell_size_degrees=0.05)
    committed, metadata = read_committed()
    assert any("weight_fingerprint" in line for line in metadata)
    if ON_EXPORT_PLATFORM:
        assert any(table.weight_fingerprint in line for line in metadata)
    for row, duration in enumerate(table.durations_hours):
        for column_name, matrix in (("mean", table.mean), ("lower", table.lower), ("upper", table.upper)):
            for column, aep in enumerate(table.aeps):
                assert table_values_match(matrix[row, column], committed[duration][column_name][aep]), (
                    f"{column_name} at {duration} h, AEP {aep}")


def test_the_table_artifact_rewrites_the_committed_benchmark_text(tmp_path):
    """The recorded table writes back to the committed benchmark CSV byte for byte (line
    endings normalized, since a checkout may convert them), provenance lines included: a
    boundary inside one Atlas 14 volume records that volume's dataset values unchanged."""
    table = areal_average(BOUNDARY, offline_fetch, cell_size_degrees=0.05)
    _, csv = curves.write_ddf_table(tmp_path / "blakely", table,
                                    boundary_source="HEC-HMS Models/Blakely/gis/watershed-boundary.geojson")
    committed = COMMITTED.read_bytes().replace(b"\r\n", b"\n")
    if ON_EXPORT_PLATFORM:
        assert csv.read_bytes() == committed
        return
    # Off Windows the weights' cosines are another C runtime's (blakely_pins): the text matches but for the
    # weight fingerprint, and the values within the table's off-platform ulps.
    ours, theirs = csv.read_text(encoding="utf-8").splitlines(), committed.decode("utf-8").splitlines()
    assert len(ours) == len(theirs)
    for mine, pinned in zip(ours, theirs):
        if mine.startswith("# weight_fingerprint: "):
            assert pinned.startswith("# weight_fingerprint: ")
        elif mine.startswith("#") or mine.startswith("duration_hours"):
            assert mine == pinned
        else:
            values, expected = mine.split(","), pinned.split(",")
            assert values[:2] == expected[:2]
            assert table_values_match([float(v) for v in values[2:]], [float(v) for v in expected[2:]]), mine


def test_pipeline_is_deterministic():
    """Two offline passes produce bit-identical weighted tables."""
    first = areal_average(BOUNDARY, offline_fetch, cell_size_degrees=0.05)
    second = areal_average(BOUNDARY, offline_fetch, cell_size_degrees=0.05)
    assert np.array_equal(first.mean, second.mean)
    assert first.weights == second.weights
    assert first.weight_fingerprint == second.weight_fingerprint


def test_boundary_to_expected_curve_end_to_end():
    """Fit, solve the record length from the real published bounds, and carry
    the expected (posterior-predictive) curve to the screening tail."""
    table = areal_average(BOUNDARY, offline_fetch, cell_size_degrees=0.05)
    row = list(table.durations_hours).index(72.0)
    aeps = list(table.aeps)
    fit = curves.fit_gev(aeps, table.mean[row])
    assert fit["maximum_aep"] == 0.5 and fit["minimum_aep"] == 0.001
    erl = curves.solve_equivalent_record_length(fit, aeps, table.lower[row], table.upper[row])
    assert erl["assumed"] is False
    assert 10.0 <= erl["record_length"] <= 5000.0
    assert math.isclose(erl["achieved_width"], erl["target_width"], rel_tol=1e-3)
    expected = curves.expected_curve(
        fit, erl["record_length"], allow_extrapolation_beyond_fit=True,
        fitted_minimum_aep=fit["minimum_aep"], fitted_maximum_aep=fit["maximum_aep"])
    assert expected["output_aeps"][-1] == pytest.approx(1e-8)
    assert expected["mean_depths"][-1] > expected["mean_depths"][0]
    # Regression: every stage is pinned absolutely, so an RMC.Numerics
    # update that moves any stage fails here and must be explained before the pins move. The
    # fit pins are the Blakely verification's; the record
    # length and the expected curve are measured on the curve model's defaults (linked
    # asymptotic normal with Latin hypercube draws); the plain simple-random kernel gives
    # 115.53138619436638 and 302.4775290086046 at 1E-8 instead.
    # Off Windows every stage after the table compares within the fit's conditioning band (blakely_pins).
    assert fitted_value_matches(fit["xi"], 4.829416469541475, windows_rel=1e-9)
    assert fitted_value_matches(fit["alpha"], 1.2409349285791116, windows_rel=1e-9)
    if ON_EXPORT_PLATFORM:
        assert fit["kappa"] == pytest.approx(-0.11361339315050872, abs=1e-9)
    else:
        assert fitted_value_matches(fit["kappa"], -0.11361339315050872)
    assert fitted_value_matches(erl["record_length"], 121.38649901123077, windows_rel=1e-9)
    pins = {0.1: 8.025801967790457, 0.01: 12.545933328967887, 0.001: 19.278472450247424,
            1e-4: 30.4746855179942, 1e-5: 50.348210009631586, 1e-6: 87.3640452935929,
            1e-7: 159.27726918828535, 1e-8: 304.67780204015236}
    ladder = list(expected["output_aeps"])
    for aep, depth in pins.items():
        index = min(range(len(ladder)), key=lambda i: abs(ladder[i] - aep))
        assert abs(ladder[index] - aep) <= aep * 1e-12
        assert fitted_value_matches(expected["mean_depths"][index], depth, windows_rel=1e-9), f"AEP {aep:g}"
    # the fat tail: the expected curve sits above the fitted curve's own tail
    fitted_tail = curves.expected_curve(fit, 5000.0, realizations=100,
                                        allow_extrapolation_beyond_fit=True,
                                        fitted_minimum_aep=fit["minimum_aep"],
                                        fitted_maximum_aep=fit["maximum_aep"])
    assert expected["mean_depths"][-1] > fitted_tail["mean_depths"][-1]


def test_current_atlas14_vs_2019_study_point_curve_documented_delta():
    """The current-vintage mask-weighted basin means sit near the 2019 study's
    area-weighted subbasin point curve; differences (dataset vintage, sampling
    method: exact cell mask versus ten subbasin points) are reported and only a
    generous sanity ceiling is asserted."""
    table = areal_average(BOUNDARY, offline_fetch, cell_size_degrees=0.05)
    row = list(table.durations_hours).index(72.0)
    ours = {aep: table.mean[row, column] for column, aep in enumerate(table.aeps)}
    lines = [line for line in STUDY_POINT_CURVE.read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    header = lines[0].split(",")
    aep_index = header.index("aep")
    average_index = header.index("basin_average_in")
    deltas = {}
    for line in lines[1:]:
        cells = line.split(",")
        aep = float(cells[aep_index])
        study = float(cells[average_index])
        if aep in ours:
            deltas[aep] = (ours[aep] - study) / study
    assert len(deltas) >= 5
    for aep, delta in sorted(deltas.items()):
        print(f"AEP {aep:g}: current {ours[aep]:.3f} in vs 2019 study {ours[aep] / (1 + delta):.3f} in "
              f"({delta:+.2%})")
    assert max(abs(delta) for delta in deltas.values()) < 0.25


def test_the_screening_chain_agrees_with_the_curve_model_chain():
    """The screening facades and the model chain give one curve: the pipeline's
    record-length floor is 10 years and the model chain's 50, but the Blakely root lies above
    both, so the record length and the 1E-8 mean agree within the solver tolerance with the
    model-chain pins (FrequencyCurveVerification.Verify_BlakelyAtlas14_ModelChain_RegressionPins)."""
    table = areal_average(BOUNDARY, offline_fetch, cell_size_degrees=0.05)
    row = list(table.durations_hours).index(72.0)
    aeps = list(table.aeps)
    fit = curves.fit_gev(aeps, table.mean[row])
    erl = curves.solve_equivalent_record_length(fit, aeps, table.lower[row], table.upper[row])
    expected = curves.expected_curve(
        fit, erl["record_length"], allow_extrapolation_beyond_fit=True,
        fitted_minimum_aep=fit["minimum_aep"], fitted_maximum_aep=fit["maximum_aep"])
    assert erl["record_length"] == pytest.approx(121.3865123369462, rel=1e-5)
    assert expected["output_aeps"][-1] == pytest.approx(1e-8, rel=1e-12)
    assert expected["mean_depths"][-1] == pytest.approx(304.6777688226727, rel=1e-5)
