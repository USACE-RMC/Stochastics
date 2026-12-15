"""The frequency data plane, pinned: the records, views and results the parity cross-checks proved identical.

The digests pin every entry point of the data plane on the recorded Blakely Atlas 14 fixtures (offline) and
synthetic tables, bit for bit: the records without their ``engine`` section (which
names the implementation and its source digests), the curve models member by member, the views, the files
``Atlas14Curve.to_files`` writes, the progress and cancellation sequences, the refusal messages, the fits, the
record-length solves, the expected curves, the sampling cells, the region detections and the exported
areal-reduction factors. The same cases run here and the digest of each case's
canonical summary is compared with ``fixtures/data_plane_pins.json``, recorded on a tree where the cross-checks
passed (``tests/pins.py`` has the platform rule, and the PROJ rule: the curve, sibling, rerun, SI and region cases
carry PROJ-derived values and compare exactly only under the recording PROJ build; off Windows the Blakely fit differs in its last digits,
``blakely_pins``). The DDF table's Parquet file is pinned by its schema, key-value metadata and columns, not its
bytes, which name the writing pyarrow release (``created_by``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import astuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from stochastics.frequency import areal, arf, curves, extraction, facades, huc2, views
from pins import canonical, pin_file, value_digest

pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
BLAKELY = ASSETS / "blakely-watershed-boundary.geojson"
GRAPEVINE = ASSETS / "grapevine-boundary.geojson"
FIXTURES = HERE / "fixtures" / "atlas14" / "blakely"
OFFLINE = {"cache_dir": FIXTURES, "offline": True}
PROVENANCE_KEYS = ("package_version", "package_sha256")
MM_PER_INCH = 25.4

pins = pin_file(HERE / "fixtures" / "data_plane_pins.json")


def _without(mapping: dict[str, Any], *keys: str) -> dict[str, Any]:
    """Return a copy of a mapping without some keys."""
    return {key: value for key, value in mapping.items() if key not in keys}


def _record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a record without its ``engine`` section and its source record's digest (which hashes that section)."""
    trimmed = _without(record, "engine")
    if "derived_from" in trimmed:
        trimmed["derived_from"] = _without(trimmed["derived_from"], "record_sha256")
    return trimmed


def _parquet_digest(path: Path) -> str:
    """Return the digest of a Parquet file's schema, key-value metadata and columns (not the writer's release)."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    metadata = {key.decode("utf-8"): value.decode("utf-8") for key, value in (table.schema.metadata or {}).items()}
    return value_digest({"schema": [[field.name, str(field.type)] for field in table.schema], "metadata": metadata,
                         "columns": table.to_pydict()})


def _curve_summary(curve: Any, folder: Path | None = None) -> dict[str, Any]:
    """Return the canonical summary of an ``Atlas14Curve``: record, model, cells, views and (optionally) files."""
    model = _without(curve.curve.to_dict(), "id")  # each curve draws its own random identity
    summary: dict[str, Any] = {"record": _record(curve.record), "model": model, "cells": curve.cells,
                               "plot_spec": views.plot_spec(curve), "tabular": views.tabular_results(curve)}
    if folder is not None:
        files = curve.to_files(folder)
        digests = {}
        for name, path in sorted(files.items()):
            if name == "atlas14-curve.json":
                digests[name] = value_digest(_record(json.loads(path.read_text(encoding="utf-8"))))
            elif name == "frequency-curve.json":
                digests[name] = value_digest(_without(json.loads(path.read_text(encoding="utf-8")), "id"))
            elif name.endswith(".parquet"):
                digests[name] = _parquet_digest(path)
            else:
                digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        summary["files"] = digests
    return summary


def _summary_digests(summary: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """Return a summary's digest and the digest of each of its parts (the check's detail)."""
    return value_digest(summary), {key: value_digest(value) for key, value in summary.items()}


@pytest.fixture(scope="module")
def blakely() -> Any:
    """The Blakely 72-hour curve at the defaults."""
    return extraction.atlas14_curve(BLAKELY, duration_hours=72.0, **OFFLINE)


def test_the_blakely_curve_and_its_files(pins: Any, blakely: Any, tmp_path: Path) -> None:
    digest, parts = _summary_digests(_curve_summary(blakely, tmp_path))
    pins.check("blakely", digest, detail=parts, proj_bound=True)


@pytest.mark.parametrize("settings", [
    {"record_length": 80.0, "realizations": 1000},
    {"huc2": "12", "realizations": 1000},
    {"realizations": 1500, "seed": 2026, "confidence_interval_width": 0.8},
    {"realizations": 1000, "probability_ordinates": [0.9, 0.5, 0.1, 0.01, 0.001, 1e-4, 1e-6]},
    {"realizations": 1000, "anchor_aep": 0.01, "name": "Blakely anchor 1%"},
], ids=["specified", "region-override", "seed-and-width", "ordinates", "anchor"])
def test_the_extraction_variants(pins: Any, settings: dict[str, Any], tmp_path: Path) -> None:
    curve = extraction.atlas14_curve(BLAKELY, duration_hours=72.0, **OFFLINE, **settings)
    digest, parts = _summary_digests(_curve_summary(curve, tmp_path))
    pins.check(f"variant/{canonical(settings)}", digest, detail=parts, proj_bound=True)


@pytest.mark.parametrize("hours", [24.0, 48.0, 96.0, 168.0])
def test_siblings(pins: Any, blakely: Any, hours: float) -> None:
    sibling = extraction.fit_sibling_duration(blakely, hours, name="sibling", realizations=1000)
    assert sibling.record["derived_from"]["record_sha256"] == extraction._sha256_json(blakely.record)
    digest, parts = _summary_digests(_curve_summary(sibling))
    pins.check(f"sibling/{hours}", digest, detail=parts, proj_bound=True)


@pytest.mark.parametrize("years", [50.0, 80.0, 400.0])
def test_reruns(pins: Any, blakely: Any, years: float) -> None:
    rerun = extraction.rerun_with_record_length(blakely, years)
    assert rerun.curve.id == blakely.curve.id
    digest, parts = _summary_digests(_curve_summary(rerun))
    pins.check(f"rerun/{years}", digest, detail=parts, proj_bound=True)


def _metric_transport(url: str) -> bytes:
    """Serve the recorded English Blakely payloads as metric ones (depths × 25.4, millimetre header)."""
    from urllib.parse import parse_qs, urlparse

    from stochastics.frequency import atlas14

    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    statistic = parsed.path.rsplit("fe_text_", 1)[1].removesuffix(".csv")
    _, point_dir, _, _ = atlas14._point_key(float(query["lat"][0]), float(query["lon"][0]), "ams",
                                            "english", FIXTURES)
    lines = (point_dir / f"{statistic}.csv").read_bytes().decode("utf-8").split("\n")
    out, in_table = [], False
    for line in lines:
        if line.startswith("by duration for AEP:"):
            in_table = True
        elif in_table and line.split(",")[0].strip().endswith(":") and not line.startswith("Date/time"):
            label, *values = line.split(",")
            line = ",".join([label] + [repr(float(v) * MM_PER_INCH) if v.strip() else v for v in values])
        else:
            in_table = in_table and line.split(",")[0].strip().endswith(":")
        out.append(line.replace("(inches)", "(millimeters)"))
    return "\n".join(out).encode("utf-8")


def test_the_si_path(pins: Any, tmp_path: Path) -> None:
    curve = extraction.atlas14_curve(BLAKELY, cache_dir=tmp_path / "cache", duration_hours=72.0, unit_system="si",
                                     realizations=1000, transport=_metric_transport)
    sibling = extraction.fit_sibling_duration(curve, 48.0, realizations=1000)
    pins.check("si", {"curve": value_digest(_curve_summary(curve, tmp_path / "files")),
                      "sibling": value_digest(_curve_summary(sibling))}, proj_bound=True)


def test_progress_reports(pins: Any) -> None:
    seen: list[tuple[Any, ...]] = []
    extraction.atlas14_curve(BLAKELY, duration_hours=72.0, **OFFLINE, realizations=1200,
                             progress=lambda stage, done, total: seen.append((stage, done, total)))
    assert ("simulating_cis", 1200, 1200) in seen
    pins.check("progress", value_digest(seen))


@pytest.mark.parametrize("polls", [2, 152, 153, 154, 155, 156, 157, 158])
def test_cancellation_points(pins: Any, polls: int) -> None:
    seen: list[tuple[Any, ...]] = []
    count = {"n": 0}

    def cancel() -> bool:
        count["n"] += 1
        return count["n"] > polls

    try:
        extraction.atlas14_curve(BLAKELY, duration_hours=72.0, **OFFLINE, record_length=80.0, realizations=2000,
                                 progress=lambda stage, done, total: seen.append((stage, done, total)), cancel=cancel)
        outcome = "finished"
    except extraction.Atlas14Cancelled as error:
        outcome = str(error)
    pins.check(f"cancel/{polls}", value_digest([outcome, seen, count["n"]]))


@pytest.mark.parametrize("arguments", [
    {"seed": 0}, {"realizations": 50}, {"realizations": 2_000_000}, {"confidence_interval_width": 1.0},
    {"confidence_interval_width": 0.0}, {"probability_ordinates": [0.5, 0.6, 0.1]},
    {"probability_ordinates": [0.5, 0.1]}, {"probability_ordinates": [0.9995, 0.5, 0.1]},
    {"record_length": 10001.0}, {"seed": -3, "realizations": 10},
])
def test_argument_errors(pins: Any, arguments: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(ValueError) as caught:
        extraction.atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=tmp_path, offline=True, **arguments)
    pins.check(f"refusal/{canonical(arguments)}", value_digest(str(caught.value)), portable=True)


def _tables(count: int, seed: int) -> list[tuple[list[float], list[float]]]:
    """Return monotone (AEP, depth) tables from GEV parents, some perturbed, over several ladders."""
    from pynumerics.distributions import GeneralizedExtremeValue

    rng = np.random.default_rng(seed)
    ladders = [[0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001], [0.99, 0.9, 0.5, 0.1, 0.01, 1e-3, 1e-4],
               [0.5, 0.1, 0.01, 0.001]]
    tables = []
    for i in range(count):
        parent = GeneralizedExtremeValue(rng.uniform(1.0, 50.0), rng.uniform(0.1, 10.0), rng.uniform(-0.4, 0.3))
        aeps = ladders[i % len(ladders)]
        depths = [float(parent.inverse_cdf(1.0 - a)) * (1.0 + (rng.uniform(-0.002, 0.002) if i % 2 else 0.0)) for a in aeps]
        if all(b > a for a, b in zip(depths, depths[1:])) and depths[0] > 0.0:
            tables.append((aeps, depths))
    return tables


def test_fits(pins: Any) -> None:
    results = [_without(curves.fit_gev(aeps, depths, units=units), *PROVENANCE_KEYS)
               for aeps, depths in _tables(60, 20261015) for units in (None, "english", "mm")]
    pins.check("fits", value_digest(results))


@pytest.mark.parametrize(("method", "design"), [(None, None), ("AsymptoticNormal", "SimpleRandom"),
                                                ("AsymptoticNormal", "LatinHypercube"),
                                                ("LinkedAsymptoticNormal", "SimpleRandom")])
def test_record_length_solves(pins: Any, blakely: Any, method: str | None, design: str | None) -> None:
    row = blakely.record["ddf_row"]
    fit = curves.fit_gev(row["aeps"], row["mean"])
    cases = [(fit, row["aeps"], row["lower"], row["upper"], {}),
             (fit, row["aeps"], row["lower"], row["upper"], {"minimum_record_length": 50.0, "anchor_aep": 0.01}),
             ({"xi": 4.0, "alpha": 1.0, "kappa": -0.1}, [0.5, 0.01, 0.001], [3.0, 6.0, 8.0], [5.0, 10.0, 14.0], {}),
             ({"xi": 4.0, "alpha": 1.0, "kappa": -0.1}, [0.5, 0.01, 0.001], [4.3, 8.2, 10.4], [4.5, 8.4, 10.6], {})]
    results = []
    for fitted, aeps, lower, upper, extra in cases:
        settings = {"realizations": 1500, "seed": 777, "method": method, "draw_design": design, **extra}
        results.append(_without(curves.solve_equivalent_record_length(fitted, aeps, lower, upper, **settings),
                                *PROVENANCE_KEYS))
    pins.check(f"record-length/{method}/{design}", value_digest(results))


def test_assumed_record_lengths(pins: Any) -> None:
    pins.check("assumed-record-length", value_digest(_without(curves.assumed_record_length(), *PROVENANCE_KEYS)))


def test_expected_curves(pins: Any, blakely: Any) -> None:
    fit = dict(blakely.record["fit"], units="in")
    years = blakely.record["erl"]["years"]
    gate = {"fitted_minimum_aep": fit["minimum_aep"], "fitted_maximum_aep": fit["maximum_aep"]}
    cases = [(fit, years, {"allow_extrapolation_beyond_fit": True, **gate}),
             (fit, 5000.0, {"realizations": 100, "allow_extrapolation_beyond_fit": True, **gate}),
             ({"xi": 4.0, "alpha": 1.0, "kappa": -0.1}, 100.0, {"realizations": 1500, "seed": 321}),
             ({"xi": 4.0, "alpha": 1.0, "kappa": -0.1, "units": "metric"}, 100.0,
              {"realizations": 500, "seed": 7, "output_aeps": [0.01, 0.001, 0.1, 0.5]}),
             ({"xi": 30.0, "alpha": 6.0, "kappa": 0.2}, 40.0,
              {"realizations": 800, "seed": 5, "output_aeps": [0.4, 0.1, 0.01], **gate})]
    results = [_without(curves.expected_curve(fitted, record_length, **settings), *PROVENANCE_KEYS)
               for fitted, record_length, settings in cases]
    # The pin predates the relative refit: it is replayed with the absolute-depth refit the pinned product
    # carried, recomputed here from the pinned mean depths; the relative refit is checked in test_expected.
    pins.check("expected-curves", value_digest([_absolute_refit(result) for result in results]))


def _absolute_refit(result: dict[str, Any]) -> dict[str, Any]:
    """Return an expected-curve product with the refit, its deviation and its warning of the absolute fit."""
    from stochastics.frequency.fit import fit_gev_to_quantiles

    window = [(a, d) for a, d in zip(result["output_aeps"], result["mean_depths"], strict=True) if 1e-7 <= a <= 0.5]
    if len(window) < 3:
        window = list(zip(result["output_aeps"], result["mean_depths"], strict=True))
    refit = fit_gev_to_quantiles([a for a, _ in window], [d for _, d in window])
    deviation = max(abs(float(refit.distribution.inverse_cdf(1.0 - a)) - d) / abs(d) for a, d in window)
    return {**result, "refit": {"xi": float(refit.xi), "alpha": float(refit.alpha), "kappa": float(refit.kappa)},
            "maximum_refit_relative_deviation": deviation,
            "warnings": [w for w in result["warnings"] if "refit departs" not in w]}


@pytest.mark.parametrize("settings", [
    {"fitted_minimum_aep": 0.001, "fitted_maximum_aep": 0.5},
    {"fitted_minimum_aep": 0.001},
    {"fitted_minimum_aep": 0.5, "fitted_maximum_aep": 0.001},
    {"output_aeps": [0.1, 0.01, 0.01]},
])
def test_expected_curve_refusals(pins: Any, settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError) as caught:
        curves.expected_curve({"xi": 4.0, "alpha": 1.0, "kappa": -0.1}, 100.0, realizations=500, **settings)
    pins.check(f"expected-refusal/{canonical(settings)}", value_digest(str(caught.value)), portable=True)


def test_critical_durations(pins: Any) -> None:
    results = [facades.critical_duration(area, unit_system, travel_hours=travel, subbasins=subbasins)
               for unit_system, areas in (("us", (10.0, 50.0, 99.9, 100.0, 1102.19)), ("si", (25.0, 258.99881, 2854.6)))
               for area in areas for travel in (None, 0.0, 3.7, 9.0, 30.0, 100.0) for subbasins in (1, 3)]
    pins.check("critical-durations", value_digest(results))


def test_aep_range_checks(pins: Any) -> None:
    cases = [([0.99, 0.5, 1e-8], {}), ([0.5, 0.1, 0.001], {}), ([0.9, 0.5, 0.01, 1e-8], {}),
             ([0.95, 1e-9], {"required_frequent": 0.9, "required_rare": 1e-8}),
             ([0.5, 0.2, 0.1, 0.01], {"required_frequent": 0.5, "required_rare": 0.01}),
             ([0.7, 0.123456789], {"required_frequent": 0.999, "required_rare": 1e-12})]
    pins.check("aep-range", value_digest([facades.validate_aep_range(aeps, **settings) for aeps, settings in cases]))


def _rectangle(west: float, east: float, south: float, north: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return one counter-clockwise rectangle ring (no closing vertex)."""
    return [(np.array([west, east, east, west]), np.array([south, south, north, north]))]


def test_sampling_cells(pins: Any, tmp_path: Path) -> None:
    mixed = tmp_path / "mixed.geojson"
    mixed.write_text('{"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": '
                     '[[[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]], [[[2, 0], [2, 1], [3, 1], [3, 0], [2, 0]], '
                     '[[2.25, 0.25], [2.75, 0.25], [2.75, 0.75], [2.25, 0.75], [2.25, 0.25]]]]}}', encoding="utf-8")
    cases = [(BLAKELY, 0.05), (BLAKELY, 0.1), (GRAPEVINE, 0.05), (_rectangle(-93.99, -93.98, 34.5, 34.55), 0.05),
             (_rectangle(0.0, 1.5, 0.0, 1.0), 1.0), (_rectangle(-94.0, -93.9, 34.5, 34.6), 0.05), (mixed, 1.0),
             (_rectangle(-94.93, -94.71, 28.91, 29.33), 0.03)]
    results = []
    for boundary, size in cases:
        cells = areal.sampling_cells(boundary, cell_size_degrees=size)
        results.append({field: getattr(cells, field) for field in ("latitudes", "longitudes", "fractions", "weights",
                                                                   "coverage", "weight_fingerprint")})
    pins.check("sampling-cells", value_digest(results))


def test_region_detection(pins: Any) -> None:
    blakely_x, blakely_y = areal.read_crs84_rings(BLAKELY)[0]
    cases = [BLAKELY, GRAPEVINE, [(blakely_x + 1.2, blakely_y)],
             [(np.array([-150.0, -149.9, -149.9, -150.0]), np.array([61.0, 61.0, 61.1, 61.1]))],
             [(np.array([-94.9, -94.7, -94.7, -94.9]), np.array([28.9, 28.9, 29.3, 29.3]))]]
    detections = [astuple(huc2.detect_huc2(boundary)) for boundary in cases]
    regions = [astuple(huc2.region_for_code(code)) for code in ("01", "08", "12", "18")]
    pins.check("regions", value_digest([detections, regions]), detail=[detections, regions], proj_bound=True)


def test_the_display_grids(pins: Any, blakely: Any) -> None:
    pins.check("display-grid", value_digest(views.display_grid(blakely.record["ddf_row"]["aeps"])))


def _scan(factors: tuple[float, ...]) -> SimpleNamespace:
    """Return a ten-year cell-maxima summary whose 2-year ratios are the given factors, one per duration."""
    n = 10
    durations = tuple(24 * (i + 1) for i in range(len(factors)))
    cells = np.stack([np.stack([np.arange(1, n + 1), np.arange(1, n + 1) * 3], axis=1)] * len(factors), axis=1)
    basin = np.stack([np.arange(1, n + 1) * 2.0 * factor / 0.8 for factor in factors], axis=1)
    plan = SimpleNamespace(durations_h=durations, basin=SimpleNamespace(
        weights=np.array([0.25, 0.75]), fingerprint="fixture", weighting="physical-area", area_m2=4.0))
    return SimpleNamespace(cell_maxima_mm=cells.astype(float), basin_maxima_mm=basin.astype(float),
                           eligible_years=np.ones(n, dtype=bool), years=np.arange(2000, 2000 + n),
                           fingerprint="scan", plan=plan)


@pytest.mark.parametrize("factors", [(0.8,), (0.8, 0.85, 0.9), (0.95, 0.7, 0.75, 0.9)])
def test_exported_areal_reduction_factors(pins: Any, factors: tuple[float, ...]) -> None:
    factor = arf.assess_arf(_scan(factors), return_periods_years=(2,)).to_areal_reduction_factor(return_period_years=2)
    hours = [1.0, 6.0, 24.0, 30.0, 48.0, 60.0, 72.0, 96.0, 120.0, 400.0]
    pins.check(f"arf/{factors}", value_digest([factor.fixed_factor, [factor.get_factor(h) for h in hours]]))
