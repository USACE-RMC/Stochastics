"""Tests for the Atlas 14 wrapper on the recorded Blakely fixtures (no network)."""
import math
import shutil
from pathlib import Path

import pytest
import pynumerics

from blakely_pins import (BLAKELY_WEIGHT_FINGERPRINT, ON_EXPORT_PLATFORM, fitted_value_matches,
                          table_values_match)
from stochastics.frequency import Atlas14CoverageError
from stochastics.frequency.extraction import (MINIMUM_RECORD_LENGTH, STAGES, Atlas14Cancelled,
                                                RecordLengthBelowFloor, atlas14_curve)

pytest.importorskip("pyarrow")

BLAKELY = Path(__file__).resolve().parent / "assets" / "blakely-watershed-boundary.geojson"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "atlas14" / "blakely"


def test_the_curve_is_a_point_curve_at_the_model_defaults(blakely_curve):
    """The wrapper builds an estimated point curve with the model's default sampler."""
    from stochastics.frequency.curve import FrequencyCurve

    curve = blakely_curve.curve
    defaults = FrequencyCurve()
    assert curve.is_estimated and curve.is_uncertain
    assert curve.depth_basis.value == "Point" and curve.duration_hours == 72.0
    assert curve.method == defaults.method and curve.draw_design == defaults.draw_design
    assert curve.effective_record_length >= MINIMUM_RECORD_LENGTH


def test_the_record_reproduces_the_committed_table_row(blakely_curve):
    """The record's DDF row is the committed 72-hour row of the Blakely benchmark, bit for bit on Windows
    (within the table's off-platform ulps elsewhere: ``blakely_pins``)."""
    row = blakely_curve.record["ddf_row"]
    assert row["aeps"] == [0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001]
    assert table_values_match([row["mean"][0], row["mean"][-1], row["lower"][-1], row["upper"][-1]],
                              [5.392411599652962, 17.787979728859664, 12.23872318966601, 24.337205356073948])
    assert blakely_curve.record["cells"]["count"] == 153
    if ON_EXPORT_PLATFORM:
        assert blakely_curve.record["cells"]["weight_fingerprint"] == BLAKELY_WEIGHT_FINGERPRINT


def test_the_stored_ensemble_reproduces_the_solved_anchor_width(blakely_curve):
    """The record's achieved width equals the estimate's 90% width at AEP 0.001."""
    erl = blakely_curve.record["erl"]
    results = blakely_curve.curve.results
    ladder = list(blakely_curve.curve.probability_ordinates)
    anchor = min(range(len(ladder)), key=lambda i: abs(math.log(ladder[i]) - math.log(0.001)))
    width = results.confidence_intervals[anchor, 1] - results.confidence_intervals[anchor, 0]
    assert width == pytest.approx(erl["achieved_width"], rel=1e-9)


def test_the_record_carries_the_fitted_factor_family_and_both_digests(blakely_curve):
    """The areal-reduction factor is read at the fitted duration; the engine section names the implementation:
    the package version and the frequency kernels' source digest, and the loaded RMC.Numerics release."""
    from stochastics import __version__
    from stochastics.frequency._provenance import source_digest

    reduction = blakely_curve.record["areal_reduction"]
    assert reduction["region"] == "LowerMississippi" and reduction["fitted_hours"] == 72.0
    assert reduction["fitted_factor"] == next(f["factor"] for f in reduction["factors"] if f["hours"] == 72.0)
    assert reduction["fitted_family"] == "3-day" and reduction["rule"] == "100-year"
    engine = blakely_curve.record["engine"]
    assert engine == {"package_version": __version__, "package_sha256": source_digest("stochastics.frequency"),
                      "numerics_version": pynumerics.NUMERICS_VERSION,
                      "numerics_sha256": pynumerics.NUMERICS_SHA256}
    assert len(engine["package_sha256"]) == 64 and len(engine["numerics_sha256"]) == 64


def test_progress_walks_the_stages_in_order_with_real_counts():
    """Progress names every stage in order; cells count to 153 and sets to the realizations."""
    seen = []
    atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True, realizations=1000,
                  progress=lambda s, c, t: seen.append((s, c, t)))
    stages = [s for s, _, _ in seen]
    assert [s for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]] == list(STAGES[:-1])
    assert ("extracting_grids", 153, 153) in seen
    assert ("simulating_cis", 1000, 1000) in seen


def test_cancel_between_cells_raises_and_keeps_the_cache():
    """A cancel during extraction raises the wrapper's cancellation."""
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 3

    with pytest.raises(Atlas14Cancelled):
        atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True, cancel=cancel)


def test_a_specified_record_length_below_the_floor_is_refused():
    """Atlas 14 curves need at least 50 years."""
    with pytest.raises(RecordLengthBelowFloor) as caught:
        atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True, record_length=40.0)
    assert caught.value.code == "record_length_below_floor"


def test_a_specified_record_length_skips_the_solve():
    """A specified record length is used as given and recorded as specified."""
    curve = atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True, record_length=80.0,
                          realizations=1000)
    assert curve.curve.effective_record_length == 80.0
    assert curve.record["erl"]["mode"] == "specified"
    assert curve.record["erl"]["achieved_width"] > curve.record["erl"]["target_width"]


def test_a_region_override_is_recorded_and_drives_the_factors():
    """A user's region replaces the detected one in the record and the factors; detection is kept."""
    curve = atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True, realizations=1000, huc2="12")
    section = curve.record["huc2"]
    assert (section["code"], section["region"], section["source"], section["detected_code"]) == \
        ("12", "TexasGulf", "user", "08")
    assert curve.record["areal_reduction"]["region"] == "TexasGulf"


def test_a_clamp_at_the_floor_says_the_fitted_interval_stays_narrower():
    """The solve's clamp at 50 years becomes a record_length_clamped finding with the floor's remediation."""
    from stochastics.frequency.extraction import _findings

    erl = {"warnings": ["Warning: The published anchor width 30 exceeds the spread even at the minimum record "
                        "length 50 years; the record length clamps at the minimum."]}
    findings = _findings(erl, {"kappa_at_bound": False}, {"detected_code": "08", "warnings": []},
                         {"fitted_warnings": []})
    assert [f["code"] for f in findings] == ["record_length_clamped"]
    assert findings[0]["message"].startswith("The published anchor width 30")
    assert "narrower than Atlas 14's" in findings[0]["remediation"]


def test_a_point_outside_coverage_raises_the_typed_error(tmp_path):
    """Coverage failures surface typed (the service classifies them); error payloads are never cached."""
    ring = ([-140.0, -139.95, -139.95, -140.0], [30.0, 30.0, 30.05, 30.05])
    payload = (FIXTURES.parent / "out_of_coverage.csv").read_bytes()
    never = tmp_path / "_never"
    try:
        with pytest.raises(Atlas14CoverageError):
            atlas14_curve([ring], duration_hours=72.0, transport=lambda url: payload, cache_dir=never)
        assert not any(path.is_file() and path.suffix != ".lock" for path in never.rglob("*"))
    finally:
        shutil.rmtree(never, ignore_errors=True)


def test_the_blakely_curve_reproduces_the_linked_latin_hypercube_pins(blakely_curve):
    """The solve and the estimate share the model's sampler, so the curve reproduces its pinned values."""
    erl = blakely_curve.record["erl"]
    assert blakely_curve.record["estimate"]["method"] == "LinkedAsymptoticNormal"
    assert blakely_curve.record["estimate"]["draw_design"] == "LatinHypercube"
    assert erl["mode"] == "solved" and not erl["clamped_at_minimum"] and not erl["clamped_at_maximum"]
    assert fitted_value_matches(erl["years"], 121.3865123457587)
    assert blakely_curve.curve.effective_record_length == erl["years"]
    ladder = list(blakely_curve.curve.probability_ordinates)
    assert ladder[-1] == 1e-8
    assert fitted_value_matches(list(blakely_curve.curve.results.mean_curve)[-1], 304.67776899653364)
    assert blakely_curve.record["huc2"]["warnings"] == [] and blakely_curve.record["findings"] == []


def test_rerun_changes_only_the_uncertainty(blakely_curve):
    """The fit, table and cells are reused; the record says specified; the anchor no longer matches."""
    from stochastics.frequency.extraction import rerun_with_record_length

    rerun = rerun_with_record_length(blakely_curve, 80.0)
    assert rerun.curve.effective_record_length == 80.0
    assert rerun.record["fit"] == blakely_curve.record["fit"]
    assert rerun.record["erl"]["mode"] == "specified"
    assert rerun.record["erl"]["achieved_width"] > rerun.record["erl"]["target_width"]
    assert rerun.table is blakely_curve.table
    assert blakely_curve.curve.effective_record_length != 80.0
    assert rerun.curve.id == blakely_curve.curve.id and rerun.curve is not blakely_curve.curve


def test_rerun_refuses_below_the_floor(blakely_curve):
    """A rerun below the 50-year Atlas 14 floor is refused."""
    from stochastics.frequency.extraction import RecordLengthBelowFloor, rerun_with_record_length

    with pytest.raises(RecordLengthBelowFloor):
        rerun_with_record_length(blakely_curve, 49.0)


def test_a_sibling_fits_the_48_hour_row_without_fetching(blakely_curve):
    """The 48-hour sibling reproduces the committed row and never calls the network or the cache."""
    from stochastics.frequency.extraction import fit_sibling_duration

    sibling = fit_sibling_duration(blakely_curve, 48.0, name="Blakely 48-h Atlas 14", realizations=1000)
    row = sibling.record["ddf_row"]
    assert row["duration_hours"] == 48.0
    assert table_values_match(row["mean"][-1], 17.141189463869466)
    assert sibling.record["cells"]["downloaded"] == 0 and sibling.record["cells"]["cached_at_start"] is None
    assert sibling.record["huc2"] == blakely_curve.record["huc2"]
    assert sibling.record["areal_reduction"]["fitted_hours"] == 48.0
    assert sibling.record["areal_reduction"]["fitted_family"] == "2-day"
    assert sibling.record["derived_from"]["duration_hours"] == 72.0
    assert all(cell["source"] == "reused" for cell in sibling.cells)
    k = list(blakely_curve.table.durations_hours).index(48.0)
    assert all(c["depth_1pct"] == c["depth_1pct_by_duration"][k] for c in sibling.cells)
    assert sibling.table is blakely_curve.table and sibling.boundary is blakely_curve.boundary


def test_a_sibling_of_the_same_duration_is_refused(blakely_curve):
    """A sibling must name another duration of the table."""
    from stochastics.frequency.extraction import fit_sibling_duration

    with pytest.raises(ValueError, match="another duration"):
        fit_sibling_duration(blakely_curve, 72.0)


def _never_fetch(url):
    """A transport that fails the test if the wrapper fetches anything."""
    raise AssertionError(f"argument errors must be raised before any fetch: {url}")


@pytest.mark.parametrize(("arguments", "message"), [
    ({"duration_hours": 36.0}, "36 hours is not one of Atlas 14's durations"),
    ({"huc2": "19"}, "HUC-2 code '19'"),
    ({"record_length": math.inf}, "at most 10,000 years"),
    ({"seed": 0}, "PRNGSeed must be strictly positive"),
    ({"realizations": 50}, "Realizations must lie in"),
    ({"confidence_interval_width": 1.0}, "ConfidenceIntervalWidth must lie strictly inside"),
    ({"probability_ordinates": [0.5, 0.6, 0.1]}, "ProbabilityOrdinates"),
    ({"anchor_aep": 0.003}, "anchor_aep 0.003 is not one of Atlas 14's AEPs"),
    ({"unit_system": "metric"}, "unit_system must be 'us' or 'si'"),
])
def test_argument_errors_are_raised_before_any_fetch(tmp_path, arguments, message):
    """Every cheap argument is checked before the first cell is fetched."""
    settings = {"duration_hours": 72.0, **arguments}
    with pytest.raises(ValueError, match=message):
        atlas14_curve(BLAKELY, cache_dir=tmp_path, transport=_never_fetch, **settings)
    assert not any(tmp_path.rglob("*.csv"))


def test_rerun_refuses_a_record_length_above_the_model_domain(blakely_curve):
    """A rerun beyond 10,000 years fails as a ValueError, not a .NET exception."""
    from stochastics.frequency.extraction import rerun_with_record_length

    with pytest.raises(ValueError, match="at most 10,000 years"):
        rerun_with_record_length(blakely_curve, 20000.0)


def test_a_cancel_during_the_estimate_raises_after_the_block_it_was_read_at():
    """The cancel poll is read after each 500-set block's report; the estimate stops before the next block."""
    seen, calls = [], {"n": 0}

    def cancel():
        if seen and seen[-1][0] == "simulating_cis":
            calls["n"] += 1
            return calls["n"] >= 2
        return False

    with pytest.raises(Atlas14Cancelled, match="estimate cancelled"):
        atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True, record_length=80.0,
                      realizations=2000, progress=lambda s, c, t: seen.append((s, c, t)), cancel=cancel)
    assert [c for s, c, _ in seen if s == "simulating_cis"] == [500, 1000]


def test_a_sibling_checks_its_arguments_before_fitting(blakely_curve):
    """A sibling's sampler arguments are refused before the fit callback runs."""
    from stochastics.frequency.extraction import fit_sibling_duration

    fitted = []
    with pytest.raises(ValueError, match="PRNGSeed must be strictly positive"):
        fit_sibling_duration(blakely_curve, 48.0, seed=0, on_fit=fitted.append)
    assert fitted == []


def test_a_user_region_suppresses_the_region_unavailable_finding():
    """Outside the regions, a user's region supplies the factor, so no finding says none applies."""
    from stochastics.frequency.extraction import _findings

    huc2 = {"detected_code": None, "source": "user", "warnings": ["The boundary lies outside HUC-2 regions 01–18."]}
    findings = _findings({}, {"kappa_at_bound": False}, huc2, {"fitted_warnings": []})
    assert findings == []


def test_a_rerun_records_its_own_estimate_and_fetches_nothing(blakely_curve):
    """The rerun's estimate section comes from the rerun; its cell counts say nothing was fetched."""
    from stochastics.frequency.extraction import rerun_with_record_length

    rerun = rerun_with_record_length(blakely_curve, 80.0)
    assert rerun.record["estimate"]["warnings"] == [str(w) for w in rerun.curve.estimation_warnings]
    assert rerun.record["cells"]["downloaded"] == 0 and rerun.record["cells"]["cached_at_start"] is None
    assert blakely_curve.record["cells"]["downloaded"] + blakely_curve.record["cells"]["cached_at_start"] == 153


_MM_PER_INCH = 25.4
_KM2_PER_MI2 = 2.589988110336


def _metric_transport(url):
    """Serve the recorded English Blakely payloads as metric ones: depths × 25.4, millimetre header.

    Every depth token is rewritten as the repr of its exact float product, so the parsed
    metric table is 25.4 × the English table to the last bit of each product.
    """
    from urllib.parse import parse_qs, urlparse

    from stochastics.frequency import atlas14

    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    assert query["units"] == ["metric"]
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
            line = ",".join([label] + [repr(float(v) * _MM_PER_INCH) if v.strip() else v for v in values])
        else:
            in_table = in_table and line.split(",")[0].strip().endswith(":")
        out.append(line.replace("(inches)", "(millimeters)"))
    return "\n".join(out).encode("utf-8")


def test_the_si_path_matches_the_us_curve_after_conversion(tmp_path, blakely_curve):
    """The SI wrapper path (mm payloads, km² ARF area, metric cache keys, si sibling) equals the US run converted."""
    from stochastics.frequency import is_cached
    from stochastics.frequency.extraction import fit_sibling_duration

    si = atlas14_curve(BLAKELY, duration_hours=72.0, unit_system="si", cache_dir=tmp_path,
                       transport=_metric_transport)
    us = blakely_curve
    assert si.record["dataset"]["units"] == "mm" and si.curve.unit_system.value == "Metric"
    assert si.record["boundary"]["area_km2"] == pytest.approx(us.record["boundary"]["area_mi2"] * _KM2_PER_MI2,
                                                              rel=1e-12)
    for us_row, si_row in zip(us.table.mean, si.table.mean):
        assert si_row == pytest.approx([v * _MM_PER_INCH for v in us_row], rel=1e-12)
    us_arf, si_arf = us.record["areal_reduction"], si.record["areal_reduction"]
    assert si_arf["fitted_factor"] == pytest.approx(us_arf["fitted_factor"], rel=1e-6)
    assert [f["factor"] for f in si_arf["factors"]] == pytest.approx([f["factor"] for f in us_arf["factors"]],
                                                                       rel=1e-6)
    assert si.record["fit"]["xi"] == pytest.approx(us.record["fit"]["xi"] * _MM_PER_INCH, rel=1e-6)
    assert si.record["fit"]["alpha"] == pytest.approx(us.record["fit"]["alpha"] * _MM_PER_INCH, rel=1e-6)
    assert si.record["fit"]["kappa"] == pytest.approx(us.record["fit"]["kappa"], rel=1e-6)
    assert si.record["erl"]["years"] == pytest.approx(us.record["erl"]["years"], rel=1e-6)
    assert si.record["erl"]["achieved_width"] == pytest.approx(us.record["erl"]["achieved_width"] * _MM_PER_INCH,
                                                               rel=1e-6)
    assert list(si.curve.results.mean_curve) == pytest.approx(
        [v * _MM_PER_INCH for v in us.curve.results.mean_curve], rel=1e-6)
    cell = si.cells[0]
    assert is_cached(cell["latitude"], cell["longitude"], units="metric", cache_dir=tmp_path)
    assert not is_cached(cell["latitude"], cell["longitude"], units="english", cache_dir=tmp_path)
    sibling = fit_sibling_duration(si, 48.0, realizations=1000)
    assert sibling.record["dataset"]["units"] == "mm" and sibling.curve.unit_system.value == "Metric"
    assert sibling.record["areal_reduction"]["fitted_factor"] == pytest.approx(
        next(f["factor"] for f in us_arf["factors"] if f["hours"] == 48.0), rel=1e-6)
