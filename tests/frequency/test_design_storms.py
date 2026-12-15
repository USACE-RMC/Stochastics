"""Standard design storms: published Atlas 14 ordinates, resampling, caching, the NRCS table contract and nesting.

Every Atlas 14 file is a recorded HDSC payload under ``fixtures/atlas14_temporal`` (pinned by SHA-256 below); no
test touches the network.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from stochastics.frequency.atlas14 import PointDdfTable
from stochastics.frequency.design_storms import (
    ATLAS14_TEMPORAL_AREAS,
    CACHE_CONTRACT,
    NRCS_CAVEAT,
    NRCS_TABLE_CONTRACT,
    DesignStorm,
    DesignStormDataUnavailableError,
    StandardCurve,
    TemporalDistributionCacheError,
    TemporalDistributionOfflineMissError,
    TemporalDistributionUnavailableError,
    _parse_temporal,
    atlas14_temporal_curve,
    fetch_temporal_distribution,
    nest_with_ddf,
    nrcs_type_curve,
    standard_storm,
)
from stochastics.transposition.patterns import find_peak
from stochastics.transposition.scaling import compute_scale_factor

FIXTURES = Path(__file__).parent / "fixtures" / "atlas14_temporal"
"""Recorded HDSC temporal-distribution files."""

PINS = {
    "mw_1_24h_temporal.csv": "896509a6ab8502628b52844dded83ad3c2ee7d34a0042336d7cc51e07bc5b8bc",
    "orb_general_12h_temporal.csv": "4c6c7244ab13f8bc6de2540a82062edc1dbefab1a9969d584f7e1326101fd7ca",
    "orb_general_24h_temporal.csv": "4ac81df13bedb2dff015df2589e9e1d5ad5cc90fbb75888f018cf4e2711a169b",
    "orb_general_6h_temporal.csv": "8d0c81ccffc56ecf4d914341b2a7757c818df5828db83eec41b89d30b08121ff",
    "orb_general_96h_temporal.csv": "9dadb83b2b9fc75f50afbeaa2d5a7c4dd21b7c2f1e23a48fdcde27623ae280a1",
    "sa_convective_24h_temporal.csv": "d49a4035dc6e934df7738543cfa774a9b189d31bfbdb72d0853d6258eab20856",
    "tx_2_96h_temporal.csv": "6109c42a842790c8e34b68180c0e7d4f1994967892e63dc846c14d081e19d285",
}
"""SHA-256 of each recorded payload as HDSC served it."""


def replay(url: str) -> bytes:
    """Serve a recorded payload for its HDSC URL; any other URL fails like a dropped connection."""
    path = FIXTURES / url.rsplit("/", 1)[1]
    if not path.is_file():
        raise ConnectionError(f"no recording for {url}")
    return path.read_bytes()


def fetch(region: str, area: str, duration: float, tmp_path: Path):
    """Fetch a recorded file through a fresh cache."""
    return fetch_temporal_distribution(region, area, duration, cache_dir=tmp_path, transport=replay)


# -- recorded payloads ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(PINS))
def test_recorded_payloads_are_pinned(name: str) -> None:
    assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == PINS[name]


def test_orb_24h_reads_the_published_ordinates(tmp_path: Path) -> None:
    table = fetch("orb", "general", 24, tmp_path)
    assert table.time_hours.tolist() == [2.0 * k for k in range(13)]
    expected_q1_50 = [0, 21.8, 43.5, 60.9, 72.0, 79.1, 84.7, 89.7, 93.9, 96.9, 98.9, 99.8, 100.0]
    assert table.curves["1"][50].tolist() == [v / 100.0 for v in expected_q1_50[:-1]] + [1.0]
    expected_all_10 = [0, 34.6, 60.8, 77.9, 88.8, 95.2, 98.4, 99.6, 99.9, 100.0, 100.0, 100.0, 100.0]
    assert table.curves["all"][10].tolist() == [v / 100.0 for v in expected_all_10[:-1]] + [1.0]
    assert table.metadata["sha256"] == PINS["orb_general_24h_temporal.csv"]
    assert table.metadata["url"].endswith("/orb/orb_general_24h_temporal.csv")
    assert "Volume 2" in table.metadata["title"]


def test_column_layout_reads_the_published_ordinates(tmp_path: Path) -> None:
    table = fetch("mw", "1", 24, tmp_path)
    assert table.time_hours.size == 49 and table.time_hours[1] == 0.5
    assert table.curves["all"][90][1:4].tolist() == [v / 100.0 for v in (0.26, 1.07, 1.85)]
    assert table.curves["all"][10][1:4].tolist() == [v / 100.0 for v in (14.81, 29.74, 43.66)]
    assert "Volume 8" in table.metadata["title"]


@pytest.mark.parametrize("name", sorted(PINS))
def test_every_curve_is_monotone_from_zero_to_one(name: str, tmp_path: Path) -> None:
    region, area, duration = name.split("_")[0], name.split("_")[1], float(name.split("_")[2].rstrip("h"))
    table = fetch(region, area, duration, tmp_path)
    for quartile in ("1", "2", "3", "4", "all"):
        for decile in range(10, 100, 10):
            values = table.curves[quartile][decile]
            assert values[0] == 0.0 and values[-1] == 1.0 and np.all(np.diff(values) >= 0.0)


def test_misprinted_axis_value_is_read_on_the_uniform_grid(tmp_path: Path) -> None:
    table = fetch("sa", "convective", 24, tmp_path)
    assert table.metadata["axis_corrections"] == ({"case": "1", "index": 2, "published": 17.8, "read_as": 16.666667,
                                                   "unit": "percent"},)
    assert table.time_hours[2] == 4.0
    storm = standard_storm("atlas14", 24, 1.0, region="sa", area="convective", quartile=1, cache_dir=tmp_path,
                           transport=replay)
    assert any("axis" in warning for warning in storm.warnings)


def test_rounding_drops_are_repaired_and_recorded(tmp_path: Path) -> None:
    table = fetch("tx", "2", 96, tmp_path)
    repairs = table.metadata["monotone_repairs"]
    assert {(r["case"], r["decile"]) for r in repairs} >= {("3", 80), ("3", 20)}
    repaired = next(r for r in repairs if r["case"] == "3" and r["decile"] == 80)
    assert repaired["published"] == 99.84 and repaired["read_as"] == 99.86
    assert table.curve(3, 80).source["monotone_repairs"] == [repaired]


def test_printed_values_above_100_are_clipped_before_the_final_100() -> None:
    # A line printed ..., 100.04, 100 (rounding above the total) must stay monotone once the end is forced to 100.
    payload = (FIXTURES / "orb_general_6h_temporal.csv").read_bytes().decode("utf-8")
    original = "10%,0,36.8,66.8,84.4,94.5,99,99.7,100,100,100,100,100,100"
    assert payload.count(original) == 1
    edited = payload.replace(original, "10%,0,36.8,66.8,84.4,94.5,99,99.7,100,100,100,100,100.04,100")
    table = _parse_temporal(edited.encode("utf-8"), "orb", "general", 6.0, "https://example.invalid/orb_6h.csv")
    values = np.asarray(table.curves["1"][10])
    assert values[-2] == 1.0 and values[-1] == 1.0 and np.all(np.diff(values) >= 0.0)
    clipped = [r for r in table.metadata["monotone_repairs"] if r["case"] == "1" and r["decile"] == 10]
    assert clipped == [{"case": "1", "decile": 10, "index": 11, "published": 100.04, "read_as": 100.0}]


# -- resampling ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("step", [0.25, 0.5, 1.0, 2.0])
def test_resampling_is_exact_at_published_ordinates_and_conserves_mass(step: float, tmp_path: Path) -> None:
    curve = fetch("orb", "general", 24, tmp_path).curve(2, 50)
    times, cumulative = curve.cumulative_at(step)
    for knot, value in zip(curve.time_hours, curve.cumulative, strict=True):
        index = int(round(knot / step))
        assert times[index] == knot and cumulative[index] == value
    increments = curve.increments(step)
    assert np.all(increments >= 0.0)
    assert math.fsum(increments) == pytest.approx(1.0, abs=1e-14)
    assert cumulative[0] == 0.0 and cumulative[-1] == 1.0


def test_resampling_interpolates_linearly_between_knots() -> None:
    curve = StandardCurve("example", "two knots", 4.0, [0.0, 4.0], [0.0, 1.0])
    assert curve.cumulative_at(1.0)[1].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    with pytest.raises(ValueError, match="does not divide"):
        curve.cumulative_at(1.5)


@pytest.mark.parametrize("times, mass, match", [
    ([0.0, 1.0], [0.0, 0.9], "exactly 0 at the start and exactly 1"),
    ([0.0, 1.0, 2.0], [0.0, 0.6, 0.5], "exactly 0 at the start"),
    ([0.0, 1.0, 2.0], [0.0, 0.6, 1.0], None),
    ([0.0, 0.5, 2.0], [0.0, 0.7, 0.6], "exactly 0"),
    ([0.0, 2.0, 1.0], [0.0, 0.5, 1.0], "rise strictly"),
])
def test_standard_curve_validation(times: list[float], mass: list[float], match: str | None) -> None:
    if match is None:
        StandardCurve("example", "ok", times[-1], times, mass)
        return
    with pytest.raises(ValueError, match=match):
        StandardCurve("example", "bad", times[-1], times, mass)


def test_standard_curve_refuses_a_decreasing_curve() -> None:
    with pytest.raises(ValueError, match="decrease"):
        StandardCurve("example", "bad", 2.0, [0.0, 1.0, 1.5, 2.0], [0.0, 0.6, 0.5, 1.0])


# -- caching -------------------------------------------------------------------------------------------------------


def test_cache_replays_offline_and_refuses_a_miss(tmp_path: Path) -> None:
    first = fetch("orb", "general", 6, tmp_path)
    [directory] = [p for p in tmp_path.iterdir() if p.name != ".locks"]
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["contract"] == CACHE_CONTRACT and manifest["sha256"] == PINS["orb_general_6h_temporal.csv"]
    replayed = fetch_temporal_distribution("orb", "general", 6, cache_dir=tmp_path, offline=True)
    assert replayed.curves["3"][50].tolist() == first.curves["3"][50].tolist()
    with pytest.raises(TemporalDistributionOfflineMissError):
        fetch_temporal_distribution("orb", "general", 12, cache_dir=tmp_path, offline=True)


def test_corrupt_cache_is_refused(tmp_path: Path) -> None:
    fetch("orb", "general", 6, tmp_path)
    [directory] = [p for p in tmp_path.iterdir() if p.name != ".locks"]
    (directory / "payload.csv").write_bytes(b"tampered")
    with pytest.raises(TemporalDistributionCacheError):
        fetch_temporal_distribution("orb", "general", 6, cache_dir=tmp_path, offline=True)


def test_transport_failure_and_bad_payload(tmp_path: Path) -> None:
    with pytest.raises(TemporalDistributionUnavailableError):
        fetch_temporal_distribution("ne", "1", 24, cache_dir=tmp_path, transport=replay)
    with pytest.raises(ValueError, match="not a NOAA Atlas 14"):
        fetch_temporal_distribution("ne", "1", 24, cache_dir=tmp_path, transport=lambda url: b"<html>error</html>")
    assert not any(p.name != ".locks" for p in tmp_path.iterdir())


@pytest.mark.parametrize("region, area, duration", [("zz", "1", 24), ("orb", "2", 24), ("orb", "general", 48)])
def test_unpublished_requests_are_refused(region: str, area: str, duration: float, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        fetch_temporal_distribution(region, area, duration, cache_dir=tmp_path, transport=replay)


def test_area_table_matches_the_hdsc_page() -> None:
    assert ATLAS14_TEMPORAL_AREAS["ca"] == tuple(str(n) for n in range(1, 15))
    assert ATLAS14_TEMPORAL_AREAS["sa"] == ("general", "convective")
    assert len(ATLAS14_TEMPORAL_AREAS) == 12


# -- the entry point -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("duration", [48, 72])
def test_48_and_72_hours_return_the_96_hour_curve(duration: int, tmp_path: Path) -> None:
    storm = standard_storm("atlas14", duration, 4.0, region="orb", area="general", quartile=1, cache_dir=tmp_path,
                           transport=replay)
    assert storm.curve.duration_hours == 96.0 and storm.increments.size == 24
    assert storm.provenance["requested_duration_hours"] == float(duration)
    assert any("96-hour" in w for w in storm.warnings)
    direct = atlas14_temporal_curve("orb", "general", 96, quartile=1, cache_dir=tmp_path, offline=True)
    assert storm.curve.cumulative.tolist() == direct.cumulative.tolist()


def test_design_storm_scales_to_any_target_at_the_critical_duration(tmp_path: Path) -> None:
    storm = standard_storm("atlas14", 24, 1.0, region="orb", area="general", quartile=2, cache_dir=tmp_path,
                           transport=replay)
    peak, _ = find_peak(storm.increments, 1.0, 6.0)
    target = 123.4
    scaled = storm.increments * compute_scale_factor(peak, target)
    assert find_peak(scaled, 1.0, 6.0)[0] == pytest.approx(target, rel=1e-15)
    assert math.fsum(scaled) == pytest.approx(target / peak, rel=1e-14)


def test_pattern_templates_copy_the_storm_to_every_sub_basin(tmp_path: Path) -> None:
    storm = standard_storm("atlas14", 12, 1.0, region="orb", area="general", cache_dir=tmp_path, transport=replay)
    templates = storm.to_pattern_templates(["North", "South"])
    [template] = templates.templates
    assert template.steps == 12 and template.eligible_months == (True,) * 12
    assert template.series["North"].tolist() == template.series["South"].tolist() == storm.increments.tolist()
    assert templates.scaling_mode == "peak_duration_window"
    assert templates.provenance["family"] == "atlas14" and templates.provenance["source"]["sha256"]
    with pytest.raises(ValueError, match="supported regular interval"):
        standard_storm("atlas14", 12, 2.0, region="orb", area="general", cache_dir=tmp_path,
                       offline=True).to_pattern_template(["A"])


@pytest.mark.parametrize("kwargs, error", [
    ({"family": "huff"}, ValueError),
    ({"family": "atlas14"}, ValueError),
    ({"family": "nrcs"}, ValueError),
    ({"family": "nrcs", "nrcs_type": "II", "nrcs_table": "missing-table.json"}, DesignStormDataUnavailableError),
])
def test_standard_storm_refusals(kwargs: dict, error: type, tmp_path: Path) -> None:
    family = kwargs.pop("family")
    with pytest.raises(error):
        standard_storm(family, 24, 1.0, **kwargs)


# -- NRCS table contract -------------------------------------------------------------------------------------------


def synthetic_nrcs_table(tmp_path: Path) -> Path:
    """A contract-conforming table holding a synthetic symmetric curve, not NRCS data."""
    times = np.arange(241) / 10.0
    curve = 0.5 + 0.5 * np.tanh((times - 12.0) / 2.0) / math.tanh(6.0)
    curve[0], curve[-1] = 0.0, 1.0
    types = {kind: curve.tolist() for kind in ("I", "IA", "II", "III")}
    document = {"contract": NRCS_TABLE_CONTRACT, "version": "1.0", "step_hours": 0.1,
                "source": {"document": "synthetic test curve", "table": "none", "url": "about:blank",
                           "sha256": "0" * 64},
                "data_sha256": hashlib.sha256(json.dumps(types, sort_keys=True,
                                                         separators=(",", ":")).encode()).hexdigest(),
                "types": types}
    path = tmp_path / "nrcs.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


PACKAGED_NRCS_DATA_SHA256 = "f1392c14e5da850c6f1bedd6e7b132f2a1bf1ea22230eb2e2428b23ec9f53eb9"
"""SHA-256 of the packaged table's ``types`` member as canonical JSON."""

FIGURE_4_31 = {0.5: 0.380, 1.0: 0.454, 2.0: 0.538, 3.0: 0.595, 6.0: 0.707, 12.0: 0.841, 24.0: 1.00}
"""NEH 630 Chapter 4 (2019) Figure 4-31: Type II ratios to the 24-hour rainfall, at the durations on the 0.1-h grid."""


def test_a_missing_table_and_an_unknown_type_are_refused(tmp_path: Path) -> None:
    with pytest.raises(DesignStormDataUnavailableError, match="No NRCS"):
        nrcs_type_curve("II", path=tmp_path / "absent.json")
    with pytest.raises(ValueError, match="kind"):
        nrcs_type_curve("V")


@pytest.mark.parametrize("kind", ["I", "IA", "II", "III"])
def test_packaged_nrcs_tables_are_monotone_from_zero_to_one(kind: str) -> None:
    curve = nrcs_type_curve(kind)
    assert curve.time_hours.size == 241 and curve.time_hours[-1] == 24.0
    assert curve.cumulative[0] == 0.0 and curve.cumulative[-1] == 1.0
    assert np.all(np.diff(curve.cumulative) >= 0.0)
    assert curve.source["data_sha256"] == PACKAGED_NRCS_DATA_SHA256
    assert "8df1bbe34" in curve.source["document"] and curve.source["caveat"] == NRCS_CAVEAT


@pytest.mark.parametrize("kind, values", [("I", (0.194, 0.684, 0.832)), ("IA", (0.425, 0.664, 0.801)),
                                          ("II", (0.120, 0.663, 0.880)), ("III", (0.114, 0.500, 0.886))])
def test_packaged_nrcs_tables_at_8_12_and_16_hours(kind: str, values: tuple[float, ...]) -> None:
    curve = nrcs_type_curve(kind)
    assert tuple(curve.cumulative[[80, 120, 160]].tolist()) == values


def test_packaged_type_ii_reproduces_neh_figure_4_31() -> None:
    # Figure 4-31 prints three decimals; the largest window of each duration on the 0.1-h table agrees within half
    # of that unit.
    cumulative = nrcs_type_curve("II").cumulative
    for hours, ratio in FIGURE_4_31.items():
        k = round(hours * 10)
        largest = max(cumulative[i + k] - cumulative[i] for i in range(cumulative.size - k))
        assert abs(largest - ratio) <= 0.0005, hours


def test_a_tampered_table_is_refused(tmp_path: Path) -> None:
    path = synthetic_nrcs_table(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["types"]["I"][5] += 1e-4
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="data sha256"):
        nrcs_type_curve("I", path=path)


def test_nrcs_table_contract_is_read_and_checked(tmp_path: Path) -> None:
    path = synthetic_nrcs_table(tmp_path)
    curve = nrcs_type_curve("ia", path=path)
    assert curve.family == "nrcs" and curve.duration_hours == 24.0 and curve.time_hours.size == 241
    assert curve.source["caveat"] == NRCS_CAVEAT and curve.source["type"] == "IA"
    times, cumulative = curve.cumulative_at(0.5)
    assert cumulative.tolist() == curve.cumulative[::5].tolist()
    document = json.loads(path.read_text(encoding="utf-8"))
    document["types"]["II"] = document["types"]["II"][:-1]
    document["data_sha256"] = hashlib.sha256(json.dumps(document["types"], sort_keys=True,
                                                        separators=(",", ":")).encode()).hexdigest()
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="241"):
        nrcs_type_curve("II", path=path)


def test_nrcs_storm_carries_the_legacy_caveat_and_24_hours_is_the_plain_curve(tmp_path: Path) -> None:
    path = synthetic_nrcs_table(tmp_path)
    storm = standard_storm("nrcs", 24, 0.25, nrcs_type="III", nrcs_table=path)
    assert NRCS_CAVEAT in storm.warnings
    assert storm.curve is not None and storm.curve.family == "nrcs" and storm.increments.size == 96
    with pytest.raises(ValueError, match="ddf"):
        standard_storm("nrcs", 48, 1.0, nrcs_type="III", nrcs_table=path)
    with pytest.raises(ValueError, match="24-hour"):
        standard_storm("nrcs", 12, 1.0, nrcs_type="III", nrcs_table=path)


# -- DDF-nested extension ------------------------------------------------------------------------------------------


def power_ddf(a: float = 3.0, b: float = 0.35) -> dict[float, float]:
    """A power-law depth-duration curve; linear log-log interpolation reproduces it exactly between knots."""
    return {d: a * d ** b for d in (6.0, 24.0, 48.0, 72.0, 96.0, 168.0)}


def core_curve() -> StandardCurve:
    """A 24-hour core with a central peak (a synthetic stand-in for an NRCS type)."""
    times = np.arange(25, dtype=np.float64)
    mass = 0.5 + 0.5 * np.tanh((times - 12.0) / 3.0) / math.tanh(4.0)
    mass[0], mass[-1] = 0.0, 1.0
    return StandardCurve("nrcs", "synthetic core", 24.0, times, mass, {"document": "synthetic"})


@pytest.mark.parametrize("duration", [30.0, 47.0, 72.0, 96.0])
def test_nested_storm_reproduces_the_ddf_depth_at_every_nested_duration(duration: float) -> None:
    ddf = power_ddf()
    nested = nest_with_ddf(core_curve(), duration, 1.0, ddf)
    assert nested.family == "nrcs-ddf-nested" and nested.duration_hours == duration
    before = nested.source["blocks_before_core"]
    after = nested.source["blocks_after_core"]
    assert before + after == int(duration - 24.0) and after - before in (0, 1)
    depth_ratio_total = (duration / 24.0) ** 0.35
    increments = np.diff(nested.cumulative) * depth_ratio_total
    for k in range(int(duration - 24.0) + 1):
        start = before - k // 2
        stop = before + 24 + (k + 1) // 2
        window = math.fsum(increments[start:stop])
        assert window == pytest.approx(((24.0 + k) / 24.0) ** 0.35, rel=1e-12, abs=0.0)
    flanks = np.concatenate([increments[:before][::-1], increments[before + 24:]])
    assert np.all(np.diff(np.sort(flanks)[::-1]) <= 0.0)


def test_nested_storm_alternates_after_then_before() -> None:
    nested = nest_with_ddf(core_curve(), 28.0, 1.0, power_ddf())
    increments = np.diff(nested.cumulative)
    before = nested.source["blocks_before_core"]
    flank_after = increments[before + 24:]
    flank_before = increments[:before][::-1]
    assert flank_after[0] > flank_before[0] > flank_after[1] > flank_before[1]


def test_nesting_at_24_hours_returns_the_core() -> None:
    core = core_curve()
    assert nest_with_ddf(core, 24.0, 1.0, power_ddf()) is core


def test_nesting_reads_a_point_ddf_table_column() -> None:
    durations = (6.0, 24.0, 48.0, 72.0, 96.0)
    columns = ((2.0, 3.0), (3.0, 4.6), (3.6, 5.5), (4.0, 6.1), (4.3, 6.5))
    table = PointDdfTable(34.0, -93.0, "ams", "english", durations, (0.1, 0.01), columns, columns, columns, {}, "fp")
    nested = nest_with_ddf(core_curve(), 72.0, 1.0, table, aep=0.01)
    assert nested.source["aep"] == 0.01
    assert nested.source["nested_ratios"][24] == pytest.approx(5.5 / 4.6, rel=1e-15)
    assert nested.source["nested_ratios"][-1] == pytest.approx(6.1 / 4.6, rel=1e-15)
    with pytest.raises(ValueError, match="aep"):
        nest_with_ddf(core_curve(), 72.0, 1.0, table)
    with pytest.raises(ValueError, match="not a published column"):
        nest_with_ddf(core_curve(), 72.0, 1.0, table, aep=0.5)


def test_convex_ddf_raises_or_sorts() -> None:
    convex = {24.0: 10.0, 26.0: 10.2, 28.0: 11.0}
    with pytest.raises(ValueError, match="exceeds the one before it"):
        nest_with_ddf(core_curve(), 28.0, 1.0, convex)
    nested = nest_with_ddf(core_curve(), 28.0, 1.0, convex, nonmonotone="sort")
    assert nested.source["sorted_flanks"] is True and "note" in nested.source


def test_nrcs_core_at_96_hours_with_a_locally_convex_ddf_raises_or_sorts() -> None:
    # Real Atlas 14 point depths: the 48-72 h increment is smaller than the 72-96 h one in log-log interpolation,
    # so the hourly flank increments rise somewhere beyond 72 h.
    ddf = {24.0: 8.7, 48.0: 10.1, 72.0: 10.9, 96.0: 11.6}
    with pytest.raises(ValueError, match=r'nonmonotone="sort"'):
        standard_storm("nrcs", 96, 1.0, nrcs_type="II", ddf=ddf)
    storm = standard_storm("nrcs", 96, 1.0, nrcs_type="II", ddf=ddf, nonmonotone="sort")
    nested = storm.curve
    assert nested.family == "nrcs-ddf-nested" and nested.source["sorted_flanks"] is True
    ratios = nested.source["nested_ratios"]
    before = nested.source["blocks_before_core"]
    increments = np.diff(nested.cumulative) * ratios[-1]
    for k in range(73):
        start = before - k // 2
        stop = before + 24 + (k + 1) // 2
        window = math.fsum(increments[start:stop])
        assert window >= ratios[k] * (1.0 - 1e-12)
    assert math.fsum(increments) == pytest.approx(ratios[-1], rel=1e-12)


@pytest.mark.parametrize("duration, step, ddf, match", [
    (100.0, 1.0, {24.0: 1.0, 96.0: 2.0}, "cover"),
    (30.0, 7.0, {24.0: 1.0, 96.0: 2.0}, "divide"),
    (20.0, 1.0, {24.0: 1.0, 96.0: 2.0}, "at least"),
    (30.0, 1.0, {24.0: 2.0, 96.0: 1.0}, "nondecreasing"),
])
def test_nesting_refusals(duration: float, step: float, ddf: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        nest_with_ddf(core_curve(), duration, step, ddf)


def test_nrcs_storm_beyond_24_hours_is_nested(tmp_path: Path) -> None:
    path = synthetic_nrcs_table(tmp_path)
    storm = standard_storm("nrcs", 48, 0.5, nrcs_type="II", nrcs_table=path, ddf=power_ddf())
    assert isinstance(storm, DesignStorm) and storm.curve.family == "nrcs-ddf-nested"
    assert storm.increments.size == 96 and NRCS_CAVEAT in storm.warnings
    assert storm.curve.source["core"]["caveat"] == NRCS_CAVEAT


def test_packaged_nrcs_storm_is_available_without_a_table_argument() -> None:
    storm = standard_storm("nrcs", 24, 0.25, nrcs_type="II")
    assert storm.increments.size == 96 and NRCS_CAVEAT in storm.warnings
    assert storm.cumulative[48] == nrcs_type_curve("II").cumulative[120]
    nested = standard_storm("nrcs", 72, 1.0, nrcs_type="III", ddf=power_ddf())
    assert nested.curve.family == "nrcs-ddf-nested" and nested.curve.duration_hours == 72.0
