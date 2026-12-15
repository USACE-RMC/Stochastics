"""Storm statistics and ranking against tables written by stormhub's own code.

``tests/gridded/fixtures/stormhub_search/`` holds the ``storm-stats.csv`` and ``ranked-storms.csv``
that stormhub 0.5.0 at commit 6819c65 (storm-cloud-plugin d754419's pin) wrote for four duration and
interval cases on the committed STAC parity inputs; ``stormhub_search_reference.py`` beside them is
the script that ran stormhub and its README records the run. These tests rebuild the scan geometry from the same
polygons, compute the statistics from the same counts through the chunk cache, rank them, and compare
the bytes.

Two differences from that stormhub are pinned rather than hidden. stormhub 6819c65 scores
placements with ``scipy.signal.fftconvolve``, whose rounding decides between placements with equal
kernel sums, while ``compute_storm_stats`` sums integers exactly and gives an equal sum to the first
placement in stormhub's visiting order; on these inputs one window has such a tie. And the
``stormhub`` ranking profile reproduces stormhub before its commit 1213bad, which drops a storm whose
window and buffer reach past the latest kept start; stormhub 6819c65 ranks it, as the default
``stormhub-6819c65`` profile does, ties included, and as the ``strict`` profile does on these cases.
The default profile is also checked on the T6 benchmark tables, in both of stormhub's row orders,
and its NumPy 1.26 introsort against orders NumPy 1.26.4 recorded (``numpy126_argsort.npz``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zstandard")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("psutil")
pytest.importorskip("rasterio")
pytest.importorskip("shapely")

from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.mirror.ranking import rank_storms, read_stats_rows, write_ranked_storms
from stochastics.gridded.mirror.stats import compute_storm_stats, write_storm_stats
from stochastics.gridded.scan_geometry import ScanGeometry, read_geometry

pytestmark = pytest.mark.filterwarnings(
    "ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning",
    "ignore:Mean of empty slice:RuntimeWarning")

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "fixtures" / "stormhub_search"
INPUTS = HERE.parent / "exports" / "fixtures" / "stac"
RUN = json.loads((REFERENCE / "run.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in RUN["cases"]}
TIED_WINDOW = ("d24-every6", "2015-12-27T06")
"""The one window whose two best placements have equal kernel sums (999 counts over 152 cells)."""
GEOMETRY = REFERENCE / "search.geometry"
"""The scan geometry ``build_scan_geometry`` builds from the inputs, committed so that the statistics run without
the ``geo`` extra; ``test_committed_geometry_is_the_built_geometry`` rebuilds it where the extra is installed."""


def _stores() -> dict[int, tuple[str, np.ndarray]]:
    """Return the first stamp and counts of the 1980 probe store and the 2015 and 2016 stores of the inputs."""
    inputs = np.load(INPUTS / "inputs.npz")
    times, counts = inputs["time"], inputs["precipitation_counts"]
    new_year = int(np.argmax(times >= np.datetime64("2016-01-01T00")))
    return {1980: ("1980-05-01T00", counts[:73]),
            2015: (np.datetime_as_string(times[0], unit="h"), counts[:new_year]),
            2016: ("2016-01-01T00", counts[new_year:])}


@pytest.fixture(scope="module")
def search_cache(tmp_path_factory: pytest.TempPathFactory) -> tuple[ChunkCache, ScanGeometry]:
    """Return a cache holding the STAC parity inputs as AORC stores, and the committed scan geometry.

    The counts are split into a 2015 and a 2016 store at the new year. The geometry's probe reads
    the 1980 store from 1980-05-01T00; it holds the first 73 stamps of the inputs, which observe the
    same cells as every other stamp, as the reference's replacement of ``valid_spaces_item`` reads
    the first 72 hours of its store.
    """
    from gridded.conftest import build_synthetic_store, put_synthetic_store

    inputs = np.load(INPUTS / "inputs.npz")
    latitude, longitude = inputs["latitude"], inputs["longitude"]
    cache = ChunkCache(tmp_path_factory.mktemp("stormhub-search") / "cache")
    snapshot = {year: put_synthetic_store(cache, year, build_synthetic_store(year, first, values, latitude, longitude,
                                                                             chunks=(24, 32, 48)))
                for year, (first, values) in _stores().items()}
    cache.write_snapshot(snapshot)
    return cache, read_geometry(GEOMETRY)


def _statistics(search_cache: tuple[ChunkCache, ScanGeometry], case: dict, path: Path) -> Path:
    """Compute and write the statistics table of one reference case."""
    cache, geometry = search_cache
    statistics = compute_storm_stats(cache, geometry, case["first_start"], case["last_start"],
                                     duration_h=case["storm_duration"], check_every_h=case["check_every_n_hours"],
                                     workers=1)
    assert statistics.omitted.size == 0
    return write_storm_stats(path, statistics, line_terminator="\n")


def test_reference_run_records_the_inputs_and_files() -> None:
    """The reference was made from the committed inputs, and every table is the file the run recorded."""
    import hashlib

    assert RUN["stormhub_commit"].startswith("6819c65")
    assert RUN["inputs_sha256"] == hashlib.sha256((INPUTS / "inputs.npz").read_bytes()).hexdigest()
    for name, digest in RUN["files"].items():
        assert hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() == digest
    assert len(RUN["files"]) == 2 * len(CASES)


def test_committed_geometry_is_the_built_geometry(search_cache: tuple[ChunkCache, ScanGeometry]) -> None:
    """``build_scan_geometry`` on the cached inputs and the committed polygons rebuilds the committed geometry."""
    pytest.importorskip("xarray")
    pytest.importorskip("rioxarray")
    from stochastics.gridded.mirror.geometry import build_scan_geometry

    cache, committed = search_cache
    built = build_scan_geometry(cache, INPUTS / "transposition.geojson", INPUTS / "watershed.geojson")
    assert built.fingerprint == committed.fingerprint


@pytest.mark.parametrize("name", sorted(CASES))
def test_statistics_match_stormhub_byte_for_byte(tmp_path: Path, search_cache: tuple[ChunkCache, ScanGeometry],
                                                 name: str) -> None:
    """Every statistics line equals stormhub's, except the line of the one window with tied best placements."""
    case = CASES[name]
    written = _statistics(search_cache, case, tmp_path / "storm-stats.csv")
    ours = written.read_text(encoding="utf-8").split("\n")
    theirs = (REFERENCE / name / "storm-stats.csv").read_text(encoding="utf-8").split("\n")
    assert len(ours) == len(theirs) == case["windows"] + 2
    differing = [index for index, (left, right) in enumerate(zip(ours, theirs, strict=True)) if left != right]
    if name != TIED_WINDOW[0]:
        assert differing == []
        return
    assert len(differing) == 1
    line, reference_line = ours[differing[0]].split(","), theirs[differing[0]].split(",")
    assert line[0] == reference_line[0] == TIED_WINDOW[1]
    # The same smallest and mean depth at a different placement: another largest cell and centroid.
    assert line[1:3] == reference_line[1:3] == ["0.0", "0.03"]
    assert (line[3], reference_line[3]) == ("0.12", "0.15")
    assert line[4:] != reference_line[4:]


@pytest.mark.parametrize("name", sorted(CASES))
def test_strict_ranking_of_stormhub_statistics_matches_stormhub(tmp_path: Path, name: str) -> None:
    """Ranking stormhub's own statistics with the strict profile writes stormhub 6819c65's ranking bytes."""
    case = CASES[name]
    rows = read_stats_rows(REFERENCE / name / "storm-stats.csv")
    ranked = rank_storms(rows, threshold_in=case["min_precip_threshold"], duration_h=case["storm_duration"],
                         buffer_h=case["buffer_hours"], profile="strict")
    written = write_ranked_storms(tmp_path / "ranked-storms.csv", ranked, line_terminator="\n")
    assert written.read_bytes() == (REFERENCE / name / "ranked-storms.csv").read_bytes()


@pytest.mark.parametrize("name", sorted(CASES))
def test_strict_ranking_of_computed_statistics_matches_stormhub(tmp_path: Path,
                                                                search_cache: tuple[ChunkCache, ScanGeometry],
                                                                name: str) -> None:
    """The whole chain, statistics then strict ranking, writes stormhub 6819c65's ranking bytes."""
    case = CASES[name]
    rows = read_stats_rows(_statistics(search_cache, case, tmp_path / "storm-stats.csv"))
    ranked = rank_storms(rows, threshold_in=case["min_precip_threshold"], duration_h=case["storm_duration"],
                         buffer_h=case["buffer_hours"], profile="strict")
    written = write_ranked_storms(tmp_path / "ranked-storms.csv", ranked, line_terminator="\n")
    assert written.read_bytes() == (REFERENCE / name / "ranked-storms.csv").read_bytes()


@pytest.mark.parametrize("name", sorted(CASES))
def test_stormhub_profile_first_differs_at_a_storm_reaching_past_the_latest_start(name: str) -> None:
    """The stormhub profile agrees with stormhub 6819c65 until a storm whose span reaches past the latest start.

    The profile reproduces stormhub before commit 1213bad, whose blocking array ends at the latest
    kept start, so a storm whose window and buffer reach past it is never ranked, and the hours it
    would have blocked stay free for later storms. The two rankings therefore agree up to the first
    such storm of stormhub 6819c65's ranking, and that storm is where they first differ.
    """
    case = CASES[name]
    rows = read_stats_rows(REFERENCE / name / "storm-stats.csv")
    keywords = {"threshold_in": case["min_precip_threshold"], "duration_h": case["storm_duration"],
                "buffer_h": case["buffer_hours"]}
    legacy = rank_storms(rows, profile="stormhub", **keywords).starts.tolist()
    strict = rank_storms(rows, profile="strict", **keywords).starts.tolist()
    latest = rows.starts[rows.mean_in >= case["min_precip_threshold"]].max()
    span = np.timedelta64(case["storm_duration"] + case["buffer_hours"], "h")
    first = next(index for index, start in enumerate(strict) if np.datetime64(start, "s") + span >= latest)
    assert legacy[:first] == strict[:first]
    assert strict[first] not in legacy


# -- the default profile, stormhub-6819c65 ---------------------------------------------------------------------------

T6_TABLES = {"t6-w1": "one worker", "t6-w8": "eight worker threads"}
"""stormhub 6819c65's tables of the T6 benchmark store (``benchmarks/suite/t6_stormhub_search.py``): 729 daily
72-hour windows, threshold 0.1 in, written with one worker (rows in date order) and with eight worker threads (rows in
completion order, which changes the order of tied means)."""


def _default_ranking(path: Path, statistics: Path, threshold: float, duration: int, buffer: int) -> bytes:
    """Rank a statistics table with the default profile and return the ranking file's bytes."""
    ranked = rank_storms(read_stats_rows(statistics), threshold_in=threshold, duration_h=duration, buffer_h=buffer)
    return write_ranked_storms(path, ranked, line_terminator="\n").read_bytes()


@pytest.mark.parametrize("name", sorted(CASES))
def test_default_ranking_of_stormhub_statistics_matches_stormhub(tmp_path: Path, name: str) -> None:
    """The default profile ranks stormhub's own statistics into stormhub 6819c65's ranking bytes."""
    case = CASES[name]
    written = _default_ranking(tmp_path / "ranked-storms.csv", REFERENCE / name / "storm-stats.csv",
                               case["min_precip_threshold"], case["storm_duration"], case["buffer_hours"])
    assert written == (REFERENCE / name / "ranked-storms.csv").read_bytes()


@pytest.mark.parametrize("name", sorted(CASES))
def test_default_chain_of_computed_statistics_matches_stormhub(tmp_path: Path,
                                                               search_cache: tuple[ChunkCache, ScanGeometry],
                                                               name: str) -> None:
    """Statistics then the default ranking write stormhub 6819c65's ranking bytes."""
    case = CASES[name]
    statistics = _statistics(search_cache, case, tmp_path / "storm-stats.csv")
    written = _default_ranking(tmp_path / "ranked-storms.csv", statistics, case["min_precip_threshold"],
                               case["storm_duration"], case["buffer_hours"])
    assert written == (REFERENCE / name / "ranked-storms.csv").read_bytes()


@pytest.mark.parametrize("name", sorted(T6_TABLES))
def test_default_ranking_reproduces_stormhub_ties_in_either_row_order(tmp_path: Path, name: str) -> None:
    """On the T6 tables, with tied rounded means, the default profile writes stormhub's ranking for each row order.

    The one-worker and eight-thread tables hold the same rows in different orders, and stormhub ranks them differently
    (rank 58 is 2015-11-04 from one table, 2015-11-05 from the other). The strict profile, which breaks ties by date,
    differs from the one-worker ranking at rank 59 (2015-04-13 against stormhub's 2015-04-14) and happens to agree
    with the eight-thread one.
    """
    statistics = REFERENCE / name / "storm-stats.csv"
    expected = (REFERENCE / name / "ranked-storms.csv").read_bytes()
    assert _default_ranking(tmp_path / "ranked-storms.csv", statistics, 0.1, 72, 24) == expected
    strict = rank_storms(read_stats_rows(statistics), threshold_in=0.1, duration_h=72, buffer_h=24, profile="strict")
    strict_lines = write_ranked_storms(tmp_path / "strict.csv", strict, line_terminator="\n").read_text().splitlines()
    differing = [line for line, other in zip(strict_lines, expected.decode().splitlines(), strict=True) if line != other]
    assert [line[:13] for line in differing] == (["2015-04-13T00"] if name == "t6-w1" else [])


def test_t6_tables_are_the_benchmark_receipts_tables() -> None:
    """The committed T6 tables are the files whose digests the T6 stormhub receipts record."""
    import hashlib

    receipts = HERE.parents[1] / "docs" / "benchmarks" / "receipts"
    for name, receipt in (("t6-w1", "t6-stormhub-w1-20261024T183706Z.json"),
                          ("t6-w8", "t6-stormhub-w8-20261024T184309Z.json")):
        outputs = json.loads((receipts / receipt).read_text(encoding="utf-8"))["outputs"]
        for file, key in (("storm-stats.csv", "storm_stats_sha256"), ("ranked-storms.csv", "ranked_storms_sha256")):
            assert hashlib.sha256((REFERENCE / name / file).read_bytes()).hexdigest() == outputs[key]


def test_numpy126_argsort_matches_numpy_1_26_4() -> None:
    """``_numpy126_argsort`` orders every recorded array, ties and NaN included, exactly as NumPy 1.26.4 did."""
    from stochastics.gridded.mirror.ranking import _numpy126_argsort

    with np.load(REFERENCE / "numpy126_argsort.npz") as recorded:
        assert str(recorded["numpy_version"]) == "1.26.4"
        names = [name for name in recorded.files if name.startswith("v") and not name.endswith("_order")]
        assert len(names) == 76
        for name in names:
            np.testing.assert_array_equal(_numpy126_argsort(recorded[name]), recorded[f"{name}_order"], err_msg=name)
