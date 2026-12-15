"""Tests for the stormhub ranking mirror: pandas sort order, the ranking walk, statistics rows, and ranking files."""

from __future__ import annotations

import datetime
import io
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("psutil")

from stochastics.gridded.mirror.ranking import (
    RANKED_STORMS_HEADER,
    RankedStorms,
    StatsRows,
    StormRankingReport,
    pandas_sort_order,
    rank_storms,
    read_stats_rows,
    run_storm_ranking,
    write_ranked_storms,
)

STATS_HEADER = "storm_date,min,mean,max,x,y"


def _hours(*texts: str) -> np.ndarray:
    """Return hour texts as ``datetime64[s]`` starts."""
    return np.array([np.datetime64(text, "s") for text in texts], dtype="datetime64[s]")


def _rows(starts: list[str], means: list[float]) -> StatsRows:
    """Return statistics rows whose smallest and largest depths are fixed fractions and multiples of the means."""
    mean = np.array(means, dtype=np.float64)
    return StatsRows(starts=_hours(*starts), mean_in=mean, min_in=np.round(mean / 2, 2), max_in=np.round(mean * 2, 2))


def _stats_text(seed: int, count: int, terminator: str) -> str:
    """Return a seeded statistics table with daily starts across a year boundary, many tied means, and shuffled rows."""
    rng = np.random.default_rng(seed)
    base = np.datetime64("1979-11-20T00", "h")
    offsets = np.sort(rng.choice(np.arange(0, 24 * 120, 24), size=count, replace=False))
    lines = [STATS_HEADER]
    for offset in rng.permutation(offsets).tolist():
        mean = round(int(rng.integers(80, 140)) / 100, 2)
        low = round(mean * float(rng.uniform(0.1, 0.9)), 2)
        high = round(mean * float(rng.uniform(1.1, 3.0)), 2)
        date = np.datetime_as_string(base + np.timedelta64(offset, "h"), unit="h")
        lines.append(f"{date},{low},{mean},{high},-122.17949166750748,46.13529858740092")
    return terminator.join(lines) + terminator


def _stormhub_ranking(stats: bytes, threshold: float, duration: int, buffer: int) -> bytes:
    """Return the ranking file that stormhub 0.5.0 writes for a statistics file, transcribed with pandas."""
    pd = pytest.importorskip("pandas")
    frame = pd.read_csv(io.BytesIO(stats))
    frame["storm_date"] = pd.to_datetime(frame["storm_date"])
    metrics = frame[frame["mean"] >= threshold]
    if metrics.shape[0] == 0:
        raise ValueError("No storm events meet the threshold.")
    dates = np.ma.array(data=np.arange(metrics["storm_date"].min(), metrics["storm_date"].max(),
                                       datetime.timedelta(hours=1)).astype("datetime64"), dtype=np.datetime64)
    records = []
    non_overlapping_rank = 1
    year_ranks: dict[int, tuple[int, int]] = {}
    for _, row in metrics.sort_values(by="mean", ascending=False).iterrows():
        start = row["storm_date"]
        end = start + datetime.timedelta(hours=duration + buffer)
        overlapping_year_rank, year_rank = year_ranks.get(start.year, (1, 1))
        record = {"storm_date": start.strftime("%Y-%m-%dT%H"), "mean": row["mean"], "min": row["min"],
                  "max": row["max"], "overlapping_overall_rank": 0, "year_rank": 0}
        start_np, end_np = np.datetime64(start), np.datetime64(end)
        if start_np in dates.compressed() and end_np in dates.compressed():
            dates[(dates >= start_np) & (dates < end_np)] = np.ma.masked
            record["non_overlapping_rank"] = non_overlapping_rank
            record["non_overlapping_year_rank"] = year_rank
            non_overlapping_rank += 1
            year_rank += 1
        else:
            record["non_overlapping_rank"] = -1
            record["non_overlapping_year_rank"] = -1
        year_ranks[start.year] = (overlapping_year_rank, year_rank)
        records.append(record)
    ranked = pd.DataFrame(records).drop(columns=["overlapping_overall_rank", "year_rank"])
    ranked = ranked[ranked["non_overlapping_rank"] > 0].rename(
        columns={"non_overlapping_year_rank": "annual_rank", "non_overlapping_rank": "por_rank"})
    ranked = ranked.sort_values(by="por_rank").reset_index(drop=True)
    return ranked.to_csv(index=False, lineterminator="\r\n").encode("utf-8")


@pytest.mark.parametrize("size", [0, 1, 2, 7, 16, 17, 64, 257, 5000])
@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.int64])
def test_pandas_sort_order_matches_pandas(size: int, ascending: bool, dtype: type) -> None:
    """The order equals pandas' quicksort order, ties and NaN values included."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(size * 7 + int(ascending))
    values = rng.integers(0, 12, size=size).astype(dtype)
    if dtype is np.float64 and size > 2:
        values = values / 4.0
        values[rng.choice(size, size=max(1, size // 10), replace=False)] = np.nan
    expected = pd.Series(values).sort_values(ascending=ascending, kind="quicksort").index.to_numpy()
    order = pandas_sort_order(values, ascending=ascending)
    assert order.dtype == np.intp
    assert np.array_equal(order, expected)


def test_pandas_sort_order_reverses_before_and_after_sorting() -> None:
    """Descending orders keep equal values in row order for short columns, and NaN values come last in row order."""
    assert pandas_sort_order(np.array([1.0, 3.0, 2.0]), ascending=False).tolist() == [1, 2, 0]
    assert pandas_sort_order(np.array([2.0, 2.0, 5.0, 2.0]), ascending=False).tolist() == [2, 0, 1, 3]
    assert pandas_sort_order(np.array([np.nan, 1.0, np.nan, 0.5])).tolist() == [3, 1, 0, 2]
    assert pandas_sort_order(np.array([np.nan, 1.0, np.nan, 0.5]), ascending=False).tolist() == [1, 3, 0, 2]
    assert pandas_sort_order(np.array([], dtype=np.float64)).tolist() == []


@pytest.mark.parametrize(("values", "ascending"), [
    (np.zeros((2, 2)), True), (np.array(["a", "b"]), True), (np.array([True, False]), True), (np.zeros(3), 1),
])
def test_pandas_sort_order_rejects_other_input(values: np.ndarray, ascending: object) -> None:
    """Only one-dimensional numeric columns and boolean directions are accepted."""
    with pytest.raises(ValueError):
        pandas_sort_order(values, ascending=ascending)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("count", [1, 2, 40, 110])
@pytest.mark.parametrize(("duration", "buffer"), [(72, 24), (6, 0), (48, 12)])
def test_rank_storms_reproduces_the_stormhub_ranking_file(tmp_path: Path, seed: int, count: int, duration: int,
                                                          buffer: int) -> None:
    """Ranking a shuffled statistics file writes the bytes that stormhub's ranking writes for it."""
    text = _stats_text(seed, count, "\r\n")
    stats = tmp_path / "storm-stats.csv"
    stats.write_bytes(text.encode("utf-8"))
    try:
        expected = _stormhub_ranking(text.encode("utf-8"), 1.0, duration, buffer)
    except ValueError:
        with pytest.raises(ValueError, match="nothing to rank"):
            rank_storms(read_stats_rows(stats), duration_h=duration, buffer_h=buffer, profile="stormhub")
        return
    written = write_ranked_storms(tmp_path / "ranked-storms.csv",
                                  rank_storms(read_stats_rows(stats), duration_h=duration, buffer_h=buffer, profile="stormhub"))
    assert written.read_bytes() == expected


def test_rank_storms_blocks_overlaps_and_never_ranks_the_latest_start() -> None:
    """Kept windows block their span, a window reaching the latest start is dropped, and annual ranks restart."""
    rows = _rows(["1980-12-20T00", "1980-12-22T00", "1980-12-24T00", "1981-01-05T00", "1980-12-26T00", "1981-01-08T00",
                  "1980-12-30T00"],
                 [3.0, 2.0, 1.5, 1.2, 0.9, 1.1, 1.4])
    ranked = rank_storms(rows, profile="stormhub")
    assert np.datetime_as_string(ranked.starts, unit="h").tolist() == ["1980-12-20T00", "1980-12-24T00",
                                                                        "1980-12-30T00"]
    assert ranked.por_rank.tolist() == [1, 2, 3]
    assert ranked.annual_rank.tolist() == [1, 2, 3]
    assert ranked.mean_in.tolist() == [3.0, 1.5, 1.4]
    across = rank_storms(_rows(["1980-12-30T00", "1981-01-10T00", "1981-02-01T00"], [2.0, 1.5, 1.0]), profile="stormhub")
    assert across.annual_rank.tolist() == [1, 1]
    assert rank_storms(_rows(["1980-01-01T00"], [4.0]), profile="stormhub").row_count == 0


def test_rank_storms_orders_equal_means_by_row_order() -> None:
    """Equal means keep the row order of a short table, so reordering the rows reorders the ranking."""
    starts, means = ["1980-01-01T00", "1980-03-01T00", "1980-05-01T00", "1980-07-01T00"], [2.0, 2.0, 2.0, 1.0]
    forward = rank_storms(_rows(starts, means), profile="stormhub")
    backward = rank_storms(_rows(starts[2::-1] + starts[3:], means), profile="stormhub")
    assert np.datetime_as_string(forward.starts, unit="h").tolist() == starts[:3]
    assert np.datetime_as_string(backward.starts, unit="h").tolist() == starts[2::-1]


@pytest.mark.parametrize(("keywords", "message"), [
    ({"threshold_in": float("nan")}, "threshold_in"), ({"threshold_in": "1"}, "threshold_in"),
    ({"duration_h": 0}, "duration_h"), ({"duration_h": 1.5}, "duration_h"), ({"buffer_h": -1}, "buffer_h"),
    ({"threshold_in": 5.0}, "nothing to rank"),
])
def test_rank_storms_rejects_invalid_arguments(keywords: dict[str, object], message: str) -> None:
    """Invalid thresholds, durations, and buffers, and a threshold that no row reaches, raise ValueError."""
    with pytest.raises(ValueError, match=message):
        rank_storms(_rows(["1980-01-01T00", "1980-02-01T00"], [2.0, 1.0]), **keywords)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="StatsRows"):
        rank_storms("rows")  # type: ignore[arg-type]


@pytest.mark.parametrize("terminator", ["\n", "\r\n"])
def test_read_stats_rows_reads_stormhub_files_in_file_order(tmp_path: Path, terminator: str) -> None:
    """Rows keep file order with LF or CRLF endings, and a header alone gives zero rows."""
    path = tmp_path / "storm-stats.csv"
    path.write_bytes(terminator.join([STATS_HEADER, "1979-02-03T00,1.48,4.26,9.74,-122.1,46.1",
                                      "1979-02-01T00,0.28,1.11,2.49,-122.2,46.1"]).encode("utf-8") + terminator.encode())
    rows = read_stats_rows(path)
    assert np.datetime_as_string(rows.starts, unit="h").tolist() == ["1979-02-03T00", "1979-02-01T00"]
    assert rows.mean_in.tolist() == [4.26, 1.11]
    assert rows.min_in.tolist() == [1.48, 0.28]
    assert rows.max_in.tolist() == [9.74, 2.49]
    path.write_bytes((STATS_HEADER + terminator).encode("utf-8"))
    assert read_stats_rows(path).row_count == 0


@pytest.mark.parametrize(("content", "message"), [
    (b"", "header"), (b"storm_date,mean,min,max,x,y\r\n", "header"), (STATS_HEADER.encode() + b"\n1979-02-03T00,1,2\n",
                                                                     "fields"),
    (STATS_HEADER.encode() + b"\n1979-02-03,1.0,2.0,3.0,0,0\n", "line 2"),
    (STATS_HEADER.encode() + b"\n1979-02-03T00,1.0,nan,3.0,0,0\n", "finite"),
    (STATS_HEADER.encode() + b"\n1979-02-03T00,1.0,two,3.0,0,0\n", "not a number"),
    (b"\xff\xfe" + STATS_HEADER.encode(), "UTF-8"),
])
def test_read_stats_rows_rejects_other_files(tmp_path: Path, content: bytes, message: str) -> None:
    """Other headers, field counts, dates, values, and encodings raise ValueError naming the problem."""
    path = tmp_path / "storm-stats.csv"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        read_stats_rows(path)
    with pytest.raises(FileNotFoundError):
        read_stats_rows(tmp_path / "missing.csv")


def test_write_ranked_storms_writes_the_stormhub_layout(tmp_path: Path) -> None:
    """Dates are hourly, values use the shortest round-trip text, ranks are integers, and lines end as asked."""
    ranked = RankedStorms(starts=_hours("2015-12-07T00", "2000-06-14T00"), mean_in=np.array([15.91, 1.0]),
                          min_in=np.array([6.38, 0.46]), max_in=np.array([25.37, 2.17]),
                          por_rank=np.array([1, 2], dtype=np.int64), annual_rank=np.array([1, 1], dtype=np.int64))
    path = write_ranked_storms(tmp_path / "out" / "ranked-storms.csv", ranked)
    assert path.read_bytes() == (f"{RANKED_STORMS_HEADER}\r\n2015-12-07T00,15.91,6.38,25.37,1,1\r\n"
                                 "2000-06-14T00,1.0,0.46,2.17,2,1\r\n").encode()
    assert write_ranked_storms(path, ranked, line_terminator="\n").read_bytes().count(b"\r") == 0
    with pytest.raises(ValueError, match="line_terminator"):
        write_ranked_storms(path, ranked, line_terminator="\r")
    with pytest.raises(ValueError, match="RankedStorms"):
        write_ranked_storms(path, "ranked")  # type: ignore[arg-type]


def test_run_storm_ranking_reports_the_run(tmp_path: Path) -> None:
    """The report counts the rows read, at the threshold, and ranked, and the file equals the written ranking."""
    stats = tmp_path / "storm-stats.csv"
    stats.write_bytes(_stats_text(3, 40, "\r\n").encode("utf-8"))
    report = run_storm_ranking(stats, tmp_path / "ranked-storms.csv", duration_h=48, buffer_h=12)
    assert isinstance(report, StormRankingReport)
    rows = read_stats_rows(stats)
    ranked = rank_storms(rows, duration_h=48, buffer_h=12)
    assert (report.rows_read, report.rows_at_threshold, report.rows_ranked) == (
        40, int(np.count_nonzero(rows.mean_in >= 1.0)), ranked.row_count)
    assert report.output.read_bytes() == write_ranked_storms(tmp_path / "again.csv", ranked).read_bytes()
    assert report.elapsed_seconds >= 0.0 and report.peak_rss_bytes > 0
    with pytest.raises(ValueError, match="line_terminator"):
        run_storm_ranking(stats, tmp_path / "never.csv", line_terminator="")
    assert not (tmp_path / "never.csv").exists()


@pytest.mark.parametrize("build", [
    lambda: StatsRows(_hours("1980-01-01T00"), np.array([1.0, 2.0]), np.array([1.0]), np.array([1.0])),
    lambda: StatsRows(_hours("1980-01-01T00"), np.array([np.inf]), np.array([1.0]), np.array([1.0])),
    lambda: StatsRows(np.array(["1980-01-01T00:30"], dtype="datetime64[s]"), np.ones(1), np.ones(1), np.ones(1)),
    lambda: StatsRows(np.array(["1980-01-01T00"], dtype="datetime64[h]"), np.ones(1), np.ones(1), np.ones(1)),
    lambda: RankedStorms(_hours("1980-01-01T00"), np.ones(1), np.ones(1), np.ones(1), np.array([2], dtype=np.int64),
                         np.array([1], dtype=np.int64)),
    lambda: RankedStorms(_hours("1980-01-01T00", "1980-02-01T00"), np.ones(2), np.ones(2), np.ones(2),
                         np.array([1, 2], dtype=np.int64), np.array([1, 1], dtype=np.int64)),
])
def test_rows_and_rankings_validate_their_fields(build: object) -> None:
    """Mismatched lengths, values that are not finite, starts that are not whole hours, and wrong ranks raise."""
    with pytest.raises(ValueError):
        build()  # type: ignore[operator]


def test_strict_profile_keeps_last_candidate_and_breaks_ties_by_date():
    """Strict temporal selection covers the final window and is independent of input order."""
    rows = _rows(["1980-01-10T00", "1980-01-01T00", "1980-01-05T00"], [4., 2., 2.])
    ranked = rank_storms(rows, profile="strict")
    assert ranked.starts.tolist() == _hours("1980-01-10T00", "1980-01-01T00", "1980-01-05T00").tolist()
    single = rank_storms(_rows(["1980-01-01T00"], [4.]), profile="strict")
    assert single.row_count == 1
