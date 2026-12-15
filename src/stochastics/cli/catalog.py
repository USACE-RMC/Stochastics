"""The ``catalog``, ``quality`` and ``catalog-temperature`` subcommands of ``stochastics gridded``.

- ``catalog`` writes the catalog blob ``<name>.catalog`` of the storms of por_rank 1 through
  ``--top`` in a storm ranking. Each storm's block is extracted from cached chunks through the
  scan geometry's 4-km sampling map and its source metadata comes from the storm statistics
  table. Before it extracts anything, the command checks the selection, in which no window
  start may repeat; the statistics rows, whose means must equal the ranking's means for the
  same starts; the sampling map; the cache; that the directories of the blob and of its flag
  report exist or can be created and accept a new file, and that neither file exists as a
  read-only file or one that another program holds open against writing; and the free disk
  space. It extracts each storm once into temporary disk staging, then streams the staged blocks
  into the final blob. Memory holds a few storms, and it records the SHA-256 of the ranking
  file's bytes as the selection read them. No check can foresee a program that opens the
  destination later, or one that permits writing but not the rename: when the written blob
  cannot be renamed into place, the complete ``<name>.catalog.<token>.partial`` file is kept and the
  error names it. Beside the blob it writes ``<name>.catalog-flags.csv``, a report of the block
  values of at least ``--flag-threshold`` inches, which leaves the blob's bytes unchanged; when
  the report still cannot be written after the blob is complete, the command prints one warning
  line that gives the ``quality`` command that writes it, and succeeds. It needs ``pyproj``, from
  the ``catalogs`` extra. The blob records ``stochastics-forcing`` as its generator, the
  generator name of the catalog blob contract.

  ``--forced-dates`` names storms by date. In the default mode, ``--forced-mode enter``, every
  forced storm enters the catalog whether or not it ranks and the storms of the ranking fill the
  other places of ``--top`` in por_rank order, skipping a ranked storm that starts fewer than
  ``--duration`` plus ``--rank-buffer`` hours from a forced one, the span the ranking itself blocks. A forced date is an exact window start, or a window
  ``<first>/<last>`` in which the statistics row with the largest mean (the earliest on a tie)
  gives the start; the storm is extracted from its statistics row exactly as a ranked storm is.
  ``--forced-mode replace-candidates`` instead ranks only the statistics rows the forced dates
  admit, with ``--rank-threshold`` and ``--rank-buffer`` as the ``rank`` command does, and keeps
  por_rank 1 through ``--top``, as storm-cloud's ``specific_dates`` does, so a forced date can be
  left out; it reads no ranking table. Beside the blob the command then writes
  ``<name>.catalog-forced.json`` (``stochastics.forcing.forced-storms`` 1.0), which flags each
  storm as forced or not and as one that would have ranked (a forced storm at, or fewer than the
  separation from, the start of a storm of por_rank 1 through ``--top``, which it displaces); the
  blob's format is unchanged. With ``--forced-arrival-rate statistical``, the default, a catalog with forced storms
  that would not have ranked declares the arrival rate of the other storms as a
  ``user_specified`` rate, so rate statistics leave those forced storms out; ``record-count``
  keeps the rate of every storm. A catalog built without forced dates is written exactly as
  before. With ``--temperature-days`` the command also stores each storm's daily-mean temperature
  block (as ``catalog-temperature`` computes it) and writes a version 2.0 blob; without it the blob
  is 1.2, unchanged. ``--temperature-gap-fill hour-day-cell`` fills each cell-day the archive leaves
  without a value (``stochastics.gridded.temperature.fill_daily_gaps``), as a co-catalog a model
  binds needs, and the blob records the rule; without it the blocks are as found. ``--codec`` names the codec of the storm blocks (``BLOB_CODECS``): ``float32``,
  the default, writes the 1.2 or 2.0 blob byte for byte as before, and ``zstd-f32`` or ``zstd-u16``
  writes the version 3.0 blob that ``recode_blob`` would make of it, with the same fingerprints,
  without writing the float32 blob first. ``zstd-f32`` is the codec for AORC catalogs, whose depths
  ``zstd-u16`` refuses.
- Each command's ``--report`` names the files it read and wrote by file name, with their fingerprints, never by the path it
  was given, so a report reads the same wherever the files sit and carries no machine path.
- ``quality`` reads an existing catalog blob one storm block at a time, checks its content
  fingerprint, and writes the same report of the block values of at least ``--flag-threshold``
  inches, without changing the blob. The report's location is checked before the blob is read.

- ``catalog-temperature`` rewrites an existing catalog blob as version 2.0 with each storm's daily-mean
  AORC 2-m temperature block (``stochastics.gridded.temperature``): its real calendar days from the event
  window start, the storm date minus ``--antecedent-hours``, through up to ``--days`` days, sampled through the
  storms' 4-km sampling map. It checks the footprints, the geometry and the temperature chunk plan before
  extracting, stages the blocks on disk, copies the precipitation with ``add_blob_temperature`` and then checks
  that every precipitation byte equals the source's (``check_precipitation_identical``). It appends its
  processing times to ``timings.csv`` beside the blob (or ``--timings``).

``stochastics.cli.gridded`` assembles the command and describes its exit statuses and failure
lines.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import math
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TextIO

import numpy as np

from stochastics._version import __version__
from stochastics.gridded._files import check_writable, existing_ancestor, same_path
from stochastics.gridded.assemble import forced_storms_path
from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
from stochastics.gridded.mirror.ranking import DEFAULT_RANKING_PROFILE, RANKING_PROFILES
from stochastics.gridded.products import _RANKED_STORMS_HEADER, _STORM_STATS_HEADER, _parse_rows, _read_rows
from stochastics.gridded.scan import _PeakMemory, numeric_environment, parse_hour, uncached_objects
from stochastics.gridded.scan_geometry import geometry_name, read_geometry
from stochastics.catalog.blob import BLOB_CODECS
from stochastics.cli._common import (
    DEFAULT_FLAG_THRESHOLD_IN,
    PROGRAM,
    PROGRESS_SECONDS,
    flag_threshold,
    mirror_environment,
    warn,
    write_report,
)

__all__ = ["register"]

# Stable file-format identifier (contracts Section 0.1).
_BLOB_GENERATOR = "stochastics-forcing"
"""Generator name that the ``catalog`` command records in a blob's provenance."""

_CATALOG_SUFFIX = ".catalog"
_HEADER_BYTES_PER_STORM = 512
"""Bound on the header JSON bytes of one storm, used to check the free disk space before a blob is written."""
_HEADER_BYTES_BASE = 1 << 16
"""Bound on the header JSON bytes that do not belong to a storm."""


def _catalog_target(text: str) -> Path:
    """Return the blob path of the catalog command, or raise ValueError unless it names a ``<name>.catalog`` file."""
    target = Path(text)
    if not target.name.endswith(_CATALOG_SUFFIX) or target.name == _CATALOG_SUFFIX:
        raise ValueError(f"A catalog blob file must be named <name>{_CATALOG_SUFFIX}; got {text!r}.")
    if target.is_dir():
        raise ValueError(f"{target} is a directory; a catalog blob is a file.")
    return target


class _RankedStorm(NamedTuple):
    """A storm of a storm ranking: its por_rank, window start, mean as written, and line number in the file."""

    rank: int
    start: np.datetime64
    mean: str
    line: int


def _ranking(source: Path, data: bytes, top: int) -> tuple[list[_RankedStorm], list[_RankedStorm]]:
    """Return every storm of a storm ranking read from the file's bytes, and its storms of por_rank 1 through ``top``.

    A por_rank that is not a positive integer, a repeated por_rank or window start, and a ranking
    without one of the por_ranks 1 through ``top`` are refused.
    """
    rows = _parse_rows(source, data, _RANKED_STORMS_HEADER)
    by_rank: dict[int, _RankedStorm] = {}
    lines: dict[np.datetime64, int] = {}
    for number, row in rows:
        where = f"{source} line {number}"
        text = row[4]
        if not (text.isascii() and text.isdigit()) or int(text) < 1:
            raise ValueError(f"{where}: por_rank {text!r} is not a positive integer.")
        rank = int(text)
        if rank in by_rank:
            raise ValueError(f"{where} repeats por_rank {rank}.")
        try:
            start = parse_hour(row[0])
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from None
        if start in lines:
            raise ValueError(f"{where} repeats the window start {row[0]} of line {lines[start]}.")
        lines[start] = number
        by_rank[rank] = _RankedStorm(rank, start, row[1], number)
    if len(by_rank) < top:
        raise ValueError(f"{source} ranks {len(by_rank):,} storms, fewer than the {top:,} that --top selects.")
    absent = [rank for rank in range(1, top + 1) if rank not in by_rank]
    if absent:
        raise ValueError(f"{source} has no storm of por_rank {absent[0]}, so it cannot supply por_rank 1 through {top}.")
    return list(by_rank.values()), [by_rank[rank] for rank in range(1, top + 1)]


def _mean(text: str, where: str) -> float:
    """Return a mean as a statistics or ranking table writes it, as the finite binary64 value the catalog reads."""
    try:
        value = float(text.strip())
    except ValueError:
        raise ValueError(f"{where}: the mean {text!r} is not a number.") from None
    if not math.isfinite(value):
        raise ValueError(f"{where}: the mean {text!r} is not finite.")
    return value


def _statistics_rows(path: str, ranking: Sequence[_RankedStorm], selected: Sequence[_RankedStorm],
                     ranking_source: Path) -> dict[np.datetime64, dict[str, str]]:
    """Return the statistics row of every ranked window start that the table holds, checked against the ranking.

    A ranked start with two rows, a row whose mean differs from the ranking's mean for the same
    start, and a selected start without a row are refused.
    """
    source, rows = _read_rows(path, _STORM_STATS_HEADER)
    ranked = {storm.start: storm for storm in ranking}
    found: dict[np.datetime64, tuple[int, dict[str, str]]] = {}
    for number, row in rows:
        try:
            start = parse_hour(row[0])
        except ValueError as error:
            raise ValueError(f"{source} line {number}: {error}") from None
        storm = ranked.get(start)
        if storm is None:
            continue
        if start in found:
            raise ValueError(f"{source} holds two rows for the window start {row[0]}, at lines {found[start][0]} and "
                             f"{number}.")
        if _mean(row[2], f"{source} line {number}") != _mean(storm.mean, f"{ranking_source} line {storm.line}"):
            raise ValueError(f"{source} line {number} gives the window start {row[0]} the mean {row[2]}, but "
                             f"{ranking_source} line {storm.line} ranks it at por_rank {storm.rank} with the mean "
                             f"{storm.mean}.")
        found[start] = (number, dict(zip(_STORM_STATS_HEADER, row)))
    for storm in selected:
        if storm.start not in found:
            hour = np.datetime_as_string(storm.start, unit="h")
            raise ValueError(f"{source} has no row for {hour}, the window start of por_rank {storm.rank}.")
    return {start: row for start, (_, row) in found.items()}


class _ForcedPlan(NamedTuple):
    """The storms a forced-date catalog selects, their statistics rows, and how to describe and record them."""

    selection: list[tuple[int, np.datetime64]]
    rows: dict[np.datetime64, dict[str, str]]
    selection_text: str
    selected_line: str
    forced: dict[np.datetime64, tuple[bool, str | None, bool]]
    mode: str
    dates: tuple[str, ...]


def _statistics_table(path: str) -> tuple[Path, bytes, list[tuple[int, np.datetime64, dict[str, str]]]]:
    """Return every row of a storm statistics table with its line number, parsed window start, and fields."""
    source = Path(path)
    data = source.read_bytes()
    parsed: list[tuple[int, np.datetime64, dict[str, str]]] = []
    for number, row in _parse_rows(source, data, _STORM_STATS_HEADER):
        try:
            start = parse_hour(row[0])
        except ValueError as error:
            raise ValueError(f"{source} line {number}: {error}") from None
        parsed.append((number, start, dict(zip(_STORM_STATS_HEADER, row))))
    return source, data, parsed


def _forced_plan(arguments: argparse.Namespace, top: int, duration: int) -> _ForcedPlan:
    """Select the storms of a catalog built with forced dates, in either forced-date mode."""
    from stochastics.gridded.assemble import forced_candidate_mask, parse_forced_dates, select_forced_storms

    dates = parse_forced_dates(arguments.forced_dates)
    texts = tuple(date.text for date in dates)
    mode = arguments.forced_mode or "enter"
    stats_source, stats_bytes, table = _statistics_table(arguments.storm_stats)
    starts = np.array([start for _, start, _ in table], dtype="datetime64[s]")
    means = np.array([_mean(row["mean"], f"{stats_source} line {number}") for number, _, row in table])
    record_name = forced_storms_path(arguments.out).name
    if mode == "replace-candidates":
        from stochastics.gridded.mirror.ranking import StatsRows, rank_storms

        if arguments.ranked_storms is not None:
            raise ValueError("--forced-mode replace-candidates ranks the forced windows itself; leave out "
                             "--ranked-storms.")
        admitted = np.flatnonzero(forced_candidate_mask(dates, starts))
        values = {name: np.array([_mean(table[index][2][name], f"{stats_source} line {table[index][0]}")
                                  for index in admitted.tolist()]) for name in ("mean", "min", "max")}
        ranked = rank_storms(StatsRows(starts[admitted], values["mean"], values["min"], values["max"]),
                             threshold_in=arguments.rank_threshold, duration_h=duration, buffer_h=arguments.rank_buffer,
                             profile=arguments.profile)
        keep = ranked.por_rank <= top
        if not keep.any():
            # The stormhub profile never ranks the latest start, so one exact date ranks nothing under it.
            latest = ("the stormhub profile never ranks the latest admitted start, and "
                      if arguments.profile == "stormhub" else "")
            raise ValueError(f"replace-candidates ranked none of the {admitted.size} statistics rows that "
                             f"{len(dates)} forced dates admit: {latest}the ranking drops windows below the rank "
                             "threshold; force a window of starts, more dates, or use --forced-mode enter.")
        selection = sorted(((int(rank), start) for rank, start in zip(ranked.por_rank[keep].tolist(),
                                                                       ranked.starts[keep])),
                           key=lambda item: (item[1], item[0]))
        rows: dict[np.datetime64, dict[str, str]] = {}
        forced: dict[np.datetime64, tuple[bool, str | None, bool]] = {}
        for _, start in selection:
            matches = [row for _, row_start, row in table if row_start == start]
            if len(matches) != 1:
                raise ValueError(f"{stats_source} holds {len(matches)} rows for {np.datetime_as_string(start, unit='h')}, "
                                 "a selected window start.")
            rows[start] = matches[0]
            admitting = next(date.text for date in dates if date.first_start <= start <= date.last_start)
            forced[start] = (False, admitting, True)
        digest = hashlib.sha256(stats_bytes).hexdigest()
        text = (f"the top {len(selection)} storms by por_rank of a ranking (threshold {arguments.rank_threshold!r} in, "
                f"buffer {arguments.rank_buffer} h) of the {admitted.size} rows of the storm statistics table "
                f"{stats_source.name} (SHA-256 {digest}) that {len(dates)} forced dates admit (replace-candidates; "
                f"recorded in {record_name})")
        line = (f"Ranked the {admitted.size:,} statistics rows that {len(dates):,} forced dates admit and selected the "
                f"top {len(selection):,} storms")
        return _ForcedPlan(selection, rows, text, line, forced, mode, texts)
    if arguments.ranked_storms is None:
        raise ValueError("--ranked-storms is required unless --forced-mode is replace-candidates.")
    ranking_path = Path(arguments.ranked_storms)
    ranking_bytes = ranking_path.read_bytes()
    ranking, _ = _ranking(ranking_path, ranking_bytes, 0)
    chosen = select_forced_storms(dates, starts, means, np.array([storm.start for storm in ranking], dtype="datetime64[s]"),
                                  np.array([storm.rank for storm in ranking], dtype=np.int64), top=top,
                                  separation_hours=duration + arguments.rank_buffer)
    if not chosen.statistical.any() and (arguments.forced_arrival_rate or "statistical") == "statistical":
        raise ValueError("Every storm is forced and none would have ranked, so the statistical arrival rate is zero; "
                         "use --forced-arrival-rate record-count or force fewer dates than --top.")
    by_start = {storm.start: storm for storm in ranking}
    ranked_selected = [by_start[start] for start in chosen.starts if start in by_start]
    rows = _statistics_rows(arguments.storm_stats, ranking, ranked_selected, ranking_path)
    table_rows = {start: row for _, start, row in table}
    forced = {}
    for start, flag, text, would in zip(chosen.starts, chosen.forced.tolist(), chosen.forced_dates,
                                        chosen.would_have_ranked.tolist()):
        rows.setdefault(start, table_rows[start])
        forced[start] = (flag, text, would)
    selection = sorted(((int(rank), start) for rank, start in zip(chosen.source_ranks.tolist(), chosen.starts)),
                       key=lambda item: (item[1], item[0]))
    digest = hashlib.sha256(ranking_bytes).hexdigest()
    text = (f"{len(dates)} forced storms ({', '.join(texts)}) and the storms by por_rank of the storm ranking "
            f"{ranking_path.name} (SHA-256 {digest}) that fill {top} storms (forced storms are recorded in "
            f"{record_name})")
    line = f"Selected {len(dates):,} forced storms and {top - len(dates):,} storms of {ranking_path.name}"
    return _ForcedPlan(selection, rows, text, line, forced, mode, texts)


def _forced_arrival_rate(plan: _ForcedPlan, selection: Sequence[tuple[int, np.datetime64]], entries: Sequence[Any],
                         rule: str | None) -> tuple[float | None, str]:
    """Return the arrival rate and its source that a forced-date catalog declares.

    A catalog whose every storm counts in rate statistics, and one built with the ``record-count`` rule or in
    ``replace-candidates`` mode, keeps the record-count rate. Otherwise the rate is the exposure sum of the storms that
    count, declared as ``user_specified`` because it is not the storm count over the record.
    """
    from stochastics.gridded.assemble import statistical_arrival_rate

    counted = [entry for (_, start), entry in zip(selection, entries)
               if not plan.forced[start][0] or plan.forced[start][2]]
    if plan.mode == "replace-candidates" or (rule or "statistical") == "record-count" or len(counted) == len(entries):
        return None, "record_count"
    return statistical_arrival_rate(counted, None), "user_specified"


def _write_forced_record(path: Path, plan: _ForcedPlan, header: Any, top: int, separation: int,
                         rule: str) -> dict[str, Any]:
    """Write the forced-storms record of a written blob and return its report summary."""
    from stochastics.gridded.assemble import (
        ForcedStorm,
        ForcedStormsRecord,
        statistical_arrival_rate,
        write_forced_storms,
    )

    storms = []
    for storm in header.storms:
        flag, text, would = plan.forced[np.datetime64(storm.storm_date, "s")]
        storms.append(ForcedStorm(storm.storm_date, storm.source_rank, flag, text, would))
    record = ForcedStormsRecord(header.content_fingerprint, plan.mode, plan.dates, top, separation,
                                "record-count" if plan.mode == "replace-candidates" else rule, 0.0, tuple(storms))
    record = dataclasses.replace(record, statistical_arrival_rate=statistical_arrival_rate(header.storms, record))
    write_forced_storms(path, record)
    return {"path": str(path), "mode": record.mode, "forced_dates": list(record.forced_dates),
            "forced": sum(storm.forced for storm in storms),
            "forced_would_have_ranked": sum(storm.forced and storm.would_have_ranked for storm in storms),
            "arrival_rate_rule": record.arrival_rate_rule,
            "statistical_arrival_rate": record.statistical_arrival_rate}


def _forced_line(summary: Mapping[str, Any]) -> str:
    """Return the printed line of a forced-date catalog's record."""
    return (f"Forced dates ({summary['mode']}): {summary['forced']:,} forced storms, {summary['forced_would_have_ranked']:,} "
            f"of which would have ranked; statistical arrival rate {summary['statistical_arrival_rate']!r} per year "
            f"({summary['arrival_rate_rule']} rule); wrote {summary['path']}.")


def _free_bytes(target: Path) -> int:
    """Return the free bytes of the volume that will hold a file, found through its nearest existing directory."""
    return int(shutil.disk_usage(existing_ancestor(target.parent)).free)


def _check_writable(target: Path, kind: str = "blob") -> None:
    """Refuse an output path as ``stochastics.gridded._files.check_writable`` does, naming the output ``kind``.

    The probe file and directory are removed whether or not the check passes, and their names, 8 random hexadecimal
    digits and ``.probe``, are shorter than any partial blob's name. The check cannot foresee a program that opens the
    destination after it, or one that permits writing but not the rename that replaces the file.
    """
    check_writable(target, kind)


def _catalog_flags_summary(path: Path, flags: Sequence[Any], threshold: float, written: bool = True) -> dict[str, Any]:
    """Return the report summary of a catalog's hourly flags: the report path, counts, and the largest flagged value."""
    largest = max(flags, key=lambda flag: flag.max_in, default=None)
    return {
        "path": str(path), "written": written, "threshold_in": threshold,
        "flagged_values": sum(flag.flagged_cells for flag in flags),
        "flagged_steps": len(flags), "flagged_storms": len({flag.storm_index for flag in flags}),
        "max_in": None if largest is None else largest.max_in,
        "max_storm_date": None if largest is None else largest.storm_date.isoformat(timespec="seconds"),
        "max_stamp": None if largest is None else largest.stamp.isoformat(timespec="seconds"),
    }


def _catalog_flags_line(summary: Mapping[str, Any]) -> str:
    """Return the printed line of a catalog's hourly flag summary."""
    largest = ("" if summary["max_in"] is None else
               f", the largest {summary['max_in']:.2f} in at {summary['max_stamp']} in the storm of "
               f"{summary['max_storm_date']}")
    outcome = f"wrote {summary['path']}" if summary["written"] else f"the report {summary['path']} was not written"
    return (f"Hourly values of at least {summary['threshold_in']:g} in: {summary['flagged_values']:,} in "
            f"{summary['flagged_steps']:,} steps of {summary['flagged_storms']:,} storms{largest}; {outcome}.")


def _flags_target(requested: str | None, product: Path, default: Path) -> Path:
    """Return the path of a flag report, refusing a path that names its product, in any letter case on Windows."""
    target = default if requested is None else Path(requested)
    if same_path(target, product):
        raise ValueError(f"The flag report {target} would replace {product}; choose another path.")
    return target


def _storm_progress(out: TextIO, verb: str, total: int) -> Callable[[int], None]:
    """Return a callback that prints how many of ``total`` storms are done, every 10 s and after the last storm."""
    started = time.perf_counter()
    last = [started]

    def progress(done: int) -> None:
        now = time.perf_counter()
        if done == total or now - last[0] >= PROGRESS_SECONDS:
            last[0] = now
            print(f"{verb} {done:,} of {total:,} storms ({now - started:.0f} s).", file=out, flush=True)

    return progress


def _catalog_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Extract the top-ranked storms of a storm ranking from cached chunks and write their catalog blob."""
    from stochastics.gridded.assemble import (  # source cells need pyproj from the catalogs extra
        combine_observed,
        covering_grid,
        stormhub_source_fields,
    )
    from stochastics.gridded.mirror.extract import (  # loaded only by the commands that extract
        SAMPLING_MAP_SUFFIX,
        SHG_CELL_SIZE,
        StormExtractor,
        read_sampling_map,
    )
    from stochastics.gridded.quality import (
        _threshold,
        catalog_flags_path,
        storm_flags,
        write_catalog_flags,
    )
    from stochastics.catalog.blob import (
        BlobProvenance,
        BlobStorm,
        TemperatureLayout,
        write_blob_stream,
    )

    started = time.perf_counter()
    target = _catalog_target(arguments.out)
    top, duration, workers, record_years = arguments.top, arguments.duration, arguments.workers, arguments.record_years
    for option, value in (("--top", top), ("--duration", duration), ("--workers", workers)):
        if value < 1:
            raise ValueError(f"{option} must be at least 1; got {value}.")
    if not (math.isfinite(record_years) and record_years > 0.0):
        raise ValueError(f"--record-years must be a finite positive number of years; got {record_years!r}.")
    threshold = _threshold(arguments.flag_threshold)
    flags_target = _flags_target(arguments.flags_out, target, catalog_flags_path(target))
    flags: list[Any] = []
    with _PeakMemory() as memory:
        geometry = read_geometry(arguments.geometry)
        map_path = (Path(arguments.sampling_map) if arguments.sampling_map is not None
                    else Path(arguments.geometry).parent / f"{geometry_name(arguments.geometry)}{SAMPLING_MAP_SUFFIX}")
        sampling_map = read_sampling_map(map_path)
        if sampling_map.geometry_fingerprint != geometry.fingerprint:
            raise ValueError(f"The sampling map {map_path} was built for the scan geometry with fingerprint "
                             f"{sampling_map.geometry_fingerprint}, but {arguments.geometry} has fingerprint "
                             f"{geometry.fingerprint}.")
        plan: _ForcedPlan | None = None
        if arguments.forced_dates is None:
            if (arguments.forced_mode, arguments.forced_arrival_rate) != (None, None):
                raise ValueError("--forced-mode and --forced-arrival-rate need --forced-dates.")
            if arguments.ranked_storms is None:
                raise ValueError("--ranked-storms is required unless --forced-mode is replace-candidates.")
            ranking_path = Path(arguments.ranked_storms)
            ranking_bytes = ranking_path.read_bytes()
            ranking_digest = hashlib.sha256(ranking_bytes).hexdigest()
            ranking, ranked = _ranking(ranking_path, ranking_bytes, top)
            rows = _statistics_rows(arguments.storm_stats, ranking, ranked, ranking_path)
            selection = sorted(((storm.rank, storm.start) for storm in ranked), key=lambda item: (item[1], item[0]))
            selection_text = (f"the top {top} storms by por_rank of the storm ranking {ranking_path.name} "
                              f"(SHA-256 {ranking_digest})")
            selected_line = f"Selected the top {top:,} storms of {ranking_path.name}"
        else:
            if arguments.forced_mode == "replace-candidates" and arguments.forced_arrival_rate is not None:
                raise ValueError("--forced-arrival-rate applies to --forced-mode enter; replace-candidates keeps the "
                                 "record-count rate of a ranked catalog.")
            if arguments.rank_buffer < 0:
                raise ValueError(f"--rank-buffer must not be negative; got {arguments.rank_buffer}.")
            plan = _forced_plan(arguments, top, duration)
            selection, rows = plan.selection, plan.rows
            selection_text, selected_line = plan.selection_text, plan.selected_line
            top = len(selection)
            forced_target = forced_storms_path(target)
            for other in (flags_target, target):
                if same_path(forced_target, other):
                    raise ValueError(f"The forced-storms record {forced_target} would replace {other}; choose another "
                                     "path for the blob or the flag report.")
        grid, footprints = covering_grid([sampling_map.extent] * top, SHG_CELL_SIZE)
        fields = [stormhub_source_fields(rows[start], grid) for _, start in selection]
        for (rank, start), field in zip(selection, fields):
            if np.datetime64(field.storm_date, "s") != start:
                raise ValueError(f"The statistics row of por_rank {rank} dates the storm {field.storm_date}, not {start}.")
        cache = ChunkCache(arguments.cache_dir, read_roots=arguments.read_cache_dir)
        first, last = selection[0][1], selection[-1][1]
        extractor = StormExtractor(cache, sampling_map, duration_hours=duration, workers=workers)
        uncached = uncached_objects(cache, extractor.required_chunks(start for _, start in selection))
        if uncached:
            raise ValueError(f"{uncached:,} chunk objects that the windows from {first} through {last} read are neither "
                             f"cached nor recorded absent; fetch them first with the {PROGRAM} fetch command.")
        warm, warm_days = None, []
        if arguments.temperature_days is not None:
            from stochastics.gridded.temperature import DailyTemperatureExtractor

            warm = DailyTemperatureExtractor(cache, sampling_map, days=arguments.temperature_days,
                                             antecedent_hours=arguments.temperature_antecedent_hours, workers=workers,
                                             gap_fill=arguments.temperature_gap_fill)
            warm_days = [warm.window(start)[1] for _, start in selection]
            uncached = uncached_objects(cache, warm.required_chunks(start for _, start in selection))
            if uncached:
                raise ValueError(f"{uncached:,} temperature chunk objects that the temperature windows read are neither "
                                 f"cached nor recorded absent; fetch them first with the {PROGRAM} fetch command.")
        elif arguments.temperature_antecedent_hours:
            raise ValueError("--temperature-antecedent-hours needs --temperature-days.")
        elif arguments.temperature_gap_fill is not None:
            raise ValueError("--temperature-gap-fill needs --temperature-days.")
        if arguments.codec != "float32":
            from stochastics.catalog.blob import _zstd

            _zstd()  # refuse a compressed codec without zstandard before any storm is extracted
        _check_writable(target)
        _check_writable(flags_target, "flag report")
        if plan is not None:
            _check_writable(forced_target, "forced-storms record")
        needed = (top * (8 * duration * sampling_map.rows * sampling_map.columns + _HEADER_BYTES_PER_STORM)
                  + 8 * grid.rows * grid.columns + _HEADER_BYTES_BASE
                  + sum(8 * days * sampling_map.rows * sampling_map.columns for days in warm_days))
        free = _free_bytes(target)
        if free < needed:
            raise OSError(f"The volume that holds {target} has {free / 1e9:.1f} GB free, but a blob of {top:,} storms "
                          f"of up to {duration} steps and its staging file need up to {needed / 1e9:.1f} GB.")
        print(f"{selected_line}; the cache holds every chunk their windows read. "
              f"Sizing the storms with {workers} extraction threads.", file=out, flush=True)

        target.parent.mkdir(parents=True, exist_ok=True)
        with extractor, tempfile.TemporaryFile(dir=target.parent) as staged, contextlib.ExitStack() as stack:
            warm_staged = None if warm is None else stack.enter_context(tempfile.TemporaryFile(dir=target.parent))
            if warm is not None:
                stack.enter_context(warm)
            sizing_started = time.perf_counter()
            sized = _storm_progress(out, "Sized", top)
            steps: list[int] = []
            data_valid = np.zeros(grid.shape, dtype=bool)
            for index, ((_, start), footprint) in enumerate(zip(selection, footprints)):
                storm = extractor.extract(start)
                if arguments.profile == "strict" and (storm.steps != duration or storm.missing_observed_values):
                    raise ValueError(f"strict coverage rejects storm {start}: {storm.steps}/{duration} steps and "
                                     f"{storm.missing_observed_values} missing observations in supported cells.")
                staged.write(memoryview(storm.depths).cast("B"))
                if warm is not None and warm_staged is not None:
                    daily = warm.extract(start)
                    warm_staged.write(memoryview(np.ascontiguousarray(daily.kelvin, dtype="<f4")).cast("B"))
                steps.append(storm.steps)
                data_valid |= combine_observed(grid, [footprint], [storm.observed])
                sized(index + 1)
            sizing_seconds = time.perf_counter() - sizing_started
            inputs = extractor.input_entries()
            entries: list[BlobStorm] = []
            offset = 0
            for (rank, _), (row, column), field, count in zip(selection, footprints, fields, steps):
                entry = BlobStorm(field.storm_date, 1.0, record_years, field.source_basin_average_depth, field.source_row,
                                  field.source_column, row, column, count, sampling_map.rows, sampling_map.columns, offset,
                                  rank)
                entries.append(entry)
                offset += entry.block_bytes
            provenance = BlobProvenance(
                selection=selection_text + ("; profile=strict" if arguments.profile == "strict" else ""),
                decode="store-declared", resample="stormhub-nearest", inputs_fingerprint=inputs_fingerprint(inputs),
                geometry_fingerprint=geometry.fingerprint, generator=_BLOB_GENERATOR, generator_version=__version__)

            arrival_rate, arrival_rate_source = None, "record_count"
            if plan is not None:
                arrival_rate, arrival_rate_source = _forced_arrival_rate(plan, selection, entries,
                                                                         arguments.forced_arrival_rate)

            writing_started = time.perf_counter()
            wrote = _storm_progress(out, "Wrote", top)

            def blocks() -> Iterator[np.ndarray]:
                """Read each staged storm once; source chunks are not extracted a second time."""
                staged.flush()
                staged.seek(0)
                for index, entry in enumerate(entries):
                    data = staged.read(entry.block_bytes)
                    if len(data) != entry.block_bytes:
                        raise RuntimeError("The staged storm payload is truncated.")
                    block = np.frombuffer(data, dtype="<f4").reshape(entry.shape)
                    flags.extend(storm_flags(index, entry, grid, block, threshold))
                    yield block
                    wrote(index + 1)

            temperature_options: dict[str, Any] = {}
            if warm is not None and warm_staged is not None:

                def warm_blocks() -> Iterator[np.ndarray]:
                    """Read each staged temperature block once, in catalog order."""
                    warm_staged.flush()
                    warm_staged.seek(0)
                    for days in warm_days:
                        size = 4 * days * sampling_map.rows * sampling_map.columns
                        data = warm_staged.read(size)
                        if len(data) != size:
                            raise RuntimeError("The staged temperature payload is truncated.")
                        yield np.frombuffer(data, dtype="<f4").reshape(days, sampling_map.rows, sampling_map.columns)

                temperature_options = {
                    "temperature": TemperatureLayout(warm.antecedent_hours, warm.days, warm_days,
                                                     inputs_fingerprint=inputs_fingerprint(warm.input_entries()),
                                                     gap_fill=arguments.temperature_gap_fill),
                    "temperature_blocks": warm_blocks()}
            header = write_blob_stream(target, grid, entries, blocks(), record_years, provenance=provenance,
                                       duration_hours=float(duration), data_valid=data_valid,
                                       arrival_rate=arrival_rate, arrival_rate_source=arrival_rate_source,
                                       codec=arguments.codec, **temperature_options)
        forced_summary = None if plan is None else _write_forced_record(
            forced_target, plan, header, top, duration + arguments.rank_buffer,
            arguments.forced_arrival_rate or "statistical")
        flags_error: OSError | None = None
        try:
            write_catalog_flags(flags_target, flags, threshold_in=threshold,
                                content_fingerprint=header.content_fingerprint, crs_token=grid.crs,
                                storm_count=len(header.storms))
        except OSError as error:
            flags_error = error
        writing_seconds = time.perf_counter() - writing_started
    blob_bytes = target.stat().st_size
    short = sum(count < duration for count in steps)
    flags_summary = _catalog_flags_summary(flags_target, flags, threshold, written=flags_error is None)
    print(f"Wrote {target}: {len(header.storms):,} storms, content fingerprint {header.content_fingerprint}.", file=out)
    print(f"Catalog grid: {grid.rows} by {grid.columns} cells of {grid.cell_width:g} m from SHG cell "
          f"({sampling_map.lower_left_x}, {sampling_map.lower_left_y}) in {grid.crs}; {short:,} storms end "
          f"before step {duration}.", file=out)
    print(f"Blob size: {blob_bytes:,} bytes; inputs fingerprint {provenance.inputs_fingerprint}.", file=out)
    print(_catalog_flags_line(flags_summary), file=out)
    if forced_summary is not None:
        print(_forced_line(forced_summary), file=out)
    print(f"Time {time.perf_counter() - started:.0f} s (sizing {sizing_seconds:.0f} s, writing {writing_seconds:.0f} "
          f"s); peak resident memory {memory.peak_bytes / 1e9:.2f} GB.", file=out, flush=True)
    if flags_error is not None:
        warn("catalog", f"the blob is complete, but its flag report {flags_target} could not be written "
                        f"({flags_error.strerror or flags_error}); write it with: {PROGRAM} quality --blob "
                        f"{target} --out {flags_target} --flag-threshold {threshold!r}")
    write_report(arguments.report, {
        "command": "catalog", "profile": arguments.profile, "environment": mirror_environment(),
        "result": {
            "path": target.name, "content_fingerprint": header.content_fingerprint, "storms": len(header.storms),
            "version": header.version, "codec": header.codec,
            "blob_bytes": blob_bytes, "payload_offset": header.payload_offset, "grid": dataclasses.asdict(header.grid),
            "record_years": header.record_years, "duration_hours": header.duration_hours,
            "time_separation_hours": header.time_separation_hours, "arrival_rate": header.arrival_rate,
            "arrival_rate_source": header.arrival_rate_source, "provenance": dict(header.provenance),
            "sampling_map": {"path": Path(map_path).name, "fingerprint": sampling_map.fingerprint,
                             "extent": list(sampling_map.extent)},
            "steps": {str(count): number for count, number in sorted(Counter(steps).items())},
            "data_valid_cells": int(np.count_nonzero(data_valid)), "input_objects": len(inputs), "workers": workers,
            "sizing_seconds": sizing_seconds, "writing_seconds": writing_seconds, "peak_rss_bytes": memory.peak_bytes,
            "hourly_flags": flags_summary | {"path": Path(flags_summary["path"]).name},
            **({} if header.temperature is None else {"temperature": {
                "version": header.version, "fingerprint": header.temperature.fingerprint, "days": header.temperature.days,
                "antecedent_hours": header.temperature.antecedent_hours,
                "storms_shortened": sum(days < header.temperature.days for days in warm_days)}}),
            **({} if forced_summary is None else {"forced_storms": forced_summary}),
        },
        "elapsed_seconds": time.perf_counter() - started,
    })
    return 0


def _quality_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Flag the implausible hourly values of an existing catalog blob and write its flag report."""
    from stochastics.gridded.quality import (  # loaded only by the commands that flag blocks
        blob_hourly_flags,
        catalog_flags_path,
        write_catalog_flags,
    )

    started = time.perf_counter()
    blob = Path(arguments.blob)
    target = _flags_target(arguments.out, blob, catalog_flags_path(blob))
    _check_writable(target, "flag report")
    last = [started]

    def progress(done: int, total: int) -> None:
        now = time.perf_counter()
        if done == total or now - last[0] >= PROGRESS_SECONDS:
            last[0] = now
            print(f"Read {done:,} of {total:,} storms ({now - started:.0f} s).", file=out, flush=True)

    with _PeakMemory() as memory:
        report = blob_hourly_flags(blob, arguments.flag_threshold, progress=progress)
        write_catalog_flags(target, report.flags, threshold_in=report.threshold_in,
                            content_fingerprint=report.content_fingerprint, crs_token=report.crs_token,
                            storm_count=report.storm_count)
    summary = _catalog_flags_summary(target, report.flags, report.threshold_in)
    print(f"Verified {blob}: {report.storm_count:,} storms, content fingerprint {report.content_fingerprint}.", file=out)
    print(_catalog_flags_line(summary), file=out)
    print(f"Time {time.perf_counter() - started:.0f} s; peak resident memory {memory.peak_bytes / 1e9:.2f} GB.",
          file=out, flush=True)
    write_report(arguments.report, {
        "command": "quality", "environment": numeric_environment(),
        "result": {"blob": blob.name, "content_fingerprint": report.content_fingerprint, "verified": report.verified,
                   "storms": report.storm_count, "hourly_flags": summary | {"path": Path(summary["path"]).name},
                   "peak_rss_bytes": memory.peak_bytes},
        "elapsed_seconds": time.perf_counter() - started,
    })
    return 0


def _temperature_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Rewrite a catalog blob as version 2.0 with the daily-mean temperature of its storms' event windows."""
    from stochastics._timings import TimingLog
    from stochastics.gridded.mirror.extract import read_sampling_map  # loaded only by the commands that extract
    from stochastics.gridded.temperature import DailyTemperatureExtractor
    from stochastics.catalog.blob import (
        TemperatureLayout,
        add_blob_temperature,
        check_precipitation_identical,
        read_blob_header,
    )

    started, wall_started = time.perf_counter(), time.time()
    source, target = Path(arguments.blob), _catalog_target(arguments.out)
    if same_path(source, target):
        raise ValueError(f"--out names the source blob {source}; write the catalog with temperature to another file.")
    timings = TimingLog(arguments.timings if arguments.timings is not None else target.parent / "timings.csv")
    days, antecedent, workers = arguments.days, arguments.antecedent_hours, arguments.workers
    if workers < 1:
        raise ValueError(f"--workers must be at least 1; got {workers}.")
    with _PeakMemory() as memory:
        header = read_blob_header(source)
        if header.temperature is not None:
            raise ValueError(f"{source} already carries temperature (version {header.version}).")
        sampling_map = read_sampling_map(arguments.sampling_map)
        built_with = header.provenance.get("geometry_fingerprint")
        if built_with is not None and built_with != sampling_map.geometry_fingerprint:
            raise ValueError(f"{source} was built with the scan geometry {built_with}; the sampling map "
                             f"{arguments.sampling_map} belongs to {sampling_map.geometry_fingerprint}.")
        misfits = [index for index, storm in enumerate(header.storms)
                   if (storm.rows, storm.columns) != (sampling_map.rows, sampling_map.columns)]
        if misfits:
            raise ValueError(f"{len(misfits):,} storms of {source} (first: storm {misfits[0]}) do not have the sampling "
                             f"map's {sampling_map.rows} x {sampling_map.columns} footprint.")
        cache = ChunkCache(arguments.cache_dir, read_roots=arguments.read_cache_dir)
        dates = [storm.storm_date for storm in header.storms]
        with DailyTemperatureExtractor(cache, sampling_map, days=days, antecedent_hours=antecedent,
                                       workers=workers) as extractor:
            with timings.stage("temperature-plan", items=len(dates), threads=1,
                               notes="windows and the chunk plan of every storm") as stage:
                storm_days = [extractor.window(date)[1] for date in dates]
                uncached = uncached_objects(cache, extractor.required_chunks(dates))
                stage["notes"] += f"; {uncached} chunks not cached"
            if uncached:
                raise ValueError(f"{uncached:,} temperature chunk objects that the windows read are neither cached nor "
                                 f"recorded absent; fetch them first (TMP_2maboveground over the transposition domain).")
            temperature_bytes = sum(4 * count * storm.rows * storm.columns
                                    for count, storm in zip(storm_days, header.storms))
            needed = source.stat().st_size + 2 * temperature_bytes + (1 << 20)
            free = _free_bytes(target)
            if free < needed:
                raise OSError(f"The volume that holds {target} has {free / 1e9:.1f} GB free; the copy, its staging and "
                              f"the temperature need up to {needed / 1e9:.1f} GB.")
            short = sum(count < days for count in storm_days)
            print(f"{len(dates):,} storms; temperature blocks of up to {days} days from {antecedent} h before each "
                  f"storm date ({short:,} shortened by the archive end); {temperature_bytes / 1e9:.1f} GB of "
                  f"temperature. Extracting with {workers} threads.", file=out, flush=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            seconds: list[float] = []
            missing = 0
            with tempfile.TemporaryFile(dir=target.parent) as staged:
                extracted = _storm_progress(out, "Extracted the temperature of", len(dates))
                stage_started = time.time()
                for index, date in enumerate(dates):
                    begun = time.perf_counter()
                    block = extractor.extract(date)
                    if block.days != storm_days[index]:
                        raise RuntimeError(f"Storm {index} extracted {block.days} days; its window holds "
                                           f"{storm_days[index]}.")
                    staged.write(memoryview(np.ascontiguousarray(block.kelvin, dtype="<f4")).cast("B"))
                    missing += block.missing_values
                    seconds.append(time.perf_counter() - begun)
                    extracted(index + 1)
                timings.record("temperature-extract", stage_started, time.time(), items=len(dates), threads=workers,
                               notes=f"daily means of {sum(storm_days) * 24:,} hourly fields; mean "
                                     f"{float(np.mean(seconds)):.2f} s per storm, max {max(seconds):.2f} s")
                layout = TemperatureLayout(antecedent, days, storm_days,
                                           inputs_fingerprint=inputs_fingerprint(extractor.input_entries()))

                def blocks() -> Iterator[np.ndarray]:
                    """Read each staged temperature block once, in catalog order."""
                    staged.flush()
                    staged.seek(0)
                    for count, storm in zip(storm_days, header.storms):
                        size = 4 * count * storm.rows * storm.columns
                        data = staged.read(size)
                        if len(data) != size:
                            raise RuntimeError("The staged temperature payload is truncated.")
                        yield np.frombuffer(data, dtype="<f4").reshape(count, storm.rows, storm.columns)

                with timings.stage("catalog-write", threads=1, notes="copy the precipitation, append the temperature, "
                                                                     "fingerprint both") as stage:
                    written = add_blob_temperature(source, target, layout, blocks())
                    stage["items"] = target.stat().st_size
                    stage["notes"] += " (items = bytes written)"
        with timings.stage("precipitation-gate", threads=1, notes="byte comparison against the source") as stage:
            compared = check_precipitation_identical(source, target)
            stage["items"] = compared
    elapsed = time.perf_counter() - started
    timings.record("catalog-temperature-total", wall_started, time.time(), items=len(dates), threads=workers,
                   notes=f"peak resident memory {memory.peak_bytes / 1e9:.2f} GB")
    print(f"Wrote {target}: version {written.version}, content fingerprint {written.content_fingerprint} (unchanged), "
          f"temperature fingerprint {written.temperature.fingerprint}.", file=out)
    print(f"Precipitation gate: {compared:,} payload bytes identical to {source}. {missing:,} missing daily values.",
          file=out)
    print(f"Time {elapsed:.0f} s; peak resident memory {memory.peak_bytes / 1e9:.2f} GB.", file=out, flush=True)
    write_report(arguments.report, {
        "command": "catalog-temperature", "environment": mirror_environment(),
        "result": {
            "path": target.name, "source": source.name, "version": written.version,
            "content_fingerprint": written.content_fingerprint,
            "temperature_fingerprint": written.temperature.fingerprint,
            "inputs_fingerprint": layout.inputs_fingerprint, "days": days, "antecedent_hours": antecedent,
            "storms": len(dates), "storms_shortened": short,
            "storm_days": {str(count): number for count, number in sorted(Counter(storm_days).items())},
            "missing_daily_values": missing, "blob_bytes": target.stat().st_size,
            "temperature_bytes": temperature_bytes, "precipitation_bytes_compared": compared,
            "extract_seconds_per_storm": {"mean": float(np.mean(seconds)), "max": max(seconds),
                                          "total": float(np.sum(seconds))},
            "workers": workers, "peak_rss_bytes": memory.peak_bytes,
        },
        "elapsed_seconds": elapsed,
    })
    return 0


def register(commands: argparse._SubParsersAction) -> None:
    """Add the ``catalog``, ``quality`` and ``catalog-temperature`` subcommands to the ``stochastics gridded`` command.

    Parameters
    ----------
    commands : argparse._SubParsersAction
        The subcommand action of the ``gridded`` parser, as ``stochastics.cli.gridded.add_commands``
        creates it.
    """
    catalog = commands.add_parser("catalog", help="write the catalog blob of the top-ranked storms of a storm ranking",
                                  description="Select the storms of por_rank 1 through --top of a storm ranking, extract "
                                              "each storm's block from cached chunks through the scan geometry's 4-km "
                                              "sampling map, take its source metadata from the storm statistics table, "
                                              "and write the catalog blob <name>.catalog one storm at a time.")
    catalog.add_argument("--geometry", required=True, help="scan geometry directory the storms were identified with")
    catalog.add_argument("--storm-stats", required=True,
                         help="storm statistics table with a row for every selected storm")
    catalog.add_argument("--ranked-storms", help="storm ranking table to select the storms from; required unless "
                                                 "--forced-mode is replace-candidates")
    catalog.add_argument("--top", type=int, required=True, help="number of storms to select: por_rank 1 through --top")
    catalog.add_argument("--record-years", type=float, required=True,
                         help="length of the record the storms were identified in, in years")
    catalog.add_argument("--out", required=True, help="catalog blob file to write, whose name ends in .catalog")
    catalog.add_argument("--sampling-map", help="4-km sampling map directory of the geometry (default: <name>.shg4k "
                                                "beside the geometry)")
    catalog.add_argument("--duration", type=int, default=72, help="storm duration in hours (default: 72)")
    catalog.add_argument("--cache-dir", help="chunk cache root holding every object the storm windows read")
    catalog.add_argument("--read-cache-dir", action="append", default=[],
                         help="a further cache root read after --cache-dir (repeatable, in order; never written)")
    catalog.add_argument("--workers", type=int, default=4,
                         help="threads that read and decompress the chunks of one storm (default: 4)")
    catalog.add_argument("--flag-threshold", type=flag_threshold, default=DEFAULT_FLAG_THRESHOLD_IN,
                         help=f"block value, in inches, at or above which a value is reported (default: "
                              f"{DEFAULT_FLAG_THRESHOLD_IN:g})")
    catalog.add_argument("--flags-out", help="path of the hourly flag report (default: <name>.catalog-flags.csv beside "
                                             "the blob)")
    catalog.add_argument("--report", help="write a JSON run report to this path")
    catalog.add_argument("--profile", choices=RANKING_PROFILES, default=DEFAULT_RANKING_PROFILE,
                         help="ranking profile of replace-candidates (stormhub-6819c65 by default, stormhub, strict); "
                              "strict also refuses shortened storms and missing observations within supported cells")
    catalog.add_argument("--forced-dates",
                         help="storm dates to force: a comma-separated list or a JSON array, each an exact window start "
                              "(2015-12-07, 2015-12-07T06) or a window <first>/<last> searched for its largest mean")
    catalog.add_argument("--forced-mode", choices=("enter", "replace-candidates"),
                         help="enter (default): every forced storm enters the catalog and the ranking fills the rest; "
                              "replace-candidates: rank only the windows the forced dates admit and keep the top, as "
                              "storm-cloud's specific_dates does")
    catalog.add_argument("--forced-arrival-rate", choices=("statistical", "record-count"),
                         help="statistical (default): the declared rate leaves out forced storms that would not have "
                              "ranked; record-count: the rate counts every storm")
    catalog.add_argument("--rank-threshold", type=float, default=1.0,
                         help="replace-candidates: smallest mean, in inches, of a ranked window (default: 1.0)")
    catalog.add_argument("--temperature-days", type=int,
                         help="also store each storm's daily-mean 2-m temperature over its event window, up to this "
                              "many days (writes a version 2.0 blob; default: no temperature)")
    catalog.add_argument("--temperature-antecedent-hours", type=int, default=0,
                         help="hours from the event window start to the storm date, with --temperature-days "
                              "(default: 0)")
    catalog.add_argument("--temperature-gap-fill", choices=["hour-day-cell"], default=None,
                         help="fill each cell-day the archive leaves without a value by the hour-day-cell rule, with "
                              "--temperature-days (default: the blocks as found)")
    catalog.add_argument("--rank-buffer", type=int, default=24,
                         help="hours blocked beyond each window's duration: the ranking's block in "
                              "replace-candidates, and with --duration the separation of ranked storms from forced "
                              "ones in enter (default: 24)")
    catalog.add_argument("--codec", choices=BLOB_CODECS, default="float32",
                         help="codec of the storm blocks: float32 (default) writes them raw (version 1.2, or 2.0 with "
                              "temperature); zstd-f32 and zstd-u16 write a compressed version 3.0 blob with the same "
                              "fingerprints. Use zstd-f32 for AORC catalogs: zstd-u16 refuses their depths")
    catalog.set_defaults(handler=_catalog_command)
    quality = commands.add_parser("quality", help="report the implausible hourly values of an existing catalog blob",
                                  description="Read a catalog blob one storm block at a time, check its content "
                                              "fingerprint, and write a report of the block values of at least "
                                              "--flag-threshold inches, leaving the blob unchanged.")
    quality.add_argument("--blob", required=True, help="catalog blob file to read")
    quality.add_argument("--flag-threshold", type=flag_threshold, default=DEFAULT_FLAG_THRESHOLD_IN,
                         help=f"block value, in inches, at or above which a value is reported (default: "
                              f"{DEFAULT_FLAG_THRESHOLD_IN:g})")
    quality.add_argument("--out", help="path of the hourly flag report (default: <name>.catalog-flags.csv beside the "
                                       "blob)")
    quality.add_argument("--report", help="write a JSON run report to this path")
    quality.set_defaults(handler=_quality_command)
    warm = commands.add_parser("catalog-temperature",
                               help="rewrite a catalog blob as version 2.0 with each storm's daily-mean temperature",
                               description="Read a catalog blob, compute each storm's daily-mean AORC 2-m temperature "
                                           "block over its real calendar days from the event window start (the storm "
                                           "date minus --antecedent-hours) through up to --days days, through the "
                                           "storms' 4-km sampling map, and write a version 2.0 copy whose "
                                           "precipitation is the source's byte for byte (checked after writing).")
    warm.add_argument("--blob", required=True, help="catalog blob to read (version 1.x)")
    warm.add_argument("--sampling-map", required=True, help="4-km sampling map directory the storms were extracted with")
    warm.add_argument("--cache-dir", help="chunk cache root holding the TMP_2maboveground chunks the windows read")
    warm.add_argument("--read-cache-dir", action="append", default=[],
                      help="a further cache root read after --cache-dir (repeatable, in order; never written)")
    warm.add_argument("--out", required=True, help="catalog blob to write, whose name ends in .catalog")
    warm.add_argument("--days", type=int, default=21, help="window length in days (default: 21)")
    warm.add_argument("--antecedent-hours", type=int, default=0,
                      help="hours from the event window start to the storm date: the storm-transposition driver's "
                           "AntecedentOffsetHours (default: 0, the Trinity SST configuration)")
    warm.add_argument("--workers", type=int, default=4, help="threads that read one hourly window (default: 4)")
    warm.add_argument("--report", help="write a JSON run report to this path")
    warm.add_argument("--timings", help="append processing times to this CSV (default: timings.csv beside --out)")
    warm.set_defaults(handler=_temperature_command)
