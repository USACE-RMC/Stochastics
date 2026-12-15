"""The ``record`` step: the record's rainfall at every sub-basin and gage scale, the reference of the report.

``write_tables`` writes, among the study's tables:

- ``scales.csv``: every gage scale, ``BA`` the whole basin, with its member sub-basins and their areas;
- ``por_ams.csv``: the calendar-year maxima over the critical duration (72 hours by default) of every sub-basin and scale with each maximum's
  month, after any corrections, and the value found before them (``ams_found_in``);
- ``por_storms.csv``: every declustered basin storm of the critical duration deeper than 1 in with the depth of each sub-basin over the storm's own window,
  the event-level structure the SST's is compared against;
- ``por_storm_counts.csv``: at each gage scale, the storms per water year in each depth class (``DISPERSION_DEPTHS_IN``), the input of the
  dispersion test;
- ``por_scale_storms.csv``: at the basin and each gage scale, every storm declustered at that scale deeper than 1 in;
- ``por_timing.csv``: the hourly basin hyetograph of every basin storm deeper than 2 in, as the fraction of its depth.

``write_litmus`` writes ``por_litmus.csv`` for a study with sub-basins: the basin's calendar-year maxima beside those of the sub-basins'
area-weighted mean, a litmus the report draws; no check reads it.

``run`` forms the record from the hourly cells ``stack.py`` keeps: each sub-basin's rain is the mask-weighted mean of its catalog cells, each cell
read at the 1-km AORC cell nearest its centre, so the record has the support of a catalog storm. The basin's rain is the same mean over its own
watershed mask, never the sub-basins' mean: the catalog is built for the basin average. A missing cell reads as zero and is counted, the rule
``forcing.load_record`` follows. It runs after ``qaqc``, whose ``record_patch.csv`` it applies; a corrected sub-basin hour changes the basin by
the sub-basin's share of the watershed mask.

A study with supplied tables skips the step (``SstStudy.record_supplied``); a study with a supplied series (``SstStudy.record_series``) forms
the tables from it, and a series of several sub-basins carries the basin's own column ``BA``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from stochastics.study.sst_steps import climatology, stack
from stochastics.study.sst_steps.common import (
    FLOOR_IN,
    NO_PROGRESS,
    Table,
    basin_storms,
    num,
    omit,
    read_commented_csv,
    stamp,
    trailing_sums,
)
from stochastics.study.sst_steps.forcing import (
    TICKS_AT_UNIX_EPOCH,
    ForcingRecord,
    Gap,
    gap_runs,
    load_record,
)
from stochastics.study.sst_steps.geometry import WHOLE_BASIN
from stochastics.study.sst_study import BASIN_SCALE, SstStudy

__all__ = ["DISPERSION_DEPTHS_IN", "TIMING_FLOOR_IN", "apply_patch", "basin_shares", "run", "screened_record", "stack_record", "study_record", "write_litmus", "write_tables"]

SCRIPT = "stochastics.study.sst_steps.record"

SQUARE_METRES_PER_SQUARE_MILE = 2_589_988.110336
"""The exact international mile, squared."""

DISPERSION_DEPTHS_IN = (2.0, 3.0, 4.0)
"""The depth classes of the storm counts."""

TIMING_FLOOR_IN = 2.0
"""The shallowest basin storm with a hyetograph."""


def write_tables(study: SstStudy, stamps: np.ndarray, rain_by_name: dict[str, np.ndarray], found_by_name: dict[str, np.ndarray], scales: dict[str, list[str]],
                 labels: dict[str, str], areas: dict[str, float], header: list[str]) -> None:
    """Write the record's tables.

    Parameters
    ----------
    study : SstStudy
        The study.
    stamps : numpy.ndarray
        The hourly end-of-interval stamps (``datetime64[s]``, UTC).
    rain_by_name : dict
        Each series' hourly rain after any corrections, in table order: the sub-basins that have a record, then the scales. A study with no
        sub-basins holds the scale ``BA`` alone.
    found_by_name : dict
        The same series before the corrections.
    scales : dict
        Each scale's member sub-basins.
    labels : dict
        Each scale's name for the ``gage`` column.
    areas : dict
        Each sub-basin's area, mi².
    header : list of str
        The tables' provenance lines.
    """
    out = study.tables
    table = Table("scales.csv", ["scale", "gage", "subbasin", "area_mi2"], header)
    for scale, members in scales.items():
        for name in members:
            table.add(scale=scale, gage=labels[scale], subbasin=name, area_mi2=num(round(areas[name], 3)))
    table.write(out)

    hours = study.duration_hours
    ams = Table("por_ams.csv", ["scale", "year", "ams_in", "ams_found_in", "month"], header)
    calendar = stamps.astype("datetime64[Y]").astype(int) + 1970
    for name, rain in rain_by_name.items():
        sums = trailing_sums(rain, hours)
        before = trailing_sums(found_by_name[name], hours)
        for year in range(study.years[0], study.years[1] + 1):
            inside = np.flatnonzero((calendar == year) & np.isfinite(sums))
            last = inside[np.argmax(sums[inside])]
            month = int(stamps[last - hours + 1].astype("datetime64[M]").astype(int) % 12 + 1)
            ams.add(scale=name, year=year, ams_in=num(round(float(sums[last]), 6)),
                    ams_found_in=num(round(float(np.nanmax(before[inside])), 6)), month=month)
    ams.write(out)

    rain = rain_by_name[BASIN_SCALE]
    storms = basin_storms(stamps, rain, study.years, hours)
    index = {t: i for i, t in enumerate(stamps.tolist())}
    names = [name for name in rain_by_name if name not in scales]
    table = Table("por_storms.csv", ["water_year", "first_step_end_utc", "month", "scale", "depth_in"], header + [
        (f"storms: every declustered {hours}-hour basin storm deeper than {FLOOR_IN:g} in, water years "
        f"{study.years[0]}-{study.years[1]}; each sub-basin's depth over the storm's own window")])
    timing = Table("por_timing.csv", ["storm", "hour", "fraction"], header + [
        (f"timing: the hourly basin depth of each storm deeper than {TIMING_FLOOR_IN:g} in over its {hours}-hour window, as "
        "a fraction of the storm's depth")])
    for k, storm in enumerate(storms):
        first, last = index[storm["first"].tolist()], index[storm["last"].tolist()]
        for name in names + [BASIN_SCALE]:
            depth = float(rain_by_name[name][first:last + 1].sum())
            table.add(water_year=storm["water_year"], first_step_end_utc=stamp(storm["first"]), month=storm["month"],
                      scale=name, depth_in=num(round(depth, 5)))
        if storm["depth"] > TIMING_FLOOR_IN:
            for hour, value in enumerate(rain[first:last + 1] / storm["depth"]):
                timing.add(storm=k, hour=hour, fraction=num(round(float(value), 6)))
    table.write(out)
    timing.write(out)

    counts = Table("por_storm_counts.csv", ["scale", "depth_above_in", "water_year", "storms"], header + [
        "storms: declustered at each scale (storm_climatology.basin_storms on the scale's own depth)"])
    scale_storms = Table("por_scale_storms.csv", ["scale", "water_year", "depth_in"], header + [
        "storms: declustered at each scale (storm_climatology.basin_storms on the scale's own depth), deeper than 1 in"])
    for scale in scales:
        found = basin_storms(stamps, rain_by_name[scale], study.years, hours)
        years = np.array([s["water_year"] for s in found])
        depth = np.array([s["depth"] for s in found])
        for s in found:
            scale_storms.add(scale=scale, water_year=s["water_year"], depth_in=num(round(s["depth"], 4)))
        for threshold in DISPERSION_DEPTHS_IN:
            for year in range(study.years[0], study.years[1] + 1):
                counts.add(scale=scale, depth_above_in=num(threshold), water_year=year,
                           storms=int(np.sum((years == year) & (depth > threshold))))
    counts.write(out)
    scale_storms.write(out)


def stack_record(study: SstStudy, progress=NO_PROGRESS, basin: bool = False) -> ForcingRecord:
    """Return the hourly rain of every sub-basin from the hourly cells of the stack.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the store years.
    basin : bool, optional
        Whether masks with sub-basins also give the watershed's own series, the last, named ``BA``. Default False.

    Returns
    -------
    ForcingRecord
        The record on the study's masks, with no temperature; its ``gaps`` are the runs of hours with a missing cell.

    Raises
    ------
    ValueError
        If a mask holds a cell the stack did not keep, or the store years do not join hour to hour.
    """
    with np.load(study.geometry) as data:
        names = tuple(str(n) for n in data["names"])
        masks = [(data[f"sub{i}_cells"], data[f"sub{i}_weights"]) for i in range(len(names))]
        if basin and names != (WHOLE_BASIN,):
            names += (BASIN_SCALE,)
            masks.append((data["watershed_cells"], data["watershed_weights"]))
    years = range(study.years[0] - 1, study.years[1] + 1)
    parts, missing, begin, expected = [], [], None, None
    for k, year in enumerate(years):
        with np.load(stack.hours_path(study, year)) as data:
            counts, cells, first_end = data["counts"], data["cells"], data["first_end"][()]
        if expected is not None and first_end != expected:
            raise ValueError(f"The hours of {year} begin at {first_end}, not {expected}.")
        weights = np.zeros((cells.size, len(names)))
        for i, (members, mask) in enumerate(masks):
            at = np.searchsorted(cells, members)
            if at.max() >= cells.size or not (cells[at] == members).all():
                raise ValueError(f"The stack did not keep every cell of {names[i]}.")
            weights[at, i] = mask / mask.sum()
        lost = counts < 0
        parts.append(np.where(lost, 0, counts).astype(np.float64) @ weights * stack.COUNT_TO_IN)
        missing.append(lost.any(axis=1))
        begin = first_end if begin is None else begin
        expected = first_end + counts.shape[0] * np.timedelta64(3600, "s")
        progress.count(k + 1, len(years))
    rain = np.concatenate(parts)
    lost = np.concatenate(missing)
    log = json.loads((study.stack / "stream.json").read_text("utf-8"))
    source = {year: entry["metadata_sha256"] for year, entry in sorted(log["years"].items()) if int(year) in years}
    fingerprint = hashlib.sha256(json.dumps([source, [m.tolist() for m, _ in masks], [w.tolist() for _, w in masks]]).encode("utf-8")).hexdigest()
    ticks = int(begin.astype("datetime64[s]").astype(np.int64)) * 10_000_000 + TICKS_AT_UNIX_EPOCH
    gaps = tuple(Gap("precipitation", begin + first * np.timedelta64(3600, "s"), last - first + 1, "the missing cells read as zero") for first, last in gap_runs(lost))
    return ForcingRecord(ticks, names, rain, np.zeros((0, len(names))), fingerprint, "", gaps)


def screened_record(study: SstStudy) -> ForcingRecord | None:
    """Return the sub-basin record ``qaqc`` screens.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    ForcingRecord or None
        The record; None for one basin, which has no neighbours to compare with, or for supplied tables with no series.
    """
    if study.record_series is not None:
        return load_record(study.record_series)
    return None if study.basin_only or study.record_supplied else stack_record(study)


def apply_patch(path: Path, rain: np.ndarray, stamps: np.ndarray, columns: dict[str, int]) -> np.ndarray:
    """Return the record with the corrections of a ``record_patch.csv`` applied, when that table exists.

    Parameters
    ----------
    path : pathlib.Path
        The ``record_patch.csv``.
    rain : numpy.ndarray
        The hourly rain, ``(hours, columns)``.
    stamps : numpy.ndarray
        The hours' stamps.
    columns : dict of str to int
        Each sub-basin's column.

    Returns
    -------
    numpy.ndarray
        The corrected rain; ``rain`` itself without the table.
    """
    if not Path(path).exists():
        return rain
    out = rain.copy()
    index = {stamp(s): i for i, s in enumerate(stamps)}
    for row in read_commented_csv(path):
        out[index[row["stamp"]], columns[row["subbasin"]]] = float(row["written_in"])
    return out


def basin_shares(geometry, count: int) -> np.ndarray:
    """Return each sub-basin's share of the watershed mask: its weight within the watershed's cells over the watershed's weight.

    A corrected sub-basin hour changes the basin by the correction times this share, as if the correction were made on the sub-basin's cells.

    Parameters
    ----------
    geometry : mapping
        The masks file's arrays.
    count : int
        The number of sub-basins.

    Returns
    -------
    numpy.ndarray
        The shares, in sub-basin order.
    """
    cells, weights = geometry["watershed_cells"], geometry["watershed_weights"]
    order = np.argsort(cells)
    out = np.zeros(count)
    for i in range(count):
        members, mask = geometry[f"sub{i}_cells"], geometry[f"sub{i}_weights"]
        at = order[np.minimum(np.searchsorted(cells, members, sorter=order), cells.size - 1)]
        inside = cells[at] == members
        out[i] = np.minimum(mask[inside], weights[at[inside]]).sum()
    return out / weights.sum()


def study_record(study: SstStudy, progress=NO_PROGRESS) -> ForcingRecord:
    """Return the record the ``record`` step forms its tables from: the study's ``record_series`` when it has one, else the stack's cells.

    A supplied series of several sub-basins must carry the basin's own column, ``BA``, measured on the watershed: the basin is never the
    sub-basins' mean.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the store years.

    Returns
    -------
    ForcingRecord
        The record; with sub-basins, the basin's series is the column ``BA``.

    Raises
    ------
    ValueError
        If a supplied series of several sub-basins has no ``BA`` column, or names a sub-basin the masks do not hold.
    """
    if study.record_series is None:
        return stack_record(study, progress, basin=True)
    record = load_record(study.record_series)
    names = [name for name in record.subbasins if name != BASIN_SCALE]
    if len(names) > 1 and BASIN_SCALE not in record.subbasins:
        raise ValueError(f"Study {study.name}: the record_series {Path(study.record_series).name} holds {len(names)} sub-basins and no {BASIN_SCALE!r} column; "
                         "the basin's rain is measured on its own watershed, never as the sub-basins' mean. Add the column, or give the tables and "
                         "set record_supplied.")
    with np.load(study.geometry) as data:
        known = {str(n) for n in data["names"]}
    unknown = sorted(set(names) - known)
    if unknown and len(names) > 1:
        raise ValueError(f"Study {study.name}: the record_series names sub-basins the masks do not hold: {unknown}.")
    return record


def run(study: SstStudy, progress=NO_PROGRESS) -> None:
    """Form the record from the study's series or the stack's hourly cells, apply the corrections of ``qaqc`` and write the record's tables and climatology.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the store years.
    """
    record = study_record(study, progress)
    stamps = record.stamps()
    columns = {name: i for i, name in enumerate(record.subbasins)}
    names = [name for name in record.subbasins if name != BASIN_SCALE]
    alone = len(names) <= 1
    if alone:
        record = ForcingRecord(record.first_step_ticks, record.subbasins[:1], record.precipitation[:, :1], record.temperature[:, :1] if record.temperature.size else record.temperature,
                               record.fingerprint, record.arrays_sha256, record.gaps, record.corrections)
        columns = {record.subbasins[0]: 0}
        names = [record.subbasins[0]]
    found = record.precipitation
    rain = apply_patch(study.tables / "record_patch.csv", found, stamps, columns)
    with np.load(study.geometry) as data:
        order = {str(n): i for i, n in enumerate(data["names"])}
        index = [order.get(name, k) for k, name in enumerate(names)]
        areas = {name: float(data[f"sub{i}_area"][0]) / SQUARE_METRES_PER_SQUARE_MILE for name, i in zip(names, index, strict=True)}
        shares = None if alone else basin_shares(data, len(order))[index]
    if alone:
        series, series_found = {BASIN_SCALE: rain[:, 0]}, {BASIN_SCALE: found[:, 0]}
    else:
        sub, basin = [columns[name] for name in names], columns[BASIN_SCALE]
        series = {name: rain[:, columns[name]] for name in names} | {BASIN_SCALE: found[:, basin] + (rain[:, sub] - found[:, sub]) @ shares}
        series_found = {name: found[:, columns[name]] for name in names} | {BASIN_SCALE: found[:, basin]}
    source = (f"the supplied series {Path(study.record_series).name}" if study.record_series is not None
              else f"{study.setup.record} hourly store, each catalog cell read at the 1-km cell nearest its centre, mask weights")
    record_line = (f"record: {source}, fingerprint {record.fingerprint}; "
                   f"{sum(g.hours for g in record.gaps)} hours with a missing cell, read as zero; {study.duration_hours}-h trailing sums"
                   + ("" if alone else "; the basin on its own watershed mask"))
    header = [f"generator: {SCRIPT}", record_line]
    write_tables(study, stamps, series, series_found, {BASIN_SCALE: names}, {BASIN_SCALE: f"{study.setup.basin} (basin average)"}, areas, header)
    if alone:
        omit(study.tables, "por_litmus.csv")
    else:
        weight = np.array([areas[name] for name in names])
        write_litmus(study, stamps, series[BASIN_SCALE], rain[:, sub] @ (weight / weight.sum()), header)
    climatology.write(study, stamps, series[BASIN_SCALE], record_line)


def write_litmus(study: SstStudy, stamps: np.ndarray, basin: np.ndarray, mean: np.ndarray, header: list[str]) -> None:
    """Write ``por_litmus.csv``: the calendar-year maxima of the basin on its own watershed and of the sub-basins' area-weighted mean.

    Parameters
    ----------
    study : SstStudy
        The study.
    stamps : numpy.ndarray
        The hourly end-of-interval stamps (``datetime64[s]``, UTC).
    basin, mean : numpy.ndarray
        The basin's hourly rain and the sub-basins' area-weighted mean, after any corrections.
    header : list of str
        The table's provenance lines.
    """
    table = Table("por_litmus.csv", ["year", "basin_in", "subbasin_mean_in"], header + [
        "subbasin_mean: the sub-basins' mean weighted by mask area, a litmus beside the basin; every check reads the basin"])
    calendar = stamps.astype("datetime64[Y]").astype(int) + 1970
    basin_sums, mean_sums = trailing_sums(basin, study.duration_hours), trailing_sums(mean, study.duration_hours)
    for year in range(study.years[0], study.years[1] + 1):
        inside = np.flatnonzero((calendar == year) & np.isfinite(basin_sums))
        table.add(year=year, basin_in=num(round(float(basin_sums[inside].max()), 6)), subbasin_mean_in=num(round(float(np.nanmax(mean_sums[inside])), 6)))
    table.write(study.tables)
