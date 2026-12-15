"""The basin's own 72-hour storm climatology by month: the target of a seasonal storm weighting of the SST catalog.

The observed storms are every declustered 72-hour basin-average storm of the sub-basin record in the record's water years: storms are taken
deepest first among the trailing 72-hour sums, each excluding every window within 72 hours of it (no two storms overlap; the catalog's
duration and time separation), down to ``FLOOR_IN``. The list is complete above the floor.

``write`` writes, in the study's climatology folder, ``basin_storms.csv`` (every storm, its water year, first and last step in UTC, month of
its first step and depth) and ``monthly_rates.csv`` (per depth class and calendar month, the observed storms and their annual rate).
"""

from __future__ import annotations

import numpy as np

from stochastics.study.sst_steps.common import (
    FLOOR_IN,
    Table,
    basin_storms,
    num,
    stamp,
)
from stochastics.study.sst_study import SstStudy

__all__ = ["SCRIPT", "THRESHOLDS_IN", "header_lines", "write"]

SCRIPT = "stochastics.study.sst_steps.climatology"

THRESHOLDS_IN = (1.0, 2.0, 3.0, 4.0, 5.0)
"""The depth classes of the monthly rates (storms deeper than each)."""


def header_lines(study: SstStudy, record_line: str) -> list[str]:
    """Return the tables' provenance lines.

    Parameters
    ----------
    study : SstStudy
        The study.
    record_line : str
        The line that names the record.

    Returns
    -------
    list of str
        The lines.
    """
    years, hours = study.years[1] - study.years[0] + 1, study.duration_hours
    return [f"generator: {SCRIPT}", record_line,
            (f"storms: every declustered {hours}-hour basin storm deeper than {FLOOR_IN:g} in, water years "
            f"{study.years[0]}-{study.years[1]} ({years} years), deepest first, no two within {hours} "
            "hours; month of the storm's first step (UTC)")]


def write(study: SstStudy, stamps: np.ndarray, rain: np.ndarray, record_line: str, sst: dict[tuple[float, int], float] | None = None, sst_line: str = "") -> list[dict]:
    """Write the storm list and the monthly rates.

    Parameters
    ----------
    study : SstStudy
        The study.
    stamps : numpy.ndarray
        The hourly end-of-interval stamps.
    rain : numpy.ndarray
        The hourly basin-average rain.
    record_line : str
        The provenance line of the record.
    sst : dict, optional
        An SST run's annual rate per (depth class, month), for the ``sst_per_year`` column.
    sst_line : str, optional
        The provenance line of that run.

    Returns
    -------
    list of dict
        The storms.
    """
    storms = basin_storms(stamps, rain, study.years, study.duration_hours)
    years = study.years[1] - study.years[0] + 1
    header = header_lines(study, record_line)
    table = Table("basin_storms.csv", ["water_year", "first_step_end_utc", "last_step_end_utc", "month", "depth_in"], header)
    for s in storms:
        table.add(water_year=s["water_year"], first_step_end_utc=stamp(s["first"]), last_step_end_utc=stamp(s["last"]), month=s["month"], depth_in=num(round(s["depth"], 6)))
    table.write(study.climatology)
    columns = ["depth_above_in", "month", "observed_storms", "observed_per_year"] + (["sst_per_year"] if sst else [])
    rates = Table("monthly_rates.csv", columns, header + ([sst_line] if sst else []))
    depth = np.array([s["depth"] for s in storms])
    month = np.array([s["month"] for s in storms])
    for t in THRESHOLDS_IN:
        for m in range(1, 13):
            count = int(np.sum((month == m) & (depth > t)))
            row = {"depth_above_in": num(t), "month": m, "observed_storms": count, "observed_per_year": num(round(count / years, 6))}
            if sst:
                row["sst_per_year"] = num(round(sst[(t, m)], 6))
            rates.add(**row)
    rates.write(study.climatology)
    return storms
