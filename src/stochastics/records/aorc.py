"""AORC basin records: the default record of a date-index chain for any basin.

``aorc_basin_record`` turns hourly AORC basin series (``stochastics.gridded.basin_series``) into a
``RecordSeries`` on the chain step. Every sub-basin's precipitation and temperature are columns of
two series gathered by the same AORC date index, so multi-site and cross-variable coherence is
automatic; the basin averages (and, optionally, antecedent precipitation totals) are the default kNN
features.

Conventions
-----------
- **Calendar.** AORC stamps are UTC interval ends; the record's ticks are interval starts (the
  stamp less one hour). ``utc_offset_hours`` relabels the hourly record in local standard time
  before aggregation, so daily steps become local days (``-6`` for Central Standard Time), as the
  NWIS daily values and GHCN-Daily days are.
- **Aggregation.** Daily steps are calendar days (midnight to midnight of the record's basis);
  partial days at either end are dropped. Precipitation is summed and temperature averaged over the
  day's hours, sequentially; a day is valid only when all 24 hours are.
- **Units.** Precipitation in mm (``"si"``) or in (``"us"``) per step; temperature in degC or degF,
  from the store's kelvin less 273.15.
- **Sub-day structure.** A daily chain keeps the hourly pattern of the days it resamples by gathering
  the hourly record through ``subdaily_indices``: build both records from the same series and offset,
  then gather hourly values by the refined indices.
- **Validity.** The two-dimensional ``"precipitation"`` and ``"temperature"`` series and the basin
  series are valid at the basin series' valid hours, as before. ``subbasin_series=True`` adds one
  one-dimensional series per sub-basin, ``"<variable>:<sub-basin>"``, each with the sub-basin's own
  validity (``BasinSeries.subbasin_valid``), so a gap in one sub-basin leaves the others valid.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from stochastics.chains import ChainResult, refine_indices
from stochastics.records.series import RecordSeries, datetime64_to_ticks, unit_system

if TYPE_CHECKING:  # pragma: no cover - typing only; the gridded extra stays optional
    from stochastics.gridded.basin_series import BasinSeries

__all__ = ["KELVIN_OFFSET", "aorc_basin_record", "subdaily_indices"]

KELVIN_OFFSET = 273.15
"""Kelvin at 0 degrees Celsius."""

_HOUR = np.timedelta64(3600, "s")


def aorc_basin_record(series: BasinSeries, *, step_hours: float = 24.0, units: str = "si",
                      utc_offset_hours: float = 0.0, antecedent_steps: Sequence[int] = (),
                      record_id: str = "aorc", subbasin_series: bool = False) -> RecordSeries:
    """Build the chain record of a basin's AORC series on the chain step.

    Parameters
    ----------
    series : BasinSeries
        Hourly basin and sub-basin series (``extract_basin_series`` or ``read_basin_series``).
    step_hours : float, default 24.0
        The chain step: 1 (hourly) or a whole number of hours dividing into calendar-aligned blocks
        (24 for daily chains).
    units : {"si", "us"}, default "si"
        The unit system of the record.
    utc_offset_hours : float, default 0.0
        A fixed offset relabelling the hourly UTC calendar in local standard time before aggregation
        (non-zero offsets make the basis ``"local"``).
    antecedent_steps : sequence of int, default ()
        Spans, in record steps, of antecedent basin-precipitation totals added as series
        ``"basin_precipitation_antecedent_<k>"`` and appended to the default features.
    record_id : str, default "aorc"
        The record identity.
    subbasin_series : bool, default False
        Also add one one-dimensional series ``"<variable>:<sub-basin>"`` per sub-basin and variable,
        valid at the sub-basin's own valid hours (none without sub-basins).

    Returns
    -------
    RecordSeries
        Series ``"precipitation"`` and ``"temperature"`` (one column per sub-basin, labelled by name, or
        one column ``"basin"`` without sub-basins) and ``"basin_precipitation"`` and
        ``"basin_temperature"`` (one-dimensional), for the variables the series holds, all valid at the
        basin series' valid hours; with ``subbasin_series``, the per-sub-basin series after them.
        Default features: the basin series present, then the antecedent totals.

    Raises
    ------
    TypeError
        If ``series`` is not a ``BasinSeries`` or ``subbasin_series`` is not a bool.
    ValueError
        If the step, offset, units or antecedent spans are invalid.
    """
    from stochastics.gridded.basin_series import BasinSeries

    if not isinstance(series, BasinSeries):
        raise TypeError("series must be a BasinSeries.")
    if not isinstance(subbasin_series, bool):
        raise TypeError("subbasin_series must be a bool.")
    system = unit_system(units)
    ticks = datetime64_to_ticks(series.end_stamps - _HOUR)
    columns = series.subbasin_names or ("basin",)
    values, valid, labels, column_labels, features = {}, {}, {}, {}, []
    for name in series.variables:
        basin = np.asarray(series.basin_values[name], dtype=np.float64)
        parts = np.asarray(series.subbasin_values[name], dtype=np.float64)
        if not series.subbasin_names:
            parts = basin[:, None]
        if name == "temperature":
            basin, parts, label = basin - KELVIN_OFFSET, parts - KELVIN_OFFSET, "degC"
        else:
            label = "mm"
        values[name], values[f"basin_{name}"] = parts, basin
        valid[name] = valid[f"basin_{name}"] = np.asarray(series.valid[name], dtype=bool)
        labels[name] = labels[f"basin_{name}"] = label
        column_labels[name] = columns
        features.append(f"basin_{name}")
    if subbasin_series:
        for name in series.variables:
            for column, sub in enumerate(series.subbasin_names):
                key = f"{name}:{sub}"
                values[key] = values[name][:, column]
                valid[key] = np.asarray(series.subbasin_valid[name][:, column], dtype=bool)
                labels[key] = labels[name]
    record = RecordSeries(ticks, 1.0, values, labels, valid=valid, columns=column_labels, time_basis="utc",
                          record_id=record_id, default_features=features,
                          sources={"basin": series.basin.fingerprint, "series": series.fingerprint})
    if float(utc_offset_hours) != 0.0:
        record = record.shifted(utc_offset_hours)
    record = record.to_units(system).aggregate(step_hours)
    for steps in antecedent_steps:
        if "basin_precipitation" not in record.values:
            raise ValueError("antecedent_steps needs precipitation in the series.")
        record = record.with_antecedent_total("basin_precipitation", steps, as_feature=True)
    return record


def subdaily_indices(chain: ChainResult | object, coarse: RecordSeries, fine: RecordSeries) -> np.ndarray:
    """Return the fine-record indices covered by a coarse chain (``chains.refine_indices`` with an offset).

    A daily chain on a daily record gathers the hourly values of the days it visits from an hourly
    record of the same series: day ``i`` of the coarse record covers the fine steps from its first
    tick for one coarse step.

    Parameters
    ----------
    chain : ChainResult or array_like of int
        The coarse chain or its indices.
    coarse : RecordSeries
        The record the chain indexes.
    fine : RecordSeries
        A record whose step divides the coarse step, in phase with it and covering every coarse step.

    Returns
    -------
    numpy.ndarray
        ``int64`` fine indices, ``coarse.step / fine.step`` per coarse index, in order.

    Raises
    ------
    ValueError
        If the steps do not divide, the calendars are out of phase, or the fine record does not cover
        the coarse record.
    """
    if coarse.step_ticks % fine.step_ticks:
        raise ValueError("the fine step must divide the coarse step.")
    factor = coarse.step_ticks // fine.step_ticks
    offset_ticks = int(coarse.calendar_ticks[0]) - int(fine.calendar_ticks[0])
    if offset_ticks < 0 or offset_ticks % fine.step_ticks:
        raise ValueError("the fine record must start at or before the coarse record, in phase with it.")
    offset = offset_ticks // fine.step_ticks
    if offset + coarse.length * factor > fine.length:
        raise ValueError("the fine record must cover every coarse step.")
    indices = chain.indices if isinstance(chain, ChainResult) else np.asarray(chain)
    return refine_indices(indices, factor) + offset
