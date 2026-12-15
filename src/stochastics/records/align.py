"""Align several records onto their common regular calendar so one shared chain gathers them all.

A mixed site set, for example AORC sub-basin precipitation and temperature beside a USGS inflow
gauge and a GHCN station, keeps its spatial and cross-variable dependence when **one** chain
indexes every series. ``align_records`` builds that single record: the calendars are intersected
(same step and phase required), every series keeps its own validity, and the merged record's chain
validity is the conjunction over all of them, the common valid calendar.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stochastics.records.series import RecordSeries

__all__ = ["align_records"]


def align_records(records: Sequence[RecordSeries], *, prefix: bool = True, allow_mixed_time_basis: bool = False,
                  record_id: str | None = None) -> RecordSeries:
    """Merge records onto the intersection of their calendars.

    Parameters
    ----------
    records : sequence of RecordSeries
        Two or more records with the same step and phase (every tick congruent modulo the step).
    prefix : bool, default True
        Name the merged series ``"<record_id>/<name>"`` (record identities must then be distinct and
        non-empty); with False the series names must already be distinct across the records.
    allow_mixed_time_basis : bool, default False
        Allow merging ``"utc"`` and ``"local"`` records (their days are offset by the local UTC
        offset); refused by default.
    record_id : str, optional
        The merged record's identity; the member identities joined by ``"+"`` by default.

    Returns
    -------
    RecordSeries
        Every series of every record on the common span, with its own validity; the default features
        are the members' default features in order. ``chain_record()`` on it is valid exactly where
        every series is valid.

    Raises
    ------
    ValueError
        If fewer than two records are given, steps or phases differ, the bases differ without
        ``allow_mixed_time_basis``, names collide, or the calendars do not overlap.
    TypeError
        If a member is not a ``RecordSeries``.
    """
    members = list(records)
    if len(members) < 2:
        raise ValueError("align_records needs at least two records.")
    for member in members:
        if not isinstance(member, RecordSeries):
            raise TypeError("records must be RecordSeries instances.")
    # The default identity joins the members' own identities, taken once (an iterator is consumed by list above).
    default_identity = "+".join(member.record_id for member in members)
    step = members[0].step_ticks
    if any(member.step_ticks != step for member in members):
        raise ValueError("records must share one step (aggregate them first).")
    phase = int(members[0].calendar_ticks[0]) % step
    if any(int(member.calendar_ticks[0]) % step != phase for member in members):
        raise ValueError("records must share one phase (their ticks must be congruent modulo the step).")
    bases = {member.time_basis for member in members}
    if len(bases) > 1 and not allow_mixed_time_basis:
        raise ValueError(f"records mix time bases {sorted(bases)}; shift the UTC record to local standard time "
                         "or pass allow_mixed_time_basis=True.")
    if prefix:
        identities = [member.record_id for member in members]
        if not all(identities) or len(set(identities)) != len(identities):
            raise ValueError("prefix=True needs distinct, non-empty record identities.")
        members = [member.renamed(prefix=f"{member.record_id}/") for member in members]
    names = [name for member in members for name in member.names]
    if len(set(names)) != len(names):
        raise ValueError("series names collide across the records; use prefix=True or rename them.")
    first = max(int(member.calendar_ticks[0]) for member in members)
    last = min(int(member.calendar_ticks[-1]) for member in members)
    if last < first:
        raise ValueError("the records' calendars do not overlap.")
    calendar = first + np.arange((last - first) // step + 1, dtype=np.int64) * step
    values, valid, units, columns, features = {}, {}, {}, {}, []
    for member in members:
        placed = member.reindex(calendar)
        values.update(placed.values)
        valid.update(placed.valid)
        units.update(placed.units)
        columns.update(placed.columns)
        features.extend(placed.default_features)
    sources = {f"{member.record_id}:{key}": value for member in members for key, value in member.sources.items()}
    basis = members[0].time_basis if len(bases) == 1 else "local"
    return RecordSeries(calendar, members[0].step_hours, values, units, valid=valid, columns=columns,
                        time_basis=basis, record_id=record_id or default_identity,
                        default_features=features, sources=sources)
