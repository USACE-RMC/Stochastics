"""The record days an event may read its initial conditions from.

``add_initial_conditions`` draws a resampled date D' from a seasonal window; a ``StatePool`` restricts that window to the days
that can stand before a storm. The record's states are the record's own storms laid into the basin, so any day can carry a
flood still draining, and an event read there adds a synthetic storm to a real one. Three pools answer that (none is the
default, every complete day):

- ``gated_pool``: every day but those within ``gate_days`` after the start of a storm of at least ``gate_depth`` (the depth is
  the caller's: a basin-average 72-hour depth, say). It removes the recession of a real flood and keeps every other day.
- ``storm_start_pool``: only the last day before the start of each storm of at least ``floor``, the semi-continuous rule of
  SCHADEX (Paquet et al. 2013): a storm's state is one a storm has found. The storms arrive with the record's own seasons, so
  the pool carries the wetter starts of real large storms.
- ``storm_start_pool(..., depth_bandwidth=b)``: the same days, each weighted by a Gaussian in ln depth around the event's depth
  (a kernel-conditional bootstrap of the state on the storm's size, Lall and Sharma 1996). The depths must share the units of the
  events' ``basin_average_depth``.

Within a window and a record water year (``per_year=True``), the kernel's probabilities are renormalized over the pool's days.
A storm-start pool can hold no day in that window. The event then reads the pool's nearest day of that water year on the
365-day circle (ties to the earlier), so the one-state-year rule holds and the season moves as little as it can; with a depth
weight it draws by depth among the pool's days within ``FALLBACK_DEPTH_DAYS`` of that nearest day. The number of events that
fall back is recorded in ``configuration.event_dependence.state_pool``.

A water year with no pool day cannot serve the year rule, and restricting the draw to pool years would change the distribution of
years, so ``add_initial_conditions`` refuses a drawn year the pool does not hold: lower the floor.

A pool's days are complete days of the record it was built from; its ``fingerprint`` binds the record, the pool's days, its
settings and, with a depth weight, the depths and their units, and is recorded with the recipe.

References: Paquet, E., Garavaglia, F., Garcon, R., Gailhard, J. (2013), The SCHADEX method: a semi-continuous
rainfall-runoff simulation for extreme flood estimation, Journal of Hydrology 495, 23-37,
doi:10.1016/j.jhydrol.2013.04.045; Lall, U., Sharma, A. (1996), A nearest neighbor bootstrap for resampling
hydrologic time series, Water Resources Research 32(3), 679-693, doi:10.1029/95WR02966.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics.recipe.seasonal_window import DAYS
from stochastics.records._common import TICKS_PER_DAY
from stochastics.records.states import StateRecord

__all__ = ["FALLBACK_DEPTH_DAYS", "POOL_FORMAT", "POOL_NAMES", "StatePool", "gated_pool", "storm_start_pool"]

POOL_FORMAT = "stochastics.state-pool/1.0"
"""The identifier hashed into a pool's fingerprint."""

POOL_NAMES = ("gated", "storm-starts", "storm-starts-depth")
"""The pools ``StatePool.name`` can hold."""

FALLBACK_DEPTH_DAYS = 30
"""With a depth weight and no pool day in the window, the days past the nearest pool day the depth draw may reach."""


@dataclass(frozen=True, eq=False)
class StatePool:
    """The record days eligible as an event's state.

    Build one with ``gated_pool`` or ``storm_start_pool`` rather than the constructor.

    Parameters
    ----------
    name : str
        ``gated``, ``storm-starts`` or ``storm-starts-depth``.
    eligible : numpy.ndarray
        ``bool``, one per record day.
    storm_depth : numpy.ndarray
        The depth of the storm that follows each eligible day; ``NaN`` where none is known.
    record_fingerprint : str
        The fingerprint of the state record.
    settings : dict
        The pool's settings, recorded and hashed.
    depth_bandwidth : float
        The ln-depth bandwidth of the depth weight; 0 for none.
    depth_units : str
        The units of ``storm_depth``, hashed with a depth weight.

    Raises
    ------
    ValueError
        If the name is unknown, the two arrays differ in shape, or no day is eligible.
    """

    name: str
    eligible: np.ndarray
    storm_depth: np.ndarray
    record_fingerprint: str
    settings: dict[str, float] = field(default_factory=dict)
    depth_bandwidth: float = 0.0
    depth_units: str = ""

    def __post_init__(self) -> None:
        if self.name not in POOL_NAMES:
            raise ValueError(f"A state pool's name must be one of {POOL_NAMES}; got {self.name!r}.")
        eligible = np.array(self.eligible, dtype=bool)
        storm_depth = np.array(self.storm_depth, dtype=np.float64)
        if eligible.ndim != 1 or eligible.shape != storm_depth.shape:
            raise ValueError(f"eligible and storm_depth must be one-dimensional and equal; got {eligible.shape} and {storm_depth.shape}.")
        if not eligible.any():
            raise ValueError("A state pool must hold at least one day.")
        eligible.setflags(write=False)
        storm_depth.setflags(write=False)
        object.__setattr__(self, "eligible", eligible)
        object.__setattr__(self, "storm_depth", storm_depth)

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of the canonical JSON of the pool's identity."""
        document = {"format": POOL_FORMAT, "name": self.name, "record_fingerprint": self.record_fingerprint,
                    "settings": {key: repr(float(value)) for key, value in sorted(self.settings.items())},
                    "depth_bandwidth": repr(float(self.depth_bandwidth)),
                    "days": hashlib.sha256(np.ascontiguousarray(self.eligible.astype("u1")).tobytes()).hexdigest()}
        if self.depth_bandwidth > 0.0:
            document["depth_units"] = self.depth_units
            document["depths"] = hashlib.sha256(np.ascontiguousarray(np.nan_to_num(self.storm_depth).astype("<f8")).tobytes()).hexdigest()
        text = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(text.encode("ascii")).hexdigest()

    def to_document(self) -> dict[str, Any]:
        """Return the pool's block for ``configuration.event_dependence.state_pool``.

        Returns
        -------
        dict
            The format, name, settings, depth bandwidth and units, day count and fingerprint.
        """
        return {"format": POOL_FORMAT, "name": self.name, "settings": {k: float(v) for k, v in self.settings.items()},
                "depth_bandwidth": float(self.depth_bandwidth), "depth_units": self.depth_units, "days": int(np.count_nonzero(self.eligible)),
                "fingerprint": self.fingerprint}


def _storm_rows(record: StateRecord, storm_ticks: object) -> np.ndarray:
    """Return the row before each storm: the last day strictly before its first rain's stamp, -1 before the record.

    The state at a stamp already holds that step's rain, so a storm whose first rain ends at 00:00 reads the day before.
    """
    return np.searchsorted(record.calendar_ticks, np.asarray(storm_ticks, dtype=np.int64), side="left").astype(np.int64) - 1


def _checked(record: StateRecord, storm_ticks: object, depths: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the rows, depths and ticks of the storms that start by the day after the record's last day, checked."""
    ticks = np.asarray(storm_ticks, dtype=np.int64)
    rows = _storm_rows(record, ticks)
    depth = np.asarray(depths, dtype=np.float64)
    if depth.shape != rows.shape or not np.isfinite(depth).all() or np.any(depth <= 0.0):
        raise ValueError("depths must hold one finite, positive depth per storm.")
    keep = ticks <= record.calendar_ticks[-1] + TICKS_PER_DAY
    return rows[keep], depth[keep], ticks[keep]


def gated_pool(record: StateRecord, storm_ticks: object, depths: object, *, gate_depth: float, gate_days: int) -> StatePool:
    """Return every complete day but those within ``gate_days`` after the start of a storm of at least ``gate_depth``.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    storm_ticks : array_like of int
        The .NET ticks of each storm's first rain step.
    depths : array_like of float
        Each storm's depth.
    gate_depth : float
        The depth from which a storm closes the days after it.
    gate_days : int
        The days closed after the state row before the storm (that row stays open).

    Returns
    -------
    StatePool
        The pool, named ``gated``.

    Raises
    ------
    ValueError
        If the gate is not positive, the depths do not match the storms, or no day stays open.
    """
    days = operator.index(gate_days)
    if days < 1 or not math.isfinite(gate_depth) or gate_depth <= 0.0:
        raise ValueError(f"gate_depth and gate_days must be positive; got {gate_depth!r}, {gate_days!r}.")
    rows, depth, ticks = _checked(record, storm_ticks, depths)
    deep = depth >= gate_depth
    # a storm before the record's first day still closes the days its gate reaches
    before = (record.calendar_ticks[0] - ticks[deep]) // TICKS_PER_DAY
    starts = np.where(rows[deep] < 0, 0, rows[deep] + 1)
    ends = np.where(rows[deep] < 0, days - before, rows[deep] + 1 + days)
    eligible = np.array(record.complete_days(), dtype=bool)
    closed = np.zeros(eligible.size + 1, dtype=np.int64)
    opens = (starts < eligible.size) & (ends > starts)
    np.add.at(closed, starts[opens], 1)
    np.add.at(closed, np.minimum(ends[opens], eligible.size), -1)
    eligible &= np.cumsum(closed[:-1]) == 0
    return StatePool("gated", eligible, np.full(eligible.size, np.nan), record.fingerprint,
                     {"gate_depth": float(gate_depth), "gate_days": float(days)})


def storm_start_pool(record: StateRecord, storm_ticks: object, depths: object, *, floor: float, depth_bandwidth: float = 0.0,
                     depth_units: str = "") -> StatePool:
    """Return the last complete day before the start of each storm of at least ``floor``.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    storm_ticks : array_like of int
        The .NET ticks of each storm's first rain step.
    depths : array_like of float
        Each storm's depth, in the units of the events' ``basin_average_depth``.
    floor : float
        The smallest storm the pool holds.
    depth_bandwidth : float, default 0
        The ln-depth bandwidth of the depth weight; 0 weighs every day alike.
    depth_units : str, default ""
        The depths' units, recorded and hashed with a depth weight; required then.

    Returns
    -------
    StatePool
        The pool, named ``storm-starts`` (``storm-starts-depth`` with a depth weight). Two storms on one day keep the deeper
        depth.

    Raises
    ------
    ValueError
        If the floor or bandwidth is out of its domain, a depth weight has no units, the depths do not match the storms, or no
        storm reaches the floor.
    """
    if not math.isfinite(floor) or floor <= 0.0 or not math.isfinite(depth_bandwidth) or depth_bandwidth < 0.0:
        raise ValueError(f"floor must be positive and depth_bandwidth not negative; got {floor!r}, {depth_bandwidth!r}.")
    if depth_bandwidth > 0.0 and not depth_units:
        raise ValueError("A depth weight compares depths with the events', so depth_units must name their units.")
    rows, depth, _ = _checked(record, storm_ticks, depths)
    inside = rows >= 0
    rows, depth = rows[inside], depth[inside]
    complete = record.complete_days()
    keep = (depth >= floor) & complete[rows]
    storm_depth = np.full(complete.size, np.nan)
    np.fmax.at(storm_depth, rows[keep], depth[keep])
    settings = {"floor": float(floor)}
    if depth_bandwidth > 0.0:
        settings["fallback_depth_days"] = float(FALLBACK_DEPTH_DAYS)
    return StatePool("storm-starts-depth" if depth_bandwidth > 0.0 else "storm-starts", np.isfinite(storm_depth), storm_depth,
                     record.fingerprint, settings, float(depth_bandwidth), depth_units)


def _depth_weights(pool: StatePool, days: np.ndarray, event_depth: float) -> np.ndarray:
    """Return the Gaussian weight in ln depth of each pool day around the event's depth."""
    z = (np.log(pool.storm_depth[days]) - math.log(max(event_depth, 1e-6))) / pool.depth_bandwidth
    return np.exp(-0.5 * z * z)


def _pool_pick(pool: StatePool, days: np.ndarray, probabilities: np.ndarray, year_days: np.ndarray, target_key: int,
              event_depth: float, u: float, keys: np.ndarray) -> tuple[int, bool]:
    """Return the record row one event reads, and whether it fell back on the year's nearest pool day.

    Parameters
    ----------
    pool : StatePool
        The pool.
    days, probabilities : numpy.ndarray
        The window's candidate rows (ascending) and their kernel probabilities, inside the event's water year when one applies.
    year_days : numpy.ndarray
        The pool's rows of the event's water year (every pool row when no year applies).
    target_key : int
        The driver's day-of-year key.
    event_depth : float
        The event's depth (read only with a depth weight): positive, or exactly 0 for a dry event, which takes no
        depth weight (the window's kernel probabilities alone, or the nearest pool day on a fallback).
    u : float
        The event's uniform in [0, 1).
    keys : numpy.ndarray
        The day-of-year key of every record row.

    Returns
    -------
    tuple of (int, bool)
        The row and the fallback flag.

    Raises
    ------
    ValueError
        If the pool holds no day of the year.
    """
    if not (math.isfinite(event_depth) and event_depth >= 0.0):
        raise ValueError(f"A depth-weighted pick needs a finite non-negative event depth; got {event_depth!r}.")
    weighted = pool.depth_bandwidth > 0.0 and event_depth > 0.0
    inside = pool.eligible[days]
    fallback = not inside.any()
    if fallback:
        if year_days.size == 0:
            raise ValueError("The state pool holds no day of the event's water year.")
        delta = np.abs(keys[year_days] - target_key)
        delta = np.minimum(delta, DAYS - delta)
        if weighted:
            rows = year_days[delta <= delta.min() + FALLBACK_DEPTH_DAYS]
            weight = _depth_weights(pool, rows, event_depth)
        else:
            return int(year_days[np.argmin(delta)]), True
    else:
        rows = days[inside]
        weight = probabilities[inside]
        if weighted:
            weight = weight * _depth_weights(pool, rows, event_depth)
    table = np.cumsum(weight)
    if table[-1] <= 0.0:  # every weight underflowed: the event's depth is far from the pool's
        return int(rows[np.argmin(np.abs(np.log(pool.storm_depth[rows]) - math.log(max(event_depth, 1e-6))))]), fallback
    return int(rows[min(int(np.searchsorted(table, u * table[-1], side="right")), rows.size - 1)]), fallback

