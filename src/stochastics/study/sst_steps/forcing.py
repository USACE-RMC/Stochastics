"""An hourly sub-basin forcing record: precipitation and temperature on one UTC calendar, written by the Stochastics basin-series chain.

A record is a ``.json`` description beside a ``.npz`` of arrays. Its calendar ticks are interval starts; the value of step ``i`` belongs to
the hour ending at ``tick[i] + 1 h``, the HEC-HMS end-of-interval stamp, so the simulation's first step is the first tick
plus one hour. ``load_record`` checks the NPZ bytes against the recorded ``arrays_sha256`` before use and returns the record's fingerprint
for provenance.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["ForcingRecord", "Gap", "gap_runs", "interpolate_gap", "load_record"]

TICKS_PER_HOUR = 36_000_000_000
TICKS_AT_UNIX_EPOCH = 621_355_968_000_000_000


@dataclass(frozen=True)
class ForcingRecord:
    """Hourly sub-basin precipitation and temperature on the simulation's step grid.

    Parameters
    ----------
    first_step_ticks : int
        .NET ticks (UTC) of the first step's end-of-interval stamp.
    subbasins : tuple of str
        The sub-basin columns.
    precipitation : numpy.ndarray
        Step depths (inches), shape ``(steps, subbasins)``.
    temperature : numpy.ndarray
        Step air temperature (°F), shape ``(steps, subbasins)``.
    fingerprint : str
        The source record's fingerprint.
    arrays_sha256 : str
        The SHA-256 of the source NPZ bytes.
    gaps : tuple of Gap
        The runs of missing hours and how they were filled. Default none.
    corrections : str
        What the hourly corrections changed; empty for the record as found. Default empty.
    """

    first_step_ticks: int
    subbasins: tuple[str, ...]
    precipitation: np.ndarray
    temperature: np.ndarray
    fingerprint: str
    arrays_sha256: str
    gaps: tuple = ()
    corrections: str = ""

    @property
    def steps(self) -> int:
        """The number of hourly steps."""
        return int(self.precipitation.shape[0])

    def stamps(self) -> np.ndarray:
        """Return the end-of-interval stamp of every step.

        Returns
        -------
        numpy.ndarray
            ``datetime64[s]`` stamps, UTC, one per step.
        """
        start = np.datetime64((self.first_step_ticks - TICKS_AT_UNIX_EPOCH) // 10_000_000, "s")
        return start + np.arange(self.steps) * np.timedelta64(3600, "s")

    def window(self, first: np.datetime64, last: np.datetime64) -> ForcingRecord:
        """Return the steps whose stamps lie in ``[first, last]`` (UTC).

        Parameters
        ----------
        first, last : numpy.datetime64
            The window's first and last stamps, inclusive, UTC.

        Returns
        -------
        ForcingRecord
            The window's steps, with the gaps that overlap it.

        Raises
        ------
        ValueError
            If the window holds no step of the record.
        """
        stamps = self.stamps()
        keep = np.flatnonzero((stamps >= np.datetime64(first, "s")) & (stamps <= np.datetime64(last, "s")))
        if keep.size == 0:
            raise ValueError("The window holds no step of the record.")
        i, j = int(keep[0]), int(keep[-1]) + 1
        gaps = tuple(g for g in self.gaps if stamps[i] <= g.first_stamp + np.timedelta64(3600 * (g.hours - 1), "s")
                     and g.first_stamp <= stamps[j - 1])
        return ForcingRecord(self.first_step_ticks + i * TICKS_PER_HOUR, self.subbasins,
                             self.precipitation[i:j], self.temperature[i:j], self.fingerprint, self.arrays_sha256, gaps,
                             self.corrections)

    def basin_average(self, areas: dict[str, float]) -> np.ndarray:
        """Return the area-weighted basin-average precipitation of every step.

        Parameters
        ----------
        areas : dict of str to float
            Each sub-basin's area, any one unit.

        Returns
        -------
        numpy.ndarray
            The basin-average depth of each step, inches.
        """
        if any(name not in areas for name in self.subbasins):
            raise ValueError("areas must include every sub-basin.")
        weights = _area_shares([areas[name] for name in self.subbasins], len(self.subbasins))
        return self.precipitation @ weights


def _area_shares(weights: object, count: int) -> np.ndarray:
    """Return finite non-negative areas as shares of their total."""
    areas = np.asarray(weights, dtype=np.float64)
    if areas.shape != (count,) or not np.all(np.isfinite(areas) & (areas >= 0.)) or not areas.any():
        raise ValueError("Area weights must be finite, non-negative and have a positive sum.")
    with np.errstate(over="ignore"):
        total = areas.sum()
    if np.isfinite(total):
        return areas / total
    # The total overflowed: the shares depend on the relative areas alone.
    scaled = areas / areas.max()
    return scaled / scaled.sum()


def load_record(path: Path) -> ForcingRecord:
    """Load and check a forcing record.

    Parameters
    ----------
    path : pathlib.Path
        The record's ``.json``, with its ``.npz`` beside it.

    Returns
    -------
    ForcingRecord
        The record, missing rain set to zero and missing temperature interpolated. An invalid row flag
        affects every sub-basin. Within a valid row only non-finite components are filled.

    Raises
    ------
    FileNotFoundError
        If the record files are absent.
    ValueError
        If the NPZ bytes do not match ``arrays_sha256``, the layout is not the expected one, or
        a value is missing.
    """
    path = Path(path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    data = path.with_suffix(".npz").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != meta["arrays_sha256"]:
        raise ValueError(f"The forcing NPZ digest {digest} does not match the record's {meta['arrays_sha256']}.")
    if float(meta["step_hours"]) != 1.0 or meta.get("time_basis") != "utc":
        raise ValueError("The forcing record is not an hourly UTC record.")
    names = list(meta["series"])
    if not all(isinstance(name, str) for name in names) or len(names) != len(set(names)):
        raise ValueError("The forcing series names must be unique strings.")
    columns = meta["columns"]
    if columns["precipitation"] != columns["temperature"]:
        raise ValueError("The precipitation and temperature columns differ.")
    if meta["units"]["precipitation"] != "in" or meta["units"]["temperature"] != "degF":
        raise ValueError("The forcing record must carry inches and degrees Fahrenheit.")
    labels = columns["precipitation"]
    if (not isinstance(labels, list) or not labels or not all(isinstance(label, str) and label.strip() for label in labels)
            or len(labels) != len(set(labels))):
        raise ValueError("The forcing columns need distinct nonempty sub-basin names.")
    arrays = np.load(io.BytesIO(data), allow_pickle=False)
    p_index, t_index = names.index("precipitation"), names.index("temperature")
    with arrays:
        try:
            precipitation = np.array(arrays[f"values_{p_index}"], dtype=np.float64)
            temperature = np.array(arrays[f"values_{t_index}"], dtype=np.float64)
            ticks = arrays["calendar_ticks"]
            p_valid, t_valid = arrays[f"valid_{p_index}"], arrays[f"valid_{t_index}"]
        except KeyError as exc:
            raise ValueError(f"Missing forcing array {exc}.") from exc
    if (ticks.ndim != 1 or not ticks.size or ticks.dtype.kind not in "iu" or int(ticks.min()) < 0
            or int(ticks.max()) > 3155378975999999999 - TICKS_PER_HOUR
            or not np.all(np.diff(ticks.astype(np.int64)) == TICKS_PER_HOUR)):
        raise ValueError("The forcing calendar is not regular hourly with integer calendar_ticks.")
    shape = (ticks.size, len(labels))
    if precipitation.shape != shape or temperature.shape != shape:
        raise ValueError(f"Both forcing variables must have shape {shape}, one row per tick and column per sub-basin.")
    for valid in (p_valid, t_valid):
        if valid.shape != ticks.shape or valid.dtype.kind not in "biu" or not np.all(np.isin(valid, [0, 1])):
            raise ValueError("Forcing validity masks must hold one flag per hour.")
    first = int(ticks[0]) + TICKS_PER_HOUR
    gaps = []
    # A false flag invalidates the entire row. Within a valid row only the missing components need filling.
    p_missing = ~p_valid.astype(bool)[:, None] | ~np.isfinite(precipitation)
    for lo, hi in gap_runs(p_missing.any(axis=1)):
        gaps.append(Gap("precipitation", _stamp(first, lo), hi - lo + 1, "missing sub-basin values set to zero"))
    precipitation[p_missing] = 0.0
    t_missing = ~t_valid.astype(bool)[:, None] | ~np.isfinite(temperature)
    if t_missing[[0, -1]].any():
        raise ValueError("The forcing temperature is missing at the record's first or last hour.")
    for column in np.flatnonzero(t_missing.any(axis=0)):
        for lo, hi in gap_runs(t_missing[:, column]):
            block = temperature[lo - 1:hi + 2, column:column + 1]
            block[:] = interpolate_gap(block)
    for lo, hi in gap_runs(t_missing.any(axis=1)):
        gaps.append(Gap("temperature", _stamp(first, lo), hi - lo + 1,
                        "linearly interpolated per sub-basin (Numerics TimeSeries.InterpolateMissingData)"))
    return ForcingRecord(first, tuple(columns["precipitation"]), precipitation, temperature,
                         str(meta["fingerprint"]), digest, tuple(gaps))


@dataclass(frozen=True)
class Gap:
    """One run of missing hours in the forcing record and how it was filled.

    Parameters
    ----------
    variable : str
        ``precipitation`` or ``temperature``.
    first_stamp : numpy.datetime64
        The first missing step's end-of-interval stamp (UTC).
    hours : int
        The run length.
    fill : str
        How the hours were filled.
    """

    variable: str
    first_stamp: np.datetime64
    hours: int
    fill: str


def _stamp(first_ticks: int, index: int) -> np.datetime64:
    """Return the stamp of step ``index`` of a record whose first stamp is ``first_ticks``."""
    return np.datetime64((first_ticks - TICKS_AT_UNIX_EPOCH) // 10_000_000 + 3600 * int(index), "s")


def gap_runs(missing: np.ndarray) -> list[tuple[int, int]]:
    """Return the first and last index of every run of True.

    Parameters
    ----------
    missing : numpy.ndarray
        Booleans, one per step.

    Returns
    -------
    list of tuple of int
        ``(first, last)`` of each run, inclusive, in order.
    """
    index = np.flatnonzero(missing)
    if index.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(index) != 1)
    starts = np.concatenate(([index[0]], index[breaks + 1]))
    ends = np.concatenate((index[breaks], [index[-1]]))
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def interpolate_gap(block: np.ndarray) -> np.ndarray:
    """Return a block with its interior rows linearly interpolated between its first and last rows.

    Parameters
    ----------
    block : numpy.ndarray
        ``(rows, columns)``; the first and last rows are present.

    Returns
    -------
    numpy.ndarray
        A copy, each column interpolated through Numerics ``TimeSeries.InterpolateMissingData``.
    """
    from pynumerics.timeseries import TimeInterval, TimeSeries

    out = np.array(block, dtype=np.float64)
    out[1:-1] = np.nan
    for column in range(out.shape[1]):
        series = TimeSeries(out[:, column], TimeInterval.ONE_HOUR, start=np.datetime64("2000-01-01T00:00", "m"))
        series.interpolate_missing_data(int(out.shape[0]))
        out[:, column] = series.values
    return out
