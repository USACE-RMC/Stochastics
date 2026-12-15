"""Mutated HEC-HMS meteorologic models (``.met``) and control specifications (``.control``) for one event.

A stochastic HEC-HMS run keeps one meteorologic model and one control specification and rewrites a handful of
keys per event. hms-mutator (``hms/met.go`` and ``hms/control.go``, bfd7459) and hms-runner (6ebfd39) change
these keys and no others:

- in the ``Precip Method Parameters`` block of the ``.met``: ``Precip Grid Name`` (the storm's grid),
  ``Storm Center X-coordinate`` and ``Storm Center Y-coordinate`` (the transposed storm centre, written with
  Go's ``%f``: six decimals), ``Time Shift`` (whole minutes, negative moves the storm later) and ``Time Shift
  Method`` (``NORMALIZE`` or ``SPECIFIED``);
- in the ``Air Temperature Method Parameters`` block: ``Temperature Grid Name`` (hms-runner only), and here,
  by default, the precipitation grid name and time shift, so the temperature moves with the storm;
- in the ``.control``: ``Start Date`` (``d MMMM yyyy``) and ``Start Time`` (``HH:mm``), and here also ``End Date``
  and ``End Time`` when an end is given.

``rewrite_met`` and ``rewrite_control`` change exactly those lines and keep every other byte of the source,
line endings included, so a call that changes nothing returns the source unchanged. A key the block lacks is
added just before the block's ``End:`` line, in hms-mutator's order (storm centre X, Y, time shift, method).
hms-mutator rebuilds the whole file instead: it adds a blank line before the precipitation block, moves any
block that follows it in front of it, drops a temperature block of two lines or fewer, and its control writer
adds a line break at the end of the file. Those layout changes carry no meaning and are not reproduced; the
reference page lists them, and the tests check the changed lines byte for byte against hms-mutator's output.

The DSS reference of the event lives in the ``.grid`` (``stochastics.exports.hms_grid.write_event_grid``).
``rewrite_met`` also rewrites the ``Bias Grid Name`` of a normalized storm's precipitation block.

A Mode 2 event runs through HEC-HMS on gages instead of grids: ``rewrite_subbasin_gages`` points each sub-basin of a
Specified-Hyetograph meteorologic model (HEC-HMS writes it ``Specified Average``) at the event's precipitation gage,
``write_specified_hyetograph_met`` writes such a model from nothing, and ``mode2_control_window`` gives the control
window the gage series covers.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

from stochastics.exports.hms_grid import hms_date_text, hms_time_text

__all__ = [
    "TIME_SHIFT_METHODS",
    "control_end",
    "mode2_control_window",
    "read_control_start",
    "rewrite_control",
    "rewrite_met",
    "rewrite_subbasin_gages",
    "time_shift_minutes",
    "write_specified_hyetograph_met",
]

TIME_SHIFT_METHODS = ("NORMALIZE", "SPECIFIED")
"""The ``Time Shift Method`` values hms-mutator writes."""

_PRECIP_BLOCK = "Precip Method Parameters:"
_TEMPERATURE_BLOCK = "Air Temperature Method Parameters:"
_BLOCK_END = "End:"
_PRECIP_GRID_NAME = "     Precip Grid Name: "
_TEMPERATURE_GRID_NAME = "     Temperature Grid Name: "
_CENTER_X = "     Storm Center X-coordinate: "
_CENTER_Y = "     Storm Center Y-coordinate: "
_BIAS_GRID_NAME = "     Bias Grid Name: "
_TIME_SHIFT = "     Time Shift: "
_TIME_SHIFT_METHOD = "     Time Shift Method: "
_START_DATE = "     Start Date: "
_START_TIME = "     Start Time: "
_END_DATE = "     End Date: "
_END_TIME = "     End Time: "
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")


def _split(text: str) -> list[tuple[str, str]]:
    """Split text into (content, line ending) pairs; joining them gives the text back exactly."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string; got {type(text).__name__}.")
    pairs = []
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        pairs.append((content, line[len(content):]))
    return pairs


def _join(pairs: list[tuple[str, str]]) -> str:
    """Join (content, line ending) pairs."""
    return "".join(content + ending for content, ending in pairs)


def _block(pairs: list[tuple[str, str]], start_keyword: str) -> tuple[int, int] | None:
    """Return the indices of the first block opening with ``start_keyword`` and of its ``End:`` line."""
    for begin, (content, _) in enumerate(pairs):
        if start_keyword in content:
            for end in range(begin + 1, len(pairs)):
                if _BLOCK_END in pairs[end][0]:
                    return begin, end
            raise ValueError(f"the {start_keyword!r} block has no {_BLOCK_END!r} line.")
    return None


def _ending(pairs: list[tuple[str, str]], index: int) -> str:
    """Return the line ending to give a line added before ``pairs[index]``: its predecessor's, else CRLF."""
    for back in range(index - 1, -1, -1):
        if pairs[back][1]:
            return pairs[back][1]
    return "\r\n"


def _single_line(value: str, name: str) -> str:
    """Refuse a value with a line break."""
    text = str(value)
    if "\n" in text or "\r" in text:
        raise ValueError(f"{name} must be a single line; got {text!r}.")
    return text


def _format_center(value: float, name: str) -> str:
    """Go's ``fmt.Sprintf("%f", value)``: six decimals, correctly rounded (Python's ``.6f`` is the same)."""
    number = float(value)
    if number != number or abs(number) == float("inf"):
        raise ValueError(f"{name} must be finite; got {number!r}.")
    return f"{number:.6f}"


def _replace(pairs: list[tuple[str, str]], span: tuple[int, int], keyword: str, value: str) -> bool:
    """Rewrite every line of the block holding ``keyword`` as ``keyword + value``; return whether one did."""
    hit = False
    for index in range(span[0] + 1, span[1]):
        if keyword in pairs[index][0]:
            pairs[index] = (keyword + value, pairs[index][1])
            hit = True
    return hit


def _time_shift(pairs: list[tuple[str, str]], span: tuple[int, int], normalize: bool, minutes: int) -> list[str]:
    """hms-mutator's ``UpdatePrecipTimeShift`` on one block; return the lines to add before its ``End:``."""
    method = "NORMALIZE" if normalize else "SPECIFIED"
    shift_found = method_found = False
    for index in range(span[0] + 1, span[1]):
        content = pairs[index][0]
        if _TIME_SHIFT in content:
            pairs[index] = (_TIME_SHIFT + str(minutes), pairs[index][1])
            shift_found = True
        elif _TIME_SHIFT_METHOD in content:
            pairs[index] = (_TIME_SHIFT_METHOD + method, pairs[index][1])
            method_found = True
    added = []
    if not shift_found and not normalize:
        added.append(_TIME_SHIFT + str(minutes))
    if not method_found:
        added.append(_TIME_SHIFT_METHOD + method)
    return added


def _insert(pairs: list[tuple[str, str]], span: tuple[int, int], lines: list[str]) -> None:
    """Insert lines before the block's ``End:`` with the line ending of the line before it."""
    if lines:
        ending = _ending(pairs, span[1])
        pairs[span[1]:span[1]] = [(line, ending) for line in lines]


def rewrite_met(
    text: str,
    *,
    precipitation_grid_name: str | None = None,
    storm_center_x: float | None = None,
    storm_center_y: float | None = None,
    normalize_time_shift: bool | None = None,
    time_shift_minutes: int | None = None,
    shift_temperature: bool = True,
    temperature_grid_name: str | None = None,
    bias_grid_name: str | None = None,
    meteorology_name: str | None = None,
) -> str:
    """Rewrite the event keys of a HEC-HMS meteorologic model and keep every other byte.

    By default the temperature follows the precipitation (the same storm and placement give one coherent
    field): when the model has an ``Air Temperature Method Parameters`` block,
    its ``Temperature Grid Name`` takes the precipitation grid name and its time shift takes the precipitation
    time shift. hms-mutator leaves the temperature block alone (its ``UpdateTempTimeShift`` has no caller);
    ``shift_temperature=False`` does the same.

    Parameters
    ----------
    text : str
        The ``.met`` text (read it with ``newline=""`` so CRLF survives).
    precipitation_grid_name : str, optional
        The new ``Precip Grid Name`` (hms-mutator's ``UpdateStormName``); every such line of the precipitation
        block is rewritten, none is added.
    storm_center_x, storm_center_y : float, optional
        The transposed storm centre, both or neither (``UpdateStormCenter``), in the projection of the grid's
        storm centres; written with six decimals.
    normalize_time_shift : bool, optional
        Apply hms-mutator's ``UpdatePrecipTimeShift``: ``Time Shift Method`` becomes ``NORMALIZE`` (True) or
        ``SPECIFIED`` (False), an existing ``Time Shift`` line takes ``time_shift_minutes``, and a missing one is
        added only when the method is ``SPECIFIED``. Omitted, the time-shift keys are left alone.
    time_shift_minutes : int, optional
        The shift in whole minutes (``time_shift_minutes`` the function computes it); required with
        ``normalize_time_shift``.
    shift_temperature : bool, default True
        Give the temperature block the precipitation grid name and time shift.
    temperature_grid_name : str, optional
        The ``Temperature Grid Name`` to write instead of the precipitation grid name (hms-runner writes the
        storm name); never added.
    bias_grid_name : str, optional
        The ``Bias Grid Name`` of the precipitation block: the grid HEC-HMS multiplies a normalized storm by
        (the Duwamish model's ``SST_normalized.met`` names one). It must be the grid the catalog's storms were
        divided by; the caller checks that identity. Added before the block's ``End:`` when the block has none.
    meteorology_name : str, optional
        The name on the first line, ``Meteorology: <name>``. HEC-HMS refuses a meteorologic model whose name is not
        the one the project lists (ERROR 20398), so a model staged under another name is renamed here (the
        Duwamish project's ``SST_normalized.met`` says ``SST normalized`` and runs as ``SST``).

    Returns
    -------
    str
        The rewritten text.

    Raises
    ------
    ValueError
        If the model has no precipitation block, a value holds a line break, only one storm-centre coordinate
        is given, or a time shift is incomplete.
    """
    pairs = _split(text)
    if meteorology_name is not None:
        if not pairs or not pairs[0][0].startswith("Meteorology: "):
            raise ValueError("the meteorologic model's first line is not 'Meteorology: <name>'.")
        pairs[0] = ("Meteorology: " + _single_line(meteorology_name, "meteorology_name"), pairs[0][1])
    precipitation = _block(pairs, _PRECIP_BLOCK)
    if precipitation is None:
        raise ValueError(f"the meteorologic model has no {_PRECIP_BLOCK!r} block.")
    if (storm_center_x is None) != (storm_center_y is None):
        raise ValueError("storm_center_x and storm_center_y must both be given or both be omitted.")
    if (normalize_time_shift is None) != (time_shift_minutes is None):
        raise ValueError("normalize_time_shift and time_shift_minutes must both be given or both be omitted.")
    minutes = 0
    if time_shift_minutes is not None:
        minutes = int(time_shift_minutes)
        if minutes != time_shift_minutes:
            raise ValueError(f"time_shift_minutes must be a whole number; got {time_shift_minutes!r}.")
    added: list[str] = []
    if precipitation_grid_name is not None:
        _replace(pairs, precipitation, _PRECIP_GRID_NAME,
                 _single_line(precipitation_grid_name, "precipitation_grid_name"))
    if storm_center_x is not None:
        x_text = _format_center(storm_center_x, "storm_center_x")
        y_text = _format_center(storm_center_y, "storm_center_y")  # type: ignore[arg-type]
        if not _replace(pairs, precipitation, _CENTER_X, x_text):
            added.append(_CENTER_X + x_text)
        if not _replace(pairs, precipitation, _CENTER_Y, y_text):
            added.append(_CENTER_Y + y_text)
    if normalize_time_shift is not None:
        added += _time_shift(pairs, precipitation, bool(normalize_time_shift), minutes)
    if bias_grid_name is not None:
        bias = _single_line(bias_grid_name, "bias_grid_name")
        if not _replace(pairs, precipitation, _BIAS_GRID_NAME, bias):
            added.append(_BIAS_GRID_NAME + bias)
    _insert(pairs, precipitation, added)
    name = temperature_grid_name if temperature_grid_name is not None else (
        precipitation_grid_name if shift_temperature else None)
    temperature = _block(pairs, _TEMPERATURE_BLOCK)
    if temperature is not None:
        if name is not None:
            _replace(pairs, temperature, _TEMPERATURE_GRID_NAME, _single_line(name, "temperature_grid_name"))
        if shift_temperature and normalize_time_shift is not None:
            _insert(pairs, temperature, _time_shift(pairs, temperature, bool(normalize_time_shift), minutes))
    return _join(pairs)


def time_shift_minutes(control_start: datetime, grid_start: datetime, *, additional_minutes: int = 0) -> int:
    """Return hms-mutator's precipitation ``Time Shift``: the grid start minus the control start, in minutes.

    ``math.Round(-controlStart.Sub(gridStart).Minutes()) + additional``: rounded half away from zero, so a grid
    that starts before the control window gets a negative shift, which HEC-HMS reads as moving the storm later.

    Parameters
    ----------
    control_start : datetime.datetime
        The control specification's start (``read_control_start``).
    grid_start : datetime.datetime
        The first DSS record's start (``stochastics.exports.hms_grid.grid_start_datetime``).
    additional_minutes : int, default 0
        The user-specified additional offset of hms-mutator.

    Returns
    -------
    int
        The shift in whole minutes.
    """
    for value, name in ((control_start, "control_start"), (grid_start, "grid_start")):
        if not isinstance(value, datetime):
            raise TypeError(f"{name} must be a datetime.datetime; got {type(value).__name__}.")
    delta = grid_start - control_start
    microseconds = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    whole, remainder = divmod(abs(microseconds), 60_000_000)
    if 2 * remainder >= 60_000_000:
        whole += 1
    return (whole if microseconds >= 0 else -whole) + int(additional_minutes)


def _parse_control_date(date_text: str, time_text: str) -> datetime:
    """Parse ``d MMMM yyyy`` and ``HH:mm`` (Go layout ``2 January 2006 15:04``), with 24:00 as next midnight."""
    parts = date_text.split(" ")
    if len(parts) != 3 or parts[1] not in _MONTHS or not parts[0].isdigit() or not parts[2].isdigit():
        raise ValueError(f"the control date must be 'd MMMM yyyy'; got {date_text!r}.")
    if len(time_text) != 5 or time_text[2] != ":" or not (time_text[:2] + time_text[3:]).isdigit():
        raise ValueError(f"the control time must be 'HH:mm'; got {time_text!r}.")
    day = datetime(int(parts[2]), _MONTHS.index(parts[1]) + 1, int(parts[0]))
    hour, minute = int(time_text[:2]), int(time_text[3:])
    if hour == 24 and minute == 0:
        return day + timedelta(days=1)
    return day.replace(hour=hour, minute=minute)


def read_control_start(text: str) -> datetime:
    """Read the start of a HEC-HMS control specification, ``24:00`` read as midnight ending that day.

    Parameters
    ----------
    text : str
        The ``.control`` text.

    Returns
    -------
    datetime.datetime
        The naive start.

    Raises
    ------
    ValueError
        If the start date or time is missing or malformed.
    """
    date_text = time_text = None
    for content, _ in _split(text):
        if _START_DATE in content:
            date_text = content.split(_START_DATE, 1)[1]
        if _START_TIME in content:
            time_text = content.split(_START_TIME, 1)[1]
    if date_text is None or time_text is None:
        raise ValueError("the control specification has no Start Date or Start Time.")
    return _parse_control_date(date_text, time_text)


def control_end(start: datetime, duration_hours: int) -> datetime:
    """Return the end of a control window that simulates ``duration_hours`` whole hours from ``start``.

    The ``end`` of ``rewrite_control`` for a simulation of the storm's duration (or a longer one).

    Parameters
    ----------
    start : datetime.datetime
        The control start.
    duration_hours : int
        The simulated hours, positive.

    Returns
    -------
    datetime.datetime
        ``start + duration_hours`` hours.

    Raises
    ------
    TypeError
        If ``start`` is not a datetime, or ``duration_hours`` is not an integer (or is a boolean).
    ValueError
        If ``duration_hours`` is not positive.
    """
    if not isinstance(start, datetime):
        raise TypeError(f"start must be a datetime.datetime; got {type(start).__name__}.")
    if isinstance(duration_hours, bool):
        raise TypeError("duration_hours must be an integer, not a boolean.")
    try:
        hours = operator.index(duration_hours)
    except TypeError:
        raise TypeError(f"duration_hours must be an integer; got {duration_hours!r}.") from None
    if hours < 1:
        raise ValueError(f"duration_hours must be positive; got {hours}.")
    return start + timedelta(hours=hours)


def rewrite_control(text: str, *, start: datetime, end: datetime | None = None) -> str:
    """Rewrite the time window of a HEC-HMS control specification and keep every other byte.

    The start is written as hms-mutator's ``AddHoursToStart`` writes it: ``d MMMM yyyy`` and ``HH:mm``, midnight
    as ``00:00`` of the new day. Every line holding the start (or end) keyword is rewritten; none is added.

    Parameters
    ----------
    text : str
        The ``.control`` text (read it with ``newline=""``).
    start : datetime.datetime
        The new start.
    end : datetime.datetime, optional
        The new end; the end lines are left alone when omitted.

    Returns
    -------
    str
        The rewritten text.

    Raises
    ------
    ValueError
        If the control specification has no ``Start Date`` line, or ``end`` precedes ``start``.
    """
    if not isinstance(start, datetime):
        raise TypeError(f"start must be a datetime.datetime; got {type(start).__name__}.")
    if end is not None:
        if not isinstance(end, datetime):
            raise TypeError(f"end must be a datetime.datetime; got {type(end).__name__}.")
        if end < start:
            raise ValueError(f"end ({end}) precedes start ({start}).")
    pairs = _split(text)
    keys = {_START_DATE: hms_date_text(start), _START_TIME: hms_time_text(start, seconds=False)}
    if end is not None:
        keys.update({_END_DATE: hms_date_text(end), _END_TIME: hms_time_text(end, seconds=False)})
    if not any(_START_DATE in content for content, _ in pairs):
        raise ValueError("the control specification has no Start Date line.")
    for index, (content, ending) in enumerate(pairs):
        for keyword, value in keys.items():
            if keyword in content:
                pairs[index] = (keyword + value, ending)
                content = keyword + value
    return _join(pairs)



# -- the Specified-Hyetograph meteorologic model (Mode 2 through HEC-HMS) ------------------------------------------

_SUBBASIN_BLOCK = "Subbasin: "
_SUBBASIN_GAGE = "     Gage: "
_SPECIFIED_AVERAGE = "Specified Average"
_UNIT_SYSTEMS = ("English", "Metric")


def _precipitation_method(pairs: list[tuple[str, str]]) -> str | None:
    """Return the ``Precipitation Method`` of the ``Meteorology`` block, or None."""
    for content, _ in pairs:
        if content.rstrip() == _BLOCK_END:
            return None
        if content.startswith("     Precipitation Method: "):
            return content.removeprefix("     Precipitation Method: ").rstrip()
    return None


def rewrite_subbasin_gages(text: str, gages: Mapping[str, str], *, require_all: bool = True) -> str:
    """Point each sub-basin of a Specified-Hyetograph meteorologic model at a new precipitation gage.

    HEC-HMS writes its Specified Hyetograph method as ``Precipitation Method: Specified Average`` and gives every
    sub-basin a ``Subbasin: <name>`` block whose ``Gage:`` line names its precipitation gage (HEC-HMS 4.13 and 4.14
    models, the Blakely RRFT model in 4.3). A Mode 2 event through HEC-HMS keeps the model's meteorologic model and
    points each sub-basin at the event's gage (``stochastics.exports.hms_gage.write_gage_file`` over the series of
    ``stochastics.exports.dss.write_gage_series``): only those lines change, every other byte is kept.

    Parameters
    ----------
    text : str
        The ``.met`` text (read with ``newline=""``).
    gages : collections.abc.Mapping
        Sub-basin name to its new gage name.
    require_all : bool, default True
        Refuse a sub-basin block of the model that ``gages`` does not name.

    Returns
    -------
    str
        The rewritten text.

    Raises
    ------
    ValueError
        If the model's precipitation method is not ``Specified Average``, ``gages`` names a sub-basin the model lacks,
        a name holds a line break, a named block has no ``Gage:`` line, or (``require_all``) a block is not named.
    """
    pairs = _split(text)
    method = _precipitation_method(pairs)
    if method != _SPECIFIED_AVERAGE:
        raise ValueError(f"the meteorologic model's precipitation method is {method!r}; a hyetograph gage model is "
                         f"{_SPECIFIED_AVERAGE!r} (HEC-HMS's Specified Hyetograph).")
    wanted = {_single_line(name, "sub-basin name"): _single_line(gage, "gage name") for name, gage in gages.items()}
    seen: set[str] = set()
    current: str | None = None
    found_gage = False
    for position, (content, ending) in enumerate(pairs):
        if current is None and content.startswith(_SUBBASIN_BLOCK):
            current, found_gage = content.removeprefix(_SUBBASIN_BLOCK).rstrip(), False
            seen.add(current)
            if require_all and current not in wanted:
                raise ValueError(f"sub-basin {current!r} of the model is not named in gages.")
            continue
        if current is None:
            continue
        if content.rstrip() == _BLOCK_END:
            if current in wanted and not found_gage:
                raise ValueError(f"sub-basin {current!r} has no Gage line to rewrite.")
            current = None
            continue
        if current in wanted and content.startswith(_SUBBASIN_GAGE):
            pairs[position] = (_SUBBASIN_GAGE + wanted[current], ending)
            found_gage = True
    missing = sorted(set(wanted) - seen)
    if missing:
        raise ValueError(f"gages names {missing[0]!r}, which the meteorologic model has no Subbasin block for.")
    return _join(pairs)


def write_specified_hyetograph_met(name: str, subbasin_gages: Mapping[str, str], *, modified: datetime,
                                   unit_system: str = "English", version: str = "4.13",
                                   basin_models: Sequence[str] = (), line_ending: str = "\r\n") -> str:
    """Write a Specified-Hyetograph meteorologic model: one precipitation gage per sub-basin, nothing else.

    The layout is the one HEC-HMS 4.13 writes (the routing verification project's ``Met_2.met``): the
    ``Meteorology`` block (version, unit system, ``Set Missing Data to Default: No``, ``Precipitation Method:
    Specified Average`` and every other method ``None``, then the ``Use Basin Model`` lines), the ``Precip Method
    Parameters: Specified Average`` block (``Allow Depth Override: No``), then one ``Subbasin:`` block per sub-basin
    with its ``Gage:``, in the order given; blocks joined by one blank line, CRLF, a line break after the last
    ``End:``. For a model whose meteorologic model holds more (temperature, evapotranspiration), rewrite its gages
    with ``rewrite_subbasin_gages`` instead.

    Parameters
    ----------
    name : str
        The meteorologic model's name.
    subbasin_gages : collections.abc.Mapping
        Sub-basin name to its precipitation gage name.
    modified : datetime.datetime
        The modified date and time written on every block (the caller's, so the file is deterministic).
    unit_system : {"English", "Metric"}, default "English"
        The model's unit system.
    version : str, default "4.13"
        The ``Version`` line.
    basin_models : sequence of str, optional
        The basin models the meteorologic model is used with (``Use Basin Model`` lines).
    line_ending : {"\\r\\n", "\\n"}, default "\\r\\n"
        The line ending.

    Returns
    -------
    str
        The file text (write it with ``newline=""``).

    Raises
    ------
    TypeError
        If ``modified`` is not a datetime.
    ValueError
        If no sub-basin is given, a name holds a line break, or the unit system or line ending is unknown.
    """
    if not subbasin_gages:
        raise ValueError("a hyetograph meteorologic model needs at least one sub-basin.")
    if unit_system not in _UNIT_SYSTEMS:
        raise ValueError(f"unit_system must be one of {_UNIT_SYSTEMS}; got {unit_system!r}.")
    if line_ending not in ("\r\n", "\n"):
        raise ValueError(f"line_ending must be CRLF or LF; got {line_ending!r}.")
    if not isinstance(modified, datetime):
        raise TypeError(f"modified must be a datetime.datetime; got {type(modified).__name__}.")
    stamp = [f"     Last Modified Date: {hms_date_text(modified)}",
             f"     Last Modified Time: {hms_time_text(modified)}"]
    header = [f"Meteorology: {_single_line(name, 'name')}", *stamp, f"     Version: {_single_line(version, 'version')}",
              f"     Unit System: {unit_system}", "     Set Missing Data to Default: No",
              f"     Precipitation Method: {_SPECIFIED_AVERAGE}", "     Air Temperature Method: None",
              "     Atmospheric Pressure Method: None", "     Dew Point Method: None", "     Wind Speed Method: None",
              "     Shortwave Radiation Method: None", "     Longwave Radiation Method: None",
              "     Snowmelt Method: None", "     Evapotranspiration Method: No Evapotranspiration",
              *(f"     Use Basin Model: {_single_line(model, 'basin model')}" for model in basin_models), "End:"]
    blocks = [header, [f"Precip Method Parameters: {_SPECIFIED_AVERAGE}", *stamp, "     Allow Depth Override: No",
                       "End:"]]
    for subbasin, gage in subbasin_gages.items():
        blocks.append([f"{_SUBBASIN_BLOCK}{_single_line(subbasin, 'sub-basin name')}", *stamp,
                       f"{_SUBBASIN_GAGE}{_single_line(gage, 'gage name')}", "End:"])
    return (line_ending + line_ending).join(line_ending.join(block) for block in blocks) + line_ending


def mode2_control_window(window_start: datetime, steps: int, *, interval_hours: int = 1) -> tuple[datetime, datetime]:
    """Return the control window of a Mode 2 event run through HEC-HMS: the window its hyetograph gages cover.

    ``stochastics.exports.dss.write_gage_series`` stamps value ``t`` at ``window_start + (t + 1) * interval``, the
    depth of the interval ending there (``PER-CUM``), so the series covers ``window_start`` to ``window_start +
    steps * interval``. The control specification runs exactly that window (``rewrite_control(text, start=...,
    end=...)``): HEC-HMS then reads every value and nothing outside it. A recession after the storm is covered by
    padding the hyetograph with zero steps, which keeps the rule.

    Parameters
    ----------
    window_start : datetime.datetime
        The start of the first interval, a naive whole hour on an interval boundary.
    steps : int
        The number of hyetograph values, at least one.
    interval_hours : int, default 1
        The gage interval, one of the DSS intervals ``write_gage_series`` writes (1, 2, 3, 4, 6, 8 or 12 hours).

    Returns
    -------
    tuple of datetime.datetime
        The control start and end.

    Raises
    ------
    ValueError
        If the start is not a naive whole hour on an interval boundary, ``steps`` is below one, or the interval is
        not a gage interval.
    """
    from stochastics.exports.dss import _GAGE_INTERVAL_HOURS, _integer, _whole_hour

    start = _whole_hour(window_start, "window_start")
    count = _integer(steps, "steps", 1)
    interval = _integer(interval_hours, "interval_hours", 1)
    if interval not in _GAGE_INTERVAL_HOURS:
        raise ValueError(f"interval_hours must be one of {_GAGE_INTERVAL_HOURS}; got {interval}.")
    if start.hour % interval != 0:
        raise ValueError(f"window_start {start.isoformat()} is not on a {interval}-hour boundary.")
    return start, start + timedelta(hours=count * interval)
