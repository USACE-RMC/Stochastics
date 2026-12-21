"""Initial conditions of storm-transposition events, resampled coherently from a continuous-simulation state record.

Every event of a storm-transposition recipe has a driver date D, its catalog storm's ``storm_date`` (driver source
``catalog``). ``add_initial_conditions`` draws, per event, **one** resampled date D' from a seasonal
window around D across every year of a state record (``stochastics.records.states``), and every initial-condition
and pool slot of the event takes the record's state at D', so the slots are coherent with each other and with the
storm's season:

- ``seasonal-kernel`` (the default): the complete days within the support of an Epanechnikov kernel in leap-free day
  of year around D, with the bandwidth h(d) = sqrt(5/3) w(d) of the record's seasonal-gradient half-width
  (``stochastics.recipe.seasonal_window``): a day at circular
  offset k carries the kernel probability of k shared equally among the complete days of that offset, so the offset
  follows the kernel and the year is uniform;
- ``season`` (a sensitivity arm): the candidate days are the record's complete days (every slot holds a state) in
  the calendar month of D, in every record year (``SeasonWindow.month(0)``);
- ``date`` (a sensitivity arm): the complete days whose leap-free day of year lies within ``half_width`` days of D's
  on the 365-day circle (``SeasonWindow.day_of_year(half_width)``, default 14; 29 February counts as 28 February,
  and the window wraps the year end), in every record year.

The candidates are sorted by date, and the event's uniform ``u`` from the stream ``EventDate.Window`` picks candidate
``min(floor(u * n), n - 1)`` (``season``, ``date``), or the first candidate whose cumulative probability exceeds
``u`` (``seasonal-kernel``: ``searchsorted(cumsum(p), u * sum(p), "right")``, clamped to the last). Stochastics is the seed authority: the stream is ``derive_seed(master_seed,
"EventDate.Window")`` in the recipe's layout (a single-pass table of one uniform per event, or one generator per
realization from the stream's seed vector under full uncertainty), drawn for every event in event order, so a
skipped event consumes its uniform and the draws of the other events never depend on which events route. No other
stream moves.

**One water year per synthetic year** (``per_year=True``, for a recipe laid over Poisson synthetic years, ``year_id``):
the fragility-sampling rule that a year's storms share one draw of the year's state. Each synthetic year draws one
record water year (October to September) from the stream ``EventDate.Year`` (one uniform per year, the year
``min(floor(u * n), n - 1)`` of the record's ``n`` complete water years, ascending); every event of the year then
draws its date as above among the window's candidates whose *anchor* (the candidate day less its signed circular
offset from the storm's day of year) falls in that water year, the window's probabilities renormalized over them. A
dry year then stays dry for every storm in it, so the annual maximum does not pick the wettest of many independent
states, while each storm keeps its seasonal offset.

The recipe gains the event columns ``driver_date`` (the storm date's ticks), ``driver_position`` (-1),
``driver_source`` (3, catalog), ``resampled_date`` (D' at 00:00) and one ``ic__<slot>`` or ``pool__<slot>`` column per
state-record slot (an unrouted row naming no storm, the empty year of annual strata, keeps its uniform but reads no
state: dates -1 and NaN values, which the holder runs at its configured state), the slot rows (kinds
``initial-condition`` and ``record``, event cadence), the stream record, the
record's fingerprint in ``inputs.record_fingerprints`` and ``configuration.event_dependence`` (contracts Section
30.11). A recipe already carrying a uniform for a pool (``u__StartingPool:<token>``) is refused: a reservoir with a starting-pool
sampler keeps its ``u__`` draw (a ``pool__`` column for it is refused), so leave its column out with
``columns=``.

**Rainfall-frequency recipes with event dates** (``generate_rainfall_frequency(..., event_dates=True)``): the driver
date D of each event is its ``driver_date``, the synthetic date on the anchor year (``driver_source`` 0) the generator
drew, and ``add_initial_conditions(recipe, None, record)`` draws D' around it exactly as above, every event (routed or
not) consuming its ``EventDate.Window`` uniform and reading its state at D'. The recipe gains ``resampled_date`` and
the state columns (its ``driver_date``, ``driver_position`` and ``driver_source`` are the generator's), and
``configuration.event_dependence.driver_source`` is ``synthetic``. A cell layout supplies each pseudo-year's record
water year. Without cells the recipe reads states per event. Depth-weighted state pools are refused here.
A record-read temperature (``stochastics.recipe.temperature.with_record_temperature``) declared afterwards reads
the same D'
(``temperature_date = resampled_date``), so the starting states and the weather come from one day; declare it after
the initial conditions.
"""

from __future__ import annotations

import hashlib
import operator
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from typing import Any

import numpy as np

from pynumerics.multivariate import Multinomial
from stochastics.catalog.catalog import StormCatalog
from stochastics.chains.season import SeasonWindow
from stochastics.identity import dotnet_ticks
from stochastics.random import INT32_MAX, MersenneTwister, derive_seed
from stochastics.recipe.cells import WATER_YEAR_CELLS
from stochastics.recipe.cells import cell_years as laid_cell_years
from stochastics.recipe.model import (
    RandomSlotTable,
    Recipe,
    RecipeValidationError,
    StreamRecord,
)
from stochastics.recipe.schema import DRIVER_SOURCES, EventStatus
from stochastics.recipe.seasonal_window import (
    DEFAULT_GROUPS,
    DEFAULT_HARMONICS,
    DEFAULT_VARIANCE_HARMONICS,
    DAYS,
    SEASONAL_KERNEL,
    SeasonalKernelWindow,
    day_keys,
    derive_seasonal_kernel_window,
    kernel_candidates,
)
from stochastics.recipe.state_pools import StatePool, _pool_pick
from stochastics.recipe.temperature import RECORD_AT_EVENT_DATE, _iso_day
from stochastics.records.series import water_years
from stochastics.records.states import STATE_RECORD_VERSION, StateColumn, StateRecord

__all__ = ["BASIN_STATE_COLUMN", "BASIN_STATE_ELEMENT_ID", "BASIN_STATE_TOKEN", "COMPLETE_WATER_YEAR_DAYS",
           "EVENT_DATE_WINDOW_STREAM", "EVENT_DATE_YEAR_STREAM", "IC_MODES",
           "effective_layout",
           "INITIAL_CONDITIONS", "add_initial_conditions", "anchor_water_years", "candidate_days", "draw_state_row",
           "basin_state_record", "record_water_years", "season_window", "synthetic_water_years"]

BASIN_STATE_TOKEN = "basin-state"
"""The seed-identity token of a basin-date record's one column (``basin_state_record``)."""

BASIN_STATE_COLUMN = f"ic__{BASIN_STATE_TOKEN}.Ordinal"
"""The one column of a basin-date record (``basin_state_record``): each date's position in the index. It is not
supplied to a recipe; a date-only draw (``columns=()``) writes ``resampled_date`` alone."""

BASIN_STATE_ELEMENT_ID = "7e1d3c52-5b8f-5a3e-9c4d-2b6f0a9e8d11"
"""The fixed element identity of the basin-state column (it belongs to no model element)."""

EVENT_DATE_WINDOW_STREAM = "EventDate.Window"
"""The stream of the uniform that picks each event's resampled date D' within its window."""

EVENT_DATE_YEAR_STREAM = "EventDate.Year"
"""The stream of the uniform that picks each synthetic year's record water year (``per_year=True``)."""

COMPLETE_WATER_YEAR_DAYS = 365
"""The complete days a record water year needs to be drawn for a synthetic year (``per_year=True``)."""

_TICKS_1970 = 621_355_968_000_000_000
"""The .NET ticks of 1970-01-01."""

_OCTOBER_KEY = 273
"""The leap-free day-of-year key of 1 October, the first day of a water year."""

IC_MODES = (SEASONAL_KERNEL, "season", "date")
"""The resampling modes: the seasonal-gradient kernel (default), the storm's calendar month, or a fixed day-of-year
window around the storm date."""

INITIAL_CONDITIONS = "initial-conditions"
"""Refusal code: the state record, the recipe and the mode do not fit together."""

_TICKS_PER_DAY = 864_000_000_000


def _fail(message: str) -> None:
    """Raise the refusal."""
    raise RecipeValidationError(INITIAL_CONDITIONS, message)


def _basin_date(value: Any, index: int) -> date:
    """Return the calendar date of a basin file's date, given as a date or a datetime."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise ValueError(f"Basin date {index} must be a datetime.date or datetime.datetime; got {value!r}.")


def basin_state_record(dates: Sequence[Any], *, unit_system: str = "USCustomary") -> StateRecord:
    """Return the date-only state record of a dated basin-file index (a model hot-started from a period-of-record run).

    A HEC-HMS model whose starting states are whole basin files, one per date of a period-of-record run, has no state
    series the package reads: the exporter holds the files and the package draws only their dates. Each date of the
    index is one record day; ``add_initial_conditions(..., columns=())`` then draws each event's ``resampled_date`` among
    them (the storm's season window, and one record water year per synthetic year where the dates cover complete water
    years) and writes no state column, and the exporter takes the basin file of that date. The record's one column,
    ``BASIN_STATE_COLUMN``, holds each date's position in ``dates`` and is not supplied to the recipe.

    Parameters
    ----------
    dates : sequence
        The index's dates (``datetime.date`` or ``datetime.datetime``, whose time of day is not read), distinct.
    unit_system : {"USCustomary", "Metric"}, default "USCustomary"
        The record's unit system, the recipe grid's.

    Returns
    -------
    stochastics.records.states.StateRecord
        One record day per date, in date order.

    Raises
    ------
    ValueError
        If the index is empty, an entry is not a date, or a date repeats.

    Examples
    --------
    >>> from datetime import date
    >>> record = basin_state_record([date(2001, 11, 3), date(1996, 2, 7)])
    >>> record.values(BASIN_STATE_COLUMN).tolist()
    [1.0, 0.0]
    """
    days = [_basin_date(value, index) for index, value in enumerate(dates)]
    if not days:
        raise ValueError("The basin-date index is empty.")
    seen: set[date] = set()
    for day in days:
        if day in seen:
            raise ValueError(f"The basin date {day.isoformat()} repeats; give each date once.")
        seen.add(day)
    order = sorted(range(len(days)), key=lambda i: days[i])
    ticks = np.array([dotnet_ticks(datetime(days[i].year, days[i].month, days[i].day)) for i in order], dtype=np.int64)
    column = StateColumn(BASIN_STATE_COLUMN, "initial-condition", BASIN_STATE_ELEMENT_ID, BASIN_STATE_TOKEN,
                         "Ordinal", "1", "basin date")
    return StateRecord(unit_system, (column,), ticks, {BASIN_STATE_COLUMN: np.array(order, dtype=np.float64)})


def season_window(mode: str, half_width: int = 14) -> SeasonWindow:
    """Return the season window of a mode.

    Parameters
    ----------
    mode : {"season", "date"}
        The resampling mode (``seasonal-kernel`` has no ``SeasonWindow``: see ``seasonal_window``).
    half_width : int, default 14
        The ``date`` window's half-width in days (0 to 182).

    Returns
    -------
    stochastics.chains.season.SeasonWindow
        ``SeasonWindow.month(0)`` or ``SeasonWindow.day_of_year(half_width)``.
    """
    if mode == "season":
        return SeasonWindow.month(0)
    if mode == "date":
        return SeasonWindow.day_of_year(half_width)
    raise ValueError(f"mode must be one of {IC_MODES}; got {mode!r}.")


def candidate_days(record: StateRecord, driver_ticks: int, window: SeasonWindow) -> np.ndarray:
    """Return the record days a driver date may resample: complete days inside its season window, ascending.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    driver_ticks : int
        The driver date D as .NET ticks.
    window : stochastics.chains.season.SeasonWindow
        The season window.

    Returns
    -------
    numpy.ndarray
        Indices into the record's calendar, ``int64``.
    """
    keys = window.keys(record.calendar_ticks)
    target = int(window.keys(np.array([driver_ticks], dtype=np.int64))[0])
    circle = window.key_count
    distance = np.abs(keys - target)
    distance = np.minimum(distance, circle - distance)
    inside = distance <= window.width
    return np.flatnonzero(inside & record.complete_days()).astype(np.int64)


def _calendar_years(ticks: np.ndarray) -> np.ndarray:
    """Return the calendar year of .NET ticks."""
    dates = np.datetime64("1970-01-01", "D") + ((np.asarray(ticks, dtype=np.int64) - _TICKS_1970)
                                                // _TICKS_PER_DAY).astype("timedelta64[D]")
    return dates.astype("datetime64[Y]").astype(np.int64) + 1970


def _water_years(ticks: np.ndarray) -> np.ndarray:
    """Return the water year (October to September, named by its ending year) of .NET ticks."""
    days = np.datetime64("1970-01-01", "D") + ((np.asarray(ticks, dtype=np.int64) - _TICKS_1970)
                                               // _TICKS_PER_DAY).astype("timedelta64[D]")
    return water_years(days)


def record_water_years(record: StateRecord) -> np.ndarray:
    """Return the record's complete water years, ascending: those holding ``COMPLETE_WATER_YEAR_DAYS`` complete days.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.

    Returns
    -------
    numpy.ndarray
        ``int64`` water years (named by their ending year).
    """
    years = _water_years(record.calendar_ticks)[record.complete_days()]
    unique, counts = np.unique(years, return_counts=True)
    return unique[counts >= COMPLETE_WATER_YEAR_DAYS].astype(np.int64)


def synthetic_water_years(water_years: Any, synthetic_years: int, master_seed: int) -> np.ndarray:
    """Return the record water year of every synthetic year: the ``EventDate.Year`` draw of ``per_year=True``.

    Year ``y`` takes ``water_years[min(floor(u_y n), n - 1)]`` with ``u_y`` the y-th uniform of
    ``MersenneTwister(derive_seed(master_seed, "EventDate.Year"))``. The uniforms depend only on the year and the
    seed, so a layout that needs the years first (the water-year-coupled arrivals) draws exactly the years the
    initial conditions draw later.

    Parameters
    ----------
    water_years : array_like
        The record's complete water years, ascending (``record_water_years``).
    synthetic_years : int
        The synthetic year count, positive.
    master_seed : int
        The master seed, in ``[0, 2**31)``.

    Returns
    -------
    numpy.ndarray
        ``int64`` water years, one per synthetic year.

    Raises
    ------
    ValueError
        If no water year is given.
    """
    years = np.asarray(water_years, dtype=np.int64)
    if years.size == 0:
        raise ValueError("water_years must hold at least one water year.")
    uniforms = MersenneTwister(derive_seed(operator.index(master_seed), EVENT_DATE_YEAR_STREAM)) \
        .next_doubles(int(synthetic_years))
    return years[np.minimum((uniforms * years.size).astype(np.int64), years.size - 1)]


def anchor_water_years(record: StateRecord, days: np.ndarray, driver_ticks: int) -> np.ndarray:
    """Return the water year of each candidate day's anchor: the day less its signed circular offset from the driver.

    The offset of a candidate is its leap-free day-of-year key less the driver's, on the 365-day circle in
    ``[-182, 182]``; the anchor is the candidate moved back by it in leap-free days, so it is always the driver's day
    of year, whatever leap day lies between, and a storm on 30 September whose window reaches into October anchors
    every candidate in the water year of its own 30 September.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    days : numpy.ndarray
        Candidate indices into the record's calendar.
    driver_ticks : int
        The driver date D as .NET ticks.

    Returns
    -------
    numpy.ndarray
        ``int64`` water years, one per candidate.
    """
    return _anchor_years(record.calendar_ticks[days], driver_ticks)


def _anchor_years(ticks: np.ndarray, driver_ticks: int) -> np.ndarray:
    """Water year of the driver's anniversary for each candidate state or temperature date."""
    keys = day_keys(ticks)
    target = int(day_keys(np.array([driver_ticks], dtype=np.int64))[0])
    offset = (keys - target + DAYS // 2) % DAYS - DAYS // 2
    anchor_years = (_calendar_years(ticks) * DAYS + keys - offset) // DAYS
    return anchor_years + (target >= _OCTOBER_KEY)


def draw_state_row(record: StateRecord, pool: StatePool, window: SeasonalKernelWindow, driver_ticks: int, water_year: int,
                   event_depth: float, u: float) -> tuple[int, bool]:
    """Return the record row one event reads from a pool in one water year: the draw ``add_initial_conditions`` makes.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    pool : stochastics.recipe.state_pools.StatePool
        The pool.
    window : stochastics.recipe.seasonal_window.SeasonalKernelWindow
        The seasonal window.
    driver_ticks : int
        The driver date D as .NET ticks.
    water_year : int
        The record water year.
    event_depth : float
        The event's depth, read only with a depth weight.
    u : float
        The event's uniform in [0, 1).

    Returns
    -------
    tuple of (int, bool)
        The row, and whether the event fell back on the year's nearest pool day.

    Raises
    ------
    ValueError
        If the pool holds no day of the water year.
    """
    days, probabilities = kernel_candidates(record, driver_ticks, window)
    inside = anchor_water_years(record, days, driver_ticks) == water_year
    every = np.flatnonzero(pool.eligible)
    year_days = every[anchor_water_years(record, every, driver_ticks) == water_year]
    target = int(day_keys(np.array([driver_ticks], dtype=np.int64))[0])
    return _pool_pick(pool, days[inside], probabilities[inside], year_days, target, event_depth, u, day_keys(record.calendar_ticks))


def effective_layout(layout: str) -> str:
    """Return the layout the ``EventDate.Window`` uniforms are drawn in for a recipe of stream layout ``layout``.

    Parameters
    ----------
    layout : str
        The recipe's ``seeds.stream_layout``.

    Returns
    -------
    str
        ``stochastics-full-uncertainty-v1`` for that layout, ``stochastics-single-pass-v1`` (one table of one uniform per event)
        for every other one, ``stochastics-plan-v1`` included: a plan holds no assignments for this stream, so the
        stream records the layout it is actually drawn in.
    """
    return layout if layout == "stochastics-full-uncertainty-v1" else "stochastics-single-pass-v1"


def _uniforms(master_seed: int, layout: str, realizations: int, per_realization: int) -> np.ndarray:
    """Return one ``EventDate.Window`` uniform per event, realization-major, in the recipe's layout."""
    seed = derive_seed(master_seed, EVENT_DATE_WINDOW_STREAM)
    if layout != "stochastics-full-uncertainty-v1":
        return MersenneTwister(seed).next_doubles(realizations * per_realization)
    seeds = MersenneTwister(seed).next_integers(1, INT32_MAX, realizations)
    return np.concatenate([MersenneTwister(int(s)).next_doubles(per_realization) for s in seeds.tolist()])


def add_initial_conditions(recipe: Recipe, catalog: StormCatalog | None, record: StateRecord, *,
                           mode: str = SEASONAL_KERNEL, half_width: int = 14, epsilon: float = 0.05,
                           harmonics: int = DEFAULT_HARMONICS, variance_harmonics: int = DEFAULT_VARIANCE_HARMONICS,
                           weights: Mapping[str, float] | None = None, weights_source: str = "",
                           groups: Sequence[str] = DEFAULT_GROUPS, window: SeasonalKernelWindow | None = None,
                           master_seed: int | None = None,
                           columns: Sequence[str] | None = None,
                           declarations: Sequence[Mapping[str, Any]] | None = None,
                           per_year: bool = False, state_pool: StatePool | None = None,
                           cell_years: Any = None) -> Recipe:
    """Return a recipe with every event's initial conditions read from a state record.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A storm-transposition recipe decided on ``catalog`` (a ``storm_index`` column), or a rainfall-frequency
        recipe generated with event dates (``generate_rainfall_frequency(..., event_dates=True)``).
    catalog : stochastics.catalog.StormCatalog or None
        The catalog; each event's driver date is its storm's ``storm_date``. None for a rainfall-frequency recipe,
        whose driver dates are its ``driver_date`` column.
    record : stochastics.records.states.StateRecord
        The state record: one daily series per slot.
    mode : {"seasonal-kernel", "season", "date"}, default "seasonal-kernel"
        The season window (see the module notes).
    half_width : int, default 14
        The ``date`` window's half-width in days.
    epsilon : float, default 0.05
        ``seasonal-kernel``: the tolerated variance-inflation fraction of the half-width rule.
    harmonics : int, default 4
        ``seasonal-kernel``: the harmonic count of the seasonal mean fits.
    variance_harmonics : int, default 2
        ``seasonal-kernel``: the harmonic count of the seasonal interannual-variance fits.
    weights : Mapping of str to float, optional
        ``seasonal-kernel``: a positive weight per state-record column in its group's wetness index (1 by default).
    weights_source : str, default ""
        ``seasonal-kernel``: where the weights come from, recorded in the window block and its fingerprint.
    groups : sequence of str, default ("deficit", "baseflow")
        ``seasonal-kernel``: the groups whose indices set the window; pools take no part by default and are read at
        the event's one resampled date with every other state.
    window : stochastics.recipe.seasonal_window.SeasonalKernelWindow, optional
        ``seasonal-kernel``: a window already derived from ``record`` (``derive_seasonal_kernel_window``); then
        ``epsilon``, ``harmonics``, ``variance_harmonics``, ``weights``, ``weights_source`` and ``groups`` are not
        read. The window is derived from every column of the
        record, whatever ``columns`` chooses.
    master_seed : int, optional
        The master seed of the ``EventDate.Window`` stream; defaults to the recipe's own. The actual master,
        derived stream seed and layout are recorded in ``configuration.event_dependence.seed``.
    columns : sequence of str, optional
        The state-record columns to supply (for example every column but the ``pool__`` of a reservoir that samples
        its starting pool); every column by default. The resampled date does not depend on this choice. An empty
        sequence supplies none: the events gain their dates alone (``driver_date``, ``resampled_date``), for a model
        that holds its states itself and reads them by date (``basin_state_record``).
    declarations : sequence of Mapping, optional
        The model's initial-condition slot declarations:
        every chosen column must be one of their ``column`` values, with the same kind and units, so the holder accepts it.
    per_year : bool, default False
        Draw one record water year per synthetic year and read every event of the year in it (see the module notes);
        a cell layout supplies the record years directly. The recipe must be a single pass with every
        ``year_id`` in ``[0, synthetic_years)``. Rainfall frequency requires a cell layout for this option.
    state_pool : stochastics.recipe.state_pools.StatePool, optional
        ``seasonal-kernel``: restrict the candidates to these record days (``stochastics.recipe.state_pools``); every
        complete day by default, and then every value is what it was without a pool.
    cell_years : array_like, optional
        With ``per_year=True``: the record water year of each synthetic year (one per ``year_id``), given rather
        than drawn. This is the enumerated water-year cell layout of the importance-sampling estimator
        (``stochastics.sampling.cells``): no ``EventDate.Year`` uniform is drawn, and each event's state is drawn
        inside its given water year exactly as the drawn layout draws it inside the year it picked. A recipe laid by
        ``stochastics.recipe.cells.lay_cells`` takes its layout's years (``cell_years(recipe)``) by default, needs
        ``per_year=True`` and refuses any other value.

    Returns
    -------
    stochastics.recipe.model.Recipe
        The recipe with the event-date and state columns, slots, stream and declaration.

    Raises
    ------
    RecipeValidationError
        With code ``initial-conditions`` when the recipe is neither a storm-transposition recipe of the catalog nor a
        rainfall-frequency recipe with event dates, already carries resampled dates (or, for storm transposition,
        event dates) or a slot's column (or a uniform for a pool slot), already declares a record-read temperature,
        or a driver date's window holds no complete record day; for a rainfall-frequency recipe, also for
        ``per_year=True`` without a cell layout or a depth-weighted state pool. Also raised for a ``state_pool``
        under another mode, built from another record, weighing depths in other units than the recipe's
        ``grid.depth_unit``, or meeting an event depth that is not finite and non-negative (a dry event, depth 0,
        takes no depth weight and is counted as ``dry_events``).
    ValueError
        If the mode, half-width, window setting or seed is out of its domain, or ``catalog`` is given for a
        rainfall-frequency recipe or missing for a storm-transposition one.
    """
    kernel = mode == SEASONAL_KERNEL
    season = None if kernel else season_window(mode, half_width)
    if state_pool is not None:
        if not kernel:
            _fail("A state pool restricts the seasonal-kernel window; use mode='seasonal-kernel'.")
        if state_pool.record_fingerprint != record.fingerprint:
            _fail("The state pool was built from another state record.")
    manifest = recipe.manifest
    if state_pool is not None and state_pool.depth_bandwidth > 0.0             and state_pool.depth_units != manifest.grid.depth_unit:
        _fail(f"The state pool weighs depths in {state_pool.depth_units!r} and the recipe's basin_average_depth is in "
              f"{manifest.grid.depth_unit!r}: build the pool from depths in the recipe's units.")
    configured = manifest.configuration or {}
    dated_rainfall = not manifest.design.startswith("sst-")
    if ((configured.get("temperature") or {}).get("application")) == RECORD_AT_EVENT_DATE:
        _fail("The recipe already declares a record-read temperature; add the initial conditions first, so the "
              "temperature reads the same resampled date.")
    if dated_rainfall:
        if manifest.design != "rainfall-frequency" or "event_dates" not in configured \
                or "driver_date" not in recipe.events().columns:
            _fail("Initial conditions need a driver date: a storm-transposition recipe's catalog storms, or a "
                  "rainfall-frequency recipe generated with event_dates=True; the recipe's design is "
                  f"{manifest.design!r}" + (" without event dates." if manifest.design == "rainfall-frequency"
                                            else "."))
        if catalog is not None:
            raise ValueError("A rainfall-frequency recipe's driver dates are its own; pass catalog=None.")
        if per_year and not configured.get(WATER_YEAR_CELLS):
            _fail("A rainfall-frequency recipe needs a water year cell layout (lay_cells) for per_year=True.")
        if state_pool is not None and state_pool.depth_bandwidth > 0.0:
            _fail("A depth-weighted state pool weighs storm-transposition basin-average depths; use a pool without "
                  "a depth weight for a rainfall-frequency recipe.")
    elif catalog is None:
        raise ValueError("A storm-transposition recipe's driver dates are its catalog storms' dates; pass the catalog.")
    elif manifest.inputs.get("catalog_fingerprint") not in (None, catalog.content_fingerprint):
        _fail("The recipe was decided on another catalog.")
    if record.unit_system != manifest.grid.unit_system:
        _fail(f"State record unit_system {record.unit_system!r} does not match recipe unit_system "
              f"{manifest.grid.unit_system!r}; convert the record explicitly before sampling.")
    if master_seed is None:
        master_seed = manifest.seeds.master_seed
    if isinstance(master_seed, bool) or not 0 <= operator.index(master_seed) < 2 ** 31:
        raise ValueError(f"master_seed must be an integer in [0, 2**31); got {master_seed!r}.")
    events = recipe.events()
    c = events.columns
    if not dated_rainfall and "event_dates" in configured:
        _fail("The recipe already declares the storm-date calendar; add the initial conditions first "
              "(with_storm_dates, or with_record_temperature, comes after them).")
    if "resampled_date" in c or (not dated_rainfall and "driver_date" in c):
        _fail("The recipe already carries event dates.")
    chosen = [column.name for column in record.columns] if columns is None else list(columns)
    unknown = sorted(set(chosen) - {column.name for column in record.columns})
    if unknown:
        raise ValueError(f"columns must name state-record columns; unknown {unknown}")
    columns_new = {column.name: column for column in record.columns if column.name in chosen}
    if declarations is not None:
        known = {str(row.get("column", "")): row for row in declarations}
        undeclared = [name for name, column in columns_new.items() if known.get(name, {}).get("kind") != column.kind]
        if undeclared:
            _fail(f"The model declares no slot for {undeclared[:5]} (or another kind): the holder would refuse them.")
        incompatible = [name for name, column in columns_new.items() if known[name].get("units") != column.units]
        if incompatible:
            _fail(f"State record units differ from the model declarations for {incompatible[:5]}.")
    taken = [name for name in columns_new if name in c]
    clash = [slot.slot for slot in columns_new.values() if slot.kind == "record"
             and (f"u__StartingPool:{slot.slot}" in c or f"u__{slot.slot}" in c)]
    if taken or clash:
        _fail(f"The recipe already carries {taken or ['u__' + name for name in clash]}: a record-read state "
              "replaces it.")
    existing = {stream.name for stream in manifest.streams}
    if EVENT_DATE_WINDOW_STREAM in existing:
        _fail(f"The recipe already records the stream {EVENT_DATE_WINDOW_STREAM!r}.")
    if kernel:
        if window is None:
            window = derive_seasonal_kernel_window(record, epsilon=epsilon, harmonics=harmonics,
                                                   variance_harmonics=variance_harmonics, weights=weights,
                                                   weights_source=weights_source, groups=groups)
        elif window.record_fingerprint != record.fingerprint:
            _fail("The seasonal-kernel window was derived from another state record.")
    declared = recipe.slots.lookup()
    for name, slot in columns_new.items():
        entry = declared.get(slot.slot)
        if entry is not None and (entry["kind"] != slot.kind or entry["cadence"] != "event"):
            _fail(f"Slot {slot.slot!r} is declared {entry['kind']!r} at {entry['cadence']} cadence; the state record "
                  f"supplies a {slot.kind!r} value per event.")

    year_of = None
    water_years = np.zeros(0, dtype=np.int64)
    layout = (manifest.configuration or {}).get(WATER_YEAR_CELLS)
    if layout:
        # A recipe laid over water-year cells is read cell by cell: its initial conditions must come from each cell's
        # own water year, which the layout records.
        laid = laid_cell_years(recipe)
        if not per_year:
            _fail("The recipe is laid over water-year cells (lay_cells): its initial conditions read each cell's water "
                  "year; use per_year=True (cell_years then defaults to the layout's).")
        if cell_years is None:
            cell_years = laid
        elif not np.array_equal(np.asarray(cell_years), laid):
            _fail(f"The recipe is laid over water-year cells {list(layout['water_years'])[:5]} with "
                  f"{layout['pseudo_years']} pseudo-years each; cell_years must be the layout's (cell_years(recipe)) "
                  "or omitted.")
    if cell_years is not None and not per_year:
        raise ValueError("cell_years gives each synthetic year its water year; it needs per_year=True.")
    drawn_years = per_year and cell_years is None
    if not per_year and ((manifest.configuration or {}).get("arrival_model") or {}).get("family") \
            == "water-year-coupled":
        _fail("Water-year-coupled arrivals couple each synthetic year's storm activity to the record water year its "
              "initial conditions read; per-event initial conditions have no such year. Use per_year=True.")
    if per_year:
        synthetic = manifest.counts.synthetic_years
        year_ids = np.asarray(c["year_id"], dtype=np.int64)
        if manifest.counts.realizations != 1 or not synthetic or year_ids.size == 0 or year_ids.min() < 0 \
                or year_ids.max() >= synthetic:
            _fail("One water year per synthetic year needs a single-pass recipe laid over Poisson synthetic years "
                  "(every year_id in [0, synthetic_years)).")
        if EVENT_DATE_YEAR_STREAM in existing:
            _fail(f"The recipe already records the stream {EVENT_DATE_YEAR_STREAM!r}.")
        water_years = record_water_years(record)
        if water_years.size == 0:
            _fail(f"The state record holds no water year of {COMPLETE_WATER_YEAR_DAYS} complete days.")
        coupled = (manifest.configuration or {}).get("arrival_model") or {}
        if cell_years is not None and coupled.get("family") == "water-year-coupled":
            _fail("Water-year-coupled arrivals draw their own water years; enumerated cells give them, so the two "
                  "cannot be combined.")
        if coupled.get("family") == "water-year-coupled":
            draw = coupled.get("water_year_draw", {})
            if draw.get("water_years_sha256") != _sha256_years(water_years) \
                    or draw.get("master_seed") != operator.index(master_seed):
                _fail("The water-year-coupled layout drew its synthetic water years from another record's water "
                      "years or another seed; the initial conditions must read the same years (pass the same record "
                      "and master seed).")
        if cell_years is None:
            chosen_years = synthetic_water_years(water_years, int(synthetic), operator.index(master_seed))
        else:
            chosen_years = np.asarray(cell_years)
            if chosen_years.ndim != 1 or chosen_years.dtype.kind not in "iu" or chosen_years.size != synthetic:
                _fail(f"cell_years must hold one integer water year for each of the {synthetic} synthetic years.")
            chosen_years = chosen_years.astype(np.int64)
            missing = sorted(set(chosen_years.tolist()) - set(water_years.tolist()))
            if missing:
                _fail(f"cell_years names water years the state record does not hold complete: {missing[:5]}.")
        if coupled.get("family") == "water-year-coupled" \
                and coupled.get("water_year_draw", {}).get("synthetic_water_years_sha256") != _sha256_years(chosen_years):
            _fail("The water-year-coupled layout laid its storm activity over other synthetic water years than the "
                  "initial conditions draw; lay the years again from this record's water years.")
        year_of = chosen_years[year_ids]
        if state_pool is not None:
            pool_years = _water_years(record.calendar_ticks[state_pool.eligible])
            empty = sorted(set(chosen_years.tolist()) - set(pool_years.tolist()))
            if empty:
                _fail(f"The state pool holds no day of the drawn water years {empty[:5]}; lower its floor.")

    if dated_rainfall:
        # Each distinct driver date plays the part of a storm: its window and candidates are built once.
        storm_ticks, storms = np.unique(np.asarray(c["driver_date"], dtype=np.int64), return_inverse=True)
        storms = storms.astype(np.int64).reshape(-1)
        if storm_ticks.size and storm_ticks[0] < 0:
            _fail("Every event of a rainfall-frequency recipe with event dates carries a driver date.")

        def driver_label(j: int) -> str:
            """Name a driver date in a refusal."""
            return f"event date {_iso_day(int(storm_ticks[j]))}"
    else:
        storms = np.asarray(c["storm_index"], dtype=np.int64)
        storm_ticks = np.array([dotnet_ticks(storm.storm_date) for storm in catalog.storms], dtype=np.int64)
        if storms.size and (storms.min() < -1 or storms.max() >= storm_ticks.size):
            _fail("A storm_index lies outside the catalog.")

        def driver_label(j: int) -> str:
            """Name a storm in a refusal."""
            return f"storm {j} ({catalog.storms[j].storm_date:%Y-%m-%d})"
    counts = manifest.counts
    uniforms = _uniforms(operator.index(master_seed), effective_layout(manifest.seeds.stream_layout),
                         counts.realizations, counts.events_per_realization)
    if uniforms.size != events.rows:
        _fail(f"The recipe holds {events.rows} events; its counts declare {uniforms.size}.")
    driver = np.full(events.rows, -1, dtype=np.int64)
    picks = np.full(events.rows, -1, dtype=np.int64)
    present, first_rows = np.unique(storms[storms >= 0], return_index=True)
    rows_by_storm = np.flatnonzero(storms >= 0)
    order = np.argsort(storms[rows_by_storm], kind="stable")
    sorted_rows = rows_by_storm[order]
    bounds = np.searchsorted(storms[sorted_rows], present)
    bounds = np.append(bounds, sorted_rows.size)
    pool_keys = day_keys(record.calendar_ticks) if state_pool is not None else None
    every_pool_day = np.flatnonzero(state_pool.eligible) if state_pool is not None else None
    event_depth = np.asarray(c["basin_average_depth"], dtype=np.float64) if state_pool is not None and state_pool.depth_bandwidth > 0.0 else None
    if event_depth is not None:
        # A row that is not routed never reads its state: its depth (NaN allowed there) takes no depth weight.
        routed = np.asarray(c["status"]) == EventStatus.ROUTE
        bad = np.flatnonzero(routed & ~(np.isfinite(event_depth) & (event_depth >= 0.0)))
        if bad.size:
            _fail(f"The depth-weighted state pool needs every routed event's basin_average_depth finite and "
                  f"non-negative; row {int(bad[0])} has {float(event_depth[bad[0]])!r}.")
        event_depth = np.where(routed, event_depth, 0.0)
        dry_events = int(np.count_nonzero(routed & (event_depth == 0.0)))
    else:
        dry_events = 0
    fallbacks = 0
    # one pool per storm, built in the order the storms first appear (so a refusal names the first offending row's)
    for position in np.argsort(first_rows, kind="stable").tolist():
        j = int(present[position])
        ticks = int(storm_ticks[j])
        if kernel:
            pool, probabilities = kernel_candidates(record, ticks, window)
        else:
            pool = candidate_days(record, ticks, season)
        if pool.size == 0:
            _fail(f"No complete day of the state record lies in the {mode} window of {driver_label(j)}.")
        rows = sorted_rows[bounds[position]:bounds[position + 1]]
        driver[rows] = ticks
        if state_pool is not None:
            target = int(day_keys(np.array([ticks], dtype=np.int64))[0])
            anchors = None if year_of is None else anchor_water_years(record, pool, ticks)
            # the fallback keeps the year rule too: the pool days anchored in the year about this storm's driver
            pool_anchors = None if year_of is None else anchor_water_years(record, every_pool_day, ticks)
            inside_by_year: dict[int, np.ndarray] = {}
            year_pool_days: dict[int, np.ndarray] = {}
            for row in rows.tolist():
                if year_of is None:
                    inside, year_days = np.ones(pool.size, dtype=bool), every_pool_day
                else:
                    year = int(year_of[row])
                    if year not in inside_by_year:
                        inside_by_year[year] = anchors == year
                    if year not in year_pool_days:
                        year_pool_days[year] = every_pool_day[pool_anchors == year]
                        if year_pool_days[year].size == 0:
                            _fail(f"The state pool holds no day anchored in water year {year} about "
                                  f"{driver_label(j)}; lower its floor.")
                    inside, year_days = inside_by_year[year], year_pool_days[year]
                depth = float(event_depth[row]) if event_depth is not None else 0.0
                picks[row], fell = _pool_pick(state_pool, pool[inside], probabilities[inside], year_days, target, depth,
                                              float(uniforms[row]), pool_keys)
                fallbacks += fell
            continue
        if year_of is None:
            picks[rows] = _pick(pool, probabilities if kernel else None, uniforms[rows])
            continue
        anchors = anchor_water_years(record, pool, ticks)
        for year in np.unique(year_of[rows]).tolist():
            members = rows[year_of[rows] == year]
            inside = anchors == year
            if not inside.any():
                _fail(f"No complete day of water year {year} lies in the {mode} window of {driver_label(j)}.")
            picks[members] = _pick(pool[inside], probabilities[inside] if kernel else None, uniforms[members])
    resampled = np.full(events.rows, -1, dtype=np.int64)
    resampled[picks >= 0] = record.calendar_ticks[picks[picks >= 0]]
    # Only an unrouted row may name no storm (an annual-strata empty year): it reads no state.
    unread = picks < 0
    if np.any(unread & (np.asarray(c["status"]) == EventStatus.ROUTE)):
        _fail("Every routed event needs a storm to date its window; a routed row has storm_index -1.")
    if dated_rainfall:
        new_columns: dict[str, np.ndarray] = {"resampled_date": resampled}
    else:
        new_columns = {
            "driver_date": driver, "driver_position": np.full(events.rows, -1, dtype=np.int64),
            "driver_source": np.full(events.rows, DRIVER_SOURCES["catalog"], dtype=np.int8),
            "resampled_date": resampled}
    for name, slot in columns_new.items():
        values = np.asarray(record.values(name), dtype=np.float64)[np.where(unread, 0, picks)]
        values[unread] = np.nan
        new_columns[name] = values

    slots = _slots_with(recipe.slots, list(columns_new.values()), declared)
    layout = effective_layout(manifest.seeds.stream_layout)
    configuration = dict(manifest.configuration)
    configuration["event_dependence"] = {
        "mode": mode, "driver_source": "synthetic" if dated_rainfall else "catalog",
        "seed": {"master_seed": operator.index(master_seed),
                 "stream_seed": derive_seed(operator.index(master_seed), EVENT_DATE_WINDOW_STREAM),
                 "stream_layout": layout},
        "window": window.to_document() if kernel else {"kind": season.kind, "half_width": season.width},
        "records": {"state": {"record_id": record.record_id, "fingerprint": record.fingerprint, "form": "record",
                              "format": f"{record.format_name}/{STATE_RECORD_VERSION}", "unit_system": record.unit_system}},
        "slots": [{"column": name, "slot": slot.slot, "kind": slot.kind, "element_id": slot.element_id,
                   "token": slot.token, "parameter": slot.parameter, "units": slot.units,
                   "element_name": slot.element_name} for name, slot in columns_new.items()],
        "streams": [EVENT_DATE_WINDOW_STREAM] + ([EVENT_DATE_YEAR_STREAM] if drawn_years else [])}
    if state_pool is not None:
        configuration["event_dependence"]["state_pool"] = {**state_pool.to_document(), "fallback_events": int(fallbacks),
                                                           **({"dry_events": dry_events} if dry_events else {})}
    if drawn_years:
        configuration["event_dependence"]["per_year"] = {
            "stream": EVENT_DATE_YEAR_STREAM,
            "stream_seed": derive_seed(operator.index(master_seed), EVENT_DATE_YEAR_STREAM),
            "water_years": [int(y) for y in water_years],
            "rule": "one record water year per synthetic year; each event's candidates restricted to the days whose "
                    "anchor (the day less its signed circular offset from the storm's day of year) lies in it"}
    elif per_year:
        configuration["event_dependence"]["per_year"] = {
            "cell_years": [int(y) for y in chosen_years],
            "water_years": [int(y) for y in water_years],
            "rule": "enumerated water-year cells: each synthetic year reads the record water year it is given; each "
                    "event's candidates restricted to the days whose anchor (the day less its signed circular offset "
                    "from the storm's day of year) lies in it"}
    inputs = dict(manifest.inputs)
    fingerprints = dict(inputs.get("record_fingerprints") or {})
    fingerprints[record.record_id] = record.fingerprint
    inputs["record_fingerprints"] = fingerprints
    if slots.rows:
        inputs["slot_table_sha256"] = slots.content_sha256
    year_stream = (StreamRecord(EVENT_DATE_YEAR_STREAM, layout, "record water year of each synthetic year (one per "
                                "year)"),) if drawn_years else ()
    new_manifest = replace(manifest, streams=tuple(manifest.streams) + (
        StreamRecord(EVENT_DATE_WINDOW_STREAM, layout, "initial-condition resampled date D' (one per event)"),)
        + year_stream,
        configuration=configuration, inputs=inputs, chunks=(), members={})
    return recipe._with_events(new_manifest, {**dict(c), **new_columns}, slots)


def _sha256_years(years: np.ndarray) -> str:
    """Return the SHA-256 of little-endian int64 water years (the arrival model's ``water_years_sha256``)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(years, dtype="<i8")).tobytes()).hexdigest()


def _pick(pool: np.ndarray, probabilities: np.ndarray | None, u: np.ndarray) -> np.ndarray:
    """Return the candidates the uniforms pick: by cumulative probability (kernel) or ``floor(u n)`` (uniform)."""
    if probabilities is not None:
        table = np.cumsum(probabilities)
        k = Multinomial.categorical_indices(table, u * table[-1])
    else:
        k = (u * pool.size).astype(np.int64)  # floor(u n): u n is non-negative
    return pool[np.minimum(k, pool.size - 1)]


def _slots_with(table: RandomSlotTable, chosen: Sequence[StateColumn], declared: dict[str, Any]) -> RandomSlotTable:
    """Return the slot table with every state-record slot the model has not declared appended."""
    columns = {name: list(values) for name, values in table.columns.items()}
    for slot in chosen:
        if slot.slot in declared:
            continue
        columns["slot"].append(slot.slot)
        columns["kind"].append(slot.kind)
        columns["cadence"].append("event")
        columns["group"].append(None)
        columns["row_count"].append(-1)
        columns["row_weights"].append(np.zeros(0))
    arrays = {}
    for name, values in columns.items():
        if name == "row_count":
            arrays[name] = np.asarray(values, dtype=np.int32)
        else:
            array = np.empty(len(values), dtype=object)
            array[:] = values
            arrays[name] = array
    return RandomSlotTable(arrays)

