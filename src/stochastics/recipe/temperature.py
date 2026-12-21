"""Temperature co-transposition in storm-transposition recipes: the declaration a recipe carries.

A storm-transposition event transposes its storm's temperature block with the same storm and placement as its
precipitation, so the application adds no decision and no stream: the recipe's ``storm_index`` and
``placement_index`` columns already name it. ``with_temperature`` records the application in the manifest (contracts
Section 30.12): ``configuration.temperature`` holds ``{"application": "co-transposed", "placement":
"precipitation", "statistic": "daily-mean", "units": "K", "antecedent_hours", "days", "evapotranspiration":
"hamon"}`` and ``inputs.temperature_fingerprint`` the temperature fingerprint (Section 9.8), so a holder applies
exactly those blocks (``stochastics.apply.temperature``). The event columns and every decision are unchanged, so a
recipe's events hash as they do without the declaration.

The declaration is refused unless the blocks cover the event window: their antecedent offset must equal the
grid's (``antecedent_offset_steps * time_step_hours``), and every routed event's storm must hold the calendar days
its window spans, ``ceil((E - B + window_steps * time_step_hours) / 24 h)`` with ``E`` the window start and ``B``
00:00 of its day.

A catalog re-rated or weighted after its temperature was written (``StormCatalog.with_arrival_rate``, a calibrated
rate; ``StormCatalog.with_selection_weights``) has another precipitation fingerprint than the one the temperature
fingerprint binds; it carries the temperature when its storms are that catalog's (``CatalogTemperature.check_catalog``),
and the declaration then records each change: ``configuration.temperature.catalog_rate``,
``{"temperature_catalog_fingerprint": <the blocks' catalog>, "arrival_rate": <the recipe catalog's rate>,
"arrival_rate_source": <its source>}``, and ``configuration.temperature.catalog_selection_weights``,
``{"temperature_catalog_fingerprint": <the blocks' catalog>, "selection_weights_sha256": <the little-endian float64
weights>, "selection_weight_source": <their source>}`` (contracts Section 30.12). A recipe whose catalog is the blocks'
carries neither member and is unchanged byte for byte.

An elevation lapse-rate adjustment (``stochastics.geometry.elevation``) is declared as
``configuration.temperature.elevation_adjustment``, ``{"method": "constant" | "monthly", "lapse_rate_K_per_m": <one
rate> | <twelve rates, January first>, "calendar": "block-day-month", "elevation_source": <the grid's source>}``, with
``inputs.elevation_fingerprint`` the elevation grid's fingerprint; the rate applies by the calendar month of each
block day. A monthly table with filled months also carries ``"filled_months"`` (``LapseRate.to_dict``). Without an
adjustment (no elevation, or ``LapseRate.none()``) neither is written.

**The temperature record at the event date** (``with_record_temperature``, contracts Section 30.15): the holder reads
the model's own temperature record (the series its deterministic runs read) over each event's window moved to the
event's ``temperature_date``, and lapses it to its units itself; the recipe decides only the date. A
storm-transposition event reads the day of its storm date exactly, and a rainfall-frequency event with event dates
(``generate_rainfall_frequency(..., event_dates=True)``) the resampled date D' its initial conditions read
(``temperature_date = resampled_date``), or, with no initial conditions, a D' drawn here on the same stream
``EventDate.Window`` among the record's covered days in a ``date`` or ``season`` window. The declaration records
``configuration.temperature`` = ``{"application": "record-at-event-date", "statistic": "record", "date":
"driver-date" | "resampled-date", ...}`` and ``inputs.record_fingerprints["temperature"]``, the record's
``ChainRecord`` fingerprint (its calendar and validity), with ``antecedent_hours``. A date is refused unless valid record
steps cover the whole days ``[day(t0 - dt), ceil_day(t0 + (n - 1) dt))`` of its window (start ``t0``, ``n`` steps of
``dt``): the day before the window through the day of the last step's start.
"""

from __future__ import annotations

import hashlib
import math
import operator
from dataclasses import replace

import numpy as np

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.chains.record import ChainRecord
from stochastics.geometry.elevation import ElevationGrid, LapseRate
from stochastics.identity import datetime_from_ticks, dotnet_ticks
from stochastics.random import derive_seed
from stochastics.recipe.model import Recipe, RecipeValidationError, StreamRecord
from stochastics.recipe.schema import DRIVER_SOURCES, EventStatus

__all__ = ["CO_TRANSPOSED", "RECORD_AT_EVENT_DATE", "RECORD_TEMPERATURE", "STORM_DATE", "STORM_DATES",
           "TEMPERATURE_APPLICATIONS", "TEMPERATURE_BINDING", "TEMPERATURE_KEY", "window_days", "with_record_temperature",
           "with_storm_dates", "with_temperature"]

TEMPERATURE_BINDING = "sst-temperature"
"""Refusal code: the temperature blocks do not cover the recipe's event windows or belong to another catalog."""

RECORD_TEMPERATURE = "record-temperature"
"""Refusal code: a record-read temperature does not fit the recipe or the record does not cover an event's window."""

CO_TRANSPOSED = "co-transposed"
"""``configuration.temperature.application`` of the storm's co-transposed daily-mean blocks (``with_temperature``)."""

RECORD_AT_EVENT_DATE = "record-at-event-date"
"""``configuration.temperature.application`` of the model's own record read at the event's ``temperature_date``
(``with_record_temperature``)."""

TEMPERATURE_APPLICATIONS = (CO_TRANSPOSED, RECORD_AT_EVENT_DATE)
"""The temperature applications a recipe may declare."""

TEMPERATURE_KEY = "temperature"
"""The key of the temperature record's fingerprint in ``inputs.record_fingerprints``."""

STORM_DATES = "storm-dates"
"""Refusal code: a storm-date calendar does not fit the recipe."""

STORM_DATE = "storm-date"
"""``configuration.event_dates.day`` of a storm-transposition recipe whose events start at their storms' real dates
(``with_storm_dates``): each event's ``event_start`` is its storm date less the antecedent offset."""

_TICKS_PER_DAY = 864_000_000_000
_TICKS_PER_HOUR = 36_000_000_000


def _fail(message: str) -> None:
    """Raise the binding refusal."""
    raise RecipeValidationError(TEMPERATURE_BINDING, message)


def window_days(recipe: Recipe) -> int:
    """Return the days of temperature an event window needs, ``ceil(window_steps * time_step_hours / 24)``.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        The recipe.

    Returns
    -------
    int
        The day count.
    """
    grid = recipe.manifest.grid
    return int(math.ceil(grid.window_steps * grid.time_step_hours / 24.0 - 1e-12))


def with_temperature(recipe: Recipe, catalog: StormCatalog, temperature: CatalogTemperature, *,
                     evapotranspiration: str | None = "hamon", elevation: ElevationGrid | None = None,
                     lapse_rate: LapseRate | None = None) -> Recipe:
    """Return a storm-transposition recipe with its temperature co-transposition declared.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A storm-transposition recipe decided on ``catalog``.
    catalog : stochastics.catalog.StormCatalog
        The catalog the recipe's storms index.
    temperature : stochastics.catalog.temperature.CatalogTemperature
        The catalog's temperature blocks.
    evapotranspiration : {"hamon", None}, default "hamon"
        The ET method the holder computes from the temperature (recorded; None for temperature alone).
    elevation : stochastics.geometry.elevation.ElevationGrid, optional
        Terrain on the catalog grid, given together with ``lapse_rate``.
    lapse_rate : stochastics.geometry.elevation.LapseRate, optional
        The lapse rate, given together with ``elevation``. A rate other than ``LapseRate.none()`` records
        ``configuration.temperature.elevation_adjustment`` and ``inputs.elevation_fingerprint``; without an
        adjustment neither is written and the recipe is unchanged.

    Returns
    -------
    stochastics.recipe.model.Recipe
        The recipe with ``configuration.temperature`` and ``inputs.temperature_fingerprint``.

    Raises
    ------
    TypeError
        If ``elevation`` or ``lapse_rate`` has the wrong type.
    ValueError
        If only one of ``elevation`` and ``lapse_rate`` is given.
    RecipeValidationError
        With code ``sst-temperature`` when the recipe is not a storm-transposition recipe of the catalog, already
        declares temperature, the blocks do not cover its windows, or the elevation lies on another grid.
    """
    if (elevation is None) != (lapse_rate is None):
        raise ValueError("Supply both elevation and lapse_rate, or neither.")
    if elevation is not None and not isinstance(elevation, ElevationGrid):
        raise TypeError(f"elevation must be an ElevationGrid; got {type(elevation).__name__}.")
    if lapse_rate is not None and not isinstance(lapse_rate, LapseRate):
        raise TypeError(f"lapse_rate must be a LapseRate; got {type(lapse_rate).__name__}.")
    adjusted = lapse_rate is not None and lapse_rate.method != "none"
    if elevation is not None and elevation.grid != catalog.grid:
        _fail("The elevation grid must lie on the catalog's grid.")
    manifest = recipe.manifest
    if not manifest.design.startswith("sst-"):
        _fail(f"Temperature co-transposes with storm-transposition events; the recipe's design is {manifest.design!r}.")
    if "temperature" in manifest.configuration:
        _fail("The recipe already declares its temperature.")
    if evapotranspiration not in ("hamon", None):
        raise ValueError(f"evapotranspiration must be 'hamon' or None; got {evapotranspiration!r}.")
    if manifest.inputs.get("catalog_fingerprint") not in (None, catalog.content_fingerprint):
        _fail("The recipe was decided on another catalog.")
    if catalog.has_temperature and not temperature.attaches(catalog, manifest.grid.unit_system):
        # A catalog attached from these mapped blocks is settled by identity above; any other is compared by
        # fingerprint (one pass over the temperature).
        working = temperature.attach(catalog, manifest.grid.unit_system)
        if working.content_fingerprint != catalog.content_fingerprint:
            _fail("The catalog carries other temperature than the blocks given (or another unit system than the "
                  "recipe grid's).")
    try:
        temperature.check_catalog(catalog)
    except ValueError as error:
        _fail(str(error))
    grid = manifest.grid
    offset_hours = grid.antecedent_offset_steps * grid.time_step_hours
    if float(temperature.antecedent_hours) != offset_hours:
        _fail(f"The temperature blocks start {temperature.antecedent_hours} h before each storm; the recipe's windows "
              f"start {offset_hours:g} h before it.")
    window_hours = grid.window_steps * grid.time_step_hours
    events = recipe.events()
    routed = events["status"] == 0
    storms = np.unique(events["storm_index"][routed].astype(np.int64))

    def spanned(j: int) -> int:
        offset = (temperature.window_start(j) - temperature.block_start(j)).total_seconds() / 3600.0
        return int(math.ceil((offset + window_hours) / 24.0 - 1e-12))

    needs = {int(j): spanned(int(j)) for j in storms}
    needed = max(needs.values(), default=window_days(recipe))
    if temperature.days < needed:
        _fail(f"The event windows span up to {needed} calendar days; the temperature blocks hold at most "
              f"{temperature.days}.")
    short = [j for j, days in needs.items() if temperature.storm_days[j] < days]
    if short:
        _fail(f"{len(short)} routed storms hold fewer days of temperature than their windows span (the archive ends "
              f"inside their window); first catalog indices {short[:5]}.")
    configuration = dict(manifest.configuration)
    configuration["temperature"] = {"application": CO_TRANSPOSED, "placement": "precipitation",
                                    "statistic": "daily-mean", "units": "K",
                                    "antecedent_hours": temperature.antecedent_hours, "days": needed,
                                    "evapotranspiration": evapotranspiration}
    if catalog.precipitation_fingerprint != temperature.content_fingerprint:
        changes = catalog._changes_since(temperature.content_fingerprint)
        if changes is None or "arrival-rate" in changes:
            configuration["temperature"]["catalog_rate"] = {
                "temperature_catalog_fingerprint": temperature.content_fingerprint,
                "arrival_rate": catalog.arrival_rate, "arrival_rate_source": catalog.arrival_rate_source}
        if changes is not None and "selection-weights" in changes:
            configuration["temperature"]["catalog_selection_weights"] = {
                "temperature_catalog_fingerprint": temperature.content_fingerprint,
                "selection_weights_sha256": hashlib.sha256(catalog.selection_weights.tobytes()).hexdigest(),
                "selection_weight_source": catalog.selection_weight_source}
    if adjusted:
        configuration["temperature"]["elevation_adjustment"] = {
            **lapse_rate.to_dict(), "calendar": "block-day-month", "elevation_source": elevation.source}
    inputs = dict(manifest.inputs)
    inputs["temperature_fingerprint"] = temperature.fingerprint
    if adjusted:
        inputs["elevation_fingerprint"] = elevation.fingerprint
    new_manifest = replace(manifest, configuration=configuration, inputs=inputs, chunks=(), members={})
    return Recipe(manifest=new_manifest, chunks=recipe.chunks, realizations=recipe.realizations,
                  strata=recipe.strata, chains=recipe.chains, patterns=recipe.patterns, units=recipe.units,
                  slots=recipe.slots, secondary_patterns=recipe.secondary_patterns)


def _record_fail(message: str) -> None:
    """Raise the record-temperature refusal."""
    raise RecipeValidationError(RECORD_TEMPERATURE, message)


def _iso_day(ticks: int) -> str:
    """Return ``yyyy-mm-dd`` of .NET ticks (the one day formatter of the event-date refusals)."""
    return datetime_from_ticks(int(ticks)).date().isoformat()


def _covered(record: ChainRecord, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Return whether the record holds valid steps over every instant of each ``[start, end)`` span.

    A span is covered when the record's steps reach from at or before its start to at or after its end and every step
    that overlaps it is valid.
    """
    ticks = record.calendar_ticks
    step = record.step_ticks
    lo = np.searchsorted(ticks, starts - step, side="right")
    hi = np.searchsorted(ticks, ends, side="left")
    invalid = np.concatenate(([0], np.cumsum(~record.valid, dtype=np.int64)))
    inside = (hi > lo) & (lo < ticks.size)
    first = ticks[np.minimum(lo, ticks.size - 1)]
    last = ticks[np.maximum(hi - 1, 0)]
    return inside & (first <= starts) & (last + step >= ends) & (invalid[hi] - invalid[lo] == 0)


def _holder_reads(record: ChainRecord, starts: np.ndarray, ends: np.ndarray, first: np.ndarray,
                  last: np.ndarray) -> np.ndarray:
    """Return whether a holder reading the record by its own rule can read each window.

    The holder interpolates its step temperatures between valid samples and forms each required day's extremes from the
    day's samples: it needs a valid sample at or before the window's first step ``starts`` and at or after its last
    step's start ``ends``, and in every required day ``d`` of ``[first, last)`` a valid sample in ``[d, d + 1 day)``
    and one in ``(d, d + 1 day]``. A daily-stamped record therefore needs the stamp of the midnight after the window.
    """
    ok = np.zeros(starts.shape, dtype=bool)
    stamps = record.calendar_ticks[np.asarray(record.valid, dtype=bool)]
    if stamps.size == 0:
        return ok
    ok = (stamps[0] <= starts) & (stamps[-1] >= ends)
    days = (last - first) // _TICKS_PER_DAY
    for k in range(int(days.max()) if days.size else 0):
        day = first + k * _TICKS_PER_DAY
        lower = np.searchsorted(stamps, day + _TICKS_PER_DAY, "left") > np.searchsorted(stamps, day, "left")
        upper = np.searchsorted(stamps, day + _TICKS_PER_DAY, "right") > np.searchsorted(stamps, day, "right")
        ok &= (k >= days) | (lower & upper)
    return ok


def _window_covered(record: ChainRecord, starts: np.ndarray, step_ticks: int, steps: int) -> tuple[np.ndarray, np.ndarray,
                                                                                                    np.ndarray]:
    """Return whether the record covers each window starting at ``starts`` (the span rule and the holder's own reading),
    with the spans' first and last midnights."""
    first, last = _day_spans(starts, step_ticks, steps)
    covered = _covered(record, first, last) & _holder_reads(record, starts, starts + (steps - 1) * step_ticks, first,
                                                             last)
    return covered, first, last


def _day_spans(starts: np.ndarray, step_ticks: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the whole calendar days a holder reads for windows starting at ``starts``.

    The span is ``[day(t0 - dt), ceil_day(t0 + (n - 1) dt))`` with ``t0`` the window start, ``dt`` the step and ``n``
    the window's steps, ``ceil_day(x)`` being ``x`` at midnight and the next midnight otherwise: the day before the
    first step (a step-0 daily extreme, the first-day lookback of a Hamon evapotranspiration) through the day of the
    last step's start (contracts Section 30.15).
    """
    before = starts - step_ticks
    first = before - before % _TICKS_PER_DAY
    end = starts + (steps - 1) * step_ticks
    last = end + (-end) % _TICKS_PER_DAY
    return first, last


def _storm_driver_dates(manifest: object, c: dict, catalog: StormCatalog | None, routed: np.ndarray, fail: object,
                        new_columns: dict) -> np.ndarray:
    """Return a storm-transposition recipe's driver dates (its storms' dates), adding the ``event_date`` group to
    ``new_columns`` from the catalog when the recipe carries none; ``fail`` raises the caller's refusal."""
    if catalog is not None and manifest.inputs.get("catalog_fingerprint") not in (None, catalog.content_fingerprint):
        fail("The recipe was decided on another catalog.")
    if "driver_date" in c:
        driver = np.asarray(c["driver_date"], dtype=np.int64)
        if np.any(np.asarray(c["driver_source"])[driver >= 0] != DRIVER_SOURCES["catalog"]):
            fail("A storm-transposition recipe's driver dates are its storms' dates (driver_source 3).")
        return driver
    if catalog is None:
        raise ValueError("A storm-transposition recipe without driver dates is dated by its catalog's storms; "
                         "pass the catalog.")
    storms = np.asarray(c["storm_index"], dtype=np.int64)
    storm_ticks = np.array([dotnet_ticks(storm.storm_date) for storm in catalog.storms], dtype=np.int64)
    if storms.size and (storms.min() < -1 or storms.max() >= storm_ticks.size):
        fail("A storm_index lies outside the catalog.")
    if np.any(routed & (storms < 0)):
        fail("Every routed event needs a storm to date its window; a routed row has storm_index -1.")
    driver = np.where(storms >= 0, storm_ticks[np.maximum(storms, 0)], -1).astype(np.int64)
    new_columns.update({"driver_date": driver, "driver_position": np.full(storms.size, -1, dtype=np.int64),
                        "driver_source": np.full(storms.size, DRIVER_SOURCES["catalog"], dtype=np.int8)})
    return driver


def _storm_calendar(manifest: object, c: dict, driver: np.ndarray, configuration: dict, new_columns: dict) -> None:
    """Start every storm-named event at its storm date less the antecedent offset and declare the calendar."""
    grid = manifest.grid
    antecedent_hours = grid.antecedent_offset_steps * grid.time_step_hours
    antecedent_ticks = int(round(antecedent_hours * _TICKS_PER_HOUR))
    start = np.asarray(c["event_start"], dtype=np.int64).copy()
    named = driver >= 0
    start[named] = driver[named] - antecedent_ticks
    new_columns["event_start"] = start
    configuration["event_dates"] = {"day": STORM_DATE, "antecedent_hours": antecedent_hours}


def with_storm_dates(recipe: Recipe, *, catalog: StormCatalog | None = None) -> Recipe:
    """Return a storm-transposition recipe whose events start at their storms' real dates.

    Every event of a storm-transposition recipe is a catalog storm carrying its real ``storm_date``; the recipe's
    ``event_start`` is otherwise the month anchor on the grid's anchor year. Under this calendar each event naming a
    storm starts at its storm date less the antecedent offset (``antecedent_offset_steps * time_step_hours``), the
    real start of its run window, so a holder reads every calendar input (monthly parameters, annual patterns,
    operations) on the storm's own dates. The row's ``month`` stays its storm's month. A row naming no storm (the
    empty year of annual strata) keeps its start. Nothing is drawn and no stream moves.

    ``with_record_temperature`` declares this calendar itself for a storm-transposition recipe; call this after
    ``with_temperature`` (co-transposed temperature) and after ``add_initial_conditions``.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A storm-transposition recipe.
    catalog : stochastics.catalog.StormCatalog, optional
        The recipe's catalog: required when the recipe carries no ``driver_date`` yet (each event is dated by its
        storm's ``storm_date``, the ``event_date`` group added), checked against ``inputs.catalog_fingerprint`` when
        given.

    Returns
    -------
    stochastics.recipe.model.Recipe
        The recipe with the storms' starts in ``event_start``, the ``event_date`` group where it lacked it, and
        ``configuration.event_dates = {"day": "storm-date", "antecedent_hours": ...}``.

    Raises
    ------
    ValueError
        If the recipe carries no driver dates and no catalog is given.
    RecipeValidationError
        With code ``storm-dates`` when the recipe is not a storm-transposition recipe, already declares its event
        dates, was decided on another catalog, names a storm outside it, or routes a row without a storm.
    """
    def fail(message: str) -> None:
        raise RecipeValidationError(STORM_DATES, message)

    manifest = recipe.manifest
    if not manifest.design.startswith("sst-"):
        fail(f"A storm-date calendar belongs to storm-transposition recipes; the recipe's design is {manifest.design!r}.")
    configured = manifest.configuration or {}
    if "event_dates" in configured:
        fail("The recipe already declares its event dates.")
    events = recipe.events()
    c = events.columns
    routed = np.asarray(c["status"]) == EventStatus.ROUTE
    new_columns: dict[str, np.ndarray] = {}
    driver = _storm_driver_dates(manifest, c, catalog, routed, fail, new_columns)
    configuration = dict(configured)
    _storm_calendar(manifest, c, driver, configuration, new_columns)
    new_manifest = replace(manifest, configuration=configuration, chunks=(), members={})
    return recipe._with_events(new_manifest, {**dict(c), **new_columns})


def with_record_temperature(recipe: Recipe, record: ChainRecord, *, catalog: StormCatalog | None = None,
                            mode: str = "date", half_width: int = 14, master_seed: int | None = None) -> Recipe:
    """Return a recipe that reads each event's temperature from the model's own record at its event date.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A storm-transposition recipe, or a rainfall-frequency recipe generated with event dates
        (``generate_rainfall_frequency(..., event_dates=True)``). Initial conditions, when the recipe takes them, are
        added first (``add_initial_conditions``), so the temperature reads their resampled date.
    record : stochastics.chains.record.ChainRecord
        The calendar and validity of the temperature record the holder reads (hourly or daily, as it holds it); its
        fingerprint is recorded as ``inputs.record_fingerprints["temperature"]``.
    catalog : stochastics.catalog.StormCatalog, optional
        A storm-transposition recipe's catalog: required when the recipe carries no ``driver_date`` yet (it dates
        each event by its storm's ``storm_date``), checked against ``inputs.catalog_fingerprint`` when given. Not
        read for a rainfall-frequency recipe.
    mode : {"date", "season"}, default "date"
        A rainfall-frequency recipe without initial conditions: the window D' is drawn in around the driver date,
        the record's covered days within ``half_width`` leap-free days of D's day of year, or in D's calendar month
        (as ``add_initial_conditions`` modes ``date`` and ``season``). A cell layout restricts this pool
        to the assigned anchor water year. Not read otherwise.
    half_width : int, default 14
        The ``date`` window's half-width in days.
    master_seed : int, optional
        The master seed of that draw's ``EventDate.Window`` stream; defaults to the recipe's own.

    Returns
    -------
    stochastics.recipe.model.Recipe
        The recipe with the ``temperature_date`` column (and, where it lacked them, the event-date columns it
        reads), ``configuration.temperature`` and the record's fingerprint. A storm-transposition recipe also takes
        the storm-date calendar (``with_storm_dates``) unless it already declares its event dates: each event starts at
        its storm date less the antecedent offset, so the holder reads its calendar on the storm's own days.

    Raises
    ------
    TypeError
        If ``record`` is not a ``ChainRecord``.
    ValueError
        If ``mode``, ``half_width`` or ``master_seed`` is out of its domain, the record carries features, or a
        storm-transposition recipe without driver dates comes without its catalog.
    RecipeValidationError
        With code ``record-temperature`` when the recipe already declares its temperature or carries
        ``temperature_date``, is neither a storm-transposition recipe nor a rainfall-frequency recipe with event
        dates, was decided on another catalog, has no covered day in a drawn window, or a routed event's
        temperature window's required days are not covered by valid record steps (see the notes).

    Notes
    -----
    An event's temperature window is its run window moved to its temperature date: it starts at
    ``temperature_date + (driver_date - day(driver_date)) - antecedent_offset_steps * time_step_hours`` and lasts
    ``window_steps * time_step_hours``. With ``t0`` that start, ``dt`` the step and ``n`` the window steps, the record
    must hold every whole calendar day of ``[day(t0 - dt), ceil_day(t0 + (n - 1) dt))`` (``ceil_day(x)`` = ``x`` at
    midnight, the next midnight otherwise; the day before the window serves a holder's step-0 daily extremes and
    first-day evapotranspiration lookback): its steps reach from at or before the first midnight to at or after the
    last, and every step overlapping that span is valid. The holder's own reading must also succeed: a valid sample at
    or before ``t0`` and at or after ``t0 + (n - 1) dt``, and in every required day ``d`` a valid sample in
    ``[d, d + 1 day)`` and one in ``(d, d + 1 day]`` (a daily-stamped record needs the stamp of the midnight after the
    window). Only routed events are checked; an unrouted event keeps its
    date, or -1 when it names no storm. ``configuration.temperature.antecedent_hours`` records the antecedent offset
    used, so a holder can compare it with its own.
    """
    from stochastics.recipe.initial_conditions import (  # noqa: PLC0415
        EVENT_DATE_WINDOW_STREAM,
        _anchor_years,
        _uniforms,
        effective_layout,
        season_window,
    )

    if not isinstance(record, ChainRecord):
        raise TypeError(f"record must be a ChainRecord; got {type(record).__name__}.")
    if record.features is not None:
        raise ValueError("The temperature record's ChainRecord holds its calendar and validity only; give it no features.")
    manifest = recipe.manifest
    configured = manifest.configuration or {}
    if "temperature" in configured:
        _record_fail("The recipe already declares its temperature.")
    events = recipe.events()
    c = events.columns
    if "temperature_date" in c:
        _record_fail("The recipe already carries temperature dates.")
    grid = manifest.grid
    step_ticks = int(round(grid.time_step_hours * _TICKS_PER_HOUR))
    steps = int(grid.window_steps)
    antecedent_hours = grid.antecedent_offset_steps * grid.time_step_hours
    antecedent_ticks = int(round(antecedent_hours * _TICKS_PER_HOUR))
    routed = np.asarray(c["status"]) == EventStatus.ROUTE
    new_columns: dict[str, np.ndarray] = {}
    block: dict = {"application": RECORD_AT_EVENT_DATE, "statistic": "record", "antecedent_hours": antecedent_hours}
    streams = tuple(manifest.streams)
    if manifest.design.startswith("sst-"):
        driver = _storm_driver_dates(manifest, c, catalog, routed, _record_fail, new_columns)
        temperature_date = np.where(driver >= 0, driver - driver % _TICKS_PER_DAY, -1).astype(np.int64)
        block["date"] = "driver-date"
    else:
        if manifest.design != "rainfall-frequency" or "event_dates" not in configured or "driver_date" not in c:
            _record_fail("A record-read temperature needs event dates: a storm-transposition recipe, or a "
                         "rainfall-frequency recipe generated with event_dates=True; the recipe's design is "
                         f"{manifest.design!r}" + (" without event dates." if manifest.design == "rainfall-frequency"
                                                   else "."))
        driver = np.asarray(c["driver_date"], dtype=np.int64)
        block["date"] = "resampled-date"
        if "resampled_date" in c:
            temperature_date = np.asarray(c["resampled_date"], dtype=np.int64).copy()
        else:
            season = season_window(mode, half_width)
            if master_seed is None:
                master_seed = manifest.seeds.master_seed
            if isinstance(master_seed, bool) or not 0 <= operator.index(master_seed) < 2 ** 31:
                raise ValueError(f"master_seed must be an integer in [0, 2**31); got {master_seed!r}.")
            master_seed = operator.index(master_seed)
            if any(stream.name == EVENT_DATE_WINDOW_STREAM for stream in streams):
                _record_fail(f"The recipe already records the stream {EVENT_DATE_WINDOW_STREAM!r}.")
            counts = manifest.counts
            layout = effective_layout(manifest.seeds.stream_layout)
            uniforms = _uniforms(master_seed, layout, counts.realizations, counts.events_per_realization)
            if uniforms.size != events.rows:
                _record_fail(f"The recipe holds {events.rows} events; its counts declare {uniforms.size}.")
            # Candidate days: the record's days whose whole window is covered by valid steps.
            ticks = record.calendar_ticks
            day_first = int(ticks[0]) + (-int(ticks[0])) % _TICKS_PER_DAY
            days = np.arange(day_first, int(ticks[-1]) + record.step_ticks, _TICKS_PER_DAY, dtype=np.int64)
            covered, _, _ = _window_covered(record, days, step_ticks, steps)  # Mode 2: no offset, 00:00 dates
            days = days[covered]
            keys = season.keys(days)
            temperature_date = np.full(events.rows, -1, dtype=np.int64)
            assigned = None
            if configured.get("water_year_cells"):
                from stochastics.recipe.cells import cell_years  # noqa: PLC0415

                assigned = cell_years(recipe)[c["year_id"]]
            for ticks_d in np.unique(driver).tolist():
                rows = np.flatnonzero(driver == ticks_d)
                target = int(season.keys(np.array([ticks_d], dtype=np.int64))[0])
                distance = np.abs(keys - target)
                distance = np.minimum(distance, season.key_count - distance)
                candidates = days[distance <= season.width]
                anchors = _anchor_years(candidates, ticks_d) if assigned is not None else None
                for year in np.unique(assigned[rows]) if assigned is not None else [None]:
                    members = rows if year is None else rows[assigned[rows] == year]
                    pool = candidates if year is None else candidates[anchors == year]
                    if pool.size == 0:
                        if np.any(routed[members]):
                            where = "" if year is None else f" in water year {year}"
                            _record_fail(f"No day of the temperature record whose window it covers lies in the {mode} "
                                         f"window of event date {_iso_day(ticks_d)}{where}.")
                        continue
                    k = (uniforms[members] * pool.size).astype(np.int64)
                    temperature_date[members] = pool[np.minimum(k, pool.size - 1)]
            new_columns["resampled_date"] = temperature_date.copy()
            streams = streams + (StreamRecord(EVENT_DATE_WINDOW_STREAM, layout,
                                              "record-temperature resampled date D' (one per event)"),)
            block["date_draw"] = {"mode": mode, "half_width": season.width if mode == "date" else 0,
                                  "seed": {"master_seed": master_seed,
                                           "stream_seed": derive_seed(master_seed, EVENT_DATE_WINDOW_STREAM),
                                           "stream_layout": layout},
                                  "stream": EVENT_DATE_WINDOW_STREAM}
    bad = np.flatnonzero(routed & ((temperature_date < 0) | (driver < 0)))
    if bad.size:
        _record_fail(f"Routed row {int(bad[0])} has no event date to read its temperature at.")
    rows = np.flatnonzero(routed)
    # The run window moved to the temperature date: the driver's time of day kept, the antecedent offset taken off.
    starts = temperature_date[rows] + driver[rows] % _TICKS_PER_DAY - antecedent_ticks
    covered, first, last = _window_covered(record, starts, step_ticks, steps)
    if not np.all(covered):
        at = int(np.flatnonzero(~covered)[0])
        row = int(rows[at])
        _record_fail(f"The temperature record does not cover the window of event {int(c['event_index'][row])} "
                     f"(temperature date {_iso_day(int(temperature_date[row]))}, days {_iso_day(int(first[at]))} to "
                     f"{_iso_day(int(last[at]) - _TICKS_PER_DAY)}) with valid steps; the record spans "
                     f"{_iso_day(int(record.calendar_ticks[0]))} to {_iso_day(int(record.calendar_ticks[-1]))}.")
    new_columns["temperature_date"] = temperature_date
    configuration = dict(configured)
    configuration["temperature"] = block
    if manifest.design.startswith("sst-") and "event_dates" not in configured:
        # Column snow reads the storm's own days: the events start at their storms' real dates (with_storm_dates).
        _storm_calendar(manifest, c, driver, configuration, new_columns)
    inputs = dict(manifest.inputs)
    fingerprints = dict(inputs.get("record_fingerprints") or {})
    fingerprints[TEMPERATURE_KEY] = record.fingerprint
    inputs["record_fingerprints"] = fingerprints
    new_manifest = replace(manifest, streams=streams, configuration=configuration, inputs=inputs, chunks=(),
                           members={})
    return recipe._with_events(new_manifest, {**dict(c), **new_columns})
