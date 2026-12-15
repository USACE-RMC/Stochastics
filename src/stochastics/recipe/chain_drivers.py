"""The nonparametric drivers: recipes of date-index chains over an inflow record or a meteorologic record.

Two drivers resample an observed record instead of drawing magnitudes from a frequency curve. Both emit a
recipe (contract ``stochastics.recipe`` 1.0) whose rows reference **date-index chains** held in the recipe's
chain table: indices into the record, never values. The model, or whoever holds the record, gathers its series
by those indices (``source_indices``, then ``stochastics.chains.gather`` or ``RecordSeries.gather``), routes or
simulates, and returns one response per event row. The post-processor's annual-maximum measure assembles the
responses by ``year_id`` (the ``nominal-year`` weight scope).

- ``generate_inflow_record_events``: design ``chain-inflow-events``, column ``chain__primary``. Either event
  windows (one chain per window, every window of a synthetic year anchored at the model grid's anchor day of
  a listed month, the season pool of the anchor month kept for the whole window: month plus or minus one by
  default) or horizons (one chain per horizon of whole calendar years, the season pool re-evaluated at every
  step: day of year plus or minus 15 days by default), over an inflow record such as USGS daily or
  instantaneous values.
- ``generate_continuous_met``: design ``chain-continuous``, column ``chain__met``. Horizons only, over the AORC
  basin record or a gauge record: precipitation, temperature and every other series of the record follow one
  shared chain, so their spatial and cross-variable dependence is the record's own.
- ``source_indices`` and ``step_year_ids``: the record indices an event row's chain visits (composed through its
  record variant) and the synthetic year of every chain step, for the model that gathers and extracts annual
  maxima.

Each synthetic year is one row of a horizon (``year_id`` the horizon's years in order) or one group of event
windows (``year_id`` the year); every row carries the weight of its year, ``1 / years``. Record knowledge
uncertainty is a year-block bootstrap of the record: a record variant per realization (``FullUncertainty``,
referenced from the realization table) or per knowledge-uncertainty group (``Predictive``: per horizon, or per
synthetic year of event windows), kept in the chain table as an index map over the record's own axis. The chains
of a realization or group are drawn on its variant, so their indices are positions that compose through the map.

Random streams: the chains use ``Chain:<role>`` and the variants ``Chain:<role>.Variant``
(``stochastics.chains.chain_generator``), recorded in the manifest. In a single pass the seed of chain ``c`` is
``seed_vector(master_seed, "Chain:<role>", C)[c]``; in ``FullUncertainty`` realization ``r`` draws its ``C`` chain
seeds from a Mersenne Twister seeded with ``seed_vector(master_seed, "Chain:<role>", R)[r]``. A variant's draws
come from a Mersenne Twister seeded with ``seed_vector(master_seed, "Chain:<role>.Variant", G)[g]`` for its
realization or group ``g``. Every chain consumes a fixed number of draws per step, so a longer horizon extends a
shorter one step for step and more realizations or years extend fewer.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from stochastics._version import __version__
from stochastics.chains import METHODS, ChainRecord, DateIndexChainSampler, SeasonWindow, chain_generator
from stochastics.identity import dotnet_ticks
from stochastics.random import INT32_MAX, MersenneTwister
from stochastics.recipe.model import (
    ChainTable,
    GridDeclaration,
    RealizationTable,
    Recipe,
    RecipeCounts,
    RecipeManifest,
    SeedDeclaration,
    StreamRecord,
)
from stochastics.recipe.schema import ANCHOR_YEAR, EventStatus
from stochastics.records.series import RecordSeries

__all__ = [
    "CONTINUOUS_ROLE",
    "INFLOW_ROLE",
    "STRUCTURES",
    "chain_events_per_realization",
    "generate_continuous_met",
    "generate_inflow_record_events",
    "source_indices",
    "step_year_ids",
]

INFLOW_ROLE = "primary"
"""The chain role of the nonparametric inflow-record driver (column ``chain__primary``, stream ``Chain:primary``)."""

CONTINUOUS_ROLE = "met"
"""The chain role of the continuous meteorologic driver (column ``chain__met``, stream ``Chain:met``)."""

STRUCTURES = ("event-windows", "horizons")
"""The chain structures: one chain per event window, or one chain per horizon of whole calendar years."""

_TICKS_PER_DAY = 864_000_000_000
_TICKS_PER_HOUR = 36_000_000_000
_DAYS_PER_YEAR_BLOCK = 365
_SETTINGS = {"block": ("block_steps",), "stationary": ("mean_block_steps", "circular"), "knn": ("k",)}


# -- validation helpers ----------------------------------------------------------------------------------------

def _positive_int(value: object, name: str) -> int:
    """Return ``value`` as a positive int, naming it on failure."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer; got {value!r}.") from None
    if number < 1:
        raise ValueError(f"{name} must be a positive integer; got {number}.")
    return int(number)


def _master_seed(value: object) -> int:
    """Return the master seed, an integer in ``[0, 2**31)``."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("master_seed must be an integer.")
    try:
        seed = operator.index(value)
    except TypeError:
        raise TypeError(f"master_seed must be an integer; got {value!r}.") from None
    if not 0 <= seed < 2 ** 31:
        raise ValueError(f"master_seed must lie in [0, 2**31); got {seed}.")
    return int(seed)


def _chain_record(record: object, features: Sequence[str] | str | None, feature_weights: object,
                  series: Sequence[str] | str | None) -> tuple[ChainRecord, list[str] | None]:
    """Return the chain record of a ``RecordSeries`` or ``ChainRecord`` and the feature names used."""
    if isinstance(record, ChainRecord):
        if features is not None or feature_weights is not None or series is not None:
            raise ValueError("features, feature_weights and series apply to a RecordSeries; a ChainRecord already "
                             "carries its validity and features.")
        return record, None
    if isinstance(record, RecordSeries):
        chain_record = record.chain_record(features=features, feature_weights=feature_weights, names=series)
        chosen = record.default_features if features is None else (
            (features,) if isinstance(features, str) else tuple(features))
        return chain_record, list(chosen)
    raise TypeError(f"record must be a RecordSeries or a ChainRecord; got {type(record).__name__}.")


def _settings(method: object, block_steps: object, mean_block_steps: object, circular: object,
              k: object) -> dict[str, Any]:
    """Return the sampler settings of a method, refusing settings the method does not use."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}.")
    given = {"block_steps": block_steps, "mean_block_steps": mean_block_steps,
             "circular": circular if circular else None, "k": k}
    extra = sorted(name for name, value in given.items() if value is not None and name not in _SETTINGS[method])
    if extra:
        raise ValueError(f"method {method!r} does not use {extra}.")
    if method == "block":
        if block_steps is None:
            raise ValueError("method 'block' requires block_steps.")
        return {"block_steps": _positive_int(block_steps, "block_steps")}
    if method == "stationary":
        if mean_block_steps is None or isinstance(mean_block_steps, bool):
            raise ValueError("method 'stationary' requires mean_block_steps (a number of at least 1).")
        mean = float(mean_block_steps)
        if not np.isfinite(mean) or mean < 1.0:
            raise ValueError(f"mean_block_steps must be finite and at least 1; got {mean_block_steps!r}.")
        return {"mean_block_steps": mean, "circular": bool(circular)}
    return {} if k is None else {"k": _positive_int(k, "k")}


def _window(window: object, default: SeasonWindow, name: str) -> SeasonWindow:
    """Return a season window or the default."""
    if window is None:
        return default
    if not isinstance(window, SeasonWindow):
        raise TypeError(f"{name} must be a SeasonWindow; got {type(window).__name__}.")
    return window


def _ticks(year: int, month: int, day: int) -> int:
    """Return the naive .NET ticks of a date, naming a date outside the calendar."""
    try:
        return dotnet_ticks(datetime(year, month, day))
    except (ValueError, OverflowError) as error:
        raise ValueError(f"the date {year:04d}-{month:02d}-{day:02d} lies outside the calendar: {error}") from None


# -- the plan ---------------------------------------------------------------------------------------------------

class _Plan:
    """The chain layout of one driver run: rows, chains, starts and the knowledge-uncertainty groups."""

    def __init__(self, structure: str, record: ChainRecord, grid: GridDeclaration | None, years: int,
                 window_steps: object, months: object, horizon_years: object, horizon_start_month: object,
                 unit_system: str) -> None:
        step_ticks = record.step_ticks
        self.structure = structure
        self.years = years
        if structure == "event-windows":
            if horizon_years is not None:
                raise ValueError("horizon_years applies to the horizons structure only.")
            if horizon_start_month != 1:
                raise ValueError("horizon_start_month applies to the horizons structure only.")
            if window_steps is None:
                raise ValueError("the event-windows structure requires window_steps (record steps per window).")
            self.chain_steps = _positive_int(window_steps, "window_steps")
            month_list = list(range(1, 13)) if months is None else list(months)
            if not month_list:
                raise ValueError("months must name at least one month.")
            for month in month_list:
                if isinstance(month, (bool, np.bool_)) or not isinstance(month, (int, np.integer)) \
                        or not 1 <= int(month) <= 12:
                    raise ValueError(f"months must hold calendar months 1 to 12; got {month!r}.")
            if len(set(int(m) for m in month_list)) != len(month_list):
                raise ValueError("months must not repeat a month.")
            self.months = [int(m) for m in month_list]
            self.rows_per_chain = 1
            self.chains_per_year = len(self.months)
        else:
            if window_steps is not None or months is not None:
                raise ValueError("window_steps and months apply to the event-windows structure only.")
            if horizon_years is None:
                raise ValueError("the horizons structure requires horizon_years.")
            self.horizon_years = _positive_int(horizon_years, "horizon_years")
            if years % self.horizon_years:
                raise ValueError(f"years ({years}) must be a whole number of horizons of horizon_years "
                                 f"({self.horizon_years}).")
            if isinstance(horizon_start_month, (bool, np.bool_)) or not isinstance(horizon_start_month,
                                                                                   (int, np.integer)) \
                    or not 1 <= int(horizon_start_month) <= 12:
                raise ValueError(f"horizon_start_month must be a calendar month 1 to 12; got "
                                 f"{horizon_start_month!r}.")
            self.start_month = int(horizon_start_month)
            if _TICKS_PER_DAY % step_ticks:
                raise ValueError(f"a horizon of whole calendar years needs a record step that divides a day; the "
                                 f"record step is {record.step_hours} hours.")
            self.rows_per_chain = self.horizon_years
            self.chains_per_year = None
        factor = None
        if grid is None:
            anchor_year = ANCHOR_YEAR
        else:
            if not isinstance(grid, GridDeclaration):
                raise TypeError(f"grid must be a GridDeclaration; got {type(grid).__name__}.")
            anchor_year = grid.anchor_year
            ratio = record.step_hours / grid.time_step_hours
            if ratio < 1.0 or not float(ratio).is_integer():
                raise ValueError(f"the record step ({record.step_hours} hours) must be a whole multiple of the grid "
                                 f"step ({grid.time_step_hours} hours).")
            factor = int(ratio)
        self.anchor_year = anchor_year
        if structure == "horizons":
            if anchor_year + self.horizon_years > 9999:
                raise ValueError("the horizon reaches past the year 9999.")
            first = _ticks(anchor_year, self.start_month, 1)
            last = _ticks(anchor_year + self.horizon_years, self.start_month, 1)
            self.chain_steps = (last - first) // step_ticks
            self.year_starts = np.array([_ticks(anchor_year + h, self.start_month, 1)
                                         for h in range(self.horizon_years)], dtype=np.int64)
            self.chain_starts_in_year = np.array([first], dtype=np.int64)
        if grid is None:
            grid = GridDeclaration(time_step_hours=record.step_hours, window_steps=int(self.chain_steps),
                                   critical_duration_hours=record.step_hours, anchor_year=anchor_year,
                                   anchor_day_of_month=15, unit_system=unit_system)
        elif grid.window_steps != self.chain_steps * factor:
            raise ValueError(f"grid.window_steps ({grid.window_steps}) must equal the chain length in grid steps "
                             f"({self.chain_steps} record steps of {record.step_hours} hours = "
                             f"{self.chain_steps * factor} grid steps).")
        self.grid = grid
        if structure == "event-windows":
            self.window_starts = np.array([_ticks(anchor_year, m, grid.anchor_day_of_month) for m in self.months],
                                          dtype=np.int64)
            if int(self.window_starts.max()) + (self.chain_steps - 1) * step_ticks > 3_155_378_975_999_999_999:
                raise ValueError("the event window reaches past the .NET DateTime range.")
        # Rows and chains per realization.
        if structure == "event-windows":
            self.chains = years * self.chains_per_year
            self.rows = self.chains
            self.row_year = np.repeat(np.arange(years, dtype=np.int32), self.chains_per_year)
            self.row_chain = np.arange(self.rows, dtype=np.int64)
            self.row_start = np.tile(self.window_starts, years)
            self.row_month = np.tile(np.asarray(self.months, dtype=np.int8), years)
            self.chain_start = self.row_start.copy()
            self.chain_group = self.row_year.astype(np.int64)
            self.groups = years
        else:
            horizons = years // self.horizon_years
            self.chains = horizons
            self.rows = years
            self.row_year = np.arange(years, dtype=np.int32)
            self.row_chain = np.repeat(np.arange(horizons, dtype=np.int64), self.horizon_years)
            self.row_start = np.tile(self.year_starts, horizons)
            self.row_month = np.full(years, self.start_month, dtype=np.int8)
            self.chain_start = np.full(horizons, int(self.year_starts[0]), dtype=np.int64)
            self.chain_group = np.arange(horizons, dtype=np.int64)
            self.groups = horizons

    def configuration(self) -> dict[str, Any]:
        """Return the structure's part of the manifest configuration."""
        document: dict[str, Any] = {"structure": self.structure, "chain_steps": int(self.chain_steps),
                                    "years": int(self.years), "anchor_year": int(self.anchor_year)}
        if self.structure == "event-windows":
            document["months"] = list(self.months)
            document["anchor_day_of_month"] = int(self.grid.anchor_day_of_month)
        else:
            document["horizon_years"] = int(self.horizon_years)
            document["horizons"] = int(self.chains)
            document["horizon_start_month"] = int(self.start_month)
        return document


# -- the shared generator ---------------------------------------------------------------------------------------

def _generate(*, design: str, role: str, structure: str, record: object, method: object, years: object,
              master_seed: object, window_steps: object, months: object, horizon_years: object,
              horizon_start_month: object, season_window: object, block_steps: object, mean_block_steps: object,
              circular: object, k: object, features: object, feature_weights: object, series: object, mode: object,
              realizations: object, record_uncertainty: object, variant_block_steps: object, variant_window: object,
              grid: object, unit_system: object) -> Recipe:
    """Generate a chain recipe (the shared body of both drivers)."""
    if structure not in STRUCTURES:
        raise ValueError(f"structure must be one of {STRUCTURES}; got {structure!r}.")
    settings = _settings(method, block_steps, mean_block_steps, circular, k)
    if method != "knn" and (features is not None or feature_weights is not None):
        raise ValueError("features and feature_weights apply to method 'knn' only.")
    if method != "knn" and isinstance(record, RecordSeries):
        features = ()
    chain_record, feature_names = _chain_record(record, features, feature_weights, series)
    if method == "knn" and chain_record.features is None:
        raise ValueError("method 'knn' requires a record with features (name them with features=, or give a "
                         "ChainRecord with features).")
    years = _positive_int(years, "years")
    seed = _master_seed(master_seed)
    if mode not in ("PointEstimate", "Predictive", "FullUncertainty"):
        raise ValueError(f"mode must be 'PointEstimate', 'Predictive' or 'FullUncertainty'; got {mode!r}.")
    realizations = _positive_int(realizations, "realizations")
    if mode != "FullUncertainty" and realizations != 1:
        raise ValueError(f"a {mode} recipe has one realization; got realizations={realizations}.")
    if not isinstance(record_uncertainty, (bool, np.bool_)):
        raise TypeError("record_uncertainty must be a bool.")
    record_uncertainty = bool(record_uncertainty)
    if mode == "PointEstimate" and record_uncertainty:
        raise ValueError("record_uncertainty needs mode 'Predictive' or 'FullUncertainty'; a PointEstimate recipe "
                         "carries no knowledge uncertainty.")
    if mode == "Predictive" and not record_uncertainty:
        raise ValueError("a Predictive recipe here samples record knowledge uncertainty; set "
                         "record_uncertainty=True or use mode 'PointEstimate'.")
    if not record_uncertainty and (variant_block_steps is not None or variant_window is not None):
        raise ValueError("variant_block_steps and variant_window apply only with record_uncertainty=True.")
    if unit_system not in ("USCustomary", "Metric"):
        raise ValueError(f"unit_system must be 'USCustomary' or 'Metric'; got {unit_system!r}.")
    record_key = chain_record.record_id
    if record_uncertainty and not record_key:
        raise ValueError("record_uncertainty needs a record with a non-empty record_id (it names the variant__ "
                         "column).")
    default_window = SeasonWindow.month(1) if structure == "event-windows" else SeasonWindow.day_of_year(15)
    window = _window(season_window, default_window, "season_window")
    anchor = "event" if structure == "event-windows" else "position"
    plan = _Plan(structure, chain_record, grid, years, window_steps, months, horizon_years, horizon_start_month,
                 unit_system)
    if method == "block" and settings["block_steps"] > chain_record.length:
        raise ValueError(f"block_steps ({settings['block_steps']}) must not exceed the record length "
                         f"({chain_record.length} steps).")
    if plan.chain_steps > np.iinfo(np.int32).max:
        raise ValueError("the chain length exceeds the int32 range of the recipe's chain lengths.")
    sampler = DateIndexChainSampler(chain_record, window, season_anchor=anchor)

    if record_uncertainty:
        steps_per_year = _DAYS_PER_YEAR_BLOCK * _TICKS_PER_DAY // chain_record.step_ticks \
            if _TICKS_PER_DAY % chain_record.step_ticks == 0 else None
        if variant_block_steps is None:
            if steps_per_year is None:
                raise ValueError("variant_block_steps is required when the record step does not divide a day.")
            variant_steps = int(steps_per_year)
        else:
            variant_steps = _positive_int(variant_block_steps, "variant_block_steps")
        if variant_steps > chain_record.length:
            raise ValueError(f"the record ({chain_record.length} steps) is shorter than one variant block "
                             f"({variant_steps} steps); lengthen the record or shorten variant_block_steps.")
        variant_sampler = DateIndexChainSampler(chain_record, _window(variant_window, SeasonWindow.day_of_year(15),
                                                                      "variant_window"), season_anchor="position")
    else:
        variant_steps = None
        variant_sampler = None

    layout = "stochastics-full-uncertainty-v1" if mode == "FullUncertainty" else "stochastics-single-pass-v1"
    chain_stream = f"Chain:{role}"
    variant_stream = f"Chain:{role}.Variant"
    # Chain seeds (see the module notes) and the knowledge-uncertainty groups the chains are drawn on.
    if mode == "FullUncertainty":
        realization_seeds = chain_generator(seed, role).next_integers(1, INT32_MAX, realizations)
        chain_seeds = [MersenneTwister(int(s)).next_integers(1, INT32_MAX, plan.chains) for s in realization_seeds]
        chain_groups = np.zeros(plan.chains, dtype=np.int64)
        variant_count = realizations
    else:
        chain_seeds = [chain_generator(seed, role).next_integers(1, INT32_MAX, plan.chains)]
        chain_groups = plan.chain_group if mode == "Predictive" else np.zeros(plan.chains, dtype=np.int64)
        variant_count = plan.groups if mode == "Predictive" else 0
    variant_seeds = chain_generator(seed, role, variant=True).next_integers(1, INT32_MAX, variant_count) \
        if record_uncertainty else np.zeros(0, dtype=np.int64)

    chain_ids: list[int] = []
    chain_values: list[np.ndarray] = []
    next_id = 0
    event_chain = np.empty(realizations * plan.rows, dtype=np.int64)
    event_variant = np.full(realizations * plan.rows, -1, dtype=np.int64)
    realization_variant = np.full(realizations, -1, dtype=np.int64)
    for r in range(realizations):
        chain_id_of = np.empty(plan.chains, dtype=np.int64)
        variant_id_of_group: dict[int, int] = {}
        for g in np.unique(chain_groups).tolist():
            members = np.flatnonzero(chain_groups == g)
            group_sampler = sampler
            if record_uncertainty:
                index = r if mode == "FullUncertainty" else int(g)
                variant = variant_sampler.variant_map(variant_steps, MersenneTwister(int(variant_seeds[index])))
                variant_id_of_group[int(g)] = next_id
                chain_ids.append(next_id)
                chain_values.append(variant)
                next_id += 1
                group_sampler = sampler.on_variant(variant)
            drawn = group_sampler.batch(method, plan.chain_start[members], int(plan.chain_steps),
                                        seeds=chain_seeds[r][members], **settings)
            for member, chain in zip(members.tolist(), drawn):
                chain_id_of[member] = next_id
                chain_ids.append(next_id)
                chain_values.append(chain.indices)
                next_id += 1
        rows = slice(r * plan.rows, (r + 1) * plan.rows)
        event_chain[rows] = chain_id_of[plan.row_chain]
        if record_uncertainty:
            if mode == "FullUncertainty":
                realization_variant[r] = variant_id_of_group[0]
            else:
                event_variant[rows] = np.array([variant_id_of_group[int(g)]
                                                for g in plan.chain_group[plan.row_chain].tolist()], dtype=np.int64)

    lengths = np.array([values.size for values in chain_values], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    chain_table = ChainTable.from_csr(chain_ids, offsets,
                                      np.concatenate(chain_values).astype(np.int32) if chain_values
                                      else np.zeros(0, dtype=np.int32))

    n = realizations * plan.rows
    events: dict[str, Any] = {
        "event_index": np.arange(n, dtype=np.int64),
        "realization_id": np.repeat(np.arange(realizations, dtype=np.int32), plan.rows),
        "event_in_realization": np.tile(np.arange(plan.rows, dtype=np.int32), realizations),
        "stratum_id": np.full(n, -1, dtype=np.int32),
        "weight": np.full(n, 1.0 / years),
        "log_weight": np.zeros(n),
        "status": np.full(n, int(EventStatus.ROUTE), dtype=np.int8),
        "month": np.tile(plan.row_month, realizations),
        "event_start": np.tile(plan.row_start, realizations),
        "year_id": np.tile(plan.row_year, realizations),
        "block_id": np.full(n, -1, dtype=np.int32),
        "draw_id": np.array([None] * n, dtype=object),
        f"chain__{role}": event_chain,
    }
    if record_uncertainty and mode == "Predictive":
        events[f"variant__{record_key}"] = event_variant
        events["ku_group"] = plan.chain_group[plan.row_chain].astype(np.int32)

    if mode == "FullUncertainty":
        columns: dict[str, Any] = {
            "realization_id": np.arange(realizations, dtype=np.int32),
            "curve_row": np.full(realizations, -1, dtype=np.int32),
            "areal_factor": np.ones(realizations), "seasonality": np.zeros((realizations, 12)),
            "rate_scale": np.ones(realizations), "lambda_basin": np.full(realizations, np.nan),
            "multiplicities_ref": np.full(realizations, -1, dtype=np.int64),
        }
        if record_uncertainty:
            columns[f"variant__{record_key}"] = realization_variant
        realization_table = RealizationTable(columns)
    else:
        realization_table = None

    streams = [StreamRecord(chain_stream, layout, f"chain__{role}")]
    if record_uncertainty:
        streams.append(StreamRecord(variant_stream, layout, f"variant__{record_key}"))
    configuration: dict[str, Any] = {
        "driver": design, "role": role, "method": method, "settings": settings,
        "season_window": {"kind": window.kind, "width": window.width}, "season_anchor": anchor,
        "record_step_hours": chain_record.step_hours, "record_id": record_key,
        "features": feature_names if method == "knn" else None,
        "record_uncertainty": None if not record_uncertainty else {
            "method": "year-block bootstrap", "block_steps": int(variant_steps),
            "window": {"kind": variant_sampler.window.kind, "width": variant_sampler.window.width},
            "cadence": "realization" if mode == "FullUncertainty" else "ku_group"},
        **plan.configuration(),
    }
    numerics_version = None
    if method == "knn":
        from pynumerics import numerics_identity  # noqa: PLC0415 - kNN is the only Numerics consumer here

        numerics_version = numerics_identity().version
    manifest = RecipeManifest(
        design=design, mode=mode, weight_scope="nominal-year", normalization="unnormalized",
        counts=RecipeCounts(realizations=realizations, events_per_realization=plan.rows, strata=0,
                            events_per_stratum=None, synthetic_years=years),
        grid=plan.grid, seeds=SeedDeclaration(layout, master_seed=seed), generator="stochastics",
        generator_version=__version__, streams=tuple(streams), configuration=configuration,
        inputs={"grid_fingerprint": plan.grid.fingerprint,
                "record_fingerprints": {record_key or "record": chain_record.fingerprint}},
        numerics_version=numerics_version,
    )
    return Recipe.build(manifest, events, realizations=realization_table, chains=chain_table)


# -- the drivers ------------------------------------------------------------------------------------------------

def generate_inflow_record_events(record: RecordSeries | ChainRecord, *, method: str, years: int, master_seed: int,
                                  structure: str = "event-windows", window_steps: int | None = None,
                                  months: Sequence[int] | None = None, horizon_years: int | None = None,
                                  horizon_start_month: int = 1, season_window: SeasonWindow | None = None,
                                  block_steps: int | None = None, mean_block_steps: float | None = None,
                                  circular: bool = False, k: int | None = None,
                                  features: Sequence[str] | str | None = None, feature_weights: object = None,
                                  series: Sequence[str] | str | None = None, mode: str = "PointEstimate",
                                  realizations: int = 1, record_uncertainty: bool = False,
                                  variant_block_steps: int | None = None, variant_window: SeasonWindow | None = None,
                                  grid: GridDeclaration | None = None, unit_system: str = "USCustomary") -> Recipe:
    """Generate the ``chain-inflow-events`` recipe: date-index chains over an inflow record (``chain__primary``).

    Parameters
    ----------
    record : RecordSeries or ChainRecord
        The inflow record on its regular calendar (for example ``read_nwis_daily``, or several records merged by
        ``align_records``). A ``RecordSeries`` is turned into its chain record with ``features``,
        ``feature_weights`` and ``series``; a ``ChainRecord`` is used as given.
    method : {"block", "stationary", "knn"}
        The chain method: the block bootstrap (``block_steps``), the stationary bootstrap (``mean_block_steps``,
        optionally ``circular`` without season conditioning) or the Lall-Sharma kNN successor chain (``k``,
        default ``round(sqrt(n))`` per pool).
    years : int
        The synthetic years per realization.
    master_seed : int
        The run's master seed, in ``[0, 2**31)``.
    structure : {"event-windows", "horizons"}, default "event-windows"
        One chain per event window, or one chain per horizon of ``horizon_years`` calendar years.
    window_steps : int, optional
        The event window length in record steps (event windows; required there).
    months : sequence of int, optional
        The months whose anchor date opens a window in every synthetic year, in row order (event windows;
        default every month). A window starts at the grid's ``anchor_year``, the month and the grid's
        ``anchor_day_of_month``.
    horizon_years : int, optional
        The calendar years of one horizon (horizons; required there). ``years`` must be a whole number of
        horizons.
    horizon_start_month : int, default 1
        The month whose first day opens every horizon year (horizons; 10 for water years).
    season_window : SeasonWindow, optional
        Which record steps may stand in for a target date. Default ``SeasonWindow.month(1)`` for event windows
        (the anchor month's pool kept for the whole window) and ``SeasonWindow.day_of_year(15)`` for horizons
        (the pool re-evaluated at every step).
    block_steps : int, optional
        The block length of the block bootstrap, in record steps.
    mean_block_steps : float, optional
        The mean block length of the stationary bootstrap, in record steps (at least 1).
    circular : bool, default False
        Continue the stationary bootstrap from the last record step to the first (only with
        ``SeasonWindow.none()``).
    k : int, optional
        The kNN neighbour count.
    features : str or sequence of str, optional
        The ``RecordSeries`` series used as kNN features (its default features when omitted).
    feature_weights : array_like of float, optional
        The kNN feature weights.
    series : str or sequence of str, optional
        The ``RecordSeries`` series whose validity governs the chain (every series by default; the features
        always count).
    mode : {"PointEstimate", "Predictive", "FullUncertainty"}, default "PointEstimate"
        ``Predictive`` requires ``record_uncertainty`` and draws one record variant per synthetic year
        (event windows) or per horizon, named by ``ku_group``; ``FullUncertainty`` draws one per realization.
    realizations : int, default 1
        The realizations (``FullUncertainty`` only).
    record_uncertainty : bool, default False
        Sample record knowledge uncertainty by a year-block bootstrap of the record.
    variant_block_steps : int, optional
        The variant block length in record steps; default 365 days of steps.
    variant_window : SeasonWindow, optional
        The variant's season window; default ``SeasonWindow.day_of_year(15)``.
    grid : GridDeclaration, optional
        The model grid. Its step must divide the record step and its ``window_steps`` equal the chain length in
        grid steps. By default the record step, the chain length, ``anchor_year`` 2001 and
        ``anchor_day_of_month`` 15.
    unit_system : {"USCustomary", "Metric"}, default "USCustomary"
        The unit system of the default grid.

    Returns
    -------
    Recipe
        A materialized recipe of design ``chain-inflow-events`` and weight scope ``nominal-year``: one row per
        event window or per horizon year, each carrying ``chain__primary``, ``year_id``, ``month``,
        ``event_start`` and the weight ``1 / years``; the chains (and record variants) in its chain table.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is out of range or inconsistent, the record has no features for kNN, the record is shorter
        than a block or a variant block, or a season pool the chains visit is empty (the message names the
        season and the requirement).

    Examples
    --------
    >>> import numpy as np
    >>> from stochastics.chains import ChainRecord
    >>> days = 630822816000000000 + np.arange(20 * 365) * 864000000000   # 20 years of daily flows from 2000
    >>> record = ChainRecord(days, 24.0, record_id="usgs:00000000")
    >>> recipe = generate_inflow_record_events(record, method="block", block_steps=5, years=10,
    ...                                        window_steps=30, months=[3, 4], master_seed=7)
    >>> recipe.manifest.design, recipe.events().rows, int(recipe.events()["year_id"].max())
    ('chain-inflow-events', 20, 9)
    """
    return _generate(design="chain-inflow-events", role=INFLOW_ROLE, structure=structure, record=record,
                     method=method, years=years, master_seed=master_seed, window_steps=window_steps, months=months,
                     horizon_years=horizon_years, horizon_start_month=horizon_start_month,
                     season_window=season_window, block_steps=block_steps, mean_block_steps=mean_block_steps,
                     circular=circular, k=k, features=features, feature_weights=feature_weights, series=series,
                     mode=mode, realizations=realizations, record_uncertainty=record_uncertainty,
                     variant_block_steps=variant_block_steps, variant_window=variant_window, grid=grid,
                     unit_system=unit_system)


def generate_continuous_met(record: RecordSeries | ChainRecord, *, years: int, horizon_years: int, master_seed: int,
                            method: str = "knn", horizon_start_month: int = 1,
                            season_window: SeasonWindow | None = None, block_steps: int | None = None,
                            mean_block_steps: float | None = None, k: int | None = None,
                            features: Sequence[str] | str | None = None, feature_weights: object = None,
                            series: Sequence[str] | str | None = None, mode: str = "PointEstimate",
                            realizations: int = 1, record_uncertainty: bool = False,
                            variant_block_steps: int | None = None, variant_window: SeasonWindow | None = None,
                            grid: GridDeclaration | None = None, unit_system: str = "USCustomary") -> Recipe:
    """Generate the ``chain-continuous`` recipe: horizon chains over a meteorologic record (``chain__met``).

    One chain per horizon of ``horizon_years`` calendar years drives every series of the record (precipitation
    at every sub-basin, temperature, any gauge merged in): the model gathers them all by the same indices and
    simulates the horizon continuously, carrying its state across years. Each horizon year is one event row
    whose ``year_id`` names the synthetic year; ``step_year_ids`` gives the year of every chain step for the
    model's annual-maximum extraction.

    Parameters
    ----------
    record : RecordSeries or ChainRecord
        The met record on its chain step, by default the AORC basin record (``aorc_basin_record``), or a gauge
        record; its step must divide a day.
    years : int
        The synthetic years per realization, a whole number of horizons.
    horizon_years : int
        The calendar years of one horizon.
    master_seed : int
        The run's master seed, in ``[0, 2**31)``.
    method : {"knn", "block", "stationary"}, default "knn"
        The chain method (see ``generate_inflow_record_events``); the seasonal stationary bootstrap never wraps.
    horizon_start_month : int, default 1
        The month whose first day opens every horizon year (10 for water years).
    season_window : SeasonWindow, optional
        Default ``SeasonWindow.day_of_year(15)``, re-evaluated at every step.
    block_steps, mean_block_steps, k : optional
        The method's setting (see ``generate_inflow_record_events``).
    features : str or sequence of str, optional
        The kNN features of a ``RecordSeries`` (its defaults, for AORC the basin-average precipitation and
        temperature, when omitted).
    feature_weights : array_like of float, optional
        The kNN feature weights.
    series : str or sequence of str, optional
        The series whose validity governs the chain (every series by default).
    mode : {"PointEstimate", "Predictive", "FullUncertainty"}, default "PointEstimate"
        ``Predictive`` requires ``record_uncertainty`` and draws one record variant per horizon (``ku_group`` the
        horizon); ``FullUncertainty`` draws one per realization.
    realizations : int, default 1
        The realizations (``FullUncertainty`` only).
    record_uncertainty : bool, default False
        Sample record knowledge uncertainty by a year-block bootstrap of the record.
    variant_block_steps : int, optional
        The variant block length in record steps; default 365 days of steps.
    variant_window : SeasonWindow, optional
        The variant's season window; default ``SeasonWindow.day_of_year(15)``.
    grid : GridDeclaration, optional
        The model grid; its ``window_steps`` must equal the horizon in grid steps. By default the record step, the
        horizon length and ``anchor_year`` 2001.
    unit_system : {"USCustomary", "Metric"}, default "USCustomary"
        The unit system of the default grid.

    Returns
    -------
    Recipe
        A materialized recipe of design ``chain-continuous`` and weight scope ``nominal-year``: ``horizon_years``
        rows per horizon, each carrying ``chain__met``, ``year_id``, ``event_start`` (the first day of its year)
        and the weight ``1 / years``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is out of range or inconsistent, the record step does not divide a day, the record is
        shorter than a block or a variant block, or a season pool the chains visit is empty.

    Examples
    --------
    >>> import numpy as np
    >>> from stochastics.chains import ChainRecord
    >>> days = 630822816000000000 + np.arange(10 * 365) * 864000000000
    >>> rain = np.random.default_rng(1).gamma(0.5, 4.0, days.size)
    >>> record = ChainRecord(days, 24.0, features=rain, record_id="aorc:basin")
    >>> recipe = generate_continuous_met(record, years=4, horizon_years=2, master_seed=3)
    >>> recipe.manifest.design, recipe.chains.rows, recipe.events()["year_id"].tolist()
    ('chain-continuous', 2, [0, 1, 2, 3])
    """
    return _generate(design="chain-continuous", role=CONTINUOUS_ROLE, structure="horizons", record=record,
                     method=method, years=years, master_seed=master_seed, window_steps=None, months=None,
                     horizon_years=horizon_years, horizon_start_month=horizon_start_month,
                     season_window=season_window, block_steps=block_steps, mean_block_steps=mean_block_steps,
                     circular=False, k=k, features=features, feature_weights=feature_weights, series=series,
                     mode=mode, realizations=realizations, record_uncertainty=record_uncertainty,
                     variant_block_steps=variant_block_steps, variant_window=variant_window, grid=grid,
                     unit_system=unit_system)


def chain_events_per_realization(*, years: int, structure: str = "event-windows", horizon_years: int | None = None,
                                 months: Sequence[int] | None = None) -> int:
    """Return the chains of one realization of a chain run: one per horizon or event window.

    Each chain is one group of ``stochastics.apply.chains.chain_groups``, the rows one model run routes, so a
    cloud-compute run of ``generate_continuous_met`` (always horizons) or ``generate_inflow_record_events`` gives each
    chain one event job; the count is known from the structure before any record is read.

    Parameters
    ----------
    years : int
        The synthetic years per realization.
    structure : {"event-windows", "horizons"}, default "event-windows"
        The chain structure.
    horizon_years : int, optional
        The calendar years of one horizon (horizons; required there, refused otherwise). ``years`` must be a whole
        number of horizons.
    months : sequence of int, optional
        The months that open a window in every synthetic year (event windows; every month by default).

    Returns
    -------
    int
        ``years // horizon_years`` for horizons, ``years * len(months)`` for event windows.

    Raises
    ------
    TypeError
        If a count is not an integer.
    ValueError
        If the structure is unknown, a count is not positive, ``years`` is not a whole number of horizons, a
        setting of the other structure is given, or ``months`` is empty or repeats a month.

    Examples
    --------
    >>> chain_events_per_realization(years=1000, structure="horizons", horizon_years=100)
    10
    >>> chain_events_per_realization(years=200, months=[3, 4, 5, 6])
    800
    """
    if structure not in STRUCTURES:
        raise ValueError(f"structure must be one of {STRUCTURES}; got {structure!r}.")
    years = _positive_int(years, "years")
    if structure == "horizons":
        if months is not None:
            raise ValueError("months applies to the event-windows structure only.")
        if horizon_years is None:
            raise ValueError("the horizons structure requires horizon_years.")
        horizon = _positive_int(horizon_years, "horizon_years")
        if years % horizon:
            raise ValueError(f"years ({years}) must be a whole number of horizons of horizon_years ({horizon}).")
        return years // horizon
    if horizon_years is not None:
        raise ValueError("horizon_years applies to the horizons structure only.")
    month_list = list(range(1, 13)) if months is None else [int(m) for m in months]
    if not month_list or len(set(month_list)) != len(month_list):
        raise ValueError("months must name at least one month and must not repeat a month.")
    return years * len(month_list)


# -- consumers --------------------------------------------------------------------------------------------------

def _role(recipe: Recipe, role: str | None) -> str:
    """Return the chain column of a recipe: ``chain__<role>``, or its only chain column."""
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    if not recipe.chunks:
        raise ValueError("the recipe is declared only; it holds no event rows.")
    names = [n for n in recipe.chunks[0].names if n.startswith("chain__")]
    if role is None:
        if len(names) != 1:
            raise ValueError(f"the recipe has chain columns {names}; name the role.")
        return names[0]
    column = f"chain__{role}"
    if column not in names:
        raise ValueError(f"the recipe has no column {column!r}; it has {names}.")
    return column


def _row(recipe: Recipe, event_index: object) -> tuple[Any, int]:
    """Return the chunk holding an event index and the event's row in it (chunks hold whole realizations)."""
    index = operator.index(event_index)
    for chunk in recipe.chunks:
        ids = chunk["event_index"]
        position = int(np.searchsorted(ids, index))
        if position < chunk.rows and int(ids[position]) == index:
            return chunk, position
    raise ValueError(f"event_index {index} is not an event of the recipe.")


def source_indices(recipe: Recipe, event_index: int, role: str | None = None) -> np.ndarray:
    """Return the record indices the chain of an event row visits, composed through its record variant.

    Gather any series of the record by them (``stochastics.chains.gather(indices, series)`` or
    ``RecordSeries.gather(indices)``): every series follows the same chain. The indices cover the whole chain;
    a horizon's rows share it (``step_year_ids`` tells its years apart).

    Parameters
    ----------
    recipe : Recipe
        A materialized chain recipe.
    event_index : int
        The event row.
    role : str, optional
        The chain role (``"primary"`` or ``"met"``); the recipe's only chain column when omitted.

    Returns
    -------
    numpy.ndarray
        ``int64`` record indices, one per chain step: ``variant[chain]`` when the event's realization (or
        knowledge-uncertainty group) carries a record variant, the chain's own indices otherwise.

    Raises
    ------
    TypeError
        If ``recipe`` is not a Recipe.
    ValueError
        If the event, the role or the variant is ambiguous or absent, or the event references no chain.
    """
    column = _role(recipe, role)
    events, row = _row(recipe, event_index)
    chain_id = int(events[column][row])
    if chain_id < 0:
        raise ValueError(f"event {int(event_index)} references no chain in {column!r}.")
    indices = recipe.chains.chain(chain_id).astype(np.int64)
    variants = [n for n in events.names if n.startswith("variant__")]
    if variants:
        if len(variants) > 1:
            raise ValueError(f"the recipe carries several record variants {variants}; compose them yourself.")
        variant_id = int(events[variants[0]][row])
    else:
        names = [n for n in recipe.realizations.names if n.startswith("variant__")]
        if len(names) > 1:
            raise ValueError(f"the recipe carries several record variants {names}; compose them yourself.")
        variant_id = -1
        if names:
            realization = int(events["realization_id"][row])
            position = int(np.searchsorted(recipe.realizations["realization_id"], realization))
            variant_id = int(recipe.realizations[names[0]][position])
    if variant_id < 0:
        return indices
    return recipe.chains.chain(variant_id).astype(np.int64)[indices]


def step_year_ids(recipe: Recipe, event_index: int, role: str | None = None) -> np.ndarray:
    """Return the synthetic year of every step of an event row's chain.

    The rows sharing the event's chain (a horizon's years, or the one row of an event window) partition the
    chain at their ``event_start`` dates: step ``k`` at ``start + k * step`` belongs to the last row starting at
    or before it. A model running a horizon continuously extracts each year's maximum over the steps of that
    year and returns it as the response of the year's row.

    Parameters
    ----------
    recipe : Recipe
        A materialized recipe of a nonparametric driver (its configuration records ``record_step_hours``).
    event_index : int
        Any row of the chain.
    role : str, optional
        The chain role; the recipe's only chain column when omitted.

    Returns
    -------
    numpy.ndarray
        ``int32`` year ids, one per chain step, non-decreasing.

    Raises
    ------
    TypeError
        If ``recipe`` is not a Recipe.
    ValueError
        If the event or role is not in the recipe, or the recipe does not record its record step.
    """
    column = _role(recipe, role)
    events, row = _row(recipe, event_index)
    step_hours = recipe.manifest.configuration.get("record_step_hours")
    if not isinstance(step_hours, (int, float)) or isinstance(step_hours, bool) or step_hours <= 0:
        raise ValueError("the recipe's configuration records no record_step_hours (not a nonparametric driver "
                         "recipe).")
    step_ticks = int(round(float(step_hours) * _TICKS_PER_HOUR))
    chain_id = int(events[column][row])
    same = np.flatnonzero((events[column] == chain_id)
                          & (events["realization_id"] == events["realization_id"][row]))
    order = same[np.argsort(events["event_start"][same], kind="stable")]
    starts = events["event_start"][order].astype(np.int64)
    length = recipe.chains.chain(chain_id).size
    ticks = int(starts[0]) + np.arange(length, dtype=np.int64) * step_ticks
    position = np.searchsorted(starts, ticks, side="right") - 1
    return events["year_id"][order][position].astype(np.int32)
