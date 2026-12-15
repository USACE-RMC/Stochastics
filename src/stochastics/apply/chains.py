"""Gather the record values a nonparametric chain recipe names: the date-index apply step.

A ``chain-continuous`` or ``chain-inflow-events`` recipe (``stochastics.recipe.chain_drivers``) decides which record
dates stand in for each synthetic date and stores them as date-index chains. Whoever holds the record applies the
decision by a gather: for a chain :math:`c = (i_0, \\dots, i_{L-1})`, a record
variant :math:`v` (the identity without record knowledge uncertainty) and any series :math:`x` of the record,

.. math::

    y[k] = x\\big[v[i_k]\\big], \\qquad k = 0, \\dots, L-1,

a copy, so every gathered value is bitwise a record value. Every series and every column of the record is read at
the same source index, so precipitation at every sub-basin, temperature and inflows keep the record's own spatial
and cross-variable dependence (multi-site coherence by construction). A daily chain reads a finer record of the
same series through ``stochastics.records.subdaily_indices``: day :math:`i` covers the fine steps of that day.

- ``chain_groups``: the unit a model simulates continuously, one per (realization, chain): a horizon's rows, or
  the one row of an event window, ordered by ``event_start``.
- ``gather_chain``: the gathered window of one group, with its start, step, per-step synthetic year and the
  source indices, after checking that the record is the one the recipe was decided on.

Nothing here samples or calls a random stream; the recipe's chains and variants are the only inputs.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from stochastics.recipe.chain_drivers import source_indices, step_year_ids
from stochastics.recipe.model import Recipe
from stochastics.records.aorc import subdaily_indices
from stochastics.records.series import RecordSeries

__all__ = ["DESIGNS", "ChainGroup", "GatheredChain", "chain_groups", "gather_chain"]

DESIGNS = ("chain-continuous", "chain-inflow-events")
"""The recipe designs whose rows reference date-index chains of a record."""


@dataclass(frozen=True, eq=False)
class ChainGroup:
    """The rows of one chain in one realization: what a model simulates in one continuous run.

    Parameters
    ----------
    chain_id : int
        The chain's id in the recipe's chain table.
    realization_id : int
        The realization the rows belong to.
    event_indices : numpy.ndarray
        ``int64`` event rows of the chain, ordered by ``event_start``.
    event_starts : numpy.ndarray
        ``int64`` naive .NET ticks of each row's ``event_start``.
    year_ids : numpy.ndarray
        ``int32`` synthetic year of each row.
    """

    chain_id: int
    realization_id: int
    event_indices: np.ndarray
    event_starts: np.ndarray
    year_ids: np.ndarray

    def __eq__(self, other: object) -> bool:
        """Return whether two groups name the same rows of the same chain."""
        if not isinstance(other, ChainGroup):
            return NotImplemented
        return (self.chain_id == other.chain_id and self.realization_id == other.realization_id
                and np.array_equal(self.event_indices, other.event_indices)
                and np.array_equal(self.event_starts, other.event_starts)
                and np.array_equal(self.year_ids, other.year_ids))

    __hash__ = None  # type: ignore[assignment] - groups hold arrays


@dataclass(frozen=True, eq=False)
class GatheredChain:
    """The record values one chain group visits, on the step the model runs.

    Parameters
    ----------
    group : ChainGroup
        The rows the window serves.
    start_ticks : int
        Naive .NET ticks of the first step's interval start: the first row's ``event_start``.
    step_hours : float
        The step of the gathered values in hours (the record's, or the fine record's).
    source_indices : numpy.ndarray
        ``int64`` record indices of the chain, one per chain step, composed through the record variant.
    indices : numpy.ndarray
        ``int64`` indices into the record the values were read from, one per gathered step (``source_indices``
        itself, or its refinement into the fine record).
    year_ids : numpy.ndarray
        ``int32`` synthetic year of every gathered step.
    values : Mapping of str to numpy.ndarray
        Read-only bitwise copies of the gathered series, axis 0 the step.
    units : Mapping of str to str
        The unit label of every gathered series.
    columns : Mapping of str to tuple of str
        The column labels of the two-dimensional series.
    record_id : str
        The identity of the record the values were read from.
    """

    group: ChainGroup
    start_ticks: int
    step_hours: float
    source_indices: np.ndarray
    indices: np.ndarray
    year_ids: np.ndarray
    values: Mapping[str, np.ndarray]
    units: Mapping[str, str]
    columns: Mapping[str, tuple[str, ...]]
    record_id: str

    @property
    def steps(self) -> int:
        """The number of gathered steps."""
        return int(self.indices.size)

    def series(self, name: str, column: str | None = None) -> np.ndarray:
        """Return one gathered series, or one column of a two-dimensional series.

        Parameters
        ----------
        name : str
            The series name.
        column : str, optional
            The column label of a two-dimensional series (required there, refused for a one-dimensional one).

        Returns
        -------
        numpy.ndarray
            The read-only ``float64`` values, one per gathered step.

        Raises
        ------
        ValueError
            If the series or the column is unknown, or the column is missing or superfluous.
        """
        if name not in self.values:
            raise ValueError(f"no gathered series {name!r}; gathered {sorted(self.values)}.")
        array = self.values[name]
        if array.ndim == 1:
            if column is not None:
                raise ValueError(f"series {name!r} is one-dimensional; it has no column {column!r}.")
            return array
        labels = self.columns[name]
        if column is None:
            raise ValueError(f"series {name!r} has columns {list(labels)}; name one.")
        if column not in labels:
            raise ValueError(f"series {name!r} has no column {column!r}; it has {list(labels)}.")
        return array[:, labels.index(column)]


def _chain_column(recipe: object) -> str:
    """Return the chain column of a nonparametric recipe, refusing anything else."""
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    if recipe.manifest.design not in DESIGNS:
        raise ValueError(f"recipe design {recipe.manifest.design!r} holds no date-index chains of a record; "
                         f"expected one of {DESIGNS}.")
    if not recipe.materialized:
        raise ValueError("the recipe is declared only; it holds no event rows.")
    return f"chain__{recipe.manifest.configuration['role']}"


def chain_groups(recipe: Recipe) -> tuple[ChainGroup, ...]:
    """Return every (realization, chain) group of a nonparametric recipe, in event order.

    A horizon's rows share one chain and are simulated in one continuous run; an event window is its own group.

    Parameters
    ----------
    recipe : Recipe
        A materialized ``chain-continuous`` or ``chain-inflow-events`` recipe.

    Returns
    -------
    tuple of ChainGroup
        One group per (realization, chain), ordered by its first event row; within a group the rows are ordered
        by ``event_start``.

    Raises
    ------
    TypeError
        If ``recipe`` is not a Recipe.
    ValueError
        If the recipe is of another design or holds no event rows.

    Examples
    --------
    >>> import numpy as np
    >>> from stochastics.chains import ChainRecord
    >>> from stochastics.recipe.chain_drivers import generate_continuous_met
    >>> days = 630822816000000000 + np.arange(10 * 365) * 864000000000
    >>> record = ChainRecord(days, 24.0, features=np.random.default_rng(1).gamma(0.5, 4.0, days.size))
    >>> groups = chain_groups(generate_continuous_met(record, years=4, horizon_years=2, master_seed=3))
    >>> [g.event_indices.tolist() for g in groups]
    [[0, 1], [2, 3]]
    """
    column = _chain_column(recipe)
    events = recipe.events()
    chains = events[column].astype(np.int64)
    realizations = events["realization_id"].astype(np.int64)
    starts = events["event_start"].astype(np.int64)
    keys = np.stack([realizations, chains], axis=1)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    groups = []
    for label in np.argsort(first, kind="stable").tolist():
        members = np.flatnonzero(inverse == label)
        members = members[np.argsort(starts[members], kind="stable")]
        groups.append(ChainGroup(chain_id=int(chains[members[0]]), realization_id=int(realizations[members[0]]),
                                 event_indices=events["event_index"][members].astype(np.int64),
                                 event_starts=starts[members].copy(),
                                 year_ids=events["year_id"][members].astype(np.int32)))
    return tuple(groups)


def _group(recipe: Recipe, group: object) -> ChainGroup:
    """Return the group of a ChainGroup or of an event index."""
    if isinstance(group, ChainGroup):
        return group
    if isinstance(group, (bool, np.bool_)):
        raise TypeError("group must be a ChainGroup or an event index.")
    try:
        index = operator.index(group)
    except TypeError:
        raise TypeError(f"group must be a ChainGroup or an event index; got {type(group).__name__}.") from None
    for candidate in chain_groups(recipe):
        if index in candidate.event_indices:
            return candidate
    raise ValueError(f"event_index {index} is not an event of the recipe.")


def _check_record(recipe: Recipe, record: RecordSeries, features: Sequence[str] | str | None,
                  series: Sequence[str] | str | None) -> None:
    """Refuse a record whose chain content differs from the one the recipe was decided on."""
    configuration = recipe.manifest.configuration
    step = configuration.get("record_step_hours")
    if record.step_hours != step:
        raise ValueError(f"the record step ({record.step_hours} hours) differs from the step the recipe was decided "
                         f"on ({step} hours).")
    chosen = (configuration.get("features") or ()) if features is None else features
    key = configuration.get("record_id") or "record"
    expected = recipe.manifest.inputs.get("record_fingerprints", {}).get(key)
    if expected is None:
        raise ValueError(f"the recipe records no fingerprint for record {key!r}.")
    actual = record.chain_record(features=chosen, names=series).fingerprint
    if actual != expected:
        raise ValueError(f"the record's chain fingerprint {actual} differs from the fingerprint {expected} the recipe "
                         f"was decided on: give the same record, with the features= and series= the recipe was "
                         f"generated with.")


def gather_chain(recipe: Recipe, record: RecordSeries, group: ChainGroup | int, *,
                 names: Sequence[str] | str | None = None, fine_record: RecordSeries | None = None,
                 features: Sequence[str] | str | None = None,
                 series: Sequence[str] | str | None = None) -> GatheredChain:
    """Gather the record values of one chain group: every series read at the same composed source indices.

    Parameters
    ----------
    recipe : Recipe
        A materialized ``chain-continuous`` or ``chain-inflow-events`` recipe.
    record : RecordSeries
        The record the recipe was decided on. Its chain fingerprint (calendar, validity, kNN features) must equal
        the one the recipe records.
    group : ChainGroup or int
        The group (``chain_groups``), or any of its event rows.
    names : str or sequence of str, optional
        The series to gather; every series of the gathered record when omitted.
    fine_record : RecordSeries, optional
        A record of the same series at a step dividing the record step, in phase with the record and covering it
        (for example the hourly AORC record beside the daily chain record). The values are then read from it at
        the refined indices, and its step is the model step.
    features : str or sequence of str, optional
        The kNN features the recipe was generated with, for the fingerprint check (the recorded ones by default;
        none for a block or stationary recipe).
    series : str or sequence of str, optional
        The series whose validity governed the chains at generation (every series by default).

    Returns
    -------
    GatheredChain
        The gathered values, their start, step, synthetic years and indices.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the recipe is of another design, the record differs from the decided one, the gathered step differs from
        the recipe grid's step, a name is unknown, or the fine record does not refine the record.

    Examples
    --------
    >>> import numpy as np
    >>> from stochastics.records import RecordSeries
    >>> from stochastics.recipe.chain_drivers import generate_continuous_met
    >>> days = 630822816000000000 + np.arange(6 * 365) * 864000000000
    >>> rain = np.random.default_rng(2).gamma(0.5, 4.0, days.size)
    >>> record = RecordSeries(days, 24.0, {"rain": rain, "temp": 10.0 + 0.0 * rain}, {"rain": "mm", "temp": "degC"},
    ...                       record_id="example", default_features=("rain",))
    >>> recipe = generate_continuous_met(record, years=2, horizon_years=2, master_seed=4)
    >>> window = gather_chain(recipe, record, 0)
    >>> bool(np.array_equal(window.values["rain"], rain[window.source_indices])), window.steps
    (True, 730)
    """
    _chain_column(recipe)
    if not isinstance(record, RecordSeries):
        raise TypeError(f"record must be a RecordSeries; got {type(record).__name__}.")
    if fine_record is not None and not isinstance(fine_record, RecordSeries):
        raise TypeError(f"fine_record must be a RecordSeries; got {type(fine_record).__name__}.")
    chosen_group = _group(recipe, group)
    _check_record(recipe, record, features, series)
    first = int(chosen_group.event_indices[0])
    sources = source_indices(recipe, first)
    years = step_year_ids(recipe, first)
    holder = record
    indices = sources
    if fine_record is not None:
        indices = subdaily_indices(sources, record, fine_record)
        years = np.repeat(years, record.step_ticks // fine_record.step_ticks).astype(np.int32)
        holder = fine_record
    grid_step = recipe.manifest.grid.time_step_hours
    if holder.step_hours != grid_step:
        raise ValueError(f"the gathered step ({holder.step_hours} hours) differs from the recipe's grid step "
                         f"({grid_step} hours); give a fine_record at the grid step.")
    gathered = holder.gather(indices, names=names)
    for array in gathered.values():
        array.setflags(write=False)
    selected = tuple(gathered)
    return GatheredChain(
        group=chosen_group, start_ticks=int(chosen_group.event_starts[0]), step_hours=float(holder.step_hours),
        source_indices=sources, indices=np.asarray(indices, dtype=np.int64), year_ids=years.astype(np.int32),
        values=MappingProxyType(gathered), units=MappingProxyType({n: holder.units[n] for n in selected}),
        columns=MappingProxyType({n: holder.columns[n] for n in selected if n in holder.columns}),
        record_id=holder.record_id)
