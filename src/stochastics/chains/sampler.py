"""The date-index chain sampler: block, stationary and k-nearest-neighbour chains over a record.

A chain is a sequence of **record indices**, never values. Every series of a site set
(precipitation at every sub-basin, temperature, tributary inflows) gathered by one chain keeps
its spatial and cross-variable dependence by construction (``gather``).

Draws are either a ``stochastics.random.MersenneTwister`` (the integer picks run through the
same algorithm as ``Numerics.Sampling.MersenneTwister.Next(n)`` and the uniforms through ``NextDouble``,
so a .NET consumer reproduces them) or a caller array of uniforms on ``[0, 1)`` (a pick from a pool
of ``n`` is ``min(floor(u * n), n - 1)``, the ``TranspositionSelectionTables`` placement rule).
Every method consumes a fixed number of draws per output step (``draw_count``), so a longer
horizon extends a shorter one step for step (prefix consistency).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from stochastics._dotnet import MAX_TICKS
from stochastics._kernels import chains as _kernels
from stochastics.chains.record import ChainRecord
from stochastics.chains.season import TICKS_PER_DAY, SeasonWindow
from stochastics.random import MersenneTwister, derive_seed

__all__ = ["METHODS", "ChainResult", "DateIndexChainSampler", "chain_generator", "draw_count", "gather",
           "refine_indices"]

METHODS = ("block", "stationary", "knn")
"""The chain methods ``DateIndexChainSampler.batch`` accepts."""

_KERNELS = {"lall-sharma": _kernels.KERNEL_LALL_SHARMA, "uniform": _kernels.KERNEL_UNIFORM}
_TIES = ("index", "share")
_ANCHORS = ("position", "event")


@dataclass(frozen=True)
class ChainResult:
    """One chain: its record indices, where it drew fresh starts, and how many draws it consumed.

    Parameters
    ----------
    indices : numpy.ndarray
        ``int32[L]`` record indices (positions, for a chain on a record variant).
    restarts : numpy.ndarray
        ``bool[L]``: true where the chain drew a start from a season pool (the first step; every
        block start; every stationary-bootstrap restart, forced or drawn). A kNN chain marks only
        its first step: every later step is the successor of a chosen neighbour.
    draws_used : int
        The number of draws consumed (``draw_count``).
    """

    indices: np.ndarray
    restarts: np.ndarray
    draws_used: int


def draw_count(method: str, length: int, block_steps: int | None = None) -> int:
    """Return the number of draws a chain consumes.

    Parameters
    ----------
    method : str
        ``"block"`` (one draw per block, ``ceil(L / L_b)``), ``"knn"`` (``1 + (L - 1)``),
        ``"stationary"`` (``1 + 2 (L - 1)``: a restart uniform and a start pick at every step after
        the first) or ``"variant"`` (``ceil(N / L_b)`` with ``length`` the record length).
    length : int
        The chain length ``L`` (positive).
    block_steps : int, optional
        The block length ``L_b``; required by ``"block"`` and ``"variant"``.

    Returns
    -------
    int
        The draw count.

    Raises
    ------
    ValueError
        If the method is unknown, the length is not positive or a required block length is missing.

    Examples
    --------
    >>> draw_count("block", 10, block_steps=4), draw_count("knn", 10), draw_count("stationary", 10)
    (3, 10, 19)
    """
    length = _positive_int(length, "length")
    if method in ("block", "variant"):
        steps = _positive_int(block_steps, "block_steps")
        return -(-length // steps)
    if method == "knn":
        return length
    if method == "stationary":
        return 2 * length - 1
    raise ValueError(f"method must be one of 'block', 'knn', 'stationary', 'variant'; got {method!r}.")


def chain_generator(master_seed: int, role: str, variant: bool = False) -> MersenneTwister:
    """Return the Mersenne Twister of the chain stream ``Chain:<role>`` (or ``Chain:<role>.Variant``).

    The seed is ``derive_seed(master_seed, name)``, the FNV-1a funnel every named stream of the package
    uses, so another implementation can reproduce the draws.

    Parameters
    ----------
    master_seed : int
        The run's master seed.
    role : str
        The chain's role, for example ``"met"``, ``"primary"`` or ``"secondary"``.
    variant : bool, default False
        Return the record-variant stream instead.

    Returns
    -------
    MersenneTwister
        The seeded generator.

    Raises
    ------
    ValueError
        If ``role`` is empty.
    """
    if not isinstance(role, str) or not role:
        raise ValueError("role must be a non-empty string.")
    name = f"Chain:{role}" + (".Variant" if variant else "")
    return MersenneTwister(derive_seed(master_seed, name))


def gather(chain: ChainResult | object, series: object, variant: object = None) -> object:
    """Gather series by a chain's indices: bitwise copies of the record values the chain visits.

    Parameters
    ----------
    chain : ChainResult or array_like of int
        The chain, or its indices.
    series : numpy.ndarray or Mapping of str to numpy.ndarray
        One record-length array (any trailing shape; axis 0 is the record step) or a mapping of
        them, for example every sub-basin's hyetograph and a temperature series. Every array of a
        mapping must have the same record length.
    variant : array_like of int, optional
        A record-variant index map; the source index of chain step ``k`` is then
        ``variant[indices[k]]``.

    Returns
    -------
    numpy.ndarray or dict of str to numpy.ndarray
        ``series[source]`` along axis 0, in the input's structure.

    Raises
    ------
    ValueError
        If an index lies outside a series, or the mapping's arrays differ in length.

    Examples
    --------
    >>> import numpy as np
    >>> gather(np.array([2, 0]), {"rain": np.array([0.0, 1.0, 2.0]), "temp": np.array([5.0, 6.0, 7.0])})
    {'rain': array([2., 0.]), 'temp': array([7., 5.])}
    """
    indices = chain.indices if isinstance(chain, ChainResult) else np.asarray(chain)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("chain indices must be a one-dimensional integer array.")
    source = indices.astype(np.int64)
    if variant is not None:
        mapping = np.asarray(variant)
        if mapping.ndim != 1 or not np.issubdtype(mapping.dtype, np.integer):
            raise ValueError("variant must be a one-dimensional integer index map.")
        if source.size and (int(source.min()) < 0 or int(source.max()) >= mapping.size):
            raise ValueError("chain indices must lie inside the variant map.")
        source = mapping.astype(np.int64)[source]

    def take(values: object, name: str) -> np.ndarray:
        array = np.asarray(values)
        if array.ndim < 1:
            raise ValueError(f"{name} must have a record axis.")
        if source.size and (int(source.min()) < 0 or int(source.max()) >= array.shape[0]):
            raise ValueError(f"chain indices must lie inside {name} (length {array.shape[0]}).")
        return np.take(array, source, axis=0)

    if isinstance(series, Mapping):
        lengths = {np.asarray(values).shape[0] if np.ndim(values) else -1 for values in series.values()}
        if len(lengths) > 1:
            raise ValueError("every series of a mapping must have the same record length.")
        return {name: take(values, f"series[{name!r}]") for name, values in series.items()}
    return take(series, "series")


def refine_indices(indices: object, factor: int) -> np.ndarray:
    """Expand coarse-step indices into the fine-step indices they cover.

    A daily chain gathers hourly values through ``refine_indices(daily, 24)``: day ``i`` covers
    hours ``24 i`` to ``24 i + 23``. The fine record must start at the same tick as the coarse
    record and have a step of the coarse step divided by ``factor``.

    Parameters
    ----------
    indices : array_like of int
        The coarse indices.
    factor : int
        Fine steps per coarse step (positive).

    Returns
    -------
    numpy.ndarray
        ``int64`` fine indices, ``factor`` per coarse index, in order.

    Raises
    ------
    ValueError
        If ``factor`` is not a positive integer.

    Examples
    --------
    >>> refine_indices([3, 0], 2)
    array([6, 7, 0, 1])
    """
    factor = _positive_int(factor, "factor")
    coarse = np.asarray(indices, dtype=np.int64).ravel()
    return (coarse[:, None] * factor + np.arange(factor, dtype=np.int64)).ravel()


def _positive_int(value: object, name: str) -> int:
    """Return ``value`` as a positive int, naming it on failure."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    return int(value)


def _ties(ties: object, kernel: str) -> str:
    """Return the tie rule: ``"share"`` by default under the Lall-Sharma kernel, ``"index"`` under the uniform kernel."""
    if ties is None:
        return "share" if kernel == "lall-sharma" else "index"
    if ties not in _TIES:
        raise ValueError(f"ties must be 'index' or 'share'; got {ties!r}.")
    if ties == "share" and kernel != "lall-sharma":
        raise ValueError("ties='share' requires the Lall-Sharma kernel.")
    return ties


def _resolve(draws: object, bounds: np.ndarray) -> np.ndarray:
    """Resolve the draw slots from a Mersenne Twister or an array of uniforms."""
    out = np.empty(bounds.size, dtype=np.float64)
    if isinstance(draws, MersenneTwister):
        slot = 0
        while slot < bounds.size:
            raw = draws.gen_rand_int32s(bounds.size - slot)
            _, slot = _kernels.resolve_raw(raw, bounds, slot, out)
        return out
    uniforms = np.asarray(draws, dtype=np.float64)
    if uniforms.ndim != 1:
        raise ValueError("draws must be a MersenneTwister or a one-dimensional array of uniforms.")
    if uniforms.size < bounds.size:
        raise ValueError(f"draws must hold at least {bounds.size} uniforms; got {uniforms.size}.")
    head = uniforms[:bounds.size]
    if not np.all((head >= 0.0) & (head < 1.0)):
        raise ValueError("draws must be uniforms on [0, 1).")
    _kernels.resolve_uniform(head, bounds, out)
    return out


class DateIndexChainSampler:
    """Season-conditioned date-index chains over one record.

    Parameters
    ----------
    record : ChainRecord
        The record the chains index.
    window : SeasonWindow
        Which record steps may stand in for a target date.
    season_anchor : str, default "position"
        ``"position"`` evaluates the pool at each block start or step from the target date
        ``tau_k = start + k * step`` (horizons); ``"event"`` keeps the pool of the start date for the
        whole chain (event windows, anchored at the event date).
    step_of_day : bool, default True
        On a sub-daily record, split every pool by step of the day so a chain keeps the target's
        time of day (see Notes). False pools every step of the season window together.

    Raises
    ------
    TypeError
        If ``record`` or ``window`` has the wrong type.
    ValueError
        If ``season_anchor`` is unknown, or the record's step is shorter than a day and does not
        divide it.

    Notes
    -----
    Pools exclude every invalid step and every step whose block or successor would cross a gap or
    the record end: a block start needs ``L_b`` consecutive valid steps, a kNN state a valid
    successor, a stationary-bootstrap start a valid step. Pools hold record indices in ascending
    order.

    On a sub-daily record (a step that divides a day) every pool also keeps the target's step of the
    day: a block start, a stationary restart, a kNN candidate and a variant block start lie at the
    same time of day as the date they stand in for, so the diurnal phase never shifts at a seam.
    The target dates must then lie on the record's step-of-day grid. A sub-daily step that does not
    divide a day is refused. ``step_of_day=False`` turns the split off.

    Examples
    --------
    >>> import numpy as np
    >>> from stochastics.chains import ChainRecord, SeasonWindow, DateIndexChainSampler, gather
    >>> days = 630822816000000000 + np.arange(3 * 365) * 864000000000  # three years, daily
    >>> rain = np.random.default_rng(1).gamma(0.5, 4.0, days.size)
    >>> record = ChainRecord(days, 24.0, features=rain)
    >>> sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(15))
    >>> chain = sampler.knn(int(days[0]), 30, np.random.default_rng(2).random(30))
    >>> gather(chain, rain).shape
    (30,)
    """

    def __init__(self, record: ChainRecord, window: SeasonWindow, season_anchor: str = "position",
                 step_of_day: bool = True) -> None:
        if not isinstance(record, ChainRecord):
            raise TypeError("record must be a ChainRecord.")
        if not isinstance(window, SeasonWindow):
            raise TypeError("window must be a SeasonWindow.")
        if season_anchor not in _ANCHORS:
            raise ValueError(f"season_anchor must be 'position' or 'event'; got {season_anchor!r}.")
        step = record.step_ticks
        if step < TICKS_PER_DAY and TICKS_PER_DAY % step:
            raise ValueError(f"a sub-daily record's step must divide a day; got {record.step_hours} hours.")
        self._record = record
        self._window = window
        self._anchor = season_anchor
        self._step_of_day = bool(step_of_day)
        self._phases = TICKS_PER_DAY // step if step < TICKS_PER_DAY and self._step_of_day else 1
        self._grid = int(record.calendar_ticks[0]) % step
        self._season_keys = window.keys(record.calendar_ticks)
        self._record_phases = self._phase_of(record.calendar_ticks)
        self._record_keys = self._season_keys * self._phases + self._record_phases
        self._runs = _kernels.valid_runs(np.ascontiguousarray(record.valid))
        self._pools: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._coefficients: np.ndarray | None = None

    @property
    def record(self) -> ChainRecord:
        """The record the chains index."""
        return self._record

    @property
    def window(self) -> SeasonWindow:
        """The season window."""
        return self._window

    @property
    def season_anchor(self) -> str:
        """``"position"`` or ``"event"``."""
        return self._anchor

    def on_variant(self, index_map: object) -> DateIndexChainSampler:
        """Return a sampler over a record variant (same window and anchor).

        Chains of the returned sampler index positions; gather their values with
        ``gather(chain, series, variant=index_map)``.

        Parameters
        ----------
        index_map : array_like of int
            The variant map (``variant_map``).

        Returns
        -------
        DateIndexChainSampler
            The sampler over ``record.variant(index_map)``.
        """
        return DateIndexChainSampler(self._record.variant(index_map), self._window, self._anchor, self._step_of_day)

    @property
    def steps_per_day(self) -> int:
        """The record steps per day on a sub-daily record (the pools' step-of-day phases); 1 otherwise."""
        return self._phases

    def pool(self, key: int, min_run: int = 1, phase: int | None = None) -> np.ndarray:
        """Return the pool of a season key: the ascending record indices that may start a run of ``min_run`` valid steps.

        Parameters
        ----------
        key : int
            The zero-based season key (``SeasonWindow.keys``).
        min_run : int, default 1
            The required run of consecutive valid steps (the block length for a block start, 2 for
            a kNN state, 1 for a stationary-bootstrap start).
        phase : int, optional
            The step of the day, in ``[0, steps_per_day)``, of a sub-daily record's pool (step ``h``
            lies ``h`` steps into the day on the record's grid). None returns the season's steps at
            every step of the day.

        Returns
        -------
        numpy.ndarray
            A read-only ``int64`` copy of the pool.

        Raises
        ------
        ValueError
            If the key, ``min_run`` or ``phase`` is out of range.
        """
        min_run = _positive_int(min_run, "min_run")
        if not 0 <= int(key) < self._window.key_count:
            raise ValueError(f"key must lie in [0, {self._window.key_count}).")
        if phase is not None and (isinstance(phase, bool) or not isinstance(phase, (int, np.integer))
                                  or not 0 <= int(phase) < self._phases):
            raise ValueError(f"phase must be an integer in [0, {self._phases}); got {phase!r}.")
        offsets, indices = self._pools_for(min_run)
        first = int(key) * self._phases
        if phase is not None:
            values = indices[offsets[first + int(phase)]:offsets[first + int(phase) + 1]].copy()
        else:
            values = np.sort(indices[offsets[first]:offsets[first + self._phases]], kind="stable")
        values.setflags(write=False)
        return values

    # ----------------------------------------------------------------------------------------- #
    # Chains
    # ----------------------------------------------------------------------------------------- #

    def block(self, start_ticks: int, length: int, block_steps: int, draws: object) -> ChainResult:
        """Return a block-bootstrap chain (fixed block length; Künsch).

        At every output position ``k = 0, L_b, 2 L_b, ...`` one draw picks a start from the pool of
        that position's season key (the start's key under the event anchor); the block's ``L_b``
        consecutive record steps follow, the last block truncated at ``L``.

        Parameters
        ----------
        start_ticks : int
            The target date ``tau_0`` in naive .NET ticks.
        length : int
            The chain length ``L``.
        block_steps : int
            The block length ``L_b`` (at most the record length).
        draws : MersenneTwister or array_like of float
            The draws (``ceil(L / L_b)`` of them).

        Returns
        -------
        ChainResult
            The chain.

        Raises
        ------
        ValueError
            If an argument is out of range or a visited pool is empty.
        """
        length = _positive_int(length, "length")
        block_steps = self._block_steps(block_steps)
        keys = self._chain_keys(start_ticks, length)
        offsets, indices = self._pools_for(block_steps)
        bounds = np.empty(draw_count("block", length, block_steps), dtype=np.int64)
        smallest = _kernels.block_bounds(keys, offsets, block_steps, length, bounds)
        self._require_pools(smallest, keys, offsets, f"a block start of {block_steps} valid steps")
        resolved = _resolve(draws, bounds)
        out = np.empty(length, dtype=np.int64)
        restarts = np.zeros(length, dtype=bool)
        _kernels.block_chain(resolved, keys, offsets, indices, block_steps, out, restarts)
        return ChainResult(out.astype(np.int32), restarts, int(bounds.size))

    def stationary(self, start_ticks: int, length: int, mean_block_steps: float, draws: object,
                   circular: bool = False) -> ChainResult:
        """Return a stationary-bootstrap chain (geometric block lengths with mean ``1/p``; Politis and Romano).

        At ``k = 0`` a start is drawn from the pool of ``tau_0``. At every later step two draws are
        consumed: ``u_k`` restarts the chain when ``u_k < p`` and ``w_k`` picks the restart from
        the pool of ``tau_k`` (the start's pool under the event anchor), used only on a restart.
        A continuation that leaves the record or meets an invalid step forces a restart.

        Parameters
        ----------
        start_ticks : int
            The target date ``tau_0`` in naive .NET ticks.
        length : int
            The chain length ``L``.
        mean_block_steps : float
            The mean block length ``1/p`` (at least 1).
        draws : MersenneTwister or array_like of float
            The draws (``1 + 2 (L - 1)`` of them).
        circular : bool, default False
            Continue from the last record step to the first (the original circular construction);
            only without season conditioning (``SeasonWindow.none()``).

        Returns
        -------
        ChainResult
            The chain.

        Raises
        ------
        ValueError
            If an argument is out of range, ``circular`` is used with a seasonal window or a visited
            pool is empty.
        """
        length = _positive_int(length, "length")
        probability = self._probability(mean_block_steps)
        circular = self._circular(circular)
        keys = self._chain_keys(start_ticks, length)
        offsets, indices = self._pools_for(1)
        bounds = np.empty(draw_count("stationary", length), dtype=np.int64)
        smallest = _kernels.stationary_bounds(keys, offsets, length, bounds)
        self._require_pools(smallest, keys, offsets, "a valid step")
        resolved = _resolve(draws, bounds)
        out = np.empty(length, dtype=np.int64)
        restarts = np.zeros(length, dtype=bool)
        _kernels.stationary_chain(resolved, keys, offsets, indices, np.ascontiguousarray(self._record.valid),
                                  probability, circular, out, restarts)
        return ChainResult(out.astype(np.int32), restarts, int(bounds.size))

    def knn(self, start_ticks: int, length: int, draws: object, k: int | None = None, kernel: str = "lall-sharma",
            ties: str | None = None) -> ChainResult:
        """Return a k-nearest-neighbour successor chain (Lall and Sharma; Rajagopalan and Lall).

        The first state is drawn uniformly from the pool of ``tau_0``. At step ``k`` the candidates
        are the pool of ``tau_{k-1}`` (every pool step with a valid successor), ranked by the
        weighted standardized Euclidean distance to the current state (``sigma_m`` is the sample
        standard deviation of feature ``m`` over that pool, computed by RMC.Numerics); ``k_n``
        neighbours are kept and rank ``r`` is chosen with probability ``(1/r) / sum_q (1/q)`` (or
        ``1/k_n`` under the uniform kernel), the kernel mass of equal distances shared equally by the
        tied candidates. The next state is the step that historically followed the chosen neighbour.

        Parameters
        ----------
        start_ticks : int
            The target date ``tau_0`` in naive .NET ticks.
        length : int
            The chain length ``L``.
        draws : MersenneTwister or array_like of float
            The draws (``L`` of them).
        k : int, optional
            The neighbour count; defaults to ``max(1, round(sqrt(|C|)))`` per pool, computed as
            ``floor(0.5 + sqrt(|C|))`` (the NPRED and weathergenr rule).
        kernel : str, default "lall-sharma"
            ``"lall-sharma"`` (the 1/j kernel) or ``"uniform"`` (equal weight on the ``k``
            nearest; each rank pick is then an integer draw).
        ties : str, optional
            ``"share"`` (the default under the Lall-Sharma kernel) spreads the kernel mass of every
            group of equal distances equally over the group (the group at the ``k_n``-th distance
            includes every candidate at that distance), so tied states such as dry days under a
            precipitation-only feature carry no preference for early record steps. ``"index"`` ranks
            equal distances by record index; it is the only rule of the uniform kernel (its default
            there).

        Returns
        -------
        ChainResult
            The chain.

        Raises
        ------
        ValueError
            If the record has no features, an argument is out of range, ``k`` exceeds a visited
            pool or a visited pool is empty.
        """
        length = _positive_int(length, "length")
        if self._record.features is None:
            raise ValueError("knn requires a record with features.")
        if kernel not in _KERNELS:
            raise ValueError(f"kernel must be 'lall-sharma' or 'uniform'; got {kernel!r}.")
        ties = _ties(ties, kernel)
        if k is not None:
            k = _positive_int(k, "k")
        keys = self._chain_keys(start_ticks, length)
        setup = self._knn_setup(k, np.union1d(keys[:max(length - 1, 1)], keys[:1]))
        offsets, indices, neighbours, tables, table_offsets, largest_pool, largest_k = setup
        bounds = np.empty(length, dtype=np.int64)
        _kernels.knn_bounds(keys, offsets, neighbours, _KERNELS[kernel], length, bounds)
        resolved = _resolve(draws, bounds)
        out = np.empty(length, dtype=np.int64)
        restarts = np.zeros(length, dtype=bool)
        _kernels.knn_chain(resolved, keys, offsets, indices, self._record.features, self._knn_coefficients(),
                           neighbours, tables, table_offsets, _KERNELS[kernel], ties == "share", out, restarts,
                           np.empty(largest_pool, dtype=np.float64), np.empty(largest_k, dtype=np.float64),
                           np.empty(largest_k, dtype=np.int64))
        return ChainResult(out.astype(np.int32), restarts, int(bounds.size))

    def variant_map(self, block_steps: int, draws: object) -> np.ndarray:
        """Return a month- or day-aligned record variant as an index map over the record's own axis.

        At each record position ``p = 0, L_b, 2 L_b, ...`` one draw picks a block start from the
        pool of position ``p``'s season key and ``L_b`` consecutive steps fill the positions from
        ``p`` (the last block truncated at ``N``), as the ``FillVariantRecord`` fills
        a variant record. The variant keeps the original date axis, so chains on it index
        positions and compose through the map (``on_variant``, ``gather``).

        Parameters
        ----------
        block_steps : int
            The variant block length ``L_b`` (a year of steps for the year-block bootstrap).
        draws : MersenneTwister or array_like of float
            The draws (``ceil(N / L_b)`` of them).

        Returns
        -------
        numpy.ndarray
            ``int32[N]`` source indices; every entry is a valid record step.

        Raises
        ------
        ValueError
            If the block length is out of range or a position's pool is empty.
        """
        block_steps = self._block_steps(block_steps)
        n = self._record.length
        keys = self._record_keys
        offsets, indices = self._pools_for(block_steps)
        bounds = np.empty(draw_count("variant", n, block_steps), dtype=np.int64)
        smallest = _kernels.block_bounds(keys, offsets, block_steps, n, bounds)
        self._require_pools(smallest, keys, offsets, f"a variant block of {block_steps} valid steps")
        resolved = _resolve(draws, bounds)
        out = np.empty(n, dtype=np.int64)
        _kernels.block_chain(resolved, keys, offsets, indices, block_steps, out, np.zeros(n, dtype=bool))
        return out.astype(np.int32)

    def batch(self, method: str, starts: object, length: int, draws: object = None, seeds: object = None,
              **settings: object) -> list[ChainResult]:
        """Return many independent chains, run in parallel over chains (bit-identical to the serial calls).

        Parameters
        ----------
        method : str
            ``"block"``, ``"stationary"`` or ``"knn"``.
        starts : array_like of int
            One target start date (naive .NET ticks) per chain.
        length : int
            The common chain length.
        draws : array_like of float, optional
            ``(chains, D)`` uniforms with ``D`` at least ``draw_count``; exactly one of
            ``draws`` and ``seeds``.
        seeds : array_like of int, optional
            One Mersenne Twister seed per chain.
        **settings
            The method's settings: ``block_steps`` (block); ``mean_block_steps`` and ``circular``
            (stationary); ``k``, ``kernel`` and ``ties`` (knn).

        Returns
        -------
        list of ChainResult
            One chain per start, equal to the corresponding serial call.

        Raises
        ------
        ValueError
            If the method or a setting is invalid, or ``draws`` and ``seeds`` are both or neither given.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}; got {method!r}.")
        length = _positive_int(length, "length")
        start_values = np.asarray(starts, dtype=np.int64).ravel()
        chains = start_values.size
        if chains == 0:
            return []
        if (draws is None) == (seeds is None):
            raise ValueError("give exactly one of draws and seeds.")
        allowed = {"block": {"block_steps"}, "stationary": {"mean_block_steps", "circular"},
                   "knn": {"k", "kernel", "ties"}}[method]
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(f"unknown settings for {method}: {sorted(unknown)}.")
        if method == "block":
            count = draw_count("block", length, settings.get("block_steps"))
        else:
            count = draw_count(method, length)
        if draws is not None:
            uniforms = np.asarray(draws, dtype=np.float64)
            if uniforms.ndim != 2 or uniforms.shape[0] != chains:
                raise ValueError("draws must have one row of uniforms per start.")
            sources = list(uniforms)
        else:
            seed_values = np.asarray(seeds).ravel()
            if seed_values.size != chains:
                raise ValueError("seeds must hold one seed per start.")
            sources = [MersenneTwister(int(seed)) for seed in seed_values]
        keys = np.empty((chains, length), dtype=np.int64)
        resolved = np.empty((chains, count), dtype=np.float64)
        out = np.empty((chains, length), dtype=np.int64)
        restarts = np.zeros((chains, length), dtype=bool)
        bounds = np.empty(count, dtype=np.int64)
        if method == "block":
            block_steps = self._block_steps(settings["block_steps"])
            offsets, indices = self._pools_for(block_steps)
            for r in range(chains):
                keys[r] = self._chain_keys(int(start_values[r]), length)
                smallest = _kernels.block_bounds(keys[r], offsets, block_steps, length, bounds)
                self._require_pools(smallest, keys[r], offsets, f"a block start of {block_steps} valid steps")
                resolved[r] = _resolve(sources[r], bounds)
            _kernels.block_batch(resolved, keys, offsets, indices, block_steps, out, restarts)
        elif method == "stationary":
            probability = self._probability(settings.get("mean_block_steps"))
            circular = self._circular(settings.get("circular", False))
            offsets, indices = self._pools_for(1)
            for r in range(chains):
                keys[r] = self._chain_keys(int(start_values[r]), length)
                smallest = _kernels.stationary_bounds(keys[r], offsets, length, bounds)
                self._require_pools(smallest, keys[r], offsets, "a valid step")
                resolved[r] = _resolve(sources[r], bounds)
            _kernels.stationary_batch(resolved, keys, offsets, indices, np.ascontiguousarray(self._record.valid),
                                      probability, circular, out, restarts)
        else:
            kernel = settings.get("kernel", "lall-sharma")
            ties = settings.get("ties")
            k = settings.get("k")
            if self._record.features is None:
                raise ValueError("knn requires a record with features.")
            if kernel not in _KERNELS:
                raise ValueError(f"kernel must be 'lall-sharma' or 'uniform'; got {kernel!r}.")
            ties = _ties(ties, kernel)
            if k is not None:
                k = _positive_int(k, "k")
            for r in range(chains):
                keys[r] = self._chain_keys(int(start_values[r]), length)
            setup = self._knn_setup(k, np.union1d(keys[:, :max(length - 1, 1)], keys[:, 0]))
            offsets, indices, neighbours, tables, table_offsets, largest_pool, largest_k = setup
            for r in range(chains):
                _kernels.knn_bounds(keys[r], offsets, neighbours, _KERNELS[kernel], length, bounds)
                resolved[r] = _resolve(sources[r], bounds)
            _kernels.knn_batch(resolved, keys, offsets, indices, self._record.features, self._knn_coefficients(),
                               neighbours, tables, table_offsets, _KERNELS[kernel], ties == "share", out, restarts,
                               largest_pool, largest_k)
        indices32 = out.astype(np.int32)
        return [ChainResult(indices32[r].copy(), restarts[r].copy(), count) for r in range(chains)]

    # ----------------------------------------------------------------------------------------- #
    # Internals
    # ----------------------------------------------------------------------------------------- #

    def _block_steps(self, value: object) -> int:
        """Validate a block length against the record."""
        steps = _positive_int(value, "block_steps")
        if steps > self._record.length:
            raise ValueError(f"block_steps ({steps}) must not exceed the record length ({self._record.length}).")
        return steps

    @staticmethod
    def _probability(mean_block_steps: object) -> float:
        """Return the restart probability ``p = 1 / mean_block_steps``, validated to lie in (0, 1]."""
        if mean_block_steps is None or isinstance(mean_block_steps, bool):
            raise ValueError("mean_block_steps must be a number of at least 1.")
        mean = float(mean_block_steps)
        if not math.isfinite(mean) or mean < 1.0:
            raise ValueError(f"mean_block_steps must be finite and at least 1 (p in (0, 1]); got {mean_block_steps!r}.")
        return 1.0 / mean

    def _circular(self, circular: object) -> bool:
        """Validate the circular flag: only without season conditioning."""
        circular = bool(circular)
        if circular and self._window.kind != "none":
            raise ValueError("circular continuation requires SeasonWindow.none(); a seasonal chain never wraps.")
        return circular

    def _chain_keys(self, start_ticks: object, length: int) -> np.ndarray:
        """Return the season key of every chain position under the sampler's anchor."""
        if isinstance(start_ticks, bool) or not isinstance(start_ticks, (int, np.integer)):
            raise ValueError("start_ticks must be an integer number of ticks.")
        start = int(start_ticks)
        step = self._record.step_ticks
        if start < 0 or start + (length - 1) * step > MAX_TICKS:
            raise ValueError("start_ticks and the chain length must stay inside the .NET DateTime range.")
        if self._phases > 1 and start % step != self._grid:
            raise ValueError("start_ticks must lie on the sub-daily record's step-of-day grid (a whole number of "
                             "steps from a record step).")
        dates = start + np.arange(length, dtype=np.int64) * step
        if self._anchor == "event":
            seasons = np.full(length, int(self._window.keys(np.array([start]))[0]), dtype=np.int64)
        else:
            seasons = self._window.keys(dates)
        if self._phases == 1:
            return seasons
        return seasons * self._phases + self._phase_of(dates)

    def _phase_of(self, dates: np.ndarray) -> np.ndarray:
        """Return the step of the day of each date (0 on a record of a day or longer)."""
        if self._phases == 1:
            return np.zeros(np.shape(dates), dtype=np.int64)
        return (np.asarray(dates, dtype=np.int64) % TICKS_PER_DAY) // self._record.step_ticks

    def _describe(self, pool: int) -> str:
        """Name a pool: its season key, and its step of the day on a sub-daily record."""
        name = self._window.describe_key(int(pool) // self._phases)
        if self._phases == 1:
            return name
        return f"{name} at step {int(pool) % self._phases} of the day"

    def _pools_for(self, min_run: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the cached CSR pools of steps starting a valid run of at least ``min_run``."""
        pools = self._pools.get(min_run)
        if pools is None:
            pools = _kernels.build_pools(self._season_keys, self._window.code, self._window.width,
                                         self._window.key_count, self._runs, min_run, self._record_phases,
                                         self._phases)
            self._pools[min_run] = pools
        return pools

    def _require_pools(self, smallest: int, keys: np.ndarray, offsets: np.ndarray, what: str) -> None:
        """Raise a ValueError naming the first visited season key with an empty pool."""
        if smallest > 0:
            return
        sizes = offsets[1:] - offsets[:-1]
        empty = keys[sizes[keys] == 0]
        name = self._describe(int(empty[0]))
        raise ValueError(f"the record has no {what} in the season pool of {name}; widen the window, "
                         "shorten the block or lengthen the record.")

    def _knn_coefficients(self) -> np.ndarray:
        """Return the per-key distance coefficients ``omega_m / sigma_m**2`` (zero for a constant or single-step pool)."""
        if self._coefficients is None:
            from pynumerics.statistics import standard_deviation

            offsets, indices = self._pools_for(2)
            features = self._record.features
            weights = self._record.feature_weights
            key_count = self._window.key_count * self._phases
            coefficients = np.zeros((key_count, features.shape[1]), dtype=np.float64)
            for key in range(key_count):
                members = indices[offsets[key]:offsets[key + 1]]
                if members.size < 2:
                    continue
                for m in range(features.shape[1]):
                    sigma = float(standard_deviation(np.ascontiguousarray(features[members, m])))
                    if sigma > 0.0 and math.isfinite(sigma):
                        coefficients[key, m] = weights[m] / (sigma * sigma)
            self._coefficients = coefficients
        return self._coefficients

    def _knn_setup(self, k: int | None, visited: np.ndarray) -> tuple:
        """Return the kNN pools, per-key neighbour counts, kernel tables and scratch sizes; validate visited pools."""
        offsets, indices = self._pools_for(2)
        sizes = offsets[1:] - offsets[:-1]
        for key in visited:
            if sizes[key] == 0:
                raise ValueError(f"the record has no kNN state with a valid successor in the season pool of "
                                 f"{self._describe(int(key))}; widen the window or lengthen the record.")
        if k is None:
            neighbours = np.maximum(1, np.floor(0.5 + np.sqrt(sizes.astype(np.float64)))).astype(np.int64)
            neighbours[sizes == 0] = 0
            neighbours = np.minimum(neighbours, sizes)
        else:
            too_small = visited[sizes[visited] < k]
            if too_small.size:
                key = int(too_small[0])
                raise ValueError(f"k ({k}) exceeds the {int(sizes[key])} kNN candidates in the season pool of "
                                 f"{self._describe(key)}.")
            neighbours = np.minimum(np.full(sizes.size, k, dtype=np.int64), sizes)
        largest_k = max(1, int(neighbours.max()))
        table_offsets = np.zeros(largest_k + 1, dtype=np.int64)
        for count in range(1, largest_k + 1):
            table_offsets[count] = table_offsets[count - 1] + count
        tables = np.empty(int(table_offsets[largest_k]), dtype=np.float64)
        for count in range(1, largest_k + 1):
            tables[table_offsets[count - 1]:table_offsets[count]] = _kernels.cumulative_kernel(
                _kernels.KERNEL_LALL_SHARMA, count)
        return offsets, indices, neighbours, tables, table_offsets, max(1, int(sizes.max())), largest_k

