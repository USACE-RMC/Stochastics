"""``chains.sampler``: block, stationary and kNN chains, record variants, batches, gathers and validation.

Each chain method is replayed against a direct Python reading of the design's algorithm (pools,
draw order, kernel table, strict ``u < c_r`` rule) on small records, and checked for seasonal
containment, gap exclusion, prefix consistency and serial-batch identity.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from chains._records import TICKS_PER_DAY, TICKS_PER_HOUR, daily_calendar, ticks
from stochastics.chains import (
    ChainRecord,
    ChainResult,
    DateIndexChainSampler,
    SeasonWindow,
    chain_generator,
    day_of_year,
    draw_count,
    gather,
    month_of,
    refine_indices,
)
from stochastics.chains.sampler import _resolve
from stochastics.random import MersenneTwister, derive_seed


def gamma_record(years: int = 6, seed: int = 3, dims: int = 2, valid: np.ndarray | None = None) -> ChainRecord:
    """Return a daily record from 1999 with gamma rain and normal temperature features."""
    calendar = daily_calendar(1999, years)
    rng = np.random.default_rng(seed)
    columns = [rng.gamma(0.4, 5.0, calendar.size), rng.normal(10.0, 4.0, calendar.size)]
    return ChainRecord(calendar, 24.0, valid=valid, features=np.column_stack(columns[:dims]))


# --------------------------------------------------------------------------------------------- #
# Draw slots
# --------------------------------------------------------------------------------------------- #


def test_mersenne_resolution_equals_the_twin_call_by_call() -> None:
    # Arrange: integer bounds (including ones that reject often) mixed with uniform slots
    bounds = np.array([7, 0, 1, 2_147_483_647, 0, 3_000_000_000 // 2, 365, 0] * 50, dtype=np.int64)
    reference = MersenneTwister(2024)
    expected = [reference.next_int(int(b)) if b > 0 else reference.next_double() for b in bounds]

    # Act
    generator = MersenneTwister(2024)
    resolved = _resolve(generator, bounds)

    # Assert
    np.testing.assert_array_equal(resolved, np.array(expected, dtype=np.float64))
    assert generator.gen_rand_int32() == reference.gen_rand_int32()


def test_uniform_resolution_uses_the_floor_rule_with_the_last_index_clamp() -> None:
    # Arrange
    bounds = np.array([10, 10, 0, 3], dtype=np.int64)
    uniforms = np.array([0.0, 0.99999999999999989, 0.25, 0.5])

    # Act
    resolved = _resolve(uniforms, bounds)

    # Assert
    np.testing.assert_array_equal(resolved, [0.0, 9.0, 0.25, 1.0])
    with pytest.raises(ValueError, match="at least 4"):
        _resolve(uniforms[:3], bounds)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        _resolve(np.array([0.0, 1.0, 0.0, 0.0]), bounds)


def test_knn_defaults_share_ties_and_round_the_square_root_of_the_pool() -> None:
    # Arrange: rain rounded to whole millimetres so distances tie; pools whose square roots round up
    record = gamma_record(years=6)
    rounded = record.features.copy()
    rounded[:, 0] = np.round(rounded[:, 0])
    record = ChainRecord(record.calendar_ticks, 24.0, features=rounded)
    sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(15))
    uniforms = np.random.default_rng(3).random(200)

    # Act
    default = sampler.knn(ticks(2000, 4, 1), 200, uniforms)
    explicit = sampler.knn(ticks(2000, 4, 1), 200, uniforms, ties="share")
    setup = sampler._knn_setup(None, np.arange(365))
    sizes = setup[0][1:] - setup[0][:-1]

    # Assert
    np.testing.assert_array_equal(default.indices, explicit.indices)
    np.testing.assert_array_equal(setup[2], np.floor(0.5 + np.sqrt(sizes)).astype(np.int64))
    assert np.any(np.floor(0.5 + np.sqrt(sizes)) != np.floor(np.sqrt(sizes)))


def test_draw_counts_are_fixed_per_step() -> None:
    # Arrange / Act / Assert
    assert draw_count("block", 365, block_steps=30) == 13
    assert draw_count("variant", 730, block_steps=365) == 2
    assert draw_count("knn", 50) == 50
    assert draw_count("stationary", 50) == 99
    with pytest.raises(ValueError, match="method"):
        draw_count("circular", 5)
    with pytest.raises(ValueError, match="block_steps"):
        draw_count("block", 5)


def test_chain_generator_uses_the_named_stream_funnel() -> None:
    # Arrange
    expected = MersenneTwister(derive_seed(17, "Chain:met"))
    variant = MersenneTwister(derive_seed(17, "Chain:met.Variant"))

    # Act / Assert
    assert chain_generator(17, "met").gen_rand_int32() == expected.gen_rand_int32()
    assert chain_generator(17, "met", variant=True).gen_rand_int32() == variant.gen_rand_int32()
    with pytest.raises(ValueError, match="role"):
        chain_generator(17, "")


# --------------------------------------------------------------------------------------------- #
# Block bootstrap
# --------------------------------------------------------------------------------------------- #


def test_block_chain_fill_order_under_the_month_event_window() -> None:
    # Arrange: the block bootstrap fill: pool = month pool with start <= N - L_b; Next(pool) per block
    record = gamma_record()
    block_steps, length, start = 5, 23, ticks(2001, 3, 10)
    sampler = DateIndexChainSampler(record, SeasonWindow.month(1), season_anchor="event")
    months = month_of(record.calendar_ticks)
    eligible = (2, 3, 4)  # March, one month either side
    pool = [i for i in range(record.length - block_steps + 1) if months[i] in eligible]
    reference = MersenneTwister(99)
    expected = []
    while len(expected) < length:
        first = pool[reference.next_int(len(pool))]
        expected.extend(range(first, first + min(block_steps, length - len(expected))))

    # Act
    chain = sampler.block(start, length, block_steps, MersenneTwister(99))

    # Assert
    np.testing.assert_array_equal(chain.indices, expected)
    assert chain.indices.dtype == np.int32
    assert chain.draws_used == 5
    np.testing.assert_array_equal(np.flatnonzero(chain.restarts), [0, 5, 10, 15, 20])


def test_block_starts_lie_in_the_pool_of_their_position_and_never_cross_gaps() -> None:
    # Arrange
    valid = np.ones(daily_calendar(1999, 6).size, dtype=bool)
    valid[np.random.default_rng(1).choice(valid.size, 80, replace=False)] = False
    record = gamma_record(valid=valid)
    sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(10))
    start, length, block_steps = ticks(2003, 12, 20), 400, 7

    # Act
    chain = sampler.block(start, length, block_steps, np.random.default_rng(5).random(1000))

    # Assert
    targets = day_of_year(start + np.arange(length) * TICKS_PER_DAY)
    sources = day_of_year(record.calendar_ticks[chain.indices])
    for k in range(0, length, block_steps):
        distance = abs(int(targets[k]) - int(sources[k]))
        assert min(distance, 365 - distance) <= 10
        block = chain.indices[k:k + block_steps]
        assert np.all(np.diff(block) == 1)
    assert record.valid[chain.indices].all()


# --------------------------------------------------------------------------------------------- #
# Stationary bootstrap
# --------------------------------------------------------------------------------------------- #


def test_stationary_restarts_are_exactly_the_restart_uniforms_without_forced_restarts() -> None:
    # Arrange: circular, unconditioned, gap-free, so no continuation is ever blocked
    record = gamma_record(years=3)
    sampler = DateIndexChainSampler(record, SeasonWindow.none())
    length, mean = 5000, 8.0
    uniforms = np.random.default_rng(11).random(draw_count("stationary", length))

    # Act
    chain = sampler.stationary(ticks(2000), length, mean, uniforms, circular=True)

    # Assert
    np.testing.assert_array_equal(chain.restarts[1:], uniforms[1::2][:length - 1] < 1.0 / mean)
    continuing = ~chain.restarts[1:]
    following = (chain.indices[:-1].astype(np.int64) + 1) % record.length
    np.testing.assert_array_equal(chain.indices[1:][continuing], following[continuing])
    restarted = np.flatnonzero(chain.restarts)
    pool_size = record.length
    picks = np.minimum(np.floor(uniforms[2 * restarted[1:]] * pool_size), pool_size - 1)
    np.testing.assert_array_equal(chain.indices[restarted[1:]], picks)


def test_stationary_forces_a_restart_at_gaps_and_at_the_record_end_and_never_wraps_when_seasonal() -> None:
    # Arrange
    valid = np.ones(daily_calendar(1999, 4).size, dtype=bool)
    valid[200:210] = False
    record = gamma_record(years=4, valid=valid)
    sampler = DateIndexChainSampler(record, SeasonWindow.month(1))

    # Act
    chains = [sampler.stationary(ticks(2000, 6, 1), 3000, 400.0, MersenneTwister(seed)) for seed in range(20)]

    # Assert
    for chain in chains:
        assert record.valid[chain.indices].all()
        jumps = np.flatnonzero(np.diff(chain.indices.astype(np.int64)) != 1) + 1
        assert chain.restarts[jumps].all()
        assert not np.any((chain.indices[:-1] == record.length - 1) & ~chain.restarts[1:])
    with pytest.raises(ValueError, match="circular"):
        sampler.stationary(ticks(2000), 10, 4.0, MersenneTwister(1), circular=True)


# --------------------------------------------------------------------------------------------- #
# kNN
# --------------------------------------------------------------------------------------------- #


def knn_reference(sampler: DateIndexChainSampler, start: int, length: int, uniforms: np.ndarray, k: int | None,
                  share: bool) -> list[int]:
    """The kNN chain read directly from the design: rank by (d, j), Lall-Sharma table, u < c_r."""
    record = sampler.record
    window = sampler.window
    features = record.features
    coefficients = sampler._knn_coefficients()
    if sampler.season_anchor == "event":
        keys = np.full(length, window.keys(np.array([start]))[0])
    else:
        keys = window.keys(start + np.arange(length) * record.step_ticks)
    first_pool = sampler.pool(int(keys[0]), 2)
    chain = [int(first_pool[min(math.floor(uniforms[0] * first_pool.size), first_pool.size - 1)])]
    for step in range(1, length):
        key = int(keys[step - 1])
        pool = sampler.pool(key, 2)
        state = chain[-1]
        d = np.zeros(pool.size)
        for m in range(features.shape[1]):
            diff = features[pool, m] - features[state, m]
            d = d + coefficients[key, m] * (diff * diff)
        order = np.lexsort((pool, d))
        count = k if k is not None else max(1, math.floor(0.5 + math.sqrt(pool.size)))
        weights = np.array([1.0 / r for r in range(1, count + 1)])
        table = np.cumsum(weights) / np.cumsum(weights)[-1]
        u = uniforms[step]
        rank = min(int(np.searchsorted(table, u, side="right")), count - 1)
        if not share:
            chain.append(int(pool[order[rank]]) + 1)
            continue
        ranked = d[order]
        value = ranked[rank]
        boundary = ranked[count - 1]
        first = int(np.searchsorted(ranked, value, side="left"))
        if value < boundary:
            last = int(np.searchsorted(ranked, value, side="right")) - 1
            members = pool[order[first:last + 1]]
        else:
            last = count - 1
            members = pool[d == boundary]
        lower = 0.0 if first == 0 else table[first - 1]
        offset = min(max(math.floor((u - lower) / (table[last] - lower) * members.size), 0), members.size - 1)
        chain.append(int(members[offset]) + 1)
    return chain


@pytest.mark.parametrize(("anchor", "k", "share"), [("position", None, False), ("event", None, False),
                                                     ("position", 4, False), ("position", None, True)])
def test_knn_chain_equals_the_direct_reading_of_the_algorithm(anchor: str, k: int | None, share: bool) -> None:
    # Arrange: rain rounded to tenths so equal distances occur
    record = gamma_record(years=5)
    rounded = record.features.copy()
    rounded[:, 0] = np.round(rounded[:, 0], 1)
    record = ChainRecord(record.calendar_ticks, 24.0, features=rounded, feature_weights=[2.0, 0.5])
    sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(15), season_anchor=anchor)
    start, length = ticks(2000, 12, 25), 120
    uniforms = np.random.default_rng(8).random(length)

    # Act
    chain = sampler.knn(start, length, uniforms, k=k, ties="share" if share else "index")

    # Assert
    assert chain.indices.tolist() == knn_reference(sampler, start, length, uniforms, k, share)
    assert chain.restarts.tolist() == [True] + [False] * (length - 1)


def test_knn_coefficients_are_the_weights_over_the_pool_sample_variances() -> None:
    # Arrange
    record = ChainRecord(gamma_record().calendar_ticks, 24.0, features=gamma_record().features,
                         feature_weights=[3.0, 1.0])
    sampler = DateIndexChainSampler(record, SeasonWindow.month(1))

    # Act
    coefficients = sampler._knn_coefficients()

    # Assert
    for key in range(12):
        pool = sampler.pool(key, 2)
        expected = np.array([3.0, 1.0]) / np.var(record.features[pool], axis=0, ddof=1)
        np.testing.assert_allclose(coefficients[key], expected, rtol=1e-12)


def test_knn_uniform_kernel_consumes_integer_picks_in_draw_order() -> None:
    # Arrange: Next(|C_0|) for the first state, then Next(k_n) per step
    record = gamma_record(years=4, dims=1)
    sampler = DateIndexChainSampler(record, SeasonWindow.month(1), season_anchor="event")
    start, length = ticks(2000, 7, 4), 40
    pool = sampler.pool(6, 2)
    count = max(1, math.floor(0.5 + math.sqrt(pool.size)))
    reference = MersenneTwister(5)
    picks = [reference.next_int(pool.size)] + [reference.next_int(count) for _ in range(length - 1)]


    # Act
    chain = sampler.knn(start, length, MersenneTwister(5), kernel="uniform")

    # Assert
    assert chain.indices[0] == pool[picks[0]]
    values = record.features[:, 0]
    for step in range(1, length):
        state = chain.indices[step - 1]
        ranked = pool[np.argsort(np.abs(values[pool] - values[state]), kind="stable")]
        assert chain.indices[step] == ranked[picks[step]] + 1


def test_knn_successors_are_always_valid() -> None:
    # Arrange
    valid = np.ones(daily_calendar(1999, 6).size, dtype=bool)
    valid[np.random.default_rng(4).choice(valid.size, 150, replace=False)] = False
    sampler = DateIndexChainSampler(gamma_record(valid=valid), SeasonWindow.day_of_year(15))

    # Act
    chains = sampler.batch("knn", np.full(8, ticks(2000)), 700, seeds=np.arange(8) + 1)

    # Assert
    for chain in chains:
        assert valid[chain.indices].all()


def test_tied_dry_states_prefer_early_steps_under_index_ties_and_not_under_the_default_shared_ties() -> None:
    # Arrange: a rain-only feature, mostly zeros: every dry candidate is tied at distance zero
    calendar = daily_calendar(1980, 30)
    rng = np.random.default_rng(2)
    rain = np.where(rng.random(calendar.size) < 0.8, 0.0, rng.gamma(0.5, 6.0, calendar.size))
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0, features=rain), SeasonWindow.day_of_year(15))

    # Act
    index_ties = np.concatenate([c.indices for c in sampler.batch("knn", np.full(40, ticks(2000)), 365,
                                                                   seeds=np.arange(40) + 1, ties="index")])
    shared = np.concatenate([c.indices for c in sampler.batch("knn", np.full(40, ticks(2000)), 365,
                                                               seeds=np.arange(40) + 1)])

    # Assert: the share of draws from the first third of the record
    third = calendar.size // 3
    assert np.mean(index_ties < third) > 0.6
    assert abs(np.mean(shared < third) - 1.0 / 3.0) < 0.05


# --------------------------------------------------------------------------------------------- #
# Prefix consistency, batches, determinism
# --------------------------------------------------------------------------------------------- #


@pytest.mark.parametrize(("method", "settings"), [("block", {"block_steps": 9}),
                                                  ("stationary", {"mean_block_steps": 6.0}),
                                                  ("knn", {}), ("knn", {"ties": "index"})])
def test_chains_are_prefix_consistent_in_the_horizon(method: str, settings: dict) -> None:
    # Arrange
    sampler = DateIndexChainSampler(gamma_record(), SeasonWindow.day_of_year(15))
    start = ticks(2000, 3, 1)
    call = getattr(sampler, method)
    uniforms = np.random.default_rng(1).random(2000)

    # Act
    short = call(start, 100, draws=uniforms, **settings)
    long = call(start, 731, draws=uniforms, **settings)
    short_mt = call(start, 100, draws=MersenneTwister(4), **settings)
    long_mt = call(start, 731, draws=MersenneTwister(4), **settings)

    # Assert
    np.testing.assert_array_equal(long.indices[:100], short.indices)
    np.testing.assert_array_equal(long.restarts[:100], short.restarts)
    np.testing.assert_array_equal(long_mt.indices[:100], short_mt.indices)


@pytest.mark.parametrize(("method", "settings"), [("block", {"block_steps": 30}),
                                                  ("stationary", {"mean_block_steps": 12.0}),
                                                  ("knn", {}), ("knn", {"kernel": "uniform", "k": 5})])
def test_batches_equal_the_serial_calls(method: str, settings: dict) -> None:
    # Arrange
    sampler = DateIndexChainSampler(gamma_record(), SeasonWindow.day_of_year(15))
    starts = np.array([ticks(2000, m, 3) for m in range(1, 13)])
    length = 400
    count = draw_count(method, length, settings.get("block_steps"))
    uniforms = np.random.default_rng(9).random((starts.size, count))
    call = getattr(sampler, method)

    # Act
    by_seed = sampler.batch(method, starts, length, seeds=np.arange(starts.size) + 100, **settings)
    by_draws = sampler.batch(method, starts, length, draws=uniforms, **settings)

    # Assert
    for r, start in enumerate(starts):
        serial = call(int(start), length, draws=MersenneTwister(100 + r), **settings)
        np.testing.assert_array_equal(by_seed[r].indices, serial.indices)
        np.testing.assert_array_equal(by_seed[r].restarts, serial.restarts)
        np.testing.assert_array_equal(by_draws[r].indices, call(int(start), length, draws=uniforms[r],
                                                                **settings).indices)
        assert by_seed[r].draws_used == count


def test_same_seed_same_chain_and_different_seeds_differ() -> None:
    # Arrange
    sampler = DateIndexChainSampler(gamma_record(), SeasonWindow.day_of_year(15))

    # Act
    a = sampler.knn(ticks(2000), 200, MersenneTwister(1))
    b = sampler.knn(ticks(2000), 200, MersenneTwister(1))
    c = sampler.knn(ticks(2000), 200, MersenneTwister(2))

    # Assert
    np.testing.assert_array_equal(a.indices, b.indices)
    assert not np.array_equal(a.indices, c.indices)


def test_batch_validation() -> None:
    # Arrange
    sampler = DateIndexChainSampler(gamma_record(), SeasonWindow.none())

    # Act / Assert
    assert sampler.batch("knn", [], 5, seeds=[]) == []
    with pytest.raises(ValueError, match="method"):
        sampler.batch("circular", [0], 5, seeds=[1])
    with pytest.raises(ValueError, match="exactly one"):
        sampler.batch("knn", [ticks(2000)], 5)
    with pytest.raises(ValueError, match="unknown settings"):
        sampler.batch("knn", [ticks(2000)], 5, seeds=[1], block_steps=3)
    with pytest.raises(ValueError, match="one row"):
        sampler.batch("knn", [ticks(2000)], 5, draws=np.zeros((2, 5)))
    with pytest.raises(ValueError, match="one seed"):
        sampler.batch("knn", [ticks(2000)], 5, seeds=[1, 2])


# --------------------------------------------------------------------------------------------- #
# Record variants, gathers
# --------------------------------------------------------------------------------------------- #


def test_variant_map_draws_month_pool_blocks_and_composes_with_inner_chains() -> None:
    # Arrange: at each position p (step L_b), Next(pool of month(p)), copy L_b steps
    record = gamma_record(years=4)
    block_steps = 30
    sampler = DateIndexChainSampler(record, SeasonWindow.month(1))
    months = month_of(record.calendar_ticks)
    reference = MersenneTwister(31)
    expected = []
    for position in range(0, record.length, block_steps):
        eligible = {(months[position] - 1 + o) % 12 + 1 for o in (-1, 0, 1)}
        pool = [i for i in range(record.length - block_steps + 1) if months[i] in eligible]
        first = pool[reference.next_int(len(pool))]
        expected.extend(range(first, first + min(block_steps, record.length - position)))

    # Act
    mapping = sampler.variant_map(block_steps, MersenneTwister(31))
    inner = sampler.on_variant(mapping).knn(ticks(2000, 5, 1), 60, MersenneTwister(2))
    rain = record.features[:, 0]

    # Assert
    np.testing.assert_array_equal(mapping, expected)
    assert mapping.dtype == np.int32
    np.testing.assert_array_equal(gather(inner, rain, variant=mapping), rain[mapping[inner.indices]])


def test_gather_copies_every_series_bit_for_bit_by_one_chain() -> None:
    # Arrange
    record = gamma_record()
    sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(15))
    chain = sampler.block(ticks(2000), 300, 5, MersenneTwister(3))
    rng = np.random.default_rng(0)
    series = {"rain": rng.random((record.length, 4)), "temperature": rng.normal(size=record.length),
              "inflow": rng.random(record.length).astype(np.float32)}
    series["rain"][7, 0] = -0.0
    series["temperature"][9] = np.frombuffer(np.uint64(0x7FF8000000000123).tobytes(), dtype=np.float64)[0]

    # Act
    gathered = gather(chain, series)

    # Assert
    for name, values in series.items():
        expected = values[chain.indices.astype(np.int64)]
        assert gathered[name].dtype == values.dtype
        assert gathered[name].tobytes() == expected.tobytes()
    with pytest.raises(ValueError, match="same record length"):
        gather(chain, {"a": np.zeros(record.length), "b": np.zeros(3)})
    with pytest.raises(ValueError, match="inside series"):
        gather(chain, np.zeros(3))


def test_refine_indices_expands_days_into_their_hours() -> None:
    # Arrange
    hourly = np.arange(72) * 10.0

    # Act
    hours = refine_indices([2, 0], 24)

    # Assert
    np.testing.assert_array_equal(hourly[hours], np.concatenate([hourly[48:72], hourly[0:24]]))
    with pytest.raises(ValueError, match="factor"):
        refine_indices([1], 0)


# --------------------------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------------------------- #


def test_validation_names_the_offending_argument_or_season() -> None:
    # Arrange: a record with no July
    calendar = daily_calendar(2001, 1)
    valid = month_of(calendar) != 7
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0, valid=valid, features=np.ones(calendar.size)),
                                    SeasonWindow.month(0), season_anchor="event")

    # Act / Assert
    with pytest.raises(ValueError, match="month July"):
        sampler.block(ticks(2001, 7, 2), 10, 3, MersenneTwister(1))
    with pytest.raises(ValueError, match="month July"):
        sampler.knn(ticks(2001, 7, 2), 10, MersenneTwister(1))
    with pytest.raises(ValueError, match="block_steps"):
        sampler.block(ticks(2001, 1, 2), 10, calendar.size + 1, MersenneTwister(1))
    with pytest.raises(ValueError, match="k \\(500\\)"):
        sampler.knn(ticks(2001, 1, 2), 10, MersenneTwister(1), k=500)
    with pytest.raises(ValueError, match="mean_block_steps"):
        sampler.stationary(ticks(2001, 1, 2), 10, 0.5, MersenneTwister(1))
    with pytest.raises(ValueError, match="kernel"):
        sampler.knn(ticks(2001, 1, 2), 10, MersenneTwister(1), kernel="gaussian")
    with pytest.raises(ValueError, match="share"):
        sampler.knn(ticks(2001, 1, 2), 10, MersenneTwister(1), kernel="uniform", ties="share")
    with pytest.raises(ValueError, match="length"):
        sampler.knn(ticks(2001, 1, 2), 0, MersenneTwister(1))
    with pytest.raises(ValueError, match="start_ticks"):
        sampler.knn(-1, 10, MersenneTwister(1))
    with pytest.raises(ValueError, match="season_anchor"):
        DateIndexChainSampler(sampler.record, SeasonWindow.none(), season_anchor="storm")
    no_features = DateIndexChainSampler(ChainRecord(calendar, 24.0), SeasonWindow.none())
    with pytest.raises(ValueError, match="features"):
        no_features.knn(ticks(2001, 1, 2), 10, MersenneTwister(1))
    assert isinstance(no_features.block(ticks(2001), 4, 2, [0.5, 0.5]), ChainResult)


# --------------------------------------------------------------------------------------------- #
# Performance smoke
# --------------------------------------------------------------------------------------------- #


def test_performance_smoke_on_a_45_year_hourly_record_aggregated_to_daily() -> None:
    # Arrange: 45 years of hourly rain and temperature, aggregated to the daily chain step
    days = (ticks(2024) - ticks(1979)) // TICKS_PER_DAY
    rng = np.random.default_rng(12)
    hourly_rain = np.where(rng.random(days * 24) < 0.9, 0.0, rng.gamma(0.6, 1.5, days * 24))
    hourly_temp = rng.normal(10.0, 6.0, days * 24)
    hourly_ticks = ticks(1979) + np.arange(days * 24, dtype=np.int64) * TICKS_PER_HOUR
    daily = ChainRecord(hourly_ticks[::24], 24.0,
                        features=np.column_stack([hourly_rain.reshape(days, 24).sum(axis=1),
                                                  hourly_temp.reshape(days, 24).mean(axis=1)]))
    sampler = DateIndexChainSampler(daily, SeasonWindow.day_of_year(15))
    horizon = 45 * 365
    sampler.knn(ticks(2030), 10, MersenneTwister(0))
    sampler.block(ticks(2030), 10, 5, MersenneTwister(0))
    sampler.stationary(ticks(2030), 10, 5.0, MersenneTwister(0))

    # Act
    began = time.perf_counter()
    knn = sampler.knn(ticks(2030), horizon, chain_generator(1, "met"))
    block = sampler.block(ticks(2030), horizon, 30, chain_generator(1, "met"))
    stationary = sampler.stationary(ticks(2030), horizon, 30.0, chain_generator(1, "met"))
    elapsed = time.perf_counter() - began
    hourly = gather(refine_indices(knn.indices, 24), hourly_rain)

    # Assert
    assert hourly.size == horizon * 24
    assert block.indices.size == stationary.indices.size == horizon
    assert elapsed < 20.0


def hourly_record(days: int = 3 * 365, start_hour: int = 0) -> ChainRecord:
    """Return an hourly record from 1 January 2000 with a diurnal feature."""
    calendar = ticks(2000, hour=start_hour) + np.arange(days * 24, dtype=np.int64) * TICKS_PER_HOUR
    hours = np.arange(calendar.size)
    return ChainRecord(calendar, 1.0, features=np.sin(2.0 * np.pi * hours / 24.0))


@pytest.mark.parametrize("target_hour", [0, 7])
def test_sub_daily_chains_keep_the_targets_step_of_day(target_hour: int) -> None:
    # Every block start, restart, kNN state and variant block keeps the hour of the date it stands in for.
    record = hourly_record()
    sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(15))
    start = ticks(2001, 2, 4, target_hour)
    hour = (target_hour + np.arange(24 * 30)) % 24
    block = sampler.block(start, 24 * 30, 5, MersenneTwister(7))
    np.testing.assert_array_equal(block.indices % 24, hour)
    stationary = sampler.stationary(start, 24 * 30, 24.0, MersenneTwister(8))
    np.testing.assert_array_equal(stationary.indices % 24, hour)
    knn = sampler.knn(start, 24 * 10, MersenneTwister(9))
    np.testing.assert_array_equal(knn.indices % 24, hour[:24 * 10])
    variant = sampler.variant_map(24 * 7, MersenneTwister(10))
    np.testing.assert_array_equal(variant % 24, np.arange(record.length) % 24)
    event = DateIndexChainSampler(record, SeasonWindow.day_of_year(15), season_anchor="event")
    np.testing.assert_array_equal(event.block(start, 24 * 30, 5, MersenneTwister(7)).indices % 24, hour)


def test_without_the_step_of_day_split_sub_daily_pools_hold_every_hour() -> None:
    # A month window pools whole calendar months; with step_of_day=False the sampler does too,
    # so block starts land at any hour of the day, while the default keeps the target's hour.
    record = hourly_record()
    whole = DateIndexChainSampler(record, SeasonWindow.month(0), season_anchor="event", step_of_day=False)
    split = DateIndexChainSampler(record, SeasonWindow.month(0), season_anchor="event")
    start = ticks(2001, 2, 4, 7)
    whole_hours = {int(whole.block(start, 48, 6, MersenneTwister(seed)).indices[0]) % 24 for seed in range(1, 60)}
    split_hours = {int(split.block(start, 48, 6, MersenneTwister(seed)).indices[0]) % 24 for seed in range(1, 60)}
    assert whole.steps_per_day == 1 and split.steps_per_day == 24
    assert len(whole_hours) > 12 and split_hours == {7}
    assert whole.on_variant(np.arange(record.length)).steps_per_day == 1


def test_sub_daily_pools_hold_one_step_of_day() -> None:
    sampler = DateIndexChainSampler(hourly_record(), SeasonWindow.day_of_year(3))
    every_hour = sampler.pool(40)
    seventh = sampler.pool(40, phase=7)
    assert set((every_hour % 24).tolist()) == set(range(24))
    assert set((seventh % 24).tolist()) == {7}
    np.testing.assert_array_equal(seventh, every_hour[every_hour % 24 == 7])
    with pytest.raises(ValueError, match="phase"):
        sampler.pool(40, phase=24)


def test_sub_daily_chains_refuse_a_target_off_the_records_step_of_day_grid() -> None:
    sampler = DateIndexChainSampler(hourly_record(), SeasonWindow.day_of_year(15))
    with pytest.raises(ValueError, match="step-of-day"):
        sampler.block(ticks(2001, 2, 4) + TICKS_PER_HOUR // 2, 48, 6, MersenneTwister(1))


def test_a_sub_daily_step_that_does_not_divide_a_day_is_refused() -> None:
    calendar = ticks(2000) + np.arange(400, dtype=np.int64) * 7 * TICKS_PER_HOUR
    with pytest.raises(ValueError, match="divide"):
        DateIndexChainSampler(ChainRecord(calendar, 7.0), SeasonWindow.day_of_year(15))
