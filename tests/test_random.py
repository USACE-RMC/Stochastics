"""Seed derivation and the Mersenne-Twister generator: range, determinism and the pinned values."""

import numpy as np
import pytest

from stochastics.random import (
    INT32_MAX,
    MersenneTwister,
    cc_stream_name,
    derive_seed,
    generator,
    seed_vector,
    split_cc_seed,
    stream_key,
)


def test_derive_seed_pinned_values() -> None:
    # SeedVectorFactoryTests.Test_DeriveSeed_KnownInputs_PinnedValues
    assert derive_seed(12345, "Inflow.Magnitude") == 1225980966
    assert derive_seed(12345, "Dam A.StartingPool") == 1805559602
    assert derive_seed(0, "A") == 1669398423


def test_derive_seed_is_pure_sensitive_and_positive() -> None:
    assert derive_seed(12345, "Inflow.Magnitude") == derive_seed(12345, "Inflow.Magnitude")
    assert derive_seed(12345, "Inflow.Magnitude") != derive_seed(12345, "Inflow.Seasonality")
    assert derive_seed(12345, "Inflow.Magnitude") != derive_seed(12346, "Inflow.Magnitude")
    for master in range(50):
        for i in range(20):
            seed = derive_seed(master * 1000003, f"Consumer{i}")
            assert 1 <= seed <= INT32_MAX


def test_derive_seed_negative_master_uses_two_complement_bits() -> None:
    assert derive_seed(-1, "A") == derive_seed(0xFFFFFFFF, "A")


def test_derive_seed_requires_a_name() -> None:
    for bad in ("", "   "):
        with pytest.raises(ValueError):
            derive_seed(1, bad)


def test_mersenne_twister_reference_outputs() -> None:
    # init_genrand(5489) reference stream.
    twister = MersenneTwister(5489)
    assert [twister.gen_rand_int32() for _ in range(3)] == [3499211612, 581869302, 3890346734]


def test_next_double_is_raw_over_two_to_the_32() -> None:
    a = MersenneTwister(12345)
    b = MersenneTwister(12345)
    raws = a.gen_rand_int32s(1000)
    doubles = b.next_doubles(1000)
    assert np.array_equal(doubles, raws.astype(np.float64) * (1.0 / 4294967296.0))
    assert doubles.min() >= 0.0 and doubles.max() < 1.0


def test_next_int_consumes_the_same_raw_stream_as_rejection_sampling() -> None:
    twister = MersenneTwister(2024)
    mirror = MersenneTwister(2024)
    max_exclusive = INT32_MAX - 1
    threshold = 0xFFFFFFFF - (0xFFFFFFFF % max_exclusive)
    for _ in range(2000):
        expected = None
        while expected is None:
            raw = mirror.gen_rand_int32()
            if raw < threshold:
                expected = raw % max_exclusive
        assert twister.next_int(max_exclusive) == expected


def test_seed_vector_is_deterministic_and_strictly_positive() -> None:
    first = seed_vector(12345, "Inflow.Magnitude", 1000)
    second = seed_vector(12345, "Inflow.Magnitude", 1000)
    assert np.array_equal(first, second)
    assert first.shape == (1000,)
    assert first.min() >= 1 and first.max() < INT32_MAX
    assert not np.array_equal(first[:8], seed_vector(12345, "Inflow.Seasonality", 8))


def test_seed_vector_rejects_non_positive_count() -> None:
    with pytest.raises(ValueError):
        seed_vector(1, "A", 0)


def test_generator_is_keyed_by_master_and_stream() -> None:
    a = generator(7, "Storms").random(4)
    assert np.array_equal(a, generator(7, "Storms").random(4))
    assert not np.array_equal(a, generator(7, "Placements").random(4))
    assert not np.array_equal(a, generator(8, "Storms").random(4))
    assert stream_key("Storms") != stream_key("Placements")


def test_split_cc_seed_preserves_all_64_bits() -> None:
    seed = 5920220759044230130
    master, high = split_cc_seed(seed)
    assert 0 <= master < 2**31
    assert (high << 31) | master == seed
    assert split_cc_seed(-1) == (2**31 - 1, 2**33 - 1)


def test_next_int_refuses_ranges_wider_than_the_contract() -> None:
    twister = MersenneTwister(1)
    with pytest.raises(ValueError):
        twister.next_int(INT32_MAX + 1)
    with pytest.raises(ValueError):
        twister.next_int(0)
    with pytest.raises(ValueError):
        twister.next_int_range(-1, INT32_MAX)
    assert 0 <= twister.next_int(INT32_MAX) < INT32_MAX


def test_next_int31_is_the_top_31_bits_skipping_int_max() -> None:
    """``Next()`` of Numerics: ``GenRandInt32() >> 1`` drawn again while it equals ``int.MaxValue``."""
    twin = MersenneTwister(4242)
    raw = MersenneTwister(4242)
    for _ in range(1000):
        expected = raw.gen_rand_int32() >> 1
        while expected == INT32_MAX:
            expected = raw.gen_rand_int32() >> 1
        assert twin.next_int31() == expected


def test_mersenne_twister_reseed_restarts_the_stream_in_place() -> None:
    twin = MersenneTwister(5489)
    first = twin.next_doubles(8)
    twin.reseed(20260911)
    assert twin.next_doubles(8).tolist() == MersenneTwister(20260911).next_doubles(8).tolist()
    twin.reseed(5489)
    assert twin.next_doubles(8).tolist() == first.tolist()


# The numpy twin stays for hot loops (it draws whole arrays without crossing into .NET per value);
# these cross-checks hold it to Numerics.Sampling.MersenneTwister itself, value for value.

@pytest.mark.parametrize("seed", [1, 12345, 2026, 2**31 - 1])
def test_twin_raw_and_double_streams_equal_numerics_mersenne_twister(seed: int) -> None:
    from pynumerics.sampling import MersenneTwister as NumericsMersenneTwister

    reference = NumericsMersenneTwister(seed)
    raw = [reference.gen_rand_int32() for _ in range(700)]
    assert MersenneTwister(seed).gen_rand_int32s(700).tolist() == raw
    np.testing.assert_array_equal(MersenneTwister(seed).next_doubles(5000), NumericsMersenneTwister(seed).next_doubles(5000))


@pytest.mark.parametrize("seed", [7, 12345])
def test_twin_integer_streams_equal_numerics_mersenne_twister(seed: int) -> None:
    from pynumerics.sampling import MersenneTwister as NumericsMersenneTwister

    twin = MersenneTwister(seed)
    assert [twin.next_int31() for _ in range(300)] == NumericsMersenneTwister(seed).next_integers(300).tolist()
    # Bounded integers are in range and reproducible from the seed.
    for maximum in (1, 2, 3, 7, 100, 1000, 2**20 + 3, 2**31 - 1):
        first, second = MersenneTwister(seed), MersenneTwister(seed)
        draws = [first.next_int(maximum) for _ in range(50)]
        assert all(0 <= value < maximum for value in draws)
        assert [second.next_int(maximum) for _ in range(50)] == draws
    ranged = MersenneTwister(seed)
    values = [ranged.next_int_range(-5, 17) for _ in range(200)]
    assert all(-5 <= value < 17 for value in values) and len(set(values)) == 22


@pytest.mark.parametrize(("seed", "name", "folded"), [
    (12345, "Storms", "Storms"),  # high part zero: the plain name
    (2**31 - 1, "Storms", "Storms"),
    (2**31 + 7, "Storms", "Storms#1"),  # the smallest non-zero high part
    (-1, "Storms", f"Storms#{2**33 - 1}"),  # two's complement over 64 bits
    (-(2**63), "TranspositionDomain:Bootstrap", "TranspositionDomain:Bootstrap#4294967296"),
])
def test_cc_stream_name_folds_the_high_part_into_the_name(seed: int, name: str, folded: str) -> None:
    # Act / Assert: the fold the transposition-domain bootstrap names its stream with.
    assert cc_stream_name(seed, name) == folded


def test_cc_stream_name_refuses_non_integers_out_of_range_seeds_and_blank_names() -> None:
    for bad in (True, 1.0, "7"):
        with pytest.raises(TypeError):
            cc_stream_name(bad, "Storms")  # type: ignore[arg-type]
    for bad_seed in (2**63, -(2**63) - 1):
        with pytest.raises(ValueError):
            cc_stream_name(bad_seed, "Storms")
    with pytest.raises(ValueError):
        cc_stream_name(1, " ")


def test_the_per_event_seed_funnel_is_retired() -> None:
    import stochastics.random as module

    for name in ("cc_stream_seed", "CloudComputeSeeds", "CloudComputeEvent"):
        assert not hasattr(module, name), name
