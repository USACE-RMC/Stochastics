"""Deterministic seeds and random streams.

The seeding functions are defined here, so a workflow seeded identically in
any .NET consumer and in Python draws identical numbers:

- ``derive_seed`` reproduces ``SeedVectorFactory.DeriveSeed``: FNV-1a over the
  four little-endian bytes of the master seed and the UTF-8 consumer name, the murmur3
  fmix32 avalanche, masked to the positive 32-bit range with zero mapped to one.
- ``MersenneTwister`` reproduces ``Numerics.Sampling.MersenneTwister``: the reference
  MT19937 seeded by ``init_genrand`` (the legacy seeding of NumPy), 32-bit raw outputs,
  ``next_double = raw / 2**32`` (``GenRandReal2``), ``Next()`` (``next_int31``), and the
  rejection-sampled integer ranges of ``Next(maxExclusive)``.

A caller's signed 64-bit seed (for example a ``seeds.json`` entry handed to the transposition-domain bootstrap)
enters the same funnel through ``split_cc_seed``, which splits it into a 31-bit master and its high bits, and
``cc_stream_name``, which folds the high bits, when non-zero, into the stream name (``"{name}#{high}"``). Recipe
decisions never take such a seed: every recipe stream derives from the run's one master seed (contracts
Section 30).

Streams that only Python consumers draw use ``generator``: a PCG64 generator keyed by a
``SeedSequence`` over the master seed and the FNV hash of the stream name, recorded in
product metadata as ``{"generator": "PCG64", "master_seed": ..., "stream": ...}``.

References: Matsumoto, M., Nishimura, T. (1998), Mersenne twister: a 623-dimensionally equidistributed uniform
pseudo-random number generator, ACM Transactions on Modeling and Computer Simulation 8(1), 3-30,
doi:10.1145/272991.272995 (MT19937 and ``init_genrand``); Noll, L., Vo, K., Eastlake, D., Hansen, T., The FNV
Non-Cryptographic Hash Algorithm, RFC 9923 (FNV-1a, after Fowler, Noll and Vo); Appleby, A., MurmurHash3, the
``fmix32`` finalizer of ``src/MurmurHash3.cpp`` in https://github.com/aappleby/smhasher (public domain).
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import numpy as np

from stochastics._kernels import sampling as _compiled_sampling
from stochastics.identity import FNV_OFFSET_BASIS_32, FNV_PRIME_32, fnv1a32

__all__ = [
    "INT32_MAX",
    "MersenneTwister",
    "cc_stream_name",
    "derive_seed",
    "generator",
    "seed_vector",
    "split_cc_seed",
    "stream_key",
]

_MASK32 = 0xFFFFFFFF
INT32_MAX: int = 0x7FFFFFFF
"""``int.MaxValue`` of the reference seed contract."""
GENERATOR_OUTPUTS = 2**32
"""The values an output of the Numerics generator takes: a uniform is an output over this, so one in this many is zero."""


def _avalanche(hash_value: int) -> int:
    """Apply the murmur3 32-bit finalizer (``SeedVectorFactory.Avalanche``)."""
    hash_value ^= hash_value >> 16
    hash_value = (hash_value * 0x85EBCA6B) & _MASK32
    hash_value ^= hash_value >> 13
    hash_value = (hash_value * 0xC2B2AE35) & _MASK32
    hash_value ^= hash_value >> 16
    return hash_value


def derive_seed(master_seed: int, consumer_name: str) -> int:
    """Derive a deterministic, strictly positive seed from a master seed and a consumer name.

    Reproduces the ``DeriveSeed``: the four
    little-endian bytes of the master seed are folded into the FNV-1a stream before the
    UTF-8 name bytes, the hash is avalanched, masked to ``[0, 2**31)``, and zero becomes one.
    Pinned by the reference tests: ``derive_seed(12345, "Inflow.Magnitude") == 1225980966``.

    Parameters
    ----------
    master_seed : int
        The master seed; only its low 32 bits matter (two's complement for negatives).
    consumer_name : str
        The stable, non-blank name of the seed consumer (for example ``"Storms"``).

    Returns
    -------
    int
        A seed in ``[1, 2**31 - 1]`` that is a pure function of the inputs.

    Raises
    ------
    ValueError
        If ``consumer_name`` is empty or whitespace.
    """
    if not isinstance(consumer_name, str) or not consumer_name.strip():
        raise ValueError("The consumer name is required.")
    hash_value = FNV_OFFSET_BASIS_32
    seed_bits = int(master_seed) & _MASK32
    for i in range(4):
        hash_value ^= (seed_bits >> (8 * i)) & 0xFF
        hash_value = (hash_value * FNV_PRIME_32) & _MASK32
    hash_value = fnv1a32(consumer_name.encode("utf-8"), seed=hash_value)
    hash_value = _avalanche(hash_value)
    seed = hash_value & INT32_MAX
    return 1 if seed == 0 else seed


class MersenneTwister:
    """A bit-exact implementation of ``Numerics.Sampling.MersenneTwister``.

    Parameters
    ----------
    seed : int
        The ``init_genrand`` seed; only its low 32 bits are used, as the .NET ``(uint)`` cast does.

    Notes
    -----
    ``numpy.random.MT19937`` with legacy seeding is the ``init_genrand`` state, and
    ``random_raw`` is the tempered 32-bit output (``GenRandInt32``). Seed 5489 produces
    3499211612, 581869302, 3890346734, the published reference values.

    The samplers draw from this class rather than from ``pynumerics.sampling.MersenneTwister``
    because their loops are hot: the same doubles take about half the time in bulk and a
    fifteenth of the time one at a time, where each Numerics draw is a pythonnet call.
    ``tests/test_random.py`` checks the two streams against each other.
    """

    def __init__(self, seed: int) -> None:
        self._bit_generator = np.random.MT19937()
        self._bit_generator._legacy_seeding(int(seed) & _MASK32)

    def reseed(self, seed: int) -> None:
        """Restart the stream from a seed in place (``init_genrand``), as constructing a new generator would.

        A re-seeded generator draws exactly what ``MersenneTwister(seed)`` draws; re-seeding one generator
        is about a hundred times cheaper than constructing one per seed (some lab replays
        run a hundred thousand worlds).

        Parameters
        ----------
        seed : int
            The seed (its low 32 bits are used, as in Numerics).
        """
        self._bit_generator._legacy_seeding(int(seed) & _MASK32)

    def gen_rand_int32(self) -> int:
        """Return the next 32-bit output (``GenRandInt32``).

        Returns
        -------
        int
            The next tempered output in ``[0, 2**32)``.
        """
        return int(self._bit_generator.random_raw())

    def gen_rand_int32s(self, count: int) -> np.ndarray:
        """Return the next ``count`` 32-bit outputs as ``uint32``.

        Parameters
        ----------
        count : int
            The number of outputs (non-negative).

        Returns
        -------
        numpy.ndarray
            Shape ``(count,)``, dtype ``uint32``.
        """
        return np.asarray(self._bit_generator.random_raw(int(count)), dtype=np.uint32)

    def next_int31(self) -> int:
        """Return a non-negative integer below ``2**31 - 1`` (``Next()``).

        The top 31 bits of the next raw output (``GenRandInt31``), drawn again while the value
        equals ``int.MaxValue``, exactly as the Numerics override does.

        Returns
        -------
        int
            A value in ``[0, 2**31 - 1)``.
        """
        while True:
            result = self.gen_rand_int32() >> 1
            if result != INT32_MAX:
                return result

    def next_double(self) -> float:
        """Return the next value on ``[0, 1)`` with 32-bit resolution (``NextDouble``).

        Returns
        -------
        float
            ``raw * 2**-32`` exactly, for the next raw output.
        """
        return self.gen_rand_int32() * (1.0 / 4294967296.0)

    def next_doubles(self, count: int) -> np.ndarray:
        """Return the next ``count`` values on ``[0, 1)`` with 32-bit resolution.

        Parameters
        ----------
        count : int
            The number of values (non-negative).

        Returns
        -------
        numpy.ndarray
            Shape ``(count,)``, dtype ``float64``; each value equals ``raw * 2**-32`` exactly.
        """
        return self.gen_rand_int32s(count).astype(np.float64) * (1.0 / 4294967296.0)

    def next_int(self, max_exclusive: int) -> int:
        """Return a uniform integer on ``[0, max_exclusive)`` (``Next(int)``).

        Rejection sampling over the full 32-bit range: raw outputs at or above
        ``2**32 - 1 - ((2**32 - 1) % max_exclusive)`` are discarded, exactly as the Numerics code does,
        so the two implementations consume the same raw stream.

        Parameters
        ----------
        max_exclusive : int
            The exclusive upper bound (positive).

        Returns
        -------
        int
            A value in ``[0, max_exclusive)``.

        Raises
        ------
        ValueError
            If ``max_exclusive`` is not in ``[1, 2**31 - 1]`` (the .NET ``int`` range; a wider
            range would make the rejection threshold zero and the loop endless).
        """
        if not 0 < max_exclusive <= INT32_MAX:
            raise ValueError("max_exclusive must be in [1, 2**31 - 1].")
        threshold = _MASK32 - (_MASK32 % max_exclusive)
        while True:
            raw = self.gen_rand_int32()
            if raw < threshold:
                return raw % max_exclusive

    def next_ints(self, max_exclusive: object) -> np.ndarray:
        """Return one ``next_int(b)`` draw per bound, in order, consuming exactly the same raw stream.

        Raw outputs are fetched in blocks no longer than the number of draws still owed (every
        draw needs at least one), so the generator ends in the state the per-draw calls leave.

        Parameters
        ----------
        max_exclusive : array_like
            The exclusive upper bounds, each in ``[1, 2**31 - 1]``.

        Returns
        -------
        numpy.ndarray
            The ``int64`` draws, parallel to the bounds.

        Raises
        ------
        ValueError
            If a bound is outside ``[1, 2**31 - 1]``.
        """
        bounds = np.asarray(max_exclusive, dtype=np.int64).ravel()
        if bounds.size and (int(bounds.min()) < 1 or int(bounds.max()) > INT32_MAX):
            raise ValueError("max_exclusive must be in [1, 2**31 - 1].")
        out = np.empty(bounds.size, dtype=np.int64)
        done = 0
        while done < bounds.size:
            raw = self.gen_rand_int32s(bounds.size - done)
            _, done = _compiled_sampling.bounded_from_raw(raw, bounds, done, out)
        return out

    def next_int_range(self, min_inclusive: int, max_exclusive: int) -> int:
        """Return a uniform integer on ``[min_inclusive, max_exclusive)`` (``Next(int, int)``).

        Parameters
        ----------
        min_inclusive : int
            The inclusive lower bound.
        max_exclusive : int
            The exclusive upper bound; must exceed ``min_inclusive``.

        Returns
        -------
        int
            A value in the range.

        Raises
        ------
        ValueError
            If the range is empty or wider than ``2**31 - 1`` (where the .NET subtraction overflows).
        """
        if min_inclusive >= max_exclusive:
            raise ValueError("min_inclusive must be less than max_exclusive.")
        width = max_exclusive - min_inclusive
        if width > INT32_MAX:
            raise ValueError("The range width must not exceed 2**31 - 1.")
        return self.next_int(width) + min_inclusive

    def next_integers(self, min_inclusive: int, max_exclusive: int, count: int) -> np.ndarray:
        """Return ``count`` uniform integers on ``[min_inclusive, max_exclusive)`` in draw order.

        Parameters
        ----------
        min_inclusive : int
            The inclusive lower bound.
        max_exclusive : int
            The exclusive upper bound.
        count : int
            The number of draws (positive).

        Returns
        -------
        numpy.ndarray
            Shape ``(count,)``, dtype ``int64``.

        Raises
        ------
        ValueError
            If ``count`` is not positive or the range is empty.
        """
        if count <= 0:
            raise ValueError("count must be positive.")
        values = np.empty(int(count), dtype=np.int64)
        for i in range(int(count)):
            values[i] = self.next_int_range(min_inclusive, max_exclusive)
        return values


def _zero_uniform(seed: int, outputs: int) -> bool:
    """Return whether the Numerics generator seeded ``seed`` gives a uniform of exactly zero in its first ``outputs``.

    The multivariate samplers of RMC.Numerics (``GenerateRandomValues``) read one uniform a value from a Mersenne
    Twister (MT19937, seeded by its ``init_genrand``), a 32-bit output over ``GENERATOR_OUTPUTS``, and their standard
    normal of a uniform of zero is that of the smallest positive double, -38.47: a value no normal sample holds, which
    a correlated draw spreads over its row. numpy's ``RandomState`` is the same generator with the same seeding, so the
    outputs are replayed here and none is drawn from Numerics. ``tests/domain/grow/test_homogeneity.py`` holds the two
    generators to each other.
    """
    replay = np.random.RandomState(int(seed))
    return bool((replay.randint(0, GENERATOR_OUTPUTS, size=int(outputs), dtype=np.uint32) == 0).any())


def _zero_latin_hypercube(seed: int, columns: int) -> bool:
    """Return whether the Latin hypercube RMC.Numerics draws at ``seed`` holds a uniform of exactly zero.

    Each column has its own generator, seeded by the next ``Next()`` of the one seeded ``seed``, whose first output
    places the value of the lowest bin, ``[0, 1 / n)``. Only that value can be zero, when that output is.
    """
    master = MersenneTwister(seed)
    return any(_zero_uniform(master.next_int31(), 1) for _ in range(int(columns)))


def _seed_without_zero(seed: int, name: str, zero: Callable[[int], bool]) -> int:
    """Return ``seed``, or the first of its successors whose draw holds no uniform of zero (``zero`` is False).

    The successor of a seed is ``derive_seed(seed, f"{name}/again")``, so a seed that draws no zero is kept as it is.
    """
    while zero(seed):
        seed = derive_seed(seed, f"{name}/again")
    return seed


def seed_vector(master_seed: int, consumer_name: str, count: int) -> np.ndarray:
    """Return a vector of strictly positive seeds for an indexed consumer.

    The counterpart of ``SeedVectorFactory.CreateSeedVector``: a Mersenne Twister seeded with
    ``derive_seed`` draws ``count`` integers in ``[1, 2**31 - 1)``.

    Parameters
    ----------
    master_seed : int
        The master seed.
    consumer_name : str
        The consumer name.
    count : int
        The number of seeds (positive).

    Returns
    -------
    numpy.ndarray
        Shape ``(count,)``, dtype ``int64``, every entry in ``[1, 2**31 - 1)``.
    """
    return MersenneTwister(derive_seed(master_seed, consumer_name)).next_integers(1, INT32_MAX, count)


def stream_key(stream_name: str) -> int:
    """Return the FNV-1a 32-bit key of a stream name, for ``SeedSequence`` spawn keys.

    Parameters
    ----------
    stream_name : str
        A non-blank stream name.

    Returns
    -------
    int
        The 32-bit hash.

    Raises
    ------
    ValueError
        If ``stream_name`` is empty or whitespace.
    """
    if not isinstance(stream_name, str) or not stream_name.strip():
        raise ValueError("The stream name is required.")
    return fnv1a32(stream_name.encode("utf-8"))


def generator(master_seed: int, stream_name: str) -> np.random.Generator:
    """Return the PCG64 generator for a named stream of a master seed.

    This is the policy for streams only Python consumers draw. The generator is
    ``Generator(PCG64(SeedSequence(master_seed, spawn_key=(stream_key(stream_name),))))``;
    callers record ``{"generator": "PCG64", "master_seed": master_seed, "stream": stream_name}``
    in product metadata.

    Parameters
    ----------
    master_seed : int
        A non-negative master seed (cloud-compute seeds pass through ``split_cc_seed``).
    stream_name : str
        The stream name.

    Returns
    -------
    numpy.random.Generator
        The seeded generator.

    Raises
    ------
    ValueError
        If ``master_seed`` is negative or ``stream_name`` is blank.
    """
    if master_seed < 0:
        raise ValueError("master_seed must be non-negative; split cloud-compute seeds first.")
    sequence = np.random.SeedSequence(int(master_seed), spawn_key=(stream_key(stream_name),))
    return np.random.Generator(np.random.PCG64(sequence))


def split_cc_seed(seed: int) -> tuple[int, int]:
    """Split a 64-bit cloud-compute seed into a 31-bit master seed and its high bits.

    The master is ``seed & 0x7FFFFFFF`` (the .NET ``int`` range); the remaining bits are
    returned separately so a caller can fold them into the stream name
    (``f"{name}#{high}"``) and keep the full entropy without widening the reference seed contract.

    Parameters
    ----------
    seed : int
        A seed as written by ``seed-generator-plugin`` (any Python int; negatives use
        two's complement over 64 bits).

    Returns
    -------
    tuple of int
        ``(master, high)`` with ``master`` in ``[0, 2**31)`` and ``high`` in ``[0, 2**33)``.
    """
    bits = int(seed) & 0xFFFFFFFFFFFFFFFF
    return bits & INT32_MAX, bits >> 31


_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def _cc_seed(value: Any, name: str) -> int:
    """Return a signed 64-bit seed argument as an int in that range, refusing booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer; got {value!r}.") from None
    if not _INT64_MIN <= number <= _INT64_MAX:
        raise ValueError(f"{name} must lie in the signed 64-bit range; got {number}.")
    return number


def cc_stream_name(cc_seed: int, name: str) -> str:
    """Return the stream name a signed 64-bit seed derives ``name`` under: ``name``, or ``"{name}#{high}"``.

    The seed is split by ``split_cc_seed`` into ``(master, high)``; the name is unchanged when ``high`` is zero (a
    seed in ``[0, 2**31)``) and carries the high bits in decimal otherwise. The transposition-domain bootstrap names
    its stream this way (contracts Section 38).

    Parameters
    ----------
    cc_seed : int
        A seed in the signed 64-bit range (negatives use two's complement over 64 bits).
    name : str
        The base stream name, non-blank (for example ``"Storms"``).

    Returns
    -------
    str
        The folded stream name, the one passed to ``derive_seed``.

    Raises
    ------
    TypeError
        If ``cc_seed`` is not an integer.
    ValueError
        If ``cc_seed`` is outside the signed 64-bit range or ``name`` is blank.

    Examples
    --------
    >>> cc_stream_name(12345, "Storms")
    'Storms'
    >>> cc_stream_name(2**31 + 7, "Storms")
    'Storms#1'
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("The stream name is required.")
    _, high = split_cc_seed(_cc_seed(cc_seed, "cc_seed"))
    return name if high == 0 else f"{name}#{high}"
