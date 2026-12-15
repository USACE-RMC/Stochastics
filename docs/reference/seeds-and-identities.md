# Seeds and content identities

Two modules underlie every reproducible draw and every fingerprint in the package.

`stochastics.random` holds the seeding functions, so a workflow seeded identically draws identical numbers
on every platform: `derive_seed` names a stream from a master seed, `MersenneTwister` is the
NumPy reproduction of `Numerics.Sampling.MersenneTwister` kept for hot loops, and `split_cc_seed` and
`cc_stream_name` fold a caller's 64-bit seed into a stream name for the transposition-domain bootstrap (every recipe
stream derives from the run's one master seed). Streams that need no Mersenne Twister draw from `generator` and record
their generator, master seed and stream name in the product metadata. Every stream name is registered in
`stochastics.streams` (see [Knowledge uncertainty](knowledge.md)).

`stochastics.identity` holds the canonical byte streams the fingerprints hash: the incremental little-endian
`CanonicalStream`, .NET `DateTime` ticks, FNV-1a, canonical JSON and shortest-round-trip number text. The reduction
and field orders behind each fingerprint are recorded in [Determinism](../determinism.md).

The generator and hashes are standard: MT19937 (Matsumoto, M., and Nishimura, T. (1998). Mersenne twister: a
623-dimensionally equidistributed uniform pseudo-random number generator. *ACM Transactions on Modeling and Computer
Simulation*, 8(1), 3-30. doi:10.1145/272991.272995); FNV-1a (Noll, L., Vo, K., Eastlake, D., and Hansen, T. *The
FNV Non-Cryptographic Hash Algorithm*, RFC 9923); and the MurmurHash3 `fmix32` finalizer (Appleby, A.,
[SMHasher](https://github.com/aappleby/smhasher), public domain).

## stochastics.random

::: stochastics.random

## stochastics.streams

The registry of every named random stream: a name pattern, its registry table, owner, consumer, layout and the
condition under which it is drawn. `resolve(name)` returns the row a concrete stream name matches. Its API is
documented with [Knowledge uncertainty](knowledge.md), whose slots and streams it names.

## stochastics.identity

::: stochastics.identity
