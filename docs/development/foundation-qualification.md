# Foundation qualification

The foundation checks qualify deterministic software contracts. They do not validate rainfall frequency,
hydrologic applicability, real-basin uncertainty coverage, or a published package release.

## Supported contracts and evidence selections

| Contract | Verification | Interpretation |
|---|---|---|
| .NET-compatible values, dates and binary content identities | `tests/test_identity.py` | Standard byte vectors, UTC/calendar arithmetic and exact native encodings; not hydrologic validation. |
| HTTPS-only downloads | `tests/test_https.py`, archive transfer tests | Non-HTTPS requests never reach the opener; downgrade redirects close the response; host/port changes remove credential headers. Network service availability is separate. |
| Archive, chain, geometry, sampling, sorting and transposition kernels | `tests/test_compiled_kernels.py`, `tests/chains`, `tests/gridded`, `tests/transposition` | Arithmetic and ordering contracts against explicit scalar cases and independent chain benchmarks where applicable. A compiled loop and its readable Python equivalent are a parity pair, not independent scientific validation. |
| Shared Numerics facade and interpolation | `tests/numerics` | Exact assembly identity and one CoreCLR loader. Facade/native comparisons are integration evidence; both call the same library. |
| Parameter ensembles, units and random streams | `tests/numerics/test_ensemble.py`, `tests/contracts/test_forcing_units.py`, `tests/test_random.py`, `tests/test_streams.py` | G17 identity, serialization, explicit conversion, raw-stream parity and named-stream separation. Preserve the original seed and ordering rules. |
| Cache locks and replacement | `tests/test_platform.py`, archive cache tests | Actual competing processes exclude each other; terminating a holder releases the lock while committed target bytes remain intact. A partial file becomes visible only after explicit atomic replacement. Windows-only msvcrt fault injection is inapplicable on Linux; the process test runs on both. |
| Version, package data and runtime installation | `tests/test_version.py`, `scripts/check_installed_package.py` | Build wheel and sdist; install into fresh environments; run outside the checkout. The script requires installed site-packages, package data, the CLI and a successful native numerical call. |

Public APIs retain their inline NumPy-style contracts, checked by `tests/test_docstrings.py`.
See [seeds and identities](../reference/seeds-and-identities.md),
[Numerics](../reference/numerics.md), [determinism](../determinism.md),
[contracts](../contracts.md), and the [dependency matrix](dependency-matrix.md).

## Reproduce and interpret a qualification

Record the source commit, dependency commits and DLL hashes before running. Run the selected tests on
Windows and Linux separately, keeping JUnit results, commands, versions and skips.
Use the exact native source that supplies the tested interfaces. A newer local native checkout is not
evidence that the CI dependency pin or published native package supports those interfaces.

For a core-only installation, optional Excel and Parquet cases may skip; their feature acceptance needs
the corresponding extras installed and executed separately. Core minimum-version results do not qualify
all optional dependency floors. The supported SciPy floor is now 1.11.2; the earlier 1.11.0
record is historical. See the dependency matrix for the exact optional-floor configuration.

The all-tied postprocessor contract is described in the [user guide](../guides/postprocess.md) and
[technical reference](../reference/postprocess.md).
