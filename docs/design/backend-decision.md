# Design note: Python with numba kernels and RMC.Numerics

Stochastics is one implementation, in Python. Its hot loops are compiled numba kernels, and every numerical
primitive it shares with other RMC software (distributions, percentiles, root finding, Latin hypercube designs,
the multivariate normal and the ensemble summaries) is RMC.Numerics itself, loaded in-process through pythonnet
from the `pynumerics` wheel. The distribution is `hydrostochastics`; the import package and the command line are
`stochastics`.

## Why Python

- **The users are Python users.** Study workflows, cloud-compute plugins and the model services that call
  Stochastics are written in Python, and they read its products with the Python data stack (NumPy, pyarrow,
  pandas, xarray).
- **One implementation.** A second implementation of the same sampling decisions in another language would need
  its own verification and would drift. Stochastics keeps one, and other programs consume its published contracts
  ([data contracts](../contracts.md)) instead of reimplementing them.
- **Speed is not the deciding factor.** The numba kernels run the inner loops (placement search, depth tables,
  enumeration, scans) at compiled speed. Where a compiled library would be faster, the gap at study scale is
  minutes, not hours; the measured throughputs are on the [benchmarks](../benchmarks/README.md) page.
- **Reproducibility.** Kernels use gathers and sequential reductions in a declared order, and random streams are
  seeded and named ([determinism](../determinism.md)), so a result is reproducible bit for bit on one platform and
  within the documented bands across platforms.

## Why RMC.Numerics through pythonnet

- **One numerical library.** Taking the primitives from RMC.Numerics, rather than reimplementing them in Python,
  means one set of distributions and estimators across RMC tools, verified once. A missing primitive is added to
  RMC.Numerics, never reproduced here.
- **In-process, no service.** `pynumerics` owns the .NET runtime and the one `Numerics.dll` a process loads; a
  module imports it only when it needs a primitive, so importing Stochastics never starts the runtime.
- **The cost is a runtime requirement.** The .NET 10 runtime must be installed beside Python. The container image
  carries it.

## Names

The names stay `hydrostochastics` and `stochastics`. Persisted identifiers are named `stochastics.*` ([data contracts](../contracts.md)).
