# Stochastics

Stochastic rainfall forcing for flood simulation, in Python on RMC.Numerics.

Stochastics builds storm catalogs from the AORC archive, samples transposed storms with
exact placement depths and importance weights, reports extrapolation limits, calibrates
arrival rates, normalizes storms against precipitation-frequency grids, prepares
precipitation-frequency inputs, quantifies forcing uncertainty, and assembles frequency
curves from any per-event model response. It never routes a basin: HEC-HMS, HEC-RAS,
HEC-ResSim, or any
other model consumes its products.

- [Design](design/README.md): scope, package layout and boundaries
- [Determinism and reduction order](determinism.md)
- [Guides](guides/index.md), grouped by task: storm catalogs and forcing data, transposition domains
  ([GROW](guides/grow-domains.md) and [SLAM](guides/slam-domains.md)), storm transposition, SST studies,
  precipitation frequency and dam screening, event recipes (Modes 1 and 2), frequency curves from routed
  responses, and the model services
- [Migration](migration/index.md): from the cloud-compute plugins this package replaces, from RMC-RFA and
  from RRFT
- Reference: [geometry](reference/geometry.md), [storm catalogs](reference/catalog.md),
  [storm transposition](reference/transposition.md), [GROW transposition domains](reference/grow.md),
  [precipitation frequency](reference/frequency.md),
  [rainfall uncertainty](reference/uncertainty.md), [the AORC archive](reference/forcing.md) and the
  other modules under `stochastics.*` (see the navigation)
- [Data contracts](contracts.md) and [basin forcing contracts](basin-forcing-contracts.md)
- [Dependency matrix](development/dependency-matrix.md): which extra brings which library, on Linux and
  Windows
- [Releasing](development/releasing.md): the release checks, the public tree and publishing
- [Acknowledgements and third-party code](third-party.md)

The numerical primitives are RMC.Numerics itself, loaded through `pynumerics`, so the .NET 10 runtime is a requirement; importing a module never starts it. A model's own adapters hand the package's objects to it.
