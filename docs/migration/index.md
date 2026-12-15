# Migration

These pages are for readers who come to Stochastics from another tool.
Each one maps the inputs, options and outputs of the tool it replaces to the Stochastics call, command or record
that takes their place, and states where the two differ on purpose.

| Coming from | Page |
|---|---|
| The cloud-compute plugins of the FFRD chain: the seed generator, hms-mutator, SLAM, storm-cloud, the fragility sampler, and the frequency-curve aggregation of routed responses | [The replaced cloud-compute plugins](cloud-compute-plugins.md) |
| RMC-RFA (volume-frequency simulation, Mode 1) | [RMC-RFA](rmc-rfa.md) |
| RRFT (rainfall-frequency sampling, Mode 2) | [RRFT](rrft.md) |

Three rules hold on every page:

- **Decide once.** Stochastics makes every stochastic decision of a run (magnitudes, storms, placements, dates,
  months, patterns, starting states, parameter sets, fragility capacities) once, at one master seed, and records each
  with its weight in an event recipe ([contracts](../contracts.md), Section 29). The tools it replaces each drew
  their own share, usually from seeds passed between them.
- **Any model routes.** Stochastics never routes a basin. HEC-HMS, HEC-RAS, HEC-ResSim or any other model applies
  the recipe's events and reports one response per event; the [post-processor](../guides/postprocess.md) turns those
  responses and the recipe's weights into frequency curves.
- **Streams are not reproduced bit for bit.** The replaced tools' random streams are not ported, so a run gives a
  different sample of the same design. Where a replaced tool's sampling had a defect, Stochastics does not reproduce
  it; each page names those differences.

The cloud-compute actions that run these calls in a compute are documented in the
[stochastics plugin](https://github.com/USACE-Cloud-Compute/stochastics-plugin), whose migration guide maps every
plugin attribute to an action attribute. The projects this package builds on, and their licences, are listed on
[Acknowledgements and third-party code](../third-party.md).
