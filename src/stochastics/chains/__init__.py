"""The date-index chain sampler: season-conditioned, multi-site-coherent chains of record indices.

One sampler serves every record-resampling consumer: continuous meteorologic resampling over
multi-year horizons, nonparametric inflow-record events, seasonal secondary sources and record
knowledge uncertainty. It emits **indices into a record**, never values; gathering every series of
a site set by one chain preserves their spatial and cross-variable dependence.

- ``ChainRecord``: the record's calendar (naive .NET ticks on the model step), validity mask,
  optional kNN features and fingerprint.
- ``SeasonWindow``: the day-of-year moving window, the month window or no conditioning.
- ``DateIndexChainSampler``: block bootstrap (Künsch), stationary bootstrap (Politis and
  Romano), k-nearest-neighbour successor chains with the Lall-Sharma 1/j kernel, record variants as
  index maps, and parallel batches.
- ``gather``, ``refine_indices``: values by a chain's indices; coarse-step chains gathering
  fine-step values.
- ``draw_count``, ``chain_generator``: the fixed draw counts and the ``Chain:<role>`` streams.
- ``optimal_block_length``: the Politis-White automatic block lengths of the stationary and circular
  block bootstraps (reported, never applied silently).
"""

from stochastics.chains.block_length import BlockLengthSelection, optimal_block_length
from stochastics.chains.record import ChainRecord
from stochastics.chains.sampler import (
    METHODS,
    ChainResult,
    DateIndexChainSampler,
    chain_generator,
    draw_count,
    gather,
    refine_indices,
)
from stochastics.chains.season import SeasonWindow, day_of_year, month_of

__all__ = [
    "METHODS",
    "BlockLengthSelection",
    "ChainRecord",
    "ChainResult",
    "DateIndexChainSampler",
    "SeasonWindow",
    "chain_generator",
    "day_of_year",
    "draw_count",
    "gather",
    "month_of",
    "optimal_block_length",
    "refine_indices",
]
