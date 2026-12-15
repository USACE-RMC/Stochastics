"""The knowledge-uncertainty outer loop: epistemic percentiles, source draws and their recipe layout.

Stochastics is the seed authority for every knowledge-uncertainty draw of a stochastic run. This package holds
the building blocks:

- ``stochastics.knowledge.epistemic``: the epistemic design shared by every percentile consumer
  (``AssignEpistemicPercentiles``: ordinal UTF-16 column order, the RMC.Numerics Latin hypercube or per-consumer
  Monte Carlo tables, the ``[1e-12, 1 - 1e-12]`` clamp);
- ``stochastics.knowledge.sources``: ensemble-row maps (parameters, frequency curve), the curve-ensemble pool
  pick and the seasonality source;
- ``stochastics.knowledge.outer_loop``: one call drawing every knowledge value of a run and the layouts as
  ``FullUncertainty`` realization rows, catalog-multiset chains, or ``Predictive`` event columns with the
  ``ku_group`` key (per event, or group-balanced blocks).

The epistemic matrices, the derived seeds, the row maps and the seasonality
draws are deterministic in the master seed.
"""

from stochastics.knowledge.epistemic import (
    EPISTEMIC_SCHEMES,
    EpistemicPercentiles,
    assign_epistemic_percentiles,
    ordinal_sorted,
)
from stochastics.knowledge.outer_loop import (
    KnowledgeConfig,
    KnowledgeDraws,
    PercentileConsumer,
    RowSlot,
    balanced_groups,
    basin_arrival_rate,
    chain_table,
    draw_knowledge,
    per_event_groups,
    predictive_columns,
    realization_table,
)
from stochastics.knowledge.sources import (
    KnowledgeError,
    SeasonalitySource,
    check_pool_source_use,
    curve_rows,
    ensemble_rows,
    parameter_rows,
    pool_variant_rows,
    sample_month,
)

__all__ = [
    "EPISTEMIC_SCHEMES",
    "EpistemicPercentiles",
    "KnowledgeConfig",
    "KnowledgeDraws",
    "KnowledgeError",
    "PercentileConsumer",
    "RowSlot",
    "SeasonalitySource",
    "assign_epistemic_percentiles",
    "balanced_groups",
    "basin_arrival_rate",
    "chain_table",
    "check_pool_source_use",
    "curve_rows",
    "draw_knowledge",
    "ensemble_rows",
    "ordinal_sorted",
    "parameter_rows",
    "per_event_groups",
    "pool_variant_rows",
    "predictive_columns",
    "realization_table",
    "sample_month",
]
