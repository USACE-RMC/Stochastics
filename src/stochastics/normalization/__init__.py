"""Isopercentile (Atlas 14 normal-grid) normalization of transposed storms.

``isopercentile`` holds the normal grid, the cell-wise ratio, the catalog producer (``normalize_catalog``,
which sets the catalog's climatology-adjustment grid), its record, the export helpers for the two ways the
ratio reaches the runoff model, and the guards that refuse applying it twice. ``raster`` warps a
precipitation-frequency raster onto a catalog grid (the ``geo`` extra). The main names are re-exported here.
"""

from stochastics.normalization.isopercentile import (
    APPLIERS,
    CONTRACT,
    NORMALIZED_CODECS,
    OUTSIDE_GRID_POLICIES,
    PRODUCER,
    PRODUCER_VERSION,
    RATIO_DIRECTIONS,
    STATISTICS,
    IsopercentileNormalization,
    NormalGrid,
    NormalizationApplicationError,
    NormalizedCatalog,
    UnfilledTemperatureError,
    hms_bias_grid,
    isopercentile_ratio,
    normalize_blob,
    normalize_catalog,
    normalized_shg_grids,
    normalized_storm_block,
    require_single_application,
    require_unnormalized,
    storm_displacement,
    storm_reach,
)
from stochastics.normalization.raster import (
    RESAMPLING_METHODS,
    file_sha256,
    read_normal_grid,
    require_bias_grid_file,
)

__all__ = [
    "APPLIERS",
    "CONTRACT",
    "NORMALIZED_CODECS",
    "OUTSIDE_GRID_POLICIES",
    "PRODUCER",
    "PRODUCER_VERSION",
    "RATIO_DIRECTIONS",
    "STATISTICS",
    "RESAMPLING_METHODS",
    "IsopercentileNormalization",
    "NormalGrid",
    "NormalizationApplicationError",
    "NormalizedCatalog",
    "UnfilledTemperatureError",
    "file_sha256",
    "hms_bias_grid",
    "isopercentile_ratio",
    "normalize_blob",
    "normalize_catalog",
    "normalized_shg_grids",
    "normalized_storm_block",
    "read_normal_grid",
    "require_bias_grid_file",
    "require_single_application",
    "require_unnormalized",
    "storm_displacement",
    "storm_reach",
]
