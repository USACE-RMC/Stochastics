"""SLAM transposition domains: the region around a watershed whose storms can be transposed to it.

SLAM (Spatial L-moments of Annual Maxima) draws a statistically based transposition domain for stochastic
storm transposition from a watershed polygon and an hourly gridded precipitation record. This package is
a port of SLAM-SIGSIM by Benjamin FitzGerald and of the slam-plugin cloud-compute wrapper by USACE Cloud
Compute, both under the MIT licence; their copyright lines and licence text stand in the header of every module
that holds ported code, and in ``stochastics/domain/LICENSES`` (``SLAM-SIGSIM.txt``, ``slam-plugin.txt``), and must
accompany any copy of these modules.

The stages, as SLAM names them:

- **PP2WAP** (``stages.watershed_average_precipitation``): the watershed-average precipitation at every
  anchor placement;
- **AMC** (``stages.annual_maxima``): each year's maximum D-hour total per anchor;
- **LMC** (``stages.spatial_l_moments``, ``stages.watershed_annual_maxima``): the spatial L-moments of the
  composite annual-maximum field per anchor, and the watershed's own annual-maximum storms;
- **CLMPV** (``similarity.bootstrap_l_moments``, ``similarity.similarity_p_values``,
  ``domains.similarity_domains``, ``domains.significance_domains``): the bootstrap p-values and the SIM or
  SIG domain.

``pipeline.build_transposition_domains`` chains them as slam-plugin's actions do. The watershed comes in
and the domains go out as GeoJSON (``watershed.read_watershed``, ``domains.write_domain_geojson``); no
shapefile is written. ``grid`` holds the clip and resample steps of slam-plugin's ``aorc_to_daily_nc``.

The sample L-moments come from RMC.Numerics. By default (``compatibility="corrected"``) four SLAM quirks are
fixed (the first D-hour window, the window after a gap, undefined bootstrap trials, the order of the SIG
levels) and the bootstrap draws from the named stream ``TranspositionDomain:Bootstrap`` of the caller's seed;
``compatibility="slam-compatible"`` reproduces SLAM's quirks and its ``RandomState(42)`` draws, and then
matches SLAM's own outputs bit for bit except the last digits of the L-moments.
``docs/reference/domain.md`` lists every difference and the tolerances. The domain file carries the format
identifier ``stochastics.domain.transposition-domain`` 1.0. The stages need the ``domain`` extra (rasterio,
shapely, pyproj); importing needs none of it.
"""

from stochastics.domain.domains import (
    TRANSPOSITION_DOMAIN_FORMAT,
    TRANSPOSITION_DOMAIN_VERSION,
    SignificanceDomain,
    SignificanceTest,
    SimilarityDomain,
    domain_geojson,
    significance_domains,
    similarity_domains,
    write_domain_geojson,
)
from stochastics.domain.grid import coarsen, coarsened_day_reader, coarsening_factor, search_window, search_window_grid
from stochastics.domain.pipeline import DOMAIN_MODES, TranspositionDomainRun, build_transposition_domains, season_days
from stochastics.domain.similarity import (
    BOOTSTRAP_STREAM,
    BootstrapLMoments,
    SimilarityPValues,
    bootstrap_l_moments,
    similarity_p_values,
)
from stochastics.domain.stages import (
    COMPATIBILITY_MODES,
    ZERO_CELL_RULES,
    AnnualMaxima,
    LMomentField,
    PlacementAverages,
    SpatialLMoments,
    WatershedAnnualMaxima,
    annual_maxima,
    fill_basin_gaps,
    fill_in_domain_gaps,
    l_coefficient_of_variation,
    l_moment_statistics,
    spatial_l_moments,
    watershed_annual_maxima,
    watershed_average_precipitation,
)
from stochastics.domain.watershed import Watershed, WatershedMask, read_watershed, watershed_mask

__all__ = [
    "BOOTSTRAP_STREAM",
    "COMPATIBILITY_MODES",
    "DOMAIN_MODES",
    "TRANSPOSITION_DOMAIN_FORMAT",
    "TRANSPOSITION_DOMAIN_VERSION",
    "ZERO_CELL_RULES",
    "BootstrapLMoments",
    "AnnualMaxima",
    "LMomentField",
    "PlacementAverages",
    "SignificanceDomain",
    "SignificanceTest",
    "SimilarityDomain",
    "SimilarityPValues",
    "SpatialLMoments",
    "TranspositionDomainRun",
    "Watershed",
    "WatershedAnnualMaxima",
    "WatershedMask",
    "annual_maxima",
    "bootstrap_l_moments",
    "build_transposition_domains",
    "coarsen",
    "coarsened_day_reader",
    "coarsening_factor",
    "domain_geojson",
    "fill_basin_gaps",
    "fill_in_domain_gaps",
    "l_coefficient_of_variation",
    "l_moment_statistics",
    "read_watershed",
    "search_window",
    "search_window_grid",
    "season_days",
    "significance_domains",
    "similarity_domains",
    "similarity_p_values",
    "spatial_l_moments",
    "watershed_annual_maxima",
    "watershed_average_precipitation",
    "watershed_mask",
    "write_domain_geojson",
]
