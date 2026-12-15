"""Storm catalogs for stochastic storm transposition, in pure Python.

``stochastics.catalog.storm`` and ``stochastics.catalog.catalog`` implement the ``CatalogStorm``
and ``StormCatalog`` (the immutable catalog, its content and rainfall fingerprints, exposure,
truncation and rate replacement), ``stochastics.catalog.blob`` reads and writes the catalog
blob, and ``stochastics.catalog.readers`` reads stormhub builds and GeoPackage, GeoJSON and WKB
polygons; ``stochastics.catalog.stratification`` holds the depth-rank strata of a catalog and
``stochastics.catalog.bootstrap`` the year-block catalog bootstrap and the arrival-rate source;
``stochastics.catalog.seasonal`` fits the seasonal storm-selection weights of ``with_selection_weights``.
``stochastics.catalog.observation`` holds the observation histories (``CatalogObservationYear``,
``CatalogObservationHistory``). The catalog's main names are re-exported here.
"""

from stochastics.catalog.bootstrap import PoissonRateSource, StormCatalogSource
from stochastics.catalog.catalog import (
    ARRIVAL_RATE_SOURCES,
    StormCatalog,
    make_catalog,
    make_grid,
    make_storm,
    truncate_to_top,
)
from stochastics.catalog.seasonal import (
    SeasonalSelectionFit,
    fit_seasonal_selection_weights,
    harmonic_features,
    rate_above_threshold,
)
from stochastics.catalog.storm import CatalogStorm
from stochastics.catalog.inspection import CatalogReader
from stochastics.catalog.stratification import StormCatalogStratification

__all__ = [
    "ARRIVAL_RATE_SOURCES",
    "CatalogStorm",
    "CatalogReader",
    "PoissonRateSource",
    "SeasonalSelectionFit",
    "StormCatalog",
    "StormCatalogSource",
    "StormCatalogStratification",
    "fit_seasonal_selection_weights",
    "harmonic_features",
    "make_catalog",
    "make_grid",
    "make_storm",
    "rate_above_threshold",
    "truncate_to_top",
]
