"""Acquire, decode, accumulate, and score AORC precipitation (and read 2-m temperature) in the forcing data plane.

The ``stochastics.gridded`` package turns the public NOAA AORC v1.1 archive into
storm-candidate tables without GDAL. Its modules are:

- ``aorc``: the store model (consolidated metadata, chunk keys, time decoding).
- ``cache``: the verbatim local chunk cache, its manifests, and the store
  availability snapshot.
- ``fetch``: HTTPS acquisition into the cache, with a budget report.
- ``conventions``: the decode conventions and their exact integer units.
- ``decode``: chunk decompression and domain-window assembly.
- ``stamps``: hourly precipitation fields read from the cache, with missing-data
  semantics.
- ``accumulate``: streaming window sums over a fixed number of hours.
- ``placement``: FFT scoring of every placement of a watershed kernel.
- ``decluster``: greedy declustering of window peaks.
- ``candidates``: candidate tables and per-year scan checkpoints.
- ``scan_geometry``: the scan geometry artifact: the domain grid, both watershed kernels,
  and their valid placements.
- ``mirror``: stormhub-compatible semantics: ``mirror.geometry`` builds stormhub-binary scan
  geometry, ``mirror.stats`` and ``mirror.ranking`` compute stormhub storm statistics and
  rankings, and ``mirror.extract`` extracts storms onto the 4-km SHG grid.
- ``index_kernel``: area-fraction watershed kernels on a scan geometry's domain grid,
  computed by the pure-Python rasterizer and placement search of ``stochastics.geometry``.
- ``scan``: scan planning and the per-year scan driver.
- ``products``: the scan products written for published records.
- ``assemble``: storm catalogs assembled from extracted storm blocks.
- ``quality``: reports of implausible hourly values beside statistics tables and catalog blobs.
- ``basin``, ``basin_geometry``, ``basin_reader``, ``storms``: fixed-basin scans, areal reduction and
  historical storm templates; ``basin_series``: hourly basin and sub-basin precipitation and 2-m
  temperature series (the default record of ``stochastics.records``).

The data plane runs from a shell as ``stochastics gridded <subcommand>``, or as
``python -m stochastics.gridded <subcommand>``; the command line lives in ``stochastics.cli``.

Modules that need zstandard, pyarrow or psutil require the ``gridded`` extra
(``pip install "hydrostochastics[gridded]"``). The files these modules read and write
are specified on the forcing contracts page.

The ``mirror`` subpackage also needs the ``geo`` extra
(``pip install "hydrostochastics[geo]"``).
"""

from __future__ import annotations

_BASIN_EXPORTS = {
    "BasinDefinition": "basin_geometry", "prepare_basin": "basin_geometry",
    "BasinScanPlan": "basin", "BasinScanResult": "basin", "plan_basin_scan": "basin",
    "scan_basin": "basin", "read_basin_scan": "basin",
    "analyze_catalog_exposure": "catalog_exposure",
    "StormSelection": "storms", "StormTemplates": "storms", "select_top_storms": "storms",
    "extract_storm_templates": "storms", "write_storm_templates": "storms", "read_storm_templates": "storms",
    "catalog_table_diagnostics": "catalog_diagnostics", "catalog_storm_diagnostics": "catalog_diagnostics",
    "BasinSeries": "basin_series", "plan_basin_series": "basin_series", "extract_basin_series": "basin_series",
    "write_basin_series": "basin_series", "read_basin_series": "basin_series",
}
__all__ = list(_BASIN_EXPORTS)


def __getattr__(name):
    """Load the gridded extra only when an exported basin tool is requested."""
    if name not in _BASIN_EXPORTS:
        raise AttributeError(name)
    from importlib import import_module
    value = getattr(import_module(f"{__name__}.{_BASIN_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
