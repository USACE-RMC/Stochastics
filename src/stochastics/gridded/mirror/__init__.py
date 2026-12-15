"""Reproduce stormhub-compatible semantics that need GDAL.

The ``stochastics.gridded.mirror`` subpackage reproduces constructions of stormhub 0.5.0
that rely on GDAL through rasterio, rioxarray, xarray, and shapely, such as the all-touched
watershed masks of stormhub-binary scan geometry. Its modules need the ``geo``
extra (``pip install "hydrostochastics[geo]"``) in addition to the ``gridded``
extra, and no other module of ``stochastics.gridded`` imports them at import time. Its
modules are:

- ``geometry``: stormhub-binary scan geometry built from a cached probe of the archive.
- ``stats``: stormhub storm statistics from the chunk cache.
- ``ranking``: stormhub storm rankings on NumPy.
- ``extract``: 4-km SHG sampling maps and stormhub-compatible storm extraction.

stormhub (https://github.com/fema-ffrd/stormhub, MIT licence, Dewberry) is reimplemented here from its observed and
documented behaviour; no stormhub code is included (no source line of stormhub at commit ``6819c65`` appears in these
modules), so its licence notice is not carried. The STAC items stormhub writes name its repository as
https://github.com/Dewberry/stormhub, the link ``stochastics.exports.stac`` keeps; fema-ffrd/stormhub is the
maintained repository of the same project.

``ranking`` transcribes NumPy 1.26's portable index introsort move for move (to reproduce its tie order); the NumPy
BSD-3-Clause notice stands in that module's header and in ``stochastics/gridded/mirror/LICENSES/numpy-BSD-3.txt``,
and must accompany any copy of that module.
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = ["extract", "geometry", "ranking", "stats"]
"""The public submodules, each imported on first access."""


def __getattr__(name: str) -> ModuleType:
    """Return the public submodule ``name``, importing it on first access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the module's names and its public submodules."""
    return sorted(set(globals()) | set(__all__))
