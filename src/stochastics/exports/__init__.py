"""Writers for the formats other models and tools read, from a catalog or a recipe.

``hms_grid``, ``hms_met`` and ``hms_gage`` write HEC-HMS grid, meteorologic, control and gage files; ``dss`` writes
HEC-DSS grids and series; ``storms_csv`` the storms table the HEC-HMS runner routes; ``ffrd`` the blocks, seeds and
failure elevations the cloud-compute FFRD plugins read; ``rainyday`` the RainyDay storm catalog; ``stac`` and
``thumbnails`` a STAC storm catalog; and ``materialized`` the NetCDF, RainyDay and STAC adapters of materialized
forcing.
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = ["dss", "ffrd", "hms_gage", "hms_grid", "hms_met", "materialized", "rainyday", "stac", "storms_csv",
           "thumbnails"]
"""The public submodules, each imported on first access."""


def __getattr__(name: str) -> ModuleType:
    """Return the public submodule ``name``, importing it on first access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the module's names and its public submodules."""
    return sorted(set(globals()) | set(__all__))
