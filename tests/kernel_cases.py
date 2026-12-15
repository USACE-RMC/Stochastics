"""The kernel cases: three committed catalog blobs bound to the masks, durations and multipliers of
``fixtures/inputs/kernels.json``, each prepared as response kernels over its valid placements."""

from __future__ import annotations

from inputs import CATALOG_FIXTURES, load_kernels_fixtures

from stochastics.catalog.blob import load_blob
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.kernels import ResponseKernels

FIXTURES = load_kernels_fixtures()
"""The parsed kernel-case fixture."""

CASES = {case["name"]: case for case in FIXTURES["cases"]}
"""Each kernel case by name."""

NAMES = list(CASES)
"""The kernel-case names, in fixture order."""


def _mask(grid: Grid, element: dict) -> CellWeightMask:
    """Build a mask from a fixture element (the total defaults to the weighted cell area)."""
    weights = element["weights"]
    if "total_area" in element:
        total_area = element["total_area"]
    else:
        total_area = 0.0
        for weight in weights:
            total_area += weight
        total_area *= grid.cell_width * grid.cell_height
    return CellWeightMask(grid, element["cell_indices"], weights, total_area)


class Case:
    """One fixture case bound to prepared kernels."""

    def __init__(self, name: str) -> None:
        case = CASES[name]
        self.name = name
        self.case = case
        self.catalog, _, _ = load_blob(CATALOG_FIXTURES / f"{case['catalog']}.stormcat")
        grid = self.catalog.grid
        declared = Grid.from_dict(case["grid"])
        assert (declared.rows, declared.columns, declared.cell_width, declared.cell_height, declared.origin_x,
                declared.origin_y) == (grid.rows, grid.columns, grid.cell_width, grid.cell_height, grid.origin_x,
                                       grid.origin_y)
        self.watershed = _mask(grid, case["watershed"])
        self.domain = _mask(grid, case["domain"])
        self.sub_basin_names = [part["name"] for part in case["sub_basins"]]
        self.sub_basins = [_mask(grid, part) for part in case["sub_basins"]]
        self.region = valid_placements(self.watershed, self.domain)
        self.kernels = ResponseKernels(self.catalog, self.watershed, self.region, self.sub_basins)
        is_valid, messages = self.kernels.validate()
        assert is_valid, messages
        self.storm_count = len(self.catalog.storms)
        self.multiplier = float(case["multiplier"])


PARAMETRIC_BAND_ENDS = (0.2, 0.5, 1.0)
"""The parametric designs' requested band ends."""


def parametric_parent(bound):
    """Return a kernel case's annual-GEV parent, its location and its duration: the upper-median whole-block pair
    depth at the case's longest critical duration, scale a third of it, shape 0.1, in millimetres.

    ``bound`` is any object with the kernel case as ``bound.case`` and its response kernels as ``bound.kernels``.
    """
    import numpy as np

    from stochastics.sampling.parent import RainfallParentDefinition
    from stochastics.transposition.depth_table import TranspositionDepthTable

    hours = max(float(h) for h in bound.case.case["critical_durations"] if h is not None)
    whole_block = np.sort(TranspositionDepthTable.create(bound.kernels).depths)
    location = float(whole_block[whole_block.size // 2])
    return RainfallParentDefinition.annual_gev(location, location / 3.0, 0.1, hours, "mm"), location, hours
