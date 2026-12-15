"""``CellWeightMask``: construction invariants, dense expansion, restriction to valid cells.

Covers the module's behaviour and the ``restrict_mask`` /
``mask_to_dense`` facade of the predecessor package.
"""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.geometry import CellWeightMask, Grid


def make_grid() -> Grid:
    """A 2 by 3 unit-cell grid."""
    return Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=3, crs="TEST")


def test_constructor_refuses_bad_arguments() -> None:
    grid = make_grid()
    with pytest.raises(TypeError, match="grid"):
        CellWeightMask(None, [0], [1.0], 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="same length"):
        CellWeightMask(grid, [0, 1], [1.0], 1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        CellWeightMask(grid, [1, 1], [0.5, 0.5], 1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        CellWeightMask(grid, [2, 0], [0.5, 0.5], 1.0)
    with pytest.raises(ValueError, match="cell_indices"):
        CellWeightMask(grid, [0, 6], [0.5, 0.5], 1.0)
    with pytest.raises(ValueError, match="cell_indices"):
        CellWeightMask(grid, [-1], [0.5], 1.0)
    with pytest.raises(ValueError, match="one-dimensional"):
        CellWeightMask(grid, [[0, 1]], [[0.5, 0.5]], 1.0)
    with pytest.raises(TypeError, match="integer"):
        CellWeightMask(grid, [0.5], [0.5], 1.0)
    with pytest.raises(TypeError, match="numbers"):
        CellWeightMask(grid, [0], ["0.5"], 1.0)  # type: ignore[list-item]
    with pytest.raises(TypeError, match="numbers"):
        CellWeightMask(grid, [0], [True], 1.0)


def test_constructor_sets_properties() -> None:
    grid = make_grid()
    mask = CellWeightMask(grid, [1, 4], [0.25, 1.0], 1.25)
    assert mask.grid is grid
    assert mask.count == 2
    assert mask.total_area == 1.25
    assert mask.cell_indices.tolist() == [1, 4]
    assert mask.weights.tolist() == [0.25, 1.0]
    assert mask.cell_indices.dtype == np.int64 and mask.weights.dtype == np.float64
    assert not mask.cell_indices.flags.writeable and not mask.weights.flags.writeable


def test_empty_mask() -> None:
    mask = CellWeightMask(make_grid(), [], [], 0.0)
    assert mask.count == 0
    assert mask.to_dense().tolist() == [0.0] * 6


def test_to_dense_expands_sparse_exactly() -> None:
    mask = CellWeightMask(make_grid(), [0, 3, 5], [0.5, 0.75, 1.0], 2.25)
    assert mask.to_dense().tolist() == [0.5, 0.0, 0.0, 0.75, 0.0, 1.0]
    assert mask.to_dense_grid().tolist() == [[0.5, 0.0, 0.0], [0.75, 0.0, 1.0]]
    assert mask.to_dense_grid().shape == (2, 3)


def test_restrict_keeps_only_valid_cells() -> None:
    grid = make_grid()
    mask = CellWeightMask(grid, [0, 3, 5], [0.5, 0.75, 1.0], 2.25)
    valid = np.array([[True, True, True], [False, True, True]])
    restricted = mask.restrict(valid)
    assert restricted.grid is grid
    assert restricted.cell_indices.tolist() == [0, 5]
    assert restricted.weights.tolist() == [0.5, 1.0]
    assert restricted.total_area == 1.5
    assert mask.count == 3, "The input mask is not modified."
    flat = mask.restrict(valid.reshape(-1))
    assert flat.cell_indices.tolist() == [0, 5]
    numeric = mask.restrict(np.array([1, 0, 1, 0, 0, 1]))
    assert numeric.cell_indices.tolist() == [0, 5]


def test_restrict_total_area_is_numpys_pairwise_sum_times_the_cell_area() -> None:
    # The total is float(kept.sum()) * cell_area, NumPy's pairwise sum (docs/determinism.md).
    grid = Grid(0.0, 0.0, 0.3, 0.7, rows=40, columns=40, crs="T")
    weights = np.linspace(0.1, 0.9, 1600) ** 3
    mask = CellWeightMask(grid, np.arange(1600), weights, 1.0)
    restricted = mask.restrict(np.ones(1600, dtype=bool))
    assert restricted.total_area == float(weights.sum()) * grid.cell_area


def test_restrict_refuses_the_wrong_shape() -> None:
    mask = CellWeightMask(make_grid(), [0], [1.0], 1.0)
    with pytest.raises(ValueError, match=r"\(2, 3\)"):
        mask.restrict(np.ones((3, 2), dtype=bool))
    with pytest.raises(ValueError, match="rows"):
        mask.restrict(np.ones(5, dtype=bool))
    with pytest.raises(ValueError, match="rows"):
        mask.restrict(np.ones((1, 2, 3), dtype=bool))
