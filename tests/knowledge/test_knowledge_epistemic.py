"""The epistemic design: ordinal UTF-16 column order, the two schemes, the clamp and the refusals."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.knowledge.epistemic import (
    PERCENTILE_CLAMP,
    assign_epistemic_percentiles,
    clamp_percentiles,
    ordinal_key,
    ordinal_sorted,
)
from pynumerics.sampling import latin_hypercube
from stochastics.random import MersenneTwister, derive_seed


def test_ordinal_order_is_utf16_code_units_not_code_points() -> None:
    # Arrange: U+1F30A is a surrogate pair (0xD83C ...), which sorts below U+FF3A in UTF-16.
    names = ["Ｚ", "\U0001F30A", "z", "A"]

    # Act
    ordered = ordinal_sorted(names)

    # Assert
    assert ordered == ["A", "z", "\U0001F30A", "Ｚ"]
    assert sorted(names) != ordered
    assert ordinal_key("a") < ordinal_key("b")


def test_columns_follow_ordinal_order_whatever_the_configuration_order() -> None:
    # Arrange
    names = ["FrequencyCurve", "ArealReduction", "StartingPool:" + "a" * 64 + "#1"]

    # Act
    forward = assign_epistemic_percentiles(names, 9, 31)
    backward = assign_epistemic_percentiles(names[::-1], 9, 31)

    # Assert
    assert forward.names == backward.names == tuple(ordinal_sorted(names))
    assert forward.values.tobytes() == backward.values.tobytes()
    for name in names:
        assert forward.column(name).tobytes() == backward.column(name).tobytes()


def test_latin_hypercube_is_numerics_at_the_epistemic_seed() -> None:
    # Arrange
    names = ["b", "a"]

    # Act
    drawn = assign_epistemic_percentiles(names, 12, 7)

    # Assert
    seed = derive_seed(7, "Epistemic")
    design = np.asarray(latin_hypercube(12, 2, seed=seed), dtype=np.float64)
    assert drawn.seeds == (seed,)
    assert drawn.values.tobytes() == clamp_percentiles(design).tobytes()
    # One stratum per row in every column.
    for j in range(2):
        np.testing.assert_array_equal(np.sort(np.floor(drawn.values[:, j] * 12)), np.arange(12))


def test_monte_carlo_draws_one_table_per_consumer() -> None:
    # Act
    drawn = assign_epistemic_percentiles(["y", "x"], 5, 99, "MonteCarlo")

    # Assert
    assert drawn.names == ("x", "y")
    for j, name in enumerate(drawn.names):
        seed = derive_seed(99, "Epistemic:" + name)
        assert drawn.seeds[j] == seed
        assert drawn.values[:, j].tobytes() == clamp_percentiles(MersenneTwister(seed).next_doubles(5)).tobytes()


def test_clamp_and_empty_design() -> None:
    # Act
    clamped = clamp_percentiles(np.array([0.0, 0.5, 1.0]))
    empty = assign_epistemic_percentiles([], 4, 1)

    # Assert
    assert clamped.tolist() == [PERCENTILE_CLAMP, 0.5, 1.0 - PERCENTILE_CLAMP]
    assert empty.values.shape == (4, 0) and empty.seeds == () and empty.count == 4
    assert not empty.values.flags.writeable


@pytest.mark.parametrize(("arguments", "error"), [
    ((["a"], 0, 1), ValueError),
    ((["a", "a"], 3, 1), ValueError),
    (([""], 3, 1), ValueError),
])
def test_bad_arguments_are_refused(arguments: tuple, error: type) -> None:
    with pytest.raises(error):
        assign_epistemic_percentiles(*arguments)
    with pytest.raises(ValueError):
        assign_epistemic_percentiles(["a"], 3, 1, "Sobol")
