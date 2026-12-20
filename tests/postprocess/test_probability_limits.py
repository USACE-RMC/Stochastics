"""Probability endpoints and scale-invariant weighting."""

import numpy as np
import pytest

from stochastics.postprocess import errors
from stochastics.postprocess.grids import aep_grid_driver
from stochastics.postprocess.measures import WaterYearCells, _invert_on_grid
from stochastics.sampling.cells import cell_diagnostics, estimate_cells
from stochastics.transposition.arrivals import BinomialArrivals, EmpiricalYearArrivals
from stochastics.uncertainty.uq import effective_sample_size, replicate_event_weights


def test_one_certain_arrival_has_identity_slope_at_one():
    assert BinomialArrivals(1., 1).aep_standard_error(1., .125) == .125


@pytest.mark.parametrize("counts", [[1, 1], [0, 2]])
def test_empirical_count_law_retains_small_probabilities(counts):
    law = EmpiricalYearArrivals(1., counts)
    assert law.annual_aep(1e-20) == pytest.approx(1e-20, abs=1e-34)


@pytest.mark.parametrize("low,nodes", [(1e-20, 7), (1e-17, 100), (1e-18, 400), (1e-300, 250)])
def test_extreme_aep_grid_has_positive_separated_interior_points(low, nodes):
    grid = aep_grid_driver(min_aep=low, nodes=nodes)
    assert (grid > 0).all() and (np.diff(grid) < 0).all()
    assert grid[0] == .99 and grid[-1] == low


def test_extreme_aep_inverse_resolves_and_flags_outside_support():
    levels, flags = _invert_on_grid(np.array([1., 2., 3.]), np.array([1e-8, 1e-18, 1e-20]),
                                    np.array([1e-18, 1e-19, 1e-21]))
    assert levels[0] == 2. and 2. < levels[1] < 3.
    assert np.isnan(levels[2]) and flags[2] == errors.FLAG_AT_CEILING


@pytest.mark.parametrize("scale", [1e-200, 1e200, 1e-310, 1e-160, 1e153, 1e160])
@pytest.mark.parametrize("path", ["uncertainty", "cells"])
def test_ess_uses_only_relative_weights(scale, path):
    w = np.array([scale, 2 * scale])
    if path == "cells":
        result = cell_diagnostics([0, 0], w)["ess"]
    else:
        result = effective_sample_size(w)
    np.testing.assert_allclose(result, 1.8)


def test_subnormal_weights_do_not_require_representable_reciprocals():
    result = estimate_cells([0, 0], [0., 1.], [.5], count_law="annual", weights=[1e-310, 2e-310])
    assert result.probability[0] == pytest.approx(2 / 3)


@pytest.mark.parametrize("scope", ["iid-event", "fixed-quota-event"])
def test_log_weights_have_independent_origins_by_cell(scope):
    args = WaterYearCells(count_law="annual").inputs(
        np.ones(4), [-800., -800., 0., 0.], [0] * 4, [0, 0, 1, 1], 2, weight_scope=scope)
    result = estimate_cells(values=[0., 1., 0., 1.], levels=[.5], count_law="annual", **args)
    assert result.probability[0] == pytest.approx(.5)


@pytest.mark.parametrize("changes", [
    {"storm_indices": [-1, 0, 1]}, {"storm_indices": [0, 2]}, {"storm_indices": [0., .5]},
    {"multiplicities": [[-1, 2]]}, {"multiplicities": [[.5, 1.5]]}, {"multiplicities": [[np.nan, 1]]},
    {"multiplicities": [[1, 2, 1]]}, {"multiplicities": [1, 1]},
    {"exposure_years": [-1., 1.]}, {"exposure_years": [0., 1.]}, {"exposure_years": [1., np.inf]},
    {"exposure_years": [1.]}, {"basin_hit_probability": 1.1}, {"basin_rate": np.inf},
    {"bin_indices": [0, 0], "stratum_masses": [1., -1.]},
    {"bin_indices": [0, 1], "stratum_of_storm": [1, 0]},
])
def test_invalid_bootstrap_inputs_cannot_create_spurious_storm_mass(changes):
    args = {"storm_indices": [0, 1], "multiplicities": [[1, 2]], "exposure_years": [1., 1.]}
    with pytest.raises(ValueError):
        replicate_event_weights(**(args | changes))


@pytest.mark.parametrize("changes", [
    {"multiplicities": [[-1, 3]]}, {"multiplicities": [[np.inf, 1]]},
    {"multiplicities": [[1, 2, 1]]}, {"exposure_years": [0., 1.]},
    {"bin_indices": [0., 0.5], "stratum_masses": [1.]},
    {"bin_indices": [0], "stratum_of_storm": [0, 0]},
])
def test_bad_bootstrap_data_is_rejected_before_arithmetic(changes):
    args = {"storm_indices": [0, 1], "multiplicities": [[1, 2]], "exposure_years": [1., 1.]}
    with np.errstate(all="raise"), pytest.raises(ValueError, match="multiplicities|exposure|bin_indices"):
        replicate_event_weights(**(args | changes))


@pytest.mark.parametrize("scale", [1e-160, 1e153, 1e160])
def test_equal_weights_have_the_sample_size_at_any_scale(scale):
    # The squares of these weights are subnormal, or the square of their sum overflows.
    assert effective_sample_size(np.full(100, scale)) == pytest.approx(100., rel=1e-12)
    assert cell_diagnostics(np.zeros(100, int), np.full(100, scale))["ess"][0] == pytest.approx(100., rel=1e-12)
    with np.errstate(over="ignore", invalid="ignore"):
        # Only the size is read: the variance of weights this large is not representable.
        result = estimate_cells(np.zeros(10, int), np.full(10, 2.), [1.], count_law="annual",
                                weights=np.full(10, scale), normalization="ordinary")
    assert result.ess_event[0] == pytest.approx(10., rel=1e-12)


def test_simulation_years_square_the_error_at_any_scale():
    from stochastics.postprocess.measures import simulation_effective_years

    # The squared errors are 1e-320 (subnormal), 1e-400 (below the smallest double) and 1e300.
    years = simulation_effective_years([1e-300, .5, .5], [1e-160, 1e-200, 1e150])
    np.testing.assert_allclose(years, [1e20, np.inf, 2.5e-301], rtol=1e-12)
