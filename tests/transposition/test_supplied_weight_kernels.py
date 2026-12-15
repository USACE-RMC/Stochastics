"""External supplied-weight/climatology targets; see the predeclared protocol."""
from datetime import datetime
import json

import numpy as np
import pytest
import scipy
from scipy import integrate, interpolate, signal

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.enumeration import TranspositionEnumeration
from stochastics.transposition.kernels import ResponseKernels


@pytest.mark.parametrize("step_hours", [.5, 1., 2.])
@pytest.mark.parametrize("adjust", [False, True])
def test_supplied_nonuniform_weights_and_fixed_climate_against_scipy(step_hours, adjust, record_property):
    record_property("scipy", scipy.__version__)
    grid = Grid(0., 0., 1., 1., 4, 5, "planar")
    weights = np.array([[.5, 1.], [.25, .75]])
    factors = np.array([[1., 2.], [.5, 1.5]]) if adjust else np.ones((2, 2))
    climate = np.full(20, 7.)
    climate[[0, 1, 5, 6]] = factors.ravel()
    rates = np.arange(1, 61, dtype=np.float32).reshape(3, 4, 5)
    storm = CatalogStorm(rates*step_hours, 0, 0, step_hours, datetime(2000, 1, 1), 0, 0, 1., 40.)
    catalog = StormCatalog(grid, [storm], 40., 3*step_hours, step_hours,
                           climatology_adjustment=climate if adjust else None)
    basin = CellWeightMask(grid, [0, 1, 5, 6], weights.ravel(), 2.5)
    subbasins = [CellWeightMask(grid, [0, 1], [.5, 1.], 1.5),
                 CellWeightMask(grid, [5, 6], [.25, .75], 1.)]
    domain = CellWeightMask(grid, np.arange(20), np.ones(20), 20.)
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain), subbasins).prepare()
    placements = np.array([0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13])
    np.testing.assert_array_equal(kernels.valid_placements(0), placements)
    reference_kernel = weights*factors/2.5
    series = signal.correlate(rates.astype(float)*step_hours, reference_kernel[None],
                              mode="valid", method="direct").reshape(3, -1)
    whole = series.sum(axis=0)

    def check(name, actual, expected):
        record_property(name, json.dumps({"actual": np.asarray(actual).tolist(),
                                         "expected": np.asarray(expected).tolist()}, allow_nan=False))
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)

    record_property("input", json.dumps({"step_hours": step_hours, "weights": weights.tolist(),
                                         "fixed_factors": factors.tolist(), "adjust": adjust}))
    check("whole", kernels.enumerate_basin_average_depths(0), whole)
    check("indexed", kernels.basin_average_depths_at(0, placements, 1.), whole)
    for slot, placement in enumerate(placements):
        check(f"scalar_{slot}", kernels.basin_average_depth(0, int(placement), 1.), whole[slot])
        check(f"series_{slot}", kernels.basin_average_hyetograph(0, int(placement)), series[:, slot])
        buffer = np.full(5, np.nan)
        kernels.write_basin_average_hyetograph(0, int(placement), buffer)
        check(f"written_{slot}", buffer, np.r_[series[:, slot], 0., 0.])
        for sub in range(2):
            sub_kernel = np.zeros((2, 2))
            sub_kernel[sub] = weights[sub]*factors[sub]/weights[sub].sum()
            expected = signal.correlate(rates.astype(float)*step_hours, sub_kernel[None],
                                         mode="valid", method="direct").reshape(3, -1)[:, slot]*1.25
            check(f"sub_{slot}_{sub}", kernels.transposed_hyetograph(0, int(placement), sub, 1.25), expected)
            buffer = np.full(5, np.nan)
            kernels.write_transposed_hyetograph(0, int(placement), sub, 1.25, buffer, 1)
            check(f"sub_written_{slot}_{sub}", buffer, np.r_[0., expected, 0.])
    table = TranspositionDepthTable.create(kernels)
    check("table_whole", table.depths, whole)
    restored = TranspositionDepthTable.from_enumeration(kernels, TranspositionEnumeration.enumerate(kernels))
    check("table_from_enumeration", restored.depths, whole)
    expected_two = signal.correlate(rates.astype(float)*step_hours,
                                    np.broadcast_to(reference_kernel, (2, 2, 2)),
                                    mode="valid", method="direct").max(axis=0).ravel()
    check("peak_two", TranspositionDepthTable.create(kernels, 2*step_hours).depths, expected_two)
    fractional = []
    for values in series.T/step_hours:
        function = interpolate.interp1d(np.arange(4)*step_hours, np.r_[values, values[-1]], kind="previous")
        candidates = []
        for start in np.array([0., .5, 1., 1.5])*step_hours:
            stop = start+1.5*step_hours
            points = [x for x in [step_hours, 2*step_hours] if start < x < stop]
            value, error = integrate.quad(function, start, stop, points=points, epsabs=1e-12, epsrel=1e-12)
            assert error <= 2e-12*max(1., abs(value))
            candidates.append(value)
        fractional.append(max(candidates))
    check("peak_fractional", TranspositionDepthTable.create(kernels, 1.5*step_hours).depths, fractional)
