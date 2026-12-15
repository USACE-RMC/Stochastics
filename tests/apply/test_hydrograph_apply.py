"""The hydrograph apply kernel: ``write_scaled_hydrograph`` and one materialized volume-frequency event."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.apply.hydrograph import write_scaled_hydrograph, write_volume_event
from stochastics.frequency.curve import FrequencyCurve
from stochastics.hydrograph_preparation import (
    FlowSeries,
    HydrographEntry,
    prepare_hydrograph_patterns,
    primary_source_units,
)
from pynumerics.distributions import Uniform
from stochastics.recipe import GridDeclaration
from stochastics.recipe.volume import generate_volume_frequency
from stochastics.sampling.stratify import MagnitudeStratification


def test_entire_pattern_scales_every_ordinate_and_leaves_the_tail():
    out = np.full(5, -1.0)
    write_scaled_hydrograph(np.array([1.0, 2.0, 3.0]), 0.5, out)
    assert out.tolist() == [0.5, 1.0, 1.5, -1.0, -1.0]


def test_peak_window_scales_only_the_window():
    out = np.zeros(4)
    write_scaled_hydrograph(np.array([1.0, 4.0, 2.0, 1.0]), 3.0, out, scaling_mode="peak_duration_window",
                            peak_start_step=1, critical_window_steps=2)
    assert out.tolist() == [1.0, 12.0, 6.0, 1.0]


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"factor": -1.0}, ValueError), ({"factor": float("nan")}, ValueError),
    ({"destination": np.zeros(2)}, ValueError), ({"destination": np.zeros(4, dtype=np.float32)}, TypeError),
    ({"scaling_mode": "window"}, ValueError),
    ({"scaling_mode": "peak_duration_window", "peak_start_step": 3, "critical_window_steps": 2}, ValueError),
])
def test_kernel_refusals(kwargs, error):
    arguments = {"ordinates": np.ones(4), "factor": 1.0, "destination": np.zeros(4)}
    arguments.update(kwargs)
    with pytest.raises(error):
        write_scaled_hydrograph(**arguments)


def _recipe_and_patterns(scaling_mode: str):
    """A two-bin recipe over one hydrograph whose first bin is skipped."""
    grid = GridDeclaration(1.0, 4, 2.0)
    entry = HydrographEntry("pulse", series=FlowSeries.regular(0, 1.0, [1.0, 2.0, 4.0, 1.0]))
    patterns = prepare_hydrograph_patterns([entry], time_step_hours=1.0, window_steps=4,
                                           critical_duration_hours=2.0).to_prepared(grid, primary_source_units("In"))
    recipe = generate_volume_frequency(
        curve=FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "AverageFlow", "USCustomary", 2.0),
        magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint", .5), grid=grid,
        patterns=patterns.summary, units=patterns.units, events_per_bin=2, master_seed=5,
        seasonality=[1] * 12, scaling_mode=scaling_mode)
    return recipe, patterns


@pytest.mark.parametrize("mode", ["entire_pattern", "peak_duration_window"])
def test_volume_event_materializes_the_scaled_hydrograph(mode):
    recipe, patterns = _recipe_and_patterns(mode)
    events = recipe.events()
    out = np.zeros(4)
    write_volume_event(recipe, 3, patterns, out)
    factor = events["scale_factor"][3]
    expected = np.array([1.0, 2.0, 4.0, 1.0]) * factor
    if mode == "peak_duration_window":
        expected[[0, 3]] = [1.0, 1.0]
    np.testing.assert_array_equal(out, expected)
    # The written peak-window mean flow is the target.
    assert out[1:3].sum() / 2 == pytest.approx(events["target"][3])
    with pytest.raises(ValueError, match="routed"):
        write_volume_event(recipe, 0, patterns, out)
    with pytest.raises(ValueError, match="outside"):
        write_volume_event(recipe, 9, patterns, out)
    with pytest.raises(TypeError):
        write_volume_event(recipe, 3, patterns, np.zeros(3))
