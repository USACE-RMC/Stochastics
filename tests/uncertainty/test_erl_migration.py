"""The ERL arithmetic moved to ``stochastics.uncertainty.erl`` reproduces the three studies' committed ``erl.csv`` bit for bit.

The fields are the studies' cached ``erl-field-<grid>.npz`` (the step's ``field`` phase), copied from the 2026 study runs. The
expected rows are the studies' committed ``erl.csv`` tables, as they stood
before the measure took the pooled-exceedance dispersion (``committed_row`` rebuilds the provisional step's row from the moved
functions, in its order of draws). ``erl_radial.csv`` is pinned on its finite radii: its whole-domain row was committed from an
older run that read the domain afresh.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stochastics.study.sst_steps import erl as step
from stochastics.study.sst_steps.common import num
from stochastics.study.sst_study import ErlMeasureSettings
from stochastics.uncertainty import erl as E

FIELDS = Path(__file__).parent / "fixtures" / "erl_fields"

COMMITTED = {
    "duwamish": ("aorc-mean", "45,137,0.459,0,0.000353,0,98,98,,57.7,98,94.9"),
    "kanawha": ("atlas14-100", "45,229,0.4671,0.000133,0.000365,0.363,65.9,96.3,168.9,52.9,96.3,87"),
    "trinity": ("atlas14-100", "45,1397,0.1764,0.000488,0.000468,1.042,70.7,255.1,88.2,56.1,255.1,75.8"),
}

RADIAL = {
    "kanawha": ["0,1,1,0,45,45", "20,5,0.9549,0.061,45.9,47.1", "50,21,0.8571,0.078,49.6,52.5", "100,74,0.6421,0.035,66.7,70.1",
                "200,185,0.4695,0.206,72.9,95.8", "300,221,0.4646,0.343,66.8,96.9", "400,229,0.4671,0.378,65.4,96.3",
                "600,229,0.4671,0.333,67,96.3", "800,229,0.4671,0.351,66.3,96.3", "1000,229,0.4671,0.335,66.9,96.3"],
    "trinity": ["0,1,1,0,45,45", "20,4,0.9664,0,46.6,46.6", "50,14,0.9153,0,49.2,49.2", "100,44,0.7967,0,56.5,56.5",
                "200,133,0.5736,0,78.4,78.4", "300,256,0.4106,0.143,85.6,109.6", "400,417,0.3436,1.392,57,131",
                "600,670,0.2893,0.969,64.4,155.5", "800,925,0.2378,1.083,65.7,189.2", "1000,1137,0.2051,1.161,66.5,219.4"],
}


def committed_row(values, rng) -> str:
    """The provisional step's erl.csv row (until 2026-11-17), through the moved functions in its order of draws."""
    whole = E.read(values, rng, 60, 150)
    low, high = E.interval(values, whole, rng, 120)
    trend = E.read(E.detrended(values), rng, 60, 150)
    y = values.shape[0]
    return ",".join([str(y), str(whole["sites"]), text(round(whole["rho"], 4)), text(round(whole["tau2"], 6)), text(round(whole["v"], 6)),
                     text(round(whole["h"], 3)), text(round(whole["erl"], 1)), text(round(whole["dependence"], 1)),
                     text(round(y + y / whole["h"], 1)) if whole["h"] > 0.0 else "", text(round(low, 1)), text(round(high, 1)),
                     text(round(trend["erl"], 1))])


def text(value: float) -> str:
    """The tables' number text (``common.num``)."""
    return num(float(value))


@pytest.mark.parametrize("study", sorted(COMMITTED))
def test_the_moved_arithmetic_reproduces_the_committed_table(study):
    # Arrange
    grid, expected = COMMITTED[study]
    with np.load(FIELDS / f"{study}-{grid}.npz") as data:
        maxima, rows, columns, years, cell_km = (data[key] for key in ("maxima", "rows", "columns", "years", "cell_km"))
    values = E.record_maxima(maxima, years, (1980, 2024))
    rng = np.random.default_rng(ErlMeasureSettings().seed)

    # Act
    row = committed_row(values, rng)

    # Assert
    assert row == expected
    if study in RADIAL:
        distance = np.hypot(rows, columns) * float(cell_km)
        radial = []
        for radius in step.RADII_KM[:-1]:
            measured = E.read(values[:, distance <= radius], rng, 60, 150)
            radial.append(",".join([text(radius), str(measured["sites"]), text(round(measured["rho"], 4)), text(round(measured["h"], 3)),
                                    text(round(measured["erl"], 1)), text(round(measured["dependence"], 1))]))
        assert radial == RADIAL[study]


def test_the_step_reexports_the_module():
    from stochastics.uncertainty import erl as module

    for name in ("read", "interval", "effective_years", "mean_correlation", "between_variance", "sampling_variance", "record_maxima"):
        assert getattr(step, name) is getattr(module, name)
