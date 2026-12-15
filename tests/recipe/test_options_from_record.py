"""``SstOptions.from_record``: the options a study's recipe record states, read back exactly.

The records are those the Trinity six-basin studies wrote in ``tables/recipe.json`` (SOP v1 and SOP v2, 2026-11).
"""

from __future__ import annotations

import pytest

from stochastics.recipe.options import SstOptions
from stochastics.study.sst import recipe_record

SOP_V1 = {"arrival": "poisson", "arrival_rate": 10.0, "critical_duration_hours": 72.0, "erl": "computed",
          "initial_conditions": "per-year", "normal_grid": "atlas14-100",
          "options": {"sampling": {"design": "monte-carlo", "rainfall": {"years": 2000}},
                      "temperature": {"pet": "none"}},
          "state_pool": "all-days", "storm_law": "exposure", "temperature": "none", "uncertainty": "storm-rate"}
SOP_V2 = {"arrival": "poisson", "arrival_rate": None, "critical_duration_hours": 72.0, "erl": "computed",
          "initial_conditions": "per-year", "normal_grid": "atlas14-100",
          "options": {"arrivals": {"rate": "counted"}, "sampling": {"design": "importance"}},
          "state_pool": "all-days", "storm_law": "seasonal", "temperature": "co-transposed", "uncertainty": "storm-rate"}


def test_the_sop_v1_record_reads_back():
    # Act
    options = SstOptions.from_record(SOP_V1)
    # Assert
    assert options.arrivals.rate == "fixed" and options.arrivals.fixed_rate == 10.0
    assert options.storm_sampling.law == "non-seasonal"
    assert (options.temperature.mode, options.temperature.pet) == ("none", "none")
    assert options.sampling.design == "monte-carlo" and options.sampling.rainfall.years == 2000
    assert options.initial_conditions.mode == "per-year"
    assert options.normal_grid.name == "atlas14-100"


def test_the_sop_v2_record_reads_back():
    # Act
    options = SstOptions.from_record(SOP_V2)
    # Assert
    assert options.arrivals.rate == "counted" and options.arrivals.fixed_rate is None
    assert options.storm_sampling.law == "seasonal"
    assert (options.temperature.mode, options.temperature.pet) == ("co-transposed", "hamon")
    assert options.sampling.design == "importance"


@pytest.mark.parametrize("record", [SOP_V1, SOP_V2])
def test_recording_the_read_options_gives_the_record_again(record):
    # Act
    options = SstOptions.from_record(record)
    # Assert
    expected = {**record, "storm_law": options.storm_sampling.flat_law}
    assert recipe_record(options) == expected


@pytest.mark.parametrize("record, message", [
    ([], "JSON object"),
    ({"options": {"nonsense": {}}}, "sections"),
    ({"options": []}, "sections"),
    ({"storm_law": "monthly"}, "storm"),
])
def test_a_malformed_record_is_refused(record, message):
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        SstOptions.from_record(record)
