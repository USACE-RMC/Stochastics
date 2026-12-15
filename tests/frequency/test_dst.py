"""``frequency.dst``: the dam screening tool's fixed Atlas 14 settings, on the recorded Blakely fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stochastics.frequency.dst import (
    DST_ATLAS14_PROFILE,
    DST_PROFILE_NAME,
    DST_PROFILE_VERSION,
    SOW_TABLE9,
    dst_atlas14_curve,
)

ASSETS = Path(__file__).resolve().parent / "assets"
BLAKELY = ASSETS / "blakely-watershed-boundary.geojson"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "atlas14" / "blakely"


@pytest.fixture(scope="module")
def dst_curve():
    """The Blakely 72-hour curve through the DST facade, offline."""
    return dst_atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True)


def test_the_profile_is_the_package_default_curve_bit_for_bit(dst_curve, blakely_curve) -> None:
    # Arrange
    ours, reference = dst_curve.curve, blakely_curve.curve

    # Act
    without_profile = {key: value for key, value in dst_curve.record.items() if key != "dst_profile"}

    # Assert: the profile adds a section and changes no value.
    assert np.array_equal(ours.results.mean_curve, reference.results.mean_curve)
    assert np.array_equal(ours.results.confidence_intervals, reference.results.confidence_intervals)
    assert json.dumps(without_profile, sort_keys=True) == json.dumps(blakely_curve.record, sort_keys=True)


def test_the_record_carries_the_profile_and_the_settings_used(dst_curve) -> None:
    # Arrange
    profile = dst_curve.record["dst_profile"]

    # Act
    used = profile["used"]

    # Assert
    assert (profile["name"], profile["version"]) == (DST_PROFILE_NAME, DST_PROFILE_VERSION)
    assert profile["requested"] == DST_ATLAS14_PROFILE
    assert used["realizations"] == 10000 and used["seed"] == 12345 and used["confidence_interval_width"] == 0.9
    assert used["record_length_mode"] == "solved" and used["record_length_years"] >= 50.0
    assert used["anchor_aep"] == 0.001 and used["distribution"] == "GEV"
    assert used["method"] == dst_curve.curve.method.value and used["draw_design"] == dst_curve.curve.draw_design.value
    json.dumps(dst_curve.record, allow_nan=False)


def test_the_record_compares_every_table9_setting(dst_curve) -> None:
    # Arrange
    comparison = dst_curve.record["dst_profile"]["table9_comparison"]

    # Act / Assert
    assert comparison["realizations"] == {"table9": SOW_TABLE9["realizations"], "used": 10000}
    assert comparison["effective_record_length"]["table9"] == 150
    assert comparison["confidence_limits"]["table9"] == [5, 95]
    assert comparison["confidence_limits"]["used"] == pytest.approx([5.0, 95.0])
    assert comparison["output_aeps"]["used"] == {"count": 39, "maximum": 0.99, "minimum": pytest.approx(1e-8)}
    assert comparison["prng_seed"] == {"table9": 12345, "used": 12345}


def test_the_profile_exposes_no_configuration() -> None:
    # Arrange / Act / Assert: the facade takes no sampler setting.
    with pytest.raises(TypeError):
        dst_atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True, realizations=1000)
