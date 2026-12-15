"""The AORC record's ARF against the NUREG/CR-7271 table the screening analysis reduces with: information for the report, never graded."""

from __future__ import annotations

import pytest

from stochastics.frequency.arf_table import _factor_at_area, areal_reduction_table
from stochastics.frequency.huc2 import region_for_code
from stochastics.study.sst_steps import atlas14 as A

FITS = {0.5: (0.06, 20.0, 0.0), 0.2: (0.07, 20.0, 0.0), 0.1: (0.08, 20.0, 0.0)}
AREAS = {"BA": 1000.0, "G1": 300.0, "SB01": 5.0}


def _nureg(family: str, code: str, area: float) -> float:
    return _factor_at_area(areal_reduction_table().table(family)[int(code) - 1], area)


def test_a_three_day_study_reads_the_three_day_100_year_family_at_every_scale_above_10_square_miles():
    # Act
    rows, reason = A.nureg_comparison(FITS, AREAS, 72.0, region_for_code("12"))

    # Assert
    assert reason == ""
    assert [(r["scale"], r["family"], r["aep"]) for r in rows] == [("BA", "hundred_year_three_day", 0.01), ("G1", "hundred_year_three_day", 0.01)]
    basin = rows[0]
    assert basin["nureg_arf"] == pytest.approx(_nureg("hundred_year_three_day", "12", 1000.0))
    assert basin["aorc_arf"] == pytest.approx(A.factor_at(FITS, 1000.0, 0.01))
    assert basin["difference"] == pytest.approx(basin["aorc_arf"] - basin["nureg_arf"])
    assert basin["region"] == "12" and basin["duration_hours"] == 72.0 and basin["area_mi2"] == 1000.0


def test_a_one_day_study_reads_the_10_and_100_year_one_day_families():
    # Act
    rows, _ = A.nureg_comparison(FITS, {"BA": 1000.0}, 24.0, region_for_code("05"))

    # Assert
    assert [(r["family"], r["aep"]) for r in rows] == [("ten_year_one_day", 0.1), ("hundred_year_one_day", 0.01)]
    assert rows[0]["aorc_arf"] == pytest.approx(A.factor_at(FITS, 1000.0, 0.1))


@pytest.mark.parametrize(("hours", "region", "says"), [
    (6.0, region_for_code("12"), "no published family"),
    (72.0, None, "outside HUC-2 regions 01–18"),
])
def test_without_a_family_or_a_region_the_comparison_is_not_made_and_says_why(hours, region, says):
    # Act
    rows, reason = A.nureg_comparison(FITS, AREAS, hours, region)

    # Assert
    assert rows == [] and says in reason


def test_with_no_scale_above_the_point_anchor_the_comparison_is_not_made():
    # Act
    rows, reason = A.nureg_comparison(FITS, {"SB01": 5.0}, 72.0, region_for_code("12"))

    # Assert
    assert rows == [] and "10 mi²" in reason
