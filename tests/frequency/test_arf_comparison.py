"""Consistency tests over the committed published-vs-empirical ARF comparison."""

from __future__ import annotations

import math
import pathlib

import pytest

ASSETS = pathlib.Path(__file__).resolve().parent / "assets"
COMMITTED = ASSETS / "arf_comparison.csv"

EXPECTED_BASINS = {"blakely": 8, "grapevine": 12, "trinity_above_dallas": 12}


def read_rows() -> list[dict[str, str]]:
    """Read the committed comparison rows."""
    lines = [line for line in COMMITTED.read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    header = lines[0].split(",")
    return [dict(zip(header, line.split(","))) for line in lines[1:]]


def test_committed_rows_are_internally_consistent():
    """Every basin carries its region, plausible areas, and in-range factors."""
    rows = read_rows()
    assert {row["basin"] for row in rows} == set(EXPECTED_BASINS)
    for row in rows:
        assert int(row["huc2_region"]) == EXPECTED_BASINS[row["basin"]]
        area = float(row["area_mi2"])
        assert 600.0 < area < 7000.0
        if row["arf_published"]:
            value = float(row["arf_published"])
            assert 0.0 < value <= 1.0, f"published {value} out of range in {row}"
        if row["arf_empirical"]:
            value = float(row["arf_empirical"])
            # the empirical method reports same-probability ratios unclipped; a
            # short-return-period ratio can honestly sit just above one
            assert row["empirical_status"] in ("ok", "above_one")
            if row["empirical_status"] == "ok":
                assert 0.0 < value <= 1.0, f"empirical {value} out of range in {row}"
            else:
                assert 1.0 < value < 1.1, f"above_one row {value} implausible in {row}"
    # the 100-yr published rows exist for every duration and basin
    published_100 = [row for row in rows if row["return_period"] == "100yr" and row["arf_published"]]
    assert len(published_100) == 3 * 3
    # the empirical method has no 100-yr counterpart (T is capped by the record)
    assert all(not row["arf_empirical"] for row in published_100)


def test_published_rows_reproduce_the_table_rule():
    """The committed published factors equal the NUREG/CR-7271 interpolation (the ArealReduction implementation)."""
    from stochastics.frequency.arf_table import estimate_factor
    from stochastics.frequency.enums import Huc2Region, UnitSystem

    regions = {8: Huc2Region.LOWER_MISSISSIPPI, 12: Huc2Region.TEXAS_GULF}
    checked = 0
    for row in read_rows():
        if row["return_period"] != "100yr" or not row["arf_published"]:
            continue
        factor, _ = estimate_factor(float(row["area_mi2"]), float(row["duration_hours"]),
                                    regions[int(row["huc2_region"])], UnitSystem.US_CUSTOMARY)
        assert factor == pytest.approx(float(row["arf_published"]), abs=1e-12)
        checked += 1
    assert checked == 9


def test_ten_year_agreement_band_documented():
    """The one directly comparable slice (24 h, T = 10) agrees within the
    documented lineage band: statistical fixed-area daily fits versus
    basin-specific sliding hourly ratios (the measured differences are recorded
    with the comparison data; the band is pinned generously)."""
    rows = read_rows()
    compared = 0
    for row in rows:
        if row["return_period"] == "10yr" and row["duration_hours"] == "24" \
                and row["arf_empirical"] and row["arf_published"]:
            empirical = float(row["arf_empirical"])
            published = float(row["arf_published"])
            assert math.isfinite(empirical) and math.isfinite(published)
            assert abs(empirical - published) < 0.20, (
                f"{row['basin']}: 24 h T=10 empirical {empirical:.3f} vs published {published:.3f}")
            compared += 1
    assert compared == 3
