"""The Specified-Hyetograph meteorologic model and the control window of a Mode 2 event run through HEC-HMS.

HEC-HMS writes its Specified Hyetograph method as ``Precipitation Method: Specified Average``, one ``Subbasin:`` block
per sub-basin naming its precipitation gage (``Gage:``); the fixture is the meteorologic model of the HEC-HMS 4.13
routing verification project (``HEC-HMS Models/HMS Verification/Routing_Verification``). A
Mode 2 event's hyetographs are gage series (``stochastics.exports.dss.write_gage_series``), and its control window
is the window the series covers.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from stochastics.exports.hms_met import (
    mode2_control_window,
    rewrite_subbasin_gages,
    write_specified_hyetograph_met,
)

FIXTURES = Path(__file__).parent / "fixtures" / "hms"
MET_413 = "source/hms413-routing-verification-Met_2.met"
MODIFIED = datetime(2026, 11, 25, 9, 30, 15)


def _text(relative: str) -> str:
    return (FIXTURES / relative).read_bytes().decode("utf-8")


def test_rewrite_subbasin_gages_changes_only_the_gage_lines() -> None:
    # Arrange
    source = _text(MET_413)

    # Act
    rewritten = rewrite_subbasin_gages(source, {"Subbasin-1": "EVENT000042 Subbasin-1"})

    # Assert: one line differs, CRLF kept, the evapotranspiration lines of the block untouched.
    before, after = source.split("\r\n"), rewritten.split("\r\n")
    changed = [(old, new) for old, new in zip(before, after, strict=True) if old != new]
    assert changed == [("     Gage: Gage 1", "     Gage: EVENT000042 Subbasin-1")]
    assert rewrite_subbasin_gages(source, {"Subbasin-1": "Gage 1"}) == source


def test_rewrite_subbasin_gages_refusals() -> None:
    source = _text(MET_413)
    with pytest.raises(ValueError, match="Nowhere"):
        rewrite_subbasin_gages(source, {"Subbasin-1": "g", "Nowhere": "g"})
    with pytest.raises(ValueError, match="line"):
        rewrite_subbasin_gages(source, {"Subbasin-1": "a\nb"})
    gridded = source.replace("Precipitation Method: Specified Average", "Precipitation Method: Gridded Precipitation")
    with pytest.raises(ValueError, match="Specified Average"):
        rewrite_subbasin_gages(gridded, {"Subbasin-1": "g"})
    two = source + "\r\nSubbasin: Subbasin-2\r\n     Gage: Gage 2\r\nEnd:\r\n"
    with pytest.raises(ValueError, match="Subbasin-2"):
        rewrite_subbasin_gages(two, {"Subbasin-1": "g"})
    assert "Gage: Gage 2" in rewrite_subbasin_gages(two, {"Subbasin-1": "g"}, require_all=False)


def test_written_met_is_read_back_by_the_rewriter() -> None:
    # Arrange / Act
    text = write_specified_hyetograph_met("Mode2 Event", {"Upper": "Upper gage", "Lower": "Lower gage"},
                                          modified=MODIFIED, basin_models=["Base"], unit_system="Metric")

    # Assert: the HEC-HMS 4.13 layout, CRLF, the sub-basins in the order given.
    lines = text.split("\r\n")
    assert lines[0] == "Meteorology: Mode2 Event"
    assert "     Precipitation Method: Specified Average" in lines
    assert "     Unit System: Metric" in lines and "     Use Basin Model: Base" in lines
    assert "Precip Method Parameters: Specified Average" in lines
    assert lines.index("Subbasin: Upper") < lines.index("Subbasin: Lower")
    assert "     Gage: Upper gage" in lines and "     Last Modified Date: 25 November 2026" in lines
    assert text.endswith("End:\r\n") and "\n" not in text.replace("\r\n", "")
    again = rewrite_subbasin_gages(text, {"Upper": "U2", "Lower": "L2"})
    assert "     Gage: U2" in again.split("\r\n") and "     Gage: L2" in again.split("\r\n")


def test_written_met_refusals() -> None:
    with pytest.raises(ValueError, match="sub-basin"):
        write_specified_hyetograph_met("m", {}, modified=MODIFIED)
    with pytest.raises(ValueError, match="line"):
        write_specified_hyetograph_met("m", {"a\nb": "g"}, modified=MODIFIED)
    with pytest.raises(ValueError, match="unit_system"):
        write_specified_hyetograph_met("m", {"a": "g"}, modified=MODIFIED, unit_system="Imperial")


def test_mode2_control_window_is_the_gage_series_window() -> None:
    # Arrange: 24 hourly PER-CUM values stamped at each hour's end, from midnight.
    start = datetime(2000, 1, 1)

    # Act / Assert
    assert mode2_control_window(start, 24) == (start, datetime(2000, 1, 2))
    assert mode2_control_window(start, 4, interval_hours=6) == (start, datetime(2000, 1, 2))
    with pytest.raises(ValueError):
        mode2_control_window(datetime(2000, 1, 1, 0, 30), 24)
    with pytest.raises(ValueError):
        mode2_control_window(start, 0)
    with pytest.raises(ValueError):
        mode2_control_window(start, 4, interval_hours=5)
