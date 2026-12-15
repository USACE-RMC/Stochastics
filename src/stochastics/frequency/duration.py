"""The screening critical-duration rule (the ``CriticalDuration``).

The required duration is ``multiplier x longest travel time`` (default 1.2); the critical duration
is the shortest screening option (6, 12, 24, 48, 72 or 96 hours) at or above it within a relative
1e-12, capped at 96 hours with a warning, floored at 24 hours for a basin of more than one
subbasin. With a drainage area, a basin at or above the small-basin threshold (100 mi², or its
km² equivalent) takes the large-basin default of 72 hours when the rule selects less.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from stochastics._dotnet import format_g17
from stochastics.frequency._common import (
    argument_error,
    require_finite_non_negative,
    require_finite_positive,
)
from stochastics.frequency.enums import UnitSystem

__all__ = [
    "DURATION_OPTIONS_HOURS",
    "LARGE_BASIN_DEFAULT_HOURS",
    "SMALL_BASIN_THRESHOLD_AREA_SI",
    "SMALL_BASIN_THRESHOLD_AREA_US",
    "CriticalDurationResult",
    "estimate_critical_duration",
]

DURATION_OPTIONS_HOURS = (6.0, 12.0, 24.0, 48.0, 72.0, 96.0)
"""The screening duration options in hours (``DurationOptionsHours``)."""

LARGE_BASIN_DEFAULT_HOURS = 72.0
"""The critical duration of a basin at or above the small-basin threshold (``LargeBasinDefaultHours``)."""

SMALL_BASIN_THRESHOLD_AREA_US = 100.0
"""The small-basin threshold in square miles (``SmallBasinThresholdAreaUS``)."""

SMALL_BASIN_THRESHOLD_AREA_SI = SMALL_BASIN_THRESHOLD_AREA_US * 2.589988110336
"""The small-basin threshold in square kilometres (``SmallBasinThresholdAreaSI``)."""

_MULTI_SUB_BASIN_FLOOR_HOURS = 24.0
_BOUNDARY_TOLERANCE = 1e-12


@dataclass(frozen=True)
class CriticalDurationResult:
    """The critical-duration verdict (``CriticalDurationResult``).

    Parameters
    ----------
    duration_hours : float
        The critical duration in hours.
    required_hours : float
        ``travel_time_multiplier x longest_travel_time_hours``.
    longest_travel_time_hours : float
        The longest travel time supplied.
    travel_time_multiplier : float
        The multiplier supplied.
    sub_basin_count : int
        The number of subbasins.
    floored_at_multi_sub_basin_minimum : bool
        Whether the 24-hour multi-subbasin floor applied.
    capped_at_maximum : bool
        Whether the requirement exceeded the longest option (capped at 96 hours).
    warnings : tuple of str
        The warnings.
    drainage_area : float, optional
        The drainage area supplied (NaN for the travel-time rule alone).
    small_basin_threshold_area : float, optional
        The threshold applied (NaN for the travel-time rule alone).
    large_basin_default_applied : bool, optional
        Whether the large-basin default replaced the rule's duration.
    """

    duration_hours: float
    required_hours: float
    longest_travel_time_hours: float
    travel_time_multiplier: float
    sub_basin_count: int
    floored_at_multi_sub_basin_minimum: bool
    capped_at_maximum: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)
    drainage_area: float = math.nan
    small_basin_threshold_area: float = math.nan
    large_basin_default_applied: bool = False

    def __post_init__(self) -> None:
        """Copy the warnings into a tuple."""
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))

    def to_dict(self) -> dict[str, Any]:
        """Return the verdict as a JSON-ready dictionary (NaN as None).

        Returns
        -------
        dict
            The fields by name.
        """
        def number(value: float) -> float | None:
            return None if math.isnan(value) else value

        return {"duration_hours": self.duration_hours, "required_hours": self.required_hours,
                "longest_travel_time_hours": self.longest_travel_time_hours,
                "travel_time_multiplier": self.travel_time_multiplier, "sub_basin_count": self.sub_basin_count,
                "floored_at_multi_sub_basin_minimum": self.floored_at_multi_sub_basin_minimum,
                "capped_at_maximum": self.capped_at_maximum, "warnings": list(self.warnings),
                "drainage_area": number(self.drainage_area),
                "small_basin_threshold_area": number(self.small_basin_threshold_area),
                "large_basin_default_applied": self.large_basin_default_applied}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> CriticalDurationResult:
        """Rebuild a verdict from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        CriticalDurationResult
            The verdict.
        """
        def number(value: Any) -> float:
            return math.nan if value is None else float(value)

        return cls(float(values["duration_hours"]), float(values["required_hours"]),
                   float(values["longest_travel_time_hours"]), float(values["travel_time_multiplier"]),
                   int(values["sub_basin_count"]), bool(values["floored_at_multi_sub_basin_minimum"]),
                   bool(values["capped_at_maximum"]), tuple(values.get("warnings", ())),
                   number(values.get("drainage_area")), number(values.get("small_basin_threshold_area")),
                   bool(values.get("large_basin_default_applied", False)))


def _travel_time_rule(longest_travel_time_hours: float, sub_basin_count: int,
                      travel_time_multiplier: float) -> CriticalDurationResult:
    """Apply the travel-time rule (``CriticalDuration.Estimate(travel, subbasins, multiplier)``)."""
    travel = require_finite_non_negative(longest_travel_time_hours, "longest_travel_time_hours")
    if int(sub_basin_count) < 1:
        raise argument_error("At least one subbasin is required.", "sub_basin_count")
    multiplier = require_finite_positive(travel_time_multiplier, "travel_time_multiplier")
    required = multiplier * travel
    selected = math.nan
    for option in DURATION_OPTIONS_HOURS:
        if option >= required * (1.0 - _BOUNDARY_TOLERANCE):
            selected = option
            break
    warnings = []
    capped = math.isnan(selected)
    if capped:
        selected = DURATION_OPTIONS_HOURS[-1]
        warnings.append("Warning: The required duration " + format_g17(required) + " h exceeds the longest screening "
                        "option; the critical duration caps at " + format_g17(selected) + " h.")
    floored = False
    if int(sub_basin_count) > 1 and selected < _MULTI_SUB_BASIN_FLOOR_HOURS:
        selected = _MULTI_SUB_BASIN_FLOOR_HOURS
        floored = True
    return CriticalDurationResult(selected, required, travel, multiplier, int(sub_basin_count), floored, capped,
                                  tuple(warnings))


def estimate_critical_duration(longest_travel_time_hours: float, sub_basin_count: int = 1,
                               travel_time_multiplier: float = 1.2, *, drainage_area: float | None = None,
                               unit_system: UnitSystem | str = UnitSystem.US_CUSTOMARY,
                               small_basin_threshold_area: float | None = None) -> CriticalDurationResult:
    """Estimate the screening critical duration (``CriticalDuration.Estimate``).

    Parameters
    ----------
    longest_travel_time_hours : float
        The longest travel time in hours (non-negative and finite).
    sub_basin_count : int, optional
        The number of subbasins (at least one; above one the 24-hour floor applies).
    travel_time_multiplier : float, optional
        The multiplier on the travel time (positive and finite; default 1.2).
    drainage_area : float, optional
        The drainage area (mi² for US customary, km² for metric); when given, the large-basin
        default applies at or above the threshold.
    unit_system : UnitSystem or str, optional
        The unit system of the area and threshold (default US customary).
    small_basin_threshold_area : float, optional
        The threshold area; None (or NaN) takes 100 mi² or its km² equivalent.

    Returns
    -------
    CriticalDurationResult
        The duration, the requirement, the flags and the warnings.

    Raises
    ------
    ValueError
        If the travel time is negative or not finite, the subbasin count is below one, the
        multiplier is not positive and finite, or a supplied area or threshold is not positive and
        finite.

    Examples
    --------
    >>> from stochastics.frequency.duration import estimate_critical_duration
    >>> estimate_critical_duration(17.94, drainage_area=1102.19).duration_hours
    72.0
    >>> estimate_critical_duration(4.0).duration_hours
    6.0
    """
    if drainage_area is None:
        return _travel_time_rule(longest_travel_time_hours, sub_basin_count, travel_time_multiplier)
    area = require_finite_positive(drainage_area, "drainage_area")
    threshold = math.nan if small_basin_threshold_area is None else float(small_basin_threshold_area)
    if math.isnan(threshold):
        threshold = (SMALL_BASIN_THRESHOLD_AREA_US if UnitSystem(unit_system) is UnitSystem.US_CUSTOMARY
                     else SMALL_BASIN_THRESHOLD_AREA_SI)
    require_finite_positive(threshold, "small_basin_threshold_area")
    rule = _travel_time_rule(longest_travel_time_hours, sub_basin_count, travel_time_multiplier)
    large_basin_default = area >= threshold and rule.duration_hours < LARGE_BASIN_DEFAULT_HOURS
    return CriticalDurationResult(LARGE_BASIN_DEFAULT_HOURS if large_basin_default else rule.duration_hours,
                                  rule.required_hours, rule.longest_travel_time_hours, rule.travel_time_multiplier,
                                  rule.sub_basin_count,
                                  not large_basin_default and rule.floored_at_multi_sub_basin_minimum,
                                  rule.capped_at_maximum, rule.warnings, area, threshold, large_basin_default)
