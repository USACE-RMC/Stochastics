"""Facades over the critical-duration and AEP-range rules.

The rules live in the kernels (``duration.estimate_critical_duration``, the
``CriticalDuration.Estimate`` counterpart, and ``fit.validate_aep_range``, the
``PrecipitationFrequency.ValidateAepRange`` counterpart); these functions only map arguments and
return plain dictionaries.
"""
from __future__ import annotations

from typing import Any, Sequence

from stochastics.frequency.duration import estimate_critical_duration
from stochastics.frequency.enums import UnitSystem
from stochastics.frequency.fit import validate_aep_range as _validate_aep_range

__all__ = ["critical_duration", "validate_aep_range"]

_LARGE_BASIN_AREA_MI2 = 100.0
_SQUARE_KM_PER_SQUARE_MILE = 2.589988110336


def critical_duration(area: float, unit_system: str, *, travel_hours: float | None = None,
                      subbasins: int = 1) -> dict[str, Any]:
    """Suggest the critical duration for a watershed.

    Parameters
    ----------
    area : float
        Drainage area: mi² for ``"us"``, km² for ``"si"``.
    unit_system : str
        ``"us"`` or ``"si"``.
    travel_hours : float, optional
        Longest travel time in hours. An uploaded boundary has none; below 100 mi² the
        rule then needs the caller to supply one or to choose a duration.
    subbasins : int, default 1
        Number of subbasins (the multi-subbasin floor applies above one).

    Returns
    -------
    dict
        ``duration_hours`` (float, or None when a travel time is required), ``rule``
        (``"large_basin_default"``, ``"travel_time"`` or ``"travel_time_required"``),
        ``required_hours`` and ``warnings``.

    Raises
    ------
    ValueError
        When ``unit_system`` is neither ``"us"`` nor ``"si"``, or the rule refuses its
        arguments (a negative or non-finite travel time, area or subbasin count).

    Examples
    --------
    >>> critical_duration(1102.19, "us")["duration_hours"]
    72.0
    """
    if unit_system not in ("us", "si"):
        raise ValueError(f"unit_system must be 'us' or 'si', not {unit_system!r}")
    area_mi2 = area if unit_system == "us" else area / _SQUARE_KM_PER_SQUARE_MILE
    if travel_hours is None and area_mi2 < _LARGE_BASIN_AREA_MI2:
        return {"duration_hours": None, "rule": "travel_time_required", "required_hours": None,
                "warnings": ["A watershed under 100 mi² needs a travel time to suggest a critical duration."]}
    result = estimate_critical_duration(float(travel_hours or 0.0), int(subbasins), drainage_area=float(area),
                                        unit_system=UnitSystem.US_CUSTOMARY if unit_system == "us" else UnitSystem.METRIC)
    rule = "large_basin_default" if result.large_basin_default_applied else "travel_time"
    return {"duration_hours": float(result.duration_hours), "rule": rule,
            "required_hours": float(result.required_hours), "warnings": [str(w) for w in result.warnings]}


def validate_aep_range(aeps: Sequence[float], *, required_frequent: float = 0.9,
                       required_rare: float = 1e-8) -> dict[str, Any]:
    """Check whether a table of AEPs spans the range a screening run samples.

    Parameters
    ----------
    aeps : sequence of float
        The table's annual exceedance probabilities.
    required_frequent : float, default 0.9
        The most frequent AEP the caller reads.
    required_rare : float, default 1e-8
        The rarest AEP the caller reads.

    Returns
    -------
    dict
        ``is_sufficient``, ``frequent_end_short``, ``rare_end_short``, ``covered_frequent``,
        ``covered_rare``, ``required_frequent``, ``required_rare`` and ``messages``.

    Raises
    ------
    ValueError
        When the AEPs or the required ends are refused by ``fit.validate_aep_range``.

    Examples
    --------
    >>> validate_aep_range([0.99, 0.5, 1e-8])["is_sufficient"]
    True
    """
    result = _validate_aep_range(aeps, float(required_frequent), float(required_rare))
    return {"is_sufficient": bool(result.is_sufficient), "frequent_end_short": bool(result.frequent_end_short),
            "rare_end_short": bool(result.rare_end_short), "covered_frequent": float(result.covered_frequent_aep),
            "covered_rare": float(result.covered_rare_aep), "required_frequent": float(result.required_frequent_aep),
            "required_rare": float(result.required_rare_aep), "messages": [str(m) for m in result.messages]}
