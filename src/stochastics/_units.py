"""Depth-unit labels shared by the precipitation-frequency and simulation facades.

Precipitation depths travel through the screening chain as inches or millimetres.
The published tables, the fitted and expected curves, and the basin each name their
units differently ("english", "in", "us", "metric", "mm", "si"); this module maps
every accepted label to one of two canonical tokens so a seam can compare them and
convert exactly (1 inch = 25.4 mm).
"""

from __future__ import annotations

from typing import Any

MILLIMETRES_PER_INCH = 25.4
"""Millimetres per inch (exact by the international inch definition)."""

_ALIASES = {
    "in": "in", "inch": "in", "inches": "in", "english": "in", "us": "in", "uscustomary": "in",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "metric": "mm", "si": "mm",
}


def normalize_depth_units(value: Any) -> str | None:
    """Map a depth-unit label to ``"in"``, ``"mm"``, or None.

    Parameters
    ----------
    value : str or None
        A label such as ``"english"``, ``"in"``, ``"us"``, ``"metric"``,
        ``"mm"``, or ``"si"`` (case and spaces ignored), or None.

    Returns
    -------
    str or None
        ``"in"`` or ``"mm"``; None when ``value`` is None.

    Raises
    ------
    ValueError
        If the label is not a recognized depth unit.
    """
    if value is None:
        return None
    key = str(value).strip().lower().replace(" ", "").replace("_", "")
    try:
        return _ALIASES[key]
    except KeyError as unknown:
        raise ValueError(f"Unknown depth units {value!r}; use inches ('in', 'english', 'us') "
                         "or millimetres ('mm', 'metric', 'si').") from unknown


def depth_conversion_factor(source: str | None, target: str | None) -> float:
    """Return the factor converting depths from ``source`` to ``target`` units.

    Parameters
    ----------
    source : str or None
        The canonical source units (``"in"`` or ``"mm"``), or None when unknown.
    target : str or None
        The canonical target units, or None when no conversion is requested.

    Returns
    -------
    float
        1 with no target or matching units, 25.4 for inches to millimetres, and
        1/25.4 for millimetres to inches.

    Raises
    ------
    ValueError
        If a target is named but the source units are unknown.
    """
    if target is None:
        return 1.0
    if source is None:
        raise ValueError("The frequency curve's depth units are unknown; state them (for example "
                         "curve_units='in') or pass a fitted or expected curve that carries 'units'.")
    if source == target:
        return 1.0
    return MILLIMETRES_PER_INCH if (source, target) == ("in", "mm") else 1.0 / MILLIMETRES_PER_INCH


def basin_depth_units(basin: Any) -> str:
    """Return the canonical depth units of a routing model's basin.

    Parameters
    ----------
    basin : object
        A routing model's basin.
        The basin; its ``UnitSystem`` selects inches (US customary) or millimetres.

    Returns
    -------
    str
        ``"mm"`` for a metric basin, otherwise ``"in"``.
    """
    return "mm" if str(basin.UnitSystem) == "Metric" else "in"
