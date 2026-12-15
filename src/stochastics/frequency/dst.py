"""The dam screening tool's fixed Atlas 14 settings.

A dam screening tool (DST) request builds an Atlas 14 curve with no configuration exposed: the
caller names the boundary, the critical duration and the unit system, and ``dst_atlas14_curve``
applies ``DST_ATLAS14_PROFILE``. The profile keeps the package's Atlas 14 methods (the record length
solved against the published 90% interval at the 0.001 AEP, never below 50 years; the linked
asymptotic-normal parameter sampler with Latin hypercube draws; 10,000 realizations; seed 12345; a
90% interval; the 39-node output ladder from AEP 0.99 to 1E-8) and writes itself, with the settings
the curve actually used, into the record's ``dst_profile`` section.

The statement of work's default bootstrap table (its Table 9) lists 1,000 realizations, an effective
record length of 150 years, 100 output increments between AEP 0.9 and 1E-8, 5% and 95% limits and seed
12345. The profile keeps the methods above instead; the
``dst_profile`` section records each Table 9 value beside the value used so the departure is visible
in every record.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from stochastics.frequency.curves_model import Atlas14Curve
from stochastics.frequency.extraction import atlas14_curve

__all__ = ["DST_ATLAS14_PROFILE", "DST_PROFILE_NAME", "DST_PROFILE_VERSION", "SOW_TABLE9", "dst_atlas14_curve"]

DST_PROFILE_NAME = "dst-atlas14"
"""The profile's name, written into the record."""

DST_PROFILE_VERSION = "1.0"
"""The profile's version; a change of any setting changes it."""

DST_ATLAS14_PROFILE: dict[str, Any] = {
    "record_length": None,
    "anchor_aep": 0.001,
    "realizations": 10000,
    "seed": 12345,
    "confidence_interval_width": 0.9,
    "probability_ordinates": None,
    "huc2": None,
}
"""The ``atlas14_curve`` settings a DST request uses: ``None`` record length is the solve, ``None``
ordinates the 39-node ladder, ``None`` region the detected one. Read-only by convention; the facade
passes a copy."""

SOW_TABLE9: dict[str, Any] = {
    "distribution": "GEV",
    "realizations": 1000,
    "output_increments": 100,
    "upper_confidence_interval": 95,
    "lower_confidence_interval": 5,
    "minimum_output_aep": 1e-8,
    "maximum_output_aep": 0.9,
    "prng_seed": 12345,
    "effective_record_length": 150,
}
"""The statement of work's Table 9 defaults, recorded beside the settings used."""


def dst_atlas14_curve(boundary: Path | str | Sequence[tuple[np.ndarray, np.ndarray]], *, duration_hours: float,
                      unit_system: str = "us", cache_dir: Path | str | None = None, offline: bool = False,
                      transport: Callable[[str], bytes] | None = None,
                      progress: Callable[[str, int | None, int | None], None] | None = None,
                      cancel: Callable[[], bool] | None = None, name: str = "",
                      boundary_artifact: str = "boundary.geojson") -> Atlas14Curve:
    """Build an Atlas 14 curve at the dam screening tool's fixed settings.

    Parameters
    ----------
    boundary : path or sequence of (x, y) arrays
        The watershed boundary, as ``atlas14_curve`` takes it.
    duration_hours : float
        The critical duration; one of Atlas 14's durations.
    unit_system : str, default "us"
        ``"us"`` (inches) or ``"si"`` (millimetres).
    cache_dir : str or Path, optional
        The Atlas 14 cache directory.
    offline : bool, default False
        Read cached cells only.
    transport : callable, optional
        ``transport(url) -> bytes`` in place of the HTTPS fetcher (recorded replays).
    progress : callable, optional
        ``progress(stage, completed, total)``, as ``atlas14_curve`` reports it.
    cancel : callable, optional
        Polled between cells and estimate blocks; returning True cancels.
    name : str, default ""
        The curve's display name.
    boundary_artifact : str, default "boundary.geojson"
        How the record names the boundary file.

    Returns
    -------
    Atlas14Curve
        The curve of ``atlas14_curve`` at ``DST_ATLAS14_PROFILE``, whose record carries a
        ``dst_profile`` section: the profile's name and version, the settings requested, the settings the
        estimate used (``method``, ``draw_design``, ``realizations``, ``seed``, ``confidence_interval_width``,
        the record length and its mode) and the Table 9 comparison.

    Raises
    ------
    ValueError
        As ``atlas14_curve`` raises it (an unknown duration or unit system, no coverage, ...).
    OSError
        As ``atlas14_curve`` raises it (a transfer, offline miss or cache failure).

    Examples
    --------
    >>> curve = dst_atlas14_curve("watershed-boundary.geojson", duration_hours=72.0)  # doctest: +SKIP
    >>> curve.record["dst_profile"]["used"]["realizations"]  # doctest: +SKIP
    10000
    """
    settings = copy.deepcopy(DST_ATLAS14_PROFILE)
    curve = atlas14_curve(boundary, duration_hours=duration_hours, unit_system=unit_system, cache_dir=cache_dir,
                          offline=offline, transport=transport, progress=progress, cancel=cancel, name=name,
                          boundary_artifact=boundary_artifact, **settings)
    estimate, erl = curve.record["estimate"], curve.record["erl"]
    used = {"method": estimate["method"], "draw_design": estimate["draw_design"],
            "realizations": estimate["realizations"], "seed": estimate["seed"],
            "confidence_interval_width": estimate["confidence_interval_width"],
            "probability_ordinates": estimate["probability_ordinates"],
            "record_length_mode": erl["mode"], "record_length_years": erl["years"], "anchor_aep": erl["anchor_aep"],
            "distribution": "GEV", "fit": curve.record["fit"]["method"]}
    ladder = [float(a) for a in curve.curve.probability_ordinates]
    comparison = {
        "realizations": {"table9": SOW_TABLE9["realizations"], "used": used["realizations"]},
        "effective_record_length": {"table9": SOW_TABLE9["effective_record_length"],
                                    "used": used["record_length_years"], "mode": used["record_length_mode"]},
        "output_aeps": {"table9": {"count": SOW_TABLE9["output_increments"], "maximum": SOW_TABLE9["maximum_output_aep"],
                                   "minimum": SOW_TABLE9["minimum_output_aep"]},
                        "used": {"count": len(ladder), "maximum": max(ladder), "minimum": min(ladder)}},
        "confidence_limits": {"table9": [SOW_TABLE9["lower_confidence_interval"],
                                         SOW_TABLE9["upper_confidence_interval"]],
                              "used": [50.0 * (1.0 - used["confidence_interval_width"]),
                                       50.0 * (1.0 + used["confidence_interval_width"])]},
        "prng_seed": {"table9": SOW_TABLE9["prng_seed"], "used": used["seed"]},
        "distribution": {"table9": SOW_TABLE9["distribution"], "used": used["distribution"]},
    }
    curve.record["dst_profile"] = {"name": DST_PROFILE_NAME, "version": DST_PROFILE_VERSION,
                                   "requested": settings, "used": used, "table9_comparison": comparison}
    return curve
