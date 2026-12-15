"""The checks of the POT Storm Catalog Report: a rule per diagnostic, thresholds as settings, and a fix for every flag.

Each rule reads one metric of ``pot_catalog.metrics``. The two catalogs the report compares (the top-10 domain catalog and the storm-group
catalog that carries classic POT) are graded by the same six rules each. ``checks.evaluate`` grades them; the fixes name what to change in the
recipe or the study. The module reads no data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from stochastics.study.report.checks import FAIL, NOT_AVAILABLE, PASS, WARN, Check, Rule, evaluate, summary, verdict

__all__ = ["ARMS", "FAIL", "NOT_AVAILABLE", "PASS", "RULES", "WARN", "Check", "CheckSettings", "checks", "summary", "verdict"]

ARMS = (("top", "Top 10 a year"), ("groups", "Storm groups, 10 a year"))
"""The two catalogs graded: the key of their metrics and their name on the page."""


@dataclass(frozen=True)
class CheckSettings:
    """The (warn, fail) limits of every check. Override with ``checks.load_settings``.

    Each field is a ``(warn, fail)`` pair in the unit of its rule's metric (``RULES``); the ``top_*`` and ``groups_*`` pairs grade the
    two candidate catalogs, the deepest storms a year and storm groups.

    Parameters
    ----------
    record_days : tuple of float, optional
        Days on which the hourly record and the daily totals differ. Default (0.5, 0.5).
    t00_gap_in : tuple of float, optional
        The largest gap between hourly depths summed at midnight and the daily cube, inches. Default (1e-4, 1e-3).
    separation_move : tuple of float, optional
        How far the 2-year depth of classic POT moves from a 3-day to a 4-day separation, %. Default (1, 2).
    dispersion_reject : tuple of float, optional
        The share of sampled placements that reject Poisson annual counts. Default (0.10, 0.20).
    arrival_reject : tuple of float, optional
        The share of sampled placements whose arrivals cluster. Default (0.05, 0.10).
    pot_above_record : tuple of float, optional
        Classic POT against the basin's record at 2 years, %. Default (5, 10).
    top_shape : tuple of float, optional
        The deepest-storms catalog's shape against classic POT, %. Default (1, 2).
    top_subbasins : tuple of float, optional
        Its sub-basin depths against classic POT, %. Default (2, 4).
    top_inside : tuple of float, optional
        Of the four record return periods, how many its calibrated curve keeps inside the record's band; low is bad. Default (4, 3).
    top_calibration : tuple of float, optional
        The size of its calibration, the calibrated rate against the counted one. Default (0.15, 0.35).
    top_storage : tuple of float, optional
        Its compressed size, GB. Default (5, 50).
    top_ladder : tuple of float, optional
        How far down its GPA ladder holds, placed basin pairs a year (``sst_steps.pot_ladder``); low is bad. Default (3, 1.6): pass at 3 or
        more, fail below 1.6, the AEP 0.8 completeness bound ``lambda S(u) = -ln 0.2``, predeclared.
    groups_shape, groups_subbasins, groups_inside, groups_calibration, groups_storage, groups_ladder : tuple of float, optional
        The same six limits for the storm-groups catalog, with the same defaults.
    """

    record_days: tuple[float, float] = (0.5, 0.5)
    t00_gap_in: tuple[float, float] = (1e-4, 1e-3)
    separation_move: tuple[float, float] = (1.0, 2.0)
    dispersion_reject: tuple[float, float] = (0.10, 0.20)
    arrival_reject: tuple[float, float] = (0.05, 0.10)
    pot_above_record: tuple[float, float] = (5.0, 10.0)
    top_shape: tuple[float, float] = (1.0, 2.0)
    top_subbasins: tuple[float, float] = (2.0, 4.0)
    top_inside: tuple[float, float] = (4.0, 3.0)
    top_calibration: tuple[float, float] = (0.15, 0.35)
    top_storage: tuple[float, float] = (5.0, 50.0)
    top_ladder: tuple[float, float] = (3.0, 1.6)
    groups_shape: tuple[float, float] = (1.0, 2.0)
    groups_subbasins: tuple[float, float] = (2.0, 4.0)
    groups_inside: tuple[float, float] = (4.0, 3.0)
    groups_calibration: tuple[float, float] = (0.15, 0.35)
    groups_storage: tuple[float, float] = (5.0, 50.0)
    groups_ladder: tuple[float, float] = (3.0, 1.6)


def _arm_rules(key: str, name: str) -> list[Rule]:
    return [
        Rule(f"{key}_shape", "arms", f"{name}: shape against classic POT", f"{key}_shape", "{:.2f} %",
             "Both curves are calibrated to the same anchors; a gap is the catalog's shape, where it loses or doubles storms against POT at every placement.",
             lambda study: "Read the candidate table: if the gap sits at the frequent end, keep more storms a year; if it is the domain block, use storm groups."),
        Rule(f"{key}_subbasins", "subbasins", f"{name}: sub-basins against classic POT", f"{key}_subbasins", "{:.2f} %",
             "A sub-basin receives storms ranked on the basin; a gap means the catalog's ranking misses what small areas see.",
             lambda study: "Keep more storms a year (20 or 30) so the reach covers the sub-basins' frequent end, or use storm groups."),
        Rule(f"{key}_inside", "rate", f"{name}: inside the observed record", f"{key}_inside", "{:.0f} of 4",
             "The calibrated curve leaves the 90 % band of the basin's own annual maxima at T = 2, 5, 10 or 25, so one rate cannot match the record's shape.",
             lambda study: "Check the normal grid (normalization is the shape knob, the rate only shifts the curve) and the domain's homogeneity before the rate.",
             low_is_bad=True),
        Rule(f"{key}_calibration", "rate", f"{name}: size of the calibration", f"{key}_calibration", "{:.2f}",
             "The calibrated rate is far from the counted one: the basin sees a different number of storms than the domain's average placement.",
             lambda study: "Treat the factor as the basin-against-domain ratio, report it with its record uncertainty, and test a smaller or better-normalized domain."),
        Rule(f"{key}_storage", "storage", f"{name}: compressed size", f"{key}_storage", "{:.2f} GB",
             "The catalog is large even compressed.", lambda study: "Store storms as offsets into the hourly record instead of as separate blocks."),
        Rule(f"{key}_ladder", "completeness", f"{name}: GPA ladder holds down to", f"{key}_ladder", "{:.1f} pairs a year",
             "Below this many placed basin pairs a year the catalog's GPA shape moves by more than 0.05 or its GEV leaves the exact curve by more "
             "than 5 %: the catalog stops being complete there, and annual maxima are GEV only where it is complete to AEP 0.8 (1.6 pairs a year).",
             lambda study: "Keep storms down to the depth where the basin sees about 3 placed pairs a year (more storms a year, or a lower selection "
                           "line), and set a parametric threshold only inside the range where the ladder holds.",
             low_is_bad=True),
    ]


RULES = [
    Rule("record_days", "record", "Hourly record against the daily totals", "record_days", "{:.0f} days differ",
         "The hourly record and the daily totals disagree, so one of them did not read the store as the other did.",
         lambda study: "Rebuild the record with hour_pass.run and the daily totals with day_cube.run from the same cache and sampling map."),
    Rule("t00_gap", "record", "Hourly depths at midnight against the daily cube", "t00_gap_in", "{:.1e} in",
         "Hourly depths summed at T00 do not equal the daily cube, so the transform or the placements differ.",
         lambda study: "Check that every placement keeps the mask inside the grid (the hourly transform does not pad)."),
    Rule("separation_move", "pot", "Separation, 3 days against 4", "separation_move", "{:.2f} %",
         "The 2-year depth of classic POT moves with the separation, so events at 3 days still share storms.",
         lambda study: "Use the longer separation, or test 5 days."),
    Rule("dispersion_reject", "pot", "Poisson counts at the sampled placements", "dispersion_reject", "{:.1%}",
         "More sampled placements reject Poisson annual counts at the threshold than chance allows.",
         lambda study: "Raise the threshold to the lowest line where the counts are Poisson, or carry the dispersion into whole-year resampling."),
    Rule("arrival_reject", "pot", "Arrival clusters at the sampled placements", "arrival_reject", "{:.1%}",
         "Events arrive in clusters closer than a seasonal Poisson process allows.",
         lambda study: "Lengthen the separation."),
    Rule("pot_above_record", "rate", "Classic POT against the basin's record at 2 years", "pot_above_record", "{:.1f} %",
         "The domain's pooled curve and the basin's own record differ at the 2-year depth: the basin does not see the average placement's storms.",
         lambda study: "Calibrate the rate to the record, check the normal grid, and test the domain's homogeneity."),
] + [rule for key, name in ARMS for rule in _arm_rules(key, name)]
"""Every rule of the report."""

OPTIONAL = ("top_ladder", "groups_ladder")
"""Rules left out when the run has no metric for them."""


def checks(metrics: dict[str, float], study, settings: CheckSettings | None = None) -> list[Check]:
    """Return the report's checks from its metrics.

    Parameters
    ----------
    metrics : dict of str to float
        The report's metrics; a missing or non-finite one grades not available.
    study : object
        What the study chose, which a fix reads.
    settings : CheckSettings, optional
        The thresholds. Default the defaults.

    Returns
    -------
    list of Check
        One check per rule that applies.
    """
    return evaluate(RULES, {k: v for k, v in metrics.items() if v is not None and math.isfinite(v)}, study, settings or CheckSettings(), optional=OPTIONAL)
