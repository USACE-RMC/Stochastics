"""The GPA ladder: a catalog's exact basin survival against Poisson-GPA theory, rung by rung down to where the catalog stops being complete.

The catalog's placed basin pairs above a depth, ``lambda S(x)`` a year, are read on depth bins. At thresholds ``u`` set by placed pairs a
year, ``lambda S(u)`` (the rungs ``LADDER_PAIRS``), the exceedances' exact L-moments of the binned survival, linear within a bin, give a GPA
with known lower bound in Hosking's form (``k = l1 / l2 - 2``, ``alpha = (1 + k) l1``; a negative ``k`` is a heavy tail). Its GEV for annual
maxima, through the rate ``lambda S(u)``, is compared with the catalog's exact annual curve, ``1 - exp(-lambda S(x))``, at T = 10 to 100
years; ``k`` and the modified scale ``alpha + k u`` against ``u`` are the threshold-stability test. Wherever a catalog is complete it is
Poisson-GPA, so the rungs agree; where it has stopped keeping storms, ``k`` rises and the GEV falls below the exact curve.

A rung holds when its ``k`` is within ``K_TOLERANCE`` of the rarest rung's and its GEV within ``GEV_TOLERANCE_PCT`` of the exact curve. The
reach is the most placed pairs a year to which every rung from the rarest holds. Annual maxima are GEV only where the catalog is complete
down to AEP 0.8, ``lambda S(u) = -ln 0.2``, about 1.6 pairs a year, so the grade is predeclared (the design's
parametric gate): pass at a reach of ``PASS_PAIRS`` (3) or more, warn from ``FAIL_PAIRS`` (1.6) to 3, fail below 1.6. Selection keeps storms
down to the depth where ``lambda S(u)`` is about 3 placed pairs a year. The ladder reads only a stored survival, so it costs nothing.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

__all__ = ["FAIL_PAIRS", "GEV_T", "GEV_TOLERANCE_PCT", "K_TOLERANCE", "LADDER_COLUMNS", "LADDER_PAIRS", "PASS_PAIRS", "gpa_ladder", "ladder_reach",
           "write_ladder"]

LADDER_PAIRS = (0.5, 1.0, 1.6, 2.0, 3.0, 5.0, 8.0, 12.0)
"""The rungs: placed basin pairs a year above each threshold, from the rarest."""

GEV_T = (10.0, 25.0, 50.0, 100.0)
"""The return periods (years) at which each rung's GEV is read against the exact annual curve."""

K_TOLERANCE = 0.05
"""The largest departure of a rung's GPA shape ``k`` from the rarest rung's that still holds."""

GEV_TOLERANCE_PCT = 5.0
"""The largest departure (percent) of a rung's GEV from the exact annual curve, over ``GEV_T``, that still holds."""

PASS_PAIRS = 3.0
"""The reach (placed pairs a year) at or above which the catalog passes."""

FAIL_PAIRS = -math.log(0.2)
"""The reach below which the catalog fails: ``lambda S(u) = -ln 0.2``, about 1.6 pairs a year, completeness to AEP 0.8. The ladder's rung
1.6 stands for it."""

LADDER_COLUMNS = ("rung", "pairs_per_year", "u_in", "l1_in", "l2_in", "k", "alpha_in", "modified_scale_in", "pot_gev_pct", "holds")
"""The columns of ``gpa_ladder.csv``."""


def _excess_moments(survival: np.ndarray, bin_in: float) -> tuple[float, float]:
    """Return the exceedances' first two L-moments from their survival at bin edges, linear within each bin.

    ``l1 = integral of s`` and ``l2 = integral of s (1 - s)`` above the threshold; on a linear segment from ``a`` to ``b`` these are
    ``(a + b) / 2`` and ``(a + b) / 2 - (a^2 + a b + b^2) / 3`` times the bin, exactly.
    """
    a, b = survival[:-1], survival[1:]
    mean = (a + b) / 2.0
    return float(mean.sum() * bin_in), float((mean - (a * a + a * b + b * b) / 3.0).sum() * bin_in)


def _exact_depth(curve: np.ndarray, rate: float, bin_in: float) -> float:
    """Return the depth where the curve of pairs a year falls to ``rate``, log-linear between edges (``pot_score.depth_at``)."""
    above = np.flatnonzero(curve >= rate)
    if above.size == 0:
        return 0.0
    i = int(above[-1])
    if i + 1 >= curve.size or curve[i + 1] <= 0:
        return i * bin_in
    a, b = math.log(curve[i]), math.log(curve[i + 1])
    return (i + (a - math.log(rate)) / (a - b)) * bin_in


def _gpa_depth(u: float, rate_u: float, k: float, alpha: float, rate: float) -> float:
    """Return the depth whose Poisson-GPA rate above ``u`` is ``rate``: ``u + alpha / k (1 - (rate / rate_u)^k)``, or the ``k = 0`` limit."""
    ratio = rate / rate_u
    if abs(k) < 1e-12:
        return u - alpha * math.log(ratio)
    return u + alpha / k * (1.0 - ratio ** k)


def gpa_ladder(curve: np.ndarray, *, bin_in: float, rungs: tuple[float, ...] = LADDER_PAIRS, return_periods: tuple[float, ...] = GEV_T,
               k_tolerance: float = K_TOLERANCE, gev_tolerance_pct: float = GEV_TOLERANCE_PCT) -> list[dict]:
    """Return the GPA ladder of a catalog's placed basin pairs a year.

    Each rung's threshold is the deepest bin edge at which the curve still holds at least the rung's pairs a year, so the exceedances'
    L-moments are those of the binned survival above an edge, exactly.

    Parameters
    ----------
    curve : numpy.ndarray
        Placed basin pairs a year strictly above each edge ``i * bin_in``, not increasing, the last entry zero (``pot_score.tail`` over years
        and placements, or a storm law's survival times its rate).
    bin_in : float
        The bin width, inches.
    rungs : tuple of float, default ``LADDER_PAIRS``
        Placed pairs a year at each threshold, ascending; a rung the curve never reaches is left out.
    return_periods : tuple of float, default ``GEV_T``
        Where each rung's GEV is read against the exact curve, years.
    k_tolerance : float, default ``K_TOLERANCE``
        The shape departure from the rarest rung that still holds.
    gev_tolerance_pct : float, default ``GEV_TOLERANCE_PCT``
        The GEV departure from the exact curve that still holds, percent.

    Returns
    -------
    list of dict
        One row per rung, keyed by ``LADDER_COLUMNS``: the rung, the pairs a year at its threshold, the threshold ``u_in``, the exceedances'
        L-moments, the GPA ``k`` and ``alpha``, the modified scale ``alpha + k u``, the largest GEV departure from the exact curve in percent
        (signed, the worst over ``return_periods``) and whether the rung holds.

    Raises
    ------
    ValueError
        If the rungs are not ascending, or the curve rises with depth.
    """
    curve = np.asarray(curve, dtype=np.float64)
    if np.any(np.diff(rungs) <= 0):
        raise ValueError("The ladder's rungs must be ascending.")
    if np.any(np.diff(curve) > 0):
        raise ValueError("A curve of pairs a year must not rise with depth.")
    rows = []
    for rung in rungs:
        reached = np.flatnonzero(curve >= rung)
        if reached.size == 0:
            continue
        i = int(reached[-1])
        rate_u = float(curve[i])
        u = i * bin_in
        l1, l2 = _excess_moments(np.r_[curve[i:] / rate_u, 0.0], bin_in)
        k = l1 / l2 - 2.0
        alpha = (1.0 + k) * l1
        departures = []
        for t in return_periods:
            rate = -math.log1p(-1.0 / t)
            exact = _exact_depth(curve, rate, bin_in)
            departures.append(100.0 * (_gpa_depth(u, rate_u, k, alpha, rate) / exact - 1.0) if rate < rate_u and exact > 0 else math.nan)
        worst = max(departures, key=lambda d: -1.0 if math.isnan(d) else abs(d))
        rows.append({"rung": float(rung), "pairs_per_year": rate_u, "u_in": u, "l1_in": l1, "l2_in": l2, "k": k, "alpha_in": alpha,
                     "modified_scale_in": alpha + k * u, "pot_gev_pct": worst})
    for row in rows:
        row["holds"] = bool(rows and abs(row["k"] - rows[0]["k"]) <= k_tolerance and abs(row["pot_gev_pct"]) <= gev_tolerance_pct)
    return rows


def ladder_reach(rows: list[dict], *, pass_pairs: float = PASS_PAIRS, fail_pairs: float = 1.6) -> dict:
    """Return how far down a ladder holds and its grade.

    Parameters
    ----------
    rows : list of dict
        ``gpa_ladder``'s rows, rarest rung first; each needs ``rung`` and ``holds``.
    pass_pairs : float, default ``PASS_PAIRS``
        The reach at or above which the ladder passes.
    fail_pairs : float, default 1.6
        The reach below which it fails: the ladder's rung for ``FAIL_PAIRS``.

    Returns
    -------
    dict
        ``reach_pairs_per_year``: the most placed pairs a year to which every rung from the rarest holds, 0 when the rarest does not;
        ``grade``: ``pass``, ``warn`` or ``fail``.
    """
    reach = 0.0
    for row in rows:
        if not row["holds"]:
            break
        reach = float(row["rung"])
    return {"reach_pairs_per_year": reach, "grade": "pass" if reach >= pass_pairs else "warn" if reach >= fail_pairs else "fail"}


def write_ladder(path: Path, ladders: dict[str, list[dict]]) -> Path:
    """Write the ladders of named catalogs as ``gpa_ladder.csv``: a ``candidate`` column, then ``LADDER_COLUMNS``, doubles at full precision.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    ladders : dict of str to list of dict
        ``gpa_ladder``'s rows by catalog name.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("candidate", *LADDER_COLUMNS))
        for candidate, rows in ladders.items():
            for row in rows:
                writer.writerow([candidate] + [int(row[c]) if c == "holds" else repr(float(row[c])) for c in LADDER_COLUMNS])
    return path
