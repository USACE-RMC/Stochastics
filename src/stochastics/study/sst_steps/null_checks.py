"""The n-year null of the report's graded checks: the record is graded against draws of n of the SST's own simulated years.

A record of n years is one sample of n annual maxima, so a check's statistic on the record is read against the same statistic on many
draws of n years from the SST's simulated year maxima (the measure step's ``year_max_<law>``). One draw matrix of year indices serves every
check and every scale, so the dependence between scales and between checks is the SST's own. The matrix comes from its own stream of the
study's seed, so the field test's draws in ``gof.csv`` are unchanged.

A check that spans several items (scales) is graded as one family by min-p, the single-step form of Westfall and Young (1993): each item's
p is its share of null draws at least as extreme, each null draw's items get their p the same way, and the family's p is the share of
draws whose smallest item p is at most the record's. The correlation among the items is carried by the joint draws, so the family is
neither under- nor over-corrected.

Two checks are written to ``null_checks.csv``:

- ``shape``, at the basin: the binomial deviance of the record's share of years whose annual maximum exceeds three depths against
  the SST's share at those depths. The depths are the record's own Weibull depths at AEP 0.5, 0.2 and 0.1 (``SHAPE_AEPS``), so every
  basin tests the same part of its curve whatever its depths. It grades the rate and the depth shape near the frequent end, where a
  catalog too thin in storms shows first. Those AEPs are the rate's calibration anchors, so the check reads the shape around the
  calibration, not past it.
- ``subbasins``, over the basin and every sub-basin with a record: the Anderson–Darling distance of the record's annual maxima from the
  SST's annual-maximum law, as in ``gof.csv``, as one family.
"""

from __future__ import annotations

import numpy as np

__all__ = ["CHECKS", "NULL_STREAM", "SHAPE_AEPS", "exceedance_deviance", "min_p", "null_years", "shape_depths", "shape_test"]

NULL_STREAM = 1
"""The seed stream of the null draws, apart from the field test's (``default_rng([seed, NULL_STREAM])``)."""

SHAPE_AEPS = (0.5, 0.2, 0.1)
"""The AEPs whose record depths the shape check compares the annual exceedance shares at."""

CHECKS = ("shape", "subbasins")
"""The checks ``null_checks.csv`` holds."""


def null_years(seed: int, years: int, n: int, draws: int) -> np.ndarray:
    """Return the null draws: ``draws`` rows of ``n`` indices into the SST's simulated years, with replacement.

    Parameters
    ----------
    seed : int
        The study's rainfall seed.
    years : int
        The simulated years.
    n : int
        The record's years.
    draws : int
        The null draws.

    Returns
    -------
    numpy.ndarray
        Integer indices, ``(draws, n)``.
    """
    return np.random.default_rng([seed, NULL_STREAM]).integers(0, years, size=(draws, n))


def shape_depths(record: np.ndarray, aeps=SHAPE_AEPS) -> np.ndarray:
    """Return the shape check's depths: the record's Weibull depths at the AEPs (``common.weibull_anchor_depths``).

    Parameters
    ----------
    record : numpy.ndarray
        The record's annual maxima at the scale, inches.
    aeps : sequence of float, optional
        The AEPs. Default ``SHAPE_AEPS``.

    Returns
    -------
    numpy.ndarray
        The depths, inches, in the order of the AEPs.
    """
    from stochastics.study.sst_steps.common import weibull_anchor_depths

    return weibull_anchor_depths(np.asarray(record, dtype=float), 1.0 / np.asarray(aeps, dtype=float))


def exceedance_deviance(samples: np.ndarray, probabilities: np.ndarray, depths) -> np.ndarray:
    """Return the binomial deviance of each sample's shares of years above the depths from the given probabilities.

    For a sample of n years and a depth d with share r of years above d, the term is 2 n [r ln(r / p) + (1 − r) ln((1 − r) / (1 − p))],
    with 0 ln 0 = 0; the deviance sums the terms over the depths. A depth the SST never passes (p = 0) that the sample passes, or one it
    always passes that the sample does not, is infinitely far.

    Parameters
    ----------
    samples : numpy.ndarray
        Annual maxima, inches, ``(m, n)``.
    probabilities : numpy.ndarray
        The SST's annual exceedance probability at each depth.
    depths : sequence of float
        The depths, inches.

    Returns
    -------
    numpy.ndarray
        The deviance of each sample, ``(m,)``.
    """
    samples = np.atleast_2d(np.asarray(samples, dtype=float))
    n = samples.shape[1]
    total = np.zeros(samples.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        for depth, p in zip(depths, probabilities, strict=True):
            r = (samples > depth).mean(axis=1)
            above = np.where(r > 0.0, r * np.log(r / p), 0.0)
            below = np.where(r < 1.0, (1.0 - r) * np.log((1.0 - r) / (1.0 - p)), 0.0)
            total += 2.0 * n * (above + below)
    return total


def _own_depth_deviance(sample: np.ndarray, ordered: np.ndarray, aeps) -> float:
    """Return one sample's deviance at its own Weibull depths, against the SST's exceedance at those depths."""
    depths = shape_depths(sample, aeps)
    p = 1.0 - np.searchsorted(ordered, depths, side="right") / ordered.size
    return float(exceedance_deviance(sample[None, :], p, depths)[0])


def shape_test(record: np.ndarray, simulated: np.ndarray, draws: np.ndarray, aeps=SHAPE_AEPS) -> tuple[float, np.ndarray]:
    """Return the shape check's deviance on the record and on each null draw.

    Each sample, the record and every null draw alike, is read at its own Weibull depths at the AEPs (``shape_depths``), so the
    record and the draws stand on the same footing: the statistic asks how far the SST's exceedance at a sample's AEP-0.5, 0.2 and
    0.1 depths lies from the sample's own share of years above them.

    Parameters
    ----------
    record : numpy.ndarray
        The record's annual maxima at the scale, inches.
    simulated : numpy.ndarray
        The SST's simulated annual maxima at the scale, inches.
    draws : numpy.ndarray
        The null draws (``null_years``), indices into ``simulated``; their width is the record's length.
    aeps : sequence of float, optional
        The AEPs. Default ``SHAPE_AEPS``.

    Returns
    -------
    tuple
        (the record's deviance, the deviances of the draws).
    """
    simulated = np.asarray(simulated, dtype=float)
    ordered = np.sort(simulated)
    observed = _own_depth_deviance(np.asarray(record, dtype=float), ordered, aeps)
    return observed, np.array([_own_depth_deviance(row, ordered, aeps) for row in simulated[draws]])


def _upper_p(values: np.ndarray, null: np.ndarray) -> np.ndarray:
    """Return each value's share of a null column at least as large."""
    ordered = np.sort(null)
    return (null.size - np.searchsorted(ordered, values, side="left")) / null.size


def min_p(observed: np.ndarray, null: np.ndarray) -> tuple[np.ndarray, float]:
    """Return each item's p and the family's min-p p, larger statistics being worse.

    Parameters
    ----------
    observed : numpy.ndarray
        The record's statistic at each item, ``(K,)``; NaN for an item without one, which is left out.
    null : numpy.ndarray
        The statistic on each null draw at each item, ``(draws, K)``.

    Returns
    -------
    tuple
        (each item's p, NaN where left out; the family's p, NaN when no item has a value).
    """
    observed = np.asarray(observed, dtype=float)
    p = np.full(observed.shape, np.nan)
    items = [k for k in range(observed.size) if np.isfinite(observed[k]) or np.isinf(observed[k])]
    if not items:
        return p, float("nan")
    null_p = np.empty((null.shape[0], len(items)))
    for j, k in enumerate(items):
        p[k] = float(_upper_p(np.array([observed[k]]), null[:, k])[0])
        null_p[:, j] = _upper_p(null[:, k], null[:, k])
    return p, float(np.mean(null_p.min(axis=1) <= np.nanmin(p[items])))
