"""Catalog exposure of storms with real footprints, and Beta limits at an effective event count.

**A research reference, not the product.** The Beta limits here are the event-scale Beta
(``stochastics.uncertainty.beta_intervals``); the package's Beta limits are the annual-scale law of
``stochastics.postprocess.uncertainty.beta``.

The dictionary surface of ``stochastics.uncertainty.beta_intervals`` (the reference
``RainfallCatalogExposure`` and its Beta intervals) for a storm by placement depth array.

For storm ``i``, ``u_i(q)`` is the share of its valid placements whose basin-average depth
exceeds ``q``. The severity-weighted hit fraction is ``sum(u**2)/sum(u)`` and the catalog
holds ``sum(u)**2/sum(u**2)`` independent exceedances of ``q``. Both reduce exactly to the
values of an unpublished research implementation for top-hat storms (reproduced from its anchors
``serra_anchors.txt``). Every count is in events; years come only from dividing a count by a basin-hit rate.
"""
from __future__ import annotations

import numbers

import numpy as np

__all__ = ["analyze_catalog_exposure"]

_EXPOSURE_COLUMNS = ("return_period", "depth", "event_survival", "annual_exceedance_rate", "share_sum",
                     "share_square_sum", "exceeding_storms", "hit_fraction", "independent_exceedances",
                     "largest_storm_share")
_INTERVAL_COLUMNS = ("return_period", "point", "lower", "upper", "target_probability", "effective_event_count",
                     "lower_probability", "upper_probability", "hit_fraction")


def _real(value, name, *, low, high=np.inf, low_open=True, high_open=True):
    """Return ``value`` as a ``float`` after checking it is a real number inside its range."""
    bad = isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value)
    if not bad:
        bad = value < low or (low_open and value == low) or value > high or (high_open and value == high)
    if bad:
        raise ValueError(f"{name} must be a real number in {'(' if low_open else '['}{low}, {high}"
                         f"{')' if high_open else ']'}")
    return float(value)


def analyze_catalog_exposure(placement_depths, *, arrival_rate, return_periods, source_fingerprint,
        effective_event_count=None, confidence_level=0.95, hit_fraction=None):
    """Measure a catalog's exposure at each return period and, optionally, its Beta limits.

    The exposure describes independent storms. Dependence enters through an effective event
    count supplied by the caller as an input; when it is supplied the function also returns
    the event-scale Beta limits at each return period.

    Parameters
    ----------
    placement_depths : array_like
        Storm by placement basin-average depths, finite and nonnegative, with every valid
        placement of every storm in a row (dry placements included as zeros). Placements
        of a storm carry equal probability and storms carry equal weight.
    arrival_rate : float
        Catalog arrival rate in storms per year, before any placement thinning.
    return_periods : array_like
        Annual return periods in years, each greater than one.
    source_fingerprint : str
        Identity of the catalog and placement set the depths came from.
    effective_event_count : float, optional
        Effective event count in events, an input this package never estimates. Supplying it
        adds the ``intervals`` entry.
    confidence_level : float, optional
        Two-sided pointwise confidence level of the Beta limits.
    hit_fraction : float, optional
        One hit fraction in (0, 1] applied at every return period in the Beta limits. By
        default the severity-weighted hit fraction read at each reporting depth is used.

    Returns
    -------
    dict
        Per-period arrays ``return_period``, ``depth``, ``event_survival``,
        ``annual_exceedance_rate``, ``share_sum``, ``share_square_sum``,
        ``exceeding_storms``, ``hit_fraction``, ``independent_exceedances``,
        ``largest_storm_share``, ``basin_hit_rate`` and ``status``; the scalars
        ``storm_count``, ``pair_count``, ``arrival_rate`` and ``maximum_depth``; and
        ``metadata``. With ``effective_event_count``: ``intervals``, a dict of the per-period arrays
        ``point``, ``lower``, ``upper``, ``target_probability``, ``lower_probability``,
        ``upper_probability``, ``hit_fraction`` and ``status`` with ``hit_fraction_rule``
        and ``qualification``.

    Raises
    ------
    ValueError
        If the depths are not a finite nonnegative storm by placement array, a scalar is
        outside its range, a return period is not greater than one, the identity is
        empty, or ``hit_fraction`` is supplied without ``effective_event_count``.

    Notes
    -----
    The reporting depth at return period ``T`` is the exact annual quantile of the catalog
    curve. Shares use strict exceedance of that depth. ``hit_fraction`` is
    ``sum(u**2)/sum(u)``, ``independent_exceedances`` is ``sum(u)**2/sum(u**2)`` and
    ``basin_hit_rate`` is ``arrival_rate*hit_fraction``.

    The Beta limits follow the reference construction at each depth's own hit fraction:
    ``s = -log(1 - 1/T)/basin_hit_rate``, ``p = 1 - s``, limits from
    ``Beta((N_eff + 1)*p, (N_eff + 1)*(1 - p))``, each mapped back to depth on the exact
    catalog measure. ``status`` is ``finite_empirical_endpoint`` when the upper limit is the
    catalog's largest depth and ``beyond_catalog_support`` when no storm exceeds the
    reporting depth.

    The measures depend on shares, not on placement counts, so duplicating placements or
    refining the placement grid does not change them. No interval-coverage evidence exists
    for catalogs of real storms, whichever hit fraction is used.
    """
    if not isinstance(source_fingerprint, str) or not source_fingerprint.strip():
        raise ValueError("nonempty source_fingerprint required")
    depths = np.asarray(placement_depths, dtype=float)
    if depths.ndim != 2 or min(depths.shape) < 1 or not np.isfinite(depths).all() or np.any(depths < 0):
        raise ValueError("a finite nonnegative storm by placement depth array is required")
    rate = _real(arrival_rate, "arrival_rate", low=0.)
    periods = np.atleast_1d(np.asarray(return_periods, dtype=float))
    if periods.ndim != 1 or not len(periods) or not np.isfinite(periods).all() or np.any(periods <= 1):
        raise ValueError("return_periods must be finite annual return periods greater than one year")
    level = _real(confidence_level, "confidence_level", low=0., high=1.)
    count = None if effective_event_count is None else _real(effective_event_count, "effective_event_count", low=0.)
    if hit_fraction is not None and count is None:
        raise ValueError("hit_fraction applies to the Beta limits and requires effective_event_count")
    fraction = None if hit_fraction is None else _real(hit_fraction, "hit_fraction", low=0., high=1., high_open=False)

    from stochastics.uncertainty.beta_intervals import METHOD_VERSION, analyze

    storms, placements = depths.shape
    index = np.repeat(np.arange(storms, dtype=np.int32), placements)
    exposure = analyze(np.ascontiguousarray(depths).ravel(), index, storms, rate, periods, source_fingerprint)
    rows = exposure.copy_rows().reshape(len(periods), len(_EXPOSURE_COLUMNS))
    result = {name: rows[:, column].copy() for column, name in enumerate(_EXPOSURE_COLUMNS)}
    result["exceeding_storms"] = result["exceeding_storms"].astype(np.int64)
    result.update(
        basin_hit_rate=rate * result["hit_fraction"], status=list(exposure.statuses),
        storm_count=int(exposure.storm_count), pair_count=int(exposure.pair_count),
        arrival_rate=float(exposure.arrival_rate), maximum_depth=float(exposure.maximum_depth),
        metadata=dict(method=METHOD_VERSION, source_fingerprint=source_fingerprint,
                      count_units="events",
                      assumptions="equal storm weights; equal placement probability within a storm; "
                                  "independent storms unless an effective event count is supplied",
                      qualification="none: no interval-coverage evidence exists for catalogs of real storms",
                      native_fingerprint=exposure.result_fingerprint))
    if count is None:
        return result
    limits = exposure.beta_intervals(count, level, float("nan") if fraction is None else fraction)
    table = limits.copy_rows().reshape(len(periods), len(_INTERVAL_COLUMNS))
    intervals = {name: table[:, column].copy() for column, name in enumerate(_INTERVAL_COLUMNS)}
    intervals.update(status=list(limits.statuses), confidence_level=float(limits.confidence_level),
                     hit_fraction_rule=limits.hit_fraction_rule, qualification=limits.qualification_status)
    result["intervals"] = intervals
    return result
