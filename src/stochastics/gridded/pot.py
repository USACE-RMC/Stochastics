"""Fit observed fixed-basin POT models for reproducible sampling verification.

This is a frequentist fitting helper, not a regional frequency assessment. The
declustering separation and target threshold rate are explicit engineering inputs.
"""
from __future__ import annotations
import math
import operator
import numpy as np
from stochastics.gridded.basin import BasinScanResult
from stochastics.gridded.storms import _select_indices

__all__ = ["fit_observed_pot"]


def fit_observed_pot(scans, *, duration_h, target_arrival_rate, minimum_separation_h=None):
    """Fit a threshold GPD to declustered observed basin-average AORC window peaks.

    Parameters
    ----------
    scans : sequence of BasinScanResult
        Observed scans of the same fixed basin, without overlapping start times.
        Transposed catalog results are not accepted. Units are millimetres.
    duration_h : int
        Scanned critical duration.
    target_arrival_rate : float
        Threshold-selection target in events/year. The retained integer count
        divided by valid exposure is the returned operative rate. Explicitly
        bind that returned rate to the catalog and POT parent together.
    minimum_separation_h : int, optional
        Minimum start separation, at least the duration; defaults to duration.
        Greedy descending peaks with earliest ties are nonoverlapping, which
        alone does not establish meteorological independence.

    Returns
    -------
    dict
        GPD threshold, scale and hydrologic shape, exactly mapped GEV parameters,
        retained observed peaks/starts, valid-hour exposure, realized rate and
        source identities. The threshold lies between retained and next excluded
        peaks; a boundary tie fails. Fit adequacy is separate from sampler recovery.
    """
    # RMC.Numerics GeneralizedPareto.MLE(sample, location): maximum likelihood of the scale and shape with the
    # location held at the threshold (zero excess), Nelder-Mead like every Numerics MLE. Numerics' shape kappa is
    # Hosking's (positive kappa bounds the tail); the returned shape is -kappa (the hydrologic sign of the declared
    # parent quantile below), while FromPoissonGeneralizedPareto takes kappa itself.
    from pynumerics.errors import net_errors  # noqa: PLC0415  (starts .NET only when fitting)
    from pynumerics.distributions import GeneralizedExtremeValue, GeneralizedPareto  # noqa: PLC0415
    from pynumerics.goodness_of_fit import kolmogorov_smirnov  # noqa: PLC0415
    scans = list(scans)
    if not scans or any(not isinstance(s, BasinScanResult) for s in scans):
        raise TypeError("Provide observed BasinScanResult inputs, not catalog/transposed depths.")
    duration = operator.index(duration_h)
    separation = duration if minimum_separation_h is None else operator.index(minimum_separation_h)
    rate = float(target_arrival_rate)
    if duration < 1 or separation < duration or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Use positive duration/rate and separation at least the duration.")
    basin = scans[0].plan.basin.fingerprint
    if any(s.plan.basin.fingerprint != basin or duration not in s.depths_mm for s in scans):
        raise ValueError("Observed scans must share the same basin and requested duration.")
    starts = np.concatenate([s.starts.astype("datetime64[h]") for s in scans])
    depths = np.concatenate([s.depths_mm[duration] for s in scans])
    order = np.argsort(starts, kind="stable")
    starts, depths = starts[order], depths[order]
    if np.any(np.isnat(starts)) or np.any(np.diff(starts) < np.timedelta64(1, "h")):
        raise ValueError("Observed start times overlap or are invalid.")
    valid = np.isfinite(depths)
    if np.any(np.isinf(depths)) or np.any(depths[valid] < 0):
        raise ValueError("Observed rainfall must be finite/nonnegative or explicitly missing as NaN.")
    # Every complete hourly window start is one hour of POT surveillance. Partial
    # years and gaps are retained honestly rather than called complete AMS years.
    exposure = int(valid.sum()) / (365.2425 * 24)
    count = math.floor(rate * exposure + .5)
    if count < 20:
        raise ValueError("At least 20 observed separated peaks are required for this fitting helper.")
    indices = _select_indices(starts.astype(np.int64), depths, count + 1, separation)
    if len(indices) != count + 1:
        raise ValueError("There are too few complete positive separated peaks for the requested rate.")
    low, high = depths[indices[count]], depths[indices[count - 1]]
    if not low < high:
        raise ValueError("Threshold boundary ties cannot retain the requested exact peak count; change the target rate explicitly.")
    threshold = low + (high - low) / 2
    if not low < threshold < high:
        raise ValueError("The peak threshold is not representable between the boundary values.")
    peaks = depths[indices[:count]].copy()
    excess = peaks - threshold
    with net_errors():
        fit = GeneralizedPareto.fit_known_location(excess, 0.0)
    _, scale, kappa = (float(v) for v in fit.parameters)
    shape = 0.0 - kappa
    resolved_rate = count / exposure
    if not math.isfinite(shape) or not math.isfinite(scale) or scale <= 0 or np.any(1 + shape * excess / scale <= 0):
        raise ValueError("The fitted GPD does not have finite valid support for every observed peak.")
    gev = GeneralizedExtremeValue.from_poisson_generalized_pareto(resolved_rate, float(threshold), scale, kappa)
    gev_location, gev_scale = gev.location, gev.scale
    ks = kolmogorov_smirnov(np.sort(excess), fit, True)
    years = starts.astype("datetime64[Y]").astype(int) + 1970
    peak_years = years[indices[:count]]
    return {"fit_scope": "observed-fixed-basin", "depth_units": "mm", "critical_duration_hours": duration,
            "minimum_separation_hours": separation, "selection": "descending separated peaks; earliest ties",
            "threshold_mm": float(threshold), "scale_mm": float(scale), "hydrologic_shape": float(shape),
            "gev_location_mm": float(gev_location), "gev_scale_mm": float(gev_scale),
            "target_arrival_rate": rate, "arrival_rate": resolved_rate, "event_count": count,
            "exposure_years": exposure, "year_hours": 365.2425 * 24,
            "valid_start_count": int(valid.sum()), "invalid_start_count": int((~valid).sum()),
            "first_start": str(starts[0]), "last_start": str(starts[-1]),
            "exposure_definition": "complete hourly critical-window starts / 8765.82; missing windows excluded",
            "peaks_mm": peaks, "peak_starts": starts[indices[:count]],
            "source_basin_fingerprint": basin, "source_summary_fingerprints": [s.fingerprint for s in scans],
            "annual_counts": {str(y): int((peak_years == y).sum()) for y in np.unique(years)},
            "descriptive_ks_distance": ks, "fit_method": "RMC.Numerics GeneralizedPareto maximum likelihood, location fixed at the threshold",
            "uncertainty_scope": "fit parameters held fixed for sampler verification; not a fit-uncertainty interval"}
