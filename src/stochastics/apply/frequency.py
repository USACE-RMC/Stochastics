"""Deterministic frequency-table application using the owning Numerics quantiles."""
from __future__ import annotations
import numpy as np

from stochastics._magnitude_errors import UnrepresentableQuantileError

__all__ = ["UnrepresentableQuantileError", "check_tail_bin_support", "frequency_magnitudes",
           "validate_frequency_decisions"]

_LAST_UNIFORM = 1.0 - 2.0**-53
"""The largest double below one, the last uniform a sampler on ``[0, 1)`` can receive."""


def frequency_magnitudes(curve, probabilities, *, skipped=None):
    """Invert supplied probabilities without sampling, fitting or extrapolating a table.

    A curve exposes ``sample_function`` (the stored mean for an uncertain source).
    Table support is checked explicitly even when its held end nodes would return
    a value outside the retained probability interval, for every routed event: a skipped
    event is never routed, so its probability may lie outside the table, whose end node it
    holds.

    Parameters
    ----------
    curve : object
        A frequency curve exposing ``sample_function()``, which returns a distribution with an
        array ``ppf``; a tabular distribution also exposes its ``probabilities`` nodes, ascending.
    probabilities : array_like of float
        A one-dimensional vector of nonexceedance probabilities, each finite and strictly inside (0, 1).
    skipped : array_like of bool, optional
        One flag per probability: True for an event the skip rule leaves unrouted, which needs no
        table coverage. None checks every probability.

    Returns
    -------
    numpy.ndarray
        The magnitudes (depths in the curve's units) at ``probabilities``, float64, one per probability.

    Raises
    ------
    ValueError
        If ``probabilities`` is not a finite vector inside (0, 1), ``skipped`` does not match it, or a
        tabular curve does not cover every routed probability.
    UnrepresentableQuantileError
        A ``ValueError`` subclass: a magnitude is nonfinite or negative.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (probabilities.ndim != 1 or np.any(~np.isfinite(probabilities)) or
            np.any(probabilities <= 0) or np.any(probabilities >= 1)):
        raise ValueError("Frequency probabilities must be a finite vector strictly inside (0, 1).")
    return _table_magnitudes(curve.sample_function(), probabilities, skipped)


def _table_magnitudes(distribution, probabilities, skipped=None):
    """Invert probabilities through one distribution, refusing a table that does not cover a routed one.

    Parameters
    ----------
    distribution : object
        A distribution with an array ``inverse_cdf``; a tabular distribution also exposes its ascending
        ``probabilities`` nodes.
    probabilities : numpy.ndarray
        The nonexceedance probabilities, float64.
    skipped : array_like of bool, optional
        One flag per probability, True for an unrouted (skipped) event, which needs no table coverage and
        holds the table's end node. None checks every probability.

    Returns
    -------
    numpy.ndarray
        The magnitudes, float64, one per probability.

    Raises
    ------
    ValueError
        If ``skipped`` does not match the probabilities, the table does not cover a routed probability, or a
        magnitude is nonfinite or negative.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    routed = np.ones(probabilities.shape, dtype=bool)
    if skipped is not None:
        flags = np.asarray(skipped)
        if flags.shape != probabilities.shape:
            raise ValueError("skipped must hold one flag per probability.")
        routed = ~flags.astype(bool)
    if hasattr(distribution, "probabilities"):
        support = distribution.probabilities
        checked = probabilities[routed]
        if np.any(checked < support[0]) or np.any(checked > support[-1]):
            raise ValueError("curve table does not cover the sampled probabilities; explicit extension is required.")
    values = np.asarray(distribution.inverse_cdf(probabilities), dtype=np.float64)
    if values.shape != probabilities.shape or np.any(~np.isfinite(values)) or np.any(values < 0):
        raise UnrepresentableQuantileError("Frequency magnitude must be finite and nonnegative at every sampled "
                                           "probability.")
    return values


def check_tail_bin_support(point, magnitude):
    """Refuse a tabulated point curve for a stratification whose last bin is a tail bin.

    A tail bin draws non-exceedance probabilities up to the largest double below one. A tabulated curve holds its
    end node beyond its table and ``frequency_magnitudes`` refuses probabilities outside it, so a table can supply a
    tail bin only if it reaches that probability; every other table is refused here, before any draw, instead of at
    the first rare draw.

    Parameters
    ----------
    point : object
        The distribution the magnitudes are read from (``sample_function()`` of the curve, or a realization); a
        tabular distribution exposes its ascending ``probabilities`` nodes.
    magnitude : MagnitudeStratification
        The stratification; nothing is checked unless its ``tail_bin`` is set.

    Raises
    ------
    ValueError
        If the stratification has a tail bin and the curve is a table ending below the largest double below one.
    """
    if not magnitude.tail_bin or not hasattr(point, "probabilities"):
        return
    support = point.probabilities
    if support[-1] < _LAST_UNIFORM:
        raise ValueError("A tail bin draws non-exceedance probabilities up to 1 - 2**-53, beyond the curve table's "
                         f"last node {float(support[-1])!r}; a tabulated curve cannot supply the tail bin.")


def validate_frequency_decisions(recipe, curve, magnitude):
    """Check supplied depths and skips against the exact holder-owned frequency input.

    This applies deterministic CDF/ICDF and skip rules. It never regenerates
    uniforms or decides which sampled probability the caller should have drawn.

    A probability must lie in its stratum: within the declared bin bounds, or within the
    range the bin's sampler reaches (its draws at ``u = 0`` and ``u = 1 - 2**-53``), which
    on the normal scale can extend a few ulps past a bound. No tolerance is applied beyond
    that range. A tail bin (``tail_bin`` set) reaches the largest double below one, so its
    stratum admits ``[p_{K-1}, 1)``.

    Parameters
    ----------
    recipe : Recipe
        The event recipe whose events carry ``stratum_id``, ``nonexceedance``, ``magnitude`` and ``status``.
    curve : object
        The frequency curve the recipe was generated from, as ``frequency_magnitudes`` takes it.
    magnitude : MagnitudeStratification
        The magnitude stratification the recipe was generated with; it is cloned and initialized,
        never changed.

    Raises
    ------
    ValueError
        If a stratum identifier is outside the stratification, a probability lies outside both its
        stratum's bounds and the range its sampler reaches, a magnitude differs bit for bit from the
        curve's quantile, or a skip status differs from the stratification's skip rule.
    """
    events = recipe.events()
    strata = magnitude.clone()
    strata.initialize()
    bins = strata.stratification_bins
    ids = events["stratum_id"]
    if np.any(ids < 0) or np.any(ids >= len(bins)):
        raise ValueError("Recipe stratum_id differs from the bound magnitude configuration.")
    # A bin admits its declared bounds and the range its sampler reaches: the draws at u = 0 and at u = 1 - 2**-53
    # (the extremes of a uniform on [0, 1), and the draw is monotone in u). On the normal scale cdf(ppf(bound)) does
    # not round-trip, so an edge draw can lie a few ulps outside the declared bounds; it is still the sampler's draw.
    reach = {int(i): (float(strata.sample_bin(int(i), [0.0])[0][0]), float(strata.sample_bin(int(i), [_LAST_UNIFORM])[0][0]))
             for i in np.unique(ids)}
    lower = np.asarray([min(bins[int(i)].lower_bound, reach[int(i)][0]) for i in ids])
    upper = np.asarray([max(bins[int(i)].upper_bound, reach[int(i)][1]) for i in ids])
    if np.any(events["nonexceedance"] < lower) or np.any(events["nonexceedance"] > upper):
        raise ValueError("Recipe probability lies outside its declared stratum bounds.")
    expected_skip = np.asarray([int(magnitude.should_skip(float(p))) for p in events["nonexceedance"]])
    expected = frequency_magnitudes(curve, events["nonexceedance"], skipped=expected_skip == 1)
    if not np.array_equal(expected.view(np.uint64), events["magnitude"].view(np.uint64)):
        raise ValueError("Recipe magnitude differs from the bound frequency curve quantile.")
    if not np.array_equal(events["status"], expected_skip):
        raise ValueError("Recipe skip status differs from the bound magnitude configuration.")
