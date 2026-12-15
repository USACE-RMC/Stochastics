"""Exact rainfall frequency curves over a transposition depth table.

The classes ``ExactRainfallMeasure`` and ``ExactRainfallFrequencyCurve``. The exact curve preserves every depth atom of a prepared
storm-placement table: all valid placements, dry ones included, carry their nominal masses; the operative
catalog rate annualizes the event survival once (no further hit-probability factor); annual maxima are
zero in years without positive rainfall; quantiles are the generalized inverses on the full sorted support,
with no interpolation and no claim of climatological coverage.

- ``ExactRainfallMeasure`` is the shared finite atom measure: distinct
  sorted depths with strict and inclusive tails accumulated by compensated addition from the deepest atom
  down, in the order the .NET ``Array.Sort`` leaves tied depths (``sort_with_items``).
- ``ExactRainfallFrequencyCurve`` binds a ``TranspositionDepthTable``, its declared units and an optional
  ``CatalogObservationHistory``; ``fingerprint`` is the reference SHA-256 byte for byte.
- ``prepare_exact_rainfall_curve``, ``evaluate_rainfall_curve``, ``rainfall_quantiles``,
  ``rainfall_contributions`` and ``iter_rainfall_support`` are the published functional surface, on the
  pure objects.

Exceedance conventions are the tokens ``"strict"`` (``>``) and ``"inclusive"`` (``>=``); the annual
inclusive exceedance at zero is one, because empty years have maximum zero.
"""

from __future__ import annotations

import bisect
import hashlib
import math
from collections.abc import Iterator
from numbers import Integral
from typing import Any

import numpy as np

from stochastics._dotnet import (
    ARRIVAL_RATE_SOURCE_NAMES,
    DOTNET_NAN,
    BinaryHash,
    add_hours,
    out_of_range,
    require_not_none,
    require_text,
    year_of,
)
from stochastics.catalog.observation import CatalogObservationHistory, observation_history_metadata
from stochastics.transposition.assembler import sort_pairs
from stochastics.transposition.depth_table import EXCEEDANCE_CONVENTIONS, TranspositionDepthTable
from stochastics.transposition.rate import annual_exceedance_probability as _poisson_annual

__all__ = [
    "METHOD_VERSION",
    "ExactRainfallFrequencyCurve",
    "ExactRainfallMeasure",
    "LinkedRainfallMeasure",
    "evaluate_rainfall_curve",
    "iter_rainfall_support",
    "pair_classes",
    "prepare_exact_rainfall_curve",
    "rainfall_contributions",
    "rainfall_quantiles",
    "sort_permutation",
    "sort_with_items",
]

METHOD_VERSION = "sst-exact-rainfall-v1"
"""The exact-measure algorithm identifier (``ExactRainfallFrequencyCurve.MethodVersion``)."""



# -- shared helpers ---------------------------------------------------------------------------------

def sort_with_items(keys: np.ndarray, items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort keys ascending carrying items, in the order .NET's ``Array.Sort(keys, items)`` leaves ties.

    The .NET introsort is unstable, so the items riding on tied keys come out in the algorithm's order,
    which decides the rounding of the compensated sums the exact measure accumulates. When every run of
    tied keys carries equal items the order cannot matter and NumPy's stable sort gives the same
    arrays; otherwise the introsort is replayed step for step (``transposition.assembler.sort_pairs``).

    Parameters
    ----------
    keys : numpy.ndarray
        Finite float64 keys.
    items : numpy.ndarray
        Float64 items parallel to the keys (integers up to 2**53 are exact).

    Returns
    -------
    sorted_keys : numpy.ndarray
        The keys ascending.
    sorted_items : numpy.ndarray
        The items in the keys' order.
    """
    key_array = np.asarray(keys, dtype=np.float64)
    item_array = np.asarray(items, dtype=np.float64)
    order = np.argsort(key_array, kind="stable")
    sorted_keys, sorted_items = key_array[order], item_array[order]
    if sorted_keys.size < 2:
        return sorted_keys, sorted_items
    tied = sorted_keys[1:] == sorted_keys[:-1]
    if not tied.any() or bool(np.all(sorted_items[1:][tied] == sorted_items[:-1][tied])):
        return sorted_keys, sorted_items
    return sort_pairs(key_array, item_array)


def add_compensated(total: float, correction: float, value: float) -> tuple[float, float]:
    """Return the next ``(sum, correction)`` of the ``AddCompensated`` (Kahan) step."""
    adjusted = value - correction
    following = total + adjusted
    return following, (following - total) - adjusted


_NET_RUNNING_SUM_MINIMUM = 512
"""The length from which the running sums cross into RMC.Numerics; shorter lists are faster in Python, bit for bit."""


def _kahan_running_sums(values: list[float]) -> list[float]:
    """Return the running ``add_compensated`` sums from zero, entry ``i`` the sum after value ``i``.

    RMC.Numerics ``Tools.CompensatedCumulativeSum`` with classic Kahan steps reproduces the Python loop bit for
    bit; a list shorter than ``_NET_RUNNING_SUM_MINIMUM`` stays in Python, where the crossing costs more.
    """
    if len(values) < _NET_RUNNING_SUM_MINIMUM:
        sums = []
        total = correction = 0.0
        for value in values:
            total, correction = add_compensated(total, correction, value)
            sums.append(total)
        return sums
    from pynumerics.mathematics import compensated_cumulative_sum  # noqa: PLC0415  (starts .NET on first use)

    return compensated_cumulative_sum(values, kahan=True).tolist()


def _clamp_unit(value: float) -> float:
    """``Math.Clamp(value, 0, 1)`` (NaN stays NaN)."""
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _clamp_units(values: np.ndarray) -> np.ndarray:
    """``_clamp_unit`` of every element (the same comparisons: NaN and a signed zero pass through unchanged)."""
    return np.where(values < 0.0, 0.0, np.where(values > 1.0, 1.0, values))


def _convention(convention: object) -> bool:
    """Return whether a convention token is strict, refusing unknown tokens (``ValidateConvention``)."""
    if convention == "strict":
        return True
    if convention == "inclusive":
        return False
    raise out_of_range("convention")


def _depth(value: float, message: str | None = None) -> float:
    """Return a finite nonnegative depth (``ValidateDepth``)."""
    depth = float(value)
    if not math.isfinite(depth) or depth < 0.0:
        raise out_of_range("depth") if message is None else out_of_range("depth", message)
    return depth


def _grid(depths: object, convention: object, message: str | None = None) -> tuple[np.ndarray, bool]:
    """Validate a reporting grid before any allocation (``ValidateGrid``)."""
    require_not_none(depths, "depths")
    strict = _convention(convention)
    values = np.asarray(depths, dtype=np.float64)
    if values.ndim > 1:
        raise ValueError("depths must be one-dimensional.")
    values = np.atleast_1d(values)
    for depth in values.tolist():
        _depth(depth, message)
    return values, strict


def _ieee_divide(numerator: float, denominator: float) -> float:
    """Divide as IEEE does (``x / 0`` is a signed infinity or NaN)."""
    if denominator == 0.0:
        if numerator == 0.0 or math.isnan(numerator):
            return DOTNET_NAN
        return math.copysign(math.inf, numerator) * math.copysign(1.0, denominator)
    return numerator / denominator


# -- the measure -------------------------------------------------------------------------------------

class ExactRainfallMeasure:
    """The shared finite rainfall atom measure, with the zero-occurrence annual distribution.

    Aggregates sorted depths and their normalized nonnegative event masses into distinct atoms: walking
    from the deepest pair down, each atom's strict tail is the compensated sum of the masses above it
    and its inclusive tail adds its own masses; both are clamped to [0, 1]. Callers select the physical
    support (the ``ExactRainfallMeasure`` constructor).

    Parameters
    ----------
    sorted_depths : array_like
        Depths in ascending order (the order of the masses' summation).
    weights : array_like
        Event masses parallel to the depths.
    rate : float
        The occurrence rate, in events per year, that annualizes the event survival.
    """

    __slots__ = ("_depths", "_depth_list", "_inclusive", "_strict", "_rate")

    def __init__(self, sorted_depths: object, weights: object, rate: float) -> None:
        values = np.asarray(sorted_depths, dtype=np.float64).ravel()
        masses = np.asarray(weights, dtype=np.float64).ravel()
        if values.size != masses.size:
            raise ValueError("sorted_depths and weights must have the same length.")
        self._rate = float(rate)
        count = values.size
        # Walking from the deepest pair down, an atom is a run of equal depths (``!=`` between neighbours starts one, so a NaN
        # is its own atom) whose depth is the run's last pair; its inclusive tail is the compensated running sum of the masses
        # from the run's first pair up, and its strict tail the inclusive tail of the atom above (zero for the deepest).
        if count:
            starts = np.flatnonzero(np.concatenate(([True], values[1:] != values[:-1])))
            ends = np.append(starts[1:], count) - 1
            running = np.asarray(_kahan_running_sums(masses[::-1].tolist()), dtype=np.float64)
            tails = running[count - 1 - starts]
            depths = values[ends]
            strict = np.append(tails[1:], 0.0)
        else:
            depths = tails = strict = np.zeros(0, dtype=np.float64)
        self._depth_list = depths.tolist()
        self._depths = depths.copy()
        self._depths.flags.writeable = False
        self._inclusive = _clamp_units(tails).tolist()
        self._strict = _clamp_units(strict).tolist()

    @property
    def support_depths(self) -> np.ndarray:
        """Return the distinct supplied depths, ascending (read-only; empty for zero occurrence)."""
        return self._depths

    @property
    def rate(self) -> float:
        """Return the annualizing rate."""
        return self._rate

    @property
    def maximum_depth(self) -> float:
        """Return the retained finite ceiling, or zero for empty support."""
        return self._depth_list[-1] if self._depth_list else 0.0

    @property
    def zero_annual_mass(self) -> float:
        """Return the annual probability at zero, dry placements included: ``exp(-rate S(0))``."""
        return math.exp(-self._rate * self.survival(0.0))

    def annual_maximum_mean(self) -> float:
        """Return the mean annual maximum, ``E[M] = integral from 0 to inf of 1 - exp(-rate S(x)) dx``, exactly.

        ``S`` is the strict event survival, a step function of the atoms: on ``[d_{j-1}, d_j)`` (``d_{-1} = 0``) it is the
        inclusive tail of atom ``j``, and above the deepest atom it is zero, so the integral is the finite sum
        ``sum_j (d_j - d_{j-1}) (1 - exp(-rate inclusive_j))``, each factor by ``expm1`` and the terms by ``math.fsum``.
        Empty years and dry placements contribute a maximum of zero.

        Returns
        -------
        float
            The mean annual maximum, in the depths' units; zero for an empty support, an all-dry support or a zero rate.
        """
        terms = []
        previous = 0.0
        for depth, tail in zip(self._depth_list, self._inclusive, strict=True):
            if depth > previous:
                terms.append((depth - previous) * -math.expm1(-self._rate * tail))
            previous = depth
        return math.fsum(terms)

    def survival(self, depth: float, convention: str = "strict") -> float:
        """Return the strict or inclusive event survival at a depth; an absent event law reports zero.

        Parameters
        ----------
        depth : float
            A finite nonnegative depth.
        convention : {"strict", "inclusive"}, optional
            ``>`` or ``>=`` exceedance.

        Returns
        -------
        float
            The event survival.

        Raises
        ------
        ValueError
            For a negative or nonfinite depth or an unknown convention.
        """
        query = _depth(depth)
        strict = _convention(convention)
        index = bisect.bisect_left(self._depth_list, query)
        if index == len(self._depth_list):
            return 0.0
        return self._strict[index] if self._depth_list[index] == query and strict else self._inclusive[index]

    def annual_exceedance_probability(self, depth: float, convention: str = "strict") -> float:
        """Return the marked-Poisson annual-maximum exceedance, empty years having maximum zero.

        Parameters
        ----------
        depth : float
            A finite nonnegative depth.
        convention : {"strict", "inclusive"}, optional
            ``>`` or ``>=`` exceedance.

        Returns
        -------
        float
            The annual exceedance probability.
        """
        return self.annual_tail(self._rate, self.survival(depth, convention), float(depth), convention)

    @staticmethod
    def annual_tail(rate: float, survival: float, depth: float, convention: str) -> float:
        """Return the annualized tail shared with bulk year reweighting (the ``AnnualTail``).

        Parameters
        ----------
        rate : float
            The occurrence rate.
        survival : float
            The event survival.
        depth : float
            The depth (inclusive zero is one).
        convention : {"strict", "inclusive"}
            The exceedance convention.

        Returns
        -------
        float
            One at inclusive zero, zero at a zero rate, else ``1 - exp(-rate survival)``.
        """
        if depth == 0 and convention == "inclusive":
            return 1.0
        if rate == 0:
            return 0.0
        return _poisson_annual(rate, survival)

    def annual_quantile(self, aep: float) -> float:
        """Return the strict annual generalized inverse over the full atom support, without interpolation.

        Parameters
        ----------
        aep : float
            Annual exceedance probability in [0, 1]; zero returns the finite ceiling.

        Returns
        -------
        float
            Zero or an exact support depth.

        Raises
        ------
        ValueError
            For a probability outside [0, 1].
        """
        value = float(aep)
        if not math.isfinite(value) or value < 0 or value > 1:
            raise out_of_range("aep")
        if value >= self.annual_exceedance_probability(0.0):
            return 0.0
        lo, hi = 0, len(self._depth_list) - 1
        rate, strict, depths = self._rate, self._strict, self._depth_list
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if self.annual_tail(rate, strict[mid], depths[mid], "strict") <= value:
                hi = mid
            else:
                lo = mid + 1
        return depths[lo]

    def event_quantile(self, survival: float) -> float:
        """Return ``inf{x >= 0 : S(x) <= survival}`` on the strict event survival, without interpolation.

        Parameters
        ----------
        survival : float
            Event exceedance probability in [0, 1].

        Returns
        -------
        float
            Zero when no positive depth is needed, otherwise an exact support depth.

        Raises
        ------
        ValueError
            For a probability outside [0, 1].
        """
        value = float(survival)
        if not math.isfinite(value) or value < 0 or value > 1:
            raise out_of_range("survival")
        if not self._depth_list or value >= self.survival(0.0):
            return 0.0
        lo, hi = 0, len(self._depth_list) - 1
        strict = self._strict
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if strict[mid] <= value:
                hi = mid
            else:
                lo = mid + 1
        return self._depth_list[lo]

    def quantiles(self, aeps: object) -> np.ndarray:
        """Return the annual quantiles in caller order.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities in [0, 1].

        Returns
        -------
        numpy.ndarray
            The quantiles.
        """
        require_not_none(aeps, "aeps")
        values = np.atleast_1d(np.asarray(aeps, dtype=np.float64))
        return np.array([self.annual_quantile(a) for a in values.ravel().tolist()], dtype=np.float64)

    def copy_depth_rows(self, depths: object, convention: str = "strict") -> np.ndarray:
        """Return ``(depth, event survival, intensity, annual exceedance)`` rows, one per depth.

        Parameters
        ----------
        depths : array_like
            Finite nonnegative depths, in caller order.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(len(depths), 4)``.
        """
        values, _ = _grid(depths, convention)
        rows = np.empty((values.size, 4), dtype=np.float64)
        for i, depth in enumerate(values.tolist()):
            survival = self.survival(depth, convention)
            rows[i, 0] = depth
            rows[i, 1] = survival
            rows[i, 2] = self._rate * survival
            rows[i, 3] = self.annual_tail(self._rate, survival, depth, convention)
        return rows

    def copy_support_rows(self, start: int, count: int, convention: str = "strict") -> np.ndarray:
        """Return the depth rows of a bounded slice of the retained support.

        Parameters
        ----------
        start : int
            Zero-based support offset.
        count : int
            Number of atoms.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(count, 4)``.

        Raises
        ------
        ValueError
            For a slice outside the support.
        """
        if start < 0 or count < 0 or start > len(self._depth_list) - count:
            raise out_of_range("start")
        return self.copy_depth_rows(self._depths[start:start + count], convention)


# -- the measure under a count law ------------------------------------------------------------------

def pair_classes(reference_depths: object, boundaries: object) -> np.ndarray:
    """Return each pair's depth class by its reference-scale depth: 0 below the lowest boundary, ``c`` from ``b_c`` up.

    Parameters
    ----------
    reference_depths : array_like
        The pairs' depths at the count law's reference scale.
    boundaries : array_like
        The ascending class lower boundaries ``b_1 < ... < b_K``.

    Returns
    -------
    numpy.ndarray
        The int64 classes, ``0 .. K``.

    Examples
    --------
    >>> pair_classes([1.0, 2.0, 3.5], [2.0, 3.0]).tolist()
    [0, 1, 2]
    """
    depths = np.asarray(reference_depths, dtype=np.float64).ravel()
    bounds = np.asarray(boundaries, dtype=np.float64).ravel()
    return np.where(depths < bounds[0], 0, np.searchsorted(bounds, depths, side="right")).astype(np.int64)


def sort_permutation(keys: np.ndarray, *items: np.ndarray) -> np.ndarray:
    """Return the permutation that sorts keys ascending, in the order .NET's ``Array.Sort`` leaves ties.

    Where every run of tied keys carries equal items (each item array compared) the stable order is that order; otherwise
    the introsort is replayed on the indices (``sort_with_items``), whose permutation depends on the keys only.

    Parameters
    ----------
    keys : numpy.ndarray
        Finite float64 keys.
    *items : numpy.ndarray
        Arrays parallel to the keys.

    Returns
    -------
    numpy.ndarray
        The int64 permutation.
    """
    key_array = np.asarray(keys, dtype=np.float64)
    order = np.argsort(key_array, kind="stable")
    if key_array.size < 2:
        return order
    sorted_keys = key_array[order]
    tied = sorted_keys[1:] == sorted_keys[:-1]
    if not tied.any() or all(bool(np.all(np.asarray(item)[order][1:][tied] == np.asarray(item)[order][:-1][tied]))
                             for item in items):
        return order
    _, indices = sort_with_items(key_array, np.arange(key_array.size, dtype=np.float64))
    return indices.astype(np.int64)


class LinkedRainfallMeasure:
    """The exact atom measure read through a count law: ``AEP(x) = 1 - G(1 - S(x))``, ``G`` the count law's PGF.

    The event law is the finite atom measure of ``ExactRainfallMeasure`` (its strict and inclusive tails, bit for bit),
    and the annual link is the count model's: ``annual_aep`` of the total survival for the Poisson, negative-binomial,
    binomial and empirical families, and for the water-year-coupled family ``annual_aep_conditional`` of the survival split
    by each pair's depth class at the reference scale, ``S_c(x) = P(D > x, class c)``, the same split in every water year.
    Annual quantiles are the generalized inverse of that linked curve on the atoms, without interpolation. Without a model
    (a zero rate, or a selection-weighted replicate under the Poisson law) every read is the Poisson one of
    ``ExactRainfallMeasure``.

    Parameters
    ----------
    sorted_depths : array_like
        Depths in ascending order.
    weights : array_like
        Event masses parallel to the depths.
    rate : float
        The mean count a year that annualizes the event survival.
    model : arrival model or None
        The count law at any mean (read at ``rate``); None for the Poisson law.
    classes : array_like, optional
        Each pair's depth class (``pair_classes``), parallel to the depths; required by the water-year-coupled family.
    selection_weights : array_like, optional
        The storm selection weights the masses were built with (recorded, not read).
    """

    __slots__ = ("_base", "_model", "_class_strict", "_class_inclusive", "_selection_weights")

    def __init__(self, sorted_depths: object, weights: object, rate: float, model: Any = None, classes: object = None,
                 selection_weights: object = None) -> None:
        self._base = ExactRainfallMeasure(sorted_depths, weights, rate)
        self._model = None if model is None or float(rate) == 0.0 else model.with_mean(float(rate))
        if self._model is not None and self._model.is_poisson:
            self._model = None
        self._class_strict = self._class_inclusive = None
        if self._model is not None and self._model.family == "water-year-coupled":
            if classes is None:
                raise ValueError("The water-year-coupled law reads the survival split by depth class; give classes.")
            self._class_tails(np.asarray(sorted_depths, dtype=np.float64).ravel(),
                              np.asarray(weights, dtype=np.float64).ravel(), np.asarray(classes, dtype=np.int64).ravel())
        self._selection_weights = None if selection_weights is None else np.array(selection_weights, dtype=np.float64)

    def _class_tails(self, depths: np.ndarray, weights: np.ndarray, classes: np.ndarray) -> None:
        """Accumulate each class's strict and inclusive tails at every atom (from the deepest pair down)."""
        if classes.size != depths.size:
            raise ValueError("classes must hold one class per pair.")
        width = self._model.class_count + 1
        if classes.size and (int(classes.min()) < 0 or int(classes.max()) >= width):
            raise ValueError(f"classes must lie in 0 .. {width - 1}.")
        atoms = self._base.support_depths
        first = np.searchsorted(depths, atoms, side="left")
        after = np.searchsorted(depths, atoms, side="right")
        strict = np.zeros((atoms.size, width))
        inclusive = np.zeros((atoms.size, width))
        for c in range(width):
            mass = np.where(classes == c, weights, 0.0)
            tail = np.concatenate((np.cumsum(mass[::-1])[::-1], [0.0]))
            inclusive[:, c] = np.clip(tail[first], 0.0, 1.0)
            strict[:, c] = np.clip(tail[after], 0.0, 1.0)
        self._class_strict, self._class_inclusive = strict, inclusive

    # -- the identity of the event law --------------------------------------------------------------------------
    @property
    def base(self) -> ExactRainfallMeasure:
        """Return the Poisson-read exact measure of the same atoms."""
        return self._base

    @property
    def count_model(self) -> Any:
        """Return the count law at this measure's rate, or None for the Poisson law."""
        return self._model

    @property
    def selection_weights(self) -> np.ndarray | None:
        """Return the storm selection weights the masses were built with, or None."""
        return self._selection_weights

    @property
    def support_depths(self) -> np.ndarray:
        """Return the distinct supplied depths, ascending (read-only)."""
        return self._base.support_depths

    @property
    def rate(self) -> float:
        """Return the annualizing mean count."""
        return self._base.rate

    @property
    def maximum_depth(self) -> float:
        """Return the retained finite ceiling, or zero for empty support."""
        return self._base.maximum_depth

    @property
    def zero_annual_mass(self) -> float:
        """Return the annual probability of a maximum of zero, ``1 - AEP(0)`` under the strict convention."""
        return 1.0 - self.annual_exceedance_probability(0.0)

    def survival(self, depth: float, convention: str = "strict") -> float:
        """Return the strict or inclusive event survival at a depth.

        Parameters
        ----------
        depth : float
            A finite nonnegative depth.
        convention : {"strict", "inclusive"}, optional
            ``>`` or ``>=`` exceedance.

        Returns
        -------
        float
            The event survival.
        """
        return self._base.survival(depth, convention)

    def class_survival(self, depth: float, convention: str = "strict") -> np.ndarray:
        """Return the event survival split by depth class (the uncoupled class first), for the coupled law.

        Parameters
        ----------
        depth : float
            A finite nonnegative depth.
        convention : {"strict", "inclusive"}, optional
            ``>`` or ``>=`` exceedance.

        Returns
        -------
        numpy.ndarray
            ``S_c(x)`` per class.

        Raises
        ------
        ValueError
            Without a coupled law.
        """
        if self._class_strict is None:
            raise ValueError("The class split exists under the water-year-coupled law only.")
        query = _depth(depth)
        strict = _convention(convention)
        depths = self._base._depth_list
        index = bisect.bisect_left(depths, query)
        if index == len(depths):
            return np.zeros(self._class_strict.shape[1])
        return (self._class_strict if depths[index] == query and strict else self._class_inclusive)[index].copy()

    def _link(self, survival: float, split: np.ndarray | None) -> float:
        """Return the annual exceedance of a total survival or a class split."""
        if split is not None:
            n_w = self._model.water_years.size
            return float(self._model.annual_aep_conditional(np.broadcast_to(split, (n_w, split.size))))
        return float(self._model.annual_aep(min(survival, 1.0)))

    def _atom_aep(self, index: int, strict: bool) -> float:
        """Return the annual exceedance at atom ``index`` from its strict or inclusive tail."""
        base = self._base
        tail = (base._strict if strict else base._inclusive)[index]
        if self._model is None:
            return ExactRainfallMeasure.annual_tail(base.rate, tail, base._depth_list[index], "strict")
        split = None if self._class_strict is None else (self._class_strict if strict else self._class_inclusive)[index]
        return self._link(tail, split)

    def annual_exceedance_probability(self, depth: float, convention: str = "strict") -> float:
        """Return the annual-maximum exceedance through the count law; inclusive zero is one.

        Parameters
        ----------
        depth : float
            A finite nonnegative depth.
        convention : {"strict", "inclusive"}, optional
            ``>`` or ``>=`` exceedance.

        Returns
        -------
        float
            The annual exceedance probability.
        """
        if self._model is None:
            return self._base.annual_exceedance_probability(depth, convention)
        query = _depth(depth)
        if query == 0 and _convention(convention) is False:
            return 1.0
        split = None if self._class_strict is None else self.class_survival(query, convention)
        return self._link(self._base.survival(query, convention), split)

    def annual_quantile(self, aep: float) -> float:
        """Return the strict annual generalized inverse ``inf{x >= 0 : AEP(x) <= aep}`` over the atoms.

        Parameters
        ----------
        aep : float
            Annual exceedance probability in [0, 1]; zero returns the finite ceiling.

        Returns
        -------
        float
            Zero or an exact support depth.

        Raises
        ------
        ValueError
            For a probability outside [0, 1].
        """
        if self._model is None:
            return self._base.annual_quantile(aep)
        value = float(aep)
        if not math.isfinite(value) or value < 0 or value > 1:
            raise out_of_range("aep")
        if value >= self.annual_exceedance_probability(0.0):
            return 0.0
        lo, hi = 0, len(self._base._depth_list) - 1
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if self._atom_aep(mid, True) <= value:
                hi = mid
            else:
                lo = mid + 1
        return self._base._depth_list[lo]

    def event_quantile(self, survival: float) -> float:
        """Return ``inf{x >= 0 : S(x) <= survival}`` on the strict event survival.

        Parameters
        ----------
        survival : float
            Event exceedance probability in [0, 1].

        Returns
        -------
        float
            Zero or an exact support depth.
        """
        return self._base.event_quantile(survival)

    def quantiles(self, aeps: object) -> np.ndarray:
        """Return the annual quantiles in caller order.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities in [0, 1].

        Returns
        -------
        numpy.ndarray
            The quantiles.
        """
        require_not_none(aeps, "aeps")
        values = np.atleast_1d(np.asarray(aeps, dtype=np.float64))
        return np.array([self.annual_quantile(a) for a in values.ravel().tolist()], dtype=np.float64)

    def annual_maximum_mean(self) -> float:
        """Return the mean annual maximum, ``sum_j (d_j - d_{j-1}) AEP_j`` over the atoms' inclusive tails.

        Returns
        -------
        float
            The mean annual maximum, in the depths' units.
        """
        if self._model is None:
            return self._base.annual_maximum_mean()
        terms = []
        previous = 0.0
        for index, depth in enumerate(self._base._depth_list):
            if depth > previous:
                terms.append((depth - previous) * self._atom_aep(index, False))
            previous = depth
        return math.fsum(terms)

    def copy_depth_rows(self, depths: object, convention: str = "strict") -> np.ndarray:
        """Return ``(depth, event survival, intensity, annual exceedance)`` rows, one per depth.

        Parameters
        ----------
        depths : array_like
            Finite nonnegative depths, in caller order.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(len(depths), 4)``.
        """
        if self._model is None:
            return self._base.copy_depth_rows(depths, convention)
        values, _ = _grid(depths, convention)
        rows = np.empty((values.size, 4), dtype=np.float64)
        for i, depth in enumerate(values.tolist()):
            survival = self._base.survival(depth, convention)
            rows[i] = (depth, survival, self._base.rate * survival, self.annual_exceedance_probability(depth, convention))
        return rows

    def copy_support_rows(self, start: int, count: int, convention: str = "strict") -> np.ndarray:
        """Return the depth rows of a bounded slice of the retained support.

        Parameters
        ----------
        start : int
            Zero-based support offset.
        count : int
            Number of atoms.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(count, 4)``.

        Raises
        ------
        ValueError
            For a slice outside the support.
        """
        depths = self._base._depth_list
        if start < 0 or count < 0 or start > len(depths) - count:
            raise out_of_range("start")
        return self.copy_depth_rows(self._base.support_depths[start:start + count], convention)


# -- the curve --------------------------------------------------------------------------------------

class ExactRainfallFrequencyCurve:
    """Exact event and annual rainfall-depth curves conditional on a prepared finite storm-placement measure.

    All valid placements, zero-depth ones included, carry their nominal masses. The operative catalog
    rate is applied once; no further hit-probability factor is used. Annual maxima are zero in years
    without positive rainfall. The full atom support is retained; no interpolation or claim of
    climatological coverage is made.

    Parameters
    ----------
    depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
        Prepared whole-block or critical-duration depths and nominal pair masses.
    depth_units : str
        Declared units of the depths; no conversion is performed.
    history : stochastics.catalog.observation.CatalogObservationHistory, optional
        Explicit observation history, required for complete-year contributions.
    arrivals : arrival model, optional
        The count law (``stochastics.transposition.arrivals``) at any mean; the curve reads it at its operative rate.
        None or a Poisson model is today's Poisson curve, its fingerprint included, bit for bit.
    reference_depths : array_like, optional
        Each pair's depth at the count law's reference scale, parallel to the table's pairs, which classes the pairs of a
        water-year-coupled law (``pair_classes``); default the table's own depths (the curve is at the reference scale).

    Raises
    ------
    TypeError
        For a missing or mistyped table or units.
    ValueError
        For blank units, a history bound to another physical catalog, or reference depths of another length.
    """

    METHOD_VERSION = METHOD_VERSION
    """The exact-measure algorithm identifier."""

    QUALIFICATION_STATUS = "conditional-finite-catalog"
    """The qualification scope: sampling-uncertainty coverage is not established by exact enumeration."""

    __slots__ = ("_table", "_units", "_history", "_measure", "_fingerprint", "_arrivals", "_reference_depths",
                 "_classes")

    def __init__(self, depth_table: TranspositionDepthTable, depth_units: str,
                 history: CatalogObservationHistory | None = None, *, arrivals: Any = None,
                 reference_depths: object = None) -> None:
        require_not_none(depth_table, "depth_table")
        if not isinstance(depth_table, TranspositionDepthTable):
            raise TypeError(f"depth_table must be a TranspositionDepthTable; got {type(depth_table).__name__}.")
        require_text(depth_units, "depth_units")
        if history is not None:
            if not isinstance(history, CatalogObservationHistory):
                raise TypeError(f"history must be a CatalogObservationHistory; got {type(history).__name__}.")
            history.require_compatible(depth_table.catalog)
        self._table = depth_table
        self._units = depth_units
        self._history = history
        model = None if arrivals is None or arrivals.is_poisson else arrivals.with_mean(self.arrival_rate)
        self._arrivals = model
        reference = depth_table.depths if reference_depths is None else np.asarray(reference_depths, dtype=np.float64)
        if reference.shape != depth_table.depths.shape:
            raise ValueError(f"reference_depths must hold one depth per pair ({depth_table.depths.size}); got "
                             f"{reference.size}.")
        self._reference_depths = reference
        coupled = model is not None and model.family == "water-year-coupled"
        self._classes = pair_classes(reference, model.boundaries) if coupled else None
        if model is None:
            # Sort copies only: the prepared physical arrays stay shared and unchanged.
            sorted_depths, weights = sort_with_items(depth_table.depths, depth_table.nominal_probabilities)
            self._measure = ExactRainfallMeasure(sorted_depths, weights, self.arrival_rate)
        else:
            items = (depth_table.nominal_probabilities,) + ((self._classes,) if coupled else ())
            order = sort_permutation(depth_table.depths, *items)
            self._measure = LinkedRainfallMeasure(depth_table.depths[order], depth_table.nominal_probabilities[order],
                                                  self.arrival_rate, model,
                                                  None if not coupled else self._classes[order])
        w = BinaryHash().string(METHOD_VERSION).string(depth_table.context_fingerprint).string(depth_units)
        w.boolean(history is not None)
        if history is not None:
            w.string(history.fingerprint)
        if model is not None:
            # Only a count law other than Poisson extends the identity.
            w.string("count-law").string(model.fingerprint())
            if coupled:
                w.string(hashlib.sha256(np.ascontiguousarray(self._classes, dtype="<i8").tobytes()).hexdigest())
        self._fingerprint = w.hexdigest()

    @property
    def arrivals(self) -> Any:
        """Return the count law at the operative rate, or None for the Poisson law."""
        return self._arrivals

    @property
    def reference_depths(self) -> np.ndarray:
        """Return each pair's reference-scale depth (the table's own depths by default)."""
        return self._reference_depths

    @property
    def pair_classes(self) -> np.ndarray | None:
        """Return each pair's depth class under a water-year-coupled law, or None."""
        return self._classes

    @property
    def depth_table(self) -> TranspositionDepthTable:
        """Return the prepared depth table; rate and exposure rebinding reuses its physical arrays."""
        return self._table

    @property
    def history(self) -> CatalogObservationHistory | None:
        """Return the optional observation history."""
        return self._history

    @property
    def depth_units(self) -> str:
        """Return the declared depth units."""
        return self._units

    @property
    def measure(self) -> ExactRainfallMeasure:
        """Return the exact atom measure."""
        return self._measure

    @property
    def support_depths(self) -> np.ndarray:
        """Return the full distinct event-depth support, ascending (read-only)."""
        return self._measure.support_depths

    @property
    def maximum_depth(self) -> float:
        """Return the finite-catalog ceiling; it is not a meteorological upper bound."""
        return self._measure.maximum_depth

    @property
    def arrival_rate(self) -> float:
        """Return the operative occurrence rate before any placement thinning."""
        return self._table.catalog.operative_arrival_rate

    @property
    def zero_annual_mass(self) -> float:
        """Return the annual mass at zero: empty years and years with only dry placements."""
        return self._measure.zero_annual_mass

    def annual_maximum_mean(self) -> float:
        """Return the exact mean annual maximum of the curve (``ExactRainfallMeasure.annual_maximum_mean``).

        It is the index of an index-flood parent read on this curve: the mean of the annual maxima of the basin-average
        depth over every storm-placement pair at its nominal mass, under whatever normalization the depth table holds.

        Returns
        -------
        float
            The mean annual maximum, in ``depth_units``.
        """
        return self._measure.annual_maximum_mean()

    @property
    def fingerprint(self) -> str:
        """Return the versioned identity of the metric, probability binding, units and history."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the qualification scope (``conditional-finite-catalog``)."""
        return self.QUALIFICATION_STATUS

    def survival(self, depth: float, convention: str = "strict") -> float:
        """Return the exact event survival: the nominal pair masses above (or at) a depth.

        Parameters
        ----------
        depth : float
            A finite nonnegative depth in the declared units.
        convention : {"strict", "inclusive"}, optional
            ``>`` or ``>=`` exceedance.

        Returns
        -------
        float
            The event survival.
        """
        return self._measure.survival(depth, convention)

    def annual_exceedance_probability(self, depth: float, convention: str = "strict") -> float:
        """Return the annual-maximum exceedance, the operative rate applied exactly once.

        Parameters
        ----------
        depth : float
            A finite nonnegative depth.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention; inclusive zero is one.

        Returns
        -------
        float
            One minus the exponential of the negative exceedance intensity.
        """
        return self._measure.annual_exceedance_probability(depth, convention)

    def annual_quantile(self, aep: float) -> float:
        """Return the generalized annual quantile ``inf{x >= 0 : P(M > x) <= aep}`` without interpolation.

        Parameters
        ----------
        aep : float
            Annual exceedance probability in [0, 1]; zero returns the finite-catalog ceiling.

        Returns
        -------
        float
            Zero or an exact support depth.
        """
        return self._measure.annual_quantile(aep)

    def event_quantile(self, survival: float) -> float:
        """Return the generalized event quantile ``inf{x >= 0 : S(x) <= survival}`` without interpolation.

        Parameters
        ----------
        survival : float
            Event exceedance probability in [0, 1] over every valid placement.

        Returns
        -------
        float
            Zero or an exact support depth.
        """
        return self._measure.event_quantile(survival)

    def quantiles(self, aeps: object) -> np.ndarray:
        """Return the annual quantiles in caller order.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities.

        Returns
        -------
        numpy.ndarray
            The quantiles.
        """
        return self._measure.quantiles(aeps)

    def copy_depth_rows(self, depths: object, convention: str = "strict") -> np.ndarray:
        """Return ``(depth, event survival, exceedance intensity, annual exceedance)`` rows.

        Parameters
        ----------
        depths : array_like
            Finite nonnegative thresholds in caller order.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention; the intensity always counts qualifying storms.

        Returns
        -------
        numpy.ndarray
            Shape ``(len(depths), 4)``.
        """
        return self._measure.copy_depth_rows(depths, convention)

    def copy_support_rows(self, start: int, count: int, convention: str = "strict") -> np.ndarray:
        """Return the depth rows of a bounded slice of the full atom support.

        Parameters
        ----------
        start : int
            Zero-based support offset.
        count : int
            Number of atoms.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(count, 4)``.
        """
        return self._measure.copy_support_rows(start, count, convention)

    def copy_storm_contribution_rows(self, depths: object, convention: str = "strict") -> np.ndarray:
        """Return ``(storm index, year, exposure mass a_i, a_i u_i(q) per depth)`` rows, one per storm.

        A storm's pairs are gathered wherever they sit in the table, so the rows do not depend on the pair order.
        Numerators and exposure masses stay unnormalized. These are probability contributions over the
        storms' uniform nominal placements, not evidence that placements are independent observations. On a
        selection-weighted catalog the exposure mass is the selection rate ``a_i s_i``.

        Parameters
        ----------
        depths : array_like
            The threshold grid.
        convention : {"strict", "inclusive"}, optional
            Placement exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(storms, len(depths) + 3)``.
        """
        values, strict = _grid(depths, convention, "Depth must be finite and nonnegative.")
        thresholds = values.tolist()
        table = self._table
        storms = table.catalog.storms
        pair_storms = table.storm_indices.tolist()
        pair_depths = table.depths.tolist()
        width = len(thresholds) + 3
        result = np.zeros((len(storms), width), dtype=np.float64)
        grouped: list[list[float]] = [[] for _ in storms]
        for storm_index, depth in zip(pair_storms, pair_depths):
            grouped[storm_index].append(depth)
        for storm_index, storm in enumerate(storms):
            ordered = sorted(grouped[storm_index])
            count = len(ordered)
            mass = _ieee_divide(1.0, storm.exposure_years) * table.catalog.selection_weight(storm_index)
            row = result[storm_index]
            row[0] = storm_index
            # The year a storm starts in: the history's (calendar or water) year, the calendar year without one.
            row[1] = year_of(storm.storm_date_ticks) if self._history is None \
                else self._history.year_of_ticks(storm.storm_date_ticks)
            row[2] = mass
            for q, threshold in enumerate(thresholds):
                above = count - (bisect.bisect_right(ordered, threshold) if strict else bisect.bisect_left(ordered, threshold))
                row[3 + q] = mass * _ieee_divide(float(above), float(count))
        return result

    def copy_year_contribution_rows(self, depths: object, convention: str = "strict") -> np.ndarray:
        """Return ``(complete year, storm count, sum a_i, sum a_i u_i(q) per depth)`` rows, empty years included.

        Rows are chronological complete years; explicit unobserved gaps are omitted, never represented as
        zeros. No partial storm contribution is silently discarded.

        Parameters
        ----------
        depths : array_like
            The threshold grid.
        convention : {"strict", "inclusive"}, optional
            Placement exceedance convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(complete years, len(depths) + 3)``.

        Raises
        ------
        RuntimeError
            Without a history, or when a retained storm spans partial observation support.
        """
        history = self._history
        if history is None:
            raise RuntimeError("Explicit observation history is required for complete-year contributions.")
        year_indices = {year: i for i, year in enumerate(history.complete_years)}
        for storm in self._table.catalog.storms:
            last_year = history.year_of_ticks(add_hours(storm.storm_date_ticks, storm.steps * storm.step_hours) - 1)
            for year in range(history.year_of_ticks(storm.storm_date_ticks), last_year + 1):
                if year not in year_indices:
                    raise RuntimeError("A retained storm has partial-year support; use per-storm contributions "
                                       "with an explicit observation model.")
        storms = self.copy_storm_contribution_rows(depths, convention)
        width = storms.shape[1]
        sums = [[0.0] * width for _ in history.complete_years]
        corrections = [[0.0] * width for _ in history.complete_years]
        for i, year in enumerate(history.complete_years):
            sums[i][0] = float(year)
        for source in storms.tolist():
            target = year_indices[int(source[1])]
            row, correction = sums[target], corrections[target]
            row[1] += 1.0
            for column in range(2, width):
                row[column], correction[column] = add_compensated(row[column], correction[column], source[column])
        return np.array(sums, dtype=np.float64).reshape(len(history.complete_years), width)

    def __repr__(self) -> str:
        """Return a short description."""
        return (f"ExactRainfallFrequencyCurve(support={self.support_depths.size}, "
                f"rate={self.arrival_rate!r}, units={self._units!r})")


# -- the functional surface -------------------------------------------------------------------------

def _rainfall_convention(convention: object) -> str:
    """Resolve only explicitly supported threshold semantics."""
    if convention in EXCEEDANCE_CONVENTIONS:
        return str(convention)
    raise ValueError("convention must be strict or inclusive.")


def _rainfall_grid(values: object) -> np.ndarray:
    """Validate the shape of a query before the class validates finiteness and range."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("Rainfall queries must be one-dimensional.")
    return np.ascontiguousarray(array)


def _rainfall_metadata(curve: ExactRainfallFrequencyCurve) -> dict[str, Any]:
    """Copy the conditional-measure identity without claiming observational coverage."""
    table = curve.depth_table
    catalog = table.catalog
    duration = table.critical_duration_hours
    metadata = {
        "method_version": curve.METHOD_VERSION, "fingerprint": curve.fingerprint,
        "metric_fingerprint": table.metric_fingerprint,
        "context_fingerprint": table.context_fingerprint,
        "depth_units": curve.depth_units,
        "critical_duration_hours": None if duration is None else float(duration),
        "metric": "whole-block" if duration is None else "peak-duration",
        "arrival_rate": float(curve.arrival_rate), "hit_convention": "full-placement",
        "arrival_rate_source": ARRIVAL_RATE_SOURCE_NAMES[catalog.arrival_rate_source],
        "catalog_record_years": float(catalog.record_years),
        "exposure_sum": float(catalog.exposure_sum),
        "catalog_fingerprint": catalog.content_fingerprint,
        "maximum_depth": float(curve.maximum_depth), "zero_annual_mass": float(curve.zero_annual_mass),
        "support_count": int(curve.support_depths.size),
        "qualification_status": curve.qualification_status,
        "observation_history": None if curve.history is None else observation_history_metadata(curve.history),
    }
    if curve.arrivals is not None:
        metadata["count_law"] = curve.arrivals.provenance()
    return metadata


def prepare_exact_rainfall_curve(kernels: Any, *, depth_units: str, critical_duration_hours: float | None = None,
                                 depth_table: TranspositionDepthTable | None = None,
                                 history: CatalogObservationHistory | None = None) -> ExactRainfallFrequencyCurve:
    """Prepare an exact rainfall measure, retaining every distinct depth atom.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared storm and placement kernels.
    depth_units : str
        Declared catalog depth units; no conversion is performed.
    critical_duration_hours : float, optional
        Peak duration; ``None`` means the original whole-block depths without padding.
    depth_table : TranspositionDepthTable, optional
        A reusable table with the same metric. Rebinding validates the physical identity and refreshes
        the nominal masses after rate or exposure changes.
    history : CatalogObservationHistory, optional
        Explicit observation history for complete-year contributions.

    Returns
    -------
    ExactRainfallFrequencyCurve
        Conditional on the catalog and the nominal occurrence model; no sampling-uncertainty interval or
        coverage qualification is implied.

    Raises
    ------
    ValueError
        When the reused table's duration differs from the requested metric.
    """
    if depth_table is None:
        depth_table = TranspositionDepthTable.create(kernels, critical_duration_hours)
    else:
        duration = depth_table.critical_duration_hours
        actual = None if duration is None else float(duration)
        if actual != critical_duration_hours:
            raise ValueError("Prepared depth table duration differs from the requested metric.")
        depth_table = depth_table.rebind(kernels)
    return ExactRainfallFrequencyCurve(depth_table, depth_units, history)


def _rainfall_rows(curve: ExactRainfallFrequencyCurve, rows: np.ndarray, convention: str) -> dict[str, Any]:
    """Return four-column evaluation rows with their binding metadata."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    return {"depth": rows[:, 0], "event_survival": rows[:, 1],
            "exceedance_intensity": rows[:, 2], "annual_exceedance": rows[:, 3],
            "convention": convention, "metadata": _rainfall_metadata(curve)}


def evaluate_rainfall_curve(curve: ExactRainfallFrequencyCurve, depths: object, *,
                            convention: str = "strict") -> dict[str, Any]:
    """Evaluate exact rainfall event tails, annual intensities and annual probabilities.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The exact rainfall curve.
    depths : array_like
        One-dimensional nonnegative finite depths, in caller order.
    convention : str, default "strict"
        Strict ``>`` or inclusive ``>=`` exceedance. The inclusive annual probability at zero is one,
        since empty years have maximum zero; the event intensity still counts storms.

    Returns
    -------
    dict
        Depth, event_survival, exceedance_intensity and annual_exceedance arrays, the convention and the
        provenance metadata.
    """
    mode = _rainfall_convention(convention)
    return _rainfall_rows(curve, curve.copy_depth_rows(_rainfall_grid(depths), mode), convention)


def rainfall_quantiles(curve: ExactRainfallFrequencyCurve, aeps: object) -> dict[str, Any]:
    """Invert the full annual distribution without interpolating across depth atoms.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The exact rainfall curve.
    aeps : array_like
        One-dimensional annual exceedance probabilities in [0, 1]. Zero gives the catalog ceiling;
        empty and dry-year mass can give zero depth.

    Returns
    -------
    dict
        Aep and depth arrays with the provenance metadata. Rare probabilities keep the finite catalog
        ceiling and imply no support for climatological extrapolation.
    """
    grid = _rainfall_grid(aeps)
    return {"aep": grid.copy(), "depth": curve.quantiles(grid), "metadata": _rainfall_metadata(curve)}


def rainfall_contributions(curve: ExactRainfallFrequencyCurve, depths: object, *, by: str = "storm",
                           convention: str = "strict") -> dict[str, Any]:
    """Copy the exact unnormalized tail contributions for later observation resampling.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The exact rainfall curve.
    depths : array_like
        One-dimensional nonnegative thresholds.
    by : str, default "storm"
        Storm rows include the original year; year rows include complete observed empty years, omit
        explicit unobserved gaps, and refuse retained partial-year storms.
    convention : str, default "strict"
        Strict ``>`` or inclusive ``>=`` exceedance.

    Returns
    -------
    dict
        Unit IDs, exposure_mass, the two-dimensional tail_numerator, depths, grouping, convention and
        metadata; year rows add storm_count, storm rows add year. Divide summed numerators by summed
        exposure masses before applying the appropriate operative rate; choosing that rate for a
        replicate belongs to the resampling method, not this export.
    """
    mode = _rainfall_convention(convention)
    grid = _rainfall_grid(depths)
    if by not in ("storm", "year"):
        raise ValueError("by must be storm or year.")
    method = curve.copy_storm_contribution_rows if by == "storm" else curve.copy_year_contribution_rows
    rows = np.asarray(method(grid, mode), dtype=np.float64).reshape(-1, grid.size + 3)
    result = {"unit": rows[:, 0].astype(np.int64), "exposure_mass": rows[:, 2],
              "tail_numerator": rows[:, 3:], "depth": grid.copy(), "by": by,
              "convention": convention, "metadata": _rainfall_metadata(curve)}
    result["year" if by == "storm" else "storm_count"] = rows[:, 1].astype(np.int64)
    return result


def iter_rainfall_support(curve: ExactRainfallFrequencyCurve, *, chunk_size: int = 65536,
                          convention: str = "strict") -> Iterator[dict[str, Any]]:
    """Yield bounded bulk slices of the complete exact support in ascending depth order.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The exact rainfall curve.
    chunk_size : int, default 65536
        Positive maximum number of atoms per yielded product.
    convention : str, default "strict"
        Strict ``>`` or inclusive ``>=`` exceedance.

    Yields
    ------
    dict
        The columns and metadata of ``evaluate_rainfall_curve`` on the support.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    mode = _rainfall_convention(convention)
    count = int(curve.support_depths.size)
    for start in range(0, count, int(chunk_size)):
        yield _rainfall_rows(curve, curve.copy_support_rows(start, min(int(chunk_size), count - start), mode),
                             convention)

