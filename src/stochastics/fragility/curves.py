"""The response-curve record and the combinations of report RMC-TR-2026-02 (system response sampling).

A response curve gives the probability that a structure fails (or that a failure mode initiates) at a load: a pool
or stage elevation, or a percent of levee height. It is read as the cumulative distribution of the structure's
capacity, so sampling a capacity is the curve's inverse at a uniform deviate.

- ``ResponseCurve`` holds strictly increasing loads and nondecreasing probabilities in [0, 1], with linear interpolation
  inside a table (record 1.0) and exact pointwise evaluation of composed curves (record 0.1.1).
- ``ResponseCurve.inverse`` returns the lowest load whose probability reaches u, ``inf{x : F(x) >= u}``: the first
  load when u is at or below the first probability, the left edge of a plateau, and ``+inf`` (the structure
  never fails) when u exceeds the curve's top probability. A table uses the ``CurveInversion.InvertThreshold``
  interpolation ``x0 + (u - p0) * (x1 - x0) / (p1 - p0)``. A composition inverts its pointwise probability law,
  segment by segment between the union of its curves' nodes.
- ``combine_modes`` combines the failure modes of one location on the union of their nodes: De Morgan's rule
  ``1 - prod(1 - F_k)`` (report Equation 25, for unadjusted QRA and SQRA curves) or the direct sum (report Table 7,
  for adjusted LST curves).
- ``downscale`` spreads a segment curve over K breach sites, ``1 - (1 - F)^(1/K)`` (report Equation 34), so the
  union of K independent sites reproduces the segment curve.
- ``sqra_step`` builds the four-point step curve of an SQRA critical-load result (report Section 6.1).
- ``ResponseCurve.as_percent_height`` and ``ResponseCurve.as_elevation`` convert between elevation and percent of
  levee height, ``elevation = toe + (h / 100) (top - toe)`` (report Section 8.4).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynumerics.data import Linear

from stochastics._kernels.fragility import de_morgan_segment_inverse

__all__ = [
    "KINDS",
    "LOAD_UNITS",
    "COMPOSED_CURVE_VERSION",
    "RESPONSE_CURVE_CONTRACT",
    "RESPONSE_CURVE_VERSION",
    "ResponseCurve",
    "combine_modes",
    "downscale",
    "sqra_step",
]

RESPONSE_CURVE_CONTRACT = "stochastics.fragility.response-curve"
"""The contract identifier of the response-curve record."""

RESPONSE_CURVE_VERSION = "1.0"
"""The record version of an ordinary table."""

COMPOSED_CURVE_VERSION = "0.1.1"
"""The record version of a composed curve (a mode combination or a downscaled curve), which holds its source curves."""

_SETTLED = 2.0 ** -50
"""The relative step below which a segment inverse has settled."""

_NEWTON_STEPS = 12
"""The Newton steps of a composed curve's segment inverse before bisection finishes what still moves."""

KINDS = ("fragility", "system-response", "sqra-step")
"""The curve kinds: a fragility curve, a system response curve, or an SQRA critical-load step."""

LOAD_UNITS = ("ft", "m", "percent-height")
"""The load units: feet or metres of elevation or stage, or percent of levee height (0 at the toe, 100 at the top)."""

ELEVATION_UNITS = ("ft", "m")
"""The load units of an elevation or stage curve."""

COMBINE_METHODS = ("de-morgan", "sum")
"""The mode-combination methods of ``combine_modes``."""

_SUM_ROUNDING = 1e-12
"""A direct sum above 1 by no more than this is rounding and reads as 1; a larger excess is refused."""


def _frozen(values: np.ndarray) -> np.ndarray:
    values = np.array(values, dtype=np.float64, copy=True)
    values.flags.writeable = False
    return values


def _label(value: Any, name: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string; got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")
    return value


def _elevation(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number or None; got {type(value).__name__}.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return value


@dataclass(frozen=True, eq=False, init=False)
class ResponseCurve:
    """A structure's response curve: the probability of failure at each load, read as a capacity CDF.

    Parameters
    ----------
    loads : array_like
        The loads, finite and strictly increasing (at least two).
    probabilities : array_like
        The failure probabilities at the loads, nondecreasing in [0, 1].
    kind : str, optional
        One of ``KINDS`` (default ``"fragility"``).
    load_units : str
        One of ``LOAD_UNITS``.
    structure : str
        The structure (dam, levee segment or breach location) the curve belongs to.
    mode : str, optional
        The failure mode; None for a combined curve.
    toe, top : float, optional
        The levee toe and top (crest) elevations, both or neither, with ``top > toe``. On an elevation curve they
        are in ``load_units``; on a percent-height curve they are the site geometry in the elevation units named
        to ``as_elevation``.

    Raises
    ------
    TypeError
        If a label or an elevation has the wrong type.
    ValueError
        If the loads are not finite and strictly increasing, the probabilities are not nondecreasing in [0, 1],
        the lengths differ or are below two, a label is unknown or empty, or only one of ``toe`` and ``top`` is
        given or ``top <= toe``.

    Notes
    -----
    The first node can have a point mass. Failure probability is zero below the first load and
    constant above the last. A composed curve retains its input curves between the stored nodes.
    """

    loads: np.ndarray
    probabilities: np.ndarray
    kind: str
    load_units: str
    structure: str
    mode: str | None
    toe: float | None
    top: float | None
    _sources: tuple[ResponseCurve, ...] = ()
    _operation: str = ""
    _sites: int = 1
    _segments: tuple[np.ndarray, np.ndarray] | None = None
    _knot_survival: np.ndarray | None = None

    def __init__(self, loads: Any, probabilities: Any, *, kind: str = "fragility", load_units: str,
                 structure: str, mode: str | None = None, toe: float | None = None,
                 top: float | None = None) -> None:
        x = np.asarray(loads, dtype=np.float64)
        p = np.asarray(probabilities, dtype=np.float64)
        if x.ndim != 1 or p.ndim != 1:
            raise ValueError("loads and probabilities must be one-dimensional.")
        if x.size != p.size:
            raise ValueError(f"loads and probabilities must have the same length; got {x.size} and {p.size}.")
        if x.size < 2:
            raise ValueError("a response curve needs at least two nodes.")
        if not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0.0):
            raise ValueError("loads must be finite and strictly increasing.")
        if np.any(~((p >= 0.0) & (p <= 1.0))) or np.any(np.diff(p) < 0.0):
            raise ValueError("probabilities must be nondecreasing and within [0, 1].")
        if _label(kind, "kind") not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}; got {kind!r}.")
        if _label(load_units, "load_units") not in LOAD_UNITS:
            raise ValueError(f"load_units must be one of {LOAD_UNITS}; got {load_units!r}.")
        _label(structure, "structure")
        _label(mode, "mode", optional=True)
        toe = _elevation(toe, "toe")
        top = _elevation(top, "top")
        if (toe is None) != (top is None):
            raise ValueError("toe and top must be given together.")
        if toe is not None and not top > toe:
            raise ValueError(f"top must exceed toe; got toe {toe!r} and top {top!r}.")
        for name, value in (("loads", _frozen(x)), ("probabilities", _frozen(p)), ("kind", kind),
                            ("load_units", load_units), ("structure", structure), ("mode", mode), ("toe", toe),
                            ("top", top)):
            object.__setattr__(self, name, value)

    def _labels(self) -> tuple:
        return (self.kind, self.load_units, self.structure, self.mode, self.toe, self.top,
                self._operation, self._sites, self._sources)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ResponseCurve):
            return NotImplemented
        return (self._labels() == other._labels() and self.loads.tobytes() == other.loads.tobytes()
                and self.probabilities.tobytes() == other.probabilities.tobytes())

    def __hash__(self) -> int:
        return hash((self._labels(), self.loads.tobytes(), self.probabilities.tobytes()))

    def _replace(self, **changes: Any) -> ResponseCurve:
        if self._sources:
            if changes.get("load_units") == "percent-height":
                parts = tuple(curve.as_percent_height() for curve in self._sources)
            else:
                parts = tuple(curve.as_elevation(changes["load_units"], toe=changes["toe"], top=changes["top"])
                              for curve in self._sources)
            return _compose(parts, self._operation, self._sites)
        fields = {"loads": self.loads, "probabilities": self.probabilities, "kind": self.kind,
                  "load_units": self.load_units, "structure": self.structure, "mode": self.mode, "toe": self.toe,
                  "top": self.top} | changes
        return ResponseCurve(fields.pop("loads"), fields.pop("probabilities"), **fields)

    def probability(self, loads: Any) -> np.ndarray:
        """Return the failure probability at each load (zero below the first load).

        Parameters
        ----------
        loads : array_like
            The loads, finite.

        Returns
        -------
        numpy.ndarray
            The probabilities, float64, with the shape of ``loads``.

        Raises
        ------
        ValueError
            If a load is not finite.
        """
        points = np.asarray(loads, dtype=np.float64)
        if not np.all(np.isfinite(points)):
            raise ValueError("loads must be finite.")
        if self._sources:
            return _combined_probability(self._sources, self._operation, self._sites, points)
        values = np.asarray(Linear(self.loads, self.probabilities).interpolate(points.ravel()), dtype=np.float64)
        return np.where(points < self.loads[0], 0.0, values.reshape(points.shape))

    def inverse(self, u: Any) -> np.ndarray:
        """Return the capacity at each uniform deviate: the lowest load whose probability reaches u.

        Parameters
        ----------
        u : array_like
            Uniform deviates in [0, 1].

        Returns
        -------
        numpy.ndarray
            The loads, float64, with the shape of ``u``: the first load where u is at or below the first
            probability, the left edge of a plateau whose probability equals u, linear interpolation between the
            bracketing nodes, and ``+inf`` where u exceeds the top probability (the structure never fails).

        Raises
        ------
        ValueError
            If a deviate is NaN or outside [0, 1].

        Notes
        -----
        Compositions invert their pointwise law, with the same left-edge and nonfailure conventions.
        For a table the ``CurveInversion.InvertThreshold`` semantics and arithmetic apply: the bracketing
        node is the first one whose probability is at or above u (a stable left search), and the load is
        ``x0 + (u - p0) * (x1 - x0) / (p1 - p0)``. ``OrderedPairedData.GetXFromY`` (and a swapped ``Linear``) are
        not used, because a curve with tied probabilities is not a valid interpolation table.
        """
        values = np.asarray(u, dtype=np.float64)
        flat = values.ravel()
        if np.any(~((flat >= 0.0) & (flat <= 1.0))):
            raise ValueError("u must be uniform deviates within [0, 1].")
        if self._sources:
            return self._composed_inverse(flat).reshape(values.shape)
        x, p = self.loads, self.probabilities
        result = np.full(flat.shape, np.inf)
        index = np.searchsorted(p, flat, side="left")
        first = flat <= p[0]
        result[first] = x[0]
        inner = ~first & (index < p.size)
        upper = index[inner]
        lower = upper - 1
        result[inner] = x[lower] + (flat[inner] - p[lower]) * (x[upper] - x[lower]) / (p[upper] - p[lower])
        return result.reshape(values.shape)

    def _composed_inverse(self, target: np.ndarray, complement: np.ndarray | None = None) -> np.ndarray:
        """Left inverse of a composition on the union of knots, including jumps and flat stretches.

        ``target`` is the probability to reach. ``complement`` is the survival ``1 - target`` where a caller knows
        it more closely than the subtraction (a downscaled curve inverting its segment curve); a De Morgan
        combination of tables then reads the upper half of its range on the survival side, where a probability
        near one keeps its digits. Without it every decision is made on the probabilities, so a deviate equal to
        a knot's probability returns that knot.
        """
        x, p = self.loads, self.probabilities
        result = np.full(target.shape, np.inf)
        index = np.searchsorted(p, target, side="left")
        first = target <= p[0]
        upper = np.zeros(target.shape, dtype=bool)
        if complement is None:
            complement = 1.0 - target
        elif self._knot_survival is not None:
            upper = target > 0.5
            index[upper] = np.searchsorted(-self._knot_survival, -complement[upper], side="left")
            first = np.where(upper, complement >= self._knot_survival[0], first)
        result[first] = x[0]
        inner = np.flatnonzero(~first & (index < p.size))
        right = index[inner]
        result[inner] = x[right]
        between = target[inner] < p[right]
        if upper.any():
            between = np.where(upper[inner], complement[inner] > self._knot_survival[right], between)
        rows, right = inner[between], right[between]
        if not rows.size:
            return result
        low, high = x[right - 1], x[right]
        if self._operation == "downscale":
            # U_site -> F_segment through the log survival, which keeps both a small probability and a small
            # survival; the segment curve inverts itself.
            source = self._sources[0]
            with np.errstate(divide="ignore"):
                log_survival = self._sites * np.where(target[rows] <= 0.5, np.log1p(-target[rows]),
                                                      np.log(complement[rows]))
            mapped = -np.expm1(log_survival)
            capacity = source._composed_inverse(mapped, np.exp(log_survival)) if source._sources \
                else source.inverse(np.minimum(mapped, source.probabilities[-1]))
            result[rows] = np.clip(capacity, low, high)
        elif self._segments is not None:
            result[rows] = self._segment_inverse(target[rows], complement[rows], upper[rows], right - 1)
        else:
            # A nested law with no closed form on a segment. Bisection keeps the first qualifying load, even
            # where interpolating an inverse would smear a jump. Capacities repeat over the storms of a year,
            # so each distinct quantile is solved once.
            wanted, positions = np.unique(target[rows], return_inverse=True)
            one = np.unique(positions, return_index=True)[1]
            lo, hi = low[one], high[one]
            while True:
                mid = lo * .5 + hi * .5
                if not np.any((lo < mid) & (mid < hi)):
                    break
                hit = self.probability(mid) >= wanted
                hi = np.where(hit, mid, hi)
                lo = np.where(hit, lo, mid)
            result[rows] = hi[positions]
        return result

    def _segment_inverse(self, target: np.ndarray, complement: np.ndarray, upper: np.ndarray,
                         segment: np.ndarray) -> np.ndarray:
        """Invert a combination of tabulated modes inside the segments that start at the knots ``segment``.

        Every mode is linear inside a segment, so the direct sum is linear there and De Morgan's rule is a
        concave increasing product, solved by the compiled Newton iteration of
        ``stochastics._kernels.fragility``; ``upper`` marks the deviates read on the survival side. A deviate
        above the segment's left limit at its end is the jump of a mode that starts there, and reads as the end.
        """
        start, end = self._segments
        if self._operation == "de-morgan":
            out = np.empty(target.size)
            de_morgan_segment_inverse(target, complement, upper, segment, start, end, self.loads, _SETTLED,
                                      _NEWTON_STEPS, out)
            return out
        x0, x1 = self.loads[segment], self.loads[segment + 1]
        base, slope = np.zeros(target.size), np.zeros(target.size)
        for a, e in zip(start, end, strict=True):
            base += a[segment]
            slope += e[segment] - a[segment]
        inside = (slope > 0.0) & (target <= base + slope)
        t = np.where(inside, (target - base) / np.where(inside, slope, 1.0), 1.0)
        return np.where(t >= 1.0, x1, np.minimum(x0 + t * (x1 - x0), x1))

    def as_percent_height(self) -> ResponseCurve:
        """Return the curve with its loads in percent of levee height, ``100 (x - toe) / (top - toe)``.

        Returns
        -------
        ResponseCurve
            The same probabilities at percent-height loads; ``toe`` and ``top`` are kept as the site geometry.

        Raises
        ------
        ValueError
            If the curve is not an elevation curve or has no ``toe`` and ``top``.
        """
        if self.load_units not in ELEVATION_UNITS:
            raise ValueError(f"as_percent_height needs an elevation curve; load_units is {self.load_units!r}.")
        if self.toe is None or self.top is None:
            raise ValueError("as_percent_height needs the toe and top elevations.")
        loads = 100.0 * (self.loads - self.toe) / (self.top - self.toe)
        return self._replace(loads=loads, load_units="percent-height")

    def as_elevation(self, units: str, *, toe: float | None = None, top: float | None = None) -> ResponseCurve:
        """Return a percent-height curve at a site's elevations, ``toe + (h / 100) (top - toe)``.

        Parameters
        ----------
        units : str
            The elevation units of ``toe`` and ``top`` and of the result, ``"ft"`` or ``"m"``.
        toe, top : float, optional
            The site's toe and top elevations; by default the curve's own.

        Returns
        -------
        ResponseCurve
            The same probabilities at elevation loads, carrying the site's ``toe`` and ``top``.

        Raises
        ------
        ValueError
            If the curve is not a percent-height curve, ``units`` is not an elevation unit, or no toe and top are
            given or stored.
        """
        if self.load_units != "percent-height":
            raise ValueError(f"as_elevation needs a percent-height curve; load_units is {self.load_units!r}.")
        if units not in ELEVATION_UNITS:
            raise ValueError(f"units must be one of {ELEVATION_UNITS}; got {units!r}.")
        toe = self.toe if toe is None else _elevation(toe, "toe")
        top = self.top if top is None else _elevation(top, "top")
        if toe is None or top is None:
            raise ValueError("as_elevation needs the toe and top elevations.")
        if not top > toe:
            raise ValueError(f"top must exceed toe; got toe {toe!r} and top {top!r}.")
        loads = toe + self.loads / 100.0 * (top - toe)
        return self._replace(loads=loads, load_units=units, toe=toe, top=top)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready ``stochastics.fragility.response-curve`` record.

        Returns
        -------
        dict
            The contract, version, labels, ``toe`` and ``top`` (None when absent) and the loads and
            probabilities as lists of floats for a table (1.0). A composition (0.1.1) records its operation,
            site count and original curves so the exact interpolation rule survives a round trip.
        """
        if self._sources:
            # A table alone cannot encode a product of piecewise linear survivals.
            return {"contract": RESPONSE_CURVE_CONTRACT, "version": COMPOSED_CURVE_VERSION, "operation": self._operation,
                    "sites": self._sites, "curves": [curve.to_dict() for curve in self._sources]}
        return {
            "contract": RESPONSE_CURVE_CONTRACT,
            "version": RESPONSE_CURVE_VERSION,
            "kind": self.kind,
            "load_units": self.load_units,
            "structure": self.structure,
            "mode": self.mode,
            "toe": self.toe,
            "top": self.top,
            "loads": [float(value) for value in self.loads],
            "probabilities": [float(value) for value in self.probabilities],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ResponseCurve:
        """Read a record written by ``to_dict``.

        Parameters
        ----------
        payload : Mapping
            The record.

        Returns
        -------
        ResponseCurve
            The curve.

        Raises
        ------
        TypeError
            If ``payload`` is not a mapping.
        ValueError
            If the contract or version differs, a field is missing, or the curve is invalid.
        """
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping.")
        if payload.get("contract") != RESPONSE_CURVE_CONTRACT:
            raise ValueError(f"payload contract must be {RESPONSE_CURVE_CONTRACT!r}; got {payload.get('contract')!r}.")
        if payload.get("version") == COMPOSED_CURVE_VERSION:
            parts = payload.get("curves")
            if not isinstance(parts, (list, tuple)) or not parts:
                raise ValueError("A composed curve needs its source curves.")
            curves = tuple(cls.from_dict(part) for part in parts)
            operation = payload.get("operation")
            sites = payload.get("sites")
            if isinstance(sites, bool) or not isinstance(sites, numbers.Integral) or sites < 1:
                raise ValueError("A composed curve needs a positive integer in sites.")
            if operation == "downscale" and len(curves) == 1:
                return downscale(curves[0], sites)
            if operation in COMBINE_METHODS and sites == 1:
                return combine_modes(curves, method=operation)
            raise ValueError("Invalid composed curve operation or site count.")
        if payload.get("version") != RESPONSE_CURVE_VERSION:
            raise ValueError(f"payload version must be {RESPONSE_CURVE_VERSION!r} (a table) or "
                             f"{COMPOSED_CURVE_VERSION!r} (a composition); got {payload.get('version')!r}.")
        try:
            return cls(payload["loads"], payload["probabilities"], kind=payload["kind"],
                       load_units=payload["load_units"], structure=payload["structure"], mode=payload["mode"],
                       toe=payload["toe"], top=payload["top"])
        except KeyError as error:
            raise ValueError(f"payload lacks the field {error.args[0]!r}.") from None


def _log_survival(curve: ResponseCurve, loads: np.ndarray) -> np.ndarray:
    """Keep the survival of nested independent modes even if their CDF rounds to one."""
    if curve._operation in ("de-morgan", "downscale"):
        return sum(_log_survival(item, loads) for item in curve._sources) / curve._sites
    p = (curve.probability(loads) if curve._sources else
         np.interp(loads, curve.loads, curve.probabilities, left=0.0))
    return np.log1p(-p)


def _combined_probability(curves: tuple[ResponseCurve, ...], method: str, sites: int,
                          loads: np.ndarray) -> np.ndarray:
    """Evaluate each component at the actual load before combining it."""
    if method == "sum":
        values = sum(curve.probability(loads) for curve in curves)
        if np.any(values > 1.0 + _SUM_ROUNDING):
            raise ValueError(f"the direct sum exceeds 1 (maximum {float(np.max(values))!r}); the curves "
                             "are not additive.")
        return np.minimum(values, 1.0)
    with np.errstate(divide="ignore"):
        # Subtracting from zero keeps a zero probability positive.
        return 0.0 - np.expm1(sum(_log_survival(curve, loads) for curve in curves) / sites)


def _compose(curves: tuple[ResponseCurve, ...], method: str, sites: int = 1) -> ResponseCurve:
    """Keep the original laws as well as the public table of knot values."""
    first = curves[0]
    loads = np.unique(np.concatenate([curve.loads for curve in curves]))
    result = ResponseCurve(loads, _combined_probability(curves, method, sites, loads), kind=first.kind,
                           load_units=first.load_units, structure=first.structure, toe=first.toe, top=first.top,
                           mode=first.mode if method == "downscale" else None)
    object.__setattr__(result, "_operation", method)
    object.__setattr__(result, "_sources", curves)
    object.__setattr__(result, "_sites", sites)
    tables = None if method == "downscale" else _tables(curves, method)
    if tables is not None:
        # Each table's probability at a segment's start and its left limit at the segment's end: zero until the
        # table's first load, where a positive first probability is a jump.
        at = [np.interp(loads, table.loads, table.probabilities, left=0.0) for table in tables]
        ends = [np.where(loads[:-1] >= table.loads[0], value[1:], 0.0) for table, value in zip(tables, at, strict=True)]
        object.__setattr__(result, "_segments", (np.array([value[:-1] for value in at]), np.array(ends)))
        if method == "de-morgan":
            survival = np.ones(loads.size)
            for value in at:
                survival = survival * (1.0 - value)
            object.__setattr__(result, "_knot_survival", survival)
    return result


def _tables(curves: tuple[ResponseCurve, ...], method: str) -> tuple[ResponseCurve, ...] | None:
    """Return the tabulated curves a combination reduces, or None where a nested law is not one of them.

    De Morgan's rule over De Morgan combinations is one product over all their tables. Any other nesting has no
    closed form inside a segment.
    """
    tables: list[ResponseCurve] = []
    for curve in curves:
        if not curve._sources:
            tables.append(curve)
            continue
        inner = _tables(curve._sources, method) if method == curve._operation == "de-morgan" else None
        if inner is None:
            return None
        tables.extend(inner)
    return tuple(tables)


def combine_modes(curves: Sequence[ResponseCurve], *, method: str = "de-morgan") -> ResponseCurve:
    """Combine the failure modes of one location into one curve on the union of their nodes.

    Parameters
    ----------
    curves : sequence of ResponseCurve
        The modes' curves: one structure, one ``load_units``, one ``kind`` and one ``toe`` and ``top``.
    method : str, optional
        ``"de-morgan"`` (default): ``1 - prod_k (1 - F_k)``, independent modes, for unadjusted QRA and SQRA curves
        (report Equation 25; competing risks gives the same curve). ``"sum"``: ``sum_k F_k``, for adjusted LST
        curves (report Table 7).

    Returns
    -------
    ResponseCurve
        The combined curve (``mode`` None) at the sorted union of the curves' loads; each curve is evaluated there
        by ``ResponseCurve.probability`` and the modes are reduced in the given order.

    Raises
    ------
    TypeError
        If ``curves`` is not a sequence of ``ResponseCurve``.
    ValueError
        If ``curves`` is empty, ``method`` is unknown, the curves differ in structure, units, kind or geometry, or
        a direct sum exceeds 1 by more than rounding.

    Notes
    -----
    The source curves are evaluated at each query load before the probabilities are combined.
    A direct sum that exceeds 1 is refused. An excess within 1e-12 is rounding and reads as 1.
    """
    if isinstance(curves, (str, bytes)) or not isinstance(curves, Sequence):
        raise TypeError("curves must be a sequence of ResponseCurve.")
    if not curves:
        raise ValueError("curves must hold at least one curve.")
    if any(not isinstance(curve, ResponseCurve) for curve in curves):
        raise TypeError("curves must be a sequence of ResponseCurve.")
    if method not in COMBINE_METHODS:
        raise ValueError(f"method must be one of {COMBINE_METHODS}; got {method!r}.")
    for name in ("structure", "load_units", "kind", "toe", "top"):
        values = {getattr(curve, name) for curve in curves}
        if len(values) > 1:
            raise ValueError(f"curves must share one {name}; got {sorted(map(str, values))}.")
    return _compose(tuple(curves), method)


def downscale(curve: ResponseCurve, sites: int) -> ResponseCurve:
    """Return the per-site curve of a segment curve spread over K breach sites, ``1 - (1 - F)^(1/K)``.

    Parameters
    ----------
    curve : ResponseCurve
        The segment curve (report Section 8, Method 2; percent of levee height is the usual load).
    sites : int
        The number of breach sites K, at least 1.

    Returns
    -------
    ResponseCurve
        The site curve at each load, evaluated as ``-expm1(log1p(-F) / K)``. At equal loads, the probability
        that at least one of K independent sites fails is the segment probability, ``1 - (1 - F_K)^K = F``.
        K = 1 returns the original curve.

    Raises
    ------
    TypeError
        If ``curve`` is not a ``ResponseCurve`` or ``sites`` is not an int.
    ValueError
        If ``sites`` is below 1.
    """
    if not isinstance(curve, ResponseCurve):
        raise TypeError(f"curve must be a ResponseCurve; got {type(curve).__name__}.")
    if isinstance(sites, bool) or not isinstance(sites, numbers.Integral):
        raise TypeError(f"sites must be an int; got {type(sites).__name__}.")
    if sites < 1:
        raise ValueError(f"sites must be at least 1; got {sites}.")
    return curve if sites == 1 else _compose((curve,), "downscale", int(sites))


def sqra_step(critical_load: float, conditional_probability: float, maximum_load: float, *, epsilon: float,
              load_units: str, structure: str, mode: str | None = None, minimum_load: float = 0.0) -> ResponseCurve:
    """Return the four-point step curve of an SQRA critical-load result (report Section 6.1).

    Parameters
    ----------
    critical_load : float
        The critical load s_c.
    conditional_probability : float
        The probability of failure at and above s_c, in [0, 1]: the assessed annual failure probability over the
        annual exceedance probability of s_c (report Equation 19).
    maximum_load : float
        The largest load s_max (the maximum pool), above s_c.
    epsilon : float
        The small positive offset of the step's foot, s_c - epsilon.
    load_units : str
        One of ``LOAD_UNITS``.
    structure : str
        The structure.
    mode : str, optional
        The failure mode.
    minimum_load : float, optional
        The first load (default 0), below s_c - epsilon.

    Returns
    -------
    ResponseCurve
        The ``sqra-step`` curve (minimum_load, 0), (s_c - epsilon, 0), (s_c, p), (s_max, p). Sampled through
        ``ResponseCurve.inverse`` it fails with probability p in any year whose load reaches s_c and never fails
        when u exceeds p (the Bernoulli form of the report's Algorithm 4).

    Raises
    ------
    ValueError
        If a load is not finite, the loads are not in increasing order, ``epsilon`` is not positive, or
        ``conditional_probability`` is outside [0, 1].
    """
    values = {"critical_load": critical_load, "maximum_load": maximum_load, "epsilon": epsilon,
              "minimum_load": minimum_load, "conditional_probability": conditional_probability}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number; got {value!r}.")
    if not 0.0 <= conditional_probability <= 1.0:
        raise ValueError(f"conditional_probability must be within [0, 1]; got {conditional_probability!r}.")
    if not epsilon > 0.0:
        raise ValueError(f"epsilon must be positive; got {epsilon!r}.")
    foot = critical_load - epsilon
    if not minimum_load < foot:
        raise ValueError(f"minimum_load must be below critical_load - epsilon; got {minimum_load!r} and {foot!r}.")
    if not maximum_load > critical_load:
        raise ValueError(f"maximum_load must exceed critical_load; got {maximum_load!r} and {critical_load!r}.")
    p = float(conditional_probability)
    return ResponseCurve([minimum_load, foot, critical_load, maximum_load], [0.0, 0.0, p, p], kind="sqra-step",
                         load_units=load_units, structure=structure, mode=mode)
