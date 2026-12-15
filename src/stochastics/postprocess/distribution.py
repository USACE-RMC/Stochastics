"""The response-distribution product: the distribution of a response at one fixed AEP over a recipe's events.

A single-quantile recipe (design ``rainfall-single-quantile``) routes its events at a fixed annual exceedance
probability: in ``FullUncertainty`` one event per realization, each scaled to its realization's depth quantile q*;
in ``PointEstimate`` R events of one realization, each at the point quantile. The routed responses form a sample of
the response quantile at that AEP; this module summarizes such a sample (and the depths q* themselves) as the
``stochastics.results.response-distribution`` 1.0 record: count, mean, standard deviation, skewness, kurtosis,
percentiles and a histogram.

Every statistic comes from RMC.Numerics (``pynumerics.statistics``), with these definitions:

- mean: ``Statistics.Mean`` (sequential summation); weighted, ``sum(w x) / sum(w)``.
- standard deviation: the sample standard deviation (divisor ``n - 1``), ``Statistics.StandardDeviation``.
- skewness: the bias-corrected sample skewness (the adjusted Fisher-Pearson coefficient,
  ``scipy.stats.skew(bias=False)``), ``Statistics.Skewness``.
- kurtosis: the bias-corrected sample *excess* kurtosis (0 for a normal distribution,
  ``scipy.stats.kurtosis(fisher=True, bias=False)``), ``Statistics.Kurtosis``.
- percentiles: Type 7 (``numpy.percentile(method="linear")``), ``Statistics.Percentile``.
- histogram: ``Numerics.Data.Statistics.Histogram`` with the Rice-rule bin count ``ceil(2 n^(1/3))``.

With weights, the moments are Numerics' weighted moments under reliability (importance) weights
(``WeightType.Reliability``): only relative weights matter and the bias corrections use the Kish effective sample
size ``(sum w)^2 / sum w^2`` in place of ``n``. The weighted percentiles are Numerics' weighted plotting-position
interpolation, which is arithmetically Type 7 at equal weights. The histogram counts values, unweighted.

The record's dictionary form (``ResponseDistribution.to_dict``) writes every non-finite statistic as ``None``, so it
is strict JSON; ``ResponseDistribution.from_dict`` reads ``None`` back as NaN.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pynumerics.enums import WeightType
from pynumerics.statistics import Histogram, kurtosis, mean, percentile, skewness, standard_deviation
from stochastics.recipe.model import Recipe, RecipeRows
from stochastics.recipe.single_quantile import DESIGN
from stochastics.responses.join import CHANNEL_ROUTED, join
from stochastics.responses.model import RoutedResponses

__all__ = [
    "DEFAULT_PERCENTILES",
    "RESPONSE_DISTRIBUTION_CONTRACT",
    "RESPONSE_DISTRIBUTION_VERSION",
    "ResponseDistribution",
    "rice_bin_count",
    "summarize_response_distribution",
    "summarize_single_quantile",
]

RESPONSE_DISTRIBUTION_CONTRACT = "stochastics.results.response-distribution"
"""The contract identifier of the response-distribution record."""
RESPONSE_DISTRIBUTION_VERSION = "1.0"
"""The version of the response-distribution record."""
DEFAULT_PERCENTILES = (5.0, 25.0, 50.0, 75.0, 95.0)
"""The percentiles summarized by default, in percent."""

_MAGNITUDE = "magnitude"


def _written(value: float) -> float | None:
    """Return a statistic for the dictionary form: the float, or None when it is not finite."""
    value = float(value)
    return value if np.isfinite(value) else None


def _read(value: Any) -> float:
    """Return a statistic read from the dictionary form: None reads as NaN."""
    return float("nan") if value is None else float(value)


@dataclass(frozen=True, eq=False)
class ResponseDistribution:
    """The summary of one sampled response distribution (``stochastics.results.response-distribution`` 1.0).

    Parameters
    ----------
    count : int
        The number of values.
    mean : float
        The (weighted) mean.
    standard_deviation : float
        The (weighted) sample standard deviation.
    skewness : float
        The bias-corrected sample skewness; NaN when Numerics leaves it undefined (an effective sample size
        of two or less, or a constant sample).
    kurtosis : float
        The bias-corrected sample excess kurtosis; NaN when Numerics leaves it undefined (an effective sample
        size of three or less, or a constant sample).
    percentiles : collections.abc.Mapping of float to float
        Percentile (in percent, 0 to 100) to value, in the order requested; held read-only.
    histogram_edges : numpy.ndarray
        The float64 bin edges, ascending, one more than the bins.
    histogram_counts : numpy.ndarray
        The int64 count of values in each bin; a value on an interior edge counts in the bin above it.
    """

    count: int
    mean: float
    standard_deviation: float
    skewness: float
    kurtosis: float
    percentiles: Mapping[float, float]
    histogram_edges: np.ndarray
    histogram_counts: np.ndarray

    def __post_init__(self) -> None:
        """Freeze the histogram arrays and the percentiles."""
        edges = np.array(self.histogram_edges, dtype=np.float64)
        counts = np.array(self.histogram_counts, dtype=np.int64)
        if edges.ndim != 1 or counts.ndim != 1 or edges.size != counts.size + 1:
            raise ValueError("histogram_edges must hold one more value than histogram_counts.")
        edges.flags.writeable = False
        counts.flags.writeable = False
        object.__setattr__(self, "histogram_edges", edges)
        object.__setattr__(self, "histogram_counts", counts)
        object.__setattr__(self, "percentiles",
                           MappingProxyType({float(k): float(v) for k, v in dict(self.percentiles).items()}))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Rebuild from the fields with the percentiles as a plain dict, so pickle and deepcopy work.

        Returns
        -------
        tuple
            The class and its constructor arguments.
        """
        return (type(self), (self.count, self.mean, self.standard_deviation, self.skewness, self.kurtosis,
                             dict(self.percentiles), self.histogram_edges, self.histogram_counts))

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain Python values.

        Returns
        -------
        dict
            ``contract``, ``version``, the five scalars, ``percentiles`` (a list of ``[percent, value]`` pairs in
            order), ``histogram_edges`` and ``histogram_counts`` (lists). Every non-finite statistic (for example
            the skewness of a sample of two, or the kurtosis of a constant sample) is written as ``None``, so the
            dictionary serializes as strict JSON (``json.dumps(..., allow_nan=False)``).
        """
        return {"contract": RESPONSE_DISTRIBUTION_CONTRACT, "version": RESPONSE_DISTRIBUTION_VERSION,
                "count": int(self.count), "mean": _written(self.mean),
                "standard_deviation": _written(self.standard_deviation), "skewness": _written(self.skewness),
                "kurtosis": _written(self.kurtosis),
                "percentiles": [[p, _written(v)] for p, v in self.percentiles.items()],
                "histogram_edges": self.histogram_edges.tolist(), "histogram_counts": self.histogram_counts.tolist()}

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> ResponseDistribution:
        """Read a record written by ``to_dict``; a ``None`` statistic reads as NaN.

        Parameters
        ----------
        document : collections.abc.Mapping
            The record.

        Returns
        -------
        ResponseDistribution
            The summary.

        Raises
        ------
        TypeError
            If ``document`` is not a mapping.
        ValueError
            If the contract or version differs, or a field is missing.
        """
        if not isinstance(document, Mapping):
            raise TypeError("document must be a mapping.")
        if document.get("contract") != RESPONSE_DISTRIBUTION_CONTRACT:
            raise ValueError(f"document contract must be {RESPONSE_DISTRIBUTION_CONTRACT!r}; "
                             f"got {document.get('contract')!r}.")
        if document.get("version") != RESPONSE_DISTRIBUTION_VERSION:
            raise ValueError(f"document version must be {RESPONSE_DISTRIBUTION_VERSION!r}; "
                             f"got {document.get('version')!r}.")
        try:
            return cls(count=int(document["count"]), mean=_read(document["mean"]),
                       standard_deviation=_read(document["standard_deviation"]),
                       skewness=_read(document["skewness"]), kurtosis=_read(document["kurtosis"]),
                       percentiles={float(p): _read(v) for p, v in document["percentiles"]},
                       histogram_edges=document["histogram_edges"], histogram_counts=document["histogram_counts"])
        except KeyError as error:
            raise ValueError(f"document is missing the field {error.args[0]!r}.") from None


def rice_bin_count(n: int) -> int:
    """Return the Rice-rule bin count ``ceil(2 n^(1/3))``, in exact integer arithmetic.

    Parameters
    ----------
    n : int
        The sample size, positive.

    Returns
    -------
    int
        The smallest ``k`` with ``k^3 >= 8 n``.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a positive integer; got {n!r}.")
    n = int(n)
    k = max(1, int(np.ceil(2.0 * np.cbrt(n))))
    while (k - 1) ** 3 >= 8 * n:
        k -= 1
    while k ** 3 < 8 * n:
        k += 1
    return k


def _checked_percentiles(percentiles: Sequence[float]) -> tuple[float, ...]:
    """Return the percentiles as floats, refusing a string or an empty, repeated or out-of-range request."""
    if isinstance(percentiles, (str, bytes)):
        raise TypeError(f"percentiles must be a sequence of numbers, not a string; got {percentiles!r}.")
    try:
        levels = tuple(float(p) for p in percentiles)
    except (TypeError, ValueError):
        raise ValueError("percentiles must be a sequence of numbers in [0, 100].") from None
    if not levels or len(set(levels)) != len(levels) or not all(0.0 <= p <= 100.0 for p in levels):
        raise ValueError(f"percentiles must be distinct numbers in [0, 100]; got {percentiles!r}.")
    return levels


def summarize_response_distribution(values: ArrayLike, weights: ArrayLike | None = None, *,
                                    percentiles: Sequence[float] = DEFAULT_PERCENTILES) -> ResponseDistribution:
    """Summarize a sample of a response: moments, percentiles and a Rice-rule histogram, all from Numerics.

    Parameters
    ----------
    values : array_like
        One-dimensional, nonempty, finite values.
    weights : array_like or None, optional
        Nonnegative finite weights, one per value, with a positive total: reliability (importance) weights, of
        which only the ratios matter. None weighs every value equally (the unweighted Numerics statistics).
    percentiles : sequence of float, default (5, 25, 50, 75, 95)
        Distinct percentiles in percent, 0 to 100.

    Returns
    -------
    ResponseDistribution
        The summary. The mean, the sample standard deviation (divisor ``n - 1``), the bias-corrected skewness
        and the bias-corrected excess kurtosis come from ``Statistics.Mean``, ``StandardDeviation``,
        ``Skewness`` and ``Kurtosis`` (with weights, under ``WeightType.Reliability``: the corrections use the
        Kish effective sample size); the percentiles are Type 7 (``Statistics.Percentile``, its weighted
        overload with weights); the histogram is ``Numerics.Data.Statistics.Histogram`` over the data range with
        ``ceil(2 n^(1/3))`` equal-width bins, counting values unweighted. A constant sample (every value equal,
        as in a ``PointEstimate`` single-quantile recipe's depths) has mean the value, standard deviation 0 and
        undefined (NaN) skewness and kurtosis; Numerics' formulas return floating-point noise there. Only an
        exactly constant sample is special-cased: a sample constant to within rounding still gets Numerics' values.

    Raises
    ------
    TypeError
        If ``percentiles`` is a string.
    ValueError
        If ``values`` is empty, not one-dimensional or not finite; ``weights`` differs in length, is negative or
        not finite, or totals zero; or ``percentiles`` is empty, repeated or outside [0, 100].
    """
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size == 0:
        raise ValueError("values must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"values must be finite; value {int(np.flatnonzero(~np.isfinite(data))[0])} is not.")
    levels = _checked_percentiles(percentiles)
    fractions = np.array(levels, dtype=np.float64) / 100.0
    constant = bool(np.all(data == data[0]))
    if weights is None:
        moments = (mean(data), standard_deviation(data), skewness(data), kurtosis(data)) if not constant else None
        quantiles = percentile(data, fractions)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != data.shape:
            raise ValueError("weights must hold one weight per value.")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0) or not np.any(w > 0.0):
            raise ValueError("weights must be finite and nonnegative with a positive total.")
        reliability = WeightType.RELIABILITY
        moments = (mean(data, w), standard_deviation(data, w, reliability), skewness(data, w, reliability),
                   kurtosis(data, w, reliability)) if not constant else None
        quantiles = percentile(data, fractions, w)
    if moments is None:
        # A constant sample: Numerics' moment formulas return floating-point noise here (a mean off the value in
        # the last bits, a tiny or NaN deviation, arbitrary skewness and kurtosis), so the exact values are set.
        moments = (float(data[0]), 0.0, float("nan"), float("nan"))
    lower, upper, counts = Histogram(data, rice_bin_count(data.size)).bins()
    return ResponseDistribution(count=int(data.size), mean=moments[0], standard_deviation=moments[1],
                                skewness=moments[2], kurtosis=moments[3],
                                percentiles=dict(zip(levels, (float(q) for q in np.atleast_1d(quantiles)),
                                                     strict=True)),
                                histogram_edges=np.append(lower, upper[-1]), histogram_counts=counts)


def _finite_column(name: str, values: np.ndarray, event_index: np.ndarray) -> None:
    """Refuse a response column holding a non-finite value, naming the response and the event."""
    bad = ~np.isfinite(values)
    if bad.any():
        raise ValueError(f"response {name!r} is missing or not finite for event_index "
                         f"{int(event_index[np.flatnonzero(bad)[0]])}.")


def summarize_single_quantile(recipe: Recipe, responses: RoutedResponses | Mapping[str, ArrayLike] | None = None, *,
                              percentiles: Sequence[float] = DEFAULT_PERCENTILES) -> dict[str, ResponseDistribution]:
    """Summarize a single-quantile recipe's depths q* and the responses routed from it.

    Every event of the recipe enters, weighted by its recipe weight: in ``FullUncertainty`` one event per
    realization, in ``PointEstimate`` the R events of the one realization. Events are not grouped by realization.

    Parameters
    ----------
    recipe : Recipe
        A whole, materialized recipe of design ``rainfall-single-quantile``.
    responses : RoutedResponses or collections.abc.Mapping or None, optional
        The responses: ``RoutedResponses`` routed from this recipe (joined on ``event_index`` through
        ``stochastics.responses.join``), or a mapping of response name to one value per event in the recipe's
        event order. None summarizes the depths alone.
    percentiles : sequence of float, default (5, 25, 50, 75, 95)
        Distinct percentiles in percent, 0 to 100.

    Returns
    -------
    dict of str to ResponseDistribution
        ``"magnitude"`` (the recipe's q* column) first, then each response in order (the responses' targets, or
        the mapping's keys). See ``summarize_response_distribution`` for the statistics.

    Raises
    ------
    TypeError
        If ``recipe`` is not a ``Recipe``, ``responses`` is neither ``RoutedResponses``, a mapping nor None, or
        ``percentiles`` is a string.
    ValueError
        If ``recipe`` is a rows view or its design is not ``rainfall-single-quantile``; a response is named
        ``"magnitude"``, has the wrong length, or is missing (no routed value) or not finite for any event; or the
        percentiles are invalid. A ``stochastics.responses`` join error (a ``ValueError``) propagates.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a stochastics.recipe.Recipe; got {type(recipe).__name__}.")
    if isinstance(recipe, RecipeRows):
        raise ValueError("recipe must be the whole recipe, not a rows view: the weights are the whole run's.")
    if recipe.manifest.design != DESIGN:
        raise ValueError(f"recipe design must be {DESIGN!r}; got {recipe.manifest.design!r}.")
    events = recipe.events()
    event_index = np.asarray(events["event_index"])
    weights = np.asarray(events["weight"], dtype=np.float64)
    columns: dict[str, np.ndarray] = {_MAGNITUDE: np.asarray(events[_MAGNITUDE], dtype=np.float64)}
    if isinstance(responses, RoutedResponses):
        inputs = join(recipe, responses)
        for j, target in enumerate(inputs.targets):
            if target == _MAGNITUDE:
                raise ValueError("responses must not name a target 'magnitude': the name is the depth q*.")
            routed = inputs.channel[:, j] == CHANNEL_ROUTED
            if not routed.all():
                raise ValueError(f"response {target!r} is missing or not finite for event_index "
                                 f"{int(inputs.event_index[np.flatnonzero(~routed)[0]])}.")
            column = inputs.values[:, j]
            _finite_column(target, column, inputs.event_index)
            columns[target] = column
    elif isinstance(responses, Mapping):
        for name, values in responses.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"responses keys must be nonempty strings; got {name!r}.")
            if name == _MAGNITUDE:
                raise ValueError("responses must not name a response 'magnitude': the name is the depth q*.")
            column = np.asarray(values, dtype=np.float64)
            if column.shape != event_index.shape:
                raise ValueError(f"response {name!r} must hold one value per recipe event ({event_index.size}); "
                                 f"got shape {column.shape}.")
            _finite_column(name, column, event_index)
            columns[name] = column
    elif responses is not None:
        raise TypeError("responses must be RoutedResponses, a mapping of name to per-event values, or None.")
    _finite_column(_MAGNITUDE, columns[_MAGNITUDE], event_index)
    return {name: summarize_response_distribution(column, weights, percentiles=percentiles)
            for name, column in columns.items()}
