"""Ensemble summaries and the expected (posterior-predictive) frequency curve.

``summarize_ensemble`` is ``Numerics.Distributions.UncertaintyAnalysisResults`` built from a parent
and a sampled ensemble, computed by Numerics: the mode curve (the parent's quantiles), the
percentile confidence intervals (type-7 percentiles of the finite sampled quantiles at each
probability) and the mean curve ``E[F(x)]`` (``ProcessMeanCurve``, the ensemble-averaged CDF on a
log-spaced grid read back at the requested probabilities). The ensemble crosses into .NET once, as
one parent clone per valid parameter row (``parameter_set_distributions``); invalid rows are null
members, which Numerics excludes.

``expected_curve`` reproduces ``PrecipitationFrequency.ExpectedCurve``: the plain simple-random
ensemble at a record length (invalid draws excluded and counted), its mean curve on an output AEP
ladder, the extrapolation gate against the fitted table's range, and the smooth GEV refit over
the ladder rows with AEP in ``[1e-7, 0.5]`` with its largest relative departure from the mean. The
refit minimizes the relative residuals (``fit_gev_to_quantiles(..., relative=True)``), so the
frequent end of a ladder whose depths span decades is honoured; a largest departure above
``REFIT_DEVIATION_WARNING_THRESHOLD`` adds a warning (the mean depths, not the refit, are the
simulation input).

The expected curve also carries its Monte Carlo standard error at each output AEP
(``monte_carlo_standard_errors``). The mean exceedance probability at a depth is the average of the ``R``
valid members' exceedance probabilities, a mean of independent draws, so its standard error is the
members' sample standard deviation over ``sqrt(R)``; the depth's standard error follows by the delta method
through the members' mean density. These are diagnostics beside the mean depths, which they never change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics._dotnet import format_g17
from stochastics.frequency._common import argument_error, null_error, require_list
from stochastics.frequency.fit import GevQuantileFitResult, fit_gev_to_quantiles
from stochastics.frequency.sampler import (
    EXPECTED_CURVE_REMEDY,
    gev_kernel_sets,
    parameter_quantiles,
    validity_mask,
)
from stochastics.frequency.tabular import EmpiricalDistribution, create_tabulated_curve
from stochastics._dotnet.netmath import _log10, _net_max, _net_min, _pow
from pynumerics.bootstrap import UncertaintyAnalysisResults
from pynumerics.distributions import GeneralizedExtremeValue, UnivariateDistribution
from pynumerics.errors import net_errors
from pynumerics.statistics import column_means, column_standard_deviations

__all__ = [
    "DEFAULT_MAXIMUM_PROBABILITY",
    "DEFAULT_MINIMUM_PROBABILITY",
    "REFIT_DEVIATION_WARNING_THRESHOLD",
    "ExpectedCurveResult",
    "UncertaintySummary",
    "default_output_aeps",
    "expected_curve",
    "mean_curve",
    "monte_carlo_standard_errors",
    "summarize_ensemble",
    "summarize_members",
]

DEFAULT_MINIMUM_PROBABILITY = 0.001
"""The non-exceedance probability of the mean-curve grid's lower end (``minProbability``)."""

DEFAULT_MAXIMUM_PROBABILITY = 1 - 1e-9
"""The non-exceedance probability of the mean-curve grid's upper end (``maxProbability``)."""

REFIT_DEVIATION_WARNING_THRESHOLD = 0.10
"""The largest relative departure of the GEV refit from the mean curve (over the refit window) that passes
without a warning: beyond it the mean curve is not GEV-shaped enough for the refit to summarize it."""


def refit_deviation_warning(maximum_deviation: float) -> str | None:
    """Return the warning for a refit departing from the mean curve beyond the threshold, or None.

    Parameters
    ----------
    maximum_deviation : float
        The refit's largest relative departure from the mean over the refit window.

    Returns
    -------
    str or None
        The warning text when ``maximum_deviation`` exceeds ``REFIT_DEVIATION_WARNING_THRESHOLD``.
    """
    if not maximum_deviation > REFIT_DEVIATION_WARNING_THRESHOLD:
        return None
    return ("Warning: The GEV refit departs from the mean curve by up to " + format_g17(maximum_deviation)
            + " (relative), more than " + format_g17(REFIT_DEVIATION_WARNING_THRESHOLD)
            + "; the refit is a poor summary of the mean curve, whose depths remain the simulation input.")

def default_output_aeps() -> np.ndarray:
    """Return the default output AEP ladder (``DefaultOutputAeps``).

    ``0.99, 0.9, 0.5`` followed by the five-per-decade ladder ``10**(-(5 + k) / 5)`` from 0.1 down
    to 1e-8: 39 values, strictly decreasing.

    Returns
    -------
    numpy.ndarray
        The ladder.

    Examples
    --------
    >>> from stochastics.frequency.expected import default_output_aeps
    >>> ladder = default_output_aeps()
    >>> ladder.size, float(ladder[0]), float(ladder[-1])
    (39, 0.99, 1e-08)
    """
    ladder = [0.99, 0.9, 0.5]
    ladder.extend(_pow(10.0, -(5.0 + k) / 5.0) for k in range(36))
    return np.array(ladder)


@dataclass(frozen=True, eq=False)
class UncertaintySummary:
    """The summary of a sampled ensemble (``UncertaintyAnalysisResults``).

    Parameters
    ----------
    parent : UnivariateDistribution
        The parent distribution.
    mode_curve : numpy.ndarray
        The parent's quantiles at the probabilities (``ModeCurve``).
    confidence_intervals : numpy.ndarray or None
        Shape ``(probabilities, 2)``: the lower and upper percentiles of the sampled quantiles.
    mean_curve : numpy.ndarray or None
        The quantiles of the ensemble-mean CDF at the probabilities (``MeanCurve``).
    parameter_sets : numpy.ndarray or None
        One parameter row per sample (NaN rows for excluded samples), when recorded.
    """

    parent: UnivariateDistribution
    mode_curve: np.ndarray
    confidence_intervals: np.ndarray | None = None
    mean_curve: np.ndarray | None = None
    parameter_sets: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for name in ("mode_curve", "confidence_intervals", "mean_curve", "parameter_sets"):
            value = getattr(self, name)
            if value is not None:
                array = np.array(value, dtype=np.float64)
                array.setflags(write=False)
                object.__setattr__(self, name, array)


def _members(parent: UnivariateDistribution, rows: np.ndarray, mask: np.ndarray) -> Any:
    """Return the ensemble as a .NET ``UnivariateDistributionBase[]``: a parent clone per valid row, null otherwise."""
    with net_errors():
        return parent.parameter_set_distributions(rows, mask)


def mean_curve(parent: UnivariateDistribution, rows: Any, valid: Any, probabilities: Any,
               minimum_probability: float = DEFAULT_MINIMUM_PROBABILITY,
               maximum_probability: float = DEFAULT_MAXIMUM_PROBABILITY) -> np.ndarray:
    """Return the quantiles of the ensemble-mean CDF (``ProcessMeanCurve``).

    Parameters
    ----------
    parent : UnivariateDistribution
        A distribution of the ensemble's family.
    rows : array_like
        The sampled parameter rows, shape ``(count, parameters)``.
    valid : array_like
        Boolean mask of the rows that form distributions (the others are excluded, as null
        samples are).
    probabilities : array_like
        The non-exceedance probabilities to evaluate, in ``[0, 1]``.
    minimum_probability : float, optional
        The probability of the grid's lower end (default 0.001).
    maximum_probability : float, optional
        The probability of the grid's upper end (default ``1 - 1e-9``).

    Returns
    -------
    numpy.ndarray
        One value per probability.

    Raises
    ------
    ValueError
        If ``probabilities`` is empty.
    RuntimeError
        If no row is valid.
    """
    values = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    mask = np.asarray(valid, dtype=bool)
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    if p.size == 0:
        raise ValueError("Probabilities cannot be null or empty.")
    if not mask.any():
        raise RuntimeError("At least one sampled distribution must be non-null.")
    results = UncertaintyAnalysisResults()
    with net_errors():
        curve = results.process_mean_curve(_members(parent, values, mask), p, float(minimum_probability),
                                           float(maximum_probability))
    return np.asarray(curve, dtype=np.float64)


def summarize_ensemble(parent: UnivariateDistribution, rows: Any, probabilities: Any, *, valid: Any = None,
                       alpha: float = 0.1, minimum_probability: float = DEFAULT_MINIMUM_PROBABILITY,
                       maximum_probability: float = DEFAULT_MAXIMUM_PROBABILITY,
                       record_parameter_sets: bool = False) -> UncertaintySummary:
    """Summarize a sampled ensemble: mode, confidence intervals, mean curve (``UncertaintyAnalysisResults``).

    Parameters
    ----------
    parent : UnivariateDistribution
        The parent distribution (its quantiles are the mode curve).
    rows : array_like
        The sampled parameter rows of the parent's family, shape ``(count, parameters)``.
    probabilities : array_like
        The non-exceedance probabilities.
    valid : array_like, optional
        Boolean mask of the rows that form distributions; None tests each row with the family's
        parameter rule.
    alpha : float, optional
        One minus the interval coverage (default 0.1: the 5th and 95th percentiles).
    minimum_probability : float, optional
        The probability of the mean-curve grid's lower end (default 0.001).
    maximum_probability : float, optional
        The probability of the mean-curve grid's upper end (default ``1 - 1e-9``).
    record_parameter_sets : bool, optional
        Whether to keep one parameter row per sample (NaN rows for excluded samples).

    Returns
    -------
    UncertaintySummary
        The summaries, aligned with ``probabilities``.

    Raises
    ------
    TypeError
        If ``parent`` is None.
    ValueError
        If ``rows`` or ``probabilities`` is empty, no row is valid, or ``alpha`` is outside (0, 1).
    RuntimeError
        If some probability has no finite sampled quantile.

    Examples
    --------
    >>> import numpy as np
    >>> from stochastics.frequency.expected import summarize_ensemble
    >>> from pynumerics.distributions import Gumbel
    >>> rows = np.array([[1000.0 + 10.0 * i, 200.0 + i] for i in range(8)])
    >>> summary = summarize_ensemble(Gumbel(1100.0, 210.0), rows, [0.5, 0.9, 0.99])
    >>> summary.confidence_intervals.shape
    (3, 2)
    """
    if parent is None:
        raise null_error("parent")
    values = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    if values.shape[0] == 0:
        raise ValueError("Sampled distributions cannot be null or empty.")
    mask = validity_mask(parent, values) if valid is None else np.asarray(valid, dtype=bool)
    if not mask.any():
        raise RuntimeError("At least one sampled distribution must be non-null.")
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    if p.size == 0:
        raise ValueError("Probabilities cannot be null or empty.")
    alpha = float(alpha)
    if alpha <= 0 or alpha >= 1:
        raise ValueError("Alpha must be between 0 and 1.")

    parameter_sets = None
    if record_parameter_sets:
        parameter_sets = values.copy()
        parameter_sets[~mask] = math.nan
    return summarize_members(parent, _members(parent, values, mask), p, alpha=alpha,
                             minimum_probability=minimum_probability, maximum_probability=maximum_probability,
                             parameter_sets=parameter_sets)


def summarize_members(parent: UnivariateDistribution, members: Any, probabilities: Any, *, alpha: float = 0.1,
                      minimum_probability: float = DEFAULT_MINIMUM_PROBABILITY,
                      maximum_probability: float = DEFAULT_MAXIMUM_PROBABILITY,
                      parameter_sets: Any = None) -> UncertaintySummary:
    """Summarize an ensemble held as Numerics distributions (``UncertaintyAnalysisResults``).

    The counterpart of ``summarize_ensemble`` for an ensemble already held as distributions, for example
    the replicates of a ``pynumerics.bootstrap`` analysis.

    Parameters
    ----------
    parent : UnivariateDistribution
        The parent distribution (its quantiles are the mode curve).
    members : sequence
        The ensemble as ``pynumerics`` returns it (``UnivariateDistribution.parameter_set_distributions`` or a
        bootstrap's replicates); missing members are excluded.
    probabilities : array_like
        The non-exceedance probabilities.
    alpha : float, optional
        One minus the interval coverage (default 0.1).
    minimum_probability : float, optional
        The probability of the mean-curve grid's lower end (default 0.001).
    maximum_probability : float, optional
        The probability of the mean-curve grid's upper end (default ``1 - 1e-9``).
    parameter_sets : array_like, optional
        One parameter row per member (NaN rows for null members) to record with the summary.

    Returns
    -------
    UncertaintySummary
        The summaries, aligned with ``probabilities``.

    Raises
    ------
    ValueError
        If ``probabilities`` is empty or ``alpha`` is outside (0, 1).
    RuntimeError
        If every member is null or some probability has no finite member quantile.
    """
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    with net_errors():
        results = UncertaintyAnalysisResults.from_ensemble(parent, members, p, float(alpha),
                                                           float(minimum_probability), float(maximum_probability))
    return UncertaintySummary(parent, results.mode_curve, results.confidence_intervals, results.mean_curve,
                              parameter_sets)


@dataclass(frozen=True)
class ExpectedCurveResult:
    """The expected curve, its smooth refit and the accounting (``ExpectedCurveResult``).

    Parameters
    ----------
    refit_xi : float
        The refit GEV location.
    refit_alpha : float
        The refit GEV scale.
    refit_kappa : float
        The refit GEV shape.
    output_aeps : tuple of float
        The output ladder, in the caller's order.
    mean_depths : tuple of float
        The expected (ensemble-mean) depth at each ladder AEP.
    failed_realizations : int
        The sampled parameter sets excluded as invalid.
    maximum_refit_relative_deviation : float
        The refit's largest relative departure from the mean over the refit window.
    warnings : tuple of str
        The warnings.
    exceedance_standard_errors : tuple of float, optional
        The Monte Carlo standard error of the mean exceedance probability at each mean depth
        (``monte_carlo_standard_errors``), aligned with ``output_aeps``; empty when not computed.
    depth_standard_errors : tuple of float, optional
        The Monte Carlo standard error of each mean depth by the delta method, in the depth's unit;
        empty when not computed.
    """

    refit_xi: float
    refit_alpha: float
    refit_kappa: float
    output_aeps: tuple[float, ...]
    mean_depths: tuple[float, ...]
    failed_realizations: int
    maximum_refit_relative_deviation: float
    warnings: tuple[str, ...] = field(default_factory=tuple)
    exceedance_standard_errors: tuple[float, ...] = field(default_factory=tuple)
    depth_standard_errors: tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Copy the sequences into tuples of floats and check the standard errors' lengths."""
        object.__setattr__(self, "output_aeps", tuple(float(v) for v in self.output_aeps))
        object.__setattr__(self, "mean_depths", tuple(float(v) for v in self.mean_depths))
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))
        for name in ("exceedance_standard_errors", "depth_standard_errors"):
            values = tuple(float(v) for v in getattr(self, name))
            if values and len(values) != len(self.output_aeps):
                raise ValueError(f"{name} must hold one value per output AEP, or none.")
            object.__setattr__(self, name, values)

    @property
    def relative_exceedance_standard_errors(self) -> tuple[float, ...]:
        """The exceedance standard error divided by the ladder AEP at each node; empty when not computed."""
        return tuple(se / aep for se, aep in zip(self.exceedance_standard_errors, self.output_aeps))

    @property
    def refit_distribution(self) -> GeneralizedExtremeValue:
        """A new GEV with the refit parameters (``RefitDistribution``)."""
        return GeneralizedExtremeValue(self.refit_xi, self.refit_alpha, self.refit_kappa)

    @property
    def tabulated_curve(self) -> EmpiricalDistribution:
        """A new tabulated curve through the (AEP, mean depth) nodes, the simulation input (``TabulatedCurve``)."""
        return create_tabulated_curve(self.output_aeps, self.mean_depths)

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a JSON-ready dictionary.

        Returns
        -------
        dict
            The fields by name.
        """
        return {"refit_xi": self.refit_xi, "refit_alpha": self.refit_alpha, "refit_kappa": self.refit_kappa,
                "output_aeps": list(self.output_aeps), "mean_depths": list(self.mean_depths),
                "failed_realizations": self.failed_realizations,
                "maximum_refit_relative_deviation": self.maximum_refit_relative_deviation,
                "warnings": list(self.warnings),
                "exceedance_standard_errors": list(self.exceedance_standard_errors),
                "depth_standard_errors": list(self.depth_standard_errors)}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExpectedCurveResult:
        """Rebuild a result from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        ExpectedCurveResult
            The result.
        """
        return cls(float(values["refit_xi"]), float(values["refit_alpha"]), float(values["refit_kappa"]),
                   values["output_aeps"], values["mean_depths"], int(values["failed_realizations"]),
                   float(values["maximum_refit_relative_deviation"]), values.get("warnings", ()),
                   values.get("exceedance_standard_errors", ()), values.get("depth_standard_errors", ()))


def monte_carlo_standard_errors(parent: UnivariateDistribution, rows: Any,
                                depths: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the Monte Carlo standard errors of an ensemble-mean (expected) curve at its depths.

    The expected curve's exceedance probability at a depth ``x`` is the mean of the members' exceedance
    probabilities, ``Gbar(x) = (1/R) sum_r G_r(x)`` with ``G_r(x) = 1 - F_r(x)`` (Numerics ``CCDF``), over
    the ``R`` valid parameter rows. With independent rows:

    - ``se_G(x) = s_G(x) / sqrt(R)``, ``s_G`` the members' sample standard deviation of ``G_r(x)``
      (RMC.Numerics ``Statistics.ColumnStandardDeviations``, divisor ``R - 1``);
    - ``se_x(x) = se_G(x) / gbar(x)``, ``gbar(x) = (1/R) sum_r g_r(x)`` the members' mean density
      (Numerics ``PDF``, ``Statistics.ColumnMeans``): the delta method through the mean CDF, whose slope
      at ``x`` is ``gbar(x)``.

    Parameters
    ----------
    parent : UnivariateDistribution
        A distribution of the rows' family.
    rows : array_like
        The valid parameter rows, shape ``(R, parameters)``, ``R`` at least 2.
    depths : array_like
        The expected curve's depths, one per node.

    Returns
    -------
    exceedance_standard_errors : numpy.ndarray
        ``se_G`` at each depth.
    depth_standard_errors : numpy.ndarray
        ``se_x`` at each depth (infinite where the mean density is zero).

    Raises
    ------
    ValueError
        If fewer than two rows are given or ``depths`` is empty.

    Notes
    -----
    The ``1 / sqrt(R)`` rate holds for independent rows: the plain simple-random kernel of
    ``expected_curve``. For Latin hypercube rows (the curve model's default draw design) the same
    formula is conservative: the Latin hypercube variance of a mean is no larger than the simple random
    one for outputs monotone in each input (McKay, Beckman and Conover, 1979) and asymptotically never
    larger for any square-integrable output (Stein, 1987).

    References: McKay, M.D., Beckman, R.J., and Conover, W.J. (1979), A comparison of three methods for
    selecting values of input variables in the analysis of output from a computer code, *Technometrics*
    21(2), 239-245, doi:10.1080/00401706.1979.10489755. Stein, M. (1987), Large sample properties of
    simulations using Latin hypercube sampling, *Technometrics* 29(2), 143-151,
    doi:10.1080/00401706.1987.10488205.

    Examples
    --------
    >>> import numpy as np
    >>> from pynumerics.distributions import GeneralizedExtremeValue
    >>> rows = np.array([[4.0, 1.0, -0.1], [4.1, 1.05, -0.12], [3.9, 0.95, -0.08]])
    >>> se_g, se_x = monte_carlo_standard_errors(GeneralizedExtremeValue(4.0, 1.0, -0.1), rows, [6.0, 9.0])
    >>> se_g.shape, se_x.shape
    ((2,), (2,))
    """
    values = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    x = np.asarray(depths, dtype=np.float64).ravel()
    if values.shape[0] < 2:
        raise ValueError("At least two valid parameter rows are needed for a standard error.")
    if x.size == 0:
        raise ValueError("depths cannot be empty.")
    probe = parent.clone()
    exceedance = np.empty((values.shape[0], x.size), dtype=np.float64)
    density = np.empty_like(exceedance)
    with net_errors():
        for index, row in enumerate(values):
            probe.set_parameters(row)
            exceedance[index] = probe.ccdf(x)
            density[index] = probe.pdf(x)
        spread, _ = column_standard_deviations(exceedance)
        slope, _ = column_means(density)
    se_exceedance = np.asarray(spread, dtype=np.float64) / math.sqrt(values.shape[0])
    slope = np.asarray(slope, dtype=np.float64)
    se_depth = np.full(x.size, math.inf)
    positive = slope > 0.0
    se_depth[positive] = se_exceedance[positive] / slope[positive]
    return se_exceedance, se_depth


def _supplied(value: float | None) -> bool:
    """Return whether a fitted-range end was supplied (None and NaN mean not supplied)."""
    return value is not None and not math.isnan(float(value))


def expected_curve(distribution: GeneralizedExtremeValue, equivalent_record_length: float = 150.0,
                   realizations: int = 10000, seed: int = 12345, output_aeps: Any = None, *,
                   allow_extrapolation_beyond_fit: bool = False, fitted_minimum_aep: float | None = None,
                   fitted_maximum_aep: float | None = None) -> ExpectedCurveResult:
    """Compute the expected (ensemble-mean) frequency curve at a record length (``ExpectedCurve``).

    The mean curve is the posterior predictive: averaging the ensemble CDFs integrates over the
    GEV's natural variability and the parameter uncertainty, so it carries the fattest tail of the
    frequency-curve summaries by design. The tabulated mean curve (``tabulated_curve``) is the
    simulation input; the GEV refit is a smooth summary for reporting.

    Parameters
    ----------
    distribution : GeneralizedExtremeValue
        The fitted GEV.
    equivalent_record_length : float, optional
        The record length in years (at least 10; default the assumed 150), for example a
        ``solve_equivalent_record_length`` result.
    realizations : int, optional
        The parameter sets (at least 100; default 10,000).
    seed : int, optional
        The positive seed (default 12345).
    output_aeps : sequence of float, optional
        The output ladder (at least three AEPs strictly inside (0, 1), distinct, any order);
        None uses ``default_output_aeps()``.
    allow_extrapolation_beyond_fit : bool, optional
        Accept a ladder beyond the fitted table's AEP range, with warnings naming the onsets;
        False refuses it.
    fitted_minimum_aep : float, optional
        The rarest AEP the fitted table covered; None (or NaN) skips the gate with a warning that
        the ladder is unchecked. Supply both ends or neither.
    fitted_maximum_aep : float, optional
        The most frequent AEP the fitted table covered.

    Returns
    -------
    ExpectedCurveResult
        The ladder, the mean depths, the refit, the failed-draw count, the refit deviation and the
        warnings.

    Raises
    ------
    TypeError
        If ``distribution`` is None or not a GEV.
    ValueError
        If the record length is below 10 years, the ladder is shorter than three rows, out of
        range or repeated, only one fitted-range end is supplied, or the ladder extends beyond the
        fitted range without ``allow_extrapolation_beyond_fit``; or on the sampler's guards.
    RuntimeError
        If the asymptotic covariance cannot be computed for the fitted shape (the message says to
        screen with the fitted distribution itself or a bootstrap-built curve, since no record
        length helps), or every sampled parameter set is invalid.

    Examples
    --------
    >>> from stochastics.frequency.expected import expected_curve
    >>> from pynumerics.distributions import GeneralizedExtremeValue
    >>> result = expected_curve(GeneralizedExtremeValue(4.0, 1.0, -0.1), 80.0, 200, 321)
    >>> len(result.mean_depths)
    39
    """
    if distribution is None:
        raise null_error("distribution")
    if not isinstance(distribution, GeneralizedExtremeValue):
        raise TypeError("distribution must be a GeneralizedExtremeValue.")
    record_length = float(equivalent_record_length)
    if math.isnan(record_length) or math.isinf(record_length) or record_length < 10.0:
        raise argument_error("The equivalent record length must be at least 10 years (the bootstrap-analysis floor).",
                             "equivalent_record_length")
    if output_aeps is None:
        ladder = default_output_aeps().tolist()
    else:
        ladder = require_list(output_aeps, 3, "output_aeps")
        for i, aep in enumerate(ladder):
            if math.isnan(aep) or aep <= 0.0 or aep >= 1.0:
                raise argument_error(f"Output AEP at index {i} must lie strictly inside (0, 1).", "output_aeps")
            if 1.0 - aep == 1.0:
                raise argument_error(f"Output AEP at index {i} is so small that 1 - AEP rounds to 1; its "
                                     "non-exceedance node cannot be represented.", "output_aeps")

    warnings: list[str] = []
    has_rare_end = _supplied(fitted_minimum_aep)
    has_frequent_end = _supplied(fitted_maximum_aep)
    if has_rare_end != has_frequent_end:
        raise argument_error("Supply both fitted-range ends or neither.", "fitted_minimum_aep")
    ladder_rare = math.inf
    ladder_frequent = 0.0
    for aep in ladder:
        ladder_rare = _net_min(ladder_rare, aep)
        ladder_frequent = _net_max(ladder_frequent, aep)
    if not has_rare_end:
        warnings.append("Warning: No fitted AEP range was supplied, so the output ladder (AEP " + format_g17(ladder_rare)
                        + " to " + format_g17(ladder_frequent) + ") is not checked for extrapolation beyond the "
                        "fitted table; supply fittedMinimumAep and fittedMaximumAep to check it.")
    else:
        rare_end = float(fitted_minimum_aep)  # type: ignore[arg-type]
        frequent_end = float(fitted_maximum_aep)  # type: ignore[arg-type]
        for value, name in ((rare_end, "fitted_minimum_aep"), (frequent_end, "fitted_maximum_aep")):
            if math.isnan(value) or value <= 0.0 or value >= 1.0:
                raise argument_error("Value must lie strictly inside (0, 1).", name)
        if rare_end >= frequent_end:
            raise argument_error("The fitted minimum AEP must be smaller than the fitted maximum AEP.",
                                 "fitted_minimum_aep")
        beyond_rare = ladder_rare < rare_end
        beyond_frequent = ladder_frequent > frequent_end
        if (beyond_rare or beyond_frequent) and not allow_extrapolation_beyond_fit:
            raise argument_error("The output ladder extends beyond the fitted AEP range [" + format_g17(rare_end)
                                 + ", " + format_g17(frequent_end) + "]; set allow_extrapolation_beyond_fit to accept "
                                 "GEV extrapolation beyond those onsets.", "output_aeps")
        if beyond_rare:
            warnings.append("Warning: The output ladder extrapolates beyond the fitted rare end; GEV extrapolation begins "
                            "at AEP " + format_g17(rare_end) + ".")
        if beyond_frequent:
            warnings.append("Warning: The output ladder extrapolates beyond the fitted frequent end; GEV extrapolation "
                            "begins at AEP " + format_g17(frequent_end) + ".")

    # Sample the ensemble, excluding invalid parameter rows honestly.
    sets = gev_kernel_sets(distribution, record_length, realizations, seed, EXPECTED_CURVE_REMEDY)
    count = int(realizations)
    mask = validity_mask(distribution, sets)
    failed = count - int(np.count_nonzero(mask))
    if failed == count:
        raise RuntimeError("Every sampled parameter set is invalid at the requested record length; the asymptotic "
                           "ensemble cannot be formed.")
    if failed * 10 > count:
        warnings.append("Warning: " + str(failed) + " of " + str(count) + " sampled parameter sets are invalid and "
                        "excluded from the ensemble mean.")

    # Grid-span diagnostic over the valid ensemble.
    valid_rows = sets[mask]
    low_quantile = math.inf
    high_quantile = -math.inf
    for low, high in zip(parameter_quantiles(distribution, valid_rows, 0.001).tolist(),
                         parameter_quantiles(distribution, valid_rows, 1.0 - 1e-9).tolist()):
        low_quantile = _net_min(low_quantile, low)
        high_quantile = _net_max(high_quantile, high)
    if low_quantile > 0.0 and _log10(high_quantile / low_quantile) > 12.0:
        warnings.append("Warning: The ensemble quantile range spans more than 12 decades; the internal mean-curve grid "
                        "resolution is thin across it.")

    # Evaluate the mean curve at the ladder (ascending non-exceedance internally).
    order = sorted(range(len(ladder)), key=lambda i: ladder[i], reverse=True)
    probabilities = [1.0 - ladder[i] for i in order]
    for k in range(1, len(order)):
        if not (probabilities[k] > probabilities[k - 1]):
            raise argument_error("Output AEPs must be distinct.", "output_aeps")
    summary = summarize_ensemble(distribution, sets, probabilities, valid=mask)
    assert summary.mean_curve is not None
    mean_depths = [0.0] * len(ladder)
    for k, i in enumerate(order):
        mean_depths[i] = float(summary.mean_curve[k])

    # Refit through the quantile fitter on the [1e-7, 0.5] window.
    window = [(aep, depth) for aep, depth in zip(ladder, mean_depths) if 1e-7 <= aep <= 0.5]
    if len(window) < 3:
        window = list(zip(ladder, mean_depths))
    refit: GevQuantileFitResult = fit_gev_to_quantiles([a for a, _ in window], [d for _, d in window],
                                                       relative=True)
    refit_distribution = refit.distribution
    maximum_deviation = 0.0
    for aep, depth in window:
        deviation = abs(float(refit_distribution.inverse_cdf(1.0 - aep)) - depth) / abs(depth)
        maximum_deviation = _net_max(maximum_deviation, deviation)
    deviation_warning = refit_deviation_warning(maximum_deviation)
    if deviation_warning is not None:
        warnings.append(deviation_warning)
    exceedance_se, depth_se = ((), ()) if valid_rows.shape[0] < 2 else monte_carlo_standard_errors(
        distribution, valid_rows, mean_depths)
    return ExpectedCurveResult(refit.xi, refit.alpha, refit.kappa, ladder, mean_depths, failed, maximum_deviation,
                               tuple(warnings), tuple(exceedance_se), tuple(depth_se))
