"""Parameter-set draws from the asymptotic normal of a frequency curve's parent (``FrequencyParameterSampler``).

The one sampler behind the frequency-curve estimate and the Atlas 14 width-matching record-length
solve, on RMC.Numerics (the multivariate normal, the
maximum-likelihood covariance, the link functions, the matrix product and the regularization are
Numerics members, through ``pynumerics``):

- **every cell**: a unit draw ``d`` of ``MultivariateNormal(0, V)`` (``GenerateRandomValues`` for
  simple random, ``LatinHypercubeRandomValues`` for the Latin hypercube, both at ``(count, seed)``)
  mapped to ``eta = centre + d / sqrt(n)``; the plain method uses ``centre = theta`` and
  ``V = Sigma(1)``, ``Sigma(1)`` being the parent's unit-sample maximum-likelihood covariance (one
  unit draw serves every record length; drawing ``MultivariateNormal(theta, Sigma(1) / n)`` per
  record length is equal in distribution but not bit for bit), the linked method (GEV only) works in link space, identity on location
  and shape and log on scale: ``centre = (xi, log alpha, kappa)``,
  ``V = make_symmetric_positive_definite(G Sigma(1) G^T)`` with ``G = diag(1, 1 / alpha, 1)`` the
  ``LinkController`` Jacobian and the product ``Matrix.Multiply``, and ``alpha = exp(eta_2)`` on the
  way back (``LogLink.InverseLink`` is ``Math.Exp``, the C runtime's ``exp``).

The standard-normal draws depend only on the seed and the count, never on ``n``: calls at different
record lengths with the same seed reuse the same draws (the common-random-number property that
makes the record-length solve's width smooth in ``n``). ``ParameterSampler`` holds the unit draws
once and maps them to any record length (redrawing gives the same unit sample on every call);
``sample_parameter_sets`` is a single draw.

RMC.Numerics reads a uniform of exactly zero (one generator output in ``2**32``) as a standard normal of -38.47. A
seed whose draw would hold one gives way to ``derive_seed(seed, "frequency.parameter-sampler/again")``; every other
seed draws as it is.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from stochastics._dotnet import format_g17
from stochastics.frequency._common import argument_error, null_error, require_finite_positive
from stochastics.frequency.enums import FrequencyUncertaintyMethod, ParameterDrawDesign
from stochastics._dotnet.netmath import _exp, _map, _sqrt
from stochastics.random import _seed_without_zero, _zero_latin_hypercube, _zero_uniform
from pynumerics.functions import LinkController
from pynumerics.linalg import Matrix, make_symmetric_positive_definite
from pynumerics.multivariate import MultivariateNormal
from pynumerics.distributions import create_distribution, GeneralizedExtremeValue, LogNormal, LogPearsonTypeIII, UnivariateDistribution
from pynumerics.errors import net_errors

__all__ = [
    "EXPECTED_CURVE_REMEDY",
    "GEV_SAMPLING_REMEDY",
    "MINIMUM_COUNT",
    "SAMPLER_REMEDY",
    "ParameterSampler",
    "coerce_draw_design",
    "coerce_method",
    "describe_parent",
    "distribution_from_record",
    "distribution_record",
    "family_distribution",
    "gev_kernel_sets",
    "parameter_quantiles",
    "sample_gev_parameter_sets",
    "sample_parameter_sets",
    "validity_mask",
]

MINIMUM_COUNT = 100
"""The fewest parameter sets a draw may request (``FrequencyParameterSampler.MinimumCount``)."""

SAMPLER_REMEDY = "Draw the parameter sets by a parametric bootstrap of the parent distribution instead."
"""The remedy ``FrequencyCurve.SampleParameterSets`` appends to a covariance failure."""

_AGAIN = "frequency.parameter-sampler"
"""The name the successor of a seed that would draw a zero uniform derives from."""


def coerce_method(method: FrequencyUncertaintyMethod | str) -> FrequencyUncertaintyMethod:
    """Return a ``FrequencyUncertaintyMethod`` from a member or its member name.

    Parameters
    ----------
    method : FrequencyUncertaintyMethod or str
        The method, or its value (``"AsymptoticNormal"``, ``"LinkedAsymptoticNormal"``, ``"Bootstrap"``).

    Returns
    -------
    FrequencyUncertaintyMethod
        The member.

    Raises
    ------
    ValueError
        If the name is not a member's value.
    """
    if isinstance(method, FrequencyUncertaintyMethod):
        return method
    try:
        return FrequencyUncertaintyMethod(method)
    except ValueError:
        raise ValueError(f"method must be one of {[m.value for m in FrequencyUncertaintyMethod]}; "
                         f"got {method!r}.") from None


def coerce_draw_design(design: ParameterDrawDesign | str) -> ParameterDrawDesign:
    """Return a ``ParameterDrawDesign`` from a member or its member name.

    Parameters
    ----------
    design : ParameterDrawDesign or str
        The design, or its value (``"SimpleRandom"``, ``"LatinHypercube"``).

    Returns
    -------
    ParameterDrawDesign
        The member.

    Raises
    ------
    ValueError
        If the name is not a member's value.
    """
    if isinstance(design, ParameterDrawDesign):
        return design
    try:
        return ParameterDrawDesign(design)
    except ValueError:
        raise ValueError(f"draw_design must be one of {[d.value for d in ParameterDrawDesign]}; "
                         f"got {design!r}.") from None


def describe_parent(parent: UnivariateDistribution) -> str:
    """Describe a parent for messages: ``"fitted GEV (Hosking shape k)"`` or ``"fitted <family> distribution"``.

    Parameters
    ----------
    parent : UnivariateDistribution
        The parent distribution.

    Returns
    -------
    str
        The description, worded as the reference kernel's.
    """
    if isinstance(parent, GeneralizedExtremeValue):
        return "fitted GEV (Hosking shape " + format_g17(parent.shape) + ")"
    return "fitted " + parent.type_name + " distribution"


def validity_mask(parent: UnivariateDistribution, sets: np.ndarray) -> np.ndarray:
    """Mark which parameter rows the parent family accepts (``ValidateParameters(row, false) is null``).

    Parameters
    ----------
    parent : UnivariateDistribution
        A distribution of the family.
    sets : numpy.ndarray
        Parameter rows, shape ``(count, parameters)``.

    Returns
    -------
    numpy.ndarray
        Boolean, True where the row is valid.
    """
    rows = np.asarray(sets, dtype=np.float64)
    if rows.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    with net_errors():
        return parent.parameter_set_validity(rows)


EXPECTED_CURVE_REMEDY = ("The equivalent record length and the expected curve both need this covariance, and it fails "
                         "the same way at every record length, so assuming a record length cannot help. Screen with the "
                         "fitted distribution itself, reporting that its parameter uncertainty is not represented, or "
                         "supply an expected curve built by a parametric bootstrap of the fitted distribution.")
"""The remedy the record-length solve and the expected curve share (``ExpectedCurveRemedy``)."""


def family_distribution(parent: UnivariateDistribution, parameters: Any) -> UnivariateDistribution:
    """Return a distribution of the parent's family with new parameters (the parent's ``Clone`` then ``SetParameters``).

    The parent's fixed settings that are not parameters, the logarithm base of a LogNormal or
    log-Pearson III parent, carry over.

    Parameters
    ----------
    parent : UnivariateDistribution
        The parent distribution.
    parameters : sequence of float
        The new parameters in the family's order.

    Returns
    -------
    UnivariateDistribution
        The distribution (invalid parameters give a distribution whose ``parameters_valid`` is False).
    """
    values = [float(v) for v in parameters]
    if isinstance(parent, LogNormal) and len(values) == 2:
        return LogNormal(values[0], values[1], parent.base)
    if isinstance(parent, LogPearsonTypeIII) and len(values) == 3:
        return LogPearsonTypeIII(values[0], values[1], values[2], parent.base)
    return create_distribution(parent.type_name, values)


def distribution_record(distribution: UnivariateDistribution) -> dict[str, Any]:
    """Return a distribution as a JSON-ready record: its family, parameters and, when it has one, its base.

    Parameters
    ----------
    distribution : UnivariateDistribution
        The distribution.

    Returns
    -------
    dict
        ``family``, ``parameters`` and, for a LogNormal or log-Pearson III, ``base``.
    """
    record: dict[str, Any] = {"family": distribution.type_name, "parameters": distribution.parameters.tolist()}
    if isinstance(distribution, (LogNormal, LogPearsonTypeIII)):
        record["base"] = distribution.base
    return record


def distribution_from_record(record: dict[str, Any]) -> UnivariateDistribution:
    """Rebuild a distribution from ``distribution_record`` output.

    Parameters
    ----------
    record : dict
        ``family``, ``parameters`` and an optional ``base``.

    Returns
    -------
    UnivariateDistribution
        The distribution.
    """
    parameters = [float(v) for v in record["parameters"]]
    if record["family"] == "LogNormal" and "base" in record:
        return LogNormal(*parameters, float(record["base"]))
    if record["family"] == "LogPearsonTypeIII" and "base" in record:
        return LogPearsonTypeIII(*parameters, float(record["base"]))
    return create_distribution(record["family"], parameters)


def parameter_quantiles(parent: UnivariateDistribution, rows: np.ndarray, probability: float) -> np.ndarray:
    """Return the quantile of one probability under each parameter row of the parent's family.

    Each value is ``InverseCDF(probability)`` of the family at that row: a Numerics clone of the
    parent receives each row through ``SetParameters`` (one reused probe, which carries a
    LogNormal or log-Pearson III base); every row must be valid for the family.

    Parameters
    ----------
    parent : UnivariateDistribution
        A distribution of the family.
    rows : numpy.ndarray
        Valid parameter rows, shape ``(count, parameters)``.
    probability : float
        The non-exceedance probability, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        One quantile per row.
    """
    values = np.asarray(rows, dtype=np.float64)
    if values.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    quantiles, _ = parent.parameter_set_quantile_table(values, [float(probability)], validate=True)
    return np.ascontiguousarray(quantiles[:, 0])


def _regularity_note(parent: UnivariateDistribution) -> str:
    """Return the GEV information-regularity sentence, or a single space for other families."""
    if isinstance(parent, GeneralizedExtremeValue):
        return (" The covariance exists only in the information-regular domain (Hosking shape below 1/2) and must "
                "resolve numerically there. ")
    return " "


def _proximity_note(parent: UnivariateDistribution) -> str:
    """Return the GEV boundary-proximity sentence, or an empty string for other families."""
    if isinstance(parent, GeneralizedExtremeValue):
        return "the shape sits too close to the information-regularity boundary (Hosking shape near 1/2). "
    return ""


def _unit_covariance(parent: UnivariateDistribution, remedy: str) -> np.ndarray:
    """Return ``Sigma(1)``, wrapping failures with the shape and the remedy (``UnitCovariance``)."""
    covariance = parent.parameter_covariance if parent.has_parameter_covariance else None
    if covariance is None:
        raise argument_error("The " + parent.type_name + " distribution exposes no MLE-asymptotic parameter covariance. "
                             + remedy, "parent")
    try:
        return np.asarray(covariance(1), dtype=np.float64)
    except (ValueError, ArithmeticError, NotImplementedError, RuntimeError) as error:
        raise RuntimeError("The MLE-asymptotic parameter covariance of the " + describe_parent(parent)
                           + " could not be computed: " + str(error) + _regularity_note(parent) + remedy) from error


def _create_normal(mean: np.ndarray, covariance: np.ndarray, parent: UnivariateDistribution,
                   remedy: str) -> MultivariateNormal:
    """Construct a multivariate normal, wrapping a non-positive-definite covariance (``CreateNormal``)."""
    try:
        with net_errors():
            return MultivariateNormal(mean, covariance)
    except (ValueError, ArithmeticError, RuntimeError) as error:
        raise RuntimeError("The unit-sample MLE-asymptotic parameter covariance of the " + describe_parent(parent)
                           + " is not positive definite; " + _proximity_note(parent) + remedy) from error


class ParameterSampler:
    """The draws of one (method, design, parent, count, seed) cell, mapped to any record length.

    Construction validates the arguments, computes ``Sigma(1)`` (and the link-space covariance
    for the linked method) and draws the standard normals once; ``sets(n)`` then returns exactly
    what ``FrequencyParameterSampler.SampleParameterSets(method, design, parent, n, count, seed)``
    returns, for any record length ``n``.

    Parameters
    ----------
    method : FrequencyUncertaintyMethod or str
        ``ASYMPTOTIC_NORMAL`` or ``LINKED_ASYMPTOTIC_NORMAL`` (the bootstrap draws no parameter sets).
    draw_design : ParameterDrawDesign or str
        ``SIMPLE_RANDOM`` or ``LATIN_HYPERCUBE``.
    parent : UnivariateDistribution
        The parent distribution; the linked method requires a GEV.
    count : int
        The number of parameter sets (at least 100).
    seed : int
        The positive seed.
    remedy : str, optional
        The remedy sentence appended to covariance failures (default ``SAMPLER_REMEDY``).

    Raises
    ------
    TypeError
        If ``parent`` is None.
    ValueError
        If the parent's parameters are invalid, fewer than 100 sets are requested, the seed is
        not positive, the method is the bootstrap, the linked method is given a non-GEV parent,
        or the family exposes no asymptotic covariance.
    RuntimeError
        If the covariance cannot be computed or is not positive definite (the message names the
        parent, the GEV regularity condition and the remedy; the upstream error is the cause).

    Examples
    --------
    >>> from stochastics.frequency.sampler import ParameterSampler
    >>> from pynumerics.distributions import GeneralizedExtremeValue
    >>> sampler = ParameterSampler("AsymptoticNormal", "SimpleRandom", GeneralizedExtremeValue(4.0, 1.0, -0.1), 200, 42)
    >>> sampler.sets(100.0).shape
    (200, 3)
    """

    def __init__(self, method: FrequencyUncertaintyMethod | str, draw_design: ParameterDrawDesign | str,
                 parent: UnivariateDistribution, count: int, seed: int, remedy: str = SAMPLER_REMEDY) -> None:
        method = coerce_method(method)
        draw_design = coerce_draw_design(draw_design)
        if parent is None:
            raise null_error("parent")
        if not parent.parameters_valid:
            raise argument_error("The distribution parameters are invalid.", "parent")
        count = int(count)
        seed = int(seed)
        if count < MINIMUM_COUNT:
            raise argument_error("At least 100 realizations are required.", "count")
        if seed <= 0:
            raise argument_error("The seed must be strictly positive for reproducible sampling.", "seed")
        if method is FrequencyUncertaintyMethod.BOOTSTRAP:
            raise argument_error("The bootstrap refits distributions rather than drawing parameter sets; use "
                                 "Estimate().", "method")
        if method is FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL and not isinstance(
                parent, GeneralizedExtremeValue):
            raise argument_error("The linked asymptotic normal is defined for the GEV (identity on location and shape, "
                                 "log on scale); the " + parent.type_name + " distribution is not supported.", "parent")
        self._method = method
        self._draw_design = draw_design
        self._parent = parent
        self._count = count
        self._seed = seed
        self._remedy = remedy
        unit_covariance = _unit_covariance(parent, remedy)
        theta = np.array(parent.parameters, dtype=np.float64)
        self._unit_covariance = unit_covariance
        center, covariance, linked = theta, unit_covariance, False
        if method is FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL:
            center, covariance = self._link_space(theta, unit_covariance)
            linked = True
        unit = _create_normal(np.zeros(theta.size), covariance, parent, remedy)
        with net_errors():
            if draw_design is ParameterDrawDesign.LATIN_HYPERCUBE:
                self._d = unit.latin_hypercube_random_values(
                    count, _seed_without_zero(seed, _AGAIN, lambda s: _zero_latin_hypercube(s, theta.size)))
            else:
                self._d = unit.generate_random_values(
                    count, _seed_without_zero(seed, _AGAIN, lambda s: _zero_uniform(s, count * theta.size)))
        self._center = center
        self._linked = linked

    def _link_space(self, theta: np.ndarray, unit_covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Move the asymptotic normal into the GEV link space (``LinkSpace``)."""
        with net_errors():
            links = LinkController(("identity", "log", "identity"))
            center = links.link(theta)
            g = links.link_jacobian(theta)
            v = np.asarray(Matrix(g).multiply(Matrix(unit_covariance)).multiply(Matrix(g.T)))
        try:
            with net_errors():
                return center, make_symmetric_positive_definite(v)
        except (ValueError, RuntimeError) as error:
            raise RuntimeError("The link-space covariance of the " + describe_parent(self._parent)
                               + " could not be made positive definite: " + str(error) + " " + self._remedy) from error

    @property
    def unit_covariance(self) -> np.ndarray:
        """``Sigma(1)``, the parent's unit-sample maximum-likelihood covariance (a copy)."""
        return self._unit_covariance.copy()

    def sets(self, sample_size: float) -> np.ndarray:
        """Return the parameter sets at a record length.

        Parameters
        ----------
        sample_size : float
            The effective record length n in years (finite and positive; continuous).

        Returns
        -------
        numpy.ndarray
            Shape ``(count, parameters)``, rows in the parent's parameter order.

        Raises
        ------
        ValueError
            If the record length is not finite and positive.
        """
        n = require_finite_positive(sample_size, "sample_size")
        scale = 1.0 / _sqrt(n)
        eta = self._center + self._d * scale
        if self._linked:
            eta[:, 1] = _map(_exp, eta[:, 1])
        return eta


def sample_gev_parameter_sets(distribution: GeneralizedExtremeValue, sample_size: float, realizations: int,
                              seed: int) -> np.ndarray:
    """Draw GEV parameter sets from the MLE-asymptotic normal ``Sigma(1) / n`` (``PrecipitationFrequency.SampleParameterSets``).

    The plain simple-random cell of the sampler, with the record-length kernel's remedy wording.

    Parameters
    ----------
    distribution : GeneralizedExtremeValue
        The fitted GEV, treated as if estimated by maximum likelihood from ``sample_size`` annual maxima.
    sample_size : float
        The equivalent sample size n in years (finite, positive; continuous).
    realizations : int
        The number of parameter sets (at least 100).
    seed : int
        The positive seed.

    Returns
    -------
    numpy.ndarray
        Shape ``(realizations, 3)``: rows ``(xi, alpha, kappa)``.

    Raises
    ------
    TypeError
        If ``distribution`` is None or not a GEV.
    ValueError
        If the parameters are invalid, the sample size is not finite and positive, fewer than 100
        realizations are requested, or the seed is not positive.
    RuntimeError
        If the covariance cannot be computed (κ ≥ 1/2, or unresolved near that boundary or at
        strongly negative shapes) or is not positive definite.

    Examples
    --------
    >>> from stochastics.frequency.sampler import sample_gev_parameter_sets
    >>> from pynumerics.distributions import GeneralizedExtremeValue
    >>> sample_gev_parameter_sets(GeneralizedExtremeValue(4.0, 1.0, -0.1), 75.0, 300, 2026).shape
    (300, 3)
    """
    return gev_kernel_sets(distribution, sample_size, realizations, seed, GEV_SAMPLING_REMEDY)


GEV_SAMPLING_REMEDY = ("Parameter sets cannot be drawn from the MLE-asymptotic normal for this shape at any sample size; "
                       "draw them by a parametric bootstrap of the fitted distribution instead.")
"""The remedy ``PrecipitationFrequency.SampleParameterSets`` appends to a covariance failure."""


def gev_kernel_sets(distribution: GeneralizedExtremeValue, sample_size: float, realizations: int, seed: int,
                    remedy: str) -> np.ndarray:
    """Apply the kernel sampler's guards, then draw the plain simple-random cell with a caller's remedy.

    Parameters
    ----------
    distribution : GeneralizedExtremeValue
        The fitted GEV.
    sample_size : float
        The equivalent sample size n in years.
    realizations : int
        The number of parameter sets (at least 100).
    seed : int
        The positive seed.
    remedy : str
        The remedy sentence appended to covariance failures.

    Returns
    -------
    numpy.ndarray
        Shape ``(realizations, 3)``.

    Raises
    ------
    TypeError
        If ``distribution`` is None or not a GEV.
    ValueError
        On the kernel's argument guards.
    RuntimeError
        If the covariance is unavailable or not positive definite.
    """
    if distribution is None:
        raise null_error("distribution")
    if not isinstance(distribution, GeneralizedExtremeValue):
        raise TypeError("distribution must be a GeneralizedExtremeValue.")
    if not distribution.parameters_valid:
        raise argument_error("The distribution parameters are invalid.", "distribution")
    require_finite_positive(sample_size, "sample_size")
    if int(realizations) < 100:
        raise argument_error("At least 100 realizations are required.", "realizations")
    if int(seed) <= 0:
        raise argument_error("The seed must be strictly positive for reproducible sampling.", "seed")
    return ParameterSampler(FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL, ParameterDrawDesign.SIMPLE_RANDOM,
                            distribution, realizations, seed, remedy).sets(sample_size)


def sample_parameter_sets(method: FrequencyUncertaintyMethod | str, draw_design: ParameterDrawDesign | str,
                          parent: UnivariateDistribution, sample_size: float, count: int, seed: int) -> np.ndarray:
    """Draw parameter sets from the parent's asymptotic normal (``FrequencyCurve.SampleParameterSets``).

    Parameters
    ----------
    method : FrequencyUncertaintyMethod or str
        ``ASYMPTOTIC_NORMAL`` or ``LINKED_ASYMPTOTIC_NORMAL``.
    draw_design : ParameterDrawDesign or str
        ``SIMPLE_RANDOM`` or ``LATIN_HYPERCUBE``.
    parent : UnivariateDistribution
        The parent distribution (a GEV for the linked method).
    sample_size : float
        The effective record length n in years (finite, positive; continuous).
    count : int
        The number of sets (at least 100).
    seed : int
        The positive seed.

    Returns
    -------
    numpy.ndarray
        Shape ``(count, parameters)``, rows in the parent's parameter order.

    Raises
    ------
    TypeError
        If ``parent`` is None.
    ValueError
        On the argument guards of ``ParameterSampler`` or a non-positive record length.
    RuntimeError
        If the covariance is unavailable or not positive definite.

    Examples
    --------
    >>> from stochastics.frequency.sampler import sample_parameter_sets
    >>> from pynumerics.distributions import GeneralizedExtremeValue
    >>> sets = sample_parameter_sets("LinkedAsymptoticNormal", "LatinHypercube", GeneralizedExtremeValue(4.0, 1.0, -0.1),
    ...                              75.0, 300, 2026)
    >>> bool((sets[:, 1] > 0.0).all())
    True
    """
    if parent is None:
        raise null_error("parent")
    if not parent.parameters_valid:
        raise argument_error("The distribution parameters are invalid.", "parent")
    require_finite_positive(sample_size, "sample_size")
    return ParameterSampler(method, draw_design, parent, count, seed).sets(sample_size)
