"""Basin-average rainfall parents: the definition, and the event law it resolves to at a catalog's rate.

Python implementations of ``RainfallParentDefinition`` and ``RainfallEventParent`` of
the ``StormTransposition``. A definition is an immutable basin-average magnitude law
at one critical duration and in declared depth units, in one of three interpretations (the tokens of
``INTERPRETATIONS``, whose index is the ``RainfallParentInterpretation`` value):

- ``"annual_gev"``: an annual-maximum GEV (``RainfallParentDefinition.annual_gev``), converted to its
  Poisson-GPD event margin at the catalog's operative rate through
  ``stochastics.transposition.rate.poisson_gpd_from_gev`` with the shape preserved;
- ``"pot_gpd"``: a peaks-over-threshold event GPD with an explicit reference rate
  (``RainfallParentDefinition.pot_gpd``), which must equal the operative rate to 1e-12 (no
  rethresholding is performed);
- ``"annual_distribution"``: any other annual distribution of ``pynumerics.distributions``
  (``RainfallParentDefinition.annual_distribution``), resolved through its CDF and quantile; a ``CompetingRisks``
  (for example the maximum of a seasonal parent's annual GEVs) is accepted when it carries no correlation matrix,
  and serializes as Numerics' own nested element.

Shapes use the hydrologic sign (positive for heavy upper tails); the stored Numerics distributions
keep Hosking's ``kappa = -shape``. ``resolve`` binds a definition and a catalog (optionally a
bootstrap multiset of storm counts, which moves a record-count rate to the multiset's exposure sum)
into a ``RainfallEventParent``: the event quantile ``Q(s)`` of an event survival ``s``, the event
survival function, and the annual CDF ``exp(-lambda S(x))`` with the empty-year atom at zero. The
analytic GPD law evaluates ``threshold + scale * Tools.Expm1(shape * -log s) / shape`` and the
survival through ``Tools.Log1p``; a generic annual law inverts its annual CDF at ``exp(-lambda s)``.
Every transcendental is a ``math`` call (or ``pynumerics.mathematics`` for ``Tools``), one value
at a time, so the quantiles equal the reference quantiles bit for bit on the same platform.

Configuration round-trips through ``to_dict`` / ``from_dict``; ``to_xml`` returns the reference
``ToXElement()`` text, which the samplers hash into their identities and the SST products record.
Argument errors raise ``TypeError`` or ``ValueError``, an unrepresentable resolved law or sampled
depth ``RuntimeError``, and a generic quantile whose annual probability rounds to an end
``NotImplementedError`` (the ``NotSupportedException``).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from xml.etree import ElementTree

import numpy as np

from stochastics.catalog.catalog import StormCatalog
from stochastics.frequency.arf_table import ArealReductionFactor, three_day_hold_warning
from pynumerics.distributions import (create_distribution, CompetingRisks, FAMILIES, GeneralizedExtremeValue,
                                      GeneralizedPareto, UnivariateDistribution)
from stochastics._dotnet.netmath import _exp
from stochastics._dotnet import DOTNET_NAN, format_double
from stochastics.sampling._text import Element
from stochastics.transposition.rate import poisson_gpd_from_gev

__all__ = [
    "INTERPRETATIONS",
    "ArealParent",
    "RainfallEventParent",
    "RainfallParentDefinition",
    "areal_parent",
    "resolve_arrival_rate",
]

INTERPRETATIONS: tuple[str, ...] = ("annual_gev", "pot_gpd", "annual_distribution")
"""The parent interpretation tokens; a token's index is the ``RainfallParentInterpretation`` value."""

_INTERPRETATION_NAMES: tuple[str, ...] = ("AnnualGev", "PotGpd", "AnnualDistribution")
"""The reference member names of ``RainfallParentInterpretation``, in token order."""

_OUT_OF_RANGE = "Specified argument was out of the range of valid values."
"""The default ``ArgumentOutOfRangeException`` message."""


def _require_text(value: object, name: str) -> str:
    """Apply ``ArgumentException.ThrowIfNullOrWhiteSpace``."""
    if value is None:
        raise TypeError(f"{name} must not be None.")
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string; got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"{name}: The value cannot be an empty string or composed entirely of whitespace.")
    return value


def _element_of(node: ElementTree.Element) -> Element:
    """Return an attribute-only ``Element`` of a parsed XML element, refusing text content."""
    if (node.text or "").strip() or any((child.tail or "").strip() for child in node):
        raise ValueError(f"The Numerics XML element {node.tag!r} holds text; it has no attribute-only form here.")
    return Element(node.tag, list(node.attrib.items()), [_element_of(child) for child in node])


def _distribution_element(distribution: UnivariateDistribution) -> Element:
    """Return Numerics' ``UnivariateDistributionBase.ToXElement()`` of a distribution family.

    A ``CompetingRisks`` writes its own element (its components and settings, through ``CompetingRisks.ToXElement``),
    which ``UnivariateDistributionFactory.CreateDistribution`` reads back.
    """
    if isinstance(distribution, CompetingRisks):
        return _element_of(ElementTree.fromstring(distribution.to_xml()))
    attributes = [("Type", distribution.type_name)]
    attributes.extend((name, format_double(value)) for name, value in zip(distribution.parameter_names,
                                                                           distribution.parameters, strict=True))
    return Element("Distribution", attributes)


def _composite_refusal(distribution: UnivariateDistribution) -> str | None:
    """Return why a composite distribution has no definition form, or None when it has one."""
    if isinstance(distribution, CompetingRisks):
        if distribution.dependency == "CorrelationMatrix" or distribution.correlation_matrix is not None:
            return "A CompetingRisks parent with a correlation matrix has no definition form here."
        return next((reason for reason in map(_composite_refusal, distribution.distributions) if reason), None)
    if len(distribution.parameter_names) != len(distribution.parameters):
        return f"The {type(distribution).__name__} family has no Numerics XML form here."
    return None


def _distribution_record(distribution: UnivariateDistribution) -> dict[str, Any]:
    """Return the configuration record of a distribution: the family and its parameters, or a CompetingRisks' parts.

    A ``CompetingRisks`` records its components (each its own record) and the settings its Numerics XML writes:
    ``minimum_of_random_variables``, ``dependency``, ``x_transform``, ``probability_transform`` and ``prng_seed``.
    """
    if isinstance(distribution, CompetingRisks):
        return {"family": distribution.type_name,
                "components": [_distribution_record(component) for component in distribution.distributions],
                "minimum_of_random_variables": bool(distribution.minimum_of_random_variables),
                "dependency": distribution.dependency, "x_transform": distribution.x_transform,
                "probability_transform": distribution.probability_transform,
                "prng_seed": int(distribution.prng_seed)}
    return {"family": distribution.type_name, "parameters": [float(v) for v in distribution.parameters]}


def _distribution_from_record(record: Any) -> UnivariateDistribution:
    """Return the distribution of a ``_distribution_record`` record."""
    if not isinstance(record, Mapping) or "family" not in record:
        raise ValueError("element: Parent distribution is missing.")
    if record["family"] == "CompetingRisks":
        components = record.get("components")
        if not isinstance(components, Sequence) or isinstance(components, str) or not components:
            raise ValueError("element: A CompetingRisks parent record needs its components.")
        distribution = CompetingRisks([_distribution_from_record(component) for component in components])
        distribution.minimum_of_random_variables = bool(record.get("minimum_of_random_variables", True))
        distribution.dependency = str(record.get("dependency", "Independent"))
        distribution.x_transform = str(record.get("x_transform", "None"))
        distribution.probability_transform = str(record.get("probability_transform", "NormalZ"))
        distribution.prng_seed = int(record.get("prng_seed", 12345))
        return distribution
    if "parameters" not in record:
        raise ValueError("element: Parent distribution is missing.")
    return create_distribution(str(record["family"]), [float(v) for v in record["parameters"]])


_INT32_MAX = 2**31 - 1
"""The largest count a 32-bit ``int`` multiplicity holds."""


def _multiplicity_list(values: Sequence[int]) -> list[int]:
    """Return a list of integer counts (``operator.index`` of each), refusing counts beyond ``Int32``."""
    counts = [operator.index(v) for v in values]
    if any(c > _INT32_MAX or c < -_INT32_MAX - 1 for c in counts):
        raise ValueError("storm_multiplicities: Storm multiplicities must be 32-bit integers.")
    return counts


@dataclass(frozen=True)
class ArealParent:
    """A basin-average parent made from a point-depth annual GEV and an areal-reduction factor (``areal_parent``).

    Parameters
    ----------
    definition : RainfallParentDefinition
        The basin-average annual GEV, ``f`` times the point GEV.
    factor : float
        The areal-reduction factor ``f`` at the critical duration, applied once.
    warnings : tuple of str
        The warnings of the factor's read (beyond 72 hours, the 3-day hold).
    """

    definition: RainfallParentDefinition
    factor: float
    warnings: tuple[str, ...]


def areal_parent(point: GeneralizedExtremeValue, areal_reduction: ArealReductionFactor | float,
                 critical_duration_hours: float, depth_units: str) -> ArealParent:
    """Make the basin-average parent of a point-depth annual GEV (an Atlas 14 fit) and an areal-reduction factor.

    The factor ``f`` scales the annual maximum, ``X_basin = f X_point``, so the GEV keeps its shape and takes location
    ``f mu`` and scale ``f sigma``: every annual quantile is ``f`` times the point quantile. The factor enters here
    and only here. The parametric design scales each pattern to the parent's basin-average magnitude, so neither the
    catalog's normalization (which changes the patterns' depths, not the targets) nor any other option applies it again;
    ``RainfallParentDefinition`` itself never applies one.

    Parameters
    ----------
    point : pynumerics.distributions.GeneralizedExtremeValue
        The point-depth annual-maximum GEV at the critical duration.
    areal_reduction : stochastics.frequency.arf_table.ArealReductionFactor or float
        The basin's factor: a duration curve (``estimate_areal_reduction``), read at the critical duration, or one
        factor in ``(0, 1]``.
    critical_duration_hours : float
        The critical duration in hours.
    depth_units : str
        The depth units of the point GEV.

    Returns
    -------
    ArealParent
        The ``annual_gev`` definition, the factor and the warnings: a duration beyond 72 hours read from a curve holds
        the published 3-day factor (``three_day_hold_warning``).

    Raises
    ------
    TypeError
        If ``point`` is not a ``GeneralizedExtremeValue`` or the factor is neither a curve nor a number.
    ValueError
        If the factor is not in ``(0, 1]``, or the curve does not validate.
    """
    if not isinstance(point, GeneralizedExtremeValue):
        raise TypeError(f"point must be a GeneralizedExtremeValue (a point-depth annual GEV); got {type(point).__name__}.")
    warnings: tuple[str, ...] = ()
    if isinstance(areal_reduction, ArealReductionFactor):
        valid, messages = areal_reduction.validate()
        if not valid:
            raise ValueError("areal_reduction is invalid: " + " ".join(messages))
        factor = float(areal_reduction.get_factor(critical_duration_hours))
        if math.isnan(areal_reduction.fixed_factor):
            hold = three_day_hold_warning(float(critical_duration_hours))
            warnings = () if hold is None else (hold,)
    elif isinstance(areal_reduction, (int, float)) and not isinstance(areal_reduction, bool):
        factor = float(areal_reduction)
    else:
        raise TypeError(f"areal_reduction must be an ArealReductionFactor or a number; got "
                        f"{type(areal_reduction).__name__}.")
    if not (math.isfinite(factor) and 0.0 < factor <= 1.0):
        raise ValueError(f"The areal-reduction factor must lie in (0, 1]; got {factor!r}.")
    definition = RainfallParentDefinition.annual_gev(factor * point.location, factor * point.scale, -point.shape,
                                                     critical_duration_hours, depth_units)
    return ArealParent(definition, factor, warnings)


def resolve_arrival_rate(catalog: StormCatalog, storm_multiplicities: Sequence[int] | None = None) -> float:
    """Return the operative arrival rate of a catalog, or of a bootstrap multiset of its storms.

    The counterpart of the internal ``RainfallParentDefinition.ResolveArrivalRate``: without multiplicities
    (or with the identity multiset, or a declared rate) the catalog's operative rate; with a
    record-count rate the multiset's exposure sum ``sum_j m_j / Y_j`` in storm order.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The base catalog.
    storm_multiplicities : sequence of int, optional
        One nonnegative count per storm, at least one positive.

    Returns
    -------
    float
        The rate in events per year.

    Raises
    ------
    ValueError
        If the multiplicities do not hold one nonnegative count per storm with a positive total.
    RuntimeError
        If the multiset's exposure rate is not finite and positive.
    """
    if storm_multiplicities is None:
        return catalog.operative_arrival_rate
    counts = _multiplicity_list(storm_multiplicities)
    if len(counts) != len(catalog.storms) or any(c < 0 for c in counts) or not any(c > 0 for c in counts):
        raise ValueError("storm_multiplicities: Storm multiplicities must have one nonnegative count per storm and "
                         "positive total mass.")
    if catalog.arrival_rate_source != "record_count" or all(c == 1 for c in counts):
        return catalog.operative_arrival_rate
    rate = 0.0
    for index, (count, storm) in enumerate(zip(counts, catalog.storms, strict=True)):
        rate += count / storm.exposure_years * catalog.selection_weight(index)
    if not math.isfinite(rate) or rate <= 0.0:
        raise RuntimeError("Realized exposure rate is not finite and positive.")
    return rate


class RainfallParentDefinition:
    """An immutable basin-average parent law, resolved only at a bound catalog's operative rate.

    Build one through ``annual_gev``, ``pot_gpd`` or ``annual_distribution``. No areal reduction is
    applied to this basin-average parent.

    Parameters
    ----------
    distribution : pynumerics.distributions.UnivariateDistribution
        The distribution (GEV for ``"annual_gev"``, GPD for ``"pot_gpd"``).
    interpretation : str
        An ``INTERPRETATIONS`` token.
    critical_duration_hours : float
        The duration the magnitudes apply to.
    depth_units : str
        The declared depth units.
    reference_arrival_rate : float, optional
        The POT reference rate (required for ``"pot_gpd"``).

    Raises
    ------
    TypeError
        If the distribution or the units are missing.
    ValueError
        If the parameters, the interpretation, the duration, the units or the POT support are invalid.

    Examples
    --------
    >>> definition = RainfallParentDefinition.pot_gpd(10.0, 2.0, 0.0, 2.0, 24.0, "mm")
    >>> definition.interpretation, definition.reference_arrival_rate
    ('pot_gpd', 2.0)
    """

    def __init__(self, distribution: UnivariateDistribution, interpretation: str, critical_duration_hours: float,
                 depth_units: str, reference_arrival_rate: float | None = None) -> None:
        if distribution is None:
            raise TypeError("distribution must not be None.")
        if not isinstance(distribution, UnivariateDistribution):
            raise TypeError(f"distribution must be a numerics distribution; got {type(distribution).__name__}.")
        if (not distribution.parameters_valid or interpretation not in INTERPRETATIONS
                or (interpretation == "annual_gev" and not isinstance(distribution, GeneralizedExtremeValue))
                or (interpretation == "pot_gpd" and not isinstance(distribution, GeneralizedPareto))):
            raise ValueError("distribution: Parent parameters and interpretation must be valid.")
        if not isinstance(distribution, FAMILIES.get(distribution.type_name, type(None))):
            raise ValueError(f"distribution: The {type(distribution).__name__} family has no Numerics XML form here.")
        refusal = _composite_refusal(distribution)
        if refusal is not None:
            raise ValueError(f"distribution: {refusal}")
        duration = float(critical_duration_hours)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("critical_duration_hours is out of the range of valid values.")
        units = _require_text(depth_units, "depth_units")
        rate = None if reference_arrival_rate is None else float(reference_arrival_rate)
        if interpretation == "pot_gpd" and (rate is None or not math.isfinite(rate) or rate <= 0.0
                                            or not math.isfinite(distribution.minimum) or distribution.minimum < 0.0):
            raise ValueError("reference_arrival_rate: POT input requires a finite nonnegative threshold and positive "
                             "finite reference rate.")
        self._distribution = distribution.frozen()
        self._interpretation = interpretation
        self._critical_duration_hours = duration
        self._depth_units = units
        self._reference_arrival_rate = rate

    @classmethod
    def annual_gev(cls, location: float, scale: float, shape: float, critical_duration_hours: float,
                   depth_units: str) -> RainfallParentDefinition:
        """Define an annual-maximum GEV with a hydrologic shape (``AnnualGev``).

        Parameters
        ----------
        location : float
            The GEV location.
        scale : float
            The positive GEV scale.
        shape : float
            The hydrologic shape, positive for heavy upper tails (stored as ``kappa = -shape``).
        critical_duration_hours : float
            The critical duration.
        depth_units : str
            The basin-average depth units.

        Returns
        -------
        RainfallParentDefinition
            The annual parent definition.
        """
        return cls(GeneralizedExtremeValue(float(location), float(scale), -float(shape)), "annual_gev",
                   critical_duration_hours, depth_units)

    @classmethod
    def pot_gpd(cls, threshold: float, scale: float, shape: float, reference_arrival_rate: float,
                critical_duration_hours: float, depth_units: str) -> RainfallParentDefinition:
        """Define a POT event GPD with an explicit reference occurrence rate (``PotGpd``).

        Parameters
        ----------
        threshold : float
            The finite nonnegative rainfall threshold.
        scale : float
            The positive GPD scale.
        shape : float
            The hydrologic shape (stored as ``kappa = -shape``).
        reference_arrival_rate : float
            The POT event rate in events per year.
        critical_duration_hours : float
            The critical duration.
        depth_units : str
            The basin-average depth units.

        Returns
        -------
        RainfallParentDefinition
            The event parent definition.
        """
        return cls(GeneralizedPareto(float(threshold), float(scale), -float(shape)), "pot_gpd",
                   critical_duration_hours, depth_units, reference_arrival_rate)

    @classmethod
    def annual_distribution(cls, distribution: UnivariateDistribution, critical_duration_hours: float,
                            depth_units: str) -> RainfallParentDefinition:
        """Define a generic annual parent through its CDF and quantile (``AnnualDistribution``).

        A GEV selects the analytic ``"annual_gev"`` adapter; any other family resolves its annual
        quantiles numerically, and a probability rounding to an end raises instead of capping.

        Parameters
        ----------
        distribution : pynumerics.distributions.UnivariateDistribution
            The annual distribution; the definition holds a frozen copy, so later changes to it do not reach the definition.
        critical_duration_hours : float
            The critical duration.
        depth_units : str
            The basin-average depth units.

        Returns
        -------
        RainfallParentDefinition
            The annual definition.
        """
        interpretation = "annual_gev" if isinstance(distribution, GeneralizedExtremeValue) else "annual_distribution"
        return cls(distribution, interpretation, critical_duration_hours, depth_units)

    @property
    def distribution(self) -> UnivariateDistribution:
        """The stored Numerics distribution (frozen; GEV and GPD keep the Hosking shape, the negated hydrologic shape)."""
        return self._distribution

    @property
    def interpretation(self) -> str:
        """The ``INTERPRETATIONS`` token."""
        return self._interpretation

    @property
    def interpretation_name(self) -> str:
        """The ``RainfallParentInterpretation`` member name."""
        return _INTERPRETATION_NAMES[INTERPRETATIONS.index(self._interpretation)]

    @property
    def critical_duration_hours(self) -> float:
        """The duration each basin-average magnitude applies to."""
        return self._critical_duration_hours

    @property
    def depth_units(self) -> str:
        """The declared depth units; consumers reconcile them with the catalog's units."""
        return self._depth_units

    @property
    def reference_arrival_rate(self) -> float | None:
        """The POT reference rate; None for annual inputs."""
        return self._reference_arrival_rate

    def resolve(self, catalog: StormCatalog, storm_multiplicities: Sequence[int] | None = None) -> RainfallEventParent:
        """Resolve the parent and a catalog together for one realization (``Resolve``).

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The final calibrated, truncated or realized catalog.
        storm_multiplicities : sequence of int, optional
            Bootstrap counts per storm: a record-count rate moves to their exposure sum, a declared
            rate stays.

        Returns
        -------
        RainfallEventParent
            The event law at exactly the operative rate, or, for a generic annual law with a negative floor
            quantile, at the rate of its positive annual depths.

        Raises
        ------
        TypeError
            If the catalog is missing.
        ValueError
            If the multiplicities are invalid.
        RuntimeError
            If the rate is not positive and finite, a POT reference rate differs from it, a generic annual law
            puts no mass above zero, or the resolved support is not representable.
        NotImplementedError
            If a generic annual quantile cannot resolve ``exp(-lambda)``.

        Notes
        -----
        A generic annual law ``G`` resolves at the event threshold ``G^-1(exp(-lambda))`` and the rate ``lambda``
        when that quantile is nonnegative. When it is negative, the event law has threshold zero and its own rate
        ``lambda0 = -ln G(0)``, the rate of annual events of positive depth: the event quantile is
        ``Q(s) = G^-1(exp(-lambda0 s))`` for ``s`` in ``(0, 1]``, the survival ``S(x) = -ln G(x) / lambda0`` for
        ``x >= 0`` and the no-event probability ``exp(-lambda0) = G(0)``. The annual CDF
        ``exp(-lambda0 S(x)) = G(x)`` is unchanged, so the annual maxima of a Poisson process at ``lambda0`` follow
        ``G`` exactly, the mass ``G(0)`` being the year without a positive depth. The annual GEV and POT GPD
        interpretations keep their analytic thresholds and still refuse a negative one.
        """
        if catalog is None:
            raise TypeError("catalog must not be None.")
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        rate = resolve_arrival_rate(catalog, storm_multiplicities)
        if not math.isfinite(rate) or rate <= 0.0:
            raise RuntimeError("The operative catalog rate must be positive and finite.")
        if self._interpretation == "pot_gpd":
            assert self._reference_arrival_rate is not None
            if abs(self._reference_arrival_rate / rate - 1.0) > 1e-12:
                raise RuntimeError("POT parent reference rate differs from the operative catalog rate; explicitly "
                                   "reconcile the parent and catalog. No rethresholding is performed.")
            gpd = self._distribution
            assert isinstance(gpd, GeneralizedPareto)
            return RainfallEventParent(self, catalog, gpd.location, gpd.scale, -gpd.shape, arrival_rate=rate)
        if self._interpretation == "annual_gev":
            gev = self._distribution
            assert isinstance(gev, GeneralizedExtremeValue)
            threshold, scale, shape = poisson_gpd_from_gev(gev.location, gev.scale, -gev.shape, rate)
            return RainfallEventParent(self, catalog, threshold, scale, shape, arrival_rate=rate)
        probability = _exp(-rate)
        if probability in (0.0, 1.0):
            raise NotImplementedError("The generic annual quantile cannot resolve exp(-lambda); use a parent with an "
                                      "analytic event adapter.")
        annual = self._distribution
        threshold = float(annual.inverse_cdf(probability))
        # A NaN quantile is not a negative floor: it reaches the event parent, which refuses its support.
        if not threshold < 0.0:
            return RainfallEventParent(self, catalog, threshold, DOTNET_NAN, DOTNET_NAN, annual, rate)
        # A negative floor quantile: the events are the annual law's positive depths, at their own rate
        # lambda0 = -ln G(0) < lambda, so exp(-lambda0 S(x)) = G(x) for every x >= 0.
        positive_rate = -float(annual.log_cdf(0.0))
        if not math.isfinite(positive_rate) or positive_rate <= 0.0:
            raise RuntimeError("Resolved rainfall parent support must have a finite nonnegative threshold, positive "
                               "scale and representable upper support. Check parent parameters, units and catalog "
                               "rate.")
        return RainfallEventParent(self, catalog, 0.0, DOTNET_NAN, DOTNET_NAN, annual, positive_rate)

    def clone(self) -> RainfallParentDefinition:
        """Return an independent snapshot (``Clone``).

        Returns
        -------
        RainfallParentDefinition
            The copy.
        """
        return RainfallParentDefinition(self._distribution, self._interpretation, self._critical_duration_hours,
                                        self._depth_units, self._reference_arrival_rate)

    def _element(self) -> Element:
        """Return the ``ToXElement()`` tree."""
        attributes = [("Version", "1"), ("Interpretation", self.interpretation_name),
                      ("CriticalDurationHours", format_double(self._critical_duration_hours)),
                      ("DepthUnits", self._depth_units)]
        if self._reference_arrival_rate is not None:
            attributes.append(("ReferenceArrivalRate", format_double(self._reference_arrival_rate)))
        return Element("RainfallParentDefinition", attributes, [_distribution_element(self._distribution)])

    def to_xml(self, formatted: bool = True) -> str:
        """Return the ``ToXElement()`` text (the samplers hash it; the SST products record it).

        Parameters
        ----------
        formatted : bool, default True
            True for ``ToString()`` (two-space indent, CRLF), False for
            ``ToString(SaveOptions.DisableFormatting)``.

        Returns
        -------
        str
            The XML text, numbers in ``G17``.

        Examples
        --------
        >>> RainfallParentDefinition.annual_gev(20.0, 2.0, 0.1, 6.0, "mm").to_xml(formatted=False)
        '<RainfallParentDefinition Version="1" Interpretation="AnnualGev" CriticalDurationHours="6" DepthUnits="mm"><Distribution Type="GeneralizedExtremeValue" Xi="20" Alpha="2" Kappa="-0.10000000000000001" /></RainfallParentDefinition>'
        """
        return self._element().text(formatted)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration dictionary (version 1).

        Returns
        -------
        dict
            ``type``, ``version``, ``interpretation``, ``critical_duration_hours``, ``depth_units``,
            ``reference_arrival_rate`` (None for annual parents) and ``distribution``
            (``{"family", "parameters"}`` in Numerics' order; for a ``CompetingRisks``, ``{"family",
            "components", "minimum_of_random_variables", "dependency", "x_transform", "probability_transform",
            "prng_seed"}`` with one such record per component).
        """
        return {"type": "RainfallParentDefinition", "version": 1, "interpretation": self._interpretation,
                "critical_duration_hours": self._critical_duration_hours, "depth_units": self._depth_units,
                "reference_arrival_rate": self._reference_arrival_rate,
                "distribution": _distribution_record(self._distribution)}

    @classmethod
    def from_dict(cls, element: Mapping[str, Any]) -> RainfallParentDefinition:
        """Restore a definition, validating the interpretation and the parameters (``FromXElement``).

        Parameters
        ----------
        element : mapping
            A dictionary ``to_dict`` returned.

        Returns
        -------
        RainfallParentDefinition
            The definition.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If the type, the version, the interpretation, the distribution or a value is invalid.
        """
        if not isinstance(element, Mapping):
            raise TypeError(f"element must be a mapping; got {type(element).__name__}.")
        if element.get("type") != "RainfallParentDefinition":
            raise ValueError(f"element must have type 'RainfallParentDefinition'; got {element.get('type')!r}.")
        if element.get("version") != 1:
            raise ValueError("Unknown rainfall parent version.")
        distribution = _distribution_from_record(element.get("distribution"))
        interpretation = element.get("interpretation")
        if interpretation not in INTERPRETATIONS:
            raise ValueError(f"interpretation must be one of {INTERPRETATIONS}; got {interpretation!r}.")
        rate = element.get("reference_arrival_rate")
        return cls(distribution, interpretation, float(element.get("critical_duration_hours", math.nan)),
                   element.get("depth_units", ""), None if rate is None else float(rate))

    def __repr__(self) -> str:
        return (f"RainfallParentDefinition({self._distribution!r}, {self._interpretation!r}, "
                f"{self._critical_duration_hours!r}, {self._depth_units!r}, {self._reference_arrival_rate!r})")


class RainfallEventParent:
    """The resolved event magnitude law at one catalog rate, duration and depth unit.

    Made by ``RainfallParentDefinition.resolve``. The annual parent is recovered at and above
    ``threshold``; the finite Poisson process includes probability ``exp(-lambda)`` of no event,
    whose annual maximum is zero. A generic annual law whose quantile at ``exp(-lambda)`` is negative
    resolves at threshold zero and at its own rate ``-ln G(0)``, the rate of its positive annual depths. The
    analytic GPD adapter is allocation-free arithmetic; a generic annual law evaluates its
    distribution's CDF and quantile.

    Parameters
    ----------
    definition : RainfallParentDefinition
        The definition.
    catalog : stochastics.catalog.StormCatalog
        The operative catalog.
    threshold : float
        The lowest event magnitude.
    scale : float
        The GPD scale (NaN for a generic annual law).
    shape : float
        The hydrologic GPD shape (NaN for a generic annual law).
    annual : pynumerics.distributions.UnivariateDistribution, optional
        The generic annual distribution (None for the GPD adapter).
    arrival_rate : float, optional
        The resolved event rate (None: the catalog's operative rate).

    Raises
    ------
    RuntimeError
        If the support is not a finite nonnegative threshold with a positive scale and a representable
        upper end.
    """

    def __init__(self, definition: RainfallParentDefinition, catalog: StormCatalog, threshold: float, scale: float,
                 shape: float, annual: UnivariateDistribution | None = None, arrival_rate: float | None = None) -> None:
        self._definition = definition
        self._catalog = catalog
        self._annual = annual
        self._arrival_rate = catalog.operative_arrival_rate if arrival_rate is None else float(arrival_rate)
        self._threshold = float(threshold)
        self._scale = float(scale)
        self._shape = float(shape)
        if annual is not None:
            upper = float(annual.maximum)
        else:
            upper = self._threshold - self._scale / self._shape if self._shape < 0.0 else math.inf
        self._upper_endpoint = upper
        self._event: GeneralizedPareto | None = None
        if (not math.isfinite(self._threshold) or self._threshold < 0.0
                or (annual is None and (not math.isfinite(self._scale) or self._scale <= 0.0
                                        or not math.isfinite(self._shape)))
                or math.isnan(upper) or upper <= self._threshold
                or (annual is None and self._shape < 0.0 and not math.isfinite(upper))):
            raise RuntimeError("Resolved rainfall parent support must have a finite nonnegative threshold, positive "
                               "scale and representable upper support. Check parent parameters, units and catalog "
                               "rate.")
        if annual is None:
            self._event = GeneralizedPareto(self._threshold, self._scale, -self._shape)

    @property
    def definition(self) -> RainfallParentDefinition:
        """The immutable definition."""
        return self._definition

    @property
    def arrival_rate(self) -> float:
        """The event rate per year, identical for target and proposal counts.

        The operative catalog (multiset) rate, except for a generic annual law with a negative floor quantile,
        whose events are its positive annual depths at ``-ln G(0)``.
        """
        return self._arrival_rate

    @property
    def catalog_fingerprint(self) -> str:
        """The bound catalog's content fingerprint."""
        return self._catalog.content_fingerprint

    @property
    def threshold(self) -> float:
        """The lowest event depth in the declared basin-average unit."""
        return self._threshold

    @property
    def scale(self) -> float:
        """The resolved GPD scale; NaN for a generic annual law."""
        return self._scale

    @property
    def shape(self) -> float:
        """The hydrologic GPD shape; NaN for a generic annual law."""
        return self._shape

    @property
    def upper_endpoint(self) -> float:
        """The upper depth support, possibly ``inf``."""
        return self._upper_endpoint

    @property
    def no_event_probability(self) -> float:
        """The annual no-event probability ``exp(-lambda)``."""
        return _exp(-self._arrival_rate)

    @property
    def is_generalized_pareto(self) -> bool:
        """Whether the resolved law is the analytic GPD adapter."""
        return self._annual is None

    def quantile(self, probability: float) -> float:
        """Return the event magnitude of an event non-exceedance probability (``Quantile``).

        Parameters
        ----------
        probability : float
            The event non-exceedance in ``[0, 1)``.

        Returns
        -------
        float
            The finite nonnegative basin-average depth.

        Raises
        ------
        ValueError
            If the probability is outside ``[0, 1)``.
        """
        p = float(probability)
        if not math.isfinite(p) or p < 0.0 or p >= 1.0:
            raise ValueError("probability is out of the range of valid values.")
        return self.quantile_from_survival(1.0 - p)

    def quantile_rows(self, survivals: Sequence[float]) -> np.ndarray:
        """Return the event quantiles of event survivals, each evaluated independently (``QuantileRows``).

        Parameters
        ----------
        survivals : sequence of float
            Event survivals in ``(0, 1]``.

        Returns
        -------
        numpy.ndarray
            The depths, float64.
        """
        if survivals is None:
            raise TypeError("survivals must not be None.")
        values = np.asarray(survivals, dtype=np.float64).ravel()
        depths = self._quantile_array(values)
        if depths is not None:
            return depths
        return np.array([self.quantile_from_survival(s) for s in values.tolist()], dtype=np.float64)

    def _quantile_array(self, survivals: np.ndarray) -> np.ndarray | None:
        """Return ``quantile_from_survival`` of every survival bit for bit, with one Numerics crossing.

        The generalized Pareto ``InverseCCDF`` or the annual parent's ``InverseCDF`` crosses once as a list
        (each element is the scalar member's value).
        Returns None, without raising, when any survival would make the scalar form raise, so the caller then
        evaluates in order.
        """
        if survivals.size == 0:
            return np.empty(0, dtype=np.float64)
        if not bool(np.all(np.isfinite(survivals) & (survivals > 0.0) & (survivals <= 1.0))):
            return None
        values = survivals.tolist()
        if self._annual is None:
            depths = np.asarray(self._event.inverse_ccdf(survivals), dtype=np.float64)
        else:
            probability = np.array([_exp(-self._arrival_rate * s) for s in values], dtype=np.float64)
            if bool(np.any((probability == 0.0) | (probability == 1.0))):
                return None
            depths = np.maximum(np.asarray(self._annual.inverse_cdf(probability), dtype=np.float64), self._threshold)
        if not bool(np.all(np.isfinite(depths) & (depths >= 0.0))):
            return None
        return depths

    def quantile_from_survival(self, survival: float) -> float:
        """Return the event quantile of an event survival, keeping precision in narrow upper bands.

        Parameters
        ----------
        survival : float
            The event survival in ``(0, 1]``.

        Returns
        -------
        float
            The quantile; an unrepresentable tail raises instead of capping or redrawing.

        Raises
        ------
        ValueError
            If the survival is outside ``(0, 1]``.
        NotImplementedError
            If a generic annual probability rounds to 0 or 1.
        RuntimeError
            If the depth is not finite and nonnegative.
        """
        s = float(survival)
        if not math.isfinite(s) or s <= 0.0 or s > 1.0:
            raise ValueError("survival is out of the range of valid values.")
        if self._annual is None:
            depth = float(self._event.inverse_ccdf(s))
        else:
            probability = _exp(-self._arrival_rate * s)
            if probability in (0.0, 1.0):
                raise NotImplementedError("The generic annual quantile rounded to a probability endpoint; use an "
                                          "analytic event parent for this tail. No magnitude was capped or redrawn.")
            # At s = 1 the probability is the rounded exp(-lambda): clamp its quantile to the threshold it defines.
            depth = max(float(self._annual.inverse_cdf(probability)), self._threshold)
        if not math.isfinite(depth) or depth < 0.0:
            raise RuntimeError("Sampled rainfall magnitude is nonfinite or negative; check parent support and "
                               "numerical range.")
        return depth

    def survival(self, depth: float) -> float:
        """Return the event exceedance probability of a depth (``Survival``).

        Parameters
        ----------
        depth : float
            The depth threshold (infinities allowed).

        Returns
        -------
        float
            The event survival.

        Raises
        ------
        ValueError
            If the depth is NaN.
        """
        x = float(depth)
        if math.isnan(x):
            raise ValueError("depth is out of the range of valid values.")
        if x < self._threshold:
            return 1.0
        if x >= self._upper_endpoint:
            return 0.0
        if self._annual is not None:
            value = -float(self._annual.log_cdf(x)) / self._arrival_rate
            return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value
        return float(self._event.ccdf(x))

    def annual_cdf(self, depth: float) -> float:
        """Return the annual-maximum non-exceedance, with the empty-year atom at zero (``AnnualCdf``).

        Parameters
        ----------
        depth : float
            The depth threshold.

        Returns
        -------
        float
            The Poisson annual CDF ``exp(-lambda S(depth))``, 0 below zero.
        """
        x = float(depth)
        return 0.0 if x < 0.0 else _exp(-self._arrival_rate * self.survival(x))

    def clone(self) -> RainfallEventParent:
        """Return a worker copy sharing only immutable catalog and definition state (``Clone``).

        Returns
        -------
        RainfallEventParent
            The copy.
        """
        return RainfallEventParent(self._definition, self._catalog, self._threshold, self._scale, self._shape,
                                   self._annual, self._arrival_rate)

    def __repr__(self) -> str:
        return (f"RainfallEventParent(threshold={self._threshold!r}, scale={self._scale!r}, shape={self._shape!r}, "
                f"arrival_rate={self._arrival_rate!r})")
