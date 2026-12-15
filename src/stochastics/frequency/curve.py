"""The frequency-curve hazard: a parent distribution with knowledge uncertainty held as a stored ensemble.

An implementation of ``FrequencyCurve`` (``Forcing/Hazards``). A curve is a parent
distribution (any family) plus, when uncertain, an explicitly estimated parameter ensemble:

- ``estimate()`` draws ``realizations`` parameter sets by ``method`` and ``draw_design`` at
  ``effective_record_length`` with ``prng_seed`` (``stochastics.frequency.sampler``), excludes the
  sets the family refuses (with a warning), and summarizes the rest on ``probability_ordinates``
  (``summarize_ensemble``: mode = parent quantiles, mean = E[F(x)], percentile intervals at
  ``confidence_interval_width``). With the plain method and simple-random draws the mean curve
  equals ``expected_curve``'s bit for bit. A certain curve stores its mode only.
- ``estimate_ensemble(ensemble)`` stores an external ``ParameterEnsemble`` (an RMC-BestFit
  posterior, a regional ensemble) and summarizes it; unequal weights are first resampled to an
  equal-weight ensemble of the same size by ``prng_seed`` (``ParameterEnsemble.equal_weight``).
  The original rows and weights are kept and digested (``ensemble_digest``).
- ``stored_ensemble`` is what the samplers are served: the summarized rows the family accepts;
  ``initialize(count, seed)`` maps them to ``count`` realizations (identity when the counts
  match, the seeded weighted draw otherwise) and ``get_realization(i)`` returns them.
- ``sample_function()`` is the point-estimate curve: the mean curve tabulated on the ordinates for
  an uncertain curve, otherwise the parent. ``convert_to`` changes the unit system exactly for
  location-scale parents (GEV, Gumbel, Normal), re-digesting an import and re-summarizing.

The bootstrap method refits ``realizations`` resamples of ``round(effective_record_length)`` values
drawn from the parent with Numerics' ``BootstrapAnalysis`` (``estimation_method``, seeded by
``prng_seed``), excludes the failed refits (with a warning) and summarizes the replicates. The XML form (``ToXElement``, the dropped factory) is replaced by the
``stochastics.frequency.curve`` 1.0 JSON record (``to_dict``, ``to_json``, ``from_dict``,
``from_json``); ``content_hash`` hashes its configuration and imported rows, never the display
members or the derived estimate. Property-change notifications are not provided.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from stochastics.frequency._common import null_error
from stochastics.frequency.enums import (
    DepthBasis,
    FrequencyUncertaintyMethod,
    FrequencyVariable,
    ParameterDrawDesign,
    UnitSystem,
)
from stochastics.frequency.expected import (
    UncertaintySummary,
    default_output_aeps,
    summarize_ensemble,
    summarize_members,
)
from stochastics.frequency.sampler import (
    MINIMUM_COUNT,
    ParameterSampler,
    coerce_draw_design,
    coerce_method,
    distribution_from_record,
    distribution_record,
    family_distribution,
    validity_mask,
)
from stochastics.frequency.tabular import EmpiricalDistribution, create_tabulated_curve
from pynumerics.bootstrap import BootstrapAnalysis
from pynumerics.distributions import GeneralizedExtremeValue, UnivariateDistribution
from pynumerics.errors import net_errors
from stochastics.frequency.ensemble import LOG_BASE_FAMILIES, ParameterEnsemble

__all__ = [
    "CONTRACT",
    "CONTRACT_VERSION",
    "EstimationCancelled",
    "FrequencyCurve",
    "FrequencyCurveUncertaintyOptions",
    "unit_factor",
]

CONTRACT = "stochastics.frequency.curve"
"""The contract identifier of the curve's JSON record."""

CONTRACT_VERSION = "1.0"
"""The contract version of the curve's JSON record."""

_ESTIMATE_REMEDY = "Use the bootstrap method, or a parent distribution whose MLE-asymptotic covariance exists."
"""The remedy ``estimate`` names when the asymptotic covariance is unavailable."""

_FOOT_TO_METER = 0.3048
_CUBIC_METERS_PER_CUBIC_FOOT = _FOOT_TO_METER * _FOOT_TO_METER * _FOOT_TO_METER
_MILLIMETERS_PER_INCH = 25.4
_SQUARE_FEET_PER_ACRE = 43560.0
_LOCATION_SCALE_FAMILIES = ("GeneralizedExtremeValue", "Gumbel", "Normal")


class EstimationCancelled(Exception):
    """Raised when an estimate's cancellation callback asks to stop; the curve is left unestimated."""


def unit_factor(variable: FrequencyVariable, source: UnitSystem, target: UnitSystem) -> float:
    """Return the factor converting a variable's values between unit systems (``UnitFactor``).

    Parameters
    ----------
    variable : FrequencyVariable
        The quantity: depth (25.4 mm per inch), flow (0.3048³ m³/s per cfs) or volume
        (43,560 × 0.3048³ m³ per acre-foot).
    source : UnitSystem
        The values' unit system.
    target : UnitSystem
        The wanted unit system.

    Returns
    -------
    float
        1 for the same system, the US-to-SI factor, or its reciprocal.
    """
    variable = FrequencyVariable(variable)
    if variable is FrequencyVariable.PRECIPITATION_DEPTH:
        us_to_si = _MILLIMETERS_PER_INCH
    elif variable is FrequencyVariable.AVERAGE_FLOW:
        us_to_si = _CUBIC_METERS_PER_CUBIC_FOOT
    else:
        us_to_si = _SQUARE_FEET_PER_ACRE * _CUBIC_METERS_PER_CUBIC_FOOT
    if UnitSystem(source) is UnitSystem(target):
        return 1.0
    return us_to_si if UnitSystem(source) is UnitSystem.US_CUSTOMARY else 1.0 / us_to_si


@dataclass(frozen=True)
class FrequencyCurveUncertaintyOptions:
    """The knowledge-uncertainty settings of a new curve (``FrequencyCurveUncertaintyOptions``).

    Parameters
    ----------
    is_uncertain : bool, optional
        Whether the curve carries knowledge uncertainty (default False: the point case).
    method : FrequencyUncertaintyMethod or str, optional
        The draw method (default ``LINKED_ASYMPTOTIC_NORMAL``).
    draw_design : ParameterDrawDesign or str, optional
        The draw design (default ``LATIN_HYPERCUBE``).
    effective_record_length : float, optional
        The record length in years, in [10, 10,000] (default 150).
    estimation_method : str, optional
        The bootstrap's estimation method (default ``"MethodOfMoments"``).
    realizations : int, optional
        The parameter sets, in [100, 1,000,000] (default 10,000).
    confidence_interval_width : float, optional
        The interval width in (0, 1) (default 0.9).
    prng_seed : int, optional
        The positive seed (default 12345).
    """

    is_uncertain: bool = False
    method: FrequencyUncertaintyMethod = FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
    draw_design: ParameterDrawDesign = ParameterDrawDesign.LATIN_HYPERCUBE
    effective_record_length: float = 150.0
    estimation_method: str = "MethodOfMoments"
    realizations: int = 10000
    confidence_interval_width: float = 0.9
    prng_seed: int = 12345

    DEFAULT: ClassVar[FrequencyCurveUncertaintyOptions]
    """The model defaults: a certain curve with the linked Latin-hypercube sampler."""
    LEGACY: ClassVar[FrequencyCurveUncertaintyOptions]
    """The legacy settings: a certain curve with the plain simple-random sampler."""

    def __post_init__(self) -> None:
        """Coerce the method and design from their member names."""
        object.__setattr__(self, "method", coerce_method(self.method))
        object.__setattr__(self, "draw_design", coerce_draw_design(self.draw_design))

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the options (``Validate``).

        Returns
        -------
        tuple of (bool, list of str)
            The validity flag and the ``"Error: ..."`` messages.
        """
        label = "Frequency-curve uncertainty options"
        messages = []
        length = float(self.effective_record_length)
        if not (math.isfinite(length) and FrequencyCurve.MINIMUM_RECORD_LENGTH <= length
                <= FrequencyCurve.MAXIMUM_RECORD_LENGTH):
            messages.append("Error: " + label + ": EffectiveRecordLength must lie in [10, 10,000] years.")
        elif self.method is FrequencyUncertaintyMethod.BOOTSTRAP and abs(length - round(length)) > 1e-9:
            messages.append("Error: " + label + ": the bootstrap needs a whole-year EffectiveRecordLength.")
        if not (FrequencyCurve.MINIMUM_REALIZATIONS <= int(self.realizations) <= FrequencyCurve.MAXIMUM_REALIZATIONS):
            messages.append("Error: " + label + ": Realizations must lie in [100, 1,000,000].")
        if not (0.0 < float(self.confidence_interval_width) < 1.0):
            messages.append("Error: " + label + ": ConfidenceIntervalWidth must lie strictly inside (0, 1).")
        if int(self.prng_seed) <= 0:
            messages.append("Error: " + label + ": PRNGSeed must be strictly positive for reproducible sampling.")
        return len(messages) == 0, messages


FrequencyCurveUncertaintyOptions.DEFAULT = FrequencyCurveUncertaintyOptions()
FrequencyCurveUncertaintyOptions.LEGACY = FrequencyCurveUncertaintyOptions(
    method=FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL, draw_design=ParameterDrawDesign.SIMPLE_RANDOM)


def _clone_distribution(
        distribution: UnivariateDistribution | EmpiricalDistribution) -> UnivariateDistribution | EmpiricalDistribution:
    """Return a new distribution with the same family, parameters and base (``Clone``)."""
    if isinstance(distribution, EmpiricalDistribution):
        return copy.deepcopy(distribution)
    return family_distribution(distribution, distribution.parameters)


def _parent_record(distribution: UnivariateDistribution | EmpiricalDistribution) -> dict[str, Any]:
    """Keep parametric records unchanged and retain every setting of a deterministic table."""
    if not isinstance(distribution, EmpiricalDistribution):
        return distribution_record(distribution)
    return {"family": distribution.type_name, "x_values": distribution.x_values.tolist(),
            "probabilities": distribution.probabilities.tolist(), "x_transform": distribution.x_transform.value,
            "probability_transform": distribution.probability_transform.value,
            "extrapolation": int(distribution.extrapolation),
            "source_aeps": None if distribution.source_aeps is None else distribution.source_aeps.tolist()}


def _parent_from_record(record: dict[str, Any]) -> UnivariateDistribution | EmpiricalDistribution:
    """Rebuild an empirical parent without fitting a parametric family."""
    if record.get("family") != "Empirical":
        return distribution_from_record(record)
    return EmpiricalDistribution(record["x_values"], record["probabilities"],
                                 x_transform=record["x_transform"],
                                 probability_transform=record["probability_transform"],
                                 extrapolation=record["extrapolation"], source_aeps=record.get("source_aeps"))


def _array_or_none(values: Any) -> Any:
    """Return a JSON-ready list with NaN as None, or None."""
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    return [[None if math.isnan(v) else v for v in row] for row in array.tolist()] if array.ndim == 2 else [
        None if math.isnan(v) else v for v in array.tolist()]


def _read_array(values: Any) -> np.ndarray | None:
    """Rebuild an array written by ``_array_or_none``."""
    if values is None:
        return None
    if values and isinstance(values[0], list):
        return np.array([[math.nan if v is None else float(v) for v in row] for row in values], dtype=np.float64)
    return np.array([math.nan if v is None else float(v) for v in values], dtype=np.float64)


class FrequencyCurve:
    """A frequency curve: a parent distribution with optional knowledge uncertainty (``FrequencyCurve``).

    A new curve is an uncertain GEV with the linked asymptotic normal and Latin-hypercube draws,
    150 years, 10,000 sets, seed 12345, a 0.9 interval and the 39-node AEP ladder, unestimated.
    Changing a hashed member (everything but ``name`` and ``description``) discards the estimate.

    Examples
    --------
    >>> from stochastics.frequency.curve import FrequencyCurve
    >>> from stochastics.frequency.enums import FrequencyVariable, UnitSystem
    >>> from pynumerics.distributions import GeneralizedExtremeValue
    >>> curve = FrequencyCurve.from_distribution(GeneralizedExtremeValue(4.0, 1.0, -0.1),
    ...                                          FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0)
    >>> curve.is_uncertain, curve.validate()[0]
    (False, True)
    """

    DEFAULT_REALIZATIONS = 10000
    """The default number of parameter sets."""

    DEFAULT_SEED = 12345
    """The default sampling seed."""

    DEFAULT_CONFIDENCE_INTERVAL_WIDTH = 0.9
    """The default interval width (the 5th to 95th percentiles)."""

    DEFAULT_EFFECTIVE_RECORD_LENGTH = 150.0
    """The default effective record length in years (the assumed record length of the screening workflow)."""

    MINIMUM_RECORD_LENGTH = 10.0
    """The smallest effective record length in years."""

    MAXIMUM_RECORD_LENGTH = 10000.0
    """The largest effective record length in years."""

    MINIMUM_REALIZATIONS = MINIMUM_COUNT
    """The fewest parameter sets an estimate may draw."""

    MAXIMUM_REALIZATIONS = 1000000
    """The most parameter sets an estimate may draw."""

    MINIMUM_ORDINATE = 1e-9
    """The rarest AEP the mean-curve summary resolves."""

    MAXIMUM_ORDINATE = 0.999
    """The most frequent AEP the mean-curve summary resolves."""

    PROGRESS_BLOCK_SIZE = 500
    """The parameter sets materialized between progress reports and cancellation checks."""

    requires_percentiles = False
    """A frequency curve serves its own ensemble; callers assign no percentiles."""

    def __init__(self) -> None:
        self.id = str(uuid.uuid4())
        self.name = ""
        self.description = ""
        self._variable = FrequencyVariable.PRECIPITATION_DEPTH
        self._unit_system = UnitSystem.US_CUSTOMARY
        self._duration_hours = 24.0
        self._depth_basis = DepthBasis.BASIN_AVERAGE
        self._parent: UnivariateDistribution | EmpiricalDistribution = GeneralizedExtremeValue()
        self._is_uncertain = True
        self._method = FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
        self._draw_design = ParameterDrawDesign.LATIN_HYPERCUBE
        self._effective_record_length = self.DEFAULT_EFFECTIVE_RECORD_LENGTH
        self._estimation_method = "MethodOfMoments"
        self._realizations = self.DEFAULT_REALIZATIONS
        self._prng_seed = self.DEFAULT_SEED
        self._confidence_interval_width = self.DEFAULT_CONFIDENCE_INTERVAL_WIDTH
        self._ordinates = default_output_aeps()
        self._results: UncertaintySummary | None = None
        self._imported: ParameterEnsemble | None = None
        self._served: ParameterEnsemble | None = None
        self._warnings: list[str] = []
        self._instances: list[UnivariateDistribution | EmpiricalDistribution] = []
        self._initialized = False

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_distribution(cls, distribution: UnivariateDistribution | EmpiricalDistribution,
                          variable: FrequencyVariable | str,
                          unit_system: UnitSystem | str, duration_hours: float,
                          depth_basis: DepthBasis | str = DepthBasis.BASIN_AVERAGE,
                          uncertainty: FrequencyCurveUncertaintyOptions | None = None) -> FrequencyCurve:
        """Create a curve from a distribution and knowledge-uncertainty options (``FromDistribution``).

        Parameters
        ----------
        distribution : UnivariateDistribution or EmpiricalDistribution
            The parent. An empirical parent is supported only as a certain curve and is
            copied; edit a table by assigning a replacement to ``parent_distribution``.
        variable : FrequencyVariable or str
            The quantity the curve describes.
        unit_system : UnitSystem or str
            The unit system of its values.
        duration_hours : float
            The duration represented, in hours.
        depth_basis : DepthBasis or str, optional
            Point or basin-average depths (default basin average).
        uncertainty : FrequencyCurveUncertaintyOptions, optional
            The options; None applies ``FrequencyCurveUncertaintyOptions.DEFAULT`` (a certain curve
            with the model's sampler defaults). Pass ``LEGACY`` for the plain simple-random members.

        Returns
        -------
        FrequencyCurve
            The curve, unestimated.

        Raises
        ------
        TypeError
            If ``distribution`` is None.
        ValueError
            If the options are invalid.
        """
        if distribution is None:
            raise null_error("distribution")
        options = FrequencyCurveUncertaintyOptions.DEFAULT if uncertainty is None else uncertainty
        if isinstance(distribution, EmpiricalDistribution) and options.is_uncertain:
            raise ValueError("An empirical parent must remain certain; supply an uncertain tabular curve separately.")
        is_valid, messages = options.validate()
        if not is_valid:
            raise ValueError("uncertainty: The frequency-curve uncertainty options are invalid: "
                             + " ".join(messages))
        curve = cls()
        curve._parent = copy.deepcopy(distribution) if isinstance(distribution, EmpiricalDistribution) else distribution
        curve._variable = FrequencyVariable(variable)
        curve._unit_system = UnitSystem(unit_system)
        curve._duration_hours = float(duration_hours)
        curve._depth_basis = DepthBasis(depth_basis)
        curve._is_uncertain = bool(options.is_uncertain)
        curve._method = options.method
        curve._draw_design = options.draw_design
        curve._effective_record_length = float(options.effective_record_length)
        curve._estimation_method = str(options.estimation_method)
        curve._realizations = int(options.realizations)
        curve._prng_seed = int(options.prng_seed)
        curve._confidence_interval_width = float(options.confidence_interval_width)
        return curve

    @staticmethod
    def default_probability_ordinates() -> np.ndarray:
        """Return the default 39-node AEP ladder (``DefaultProbabilityOrdinates``).

        Returns
        -------
        numpy.ndarray
            The AEPs, strictly decreasing from 0.99 to 1e-8.
        """
        return default_output_aeps()

    # ------------------------------------------------------------------ hashed members

    def _set(self, attribute: str, value: Any) -> None:
        """Assign a hashed member and invalidate the estimate when it changes."""
        current = getattr(self, attribute)
        if isinstance(value, float) and isinstance(current, float):
            changed = not (value == current or (math.isnan(value) and math.isnan(current)))
        else:
            changed = value != current
        if changed:
            object.__setattr__(self, attribute, value)
            self.invalidate_estimate()

    @property
    def variable(self) -> FrequencyVariable:
        """The quantity the curve describes."""
        return self._variable

    @variable.setter
    def variable(self, value: FrequencyVariable | str) -> None:
        self._set("_variable", FrequencyVariable(value))

    @property
    def unit_system(self) -> UnitSystem:
        """The unit system of the values; setting it relabels (``convert_to`` converts)."""
        return self._unit_system

    @unit_system.setter
    def unit_system(self, value: UnitSystem | str) -> None:
        self._set("_unit_system", UnitSystem(value))

    @property
    def duration_hours(self) -> float:
        """The duration represented, in hours (0 for an instantaneous peak)."""
        return self._duration_hours

    @duration_hours.setter
    def duration_hours(self, value: float) -> None:
        self._set("_duration_hours", float(value))

    @property
    def depth_basis(self) -> DepthBasis:
        """Whether a precipitation curve holds point or basin-average depths."""
        return self._depth_basis

    @depth_basis.setter
    def depth_basis(self, value: DepthBasis | str) -> None:
        self._set("_depth_basis", DepthBasis(value))

    @property
    def parent_distribution(self) -> UnivariateDistribution | EmpiricalDistribution:
        """The parent distribution; an empirical table is a defensive copy.

        Assign a replacement table to apply edits and discard stale estimates and realizations.
        """
        return copy.deepcopy(self._parent) if isinstance(self._parent, EmpiricalDistribution) else self._parent

    @parent_distribution.setter
    def parent_distribution(self, value: UnivariateDistribution | EmpiricalDistribution) -> None:
        if value is None:
            raise TypeError("The parent distribution cannot be null.")
        if isinstance(value, EmpiricalDistribution) and (self._is_uncertain or self._imported is not None):
            raise ValueError("An empirical parent must remain certain; clear the parameter ensemble first.")
        if value is not self._parent:
            self._parent = copy.deepcopy(value) if isinstance(value, EmpiricalDistribution) else value
            self.invalidate_estimate()

    @property
    def is_uncertain(self) -> bool:
        """Whether the curve carries knowledge uncertainty; a certain curve is its parent."""
        return self._is_uncertain

    @is_uncertain.setter
    def is_uncertain(self, value: bool) -> None:
        if value and isinstance(self._parent, EmpiricalDistribution):
            raise ValueError("An empirical parent must remain certain; supply an uncertain tabular curve separately.")
        self._set("_is_uncertain", bool(value))

    @property
    def method(self) -> FrequencyUncertaintyMethod:
        """How parameter sets are drawn (ignored for an imported ensemble)."""
        return self._method

    @method.setter
    def method(self, value: FrequencyUncertaintyMethod | str) -> None:
        self._set("_method", coerce_method(value))

    @property
    def draw_design(self) -> ParameterDrawDesign:
        """How the asymptotic-normal methods generate their standard-normal draws."""
        return self._draw_design

    @draw_design.setter
    def draw_design(self, value: ParameterDrawDesign | str) -> None:
        self._set("_draw_design", coerce_draw_design(value))

    @property
    def effective_record_length(self) -> float:
        """The effective record length n in years, in [10, 10,000]."""
        return self._effective_record_length

    @effective_record_length.setter
    def effective_record_length(self, value: float) -> None:
        self._set("_effective_record_length", float(value))

    @property
    def estimation_method(self) -> str:
        """The estimation method the bootstrap refits with (Numerics ``ParameterEstimationMethod`` name)."""
        return self._estimation_method

    @estimation_method.setter
    def estimation_method(self, value: str) -> None:
        self._set("_estimation_method", str(value))

    @property
    def realizations(self) -> int:
        """The number of parameter sets (an imported ensemble sets it to its row count)."""
        return self._realizations

    @realizations.setter
    def realizations(self, value: int) -> None:
        self._set("_realizations", int(value))

    @property
    def prng_seed(self) -> int:
        """The positive sampling seed (``PRNGSeed``)."""
        return self._prng_seed

    @prng_seed.setter
    def prng_seed(self, value: int) -> None:
        self._set("_prng_seed", int(value))

    @property
    def confidence_interval_width(self) -> float:
        """The confidence-interval width in (0, 1); 0.9 gives the 5th to 95th percentiles."""
        return self._confidence_interval_width

    @confidence_interval_width.setter
    def confidence_interval_width(self, value: float) -> None:
        self._set("_confidence_interval_width", float(value))

    @property
    def probability_ordinates(self) -> np.ndarray:
        """The AEPs the estimate is summarized at (a copy): strictly decreasing, in [1e-9, 0.999], at least three."""
        return self._ordinates.copy()

    @probability_ordinates.setter
    def probability_ordinates(self, value: Sequence[float]) -> None:
        if value is None:
            raise TypeError("The probability ordinates cannot be null.")
        copy_ = np.array(value, dtype=np.float64).ravel()
        if copy_.shape != self._ordinates.shape or copy_.tobytes() != self._ordinates.tobytes():
            self._ordinates = copy_
            self.invalidate_estimate()

    # ------------------------------------------------------------------ state

    @property
    def is_estimated(self) -> bool:
        """Whether the curve holds an estimate."""
        return self._results is not None

    @property
    def ensemble_imported(self) -> bool:
        """Whether the ensemble was imported rather than drawn."""
        return self._imported is not None

    @property
    def ensemble_digest(self) -> str:
        """The SHA-256 digest of an imported ensemble's G17 rows and weights; empty otherwise."""
        return "" if self._imported is None else self._imported.digest

    @property
    def imported_ensemble(self) -> ParameterEnsemble | None:
        """The imported rows and weights, or None when the ensemble was drawn."""
        return self._imported

    @property
    def results(self) -> UncertaintySummary | None:
        """The estimate's summaries, or None; an empirical summary is a defensive copy."""
        if self._results is not None and isinstance(self._parent, EmpiricalDistribution):
            return UncertaintySummary(self.parent_distribution, self._results.mode_curve)
        return self._results

    @property
    def estimation_warnings(self) -> tuple[str, ...]:
        """The warnings the last estimate produced."""
        return tuple(self._warnings)

    @property
    def _label(self) -> str:
        return "Frequency curve" if not self.name else f"Frequency curve '{self.name}'"

    def assign_new_id(self) -> None:
        """Assign a new persistent identity, for duplication flows."""
        self.id = str(uuid.uuid4())

    def invalidate_estimate(self) -> None:
        """Discard the estimate and any initialized realizations (an imported ensemble is kept)."""
        self._results = None
        self._warnings = []
        self._instances = []
        self._initialized = False
        self._served = None

    def clone(self) -> FrequencyCurve:
        """Return an independent copy that keeps ``id``.

        Immutable parametric estimates and rows are shared; empirical parents and summaries are copied.

        Returns
        -------
        FrequencyCurve
            The copy (realizations are not copied).
        """
        other = FrequencyCurve()
        for attribute in ("id", "name", "description", "_variable", "_unit_system", "_duration_hours",
                          "_depth_basis", "_parent", "_is_uncertain", "_method", "_draw_design",
                          "_effective_record_length", "_estimation_method", "_realizations", "_prng_seed",
                          "_confidence_interval_width", "_results", "_imported", "_served"):
            object.__setattr__(other, attribute, getattr(self, attribute))
        other._ordinates = self._ordinates.copy()
        other._warnings = list(self._warnings)
        if isinstance(self._parent, EmpiricalDistribution):
            other._parent = _clone_distribution(self._parent)
            if self._results is not None:
                other._results = self.results
        return other

    # ------------------------------------------------------------------ validation

    def _validate_configuration(self) -> list[str]:
        """Return the configuration messages (``ValidateConfiguration``)."""
        messages = []
        label = self._label
        if not math.isfinite(self._duration_hours) or self._duration_hours < 0.0:
            messages.append("Error: " + label + ": DurationHours must be finite and not negative.")
        if not self._parent.parameters_valid:
            messages.append("Error: " + label + ": the parent distribution's parameters are invalid.")
        if self._variable is not FrequencyVariable.PRECIPITATION_DEPTH and self._depth_basis is DepthBasis.POINT:
            messages.append("Warning: " + label + ": DepthBasis applies only to precipitation depth; it is ignored for "
                            + self._variable.value + ".")
        self._validate_ordinates(messages, label)
        if isinstance(self._parent, EmpiricalDistribution) and (self._is_uncertain or self._imported is not None):
            messages.append("Error: " + label + ": an empirical parent must remain certain.")
            return messages
        if not self._is_uncertain:
            return messages
        if not (0.0 < self._confidence_interval_width < 1.0):
            messages.append("Error: " + label + ": ConfidenceIntervalWidth must lie strictly inside (0, 1).")
        if self._imported is not None:
            expected = self._parent.number_of_parameters
            if self._imported.values.shape[1] != expected:
                messages.append("Error: " + label + ": imported parameter set 1 must carry " + str(expected)
                                + " values for the " + self._parent.type_name + " parent.")
            return messages
        if not (self.MINIMUM_REALIZATIONS <= self._realizations <= self.MAXIMUM_REALIZATIONS):
            messages.append("Error: " + label + ": Realizations must lie in [100, 1,000,000].")
        if self._prng_seed <= 0:
            messages.append("Error: " + label + ": PRNGSeed must be strictly positive for reproducible sampling.")
        length = self._effective_record_length
        if not (math.isfinite(length) and self.MINIMUM_RECORD_LENGTH <= length <= self.MAXIMUM_RECORD_LENGTH):
            messages.append("Error: " + label + ": EffectiveRecordLength must lie in [10, 10,000] years.")
        if self._method is FrequencyUncertaintyMethod.BOOTSTRAP:
            if abs(length - round(length)) > 1e-9:
                messages.append("Error: " + label + ": the bootstrap needs a whole-year EffectiveRecordLength.")
            return messages
        if not self._parent.has_parameter_covariance:
            messages.append("Error: " + label + ": the " + self._parent.type_name + " distribution exposes no "
                            "MLE-asymptotic covariance; use the bootstrap method.")
        if (self._method is FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
                and not isinstance(self._parent, GeneralizedExtremeValue)):
            messages.append("Error: " + label + ": the linked asymptotic normal is defined for the GEV (identity on "
                            "location and shape, log on scale); the " + self._parent.type_name
                            + " distribution is not supported.")
        return messages

    def _validate_ordinates(self, messages: list[str], label: str) -> None:
        """Append the ordinate messages (``ValidateOrdinates``)."""
        ordinates = self._ordinates
        if ordinates.size < 3:
            messages.append("Error: " + label + ": ProbabilityOrdinates needs at least three AEPs.")
            return
        for i in range(ordinates.size):
            aep = ordinates[i]
            if not (self.MINIMUM_ORDINATE <= aep <= self.MAXIMUM_ORDINATE):
                messages.append("Error: " + label + ": ProbabilityOrdinates must lie in [1E-09, 0.999], where the "
                                "mean-curve summary resolves.")
                return
            if i > 0 and not (aep < ordinates[i - 1]):
                messages.append("Error: " + label + ": ProbabilityOrdinates must be strictly decreasing AEPs.")
                return

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the configuration and, for an uncertain curve, that it is estimated (``Validate``).

        Returns
        -------
        tuple of (bool, list of str)
            The validity flag and the messages, each naming the curve.
        """
        messages = self._validate_configuration()
        if self._is_uncertain and self._results is None:
            messages.append("Error: " + self._label + " is uncertain but not estimated; call Estimate().")
        return all(not m.startswith("Error:") for m in messages), messages

    # ------------------------------------------------------------------ estimation

    def _summarize(self, rows: np.ndarray, valid: np.ndarray, aeps: np.ndarray,
                   record_parameter_sets: bool) -> UncertaintySummary:
        """Summarize rows on exceedance ordinates (``Summarize``)."""
        return summarize_ensemble(self._parent, rows, 1.0 - np.asarray(aeps, dtype=np.float64), valid=valid,
                                  alpha=1.0 - self._confidence_interval_width,
                                  record_parameter_sets=record_parameter_sets)

    def _materialize(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the rows as the family's distributions would report them, and the validity mask (``MaterializeRows``)."""
        values = np.asarray(rows, dtype=np.float64)
        mask = validity_mask(self._parent, values)
        if isinstance(self._parent, GeneralizedExtremeValue):
            return values, mask
        normalized = values.copy()
        for i in np.flatnonzero(mask):
            normalized[i] = family_distribution(self._parent, values[i].tolist()).parameters
        return normalized, mask

    def estimate(self, progress: Callable[[int], None] | None = None,
                 cancel: Callable[[], bool] | None = None) -> None:
        """Estimate the curve (``Estimate()``).

        A certain curve stores its mode only. An uncertain curve draws ``realizations`` parameter
        sets by ``method`` at ``effective_record_length`` with ``prng_seed`` and summarizes them on
        ``probability_ordinates``. An imported ensemble is re-summarized from its stored rows.

        Parameters
        ----------
        progress : callable, optional
            Called with the count of parameter sets materialized, in blocks of 500.
        cancel : callable, optional
            Polled between blocks; returning True stops the estimate and leaves the curve unestimated.

        Raises
        ------
        RuntimeError
            If the configuration has errors, every draw (or every bootstrap refit) is invalid, or the
            covariance is unavailable.
        EstimationCancelled
            When ``cancel`` returns True.
        """
        errors = [m for m in self._validate_configuration() if m.startswith("Error:")]
        if errors:
            raise RuntimeError(self._label + " cannot be estimated: " + " ".join(errors))
        self.invalidate_estimate()
        if not self._is_uncertain:
            self._results = self._mode_only()
            return
        if self._imported is not None:
            self._commit_imported(self._build_imported_summary(self._imported))
            return
        if self._method is FrequencyUncertaintyMethod.BOOTSTRAP:
            self._estimate_bootstrap(progress, cancel)
            return
        warnings: list[str] = []
        sets = ParameterSampler(self._method, self._draw_design, self._parent, self._realizations, self._prng_seed,
                                _ESTIMATE_REMEDY).sets(self._effective_record_length)
        rows, mask = self._materialize(sets)
        for start in range(0, self._realizations, self.PROGRESS_BLOCK_SIZE):
            if cancel is not None and cancel():
                raise EstimationCancelled(self._label + ": the estimate was cancelled.")
            if progress is not None:
                progress(min(start + self.PROGRESS_BLOCK_SIZE, self._realizations))
        failed = self._realizations - int(np.count_nonzero(mask))
        if failed == self._realizations:
            raise RuntimeError("Every sampled parameter set is invalid at the effective record length; the ensemble "
                               "cannot be formed.")
        if failed > 0:
            warnings.append("Warning: " + str(failed) + " of " + str(self._realizations) + " sampled parameter sets are "
                            "invalid and excluded from the ensemble.")
        if cancel is not None and cancel():
            raise EstimationCancelled(self._label + ": the estimate was cancelled.")
        self._results = self._summarize(rows, mask, self._ordinates, True)
        self._warnings = warnings

    def _estimate_bootstrap(self, progress: Callable[[int], None] | None,
                            cancel: Callable[[], bool] | None) -> None:
        """Draw and summarize the parametric bootstrap ensemble (``DrawBootstrap`` then ``Summarize``)."""
        if progress is not None:
            progress(0)
        with net_errors():
            analysis = BootstrapAnalysis(self._parent.clone(), self._estimation_method,
                                         int(round(self._effective_record_length)), self._realizations,
                                         self._prng_seed)
        try:
            members = analysis.members()
        except Exception as error:
            # Numerics throws an AggregateException when every replication fails.
            if type(error).__name__ == "AggregateException":
                raise RuntimeError("Every bootstrap replication failed. Increase the effective record length or "
                                   "review the parent and the estimation method.") from error
            raise
        if cancel is not None and cancel():
            raise EstimationCancelled(self._label + ": the estimate was cancelled.")
        failed = analysis.failed_replications
        warnings: list[str] = []
        if failed > 0:
            warnings.append("Warning: " + str(failed) + " of " + str(self._realizations) + " bootstrap replications "
                            "failed and are excluded from the ensemble.")
        if progress is not None:
            progress(self._realizations)
        rows = analysis.parameters()
        self._results = summarize_members(self._parent, members, 1.0 - self._ordinates,
                                          alpha=1.0 - self._confidence_interval_width, parameter_sets=rows)
        self._warnings = warnings

    def _mode_only(self) -> UncertaintySummary:
        """Return a certain curve's summary: the parent and its quantiles on the ordinates."""
        mode = np.asarray(self._parent.inverse_cdf(1.0 - self._ordinates), dtype=np.float64)
        return UncertaintySummary(self.parent_distribution, mode)

    def _build_imported_summary(self, imported: ParameterEnsemble) -> tuple[UncertaintySummary, ParameterEnsemble,
                                                                            int, int]:
        """Summarize imported rows without changing the curve (``BuildImportedSummary``)."""
        equal = imported.equal_weight(self._prng_seed)
        rows, mask = self._materialize(equal.values)
        failed = equal.size - int(np.count_nonzero(mask))
        if failed == equal.size:
            raise RuntimeError("Every imported parameter set is invalid for the " + self._parent.type_name + " parent.")
        summary = self._summarize(rows, mask, self._ordinates, False)
        served = equal if failed == 0 else ParameterEnsemble(equal.family, equal.values[mask],
                                                             equal.row_weights[mask], source=equal.source,
                                                             base=equal.base)
        return summary, served, failed, equal.size

    def _commit_imported(self, summary: tuple[UncertaintySummary, ParameterEnsemble, int, int]) -> None:
        """Store an imported summary, the served ensemble and the excluded-row warning (``CommitImportedSummary``)."""
        results, served, failed, total = summary
        self._results = results
        self._served = served
        if failed > 0:
            self._warnings.append("Warning: " + str(failed) + " of " + str(total) + " imported parameter sets are "
                                  "invalid and excluded from the summary and the realizations.")

    def estimate_ensemble(self, ensemble: ParameterEnsemble) -> None:
        """Store an external parameter ensemble and summarize it (``Estimate(IList<ParameterSet>)``).

        Unequal weights are first resampled by weight (seeded with ``prng_seed``) into an
        equal-weight ensemble of the same size, because the summary ignores weights; the original
        rows and weights are kept and digested. The curve becomes uncertain with ``realizations``
        equal to the row count.

        Parameters
        ----------
        ensemble : ParameterEnsemble
            At least one row of finite values in the parent's parameter count, with finite,
            non-negative weights (or none).

        Raises
        ------
        TypeError
            If ``ensemble`` is None or not a ``ParameterEnsemble``.
        ValueError
            If a row carries the wrong number of values for the parent.
        RuntimeError
            If every row is invalid for the parent family; the curve is then left unchanged.
        """
        if isinstance(self._parent, EmpiricalDistribution):
            raise ValueError("An empirical parent cannot import a parameter ensemble; it must remain certain.")
        if ensemble is None:
            raise null_error("ensemble")
        if not isinstance(ensemble, ParameterEnsemble):
            raise TypeError("ensemble must be a ParameterEnsemble.")
        expected = self._parent.number_of_parameters
        if ensemble.values.shape[1] != expected:
            raise ValueError("Parameter set 1 must carry " + str(expected) + " values for the " + self._parent.type_name
                             + "ensemble:  parent.")
        summary = self._build_imported_summary(ensemble)
        self.invalidate_estimate()
        self._imported = ensemble
        self._is_uncertain = True
        self._realizations = ensemble.size
        self._commit_imported(summary)

    def clear_imported_ensemble(self) -> None:
        """Drop an imported ensemble; ``realizations`` returns to the default (``ClearImportedEnsemble``)."""
        if self._imported is None:
            return
        self._imported = None
        self._realizations = self.DEFAULT_REALIZATIONS
        self.invalidate_estimate()

    def sample_function(self) -> UnivariateDistribution | EmpiricalDistribution:
        """Return the point-estimate curve (``SampleFunction``).

        Returns
        -------
        UnivariateDistribution or EmpiricalDistribution
            For an uncertain curve the mean curve tabulated on the ordinates (normal-Z, exact at the
            nodes, holding its end nodes); otherwise a copy of the parent.

        Raises
        ------
        RuntimeError
            If an uncertain curve is not estimated.
        """
        if not self._is_uncertain:
            return _clone_distribution(self._parent)
        if self._results is None or self._results.mean_curve is None:
            raise RuntimeError(self._label + " is not estimated; call Estimate() first.")
        return create_tabulated_curve(self._ordinates, self._results.mean_curve)

    # ------------------------------------------------------------------ realizations

    @property
    def stored_ensemble(self) -> ParameterEnsemble | None:
        """The ensemble the samplers are served (``StoredEnsemble``), or None when there is none.

        For an import: the equal-weight resample without the rows the family refuses. For a drawn
        ensemble: the recorded parameter sets with finite values (weight zero, the ``ParameterSet``
        default).
        """
        if self._imported is not None:
            if self._served is None:
                equal = self._imported.equal_weight(self._prng_seed)
                mask = validity_mask(self._parent, equal.values)
                if not mask.any():
                    return None
                self._served = equal if mask.all() else ParameterEnsemble(equal.family, equal.values[mask],
                                                                          equal.row_weights[mask], source=equal.source,
                                                                          base=equal.base)
            return self._served
        if self._results is None or self._results.parameter_sets is None:
            return None
        rows = self._results.parameter_sets
        finite = np.all(np.isfinite(rows), axis=1)
        if not finite.any():
            return None
        base = self._parent.base if self._parent.type_name in LOG_BASE_FAMILIES else None
        return ParameterEnsemble(self._parent.type_name, rows[finite], np.zeros(int(np.count_nonzero(finite))),
                                 base=base)

    def assign_percentiles(self, percentiles: Sequence[float]) -> None:
        """Accept and ignore driver percentiles (the curve serves its own ensemble).

        Parameters
        ----------
        percentiles : sequence of float
            The percentiles.

        Raises
        ------
        TypeError
            If ``percentiles`` is None.
        """
        if percentiles is None:
            raise TypeError("The percentiles cannot be null.")

    def initialize(self, count: int, seed: int) -> None:
        """Materialize ``count`` realizations from the stored ensemble (``Initialize``).

        Parameters
        ----------
        count : int
            The realization count.
        seed : int
            The weighted-draw seed (used when ``count`` differs from the stored rows).

        Raises
        ------
        ValueError
            If ``count`` is not positive.
        RuntimeError
            If an uncertain curve is not estimated or has no valid rows to serve.
        """
        if int(count) < 1:
            raise ValueError("The realization count must be positive.")
        count = int(count)
        if not self._is_uncertain:
            self._instances = [_clone_distribution(self._parent) for _ in range(count)]
        else:
            if self._results is None:
                raise RuntimeError(self._label + " is not estimated; call Estimate() before the run.")
            rows = self.stored_ensemble
            if rows is None:
                raise RuntimeError(self._label + " has no valid parameter sets to serve; import or estimate the ensemble "
                                   "again.")
            # The served rows are equal-weight (an import is resampled by weight first; drawn rows carry no
            # weight), so the identity at an equal count honours the weights and keeps a stratified draw intact.
            mapping = np.arange(count) if count == rows.size else rows.draw_weighted_rows(count, seed)
            values = rows.values.tolist()
            self._instances = [family_distribution(self._parent, values[i]) for i in mapping.tolist()]
        self._initialized = True

    def get_realization(self, index: int) -> UnivariateDistribution | EmpiricalDistribution:
        """Return one initialized realization (``GetRealization``).

        Parameters
        ----------
        index : int
            The realization index.

        Returns
        -------
        UnivariateDistribution or EmpiricalDistribution
            The realization; an empirical table is a defensive copy.

        Raises
        ------
        RuntimeError
            If the curve is not initialized.
        IndexError
            If the index is out of range.
        """
        if not self._initialized:
            raise RuntimeError(self._label + " must be initialized before use.")
        if index < 0 or index >= len(self._instances):
            raise IndexError("The realization index is out of range.")
        realization = self._instances[index]
        return copy.deepcopy(realization) if isinstance(realization, EmpiricalDistribution) else realization

    def summarize_at(self, aeps: Sequence[float]) -> UncertaintySummary:
        """Summarize the stored ensemble at other ordinates, without changing the curve (``SummarizeAt``).

        Parameters
        ----------
        aeps : sequence of float
            Strictly decreasing AEPs within [1e-9, 0.999].

        Returns
        -------
        UncertaintySummary
            The summaries at those AEPs (no parameter sets).

        Raises
        ------
        TypeError
            If ``aeps`` is None.
        RuntimeError
            If the curve has no estimated ensemble.
        ValueError
            If the AEPs are out of range or not strictly decreasing.
        """
        if aeps is None:
            raise null_error("aeps")
        if not self._is_uncertain or self._results is None:
            raise RuntimeError(self._label + " has no estimated ensemble to summarize.")
        values = np.array(aeps, dtype=np.float64).ravel()
        for i in range(values.size):
            if not (self.MINIMUM_ORDINATE <= values[i] <= self.MAXIMUM_ORDINATE) or (
                    i > 0 and not (values[i] < values[i - 1])):
                raise ValueError("aeps: The AEPs must be strictly decreasing within [1E-09, 0.999].")
        rows = self.stored_ensemble
        if rows is None:
            raise ValueError("sampled_distributions: Sampled distributions cannot be null or empty.")
        normalized, mask = self._materialize(rows.values)
        return self._summarize(normalized, mask, values, False)

    # ------------------------------------------------------------------ conversion

    def convert_to(self, target: UnitSystem | str) -> FrequencyCurve:
        """Return the curve in another unit system (``ConvertTo``).

        The location and scale of a GEV, Gumbel or Normal parent (and of every imported or drawn
        row) are multiplied by ``unit_factor``; an import is re-digested and re-summarized, a drawn
        estimate re-summarized from its scaled rows.

        Parameters
        ----------
        target : UnitSystem or str
            The wanted unit system.

        Returns
        -------
        FrequencyCurve
            The converted copy (a plain copy when the system is unchanged).

        Raises
        ------
        ValueError
            If the parent is not a location-scale family (the conversion would not be exact).
        """
        target = UnitSystem(target)
        converted = self.clone()
        if target is self._unit_system:
            return converted
        factor = unit_factor(self._variable, self._unit_system, target)
        if self._parent.type_name not in _LOCATION_SCALE_FAMILIES:
            raise ValueError("Converting a " + self._parent.type_name + " curve between unit systems is not supported; it "
                             "is exact only for location–scale families (GEV, Gumbel, Normal).")
        parameters = np.array(self._parent.parameters, dtype=np.float64)
        parameters[:2] = parameters[:2] * factor
        converted._unit_system = target
        converted._parent = family_distribution(self._parent, parameters.tolist())
        if self._imported is not None:
            scaled = self._imported.values.copy()
            scaled[:, :2] = scaled[:, :2] * factor
            converted._imported = ParameterEnsemble(self._imported.family, scaled, self._imported.weights,
                                                    source=self._imported.source, base=self._imported.base)
            converted._served = None
        if self._results is not None:
            converted._results = None
            converted._warnings = list(self._warnings)
            if not self._is_uncertain:
                converted._results = converted._mode_only()
            elif self._imported is not None:
                converted._warnings = []
                assert converted._imported is not None
                converted._commit_imported(converted._build_imported_summary(converted._imported))
            else:
                rows = (np.zeros((0, parameters.size)) if self._results.parameter_sets is None
                        else self._results.parameter_sets.copy())
                rows[:, :2] = rows[:, :2] * factor
                normalized, mask = converted._materialize(rows)
                converted._results = converted._summarize(normalized, mask, converted._ordinates, True)
        return converted

    # ------------------------------------------------------------------ records

    def _configuration(self) -> dict[str, Any]:
        """Return the hashed members as a JSON-ready dictionary."""
        return {"variable": self._variable.value, "unit_system": self._unit_system.value,
                "duration_hours": self._duration_hours, "depth_basis": self._depth_basis.value,
                "parent": _parent_record(self._parent),
                "is_uncertain": self._is_uncertain, "method": self._method.value,
                "draw_design": self._draw_design.value, "effective_record_length": self._effective_record_length,
                "estimation_method": self._estimation_method, "realizations": self._realizations,
                "prng_seed": self._prng_seed, "confidence_interval_width": self._confidence_interval_width,
                "probability_ordinates": self._ordinates.tolist(),
                "ensemble_imported": self._imported is not None,
                "imported_ensemble": None if self._imported is None else self._imported.to_dict()}

    def to_dict(self) -> dict[str, Any]:
        """Return the ``stochastics.frequency.curve`` 1.0 record.

        Returns
        -------
        dict
            The contract and version, identity and display members, the configuration, the
            imported ensemble (``stochastics.numerics.parameter-ensemble`` record) and the estimate
            (NaN written as null).
        """
        results = None
        if self._results is not None:
            results = {"mode_curve": _array_or_none(self._results.mode_curve),
                       "mean_curve": _array_or_none(self._results.mean_curve),
                       "confidence_intervals": _array_or_none(self._results.confidence_intervals),
                       "parameter_sets": _array_or_none(self._results.parameter_sets)}
        return {"contract": CONTRACT, "version": CONTRACT_VERSION, "id": self.id, "name": self.name,
                "description": self.description, **self._configuration(), "ensemble_digest": self.ensemble_digest,
                "results": results, "estimation_warnings": list(self._warnings)}

    def to_json(self, path: str | Path | None = None) -> str:
        """Return (and optionally write) the JSON record.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            A file to write as UTF-8 with LF line ends.

        Returns
        -------
        str
            The JSON text (doubles in shortest round-trip form).
        """
        text = json.dumps(self.to_dict(), indent=1) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8", newline="\n")
        return text

    @classmethod
    def from_dict(cls, record: dict[str, Any]) -> FrequencyCurve:
        """Rebuild a curve from its record; missing members take the curve defaults.

        Parameters
        ----------
        record : dict
            A ``stochastics.frequency.curve`` 1.0 record.

        Returns
        -------
        FrequencyCurve
            The curve.

        Raises
        ------
        TypeError
            If ``record`` is None.
        ValueError
            If the contract differs or the recorded ensemble digest does not match the rows.
        """
        if record is None:
            raise null_error("record")
        if record.get("contract", CONTRACT) != CONTRACT or record.get("version", CONTRACT_VERSION) != CONTRACT_VERSION:
            raise ValueError(f"Not a {CONTRACT} {CONTRACT_VERSION} record.")
        curve = cls()
        if record.get("id"):
            curve.id = str(record["id"])
        curve.name = str(record.get("name", ""))
        curve.description = str(record.get("description", ""))
        curve._variable = FrequencyVariable(record.get("variable", "PrecipitationDepth"))
        curve._unit_system = UnitSystem(record.get("unit_system", "USCustomary"))
        curve._duration_hours = float(record.get("duration_hours", 24.0))
        curve._depth_basis = DepthBasis(record.get("depth_basis", "BasinAverage"))
        parent = record.get("parent")
        if parent is not None:
            curve._parent = _parent_from_record(parent)
        curve._is_uncertain = bool(record.get("is_uncertain", True))
        if isinstance(curve._parent, EmpiricalDistribution) and (
                curve._is_uncertain or record.get("ensemble_imported") or record.get("imported_ensemble") is not None):
            raise ValueError("An empirical parent must remain certain and cannot carry a parameter ensemble.")
        curve._method = coerce_method(record.get("method", "LinkedAsymptoticNormal"))
        curve._draw_design = coerce_draw_design(record.get("draw_design", "LatinHypercube"))
        curve._effective_record_length = float(record.get("effective_record_length", cls.DEFAULT_EFFECTIVE_RECORD_LENGTH))
        curve._estimation_method = str(record.get("estimation_method", "MethodOfMoments"))
        curve._realizations = int(record.get("realizations", cls.DEFAULT_REALIZATIONS))
        curve._prng_seed = int(record.get("prng_seed", cls.DEFAULT_SEED))
        curve._confidence_interval_width = float(record.get("confidence_interval_width",
                                                            cls.DEFAULT_CONFIDENCE_INTERVAL_WIDTH))
        if record.get("probability_ordinates") is not None:
            curve._ordinates = np.array(record["probability_ordinates"], dtype=np.float64)
        imported = record.get("imported_ensemble")
        if record.get("ensemble_imported") and imported is None:
            raise ValueError(curve._label + ": the imported ensemble is empty; import at least one parameter set.")
        if imported is not None:
            curve._imported = ParameterEnsemble.from_json(json.dumps(imported))
            if record.get("ensemble_digest") not in (None, "", curve._imported.digest):
                raise ValueError("The recorded ensemble digest does not match the imported rows.")
        results = record.get("results")
        if results is not None:
            if isinstance(curve._parent, EmpiricalDistribution) and any(
                    results.get(field) is not None for field in ("mean_curve", "confidence_intervals", "parameter_sets")):
                raise ValueError("An empirical parent cannot carry uncertainty summaries or parameter sets.")
            curve._results = UncertaintySummary(curve.parent_distribution, _read_array(results.get("mode_curve")),
                                                _read_array(results.get("confidence_intervals")),
                                                _read_array(results.get("mean_curve")),
                                                _read_array(results.get("parameter_sets")))
        curve._warnings = [str(w) for w in record.get("estimation_warnings", ())]
        return curve

    @classmethod
    def from_json(cls, source: str | Path) -> FrequencyCurve:
        """Read a curve from a JSON file or text.

        Parameters
        ----------
        source : str or pathlib.Path
            A path to a ``.json`` file, or the JSON text itself.

        Returns
        -------
        FrequencyCurve
            The curve.
        """
        text = source.read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
        if not text.lstrip().startswith("{"):
            text = Path(text).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))

    def content_hash(self) -> str:
        """Return the SHA-256 of the canonical JSON of the hashed members.

        The identity, the display members and the derived estimate are excluded; an imported
        ensemble's rows and weights are content and enter through their digest
        (``ensemble_digest``), so its free-text ``source`` label does not, as the reference hash keeps only
        the ``EnsembleDigest``.

        Returns
        -------
        str
            The lowercase hexadecimal digest.
        """
        members = self._configuration()
        members["imported_ensemble"] = self.ensemble_digest
        text = json.dumps(members, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def summary_table(self) -> dict[str, np.ndarray]:
        """Return the estimate on the ordinates as columns: AEP, mode, mean, lower and upper limits.

        Returns
        -------
        dict
            ``aep``, ``mode``, and for an uncertain estimate ``mean``, ``lower`` and ``upper``.

        Raises
        ------
        RuntimeError
            If the curve is not estimated.
        """
        if self._results is None:
            raise RuntimeError(self._label + " is not estimated; call Estimate() first.")
        table = {"aep": self._ordinates.copy(), "mode": np.array(self._results.mode_curve)}
        if self._results.mean_curve is not None and self._results.confidence_intervals is not None:
            table["mean"] = np.array(self._results.mean_curve)
            table["lower"] = np.array(self._results.confidence_intervals[:, 0])
            table["upper"] = np.array(self._results.confidence_intervals[:, 1])
        return table

    def to_parquet(self, path: str | Path) -> Path:
        """Write ``summary_table`` as a Parquet file (requires ``pyarrow``).

        Parameters
        ----------
        path : str or pathlib.Path
            The file to write.

        Returns
        -------
        pathlib.Path
            The written path.

        Raises
        ------
        RuntimeError
            If the curve is not estimated.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        target = Path(path)
        table = pa.table(self.summary_table())
        metadata = {b"contract": CONTRACT.encode(), b"version": CONTRACT_VERSION.encode(),
                    b"content_hash": self.content_hash().encode()}
        pq.write_table(table.replace_schema_metadata(metadata), target)
        return target
