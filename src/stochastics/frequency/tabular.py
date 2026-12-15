"""Tabulated frequency curves: the empirical distribution, the expected-curve table and the uncertain tabular curve.

The pieces a tabulated frequency curve is made of:

- ``EmpiricalDistribution`` is ``Numerics.Distributions.EmpiricalDistribution`` for ascending
  (value, non-exceedance probability) nodes, evaluated by Numerics: ``cdf`` interpolates the
  probability between the bracketing nodes and ``ppf`` the value, both in the transformed
  coordinates (``Transform.NORMAL_Z`` on the probability axis by default, the probability-paper
  convention), holding the end nodes outside the table unless ``extrapolation`` opens a side, with
  the ``1e-16`` far-tail floors of ``InverseCDF``.
- ``create_tabulated_curve`` is ``PrecipitationFrequency.CreateTabulatedCurve``: the simulation
  input of an expected curve, exact at every (AEP, depth) node.
- ``UncertainPairedData`` holds one distribution per non-exceedance probability
  (``UncertainOrderedPairedData``); ``curve_sample(p)`` takes every node's ``p`` quantile, the
  co-monotonic curve draw.
- ``TabularFrequencyCurve`` is the ``TabularFrequencyCurve`` hazard: realizations are the curve
  samples at driver-assigned percentiles, the point estimate the median sample. Its XML form is
  not provided; ``to_dict`` and ``from_dict`` carry it as JSON.

The interpolation is the Numerics ``OrderedPairedData`` lookup behind ``EmpiricalDistribution``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import uuid
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import numpy as np

from stochastics.frequency._common import argument_error, null_error
from stochastics.frequency.enums import DepthBasis, ExtrapolationSides, FrequencyVariable, UnitSystem
from stochastics.frequency.sampler import distribution_from_record, distribution_record
from pynumerics.distributions import Empirical, UnivariateDistribution

from pynumerics.errors import net_errors
from pynumerics.enums import Transform

__all__ = [
    "EmpiricalDistribution",
    "TabularFrequencyCurve",
    "UncertainPairedData",
    "create_tabulated_curve",
]

def _coerce_transform(transform: Transform | str, name: str) -> Transform:
    """Return a ``Transform`` from a member or its value."""
    if isinstance(transform, Transform):
        return transform
    try:
        return Transform(transform)
    except ValueError:
        raise ValueError(f"{name} must be one of {[t.value for t in Transform]}; got {transform!r}.") from None


class EmpiricalDistribution:
    """A distribution tabulated by ascending (value, non-exceedance probability) nodes (``EmpiricalDistribution``).

    Parameters
    ----------
    x_values : sequence of float
        The values, non-decreasing (at least two).
    probabilities : sequence of float
        The non-exceedance probabilities, strictly increasing within ``[0, 1]``.
    x_transform : Transform or str, optional
        The value-axis transform (default ``Transform.NONE``).
    probability_transform : Transform or str, optional
        The probability-axis transform (default ``Transform.NORMAL_Z``).
    extrapolation : ExtrapolationSides, optional
        The sides that extrapolate the end segments instead of holding the end nodes
        (default ``ExtrapolationSides.NONE``).
    source_aeps : sequence of float, optional
        The original exceedance probabilities, when known. Each must map exactly to its
        non-exceedance node as ``1 - aep``; retaining these avoids subtractive rounding in source records.

    Raises
    ------
    ValueError
        If the two series differ in length.

    Notes
    -----
    Construction records validity as Numerics does; evaluating an invalid table raises
    ``ValueError`` with the Numerics ordering or range message.

    Examples
    --------
    >>> from stochastics.frequency.tabular import EmpiricalDistribution
    >>> table = EmpiricalDistribution([3.0, 4.5, 6.8], [0.5, 0.9, 0.99])
    >>> float(table.inverse_cdf(0.9))
    4.5
    """

    type_name = "Empirical"
    """The ``UnivariateDistributionType`` name."""

    def __init__(self, x_values: Any, probabilities: Any, *, x_transform: Transform | str = Transform.NONE,
                 probability_transform: Transform | str = Transform.NORMAL_Z,
                 extrapolation: ExtrapolationSides = ExtrapolationSides.NONE, source_aeps: Any = None) -> None:
        x = np.array(x_values, dtype=np.float64).ravel()
        p = np.array(probabilities, dtype=np.float64).ravel()
        if x.size != p.size:
            raise argument_error("The value and probability arrays must have the same length.", "probabilities")
        x.setflags(write=False)
        p.setflags(write=False)
        self._x = x
        self._p = p
        self._source_aeps = None
        if source_aeps is not None:
            aeps = np.array(source_aeps, dtype=np.float64).ravel()
            if (aeps.shape != p.shape or not np.all(np.isfinite(aeps))
                    or not np.array_equal(1.0 - aeps, p)):
                raise ValueError("source_aeps must match the non-exceedance nodes exactly as 1 - aep.")
            aeps.setflags(write=False)
            self._source_aeps = aeps
        with net_errors():
            self._table = Empirical(x, p)
        self.x_transform = x_transform
        self.probability_transform = probability_transform
        self.extrapolation = extrapolation

    @property
    def x_transform(self) -> Transform:
        """The value-axis transform (``XTransform``); settable."""
        return self._x_transform

    @x_transform.setter
    def x_transform(self, value: Transform | str) -> None:
        self._x_transform = _coerce_transform(value, "x_transform")
        self._table.x_transform = self._x_transform

    @property
    def probability_transform(self) -> Transform:
        """The probability-axis transform (``ProbabilityTransform``); settable."""
        return self._probability_transform

    @probability_transform.setter
    def probability_transform(self, value: Transform | str) -> None:
        self._probability_transform = _coerce_transform(value, "probability_transform")
        self._table.probability_transform = self._probability_transform

    @property
    def extrapolation(self) -> ExtrapolationSides:
        """The sides that extrapolate instead of holding the end nodes (``Extrapolation``); settable."""
        return self._extrapolation

    @extrapolation.setter
    def extrapolation(self, value: ExtrapolationSides) -> None:
        self._extrapolation = ExtrapolationSides(int(value))
        self._table.extrapolation = self._extrapolation.name

    def __deepcopy__(self, memo: dict) -> EmpiricalDistribution:
        """Return an independent table over the same nodes and settings (its own Numerics object)."""
        return EmpiricalDistribution(self._x, self._p, x_transform=self._x_transform,
                                     probability_transform=self._probability_transform,
                                     extrapolation=self._extrapolation, source_aeps=self._source_aeps)

    @property
    def x_values(self) -> np.ndarray:
        """The node values (read-only)."""
        return self._x

    @property
    def probabilities(self) -> np.ndarray:
        """The node non-exceedance probabilities (read-only)."""
        return self._p

    @property
    def source_aeps(self) -> np.ndarray | None:
        """The original exceedance nodes (read-only), or None when only non-exceedance nodes were supplied."""
        return self._source_aeps

    @property
    def parameters_valid(self) -> bool:
        """Whether the nodes form a valid table (``ParametersValid``)."""
        return self._table.parameters_valid

    @property
    def minimum(self) -> float:
        """The first node value (``Minimum``)."""
        return float(self._x[0])

    @property
    def maximum(self) -> float:
        """The last node value (``Maximum``)."""
        return float(self._x[-1])

    @property
    def net(self) -> Any:
        """The wrapped ``Numerics.Distributions.EmpiricalDistribution``."""
        return self._table.net

    def cdf(self, x: Any) -> Any:
        """Return the non-exceedance probability (``CDF``), clamped to ``[0, 1]``.

        Parameters
        ----------
        x : float or array_like
            The values.

        Returns
        -------
        float or numpy.ndarray
            The probabilities.

        Raises
        ------
        ValueError
            If the table is invalid.
        """
        with net_errors():
            return self._table.cdf(x)

    def inverse_cdf(self, probability: Any) -> Any:
        """Return the value of a non-exceedance probability (``InverseCDF``).

        Parameters
        ----------
        probability : float or array_like
            Probabilities in ``[0, 1]``.

        Returns
        -------
        float or numpy.ndarray
            The values.

        Raises
        ------
        ValueError
            If a probability lies outside ``[0, 1]`` or the table is invalid.
        """
        with net_errors():
            return self._table.inverse_cdf(probability)

    def __repr__(self) -> str:
        """Return a short representation."""
        return f"EmpiricalDistribution({self._x.size} nodes, {self.probability_transform.value})"


def create_tabulated_curve(aeps: Any, depths: Any) -> EmpiricalDistribution:
    """Build the tabulated frequency curve through (AEP, depth) nodes (``CreateTabulatedCurve``).

    The curve interpolates depth linearly in the standard normal variate of the non-exceedance
    probability, is exact at every node, and holds the end nodes outside the table.

    Parameters
    ----------
    aeps : sequence of float
        The node AEPs, distinct and strictly inside (0, 1), in any order.
    depths : sequence of float
        The node depths, finite and strictly increasing with rarity.

    Returns
    -------
    EmpiricalDistribution
        The table (no value transform, normal-Z probabilities, no extrapolation).

    Raises
    ------
    TypeError
        If a series is None.
    ValueError
        If the lengths differ or fewer than two nodes are supplied, an AEP is outside (0, 1) or
        repeats, or a depth is not finite or does not increase with rarity.

    Examples
    --------
    >>> from stochastics.frequency.tabular import create_tabulated_curve
    >>> curve = create_tabulated_curve([0.5, 0.1, 0.01, 0.001], [3.0, 4.5, 6.8, 9.2])
    >>> float(curve.inverse_cdf(1.0 - 0.01))
    6.8
    """
    if aeps is None:
        raise null_error("aeps")
    if depths is None:
        raise null_error("depths")
    aep_values = [float(v) for v in aeps]
    depth_values = [float(v) for v in depths]
    if len(aep_values) != len(depth_values) or len(aep_values) < 2:
        raise argument_error("A tabulated curve needs at least two nodes with one depth per AEP.", "depths")
    for aep, depth in zip(aep_values, depth_values):
        if not (0.0 < aep < 1.0):
            raise argument_error("Every AEP must lie strictly inside (0, 1).", "aeps")
        if 1.0 - aep == 1.0:
            raise argument_error(f"The AEP {aep!r} is so small that 1 - AEP rounds to 1; its non-exceedance node "
                                 "cannot be represented.", "aeps")
        if not math.isfinite(depth):
            raise argument_error("Every depth must be finite.", "depths")
    order = sorted(range(len(aep_values)), key=lambda i: aep_values[i], reverse=True)
    x = [depth_values[i] for i in order]
    p = [1.0 - aep_values[i] for i in order]
    for k in range(1, len(order)):
        if not (p[k] > p[k - 1]):
            raise argument_error("The AEPs must be distinct.", "aeps")
        if not (x[k] > x[k - 1]):
            raise argument_error("The depths must increase strictly with rarity.", "depths")
    return EmpiricalDistribution(x, p, x_transform=Transform.NONE, probability_transform=Transform.NORMAL_Z,
                                 extrapolation=ExtrapolationSides.NONE,
                                 source_aeps=[aep_values[i] for i in order])


class UncertainPairedData:
    """One distribution per abscissa, sampled co-monotonically (``UncertainOrderedPairedData``).

    Parameters
    ----------
    x_values : sequence of float
        The abscissas (for a frequency curve, non-exceedance probabilities; for an areal-reduction
        curve, durations).
    distributions : sequence of UnivariateDistribution
        The ordinate distributions, one per abscissa.

    Raises
    ------
    ValueError
        If the two sequences differ in length.

    Examples
    --------
    >>> from stochastics.frequency.tabular import UncertainPairedData
    >>> from pynumerics.distributions import Normal
    >>> data = UncertainPairedData([0.5, 0.9], [Normal(10.0, 1.0), Normal(20.0, 2.0)])
    >>> data.curve_sample(0.5)[1].tolist()
    [10.0, 20.0]
    """

    def __init__(self, x_values: Sequence[float], distributions: Sequence[UnivariateDistribution]) -> None:
        x = np.array(x_values, dtype=np.float64).ravel()
        if x.size != len(distributions):
            raise ValueError("Each abscissa needs one distribution.")
        x.setflags(write=False)
        self._x = x
        self._distributions = tuple(distributions)

    @property
    def x_values(self) -> np.ndarray:
        """The abscissas (read-only)."""
        return self._x

    @property
    def distributions(self) -> tuple[UnivariateDistribution, ...]:
        """The ordinate distributions."""
        return self._distributions

    def __len__(self) -> int:
        """Return the number of ordinates."""
        return self._x.size

    def curve_sample(self, probability: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the curve at one percentile of every ordinate (``CurveSample(probability)``).

        Parameters
        ----------
        probability : float
            The percentile; values outside ``[0, 1]`` are clamped.

        Returns
        -------
        tuple of numpy.ndarray
            The abscissas and each ordinate distribution's quantile.
        """
        p = min(max(float(probability), 0.0), 1.0)
        return self._x.copy(), np.array([float(d.inverse_cdf(p)) for d in self._distributions])

    def to_dict(self) -> dict[str, Any]:
        """Return the data as a JSON-ready dictionary.

        Returns
        -------
        dict
            ``x_values`` and per ordinate the family and parameters.
        """
        return {"x_values": self._x.tolist(), "distributions": [distribution_record(d) for d in self._distributions]}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> UncertainPairedData:
        """Rebuild the data from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            ``x_values`` and ``distributions``.

        Returns
        -------
        UncertainPairedData
            The data.
        """
        return cls(values["x_values"], [distribution_from_record(d) for d in values["distributions"]])


class TabularFrequencyCurve:
    """An uncertain frequency curve tabulated by percentile curves (``TabularFrequencyCurve``).

    Realizations are curve samples at driver-assigned percentiles (``assign_percentiles`` before
    ``initialize``); the point estimate is the median sample. Each sample is an
    ``EmpiricalDistribution`` of the node quantiles at the node probabilities.

    Parameters
    ----------
    curve : UncertainPairedData, optional
        Non-exceedance probabilities (strictly increasing in (0, 1)) with one distribution each.
    name : str, optional
        The display name.
    description : str, optional
        The description.
    variable : FrequencyVariable, optional
        The quantity (default precipitation depth).
    unit_system : UnitSystem, optional
        The unit system of the values (default US customary).
    duration_hours : float, optional
        The duration represented, in hours (default 24).
    depth_basis : DepthBasis, optional
        Point or basin-average depths (default basin average).

    Examples
    --------
    >>> from stochastics.frequency.tabular import TabularFrequencyCurve, UncertainPairedData
    >>> from pynumerics.distributions import Normal
    >>> curve = TabularFrequencyCurve(UncertainPairedData([0.5, 0.9], [Normal(10.0, 1.0), Normal(20.0, 2.0)]))
    >>> curve.validate()[0]
    True
    """

    is_uncertain = True
    """A tabular curve always carries knowledge uncertainty."""

    requires_percentiles = True
    """Callers must assign one percentile per realization before ``initialize``."""

    def __init__(self, curve: UncertainPairedData | None = None, *, name: str = "", description: str = "",
                 variable: FrequencyVariable = FrequencyVariable.PRECIPITATION_DEPTH,
                 unit_system: UnitSystem = UnitSystem.US_CUSTOMARY, duration_hours: float = 24.0,
                 depth_basis: DepthBasis = DepthBasis.BASIN_AVERAGE) -> None:
        self.id = str(uuid.uuid4())
        self.name = name or ""
        self.description = description or ""
        self.variable = FrequencyVariable(variable)
        self.unit_system = UnitSystem(unit_system)
        self.duration_hours = float(duration_hours)
        self.depth_basis = DepthBasis(depth_basis)
        self._curve = curve
        self._percentiles = np.zeros(0)
        self._realizations: list[EmpiricalDistribution] = []
        self._initialized = False

    @property
    def curve(self) -> UncertainPairedData | None:
        """The tabulated uncertain curve; setting it discards initialized realizations."""
        return self._curve

    @curve.setter
    def curve(self, value: UncertainPairedData | None) -> None:
        if value is not self._curve:
            self._curve = value
            self._initialized = False

    def assign_new_id(self) -> None:
        """Assign a new persistent identity, for duplication flows."""
        self.id = str(uuid.uuid4())

    @property
    def _label(self) -> str:
        return "Tabular frequency curve" if not self.name else f"Tabular frequency curve '{self.name}'"

    def assign_percentiles(self, percentiles: Sequence[float]) -> None:
        """Store the caller's percentiles, one per realization (``AssignPercentiles``).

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
        self._percentiles = np.array(percentiles, dtype=np.float64).ravel()
        self._initialized = False

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the descriptors and the table (``Validate``).

        Returns
        -------
        tuple of (bool, list of str)
            The validity flag and the messages, each naming the curve.
        """
        messages = []
        label = self._label
        if not math.isfinite(self.duration_hours) or self.duration_hours < 0.0:
            messages.append("Error: " + label + ": DurationHours must be finite and not negative.")
        if self.variable is not FrequencyVariable.PRECIPITATION_DEPTH and self.depth_basis is DepthBasis.POINT:
            messages.append("Warning: " + label + ": DepthBasis applies only to precipitation depth; it is ignored for "
                            + self.variable.value + ".")
        if self._curve is None or len(self._curve) < 2:
            messages.append("Error: " + label + ": the uncertain curve requires at least two tabulated nodes.")
        else:
            x = self._curve.x_values
            for i in range(x.size):
                if not (0.0 < x[i] < 1.0) or (i > 0 and x[i] <= x[i - 1]):
                    messages.append("Error: " + label + ": the uncertain curve's X values must be strictly increasing "
                                    "non-exceedance probabilities in (0, 1).")
                    break
        if not bool(np.all((self._percentiles > 0.0) & (self._percentiles < 1.0))):
            messages.append("Error: " + label + ": the assigned percentiles must lie in (0, 1); 0 and 1 give infinite "
                            "quantiles of an unbounded node distribution.")
        return all(not m.startswith("Error:") for m in messages), messages

    def _require_valid(self) -> None:
        """Raise ``RuntimeError`` with the validation messages when the curve is invalid."""
        is_valid, messages = self.validate()
        if not is_valid:
            raise RuntimeError(self._label + " is invalid: " + " ".join(messages))

    def _wrap(self, percentile: float) -> EmpiricalDistribution:
        """Return the tabulated distribution of the curve at one uncertainty percentile."""
        assert self._curve is not None
        probabilities, quantiles = self._curve.curve_sample(percentile)
        return EmpiricalDistribution(quantiles, probabilities)

    def initialize(self, count: int, seed: int) -> None:
        """Materialize one curve sample per assigned percentile (``Initialize``; the seed is unused).

        Parameters
        ----------
        count : int
            The realization count; must equal the number of assigned percentiles.
        seed : int
            Unused (the percentiles carry the randomness).

        Raises
        ------
        ValueError
            If ``count`` is not positive, or a realization's node quantiles are not finite and strictly
            increasing (crossing node distributions).
        RuntimeError
            If the curve is invalid (a percentile outside (0, 1) included) or the percentile count differs
            from ``count``.
        """
        if int(count) < 1:
            raise ValueError("The realization count must be positive.")
        self._require_valid()
        if self._percentiles.size != int(count):
            raise RuntimeError("The uncertain-curve option requires driver-assigned percentiles matching the realization "
                               "count.")
        realizations = []
        for index, percentile in enumerate(self._percentiles.tolist()):
            realization = self._wrap(percentile)
            quantiles = realization.x_values
            if not bool(np.all(np.isfinite(quantiles))) or not bool(np.all(np.diff(quantiles) > 0.0)):
                raise ValueError(f"{self._label}: realization {index} (percentile {percentile!r}) has node quantiles "
                                 f"{quantiles.tolist()}, which must be finite and strictly increasing; the node "
                                 "distributions cross.")
            realizations.append(realization)
        self._realizations = realizations
        self._initialized = True

    def get_realization(self, index: int) -> EmpiricalDistribution:
        """Return one initialized realization (``GetRealization``).

        Parameters
        ----------
        index : int
            The realization index.

        Returns
        -------
        EmpiricalDistribution
            The curve sample.

        Raises
        ------
        RuntimeError
            If the curve is not initialized.
        IndexError
            If the index is out of range.
        """
        if not self._initialized:
            raise RuntimeError(self._label + " must be initialized before use.")
        if index < 0 or index >= len(self._realizations):
            raise IndexError("The realization index is out of range.")
        return self._realizations[index]

    def sample_function(self) -> EmpiricalDistribution:
        """Return the point-estimate curve: the median curve sample (``SampleFunction``).

        Returns
        -------
        EmpiricalDistribution
            The median sample.

        Raises
        ------
        RuntimeError
            If the curve is invalid.
        """
        self._require_valid()
        return self._wrap(0.5)

    def clone(self) -> TabularFrequencyCurve:
        """Return an independent copy that keeps ``id`` (realizations are not copied).

        Returns
        -------
        TabularFrequencyCurve
            The copy.
        """
        other = TabularFrequencyCurve(copy.deepcopy(self._curve), name=self.name, description=self.description,
                                      variable=self.variable, unit_system=self.unit_system,
                                      duration_hours=self.duration_hours, depth_basis=self.depth_basis)
        other.id = self.id
        other._percentiles = self._percentiles.copy()
        if hasattr(self, "source_aeps"):
            other.source_aeps = list(self.source_aeps)
        if hasattr(self, "confidence_interval_width"):
            other.confidence_interval_width = self.confidence_interval_width
        return other

    def to_dict(self) -> dict[str, Any]:
        """Return the curve as a JSON-ready dictionary.

        Returns
        -------
        dict
            The identity, descriptors and table.
        """
        return {"id": self.id, "name": self.name, "description": self.description, "variable": self.variable.value,
                "unit_system": self.unit_system.value, "duration_hours": self.duration_hours,
                "depth_basis": self.depth_basis.value,
                "curve": None if self._curve is None else self._curve.to_dict()}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TabularFrequencyCurve:
        """Rebuild a curve from ``to_dict`` output; missing descriptors take the defaults.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        TabularFrequencyCurve
            The curve.

        Raises
        ------
        TypeError
            If ``values`` is None.
        """
        if values is None:
            raise TypeError("values cannot be None.")
        table = values.get("curve")
        curve = cls(None if table is None else UncertainPairedData.from_dict(table), name=values.get("name", ""),
                    description=values.get("description", ""),
                    variable=FrequencyVariable(values.get("variable", "PrecipitationDepth")),
                    unit_system=UnitSystem(values.get("unit_system", "USCustomary")),
                    duration_hours=float(values.get("duration_hours", 24.0)),
                    depth_basis=DepthBasis(values.get("depth_basis", "BasinAverage")))
        if values.get("id"):
            curve.id = str(values["id"])
        return curve

    def content_hash(self) -> str:
        """Return the SHA-256 of the canonical JSON of the hashed members (identity, name, description excluded).

        Returns
        -------
        str
            The lowercase hexadecimal digest.
        """
        members = self.to_dict()
        for display in ("id", "name", "description"):
            members.pop(display)
        text = json.dumps(members, sort_keys=True, separators=(",", ":"), allow_nan=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize the uncertain table, exact source AEPs and preview interval metadata.

        Identity/display fields are persisted but excluded from scientific content identity.
        The interval width controls reporting only, never the co-monotonic realization.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            A file to write the record to (UTF-8). When None, nothing is written.

        Returns
        -------
        str
            The ``stochastics.frequency.tabular`` 1.0 record as sorted-key compact JSON.
        """
        record = {"contract": "stochastics.frequency.tabular", "version": "1.0", **self.to_dict(),
                  "source_aeps": getattr(self, "source_aeps", (1.0-self.curve.x_values).tolist()),
                  "confidence_interval_width": getattr(self, "confidence_interval_width", .9)}
        result = json.dumps(record, allow_nan=False, sort_keys=True, separators=(",", ":"))
        if path is not None:
            Path(path).write_text(result, encoding="utf-8")
        return result

    @classmethod
    def from_json(cls, source: str | Path) -> TabularFrequencyCurve:
        """Read the versioned supplied magnitude table record, refusing other contracts.

        Parameters
        ----------
        source : str or pathlib.Path
            The record's JSON text, or a path to a file holding it (a string that does not start with
            ``{`` is read as a path).

        Returns
        -------
        TabularFrequencyCurve
            The table, with its source AEPs and confidence interval width restored.

        Raises
        ------
        ValueError
            If the contract or version differ, the source AEPs do not match the table nodes, or the
            interval width is outside (0, 1).
        """
        record = json.loads(Path(source).read_text(encoding="utf-8") if isinstance(source, Path)
                            or not str(source).lstrip().startswith("{") else str(source))
        if record.get("contract") != "stochastics.frequency.tabular" or record.get("version") != "1.0":
            raise ValueError("Unsupported uncertain tabular frequency record.")
        result = cls.from_dict(record)
        aeps = np.asarray(record["source_aeps"], dtype=np.float64)
        if not np.array_equal(1.0-aeps, result.curve.x_values):
            raise ValueError("Source AEPs do not match uncertain table nodes.")
        result.source_aeps = aeps.tolist()
        result.confidence_interval_width = float(record["confidence_interval_width"])
        if not 0 < result.confidence_interval_width < 1:
            raise ValueError("Confidence interval width must lie in (0, 1).")
        return result
