"""The NUREG/CR-7271 areal-reduction table and the duration-curve factors built from it.

Implementations of ``ArealReduction``: ``ArealReductionTable`` (the published M5 De
Michele factors by HUC-2 region, read from ``frequency/data/nureg_cr7271_arf.json``, which a test
pins to the verification CSV), ``ArealReduction.Estimate``/``EstimateFactor``
(``estimate_areal_reduction``, ``estimate_factor``), ``ArealReductionFactor`` (a fixed factor or a
duration curve) and ``ArealReductionSource`` (an uncertain duration curve sampled at
driver-assigned percentiles).

A factor at an area interpolates linearly in ``ln(area)`` between the 10 square-mile point anchor
(factor 1) and the 400, 2,000 and 10,000 square-mile nodes, holds the 10,000 value beyond, and
is 1 at or below the anchor. The duration curve repeats the 1-day factor at 6, 12 and 24 hours,
then the 2-day at 48 and the 3-day at 72 and 96 hours (held beyond 72 hours with a warning: the
published family ends at 3 days).

This module is not ``stochastics.frequency.arf``, the empirical basin-ARF assessment; that module
compares measured storm depths with these factors.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

import numpy as np

from stochastics._dotnet import format_g17
from stochastics.frequency._common import argument_error, require_finite_positive
from stochastics.frequency.enums import ExtrapolationSides, Huc2Region, UnitSystem
from stochastics.frequency.tabular import UncertainPairedData
from pynumerics.data import Linear
from stochastics._dotnet.netmath import _log

__all__ = [
    "SQUARE_KILOMETERS_PER_SQUARE_MILE",
    "TABLE_NAMES",
    "ArealReductionFactor",
    "ArealReductionSource",
    "ArealReductionTable",
    "areal_reduction_table",
    "estimate_areal_reduction",
    "estimate_factor",
    "three_day_hold_warning",
]

SQUARE_KILOMETERS_PER_SQUARE_MILE = 2.589988110336
"""``UnitConstants.SquareKilometersPerSquareMile``."""

_DURATION_NODES_HOURS = (6.0, 12.0, 24.0, 48.0, 72.0, 96.0)
"""The duration nodes of an estimated curve."""

_LONGEST_TABULATED_DURATION_HOURS = 72.0
"""The longest published duration (3 days)."""

TABLE_NAMES = ("average_ams_one_day", "ten_year_one_day", "hundred_year_one_day", "hundred_year_two_day",
               "hundred_year_three_day")
"""The five published families, in the reference declaration order."""


@dataclass(frozen=True, eq=False)
class ArealReductionTable:
    """The published NUREG/CR-7271 factors by HUC-2 region (``ArealReductionTable``).

    Parameters
    ----------
    point_anchor_square_miles : float
        The area at and below which the factor is 1 (10 mi²).
    areas_square_miles : numpy.ndarray
        The tabulated areas (400, 2,000 and 10,000 mi²).
    region_names : tuple of str
        The region names as the bundled table spells them (``"NewEngland"`` ...), regions 01 to 18.
    average_ams_one_day : numpy.ndarray
        The 1-day factors of the average annual maximum, 18 by 3.
    ten_year_one_day : numpy.ndarray
        The 1-day 10-year factors, 18 by 3.
    hundred_year_one_day : numpy.ndarray
        The 1-day 100-year factors, 18 by 3.
    hundred_year_two_day : numpy.ndarray
        The 2-day 100-year factors, 18 by 3.
    hundred_year_three_day : numpy.ndarray
        The 3-day 100-year factors, 18 by 3.
    """

    point_anchor_square_miles: float
    areas_square_miles: np.ndarray
    region_names: tuple[str, ...]
    average_ams_one_day: np.ndarray
    ten_year_one_day: np.ndarray
    hundred_year_one_day: np.ndarray
    hundred_year_two_day: np.ndarray
    hundred_year_three_day: np.ndarray

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for name in ("areas_square_miles", *TABLE_NAMES):
            array = np.array(getattr(self, name), dtype=np.float64)
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    def table(self, name: str) -> np.ndarray:
        """Return one family's factors by name.

        Parameters
        ----------
        name : str
            One of ``TABLE_NAMES``.

        Returns
        -------
        numpy.ndarray
            The read-only 18 by 3 factors.

        Raises
        ------
        ValueError
            If the name is not a family.
        """
        if name not in TABLE_NAMES:
            raise ValueError(f"name must be one of {TABLE_NAMES}; got {name!r}.")
        return getattr(self, name)


@lru_cache(maxsize=1)
def areal_reduction_table() -> ArealReductionTable:
    """Return the bundled NUREG/CR-7271 table (read once from ``data/nureg_cr7271_arf.json``).

    Returns
    -------
    ArealReductionTable
        The published factors.

    Raises
    ------
    ValueError
        If the bundled file is not a ``stochastics.frequency.arf-table`` 1.0 record.
    """
    record = json.loads(files("stochastics.frequency").joinpath("data/nureg_cr7271_arf.json").read_text(
        encoding="utf-8"))
    if record.get("contract") != "stochastics.frequency.arf-table" or record.get("version") != "1.0":
        raise ValueError("The bundled areal-reduction table is not a stochastics.frequency.arf-table 1.0 record.")
    tables = record["tables"]
    return ArealReductionTable(float(record["point_anchor_square_miles"]), record["areas_square_miles"],
                               tuple(region["name"] for region in record["regions"]),
                               *(tables[name]["factors"] for name in TABLE_NAMES))


def _region_index(region: Huc2Region | int | str) -> int:
    """Return the zero-based region index (``(int)region - 1``) of a region member, number, code or name."""
    if isinstance(region, str):
        names = areal_reduction_table().region_names
        if region.strip().isdigit():
            number = int(region)
        elif region in names:
            number = names.index(region) + 1
        else:
            number = int(Huc2Region[region]) if region in Huc2Region.__members__ else 0
    else:
        number = int(region)
    index = number - 1
    if index < 0 or index >= 18:
        raise argument_error("The region must be a defined HUC02 region (01 through 18).", "region")
    return index


def _factor_at_area(factors: np.ndarray, area_square_miles: float) -> float:
    """Interpolate a region's factors in ln(area) from the point anchor (``FactorAtArea``)."""
    table = areal_reduction_table()
    areas = table.areas_square_miles
    if area_square_miles >= areas[-1]:
        return float(factors[areas.size - 1])
    if area_square_miles <= table.point_anchor_square_miles:
        return 1.0
    log_area = _log(area_square_miles)
    previous_log = _log(table.point_anchor_square_miles)
    previous_value = 1.0
    for i in range(areas.size):
        node_log = _log(float(areas[i]))
        if log_area <= node_log:
            fraction = (log_area - previous_log) / (node_log - previous_log)
            return previous_value + fraction * (float(factors[i]) - previous_value)
        previous_log = node_log
        previous_value = float(factors[i])
    return float(factors[areas.size - 1])


def estimate_areal_reduction(drainage_area: float, region: Huc2Region | int | str,
                             unit_system: UnitSystem | str) -> tuple[ArealReductionFactor, tuple[str, ...]]:
    """Estimate the duration curve of areal-reduction factors for a basin (``ArealReduction.Estimate``).

    Parameters
    ----------
    drainage_area : float
        The drainage area: mi² for US customary, km² for metric (positive and finite).
    region : Huc2Region, int, or str
        The HUC-2 region: a member, its number (1 to 18), its two-digit code, or its name (``"ArkansasWhiteRed"``
        as the bundled table spells it, or the member name ``"ARKANSAS_WHITE_RED"``).
    unit_system : UnitSystem or str
        The unit system of the area.

    Returns
    -------
    tuple of (ArealReductionFactor, tuple of str)
        The duration curve (6 to 96 hours) and the warnings (an area beyond the table holds the
        largest-area values).

    Raises
    ------
    ValueError
        If the area is not positive and finite or the region is not 01 to 18.

    Examples
    --------
    >>> from stochastics.frequency.arf_table import estimate_areal_reduction
    >>> curve, warnings = estimate_areal_reduction(1102.188, "ArkansasWhiteRed", "USCustomary")
    >>> round(curve.get_factor(72.0), 6), warnings
    (0.857404, ())
    """
    area = require_finite_positive(drainage_area, "drainage_area")
    index = _region_index(region)
    table = areal_reduction_table()
    area_square_miles = area / SQUARE_KILOMETERS_PER_SQUARE_MILE if UnitSystem(unit_system) is UnitSystem.METRIC \
        else area
    warnings = []
    if area_square_miles > table.areas_square_miles[-1]:
        warnings.append("Warning: The drainage area exceeds the largest tabulated area ("
                        + format_g17(float(table.areas_square_miles[-1]))
                        + " mi²); the factors hold the largest-area values.")
    one_day = _factor_at_area(table.hundred_year_one_day[index], area_square_miles)
    two_day = _factor_at_area(table.hundred_year_two_day[index], area_square_miles)
    three_day = _factor_at_area(table.hundred_year_three_day[index], area_square_miles)
    factors = [one_day, one_day, one_day, two_day, three_day, three_day]
    return ArealReductionFactor(durations_hours=list(_DURATION_NODES_HOURS), factors=factors), tuple(warnings)


def estimate_factor(drainage_area: float, duration_hours: float, region: Huc2Region | int | str,
                    unit_system: UnitSystem | str) -> tuple[float, tuple[str, ...]]:
    """Estimate one areal-reduction factor (``ArealReduction.EstimateFactor``).

    Parameters
    ----------
    drainage_area : float
        The drainage area: mi² for US customary, km² for metric.
    duration_hours : float
        The duration in hours (positive and finite).
    region : Huc2Region, int, or str
        The HUC-2 region.
    unit_system : UnitSystem or str
        The unit system of the area.

    Returns
    -------
    tuple of (float, tuple of str)
        The factor and the warnings (the area warning, and beyond 72 hours the 3-day hold).

    Raises
    ------
    ValueError
        If the area or duration is not positive and finite, or the region is not 01 to 18.

    Examples
    --------
    >>> from stochastics.frequency.arf_table import estimate_factor
    >>> factor, warnings = estimate_factor(5.0, 24.0, 1, "USCustomary")
    >>> factor
    1.0
    """
    curve, area_warnings = estimate_areal_reduction(drainage_area, region, unit_system)
    factor = curve.get_factor(duration_hours)
    warnings = list(area_warnings)
    hold = three_day_hold_warning(duration_hours)
    if hold is not None:
        warnings.append(hold)
    return factor, tuple(warnings)


def three_day_hold_warning(duration_hours: float) -> str | None:
    """Return the warning that a duration beyond 72 hours holds the published 3-day factor, or None.

    Parameters
    ----------
    duration_hours : float
        The duration in hours.

    Returns
    -------
    str or None
        The warning above 72 hours (the published family ends at 3 days); None at or below it.

    Examples
    --------
    >>> from stochastics.frequency.arf_table import three_day_hold_warning
    >>> three_day_hold_warning(72.0) is None
    True
    """
    if duration_hours > _LONGEST_TABULATED_DURATION_HOURS:
        return ("Warning: The " + format_g17(duration_hours) + "-hour factor holds the 3-day table value "
                "because the published family ends at 3 days; factors rise with duration, so the hold "
                "understates the basin-average depth (non-conservative).")
    return None


def _interpolator(durations: np.ndarray, factors: np.ndarray) -> Linear | None:
    """Return the duration interpolator, or None for an unusable curve (``CreateInterpolator``)."""
    if durations.size < 2:
        return None
    for i in range(durations.size):
        if not math.isfinite(durations[i]) or durations[i] <= 0 or (i > 0 and durations[i] <= durations[i - 1]):
            return None
    return Linear(durations, factors)


class ArealReductionFactor:
    """A basin's areal-reduction factor: a fixed factor or a duration curve (``ArealReductionFactor``).

    Parameters
    ----------
    fixed_factor : float, optional
        A duration-independent factor (NaN for none).
    durations_hours : sequence of float, optional
        The curve's durations in hours, strictly increasing.
    factors : sequence of float, optional
        The curve's factors, one per duration.
    extrapolation : ExtrapolationSides, optional
        The sides that extend the end segments instead of holding the end factors.

    Raises
    ------
    ValueError
        If only one of the curve's series is supplied or their lengths differ.

    Examples
    --------
    >>> from stochastics.frequency.arf_table import ArealReductionFactor
    >>> ArealReductionFactor(durations_hours=[6.0, 24.0], factors=[0.8, 0.9]).get_factor(12.0)
    0.8333333333333334
    """

    def __init__(self, fixed_factor: float = math.nan, *, durations_hours: Sequence[float] | None = None,
                 factors: Sequence[float] | None = None,
                 extrapolation: ExtrapolationSides = ExtrapolationSides.NONE) -> None:
        if (durations_hours is None) != (factors is None):
            raise ValueError("Supply both the durations and the factors of a curve, or neither.")
        self.fixed_factor = float(fixed_factor)
        self.extrapolation = ExtrapolationSides(int(extrapolation))
        self._durations: np.ndarray | None = None
        self._factors: np.ndarray | None = None
        self._interpolator: Linear | None = None
        if durations_hours is not None and factors is not None:
            self.set_curve(durations_hours, factors)

    def set_curve(self, durations_hours: Sequence[float] | None, factors: Sequence[float] | None) -> None:
        """Replace (or with None, remove) the duration curve.

        Parameters
        ----------
        durations_hours : sequence of float or None
            The durations in hours.
        factors : sequence of float or None
            The factors.

        Raises
        ------
        ValueError
            If the lengths differ or only one series is None.
        """
        if durations_hours is None or factors is None:
            if (durations_hours is None) != (factors is None):
                raise ValueError("Supply both the durations and the factors of a curve, or neither.")
            self._durations = self._factors = None
            self._interpolator = None
            return
        durations = np.array(durations_hours, dtype=np.float64).ravel()
        values = np.array(factors, dtype=np.float64).ravel()
        if durations.size != values.size:
            raise ValueError("The durations and factors must have the same length.")
        durations.setflags(write=False)
        values.setflags(write=False)
        self._durations, self._factors = durations, values
        self._interpolator = _interpolator(durations, values)

    @property
    def durations_hours(self) -> np.ndarray | None:
        """The curve's durations (read-only), or None for a fixed factor."""
        return self._durations

    @property
    def factors(self) -> np.ndarray | None:
        """The curve's factors (read-only), or None for a fixed factor."""
        return self._factors

    @property
    def is_curve(self) -> bool:
        """Whether the factor is a duration curve."""
        return self._durations is not None

    def get_factor(self, duration_hours: float) -> float:
        """Return the factor at a duration (``GetFactor``).

        Parameters
        ----------
        duration_hours : float
            The duration in hours (positive and finite).

        Returns
        -------
        float
            The curve's factor (held or extended outside the curve per ``extrapolation``), or the
            fixed factor.

        Raises
        ------
        ValueError
            If the duration is not positive and finite.
        RuntimeError
            If no form is defined.
        """
        duration = float(duration_hours)
        if math.isnan(duration) or math.isinf(duration) or duration <= 0:
            raise ValueError("The duration must be a finite, positive number of hours.")
        if self._durations is not None and self._interpolator is not None:
            minimum, maximum = float(self._durations[0]), float(self._durations[-1])
            if duration < minimum:
                extend = bool(self.extrapolation & ExtrapolationSides.BELOW)
                return float(self._interpolator.extrapolate(duration) if extend
                             else self._interpolator.interpolate(duration))
            if duration > maximum:
                extend = bool(self.extrapolation & ExtrapolationSides.ABOVE)
                return float(self._interpolator.extrapolate(duration) if extend
                             else self._interpolator.interpolate(duration))
            return float(self._interpolator.interpolate(duration))
        if math.isnan(self.fixed_factor):
            raise RuntimeError("The areal reduction factor has no form defined — set a fixed factor or a duration "
                               "curve.")
        return self.fixed_factor

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the form (``Validate``).

        Returns
        -------
        tuple of (bool, list of str)
            The validity flag and the messages.
        """
        messages = []
        has_fixed = not math.isnan(self.fixed_factor)
        if has_fixed and self._durations is not None:
            messages.append("Error: Exactly one areal-reduction form is allowed — both a fixed factor and a duration "
                            "curve are defined.")
        elif not has_fixed and self._durations is None:
            messages.append("Error: The areal reduction factor must define a form — a fixed factor or a duration "
                            "curve.")
        if has_fixed:
            if math.isinf(self.fixed_factor) or self.fixed_factor <= 0:
                messages.append("Error: The fixed areal reduction factor must be a finite, positive number.")
            elif self.fixed_factor > 1:
                messages.append("Warning: The fixed areal reduction factor exceeds 1 — basin-average depths will exceed "
                                "the point quantiles.")
        if self._durations is not None and self._factors is not None:
            if self._durations.size < 2:
                messages.append("Error: The areal reduction curve requires at least two duration nodes.")
            else:
                above_one = False
                for i in range(self._durations.size):
                    duration, factor = float(self._durations[i]), float(self._factors[i])
                    if not math.isfinite(duration) or duration <= 0 or (i > 0 and duration <= self._durations[i - 1]):
                        messages.append("Error: The areal reduction curve's durations must be finite, positive, and "
                                        "strictly increasing.")
                        break
                    if not math.isfinite(factor) or factor <= 0:
                        messages.append("Error: The areal reduction curve's factors must be finite, positive numbers.")
                        break
                    above_one |= factor > 1
                if above_one:
                    messages.append("Warning: The areal reduction curve exceeds 1 at some durations — basin-average "
                                    "depths will exceed the point quantiles there.")
        return all(not m.startswith("Error:") for m in messages), messages

    def clone(self) -> ArealReductionFactor:
        """Return an independent copy.

        Returns
        -------
        ArealReductionFactor
            The copy.
        """
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        """Return the factor as a JSON-ready dictionary.

        Returns
        -------
        dict
            ``fixed_factor`` (None for none), ``durations_hours``, ``factors`` and ``extrapolation``.
        """
        return {"fixed_factor": None if math.isnan(self.fixed_factor) else self.fixed_factor,
                "durations_hours": None if self._durations is None else self._durations.tolist(),
                "factors": None if self._factors is None else self._factors.tolist(),
                "extrapolation": self.extrapolation.name}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ArealReductionFactor:
        """Rebuild a factor from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        ArealReductionFactor
            The factor.
        """
        fixed = values.get("fixed_factor")
        return cls(math.nan if fixed is None else float(fixed), durations_hours=values.get("durations_hours"),
                   factors=values.get("factors"),
                   extrapolation=ExtrapolationSides[values.get("extrapolation", "NONE")])


class ArealReductionSource:
    """An uncertain duration curve of areal-reduction factors (``ArealReductionSource``).

    Realizations are the curve's samples at driver-assigned percentiles (``assign_percentiles``
    before ``initialize``), each an ``ArealReductionFactor`` duration curve.

    Parameters
    ----------
    curve : UncertainPairedData, optional
        The durations (strictly increasing, positive) with one factor distribution each.
    extrapolation : ExtrapolationSides, optional
        The extrapolation of every realization.

    Examples
    --------
    >>> from stochastics.frequency.arf_table import ArealReductionSource
    >>> from stochastics.frequency.tabular import UncertainPairedData
    >>> from pynumerics.distributions import Normal
    >>> source = ArealReductionSource(UncertainPairedData([6.0, 72.0], [Normal(0.7, 0.03), Normal(0.9, 0.04)]))
    >>> source.assign_percentiles([0.5])
    >>> source.initialize(1, 7)
    >>> round(source.get_realization(0).get_factor(72.0), 6)
    0.9
    """

    requires_percentiles = True
    """Callers must assign one percentile per realization."""

    def __init__(self, curve: UncertainPairedData | None = None,
                 extrapolation: ExtrapolationSides = ExtrapolationSides.NONE) -> None:
        self._curve = curve
        self._extrapolation = ExtrapolationSides(int(extrapolation))
        self._percentiles = np.zeros(0)
        self._realizations: list[ArealReductionFactor] = []
        self._initialized = False

    @property
    def curve(self) -> UncertainPairedData | None:
        """The uncertain curve; setting it discards initialized realizations."""
        return self._curve

    @curve.setter
    def curve(self, value: UncertainPairedData | None) -> None:
        if value is not self._curve:
            self._curve = value
            self._initialized = False

    @property
    def extrapolation(self) -> ExtrapolationSides:
        """The realizations' extrapolation; setting it discards initialized realizations."""
        return self._extrapolation

    @extrapolation.setter
    def extrapolation(self, value: ExtrapolationSides) -> None:
        value = ExtrapolationSides(int(value))
        if value is not self._extrapolation:
            self._extrapolation = value
            self._initialized = False

    @property
    def is_initialized(self) -> bool:
        """Whether realizations are materialized."""
        return self._initialized

    def assign_percentiles(self, percentiles: Sequence[float]) -> None:
        """Store the caller's percentiles, one per realization.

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
        """Validate the curve (``Validate``).

        Returns
        -------
        tuple of (bool, list of str)
            The validity flag and the messages.
        """
        messages = []
        if self._curve is None or len(self._curve) < 2:
            messages.append("Error: The uncertain areal reduction curve requires at least two tabulated duration "
                            "nodes.")
        else:
            x = self._curve.x_values
            for i in range(x.size):
                if not math.isfinite(x[i]) or x[i] <= 0 or (i > 0 and x[i] <= x[i - 1]):
                    messages.append("Error: The uncertain areal reduction curve's durations must be finite, positive, "
                                    "and strictly increasing.")
                    break
        return all(not m.startswith("Error:") for m in messages), messages

    def initialize(self, count: int, seed: int) -> None:
        """Materialize one curve sample per assigned percentile (``Initialize``; the seed is unused).

        Parameters
        ----------
        count : int
            The realization count; must equal the number of assigned percentiles.
        seed : int
            Unused.

        Raises
        ------
        ValueError
            If ``count`` is not positive, or a realization's factor is not finite and positive (a factor
            above 1 is kept: the realization's ``validate`` warns, as for the fixed form).
        RuntimeError
            If the source is invalid or the percentile count differs from ``count``.
        """
        if int(count) < 1:
            raise ValueError("The realization count must be positive.")
        is_valid, messages = self.validate()
        if not is_valid:
            raise RuntimeError("The areal reduction source is invalid: " + " ".join(messages))
        if self._percentiles.size != int(count):
            raise RuntimeError("The uncertain-curve option requires driver-assigned percentiles matching the realization "
                               "count.")
        assert self._curve is not None
        realizations = []
        for index, percentile in enumerate(self._percentiles.tolist()):
            durations, factors = self._curve.curve_sample(percentile)
            if not bool(np.all(np.isfinite(factors) & (factors > 0.0))):
                raise ValueError(f"The areal reduction source's realization {index} (percentile {percentile!r}) has "
                                 f"factors {factors.tolist()}; each must be finite and positive.")
            realizations.append(ArealReductionFactor(durations_hours=durations, factors=factors,
                                                     extrapolation=self._extrapolation))
        self._realizations = realizations
        self._initialized = True

    def get_realization(self, index: int) -> ArealReductionFactor:
        """Return one initialized realization (``GetRealization``).

        Parameters
        ----------
        index : int
            The realization index.

        Returns
        -------
        ArealReductionFactor
            The duration curve.

        Raises
        ------
        RuntimeError
            If the source is not initialized.
        IndexError
            If the index is out of range.
        """
        if not self._initialized:
            raise RuntimeError("The areal reduction source must be initialized before use.")
        if index < 0 or index >= len(self._realizations):
            raise IndexError("The realization index is out of range.")
        return self._realizations[index]

    def clone(self) -> ArealReductionSource:
        """Return an independent copy (realizations are not copied).

        Returns
        -------
        ArealReductionSource
            The copy.
        """
        other = ArealReductionSource(copy.deepcopy(self._curve), self._extrapolation)
        other._percentiles = self._percentiles.copy()
        return other

    def to_dict(self) -> dict[str, Any]:
        """Return the source as a JSON-ready dictionary.

        Returns
        -------
        dict
            ``type``, ``extrapolation`` and the ``curve``.
        """
        return {"type": "UncertainCurve", "extrapolation": self._extrapolation.name,
                "curve": None if self._curve is None else self._curve.to_dict()}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ArealReductionSource:
        """Rebuild a source from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        ArealReductionSource
            The source.
        """
        curve = values.get("curve")
        return cls(None if curve is None else UncertainPairedData.from_dict(curve),
                   ExtrapolationSides[values.get("extrapolation", "NONE")])
