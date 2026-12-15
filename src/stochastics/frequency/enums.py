"""The enumerations the frequency kernels share (``Enums`` members).

Each member's value is the reference member name, so a value round-trips through JSON and through the
strings the frequency data plane passes (``"AsymptoticNormal"``, ``"LatinHypercube"``,
``"USCustomary"``); ``Huc2Region`` values are the region numbers 1 to 18.
"""

from __future__ import annotations

from enum import Enum, IntEnum

from stochastics._enum import ValueEnumType

__all__ = [
    "DepthBasis",
    "ExtrapolationSides",
    "FrequencyUncertaintyMethod",
    "FrequencyVariable",
    "Huc2Region",
    "ParameterDrawDesign",
    "UnitSystem",
]


class FrequencyUncertaintyMethod(Enum, metaclass=ValueEnumType):
    """How a frequency curve's knowledge uncertainty is drawn (``FrequencyUncertaintyMethod``)."""

    BOOTSTRAP = "Bootstrap"
    """A parametric bootstrap of the parent at the effective record length: each replicate refits the parent to
    ``round(effective_record_length)`` values drawn from it, by the curve's ``estimation_method``
    (``FrequencyCurve.estimate``, through RMC.Numerics ``BootstrapAnalysis``)."""

    ASYMPTOTIC_NORMAL = "AsymptoticNormal"
    """The MLE-asymptotic multivariate normal of the parameters at the record length."""

    LINKED_ASYMPTOTIC_NORMAL = "LinkedAsymptoticNormal"
    """The asymptotic normal in link space (GEV: identity on location and shape, log on scale)."""


class ParameterDrawDesign(Enum, metaclass=ValueEnumType):
    """How the asymptotic-normal methods generate their standard-normal draws (``ParameterDrawDesign``)."""

    SIMPLE_RANDOM = "SimpleRandom"
    """Independent Mersenne Twister uniforms through AS241."""

    LATIN_HYPERCUBE = "LatinHypercube"
    """A random Latin hypercube design through AS241."""


class FrequencyVariable(Enum, metaclass=ValueEnumType):
    """The quantity a frequency curve describes (``FrequencyVariable``)."""

    PRECIPITATION_DEPTH = "PrecipitationDepth"
    """Precipitation depth: inches [US] or millimetres [SI]."""

    AVERAGE_FLOW = "AverageFlow"
    """Average flow: cfs [US] or m³/s [SI]."""

    VOLUME = "Volume"
    """Volume: acre-feet [US] or m³ [SI]."""


class UnitSystem(Enum, metaclass=ValueEnumType):
    """The unit system of a curve's values or an area (``UnitSystem``)."""

    US_CUSTOMARY = "USCustomary"
    """US customary units."""

    METRIC = "Metric"
    """SI units."""


class DepthBasis(Enum, metaclass=ValueEnumType):
    """Whether precipitation depths are point or basin-average values (``DepthBasis``)."""

    POINT = "Point"
    """Point depths."""

    BASIN_AVERAGE = "BasinAverage"
    """Basin-average depths."""


class ExtrapolationSides(IntEnum, metaclass=ValueEnumType):
    """Which ends of a table extrapolate instead of holding their end values (``ExtrapolationSides`` flags)."""

    NONE = 0
    """Hold both end values."""

    BELOW = 1
    """Extrapolate below the first node."""

    ABOVE = 2
    """Extrapolate above the last node."""

    BOTH = 3
    """Extrapolate on both sides."""


class Huc2Region(IntEnum, metaclass=ValueEnumType):
    """The conterminous HUC-2 hydrologic regions 01 to 18 (``Huc2Region``)."""

    NEW_ENGLAND = 1
    """Region 01."""

    MID_ATLANTIC = 2
    """Region 02."""

    SOUTH_ATLANTIC_GULF = 3
    """Region 03."""

    GREAT_LAKES = 4
    """Region 04."""

    OHIO = 5
    """Region 05."""

    TENNESSEE = 6
    """Region 06."""

    UPPER_MISSISSIPPI = 7
    """Region 07."""

    LOWER_MISSISSIPPI = 8
    """Region 08."""

    SOURIS_RED_RAINY = 9
    """Region 09."""

    MISSOURI = 10
    """Region 10."""

    ARKANSAS_WHITE_RED = 11
    """Region 11."""

    TEXAS_GULF = 12
    """Region 12."""

    RIO_GRANDE = 13
    """Region 13."""

    UPPER_COLORADO = 14
    """Region 14."""

    LOWER_COLORADO = 15
    """Region 15."""

    GREAT_BASIN = 16
    """Region 16."""

    PACIFIC_NORTHWEST = 17
    """Region 17."""

    CALIFORNIA = 18
    """Region 18."""
