"""The synthetic storm lab as test code, not package code.

The fully analytic synthetic geometry lab of SST: a circular top-hat transposition domain
and a concentric basin (``p_hit = A_B / A_D`` exactly), storm footprint fractions drawn from a scaled
Beta law, the exact circle-circle lens overlap through ``stochastics.geometry.circle_intersection_area``,
a pluggable areal-reduction law ``rho(f)`` defaulting to ``(1 + k f)^-eta``, and the Poisson-GPD parent
with the exact Madsen-mapped GEV as truth. Every draw is inverse-CDF from a caller-supplied
``MersenneTwister`` uniform stream in a fixed order: the catalog depths (a Poisson count by the
Numerics walk, then one GPD quantile per depth), the footprint fractions (the Numerics Beta inverse,
``pynumerics.special.beta_incomplete_inverse``), the annual maxima and the point catalogs.
``simulate_catalog_max_depth`` is the
replay's shortcut for the pointwise-cap worlds: it consumes the stream exactly as ``simulate_catalog_depths``
does and evaluates the GPD quantile only at the largest uniform (the quantile is increasing, and two
distinct 32-bit uniforms are far more than a rounding apart), with the Poisson CDF of the fixed rate cached
across worlds.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime, timedelta

import numpy as np
from pynumerics.distributions import GeneralizedExtremeValue, GeneralizedPareto, Poisson
from pynumerics.special import beta_incomplete_inverse

from stochastics.catalog import StormCatalog, make_catalog, make_grid, make_storm
from stochastics.geometry import CellWeightMask, circle_intersection_area
from stochastics.random import MersenneTwister
from stochastics.transposition.analyzer import StormTranspositionAnalyzer
from stochastics.transposition.rate import gev_from_poisson_gpd

POINT_GRID = make_grid(0.0, 0.0, 1.0, 1.0, 1, 1, "LAB")
"""The single-cell grid behind ``to_point_catalog``."""


class _CachedPoissonWalk:
    """The Numerics ``Poisson.InverseCDF`` walk with the CDF values of one rate cached across draws."""

    _instances: dict[float, _CachedPoissonWalk] = {}

    def __init__(self, mean: float) -> None:
        self._poisson = Poisson(mean)
        self._start = int(max(0.0, math.floor(mean)))
        self._cdf: dict[int, float] = {}

    @classmethod
    def of(cls, mean: float) -> _CachedPoissonWalk:
        """The walker of a rate, shared across worlds."""
        walker = cls._instances.get(mean)
        if walker is None:
            walker = cls._instances[mean] = _CachedPoissonWalk(mean)
        return walker

    def cdf(self, k: int) -> float:
        """The cached ``Poisson.CDF(k)``."""
        value = self._cdf.get(k)
        if value is None:
            value = self._cdf[k] = float(self._poisson.cdf(float(k)))
        return value

    def count(self, probability: float) -> int:
        """The walk of ``Poisson.InverseCDF`` from the floored mean (the probability in (0, 1))."""
        if probability == 0.0:
            return 0
        k = self._start
        while k > 0 and self.cdf(k - 1) >= probability:
            k -= 1
        while self.cdf(k) < probability:
            k += 1
        return k


class SyntheticStormLab:
    """The lab with the manuscript's default configuration."""

    def __init__(self, threshold: float = 0.5, scale: float = 0.25, shape: float = 0.15, arrival_rate: float = 10.0,
                 domain_area: float = 100000.0, footprint_min: float = 0.01, footprint_max: float = 0.75,
                 footprint_alpha: float = 2.5, footprint_beta: float = 5.0, areal_reduction_k: float = 3.0,
                 areal_reduction_eta: float = 0.5) -> None:
        self.threshold = threshold
        self.scale = scale
        self.shape = shape
        self.arrival_rate = arrival_rate
        self.domain_area = domain_area
        self.footprint_min = footprint_min
        self.footprint_max = footprint_max
        self.footprint_alpha = footprint_alpha
        self.footprint_beta = footprint_beta
        self.areal_reduction_k = areal_reduction_k
        self.areal_reduction_eta = areal_reduction_eta
        self._gpd = GeneralizedPareto(threshold, scale, -shape)
        self.areal_reduction: Callable[[float], float] = lambda f: math.pow(1.0 + self.areal_reduction_k * f,
                                                                           -self.areal_reduction_eta)

    @property
    def domain_radius(self) -> float:
        """The radius of the circular transposition domain."""
        return math.sqrt(self.domain_area / math.pi)

    def basin_radius(self, basin_hit_probability: float) -> float:
        """The radius of the concentric circular basin of area ``p_hit A_D``."""
        return math.sqrt(basin_hit_probability * self.domain_area / math.pi)

    @staticmethod
    def poisson_count(mean: float, rng: MersenneTwister) -> int:
        """Draw one Poisson count by inverse CDF from a single uniform (the Numerics walk)."""
        return int(Poisson(mean).inverse_cdf(rng.next_double()))

    def simulate_catalog_depths(self, years: int, rng: MersenneTwister) -> np.ndarray:
        """Draw a Y-year observed point-depth catalog: ``N ~ Poisson(lambda Y)`` depths ``u + GPD(sigma, xi)``."""
        count = self.poisson_count(self.arrival_rate * years, rng)
        depths = np.zeros(count, dtype=np.float64)
        for i in range(count):
            depths[i] = self._gpd.inverse_cdf(rng.next_double())
        return depths

    def simulate_catalog_max_depth(self, years: int, rng: MersenneTwister) -> float:
        """The largest depth of ``simulate_catalog_depths`` from the same stream, or NaN for an empty world."""
        count = _CachedPoissonWalk.of(self.arrival_rate * years).count(rng.next_double())
        if count == 0:
            return math.nan
        return float(self._gpd.inverse_cdf(float(rng.next_doubles(count).max())))

    def parent_survival(self, depth: float) -> float:
        """The per-storm depth survival ``P(D > d)`` under the GPD margin."""
        return float(self._gpd.ccdf(depth))

    def parent_gev(self, basin_hit_probability: float) -> GeneralizedExtremeValue:
        """The exact Madsen-mapped GEV of the thinned basin annual maximum (Hosking κ = -ξ)."""
        location, scale, shape = gev_from_poisson_gpd(self.arrival_rate * basin_hit_probability, self.threshold,
                                                      self.scale, self.shape)
        return GeneralizedExtremeValue(location, scale, -shape)

    def _footprint_quantile(self, u: float) -> float:
        """The scaled Beta quantile of one uniform (``BetaDistribution.InverseCDF`` is ``Beta.IncompleteInverse``)."""
        quantile = float(beta_incomplete_inverse(self.footprint_alpha, self.footprint_beta, u))
        return self.footprint_min + (self.footprint_max - self.footprint_min) * quantile

    def sample_footprint_fractions(self, count: int, rng: MersenneTwister) -> np.ndarray:
        """Draw storm footprint fractions ``f ~ Beta(alpha, beta)`` scaled to ``[f_min, f_max]``."""
        fractions = np.zeros(count, dtype=np.float64)
        for i in range(count):
            fractions[i] = self._footprint_quantile(rng.next_double())
        return fractions

    def sample_center_distance(self, radius: float, rng: MersenneTwister) -> float:
        """Draw one center distance of a point uniform over a disk (``R sqrt(U)``)."""
        return radius * math.sqrt(rng.next_double())

    def basin_average_depth(self, point_depth: float, footprint_fraction: float, center_distance: float,
                            basin_hit_probability: float) -> float:
        """The basin-average depth of one placed storm: ``d0 rho(f) A_OV / A_B`` with the exact lens overlap."""
        basin_area = basin_hit_probability * self.domain_area
        storm_radius = math.sqrt(footprint_fraction * self.domain_area / math.pi)
        overlap = circle_intersection_area(self.basin_radius(basin_hit_probability), storm_radius, center_distance)
        return point_depth * self.areal_reduction(footprint_fraction) * overlap / basin_area

    def c_geom_analytic(self, point_depths: np.ndarray, footprint_fractions: np.ndarray,
                        basin_hit_probability: float) -> float:
        """The analytic geometry-aware catalog ceiling ``max_i d0_i rho(f_i) min(1, f_i / p_hit)``."""
        ceiling = -math.inf
        for depth, fraction in zip(point_depths.tolist(), footprint_fractions.tolist(), strict=True):
            clamp = min(1.0, fraction / basin_hit_probability)
            ceiling = max(ceiling, depth * self.areal_reduction(fraction) * clamp)
        return ceiling

    def basin_average_annual_maxima(self, point_depths: np.ndarray, footprint_fractions: np.ndarray,
                                    basin_hit_probability: float, years: int, rng: MersenneTwister) -> np.ndarray:
        """Nonparametric basin-average SST over a catalog: Poisson events per year, uniform storms, fresh centers."""
        maxima = np.zeros(years, dtype=np.float64)
        poisson = Poisson(self.arrival_rate)
        count = point_depths.size
        for t in range(years):
            events = int(poisson.inverse_cdf(rng.next_double()))
            year_max = 0.0
            for _ in range(events):
                storm = min(int(rng.next_double() * count), count - 1)
                distance = self.sample_center_distance(self.domain_radius, rng)
                year_max = max(year_max, self.basin_average_depth(float(point_depths[storm]),
                                                                  float(footprint_fractions[storm]), distance,
                                                                  basin_hit_probability))
            maxima[t] = year_max
        return maxima

    def basin_average_parent_annual_maxima(self, basin_hit_probability: float, years: int,
                                           rng: MersenneTwister) -> np.ndarray:
        """The long basin-average parent Monte Carlo: fresh storms, marks and centers every event."""
        maxima = np.zeros(years, dtype=np.float64)
        poisson = Poisson(self.arrival_rate)
        for t in range(years):
            events = int(poisson.inverse_cdf(rng.next_double()))
            year_max = 0.0
            for _ in range(events):
                depth = self._gpd.inverse_cdf(rng.next_double())
                fraction = self._footprint_quantile(rng.next_double())
                distance = self.sample_center_distance(self.domain_radius, rng)
                year_max = max(year_max, self.basin_average_depth(depth, fraction, distance, basin_hit_probability))
            maxima[t] = year_max
        return maxima

    @staticmethod
    def weibull_quantile(sorted_values: np.ndarray, anep: float) -> float:
        """Read one Weibull plotting-position quantile with linear interpolation in probability."""
        years = sorted_values.size
        denominator = years + 1.0
        if anep <= 1.0 / denominator:
            return float(sorted_values[0])
        if anep >= years / denominator:
            return float(sorted_values[years - 1])
        rank = min(max(int(math.floor(anep * denominator)), 1), years - 1)
        fraction = (anep - rank / denominator) / (1.0 / denominator)
        return float(sorted_values[rank - 1]) + (float(sorted_values[rank]) - float(sorted_values[rank - 1])) * fraction

    @staticmethod
    def to_point_catalog(depths: np.ndarray, record_years: float, declared_rate: float | None = None) -> StormCatalog:
        """Lift a point-depth catalog into a single-cell catalog (one-step, one-cell blocks an hour apart)."""
        if depths.size == 0:
            raise ValueError("An empty world cannot form a catalog.")
        storms = [make_storm(np.array([[[depth]]], dtype=np.float32), 0, 0, 1.0,
                             datetime(2000, 1, 1) + timedelta(hours=i), 0, 0, float(depth), record_years)
                  for i, depth in enumerate(depths.tolist())]
        return make_catalog(POINT_GRID, storms, record_years, 72.0, 24.0, arrival_rate=declared_rate,
                            arrival_rate_source="record_count" if declared_rate is None else "user_specified")

    @staticmethod
    def point_cell_mask() -> CellWeightMask:
        """The single-cell watershed/domain mask of the point-catalog world."""
        return CellWeightMask(POINT_GRID, [0], [1.0], 1.0)

    @staticmethod
    def create_point_analyzer(catalog: StormCatalog, basin_hit_probability: float, synthetic_years: int,
                              events_per_stratum: int, seed: int) -> StormTranspositionAnalyzer:
        """A bound analyzer over a point catalog in top-hat thinning mode."""
        analyzer = StormTranspositionAnalyzer(basin_hit_probability=basin_hit_probability,
                                              synthetic_years=synthetic_years, events_per_stratum=events_per_stratum,
                                              prng_seed=seed)
        analyzer.bind_storm_catalog(catalog)
        cell = SyntheticStormLab.point_cell_mask()
        analyzer.bind_geometry(cell, cell)
        return analyzer
