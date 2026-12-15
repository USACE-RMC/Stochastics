"""The annual link of the rainfall path: how a scale's per-storm survival becomes the annual maximum under the recipe's count law.

With iid marks and an annual storm count of probability generating function G, the annual maximum M at a scale has
P(M <= x) = G(1 - S(x)), S(x) the per-storm survival of the (storm, placement) pairs at that scale, so AEP(x) = 1 - G(1 - S(x)).
Poisson arrivals at rate lambda give G(s) = exp(-lambda (1 - s)), the link every table used before count laws: ``AnnualLink`` keeps
that path, the same arithmetic in the same order, whenever the law is Poisson. Every other law is a model of
``stochastics.transposition.arrivals``, resolved by ``stochastics.recipe.study.resolve_arrivals`` from the record's basin storms
(``climatology/basin_storms.csv``) and read through its own members: ``annual_aep`` for the link and ``anchor_mean`` for the G6 rate.

- **Negative binomial, binomial, empirical.** The link reads S only through lambda S, so the G6 anchor rate of an anchor depth Q_T
  is c_T / S(Q_T), c_T = ``anchor_mean(T, 1)``, which is ``anchor_mean(T, S(Q_T))`` itself (bit for bit for the closed-form
  families). The binomial and empirical laws only thin their record, so a rate above the record's mean count (the binomial's trials)
  cannot be held: ``resolve_arrivals`` and the models refuse it.
- **Water-year-coupled.** A year's class activities scale the storms of each basin depth class (``COUPLED_BOUNDARIES_IN``, the
  classes of the routed Trinity layout), so the link reads the per-storm survival split by the class of each pair's basin depth,
  S_c(x) = P(depth at the scale > x, basin depth in class c), the uncoupled class (below the lowest boundary, dry pairs included)
  first. The measure tallies that split at every scale (``class_counts``), and the annual probability is
  ``annual_aep_conditional`` with the split the same in every water year. At the basin the split is the curve cut at the class
  masses, and the link is ``annual_aep`` of the model at the catalog's class masses, exactly. It reads lambda S_c only, so the link
  holds the model at mean 1 and passes lambda S_c.

The order-statistics band reads the AEP back through the link, so it needs no change; the bootstrap and jackknife limits of Stochastics'
exact rainfall curve carry the law (``ExactRainfallFrequencyCurve(arrivals=...)``), and each replicate refits or holds it
(``sst_steps.limits``).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from stochastics.study.sst_steps.common import read_commented_csv

__all__ = ["CLASS_CHUNK", "COUPLED_BOUNDARIES_IN", "POISSON", "AnnualLink", "basin_class_masses", "pair_classes", "record_storms", "study_link"]

COUPLED_BOUNDARIES_IN = (2.0, 3.0)
"""The lower boundaries of the water-year-coupled law's depth classes on the basin depth, inches (the routed Trinity layout's);
shallower storms arrive as an uncoupled Poisson class."""

CLASS_CHUNK = 128
"""The bin edges the coupled link evaluates at once: ``annual_aep_conditional`` holds a (water years x water years) block per edge."""

_CACHE_SIZE = 64
"""The coupled link's cached curves (each the AEP at every bin edge of one class split and rate)."""


def pair_classes(basin_depths: np.ndarray, boundaries: Sequence[float]) -> np.ndarray:
    """Return each pair's depth class by its basin depth: 0 below the lowest boundary, c from boundary c up to the next.

    Parameters
    ----------
    basin_depths : numpy.ndarray
        The pairs' basin depths, inches.
    boundaries : sequence of float
        The ascending class boundaries, inches.

    Returns
    -------
    numpy.ndarray
        The int64 class of each pair, in the shape of ``basin_depths``; a depth equal to a boundary is in the class it starts.
    """
    return np.searchsorted(np.asarray(boundaries, dtype=np.float64), basin_depths, side="right").astype(np.int64)


def basin_class_masses(arrays: list[np.ndarray], q: np.ndarray, boundaries: Sequence[float]) -> np.ndarray:
    """Return the per-event masses of the coupled classes at the basin: the pair mass whose basin depth is in each class.

    Parameters
    ----------
    arrays : list of numpy.ndarray
        Each storm's basin depth at every placement, inches.
    q : numpy.ndarray
        Each storm's mass under the storm law; a pair carries its storm's mass over the storm's placements.
    boundaries : sequence of float
        The ascending class boundaries, inches.

    Returns
    -------
    numpy.ndarray
        The masses of the coupled classes (the uncoupled class left out), one per boundary.
    """
    k = len(boundaries)
    masses = np.zeros(k + 1)
    for a, weight in zip(arrays, q, strict=True):
        if a.size:
            masses += weight * np.bincount(pair_classes(a, boundaries), minlength=k + 1) / a.size
    return masses[1:]


def record_storms(study: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the record's basin storms the count law is fitted to: each storm's water year and depth, and the record's water years.

    Parameters
    ----------
    study : SstStudy
        The study; reads ``basin_storms.csv`` in its climatology folder, every declustered basin storm of its water years.

    Returns
    -------
    tuple of numpy.ndarray
        The storms' water years and basin depths, inches, and the water years ``study.years`` spans, zero years included.
    """
    rows = read_commented_csv(study.climatology / "basin_storms.csv")
    water_years = np.arange(study.years[0], study.years[1] + 1, dtype=np.int64)
    storm_years = np.array([int(r["water_year"]) for r in rows], dtype=np.int64)
    depths = np.array([float(r["depth_in"]) for r in rows])
    keep = (storm_years >= water_years[0]) & (storm_years <= water_years[-1])
    return storm_years[keep], depths[keep], water_years


class AnnualLink:
    """The annual link of a count law: the AEP of a per-storm survival, its G6 anchor rate, and the counts of synthetic years.

    Parameters
    ----------
    model : stochastics.transposition.arrivals model, optional
        The count law at any mean (the link takes the run's rate as an argument). None, the default, or a Poisson model is the
        Poisson link.
    """

    def __init__(self, model: Any = None) -> None:
        self.model = None if model is None or model.is_poisson else model
        self._at: dict[float, Any] = {}
        self._curves: dict[tuple, np.ndarray] = {}
        self._anchors: dict[float, float] = {}
        self._unit = None if not self.coupled else self.model.with_mean(1.0)
        family = self.family
        # The largest mean the law holds: an empirical law only thins its record, a binomial law has its trials.
        self._bound = (float(self.model.record_counts.mean()) * (1.0 + 1e-12) if family == "empirical"
                       else float(self.model.trials) if family == "binomial" else math.inf)

    @property
    def is_poisson(self) -> bool:
        """True for the Poisson link, which every function reads as before count laws."""
        return self.model is None

    @property
    def coupled(self) -> bool:
        """True for the water-year-coupled law, whose link reads the class split of the survival."""
        return self.model is not None and self.model.family == "water-year-coupled"

    @property
    def family(self) -> str:
        """The count law's family, ``poisson`` for the Poisson link."""
        return "poisson" if self.model is None else str(self.model.family)

    @property
    def boundaries(self) -> tuple[float, ...]:
        """The coupled law's class boundaries, inches; empty for every other law."""
        return tuple(float(b) for b in self.model.boundaries) if self.coupled else ()

    @property
    def classes(self) -> int:
        """The columns of a class split: the coupled classes and the uncoupled one; 1 for every other law."""
        return len(self.boundaries) + 1

    def record(self) -> dict:
        """Return the law's record: the family and, for a law other than Poisson, the model's provenance at mean 1.

        Returns
        -------
        dict
            ``{"family": ...}``, with ``provenance`` beside it for a law other than Poisson.
        """
        if self.model is None:
            return {"family": "poisson"}
        return {"family": self.family, "provenance": self.model.with_mean(1.0).provenance()}

    def at(self, rate: float) -> Any:
        """Return the count model at a mean, cached.

        Parameters
        ----------
        rate : float
            The mean count, storms a year.

        Returns
        -------
        stochastics.transposition.arrivals model
            The law at that mean.

        Raises
        ------
        ValueError
            If the law cannot hold the rate (a binomial or empirical law above its record), naming it.
        """
        key = float(rate)
        if key not in self._at:
            try:
                self._at[key] = self.model.with_mean(key)
            except ValueError as error:
                raise ValueError(f"arrivals.process {self.family}: the law cannot hold {key:g} storms a year ({error}); choose "
                                 "arrivals.process negative-binomial or poisson, or a rate the record holds.") from error
        return self._at[key]

    def aep(self, survival: np.ndarray, rate: float) -> np.ndarray:
        """Return the annual exceedance probability of per-storm survivals.

        Parameters
        ----------
        survival : numpy.ndarray
            The per-storm survival S(x): any shape for the Poisson and iid-mark laws; a class split, last axis ``classes``, for the
            coupled law.
        rate : float
            The mean count, storms a year.

        Returns
        -------
        numpy.ndarray
            1 - G(1 - S(x)), the shape of ``survival`` without its class axis under the coupled law.
        """
        values = np.asarray(survival, dtype=np.float64)
        if self.model is None:
            return -np.expm1(-rate * values)
        return self._cached_aep(values, float(rate))

    def _cached_aep(self, values: np.ndarray, rate: float) -> np.ndarray:
        """Return the law's AEP of survivals (class splits ``(..., classes)`` under the coupled law), each distinct value once, cached
        by content and rate: the tables read one curve many times."""
        width = self.classes if self.coupled else 1
        if self.coupled and values.shape[-1] != width:
            raise ValueError(f"The coupled link reads a class split of {width} columns; got shape {values.shape}.")
        key = (rate, values.shape, hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest())
        cached = self._curves.get(key)
        if cached is not None:
            return cached
        flat = np.clip(values.reshape(-1, width), 0.0, 1.0)
        rows, inverse = np.unique(flat, axis=0, return_inverse=True)
        if self.coupled:
            years = self._unit.water_years.size
            result = np.empty(rows.shape[0])
            for start in range(0, rows.shape[0], CLASS_CHUNK):
                chunk = rate * rows[start:start + CLASS_CHUNK]
                result[start:start + chunk.shape[0]] = self._unit.annual_aep_conditional(np.broadcast_to(chunk[:, None, :], (chunk.shape[0], years, width)))
        else:
            result = np.asarray(self.at(rate).annual_aep(rows[:, 0]), dtype=np.float64)
        out = result[inverse.ravel()].reshape(values.shape[:-1] if self.coupled else values.shape)
        out.flags.writeable = False
        if len(self._curves) >= _CACHE_SIZE:
            self._curves.pop(next(iter(self._curves)))
        self._curves[key] = out
        return out

    def anchor_rate(self, return_period: float, survival: Any) -> float:
        """Return the G6 rate of one anchor: the mean count that puts the anchor depth at AEP 1 / T.

        Parameters
        ----------
        return_period : float
            The anchor return period T, years, above 1.
        survival : float or numpy.ndarray
            The per-storm survival S(Q_T) of the anchor depth; under the coupled law its class split.

        Returns
        -------
        float
            The rate, storms a year: -ln(1 - 1/T) / S(Q_T) for the Poisson law; c_T / S(Q_T) for the iid-mark laws, c_T =
            ``anchor_mean(T, 1)``; the root of the coupled link; inf where the law cannot reach the anchor.
        """
        t = float(return_period)
        if self.model is None:
            return float(-np.log1p(-1.0 / t) / float(survival))
        if self.coupled:
            return self._coupled_anchor(t, np.asarray(survival, dtype=np.float64))
        s = float(survival)
        if s <= 0.0:
            return math.inf
        if t not in self._anchors:
            self._anchors[t] = float(self.model.anchor_mean(t, 1.0))
        rate = self._anchors[t] / s
        return rate if math.isfinite(rate) and rate <= self._bound else math.inf

    def _coupled_anchor(self, t: float, classes: np.ndarray) -> float:
        """Return the mean m with the coupled link of ``m`` times the class split at 1 / T, by Brent's method (RMC.Numerics)."""
        from pynumerics.roots import BRENT_MINIMUM_RELATIVE_TOLERANCE, brent_solve

        total = float(classes.sum())
        if total <= 0.0:
            return math.inf
        years, width = self._unit.water_years.size, self.classes
        target = 1.0 / t

        def gap(m: float) -> float:
            return float(self._unit.annual_aep_conditional(np.broadcast_to(m * classes, (years, width)))) - target

        high = -math.log1p(-target) / total
        while gap(high) < 0.0:
            high *= 2.0
            if high > 1e15:
                return math.inf
        low = high
        while gap(low) > 0.0:
            low /= 2.0
        if gap(low) == 0.0:
            return low
        return float(brent_solve(gap, low, high, tolerance=0.0, relative_tolerance=BRENT_MINIMUM_RELATIVE_TOLERANCE))

    def basin_anchor_model(self, class_masses: Sequence[float]) -> Any:
        """Return the coupled model at mean 1 with the catalog's class masses at the basin, whose ``anchor_mean`` reads the basin curve.

        Parameters
        ----------
        class_masses : sequence of float
            The per-event masses of the coupled classes at the basin (``basin_class_masses``).

        Returns
        -------
        stochastics.transposition.arrivals.WaterYearCoupledArrivals
            The model.
        """
        return self._unit.with_class_masses(class_masses)

    def year_counts(self, rng: np.random.Generator, rate: float, years: int) -> np.ndarray:
        """Return the storm counts of synthetic years under an iid-mark law, by the model's inverse CDF at one uniform a year.

        Parameters
        ----------
        rng : numpy.random.Generator
            The stream; one uniform a year.
        rate : float
            The mean count.
        years : int
            The synthetic years.

        Returns
        -------
        numpy.ndarray
            The int64 counts.
        """
        return np.asarray(self.at(rate).count_ppf(rng.random(years)), dtype=np.int64)

    def coupled_years(self, rng: np.random.Generator, years: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the class activities and ceilings of coupled synthetic years: each year's record water year, then its activities.

        A year's storms are a Poisson process of intensity lambda eps_c q on class c; it is drawn by thinning a dominating Poisson year of
        rate lambda max(1, max eps) (``stochastics.transposition.arrivals.coupled_year_maxima``), keeping a candidate of class c with
        probability eps_c / max(1, max eps).

        Parameters
        ----------
        rng : numpy.random.Generator
            The stream: the water-year rows, then one uniform per year and class.
        years : int
            The synthetic years.

        Returns
        -------
        eps : numpy.ndarray
            ``(years, classes)``, 1 on the uncoupled class first.
        ceiling : numpy.ndarray
            Each year's max(1, max eps).
        """
        unit = self._unit
        rows = rng.integers(0, unit.water_years.size, size=years)
        eps = np.concatenate((np.ones((years, 1)), unit.draw_activities(rows, rng.random((years, unit.class_count)))), axis=1)
        return eps, eps.max(axis=1)


POISSON = AnnualLink()
"""The Poisson link."""


def study_link(study: Any) -> AnnualLink:
    """Return the link of a study's ``arrivals.process``, resolved by ``stochastics.recipe.study.resolve_arrivals`` from its record.

    Parameters
    ----------
    study : SstStudy
        The study; a law other than Poisson reads its ``climatology/basin_storms.csv``.

    Returns
    -------
    AnnualLink
        The Poisson link for ``poisson`` (and the layouts, which the study refuses); otherwise the law at the record's mean count.
    """
    process = study.recipe.arrivals.process
    if process in ("poisson", "block", "whole"):
        return POISSON
    from stochastics.recipe.study import resolve_arrivals

    storm_years, depths, water_years = record_storms(study)
    mean = storm_years.size / water_years.size
    if process == "water-year-coupled":
        model = resolve_arrivals(study.recipe, rate=mean, storm_water_years=storm_years, storm_depths=depths, water_years=water_years,
                                 class_boundaries=COUPLED_BOUNDARIES_IN)
    else:
        model = resolve_arrivals(study.recipe, rate=mean, storm_water_years=storm_years, water_years=water_years)
    return AnnualLink(model)
