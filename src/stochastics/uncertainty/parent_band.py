"""The parametric SST curve's band: simulate the parent's record at the study's record length, refit it, read the refits' spread.

A parametric curve is a fitted parent (``catalog-pooled-gpd``: the basin-average Coles point process above a threshold,
pooled or two seasons, ``stochastics.transposition.basin_parent``). Its knowledge uncertainty is that of the fit: had the
record been another draw of n years from the parent, the fit would differ. The band draws that record ``replicates`` times
(each season's yearly counts from the parent's count law, Poisson or negative binomial, and its marks above the threshold
from its GPD, through RMC.Numerics), refits each with the parent's own fitter at the threshold held fixed (``fit_point_process``;
the threshold's score test is not rerun), and reads each refit's annual law at the AEPs. The rows are numbered realizations,
which a routed recipe carries as knowledge groups (``ku_group``); the limits are their pointwise two-sided ``level`` quantiles,
and the expected curve is the mean of their annual CDFs. Draws are on the named stream ``ParentBand/<kind>/draws`` of the
study's master seed (``stochastics.random.generator``).

n is the study's record length rounded to the nearest whole year and never below the record's years
(``band_record_years``): a record is a whole number of years, and a band narrower than the record's own is not claimed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics.random import generator
from stochastics.transposition.basin_parent import (
    SeasonComponent,
    annual_competing_risks,
    fit_point_process,
    gev_from_poisson_gpd,
)

__all__ = ["STREAM", "ParentBandResult", "ParentLaw", "annual_quantiles", "band_record_years", "parent_band", "refit", "simulate_counts",
           "simulate_record"]

STREAM = "ParentBand"
"""The stream's first part; the stream is ``ParentBand/<kind>/draws``."""


@dataclass(frozen=True)
class ParentLaw:
    """A parent's law above its threshold: one Poisson-GPD (or negative-binomial-GPD) component per season.

    Parameters
    ----------
    threshold : float
        The threshold u.
    components : sequence of tuple of float
        Per season ``(fraction, annual_rate, scale, shape)``: its share of the year, its exceedances of u per calendar year, and
        its GPD's scale and shape xi as the fitter returns it (positive for a heavy tail).
    count_shape : float, optional
        The negative binomial's shape k of each season's yearly count (variance mean + mean^2 / k); None for Poisson counts.
    """

    threshold: float
    components: tuple[tuple[float, float, float, float], ...]
    count_shape: float | None = None

    def __post_init__(self) -> None:
        """Refuse an empty law, fractions that do not sum to one, or a parameter outside its range."""
        if not self.components:
            raise ValueError("components must hold at least one season.")
        fractions = [float(c[0]) for c in self.components]
        if not math.isclose(math.fsum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9) or min(fractions) <= 0.0:
            raise ValueError(f"the seasons' fractions must be positive and sum to one; got {fractions}.")
        for _, rate, scale, _shape in self.components:
            if not (rate > 0.0 and scale > 0.0):
                raise ValueError(f"each season's rate and scale must be positive; got {rate} and {scale}.")
        if self.count_shape is not None and not self.count_shape > 0.0:
            raise ValueError(f"count_shape must be positive; got {self.count_shape!r}.")

    @property
    def fractions(self) -> tuple[float, ...]:
        """The seasons' shares of the year."""
        return tuple(float(c[0]) for c in self.components)

    @classmethod
    def from_basin_fit(cls, fit: Any) -> ParentLaw:
        """Return the law of a ``BasinParentFit`` (``catalog-pooled-gpd``).

        Parameters
        ----------
        fit : stochastics.transposition.basin_parent.BasinParentFit
            The fit.

        Returns
        -------
        ParentLaw
            Its threshold and seasons, with Poisson counts.
        """
        return cls(float(fit.threshold), tuple((c.exposure_fraction, c.annual_rate, c.scale, c.shape) for c in fit.components))

    def components_as_fit(self) -> tuple[SeasonComponent, ...]:
        """Return the law as fitted components (``SeasonComponent``), the form ``annual_quantiles`` reads.

        Returns
        -------
        tuple of SeasonComponent
            One component per season.
        """
        out = []
        for fraction, rate, scale, shape in self.components:
            intensity = rate / fraction
            out.append(SeasonComponent(float(fraction), 0, float(rate), float(scale), float(shape), float(intensity), float(rate),
                                       gev_from_poisson_gpd(intensity, self.threshold, scale, shape),
                                       gev_from_poisson_gpd(rate, self.threshold, scale, shape)))
        return tuple(out)


@dataclass(frozen=True, eq=False)
class ParentBandResult:
    """The simulate-and-refit band of a parametric curve.

    Parameters
    ----------
    aeps : numpy.ndarray
        The AEPs.
    point : numpy.ndarray
        The parent's own depth at each AEP.
    realizations : numpy.ndarray
        Each refit's depth at each AEP, ``(realizations, aeps)``.
    groups : numpy.ndarray
        Each realization's number, its knowledge group (``ku_group``).
    lower, upper : numpy.ndarray
        The pointwise limits.
    expected_aeps : numpy.ndarray
        The expected curve: the mean over the realizations of the AEP each gives the point depth.
    failures : int
        The replicates whose refit failed (left out).
    provenance : dict
        The metadata the results contract records.
    """

    aeps: np.ndarray
    point: np.ndarray
    realizations: np.ndarray
    groups: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    expected_aeps: np.ndarray
    failures: int
    provenance: dict[str, Any] = field(default_factory=dict)


def band_record_years(record_years: float, record: int) -> int:
    """Return the band's n: the record length rounded to the nearest whole year (halves up), never below the record's years.

    Parameters
    ----------
    record_years : float
        The study's record length, years.
    record : int
        The record's years, Y.

    Returns
    -------
    int
        The band's record n, years.

    Raises
    ------
    ValueError
        If ``record_years`` is not positive and finite.
    """
    if not (math.isfinite(record_years) and record_years > 0.0):
        raise ValueError(f"record_years must be positive and finite; got {record_years!r}.")
    return max(int(record), int(math.floor(record_years + 0.5)))


def simulate_counts(law: ParentLaw, season: int, years: int, rng: np.random.Generator) -> np.ndarray:
    """Return one season's exceedance count in each of ``years`` years.

    Parameters
    ----------
    law : ParentLaw
        The law.
    season : int
        The season.
    years : int
        The years.
    rng : numpy.random.Generator
        The stream.

    Returns
    -------
    numpy.ndarray
        The counts: Poisson at the season's annual rate, or a negative binomial (a Gamma activity of shape k and mean 1, times
        the rate, then Poisson).
    """
    rate = float(law.components[season][1])
    if law.count_shape is None:
        return rng.poisson(rate, years)
    activity = rng.gamma(law.count_shape, 1.0 / law.count_shape, years)
    return rng.poisson(rate * activity)


def simulate_record(law: ParentLaw, years: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return a record of ``years`` years drawn from the law: every exceedance's value and season.

    Marks are the season's GPD at the threshold, ``GeneralizedPareto(u, scale, -shape).inverse_cdf`` of uniforms (Numerics' shape is
    minus the hydrologic shape the fitter returns; one crossing
    per season).

    Parameters
    ----------
    law : ParentLaw
        The law.
    years : int
        The record's years.
    rng : numpy.random.Generator
        The stream.

    Returns
    -------
    values : numpy.ndarray
        The exceedances, each above the threshold.
    seasons : numpy.ndarray
        Each exceedance's season.
    """
    from pynumerics.distributions import GeneralizedPareto  # noqa: PLC0415  (starts .NET on first use)

    values, seasons = [], []
    for j, (_, _, scale, shape) in enumerate(law.components):
        count = int(simulate_counts(law, j, years, rng).sum())
        uniforms = rng.uniform(0.0, 1.0, count)
        marks = np.asarray(GeneralizedPareto(law.threshold, float(scale), -float(shape)).inverse_cdf(np.ascontiguousarray(uniforms)),
                           dtype=np.float64) if count else np.zeros(0)
        values.append(np.maximum(marks, np.nextafter(law.threshold, math.inf)))
        seasons.append(np.full(count, j, dtype=np.int64))
    return np.concatenate(values), np.concatenate(seasons)


def refit(law: ParentLaw, values: np.ndarray, seasons: np.ndarray, years: int) -> tuple[SeasonComponent, ...]:
    """Return the parent's fitter on a record: the point process at the law's threshold and seasons, every exceedance counted once.

    Parameters
    ----------
    law : ParentLaw
        The law, whose threshold and season fractions are held.
    values : numpy.ndarray
        The exceedances.
    seasons : numpy.ndarray
        Their seasons.
    years : int
        The record's years.

    Returns
    -------
    tuple of SeasonComponent
        The refit (``fit_point_process``).
    """
    return fit_point_process(values, np.ones(values.size), seasons, law.threshold, float(years), law.fractions)


def _annual(components: Sequence[SeasonComponent]) -> Any:
    """Return the annual law of fitted components: one season's GEV, or the maximum of the seasons' GEVs."""
    from pynumerics.distributions import GeneralizedExtremeValue  # noqa: PLC0415

    if len(components) == 1:
        location, scale, shape = components[0].annual_gev
        return GeneralizedExtremeValue(location, scale, -shape)
    return annual_competing_risks(components)


def annual_quantiles(components: Sequence[SeasonComponent], law: ParentLaw, aeps: np.ndarray) -> np.ndarray:
    """Return the annual law's depth at each AEP.

    Parameters
    ----------
    components : sequence of SeasonComponent
        A fit (or ``ParentLaw.components_as_fit``).
    law : ParentLaw
        The law (its seasons).
    aeps : numpy.ndarray
        The AEPs, in (0, 1).

    Returns
    -------
    numpy.ndarray
        The depths (the distribution's array overload, one crossing).
    """
    annual = _annual(components)
    return np.asarray(annual.inverse_cdf(np.ascontiguousarray(1.0 - np.asarray(aeps, dtype=np.float64))), dtype=np.float64)


def parent_band(law: ParentLaw, *, record_years: float, record: int, aeps: Any, replicates: int = 200, level: float = 0.90,
                master_seed: int, kind: str) -> ParentBandResult:
    """Return the simulate-and-refit band of a parent at a record length.

    Parameters
    ----------
    law : ParentLaw
        The parent's law.
    record_years : float
        The study's record length, years (rounded by ``band_record_years``).
    record : int
        The record's years, Y.
    aeps : array_like
        The AEPs, in (0, 1).
    replicates : int, default 200
        The simulated records.
    level : float, default 0.90
        The two-sided level.
    master_seed : int
        The study's master seed.
    kind : str
        The parent's kind, which names the stream.

    Returns
    -------
    ParentBandResult
        The band.

    Raises
    ------
    ValueError
        If an input is outside its range or every refit fails.
    """
    grid = np.atleast_1d(np.asarray(aeps, dtype=np.float64))
    if not bool(np.all((grid > 0.0) & (grid < 1.0))):
        raise ValueError("aeps must lie strictly between 0 and 1.")
    if int(replicates) < 2:
        raise ValueError(f"replicates must be at least 2; got {replicates!r}.")
    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must lie in (0, 1); got {level!r}.")
    n = band_record_years(float(record_years), int(record))
    stream = f"{STREAM}/{kind}/draws"
    rng = generator(int(master_seed), stream)
    parent = law.components_as_fit()
    point = annual_quantiles(parent, law, grid)
    rows, cdfs, failures = [], [], 0
    for _ in range(int(replicates)):
        values, seasons = simulate_record(law, n, rng)
        try:
            fitted = refit(law, values, seasons, n)
        except (ValueError, RuntimeError):  # a GPD the fitter cannot fit, or its optimizer's failure
            failures += 1
            continue
        rows.append(annual_quantiles(fitted, law, grid))
        cdfs.append(np.asarray(_annual(fitted).cdf(np.ascontiguousarray(point)), dtype=np.float64))
    if not rows:
        raise ValueError("Every refit of the simulated records failed; the band is unavailable.")
    realizations = np.vstack(rows)
    tail = (1.0 - float(level)) / 2.0
    lower, upper = np.quantile(realizations, [tail, 1.0 - tail], axis=0)
    expected = 1.0 - np.mean(np.vstack(cdfs), axis=0)
    provenance = {"uncertainty_method": "parent-refit", "record_years": n, "record_years_unrounded": float(record_years),
                  "replicates": int(replicates), "failures": failures, "level": float(level), "parent_kind": kind,
                  "generator": "PCG64", "master_seed": int(master_seed), "stream": stream,
                  "counts": "poisson" if law.count_shape is None else f"negative-binomial k={law.count_shape:g}"}
    return ParentBandResult(aeps=grid, point=point, realizations=realizations, groups=np.arange(realizations.shape[0]), lower=lower,
                            upper=upper, expected_aeps=expected, failures=failures, provenance=provenance)
