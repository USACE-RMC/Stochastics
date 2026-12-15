"""The count law and the seasonal storm law of each complete-year replicate: refit on the replicate's years, or held.

A complete-year replicate draws record years with multiplicities ``m_y``. Under the Poisson law with an unweighted
catalog that is the whole of it (``CompleteYearRainfallBlocks``, bit for bit). A count law other than Poisson and a
seasonal (selection-weighted) storm law each have parameters estimated from the record, so each replicate either
re-estimates them on its own years (``refit``, the full uncertainty) or holds them (``fixed-shape``, ``fixed``: the
conditional uncertainty, recorded as such):

- **Count law** (``count_law``). ``refit`` re-runs ``stochastics.transposition.arrivals.record_count_law`` (the fit a
  study's ``resolve_arrivals`` runs) on the replicate's record storms, every drawn water year's storms repeated
  with it, and reads the fitted law at the replicate's rate (the rate policy's). ``fixed-shape`` holds the shape (the
  negative-binomial ``k``, the binomial trials, the empirical record counts) and moves the mean to the replicate's
  rate; the water-year-coupled law rebuilds its per-water-year class counts and class masses from the replicate's
  water years under both policies, holding its class shapes under ``fixed-shape``. An empirical law thins its record
  counts and a binomial law has its trials, so a replicate rate above the record's mean count or the trials is held at
  that bound: the replicate is read at that mean (and counted). A replicate whose record holds no storm reads the
  Poisson boundary (counted).
- **Seasonal storm law** (``selection_weights``). ``fixed`` holds the catalog's selection weights. ``refit`` re-runs
  ``stochastics.catalog.seasonal.fit_seasonal_selection_weights`` on the replicate: baseline masses ``m a u(z0)`` of the
  catalog storms (``u(z0)`` the share of a storm's placements whose reference-scale depth exceeds the threshold),
  and the record storms above the threshold in the drawn water years, each weighted by its year's multiplicity. The
  refit weights are scaled so that the replicate's selection mass above the threshold equals the held weights'
  (``sum m s_b u = sum m s u``): the seasonal law moves the timing of the storms above the threshold, not their rate,
  and the replicate's rate follows the rate policy. A replicate with no observed storm above the threshold, no
  baseline mass, or observed moments that no tilt of its own storms reproduces (outside their convex hull) holds the
  catalog's weights (counted).

The record's years pair with the history's complete years label for label, both labelled by one start month (the
October water year by default, ``RecordStorms.start_month``): a record with other years or another start month is refused,
and a partial year of a fractional history holds no record row. A water-year-coupled law's record classes its storms at the law's own boundaries.

The replicate's rate under selection weights scales by the selection mass, ``lambda_b = scale sum_y m_y W_y / Y``
with ``W_y = sum_{i in y} s_i`` and ``scale = lambda / (sum_i s_i / n)`` (one under ``record_count``); with every
``s_i = 1`` this is the storm-count rate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["COUNT_LAW_POLICIES", "SELECTION_POLICIES", "RecordStorms", "ReplicateLaw", "SeasonalRefit"]

COUNT_LAW_POLICIES = ("refit", "fixed-shape")
"""The per-replicate count-law policies: re-estimate on the replicate's years, or hold the shape."""

SELECTION_POLICIES = ("fixed", "refit")
"""The per-replicate selection-weight policies: hold the catalog's weights, or refit the seasonal tilt."""


def _array(values: Any, dtype: Any, name: str) -> np.ndarray:
    """Return a read-only one-dimensional copy."""
    array = np.array(values, dtype=dtype).ravel()
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class RecordStorms:
    """The record's observed basin storms by water year: the evidence a count law and a seasonal law are fitted to.

    Parameters
    ----------
    water_years : array_like
        The record's complete water years, zero years included; label for label the history's complete years.
    storm_water_years : array_like
        Each record storm's water year.
    storm_depths : array_like
        Each record storm's depth at the reference scale.
    storm_days : array_like, optional
        Each record storm's day of year (the seasonal refit's observed dates).
    class_boundaries : sequence of float, optional
        The water-year-coupled law's class boundaries at the reference scale (default the law's own).
    start_month : int, default 10
        The first month of the record's years (10 the October water year, 1 the calendar year): the history's must be
        the same.
    """

    water_years: Any
    storm_water_years: Any
    storm_depths: Any
    storm_days: Any = None
    class_boundaries: Sequence[float] | None = None
    start_month: int = 10

    def __post_init__(self) -> None:
        """Validate and freeze the arrays."""
        years = _array(self.water_years, np.int64, "water_years")
        storms = _array(self.storm_water_years, np.int64, "storm_water_years")
        depths = _array(self.storm_depths, np.float64, "storm_depths")
        if years.size == 0 or np.unique(years).size != years.size:
            raise ValueError("water_years must name each record water year once.")
        if storms.size != depths.size or not bool(np.all(np.isfinite(depths))):
            raise ValueError("storm_water_years and storm_depths must be parallel, the depths finite.")
        outside = sorted(set(storms.tolist()) - set(years.tolist()))
        if outside:
            raise ValueError(f"storm_water_years holds water years outside water_years: {outside[:5]}.")
        object.__setattr__(self, "water_years", years)
        object.__setattr__(self, "storm_water_years", storms)
        object.__setattr__(self, "storm_depths", depths)
        if self.storm_days is not None:
            days = _array(self.storm_days, np.float64, "storm_days")
            if days.size != storms.size:
                raise ValueError("storm_days must hold one day of year per record storm.")
            object.__setattr__(self, "storm_days", days)
        if self.class_boundaries is not None:
            object.__setattr__(self, "class_boundaries", tuple(float(b) for b in self.class_boundaries))
        if isinstance(self.start_month, bool) or int(self.start_month) != self.start_month or not 1 <= self.start_month <= 12:
            raise ValueError(f"start_month must be a month number, 1 to 12; got {self.start_month!r}.")


@dataclass(frozen=True, eq=False)
class SeasonalRefit:
    """What a seasonal refit reads besides the record: the threshold, the catalog storms' days and the harmonics.

    Parameters
    ----------
    threshold : float
        ``z0``: the reference-scale depth the tilt is fitted above (the study's ``target_depth_in``).
    storm_days : array_like
        Each catalog storm's day of year, in catalog order.
    harmonics : int, default 2
        The number of harmonics ``K``.
    period : float, default 365.0
        The period in days.
    """

    threshold: float
    storm_days: Any
    harmonics: int = 2
    period: float = 365.0

    def __post_init__(self) -> None:
        """Validate and freeze."""
        if not math.isfinite(float(self.threshold)):
            raise ValueError(f"threshold must be finite; got {self.threshold!r}.")
        object.__setattr__(self, "threshold", float(self.threshold))
        object.__setattr__(self, "storm_days", _array(self.storm_days, np.float64, "storm_days"))
        if isinstance(self.harmonics, bool) or int(self.harmonics) != self.harmonics or self.harmonics < 1:
            raise ValueError(f"harmonics must be a positive integer; got {self.harmonics!r}.")


@dataclass(eq=False)
class ReplicateLaw:
    """The count law and the storm selection weights of each replicate of one exact curve (built by the blocks).

    Parameters
    ----------
    model : arrival model or None
        The curve's count law at its rate (None: Poisson).
    count_law : {"refit", "fixed-shape"}
        The count-law policy.
    selection_policy : {"fixed", "refit"} or None
        The selection-weight policy (None: an unweighted catalog).
    weights : numpy.ndarray or None
        The catalog's selection weights.
    storm_years : numpy.ndarray
        Each catalog storm's position among the complete years.
    record : RecordStorms or None
        The record, aligned with the complete years.
    seasonal : SeasonalRefit or None
        The seasonal refit's inputs.
    above : numpy.ndarray or None
        Each catalog storm's share of placements above the seasonal threshold at the reference scale.
    exposure : numpy.ndarray
        Each catalog storm's exposure rate ``1 / Y_i``.
    record_blocks : numpy.ndarray, optional
        Each record row's position among the blocks (the record holds the complete years only).
    partial_years : str, default "refuse"
        The blocks' partial-year policy, recorded.
    notes : dict
        Counts of the replicate reads that held a mean at its law's bound, held the catalog's weights or read the Poisson
        boundary, over every read of this law so far (a replicate read twice counts twice).
    cache : dict, optional
        A refit cache shared by the laws of several curves (``refit_cache`` of the resamplers): a replicate's count law and
        selection weights are pure functions of its multiplicities, its rate and the inputs this law's identity names, so a
        law of another curve with the same identity (another scale of the same catalog and record) reads them from the cache.
        A cached read replays the notes the refit made. None, the default, refits every read.
    """

    model: Any
    count_law: str
    selection_policy: str | None
    weights: np.ndarray | None
    storm_years: np.ndarray
    record: RecordStorms | None
    seasonal: SeasonalRefit | None
    above: np.ndarray | None
    exposure: np.ndarray
    record_blocks: np.ndarray | None = None
    partial_years: str = "refuse"
    notes: dict = field(default_factory=lambda: {"mean_held_at_bound": 0, "poisson_boundary": 0,
                                                 "seasonal_weights_held": 0})
    cache: dict | None = None

    def _identity(self) -> str:
        """Return the digest of everything a refit reads besides the multiplicities and the rate (computed once)."""
        identity = self.__dict__.get("_identity_digest")
        if identity is None:
            import hashlib  # noqa: PLC0415

            digest = hashlib.sha256(self.fingerprint_text().encode("utf-8"))
            model = self.model
            digest.update(repr(None if model is None else (type(model).__name__, model.family, model.xml_text(),
                                                            getattr(model, "boundaries", None), getattr(model, "shapes", None),
                                                            getattr(model, "reference_scale", None),
                                                            getattr(model, "activity", None))).encode("utf-8"))
            digest.update(f"|{self.count_law}|{self.selection_policy}|{self.partial_years}|".encode())
            for array in (self.weights, self.storm_years, self.above, self.exposure, self.record_blocks):
                if array is None:
                    digest.update(b"-")
                else:
                    values = np.ascontiguousarray(array)
                    digest.update(f"{values.dtype.str}{values.shape}".encode())
                    digest.update(values.tobytes())
            identity = digest.hexdigest()
            self.__dict__["_identity_digest"] = identity
        return identity

    def _cached(self, kind: str, key: tuple, compute: Any) -> Any:
        """Return ``compute()`` through the cache, replaying the notes a cached refit made."""
        if self.cache is None:
            return compute()
        full = (kind, self._identity(), key)
        found = self.cache.get(full)
        if found is None:
            before = dict(self.notes)
            value = compute()
            found = (value, {name: self.notes[name] - before.get(name, 0) for name in self.notes})
            self.cache[full] = found
            return value
        value, delta = found
        for name, change in delta.items():
            self.notes[name] = self.notes.get(name, 0) + change
        return value

    @property
    def record_year_index(self) -> np.ndarray:
        """Each record storm's position among the record's water years."""
        return np.searchsorted(self.record.water_years, self.record.storm_water_years)

    @property
    def uncertainty(self) -> str:
        """``full`` when every estimated parameter is refit per replicate, else ``conditional``."""
        held = (self.model is not None and self.count_law == "fixed-shape") or self.selection_policy == "fixed"
        return "conditional" if held else "full"

    def record_dict(self) -> dict[str, Any]:
        """Return the policies and their provenance.

        Returns
        -------
        dict
            ``count_law``, ``family``, ``selection_weights``, ``uncertainty`` and the held counts.
        """
        return {"count_law": self.count_law if self.model is not None else None,
                "family": "poisson" if self.model is None else self.model.family,
                "selection_weights": self.selection_policy, "uncertainty": self.uncertainty,
                "year_pairing": "label" if self.record is not None else None, "partial_years": self.partial_years,
                **self.notes}

    def fingerprint_text(self) -> str:
        """Return the policy identity appended to a resampler's fingerprint.

        Returns
        -------
        str
            The policies, the record's and the refit's identities.
        """
        parts = [f"count_law={self.count_law if self.model is not None else '-'}",
                 f"selection={self.selection_policy or '-'}"]
        if self.record is not None:
            import hashlib  # noqa: PLC0415

            digest = hashlib.sha256()
            for array in (self.record.water_years, self.record.storm_water_years):
                digest.update(np.ascontiguousarray(array, dtype="<i8").tobytes())
            for array in (self.record.storm_depths,) + (() if self.record.storm_days is None else (self.record.storm_days,)):
                digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
            parts.append(f"record={digest.hexdigest()};boundaries={self.record.class_boundaries!r};"
                         f"start_month={self.record.start_month}")
        if self.partial_years != "refuse":
            parts.append(f"partial_years={self.partial_years}")
        if self.seasonal is not None:
            import hashlib  # noqa: PLC0415

            days = hashlib.sha256(np.ascontiguousarray(self.seasonal.storm_days, dtype="<f8").tobytes()).hexdigest()
            parts.append(f"seasonal={self.seasonal.threshold!r};{self.seasonal.harmonics};{self.seasonal.period!r};"
                         f"days={days}")
        return "|".join(parts)

    # -- the replicate's selection weights ------------------------------------------------------------------
    def selection_weights(self, multiplicities: Sequence[int]) -> np.ndarray | None:
        """Return the replicate's storm selection weights (None for an unweighted catalog).

        Parameters
        ----------
        multiplicities : sequence of int
            ``m_y`` per complete year.

        Returns
        -------
        numpy.ndarray or None
            The weights, held or refit.
        """
        if self.weights is None:
            return None
        if self.selection_policy == "fixed":
            return self.weights
        key = tuple(int(m) for m in multiplicities)
        return self._cached("weights", key, lambda: self._refit_weights(multiplicities))

    def _refit_weights(self, multiplicities: Sequence[int]) -> np.ndarray:
        """Refit the replicate's seasonal weights (``selection_weights`` under the refit policy)."""
        from stochastics.catalog.seasonal import fit_seasonal_selection_weights  # noqa: PLC0415

        m_year = np.asarray(multiplicities, dtype=np.float64)
        m = m_year[self.storm_years]
        baseline = m * self.exposure * self.above
        observed = self.record.storm_depths > self.seasonal.threshold
        year_weight = m_year[self._record_blocks()[self.record_year_index[observed]]]
        keep = year_weight > 0.0
        held_mass = float(np.sum(m * self.weights * self.above))
        if not float(baseline.sum()) > 0.0 or not bool(keep.any()) or not held_mass > 0.0:
            self.notes["seasonal_weights_held"] += 1
            return self.weights
        try:
            fit = fit_seasonal_selection_weights(self.seasonal.storm_days, baseline,
                                                 self.record.storm_days[observed][keep],
                                                 observed_weights=year_weight[keep], harmonics=self.seasonal.harmonics,
                                                 period=self.seasonal.period)
        except ValueError:
            # No finite tilt reproduces the replicate's observed moments with its own storms.
            self.notes["seasonal_weights_held"] += 1
            return self.weights
        refit_mass = float(np.sum(m * fit.weights * self.above))
        if not refit_mass > 0.0:
            self.notes["seasonal_weights_held"] += 1
            return self.weights
        return fit.weights * (held_mass / refit_mass)

    def _record_blocks(self) -> np.ndarray:
        """Return each record row's block (the rows themselves when the blocks are the complete years)."""
        if self.record_blocks is not None:
            return self.record_blocks
        return np.arange(self.record.water_years.size, dtype=np.int64)

    # -- the replicate's count law ----------------------------------------------------------------------------
    def _drawn_record(self, multiplicities: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the replicate's record storms (relabelled water years, depths) and its water-year labels.

        Each drawn complete year carries its record storms (a partial year holds none); repeated draws are relabelled
        by draw position (the labels of a draw without repeats are the original years, so the identity resample is the
        record itself).
        """
        counts = np.asarray(multiplicities, dtype=np.int64)[self._record_blocks()]
        years = self.record.water_years
        drawn = np.repeat(np.arange(years.size), counts)
        labels = years[drawn] if int(counts.max(initial=0)) <= 1 else np.arange(drawn.size, dtype=np.int64)
        index = self.record_year_index
        storm_labels: list[int] = []
        storm_depths: list[float] = []
        depths = self.record.storm_depths
        for position, year in enumerate(drawn.tolist()):
            chosen = np.flatnonzero(index == year)
            storm_labels.extend([int(labels[position])] * chosen.size)
            storm_depths.extend(depths[chosen].tolist())
        return np.array(storm_labels, dtype=np.int64), np.array(storm_depths, dtype=np.float64), labels

    def count_model(self, multiplicities: Sequence[int], rate: float) -> tuple[Any, float]:
        """Return the replicate's count law and its mean: the rate, or the law's bound when the rate exceeds it.

        An empirical law only thins its record and a binomial law has its trials, so a replicate rate above the record's
        mean count or the trials is held at it (counted in ``notes["mean_held_at_bound"]``); every other law reads the
        replicate's rate.

        Parameters
        ----------
        multiplicities : sequence of int
            ``m_y`` per complete year.
        rate : float
            The replicate's rate, the rate policy's.

        Returns
        -------
        model : arrival model or None
            The refit or held law at its mean (None for the Poisson law or a zero rate).
        mean : float
            The mean the replicate is read at.
        """
        if self.model is None or rate == 0.0:
            return None, rate
        key = (tuple(int(m) for m in multiplicities), float(rate).hex())
        return self._cached("count", key, lambda: self._refit_count_model(multiplicities, rate))

    def _refit_count_model(self, multiplicities: Sequence[int], rate: float) -> tuple[Any, float]:
        """Refit or hold the replicate's count law (``count_model`` past its Poisson and zero-rate returns)."""
        model = self.model
        from stochastics.transposition.arrivals import (  # noqa: PLC0415
            WaterYearCoupledArrivals,
            record_count_law,
            year_class_counts,
        )

        family = model.family
        if self.count_law == "fixed-shape" and family != "water-year-coupled":
            return self._at_bound(model, rate)
        storm_labels, storm_depths, labels = self._drawn_record(multiplicities)
        if storm_labels.size == 0:
            self.notes["poisson_boundary"] += 1
            return None, rate
        if family == "water-year-coupled":
            boundaries = tuple(float(b) for b in model.boundaries)
            if self.count_law == "fixed-shape":
                counts = year_class_counts(storm_labels, storm_depths, boundaries, labels)
                edges = np.append(np.asarray(boundaries), np.inf)
                masses = [float(np.count_nonzero((storm_depths >= low) & (storm_depths < high))) / storm_depths.size
                          for low, high in zip(edges[:-1], edges[1:], strict=True)]
                return WaterYearCoupledArrivals(rate, boundaries, masses, counts, labels, model.shapes,
                                                reference_scale=model.reference_scale, activity=model.activity), rate
            return record_count_law(family, rate, storm_water_years=storm_labels, storm_depths=storm_depths,
                                    water_years=labels, class_boundaries=boundaries), rate
        repeats = int(np.max(np.asarray(multiplicities)[self._record_blocks()], initial=0)) > 1
        counts = np.bincount(storm_labels, minlength=labels.size) if repeats else \
            np.bincount(np.searchsorted(labels, storm_labels), minlength=labels.size)
        if family in ("empirical", "binomial"):
            # Fitted at the record's own mean, which the law always holds, then moved to the replicate's (or its bound).
            fitted = record_count_law(family, float(counts.mean()), record_counts=counts)
            return self._at_bound(fitted, rate)
        return record_count_law(family, rate, record_counts=counts), rate

    def _at_bound(self, model: Any, rate: float) -> tuple[Any, float]:
        """Return the law at the rate, or at its largest mean when the rate exceeds it (counted)."""
        bound = model._mean_bound()
        if bound is not None and rate > bound:
            self.notes["mean_held_at_bound"] += 1
            return model.with_mean(bound), bound
        return model.with_mean(rate), rate
