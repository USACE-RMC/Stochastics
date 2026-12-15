"""Coupled known-threshold GPD magnitude and count-rate refits of explicit original storms.

The classes ``FixedThresholdRainfallParent``, ``RainfallParentRefit``,
``RainfallParentBootstrapResult`` and ``RainfallParentObservationAssumptions``. Magnitudes are one explicit scalar per original catalog storm,
independent of transposed placements. Rates use the actual complete observed years, empty years included; no
effective-record-length instrument is used and no threshold reselection rule is introduced. Each refit fits
the strict exceedances of the fixed threshold with Numerics' two sample L-moments (known location:
``kappa = l1 / l2 - 2``, ``scale = l1 (1 + kappa)``, hydrologic ``shape = -kappa``) and the count rate ``N / n``
from the same magnitudes, thinned once by a fixed hit probability. Coverage stays unqualified.

- ``FixedThresholdRainfallParent`` validates the observation law and refits explicit draws (``resample``), the
  coupled complete-year bootstrap (``run_coupled``: ``MersenneTwister(seed).Next(n)`` per year) or the
  parametric bootstrap (``run_parametric``: ``MersenneTwister(seed)`` through the Poisson count's inverse CDF,
  then GPD marks).
- ``RainfallParentRefit`` keeps every failed or uncreated row with its reason, the usable and raw annual laws,
  and binds a supported fixed-basin refit to its same-record original patterns as a pure
  ``stochastics.sampling.events.SstEventSampler`` (``bind_same_record_patterns``).
- ``RainfallParentBootstrapResult`` keeps every requested row: the mean conditional annual CDF and the type-7
  percentile limits count failures in the denominator and become unavailable instead of filtering.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from stochastics._dotnet import (
    DOTNET_NAN,
    BinaryHash,
    add_hours,
    argument_error,
    out_of_range,
    require_not_none,
    require_text,
)
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import CatalogObservationHistory
from pynumerics.distributions import GeneralizedPareto, Poisson
from pynumerics.mathematics import expm1
from pynumerics.statistics import linear_moments, percentile
from stochastics._experimental import require_experimental
from stochastics.random import MersenneTwister
from stochastics.transposition.rate import (
    gev_from_poisson_gpd,
    max_estimable_annual_aep,
    per_storm_exceedance_probability,
)
from stochastics.uncertainty.bootstrap import _int32, _positive_count, _years_argument, binary_hash
from stochastics.uncertainty.exact_curve import add_compensated

__all__ = [
    "METHOD_VERSION",
    "FixedThresholdRainfallParent",
    "RainfallParentBootstrapResult",
    "RainfallParentObservationAssumptions",
    "RainfallParentRefit",
]

METHOD_VERSION = "sst-fixed-threshold-parent-refit-v1"
"""The versioned strict threshold, known-location two-L-moment fitting and retained-failure rules."""


def _ieee_divide(numerator: float, denominator: float) -> float:
    """Divide as IEEE does (``x / 0`` is a signed infinity or NaN)."""
    if denominator == 0.0:
        if numerator == 0.0 or math.isnan(numerator):
            return DOTNET_NAN
        return math.copysign(math.inf, numerator) * math.copysign(1.0, denominator)
    return numerator / denominator


class RainfallParentObservationAssumptions:
    """Explicit observation and marked-Poisson law declarations for a known-threshold scalar rainfall parent.

    The declarations are conditional scientific evidence, never a native coverage qualification.

    Parameters
    ----------
    complete_above_threshold_observation : bool
        Declared complete recording of the original events above the fixed known threshold.
    independent_stationary_years : bool
        The declared independent stationary complete-year observation regime.
    poisson_gpd_observation_law : bool
        The declared Poisson arrivals with independent GPD marks and fixed thinning.
    evidence : str
        The limiting-target and observation evidence.
    missingness_ignorable : bool, optional
        Explicitly justified ignorable archive gaps.
    year_boundary_independence : bool, optional
        Explicitly justified year-block independence despite boundary-crossing windows.
    overlapping_storm_windows_justified : bool, optional
        Explicit justification that overlapping source windows are eligible original events.
    support_justification : str, optional
        The separate source-support justification, required with any of the three support declarations.

    Raises
    ------
    ValueError
        For blank evidence, or a support declaration without a justification.
    """

    __slots__ = ("_flags", "_evidence", "_support", "_fingerprint")

    def __init__(self, complete_above_threshold_observation: bool, independent_stationary_years: bool,
                 poisson_gpd_observation_law: bool, evidence: str, missingness_ignorable: bool = False,
                 year_boundary_independence: bool = False, overlapping_storm_windows_justified: bool = False,
                 support_justification: str | None = "") -> None:
        require_text(evidence, "evidence")
        if missingness_ignorable or year_boundary_independence or overlapping_storm_windows_justified:
            require_text(support_justification, "support_justification")
        flags = tuple(bool(x) for x in (complete_above_threshold_observation, independent_stationary_years,
                                       poisson_gpd_observation_law, missingness_ignorable,
                                       year_boundary_independence, overlapping_storm_windows_justified))
        self._flags = flags
        self._evidence = evidence
        self._support = support_justification or ""
        self._fingerprint = binary_hash(
            lambda w: w.string("sst-known-threshold-parent-observation-law-v1").boolean(flags[0]).boolean(flags[1])
            .boolean(flags[2]).string(evidence).boolean(flags[3]).boolean(flags[4]).boolean(flags[5])
            .string(self._support))

    @property
    def complete_above_threshold_observation(self) -> bool:
        """Return the declared complete recording of original events above the threshold."""
        return self._flags[0]

    @property
    def independent_stationary_years(self) -> bool:
        """Return the declared independent stationary complete-year regime."""
        return self._flags[1]

    @property
    def poisson_gpd_observation_law(self) -> bool:
        """Return the declared Poisson arrivals with independent GPD marks."""
        return self._flags[2]

    @property
    def evidence(self) -> str:
        """Return the limiting-target and observation evidence."""
        return self._evidence

    @property
    def missingness_ignorable(self) -> bool:
        """Return the explicitly justified ignorable archive gaps."""
        return self._flags[3]

    @property
    def year_boundary_independence(self) -> bool:
        """Return the explicitly justified year-block independence."""
        return self._flags[4]

    @property
    def overlapping_storm_windows_justified(self) -> bool:
        """Return the explicit justification of overlapping source windows."""
        return self._flags[5]

    @property
    def support_justification(self) -> str:
        """Return the separate source-support justification."""
        return self._support

    @property
    def fingerprint(self) -> str:
        """Return the identity of every declaration and its evidence."""
        return self._fingerprint


class FixedThresholdRainfallParent:
    """Coupled known-threshold GPD magnitude and count-rate refits of explicit original storms.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The original catalog: identity and chronology, no transposed-placement pseudo-observations.
    history : CatalogObservationHistory
        The full observation history, actual empty years and declared gaps included.
    storm_magnitudes : array_like
        One finite nonnegative original observed scalar per catalog storm.
    threshold : float
        The fixed strict-exceedance threshold, in the declared units.
    source_identity : str
        The original archive identity; it must match the complete-year declarations.
    magnitude_definition : str
        The explicit original-storm scalar metric and provenance.
    depth_units : str
        The scalar units (no conversion is performed).
    hit_probability : float
        The fixed thinning in [0, 1], applied once to the fitted domain count rate.
    assumptions : RainfallParentObservationAssumptions
        The observation and marked-Poisson law declarations.
    experimental : bool, default False
        The opt-in to this experimental method, which fails its coverage checks; it is refused without it.

    Raises
    ------
    TypeError
        For a missing argument.
    ValueError
        Without ``experimental=True``; for invalid scalars, or an observation history, exposure or storm support the law refuses (the reference
        texts).
    """

    METHOD_VERSION = METHOD_VERSION
    """The versioned fitting and retained-failure rules."""

    QUALIFICATION_STATUS = "conditional-fixed-threshold-original-storm-parent;coverage-unqualified"
    """The conditional scope: fitted rainfall uncertainty has no established coverage here."""

    __slots__ = ("_catalog", "_history", "_threshold", "_source", "_definition", "_units", "_hit", "_assumptions",
                 "_magnitudes", "_years", "_year_indices", "_storm_years", "_storm_count", "_fingerprint", "_source_fit",
                 "_experimental")

    def __init__(self, catalog: StormCatalog, history: CatalogObservationHistory, storm_magnitudes: object,
                 threshold: float, source_identity: str, magnitude_definition: str, depth_units: str,
                 hit_probability: float, assumptions: RainfallParentObservationAssumptions, *,
                 experimental: bool = False) -> None:
        require_experimental("fitted-parent", experimental)
        self._experimental = experimental
        require_not_none(catalog, "catalog")
        require_not_none(history, "history")
        require_not_none(storm_magnitudes, "storm_magnitudes")
        require_not_none(assumptions, "assumptions")
        require_text(source_identity, "source_identity")
        require_text(magnitude_definition, "magnitude_definition")
        require_text(depth_units, "depth_units")
        threshold = float(threshold)
        if not math.isfinite(threshold) or threshold < 0:
            raise out_of_range("threshold")
        hit_probability = float(hit_probability)
        if not math.isfinite(hit_probability) or hit_probability < 0 or hit_probability > 1:
            raise out_of_range("hit_probability")
        history.require_compatible(catalog)
        magnitudes = np.asarray(storm_magnitudes, dtype=np.float64).ravel().tolist()
        if len(magnitudes) != len(catalog.storms):
            raise argument_error("Supply one explicit scalar magnitude per original catalog storm index.",
                                 "storm_magnitudes")
        for i, magnitude in enumerate(magnitudes):
            if not math.isfinite(magnitude) or magnitude < 0:
                raise argument_error(f"Original storm {i} has a missing, nonfinite or negative scalar magnitude; no "
                                     "placement-derived replacement is inferred.", "storm_magnitudes")
        self._catalog, self._history, self._threshold = catalog, history, threshold
        self._source, self._definition, self._units = source_identity, magnitude_definition, depth_units
        self._hit, self._assumptions = hit_probability, assumptions
        self._validate_observation()
        self._magnitudes = magnitudes
        self._years = tuple(history.complete_years)
        self._year_indices = {year: i for i, year in enumerate(self._years)}
        self._storm_years = [self._year_indices[history.year_of_ticks(s.storm_date_ticks)] for s in catalog.storms]
        self._storm_count = sum(1 for x in magnitudes if x > threshold)

        def write(w: BinaryHash) -> None:
            w.string(METHOD_VERSION).string(catalog.content_fingerprint).string(history.fingerprint)
            w.string(assumptions.fingerprint).double(0.0 if threshold == 0 else threshold)
            w.double(0.0 if hit_probability == 0 else hit_probability).string(source_identity)
            w.string(magnitude_definition).string(depth_units).int32(len(magnitudes))
            for magnitude in magnitudes:
                w.double(0.0 if magnitude == 0 else magnitude)
        self._fingerprint = binary_hash(write)
        self._source_fit = self.resample(list(self._years))

    # -- properties ----------------------------------------------------------------------------------

    @property
    def catalog(self) -> StormCatalog:
        """Return the original catalog identity and chronology."""
        return self._catalog

    @property
    def history(self) -> CatalogObservationHistory:
        """Return the full observation history."""
        return self._history

    @property
    def threshold(self) -> float:
        """Return the fixed known threshold."""
        return self._threshold

    @property
    def hit_probability(self) -> float:
        """Return the fixed hit thinning, applied once to the fitted domain count rate."""
        return self._hit

    @property
    def source_identity(self) -> str:
        """Return the original archive identity."""
        return self._source

    @property
    def magnitude_definition(self) -> str:
        """Return the explicit original-storm scalar metric and provenance declaration."""
        return self._definition

    @property
    def depth_units(self) -> str:
        """Return the supplied scalar units."""
        return self._units

    @property
    def assumptions(self) -> RainfallParentObservationAssumptions:
        """Return the explicit observation and marked-Poisson law declarations."""
        return self._assumptions

    @property
    def observation_year_count(self) -> int:
        """Return the actual n complete observed years, observed empty years included."""
        return len(self._history.complete_years)

    @property
    def storm_count(self) -> int:
        """Return N, the original scalar observations strictly exceeding the threshold."""
        return self._storm_count

    @property
    def source_fit(self) -> RainfallParentRefit:
        """Return the full-record two-L-moment parent and its count rate."""
        return self._source_fit

    @property
    def fingerprint(self) -> str:
        """Return the complete source, scalar, observation-law, threshold and thinning identity."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the conditional scope."""
        return self.QUALIFICATION_STATUS

    @property
    def experimental(self) -> bool:
        """Return True: the caller opted in to this experimental method (``experimental=True``)."""
        return self._experimental

    def copy_years(self) -> np.ndarray:
        """Return the complete observed original years in chronological order (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self._years, dtype=np.int32)

    def copy_original_storm_rows(self) -> np.ndarray:
        """Return ``(original storm index, calendar year, explicit magnitude, selected above threshold)`` rows.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        rows = np.empty((len(self._magnitudes), 4), dtype=np.float64)
        for i, magnitude in enumerate(self._magnitudes):
            rows[i] = (i, self._history.year_of_ticks(self._catalog.storms[i].storm_date_ticks), magnitude,
                       1.0 if magnitude > self._threshold else 0.0)
        return rows

    # -- refits --------------------------------------------------------------------------------------

    def resample(self, sampled_years: Sequence[int]) -> RainfallParentRefit:
        """Refit selected original-year blocks; the same multiset supplies the fitted magnitudes and N / n.

        Parameters
        ----------
        sampled_years : sequence of int
            Exactly n complete original-year labels, with replacement.

        Returns
        -------
        RainfallParentRefit
            The coupled count, rate and parameters with raw values and failures.

        Raises
        ------
        ValueError
            For a draw of another length or a label that is not a complete observed year.
        """
        draws = _years_argument(sampled_years)
        if len(draws) != self.observation_year_count:
            raise argument_error("Coupled parent refits require exactly n complete observation-year labels.",
                                 "sampled_years")
        multiplicities = [0] * self.observation_year_count
        for year in draws:
            index = self._year_indices.get(year)
            if index is None:
                raise argument_error(f"Year {year} is not a complete observed year.", "sampled_years")
            multiplicities[index] += 1
        values = []
        for year in draws:
            index = self._year_indices[year]
            for i, magnitude in enumerate(self._magnitudes):
                if self._storm_years[i] == index and magnitude > self._threshold:
                    values.append(magnitude)
        return RainfallParentRefit(self, values, draws, multiplicities)

    def run_coupled(self, replicate_count: int, seed: int) -> RainfallParentBootstrapResult:
        """Draw prefix-consistent complete-year bootstrap worlds with coupled rate and parent refits.

        Parameters
        ----------
        replicate_count : int
            Positive number of worlds.
        seed : int
            The ``MersenneTwister`` seed of the year selection.

        Returns
        -------
        RainfallParentBootstrapResult
            Every requested refit.
        """
        count = _positive_count(replicate_count, "count")
        random = MersenneTwister(_int32(seed, "seed"))
        n = self.observation_year_count
        fits = []
        for _ in range(count):
            draws = [self._years[random.next_int(len(self._years))] for _ in range(n)]
            fits.append(self.resample(draws))
        return RainfallParentBootstrapResult(self, "coupled-complete-year", count, int(seed), fits)

    def run_parametric(self, replicate_count: int, seed: int) -> RainfallParentBootstrapResult:
        """Draw Poisson counts at the actual n and GPD marks from the source fit, then refit jointly.

        Every count and generated mark is kept, low counts and endpoint failures included. A failed source
        fit generates no fictitious worlds: every requested row reports that refusal.

        Parameters
        ----------
        replicate_count : int
            Positive number of worlds.
        seed : int
            The ``MersenneTwister`` seed of the counts and marks.

        Returns
        -------
        RainfallParentBootstrapResult
            Every requested refit.
        """
        count = _positive_count(replicate_count, "count")
        random = MersenneTwister(_int32(seed, "seed"))
        fits = []
        source = self._source_fit
        if not source.is_available:
            fits = [RainfallParentRefit.uncreated(self, "source-fit-unavailable;no-parametric-world-generated")
                    for _ in range(count)]
        else:
            counts = Poisson(source.domain_arrival_rate * self.observation_year_count)
            parent = GeneralizedPareto(self._threshold, source.scale, -source.shape)
            for _ in range(count):
                drawn = float(counts.inverse_cdf(random.next_double()))
                if not math.isfinite(drawn) or drawn < 0 or drawn > 2**31 - 1 or drawn != math.floor(drawn):
                    fits.append(RainfallParentRefit.uncreated(self, "nonrepresentable-poisson-count;"
                                                                    "no-mark-world-generated"))
                    continue
                # One array of uniforms (the same stream as successive next_double calls) and one InverseCDF list
                # crossing, bitwise the per-mark scalar calls.
                marks = int(drawn)
                values = np.asarray(parent.inverse_cdf(random.next_doubles(marks)), dtype=np.float64).tolist() if marks else []
                fits.append(RainfallParentRefit(self, values, [], []))
        return RainfallParentBootstrapResult(self, "poisson-gpd-parametric", count, int(seed), fits)

    def original_storm_multiplicities(self, year_multiplicities: Sequence[int]) -> list[int]:
        """Map the selected scalar record's year multiplicities to original storm indices.

        Parameters
        ----------
        year_multiplicities : sequence of int
            The complete nonnegative source-year multiset.

        Returns
        -------
        list of int
            Per original storm: its year's multiplicity above the threshold, zero at or below it.
        """
        values = [int(x) for x in year_multiplicities]
        if len(values) != self.observation_year_count or any(x < 0 for x in values):
            raise argument_error("Original storm mapping requires the complete nonnegative source-year multiset.",
                                 "year_multiplicities")
        return [values[self._storm_years[i]] if magnitude > self._threshold else 0
                for i, magnitude in enumerate(self._magnitudes)]

    def _validate_observation(self) -> None:
        """Validate explicit complete homogeneous observation evidence and justified support exceptions."""
        a = self._assumptions
        if not (a.complete_above_threshold_observation and a.independent_stationary_years
                and a.poisson_gpd_observation_law):
            raise argument_error("A complete-above-known-threshold independent stationary marked-Poisson/GPD "
                                 "observation law must be explicitly declared.", "assumptions")
        history = self._history
        n = len(history.complete_years)
        if n < 1 or any(y.coverage == "partial" for y in history.years):
            raise argument_error("Fixed-threshold complete-year parent fitting refuses partial observation histories.",
                                 "history")
        complete = [y for y in history.years if y.coverage == "complete"]
        if any(y.source_identity != self._source or y.spatial_support_fingerprint != complete[0].spatial_support_fingerprint
               or y.selection_threshold != complete[0].selection_threshold for y in complete):
            raise argument_error("Source identity, spatial support and observation threshold must match across "
                                 "complete years.", "history")
        if complete[0].selection_threshold is not None and complete[0].selection_threshold > self._threshold:
            raise argument_error("The fitted threshold is below the declared observation threshold; missing "
                                 "exceedances cannot be invented.", "threshold")
        catalog = self._catalog
        if (not catalog.has_uniform_exposure or abs(catalog.record_years - n) > 1e-12 * n
                or not math.isfinite(catalog.record_years)
                or any(not math.isfinite(s.exposure_years) or abs(s.exposure_years - n) > 1e-12 * n
                       for s in catalog.storms)):
            raise argument_error("RecordYears and common original-storm exposures must equal actual complete "
                                 "observed years.", "catalog")
        if catalog.has_selection_weights:
            raise argument_error("A fixed-threshold parent of a selection-weighted catalog is not defined: the "
                                 "original storms are observations, not draws of the weighted law.", "catalog")
        if any(y.coverage == "unobserved" for y in history.years) and not a.missingness_ignorable:
            raise argument_error("Gapped observation requires explicit ignorable-missingness justification.",
                                 "assumptions")
        year_set = set(history.complete_years)
        latest_end = 0
        for storm in sorted(catalog.storms, key=lambda s: s.storm_date_ticks):
            start = storm.storm_date_ticks
            end = add_hours(start, storm.steps * storm.step_hours)
            last_year = history.year_of_ticks(end - 1)
            for year in range(history.year_of_ticks(start), last_year + 1):
                if year not in year_set:
                    raise argument_error("Original storm window crosses unsupported observation years.", "history")
            if last_year != history.year_of_ticks(start) and not a.year_boundary_independence:
                raise argument_error("Cross-year source windows require explicit year-block independence "
                                     "justification.", "assumptions")
            if start < latest_end and not a.overlapping_storm_windows_justified:
                raise argument_error("Overlapping original storm windows require explicit event-support "
                                     "justification.", "assumptions")
            if end > latest_end:
                latest_end = end

    def __repr__(self) -> str:
        """Return a short description."""
        return (f"FixedThresholdRainfallParent(threshold={self._threshold!r}, storms={self._storm_count}, "
                f"years={self.observation_year_count})")


def _validate_aep(aep: float) -> float:
    """Reject an invalid probability before any unavailable-law shortcut."""
    value = float(aep)
    if not math.isfinite(value) or value < 0 or value > 1:
        raise out_of_range("aep")
    return value


def _validate_depths(depths: object) -> list[float]:
    """Validate CDF coordinates, keeping meaningful infinite support endpoints."""
    require_not_none(depths, "depths")
    values = np.atleast_1d(np.asarray(depths, dtype=np.float64)).ravel().tolist()
    if any(math.isnan(x) for x in values):
        raise out_of_range("depths")
    return values


def _validate_aeps(aeps: object) -> list[float]:
    """Validate every requested annual AEP."""
    require_not_none(aeps, "aeps")
    values = np.atleast_1d(np.asarray(aeps, dtype=np.float64)).ravel().tolist()
    for aep in values:
        _validate_aep(aep)
    return values


class RainfallParentRefit:
    """One coupled known-threshold scalar GPD and count-rate refit, with its failure and support evidence.

    Made by ``FixedThresholdRainfallParent.resample`` and its bootstraps.

    Parameters
    ----------
    parent : FixedThresholdRainfallParent
        The prepared parent.
    magnitudes : sequence of float
        The fitted scalar observations (generated marks for a parametric world).
    sampled_years, multiplicities : sequence of int
        The selected year labels and their multiset (empty for a parametric or uncreated world).
    uncreated_reason : str, optional
        The reason a requested row generated no world.
    """

    __slots__ = ("_parent", "_magnitudes", "_sampled_years", "_multiplicities", "_n", "_storm_count", "_domain",
                 "_effective", "_scale", "_shape", "_endpoint", "_valid", "_available", "_distribution", "_status",
                 "_warnings", "_fingerprint")

    def __init__(self, parent: FixedThresholdRainfallParent, magnitudes: Sequence[float], sampled_years: Sequence[int],
                 multiplicities: Sequence[int], uncreated_reason: str | None = None) -> None:
        self._parent = parent
        self._magnitudes = [float(x) for x in magnitudes]
        self._sampled_years = [int(x) for x in sampled_years]
        self._multiplicities = [int(x) for x in multiplicities]
        self._n = parent.observation_year_count
        self._storm_count = len(self._magnitudes) if uncreated_reason is None else -1
        self._domain = DOTNET_NAN if self._storm_count < 0 else self._storm_count / float(self._n)
        self._effective = self._domain * parent.hit_probability
        self._scale = self._shape = self._endpoint = DOTNET_NAN
        self._valid = False
        self._available = False
        self._distribution: GeneralizedPareto | None = None
        warnings: list[str] = []
        threshold = parent.threshold
        values = self._magnitudes
        if uncreated_reason is not None:
            status = uncreated_reason
        elif len(values) < 4:
            status = "fewer-than-four-original-storms;parent-failure-law-unavailable"
        elif any(not math.isfinite(x) or x < threshold for x in values):
            status = "nonfinite-or-below-threshold-generated-mark"
        else:
            moments = linear_moments([x - threshold for x in values])
            l1, l2 = float(moments[0]), float(moments[1])
            kappa = _ieee_divide(l1, l2) - 2
            self._scale = l1 * (1 + kappa)
            self._shape = -kappa
            self._endpoint = threshold - _ieee_divide(self._scale, self._shape) if self._shape < 0 else math.inf
            self._valid = (math.isfinite(l1) and l1 > 0 and math.isfinite(l2) and l2 > 0 and math.isfinite(self._scale)
                           and self._scale > 0 and math.isfinite(self._shape) and not math.isnan(self._endpoint)
                           and self._endpoint > threshold and (self._shape >= 0 or math.isfinite(self._endpoint)))
            if not self._valid:
                status = "invalid-two-linear-moment-parent"
            else:
                self._distribution = GeneralizedPareto(threshold, self._scale, -self._shape)
                if any(x == threshold for x in values):
                    warnings.append("numerical-generated-mark-at-fixed-threshold;count-retained")
                if any(x > self._endpoint for x in values):
                    warnings.append("two-linear-moment-upper-endpoint-excludes-observed-magnitude;raw-fit-preserved")
                    status = "observed-support-failure"
                else:
                    self._available = True
                    status = "conditional-two-linear-moment-refit-available-unqualified"
        self._status = status
        self._warnings = tuple(warnings)

        def write(w: BinaryHash) -> None:
            w.string(parent.fingerprint).string("known-location-two-linear-moments;coupled-count-rate;"
                                                "retained-support-failures")
            w.int32(self._n).int32(self._storm_count).string(status).int32(len(values))
            for x in values:
                w.double(0.0 if x == 0 else x)
            w.int32(len(self._multiplicities))
            for m in self._multiplicities:
                w.int32(m)
        self._fingerprint = binary_hash(write)

    @classmethod
    def uncreated(cls, parent: FixedThresholdRainfallParent, reason: str) -> RainfallParentRefit:
        """Keep a refused requested row without inventing an observation world or an event count.

        Parameters
        ----------
        parent : FixedThresholdRainfallParent
            The prepared parent.
        reason : str
            The refusal.

        Returns
        -------
        RainfallParentRefit
            The uncreated row (storm count -1, NaN rates).
        """
        return cls(parent, [], [], [], reason)

    # -- properties ----------------------------------------------------------------------------------

    @property
    def parent(self) -> FixedThresholdRainfallParent:
        """Return the full scalar, observation, threshold and thinning provenance."""
        return self._parent

    @property
    def observation_year_count(self) -> int:
        """Return the actual n complete observed years."""
        return self._n

    @property
    def storm_count(self) -> int:
        """Return the actual retained N, or -1 when no world was generated."""
        return self._storm_count

    @property
    def domain_arrival_rate(self) -> float:
        """Return N / n from the magnitudes that fit the parent; NaN for an uncreated world."""
        return self._domain

    @property
    def effective_arrival_rate(self) -> float:
        """Return the fixed hit probability times N / n (thinning applied once)."""
        return self._effective

    @property
    def threshold(self) -> float:
        """Return the known fixed threshold."""
        return self._parent.threshold

    @property
    def scale(self) -> float:
        """Return the raw two-L-moment GPD scale (unsupported fits kept for diagnosis)."""
        return self._scale

    @property
    def shape(self) -> float:
        """Return the hydrologic shape xi (the negative of Numerics' kappa)."""
        return self._shape

    @property
    def upper_endpoint(self) -> float:
        """Return the raw bounded endpoint, or positive infinity for an unbounded valid parent."""
        return self._endpoint

    @property
    def has_valid_parameters(self) -> bool:
        """Return whether the raw parameters form a representable GPD law."""
        return self._valid

    @property
    def is_available(self) -> bool:
        """Return the inferential applicability, which also requires observed-support validity."""
        return self._available

    @property
    def status(self) -> str:
        """Return the low-count, invalid-parent, observed-support or conditional success status."""
        return self._status

    @property
    def warnings(self) -> tuple[str, ...]:
        """Return the kept numerical-endpoint and observed-support warnings."""
        return self._warnings

    @property
    def fingerprint(self) -> str:
        """Return the scientific, source, sample and fit-rule identity (the draw order is kept separately)."""
        return self._fingerprint

    @property
    def qualification_status(self) -> str:
        """Return the conditional scope."""
        return self._parent.qualification_status

    @property
    def has_original_pattern_identity(self) -> bool:
        """Return whether this world carries an actual original-year selection, and so original patterns."""
        return len(self._multiplicities) == self._n

    def copy_fit_row(self) -> np.ndarray:
        """Return ``(N, n, domain rate, effective rate, threshold, scale, hydrologic shape, endpoint)``.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array([DOTNET_NAN if self._storm_count < 0 else float(self._storm_count), float(self._n),
                         self._domain, self._effective, self.threshold, self._scale, self._shape, self._endpoint],
                        dtype=np.float64)

    def copy_sampled_years(self) -> np.ndarray:
        """Return the actual selected year labels, empty for a parametric or uncreated world (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self._sampled_years, dtype=np.int32)

    def copy_year_multiplicities(self) -> np.ndarray:
        """Return the original-year multiplicities, empty for a parametric or uncreated world (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self._multiplicities, dtype=np.int32)

    def copy_magnitudes(self) -> np.ndarray:
        """Return the actual fitted scalar observations, every generated endpoint and failure included.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array(self._magnitudes, dtype=np.float64)

    def copy_original_storm_multiplicities(self) -> np.ndarray:
        """Return the counts per original catalog storm, zero for original marks at or below the threshold.

        Returns
        -------
        numpy.ndarray
            Counts aligned with the unchanged catalog, summing to the refit's storm count (int32).

        Raises
        ------
        NotImplementedError
            For a parametric or uncreated world (no original pattern identity).
        RuntimeError
            When the mapped counts differ from the fitted scalar count.
        """
        if not self.has_original_pattern_identity:
            raise NotImplementedError("This world has no original-year pattern identity; generated parametric marks "
                                      "cannot be assigned original catalog patterns.")
        counts = self._parent.original_storm_multiplicities(self._multiplicities)
        if sum(counts) != self._storm_count:
            raise RuntimeError("Original pattern counts differ from the fitted scalar count; no mapping was fabricated.")
        return np.array(counts, dtype=np.int32)

    # -- same-record pattern binding -----------------------------------------------------------------

    def bind_same_record_patterns(self, depth_table: object, critical_duration_hours: float, depth_units: str,
                                  basin_magnitude_evidence: str, band_probability_ends: object,
                                  proposal_probabilities: object = None, minimum_pattern_depth: float = 0.0) -> object:
        """Bind a supported fixed-basin refit and its exact original-record pattern multiset to a depth table.

        Parameters
        ----------
        depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
            The unchanged critical-duration table of this exact original catalog object.
        critical_duration_hours : float
            The explicit duration of the fitted basin-average scalars and the table.
        depth_units : str
            The scalar and table units, equal to the fitted source units.
        basin_magnitude_evidence : str
            Evidence declaring the original scalar metric to be this fixed basin's depth at that duration.
        band_probability_ends : array_like
            The sampler's strictly increasing nominal probability ends, through one.
        proposal_probabilities : array_like, optional
            Optional IID band proposal probabilities.
        minimum_pattern_depth : float, optional
            The sampler's positive-pattern eligibility threshold (it never thins the fitted rate).

        Returns
        -------
        stochastics.sampling.events.SstEventSampler
            The sampler sharing the table and the selected original pattern multiset.

        Raises
        ------
        NotImplementedError
            For domain hit thinning, generated worlds or a declared catalog rate.
        RuntimeError
            For an unsupported source or refit or a resolved rate that differs from N / n.
        ValueError
            For another catalog, duration or units.
        """
        from stochastics.sampling.events import SstEventSampler
        from stochastics.sampling.parent import RainfallParentDefinition
        require_not_none(depth_table, "depth_table")
        require_text(depth_units, "depth_units")
        require_text(basin_magnitude_evidence, "basin_magnitude_evidence")
        self._require_pattern_binding_scope()
        if depth_table.catalog is not self._parent.catalog:
            raise argument_error("Same-record patterns require this exact original catalog and unchanged physical "
                                 "table; a replacement catalog is not inferred.", "depth_table")
        hours = float(critical_duration_hours)
        if (not math.isfinite(hours) or hours <= 0 or depth_table.critical_duration_hours is None
                or depth_table.critical_duration_hours != hours or depth_units != self._parent.depth_units):
            raise argument_error("Fitted scalar units and declared positive critical duration must match the supplied "
                                 "table exactly.", "depth_table")
        definition = RainfallParentDefinition.pot_gpd(self.threshold, self._scale, self._shape, self._domain, hours,
                                                      depth_units)
        sampler = SstEventSampler(depth_table, depth_units, band_probability_ends, definition, proposal_probabilities,
                                  self.copy_original_storm_multiplicities().tolist(), minimum_pattern_depth)
        self._validate_bound_sampler(sampler)
        return sampler

    def pattern_binding_fingerprint(self, sampler: object, basin_magnitude_evidence: str) -> str:
        """Link a verified sampler's physical and selection identity to this refit and the fixed-basin evidence.

        Parameters
        ----------
        sampler : stochastics.sampling.events.SstEventSampler
            The sampler with this exact original catalog, fitted law and pattern multiplicities.
        basin_magnitude_evidence : str
            The declared fixed-basin scalar metric evidence kept with the product.

        Returns
        -------
        str
            The SHA-256 of the source assumptions, refit, table, sampler rules and mapping evidence.
        """
        require_not_none(sampler, "sampler")
        require_text(basin_magnitude_evidence, "basin_magnitude_evidence")
        self._require_pattern_binding_scope()
        self._validate_bound_sampler(sampler)
        return binary_hash(lambda w: w.string("sst-same-original-record-basin-pattern-binding-v1")
                           .string(self._fingerprint).string(sampler.context_fingerprint)
                           .string(basin_magnitude_evidence))

    def _require_pattern_binding_scope(self) -> None:
        """Require original patterns, a supported law and count-rate provenance (no inferred domain-to-basin map)."""
        if not self.has_original_pattern_identity:
            raise NotImplementedError("Generated or uncreated worlds have no same-record original pattern identity.")
        if self._parent.hit_probability != 1:
            raise NotImplementedError("Nonunit hit probability describes domain marks; an explicit domain-to-basin "
                                      "magnitude mapping is unavailable and is never inferred.")
        if self._parent.catalog.arrival_rate_source != "record_count":
            raise NotImplementedError("Same-record parent/pattern binding requires original RecordCount rate "
                                      "provenance; a declared catalog rate is not replaced.")
        if (not self._parent.source_fit.is_available or not self._available or not math.isfinite(self._domain)
                or self._domain <= 0):
            raise RuntimeError("The source and same-record refit must be available with a positive supported count "
                               "rate before pattern binding.")

    def _validate_bound_sampler(self, sampler: object) -> None:
        """Check the source, multiset, metric and parent identity and the rate the sampler resolved."""
        resolved = sampler.parent
        table = sampler.depth_table
        if (table.catalog is not self._parent.catalog or sampler.depth_units != self._parent.depth_units
                or table.critical_duration_hours is None or resolved is None
                or resolved.definition.interpretation != "pot_gpd"
                or resolved.definition.critical_duration_hours != table.critical_duration_hours
                or resolved.threshold != self.threshold or resolved.scale != self._scale
                or resolved.shape != self._shape
                or list(sampler.storm_multiplicities) != self.copy_original_storm_multiplicities().tolist()):
            raise argument_error("Sampler source, fitted law, physical metric or original pattern multiset does not "
                                 "match this coupled refit.", "sampler")
        if (not math.isfinite(sampler.arrival_rate) or abs(sampler.arrival_rate / self._domain - 1) > 1e-12
                or not math.isfinite(resolved.arrival_rate) or abs(resolved.arrival_rate / self._domain - 1) > 1e-12):
            raise RuntimeError("Original exposure-weighted pattern rate differs from this refit's N/n; no replacement "
                               "rate was applied.")

    # -- annual laws ---------------------------------------------------------------------------------

    def annual_cdf(self, depth: float) -> float:
        """Return the usable Poisson annual CDF; unavailable refits return NaN.

        Parameters
        ----------
        depth : float
            The depth (NaN refused).

        Returns
        -------
        float
            The annual CDF.
        """
        if self._available:
            return self.raw_annual_cdf(depth)
        if math.isnan(float(depth)):
            raise out_of_range("depth")
        return DOTNET_NAN

    def annual_quantile(self, aep: float) -> float:
        """Return the usable exact marked-Poisson annual quantile; unavailable refits return NaN.

        Parameters
        ----------
        aep : float
            Annual exceedance probability in [0, 1].

        Returns
        -------
        float
            The annual quantile.
        """
        _validate_aep(aep)
        return self.raw_annual_quantile(aep) if self._available else DOTNET_NAN

    def raw_annual_cdf(self, depth: float) -> float:
        """Return the raw parameter law's annual CDF for diagnostics, despite an observed-support refusal.

        At zero count the diagnostic law has annual maximum zero; the empty-year atom is flat from zero to the
        threshold.

        Parameters
        ----------
        depth : float
            The depth (NaN refused).

        Returns
        -------
        float
            ``exp(-lambda_eff S(depth))``, one at zero count, zero below zero.
        """
        value = float(depth)
        if math.isnan(value):
            raise out_of_range("depth")
        if self._storm_count < 0:
            return DOTNET_NAN
        if value < 0:
            return 0.0
        if self._storm_count == 0 or self._effective == 0:
            return 1.0
        if not self._valid:
            return DOTNET_NAN
        return math.exp(-self._effective * float(self._distribution.ccdf(value)))

    def raw_annual_quantile(self, aep: float) -> float:
        """Invert the raw marked-Poisson law on zero plus threshold-exceedance support (no GEV below threshold).

        Parameters
        ----------
        aep : float
            Annual exceedance probability in [0, 1].

        Returns
        -------
        float
            Zero, the threshold-exceedance quantile, or the upper endpoint at zero AEP.
        """
        value = _validate_aep(aep)
        if self._storm_count < 0:
            return DOTNET_NAN
        if self._storm_count == 0 or self._effective == 0:
            return 0.0
        if not self._valid:
            return DOTNET_NAN
        if value >= max_estimable_annual_aep(self._effective):
            return 0.0
        if value == 0:
            return self._endpoint
        survival = per_storm_exceedance_probability(self._effective, value)
        log = math.inf if survival == 0 else -math.log(survival)  # Math.Log(0) is -inf where math.log raises
        if self._shape == 0:
            return self.threshold + self._scale * log
        return self.threshold + self._scale * (expm1(self._shape * log) / self._shape)

    def copy_annual_cdfs(self, depths: object, raw_diagnostics: bool = False) -> np.ndarray:
        """Return the annual CDF values in caller order (the raw diagnostic laws only when requested).

        Parameters
        ----------
        depths : array_like
            The depths.
        raw_diagnostics : bool, optional
            Read the raw parameter law.

        Returns
        -------
        numpy.ndarray
            The CDF values.
        """
        values = _validate_depths(depths)
        method = self.raw_annual_cdf if raw_diagnostics else self.annual_cdf
        return np.array([method(x) for x in values], dtype=np.float64)

    def copy_annual_quantiles(self, aeps: object, raw_diagnostics: bool = False) -> np.ndarray:
        """Return the annual depth quantiles in caller order, zero and nonfinite diagnostic values kept.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities.
        raw_diagnostics : bool, optional
            Read the raw parameter law.

        Returns
        -------
        numpy.ndarray
            The quantiles.
        """
        values = _validate_aeps(aeps)
        method = self.raw_annual_quantile if raw_diagnostics else self.annual_quantile
        return np.array([method(x) for x in values], dtype=np.float64)

    def copy_gev_parameters(self) -> np.ndarray:
        """Return the raw mapped GEV ``(location, scale, hydrologic shape)``, valid at and above the threshold.

        Returns
        -------
        numpy.ndarray
            Three NaNs without valid parameters or a positive effective rate.
        """
        if not self._valid or not self._effective > 0:
            return np.array([DOTNET_NAN, DOTNET_NAN, DOTNET_NAN])
        return np.array(gev_from_poisson_gpd(self._effective, self.threshold, self._scale, self._shape),
                        dtype=np.float64)


def _validate_alpha(alpha: object) -> float:
    """Reject noncoverage probabilities whose two percentile levels are not representable interior values."""
    value = float(alpha)
    if not math.isfinite(value) or value <= 0 or value >= 1 or value / 2 == 0 or 1 - value / 2 == 1:
        raise out_of_range("alpha")
    return value


class RainfallParentBootstrapResult:
    """The coupled or source-matched parametric worlds with unfiltered fitted-parent and rate evidence.

    The expected annual CDFs average each world's complete conditional Poisson law; unresolved fit failures
    stay in the denominator and make the aggregates unavailable. The percentile limits are a numerical
    comparator only, without coverage qualification or effective-year interpretation.

    Parameters
    ----------
    parent : FixedThresholdRainfallParent
        The prepared parent.
    method : str
        ``coupled-complete-year`` or ``poisson-gpd-parametric``.
    count, seed : int
        The requested world count and the seed.
    fits : sequence of RainfallParentRefit
        Every requested row.
    """

    __slots__ = ("_parent", "_method", "_count", "_seed", "_fits", "_available", "_status", "_fingerprint")

    def __init__(self, parent: FixedThresholdRainfallParent, method: str, count: int, seed: int,
                 fits: Sequence[RainfallParentRefit]) -> None:
        self._parent, self._method, self._count, self._seed = parent, method, count, seed
        self._fits = tuple(fits)
        self._available = parent.source_fit.is_available and all(f.is_available for f in self._fits)
        if self._available:
            self._status = "conditional-parent-ensemble-available-unqualified"
        else:
            prefix = "" if parent.source_fit.is_available else f"source-fit-unavailable:{parent.source_fit.status};"
            self._status = prefix + "failed-required-refits:" + str(sum(1 for f in self._fits if not f.is_available))

        def write(w: BinaryHash) -> None:
            w.string(parent.fingerprint).string(method).int32(count).int32(seed)
            w.string("all-required-rows;no-filtering;mean-conditional-annual-cdf;type7-percentiles")
            for fit in self._fits:
                w.string(fit.fingerprint)
        self._fingerprint = binary_hash(write)

    @property
    def parent(self) -> FixedThresholdRainfallParent:
        """Return the complete scalar, source, observation, threshold and thinning provenance."""
        return self._parent

    @property
    def method(self) -> str:
        """Return ``coupled-complete-year`` or ``poisson-gpd-parametric``."""
        return self._method

    @property
    def replicate_count(self) -> int:
        """Return every requested world count, failed or uncreated worlds included."""
        return self._count

    @property
    def seed(self) -> int:
        """Return the selection or count-and-mark seed."""
        return self._seed

    @property
    def refits(self) -> tuple[RainfallParentRefit, ...]:
        """Return every requested refit, none deleted."""
        return self._fits

    @property
    def is_available(self) -> bool:
        """Return the aggregate eligibility: the source and every generated fit available."""
        return self._available

    @property
    def status(self) -> str:
        """Return the conditional success or the complete failed-row and source reasons."""
        return self._status

    @property
    def qualification_status(self) -> str:
        """Return the conditional unqualified scope."""
        return self._parent.qualification_status

    @property
    def fingerprint(self) -> str:
        """Return the source, generation, seed, realization and aggregation-rule identity."""
        return self._fingerprint

    def copy_fit_rows(self) -> np.ndarray:
        """Return the B by eight ``(N, n, domain rate, effective rate, threshold, scale, shape, endpoint)`` rows.

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array([fit.copy_fit_row() for fit in self._fits], dtype=np.float64).reshape(self._count, 8)

    def copy_fit_availability(self) -> np.ndarray:
        """Return the B fit eligibility flags as zero or one (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        return np.array([1 if fit.is_available else 0 for fit in self._fits], dtype=np.int32)

    def copy_sampled_year_rows(self) -> np.ndarray:
        """Return the sampled year labels of every world, concatenated (B by n for coupled worlds; int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        parts = [fit.copy_sampled_years() for fit in self._fits]
        return np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, dtype=np.int32)

    def copy_year_multiplicity_rows(self) -> np.ndarray:
        """Return the original-year multiplicities of every world, concatenated (int32).

        Returns
        -------
        numpy.ndarray
            A new array; changing it leaves this object unchanged.
        """
        parts = [fit.copy_year_multiplicities() for fit in self._fits]
        return np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, dtype=np.int32)

    def copy_original_storm_multiplicity_rows(self) -> np.ndarray:
        """Return the B by original-storm counts of the coupled worlds (int32).

        Returns
        -------
        numpy.ndarray
            The counts of every world, concatenated.

        Raises
        ------
        NotImplementedError
            When a generated or uncreated world has no original pattern identity.
        """
        if any(not fit.has_original_pattern_identity for fit in self._fits):
            raise NotImplementedError("This ensemble has generated or uncreated worlds without original catalog "
                                      "pattern identity.")
        parts = [fit.copy_original_storm_multiplicities() for fit in self._fits]
        return np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, dtype=np.int32)

    def copy_annual_cdf_rows(self, depths: object) -> np.ndarray:
        """Return the B by Q raw diagnostic conditional annual CDFs, NaNs kept for unidentified laws.

        Parameters
        ----------
        depths : array_like
            The depths (NaN refused).

        Returns
        -------
        numpy.ndarray
            ``(B, Q)``.
        """
        values = _validate_depths(depths)
        return np.array([fit.copy_annual_cdfs(values, True) for fit in self._fits],
                        dtype=np.float64).reshape(self._count, len(values))

    def copy_annual_quantile_rows(self, aeps: object) -> np.ndarray:
        """Return the B by Q raw diagnostic annual depth quantiles, zeros, endpoints and NaNs kept.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities in [0, 1].

        Returns
        -------
        numpy.ndarray
            ``(B, Q)``.
        """
        values = _validate_aeps(aeps)
        return np.array([fit.copy_annual_quantiles(values, True) for fit in self._fits],
                        dtype=np.float64).reshape(self._count, len(values))

    def mean_annual_cdf(self, depths: object) -> np.ndarray:
        """Average every available conditional annual CDF; all NaNs when any required fit failed.

        Parameters
        ----------
        depths : array_like
            The depths.

        Returns
        -------
        numpy.ndarray
            The compensated means.
        """
        values = _validate_depths(depths)
        means = np.full(len(values), DOTNET_NAN, dtype=np.float64)
        if not self._available:
            return means
        for q, depth in enumerate(values):
            total, correction, finite = 0.0, 0.0, True
            for fit in self._fits:
                value = fit.annual_cdf(depth)
                if not math.isfinite(value):
                    finite = False
                    break
                total, correction = add_compensated(total, correction, value / self._count)
            if finite:
                means[q] = total
        return means

    def mean_annual_cdf_status(self, depths: object) -> str:
        """Report the mean-law availability without reading the expected CDF as a plug-in curve.

        Parameters
        ----------
        depths : array_like
            The depths.

        Returns
        -------
        str
            The status.
        """
        means = self.mean_annual_cdf(depths)
        if not self._available:
            return self._status
        return "conditional-mean-annual-cdf-unqualified" if bool(np.all(np.isfinite(means))) else \
            "nonfinite-required-annual-cdf"

    def annual_quantile_intervals(self, aeps: object, alpha: float = 0.05) -> np.ndarray:
        """Return Q by two ordinary type-7 percentile limits, every required refit in the denominator.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities.
        alpha : float, optional
            Two-sided noncoverage probability.

        Returns
        -------
        numpy.ndarray
            ``(Q, 2)`` limits; NaN rows when unavailable.
        """
        values = _validate_aeps(aeps)
        a = _validate_alpha(alpha)
        rows = np.full((len(values), 2), DOTNET_NAN, dtype=np.float64)
        if not self._available:
            return rows
        for q, aep in enumerate(values):
            quantiles = [fit.annual_quantile(aep) for fit in self._fits]
            if any(not math.isfinite(x) for x in quantiles):
                continue
            rows[q, 0] = float(percentile(quantiles, a / 2))
            rows[q, 1] = float(percentile(quantiles, 1 - a / 2))
        return rows

    def annual_quantile_interval_statuses(self, aeps: object, alpha: float = 0.05) -> tuple[str, ...]:
        """Report the failure or unqualified percentile-comparator status at every annual AEP.

        Parameters
        ----------
        aeps : array_like
            Annual exceedance probabilities.
        alpha : float, optional
            Two-sided noncoverage probability.

        Returns
        -------
        tuple of str
            One status per AEP.
        """
        rows = self.annual_quantile_intervals(aeps, alpha)
        statuses = []
        for row in rows.tolist():
            if not self._available:
                statuses.append(self._status)
            elif math.isfinite(row[0]) and math.isfinite(row[1]):
                statuses.append("conditional-percentile-comparator-unqualified")
            else:
                statuses.append("nonfinite-required-annual-quantile")
        return tuple(statuses)

