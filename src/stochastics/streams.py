"""The stream registry: every named random stream, machine-readable.

This module is a copy of the stream registry of the reference requirement *identity and seeding* §8.1
(``docs/requirements/identity-and-seeding.md``). The requirement stays normative: where the two disagree the
requirement wins, and a stream added there is added here in the same change. A row names either a stream passed to
``derive_seed`` or a PCG64 stream of ``stochastics.random.generator`` (a package-only stream; its layout says so). Each row is a
``StreamSpec``: a name pattern, the registry table it belongs to, its owner, consumer, layout and the condition
under which it is drawn. ``resolve(name)`` returns the row a concrete stream name matches.

Placeholders in the patterns: ``{token}`` is an element content token ``{sha256hex64}#{occurrence}``,
``{item}`` a reservoir item token, ``{consumer}`` an epistemic consumer name, ``<role>`` a chain role and
``{name}#{high}`` a name folded with a 64-bit seed's high part (``stochastics.random.cc_stream_name``), ``{index}``
a non-negative integer (a world, resample or simulation index), ``{mode}`` a failure-mode label and ``{segment}`` a
levee-segment label.

Every name has one meaning, so a recipe can never read a slot as a stream. ``StartingPool:{token}.Uncertainty``
is only the serial row-pick stream of a curve-ensemble pool source (§8.1), never a slot name. The declared slots of
a pool source are reserved slot names, never streams: ``StartingPool:{token}.Percentile`` (kind ``percentile``) for
an uncertain-curve source, whose values come from the ``Epistemic`` design, and ``StartingPool:{token}.Row`` (kind
``row``) for a curve-ensemble source, whose rows are drawn from the row-pick stream. A recipe that declares a
percentile or row slot under the name of a derived stream is refused (``stochastics.recipe`` code
``slot-stream-collision``), and the knowledge sources refuse a pool source configured both as a curve ensemble and
as an uncertain curve.

The storm-transposition IID, annual-maximum and parent-strata generators derive their uniforms from the
``IndependentEvents:*``, ``AnnualMaxima:*`` and ``ParentEvents:*`` streams, and the Poisson event counts of the IID
synthetic years from ``IndependentEvents:YearCounts`` and ``ParentEvents:YearCounts``. ``PoissonYears.Assign`` and
``EventDate.Year`` (the synthetic years laid over an existing IID recipe and their shared record water year) and
``ArrivalYears.Activity`` and ``ArrivalYears.Slots`` (the non-Poisson arrival years) are normative forcing rows, and so
are the two ``ParametricYears:*`` streams of ``stochastics.recipe.sst.generate_sst_poisson_years``' empirical rule,
``stochastics.recipe.study.regional-z`` (the regional parent's Z simulations), ``SeasonalWholeYears.Counts`` (the
seasonal whole-year layout), ``EventDate.Day`` (the day within the month of a rainfall-frequency event) and
``WaterYearCells.Layout`` (the allocation of ordered magnitude slices to water years).
``PROPOSED_STREAMS`` holds the streams that have no §8.1 row yet (none at present); ``resolve`` matches them only
when ``include_proposed=True``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "PROPOSED_STREAMS",
    "REGISTRY",
    "STREAM_STATUSES",
    "STREAM_TABLES",
    "StreamSpec",
    "is_knowledge_stream",
    "pool_percentile_slot",
    "pool_row_slot",
    "pool_row_stream",
    "resolve",
]

STREAM_TABLES = ("forcing", "knowledge", "model", "diagnostic", "reserved")
"""The §8.1 tables: forcing and sampling, knowledge uncertainty, model-held, model diagnostics, reserved."""

STREAM_STATUSES = ("normative", "proposed")
"""``normative`` rows copy §8.1; ``proposed`` rows have no §8.1 row yet."""

_TOKEN = r"[0-9a-f]{64}#[0-9]+"
_PLACEHOLDERS = {"{token}": _TOKEN, "{item}": _TOKEN, "{consumer}": r".+", "<role>": r"[^.]+", "{name}": r".+",
                 "{high}": r"[0-9]+", "{index}": r"[0-9]+", "{mode}": r".+", "{segment}": r".+"}


def _compile(pattern: str) -> re.Pattern[str]:
    """Return the full-match regular expression of a name pattern."""
    parts = re.split(r"(\{token\}|\{item\}|\{consumer\}|<role>|\{name\}|\{high\}|\{index\}|\{mode\}|\{segment\})",
                     pattern)
    return re.compile("".join(_PLACEHOLDERS.get(part, re.escape(part)) for part in parts) + r"\Z")


@dataclass(frozen=True)
class StreamSpec:
    """One registry row.

    Parameters
    ----------
    pattern : str
        The stream name, with placeholders.
    table : str
        One of ``STREAM_TABLES``.
    owner : str
        Who derives the stream (``forcing``, ``knowledge``, ``model slot``, ``model``, ``reserved``).
    consumer : str
        What reads the draws.
    layout : str
        How the draws are laid out (``SP``, ``FU``, ``serial``, ...).
    drawn_when : str
        When the stream is drawn.
    status : str, default "normative"
        One of ``STREAM_STATUSES``.
    """

    pattern: str
    table: str
    owner: str
    consumer: str
    layout: str
    drawn_when: str
    status: str = "normative"
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Check the enumerations and compile the pattern."""
        if self.table not in STREAM_TABLES:
            raise ValueError(f"table must be one of {STREAM_TABLES}; got {self.table!r}.")
        if self.status not in STREAM_STATUSES:
            raise ValueError(f"status must be one of {STREAM_STATUSES}; got {self.status!r}.")
        object.__setattr__(self, "_regex", _compile(self.pattern))

    def matches(self, name: str) -> bool:
        """Return whether a concrete stream name matches the pattern.

        Parameters
        ----------
        name : str
            The stream name.

        Returns
        -------
        bool
            True on a full match.
        """
        return bool(self._regex.match(name))


def _rows(table: str, owner: str, rows: list[tuple[str, str, str, str]]) -> list[StreamSpec]:
    """Build rows of one table and owner."""
    return [StreamSpec(pattern, table, owner, consumer, layout, when) for pattern, consumer, layout, when in rows]


_FORCING = _rows("forcing", "forcing", [
    ("Magnitude", "MagnitudeStratification bin draw, Modes 1 and 2", "SP bin-major / FU", "volume and rainfall recipes"),
    ("Seasonality", "FloodSeasonality.SampleMonth", "SP / FU", "volume and rainfall recipes"),
    ("Patterns", "pattern-set SampleIndex", "SP / FU", "volume and rainfall recipes"),
    ("Storms", "transposition design SampleStorm; parametric pattern uniforms; analyzer per-storm read",
     "SP / FU; analyzer serial", "always for SST"),
    ("Placements", "design SamplePlacement", "SP / FU; analyzer serial", "always for SST"),
    ("Multipliers", "design SampleMultiplier; parametric magnitude uniforms", "SP / FU",
     "the design declares UsesMultipliers"),
    ("AnnualHitCounts", "analyzer synthetic-year annual-maximum read", "serial", "annual-maximum read"),
    ("AnnualStorms", "analyzer synthetic-year annual-maximum read", "serial", "annual-maximum read"),
    ("AnnualPlacements", "analyzer synthetic-year annual-maximum read", "serial", "annual-maximum read"),
    ("CalibrationStorms", "ArrivalRateCalibrator hit simulation", "serial", "calibration"),
    ("CalibrationPlacements", "ArrivalRateCalibrator hit simulation", "serial", "calibration"),
    ("CalibrationVerificationHitCounts", "calibration verification years", "serial", "a critical duration is set"),
    ("CalibrationVerificationStorms", "calibration verification years", "serial", "a critical duration is set"),
    ("CalibrationVerificationPlacements", "calibration verification years", "serial", "a critical duration is set"),
    ("CalibrationVerification", "re-master of the analyzer clone", "one derived seed", "no critical duration"),
    ("Secondary:{token}.Conditional", "copula conditional draw", "SP / FU", "CopulaLinked secondaries"),
    ("Secondary:{token}.Patterns", "secondary pattern pick", "SP / FU", "CopulaLinked secondaries"),
    ("Chain:<role>", "the date-index chain", "serial", "chain use; package-only"),
    ("Chain:<role>.Variant", "the chain's record variants", "serial", "chain use; package-only"),
    ("Chain:primary", "generate_inflow_record_events (design chain-inflow-events, column chain__primary)",
     "serial: C chain seeds Next(1, int.MaxValue) in chain order; FullUncertainty: R realization seeds, each "
     "seeding its realization's C chain seeds", "once per run, before any chain is drawn"),
    ("Chain:primary.Variant", "generate_inflow_record_events record-uncertainty year-block bootstrap (variant_map)",
     "serial: G variant seeds (realizations, or ku_groups ascending), each seeding its year-block draws",
     "once per run"),
    ("Chain:met", "generate_continuous_met (design chain-continuous, column chain__met)", "as Chain:primary",
     "once per run"),
    ("Chain:met.Variant", "generate_continuous_met record variants", "as Chain:primary.Variant", "once per run"),
    ("Chain:secondary", "add_secondaries default mode, the one shared chain of every seasonal secondary "
     "(column chain__secondary:<token>)", "serial: consumed by routed events in event order; other events get "
     "chain -1", "per routed event, in event order"),
    ("Chain:secondary.Variant", "add_secondaries record variants (variant__<record_id>)",
     "serial: once per realization (FullUncertainty) or per ku_group ascending (Predictive)",
     "per realization or per ku_group"),
    ("IndependentEvents:SeverityBands", "IID event sampler severity-band draw (generate_sst_iid, uniform column 0)",
     "SP table", "Stochastics-derived IID events; package-only"),
    ("IndependentEvents:Storms", "IID event sampler storm draw (generate_sst_iid, uniform column 1)",
     "SP table", "Stochastics-derived IID events; package-only"),
    ("IndependentEvents:Placements", "IID event sampler placement draw (generate_sst_iid, uniform column 2)",
     "SP table", "Stochastics-derived IID events; package-only"),
    ("IndependentEvents:Magnitudes", "IID event sampler magnitude draw (generate_sst_iid, uniform column 3)",
     "SP table", "Stochastics-derived IID events; package-only"),
    ("AnnualMaxima:Probabilities", "annual-maximum sampler annual CDF draw (generate_sst_annual_maxima, column 0; "
     "exact zeros discarded)", "SP table", "Stochastics-derived annual maxima; package-only"),
    ("AnnualMaxima:Storms", "annual-maximum sampler storm draw (generate_sst_annual_maxima, column 1)",
     "SP table", "Stochastics-derived annual maxima; package-only"),
    ("AnnualMaxima:Placements", "annual-maximum sampler placement draw (generate_sst_annual_maxima, column 2)",
     "SP table", "Stochastics-derived annual maxima; package-only"),
    ("ParentEvents:Strata", "parent-strata sampler parent-stratum draw (generate_sst_parent_events, column 0; IID "
     "and annual scopes only)", "SP table", "Stochastics-derived parent-strata events"),
    ("ParentEvents:Magnitudes", "parent-strata sampler magnitude draw (generate_sst_parent_events, column 1)",
     "SP table", "Stochastics-derived parent-strata events"),
    ("ParentEvents:Patterns", "parent-strata sampler conditional pattern and placement draw "
     "(generate_sst_parent_events, column 2)", "SP table", "Stochastics-derived parent-strata events"),
    ("IndependentEvents:YearCounts", "IID event sampler Poisson year counts (generate_sst_iid with years; one "
     "uniform per synthetic year through the Poisson inverse CDF at the operative arrival rate)",
     "SP table", "Stochastics-derived Poisson years; package-only"),
    ("ParentEvents:YearCounts", "parent-strata sampler Poisson year counts (generate_sst_parent_events, iid-event "
     "scope with years)", "SP table", "Stochastics-derived Poisson years"),
    ("postprocess:bootstrap", "year_block_bootstrap year draws (stochastics.postprocess.uncertainty.bootstrap; "
     "master_seed given, no explicit seed)", "serial: one MersenneTwister, replicates x years Next(n) in "
     "replicate-then-year order", "once per bootstrap product; package-only"),
    ("TranspositionDomain:Bootstrap", "bootstrap_l_moments year draws (stochastics.domain.similarity, "
     "compatibility='corrected'; the SLAM-compatible bootstrap draws RandomState(42) instead)",
     "PCG64: generator(split_cc_seed(seed)[0], cc_stream_name(seed, name)).integers(0, years, size=(trials, "
     "years)), trial-major", "once per transposition-domain build; package-only"),
    ("RegionalScreening.Bootstrap", "regional_screening parametric bootstrap (stochastics.frequency.regional): the "
     "simulated site records of each bootstrap realization",
     "serial: one MersenneTwister seeded by derive_seed(master_seed, name) draws R realization seeds "
     "next_integers(1, 2**31 - 1, R); realization b draws its (years, sites) normal scores from RMC.Numerics "
     "MultivariateNormal(0, C).generate_random_values(years, seed_b), C the sites' latent_correlation (correlated) "
     "or the identity; a seed_b whose generator gives a zero uniform gives way to derive_seed(seed_b, name + /again)", "once per regional screening; package-only"),
    ("EventDate.Window", "add_initial_conditions: the resampled date D' of each event within its season window "
     "around the driver date D (the coherent event-date design §2.2); every ic__ and pool__ column is read at D'. "
     "Modes date and season: candidate min(floor(u n), n - 1) of the window's n complete state-record days sorted by "
     "date. Mode seasonal-kernel (the default) reuses the same uniform: the days at circular day-of-year offset k "
     "carry the Epanechnikov cell mass P(k) / n_k, and D' is candidate min(searchsorted(cumsum(p), u sum(p), "
     "right), n - 1). Storm-transposition recipes (D the storm date) and rainfall-frequency recipes with event dates "
     "(D the EventDate.Day date). A rainfall-frequency recipe's record-read temperature reads the same D' "
     "(temperature_date = resampled_date); with_record_temperature draws it on this stream when the recipe has no "
     "initial conditions, min(floor(u n), n - 1) of the n days in the date or season window whose window the "
     "temperature record covers",
     "SP table (one uniform per event); FU: seed vector, one Mersenne Twister per realization drawing its events' "
     "uniforms",
     "every event of a recipe that resamples initial conditions from a state record, or of a rainfall-frequency "
     "recipe that reads a record temperature, in event order, skipped events included; package-only"),
    ("PoissonYears.Assign", "lay_poisson_years: the synthetic year of each event of a single-pass IID recipe, "
     "min(floor(u Y), Y - 1) of Y = max(1, round(N / lambda)) years", "SP table (one uniform per event)",
     "every event of a recipe laid over multinomial Poisson years; package-only"),
    ("EventDate.Year", "add_initial_conditions per_year: the record water year of each synthetic year, "
     "min(floor(u n), n - 1) of the record's n complete water years, ascending",
     "SP table (one uniform per synthetic year)",
     "every synthetic year of a per_year recipe, event-free years included; package-only"),
    ("ArrivalYears.Activity", "lay_years: the Gamma(k, 1) activity of each synthetic year (negative binomial), the "
     "resampled record year with its acceptance draw (empirical) or the class activities of each year given its "
     "record water year (water-year-coupled)",
     "SP table (one uniform per year, per pick block or per year and class)",
     "every synthetic year of a recipe laid over non-Poisson arrival years; package-only"),
    ("ArrivalYears.Slots", "lay_years: the year slot of each event (binomial), or the record-year slot of each event "
     "(empirical), by a partial shuffle", "SP table (one uniform per event)",
     "every event of a recipe laid over binomial or empirical arrival years; package-only"),
    ("BlockYears.Layout", "lay_block_years: the synthetic year of each event among the years whose record water year "
     "(EventDate.Year) is its storm's own, or any year when none is", "PCG64: generator(master_seed, BlockYears.Layout), "
     "water years ascending, choice(slots, n) per water year, integers(0, Y, n) when it has no year", "every event of a recipe laid over block arrival years; package-only"),
    ("Fragility.Capacity:{token}", "add_fragility: the capacity uniform of each synthetic year of a structure "
     "(column u__Fragility:{token}, read through the structure's response-curve inverse), repeated on every event "
     "of the year", "SP table (one open-interval uniform (k + 0.5) 2**-32 per synthetic year, indexed by year_id)",
     "every synthetic year of a recipe with fragility structures (designs independent, segment-pick-one, "
     "segment-downscale); package-only"),
    ("Fragility.Capacity:{token}.{mode}", "add_fragility competing-risks: the capacity uniform of one failure mode "
     "of a structure in each synthetic year (column u__Fragility:{token}.{mode}); the structure's trigger is the "
     "lowest mode capacity", "SP table (one open-interval uniform per synthetic year, indexed by year_id)",
     "every synthetic year of a recipe with competing-risks structures; package-only"),
    ("Fragility.Location:{segment}", "add_fragility segment-pick-one: the breach site of a segment in each synthetic "
     "year (column fragility_location__{segment}), min(floor(u K), K - 1) of the K sites in token order",
     "SP table (one uniform per synthetic year, indexed by year_id)",
     "every synthetic year of a recipe with a segment-pick-one segment; package-only"),
    ("ParametricYears:BelowThresholdCounts", "generate_sst_poisson_years empirical rule: the Poisson count of "
     "catalog events at or below the parent threshold in each synthetic year, RMC.Numerics Poisson(r).inverse_cdf(u) "
     "at their total rate r (the catalog storm rate beyond the parent's)",
     "SP table (one uniform per synthetic year, in year order)",
     "every synthetic year of a Poisson-years recipe under the empirical rule with a positive rate below the "
     "threshold; package-only (a model replays the rows, stratum -1)"),
    ("ParametricYears:BelowThresholdPairs", "generate_sst_poisson_years empirical rule: the depth-table pair of each "
     "catalog event at or below the parent threshold, by its uniform through the pairs' nominal cumulative table "
     "(pairs of positive depth in ascending depth, ties by pair index), unscaled",
     "SP table (one uniform per catalog event, in year order)",
     "every catalog event below the threshold of such a recipe; package-only"),
    ("stochastics.recipe.study.regional-z", "resolve_parent regional: the regions simulated behind Hosking and "
     "Wallis's Z^DIST that choose the regional growth curve's family",
     "serial: one seed derive_seed(sampling.rainfall.seed, name) handed to stochastics.domain.grow.homogeneity."
     "regional_test", "once per study resolving a regional parent without a stated family; package-only"),
    ("SeasonalWholeYears.Counts", "seasonal_whole_year_layout: how many times each storm of a synthetic year's record "
     "water year enters it, Poisson(Y storm_rate) under the target storm law", "PCG64: generator(master_seed, "
     "SeasonalWholeYears.Counts), one poisson call per synthetic year in year order over its storms in ascending index",
     "every synthetic year of a recipe laid over seasonal whole water years; package-only"),
    ("ParameterSet.Event", "stochastics.recipe.parameter_sets.add_parameter_sets: each event's member of a small "
     "ensemble of calibrated parameter sets (transform and loss), applied alike by every holder", "SP table (one "
     "uniform per event, event order) / FU (one generator per realization), as EventDate.Window", "recipes that "
     "draw a parameter set per event; package-only"),
    ("EventDate.Day", "generate_rainfall_frequency(event_dates=True): the day of each event within the month the "
     "Seasonality stream drew, 1 + min(floor(u n), n - 1) of the month's n days on the anchor year (2001 by default, "
     "so no 29 February); the date at 00:00 is the event's driver_date and event_start",
     "SP table (one uniform per event); FU: seed vector, one Mersenne Twister per realization drawing its events' "
     "uniforms; stochastics-plan-v1: the plan's natural-variability assignments",
     "every event of a rainfall-frequency recipe with event dates, in event order, routed or not; package-only"),
    ("WaterYearCells.Layout", "lay_cells: assign ordered probability slices to water years and pseudo-years",
     "PCG64: generator(master_seed, WaterYearCells.Layout), shuffle row indices in ascending stratum order",
     "stratified_in_probability with more than one pseudo-year in total; package-only"),
])

_KNOWLEDGE = _rows("knowledge", "knowledge", [
    ("Epistemic", "LatinHypercube.Random over the percentile consumers", "one design",
     "Latin-hypercube scheme with at least one consumer"),
    ("Epistemic:{consumer}", "one uniform table per percentile consumer", "table of length count",
     "Monte Carlo scheme"),
    ("FrequencyCurve.Uncertainty", "stored-ensemble row resampling of FrequencyCurve", "serial",
     "uncertain curve, count differs from the stored rows"),
    ("ArealReduction.Uncertainty", "ArealReductionSource (percentile-driven; the seed is unused)", "reserved",
     "rainfall driver, point precipitation"),
    ("Seasonality.Uncertainty", "SeasonalitySource (Dirichlet, or the Wilson box)", "serial", "source configured"),
    ("StartingPool:{token}.Uncertainty", "PoolCurveSource row pick (curve ensemble)", "serial",
     "curve ensemble, count differs from the variants"),
    ("Parameters.Uncertainty", "ParameterEnsembleBinding row mapping", "serial", "count differs from the ensemble"),
    ("ReservoirSrf:{token}.Uncertainty", "fragility curve source (percentile-driven; unused seed)", "reserved",
     "per source"),
    ("JunctionRating:{token}.Uncertainty", "junction rating curve source (percentile-driven; unused seed)",
     "reserved", "per source"),
    ("JunctionLoss:{token}.Uncertainty", "junction loss curve source (percentile-driven; unused seed)",
     "reserved", "per source"),
    ("Catalog.Uncertainty", "StormCatalogSource (realization b is the b-th block of draws)",
     "serial, prefix-consistent", "SST catalog uncertainty"),
    ("PoissonRate.Uncertainty", "PoissonRateSource", "serial", "SST rate uncertainty"),
])

_MODEL = [
    StreamSpec("StartingPools", "model", "model slot", "one uniform per event shared by every pool", "SP / FU",
               "PoolCorrelation.Comonotonic and pools exist"),
    StreamSpec("StartingPool:{token}", "model", "model slot", "StartingPoolSampler.Sample(month, u)", "SP / FU",
               "independent pools"),
    StreamSpec("ReservoirUncertainty:{token}", "model", "model slot",
               "ReservoirUncertaintyRealization.Sample(model, days, seed)",
               "SP seed vector; FU per-realization MT at the top of every event", "per uncertain reservoir"),
] + _rows("model", "model", [
    (name, "the reservoir realization's features", "one derivation per event from the ReservoirUncertainty seed",
     "feature enabled")
    for name in ("Evaporation", "Seepage", "GateOperations", "DebrisBlockage", "BreachCapacity", "GateFailures",
                 "Withdrawals")
]) + [StreamSpec("{item}", "model", "model", "per withdrawal, correlation group or ungrouped gate",
                "second-level sub-seed under Withdrawals or GateFailures, one per event per item", "item enabled")]

_DIAGNOSTIC = _rows("diagnostic", "model", [
    ("ForwardUncertainty.Noise", "calibration forward uncertainty", "seed vector", "never in a recipe"),
    ("PosteriorPredictiveCheck.Noise", "calibration posterior predictive check", "seed vector", "never in a recipe"),
])

_PACKAGE_DIAGNOSTIC = _rows("diagnostic", "forcing", [
    ("grow/subsample/{index}", "stochastics.domain.grow.build subsample b of whole water years behind the membership",
     "PCG64: generator(master, grow/subsample/b).choice(years, size, replace=False)", "region build; package-only"),
    ("synthetic-env/storms", "stochastics.domain.grow.synthetic_env storm record of a replicate (centres, lengths, peaks, "
     "months, site noise and width readings)", "PCG64: generator(seed + i, synthetic-env/storms)",
     "synthetic region check; package-only"),
    ("synthetic-env/season", "stochastics.domain.grow.synthetic_env storms moved to another month in a season scenario",
     "PCG64: generator(seed + i, synthetic-env/season)", "synthetic region check; package-only"),
    ("region.homogeneity", "stochastics.domain.grow.homogeneity independent-site simulations (RegionalHomogeneityTest)",
     "derive_seed: one Mersenne Twister seeding simulation m with its m-th integer",
     "homogeneity test; package-only"),
    ("region.homogeneity/{index}", "stochastics.domain.grow.homogeneity correlated simulation m (MultivariateNormal)",
     "derive_seed: one seed per simulation; a seed whose generator gives a zero uniform gives way to the name with /again", "homogeneity test of a correlated region; package-only"),
    ("region.homogeneity/growth/{index}", "stochastics.domain.grow.homogeneity growth_bounds simulation m of a correlated "
     "region (MultivariateNormal, or MultivariateStudentT for a t copula)", "derive_seed: one seed per simulation; a seed whose generator gives a zero uniform gives way to the name with /again",
     "accuracy of a regional growth curve; package-only"),
    ("region.homogeneity/search/{index}", "stochastics.domain.grow.homogeneity nested_null simulation m of a family of "
     "nested regions (MultivariateNormal)", "derive_seed: one seed per simulation; a seed whose generator gives a zero uniform gives way to the name with /again",
     "a region search read against homogeneous worlds; package-only"),
    ("UQPreview:YearBlocks", "stochastics.uncertainty.uq year_block_multiplicities (the legacy routed-response "
     "preview's occupied-year draws)", "PCG64: generator(seed, UQPreview:YearBlocks).integers(0, years, (B, years))",
     "routed-response preview; package-only"),
    ("ArrivalFit:Bootstrap", "stochastics.transposition.arrivals bootstrap_arrival_fits year-block draws",
     "PCG64: generator(seed, ArrivalFit:Bootstrap).integers(0, years, years) per replicate",
     "arrival-model uncertainty; package-only"),
    ("ArrivalFit:IidMarkTest", "stochastics.transposition.arrivals iid_mark_test parametric bootstrap (Gamma "
     "frailties, then Poisson class counts)", "PCG64: generator(seed, ArrivalFit:IidMarkTest)",
     "iid-mark diagnostic; package-only"),
    ("ICDependence.Null", "stochastics.recipe.ic_diagnostics dependence null (record day per storm per "
     "permutation)", "PCG64: generator(seed, ICDependence.Null)", "initial-condition dependence diagnostic; "
     "package-only"),
    ("CellEstimate:PoissonCheck", "stochastics.sampling.cells poisson_product_check (the stratum permutations, "
     "the pseudo-year Poisson counts and each pseudo-year's choice of draws in the unbiased check of the "
     "water-year cell estimator)",
     "PCG64: generator(seed, CellEstimate:PoissonCheck)", "validation check; package-only"),
])
"""Package-only diagnostic streams: drawn by research and screening tools, never by a recipe."""

_RESERVED = _rows("reserved", "reserved", [
    ("Years", "reserved", "-", "not drawn today"),
    ("ReservoirSrf:{token}", "model slot, kind percentile", "-", "not drawn; Epistemic column"),
    ("JunctionRating:{token}", "model slot, kind percentile", "-", "not drawn; Epistemic column"),
    ("JunctionLoss:{token}", "model slot, kind percentile", "-", "not drawn; Epistemic column"),
    ("FrequencyCurve", "model slot, kind percentile (TabularFrequencyCurve, Predictive and FullUncertainty)", "-",
     "not drawn; Epistemic column of the consumer FrequencyCurve (pct__FrequencyCurve)"),
    ("StartingPool:{token}.Percentile", "model slot, kind percentile (UncertainCurve pool source)",
     "-", "not drawn; Epistemic column sorted at StartingPool:{token}"),
    ("StartingPool:{token}.Row", "model slot, kind row (CurveEnsemble pool source)", "-",
     "not drawn; rows from the stream StartingPool:{token}.Uncertainty"),
    ("Parameters", "model slot, kind row", "-", "not drawn"),
    ("{name}#{high}", "a stream name folded with the high part of a signed 64-bit seed (cc_stream_name; the "
     "corrected transposition-domain bootstrap under such a seed); the retired per-event cloud-compute layout drew "
     "recipe streams this way", "-", "never a recipe stream"),
])

_CLOUD_COMPUTE = _rows("diagnostic", "forcing", [
    (f"CloudCompute:{{name}}/{cadence}", f"stochastics.exports.ffrd seeds.json {cadence.lower()} seed of plugin "
     "{name} (a downstream cloud-compute plugin's key)", f"PCG64: generator(master_seed, CloudCompute:{{name}}/"
     f"{cadence}).integers(0, 2**63 - 1, endpoint=True), one per {cadence.lower()} in order",
     "seeds.json for plugins Stochastics does not replace; never a recipe stream; package-only")
    for cadence in ("Event", "Block", "Realization")
])
"""The seeds ``stochastics.exports.ffrd`` writes into ``seeds.json`` (contracts Section 46): package-only rows drawn
for the file, never by a recipe."""

REGISTRY: tuple[StreamSpec, ...] = tuple(_FORCING + _KNOWLEDGE + _MODEL + _DIAGNOSTIC + _PACKAGE_DIAGNOSTIC + _RESERVED
                                         + _CLOUD_COMPUTE)
"""The normative rows, in §8.1 order. The ``{item}`` row is the model's second-level sub-seed name (derived from
a feature sub-seed, not from the master seed)."""

PROPOSED_STREAMS: tuple[StreamSpec, ...] = ()
"""Proposals that have no §8.1 row yet (none at present); ``resolve`` matches them only with ``include_proposed=True``."""


def resolve(name: str, *, include_proposed: bool = False) -> StreamSpec:
    """Return the registry row a concrete stream name matches.

    A literal row wins over a pattern row (``StartingPools`` is not ``StartingPool:{token}``); a bare item token
    matches ``{item}``, and the ``{name}#{high}`` fold matches only when nothing else does.

    Parameters
    ----------
    name : str
        The stream name, for example ``"Storms"`` or ``"StartingPool:" + "0" * 64 + "#1.Uncertainty"``.
    include_proposed : bool, default False
        Also match the proposed rows.

    Returns
    -------
    StreamSpec
        The row.

    Raises
    ------
    KeyError
        If no row matches.

    Examples
    --------
    >>> resolve("Catalog.Uncertainty").table
    'knowledge'
    >>> resolve("StartingPool:" + "a" * 64 + "#2.Uncertainty").consumer
    'PoolCurveSource row pick (curve ensemble)'
    >>> resolve("StartingPool:" + "a" * 64 + "#2.Percentile").table
    'reserved'
    >>> resolve("StartingPool:" + "a" * 64 + "#2.Row").table
    'reserved'
    """
    rows = REGISTRY + (PROPOSED_STREAMS if include_proposed else ())
    literal = [spec for spec in rows if "{" not in spec.pattern and "<" not in spec.pattern and spec.pattern == name]
    if literal:
        return literal[0]
    matched = [spec for spec in rows if spec.matches(name)]
    specific = [spec for spec in matched if spec.pattern not in ("{name}#{high}", "{item}")]
    if not specific:
        specific = [spec for spec in matched if spec.pattern == "{item}"]
    if specific:
        return specific[0]
    if matched:
        return matched[0]
    raise KeyError(f"No registry row matches the stream name {name!r}.")


def is_knowledge_stream(name: str) -> bool:
    """Return whether a stream name is a knowledge-uncertainty stream of the registry.

    A model slot never takes such a name: its draws would come from the seed of the knowledge source.

    Parameters
    ----------
    name : str
        The stream name.

    Returns
    -------
    bool
        True when a row of the ``knowledge`` table matches the name.

    Examples
    --------
    >>> is_knowledge_stream("Seasonality.Uncertainty"), is_knowledge_stream("Epistemic:FrequencyCurve")
    (True, True)
    >>> is_knowledge_stream("Seasonality")
    False
    """
    return any(spec.table == "knowledge" and spec.matches(name) for spec in REGISTRY)


def pool_row_stream(token: str) -> str:
    """Return a curve-ensemble pool source's row-pick stream name, ``StartingPool:{token}.Uncertainty``.

    Parameters
    ----------
    token : str
        The reservoir's content token.

    Returns
    -------
    str
        The stream name.
    """
    return "StartingPool:" + token + ".Uncertainty"


def pool_row_slot(token: str) -> str:
    """Return a curve-ensemble pool source's row slot name, ``StartingPool:{token}.Row``.

    The slot is not a stream: its rows are drawn from the row-pick stream ``pool_row_stream``, whose name it does
    not share.

    Parameters
    ----------
    token : str
        The reservoir's content token.

    Returns
    -------
    str
        The slot name, ``StartingPool:{token}.Row``.
    """
    return "StartingPool:" + token + ".Row"


def pool_percentile_slot(token: str) -> str:
    """Return an uncertain-curve pool source's percentile slot name, ``StartingPool:{token}.Percentile``.

    The slot is not a stream: its values are the ``Epistemic`` design's column of the consumer
    ``StartingPool:{token}``, and its name differs from the curve-ensemble row-pick stream ``pool_row_stream``.

    Parameters
    ----------
    token : str
        The reservoir's content token.

    Returns
    -------
    str
        The slot name, ``StartingPool:{token}.Percentile``. Its epistemic column sorts at the model consumer
        ``StartingPool:{token}`` (``.`` is below every digit, so ``#1 < #10 < #2`` survives the suffix).
    """
    return "StartingPool:" + token + ".Percentile"
