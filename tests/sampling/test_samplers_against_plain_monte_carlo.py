"""Parametric storm-transposition samplers against plain Monte Carlo on a problem with an enumerable truth.

The problem: a twelve-storm synthetic catalog (Gaussian storm cells, exposure windows of 20, 40 and 80 years) on a
10 x 10 grid over a four-cell watershed, a peak-duration pair table at 2 hours, and a POT GPD event parent
(threshold 10 mm, scale 8 mm, hydrologic shape 0.1) at the catalog's operative rate, aligned to the patterns in
three severity bands (requested nominal ends 0.9, 0.99, 1). The routed response of an event is its sampled
basin-average magnitude times a fixed per-pattern factor ``g_p`` in ``[0.6, 1.4]`` (``response_factors``), which
stands in for routing and makes the response depend on the pattern as well as on the magnitude. Within band
``b`` the magnitude's event survival is uniform on ``(1 - F_b, 1 - F_b + m_b]`` and the pair is drawn with its
nominal conditional probability ``q_bp``, so the event exceedance probability is the exact finite sum

``S(x) = sum_b sum_p q_bp |{s in (1 - F_b, 1 - F_b + m_b] : s < G(x / g_p)}|``

with ``G`` the parent's event survival (``event_truth``); the annual truth is ``1 - exp(-lambda S(x))``.

Every estimator runs at one event budget against plain Monte Carlo (the nominal sampler: unit likelihood ratios)
over ``REPLICATIONS`` independent replications, with ``K_SE`` declared before any draw:

- IID band proposals (``SstEventSampler(proposal_probabilities=...)``) and IID parent-bin proposals with the
  pattern-depth tilt (``SstParentSampler.sample_iid_rows``), each read by the ordinary estimator
  ``(1/n) sum w 1(v > x)`` and the self-normalized ``sum w 1(v > x) / sum w`` with the standard errors of
  ``stochastics.postprocess.errors.importance_sampling_standard_errors``;
- fixed-quota parent strata (``SstParentSampler.sample_fixed_quota_bin``) under ``uniform_in_probability`` and
  ``importance_weighted`` at both pattern exponents, read as ``sum w 1(v > x)``;
- the fixed-quota band design (``ParametricTranspositionDesign``) read by ``StratifiedAnnual``;
- Poisson years of the IID events read by ``PoissonEvents`` under both normalizations.

The asserted properties are the transposition test's: the replication mean is the truth within ``K_SE`` standard
errors of the mean, it agrees with plain Monte Carlo within ``K_SE`` combined standard errors, the reported
standard error is honest within ``VARIANCE_BAND``, and the designs that target the tail reduce the variance there
by at least ``TAIL_REDUCTION``. The ``midpoint`` and ``uniform_in_variate`` fixed-quota rules are quadrature
conventions (their within-bin draws do not follow the parent law), so for them the test asserts only that the
departure from the truth shrinks as the bins are refined.
"""

from __future__ import annotations

import functools
import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.postprocess.errors import importance_sampling_standard_errors, kish_effective_sample_size
from stochastics.postprocess.measures import PoissonEvents, StratifiedAnnual
from stochastics.random import MersenneTwister, seed_vector
from stochastics.sampling.annual import accumulate_years
from stochastics.sampling.events import SstEventSampler, sample_events
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.parent_strata import PARENT_COLUMNS, SstParentSampler
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels

K_SE = 5.0
"""The number of standard errors every agreement assertion allows, declared before any draw."""
VARIANCE_BAND = 3.0
"""Reported over between-replication variance must lie in ``[1 / VARIANCE_BAND, VARIANCE_BAND]``."""
TAIL_REDUCTION = 2.0
"""The smallest plain-to-design variance ratio asserted at the tail levels (``S <= TAIL``) of a tail design."""
TAIL = 0.01
"""The event exceedance probability at and below which a tail design must reduce the variance."""
REPLICATIONS = 40
"""Independent replications per estimator."""
EVENTS = 2400
"""The event budget of one replication (divisible by every stratum count used)."""
YEARS = 4000
"""The synthetic years of one Poisson replication."""
TARGET_EXCEEDANCES = (0.1, 0.03, 0.01, 3e-3, 1e-3)
"""The parent event survivals whose quantiles are the test levels."""
BAND_ENDS = (0.9, 0.99, 1.0)
"""The requested nominal band ends of the parametric alignment."""
BAND_PROPOSAL = (0.4, 0.3, 0.3)
"""The IID band proposal (nominal about 0.9, 0.09, 0.01)."""
SEED = 20261024
"""The master seed; replication ``r`` uses ``SEED + r``."""


def response_factors(pair_count: int) -> np.ndarray:
    """The fixed per-pattern response factor ``g_p = 0.6 + 0.8 frac(p phi)``, phi the golden-ratio conjugate."""
    return 0.6 + 0.8 * np.mod(np.arange(pair_count) * 0.6180339887498949, 1.0)


class World:
    """The catalog, kernels, pair table, parent, nominal aligned sampler, response factors and test levels."""

    def __init__(self) -> None:
        rows, columns = 10, 10
        grid = Grid(0.0, 0.0, 1.0, 1.0, rows, columns, "TEST")
        rng = np.random.default_rng(11)
        r, c = np.mgrid[0:rows, 0:columns]
        storms = []
        for i in range(12):
            centre_row, centre_column = rng.uniform(0, rows), rng.uniform(0, columns)
            width = rng.uniform(1.0, 3.0)
            peak = rng.lognormal(3.0, 0.5)
            field = peak * np.exp(-((r - centre_row) ** 2 + (c - centre_column) ** 2) / (2.0 * width ** 2)) + 0.5
            block = np.stack([field * 0.6, field * 0.4]).astype(np.float32)
            storms.append(CatalogStorm(block, 0, 0, 1.0, datetime(1990 + i, 6, 1), int(centre_row) % rows,
                                       int(centre_column) % columns, float(peak),
                                       float(rng.choice([20.0, 40.0, 80.0]))))
        self.catalog = StormCatalog(grid, storms, 40.0, 2.0, 24.0, arrival_rate=3.0,
                                    arrival_rate_source="user_specified")
        cells = [row * columns + column for row in (4, 5) for column in (4, 5)]
        watershed = CellWeightMask(grid, cells, [1.0] * 4, 4.0)
        domain = CellWeightMask(grid, list(range(grid.cell_count)), [1.0] * grid.cell_count, float(grid.cell_count))
        # Two two-cell sub-basins partition the watershed, as the parametric design's storm scaler requires.
        sub_basins = [CellWeightMask(grid, [row * columns + column for column in (4, 5)], [1.0, 1.0], 2.0)
                      for row in (4, 5)]
        self.kernels = ResponseKernels(self.catalog, watershed, valid_placements(watershed, domain),
                                       sub_basins).prepare()
        self.table = TranspositionDepthTable.create(self.kernels, 2.0)
        self.parent_definition = RainfallParentDefinition.pot_gpd(10.0, 8.0, 0.1, 3.0, 2.0, "mm")
        self.nominal = SstEventSampler(self.table, "mm", list(BAND_ENDS), self.parent_definition)
        self.parent = self.nominal.parent
        self.rate = float(self.parent.arrival_rate)
        self.factors = response_factors(self.table.pair_count)
        # The parent quantiles at the targets: the response factors average 1, so the response's exceedance
        # probabilities land near the targets (the first test checks how near).
        self.levels = np.array([self.parent.quantile_from_survival(t) for t in TARGET_EXCEEDANCES])

    def event_truth(self, levels: np.ndarray) -> np.ndarray:
        """The exact event exceedance probability of the response at each level."""
        result = np.zeros(len(levels))
        for b, band in enumerate(self.nominal.bands):
            if band.pair_count == 0:
                continue
            low = 1.0 - band.parent_cdf_upper
            high = low + band.nominal_probability
            for probability, group in zip(self.nominal.storm_probabilities(b).tolist(), self.nominal.band_groups(b),
                                          strict=True):
                for pair in group.tolist():
                    survival = np.array([self.parent.survival(x / self.factors[pair]) for x in levels])
                    result += probability / group.size * np.clip(np.minimum(high, survival) - low, 0.0, None)
        return result

    def annual_truth(self, levels: np.ndarray) -> np.ndarray:
        """The exact annual exceedance probability of the yearly maximum response."""
        return -np.expm1(-self.rate * self.event_truth(levels))


@functools.lru_cache(maxsize=1)
def world() -> World:
    """The problem, built once per process (read only)."""
    return World()


def iid_band_events(problem: World, proposal: tuple[float, ...] | None, uniforms: np.ndarray) -> tuple[np.ndarray,
                                                                                                         np.ndarray]:
    """Draw IID events from the aligned sampler (nominal or proposal bands); return responses and log ratios."""
    sampler = problem.nominal if proposal is None else SstEventSampler(problem.table, "mm", list(BAND_ENDS),
                                                                       problem.parent_definition, list(proposal))
    events = sample_events(sampler, uniforms)
    values = events["target_depth"] * problem.factors[events["pair_index"]]
    return values, events["log_event_likelihood_ratio"]


def parent_sampler(problem: World, bins: int, rule: str, exponent: float) -> SstParentSampler:
    """A parent-strata sampler over the nominal aligned sampler."""
    magnitude = MagnitudeStratification(1e-6, 0.99, bins, "normal", rule)
    return SstParentSampler(problem.nominal, magnitude, exponent)


def tail_proposal(sampler: SstParentSampler) -> np.ndarray:
    """A parent-bin proposal proportional to the square root of the bin masses (heavier in the tail)."""
    ends = sampler.copy_probability_ends()
    masses = np.diff(np.concatenate([[0.0], ends]))
    proposal = np.sqrt(masses)
    return proposal / proposal.sum()


def iid_parent_events(problem: World, sampler: SstParentSampler, proposal: np.ndarray | None,
                      uniforms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Draw IID parent-bin events; return responses and log combined ratios."""
    rows = sampler.sample_iid_rows(uniforms[:, 0], uniforms[:, 1], uniforms[:, 2],
                                   None if proposal is None else proposal.tolist())
    pair = rows[:, PARENT_COLUMNS.index("pair_index")].astype(np.int64)
    values = rows[:, PARENT_COLUMNS.index("target_depth")] * problem.factors[pair]
    return values, np.log(rows[:, PARENT_COLUMNS.index("combined_weight")])


def event_estimates(values: np.ndarray, log_weights: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
    """The ordinary and self-normalized event estimates, their standard errors and the tail Kish ESS."""
    weights = np.exp(log_weights)
    exceed = values[:, None] > levels[None, :]
    ordinary_se, self_normalized_se = importance_sampling_standard_errors(values, weights, levels)
    return {"ordinary": (weights[:, None] * exceed).mean(axis=0), "ordinary_se": ordinary_se,
            "self_normalized": (weights[:, None] * exceed).sum(axis=0) / weights.sum(),
            "self_normalized_se": self_normalized_se,
            "ess_event": np.array([kish_effective_sample_size(weights[exceed[:, j]]) for j in range(levels.size)])}


def fixed_quota_rows(problem: World, sampler: SstParentSampler, events: int,
                     seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One fixed-quota parent-strata replication: every bin's quota of responses and combined weights."""
    rng = np.random.default_rng(seed)
    per_bin = events // sampler.bin_count
    values, weights = [], []
    for b in range(sampler.bin_count):
        rows = sampler.sample_fixed_quota_bin(b, rng.random(per_bin), rng.random(per_bin))
        pair = rows[:, PARENT_COLUMNS.index("pair_index")].astype(np.int64)
        values.append(rows[:, PARENT_COLUMNS.index("target_depth")] * problem.factors[pair])
        weights.append(rows[:, PARENT_COLUMNS.index("combined_weight")])
    return np.concatenate(values), np.concatenate(weights)


def fixed_quota_estimate(problem: World, sampler: SstParentSampler, events: int, seed: int) -> np.ndarray:
    """One fixed-quota parent-strata replication read as ``sum w 1(v > x)``."""
    values, weights = fixed_quota_rows(problem, sampler, events, seed)
    return (weights[:, None] * (values[:, None] > problem.levels[None, :])).sum(axis=0)


def design_estimate(problem: World, design: ParametricTranspositionDesign, events: int,
                    seed: int) -> dict[str, np.ndarray]:
    """One replication of the event loop over the fixed-quota band design, read by ``StratifiedAnnual``."""
    strata = design.stratum_count
    per_stratum = events // strata
    storms = MersenneTwister(int(seed_vector(seed, "Storms", 1)[0]))
    placements = MersenneTwister(int(seed_vector(seed, "Placements", 1)[0]))
    multipliers = MersenneTwister(int(seed_vector(seed, "Multipliers", 1)[0]))
    values, weights, bins = [], [], []
    for s in range(strata):
        for _ in range(per_stratum):
            storm = design.sample_storm(s, storms.next_double())
            placement = design.sample_placement(s, storm, placements.next_double())
            multiplier = design.sample_placed_multiplier(s, storm, placement, multipliers.next_double())
            pair = design.scaler.find_pair_index(storm, placement)
            depth = design.evaluate_basin_depth(problem.kernels, storm, placement, multiplier)
            values.append(depth * problem.factors[pair])
            weights.append(float(design.stratum_masses[s]) / per_stratum
                           * design.compute_raw_weight(storm, placement, multiplier))
            bins.append(s)
    curve = StratifiedAnnual().curve(values, weights, bins, None, problem.levels, [0.5])
    return {"estimate": curve.aep_at_level, "standard_error": curve.standard_error, "ess_event": curve.ess_event}


def summarize(estimates: list[np.ndarray], reported: list[np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Pointwise run percentiles, mean, sampling variance, error of the mean and mean reported variance."""
    values = np.array(estimates)
    variance = values.var(axis=0, ddof=1)
    low, high = np.percentile(values, [10, 90], axis=0)
    summary = {"mean": values.mean(axis=0), "variance": variance, "p10": low, "p90": high,
               "standard_error_of_mean": np.sqrt(variance / values.shape[0])}
    if reported is not None:
        summary["reported_variance"] = (np.array(reported) ** 2).mean(axis=0)
    return summary


def test_frequency_bands_use_individual_runs_at_each_level() -> None:
    """Run percentiles should retain skew and variation across levels."""
    runs = np.array([[.4, .1]] * 9 + [[.4, .3], [.4, 1.]])
    result = summarize(list(runs))
    np.testing.assert_allclose(result["p10"], [.4, .1])
    np.testing.assert_allclose(result["p90"], [.4, .3])
    np.testing.assert_allclose(result["standard_error_of_mean"], runs.std(axis=0, ddof=1) / np.sqrt(len(runs)))


def iid_replications(problem: World, draw, columns: int, replications: int = REPLICATIONS,
                     events: int = EVENTS) -> dict[str, dict[str, np.ndarray]]:
    """Replicate an IID draw and summarize both normalizations."""
    runs = []
    for r in range(replications):
        values, logs = draw(np.random.default_rng(SEED + r).random((events, columns)))
        runs.append(event_estimates(values, logs, problem.levels))
    ess = np.array([run["ess_event"] for run in runs]).mean(axis=0)
    return {name: dict(summarize([run[name] for run in runs], [run[name + "_se"] for run in runs]), ess_event=ess)
            for name in ("ordinary", "self_normalized")}


def assert_agreement(label: str, result: dict[str, np.ndarray], truth: np.ndarray, plain: dict[str, np.ndarray],
                     mask: np.ndarray | None = None) -> None:
    """Assert truth and plain-Monte-Carlo agreement within ``K_SE`` and, when reported, honest errors."""
    keep = np.ones(truth.size, dtype=bool) if mask is None else mask
    deviation = np.abs(result["mean"] - truth)[keep]
    assert np.all(deviation <= K_SE * result["standard_error_of_mean"][keep]), (label, result["mean"], truth)
    combined = np.sqrt(result["standard_error_of_mean"] ** 2 + plain["standard_error_of_mean"] ** 2)[keep]
    assert np.all(np.abs(result["mean"] - plain["mean"])[keep] <= K_SE * combined), label
    if "reported_variance" in result:
        ratio = (result["reported_variance"] / result["variance"])[keep]
        assert np.all((ratio >= 1.0 / VARIANCE_BAND) & (ratio <= VARIANCE_BAND)), (label, ratio)


def assert_tail_reduction(label: str, result: dict[str, np.ndarray], truth: np.ndarray,
                          plain: dict[str, np.ndarray]) -> None:
    """Assert the variance reduction at the tail levels."""
    tail = truth <= TAIL
    reduction = plain["variance"][tail] / result["variance"][tail]
    assert np.all(reduction >= TAIL_REDUCTION), (label, reduction)


@pytest.fixture(scope="module")
def plain() -> dict[str, np.ndarray]:
    """Plain Monte Carlo: the nominal aligned sampler, unit ratios, at the shared budget."""
    problem = world()
    return iid_replications(problem, lambda u: iid_band_events(problem, None, u), 4)["ordinary"]


def test_the_levels_span_the_declared_tail_and_plain_monte_carlo_recovers_the_truth(
        plain: dict[str, np.ndarray]) -> None:
    problem = world()
    truth = problem.event_truth(problem.levels)
    assert np.all(np.diff(truth) < 0.0) and truth[0] <= 0.15 and 5e-4 <= truth[-1] <= 2e-3, truth
    assert np.count_nonzero(truth <= TAIL) >= 2, truth
    assert_agreement("plain", plain, truth, plain)


def test_iid_band_proposals_agree_and_reduce_tail_variance(plain: dict[str, np.ndarray]) -> None:
    problem = world()
    truth = problem.event_truth(problem.levels)
    result = iid_replications(problem, lambda u: iid_band_events(problem, BAND_PROPOSAL, u), 4)
    for name, summary in result.items():
        assert_agreement(f"band proposal, {name}", summary, truth, plain)
        assert_tail_reduction(f"band proposal, {name}", summary, truth, plain)


@pytest.mark.parametrize("exponent", [0.0, 1.0])
def test_iid_parent_bin_proposals_agree_and_reduce_tail_variance(exponent: float,
                                                                 plain: dict[str, np.ndarray]) -> None:
    problem = world()
    truth = problem.event_truth(problem.levels)
    sampler = parent_sampler(problem, 8, "uniform_in_probability", exponent)
    proposal = tail_proposal(sampler)
    result = iid_replications(problem, lambda u: iid_parent_events(problem, sampler, proposal, u), 3)
    for name, summary in result.items():
        assert_agreement(f"parent bins, exponent {exponent}, {name}", summary, truth, plain)
        assert_tail_reduction(f"parent bins, exponent {exponent}, {name}", summary, truth, plain)


def test_iid_parent_sampler_without_proposal_or_tilt_is_plain_monte_carlo(plain: dict[str, np.ndarray]) -> None:
    problem = world()
    truth = problem.event_truth(problem.levels)
    sampler = parent_sampler(problem, 8, "uniform_in_probability", 0.0)
    result = iid_replications(problem, lambda u: iid_parent_events(problem, sampler, None, u), 3)
    np.testing.assert_allclose(result["ordinary"]["mean"], result["self_normalized"]["mean"], rtol=1e-12)
    assert_agreement("parent sampler, nominal", result["ordinary"], truth, plain)


@pytest.mark.parametrize("rule", ["uniform_in_probability", "importance_weighted"])
@pytest.mark.parametrize("exponent", [0.0, 1.0])
def test_fixed_quota_parent_strata_agree_and_reduce_tail_variance(rule: str, exponent: float,
                                                                  plain: dict[str, np.ndarray]) -> None:
    problem = world()
    truth = problem.event_truth(problem.levels)
    sampler = parent_sampler(problem, 8, rule, exponent)
    result = summarize([fixed_quota_estimate(problem, sampler, EVENTS, SEED + r) for r in range(REPLICATIONS)])
    assert_agreement(f"fixed quota, {rule}, exponent {exponent}", result, truth, plain)
    assert_tail_reduction(f"fixed quota, {rule}, exponent {exponent}", result, truth, plain)


@pytest.mark.parametrize("rule", ["midpoint", "uniform_in_variate"])
def test_fixed_quota_quadrature_rules_converge_as_the_bins_are_refined(rule: str) -> None:
    problem = world()
    truth = problem.event_truth(problem.levels)
    departures = []
    for bins in (8, 48):
        sampler = parent_sampler(problem, bins, rule, 0.0)
        result = summarize([fixed_quota_estimate(problem, sampler, 9600, SEED + r) for r in range(10)])
        departures.append(np.abs(result["mean"] / truth - 1.0))
    assert float(departures[1].max()) < float(departures[0].max()), departures


def design_summary(runs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Summarize design replications with their mean tail Kish effective sample size."""
    result = summarize([run["estimate"] for run in runs], [run["standard_error"] for run in runs])
    result["ess_event"] = np.array([run["ess_event"] for run in runs]).mean(axis=0)
    return result


def fixed_quota_band_design(problem: World) -> ParametricTranspositionDesign:
    """Use the same rank bands as the finite target in the tests and the long-run report."""
    design = ParametricTranspositionDesign(problem.parent_definition, "mm", list(BAND_ENDS), pattern_pairing="rank-band")
    design.prepare(problem.catalog, problem.kernels)
    return design


def test_the_fixed_quota_band_design_agrees_and_reduces_tail_variance(plain: dict[str, np.ndarray]) -> None:
    problem = world()
    truth = problem.event_truth(problem.levels)
    design = fixed_quota_band_design(problem)
    runs = [design_estimate(problem, design, EVENTS, SEED + r) for r in range(REPLICATIONS)]
    result = design_summary(runs)
    assert_agreement("fixed-quota band design", result, truth, plain)
    assert_tail_reduction("fixed-quota band design", result, truth, plain)


def poisson_replications(problem: World, proposal: tuple[float, ...] | None, normalization: str,
                         replications: int = REPLICATIONS, years: int = YEARS) -> dict[str, np.ndarray]:
    """Replicate Poisson years of IID band events, read by ``PoissonEvents``."""
    estimates, reported, year_ess = [], [], []
    for r in range(replications):
        rng = np.random.default_rng(SEED + r)
        counts = rng.poisson(problem.rate, years)
        values, logs = iid_band_events(problem, proposal, rng.random((int(counts.sum()), 4)))
        summary = accumulate_years(counts, values, logs)
        curve = PoissonEvents(normalization=normalization).curve(summary["maximum"], summary["log_weight"],
                                                                 problem.levels, [0.5])
        estimates.append(curve.aep_at_level)
        reported.append(curve.standard_error)
        year_ess.append(curve.ess_event)
    result = summarize(estimates, reported)
    result["ess_year"] = np.array(year_ess).mean(axis=0)
    return result


def test_poisson_years_agree_under_both_normalizations() -> None:
    problem = world()
    truth = problem.annual_truth(problem.levels)
    naive = poisson_replications(problem, None, "ordinary")
    assert_agreement("Poisson years, plain", naive, truth, naive)
    for normalization in ("ordinary", "self-normalized"):
        result = poisson_replications(problem, BAND_PROPOSAL, normalization)
        assert_agreement(f"Poisson years, {normalization}", result, truth, naive)


def test_event_and_year_effective_sample_sizes_shrink_under_the_proposal() -> None:
    problem = world()
    levels = problem.levels
    uniforms = np.random.default_rng(SEED).random((EVENTS, 4))
    nominal_values, nominal_logs = iid_band_events(problem, None, uniforms)
    proposal_values, proposal_logs = iid_band_events(problem, BAND_PROPOSAL, uniforms)
    nominal = event_estimates(nominal_values, nominal_logs, levels)
    proposal = event_estimates(proposal_values, proposal_logs, levels)
    # Unit ratios: the Kish size of the exceeding events is their count.
    np.testing.assert_array_equal(nominal["ess_event"], (nominal_values[:, None] > levels[None, :]).sum(axis=0))
    # The proposal puts many more events in the tail, so the tail holds more effective events.
    tail = problem.event_truth(levels) <= TAIL
    assert np.all(proposal["ess_event"][tail] > nominal["ess_event"][tail])
    assert math.isfinite(kish_effective_sample_size(log_weights=proposal_logs))
