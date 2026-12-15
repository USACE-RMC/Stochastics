"""Nonparametric storm-transposition designs against plain Monte Carlo on a problem with an enumerated truth.

The problem: a 16-storm synthetic catalog (Gaussian storm cells of random centre, width and peak, exposure windows
of 20, 40 and 80 years, so the exposure-weighted storm choice is not uniform) on a 14 x 14 grid, transposed over
a four-cell watershed. Every (storm, placement) pair is enumerated, so the per-storm exceedance probability of
the basin-average depth, ``S(x) = sum_j a_j |{p in V_j : d_jp > x}| / |V_j| / sum_j a_j`` with ``a_j = 1 / Y_j``,
is known exactly (``TranspositionEnumeration.exceedance_masses`` just above ``x``, the strict convention the
post-processor reads).

Each design runs the event loop (one storm stream and one placement stream per replication, strata in
order, ``pi_s / E_s`` weights) at the same event budget, and the post-processor's ``StratifiedAnnual`` measure reads
the estimate, its stratified standard error and the Kish effective sample size of the exceeding events. Plain
Monte Carlo is ``UniformTranspositionDesign(1)``, classical SST. Over ``REPLICATIONS`` independent replications
the tests assert, at every level, with ``K_SE`` declared before any draw:

- the design mean is the truth within ``K_SE`` standard errors of the mean (the between-replication standard
  deviation over the square root of the replication count);
- the design mean and the plain Monte Carlo mean agree within ``K_SE`` combined standard errors;
- the reported standard error is honest: the mean reported variance over the between-replication variance lies
  in ``[1 / VARIANCE_BAND, VARIANCE_BAND]``;
- the enumerated-depth design, which targets the depth tail, reduces the variance at the tail levels by at least
  ``ENUMERATED_TAIL_REDUCTION``.

The depth-rank strata of ``UniformTranspositionDesign(K)`` stratify by the storms' catalog depth, not by the
basin response, and draw equal counts per stratum rather than proportional ones, so no variance reduction is
asserted for them (their measured ratio is recorded by ``verification/python/is_vs_plain_monte_carlo.py``). With
unit raw weights the within-stratum self-normalized estimator and the ordinary one are the same number, which the
last test checks.
"""

from __future__ import annotations

import functools
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.postprocess.measures import EnumeratedPairs, StratifiedAnnual
from stochastics.random import MersenneTwister, seed_vector
from stochastics.transposition.designs import (
    EnumeratedDepthDesign,
    TranspositionSamplingDesign,
    UniformTranspositionDesign,
)
from stochastics.transposition.enumeration import TranspositionEnumeration
from stochastics.transposition.kernels import ResponseKernels

K_SE = 5.0
"""The number of standard errors every agreement assertion allows, declared before any draw."""
VARIANCE_BAND = 3.0
"""Reported over between-replication variance must lie in ``[1 / VARIANCE_BAND, VARIANCE_BAND]``."""
ENUMERATED_TAIL_REDUCTION = 5.0
"""The smallest plain-to-enumerated variance ratio asserted at the tail levels (``S <= 0.03``)."""
REPLICATIONS = 40
"""Independent replications per design."""
EVENTS = 2000
"""The event budget of one replication, shared by every design."""
TARGET_EXCEEDANCES = (0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3)
"""The per-storm exceedance probabilities the test levels are chosen near."""
SEED = 20261024
"""The master seed; replication ``r`` uses ``SEED + r``."""


class World:
    """The synthetic catalog, its kernels, the enumeration and a pair-depth lookup."""

    def __init__(self) -> None:
        rows, columns = 14, 14
        grid = Grid(0.0, 0.0, 1.0, 1.0, rows, columns, "TEST")
        rng = np.random.default_rng(7)
        r, c = np.mgrid[0:rows, 0:columns]
        storms = []
        for i in range(16):
            centre_row, centre_column = rng.uniform(0, rows), rng.uniform(0, columns)
            width = rng.uniform(1.0, 4.0)
            peak = rng.lognormal(3.0, 0.5)
            field = peak * np.exp(-((r - centre_row) ** 2 + (c - centre_column) ** 2) / (2.0 * width ** 2)) + 0.5
            block = np.stack([field * 0.6, field * 0.4]).astype(np.float32)
            storms.append(CatalogStorm(block, 0, 0, 1.0, datetime(1990 + i, 6, 1), int(centre_row) % rows,
                                       int(centre_column) % columns, float(peak),
                                       float(rng.choice([20.0, 40.0, 80.0]))))
        self.catalog = StormCatalog(grid, storms, 40.0, 2.0, 24.0)
        cells = [row * columns + column for row in (6, 7) for column in (6, 7)]
        watershed = CellWeightMask(grid, cells, [1.0] * 4, 4.0)
        domain = CellWeightMask(grid, list(range(grid.cell_count)), [1.0] * grid.cell_count, float(grid.cell_count))
        self.kernels = ResponseKernels(self.catalog, watershed, valid_placements(watershed, domain)).prepare()
        self.enumeration = TranspositionEnumeration.enumerate(self.kernels)
        offsets = self.enumeration.segment_offsets
        self.lookup = []
        for j in range(len(storms)):
            depths = np.full(grid.cell_count, np.nan)
            segment = slice(int(offsets[j]), int(offsets[j + 1]))
            depths[self.enumeration.sorted_placements[segment]] = self.enumeration.sorted_depths[segment]
            self.lookup.append(depths)
        candidates = np.unique(self.enumeration.sorted_depths)
        masses = self.truth(candidates)
        self.levels = np.array([candidates[int(np.argmin(np.abs(np.log(np.maximum(masses, 1e-300) / target))))]
                                for target in TARGET_EXCEEDANCES])

    def truth(self, levels: np.ndarray) -> np.ndarray:
        """The exact per-storm strict exceedance probability at each level."""
        return self.enumeration.exceedance_masses(np.nextafter(np.asarray(levels, dtype=np.float64), np.inf))

    def depth(self, storm: int, placement: int) -> float:
        """The basin-average depth of one pair, from the enumeration."""
        return float(self.lookup[storm][placement])


@functools.lru_cache(maxsize=1)
def world() -> World:
    """The problem, built once per process (read only)."""
    return World()


def run_design(problem: World, design: TranspositionSamplingDesign, events: int, seed: int) -> dict[str, np.ndarray]:
    """Run one replication of the event loop and read it with ``StratifiedAnnual``."""
    design.prepare(problem.catalog, problem.kernels)
    strata = design.stratum_count
    per_stratum = events // strata
    storms = MersenneTwister(int(seed_vector(seed, "Storms", 1)[0]))
    placements = MersenneTwister(int(seed_vector(seed, "Placements", 1)[0]))
    masses = design.stratum_masses
    values = np.empty(strata * per_stratum)
    weights = np.empty(strata * per_stratum)
    bins = np.empty(strata * per_stratum, dtype=np.int64)
    i = 0
    for s in range(strata):
        for _ in range(per_stratum):
            storm = design.sample_storm(s, storms.next_double())
            placement = design.sample_placement(s, storm, placements.next_double())
            values[i] = problem.depth(storm, placement)
            weights[i] = float(masses[s]) / per_stratum
            bins[i] = s
            i += 1
    curve = StratifiedAnnual().curve(values, weights, bins, None, problem.levels, [0.5])
    return {"estimate": curve.aep_at_level, "standard_error": curve.standard_error, "ess_event": curve.ess_event,
            "values": values, "weights": weights, "bins": bins}


def replicate(problem: World, design: TranspositionSamplingDesign, replications: int = REPLICATIONS,
              events: int = EVENTS) -> dict[str, np.ndarray]:
    """Run independent replications and summarize them per level."""
    runs = [run_design(problem, design, events, SEED + r) for r in range(replications)]
    estimates = np.array([run["estimate"] for run in runs])
    reported = np.array([run["standard_error"] for run in runs])
    variance = estimates.var(axis=0, ddof=1)
    return {"mean": estimates.mean(axis=0), "variance": variance,
            "standard_error_of_mean": np.sqrt(variance / replications),
            "reported_variance": (reported ** 2).mean(axis=0),
            "ess_event": np.array([run["ess_event"] for run in runs]).mean(axis=0)}


DESIGNS = {
    "uniform-4": lambda: UniformTranspositionDesign(4),
    "enumerated-5": lambda: EnumeratedDepthDesign(5, 0.5, 2e-3),
}


@pytest.fixture(scope="module")
def plain() -> dict[str, np.ndarray]:
    """Plain Monte Carlo (classical SST) at the shared budget."""
    return replicate(world(), UniformTranspositionDesign(1))


def test_the_levels_span_the_declared_tail_and_the_enumerated_measure_is_the_truth() -> None:
    problem = world()
    truth = problem.truth(problem.levels)
    np.testing.assert_allclose(truth, TARGET_EXCEEDANCES, rtol=0.35)
    offsets = problem.enumeration.segment_offsets
    rates = problem.enumeration.exposure_rates
    masses = np.concatenate([np.full(int(offsets[j + 1] - offsets[j]),
                                     rates[j] / (offsets[j + 1] - offsets[j]) / problem.catalog.exposure_sum)
                             for j in range(len(problem.catalog.storms))])
    exact = EnumeratedPairs().curve(problem.enumeration.sorted_depths, masses, 1.0, problem.levels, [0.5])
    # The exact measure annualizes S through 1 - exp(-lambda S); at lambda = 1 its log reads S back.
    np.testing.assert_allclose(-np.log1p(-exact.aep_at_level), truth, rtol=1e-12)


def test_plain_monte_carlo_recovers_the_truth_with_honest_errors(plain: dict[str, np.ndarray]) -> None:
    problem = world()
    truth = problem.truth(problem.levels)
    assert np.all(np.abs(plain["mean"] - truth) <= K_SE * plain["standard_error_of_mean"])
    ratio = plain["reported_variance"] / plain["variance"]
    assert np.all((ratio >= 1.0 / VARIANCE_BAND) & (ratio <= VARIANCE_BAND)), ratio


@pytest.mark.parametrize("name", list(DESIGNS))
def test_designs_agree_with_the_truth_and_with_plain_monte_carlo(name: str, plain: dict[str, np.ndarray]) -> None:
    problem = world()
    truth = problem.truth(problem.levels)
    result = replicate(problem, DESIGNS[name]())
    assert np.all(np.abs(result["mean"] - truth) <= K_SE * result["standard_error_of_mean"]), name
    combined = np.sqrt(result["standard_error_of_mean"] ** 2 + plain["standard_error_of_mean"] ** 2)
    assert np.all(np.abs(result["mean"] - plain["mean"]) <= K_SE * combined), name
    ratio = result["reported_variance"] / result["variance"]
    assert np.all((ratio >= 1.0 / VARIANCE_BAND) & (ratio <= VARIANCE_BAND)), (name, ratio)
    if name.startswith("enumerated"):
        tail = truth <= 0.03
        reduction = plain["variance"][tail] / result["variance"][tail]
        assert np.all(reduction >= ENUMERATED_TAIL_REDUCTION), reduction


def test_unit_raw_weights_make_the_self_normalized_and_ordinary_estimates_one_number() -> None:
    problem = world()
    run = run_design(problem, EnumeratedDepthDesign(5, 0.5, 2e-3), EVENTS, SEED)
    design = EnumeratedDepthDesign(5, 0.5, 2e-3)
    design.prepare(problem.catalog, problem.kernels)
    masses = design.stratum_masses
    exceed = run["values"][:, None] > problem.levels[None, :]
    self_normalized = np.zeros(problem.levels.size)
    for s in range(design.stratum_count):
        members = run["bins"] == s
        share = run["weights"][members]
        self_normalized += masses[s] * (share[:, None] * exceed[members]).sum(axis=0) / share.sum()
    np.testing.assert_allclose(run["estimate"], self_normalized, rtol=1e-12, atol=1e-15)
