"""Independent-implementation benchmarks of the chain sampler: block lengths, kNN chains and bootstraps.

The reference outputs are committed under ``tests/chains/assets/`` by the generators under
``verification/r/chains/`` and ``verification/python/chains/`` (provenance and licences in
``tests/chains/assets/MANIFEST.md``):

- Politis-White block lengths: R ``np::b.star`` and Python ``arch.bootstrap.optimal_block_length``
  at 1e-10 relative (the same formulas evaluated in a different order differ by a few ulps);
- kNN successor chains: the Deltares ``weathergenr`` rank draw and ``NPRED::knn``, both driven by
  exported R uniforms, matched **draw for draw** (exact integer indices);
- stationary and moving-block bootstraps: R ``boot::tsboot``, ``tseries::tsbootstrap`` and Python
  ``arch.bootstrap``, whose generators differ from the sampler's, so **distributional**: two-sample
  Kolmogorov-Smirnov p-values above 0.01 at fixed seeds for the resampled mean, the resampled lag-1
  autocorrelation and the pooled run lengths, and the means within five combined standard errors.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from stochastics.chains import ChainRecord, DateIndexChainSampler, SeasonWindow, optimal_block_length

ASSETS = Path(__file__).parent / "assets"
TICKS_PER_DAY = 864_000_000_000
ORIGIN = 630_822_816_000_000_000  # 2000-01-01: the calendar of the plain series (no season conditioning)

BLOCK_LENGTH_RTOL = 1e-10
"""Politis-White against np and arch: identical formulas, different summation order; observed below 1e-14."""

KS_MINIMUM_P = 0.01
"""Smallest two-sample p-value accepted for distributional agreement at fixed seeds."""

STANDARD_ERRORS = 5.0
"""Means of bootstrap statistics: five combined standard errors."""

BOOTSTRAP_REPLICATES = 2000
MEAN_BLOCK = 10
MAX_RUN = 200


def rows(name: str) -> list[dict[str, str]]:
    """Read a committed benchmark CSV, skipping its ``#`` provenance lines."""
    with (ASSETS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


@cache
def series() -> dict[str, np.ndarray]:
    """Return the committed benchmark series by name."""
    columns: dict[str, list[float]] = {}
    for row in rows("benchmark_series.csv"):
        columns.setdefault(row["series"], []).append(float(row["value"]))
    return {name: np.array(values) for name, values in columns.items()}


def plain_sampler(values: np.ndarray, features: bool = True) -> tuple[DateIndexChainSampler, int]:
    """Return a sampler over a daily record of the series with no season conditioning, and its start tick."""
    calendar = ORIGIN + np.arange(values.size, dtype=np.int64) * TICKS_PER_DAY
    record = ChainRecord(calendar, 24.0, features=values if features else None)
    return DateIndexChainSampler(record, SeasonWindow.none()), int(calendar[0])


def ticks(text: str) -> int:
    """Return the naive .NET ticks of an ISO date."""
    return (datetime.fromisoformat(text) - datetime(1, 1, 1)).days * TICKS_PER_DAY


# --------------------------------------------------------------------------------------------- #
# Politis-White block lengths
# --------------------------------------------------------------------------------------------- #


@pytest.mark.parametrize("reference", ["block_length_np.csv", "block_length_arch.csv"])
def test_politis_white_block_lengths_match_the_reference_implementations(reference: str) -> None:
    # Arrange
    expected = rows(reference)
    assert {row["series"] for row in expected} == set(series())

    for row in expected:
        # Act
        selection = optimal_block_length(series()[row["series"]])

        # Assert
        assert selection.n == int(row["n"])
        assert selection.stationary == pytest.approx(float(row["stationary"]), rel=BLOCK_LENGTH_RTOL), row["series"]
        assert selection.circular == pytest.approx(float(row["circular"]), rel=BLOCK_LENGTH_RTOL), row["series"]


def test_lag_subsample_convention_matches_the_committed_arch_values() -> None:
    # Arrange
    expected = rows("block_length_arch.csv")

    for row in expected:
        # Act
        selection = optimal_block_length(series()[row["series"]], convention="lag-subsample")

        # Assert
        assert selection.convention == "lag-subsample"
        assert selection.stationary == pytest.approx(float(row["stationary"]), rel=BLOCK_LENGTH_RTOL), row["series"]
        assert selection.circular == pytest.approx(float(row["circular"]), rel=BLOCK_LENGTH_RTOL), row["series"]


# --------------------------------------------------------------------------------------------- #
# kNN against weathergenr and NPRED, draw for draw
# --------------------------------------------------------------------------------------------- #


@cache
def weathergenr_record() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return the weathergenr benchmark record: calendar ticks, validity and feature columns."""
    records = rows("knn_weathergenr_record.csv")
    calendar = np.array([(datetime(int(r["year"]), int(r["month"]), int(r["day"])) - datetime(1, 1, 1)).days
                         * TICKS_PER_DAY for r in records], dtype=np.int64)
    valid = np.array([r["valid"] == "1" for r in records])
    features = {name: np.array([float(r[name]) for r in records]) for name in ("f1", "f2", "f3", "p0")}
    return calendar, valid, features


def chain_case(file: str, case: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the exported uniforms and indices of one reference chain."""
    selected = [row for row in rows(file) if row["case"] == case]
    return (np.array([float(row["uniform"]) for row in selected]),
            np.array([int(row["index"]) for row in selected], dtype=np.int32))


WEATHERGENR_CASES = [row["case"] for row in rows("knn_weathergenr_cases.csv")]


@pytest.mark.parametrize("case", WEATHERGENR_CASES)
def test_knn_matches_the_weathergenr_rank_draw_draw_for_draw(case: str) -> None:
    # Arrange
    spec = next(row for row in rows("knn_weathergenr_cases.csv") if row["case"] == case)
    calendar, valid, columns = weathergenr_record()
    features = np.column_stack([columns[name] for name in spec["features"].split(";")])
    weights = [float(value) for value in spec["weights"].split(";")]
    width = int(spec["width"])
    window = {"none": SeasonWindow.none, "day_of_year": lambda: SeasonWindow.day_of_year(width),
              "month": lambda: SeasonWindow.month(width)}[spec["window"]]()
    record = ChainRecord(calendar, 24.0, valid=valid, features=features, feature_weights=weights)
    sampler = DateIndexChainSampler(record, window, season_anchor=spec["anchor"])
    uniforms, expected = chain_case("knn_weathergenr_chains.csv", case)
    k = int(spec["k"]) or None

    # Act
    chain = sampler.knn(ticks(spec["start"]), int(spec["length"]), uniforms, k=k, ties="index")

    # Assert: every index equal (R's order() breaks equal distances by record index, the sampler's ties="index")
    assert chain.draws_used == expected.size
    np.testing.assert_array_equal(chain.indices, expected)


def test_weathergenr_ties_case_departs_from_shared_ties_and_the_continuous_cases_do_not() -> None:
    # Arrange: the zero-inflated rain feature ties every dry day at distance zero; the continuous cases have no ties
    calendar, valid, columns = weathergenr_record()
    outcomes = {}
    for spec in rows("knn_weathergenr_cases.csv"):
        features = np.column_stack([columns[name] for name in spec["features"].split(";")])
        weights = [float(value) for value in spec["weights"].split(";")]
        width = int(spec["width"])
        window = {"none": SeasonWindow.none, "day_of_year": lambda w=width: SeasonWindow.day_of_year(w),
                  "month": lambda w=width: SeasonWindow.month(w)}[spec["window"]]()
        record = ChainRecord(calendar, 24.0, valid=valid, features=features, feature_weights=weights)
        sampler = DateIndexChainSampler(record, window, season_anchor=spec["anchor"])
        uniforms, expected = chain_case("knn_weathergenr_chains.csv", spec["case"])

        # Act
        shared = sampler.knn(ticks(spec["start"]), int(spec["length"]), uniforms, k=int(spec["k"]) or None)
        outcomes[spec["case"]] = bool(np.array_equal(shared.indices, expected))

    # Assert
    assert outcomes.pop("doy10_rain_ties") is False
    assert all(outcomes.values()), outcomes


NPRED_CASES = [row["case"] for row in rows("knn_npred_cases.csv")]


@pytest.mark.parametrize("case", NPRED_CASES)
def test_knn_matches_npred_lag_one_conditional_bootstrap_draw_for_draw(case: str) -> None:
    # Arrange
    spec = next(row for row in rows("knn_npred_cases.csv") if row["case"] == case)
    sampler, start = plain_sampler(series()[spec["series"]])
    uniforms, expected = chain_case("knn_npred_chains.csv", case)

    # Act
    chain = sampler.knn(start, int(spec["length"]), uniforms, k=int(spec["k"]) or None)

    # Assert: the default neighbour count is floor(0.5 + sqrt(n)) in both (ma3: n = 999 gives 32, not floor 31)
    np.testing.assert_array_equal(chain.indices, expected)


def test_npred_breaks_ties_by_record_order_and_shared_ties_spread_the_tied_mass() -> None:
    # Arrange: NPRED at one dry state of the zero-inflated rain series; every dry candidate ties at distance zero
    ensemble = rows("knn_npred_ties.csv")
    y = series()[ensemble[0]["series"]]
    state = int(ensemble[0]["state"])
    uniforms = np.array([float(row["uniform"]) for row in ensemble])
    expected = np.array([float(row["value"]) for row in ensemble])
    sampler, start = plain_sampler(y)
    candidates = y.size - 1
    draws = np.column_stack([np.full(uniforms.size, (state + 0.5) / candidates), uniforms])

    # Act
    by_index = sampler.batch("knn", np.full(uniforms.size, start), 2, draws=draws, ties="index")
    shared = sampler.batch("knn", np.full(uniforms.size, start), 2, draws=draws, ties="share")
    index_values = y[[chain.indices[1] for chain in by_index]]
    shared_values = y[[chain.indices[1] for chain in shared]]

    # Assert: NPRED's values equal the record-order tie rule draw for draw
    assert all(chain.indices[0] == state for chain in by_index)
    np.testing.assert_array_equal(index_values, expected)
    # Shared ties: the tied group (every dry day, more than k of them) holds the whole kernel mass, so the successor
    # is uniform over the dry days' successors and P(wet) is their wet fraction exactly
    dry = np.flatnonzero(y[:-1] == 0.0)
    assert dry.size > math.floor(0.5 + math.sqrt(candidates))
    probability = float(np.mean(y[dry + 1] > 0.0))
    observed = float(np.mean(shared_values > 0.0))
    standard_error = math.sqrt(probability * (1.0 - probability) / uniforms.size)
    assert abs(observed - probability) < STANDARD_ERRORS * standard_error
    # Record order sends the head of the kernel to the earliest dry days, a different law
    assert abs(float(np.mean(expected > 0.0)) - probability) > STANDARD_ERRORS * standard_error


# --------------------------------------------------------------------------------------------- #
# Stationary and moving-block bootstraps, distributionally
# --------------------------------------------------------------------------------------------- #

STATIONARY_REFERENCES = ("boot_geom", "tseries_stationary", "arch_stationary")
BLOCK_REFERENCES = ("boot_fixed", "tseries_block", "arch_moving_block")


def replicate_statistics(x: np.ndarray, index: np.ndarray) -> tuple[float, float]:
    """Return the resampled series' mean and lag-1 autocorrelation (divisor n), as the generators compute them."""
    y = x[index]
    d = y - y.mean()
    return float(y.mean()), float(np.dot(d[1:], d[:-1]) / np.dot(d, d))


def run_lengths(index: np.ndarray, n: int, circular: bool) -> np.ndarray:
    """Return the maximal runs of consecutive indices (``n - 1 -> 0`` continues a circular run)."""
    expected = index[:-1] + 1
    if circular:
        expected[expected == n] = 0
    breaks = np.flatnonzero(index[1:] != expected) + 1
    return np.diff(np.concatenate(([0], breaks, [index.size])))


@cache
def sampler_bootstrap(method: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the sampler's replicate statistics and pooled run lengths (fixed Mersenne Twister seeds)."""
    x = series()["ar1_p06_n500"]
    sampler, start = plain_sampler(x, features=False)
    starts = np.full(BOOTSTRAP_REPLICATES, start)
    if method == "stationary":
        chains = sampler.batch("stationary", starts, x.size, seeds=np.arange(BOOTSTRAP_REPLICATES) + 1001,
                               mean_block_steps=MEAN_BLOCK, circular=True)
    else:
        chains = sampler.batch("block", starts, x.size, seeds=np.arange(BOOTSTRAP_REPLICATES) + 5001,
                               block_steps=MEAN_BLOCK)
    indices = [chain.indices.astype(np.int64) for chain in chains]
    statistics = np.array([replicate_statistics(x, index) for index in indices])
    runs = np.concatenate([run_lengths(index, x.size, method == "stationary") for index in indices])
    return statistics, np.minimum(runs, MAX_RUN)


@cache
def reference_bootstrap() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return every reference's replicate statistics and pooled run lengths."""
    replicates: dict[str, list[tuple[float, float]]] = {}
    for name in ("bootstrap_replicates_r.csv", "bootstrap_replicates_arch.csv"):
        for row in rows(name):
            replicates.setdefault(row["method"], []).append((float(row["mean"]), float(row["acf1"])))
    counts: dict[str, np.ndarray] = {}
    for name in ("bootstrap_runs_r.csv", "bootstrap_runs_arch.csv"):
        for row in rows(name):
            counts.setdefault(row["method"], np.zeros(MAX_RUN, dtype=np.int64))[int(row["length"]) - 1] = int(row["count"])
    runs = {method: np.repeat(np.arange(1, MAX_RUN + 1), count) for method, count in counts.items()}
    return {method: np.array(values) for method, values in replicates.items()}, runs


@pytest.mark.parametrize("reference", STATIONARY_REFERENCES + BLOCK_REFERENCES)
def test_bootstrap_distributions_agree_with_the_reference_implementations(reference: str) -> None:
    # Arrange
    method = "stationary" if reference in STATIONARY_REFERENCES else "block"
    ours, our_runs = sampler_bootstrap(method)
    references, reference_runs = reference_bootstrap()
    theirs = references[reference]
    assert theirs.shape == (BOOTSTRAP_REPLICATES, 2)

    # Act
    p_mean = stats.ks_2samp(ours[:, 0], theirs[:, 0]).pvalue
    p_acf = stats.ks_2samp(ours[:, 1], theirs[:, 1]).pvalue
    p_runs = stats.ks_2samp(our_runs, reference_runs[reference]).pvalue

    # Assert: the resampled mean, the lag-1 autocorrelation (dependence preservation) and the block structure
    assert p_mean > KS_MINIMUM_P, p_mean
    assert p_acf > KS_MINIMUM_P, p_acf
    assert p_runs > KS_MINIMUM_P, p_runs
    for column in (0, 1):
        combined = math.sqrt(ours[:, column].var(ddof=1) / ours.shape[0] + theirs[:, column].var(ddof=1) / theirs.shape[0])
        assert abs(ours[:, column].mean() - theirs[:, column].mean()) < STANDARD_ERRORS * combined
    combined = math.sqrt(our_runs.var(ddof=1) / our_runs.size
                         + reference_runs[reference].var(ddof=1) / reference_runs[reference].size)
    assert abs(our_runs.mean() - reference_runs[reference].mean()) < STANDARD_ERRORS * combined


def test_circular_stationary_bootstrap_and_its_references_preserve_the_sample_mean() -> None:
    # Arrange: every index of a circular stationary bootstrap is marginally uniform, so E[mean*] is the sample mean
    x = series()["ar1_p06_n500"]
    ours, _ = sampler_bootstrap("stationary")
    references, _ = reference_bootstrap()

    for name, replicates in [("sampler", ours)] + [(m, references[m]) for m in STATIONARY_REFERENCES]:
        # Act
        means = replicates[:, 0]
        standard_error = means.std(ddof=1) / math.sqrt(means.size)

        # Assert
        assert abs(means.mean() - x.mean()) < STANDARD_ERRORS * standard_error, name
