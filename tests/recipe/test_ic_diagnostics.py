"""Checks of the initial-condition window: CRPS cross-validation (Proposal B) and the dependence test (Proposal D)."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics._kernels.ic_window import kendall_tau_b_sorted, window_crps
from stochastics.chains.season import day_of_year
from stochastics.identity import dotnet_ticks
from stochastics.recipe.ic_diagnostics import (
    SEASON_BLOCKS,
    _grouped_days,
    antecedent_dependence_test,
    cross_validate_window,
    weighted_crps,
)
from stochastics.recipe.seasonal_window import (
    BANDWIDTH_FACTOR,
    DAYS,
    day_keys,
    derive_seasonal_kernel_window,
    epanechnikov_offset_probabilities,
    ticks_to_day_numbers,
    wetness_indices,
)
from stochastics.records.states import StateColumn, StateRecord

GUID = "6f1c2a5e-0000-4000-8000-000000000003"
DEFICIT = StateColumn("ic__" + "a" * 64 + "#0.InitialDeficit", "initial-condition", GUID, "a" * 64 + "#0",
                      "InitialDeficit", "in", "SB")
OMEGA = 2.0 * math.pi / DAYS
TPD = 864_000_000_000


def _record(years: int, amplitude: float, noise: float, seed: int, yearly: float = 0.0) -> StateRecord:
    """One deficit column: a seasonal cosine, a persistent year offset and daily noise, starting 1 January 1981."""
    start = dotnet_ticks(datetime(1981, 1, 1))
    end = dotnet_ticks(datetime(1981 + years, 1, 1))
    ticks = np.arange(start, end, TPD, dtype=np.int64)
    rng = np.random.default_rng(seed)
    year = (ticks - start) // (TPD * 365)
    values = (amplitude * np.cos(OMEGA * (day_of_year(ticks) - 1)) + yearly * rng.normal(size=years + 1)[year]
              + noise * rng.normal(size=ticks.size))
    return StateRecord("USCustomary", (DEFICIT,), ticks, {DEFICIT.name: values})


# ----------------------------------------------------------------------------------------------- CRPS


def test_weighted_crps_equals_its_double_sum_form() -> None:
    """sum p|x - y| - 1/2 sum sum p p |x - x'| at 1e-12, ties and unequal weights included; a point mass gives |x - y|."""
    # Arrange
    rng = np.random.default_rng(2)
    for _ in range(20):
        x = np.round(rng.normal(size=rng.integers(1, 9)), 1)
        w = rng.random(x.size) + 0.01
        y = float(rng.normal())
        p = w / w.sum()
        # Act
        score = weighted_crps(x, w, y)
        # Assert
        expected = np.sum(p * np.abs(x - y)) - 0.5 * np.sum(np.outer(p, p) * np.abs(x[:, None] - x[None, :]))
        assert math.isclose(score, expected, rel_tol=1e-12, abs_tol=1e-14)
    assert weighted_crps([2.0], [1.0], 5.0) == 3.0
    assert math.isclose(weighted_crps([0.0, 1.0], [1.0, 1.0], 0.5), 0.25, rel_tol=1e-15)


def test_window_crps_leaves_out_the_held_out_year_and_weights_like_the_sampler() -> None:
    """The kernel's scores equal a brute-force rebuild of each ensemble (no member within 182 days of the target)."""
    # Arrange
    record = _record(years=6, amplitude=1.0, noise=0.5, seed=4)
    index = wetness_indices(record)["deficit"]
    keys = day_keys(record.calendar_ticks)
    numbers = ticks_to_day_numbers(record.calendar_ticks)
    start, grouped = _grouped_days(keys)
    grid = np.array([3.0, 8.0])
    table = epanechnikov_offset_probabilities(BANDWIDTH_FACTOR * grid)
    offsets = np.array([int(np.flatnonzero(row > 0).max()) for row in table], dtype=np.int64)
    targets = np.array([3, 400, 800, 1460, 2000], dtype=np.int64)
    # Act
    scores = window_crps(index, keys, numbers, start, grouped, targets, table, offsets, 182)
    # Assert
    for i, t0 in enumerate(targets.tolist()):
        delta = (keys - keys[t0] + 182) % DAYS - 182
        for j in range(grid.size):
            member = (np.abs(delta) <= offsets[j]) & (np.abs(numbers - numbers[t0]) > 182)
            cells = np.bincount(delta[member] + 200, minlength=401)
            weights = table[j, np.abs(delta[member])] / cells[delta[member] + 200]
            assert math.isclose(scores[i, j], weighted_crps(index[member], weights, index[t0]), rel_tol=1e-12)
            assert not np.any(np.abs(numbers[member] - numbers[t0]) <= 182)


def test_a_stationary_record_has_a_flat_score_curve_and_a_w_max_window() -> None:
    """No seasonality: every half-width scores the same within sampling noise (w is immaterial), and A gives w_max.

    The two-harmonic variance fit keeps the curvature term clear of the sampling noise of 30 years' per-day
    variances (a fourth harmonic would amplify it 16 omega^2), so w is w_max on every day.
    """
    # Arrange
    record = _record(years=30, amplitude=0.0, noise=1.0, seed=6)
    window = derive_seasonal_kernel_window(record)
    # Act
    result = cross_validate_window(record, window=window, half_widths=(7, 15, 30, 45), step=3)
    # Assert
    for block in SEASON_BLOCKS:
        curve = result.scores[("deficit", block)]
        assert (curve.max() - curve.min()) / curve.min() < 0.01
    assert np.all(window.half_widths == 45.0)


def test_a_steep_seasonal_record_selects_narrow_windows_where_it_is_steep() -> None:
    """A strong cosine with little noise: the narrowest window wins in the steep seasons (MAM and SON)."""
    # Arrange
    record = _record(years=30, amplitude=1.0, noise=0.05, seed=7)
    window = derive_seasonal_kernel_window(record)
    # Act
    result = cross_validate_window(record, window=window, half_widths=(7, 15, 30, 45), step=3)
    # Assert
    assert result.optimum[("deficit", "MAM")] == 7.0 and result.optimum[("deficit", "SON")] == 7.0
    rows = {(row["index"], row["block"]): row for row in result.table()}
    assert rows[("deficit", "MAM")]["w_window_median"] < 15.0
    assert set(rows[("deficit", "DJF")]) >= {"w_cv", "crps_cv", "crps_at_window", "w_index_median", "epsilon_cv"}


def test_cross_validation_refuses_foreign_windows_and_bad_grids() -> None:
    """A window of another record or an unordered grid is refused."""
    # Arrange
    record = _record(years=4, amplitude=1.0, noise=0.3, seed=8)
    other = derive_seasonal_kernel_window(_record(years=4, amplitude=1.0, noise=0.3, seed=9))
    # Act and Assert
    with pytest.raises(ValueError, match="another state record"):
        cross_validate_window(record, window=other)
    with pytest.raises(ValueError, match="ascending"):
        cross_validate_window(record, half_widths=(10, 7))


def test_cross_validation_scores_the_window_groups_unless_others_are_asked_for() -> None:
    """With a window, the window's groups (deficit and baseflow by default) are scored; groups= adds the pool."""
    # Arrange
    base = _record(years=6, amplitude=1.0, noise=0.3, seed=10)
    pool = StateColumn("pool__" + "c" * 64 + "#0", "record", GUID, "c" * 64 + "#0", "InitialElevation", "ft", "R")
    record = StateRecord("USCustomary", (DEFICIT, pool), base.calendar_ticks,
                         {DEFICIT.name: base.values(DEFICIT.name), pool.name: base.values(DEFICIT.name)[::-1].copy()})
    window = derive_seasonal_kernel_window(record)
    # Act
    plain = cross_validate_window(record, window=window, half_widths=(7, 30), step=15)
    with_pool = cross_validate_window(record, window=window, half_widths=(7, 30), step=15,
                                      groups=("deficit", "pool"))
    # Assert
    assert {index for index, _ in plain.scores} == {"deficit"}
    assert {index for index, _ in with_pool.scores} == {"deficit", "pool"}
    assert np.array_equal(plain.scores[("deficit", "DJF")], with_pool.scores[("deficit", "DJF")])


# ----------------------------------------------------------------------------------------------- Kendall tau


def test_tau_b_kernel_reproduces_numerics_kendalls_tau_bit_for_bit() -> None:
    """The compiled null kernel returns the bits of Numerics Correlation.KendallsTau, ties included."""
    # Arrange
    from pynumerics.statistics import kendalls_tau

    rng = np.random.default_rng(10)
    for n in (2, 5, 40, 301):
        x = np.round(rng.random(n) * 5, 1)
        y = np.round(rng.normal(size=n), 1)
        order = np.argsort(x, kind="mergesort")
        # Act
        numerics = kendalls_tau(x, y)
        # Assert
        assert kendall_tau_b_sorted(x[order], y[order]) == numerics


def _dependence_world(storms: int, strength: float, seed: int) -> tuple[StateRecord, np.ndarray, np.ndarray]:
    """A seasonless record with persistent yearly wetness; storm depths that rise with their own year's wetness."""
    record = _record(years=40, amplitude=0.0, noise=0.2, seed=seed, yearly=1.0)
    rng = np.random.default_rng(seed + 1000)
    index = wetness_indices(record)["deficit"]
    days = rng.integers(400, record.calendar_ticks.size - 400, size=storms)
    ticks = record.calendar_ticks[days] + TPD  # lead_days = 1 reads the index at days
    wet = index[days]
    depths = strength * wet + math.sqrt(max(1.0 - strength ** 2, 0.0)) * rng.normal(size=storms)
    return record, ticks, depths


def test_the_dependence_test_holds_its_level_under_independence() -> None:
    """Depths independent of wetness: the rejection rate at alpha = 0.05 stays inside its binomial band."""
    # Arrange
    rejections = 0
    replicates = 120
    # Act
    for r in range(replicates):
        record, ticks, depths = _dependence_world(storms=80, strength=0.0, seed=r)
        result = antecedent_dependence_test(ticks, depths, record, permutations=199,
                                            master_seed=r)
        rejections += result.rejects
    # Assert
    rate = rejections / replicates
    assert 0.0 <= rate <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / replicates)


def test_the_dependence_test_gains_power_with_the_strength_of_dependence() -> None:
    """Rejection rates rise with the correlation of depth and own-year wetness."""
    # Arrange
    rates = []
    for strength in (0.0, 0.3, 0.7):
        rejected = 0
        for r in range(30):
            record, ticks, depths = _dependence_world(storms=80, strength=strength, seed=500 + r)
            # Act
            result = antecedent_dependence_test(ticks, depths, record, permutations=199,
                                                master_seed=r)
            rejected += result.rejects
        rates.append(rejected / 30)
    # Assert
    assert rates[0] <= 0.2 and rates[1] > rates[0] and rates[2] >= 0.9


def test_the_dependence_result_is_seed_stable_and_documents_itself() -> None:
    """Same seed, same p; the document carries tau, the null band, the blocks and the stream provenance."""
    # Arrange
    record, ticks, depths = _dependence_world(storms=200, strength=0.2, seed=77)
    # Act
    first = antecedent_dependence_test(ticks, depths, record, permutations=499, master_seed=3)
    again = antecedent_dependence_test(ticks, depths, record, permutations=499, master_seed=3)
    other = antecedent_dependence_test(ticks, depths, record, permutations=499, master_seed=4)
    # Assert
    assert first.to_document() == again.to_document()
    assert first.tau == other.tau and first.null_mean != other.null_mean
    document = first.to_document()
    assert document["provenance"] == {"generator": "PCG64", "master_seed": 3, "stream": "ICDependence.Null",
                                      "lead_days": 1, "half_width": 14}
    assert document["null_band"][0] < document["null_band"][1] and set(document["blocks"]) <= set(SEASON_BLOCKS)
    assert first.rejects and first.recommendation.startswith("Independence is rejected")
    with pytest.raises(ValueError, match="10 are needed"):
        antecedent_dependence_test(ticks[:5], depths[:5], record)
