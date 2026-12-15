"""``beta_intervals``: catalog exposure of storms with real footprints and the event-scale Beta limits.

Covers the module's behaviour (shares, hit
fraction and independent exceedances by hand, top-hat reductions, placement duplication, the curve entry, the
refusals), ``RainfallCatalogExposureResult`` and ``RainfallCatalogBetaIntervals`` (top-hat parity
with the single-rate Beta path on the storm atoms, the depth's own hit fraction, a supplied hit fraction, the
named states) on the pure objects. The package does not provide the ``EquivalentRecordYears`` and
``EffectiveExceedances`` conversions, so the assertions on them are omitted (marked below);
the tail-information profile (``RainfallTailInformation``) and the rank-Beta intervals
(``RainfallRankConfidenceIntervals``) are excluded instruments, so the tail concentration is checked through its
formula and the single-rate rank-Beta path is re-expressed here as a test reference (``rank_beta_direct``).

Of the Serra anchors, the parts reading the implemented classes are checked: the jackknife anchors through ``RainfallJackknifeIntervals`` and the top-hat Beta world
through ``analyze`` and ``beta_intervals``. The ``beta`` (rank-Beta intervals), ``annual_null`` (annual-maximum
spatial instrument) and catalog-ledger (``RainfallCatalogErl``) anchors are read only by excluded instruments.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from functools import lru_cache

import numpy as np
import pytest
from inputs import FIXTURES_ROOT
from pynumerics.distributions import Beta
from scipy import stats

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty.beta_intervals import (
    BETA_COLUMNS,
    EXPOSURE_COLUMNS,
    RainfallCatalogBetaIntervals,
    RainfallCatalogExposureResult,
    analyze,
    from_curve,
)
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve
from stochastics.uncertainty.jackknife import RainfallJackknifeIntervals
from uncertainty.test_bootstrap import curve

SERRA_ANCHORS = FIXTURES_ROOT / "sst-forcing-uq" / "serra_anchors.txt"


def three_storms() -> tuple[list[float], list[int]]:
    """Three storms on four placements each (``ThreeStorms``): pooled depths 9, 8, 7, 6, 5, 3, 2, 1, 1, 0, 0, 0."""
    return [0.0, 2, 6, 9, 0, 1, 7, 8, 0, 1, 3, 5], [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]


def period(rate: float, survival: float) -> float:
    """The return period whose annual quantile is the first depth with event survival at most the target."""
    return 1 / -(math.exp(-rate * survival) - 1)


def top_hat() -> tuple[list[float], list[int], list[float]]:
    """Forty top-hat storms with depths 1 to 40 on twenty placements each (``TopHat``)."""
    count, tiles = 40, 20
    depths = [0.0] * (count * tiles)
    storms = [0] * len(depths)
    for i in range(count):
        depths[i * tiles + i % tiles] = i + 1.0
        for j in range(tiles):
            storms[i * tiles + j] = i
    return depths, storms, [float(d) for d in range(1, count + 1)]


def rank_beta_direct(atoms: list[float], rate: float, periods: list[float], count: float,
                     level: float = .95) -> np.ndarray:
    """The single-rate rank-Beta path on unit-mass storm atoms (``RainfallRankConfidenceIntervals.FromEquivalentCounts``).

    A test reference for an excluded instrument: the exact integer cumulative ranks, ``p = 1 + log1p(-1/T) / rate``,
    ``Beta((count + 1) p, (count + 1)(1 - p))`` limits (Numerics' Beta) and the first
    atom whose cumulative probability reaches each probability. Rows ``(T, point, lower, upper, p, count, p lower,
    p upper)``.
    """
    n = len(atoms)
    cumulative = [(i + 1) / float(n) for i in range(n)]

    def inverse(probability: float) -> float:
        left, right = 0, n - 1
        while left < right:
            middle = left + (right - left) // 2
            if cumulative[middle] >= probability and cumulative[middle] > 0:
                right = middle
            else:
                left = middle + 1
        return atoms[left]

    rows = np.full((len(periods), 8), math.nan)
    alpha = (1 - level) / 2
    for i, value in enumerate(periods):
        p = 1 + math.log1p(-1 / value) / rate
        rows[i, 0], rows[i, 4] = value, p
        if p <= 0:
            rows[i, 1:4] = 0
            continue
        rows[i, 1] = inverse(p)
        rows[i, 5] = count
        beta = Beta((count + 1) * p, (count + 1) * (1 - p))
        lower, upper = float(beta.inverse_cdf(alpha)), float(beta.inverse_cdf(1 - alpha))
        rows[i, 6], rows[i, 7] = lower, upper
        rows[i, 2], rows[i, 3] = inverse(lower), inverse(upper)
    return rows


# -- RainfallCatalogExposureTests ---------------------------------------------------------------------

def test_analyze_hand_catalog_shares_hit_fraction_and_exceedances() -> None:
    # A target survival of 4.5/12 selects depth 5 (four pairs above: 9, 8, 7, 6).
    depths, storms = three_storms()
    result = analyze(depths, storms, 3, 3, [period(3, 4.5 / 12)], "hand catalog")
    row = result.copy_rows()[0]
    # Storm shares 2/4, 2/4 and 0.
    assert result.statuses[0] == "available"
    assert result.depth(0) == 5
    assert row[2] == pytest.approx(4.0 / 12, abs=1e-15)
    assert row[3] == pytest.approx(1.0, abs=1e-15)
    assert row[4] == pytest.approx(1.0, abs=1e-15)
    assert row[5] == pytest.approx(0.5, abs=1e-15)
    assert row[6] == 2
    assert result.hit_fraction(0) == pytest.approx(0.5, abs=1e-15)
    assert result.independent_exceedances(0) == pytest.approx(2, abs=1e-15)
    assert row[9] == pytest.approx(0.5, abs=1e-15)
    assert result.basin_hit_rate(0) == pytest.approx(1.5, abs=1e-15)
    assert result.storm_count == 3
    assert result.pair_count == 12
    assert result.maximum_depth == 9
    assert len(EXPOSURE_COLUMNS) == RainfallCatalogExposureResult.COLUMNS == 10


def test_analyze_unequal_shares_are_share_weighted() -> None:
    # A target survival of 7.5/12 selects depth 1 with seven pairs above; shares 3/4, 2/4 and 2/4.
    depths, storms = three_storms()
    result = analyze(depths, storms, 3, 3, [period(3, 7.5 / 12)], "hand catalog")
    # Sum u = 7/4, sum u**2 = 17/16.
    assert result.depth(0) == 1
    assert result.hit_fraction(0) == pytest.approx(17.0 / 28, abs=1e-15)
    assert result.independent_exceedances(0) == pytest.approx(49.0 / 17, abs=1e-14)


def test_analyze_top_hat_storms_reduce_to_constant_hit_fraction_and_storm_count() -> None:
    # Six storms, twenty placements each, one wet.
    tiles = 20
    storm_depths = [1.0, 2, 3, 4, 5, 6]
    depths = [0.0] * (len(storm_depths) * tiles)
    storms = [0] * len(depths)
    for i, depth in enumerate(storm_depths):
        depths[i * tiles + i] = depth
        for j in range(tiles):
            storms[i * tiles + j] = i
    periods = [period(2, 3.5 / 120), period(2, 1.5 / 120)]
    result = analyze(depths, storms, 6, 2, periods, "top-hat")
    # Depths 3 and 5, with three storms and one storm above.
    assert result.depth(0) == 3
    assert result.depth(1) == 5
    for i in range(2):
        assert result.hit_fraction(i) == pytest.approx(0.05, abs=1e-15)
    assert result.independent_exceedances(0) == pytest.approx(3, abs=1e-13)
    assert result.independent_exceedances(1) == pytest.approx(1, abs=1e-13)
    assert result.basin_hit_rate(0) == pytest.approx(0.1, abs=1e-15)


def test_analyze_duplicated_placements_leave_exposure_unchanged() -> None:
    depths, storms = three_storms()
    periods = [period(3, 4.5 / 12), period(3, 7.5 / 12)]
    single = analyze(depths, storms, 3, 3, periods, "hand catalog")
    doubled = analyze(depths + depths, storms + storms, 3, 3, periods, "hand catalog")
    for i in range(len(periods)):
        assert single.depth(i) == doubled.depth(i)
        assert doubled.hit_fraction(i) == pytest.approx(single.hit_fraction(i), abs=1e-15)
        assert doubled.independent_exceedances(i) == pytest.approx(single.independent_exceedances(i), abs=1e-14)
    assert doubled.pair_count == 24


def test_from_curve_matches_pair_entry_and_curve_quantiles() -> None:
    # Three storms on a one-by-four grid; the basin is the first cell and may sit on any of the four.
    depths, storms = three_storms()
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="TEST")
    catalog_storms = [CatalogStorm(np.array([[depths[i * 4:(i + 1) * 4]]], dtype=np.float32), 0, 0, 1.0,
                                   datetime(2000 + i, 1, 1), 0, 3, max(depths[i * 4:(i + 1) * 4]), 1.0)
                      for i in range(3)]
    catalog = StormCatalog(grid, catalog_storms, 1.0, 1.0, 1.0)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2, 3], [1.0] * 4, 4.0)
    exact = ExactRainfallFrequencyCurve(TranspositionDepthTable.create(
        ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()), "mm")
    periods = [period(3, 4.5 / 12), period(3, 7.5 / 12)]
    from_exact = from_curve(exact, periods)
    from_pairs = analyze(depths, storms, 3, 3, periods, "hand catalog")
    assert exact.arrival_rate == pytest.approx(3, abs=1e-15)
    assert from_exact.source_identity == exact.fingerprint
    for i, value in enumerate(periods):
        assert from_exact.depth(i) == exact.annual_quantile(1 / value)
        assert from_exact.depth(i) == from_pairs.depth(i)
        assert from_exact.hit_fraction(i) == pytest.approx(from_pairs.hit_fraction(i), abs=1e-15)
        assert from_exact.independent_exceedances(i) == pytest.approx(from_pairs.independent_exceedances(i), abs=1e-14)
    assert from_pairs.result_fingerprint != from_exact.result_fingerprint


def test_analyze_independent_exceedances_equal_tail_concentration() -> None:
    # Shares at depth 1 are 3/4, 2/4 and 2/4. The tail concentration (sum u)**2 / sum u**2 is evaluated directly instead.
    depths, storms = three_storms()
    exposure = analyze(depths, storms, 3, 3, [period(3, 7.5 / 12)], "hand catalog")
    shares = [0.75, 0.5, 0.5]
    assert exposure.independent_exceedances(0) == pytest.approx(sum(shares) ** 2 / sum(s * s for s in shares),
                                                                abs=1e-14)


def test_analyze_invalid_pairs_throw() -> None:
    depths, storms = three_storms()
    periods = [10.0]
    with pytest.raises(TypeError):
        analyze(None, storms, 3, 3, periods, "x")
    with pytest.raises(TypeError):
        analyze(depths, None, 3, 3, periods, "x")
    with pytest.raises(ValueError, match="aligned and nonempty"):
        analyze(depths, storms[:5], 3, 3, periods, "x")
    with pytest.raises(ValueError, match="aligned and nonempty"):
        analyze([], [], 3, 3, periods, "x")
    with pytest.raises(ValueError, match="at least one valid placement"):
        analyze(depths, storms, 4, 3, periods, "x")
    with pytest.raises(ValueError, match=r"^storms\b"):
        analyze(depths, storms, 2, 3, periods, "x")
    with pytest.raises(ValueError, match=r"^storm_count\b"):
        analyze(depths, storms, 0, 3, periods, "x")
    negative = list(depths)
    negative[3] = -1
    with pytest.raises(ValueError, match="finite and nonnegative"):
        analyze(negative, storms, 3, 3, periods, "x")
    missing = list(depths)
    missing[3] = math.nan
    with pytest.raises(ValueError, match="finite and nonnegative"):
        analyze(missing, storms, 3, 3, periods, "x")


def test_analyze_invalid_scalars_throw() -> None:
    depths, storms = three_storms()
    with pytest.raises(ValueError, match=r"^arrival_rate\b"):
        analyze(depths, storms, 3, 0, [10.0], "x")
    with pytest.raises(ValueError, match=r"^arrival_rate\b"):
        analyze(depths, storms, 3, math.nan, [10.0], "x")
    with pytest.raises(TypeError):
        analyze(depths, storms, 3, 3, None, "x")
    with pytest.raises(ValueError, match="At least one return period"):
        analyze(depths, storms, 3, 3, [], "x")
    with pytest.raises(ValueError, match="greater than one year"):
        analyze(depths, storms, 3, 3, [1.0], "x")
    with pytest.raises(ValueError, match="greater than one year"):
        analyze(depths, storms, 3, 3, [math.inf], "x")
    with pytest.raises(ValueError, match="source_identity"):
        analyze(depths, storms, 3, 3, [10.0], " ")


def test_from_curve_unequal_exposure_throws() -> None:
    with pytest.raises(ValueError, match="Unequal storm exposure"):
        from_curve(curve(unequal_exposure=True), [10.0])
    with pytest.raises(TypeError):
        from_curve(None, [10.0])


# -- RainfallCatalogExposureResultTests ---------------------------------------------------------------

def hand_result() -> RainfallCatalogExposureResult:
    """The three-storm hand catalog at depth 5 (hit fraction 0.5, two independent exceedances)."""
    depths, storms = three_storms()
    return analyze(depths, storms, 3, 3, [period(3, 4.5 / 12)], "hand catalog")


def test_conversions_use_basin_hit_rate_and_storm_count() -> None:
    # Basin-hit rate 3 x 0.5 = 1.5 events per year; two independent exceedances among three storms.
    result = hand_result()
    # Equivalent record years and effective exceedances are not provided; their inputs stay checked.
    assert result.basin_hit_rate(0) == pytest.approx(1.5, abs=1e-15)
    assert result.independent_exceedances(0) == pytest.approx(2, abs=1e-15)
    assert result.storm_count == 3


def test_copy_rows_has_documented_layout_and_is_detached() -> None:
    result = hand_result()
    first = result.copy_rows()
    first[0, 1] = -1
    second = result.copy_rows()
    assert result.count == 1
    assert second.shape == (1, RainfallCatalogExposureResult.COLUMNS)
    assert second[0, 0] == result.return_period(0)
    assert second[0, 1] == 5
    assert second[0, 7] == result.hit_fraction(0)
    assert second[0, 8] == result.independent_exceedances(0)
    assert result.arrival_rate == 3
    assert result.source_identity == "hand catalog"


def test_result_fingerprint_tracks_inputs() -> None:
    depths, storms = three_storms()
    other = analyze(depths, storms, 3, 4, [period(3, 4.5 / 12)], "hand catalog")
    assert hand_result().result_fingerprint == hand_result().result_fingerprint
    assert hand_result().result_fingerprint != other.result_fingerprint


def test_beyond_catalog_support_reports_no_exposure() -> None:
    # The rarest resolvable annual probability is 1 - exp(-3/12); one million years is far beyond it.
    depths, storms = three_storms()
    result = analyze(depths, storms, 3, 3, [1e6], "hand catalog")
    assert result.statuses[0] == "beyond_catalog_support"
    assert result.depth(0) == 9
    assert result.copy_rows()[0, 6] == 0
    assert math.isnan(result.hit_fraction(0))
    assert math.isnan(result.independent_exceedances(0))
    # Equivalent record years and effective exceedances are not provided.


def test_invalid_index_or_count_throws() -> None:
    result = hand_result()
    with pytest.raises(ValueError, match=r"^index\b"):
        result.depth(1)
    with pytest.raises(ValueError, match=r"^index\b"):
        result.hit_fraction(-1)
    # Equivalent record years and effective exceedances are not provided.
    with pytest.raises(ValueError, match=r"^confidence_level\b"):
        result.beta_intervals(3, 1)
    with pytest.raises(ValueError, match=r"^hit_fraction\b"):
        result.beta_intervals(3, 0.95, 0)
    with pytest.raises(ValueError, match=r"^hit_fraction\b"):
        result.beta_intervals(3, 0.95, 1.5)


# -- RainfallCatalogBetaIntervalsTests ----------------------------------------------------------------

def test_beta_intervals_top_hat_equals_single_rate_beta_on_storm_atoms() -> None:
    # Basin-hit rate 8 x 0.05 = 0.4 events per year.
    depths, storms, atoms = top_hat()
    periods = [5.0, 10, 25]
    exposure = analyze(depths, storms, 40, 8, periods, "top-hat")
    intervals = exposure.beta_intervals(27.5)
    rows = intervals.copy_rows()
    reference = rank_beta_direct(atoms, 0.4, periods, 27.5)
    assert intervals.hit_fraction_rule == "severity_weighted_at_each_depth"
    assert intervals.effective_event_count == 27.5
    assert intervals.confidence_level == 0.95
    assert rows.shape == (3, RainfallCatalogBetaIntervals.COLUMNS) and len(BETA_COLUMNS) == 9
    for i, value in enumerate(periods):
        assert rows[i, 0] == value
        assert rows[i, 1] == reference[i, 1], f"point at {value} years"
        assert rows[i, 2] == reference[i, 2], f"lower at {value} years"
        assert rows[i, 3] == reference[i, 3], f"upper at {value} years"
        assert rows[i, 4] == pytest.approx(reference[i, 4], abs=1e-14), "target probability"
        assert rows[i, 5] == 27.5
        assert rows[i, 6] == pytest.approx(reference[i, 6], abs=1e-13), "lower probability"
        assert rows[i, 7] == pytest.approx(reference[i, 7], abs=1e-13), "upper probability"
        assert rows[i, 8] == pytest.approx(0.05, abs=1e-15)
        assert rows[i, 2] <= rows[i, 1] <= rows[i, 3]


def test_beta_intervals_hand_catalog_uses_the_depths_own_hit_fraction() -> None:
    # Depth 5 with hit fraction 0.5, so the basin-hit rate is 1.5 events per year.
    depths, storms = three_storms()
    value = period(3, 4.5 / 12)
    exposure = analyze(depths, storms, 3, 3, [value], "hand catalog")
    p = 1 + math.log(1 - 1 / value) / 1.5
    beta = stats.beta(4 * p, 4 * (1 - p))  # SciPy as the independent Beta quantile
    rows = exposure.beta_intervals(3).copy_rows()
    # Target event probability 1 - (4.5/12)/0.5 = 0.25.
    assert rows[0, 4] == pytest.approx(0.25, abs=1e-14)
    assert rows[0, 6] == pytest.approx(beta.ppf(0.025), abs=1e-14)
    assert rows[0, 7] == pytest.approx(beta.ppf(0.975), abs=1e-14)
    assert rows[0, 1] == exposure.depth(0)
    assert rows[0, 8] == pytest.approx(0.5, abs=1e-15)


def test_beta_intervals_supplied_hit_fraction_is_used_at_every_depth() -> None:
    # On top-hat storms the severity-weighted fraction is already 0.05.
    depths, storms, _ = top_hat()
    exposure = analyze(depths, storms, 40, 8, [5.0, 10], "top-hat")
    measured = exposure.beta_intervals(30)
    supplied = exposure.beta_intervals(30, 0.95, 0.05)
    halved = exposure.beta_intervals(30, 0.95, 0.025)
    assert supplied.hit_fraction_rule == "supplied_constant"
    a, b, c = measured.copy_rows(), supplied.copy_rows(), halved.copy_rows()
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-13)
    assert c[0, 8] == 0.025
    assert c[0, 4] < a[0, 4], "a smaller hit fraction puts the target at a smaller event probability"


def test_beta_intervals_upper_limit_at_catalog_maximum_is_flagged() -> None:
    # With four effective events the upper limit of a 25-year depth reaches the largest storm.
    depths, storms, _ = top_hat()
    intervals = analyze(depths, storms, 40, 8, [25.0], "top-hat").beta_intervals(4)
    assert intervals.statuses[0] == "finite_empirical_endpoint"
    assert intervals.copy_rows()[0, 3] == 40
    assert intervals.qualification_status == "no_coverage_evidence_for_real_storm_catalogs"


def test_beta_intervals_unavailable_cases_are_named() -> None:
    # 1.2 years is more common than the basin-hit rate can produce; one million years is beyond the catalog.
    depths, storms, _ = top_hat()
    exposure = analyze(depths, storms, 40, 8, [1.2, 10, 1e6], "top-hat")
    resolved = exposure.beta_intervals(30)
    unresolved = exposure.beta_intervals(math.nan)
    rows = unresolved.copy_rows()
    assert resolved.statuses == ("zero_quantile_boundary", "available", "beyond_catalog_support")
    assert unresolved.statuses == ("zero_quantile_boundary", "unresolved_equivalent_count", "beyond_catalog_support")
    assert math.isnan(rows[1, 2]) and math.isnan(rows[1, 3])
    assert rows[1, 1] == exposure.depth(1)


def test_copy_rows_is_detached() -> None:
    depths, storms, _ = top_hat()
    intervals = analyze(depths, storms, 40, 8, [10.0], "top-hat").beta_intervals(30)
    first = intervals.copy_rows()
    first[0, 1] = -1
    assert intervals.copy_rows()[0, 1] != -1
    assert first.shape[1] == RainfallCatalogBetaIntervals.COLUMNS


# -- SerraAnchorVerification (the implemented parts) -------------------------------------------------------

REFERENCE_TOLERANCE = 2e-12
"""Relative tolerance for Normal quantiles, log-space errors and block statistics."""

BETA_PROBABILITY_TOLERANCE = 1e-9
"""Absolute tolerance on Beta event-scale probability limits (Numerics versus SciPy inverse Beta)."""


@lru_cache(maxsize=1)
def anchors() -> dict:
    """The committed SERRA anchors."""
    return json.loads(SERRA_ANCHORS.read_text(encoding="utf-8"))


def doubles(element: object) -> list[float]:
    """Flatten a possibly nested JSON numeric array in declared order; null becomes NaN."""
    if isinstance(element, list):
        return [value for child in element for value in doubles(child)]
    return [math.nan if element is None else float(element)]


def assert_relative(expected: float, actual: float, tolerance: float, label: str) -> None:
    """Agreement relative to ``max(1, |expected|)``."""
    assert abs(expected - actual) <= tolerance * max(1.0, abs(expected)), f"{label}: {actual} != {expected}"


def test_jackknife_matches_serra_raw_monotone_and_enforced_limits() -> None:
    cases = 0
    for row in anchors()["jackknife"]:
        name = row["name"]
        aeps, center = doubles(row["aeps"]), doubles(row["center"])
        actual = RainfallJackknifeIntervals(aeps, center, doubles(row["curves"]), row["deletions"], row["d"],
                                            row["cap"], row["level"])
        rows = actual.copy_rows()
        columns = (("se_log_raw", 3), ("se_log_monotone", 4), ("raw_lower", 5), ("raw_upper", 6),
                   ("enforced_lower", 7), ("enforced_upper", 8))
        # Every ordinate, the unavailable leading ordinate of the tied case included.
        for key, column in columns:
            expected = doubles(row[key])
            for q in range(len(aeps)):
                if math.isnan(expected[q]):
                    assert math.isnan(rows[q, column]), f"{name}[{q}] {key} unavailable"
                else:
                    assert_relative(expected[q], rows[q, column], REFERENCE_TOLERANCE, f"{name}[{q}] {key}")
        cases += 1
    assert cases == 4


def test_top_hat_exposure_matches_serra_hit_rate_and_beta_limits() -> None:
    # Each anchor storm lies on twenty placements, one carrying its depth and nineteen dry (SERRA's hit fraction
    # 0.05). Probability limits are compared with SERRA's; depth limits with the exact inversion of the atoms.
    ledger = anchors()["ledger"]
    storm_depths = doubles(ledger["depths"])
    storms, years, tiles = len(storm_depths), ledger["year_count"], ledger["tile_count"]
    hit_fraction, serra_rate = ledger["p_hit"], ledger["effective_rate"]
    assert hit_fraction == pytest.approx(1.0 / tiles, abs=1e-15), "the anchor world is one tile in twenty"
    pair_depths = [0.0] * (storms * tiles)
    pair_storms = [0] * (storms * tiles)
    for i, depth in enumerate(storm_depths):
        pair_depths[i * tiles + i % tiles] = depth
        for j in range(tiles):
            pair_storms[i * tiles + j] = i
    atoms = sorted(storm_depths)
    assert len(set(atoms)) == storms, "continuous storm depths carry no ties"
    for row in ledger["catalog_beta"]:
        count = float(row["n_events"])
        aeps, lower, upper = doubles(row["aeps"]), doubles(row["p_lower"]), doubles(row["p_upper"])
        periods = [1 / aep for aep in aeps]
        assert_relative(serra_rate, row["lam_eff"], 0, "anchor rate")
        exposure = analyze(pair_depths, pair_storms, storms, storms / float(years), periods,
                           "SERRA anchor world on twenty placements")
        rows = exposure.beta_intervals(count).copy_rows()
        reference = rank_beta_direct(atoms, serra_rate, periods, count)
        for i in range(len(periods)):
            label = f"count {count}, AEP {aeps[i]}"
            assert exposure.hit_fraction(i) == pytest.approx(hit_fraction, abs=1e-14), label + " hit fraction"
            assert_relative(serra_rate, exposure.basin_hit_rate(i), REFERENCE_TOLERANCE, label + " basin-hit rate")
            above = float(sum(1 for depth in atoms if depth > exposure.depth(i)))
            assert exposure.independent_exceedances(i) == pytest.approx(above, abs=1e-9 * above), label + " storms above"
            assert rows[i, 6] == pytest.approx(lower[i], abs=BETA_PROBABILITY_TOLERANCE), label + " lower probability"
            assert rows[i, 7] == pytest.approx(upper[i], abs=BETA_PROBABILITY_TOLERANCE), label + " upper probability"
            assert rows[i, 1] == reference[i, 1], label + " point depth"
            assert rows[i, 2] == reference[i, 2], label + " lower depth"
            assert rows[i, 3] == reference[i, 3], label + " upper depth"
