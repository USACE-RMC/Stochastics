"""stochastics.domain in its SLAM-compatible mode reproduces SLAM-SIGSIM's own outputs on the synthetic fixture.

The reference (``reference/slam_reference.npz`` and ``.json``) is what SLAM-SIGSIM's stage scripts wrote
when slam-plugin's action logic drove them on the fixture (``reference/README.md``). Every array is
asserted equal bit for bit, NaN for NaN, except the quantities below, each held to the tightest tolerance
that holds on the fixture:

- The sample L-moments. The package computes them with RMC.Numerics (``Statistics.LinearMoments``, the
  probability-weighted-moment form) while SLAM used its own estimators, so the same composite gives values
  that differ by rounding only. ``l1`` is ``sum / n`` in both: exact for the LMC fields (both sums are
  sequential) and within 1 ulp in the bootstrap (SLAM's sum there is NumPy's pairwise sum). ``l2`` (20 ulps)
  and the L-CV ``l2 / l1`` (40 ulps) come from a weighted sum whose weights change sign, so both forms lose
  about one decimal digit to cancellation over the 31 basin cells. ``t3`` and ``t4`` are compared in
  absolute terms (1.2e-14 and 4.8e-14): Numerics forms them as ``2 (3 b2 - b0) / (2 b1 - b0) - 3`` and
  ``5 (2 (2 b3 - 3 b2) + b0) / (2 b1 - b0) + 6``, so their rounding error is a few ulps of 3 and 6 (an ulp
  of 4 is 8.9e-16) magnified by the cancellation in ``2 b1 - b0`` (about 1 / L-CV, here about 10), whatever
  the size of ``t3`` or ``t4`` itself (as small as 7e-5 here, where a relative bound means nothing).
- Every p-value, pass flag, anchor pick and domain outline downstream of those L-moments is still bit for
  bit: no bootstrap value lies between the SLAM and the Numerics value of any anchor's statistic.
- The EPSG:6933 areas of SIM domains and the ratios built on them (relative 1e-12): PROJ's projection goes
  through the platform's ``sin`` and ``log``, so the projected vertices differ from the Linux reference by
  a few units in the last place on other platforms; the outlines themselves are bit for bit. The SIG area
  attribute is compared at the 15 significant digits SLAM's shapefile field keeps.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("shapely")
pytest.importorskip("pyproj")

import shapely  # noqa: E402

from domain import slam_fixture as fixture  # noqa: E402
from stochastics.domain import (  # noqa: E402
    bootstrap_l_moments,
    build_transposition_domains,
    coarsen,
    coarsening_factor,
    fill_in_domain_gaps,
    read_watershed,
    search_window,
    significance_domains,
    similarity_domains,
    similarity_p_values,
    watershed_average_precipitation,
)

REFERENCE = Path(__file__).resolve().parent / "reference"
AREA_BAND = 1e-12
FIELD_L1_ULPS = 0
BOOTSTRAP_L1_ULPS = 1
L2_ULPS = 20
L_CV_ULPS = 40
L_SKEWNESS_ABSOLUTE = 1.2e-14
L_KURTOSIS_ABSOLUTE = 4.8e-14


def _digest(array: np.ndarray) -> str:
    """Return the reference's digest: SHA-256 of dtype, shape and little-endian C-order bytes."""
    value = np.ascontiguousarray(array)
    value = value.astype(value.dtype.newbyteorder("<"))
    return hashlib.sha256(f"{value.dtype.str}{value.shape}".encode() + value.tobytes()).hexdigest()


def _nanoseconds(stamps: np.ndarray) -> np.ndarray:
    """Return datetime64 values as SLAM stores them: float64 nanoseconds since 1970, NaN for NaT."""
    values = stamps.astype("datetime64[ns]").astype(np.int64).astype(np.float64)
    values[np.isnat(stamps)] = np.nan
    return values


def _day_numbers(days: np.ndarray) -> np.ndarray:
    """Return datetime64[D] values as SLAM's file_days: float64 YYYYMMDD, NaN for NaT."""
    values = np.full(days.shape, np.nan)
    present = ~np.isnat(days)
    values[present] = [float(str(day).replace("-", "")) for day in days[present]]
    return values


class _Day:
    """One fixture day in the shape ``build_transposition_domains`` reads."""

    def __init__(self, rainrate: np.ndarray) -> None:
        self.latitude = fixture.LATITUDE
        self.longitude = fixture.LONGITUDE
        self.rainrate = rainrate


def _read_day(day: np.datetime64) -> _Day:
    year = int(str(day)[:4])
    index = int((day - np.datetime64(f"{year}-01-01")) / np.timedelta64(1, "D"))
    return _Day(fixture.daily_precipitation(year, index))


def _all_days() -> list[np.datetime64]:
    return [day for year in fixture.YEARS for day in fixture.days(year)]


@pytest.fixture(scope="module")
def reference() -> tuple[dict[str, np.ndarray], dict[str, object]]:
    with np.load(REFERENCE / "slam_reference.npz") as data:
        arrays = {name: data[name] for name in data.files}
    return arrays, json.loads((REFERENCE / "slam_reference.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def watershed():
    return read_watershed(fixture.WATERSHED)


@pytest.fixture(scope="module")
def mean_run(watershed):
    return build_transposition_domains(_all_days(), _read_day, watershed, mode="SIM", values=[4, 2], composite="mean",
                                       compatibility="slam-compatible")


def _equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert equal shapes and values bit for bit, NaN where the reference has NaN."""
    np.testing.assert_array_equal(actual, expected)


def _within_ulps(actual: np.ndarray, expected: np.ndarray, ulps: int) -> None:
    """Assert NaN where the reference has NaN and at most ``ulps`` units in the last place elsewhere."""
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    present = ~np.isnan(expected)
    assert np.all(np.sign(actual[present]) == np.sign(expected[present]))
    distance = np.abs(actual[present].view(np.int64) - expected[present].view(np.int64))
    assert distance.max(initial=0) <= ulps


def _within_absolute(actual: np.ndarray, expected: np.ndarray, tolerance: float) -> None:
    """Assert NaN where the reference has NaN and an absolute difference of at most ``tolerance`` elsewhere."""
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    present = ~np.isnan(expected)
    assert np.abs(actual[present] - expected[present]).max(initial=0.0) <= tolerance


def test_fixture_is_the_one_the_reference_ran(reference) -> None:
    assert fixture.record_digest() == reference[1]["fixture_digest"]


def test_pp2wap_masks_and_averages(reference, watershed, mean_run) -> None:
    arrays, record = reference
    for year in fixture.YEARS:
        days, filled = fill_in_domain_gaps([fixture.daily_precipitation(year, index)
                                            for index in range(fixture.DAYS_PER_YEAR)])
        assert filled == record[f"pp2wap_filled_files_{year}"]
        averages = watershed_average_precipitation(np.concatenate(days), fixture.LATITUDE, fixture.LONGITUDE, watershed)
        assert averages.values.dtype.str == record[f"pp2wap_wap_dtype_{year}"]
        assert _digest(averages.values) == record[f"pp2wap_wap_digest_{year}"]
        _equal(averages.values[:24], arrays[f"pp2wap_wap_day0_{year}"])
        _equal(averages.mask.values, arrays[f"pp2wap_mask_{year}"])
        _equal(averages.mask.latitude, arrays[f"pp2wap_mask_latitude_{year}"])
        _equal(averages.mask.longitude, arrays[f"pp2wap_mask_longitude_{year}"])
        assert averages.recovered_anchors == 2
        _equal(mean_run.placement_masks[year].values, arrays[f"pp2wap_mask_{year}"])


def test_amc_annual_maxima(reference, mean_run) -> None:
    arrays, _ = reference
    assert [item.year for item in mean_run.annual_maxima] == list(fixture.YEARS)
    for item in mean_run.annual_maxima:
        _equal(item.depth, arrays[f"amc_WAP_{item.year}"][0])
        _equal(_nanoseconds(item.window_start), arrays[f"amc_WAM_start_{item.year}"][0])
        _equal(_nanoseconds(item.window_end), arrays[f"amc_WAM_end_{item.year}"][0])
        _equal(_day_numbers(item.file_days), arrays[f"amc_file_days_{item.year}"][0])


def test_lmc_moments_and_storms(reference, mean_run) -> None:
    arrays, record = reference
    assert list(mean_run.dropped_years) == record["lmc_dropped_years"]
    assert mean_run.filled_days["lmc"] == record["lmc_filled_files"]
    _equal(mean_run.moments_mask.values, arrays["lmc_mask"])
    for method in ("mean", "median"):
        field = mean_run.l_moments.composite(method)
        _within_ulps(field.l_location, arrays[f"lmc_{method}_l1"], FIELD_L1_ULPS)
        _within_ulps(field.l_coefficient_of_variation, arrays[f"lmc_{method}_lcv"], L_CV_ULPS)
        _within_absolute(field.l_skewness, arrays[f"lmc_{method}_l3"], L_SKEWNESS_ABSOLUTE)
        _within_absolute(field.l_kurtosis, arrays[f"lmc_{method}_l4"], L_KURTOSIS_ABSOLUTE)
    storms = mean_run.watershed_maxima
    _equal(storms.values, arrays["lmc_wsam_precipitation"])
    _equal(_nanoseconds(storms.stamps), arrays["lmc_wsam_hours"])
    _equal(storms.latitude, arrays["lmc_wsam_latitude"])
    _equal(storms.longitude, arrays["lmc_wsam_longitude"])


def _check_test(bootstrap, p_values, mask, arrays, record, label) -> None:
    # The reference keeps the first 20 trials in full and a digest of SLAM's values; Numerics' values are not
    # SLAM's bit for bit, so the digest is not compared.
    assert bootstrap.metadata == {"generator": "RandomState", "master_seed": 42, "stream": None, "seed": 42}
    assert bootstrap.excluded_trials == 0 and p_values.excluded_trials == 0
    head, expected = bootstrap.values[:, :20], arrays[f"{label}_bootstrap_head"]
    _within_ulps(head[0], expected[0], BOOTSTRAP_L1_ULPS)
    _within_ulps(head[1], expected[1], L2_ULPS)
    _within_absolute(head[2], expected[2], L_SKEWNESS_ABSOLUTE)
    _within_absolute(head[3], expected[3], L_KURTOSIS_ABSOLUTE)
    _within_ulps(head[4], expected[4], L_CV_ULPS)
    _equal(mask.values, arrays[f"{label}_mask"])
    for name, values in (("l1pval", p_values.l_location), ("lcvpval", p_values.l_coefficient_of_variation),
                         ("l3pval", p_values.l_skewness), ("l4pval", p_values.l_kurtosis),
                         ("pval_sum", p_values.total)):
        _equal(values, arrays[f"{label}_{name}"])


def _check_similarity(domains, arrays, record, label) -> None:
    expected = record[f"{label}_domains"]
    assert sorted(float(size) for size in expected) == [domain.size_multiplier for domain in domains]
    for domain in domains:
        key = format(domain.size_multiplier, "g")
        reference_domain = expected[key]
        assert domain.geometry.equals_exact(shapely.from_wkt(reference_domain["wkt"]), 0)
        assert shapely.to_wkt(domain.geometry, rounding_precision=-1) == reference_domain["wkt"]
        attributes = reference_domain["attributes"]
        assert domain.properties["mode"] == attributes["mode"] == "SIM"
        assert domain.properties["area_mult"] == attributes["area_mult"]
        assert domain.properties["area_km2"] == pytest.approx(attributes["area_km2"], rel=AREA_BAND)
        assert domain.properties["area_ratio"] == pytest.approx(attributes["area_ratio"], rel=AREA_BAND)
        _equal(domain.anchor_order, arrays[f"{label}_{key}_anchor_order"])
        _equal(domain.anchor_p_values, arrays[f"{label}_{key}_anchor_pvals"])
        assert not domain.heap_exhausted


def test_clmpv_mean_similarity(reference, mean_run) -> None:
    arrays, record = reference
    label = "clmpv_mean_SIM"
    assert mean_run.filled_days["clmpv"] == record[f"{label}_reference_filled"]
    _check_test(mean_run.bootstrap, mean_run.p_values, mean_run.test_mask, arrays, record, label)
    _check_similarity(mean_run.similarity, arrays, record, label)


def test_clmpv_median_similarity(reference, watershed, mean_run) -> None:
    arrays, record = reference
    label = "clmpv_median_SIM"
    bootstrap = bootstrap_l_moments(mean_run.watershed_maxima, "median", compatibility="slam-compatible")
    p_values = similarity_p_values(mean_run.l_moments.median, bootstrap)
    _check_test(bootstrap, p_values, mean_run.test_mask, arrays, record, label)
    domains = similarity_domains(p_values, mean_run.latitude, mean_run.longitude, mean_run.test_mask,
                                 watershed.area_square_kilometres, [3])
    _check_similarity(domains, arrays, record, label)


def test_clmpv_mean_significance(reference, mean_run) -> None:
    arrays, record = reference
    label = "clmpv_mean_SIG"
    _check_test(mean_run.bootstrap, mean_run.p_values, mean_run.test_mask, arrays, record, label)
    test = significance_domains(mean_run.p_values, mean_run.latitude, mean_run.longitude, mean_run.test_mask,
                                [0.05, 0.25], compatibility="slam-compatible")
    for name, values in (("l1pass", test.l_location_pass), ("lCVpass", test.l_coefficient_of_variation_pass),
                         ("l3pass", test.l_skewness_pass), ("l4pass", test.l_kurtosis_pass),
                         ("PassFlag", test.pass_flag), ("pass_count", test.pass_count)):
        _equal(values, arrays[f"{label}_{name}"])
    expected_connected = arrays[f"{label}_PF_contig"]
    _equal(test.connected_pass, expected_connected)
    assert np.array_equal(np.signbit(test.connected_pass), np.signbit(expected_connected))
    for domain in test.domains:
        reference_domain = record[f"{label}_domains"][format(domain.significance_level, "g")]
        assert shapely.to_wkt(domain.geometry, rounding_precision=-1) == reference_domain["wkt"]
        attributes = reference_domain["attributes"]
        assert domain.properties["GSL"] == attributes["GSL"]
        # The reference reads the area back from SLAM's shapefile, whose DBF field keeps 15 significant digits.
        assert domain.properties["area"] == pytest.approx(attributes["area"], rel=1e-14)
        assert domain.properties["original_polygons"] == attributes["original_p"]
        assert domain.properties["mode"] == attributes["mode"] == "SIG"


def test_pipeline_significance_mode_matches_the_stage_call(mean_run, watershed) -> None:
    run = build_transposition_domains(_all_days(), _read_day, watershed, mode="SIG", values=[0.05, 0.25],
                                      compatibility="slam-compatible")
    assert run.similarity == ()
    direct = significance_domains(mean_run.p_values, mean_run.latitude, mean_run.longitude, mean_run.test_mask,
                                  [0.05, 0.25], compatibility="slam-compatible")
    _equal(run.significance.pass_count, direct.pass_count)


def test_aorc_to_daily_nc_grid_steps(reference, watershed) -> None:
    arrays, record = reference
    window = search_window(fixture.LATITUDE, fixture.LONGITUDE, watershed.bounds, 1.0)
    assert [window[0].start, window[0].stop, window[1].start, window[1].stop] == record["search_window"]
    latitude, longitude = fixture.LATITUDE[window[0]], fixture.LONGITUDE[window[1]]
    factor = coarsening_factor(latitude, 40)
    assert factor == record["coarsening_factor"]
    day = fixture.daily_precipitation(fixture.YEARS[0], 0)[:, window[0], window[1]]
    for reducer in ("mean", "sum", "max"):
        values, coarse_latitude, coarse_longitude = coarsen(day, latitude, longitude, factor, reducer)
        _equal(values, arrays[f"coarsen_{reducer}"])
        _equal(coarse_latitude, arrays[f"coarsen_{reducer}_latitude"])
        _equal(coarse_longitude, arrays[f"coarsen_{reducer}_longitude"])
