"""Regional screening and the DST profile checked against their published sources, computed independently here.

- Hosking, J. R. M. and Wallis, J. R. (1997), *Regional Frequency Analysis: An Approach Based on L-Moments*,
  Cambridge University Press, doi:10.1017/CBO9780511529443: the sample L-moment ratios from unbiased probability
  weighted moments (section 2.4), the discordancy measure ``D_i`` (section 3.2.3), its critical values (Table 3.1)
  and the record-length-weighted regional average L-moment ratios (equation 4.3).
- Perica, S. et al. (2013), *NOAA Atlas 14 Volume 9 Version 2.0*, National Weather Service, Silver Spring, Maryland,
  Table 4.5.1 (page 17): the correction factors for constrained daily annual maxima.
- The statement of work for RRFT in the DST, task 4.3, Table 9 ("Default Bootstrap Configuration Settings").

The NumPy formulas below share no code with ``stochastics.frequency.regional`` or RMC.Numerics.
"""

from __future__ import annotations

import numpy as np
import pytest

from frequency.test_regional_screening import _screen, _sites
from stochastics.frequency.dst import DST_ATLAS14_PROFILE, SOW_TABLE9
from stochastics.frequency.ghcn_regional import FIXED_INTERVAL_FACTORS
from stochastics.domain.grow import homogeneity


def _l_ratios(values: np.ndarray) -> tuple[float, float, float]:
    """Sample L-CV, L-skewness and L-kurtosis from the unbiased probability weighted moments b0..b3."""
    x = np.sort(np.asarray(values, dtype=np.float64))
    n = x.size
    j = np.arange(1, n + 1, dtype=np.float64)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    b3 = np.sum((j - 1) * (j - 2) * (j - 3) / ((n - 1) * (n - 2) * (n - 3)) * x) / n
    l1, l2 = b0, 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
    return l2 / l1, l3 / l2, l4 / l2


def _discordancy(ratios: np.ndarray) -> np.ndarray:
    """``D_i = N/3 (u_i - u_bar)^T A^-1 (u_i - u_bar)``, ``A`` the sum of the outer products (H&W section 3.2.3)."""
    n = ratios.shape[0]
    centred = ratios - ratios.mean(axis=0)
    a = centred.T @ centred
    return n / 3.0 * np.einsum("ij,jk,ik->i", centred, np.linalg.inv(a), centred)


@pytest.fixture(scope="module")
def region():
    """A planted region of 15 sites with unequal record lengths and spread L-CVs, and its screening."""
    sites, locations = _sites(np.linspace(0.15, 0.27, 15), seed=29)
    # Unequal record lengths, so the record-length weights of equation 4.3 matter.
    from dataclasses import replace  # noqa: PLC0415

    sites = [replace(s, years=s.years[: 25 + i], values=s.values[: 25 + i]) for i, s in enumerate(sites)]
    return sites, _screen(sites, locations)


def test_discordancy_is_the_hosking_wallis_measure(region) -> None:
    sites, screening = region
    assert [s.site for s in screening.sites] == [s.site for s in sites]
    ratios = np.array([_l_ratios(s.values) for s in sites])
    np.testing.assert_allclose(screening.discordancy, _discordancy(ratios), rtol=1e-9)
    # The measure's own property (H&W section 3.2.3): the average D_i of a region is 1.
    assert np.mean(screening.discordancy) == pytest.approx(1.0, rel=1e-9)


def test_the_regional_average_weights_each_site_by_its_record_length(region) -> None:
    sites, screening = region
    ratios = np.array([_l_ratios(s.values) for s in sites])
    n = np.array([s.values.size for s in sites], dtype=np.float64)
    expected = (n[:, None] * ratios).sum(axis=0) / n.sum()
    np.testing.assert_allclose(screening.regional_average[1:4], expected, rtol=1e-9)
    assert screening.regional_average[0] == 1.0


@pytest.mark.parametrize(("sites", "critical"), [
    (5, 1.333), (6, 1.648), (7, 1.917), (8, 2.140), (9, 2.329), (10, 2.491), (11, 2.632), (12, 2.757),
    (13, 2.869), (14, 2.971), (15, 3.0), (20, 3.0), (60, 3.0)])
def test_discordancy_critical_values_are_table_3_1(sites: int, critical: float) -> None:
    assert homogeneity.discordancy_critical(sites) == pytest.approx(critical, abs=5e-4)


def test_the_screening_flags_sites_above_its_critical_value(region) -> None:
    _, screening = region
    assert screening.discordancy_critical == pytest.approx(3.0, abs=5e-4)  # 15 sites
    flagged = {s.site for s, d in zip(screening.sites, screening.discordancy) if d > screening.discordancy_critical}
    assert set(screening.discordant) == flagged


def test_fixed_interval_factors_are_atlas14_volume9_table_4_5_1() -> None:
    # Table 4.5.1 lists 1.12, 1.04, 1.03, 1.02, 1.01 and 1.00 for 1, 2, 3, 4, 7 and more than 7 days; the GHCN-Daily
    # screening offers the 1- to 4-day durations (24 to 96 hours).
    assert FIXED_INTERVAL_FACTORS == {1: 1.12, 2: 1.04, 3: 1.03, 4: 1.02}


def test_sow_table9_is_the_statement_of_works_table() -> None:
    # Every row of Table 9, as printed (task 4.3, "Default Bootstrap Configuration Settings").
    assert SOW_TABLE9 == {"distribution": "GEV", "realizations": 1000, "output_increments": 100,
                          "upper_confidence_interval": 95, "lower_confidence_interval": 5,
                          "minimum_output_aep": 1e-8, "maximum_output_aep": 0.9, "prng_seed": 12345,
                          "effective_record_length": 150}


def test_the_dst_profile_keeps_the_package_methods() -> None:
    # The settings frequency.dst documents: a solved effective record length (floor 50 years, anchored at AEP 0.001), the
    # package's linked asymptotic-normal sampler with Latin hypercube draws, 10,000 realizations, seed 12345, a 90 %
    # interval, the 39-node ladder and the detected HUC-2 region.
    assert DST_ATLAS14_PROFILE == {"record_length": None, "anchor_aep": 0.001, "realizations": 10000, "seed": 12345,
                                   "confidence_interval_width": 0.9, "probability_ordinates": None, "huc2": None}


def test_the_dst_curve_uses_the_ruled_method(dst_curve) -> None:
    used = dst_curve.record["dst_profile"]["used"]
    assert used["method"] == "LinkedAsymptoticNormal" and used["draw_design"] == "LatinHypercube"
    assert used["record_length_mode"] == "solved" and used["record_length_years"] >= 50.0
    # "used" is the estimate's own record, not the request echoed.
    assert used["realizations"] == dst_curve.record["estimate"]["realizations"]
    assert used["record_length_years"] == dst_curve.record["erl"]["years"]


@pytest.fixture(scope="module")
def dst_curve():
    """The Blakely 72-hour curve through the DST facade, offline (the recorded fixtures of ``test_dst``)."""
    from frequency.test_dst import BLAKELY, FIXTURES  # noqa: PLC0415
    from stochastics.frequency.dst import dst_atlas14_curve  # noqa: PLC0415

    return dst_atlas14_curve(BLAKELY, duration_hours=72.0, cache_dir=FIXTURES, offline=True)


def test_the_regional_curve_defaults_are_the_screening_settings() -> None:
    # The DST regional option's documented settings: the 20 nearest GHCN-Daily gauges with at least
    # 20 complete years, the GEV, a 1,000-realization bootstrap, seed 12345, daily durations only (a sub-daily duration
    # becomes 24 hours with a notice, tested in test_ghcn_regional).
    import inspect  # noqa: PLC0415

    from stochastics.frequency.ghcn_regional import DAILY_DURATIONS_HOURS, regional_curve  # noqa: PLC0415

    defaults = {name: p.default for name, p in inspect.signature(regional_curve).parameters.items()}
    assert (defaults["count"], defaults["min_years"], defaults["distribution"], defaults["realizations"],
            defaults["master_seed"]) == (20, 20, "GEV", 1000, 12345)
    assert DAILY_DURATIONS_HOURS == (24.0, 48.0, 72.0, 96.0)


@pytest.mark.parametrize("count", [10, 15])
def test_a_planted_outlier_is_the_one_site_flagged(count: int) -> None:
    # One site with a far larger L-CV among otherwise alike sites: its independent D_i exceeds the Table 3.1 value
    # and it, alone, is flagged; at 10 sites the critical value is 2.491, at 15 it is 3.
    sites, locations = _sites([0.18] * (count - 1) + [0.45], seed=31)
    screening = _screen(sites, locations)
    independent = _discordancy(np.array([_l_ratios(s.values) for s in sites]))
    critical = {10: 2.491, 15: 3.0}[count]
    assert screening.discordancy_critical == pytest.approx(critical, abs=5e-4)
    expected = {s.site for s, d in zip(sites, independent) if d > critical}
    assert expected == {sites[-1].site}
    assert set(screening.discordant) == expected
