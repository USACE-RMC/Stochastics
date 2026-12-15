"""Beta limits at rare and common AEPs: each limit's AEP read in its own tail, never as one minus a number near one.

With ``U ~ Beta((n + 1)(1 - p), (n + 1) p)`` the annual non-exceedance of a row at AEP ``p``, the limits' AEPs are
``1 - U`` at the two tails, and ``1 - U ~ Beta((n + 1) p, (n + 1)(1 - p))``. Reading that law directly keeps every
digit of a rare limit's AEP (``1 - u_high`` rounds to 0 at AEP 1e-3 and ERL 45). A limit whose AEP itself is not
representable inside (0, 1), for example ``1 - 6.7e-31`` at AEP 0.999, is reported ``unresolved_beta_quantiles``, as
documented, instead of raising.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import EventTable
from stochastics.postprocess.uncertainty.beta import (
    annual_beta_aep_quantiles,
    annual_beta_limit_aeps,
    annual_beta_quantiles,
    beta_limits_at_erl,
)

GRID = np.array([0.999, 0.99, 0.9, 0.5, 0.1, 0.01, 1e-3, 1e-4, 1e-6])
"""The grid of the reported case."""

TINY = np.finfo(np.float64).tiny


def _curve(grid=GRID):
    """A stratified-annual single pass whose AEP grid reaches 1e-6."""
    rng = np.random.default_rng(8)
    n = 20000
    table = EventTable.from_arrays(rng.exponential(1.0, n), np.full(n, 1.0 / n), targets=["Dam/Outflow"],
                                   lambda_basin=3.0)
    curve = assemble(table, measures.StratifiedAnnual(), aeps=grid, levels=np.linspace(0.0, 16.0, 161))
    return curve.realizations[0][0]


def test_the_reported_case_cancels_in_the_old_formula() -> None:
    # The failing case as reported: one minus the non-exceedance quantile is exactly 0 or 1.
    hi = np.asarray(annual_beta_quantiles(0.95, GRID, 45.0))
    lo = np.asarray(annual_beta_quantiles(0.05, GRID, 45.0))
    assert ((1 - hi) == 0.0)[GRID <= 1e-3].all()
    assert (1 - lo)[0] == 1.0


@pytest.mark.parametrize("erl", [30.0, 45.0, 100.0])
def test_aep_side_quantiles_equal_scipy_wherever_representable(erl: float) -> None:
    for q in (0.05, 0.95):
        ours = np.asarray(annual_beta_aep_quantiles(q, GRID, erl))
        reference = stats.beta.ppf(q, (erl + 1) * GRID, (erl + 1) * (1 - GRID))
        representable = (reference > TINY) & (reference < 1.0)
        np.testing.assert_allclose(ours[representable], reference[representable], rtol=1e-11)
        # Where the true quantile underflows or rounds to 1 the value is NaN, 0 or 1: never a wrong finite number.
        assert np.all(~np.isfinite(ours[~representable]) | np.isin(ours[~representable], (0.0, 1.0)))


@pytest.mark.parametrize("erl", [30.0, 45.0])
def test_limits_at_rare_aeps_are_reported_not_raised(erl: float) -> None:
    limits = beta_limits_at_erl(_curve(), measures.StratifiedAnnual(), erl_years=erl, aeps=GRID)
    rare = stats.beta.ppf(0.05, (erl + 1) * GRID, (erl + 1) * (1 - GRID))
    common = stats.beta.ppf(0.95, (erl + 1) * GRID, (erl + 1) * (1 - GRID))
    resolvable = (rare > TINY) & (common < 1.0)
    statuses = np.asarray(limits.statuses)
    assert np.all(statuses[~resolvable] == "unresolved_beta_quantiles")
    assert np.all(np.isnan(limits.lower[~resolvable])) and np.all(np.isnan(limits.upper[~resolvable]))
    assert np.all(np.isin(statuses[resolvable], ("available", "finite_empirical_endpoint")))
    np.testing.assert_allclose(limits.aep_rare[resolvable], rare[resolvable], rtol=1e-11)
    np.testing.assert_allclose(limits.aep_common[resolvable], common[resolvable], rtol=1e-11)
    # AEP 1e-3 resolves now at both record lengths: its rare limit is far below the old formula's exact zero.
    assert resolvable[GRID == 1e-3].all() and statuses[GRID == 1e-3][0] != "unresolved_beta_quantiles"


def test_the_common_end_at_aep_0999_is_unresolved_not_raised() -> None:
    limits = beta_limits_at_erl(_curve(), measures.StratifiedAnnual(), erl_years=45.0, aeps=GRID)
    assert limits.statuses[0] == "unresolved_beta_quantiles"
    assert np.isnan(limits.lower[0]) and np.isnan(limits.upper[0])


@pytest.mark.parametrize(("erl", "aep"), [(1000.0, 0.9999), (200.0, 0.999), (45.0, 0.99)])
def test_a_common_limit_near_one_keeps_its_digits(erl: float, aep: float) -> None:
    # At very common AEPs the common limit's AEP is near 1: it is one minus the small non-exceedance quantile, which
    # keeps it strictly below 1 where the exceedance-side inverse would round it to 1.
    grid = np.array([aep, 0.5, 0.1])
    limits = beta_limits_at_erl(_curve(grid), measures.StratifiedAnnual(), erl_years=erl, aeps=grid)
    tail = (1.0 - 0.90) / 2.0
    expected = 1.0 - stats.beta.ppf(tail, (erl + 1) * (1 - grid), (erl + 1) * grid)
    assert expected[0] < 1.0 and limits.statuses[0] != "unresolved_beta_quantiles"
    np.testing.assert_allclose(1.0 - limits.aep_common, 1.0 - expected, rtol=1e-11)


def test_ordinary_aeps_keep_their_limits_to_rounding() -> None:
    # Away from the tails the new read equals 1 - u to rounding: the limits move only at the last digits.
    grid = np.array([0.5, 0.2, 0.1, 0.05, 0.02])
    limits = beta_limits_at_erl(_curve(grid), measures.StratifiedAnnual(), erl_years=45.0, aeps=grid)
    old_common = 1.0 - np.asarray(annual_beta_quantiles(0.05, grid, 45.0))
    old_rare = 1.0 - np.asarray(annual_beta_quantiles(0.95, grid, 45.0))
    np.testing.assert_allclose(limits.aep_common, old_common, rtol=0, atol=4e-16)
    np.testing.assert_allclose(limits.aep_rare, old_rare, rtol=0, atol=4e-16)
    assert all(s in ("available", "finite_empirical_endpoint") for s in limits.statuses)


@pytest.mark.parametrize("erl", [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 100.0, 500.0])
@pytest.mark.parametrize("q", [0.05, 0.25, 0.75, 0.95, 0.995])
def test_every_finite_limit_aep_is_right_or_it_is_unresolved(erl: float, q: float) -> None:
    # Short records and upper quantiles of a tiny first shape, where RMC.Numerics 2.3.0's Beta inverse is not
    # accurate, give NaN; every finite value agrees with scipy, and none is subnormal.
    aeps = np.logspace(-10, np.log10(0.99), 60)
    ours = annual_beta_limit_aeps(q, aeps, erl)
    reference = stats.beta.ppf(q, (erl + 1) * aeps, (erl + 1) * (1 - aeps))
    finite = np.isfinite(ours) & (ours > 0.0) & (ours < 1.0)
    assert not np.any(finite & (ours < TINY))
    # A short record's small limits come from the 1 - u fallback (at least 1e-9), accurate to under about 1e-7.
    tolerance = np.where((erl < 20.0) & (reference < 1e-6), 1e-7, 1e-8)
    assert np.all(np.abs(ours[finite] / reference[finite] - 1.0) <= tolerance[finite])
    if erl < 20.0:  # the fallback keeps every limit from 1e-9 to 1e-6; under 1e-9 an untrusted limit is NaN
        assert np.all(finite[(reference >= 1e-9) & (reference < 1e-6)])
    if erl >= 20.0:  # outside the untrusted region nothing representable is given up
        representable = (reference > TINY) & (reference < 1.0) & ((reference <= 0.5) | (1.0 - reference > 1e-15))
        assert np.all(finite[representable])


def test_short_record_upper_quantiles_of_tiny_shapes_are_unresolved() -> None:
    # The reviewer's case: RMC.Numerics returns 1.50e-113 where the quantile is 1.53e-112.
    assert np.isnan(annual_beta_aep_quantiles(0.95, 1e-4, 1.0))
    limits = beta_limits_at_erl(_curve(), measures.StratifiedAnnual(), erl_years=1.0, aeps=np.array([1e-4, 0.1]))
    assert limits.statuses[0] == "unresolved_beta_quantiles" and np.isnan(limits.aep_common[0])
    assert limits.statuses[1] != "unresolved_beta_quantiles"


def test_a_subnormal_limit_aep_is_unresolved() -> None:
    # The reviewer's case: RMC.Numerics returns 1.5e-323 for the rare limit at AEP 1e-5, ERL 500, level 0.95.
    limits = beta_limits_at_erl(_curve(np.array([1e-5, 0.1])), measures.StratifiedAnnual(), erl_years=500.0,
                                aeps=np.array([1e-5, 0.1]), level=0.95)
    assert limits.statuses[0] == "unresolved_beta_quantiles" and np.isnan(limits.aep_rare[0])


def test_a_short_record_keeps_a_common_limit_the_fallback_gives_accurately() -> None:
    # The re-check's case: ERL 10, q 0.95, AEP 3e-4; the exceedance side is untrusted, 1 - u is about 1e-7 and accurate.
    ours = annual_beta_limit_aeps(0.95, [3e-4], 10.0)[0]
    assert np.isfinite(ours)
    assert ours == pytest.approx(stats.beta.ppf(0.95, 11 * 3e-4, 11 * (1 - 3e-4)), rel=1e-6)


def test_the_guard_is_calibrated_to_the_loaded_rmc_numerics() -> None:
    # The untrusted region was measured against RMC.Numerics 2.3.0; another release must be measured again (and the
    # guard removed once its Beta inverse is accurate for small shapes).
    from pynumerics import NUMERICS_VERSION  # noqa: PLC0415

    from stochastics.postprocess.uncertainty import beta  # noqa: PLC0415

    assert str(NUMERICS_VERSION).split(".")[:3] == beta._CALIBRATED_NUMERICS.split("."), (
        f"RMC.Numerics {NUMERICS_VERSION} is loaded; re-measure the Beta guard measured against "
        f"{beta._CALIBRATED_NUMERICS}.")
