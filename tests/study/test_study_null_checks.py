"""The n-year null of the report's graded checks: draws of the SST's own years, the exceedance-share deviance and min-p families."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.study.sst_steps import null_checks as N


def test_the_null_years_are_one_reproducible_matrix_apart_from_the_field_test_stream():
    # Act
    first = N.null_years(7, 500, 45, 200)
    second = N.null_years(7, 500, 45, 200)
    field = np.random.default_rng(7).integers(0, 500, size=(200, 45))

    # Assert
    assert first.shape == (200, 45) and first.min() >= 0 and first.max() < 500
    assert np.array_equal(first, second)
    assert not np.array_equal(first, field)


def test_the_deviance_is_zero_at_the_sst_shares_and_grows_away_from_them():
    # Arrange: a record whose share above each depth is exactly the SST's.
    p = np.array([0.4, 0.2, 0.1])
    record = np.array([[2.5] * 2 + [3.5] * 1 + [4.5] * 1 + [1.0] * 6])
    shallow = np.array([[1.0] * 10])

    # Act
    on, off = N.exceedance_deviance(record, p, (2.0, 3.0, 4.0)), N.exceedance_deviance(shallow, p, (2.0, 3.0, 4.0))

    # Assert
    assert on[0] == pytest.approx(0.0, abs=1e-12)
    assert off[0] > 10.0


def test_a_record_above_a_depth_the_sst_never_reaches_is_infinitely_far():
    # Act
    found = N.exceedance_deviance(np.array([[5.0, 1.0]]), np.array([0.5, 0.2, 0.0]), (2.0, 3.0, 4.0))

    # Assert
    assert np.isinf(found[0])


def test_records_drawn_from_the_sst_itself_fail_the_shape_test_about_one_time_in_twenty():
    # Arrange: the null does not depend on the record, so one null serves every record.
    rng = np.random.default_rng(3)
    simulated = rng.gamma(4.0, 0.6, 20_000)
    draws = N.null_years(11, simulated.size, 45, 1000)
    _, null = N.shape_test(simulated[:45], simulated, draws)
    records = simulated[rng.integers(0, simulated.size, (400, 45))]

    # Act
    p = [float(np.mean(null >= N.shape_test(r, simulated, draws[:1])[0])) for r in records]

    # Assert
    assert 0.02 < float(np.mean(np.array(p) < 0.05)) < 0.09


def test_a_catalog_too_thin_near_two_inches_fails_the_shape_test():
    # Arrange: the SST's years rarely pass 2 in, the record's usually do.
    rng = np.random.default_rng(5)
    simulated = rng.gamma(4.0, 0.35, 20_000)
    record = rng.gamma(4.0, 0.6, 45)
    draws = N.null_years(11, simulated.size, 45, 400)

    # Act
    observed, null = N.shape_test(record, simulated, draws)

    # Assert
    assert float(np.mean(null >= observed)) < 0.01


def test_min_p_reads_each_item_and_the_family_from_the_same_draws():
    # Arrange: four items; the observed values sit at the null's median except one far out.
    rng = np.random.default_rng(1)
    null = rng.standard_normal((1000, 4))
    typical = np.median(null, axis=0)
    extreme = typical.copy()
    extreme[2] = 4.0

    # Act
    p_typical, family_typical = N.min_p(typical, null)
    p_extreme, family_extreme = N.min_p(extreme, null)

    # Assert
    assert np.allclose(p_typical, 0.5, atol=0.05) and family_typical > 0.5
    assert p_extreme[2] < 0.01 and family_extreme < 0.05
    assert family_extreme >= p_extreme[2]


def test_min_p_skips_an_item_without_a_value():
    # Arrange
    null = np.random.default_rng(2).standard_normal((500, 3))
    observed = np.array([0.0, np.nan, 0.0])

    # Act
    p, family = N.min_p(observed, null)

    # Assert
    assert np.isnan(p[1]) and np.isfinite(family)


def test_min_p_of_no_item_is_not_a_number():
    # Act
    p, family = N.min_p(np.array([np.nan]), np.zeros((10, 1)))

    # Assert
    assert np.isnan(family)


def test_the_min_p_family_holds_its_level_under_the_null_for_correlated_items():
    # Arrange: six items sharing a common factor; records drawn from the same law as the null.
    rng = np.random.default_rng(9)

    def draw(size):
        common = rng.standard_normal((size, 1))
        return 0.7 * common + 0.7 * rng.standard_normal((size, 6))

    null = draw(2000)

    # Act
    families = [N.min_p(record, null)[1] for record in draw(600)]

    # Assert: about 5 % of null records fall below 0.05.
    assert 0.02 < float(np.mean(np.array(families) < 0.05)) < 0.09
