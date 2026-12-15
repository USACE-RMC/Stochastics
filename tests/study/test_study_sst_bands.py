"""The bands of an SST study's curves: the storm-rate interval with c and the overlap curve, or the annual Beta."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from stochastics.study.sst_steps import tables


def curve() -> np.ndarray:
    """A survival at the bin edges: an exponential tail of mean 1.2 in."""
    depths = np.arange(4000) * tables.BIN_IN
    return np.exp(-depths / 1.2)


AEPS = np.array([0.95, 0.5, 0.1, 0.02])


def test_the_rate_band_reads_the_gamma_limits_back_through_the_curve():
    # Arrange
    from stochastics.postprocess.uncertainty.rate import storm_rate_aep_quantiles

    # Act
    lower, upper = tables.rate_band_limits(curve(), 20.0, AEPS, 116.0, 1.16)

    # Assert
    common = storm_rate_aep_quantiles(0.95, AEPS, 116.0, 1.16)
    rare = storm_rate_aep_quantiles(0.05, AEPS, 116.0, 1.16)
    np.testing.assert_array_equal(lower, tables.quantiles_at(curve(), 20.0, common))
    np.testing.assert_array_equal(upper, tables.quantiles_at(curve(), 20.0, rare))
    assert np.all(lower <= tables.quantiles_at(curve(), 20.0, AEPS)) and np.all(upper >= tables.quantiles_at(curve(), 20.0, AEPS))


def test_the_rate_band_is_narrower_than_the_beta_at_the_same_record():
    rate = tables.rate_band_limits(curve(), 20.0, AEPS[:2], 45.0, 1.0)
    beta = tables.band_limits(curve(), 20.0, AEPS[:2], 45)
    assert np.all(rate[1] - rate[0] < beta[1] - beta[0])


def test_the_overlap_factors_scale_each_aeps_record():
    one = tables.rate_band_limits(curve(), 20.0, AEPS[2:3], 200.0, 1.0)
    factored = tables.rate_band_limits(curve(), 20.0, AEPS[2:3], 100.0, 1.0, factors=np.array([2.0]))
    np.testing.assert_array_equal(one[0], factored[0])
    np.testing.assert_array_equal(one[1], factored[1])


def test_the_beta_band_is_unchanged_at_its_default_level():
    lower, upper = tables.band_limits(curve(), 20.0, AEPS, 45)
    again = tables.band_limits(curve(), 20.0, AEPS, 45, None, 0.90)
    np.testing.assert_array_equal(lower, again[0])
    np.testing.assert_array_equal(upper, again[1])
    wider = tables.band_limits(curve(), 20.0, AEPS, 45, None, 0.95)
    assert np.all(wider[1] >= upper)


def write_overlap(folder) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = ["# generator: test", "law,scale,aep,graded,level_in,kappa,kappa_bar,c"]
    for aep, kappa in ((0.99, 0.9), (0.95, 0.6), (0.5, 0.4), (0.05, 0.2), (0.001, 0.05)):
        rows.append(f"exposure,BA,{aep},true,1,{kappa},0.4,1.1")
    (folder / "overlap.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.mark.parametrize(("tail", "expected"), [("hold", [0.4 / 0.6, 1.0, 0.4 / 0.2]), ("read", [0.4 / 0.9, 1.0, 0.4 / 0.05])])
def test_the_overlap_curve_holds_or_reads_outside_the_graded_aeps(tmp_path, tail, expected):
    # Arrange
    write_overlap(tmp_path / "tables")
    study = SimpleNamespace(tables=tmp_path / "tables")

    # Act
    factors = tables.OverlapCurve(study, tail).factors("exposure", "BA", np.array([0.99, 0.5, 0.001]))

    # Assert
    np.testing.assert_allclose(factors, expected, rtol=1e-12)


def test_a_scale_without_an_overlap_curve_reads_a_factor_of_one(tmp_path):
    write_overlap(tmp_path / "tables")
    factors = tables.OverlapCurve(SimpleNamespace(tables=tmp_path / "tables"), "hold").factors("seasonal", "BA", AEPS)
    np.testing.assert_array_equal(factors, np.ones(AEPS.size))


def test_the_annual_beta_band_keeps_the_far_tail_where_one_minus_a_quantile_cancels():
    # Arrange: at an ERL of 45, 1 - u_high is exactly 0 for AEPs at or below about 2e-3
    from stochastics.postprocess.uncertainty.beta import annual_beta_quantiles

    aeps = np.array([1e-2, 1e-3, 1.08e-4])
    cancelled = 1.0 - np.asarray(annual_beta_quantiles(0.95, aeps, 45), dtype=np.float64)

    # Act
    lower, upper = tables.band_limits(curve(), 20.0, aeps, 45)

    # Assert: the far tail no longer rounds to AEP 0, so each limit is read where the curve has it
    assert (cancelled[1:] == 0.0).all()
    assert np.isfinite(lower).all() and np.isfinite(upper).all() and (upper >= lower).all()


def test_an_unresolved_beta_limit_is_left_missing_not_read_as_the_curves_top(monkeypatch):
    # Arrange: the limit AEP unresolved at one AEP (an ERL under 20 in the far tail)
    real = tables.annual_beta_limit_aeps

    def unresolved(probability, aeps, years):
        out = np.array(real(probability, aeps, years), dtype=np.float64)
        out[-1] = np.nan
        return out

    monkeypatch.setattr(tables, "annual_beta_limit_aeps", unresolved)

    # Act
    lower, upper = tables.band_limits(curve(), 20.0, AEPS, 45)

    # Assert
    assert np.isnan(lower[-1]) and np.isnan(upper[-1]) and np.isfinite(lower[:-1]).all()


def test_the_parents_annual_beta_band_reads_the_far_tail_through_the_parent():
    # Arrange: a parent whose quantile is finite everywhere, at an ERL of 45
    from stochastics.study.sst_steps import parent

    aeps = np.array([1e-2, 1e-3, 1.08e-4])

    def quantile(at):
        return 2.0 - np.log(np.asarray(at, dtype=np.float64))

    # Act
    lower, upper, unresolved = parent.annual_beta_band(quantile, aeps, (0.05, 0.95), 45)

    # Assert: no blank where the parent has a quantile
    assert np.isfinite(lower).all() and np.isfinite(upper).all() and not unresolved.any()
    assert (upper > lower).all()
