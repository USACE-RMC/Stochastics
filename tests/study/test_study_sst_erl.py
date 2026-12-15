"""The effective record length step on small synthetic fields: one placement, a missing home placement, zero maxima, gap years and short records."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from stochastics.study.setup import BasinSetup
from stochastics.study.sst_steps import erl as E
from stochastics.study.sst_study import SstStudy
from stochastics.uncertainty import erl as U


def make_study(tmp_path, years=(1980, 2024)) -> SstStudy:
    catalog = tmp_path / "study.catalog"
    catalog.write_bytes(b"blob")
    return SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "basin.geojson", tmp_path / "domain.geojson",
                    tmp_path / "data", tmp_path / "out", catalog=catalog, years=years)


def write_field(study: SstStudy, maxima: np.ndarray, rows, columns, years) -> None:
    study.work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(E.field_path(study, "g"), maxima=np.asarray(maxima, dtype=np.float32), rows=np.asarray(rows), columns=np.asarray(columns),
                        years=np.asarray(years), cell_km=np.array(4.0))


def terms(placements: int, rho: float = 0.4) -> dict:
    """The exceedance terms ``measure`` reads (``exceedance_terms``), for a domain of ``placements`` with rho_bar_eff ``rho``."""
    per = np.full(7, rho)
    reading = {"per_level": per, "rho_eff": rho, "years_h0": 45.0 if placements <= 1 else U.dependence_years(45, rho),
               "clamped": rho >= 1.0, "basin_rule": placements <= 1}
    return {"reading": reading, "law": "exposure", "laws": ["exposure"], "scales": ["BA"], "graded": np.arange(7),
            "levels": np.ones((1, 1, 7)), "kappa": np.full((1, 1, 7), 0.5), "kappa_bar": np.full((1, 1), 0.5), "placements": placements,
            "capable": np.full((1, 1, 7), 100), "kappa_depth": np.ones((1, 1, 7)),
            "rate": 30.0, "storm_rate": 30.0, "c": 1.0}


def read_rows(path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def test_one_placement_reads_the_record_and_its_interval_is_the_record(tmp_path):
    pytest.importorskip("stochastics")
    # Arrange
    study = make_study(tmp_path)
    rng = np.random.default_rng(1)
    write_field(study, rng.gumbel(10.0, 2.0, (45, 1)), [0], [0], np.arange(1980, 2025))

    # Act
    whole = E.measure(study, "g", terms(1))

    # Assert: the domain that is the basin reads Y by rule at both record lengths.
    row = read_rows(study.tables / "erl.csv")[0]
    assert whole["erl_years"] == 45.0 and row["basin"] == "true"
    assert float(row["erl_years"]) == float(row["erl_with_h_years"]) == float(row["lower_years"]) == float(row["upper_years"]) == 45.0


def test_a_radius_without_placements_writes_a_blank_row(tmp_path):
    pytest.importorskip("stochastics")
    # Arrange: the home placement (0, 0) is not on the lattice, so the radius 0 holds none.
    study = make_study(tmp_path)
    rng = np.random.default_rng(2)
    write_field(study, rng.gumbel(10.0, 2.0, (45, 3)), [5, 10, 0], [0, 5, 10], np.arange(1980, 2025))

    # Act
    E.measure(study, "g", terms(400))

    # Assert
    radial = read_rows(study.tables / "erl_radial.csv")
    assert (radial[0]["radius_km"], radial[0]["placements"], radial[0]["erl_years"]) == ("0", "0", "")
    assert radial[-1]["placements"] == "3"


def test_the_record_lengths_read_rho_eff_and_the_band_reads_h_zero_by_default(tmp_path):
    pytest.importorskip("stochastics")
    # Arrange
    study = make_study(tmp_path)
    rng = np.random.default_rng(3)
    write_field(study, rng.gumbel(10.0, 2.0, (45, 6)), [0, 5, 10, 0, 5, 10], [0, 0, 0, 5, 5, 5], np.arange(1980, 2025))

    # Act
    whole = E.measure(study, "g", terms(400, rho=0.25))

    # Assert
    row = read_rows(study.tables / "erl.csv")[0]
    assert float(row["erl_h0_years"]) == 180.0 and row["erl_value"] == "h-zero" and float(row["erl_years"]) == 180.0
    assert whole["years_with_h"] == pytest.approx(E.effective_years(45, 0.25, whole["h"]))
    assert read_rows(study.tables / "erl_radial.csv")[-1]["placements"] == "6"
    assert [r["aep"] for r in read_rows(study.tables / "erl_terms.csv")] == ["0.95", "0.9", "0.8", "0.5", "0.2", "0.1", "0.05"]


def test_duplicated_columns_read_a_correlation_of_one():
    # Arrange
    one = np.random.default_rng(4).gumbel(size=(45, 1))

    # Act
    rho = E.mean_correlation(np.repeat(one, 7, axis=1))

    # Assert
    assert rho <= 1.0
    assert E.effective_years(45, rho, 0.0) == pytest.approx(45.0)


def test_zero_maxima_detrend_to_finite_values_and_a_finite_reading():
    # Arrange
    rng = np.random.default_rng(5)
    values = rng.gumbel(10.0, 2.0, (45, 4))
    values[:, 0] = 0.0
    values[7, 1] = 0.0

    # Act
    flat = E.detrended(values)
    measured = E.read(flat, rng)

    # Assert
    assert np.isfinite(flat).all()
    assert (flat[:, 0] == 0.0).all() and flat[7, 1] == 0.0
    assert np.isfinite(measured["erl"])


def test_the_detrended_slope_matches_a_least_squares_fit_on_positive_maxima():
    # Arrange
    t = np.arange(30) - 14.5
    values = np.exp(0.02 * t)[:, None] * np.array([[1.0, 3.0]])

    # Act
    flat = E.detrended(values)

    # Assert
    np.testing.assert_allclose(flat, np.ones((30, 1)) * np.array([[1.0, 3.0]]), rtol=1e-12)


def test_a_record_year_without_a_storm_stays_on_the_year_axis(tmp_path):
    pytest.importorskip("stochastics")
    # Arrange: 1990 holds no storm.
    study = make_study(tmp_path)
    rng = np.random.default_rng(6)
    years = np.array([y for y in range(1980, 2025) if y != 1990])
    write_field(study, rng.gumbel(10.0, 2.0, (years.size, 3)), [0, 5, 10], [0, 0, 0], years)

    # Act
    E.measure(study, "g", terms(400))

    # Assert
    assert read_rows(study.tables / "erl.csv")[0]["years"] == "45"
    full = E.record_maxima(rng.gumbel(10.0, 2.0, (years.size, 3)), years, (1980, 2024))
    assert full.shape == (45, 3) and (full[10] == 0.0).all()


@pytest.mark.parametrize("years", [30, 36])
def test_the_jackknife_runs_on_short_records(years):
    # Arrange
    rng = np.random.default_rng(7)
    values = rng.gumbel(10.0, 2.0, (years, 5))
    whole = E.read(values, rng)

    # Act
    low, high = E.interval(values, whole, rng, draws=20)

    # Assert
    assert np.isfinite(low) and np.isfinite(high)
    assert E.jackknife_keep(45) == 36


def test_a_record_too_short_is_refused():
    # Act / Assert
    with pytest.raises(ValueError, match="at least 10 record years"):
        E.jackknife_keep(9)


def test_the_band_years_fall_back_to_the_record_on_an_empty_cell(tmp_path):
    pytest.importorskip("stochastics")
    # Arrange
    from stochastics.study.sst_steps import tables

    study = make_study(tmp_path)
    study.tables.mkdir(parents=True)
    (study.tables / "erl.csv").write_text("# generator: test\nyears,erl_years\n45,\n", encoding="utf-8")

    # Act / Assert
    assert tables.band_years(study, 45) == 45


def test_beta_quantiles_equal_the_numerics_beta_and_read_nan_outside_the_domain():
    # Arrange
    from pynumerics.distributions import Beta
    from stochastics.postprocess.uncertainty.beta import annual_beta_quantiles

    # Act: the band's Beta at n = 45 (shapes 46 (1 - p) and 46 p), then AEPs 0 and 1, and a probability above one.
    values = annual_beta_quantiles(np.array([0.05, 0.95, 0.5, 0.5, 1.5]), np.array([0.01, 0.01, 0.0, 1.0, 0.5]),
                                    45)

    # Assert: bit for bit against the Numerics Beta, NaN for an invalid shape or probability.
    assert values[0] == Beta(46.0 * 0.99, 46.0 * 0.01).inverse_cdf(0.05)
    assert values[1] == Beta(46.0 * 0.99, 46.0 * 0.01).inverse_cdf(0.95)
    assert np.isnan(values[2:]).all()
    assert annual_beta_quantiles(0.5, 0.5, 1) == pytest.approx(0.5, abs=1e-12)


def test_a_curve_no_placement_wets_has_zero_band_limits():
    # Arrange
    from stochastics.study.sst_steps import tables

    # Act
    lower, upper = tables.band_limits(np.zeros(100), 1.0, np.array([0.1, 0.01]), 45)

    # Assert
    assert (lower == 0.0).all() and (upper == 0.0).all()


def test_quantiles_at_reads_nan_on_a_curve_no_placement_wets():
    # Arrange: a survival that is zero everywhere (a mask no placement wets).
    from stochastics.study.sst_steps.tables import band_limits, quantiles_at

    curve = np.zeros(100)
    aeps = np.array([0.1, 0.01])

    # Act
    depths = quantiles_at(curve, 5.0, aeps)

    # Assert: no AEP is reached, and the band reads its documented zeros afterwards.
    assert np.all(np.isnan(depths))
    lower, upper = band_limits(curve, 5.0, aeps, 50)
    assert np.all(lower == 0.0) and np.all(upper == 0.0)


def test_the_exceedance_counts_a_storm_in_the_year_its_window_starts():
    # Arrange: a storm starting on 30 December whose 72-hour window ends in the next year.
    from datetime import datetime
    from types import SimpleNamespace

    header = SimpleNamespace(storms=[SimpleNamespace(storm_date=datetime(1999, 12, 30)), SimpleNamespace(storm_date=datetime(2000, 6, 1))],
                             duration_hours=72.0)

    # Act / Assert: the observation history's year, not the annual maximum's (the field pass keeps that one).
    assert E.exceedance_years(header).tolist() == [1999, 2000]
    assert E.storm_year_labels([s.storm_date for s in header.storms], 72.0).tolist() == [2000, 2000]
