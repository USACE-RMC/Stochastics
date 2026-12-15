"""IEEE and .NET edge cases of the rainfall-uncertainty classes, each against the reference behaviour."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.gridded.catalog_exposure import analyze_catalog_exposure
from stochastics.catalog.observation import CatalogObservationYear, make_observation_history
from stochastics.uncertainty.fitted_parent import FixedThresholdRainfallParent, RainfallParentObservationAssumptions
from stochastics.uncertainty.smaller_sample import RainfallRootAssumptions, select
from uncertainty.test_uq_bootstrap import _world


def test_an_underflowing_basin_hit_rate_is_a_zero_quantile_boundary() -> None:
    # C#: p = 1 + Log1p(-1/T) / (rate * fraction) divides by an underflowed 0 to -inf, a zero-quantile boundary.
    depths = np.array([[0.0, 2.0, 6.0, 9.0], [0.0, 1.0, 7.0, 8.0], [0.0, 1.0, 3.0, 5.0]])
    result = analyze_catalog_exposure(depths, arrival_rate=0.01, return_periods=[2.0], source_fingerprint="x",
                                      effective_event_count=4.0, hit_fraction=5e-324)
    assert result["intervals"]["status"] == ["zero_quantile_boundary"]
    assert result["intervals"]["target_probability"][0] == -math.inf


def rate_two_record():
    """A complete four-year record with eight storms above the threshold 5: N / n = 2 at hit probability 1.

    Returns the catalog, its year records and the storm magnitudes.
    """
    from stochastics.catalog import make_catalog, make_grid, make_storm
    grid = make_grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")
    magnitudes = [6.0, 9.5, 7.25, 12.0, 8.0, 15.5, 6.5, 10.0]
    storms = [make_storm(np.array([[[m]]], dtype=np.float32), 0, 0, 1.0, datetime(2000 + i // 2, 3 + 4 * (i % 2), 1),
                         0, 0, m, 4.0) for i, m in enumerate(magnitudes)]
    catalog = make_catalog(grid, storms, 4.0, 1.0, 1.0)
    records = [dict(year=y, coverage="complete", source_identity="a", spatial_support_fingerprint="m",
                    validity_evidence="v") for y in range(2000, 2004)]
    return catalog, records, magnitudes


def _rate_two_parent():
    catalog, records, magnitudes = rate_two_record()
    history = make_observation_history(catalog, records, start_month=1)
    assumptions = RainfallParentObservationAssumptions(True, True, True, "evidence")
    return FixedThresholdRainfallParent(catalog, history, magnitudes, 5.0, "a", "m", "mm", 1.0, assumptions, experimental=True)


def test_a_per_storm_survival_underflowing_to_zero_reads_the_tail_end() -> None:
    # C#: -Math.Log(0) is +inf, so the quantile is threshold + scale * (Expm1(-inf) / shape) (shape < 0; within an
    # ulp of UpperEndpoint, which is computed apart) or +inf (shape > 0).
    fit = _rate_two_parent().source_fit
    assert fit.effective_arrival_rate == 2.0 and fit.has_valid_parameters
    quantile = fit.raw_annual_quantile(5e-324)
    expected = fit.threshold + fit.scale * (-1.0 / fit.shape) if fit.shape < 0 else math.inf
    assert quantile == expected
    assert math.isfinite(quantile) == (fit.shape < 0)
    if fit.shape < 0:
        assert abs(quantile - fit.upper_endpoint) <= 2 * math.ulp(fit.upper_endpoint)
    assert fit.copy_annual_quantiles([0.5, 5e-324], True)[1] == expected


def test_dotnet_whitespace_is_not_python_whitespace() -> None:
    # string.IsNullOrWhiteSpace accepts the Unicode White_Space characters, not the separators U+001C-U+001F.
    year = CatalogObservationYear(2000, "complete", "", "m", "v")
    assert year.source_identity == ""
    with pytest.raises(ValueError, match="whitespace"):
        CatalogObservationYear(2000, "complete", "　	", "m", "v")
    assumptions = RainfallRootAssumptions(True, True, True, "e", smooth_interior_slope_magnitude=1.0,
                                          smooth_interior_evidence="")
    assert assumptions.has_smooth_interior_law


def test_serialized_ticks_beyond_datetime_maxvalue_are_refused() -> None:
    with pytest.raises(ValueError, match="DateTime.MaxValue.Ticks"):
        CatalogObservationYear(2000, "partial", "a", "m", "v", {"ticks": 630822816000000000, "kind": 0},
                               {"ticks": 3_155_378_976_000_000_000, "kind": 0})


def test_the_selection_runs_the_draws_before_it_reads_the_statistic() -> None:
    # C#: Evaluate runs sampler.Run (refusing the replicate count) before RainfallNormalizedRoots.Create.
    from stochastics.uncertainty.smaller_sample import CompleteYearRainfallSmallerSample
    from stochastics.uncertainty.uq import prepare_rainfall_smaller_sample
    sampler = prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling="with_replacement", experimental=True)
    assert isinstance(sampler, CompleteYearRainfallSmallerSample)
    assumptions = RainfallRootAssumptions(True, True, True, "e")
    with pytest.raises(ValueError, match="replicate_count"):
        select(sampler, 0, 13, "sideways", 1.0, assumptions)
    with pytest.raises(ValueError, match="statistic"):
        select(sampler, 4, 13, "sideways", 1.0, assumptions)
