"""The opt-in experimental gate of the uncertainty methods that fail their coverage checks (RG-01).

The smaller-sample intervals, the circular jackknife and the fitted parent are refused by default; ``experimental=True``
allows them, leaves their numbers unchanged, and is recorded in every product they make. The ordinary complete-year
bootstrap is not gated.
"""

from __future__ import annotations

import numpy as np
import pytest
from uncertainty_world import complete_year_world

from stochastics._experimental import EXPERIMENTAL_DOMAIN_METHODS, EXPERIMENTAL_METHODS, require_experimental
from stochastics.recipe.options import SstOptions, UncertaintySettings
from stochastics.uncertainty import uq
from stochastics.uncertainty.fitted_parent import FixedThresholdRainfallParent
from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife
from stochastics.uncertainty.smaller_sample import CompleteYearRainfallSmallerSample

DEPTHS = [0.0, 4.5, 9.0]
AEPS = [0.5, 0.1, 0.01]


def _parent_assumptions():
    return uq.make_rainfall_parent_assumptions(
        complete_above_threshold_observation=True, independent_stationary_years=True,
        poisson_gpd_observation_law=True, evidence="test", missingness_ignorable=True, support_justification="gap")


def _prepare_parent(world, **kwargs):
    return uq.prepare_rainfall_fitted_parent(world.catalog, world.history, world.magnitudes, threshold=world.threshold,
                                             source_identity=world.source_identity, magnitude_definition="m",
                                             depth_units="mm", hit_probability=1.0, assumptions=_parent_assumptions(),
                                             **kwargs)


def _assert_refusal(error: pytest.ExceptionInfo, method: str, status: str) -> None:
    message = str(error.value)
    assert method in message
    assert status in message
    assert "experimental=True" in message


def test_require_experimental_names_the_method_status_and_opt_in() -> None:
    for method, status in (("smaller-sample", CompleteYearRainfallSmallerSample.QUALIFICATION_STATUS),
                           ("jackknife", CircularYearRainfallJackknife.QUALIFICATION_STATUS),
                           ("fitted-parent", FixedThresholdRainfallParent.QUALIFICATION_STATUS)):
        assert method in EXPERIMENTAL_METHODS
        with pytest.raises(ValueError) as error:
            require_experimental(method, False)
        _assert_refusal(error, method, status)
        assert require_experimental(method, True) is None
    with pytest.raises(TypeError, match="experimental"):
        require_experimental("jackknife", 1)
    assert require_experimental("bootstrap", False) is None  # a method that is not gated passes


def test_smaller_sample_refused_by_default() -> None:
    curve = complete_year_world().curve
    status = CompleteYearRainfallSmallerSample.QUALIFICATION_STATUS
    with pytest.raises(ValueError) as error:
        uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling="with_replacement")
    _assert_refusal(error, "smaller-sample", status)
    with pytest.raises(ValueError) as error:
        CompleteYearRainfallSmallerSample(curve, "record_count", "with_replacement")
    _assert_refusal(error, "smaller-sample", status)


def test_jackknife_refused_by_default() -> None:
    curve = complete_year_world().curve
    status = CircularYearRainfallJackknife.QUALIFICATION_STATUS
    with pytest.raises(ValueError) as error:
        uq.prepare_rainfall_jackknife(curve, rate_policy="record_count")
    _assert_refusal(error, "jackknife", status)
    with pytest.raises(ValueError) as error:
        CircularYearRainfallJackknife(curve, "record_count")
    _assert_refusal(error, "jackknife", status)
    with pytest.raises(ValueError) as error:
        UncertaintySettings(method="jackknife")
    _assert_refusal(error, "jackknife", status)
    with pytest.raises(ValueError) as error:
        SstOptions.from_dict({"uncertainty": {"method": "jackknife"}})
    _assert_refusal(error, "jackknife", status)


def test_fitted_parent_refused_by_default() -> None:
    world = complete_year_world()
    status = FixedThresholdRainfallParent.QUALIFICATION_STATUS
    with pytest.raises(ValueError) as error:
        _prepare_parent(world)
    _assert_refusal(error, "fitted-parent", status)
    with pytest.raises(ValueError) as error:
        FixedThresholdRainfallParent(world.catalog, world.history, world.magnitudes, world.threshold,
                                     world.source_identity, "m", "mm", 1.0, _parent_assumptions())
    _assert_refusal(error, "fitted-parent", status)


def _metadata_flags(value):
    """Yield every ``experimental`` entry of a product's nested metadata."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "experimental":
                yield item
            elif key != "native":
                yield from _metadata_flags(item)
    elif isinstance(value, list):
        for item in value:
            yield from _metadata_flags(item)


def _flagged(product) -> None:
    assert product["metadata"]["experimental"] is True
    assert all(flag is True for flag in _metadata_flags(product))


def test_opt_in_runs_and_records_flag() -> None:
    world = complete_year_world()
    curve = world.curve

    # Each facade's numbers equal the opted-in class's own (the class tests pin that arithmetic), fingerprints included.
    sampler = uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling="with_replacement",
                                                 experimental=True)
    assert sampler.experimental is True
    native = CompleteYearRainfallSmallerSample(curve, "record_count", "with_replacement", experimental=True)
    assert sampler.fingerprint == native.fingerprint
    draws = uq.run_rainfall_smaller_sample(sampler, DEPTHS, sample_year_count=6, n_replicates=8, seed=3)
    reference = native.run(6, 8, 3, np.asarray(DEPTHS), "strict")
    np.testing.assert_array_equal(draws["annual_exceedance"].ravel(),
                                  reference.copy_depth_rows().reshape(8, len(DEPTHS), 4)[:, :, 3].ravel())
    _flagged(draws)
    replicate = uq.resample_rainfall_smaller_sample(sampler, draws["sampled_years"][0])
    _flagged(uq.evaluate_rainfall_smaller_sample(replicate, DEPTHS))
    _flagged(uq.rainfall_smaller_sample_quantiles(replicate, AEPS))
    assumptions = uq.make_rainfall_root_assumptions(independent_stationary_complete_years=True,
                                                    positive_finite_year_variance=True, fixed_rate_factor=True,
                                                    evidence="test", missingness_ignorable=True)
    _flagged(uq.rainfall_normalized_roots(draws, statistic="intensity", ordinate=4.5, assumptions=assumptions))
    _flagged(uq.select_rainfall_sample_size(sampler, statistic="intensity", ordinate=4.5, assumptions=assumptions,
                                            n_replicates=8))

    jackknife = uq.prepare_rainfall_jackknife(curve, rate_policy="record_count", experimental=True)
    assert jackknife.experimental is True
    reference = CircularYearRainfallJackknife(curve, "record_count", experimental=True)
    assert jackknife.fingerprint == reference.fingerprint
    product = uq.run_rainfall_jackknife(jackknife, AEPS)
    np.testing.assert_array_equal(product["upper"],
                                  reference.run(np.asarray(AEPS), 5, 0.95).intervals.copy_rows().reshape(-1, 10)[:, 8])
    _flagged(product)
    _flagged(uq.rainfall_year_influence(jackknife, AEPS))
    deletion = uq.delete_rainfall_years(jackknife, start_index=1, delete_count=3)
    _flagged(uq.evaluate_rainfall_deletion(deletion, DEPTHS))
    _flagged(uq.rainfall_deletion_quantiles(deletion, AEPS))

    parent = _prepare_parent(world, experimental=True)
    assert parent.experimental is True
    reference = FixedThresholdRainfallParent(world.catalog, world.history, world.magnitudes, world.threshold,
                                             world.source_identity, "m", "mm", 1.0, _parent_assumptions(),
                                             experimental=True)
    assert parent.fingerprint == reference.fingerprint
    product = uq.run_rainfall_fitted_parent(parent, DEPTHS, aeps=AEPS, n_replicates=8)
    np.testing.assert_array_equal(product["fit_parameters"].ravel(), reference.run_coupled(8, 12345).copy_fit_rows().ravel())
    _flagged(product)
    _flagged(uq.rainfall_fitted_parent_observations(parent))
    _flagged(uq.evaluate_rainfall_parent_refit(parent.source_fit, DEPTHS, aeps=AEPS))

    settings = UncertaintySettings(method="jackknife", experimental=True)
    assert settings.experimental is True
    assert settings.to_dict() == {"method": "jackknife", "erl": "computed", "experimental": True}
    assert UncertaintySettings.from_dict(settings.to_dict()) == settings
    options = SstOptions.from_dict({"uncertainty": {"method": "jackknife", "experimental": True}})
    assert options.to_dict()["uncertainty"]["experimental"] is True


def test_bootstrap_not_gated() -> None:
    curve = complete_year_world().curve
    bootstrap = uq.prepare_rainfall_bootstrap(curve, rate_policy="record_count")
    product = uq.run_rainfall_bootstrap(bootstrap, DEPTHS, n_bootstrap=8)
    assert "experimental" not in product["metadata"]
    for method in ("order-statistics", "bootstrap"):
        settings = UncertaintySettings(method=method)
        assert settings.experimental is None
        assert "experimental" not in settings.to_dict()
    assert "experimental" not in SstOptions().to_dict()["uncertainty"]


def test_refusal_names_both_opt_in_forms() -> None:
    with pytest.raises(ValueError) as error:
        require_experimental("jackknife", False)
    assert "experimental=True" in str(error.value)
    assert "uncertainty: {method: jackknife, experimental: true}" in str(error.value)
    assert "parent:" not in str(error.value)


def test_the_grown_domain_is_refused_without_the_opt_in() -> None:
    assert "grow" in EXPERIMENTAL_DOMAIN_METHODS and "grow" not in EXPERIMENTAL_METHODS
    with pytest.raises(ValueError) as error:
        require_experimental("grow", False)
    message = str(error.value)
    assert "The grow domain method is experimental" in message and "'unqualified'" in message
    assert "experimental=True" in message and "domain: {method: grow, experimental: true}" in message
    assert "uncertainty" not in message and "parent:" not in message
    assert require_experimental("grow", True) is None


def test_fitted_parent_refusal_names_the_parent_mapping() -> None:
    with pytest.raises(ValueError) as error:
        require_experimental("fitted-parent", False)
    assert "experimental=True" in str(error.value)
    assert "parent: {kind: catalog-poisson-gpd, experimental: true}" in str(error.value)
    assert "jackknife" not in str(error.value)


def test_smaller_sample_refusal_names_the_keyword_only() -> None:
    with pytest.raises(ValueError) as error:
        require_experimental("smaller-sample", False)
    assert "experimental=True" in str(error.value)
    assert "a study file has no smaller-sample form" in str(error.value)
    assert "uncertainty:" not in str(error.value) and "parent:" not in str(error.value)


def test_experimental_refused_for_a_method_that_is_not_gated() -> None:
    for method in ("order-statistics", "bootstrap"):
        with pytest.raises(ValueError, match=f"the {method} method is not experimental"):
            UncertaintySettings(method=method, experimental=True)
        with pytest.raises(ValueError, match=f"the {method} method is not experimental"):
            SstOptions.from_dict({"uncertainty": {"method": method, "experimental": True}})
    assert UncertaintySettings(method="bootstrap", experimental=False).experimental is None


def test_postprocess_circular_jackknife_gated_and_flagged() -> None:
    from postprocess.test_postprocess_jackknife import _pairs

    from stochastics.postprocess import measures
    from stochastics.postprocess.uncertainty import jackknife

    table, years = _pairs()
    with pytest.raises(ValueError) as error:
        jackknife.circular_jackknife(table, measures.EnumeratedPairs(), years, aeps=AEPS, d=5)
    _assert_refusal(error, "jackknife", CircularYearRainfallJackknife.QUALIFICATION_STATUS)
    result = jackknife.circular_jackknife(table, measures.EnumeratedPairs(), years, aeps=AEPS, d=5, experimental=True)
    assert result.provenance["experimental"] is True
    reference = uq.run_rainfall_jackknife(
        uq.prepare_rainfall_jackknife(complete_year_world().curve, rate_policy="record_count", experimental=True), AEPS)
    np.testing.assert_allclose(result.column("upper_enforced"), reference["upper"], rtol=1e-12)
    # The influence diagnostic has no intervals and stays open.
    assert jackknife.influence(table, measures.EnumeratedPairs(), years, aeps=AEPS).deletions.shape[0] == years.count


def test_postprocess_results_metadata_records_the_flag(tmp_path) -> None:
    from stochastics.postprocess import measures
    from stochastics.postprocess import results as results_13
    from stochastics.postprocess.assemble import assemble
    from stochastics.postprocess.table import CatalogYears, EventTable
    from stochastics.postprocess.uncertainty import jackknife

    table = EventTable.from_arrays(np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0]),
                                   np.array([0.3, 0.2, 0.2, 0.15, 0.1, 0.05]), lambda_basin=2.0,
                                   storm_id=[0, 1, 2, 3, 4, 5], targets=["Basin/Depth"])
    curve = assemble(table, measures.EnumeratedPairs(), levels=[1.0, 2.0], aeps=[0.5, 0.1, 0.01])
    years = CatalogYears.from_storm_years([2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007],
                                          [2000, 2001, 2002, 2003, 2004, 2005])
    jack = jackknife.circular_jackknife(table, measures.EnumeratedPairs(), years, aeps=[0.5, 0.1, 0.01], d=3,
                                        experimental=True)
    metadata = results_13.metadata_for(curve, table, uncertainty=jack)
    assert metadata["experimental"] is True and metadata["uncertainty_method"] == "circular-jackknife"
    parquet, _ = results_13.write_frequency_curves(tmp_path / "jack", results_13.curves_table(curve, jack), metadata)
    _, written = results_13.read_frequency_curves(parquet)
    assert written["experimental"] == "true"
    assert "experimental" not in results_13.metadata_for(curve, table)
