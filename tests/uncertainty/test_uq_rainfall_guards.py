"""Argument guards of the rainfall resampling surface of the pure ``uq`` module.

The dotnet-free counterpart of the rainfall section of the retired ``tests/parity/test_uq.py``
(``test_rainfall_bootstrap_requires_an_explicit_known_rate_policy`` onward), test for test: the guards
refuse unknown rate policies, truncated year labels and coerced integer arguments before any object is used.
"""

from __future__ import annotations

import pytest

from stochastics.uncertainty import uq
from uncertainty.test_uq_bootstrap import _world


@pytest.mark.parametrize("policy", [None, "legacy", "RecordCount", 1])
def test_rainfall_bootstrap_requires_an_explicit_known_rate_policy(policy):
    with pytest.raises(ValueError, match="rate_policy"):
        uq.prepare_rainfall_bootstrap(None, rate_policy=policy)


@pytest.mark.parametrize("years", [[[2000]], [2000.5], [True], [2**32]])
def test_rainfall_resampling_never_truncates_year_labels(years):
    # The labels are validated before the preparation is touched.
    with pytest.raises(ValueError, match="sampled_years"):
        uq.resample_rainfall_bootstrap(None, years)
    with pytest.raises(ValueError, match="sampled_years"):
        uq.resample_rainfall_smaller_sample(None, years)
    with pytest.raises(ValueError, match="sampled_years"):
        uq.resample_rainfall_fitted_parent(None, years)


@pytest.mark.parametrize("years", [[[2000]], [2000.5], [True], [2**32]])
def test_rainfall_resampling_never_truncates_year_labels_on_a_prepared_bootstrap(years):
    # The same guard with an actual preparation: the labels are refused before any draw is reweighted.
    prepared = uq.prepare_rainfall_bootstrap(_world(), rate_policy="record_count")
    with pytest.raises(ValueError, match="sampled_years"):
        uq.resample_rainfall_bootstrap(prepared, years)


@pytest.mark.parametrize("kwargs", [
    {"n_bootstrap": 0}, {"n_bootstrap": 1.5}, {"n_bootstrap": True},
    {"seed": 2.5}, {"seed": True}, {"seed": 2**32},
])
def test_rainfall_bootstrap_integer_arguments_are_not_silently_coerced(kwargs):
    with pytest.raises(ValueError, match="n_bootstrap|seed"):
        uq.run_rainfall_bootstrap(None, [1.], **kwargs)
