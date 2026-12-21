"""Representability of proposal support and within-bin draws."""

import numpy as np
import pytest

from stochastics.sampling.site_mixture import SiteMixture
from stochastics.sampling.stratify import MagnitudeStratification


def test_positive_mass_must_be_reachable_by_a_double_uniform():
    with pytest.raises(ValueError, match="cumulative"):
        SiteMixture.build([.5, .5], {"v": [1., 2.]}, defensive=1e-20, tops=(.5,), band_shares=(1., 0.))


def test_unrepresentable_probability_endpoints_are_refused():
    with pytest.raises(ValueError, match="CDF bounds"):
        MagnitudeStratification(1e-20, .99, 4).initialize()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1., 20.])
def test_invalid_uniforms_do_not_reach_the_variate_transform(bad):
    strata = MagnitudeStratification()
    strata.initialize()
    with pytest.raises(ValueError, match="uniforms"):
        strata.sample_bin(0, [bad])
