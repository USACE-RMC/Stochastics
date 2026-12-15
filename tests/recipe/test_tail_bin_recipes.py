"""The tail bin through the rainfall- and volume-frequency generators, the decision validator and the SST refusals.

A stratification with ``tail_bin`` set changes only the draws of its last bin: the generators record the flag in
``configuration.magnitude``, the last bin's probabilities cover ``[p_{K-1}, 1)`` with equal weights, the strata
table and every other bin are those of the same stratification without the flag, and the decision validator admits
the last bin's probabilities up to one. A stratification without the flag leaves no trace: its recipes have the
identities of the same recipes generated without the option (pinned below from the generator fixtures). Tabulated curves cannot
supply the tail, and the parent strata of the parametric storm-transposition design do not support it.
"""

from __future__ import annotations

import platform

import numpy as np
import pytest

from recipe import test_rainfall_generator as rainfall
from recipe import test_volume_generator as volume
from stochastics.apply.frequency import check_tail_bin_support, validate_frequency_decisions
from stochastics.sampling.stratify import MagnitudeStratification

OPTION_OFF_IDENTITIES = {
    "rainfall_midpoint": ("cba20c33738a54735a2a6241b702bc3be75d8b3be1500cd45690b6e622760e2b",
                          "09b8923a0ad8e57137993b79952140f9c496d73469002e07f641b93a7ce28cf5"),
    "volume_midpoint": ("769701a50bd6e072791f1acd6d9f22410d87d444eaaa8e559c9e8240957289af",
                        "0ea425333656d88652eed601bd4138fe7a49a35cec776af33e2374a1e9da59fa"),
}
"""Manifest fingerprint and event-table SHA-256 of the fixture recipes without the option (RMC.Numerics 2.3.0)."""

GUMBEL20_IDENTITY = ("a31865c8753c6532c59c5c04030a2fe7eb0e90f55d02839b4df845e052ab9f2d",
                     "ea5888209bcd05a75d0bd8eb7f86d0f0c9d36b6052d926a18d396c8c1f4f4e00")
"""The same for the 20-bin Gumbel stratification, measured on Windows (its variate transforms are transcendental)."""


def gumbel20(tail: bool) -> MagnitudeStratification:
    """The screening stratification with or without the tail bin (inner edge or ``min_aep`` at 1e-8)."""
    if tail:
        return MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", "uniform_in_variate")
    return MagnitudeStratification(1e-8, 0.99, 20, "gumbel", "uniform_in_variate")


def identity(recipe) -> tuple[str, str]:
    """Return the manifest fingerprint and the event-table content SHA-256."""
    return recipe.manifest.fingerprint, recipe.events().content_sha256


@pytest.mark.usefixtures("pinned_generator_version")
def test_option_off_recipes_keep_their_identities() -> None:
    assert identity(rainfall.generate()) == OPTION_OFF_IDENTITIES["rainfall_midpoint"]
    assert identity(rainfall.generate(magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint",
                                                                       tail_bin=False))) == \
        OPTION_OFF_IDENTITIES["rainfall_midpoint"]
    assert identity(volume.generate()) == OPTION_OFF_IDENTITIES["volume_midpoint"]
    plain = rainfall.generate(magnitude=gumbel20(False), events_per_bin=3)
    assert "tail_bin" not in plain.manifest.configuration["magnitude"]
    if platform.system() == "Windows":
        assert identity(plain) == GUMBEL20_IDENTITY


@pytest.mark.parametrize("generate", [rainfall.generate, volume.generate], ids=["rainfall", "volume"])
def test_tail_bin_changes_only_the_last_bin_draws(generate) -> None:
    strata = gumbel20(True)
    plain = MagnitudeStratification(strata.min_aep, 0.99, 20, "gumbel", "uniform_in_variate")
    curve = rainfall.FrequencyCurve.from_distribution(rainfall.Uniform(10.0, 20.0), "PrecipitationDepth",
                                                      "USCustomary", 2.0) if generate is rainfall.generate else None
    extra = {} if curve is None else {"curve": curve}
    tail = generate(magnitude=strata, events_per_bin=4, **extra)
    bounded = generate(magnitude=plain, events_per_bin=4, **extra)
    assert tail.manifest.configuration["magnitude"] == strata.to_dict()
    assert tail.strata.content_sha256 == bounded.strata.content_sha256
    events, reference = tail.events(), bounded.events()
    last = events["stratum_id"] == 19
    for name in ("nonexceedance", "weight", "magnitude"):
        np.testing.assert_array_equal(events[name][~last].view(np.uint64), reference[name][~last].view(np.uint64))
    strata.initialize()
    edge = strata.stratification_bins[-1]
    assert np.all(events["nonexceedance"][last] >= edge.lower_bound)
    assert np.all(events["nonexceedance"][last] < 1.0)
    np.testing.assert_array_equal(events["weight"][last], np.full(4, edge.weight / 4))
    validate_frequency_decisions(tail, curve or volume.curve(), strata)


def test_validator_bounds_the_last_bin_by_the_recorded_flag() -> None:
    strata = gumbel20(True)
    recipe = rainfall.generate(magnitude=strata, events_per_bin=40)
    curve = rainfall.FrequencyCurve.from_distribution(rainfall.Uniform(10.0, 20.0), "PrecipitationDepth",
                                                      "USCustomary", 2.0)
    strata.initialize()
    assert np.any(recipe.events()["nonexceedance"] > strata.stratification_bins[-1].upper_bound)
    bounded = MagnitudeStratification(strata.min_aep, 0.99, 20, "gumbel", "uniform_in_variate")
    with pytest.raises(ValueError, match="outside its declared stratum bounds"):
        validate_frequency_decisions(recipe, curve, bounded)


def test_tabulated_curves_cannot_supply_the_tail() -> None:
    from stochastics.frequency.tabular import create_tabulated_curve
    from stochastics.recipe.rainfall import StoredPointMean

    mean = StoredPointMean([.9, .5, .1], [12., 18., 31.], "USCustomary", 2., "BasinAverage", "a" * 64, "b" * 64)
    tail = MagnitudeStratification(.1, .9, 2, "uniform", "midpoint", tail_bin=True)
    with pytest.raises(ValueError, match="tabulated curve cannot supply the tail bin"):
        rainfall.generate(curve=mean, magnitude=tail)
    rainfall.generate(curve=mean)  # without the flag the same table is accepted
    check_tail_bin_support(create_tabulated_curve([.9, .1], [12., 31.]), MagnitudeStratification())
    with pytest.raises(ValueError, match="tabulated curve"):
        check_tail_bin_support(create_tabulated_curve([.9, .1], [12., 31.]), tail)


def test_parent_strata_refuse_the_tail_bin() -> None:
    from transposition.test_depth_table import make_kernels
    from stochastics.sampling.events import SstEventSampler
    from stochastics.sampling.parent import RainfallParentDefinition
    from stochastics.sampling.parent_strata import SstParentSampler
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.designs import ParametricTranspositionDesign

    parent = RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.5, "mm")
    tail = MagnitudeStratification(0.01, 0.9, 3, "uniform", tail_bin=True)
    aligned = SstEventSampler(TranspositionDepthTable.create(make_kernels(), 1.5), "mm", [1.0], parent)
    with pytest.raises(ValueError, match="tail bin"):
        SstParentSampler(aligned, tail)
    with pytest.raises(ValueError, match="tail bin"):
        ParametricTranspositionDesign(parent, "mm", [1.0], magnitude=tail, pattern_pairing="rank-band")
