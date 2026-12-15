"""The parametric storm-transposition designs default to a within-bin rule their parent strata accept.

The package default, ``stratified_in_probability``, has no ``WithinBinRule`` code, so the parent strata
refuse it. A ``MagnitudeStratification`` built without a rule therefore takes the SST default,
``SST_DEFAULT_WITHIN_BIN_RULE``, when a ``ParametricTranspositionDesign`` or an ``SstParentSampler`` copies it. A rule
given explicitly is kept (and a refused one still refused), and the package default is unchanged everywhere else.
"""

from __future__ import annotations

import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.parent_strata import SST_DEFAULT_WITHIN_BIN_RULE, make_stratification
from stochastics.sampling.stratify import DEFAULT_WITHIN_BIN_RULE, CODED_WITHIN_BIN_RULES, MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")


def _strata(**rule) -> MagnitudeStratification:
    return MagnitudeStratification(min_aep=1e-3, max_aep=0.9, number_of_bins=6, scale="uniform", **rule)


def _design(magnitude: MagnitudeStratification) -> ParametricTranspositionDesign:
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    return ParametricTranspositionDesign(parent, "mm", (0.5, 0.9, 1.0), magnitude=magnitude, pattern_neighbours=5)


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels (60 storms, two sub-basins)."""
    return parametric_kernels()


def test_the_sst_default_is_a_coded_rule_and_the_package_default_is_unchanged():
    # Arrange / Act
    strata = MagnitudeStratification()
    # Assert
    assert SST_DEFAULT_WITHIN_BIN_RULE in CODED_WITHIN_BIN_RULES
    assert DEFAULT_WITHIN_BIN_RULE == "stratified_in_probability"
    assert strata.rule == DEFAULT_WITHIN_BIN_RULE
    assert strata.rule_is_default
    assert make_stratification().rule == SST_DEFAULT_WITHIN_BIN_RULE


def test_an_explicit_rule_is_recorded_through_clone_setter_and_dictionary():
    # Arrange
    explicit = _strata(rule=DEFAULT_WITHIN_BIN_RULE)
    defaulted = _strata()
    edited = _strata()
    edited.rule = "midpoint"
    # Act / Assert
    assert not explicit.rule_is_default
    assert defaulted.clone().rule_is_default
    assert not explicit.clone().rule_is_default
    assert not edited.rule_is_default
    assert not MagnitudeStratification.from_dict(defaulted.to_dict()).rule_is_default
    assert defaulted.to_dict() == explicit.to_dict()


def test_a_design_takes_the_sst_default_for_a_stratification_built_without_a_rule():
    # Arrange
    strata = _strata()
    # Act
    design = _design(strata)
    # Assert
    assert design.magnitude.rule == SST_DEFAULT_WITHIN_BIN_RULE
    assert not design.magnitude.rule_is_default
    assert strata.rule == DEFAULT_WITHIN_BIN_RULE  # the caller's object is not edited
    assert ParametricTranspositionDesign.from_dict(design.to_dict()).magnitude.rule == SST_DEFAULT_WITHIN_BIN_RULE


def test_an_explicit_refused_rule_is_still_refused():
    # Arrange
    strata = _strata(rule="stratified_in_probability")
    # Act / Assert
    with pytest.raises(ValueError, match="'stratified_in_probability' has no WithinBinRule code"):
        _design(strata)


@pytest.mark.parametrize("layout", ["fixed-quota", "poisson-years"])
def test_a_defaulted_rule_generates_the_recipe_of_the_explicit_sst_rule(kernels, layout):
    # Arrange
    def recipe(magnitude):
        design = _design(magnitude)
        if layout == "fixed-quota":
            return generate_sst_fixed_quota(design, kernels.catalog, kernels, grid=GRID, events_per_stratum=20,
                                            master_seed=5, weight_scope="fixed-quota-annual")
        return generate_sst_poisson_years(design, kernels.catalog, kernels, grid=GRID, years=60, master_seed=7)

    # Act
    defaulted = recipe(_strata())
    explicit = recipe(_strata(rule=SST_DEFAULT_WITHIN_BIN_RULE))
    # Assert
    assert defaulted.manifest.fingerprint == explicit.manifest.fingerprint
    assert defaulted.events().content_sha256 == explicit.events().content_sha256
