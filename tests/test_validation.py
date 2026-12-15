"""Assertion map for the public portable support validator, independent of native sampling."""

from copy import deepcopy

import numpy as np
import pytest

from stochastics.validation import survivals, validate_parent_support


def _valid(version="1.1", parent=True):
    arrays = {
        k: np.array(v)
        for k, v in dict(
            pair_index=[0],
            storm_index=[0],
            placement_index=[0],
            band_index=[0],
            catalog_depth=[2.0],
            target_depth=[2.0],
            peak_start_hours=[0.0],
            parent_event_survival=[1.0],
            conditional_nominal_probability=[1.0],
            conditional_proposal_probability=[1.0],
        ).items()
    }
    meta = dict(
        version=version,
        weight_scope="iid-event",
        arrival_rate=2.0,
        pair_count=1,
        catalog=dict(storms=[{}]),
        bands=[dict(parent_cdf_lower=0.0, parent_cdf_upper=1.0, minimum_catalog_depth=2.0, maximum_catalog_depth=2.0)],
        below_threshold="zero-event",
        parent=dict(resolved_law="gpd", threshold=2.0, scale=1.0, hydrologic_shape=0.0) if parent else None,
    )
    return arrays, meta, dict(rows=np.array([[0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0]]))


@pytest.mark.parametrize("scope", ["annual-maximum", "fixed-quota-annual"])
def test_survivals_annual_poisson_inverse_and_array_precedence(scope):
    p = np.array([1.0, np.exp(-1), np.exp(-4), 0.0])
    result = survivals(
        dict(annual_cdf_probability=p, parent_probability=np.zeros(4)), dict(weight_scope=scope, arrival_rate=2.0)
    )
    np.testing.assert_allclose(result, [0.0, 0.5, 2.0, np.inf], rtol=2e-15)


@pytest.mark.parametrize("scope", ["iid-event", "fixed-quota-event"])
def test_survivals_event_preserves_rare_tail_and_fallback(scope):
    tail = np.array([1e-300, 0.25, 1.0])
    assert survivals(dict(parent_event_survival=tail, parent_probability=np.ones(3)), dict(weight_scope=scope)) is tail
    np.testing.assert_array_equal(
        survivals(dict(parent_probability=np.array([0.25, 0.75])), dict(weight_scope=scope)), [0.75, 0.25]
    )
    assert survivals({}, dict(weight_scope=scope)) is None


@pytest.mark.parametrize("version", ["1.0", "1.1"])
@pytest.mark.parametrize("parent", [False, True])
def test_valid_support_is_read_only_and_legacy_without_reference(version, parent):
    a, m, s = _valid(version, parent)
    saved = deepcopy((a, m, s))
    validate_parent_support(a, m, s)
    if version == "1.0":
        validate_parent_support(a, m)
    for actual, old in ((a, saved[0]), (s, saved[2])):
        for key in actual:
            np.testing.assert_array_equal(actual[key], old[key])
    assert m == saved[1]


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("band_index", -1, "identities"),
        ("band_index", 1, "identities"),
        ("placement_index", -1, "identities"),
        ("storm_index", 1, "identities"),
        ("pair_index", 1, "Pair identities"),
        ("parent_event_survival", 0.0, "survival"),
        ("parent_event_survival", np.nan, "survival"),
        ("parent_event_survival", 1.1, "survival"),
        ("target_depth", 3.0, "quantile"),
        ("catalog_depth", 3.0, "identity/depth"),  # with a support reference, the pair's recorded depth is checked against it
        ("peak_start_hours", 1.0, "identity/depth"),
        ("conditional_nominal_probability", 0.5, "Conditional"),
        ("conditional_proposal_probability", 0.5, "Conditional"),
    ],
)
def test_selected_support_refuses_corrupt_identity_depth_and_probability(key, value, message):
    a, m, s = _valid()
    a[key][0] = value
    with pytest.raises(ValueError, match=message):
        validate_parent_support(a, m, s)


@pytest.mark.parametrize(
    "rows",
    [
        None,
        np.zeros(8),
        np.zeros((1, 7)),
        np.full((1, 8), np.nan),
        np.array([[0.5, 0, 0, 0, 2, 0, 1, 1]]),
        np.zeros((2, 8)),
    ],
)
def test_malformed_support_reference_is_refused(rows):
    a, m, s = _valid()
    s["rows"] = rows
    with pytest.raises(ValueError, match="Invalid prepared support"):
        validate_parent_support(a, m, s)


def test_reference_required_missing_pair_and_selected_probability_bounds():
    a, m, s = _valid()
    with pytest.raises(ValueError, match="required"):
        validate_parent_support(a, m)
    s["rows"][0, 0] = 1
    with pytest.raises(ValueError, match="absent"):
        validate_parent_support(a, m, s)
    for value in (0.0, 1.1):
        s["rows"][0, 0] = 0
        s["rows"][0, 6] = value
        with pytest.raises(ValueError, match="Conditional"):
            validate_parent_support(a, m, s)


def test_generic_parent_requires_matching_replay_depths():
    a, m, s = _valid()
    m["parent"]["resolved_law"] = "generic"
    with pytest.raises(ValueError, match="Generic"):
        validate_parent_support(a, m, s)
    s["parent_depths"] = np.array([2.0])
    validate_parent_support(a, m, s)
    s["parent_depths"][0] = 3.0
    with pytest.raises(ValueError, match="Generic"):
        validate_parent_support(a, m, s)


def test_annual_empty_atom_and_zero_event_policy():
    a, m, s = _valid()
    m.update(weight_scope="annual-maximum", below_threshold="zero-event")
    a["annual_cdf_probability"] = np.array([np.exp(-4.0)])
    for key in ("pair_index", "storm_index", "placement_index", "band_index"):
        a[key][:] = -1
    for key in ("catalog_depth", "target_depth", "peak_start_hours"):
        a[key][:] = 0
    s["rows"] = np.empty((0, 8))
    validate_parent_support(a, m, s)
    for key, value in (("storm_index", 0), ("catalog_depth", 1.0)):
        b = deepcopy(a)
        b[key][:] = value
        with pytest.raises(ValueError, match="Empty annual"):
            validate_parent_support(b, m, s)
    m["below_threshold"] = "invalid"
    with pytest.raises(ValueError, match="lower-tail policy"):
        validate_parent_support(a, m, s)


def test_parent_interval_parameters_uncensored_depth_and_plain_law():
    a, m, s = _valid()
    m["bands"][0]["parent_cdf_lower"] = 0.5
    with pytest.raises(ValueError, match="alignment"):
        validate_parent_support(a, m, s)
    a, m, s = _valid()
    m["parent"]["scale"] = 0
    with pytest.raises(ValueError, match="parameters"):
        validate_parent_support(a, m, s)
    a, m, s = _valid()
    a["uncensored_gev_depth"] = np.array([3.0])
    with pytest.raises(ValueError, match="Uncensored"):
        validate_parent_support(a, m, s)
    a, m, s = _valid(parent=False)
    a["target_depth"][:] = 3
    with pytest.raises(ValueError, match="Plain SST"):
        validate_parent_support(a, m, s)


def test_legacy_conditional_factorization():
    a, m, s = _valid()
    del a["conditional_nominal_probability"]
    del a["conditional_proposal_probability"]
    a["conditional_storm_probability"] = a["conditional_placement_probability"] = np.array([1.0])
    validate_parent_support(a, m, s)
