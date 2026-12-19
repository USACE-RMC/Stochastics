"""Off-knot fragility laws, their inverses, and the annual failure API."""

import numpy as np
import pytest

from recipe.test_fragility import _recipe
from stochastics.apply.fragility import annual_failure_flags
from stochastics.fragility import ResponseCurve, combine_modes, downscale
from stochastics.recipe.fragility import FragilityStructure, add_fragility


def _line(mode):
    return ResponseCurve([0., 1.], [0., 1.], load_units="m", structure="reach", mode=mode, toe=0., top=1.)


@pytest.mark.parametrize("kind", ["site", "modes"])
def test_transforms_apply_at_the_requested_load_and_survive_round_trip(kind):
    line = _line("a")
    curve = downscale(line, 2) if kind == "site" else combine_modes([line, _line("b")])
    x = np.array([.01, .25, .5, .75, .99])
    p = 1. - np.sqrt(1. - x) if kind == "site" else 1. - (1. - x) ** 2
    for test in (curve, ResponseCurve.from_dict(curve.to_dict()), curve.as_percent_height().as_elevation("m")):
        np.testing.assert_allclose(test.probability(x), p, rtol=1e-13)
        np.testing.assert_allclose(test.inverse(p), x, atol=2e-14)
        assert test != ResponseCurve(test.loads, test.probabilities, load_units="m", structure="reach",
                                     mode=test.mode, toe=0., top=1.)


def test_positive_first_probability_corresponds_to_an_atom_at_the_first_load():
    curve = ResponseCurve([5., 10.], [.2, .8], load_units="m", structure="reach")
    np.testing.assert_array_equal(curve.probability([4., 5., 11.]), [0., .2, .8])
    assert curve.inverse(.2) == 5.
    assert np.isposinf(curve.inverse(.81))


@pytest.mark.parametrize("method", ["de-morgan", "sum"])
def test_unequal_mode_support_does_not_smear_a_jump(method):
    first = ResponseCurve([0., 2.], [0., .4], load_units="m", structure="reach")
    second = ResponseCurve([1., 2.], [.2, .4], load_units="m", structure="reach")
    merged = combine_modes([first, second], method=method)
    assert merged.probability(.75) == pytest.approx(.15)
    assert merged.inverse(.3) == 1.
    assert np.isposinf(merged.inverse(.95))


def test_composed_site_curve_respects_plateau_and_nonfailure_mass():
    curve = ResponseCurve([0., 1., 2., 3.], [0., .4, .4, .8], load_units="m", structure="reach")
    site = downscale(combine_modes([curve, curve]), 2)
    np.testing.assert_allclose(site.probability([.5, 1.5, 2.5]), [.2, .4, .6], atol=1e-15)
    assert site.inverse(site.probability(1.5)) == 1.
    assert np.isposinf(site.inverse(.9))
    assert combine_modes([_line("a"), _line("b")]).probability(1e-20) == pytest.approx(2e-20, abs=1e-35)


@pytest.mark.parametrize("design, expected", [("segment-downscale", .5), ("independent", .75)])
def test_two_site_and_two_mode_annual_failures_between_knots(design, expected):
    # One event each year. Annual capacity streams are independently seeded for the two sites.
    years = 20000
    recipe = _recipe(np.arange(years), years, master_seed=123)
    tokens = ["a" * 64 + "#0", "b" * 64 + "#0"]
    if design == "independent":
        structures = [FragilityStructure(tokens[0], [_line("a"), _line("b")])]
    else:
        structures = [FragilityStructure(token, _line("a"), segment="reach", sites=2) for token in tokens]
    ready = add_fragility(recipe, structures, design=design)
    peaks = {item.token: np.full(years, .5) for item in structures}
    assert annual_failure_flags(ready, peaks).mean() == pytest.approx(expected, abs=.02)


def test_multiple_mode_downscaling_keeps_small_survivals_before_rounding():
    # Two identical independent modes followed by two independent sites cancel pointwise.
    curve = downscale(combine_modes([_line("a"), _line("b")]), 2)
    p = 1. - 1e-10
    assert curve.probability(p) == pytest.approx(p, abs=1e-15)
    assert curve.inverse(p) == pytest.approx(p, abs=1e-15)


@pytest.mark.parametrize("sites", [True, 1.0, None])
@pytest.mark.parametrize("operation", ["downscale", "de-morgan"])
def test_composed_records_require_an_integer_site_count(operation, sites):
    record = {"contract": "stochastics.fragility.response-curve", "version": "1.1",
              "operation": operation, "sites": sites, "curves": [_line("a").to_dict()]}
    with pytest.raises(ValueError, match="sites"):
        ResponseCurve.from_dict(record)
