"""Bounded supplied magnitude uncertainty and explicit owner support extension."""
import copy
import numpy as np
import pytest

from stochastics.frequency.supplied import build_supplied_frequency, preview_supplied_frequency
from stochastics.frequency.tabular import TabularFrequencyCurve
from stochastics.frequency.enums import ExtrapolationSides


def definition(family="Uniform"):
    values = [[2., 4.], [5., 8.], [12., 18.]] if family == "Uniform" else [[.3, .1], [.7, .1], [1.2, .1]]
    return {"kind": "tabular", "uncertainty": {"mode": "magnitude", "confidence_interval_width": .9},
            "rows": [{"aep": a, "distribution": {"family": family, "parameters": p}}
                     for a, p in zip([.99, .1, 1e-8], values)]}


def build(source):
    return build_supplied_frequency(source, duration_hours=72, unit_system="si", basis="point")


@pytest.mark.parametrize("family", ["Uniform", "LogNormal"])
def test_magnitude_co_monotonic_samples_roundtrip_and_identity(family):
    source = definition(family)
    curve = build(source)
    assert isinstance(curve, TabularFrequencyCurve)
    restored = TabularFrequencyCurve.from_json(curve.to_json())
    assert restored.content_hash() == curve.content_hash()
    restored.name = "Rename"
    assert restored.content_hash() == curve.content_hash()
    percentiles = [1e-12, .05, .5, .95, 1-1e-12]
    restored.assign_percentiles(percentiles)
    restored.initialize(len(percentiles), 123)
    for i, p in enumerate(percentiles):
        expected = [d.inverse_cdf(p) for d in curve.curve.distributions]
        np.testing.assert_array_equal(restored.get_realization(i).x_values, expected)
        assert np.all(np.diff(expected) > 0)
    preview = preview_supplied_frequency(curve)
    assert preview["mean_depths"] is None
    assert preview["point_estimate"] == "co_monotonic_median"
    assert preview["coverage"]["complete"]
    assert preview["source_rows"] == [dict(row, depth=float(d.inverse_cdf(.5))) for row, d in zip(source["rows"], curve.curve.distributions)]


@pytest.mark.parametrize("mutate,field", [
    (lambda d: d["rows"][1]["distribution"].update(family="Normal"), "distribution.family"),
    (lambda d: d["rows"][1]["distribution"].update(parameters=[1., 9.]), "distribution.parameters"),
    (lambda d: d.update(extension={"mode": "normal_z", "frequent_aep": .999, "rare_aep": 1e-9}), "extension"),
])
def test_magnitude_refuses_unsupported_or_crossing_definitions(mutate, field):
    source = definition()
    mutate(source)
    with pytest.raises(ValueError, match=field):
        build(source)


def test_log_sd_must_be_shared_to_guarantee_order_for_every_percentile():
    source = definition("LogNormal")
    source["rows"][1]["distribution"]["parameters"][1] = .2
    with pytest.raises(ValueError, match="shared"):
        build(source)


def test_explicit_extension_preserves_source_and_matches_owner_extrapolator():
    source = {"kind": "tabular", "rows": [{"aep": .5, "depth": 5.}, {"aep": .01, "depth": 10.}],
              "uncertainty": {"mode": "none"}}
    before = copy.deepcopy(source)
    original = build(source).parent_distribution
    original.extrapolation = ExtrapolationSides.BOTH
    source["extension"] = {"mode": "normal_z", "frequent_aep": .99, "rare_aep": 1e-8}
    curve = build(source)
    parent = curve.parent_distribution
    assert parent.extrapolation == ExtrapolationSides.NONE
    aeps = [.99, .8, .5, .4, .1, .01, 1e-5, 1e-8]
    np.testing.assert_allclose(parent.inverse_cdf(1-np.array(aeps)), original.inverse_cdf(1-np.array(aeps)), rtol=2e-15)
    assert parent.x_values[[1, 2]].tolist() == [5., 10.]
    preview = preview_supplied_frequency(curve, definition=source)
    assert preview["source_rows"] == before["rows"]
    assert preview["extension"]["onset_frequent_aep"] == .5
    assert preview["coverage"]["frequent_aep"] == .99
    assert preview["coverage"]["rare_aep"] == 1e-8
    assert source["rows"] == before["rows"]


@pytest.mark.parametrize("bounds", [(1., 1e-8), (.4, 1e-8), (.99, .02)])
def test_extension_refuses_invalid_or_contracting_bounds(bounds):
    source = {"kind": "tabular", "rows": [{"aep": .5, "depth": 5.}, {"aep": .01, "depth": 10.}],
              "uncertainty": {"mode": "none"},
              "extension": {"mode": "normal_z", "frequent_aep": bounds[0], "rare_aep": bounds[1]}}
    with pytest.raises(ValueError, match="extension"):
        build(source)
