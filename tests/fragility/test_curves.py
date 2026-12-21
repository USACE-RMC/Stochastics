"""The response-curve record, its inverse, the mode and site combinations and the readers.

The inverse is checked at its edges (above the top load it is infinite); the combinations against closed forms.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from stochastics.fragility import (
    RESPONSE_CURVE_CONTRACT,
    RESPONSE_CURVE_VERSION,
    ResponseCurve,
    combine_modes,
    downscale,
    read_plugin_curves,
    read_response_function_xml,
    read_system_response,
    sqra_step,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _curve(loads, probabilities, **kwargs) -> ResponseCurve:
    fields = {"load_units": "ft", "structure": "levee-1"} | kwargs
    return ResponseCurve(loads, probabilities, **fields)


def test_inverse_above_top_is_inf() -> None:
    curve = _curve([50.0, 55.0, 60.0], [0.1, 0.3, 0.85])
    assert np.all(np.isposinf(curve.inverse([0.8500000000000001, 0.9, 1.0])))
    assert curve.inverse(0.85) == 60.0
    assert curve.inverse(0.0) == 50.0
    assert curve.inverse(0.05) == 50.0
    # A plateau resolves to its left edge.
    plateau = _curve([1.0, 2.0, 3.0, 4.0], [0.0, 0.4, 0.4, 1.0])
    assert plateau.inverse(0.4) == 2.0
    with pytest.raises(ValueError, match="u"):
        curve.inverse([0.5, 1.5])
    with pytest.raises(ValueError, match="u"):
        curve.inverse(math.nan)


def test_de_morgan_two_modes_closed_form() -> None:
    first = _curve([100.0, 120.0, 140.0], [0.0, 0.3, 0.9], mode="seepage")
    second = _curve([110.0, 130.0, 150.0], [0.1, 0.5, 1.0], mode="overtopping")
    combined = combine_modes([first, second], method="de-morgan")
    union = np.array([100.0, 110.0, 120.0, 130.0, 140.0, 150.0])
    np.testing.assert_array_equal(combined.loads, union)
    f1 = first.probability(union)
    f2 = second.probability(union)
    # The first mode saturates at 0.9. The second has a 0.1 atom at its first load, 110.
    np.testing.assert_allclose(f1, [0.0, 0.15, 0.3, 0.6, 0.9, 0.9], rtol=0, atol=1e-15)
    np.testing.assert_allclose(f2, [0.0, 0.1, 0.3, 0.5, 0.75, 1.0], rtol=0, atol=1e-15)
    # The combination is evaluated on the log survivals, so a small probability keeps its digits; it is the
    # product form to within two units in the last place.
    with np.errstate(divide="ignore"):
        assert combined.probabilities.tobytes() == (0.0 - np.expm1(np.log1p(-f1) + np.log1p(-f2))).tobytes()
    np.testing.assert_array_max_ulp(combined.probabilities, 1.0 - (1.0 - f1) * (1.0 - f2), maxulp=2)
    assert combined.mode is None and combined.structure == "levee-1"
    # The direct sum of these two passes 1 (f1 + f2 = 1.1 at 130), so it is refused, never clipped.
    with pytest.raises(ValueError, match="exceeds 1"):
        combine_modes([first, second], method="sum")
    with pytest.raises(ValueError, match="method"):
        combine_modes([first, second], method="max")
    with pytest.raises(ValueError, match="load_units"):
        combine_modes([first, _curve([1.0, 2.0], [0.0, 1.0], load_units="m")])
    with pytest.raises(ValueError, match="structure"):
        combine_modes([first, _curve([1.0, 2.0], [0.0, 1.0], structure="dam-2")])


def test_sum_combination_refuses_above_one() -> None:
    first = _curve([0.0, 1.0], [0.0, 0.3])
    second = _curve([0.0, 1.0], [0.0, 0.4])
    summed = combine_modes([first, second], method="sum")
    np.testing.assert_array_equal(summed.probabilities, [0.0, 0.3 + 0.4])
    with pytest.raises(ValueError, match="exceeds 1"):
        combine_modes([first, _curve([0.0, 1.0], [0.0, 0.8])], method="sum")


def test_downscale_k_sites_recovers_segment() -> None:
    segment = _curve([0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0], [0.0, 1e-6, 0.01, 0.2, 0.6, 0.97, 1.0],
                     load_units="percent-height")
    for sites in (1, 2, 5, 17):
        site_curve = downscale(segment, sites)
        np.testing.assert_array_equal(site_curve.loads, segment.loads)
        recovered = 1.0 - (1.0 - site_curve.probabilities) ** sites
        assert np.max(np.abs(recovered - segment.probabilities)) <= 1e-15, sites
    assert downscale(segment, 1).probabilities.tobytes() == segment.probabilities.tobytes()
    with pytest.raises(ValueError, match="sites"):
        downscale(segment, 0)
    with pytest.raises(TypeError, match="sites"):
        downscale(segment, 2.0)


def test_percent_height_round_trip() -> None:
    curve = _curve([412.0, 415.5, 420.0, 431.5, 434.0], [0.0, 0.001, 0.02, 0.85, 1.0], toe=412.0, top=431.5)
    percent = curve.as_percent_height()
    assert percent.load_units == "percent-height"
    np.testing.assert_allclose(percent.loads, 100.0 * (curve.loads - 412.0) / 19.5, rtol=0, atol=1e-12)
    assert percent.loads[0] == 0.0 and percent.loads[3] == 100.0
    assert percent.probabilities.tobytes() == curve.probabilities.tobytes()
    back = percent.as_elevation("ft")
    assert back.load_units == "ft" and back.toe == 412.0 and back.top == 431.5
    np.testing.assert_allclose(back.loads, curve.loads, rtol=1e-14, atol=0)
    # At another site the same percent-height curve converts with that site's geometry.
    other = percent.as_elevation("ft", toe=100.0, top=130.0)
    np.testing.assert_allclose(other.loads[[0, 3]], [100.0, 130.0], rtol=1e-15)
    with pytest.raises(ValueError, match="toe"):
        _curve([1.0, 2.0], [0.0, 1.0]).as_percent_height()
    with pytest.raises(ValueError, match="top"):
        _curve([1.0, 2.0], [0.0, 1.0], toe=5.0, top=5.0)


def test_record_round_trip() -> None:
    curve = _curve([1.0, 2.5, 4.0], [0.0, 0.25, 0.75], kind="system-response", mode="piping", toe=0.5, top=5.0)
    payload = curve.to_dict()
    assert payload["contract"] == RESPONSE_CURVE_CONTRACT == "stochastics.fragility.response-curve"
    assert payload["version"] == RESPONSE_CURVE_VERSION == "1.0"
    text = json.dumps(payload, allow_nan=False)
    again = ResponseCurve.from_dict(json.loads(text))
    assert again == curve
    assert again.loads.tobytes() == curve.loads.tobytes()
    with pytest.raises(ValueError, match="contract"):
        ResponseCurve.from_dict(payload | {"contract": "other"})
    with pytest.raises(ValueError, match="version"):
        ResponseCurve.from_dict(payload | {"version": "2.0"})
    with pytest.raises(ValueError, match="loads"):
        ResponseCurve.from_dict({k: v for k, v in payload.items() if k != "loads"})
    with pytest.raises(AttributeError):
        curve.structure = "other"  # type: ignore[misc]
    assert not curve.loads.flags.writeable


def test_sqra_step() -> None:
    step = sqra_step(147.53, 0.5, 200.0, epsilon=1e-6, load_units="ft", structure="dam-1")
    assert step.kind == "sqra-step"
    np.testing.assert_array_equal(step.loads, [0.0, 147.53 - 1e-6, 147.53, 200.0])
    np.testing.assert_array_equal(step.probabilities, [0.0, 0.0, 0.5, 0.5])
    assert np.isposinf(step.inverse(0.6))
    assert step.inverse(0.5) == 147.53
    with pytest.raises(ValueError, match="maximum_load"):
        sqra_step(147.53, 0.5, 100.0, epsilon=1e-6, load_units="ft", structure="dam-1")
    with pytest.raises(ValueError, match="conditional_probability"):
        sqra_step(147.53, 1.5, 200.0, epsilon=1e-6, load_units="ft", structure="dam-1")


def test_reader_refusals(tmp_path: Path) -> None:
    swapped = tmp_path / "swapped.csv"
    swapped.write_text("Location,Levee1\nProbability,Stage\n0,1\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="swapped"):
        read_plugin_curves(swapped, load_units="ft")
    with pytest.raises(ValueError, match="load_units"):
        read_plugin_curves(FIXTURES / "plugin_location.csv", load_units="furlongs")
    no_units = json.loads((FIXTURES / "system_response.json").read_text(encoding="utf-8"))
    del no_units["unitSystem"]
    path = tmp_path / "response.json"
    path.write_text(json.dumps(no_units), encoding="utf-8")
    with pytest.raises(ValueError, match="unitSystem"):
        read_system_response(path, structure="embankment")
    assert read_system_response(path, structure="embankment", load_units="m")["systemResponseCurve"].mean.load_units == "m"
    envelope = ET.fromstring("<SystemResponseFunction><Uncertainty><UncertainOrderedPairedData/></Uncertainty>"
                             "</SystemResponseFunction>")
    with pytest.raises(ValueError, match="Uncertainty"):
        read_response_function_xml(envelope, structure="dam-1", load_units="ft")


@pytest.mark.parametrize(("loads", "probabilities", "match"), [
    ([1.0, 1.0, 2.0], [0.0, 0.5, 1.0], "loads"),
    ([1.0, 3.0, 2.0], [0.0, 0.5, 1.0], "loads"),
    ([1.0, 2.0, 3.0], [0.0, 0.6, 0.5], "probabilities"),
    ([1.0, 2.0, 3.0], [0.0, 0.5, 1.5], "probabilities"),
    ([1.0, 2.0, 3.0], [-0.1, 0.5, 1.0], "probabilities"),
    ([1.0, 2.0, 3.0], [0.0, math.nan, 1.0], "probabilities"),
    ([1.0, math.inf], [0.0, 1.0], "loads"),
    ([1.0], [0.5], "two"),
    ([1.0, 2.0], [0.0, 0.5, 1.0], "same length"),
])
def test_refuses_nonmonotone(loads, probabilities, match) -> None:
    with pytest.raises(ValueError, match=match):
        _curve(loads, probabilities)


def test_refuses_bad_labels() -> None:
    with pytest.raises(ValueError, match="kind"):
        _curve([1.0, 2.0], [0.0, 1.0], kind="hazard")
    with pytest.raises(ValueError, match="load_units"):
        _curve([1.0, 2.0], [0.0, 1.0], load_units="feet")
    with pytest.raises(ValueError, match="structure"):
        _curve([1.0, 2.0], [0.0, 1.0], structure="")
