"""Foundation edge contracts against the runtime specification and exact unit definitions.

The ``from System import ...`` imports below are the .NET base-class-library references that pin Stochastics'
pure-Python replays of .NET conventions (``BinaryWriter``, ``DateTime``, ``Math``); they are the one accepted
use of ``System`` in the tests (an accepted .NET exception), reached through the runtime ``pynumerics`` starts.
"""

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

from stochastics import _dotnet as d, _units as u
from stochastics._dotnet import netmath as m
from pynumerics.distributions import standard_cdf


def test_binary_writer_identity_including_long_utf8_and_signed_zero():
    standard_cdf(0.0)  # Initialize the shared CoreCLR runtime.
    from System import Boolean, Double, Int32, Int64, String
    from System.IO import BinaryWriter, MemoryStream

    stream = MemoryStream()
    writer = BinaryWriter(stream)
    text = "water-" + "é" * 100
    writer.Write(String(text))
    writer.Write(Int32(-123))
    writer.Write(Int64(2 ** 40))
    writer.Write(Double(-0.0))
    writer.Write(Boolean(True))
    writer.Flush()
    ours = d.BinaryHash().string(text).int32(-123).int64(2 ** 40).double(-0.0).boolean(True).hexdigest()
    assert ours == hashlib.sha256(bytes(stream.ToArray())).hexdigest()
    writer.Dispose()


@pytest.mark.parametrize("year", [1, 1900, 2000, 2024, 9999])
def test_calendar_and_fractional_hours_equal_dotnet(year):
    standard_cdf(0.0)
    from System import DateTime

    start = DateTime(year, 1, 1)
    assert d.year_start(year) == start.Ticks
    assert d.year_of(start.Ticks) == year
    ticks = start.Ticks + 1234567
    assert d.format_round_trip(ticks) == DateTime(ticks).ToString("O")
    for hours in (0.0, 1.1, 0.00000001):
        assert d.add_hours(ticks, hours) == DateTime(ticks).AddHours(hours).Ticks


def test_argument_and_calendar_refusals():
    assert isinstance(d.out_of_range("x"), ValueError)
    assert str(d.argument_error("bad", "x")) == "x: bad"
    assert str(d.argument_error("bad")) == "bad"
    token = object()
    assert d.require_not_none(token, "x") is token
    assert d.require_text("water", "x") == "water"
    for value in (None, 2):
        with pytest.raises(TypeError):
            d.require_text(value, "x")
    with pytest.raises(TypeError):
        d.require_not_none(None, "x")
    for value in ("", " ", "\u2003"):
        assert d.is_null_or_white_space(value)
        with pytest.raises(ValueError):
            d.require_text(value, "x")
    assert not d.is_null_or_white_space("\x1c")  # Python and .NET differ here.
    for ticks, hours in ((0, -1.0), (d.MAX_TICKS, 1.0), (0, math.nan), (0, math.inf)):
        with pytest.raises(ValueError):
            d.add_hours(ticks, hours)
    for year in (0, 10000):
        with pytest.raises(ValueError):
            d.year_start(year)


@pytest.mark.parametrize("ours,native,values", [
    (m._log, "Log", [0.0, -1.0, 1.0, math.inf, math.nan]),
    (m._log10, "Log10", [0.0, -1.0, 10.0, math.nan]),
    (m._sqrt, "Sqrt", [-1.0, -0.0, 4.0, math.nan]),
    (m._exp, "Exp", [-math.inf, 0.0, 1000.0, math.nan]),
])
def test_math_edge_results_equal_dotnet(ours, native, values):
    standard_cdf(0.0)
    from System import Math

    for value in values:
        expected, actual = float(getattr(Math, native)(value)), ours(value)
        assert math.isnan(actual) if math.isnan(expected) else actual == expected


def test_remaining_math_bridge_contracts():
    assert m._pow(-2.0, 3.0) == -8.0
    assert m._pow(-1e308, 3.0) == -math.inf
    assert m._pow(0.0, -2.0) == math.inf
    assert math.isnan(m._pow(-2.0, 0.5))
    assert m._div(1.0, -0.0) == -math.inf
    assert math.isnan(m._div(0.0, 0.0))
    assert m._div(6.0, 2.0) == 3.0
    assert [m._sign(x) for x in (-2.0, 0.0, 2.0)] == [-1, 0, 1]
    with pytest.raises(ArithmeticError):
        m._sign(math.nan)
    for function in (m._net_min, m._net_max):
        assert math.isnan(function(math.nan, 1.0))
        assert math.isnan(function(1.0, math.nan))
    assert m._net_min(1.0, 2.0) == 1.0 and m._net_max(1.0, 2.0) == 2.0


def test_min_and_max_follow_dotnet_math_on_signed_zeros_and_nan():
    standard_cdf(0.0)
    from System import Math as net_math  # the .NET reference

    from stochastics._kernels.sampling import dotnet_max

    values = (-0.0, 0.0, -1.0, 1.0, math.inf, -math.inf, math.nan, -math.nan)
    for a in values:
        for b in values:
            for ours, expected in ((m._net_min(a, b), float(net_math.Min(a, b))),
                                   (m._net_max(a, b), float(net_math.Max(a, b))),
                                   (dotnet_max(a, b), float(net_math.Max(a, b)))):
                if math.isnan(expected):
                    # .NET returns the NaN operand (the first when both are NaN), keeping its sign.
                    assert math.isnan(ours) and math.copysign(1.0, ours) == math.copysign(1.0, expected), (a, b)
                else:
                    assert ours == expected and math.copysign(1.0, ours) == math.copysign(1.0, expected), (a, b)
    values = np.array([[1.0, 4.0]])
    np.testing.assert_array_equal(m._map(m._sqrt, values), [[1.0, 2.0]])
    assert m._result(values, False) is values
    assert m._result(np.asarray(2.0), True) == 2.0


def test_depth_unit_aliases_and_exact_conversion():
    for label in ("in", "inch", "inches", "english", "us", "US Customary"):
        assert u.normalize_depth_units(label) == "in"
    for label in ("mm", "millimeter", "millimeters", "millimetre", "millimetres", "metric", "si"):
        assert u.normalize_depth_units(label) == "mm"
    assert u.normalize_depth_units(None) is None
    assert u.depth_conversion_factor("in", "mm") == 25.4
    assert u.depth_conversion_factor("mm", "in") == 1.0 / 25.4
    assert u.depth_conversion_factor("mm", "mm") == u.depth_conversion_factor(None, None) == 1.0
    assert u.basin_depth_units(SimpleNamespace(UnitSystem="Metric")) == "mm"
    assert u.basin_depth_units(SimpleNamespace(UnitSystem="USCustomary")) == "in"
    with pytest.raises(ValueError):
        u.normalize_depth_units("feet")
    with pytest.raises(ValueError):
        u.depth_conversion_factor(None, "mm")
