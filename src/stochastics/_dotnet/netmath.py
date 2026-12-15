"""The .NET ``Math`` conventions over the C runtime's transcendental functions (private).

The forcing kernels follow .NET arithmetic that calls ``Math.Log``, ``Math.Exp``, ``Math.Pow`` and
``Math.Sqrt``. .NET implements those by calling the platform C runtime (the UCRT on Windows,
glibc on Linux), the same functions Python's ``math`` module calls, so ``math.log(x)`` and
``Math.Log(x)`` return the same bits on the same platform. They differ only at the edges: .NET
returns ``-inf``, ``+inf`` or NaN where Python raises. These helpers keep the C runtime's values
and apply the .NET edge results, so a kernel can call them in the .NET operation order.

They are not numerical methods: anything RMC.Numerics provides (special functions, distribution
members, ``Tools.Expm1`` and ``Tools.Log1p``, interpolation, statistics) is called through
``pynumerics``, never reproduced here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = ["_div", "_exp", "_log", "_log10", "_map", "_net_max", "_net_min", "_pow", "_result", "_sign", "_sqrt"]


def _log(x: float) -> float:
    """Return ``Math.Log(x)``: ``-inf`` at zero and NaN below zero instead of raising."""
    if x > 0.0:
        return math.log(x)
    if x == 0.0:
        return -math.inf
    return math.nan


def _log10(x: float) -> float:
    """Return ``Math.Log10(x)`` with the .NET conventions at zero and below."""
    if x > 0.0:
        return math.log10(x)
    if x == 0.0:
        return -math.inf
    return math.nan


def _exp(x: float) -> float:
    """Return ``Math.Exp(x)``: ``+inf`` on overflow instead of raising."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _sqrt(x: float) -> float:
    """Return ``Math.Sqrt(x)``: NaN below zero instead of raising."""
    return math.sqrt(x) if x >= 0.0 else math.nan


def _pow(x: float, y: float) -> float:
    """Return ``Math.Pow(x, y)`` with the IEEE conventions .NET follows instead of raising."""
    try:
        return math.pow(x, y)
    except OverflowError:
        odd = float(y).is_integer() and math.fmod(y, 2.0) != 0.0
        return -math.inf if x < 0.0 and odd else math.inf
    except ValueError:
        if x == 0.0:
            odd = float(y).is_integer() and math.fmod(y, 2.0) != 0.0
            return -math.inf if odd and math.copysign(1.0, x) < 0.0 else math.inf
        return math.nan


def _div(a: float, b: float) -> float:
    """Return the IEEE quotient ``a / b``: signed infinity or NaN for a zero divisor instead of raising."""
    if b != 0.0:
        return a / b
    if math.isnan(a) or a == 0.0:
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _sign(x: float) -> int:
    """Return ``Math.Sign(x)`` (-1, 0 or 1); like .NET, refuse NaN."""
    if math.isnan(x):
        raise ArithmeticError("Function does not accept floating point Not-a-Number values.")
    return (x > 0.0) - (x < 0.0)


def _net_min(a: float, b: float) -> float:
    """Return ``Math.Min(a, b)``: the NaN argument when either is NaN (``a`` when both are), and -0.0 is the smaller zero."""
    if math.isnan(a):
        return a
    if math.isnan(b):
        return b
    if a != b:
        return a if a < b else b
    return a if math.copysign(1.0, a) < 0.0 else b


def _net_max(a: float, b: float) -> float:
    """Return ``Math.Max(a, b)``: the NaN argument when either is NaN (``a`` when both are), and +0.0 is the larger zero."""
    if math.isnan(a):
        return a
    if math.isnan(b):
        return b
    if a != b:
        return a if a > b else b
    return a if math.copysign(1.0, b) < 0.0 else b


def _map(function: Callable[[float], float], values: np.ndarray) -> np.ndarray:
    """Apply a scalar function element by element, keeping the array's shape."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    out = np.fromiter(map(function, flat.tolist()), dtype=np.float64, count=flat.size)
    return out.reshape(np.shape(values))


def _result(array: np.ndarray, scalar: bool) -> Any:
    """Return a float for scalar input and the array otherwise."""
    return float(array) if scalar else array
