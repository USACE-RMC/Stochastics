"""Shared argument guards and message helpers of the frequency kernels (private).

The guards reproduce the ``ParameterizationGuards`` checks and message texts; a message names
the offending argument first (``"name: ..."``).
``ArgumentNullException`` maps to ``TypeError``, ``ArgumentException`` and
``ArgumentOutOfRangeException`` to ``ValueError``, ``InvalidOperationException`` to ``RuntimeError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


__all__ = ["argument_error", "null_error", "require_finite_non_negative", "require_finite_positive",
           "require_list"]


def argument_error(message: str, parameter: str) -> ValueError:
    """Return a ``ValueError`` naming the offending argument (the .NET ``ArgumentException``)."""
    return ValueError(f"{parameter}: {message}")


def null_error(parameter: str) -> TypeError:
    """Return a ``TypeError`` naming the argument that is None (the .NET ``ArgumentNullException``)."""
    return TypeError(f"{parameter} must not be None.")


def require_list(values: Any, minimum_count: int, parameter: str) -> list[float]:
    """Return the values as Python floats, applying ``ParameterizationGuards.RequireList``.

    Parameters
    ----------
    values : sequence of float or None
        The values.
    minimum_count : int
        The fewest values accepted.
    parameter : str
        The parameter name for the messages.

    Returns
    -------
    list of float
        The values.

    Raises
    ------
    TypeError
        If ``values`` is None.
    ValueError
        If fewer than ``minimum_count`` values are supplied.
    """
    if values is None:
        raise null_error(parameter)
    if isinstance(values, np.ndarray):
        result = [float(v) for v in np.asarray(values, dtype=np.float64).ravel().tolist()]
    elif isinstance(values, Sequence) or hasattr(values, "__iter__"):
        result = [float(v) for v in values]
    else:
        raise TypeError(f"{parameter} must be a sequence of numbers.")
    if len(result) < minimum_count:
        raise argument_error(f"At least {minimum_count} values are required.", parameter)
    return result


def require_finite_positive(value: float, parameter: str) -> float:
    """Return the value after ``ParameterizationGuards.RequireFinitePositive``.

    Parameters
    ----------
    value : float
        The value.
    parameter : str
        The parameter name for the message.

    Returns
    -------
    float
        The value.

    Raises
    ------
    ValueError
        If the value is not positive and finite.
    """
    value = float(value)
    if not (value > 0.0) or math.isnan(value) or math.isinf(value):
        raise argument_error("Value must be positive and finite.", parameter)
    return value


def require_finite_non_negative(value: float, parameter: str) -> float:
    """Return the value after ``ParameterizationGuards.RequireFiniteNonNegative``.

    Parameters
    ----------
    value : float
        The value.
    parameter : str
        The parameter name for the message.

    Returns
    -------
    float
        The value.

    Raises
    ------
    ValueError
        If the value is negative or not finite.
    """
    value = float(value)
    if value < 0.0 or math.isnan(value) or math.isinf(value):
        raise argument_error("Value must be non-negative and finite.", parameter)
    return value
