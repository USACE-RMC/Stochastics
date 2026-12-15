# This file holds code adapted from the .NET runtime (https://github.com/dotnet/runtime: the introsort of
# ArraySortHelper), used under the MIT License. Stochastics itself is under the Zero-Clause BSD licence (LICENSE); the
# notice below covers the ported code and stays with it.
#
# Copyright (c) .NET Foundation and Contributors
#
# All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

""".NET's ``Array.Sort(keys, items)`` introsort for double keys, replayed step for step (private).

.NET sorts double keys with an introsort: median-of-three quicksort, insertion sort on partitions of at most
sixteen pairs, heapsort at the depth limit ``2 (floor(log2 n) + 1)``. It is unstable, so the order of tied keys,
and of the values riding on them, is the algorithm's, and code that must reproduce a .NET sort of tied keys must replay
it. ``sort_pairs`` sorts through the compiled ``stochastics._dotnet.introsort_kernel.intro_sort`` whenever a span
holds tied keys; ``_intro_sort`` and its helpers here are the readable Python reference the kernel is tested
against move for move.
"""

from __future__ import annotations

import numpy as np

from stochastics._dotnet import introsort_kernel as _kernel

__all__ = ["sort_pairs"]

_INTROSORT_SIZE_THRESHOLD = 16
"""Partitions of at most this many pairs are finished by insertion sort."""


def _swap_if_greater(keys: list[float], values: list[float], i: int, j: int) -> None:
    """``SwapIfGreaterWithValues``: swap the pairs at ``i`` and ``j`` when the first key is the greater."""
    if keys[i] > keys[j]:
        keys[i], keys[j] = keys[j], keys[i]
        values[i], values[j] = values[j], values[i]


def _insertion_sort(keys: list[float], values: list[float], lo: int, length: int) -> None:
    """The introsort's insertion sort of a span (partitions of at most sixteen pairs)."""
    for i in range(lo, lo + length - 1):
        t = keys[i + 1]
        t_value = values[i + 1]
        j = i
        while j >= lo and t < keys[j]:
            keys[j + 1] = keys[j]
            values[j + 1] = values[j]
            j -= 1
        keys[j + 1] = t
        values[j + 1] = t_value


def _down_heap(keys: list[float], values: list[float], lo: int, i: int, n: int) -> None:
    """The heapsort's sift-down over the span starting at ``lo`` (one-based heap indices)."""
    d = keys[lo + i - 1]
    d_value = values[lo + i - 1]
    while i <= n >> 1:
        child = 2 * i
        if child < n and keys[lo + child - 1] < keys[lo + child]:
            child += 1
        if not d < keys[lo + child - 1]:
            break
        keys[lo + i - 1] = keys[lo + child - 1]
        values[lo + i - 1] = values[lo + child - 1]
        i = child
    keys[lo + i - 1] = d
    values[lo + i - 1] = d_value


def _heap_sort(keys: list[float], values: list[float], lo: int, n: int) -> None:
    """The introsort's heapsort fallback over a span."""
    for i in range(n >> 1, 0, -1):
        _down_heap(keys, values, lo, i, n)
    for i in range(n, 1, -1):
        keys[lo], keys[lo + i - 1] = keys[lo + i - 1], keys[lo]
        values[lo], values[lo + i - 1] = values[lo + i - 1], values[lo]
        _down_heap(keys, values, lo, 1, i - 1)


def _pick_pivot_and_partition(keys: list[float], values: list[float], lo: int, length: int) -> int:
    """``PickPivotAndPartition``: median-of-three pivot, partition, pivot into place; its span-relative index."""
    hi = length - 1
    middle = hi >> 1
    _swap_if_greater(keys, values, lo, lo + middle)
    _swap_if_greater(keys, values, lo, lo + hi)
    _swap_if_greater(keys, values, lo + middle, lo + hi)
    pivot = keys[lo + middle]
    keys[lo + middle], keys[lo + hi - 1] = keys[lo + hi - 1], keys[lo + middle]
    values[lo + middle], values[lo + hi - 1] = values[lo + hi - 1], values[lo + middle]
    left = 0
    right = hi - 1
    while left < right:
        left += 1
        while keys[lo + left] < pivot:
            left += 1
        right -= 1
        while pivot < keys[lo + right]:
            right -= 1
        if left >= right:
            break
        keys[lo + left], keys[lo + right] = keys[lo + right], keys[lo + left]
        values[lo + left], values[lo + right] = values[lo + right], values[lo + left]
    if left != hi - 1:
        keys[lo + left], keys[lo + hi - 1] = keys[lo + hi - 1], keys[lo + left]
        values[lo + left], values[lo + hi - 1] = values[lo + hi - 1], values[lo + left]
    return left


def _intro_sort(keys: list[float], values: list[float], lo: int, length: int, depth_limit: int) -> None:
    """``IntroSort`` over the span ``[lo, lo + length)``: quicksort, insertion sort below 17, heapsort at the depth limit."""
    partition_size = length
    while partition_size > 1:
        if partition_size <= _INTROSORT_SIZE_THRESHOLD:
            if partition_size == 2:
                _swap_if_greater(keys, values, lo, lo + 1)
                return
            if partition_size == 3:
                _swap_if_greater(keys, values, lo, lo + 1)
                _swap_if_greater(keys, values, lo, lo + 2)
                _swap_if_greater(keys, values, lo + 1, lo + 2)
                return
            _insertion_sort(keys, values, lo, partition_size)
            return
        if depth_limit == 0:
            _heap_sort(keys, values, lo, partition_size)
            return
        depth_limit -= 1
        p = _pick_pivot_and_partition(keys, values, lo, partition_size)
        _intro_sort(keys, values, lo + p + 1, partition_size - (p + 1), depth_limit)
        partition_size = p


def sort_pairs(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort keys ascending carrying their values, as .NET's ``Array.Sort(keys, items)`` orders tied keys.

    .NET sorts double keys with an introsort (median-of-three quicksort, insertion sort on partitions
    of at most sixteen, heapsort at depth ``2 (floor(log2 n) + 1)``), which is unstable: the order of
    tied keys, and so of the values that ride with them, is the algorithm's. A span without tied keys
    has one sorted order, so it goes through NumPy's sort; a span with ties replays the introsort step
    for step (the compiled ``stochastics._dotnet.introsort_kernel.intro_sort``; the Python ``_intro_sort``
    beside it is the readable reference). NaN keys are not expected (the assembler sorts valid
    outcomes only).

    Parameters
    ----------
    keys : numpy.ndarray
        The float64 keys.
    values : numpy.ndarray
        The float64 values, parallel to the keys.

    Returns
    -------
    sorted_keys : numpy.ndarray
        The keys ascending.
    sorted_values : numpy.ndarray
        The values in the keys' order.

    Examples
    --------
    >>> sort_pairs(np.array([3.0, 1.0, 2.0]), np.array([30.0, 10.0, 20.0]))
    (array([1., 2., 3.]), array([10., 20., 30.]))
    """
    key_array = np.asarray(keys, dtype=np.float64)
    value_array = np.asarray(values, dtype=np.float64)
    if key_array.shape != value_array.shape or key_array.ndim != 1:
        raise ValueError("keys and values must be one-dimensional arrays of the same length.")
    if key_array.size < 2:
        return (key_array.copy(), value_array.copy())
    if np.unique(key_array).size == key_array.size:
        order = np.argsort(key_array, kind="stable")
        return (key_array[order], value_array[order])
    sorted_keys = np.array(key_array, dtype=np.float64)
    sorted_values = np.array(value_array, dtype=np.float64)
    _kernel.intro_sort(sorted_keys, sorted_values, 2 * (sorted_keys.size.bit_length() - 1 + 1))
    return (sorted_keys, sorted_values)
