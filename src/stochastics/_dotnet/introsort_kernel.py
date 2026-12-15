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

"""Compiled replay of .NET's ``Array.Sort(keys, items)`` introsort for double keys.

The steps are those of the Python replay ``stochastics._dotnet.introsort._intro_sort`` (median-of-three quicksort,
insertion sort on partitions of at most sixteen, heapsort at the depth limit). The recursion on
the right partition is replaced by an explicit stack: partitions are disjoint and each one's
result depends only on its own contents and its depth budget, so the processing order of the
pending partitions does not change the final arrangement.
"""

from __future__ import annotations

import numpy as np

from stochastics._kernels import JIT

_SIZE_THRESHOLD = 16


@JIT
def _swap(keys, values, i, j):
    """Swap the pairs at ``i`` and ``j``."""
    key = keys[i]
    keys[i] = keys[j]
    keys[j] = key
    value = values[i]
    values[i] = values[j]
    values[j] = value


@JIT
def _swap_if_greater(keys, values, i, j):
    """``SwapIfGreaterWithValues``."""
    if keys[i] > keys[j]:
        _swap(keys, values, i, j)


@JIT
def _insertion_sort(keys, values, lo, length):
    """The insertion sort of a span."""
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


@JIT
def _down_heap(keys, values, lo, i, n):
    """The heapsort's sift-down (one-based heap indices over the span at ``lo``)."""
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


@JIT
def _heap_sort(keys, values, lo, n):
    """The heapsort fallback over a span."""
    for i in range(n >> 1, 0, -1):
        _down_heap(keys, values, lo, i, n)
    for i in range(n, 1, -1):
        _swap(keys, values, lo, lo + i - 1)
        _down_heap(keys, values, lo, 1, i - 1)


@JIT
def _pick_pivot_and_partition(keys, values, lo, length):
    """Median-of-three pivot, partition, pivot into place; returns its span-relative index."""
    hi = length - 1
    middle = hi >> 1
    _swap_if_greater(keys, values, lo, lo + middle)
    _swap_if_greater(keys, values, lo, lo + hi)
    _swap_if_greater(keys, values, lo + middle, lo + hi)
    pivot = keys[lo + middle]
    _swap(keys, values, lo + middle, lo + hi - 1)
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
        _swap(keys, values, lo + left, lo + right)
    if left != hi - 1:
        _swap(keys, values, lo + left, lo + hi - 1)
    return left


@JIT
def intro_sort(keys, values, depth_limit):
    """Sort ``keys`` ascending in place, carrying ``values``, exactly as the introsort arranges ties."""
    stack_lo = np.empty(64 + 2 * depth_limit, dtype=np.int64)
    stack_size = np.empty(64 + 2 * depth_limit, dtype=np.int64)
    stack_depth = np.empty(64 + 2 * depth_limit, dtype=np.int64)
    top = 0
    stack_lo[0] = 0
    stack_size[0] = keys.size
    stack_depth[0] = depth_limit
    top = 1
    while top > 0:
        top -= 1
        lo = stack_lo[top]
        size = stack_size[top]
        depth = stack_depth[top]
        while size > 1:
            if size <= _SIZE_THRESHOLD:
                if size == 2:
                    _swap_if_greater(keys, values, lo, lo + 1)
                elif size == 3:
                    _swap_if_greater(keys, values, lo, lo + 1)
                    _swap_if_greater(keys, values, lo, lo + 2)
                    _swap_if_greater(keys, values, lo + 1, lo + 2)
                else:
                    _insertion_sort(keys, values, lo, size)
                break
            if depth == 0:
                _heap_sort(keys, values, lo, size)
                break
            depth -= 1
            p = _pick_pivot_and_partition(keys, values, lo, size)
            stack_lo[top] = lo + p + 1
            stack_size[top] = size - (p + 1)
            stack_depth[top] = depth
            top += 1
            size = p
