"""Compiled loops behind the hot paths of the package (internal).

The functions here are numba-compiled versions of loops the public modules used to run in Python
or as large NumPy temporaries. Each one performs the same floating-point operations in the same
order as the code it replaces, so every result is bit-identical (``fragility`` is the one module that
states its own algorithm, a per-deviate root, under the same rules):

- every reduction is a plain sequential loop from a zero accumulator (``fastmath`` is off, so
  the compiler may neither reassociate nor contract a multiply and an add);
- ``prange`` only spreads independent rows (placements, columns, storms) over threads, and each
  thread runs the whole sequential reduction of its row;
- compensated (Kahan) sums keep their exact operation sequence.

Parallel kernels are safe to call from any number of Python threads. numba's ``workqueue``
threading layer, the one it selects where neither OpenMP nor TBB is available (slim Linux images
among them), aborts the process when two threads enter parallel regions at once, so every
parallel kernel runs under one process-wide lock: concurrent callers take turns, each call still
uses every core, and no result depends on the interleaving.

Compilation results are cached on disk (``cache=True``), so a process pays the compile cost
once per installed version.
"""

import functools
import threading

import numba

__all__ = ["JIT", "PARALLEL_JIT", "PARALLEL_LOCK"]

JIT = numba.njit(cache=True, fastmath=False, nogil=True)
"""The decorator of the sequential kernels."""

PARALLEL_LOCK = threading.Lock()
"""The lock every parallel kernel holds while it runs."""

_parallel = numba.njit(cache=True, fastmath=False, nogil=True, parallel=True)


def PARALLEL_JIT(function):  # noqa: N802 - a decorator constant, named like JIT
    """Compile a kernel that spreads independent rows over threads, serialized across Python threads.

    The returned callable keeps the compiled dispatcher as ``dispatcher``. Parallel kernels never
    call one another, so the lock is never taken twice by one thread.
    """
    dispatcher = _parallel(function)

    @functools.wraps(function)
    def locked(*args):
        with PARALLEL_LOCK:
            return dispatcher(*args)

    locked.dispatcher = dispatcher
    return locked
