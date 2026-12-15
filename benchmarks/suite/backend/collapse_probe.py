"""Time the time-collapse kernel at the Trinity block size (24 steps, 117 x 155 cells) on 1, 4 and all threads.

Run it under each threading setting (default OpenMP, ``OMP_WAIT_POLICY=PASSIVE``, ``NUMBA_THREADING_LAYER=workqueue``)
to see how the cell-level parallel loop behaves on a loaded host. Prints milliseconds a storm; writes no receipt.
"""

import time

import numba
import numpy as np

from stochastics._kernels import transposition

block = np.random.default_rng(1).random((24, 117 * 155), dtype=np.float32)
field = np.empty(block.shape[1])
collapse = transposition.collapse_over_time
collapse(block, field)
for threads in (1, 4, numba.config.NUMBA_NUM_THREADS):
    numba.set_num_threads(threads)
    start = time.perf_counter()
    for _ in range(50):
        collapse(block, field)
    print(threads, "threads ms/storm", (time.perf_counter() - start) / 50 * 1e3)
start = time.perf_counter()
for _ in range(50):
    block.astype(np.float64).sum(axis=0)
print("numpy ms/storm", (time.perf_counter() - start) / 50 * 1e3)
print("layer", numba.threading_layer())
