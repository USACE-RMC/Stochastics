"""Record NumPy 1.26.4's float64 ``argsort(kind="quicksort")`` on arrays with many ties.

Runs inside the stormhub reference image (``tests/exports/fixtures/stac/README.md``), whose NumPy
1.26.4 is stormhub 6819c65's pin, on a CPU without AVX-512 (``numpy.show_runtime()`` lists AVX2 as
the widest extension found), where the call runs NumPy's portable introsort. The arrays are seeded:
tie-heavy two-decimal values of 0 to 5,000 elements, a few with NaN, and sorted, reversed and
organ-pipe inputs. It writes ``numpy126_argsort.npz`` beside itself: every array ``vK`` and its
order ``vK_order``. Usage: ``docker run --rm -v <this directory>:/w -w /w stormhub-stac-reference
python numpy126_argsort_reference.py``.
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Write the arrays and NumPy's orders."""
    rng = np.random.default_rng(7)
    cases = []
    for n in (0, 1, 2, 3, 5, 15, 16, 17, 18, 19, 33, 100, 1000, 5000):
        for levels in (1, 2, 5, 50, 1000000):
            values = np.round(rng.integers(0, levels, n) / 100.0, 2).astype(np.float64)
            if n > 10 and levels == 50:
                values[rng.integers(0, n, 3)] = np.nan
            cases.append(values)
    for n in (1000, 4000):
        cases += [np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64)[::-1].copy(),
                  np.concatenate([np.arange(n // 2), np.arange(n // 2)[::-1]]).astype(np.float64)]
    arrays = {}
    for index, values in enumerate(cases):
        arrays[f"v{index}"] = values
        arrays[f"v{index}_order"] = values.argsort(kind="quicksort").astype(np.int64)
    arrays["numpy_version"] = np.array(np.__version__)
    np.savez_compressed(HERE / "numpy126_argsort.npz", **arrays)


if __name__ == "__main__":
    main()
