"""Write the committed input series of the chain-sampler benchmarks (``tests/chains/assets/benchmark_series.csv``).

The series are synthetic and deterministic (NumPy ``default_rng`` with fixed seeds): autoregressive
series of several memories and lengths, white noise, a moving average, a negative autoregression
and a seasonal zero-inflated daily rainfall-like series. The benchmark generators in R and Python
read this file, so every reference implementation sees the same bits. Values are written as
Python's shortest round-trip text, which R's ``as.numeric`` and NumPy read back exactly.

Run from the repository root::

    python verification/python/chains/make_series.py
"""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

SERIES = (
    # name, generator, length, seed
    ("ar1_p06_n500", "ar1:0.6", 500, 20261018),
    ("ar1_p09_n2000", "ar1:0.9", 2000, 20261019),
    ("ar1_m05_n800", "ar1:-0.5", 800, 20261020),
    ("white_n300", "white", 300, 20261021),
    ("ma3_n1000", "ma3", 1000, 20261022),
    ("ar1_p03_n60", "ar1:0.3", 60, 20261023),
    ("rain_n3650", "rain", 3650, 20261024),
)


def generate(kind: str, n: int, seed: int) -> np.ndarray:
    """Return one synthetic series."""
    rng = np.random.default_rng(seed)
    if kind.startswith("ar1:"):
        phi = float(kind.split(":")[1])
        eps = rng.standard_normal(n + 200)
        x = np.empty(n + 200)
        x[0] = eps[0] / np.sqrt(1.0 - phi * phi)
        for t in range(1, n + 200):
            x[t] = phi * x[t - 1] + eps[t]
        return x[200:]
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "ma3":
        eps = rng.standard_normal(n + 3)
        return eps[3:] + 0.7 * eps[2:-1] + 0.4 * eps[1:-2] + 0.2 * eps[:-3]
    if kind == "rain":
        day = np.arange(n)
        wet_probability = 0.35 + 0.2 * np.cos(2.0 * np.pi * day / 365.0)
        wet = rng.random(n) < wet_probability
        amount = rng.gamma(0.7, 8.0, n)
        return np.where(wet, np.round(amount, 1), 0.0)
    raise ValueError(kind)


def main() -> None:
    """Write the series file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="tests/chains/assets/benchmark_series.csv")
    args = parser.parse_args()
    lines = [
        "# generator: verification/python/chains/make_series.py",
        f"# numpy {np.__version__}; python {platform.python_version()}",
        "# seeds: " + "; ".join(f"{name}={seed}" for name, _, _, seed in SERIES),
        "series,t,value",
    ]
    for name, kind, n, seed in SERIES:
        values = generate(kind, n, seed)
        lines.extend(f"{name},{t},{float(v)!r}" for t, v in enumerate(values))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
