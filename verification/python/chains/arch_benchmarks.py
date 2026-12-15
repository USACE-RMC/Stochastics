"""Block-length selection and bootstrap replicates from Python ``arch.bootstrap`` on the committed series.

Writes three benchmark files under ``tests/chains/assets/`` for ``stochastics.chains``:

- ``block_length_arch.csv``: ``arch.bootstrap.optimal_block_length`` (Politis and White with the
  Patton-Politis-White correction) on every committed series;
- ``bootstrap_replicates_arch.csv`` and ``bootstrap_runs_arch.csv``: ``StationaryBootstrap`` and
  ``MovingBlockBootstrap`` replicates of the INDEX series of ``ar1_p06_n500`` reduced to the resampled
  series' mean and lag-1 autocorrelation, and the pooled run lengths (maximal runs of consecutive
  indices; the stationary bootstrap wraps, so ``n - 1 -> 0`` continues a run).

arch is a reference implementation run as a black box (its own generator, so the comparison is
distributional); it is installed in the throwaway benchmark environment, never in the package's.
Run from the repository root::

    verification/python/.venv-bench/Scripts/python verification/python/chains/arch_benchmarks.py
"""

from __future__ import annotations

import platform
from pathlib import Path

import arch
import numpy as np
from arch.bootstrap import MovingBlockBootstrap, StationaryBootstrap, optimal_block_length

ASSETS = Path("tests/chains/assets")
SERIES_NAME = "ar1_p06_n500"
MEAN_BLOCK = 10
REPLICATES = 2000
MAX_RUN = 200
SEEDS = {"arch_stationary": 21, "arch_moving_block": 22}


def read_series() -> dict[str, np.ndarray]:
    """Read the committed series file."""
    columns: dict[str, list[float]] = {}
    for line in (ASSETS / "benchmark_series.csv").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("series,"):
            continue
        name, _, value = line.split(",")
        columns.setdefault(name, []).append(float(value))
    return {name: np.array(values) for name, values in columns.items()}


def statistics(x: np.ndarray, index: np.ndarray) -> tuple[float, float]:
    """Return the resampled series' mean and lag-1 autocorrelation (divisor n)."""
    y = x[index]
    d = y - y.mean()
    return float(y.mean()), float(np.dot(d[1:], d[:-1]) / np.dot(d, d))


def run_lengths(index: np.ndarray, n: int, circular: bool) -> np.ndarray:
    """Return the lengths of the maximal runs of consecutive indices."""
    expected = index[:-1] + 1
    if circular:
        expected[expected == n] = 0
    breaks = np.flatnonzero(index[1:] != expected) + 1
    return np.diff(np.concatenate(([0], breaks, [index.size])))


def write(path: Path, lines: list[str]) -> None:
    """Write LF text."""
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")


def main() -> None:
    """Write the arch benchmark files."""
    series = read_series()
    versions = f"# arch {arch.__version__}; numpy {np.__version__}; python {platform.python_version()}"
    lines = ["# generator: verification/python/chains/arch_benchmarks.py", versions,
             "# arch.bootstrap.optimal_block_length(x): columns 'stationary' and 'circular'",
             "series,n,stationary,circular"]
    for name, x in series.items():
        selection = optimal_block_length(x)
        lines.append(f"{name},{x.size},{float(selection['stationary'].iloc[0])!r},"
                     f"{float(selection['circular'].iloc[0])!r}")
    write(ASSETS / "block_length_arch.csv", lines)

    x = series[SERIES_NAME]
    n = x.size
    header = ["# generator: verification/python/chains/arch_benchmarks.py", versions,
              f"# series {SERIES_NAME} (n = {n}); mean block length {MEAN_BLOCK}; {REPLICATES} replicates per method",
              "# arch_stationary: StationaryBootstrap (circular); arch_moving_block: MovingBlockBootstrap",
              "# seeds: numpy default_rng per method (" + ", ".join(f"{k} {v}" for k, v in SEEDS.items()) + ")"]
    replicate_lines = [*header, "method,replicate,mean,acf1"]
    run_lines = [*header, f"# run lengths above {MAX_RUN} pooled into length {MAX_RUN}", "method,length,count"]
    for name, cls, circular in (("arch_stationary", StationaryBootstrap, True),
                                ("arch_moving_block", MovingBlockBootstrap, False)):
        bootstrap = cls(MEAN_BLOCK, np.arange(n), seed=np.random.default_rng(SEEDS[name]))
        counts = np.zeros(MAX_RUN, dtype=np.int64)
        for r, (data, _) in enumerate(bootstrap.bootstrap(REPLICATES)):
            index = np.asarray(data[0], dtype=np.int64)
            mean, acf1 = statistics(x, index)
            replicate_lines.append(f"{name},{r},{mean:.12g},{acf1:.12g}")
            runs = np.minimum(run_lengths(index, n, circular), MAX_RUN)
            counts += np.bincount(runs, minlength=MAX_RUN + 1)[1:]
        run_lines.extend(f"{name},{length},{int(count)}" for length, count in enumerate(counts, start=1))
    write(ASSETS / "bootstrap_replicates_arch.csv", replicate_lines)
    write(ASSETS / "bootstrap_runs_arch.csv", run_lines)


if __name__ == "__main__":
    main()
