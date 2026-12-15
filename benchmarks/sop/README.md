# SOP v1 and v2 performance measurement

Scripts that measure where SOP v1 and SOP v2 spend time and memory on a real basin (the Duwamish study), so optimizations are aimed at measured hotspots and proven by before-and-after receipts. Each writes a JSON
receipt through `benchmarks/suite/_receipt.py` (machine, interpreter, library and Numerics versions, git revision).

| Script | Measures |
|---|---|
| `stage_copy.py` | Copies a study's written folders (`data_dir`, `out_dir`, `pot_dir`) to a perf area, verified by SHA-256, and writes a study file pointing at the copies. Other inputs stay in place and are only read. |
| `run_timed.py` | A whole study run (`stochastics.study.sst_run.main` with `--force`, imported, in a fresh process): per step, wall, CPU seconds, vCPU, peak resident memory of the process tree, read and write bytes, and the machine's load from other processes. Snapshots the read-only inputs before and after each run. |
| `profile_step.py` | One step in process, under `cProfile` (`--mode time`: own time by module, top functions) or `tracemalloc` (`--mode memory`: the allocation sites alive near the peak). |
| `event_path.py` | The package calls of the plugin's event path on a study's catalog: catalog load, binding, kernels, prepared cache, fixed-quota recipe generation at several sizes (ms an event), recipe write, DSS writing. |
| `plugin_actions.py` | The plugin's own actions (`run-local`), one process each: wall, mean and peak vCPU, peak memory, I/O. |
| `hotspots.py` | Ranks the steps of run receipts by share of wall time, with peak memory and the owner of each step's module. |

## Machine rules

Heavy runs hold `heavy-io.lock` in the lock folder named by `STOCHASTICS_LOCKS` and do not start
while `full-suite.lock` exists; the sampler records whether it appeared during a run. Data and outputs go under
a perf area outside the repository (`PERF` in the examples; `STUDIES` holds the original study files).

## Typical sequence

```powershell
python benchmarks/sop/stage_copy.py --dest PERF --study STUDIES/duwamish-sop-v1.json STUDIES/duwamish-sop-v2.json
python benchmarks/sop/run_timed.py PERF/studies/duwamish-sop-v1.json --repeats 3 --out PERF/receipts
python benchmarks/sop/run_timed.py PERF/studies/duwamish-sop-v2.json --out PERF/receipts
python benchmarks/sop/profile_step.py PERF/studies/duwamish-sop-v2.json meteorology --mode memory --out PERF/profiles
python benchmarks/sop/hotspots.py PERF/receipts/sop-study-*.json
```

## Limits

- Step boundaries come from the runner's `timings.csv`, to the second; samples are once a second by default.
- A child process that ends keeps the CPU and I/O counts of its last sample, so a short-lived worker loses at most one
  interval. On Windows the I/O counters include all I/O operations of a process, not only disk.
- `cProfile` shows a compiled kernel (numba, .NET, a numpy ufunc) as one call. `tracemalloc` does not see child
  processes; their memory is in `run_timed.py`'s tree peak.
- A step shorter than one sample interval has no sampled peak or load (the runner's own `peak_rss_gb` still holds).
- `stage_copy.py` adds and verifies files but never deletes: stage into a new perf area rather than onto an old one.
  Lock queue lines are rewritten in place, so two runs adding a line at the same instant can lose one.
- Profiled runs are slower than plain runs; the wall-time baseline is `run_timed.py` alone. A profile stops itself past
  `--max-rss-gb` (default 40) and may run with `--no-lock`, since it measures shares, not wall time. Profile a scratch
  copy of a study, never a bundle other runs read.

Tests: `pytest benchmarks/sop/test_sop_harness.py`.
