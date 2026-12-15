# Chain-sampler benchmarks: provenance and tolerances

Reference outputs of independent implementations, replayed by `tests/chains/test_benchmarks.py`. They are benchmark data. Every file carries `#` provenance lines
naming its generator, the package versions and the seeds. Regeneration is deliberate: rerun the
generator, review the diff, commit.

Setup: R 4.4.3 with the project-local library from `verification/r/install.R`
(`verification/r/.library/`, gitignored); `arch` in a throwaway environment
(`py -3.14 -m venv verification/python/.venv-bench` then `pip install arch numpy`; gitignored).
Run every generator from the repository root.

| File | Generator | Reference | Licence of the reference | Check | Tolerance |
|---|---|---|---|---|---|
| `benchmark_series.csv` | `verification/python/chains/make_series.py` | (inputs: seven synthetic series, NumPy `default_rng`) | | | |
| `block_length_np.csv` | `verification/r/chains/block_length_np.R` | R `np::b.star(x, round = FALSE)` 0.60.20 | GPL (run only) | `optimal_block_length` stationary and circular | 1e-10 relative |
| `block_length_arch.csv` | `verification/python/chains/arch_benchmarks.py` | Python `arch.bootstrap.optimal_block_length` 8.0.0 | NCSA (run only) | as above | 1e-10 relative |
| `knn_weathergenr_record.csv`, `knn_weathergenr_cases.csv`, `knn_weathergenr_chains.csv` | `verification/r/chains/knn_weathergenr.R` | Deltares `weathergenr` 2.0.1 `.knn_draw_one_rank` (GitHub `ee752a08`) | MIT (LICENSE file checked) | `knn(..., ties="index")` driven by the exported uniforms | draw for draw (exact) |
| `knn_npred_cases.csv`, `knn_npred_chains.csv` | `verification/r/chains/knn_npred.R` | `NPRED::knn` 1.1.0 (`reg = FALSE`, `tailcorrection = FALSE`, `extrap = FALSE`) | GPL-3 (run only, never read or ported) | `knn` (Lall-Sharma, default and fixed `k`) driven by the exported uniforms | draw for draw (exact) |
| `knn_npred_ties.csv` | `verification/r/chains/knn_npred.R` | `NPRED::knn` at a dry state of the zero-inflated series | GPL-3 (run only) | successor values equal `ties="index"`; `ties="share"` recovers the exact tied-group law | exact; 5 binomial SE |
| `bootstrap_replicates_r.csv`, `bootstrap_runs_r.csv` | `verification/r/chains/bootstrap_r.R` | `boot::tsboot` 1.3.32 (`geom`, `fixed`), `tseries::tsbootstrap` 0.10.61 (`stationary`, `block`) | boot: Unlimited; tseries: GPL-2 or GPL-3 (run only) | `stationary(circular=True)` and `block` replicate statistics and run lengths | KS p > 0.01; means 5 SE |
| `bootstrap_replicates_arch.csv`, `bootstrap_runs_arch.csv` | `verification/python/chains/arch_benchmarks.py` | `arch.bootstrap.StationaryBootstrap`, `MovingBlockBootstrap` 8.0.0 | NCSA (run only) | as above | KS p > 0.01; means 5 SE |

## What each check establishes

- **Draw for draw (weathergenr, NPRED).** Both references take R's Mersenne Twister uniforms and
  invert the cumulative 1/j rank weights; the sampler given the same uniforms through its
  uniform-array draw path reproduces every index of 2,195 weathergenr draws (five cases: no window,
  day-of-year ±15 and ±10 with the position anchor, month ±1 with the event anchor and `k = 7`, one to
  three features with feature weights, a record with gaps and two leap days) and 1,200 NPRED draws
  (three chains, including `n = 999` candidates where ⌊0.5 + √n⌋ = 32 differs from ⌊√n⌋ = 31).
  weathergenr's daily generator pre-filters candidates by its Markov occurrence states, uses monthly
  anomalies, a ±3-day window and a same-year rule; the generator bypasses all of that and calls the
  rank kernel directly, supplying the sampler's pool, standardization (feature weights
  ω_m / sd_m² over the pool), neighbour count, first pick and successor rule. Both references select
  the first rank with u ≤ c_r and the sampler the first with u < c_r: they differ only for a uniform
  exactly equal to a cut point, which none of the exported uniforms is. Both break equal distances
  by record order, the sampler's `ties="index"`.
- **Ties.** On the zero-inflated rain series every dry day ties at distance zero. NPRED follows record
  order, so its 1/j head goes to the earliest dry days of the record (P(wet successor) 0.58 there);
  the sampler's default `ties="share"` spreads the tied mass over the whole group, so the successor is
  uniform over the dry days' successors and P(wet) equals their wet fraction (0.31), checked within
  five binomial standard errors. Sharing the tied mass removes the record-order bias of NPRED's tie break.
- **Distributional (bootstraps).** The references use other generators, so agreement is in law:
  two-sample Kolmogorov-Smirnov tests of the 2,000 replicate means, the 2,000 replicate lag-1
  autocorrelations and the pooled run lengths (maximal runs of consecutive indices; circular methods
  continue `n → 1`), each with p > 0.01 at the committed seeds, and the means within five combined
  standard errors. The run lengths within one replicate are not independent (they sum to `n`), so the
  KS p-value of the pooled runs is approximate; it is a screen for a wrong block law, which the exact
  geometric law and the restart-uniform mean pin in `test_statistics.py`. Observed p-values
  at the committed seeds: 0.026 to 1.0.
- **Politis-White (np, arch).** Same formulas in a different summation order: the seven committed
  series agree below 1e-14. The references estimate the autocorrelations of the bandwidth search from
  lag subsamples (not all in the same way), the sampler from R(k)/R(0) as the paper defines them;
  where an autocorrelation lies within rounding of the significance bound at the edge of the run the
  three can pick different bandwidths (39 of a random panel of 1,500 autoregressive, moving-average
  and integrated series of lengths 12 to 1,500 against arch; np and arch themselves disagree on some
  short series). The committed series are not
  in that regime.
