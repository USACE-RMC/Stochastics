"""Micro-benchmarks of the hot kernels on the synthetic world of ``conftest.py``.

Run with ``pytest benchmarks --benchmark-only``; each benchmark also asserts a cheap invariant so
a broken kernel cannot pass as a fast one. Compiled kernels are exercised once by the session
fixtures before timing, so the numbers are steady-state.
"""

from __future__ import annotations

import numpy as np

from stochastics.geometry import valid_placements
from stochastics.geometry.rasterize import rasterize
from stochastics.random import MersenneTwister
from stochastics.sampling.events import SstEventSampler, sample_events
from stochastics.transposition.analyzer import StormTranspositionAnalyzer
from stochastics.transposition.assembler import TotalProbabilityAssembler, sort_pairs
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.enumeration import TranspositionEnumeration
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import find_peak


def test_rasterize_watershed(benchmark, grid, watershed_polygon):
    mask = benchmark(rasterize, watershed_polygon, grid)
    assert mask.count > 100


def test_rasterize_domain(benchmark, grid, domain_polygon):
    mask = benchmark(rasterize, domain_polygon, grid)
    assert mask.count > 2000


def test_valid_placements(benchmark, mask_pair):
    watershed, domain = mask_pair
    region = benchmark(valid_placements, watershed, domain)
    assert region.count > 0


def test_kernels_prepare(benchmark, world):
    catalog, watershed, _, region = world
    kernels = benchmark(lambda: ResponseKernels(catalog, watershed, region).prepare())
    assert kernels.is_prepared


def test_enumerate_basin_average_depths(benchmark, kernels):
    storms = len(kernels.catalog.storms)
    result = benchmark(lambda: [kernels.enumerate_basin_average_depths(j) for j in range(storms)])
    assert sum(r.size for r in result) > 0


def test_enumeration_sweep(benchmark, kernels):
    enumeration = benchmark(TranspositionEnumeration.enumerate, kernels)
    assert enumeration.pair_count > 0


def test_depth_table_whole_block(benchmark, kernels):
    table = benchmark(TranspositionDepthTable.create, kernels, None)
    assert table.pair_count > 0


def test_depth_table_peak_duration(benchmark, kernels):
    table = benchmark(TranspositionDepthTable.create, kernels, 24.0)
    assert np.all(table.depths >= 0.0)


def test_depth_table_peak_fractional(benchmark, kernels):
    table = benchmark(TranspositionDepthTable.create, kernels, 23.5)
    assert np.all(table.depths >= 0.0)


def test_depth_table_survivals(benchmark, whole_table):
    thresholds = np.quantile(whole_table.depths, np.linspace(0.0, 0.999, 50))
    values = benchmark(whole_table.survivals, thresholds, "inclusive")
    assert values[0] > values[-1]


def test_find_peak(benchmark):
    record = np.random.default_rng(3).gamma(0.5, 1.0, 720)
    depth, _ = benchmark(find_peak, record, 1.0, 71.5)
    assert depth > 0.0


def test_sort_pairs_with_ties(benchmark):
    rng = np.random.default_rng(5)
    keys = np.round(rng.random(20000) * 500.0)
    values = rng.random(20000)
    sorted_keys, _ = benchmark(sort_pairs, keys, values)
    assert np.all(np.diff(sorted_keys) >= 0.0)


def test_assembler_levels(benchmark):
    rng = np.random.default_rng(9)
    values = np.round(rng.gamma(2.0, 3.0, 20000), 3)
    probabilities = np.geomspace(1e-4, 0.5, 200)

    def run():
        assembler = TotalProbabilityAssembler()
        for i, value in enumerate(values.tolist()):
            assembler.add(value, 1.0 / values.size, i % 4)
        return assembler.compute_levels(probabilities)

    levels = benchmark(run)
    assert np.isfinite(levels).any()


def _analyzer(world, events: int, years: int) -> StormTranspositionAnalyzer:
    catalog, watershed, domain, region = world
    analyzer = StormTranspositionAnalyzer(events_per_stratum=events, synthetic_years=years, prng_seed=12345)
    analyzer.bind_storm_catalog(catalog)
    analyzer.bind_geometry(watershed, domain, region)
    return analyzer


def test_analyzer_run_2000(benchmark, world):
    result = benchmark.pedantic(lambda analyzer: analyzer.run(), setup=lambda: ((_analyzer(world, 2000, 2000),), {}),
                                rounds=5)
    assert result.per_storm_depths.size > 0


def test_analyzer_run_20000(benchmark, world):
    result = benchmark.pedantic(lambda analyzer: analyzer.run(),
                                setup=lambda: ((_analyzer(world, 20000, 20000),), {}), rounds=3)
    assert result.sorted_annual_maxima.size == 20000


def test_event_sampler_construct(benchmark, peak_table):
    sampler = benchmark(SstEventSampler, peak_table, "in", [0.5, 0.9, 0.99, 1.0])
    assert len(sampler.bands) == 4


def test_sample_events(benchmark, peak_table):
    sampler = SstEventSampler(peak_table, "in", [0.5, 0.9, 0.99, 1.0])
    uniforms = MersenneTwister(11).next_doubles(4 * 20000).reshape(-1, 4)
    events = benchmark(sample_events, sampler, uniforms)
    assert len(next(iter(events.values()))) == 20000
