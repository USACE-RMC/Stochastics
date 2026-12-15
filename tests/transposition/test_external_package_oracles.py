"""External SciPy targets and known-parent recovery; see external-package-benchmarks.md."""

from datetime import datetime
import json

import numpy as np
import pytest
from scipy import integrate, interpolate, signal, stats

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, Polygon, rasterize, valid_placements
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.transposition import rate
from stochastics.transposition.analyzer import StormTranspositionAnalyzer
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import (
    EnumeratedDepthDesign, ParametricTranspositionDesign, UniformTranspositionDesign,
)
from stochastics.transposition.enumeration import step_exceedance, step_quantile
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.selection import build_selection_table, search_cumulative


@pytest.fixture(autouse=True)
def reference_versions(record_property):
    import scipy

    versions = {"scipy": scipy.__version__}
    try:
        import shapely
    except ImportError:
        versions["shapely"] = "unavailable; geometry case requires this optional package"
    else:
        versions.update(shapely=shapely.__version__, geos=shapely.geos_version_string)
    record_property("reference_versions", json.dumps(versions))


def record_comparison(record_property, name, actual, expected):
    record_property(name, json.dumps({"actual": np.asarray(actual).tolist(),
                                     "expected": np.asarray(expected).tolist()}, allow_nan=False))


@pytest.mark.parametrize("shape", [-0.2, 0.0, 0.2])
@pytest.mark.parametrize("arrival_rate", [0.2, 1.0, 5.0, 20.0])
def test_poisson_gpd_mapping_against_external_distribution_laws(shape, arrival_rate, record_property):
    parent = stats.genpareto(c=shape, loc=5.0, scale=3.0)
    thresholds = parent.ppf([0.05, 0.25, 0.5, 0.9, 0.99])
    mu, sigma, tail_shape = rate.gev_from_poisson_gpd(arrival_rate, 5.0, 3.0, shape)
    mapped = stats.genextreme(c=-tail_shape, loc=mu, scale=sigma)
    expected = stats.poisson.pmf(0, mu=arrival_rate * parent.sf(thresholds))
    record_comparison(record_property, "annual_cdf", mapped.cdf(thresholds), expected)
    np.testing.assert_allclose(mapped.cdf(thresholds), expected, rtol=2e-10, atol=2e-12)


@pytest.mark.parametrize("arrival_rate", [0.01, 1.0, 20.0])
@pytest.mark.parametrize("probability", [0.0, 1e-10, 0.01, 0.5, 1.0])
def test_annualization_against_external_poisson_survival(arrival_rate, probability, record_property):
    expected = stats.poisson.sf(0, mu=arrival_rate * probability)
    actual = rate.annual_exceedance_probability(arrival_rate, probability)
    record_comparison(record_property, "aep", actual, expected)
    assert actual == pytest.approx(expected, rel=2e-10, abs=2e-14)
    if probability > 0:
        recovered = rate.per_storm_exceedance_probability(arrival_rate, float(expected))
        record_comparison(record_property, "inverse", recovered, probability)
        assert recovered == pytest.approx(probability, rel=2e-8, abs=2e-12)


def exposure_selection_table():
    grid = Grid(0, 0, 1, 1, 1, 1, "planar")
    storms = [CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.0,
                           datetime(2000 + i, 1, 1), 0, 0, 1.0, years)
              for i, years in enumerate([40.0, 20.0, 8.0])]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    return build_selection_table(catalog, [0, 1, 2])


def test_exposure_selection_against_scipy_discrete_parent(record_property):
    table = exposure_selection_table()
    parent = stats.rv_discrete(values=([0, 1, 2], [0.125, 0.25, 0.625]))
    uniforms = np.arange(1, 100) / 100.0  # No exact CDF boundary at .125 or .375.
    actual = [search_cumulative(table, float(u * table[-1])) for u in uniforms]
    record_comparison(record_property, "categories", actual, parent.ppf(uniforms))
    np.testing.assert_array_equal(actual, parent.ppf(uniforms))


def test_exposure_selection_recovers_declared_categorical_parent(record_property):
    table = exposure_selection_table()
    uniforms = np.random.Generator(np.random.PCG64(20261028)).random(10000)
    selected = np.array([search_cumulative(table, float(u * table[-1])) for u in uniforms])
    counts = np.bincount(selected, minlength=3)
    record_comparison(record_property, "counts_and_parent_means", counts, np.array([.125, .25, .625])*10000)
    for count, probability in zip(counts, [0.125, 0.25, 0.625], strict=True):
        lower, upper = stats.binom.interval(0.999999, 10000, probability)
        assert lower <= count <= upper


def test_step_measure_against_external_discrete_distribution(record_property):
    parent = stats.rv_discrete(values=([1, 3, 8], [0.125, 0.25, 0.625]))
    depths = np.array([8., 3., 1.])
    tails = np.array([0.625, 0.875, 1.])
    queries = np.array([0., 1., 2., 3., 7., 8., 9.])
    record_comparison(record_property, "inclusive_survival", step_exceedance(depths, tails, queries),
                      parent.sf(np.nextafter(queries, -np.inf)))
    np.testing.assert_allclose(step_exceedance(depths, tails, queries),
                               parent.sf(np.nextafter(queries, -np.inf)), rtol=0, atol=1e-14)
    probabilities = np.array([0.1, 0.5, 0.7, 0.9])
    record_comparison(record_property, "quantiles", step_quantile(depths, tails, probabilities),
                      parent.ppf(1-probabilities))
    np.testing.assert_array_equal(step_quantile(depths, tails, probabilities),
                                  parent.ppf(1 - probabilities))


@pytest.mark.parametrize("step_hours", [0.5, 1.0, 2.0])
def test_response_and_peak_depths_against_geos_and_scipy_correlation(step_hours, record_property):
    shapely = pytest.importorskip("shapely")

    vertices = [(0., 0.), (2., 0.), (0., 2.)]
    reference = shapely.Polygon(vertices)
    weights = np.array([[reference.intersection(shapely.box(c, r, c+1, r+1)).area
                         for c in range(2)] for r in range(2)])
    grid = Grid(0., 0., 1., 1., 4, 5, "planar")
    basin = rasterize(Polygon.from_arrays([v[0] for v in vertices], [v[1] for v in vertices]), grid)
    domain = rasterize(Polygon.from_arrays([0., 5., 5., 0.], [0., 0., 4., 4.]), grid)
    rainfall_rates = np.arange(1, 61, dtype=np.float32).reshape(3, 4, 5)
    # CatalogStorm accepts incremental depths, not rates (catalog/storm.py).
    block = rainfall_rates * step_hours
    storm = CatalogStorm(block, 0, 0, step_hours, datetime(2000, 1, 1), 0, 0, 1., 40.)
    catalog = StormCatalog(grid, [storm], 40., 3*step_hours, step_hours)
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()
    for count in [3, 2]:
        reference_kernel = np.broadcast_to(weights, (count, 2, 2)) * (step_hours / reference.area)
        expected = signal.correlate(rainfall_rates.astype(float), reference_kernel, mode="valid", method="direct")
        table = TranspositionDepthTable.create(kernels, count*step_hours)
        record_comparison(record_property, f"depths_{count}_steps", table.depths, expected.max(axis=0).ravel())
        np.testing.assert_array_equal(table.placement_indices, [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13])
        np.testing.assert_allclose(table.depths, expected.max(axis=0).ravel(), rtol=2e-12, atol=2e-12)
        if count == 3:
            np.testing.assert_allclose(kernels.enumerate_basin_average_depths(0), expected.ravel(),
                                       rtol=2e-12, atol=2e-12)
    spatial_rates = signal.correlate(rainfall_rates.astype(float), weights[None] / reference.area,
                                     mode="valid", method="direct").reshape(3, -1)
    expected_peaks = []
    for series in spatial_rates.T:
        function = interpolate.interp1d(np.arange(4)*step_hours, np.r_[series, series[-1]], kind="previous")
        candidates = []
        for start in np.array([0., .5, 1., 1.5])*step_hours:
            stop = start + 1.5*step_hours
            points = [p for p in [step_hours, 2*step_hours] if start < p < stop]
            value, error = integrate.quad(function, start, stop, points=points, epsabs=1e-12, epsrel=1e-12)
            assert error <= 2e-12 * max(1., abs(value))
            candidates.append(value)
        expected_peaks.append(max(candidates))
    actual = TranspositionDepthTable.create(kernels, 1.5*step_hours)
    record_comparison(record_property, "fractional_depths", actual.depths, expected_peaks)
    np.testing.assert_allclose(actual.depths, expected_peaks, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("scale,parent", [("normal", stats.norm), ("gumbel", stats.gumbel_r)])
def test_hazard_strata_against_external_quantiles(scale, parent, record_property):
    sampler = MagnitudeStratification(1e-4, .99, 8, scale, "uniform_in_probability")
    sampler.initialize()
    edges = np.linspace(parent.ppf(.01), parent.ppf(.9999), 9)
    probabilities = parent.cdf(edges)
    mass_edges = probabilities.copy()
    mass_edges[[0, -1]] = [0., 1.]
    uniforms = np.array([.125, .5, .875])
    for index in range(8):
        assert sampler.variate_lower_bound(index) == pytest.approx(edges[index], rel=2e-10, abs=2e-10)
        assert sampler.variate_upper_bound(index) == pytest.approx(edges[index+1], rel=2e-10, abs=2e-10)
        actual, weights = sampler.sample_bin(index, uniforms)
        expected = stats.uniform(loc=probabilities[index],
                                 scale=probabilities[index+1]-probabilities[index]).ppf(uniforms)
        record_comparison(record_property, f"stratum_{index}_draws", actual, expected)
        record_comparison(record_property, f"stratum_{index}_weights", weights, np.full(3, np.diff(mass_edges)[index]/3))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)
        np.testing.assert_allclose(weights, np.diff(mass_edges)[index]/3, rtol=0, atol=2e-12)


def one_cell_catalog(depths, exposures):
    grid = Grid(0., 0., 1., 1., 1, 1, "planar")
    storms = [CatalogStorm(np.array([[[depth]]], dtype=np.float32), 0, 0, 1., datetime(2000+i, 1, 1),
                           0, 0, depth, years) for i, (depth, years) in enumerate(zip(depths, exposures, strict=True))]
    catalog = StormCatalog(grid, storms, 40., 1., 1., arrival_rate=2., arrival_rate_source="user_specified")
    cell = CellWeightMask(grid, [0], [1.], 1.)
    return catalog, cell


@pytest.mark.parametrize("method", ["exact_enumeration", "monte_carlo"])
def test_arrival_rate_recovers_external_poisson_categorical_parent(method, record_property):
    catalog, cell = one_cell_catalog([1., 3., 8.], [40., 20., 8.])
    parent = stats.rv_discrete(values=([1., 3., 8.], [.125, .25, .625]))
    levels = np.array([2., 5.])
    target_aeps = stats.poisson.sf(0, mu=.5*parent.sf(levels))
    analyzer = StormTranspositionAnalyzer()
    analyzer.bind_storm_catalog(catalog)
    analyzer.bind_geometry(cell, cell)
    settings = rate.ArrivalRateCalibrator(method=method, anchor_return_periods=1/target_aeps,
                                          anchor_depths=levels, critical_duration_hours=1.,
                                          depth_units="mm", anchor_source_identity="scipy-categorical-poisson",
                                          simulated_hits=100000, verification_years=1000, prng_seed=20261029)
    result = settings.calibrate(analyzer)
    record_comparison(record_property, "rate", result.calibrated_rate, .5)
    record_comparison(record_property, "anchor_severities", result.anchor_severities, parent.sf(levels))
    relative = 2e-12 if method == "exact_enumeration" else .02
    assert result.calibrated_rate == pytest.approx(.5, rel=relative, abs=2e-12)


@pytest.mark.parametrize("design_type", [UniformTranspositionDesign, EnumeratedDepthDesign])
@pytest.mark.parametrize("strata", [1, 2])
def test_finite_design_recovers_declared_uniform_parent(design_type, strata, record_property):
    catalog, cell = one_cell_catalog([1., 2., 3., 4.], [40.]*4)
    kernels = ResponseKernels(catalog, cell, valid_placements(cell, cell)).prepare()
    # Two enumerated strata have one cut, so both tail-mass targets name it.
    design = EnumeratedDepthDesign(strata, 1e-6, 1e-6) if design_type is EnumeratedDepthDesign else design_type(strata)
    design.prepare(catalog, kernels)
    rng = np.random.Generator(np.random.PCG64(20261030))
    recovered = np.zeros(4)
    for stratum, mass in enumerate(design.stratum_masses):
        selected = [design.sample_storm(stratum, float(u)) for u in rng.random(10000)]
        recovered += mass*np.bincount(selected, minlength=4)/10000
    record_comparison(record_property, "recovered_probabilities", recovered, np.full(4, .25))
    np.testing.assert_allclose(recovered, np.full(4, .25), rtol=0, atol=.02)


@pytest.mark.parametrize("shape", [-.2, 0., .2])
def test_parametric_design_depths_against_external_conditional_gpd(shape, record_property):
    catalog, cell = one_cell_catalog([1., 2., 3., 4.], [40.]*4)
    kernels = ResponseKernels(catalog, cell, valid_placements(cell, cell), [cell]).prepare()
    parent = RainfallParentDefinition.pot_gpd(10., 2., shape, 2., 1., "mm")
    design = ParametricTranspositionDesign(parent, "mm", [.5, 1.], pattern_pairing="rank-band")
    design.prepare(catalog, kernels)
    np.testing.assert_allclose(design.stratum_masses, [.5, .5], rtol=0, atol=1e-14)
    external_parent = stats.genpareto(c=shape, loc=10., scale=2.)
    uniforms = np.array([.125, .375, .625, .875])
    for stratum in range(2):
        depths = []
        for u in uniforms:
            storm = design.sample_storm(stratum, float(u))
            placement = design.sample_placement(stratum, storm, float(u))
            multiplier = design.sample_placed_multiplier(stratum, storm, placement, float(u))
            depths.append(design.evaluate_basin_depth(kernels, storm, placement, multiplier))
        expected = external_parent.ppf(stats.uniform(loc=.5*stratum, scale=.5).ppf(uniforms))
        record_comparison(record_property, f"band_{stratum}_depths", depths, expected)
        np.testing.assert_allclose(depths, expected, rtol=2e-12, atol=2e-12)
