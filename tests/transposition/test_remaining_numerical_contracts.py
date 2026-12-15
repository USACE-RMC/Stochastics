"""Remaining external numerical contracts; see verification/python/remaining-numerical-contracts.md."""

from datetime import datetime
import json
import platform

import numpy as np
import pytest
import scipy
from scipy import stats

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import Grid
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition import rate
from stochastics.transposition.selection import (
    build_selection_table, sample_placement, search_cumulative,
)


@pytest.fixture(autouse=True)
def oracle_runtime(record_property):
    record_property("oracle_runtime", json.dumps({
        "scipy": scipy.__version__, "numpy": np.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
    }))


def compare(record_property, name, actual, expected, *, rtol=2e-10, atol=2e-12):
    record_property(name, json.dumps({"actual": np.asarray(actual).tolist(),
                                     "expected": np.asarray(expected).tolist()}, allow_nan=False))
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def catalog():
    grid = Grid(0, 0, 1, 1, 1, 1, "planar")
    storms = [CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.,
                           datetime(2000+i, 1, 1), 0, 0, 1., years)
              for i, years in enumerate([40., 20., 8.])]
    return StormCatalog(grid, storms, 40., 72., 24.)


@pytest.mark.parametrize("ratios,multiplicities,probabilities", [
    (None, None, [5/8, 1/8, 1/4]),
    ([1/5, 1/2, 1/4], None, [1/2, 1/4, 1/4]),
    (None, [2, 0, 3], [15/17, 2/17, 0]),
    ([1/5, 1/2, 1/4], [2, 0, 3], [3/4, 1/4, 0]),
    ([1/5, 1/2, 1/4], [2, 3, 0], [0, 2/5, 3/5]),
], ids=["reordered", "conditional", "multiplicity", "combined", "leading-zero"])
def test_conditional_selection_against_declared_external_parent(
        ratios, multiplicities, probabilities, record_property):
    """Wrong member/catalog indexing or omitted weights changes the external law."""
    record_property("input", json.dumps({"members": [2, 0, 1], "exposures": [40, 20, 8],
                                         "ratios": ratios, "multiplicities": multiplicities,
                                         "parent": probabilities, "seed": 2026102813}))
    probabilities = np.array(probabilities)
    support = np.flatnonzero(probabilities)
    parent = stats.rv_discrete(values=(support, probabilities[support]))
    table = build_selection_table(catalog(), [2, 0, 1], member_ratios=ratios,
                                  multiplicities=multiplicities)
    compare(record_property, "cdf", table/table[-1], parent.cdf([0, 1, 2]), rtol=0, atol=2e-14)
    uniforms = np.random.Generator(np.random.PCG64(2026102813)).random(10000)
    actual = np.array([search_cumulative(table, float(u*table[-1])) for u in uniforms])
    np.testing.assert_array_equal(actual, parent.ppf(uniforms))
    counts = np.bincount(actual, minlength=3)
    bounds = np.array([stats.binom.interval(.999999, 10000, p) for p in probabilities])
    record_property("recovery", json.dumps({"counts": counts.tolist(), "bounds": bounds.tolist()}))
    assert np.all(counts >= bounds[:, 0]) and np.all(counts <= bounds[:, 1])


def test_placement_selection_against_external_uniform_categories(record_property):
    """Nonconsecutive placement IDs must follow the literal uniform parent."""
    placements = np.array([9, 2, 17, 4])
    parent = stats.rv_discrete(values=(np.arange(4), [.25]*4))
    uniforms = np.random.Generator(np.random.PCG64(2026102813)).random(10000)
    expected_slots = parent.ppf(uniforms).astype(int)
    actual = np.array([sample_placement(placements, float(u)) for u in uniforms])
    np.testing.assert_array_equal(actual, placements[expected_slots])
    record_property("input", json.dumps({"placements": placements.tolist(), "seed": 2026102813}))
    record_property("counts", json.dumps(np.bincount(expected_slots, minlength=4).tolist()))


SCALES = [("normal", .99), ("gumbel", .99), ("uniform", .99),
          ("log10_uniform", .99), ("log10_uniform", 1.)]
RULES = ["uniform_in_variate", "uniform_in_probability", "midpoint", "importance_weighted"]


@pytest.mark.parametrize("scale,max_aep", SCALES)
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("tail_bin", [False, True])
def test_remaining_hazard_rules_against_external_distributions(
        scale, max_aep, rule, tail_bin, record_property):
    """External probability/density targets detect wrong transforms and tail rules."""
    record_property("input", json.dumps({"scale": scale, "max_aep": max_aep,
                                         "min_aep": .0001, "bins": 8,
                                         "rule": rule, "tail_bin": tail_bin}))
    sampler = MagnitudeStratification(.0001, max_aep, 8, scale, rule, tail_bin=tail_bin)
    if max_aep == 1.:
        record_property("evidence_kind", "engineering refusal; outside public MaxAep domain")
        with pytest.raises(RuntimeError, match="MaxAep must be a probability in the open interval"):
            sampler.initialize()
        return
    sampler.initialize()
    lower, upper = 1-max_aep, .9999
    offset = 1. if lower == 0 else 0.
    if scale == "log10_uniform":
        edge_parent = stats.loguniform(lower+offset, upper+offset)
        edges = edge_parent.ppf(np.linspace(0, 1, 9))-offset
        variate_edges = np.log10(edges+offset)
    else:
        parent = {"normal": stats.norm, "gumbel": stats.gumbel_r, "uniform": stats.uniform}[scale]
        variate_edges = np.linspace(parent.ppf(lower), parent.ppf(upper), 9)
        edges = parent.cdf(variate_edges)
    mass_edges = edges.copy()
    mass_edges[[0, -1]] = [0., 1.]
    masses = np.diff(mass_edges)
    uniforms = np.array([.125, .375, .625, .875])
    for i in range(8):
        tail = tail_bin and i == 7
        if tail:
            expected = stats.uniform(loc=edges[i], scale=1-edges[i]).ppf(uniforms)
            densities = np.ones(4)
        else:
            if scale == "log10_uniform":
                proposal = stats.loguniform(edges[i]+offset, edges[i+1]+offset)
                variate_draws = proposal.ppf(uniforms)
                density_values = 1/proposal.pdf(variate_draws)/(variate_edges[i+1]-variate_edges[i])
                transformed = variate_draws-offset
            else:
                variate_draws = stats.uniform(loc=variate_edges[i],
                                              scale=variate_edges[i+1]-variate_edges[i]).ppf(uniforms)
                transformed = parent.cdf(variate_draws)
                density_values = parent.pdf(variate_draws)
            densities = density_values
            if rule == "midpoint":
                expected = np.full(4, stats.uniform(loc=edges[i], scale=edges[i+1]-edges[i]).median())
            elif rule == "uniform_in_probability":
                expected = stats.uniform(loc=edges[i], scale=edges[i+1]-edges[i]).ppf(uniforms)
            else:
                expected = transformed
        expected_weights = (masses[i]*densities/densities.sum()
                            if rule == "importance_weighted" and not tail else np.full(4, masses[i]/4))
        actual, weights = sampler.sample_bin(i, uniforms)
        compare(record_property, f"bin_{i}_probabilities", actual, expected)
        compare(record_property, f"bin_{i}_weights", weights, expected_weights)
        compare(record_property, f"bin_{i}_densities", sampler.variate_densities(i, uniforms), densities)
    assert sum(b.weight for b in sampler.stratification_bins) == pytest.approx(1., abs=2e-12)


@pytest.mark.parametrize("shape", [-.2, 0., .2])
@pytest.mark.parametrize("arrival_rate", [.2, 1., 5., 20.])
def test_direct_inverse_gev_against_external_probability_laws(shape, arrival_rate, record_property):
    """A wrong inverse location/scale/sign cannot reproduce external quantiles."""
    original = stats.genextreme(c=-shape, loc=10., scale=3.)
    survivals = np.array([.05, .25, .5, .9, .99])
    annual_cdf = stats.poisson.pmf(0, mu=arrival_rate*survivals)
    depths = original.ppf(annual_cdf)
    threshold, scale, returned_shape = rate.poisson_gpd_from_gev(10., 3., shape, arrival_rate)
    recovered = stats.genpareto(c=returned_shape, loc=threshold, scale=scale)
    record_property("input", json.dumps({"shape": shape, "arrival_rate": arrival_rate, "depths": depths.tolist()}))
    compare(record_property, "event_survivals", recovered.sf(depths), survivals)
    compare(record_property, "threshold", threshold, original.ppf(stats.poisson.pmf(0, mu=arrival_rate)))


@pytest.mark.parametrize("shape", [-.2, 0., .2])
@pytest.mark.parametrize("from_rate", [.2, 1., 5.])
@pytest.mark.parametrize("to_rate", [.1, 2., 20.])
def test_shifted_gev_against_external_zero_count_probabilities(
        shape, from_rate, to_rate, record_property):
    """A reversed rate ratio or incorrect recomposition changes the external CDF."""
    original = stats.genextreme(c=-shape, loc=10., scale=3.)
    depths = original.ppf([.1, .3, .6, .9, .99])
    expected = stats.poisson.pmf(0, mu=-original.logcdf(depths)*(to_rate/from_rate))
    location, scale, returned_shape = rate.shift_gev_rate(10., 3., shape, from_rate, to_rate)
    actual = stats.genextreme(c=-returned_shape, loc=location, scale=scale).cdf(depths)
    record_property("input", json.dumps({"shape": shape, "from_rate": from_rate,
                                         "to_rate": to_rate, "depths": depths.tolist()}))
    compare(record_property, "shifted_cdf", actual, expected)
