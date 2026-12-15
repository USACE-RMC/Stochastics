"""The count laws of the rainfall path: the annual link of each law against its closed form, its enumeration or Stochastics itself."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.transposition.arrivals import (
    EmpiricalYearArrivals,
    NegativeBinomialArrivals,
    PoissonArrivals,
    WaterYearCoupledArrivals,
)

from stochastics.study.sst_steps import tables
from stochastics.study.sst_steps.links import (
    POISSON,
    AnnualLink,
    basin_class_masses,
    pair_classes,
)
from stochastics.study.sst_steps.measure import (
    BIN_IN,
    BINS,
    StormSums,
    survival_at_edges,
)

RATE = 2.5


def synthetic_curve(seed: int = 3) -> np.ndarray:
    """Return a survival at the bin edges of 4,000 pairs of exponential depths, the edges past the deepest at zero."""
    rng = np.random.default_rng(seed)
    depths = rng.exponential(1.5, 4000)
    tally = np.bincount(np.ceil(depths / BIN_IN).astype(np.int64), minlength=BINS + 1)
    return survival_at_edges(tally / depths.size)


def before_count_laws(curve: np.ndarray, rate: float, aeps: np.ndarray, years: int):
    """Return what quantiles_at, annual_cdf, g6_rate and exact_l_moments computed before count laws, copied from that code."""
    aep = -np.expm1(-rate * curve)
    position = np.searchsorted(-aep, -aeps, side="left")
    out = position.astype(float) * BIN_IN
    positive = aep[aep > 0]
    out[(position >= aep.size) | (aeps < positive.min())] = np.nan
    depths = np.array([0.5, 1.0, 2.5, 4.0])
    cdf = np.exp(-rate * np.interp(depths, tables.edges(), curve))
    anchors = np.array([2.0, 5.0, 10.0])
    g6 = -np.log1p(-1.0 / anchors) / np.interp(depths[:3], tables.edges(), curve)
    return out, cdf, g6


# -- the Poisson link ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("link", [None, POISSON, AnnualLink(PoissonArrivals(RATE)), AnnualLink(NegativeBinomialArrivals(RATE, math.inf))],
                         ids=["none", "poisson", "poisson-model", "nb-infinite-shape"])
def test_the_poisson_link_is_todays_arithmetic_bit_for_bit(link):
    # Arrange
    curve, aeps = synthetic_curve(), np.array(tables.AEP_GRID)
    quantiles, cdf, g6 = before_count_laws(curve, RATE, aeps, 45)
    depths = np.array([0.5, 1.0, 2.5, 4.0])

    # Act / Assert: the same bits as the code before count laws, the band and moments included.
    assert np.array_equal(tables.quantiles_at(curve, RATE, aeps, link), quantiles, equal_nan=True)
    assert np.array_equal(tables.annual_cdf(curve, RATE, depths, link), cdf)
    assert np.array_equal(tables.g6_rate(curve, depths[:3], np.array([2.0, 5.0, 10.0]), link), g6)
    assert all(np.array_equal(a, b) for a, b in zip(tables.band_limits(curve, RATE, aeps[:20], 45, link), tables.band_limits(curve, RATE, aeps[:20], 45), strict=True))
    assert np.array_equal(tables.exact_l_moments(curve, RATE, link), tables.exact_l_moments(curve, RATE))


# -- the iid-mark laws ----------------------------------------------------------------------------------------------------------

def test_the_negative_binomial_link_is_its_closed_form():
    # Arrange
    shape = 1.7
    link, curve = AnnualLink(NegativeBinomialArrivals(1.0, shape)), synthetic_curve()
    closed = 1.0 - (1.0 + RATE * curve / shape) ** -shape

    # Act
    aep = tables.curve_aeps(curve, RATE, link)

    # Assert: 1 - (1 + lambda S / k)^-k at every edge, and each quantile the first edge at or below its AEP.
    np.testing.assert_allclose(aep, closed, rtol=1e-12, atol=1e-15)
    aeps = np.array([0.5, 0.1, 0.01])
    depths = tables.quantiles_at(curve, RATE, aeps, link)
    for a, d in zip(aeps, depths, strict=True):
        i = round(d / BIN_IN)
        assert closed[i] <= a < closed[i - 1]
    assert np.allclose(tables.annual_cdf(curve, RATE, depths, link), 1.0 - closed[np.round(depths / BIN_IN).astype(int)], rtol=1e-12)


def test_the_empirical_link_is_the_enumerated_thinned_record():
    # Arrange: a record of four years, thinned to RATE.
    counts = np.array([0, 3, 5, 2])
    link = AnnualLink(EmpiricalYearArrivals(float(counts.mean()), counts))
    s = np.array([0.0, 0.01, 0.2, 0.7, 1.0])
    keep = RATE / counts.mean()

    # Act
    aep = link.aep(s, RATE)

    # Assert: P(no exceedance) = mean over years of sum_k C(n, k) r^k (1 - r)^(n - k) (1 - s)^k, enumerated.
    none = np.array([np.mean([sum(math.comb(n, k) * keep ** k * (1 - keep) ** (n - k) * (1 - x) ** k for k in range(n + 1)) for n in counts])
                     for x in s])
    np.testing.assert_allclose(aep, 1.0 - none, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("model", [NegativeBinomialArrivals(1.0, 1.7), EmpiricalYearArrivals(4.0, np.array([0, 3, 5, 2, 7, 3, 8]))], ids=["nb", "empirical"])
def test_the_g6_rate_under_a_count_law_is_stochastics_anchor_mean(model):
    # Arrange
    link, curve = AnnualLink(model), synthetic_curve()
    anchors, depths = np.array([2.0, 5.0, 10.0]), np.array([1.2, 2.4, 3.3])

    # Act
    rates = tables.g6_rate(curve, depths, anchors, link)

    # Assert: each anchor's rate is anchor_mean of the model at S(Q_T), and puts Q_T at AEP 1 / T.
    s = tables.severity(curve, depths)
    expected = [model.anchor_mean(float(t), float(x)) for t, x in zip(anchors, s, strict=True)]
    np.testing.assert_allclose(rates, expected, rtol=1e-12)
    for rate, t, x in zip(rates, anchors, s, strict=True):
        assert link.aep(np.array([x]), rate)[0] == pytest.approx(1.0 / t, rel=1e-10)


def test_an_empirical_anchor_above_the_record_is_unreachable():
    # Arrange: a law that only thins a record of mean 1.5.
    link = AnnualLink(EmpiricalYearArrivals(1.5, np.array([1, 2])))

    # Act / Assert
    assert link.anchor_rate(2.0, 1e-6) == math.inf
    with pytest.raises(ValueError, match="cannot hold"):
        link.at(3.0)


def test_the_band_reads_back_through_the_count_law():
    # Arrange
    link, curve, years = AnnualLink(NegativeBinomialArrivals(1.0, 1.7)), synthetic_curve(), 45
    aeps = np.array([0.5, 0.2, 0.1, 0.05])

    # Act
    lower, upper = tables.band_limits(curve, RATE, aeps, years, link)

    # Assert: each limit is the first bin edge whose AEP under the law is at most the Beta point of its AEP.
    aep = tables.curve_aeps(curve, RATE, link)
    for f, limits in ((0.05, lower), (0.95, upper)):
        target = tables.annual_beta_limit_aeps(1.0 - f, aeps, years)
        for p, depth in zip(target, limits, strict=True):
            i = round(depth / BIN_IN)
            assert aep[i] <= p < aep[i - 1]
    assert np.all(lower <= upper)


# -- the water-year-coupled law ---------------------------------------------------------------------------------------------------

def coupled_model() -> WaterYearCoupledArrivals:
    """Return a coupled law of two classes over three water years."""
    return WaterYearCoupledArrivals(1.0, [1.0, 2.0], [0.3, 0.1], [[0, 0], [2, 1], [1, 0]], [2001, 2002, 2003], [1.5, 0.8])


def coupled_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Return a tiny catalog: three storms of four placements, the basin depth and a sub-basin's depth of each pair, and the storms' masses."""
    basin = np.array([[0.0, 0.7, 1.4, 2.3], [3.1, 1.0, 0.2, 2.0], [0.5, 1.9, 2.6, 0.0]])
    sub = np.array([[0.4, 1.1, 0.9, 3.0], [2.2, 1.6, 0.0, 2.8], [0.1, 2.5, 1.7, 0.3]])
    return np.stack([basin, sub], axis=1), np.array([0.5, 0.3, 0.2])


def class_split(depths: np.ndarray, q: np.ndarray, boundaries) -> np.ndarray:
    """Return the measure's class split of every scale through ``StormSums``, as the scale pass tallies it: ``(scales, edges, classes)``."""
    total = np.zeros((len(boundaries) + 1, depths.shape[1], BINS + 1))
    for j in range(depths.shape[0]):
        total += q[j] / depths.shape[2] * StormSums(depths[j], 0, tuple(boundaries)).class_tally
    return np.moveaxis(survival_at_edges(total), 0, -1)


def test_the_coupled_link_at_every_scale_is_the_direct_class_split_product():
    # Arrange
    model = coupled_model()
    link = AnnualLink(model)
    depths, q = coupled_pairs()
    split = class_split(depths, q, link.boundaries)
    x = np.array([0.0, 0.6, 1.2, 2.1, 2.9])
    shape, rate = model.activity_parameters()

    for scale in range(2):
        # Act
        aep = tables.annual_cdf(split[scale], RATE, x, link)

        # Assert: 1 - mean over water years of exp(-lambda S_0) prod_c (1 + lambda S_c / (k_c + mean_c))^-(k_c + n_Wc), S_c(x) the mass of
        # pairs deeper than x at the scale whose basin depth is in class c, counted directly.
        cls = pair_classes(depths[:, 0, :], link.boundaries)
        direct = []
        for level in x:
            s = np.array([sum(q[j] / 4 * ((depths[j, scale, d] > level) and cls[j, d] == c) for j, d in product(range(3), range(4))) for c in range(3)])
            years = [math.exp(-RATE * s[0]) * np.prod([(1 + RATE * s[c + 1] / rate[w, c]) ** -shape[w, c] for c in range(2)]) for w in range(3)]
            direct.append(np.mean(years))
        np.testing.assert_allclose(aep, direct, rtol=1e-12)


def test_the_coupled_link_at_the_basin_is_annual_aep_at_the_catalogs_class_masses():
    # Arrange
    link = AnnualLink(coupled_model())
    depths, q = coupled_pairs()
    basin = class_split(depths, q, link.boundaries)[0]
    masses = basin_class_masses(list(depths[:, 0, :]), q, link.boundaries)
    model = link.basin_anchor_model(masses).with_mean(RATE)

    # Act / Assert: the class split cut at the basin is the curve cut at the class masses.
    np.testing.assert_allclose(tables.curve_aeps(basin, RATE, link), model.annual_aep(basin.sum(axis=-1)), rtol=1e-12, atol=1e-15)
    rates = tables.g6_rate(basin, np.array([0.8, 1.5]), np.array([2.0, 5.0]), link)
    s = tables.severity(basin.sum(axis=-1), np.array([0.8, 1.5]))
    expected = [link.basin_anchor_model(masses).anchor_mean(t, float(v)) for t, v in zip((2.0, 5.0), s, strict=True)]
    np.testing.assert_allclose(rates, expected, rtol=1e-12)


# -- a study under a count law ----------------------------------------------------------------------------------------------------

def test_a_study_under_a_count_law_reads_its_curves_through_it(tmp_path):
    import json

    from test_study_sst_limits import make_study, run_steps

    # Arrange: the basin-only study under the binomial law the record's regular storms fit.
    study = make_study(tmp_path, {"arrivals": {"process": "binomial"}})

    # Act
    run_steps(study, with_tables=True)

    # Assert: the law is recorded and named in the curves' header; the sensitivity variant stays Poisson.
    record = json.loads((study.tables / "arrivals.json").read_text("utf-8"))
    assert record["family"] == "binomial" and record["provenance"]["family"] == "binomial"
    curves = (study.tables / "curves.csv").read_text("utf-8")
    assert "count law: AEP = 1 - G(1 - S(x)), G the binomial law" in curves and "Poisson for source-qc-l10" in curves
    m = tables.Measure(study, "source", AnnualLink(None))
    link = tables.study_link(study)
    s = tables.severity(m.survival("exposure")[m.index["BA"]], np.array([1.0]))
    assert link.aep(s, m.rates["exposure"])[0] != pytest.approx(-math.expm1(-m.rates["exposure"] * s[0]), rel=1e-6)
