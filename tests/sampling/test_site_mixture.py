"""The site-equalizing defensive mixture: band construction, exact normalization, weights, sampling and identity.

A mixture over a finite set of items (catalog pairs) with nominal law ``p`` is ``q = p h``, with ``h = delta + (1 -
delta) sum_k alpha_k g_k`` and ``g_k`` the band density of axis ``k`` (band share over band mass). The tests use
small hand-checkable sets, where every band mass, ratio and normalization is computed by hand.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.sampling.site_mixture import (
    DEFAULT_BAND_SHARES,
    DEFAULT_BAND_TOPS,
    DEFAULT_DEFENSIVE,
    SiteMixture,
    severity_bands,
)


def _uniform(n: int) -> np.ndarray:
    """Equal nominal masses."""
    return np.full(n, 1.0 / n)


# -- bands ------------------------------------------------------------------------------------------------------------

def test_bands_follow_the_nominal_mass_below_each_item():
    # Arrange: ten equal items with distinct values; tops 0.1 and 0.3 give bands of mass 0.7, 0.2, 0.1.
    values = np.arange(10.0)
    # Act
    band, masses = severity_bands(values, _uniform(10), tops=(0.1, 0.3))
    # Assert: the items below 0.7 of the mass, then the next 0.2, then the top 0.1.
    assert band.tolist() == [0] * 7 + [1] * 2 + [2]
    assert masses.tolist() == pytest.approx([0.7, 0.2, 0.1], abs=1e-15)


def test_a_tie_group_stays_in_the_band_of_the_mass_below_it():
    # Arrange: eight dry items tied at zero and two wet ones; a top of 0.5 would split the dry group by order.
    values = np.array([0.0] * 8 + [1.0, 2.0])
    # Act
    band, masses = severity_bands(values, _uniform(10), tops=(0.5,))
    # Assert: the whole dry group sits in the lower band (mass below it 0); the wet items reach the upper one.
    assert band.tolist() == [0] * 8 + [1, 1]
    assert masses.tolist() == pytest.approx([0.8, 0.2], abs=1e-15)


def test_band_order_does_not_depend_on_the_item_order():
    # Arrange
    rng = np.random.default_rng(3)
    values = rng.gamma(2.0, size=50)
    nominal = rng.dirichlet(np.ones(50))
    order = rng.permutation(50)
    # Act
    band, _ = severity_bands(values, nominal, tops=(0.05, 0.2))
    shuffled, _ = severity_bands(values[order], nominal[order], tops=(0.05, 0.2))
    # Assert
    assert np.array_equal(band[order], shuffled)


def test_bands_refuse_bad_tops_and_values():
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="tops"):
        severity_bands(np.arange(3.0), _uniform(3), tops=(0.3, 0.1))
    with pytest.raises(ValueError, match="tops"):
        severity_bands(np.arange(3.0), _uniform(3), tops=(0.0,))
    with pytest.raises(ValueError, match="finite"):
        severity_bands(np.array([0.0, math.nan, 1.0]), _uniform(3), tops=(0.1,))


# -- the mixture ------------------------------------------------------------------------------------------------------

def test_one_axis_ratio_is_the_band_share_over_the_band_mass():
    # Arrange: ten equal items, tops (0.1, 0.3) -> masses (0.7, 0.2, 0.1); shares (0.2, 0.3, 0.5); defensive 0.1.
    values = np.arange(10.0)
    # Act
    mixture = SiteMixture.build(_uniform(10), {"basin": values}, defensive=0.1, tops=(0.1, 0.3),
                                band_shares=(0.2, 0.3, 0.5))
    # Assert: h = 0.1 + 0.9 * share / mass, which averages to one under p.
    expected = 0.1 + 0.9 * np.array([0.2 / 0.7] * 7 + [0.3 / 0.2] * 2 + [0.5 / 0.1])
    assert mixture.ratio == pytest.approx(expected, rel=1e-14)
    assert math.fsum(mixture.nominal * mixture.ratio) == pytest.approx(1.0, abs=1e-15)
    assert mixture.max_weight == pytest.approx(1.0 / expected.min(), rel=1e-14)


def test_axes_combine_by_their_shares_and_the_weight_is_bounded_by_the_defensive_share():
    # Arrange: two axes that rank the items in opposite orders.
    rng = np.random.default_rng(11)
    nominal = rng.dirichlet(np.ones(200))
    a = rng.normal(size=200)
    b = -a + 0.1 * rng.normal(size=200)
    # Act
    mixture = SiteMixture.build(nominal, {"a": a, "b": b}, shares={"a": 0.25, "b": 0.75}, defensive=0.2)
    one_a = SiteMixture.build(nominal, {"a": a}, defensive=0.0)
    one_b = SiteMixture.build(nominal, {"b": b}, defensive=0.0)
    # Assert: h is the defensive share plus the axis mixture, and p / q never exceeds 1 / delta.
    assert mixture.ratio == pytest.approx(0.2 + 0.8 * (0.25 * one_a.ratio + 0.75 * one_b.ratio), rel=1e-13)
    assert math.fsum(nominal * mixture.ratio) == pytest.approx(1.0, abs=1e-14)
    assert mixture.max_weight <= 1.0 / 0.2 + 1e-12
    assert mixture.axes == ("a", "b")
    assert mixture.shares == {"a": 0.25, "b": 0.75}


def test_shares_default_to_equal_over_the_axes():
    # Arrange
    nominal = _uniform(20)
    values = {"x": np.arange(20.0), "y": np.arange(20.0)[::-1], "z": np.cos(np.arange(20.0))}
    # Act
    mixture = SiteMixture.build(nominal, values)
    # Assert
    assert mixture.shares == pytest.approx({"x": 1 / 3, "y": 1 / 3, "z": 1 / 3})
    assert mixture.defensive == DEFAULT_DEFENSIVE
    assert mixture.tops == DEFAULT_BAND_TOPS
    assert mixture.band_shares == DEFAULT_BAND_SHARES


def test_an_empty_band_hands_its_share_to_the_others():
    # Arrange: four items, all tied; every top band is empty, so the axis is flat.
    # Act
    mixture = SiteMixture.build(_uniform(4), {"flat": np.zeros(4)}, defensive=0.3)
    # Assert: a flat axis tilts nothing.
    assert mixture.ratio == pytest.approx(np.ones(4), rel=1e-15)


def test_zero_mass_items_are_never_proposed():
    # Arrange
    nominal = np.array([0.5, 0.0, 0.5])
    # Act
    mixture = SiteMixture.build(nominal, {"v": np.array([1.0, 5.0, 2.0])}, tops=(0.5,), band_shares=(0.2, 0.8))
    # Assert
    assert mixture.proposal[1] == 0.0
    assert math.fsum(mixture.proposal) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError, match="no nominal mass"):
        mixture.log_likelihood_ratio([1])


def test_the_log_likelihood_ratio_is_log_p_over_q():
    # Arrange
    rng = np.random.default_rng(5)
    nominal = rng.dirichlet(np.ones(30))
    mixture = SiteMixture.build(nominal, {"v": rng.gamma(1.5, size=30)}, defensive=0.15)
    items = np.arange(30)
    # Act
    logs = mixture.log_likelihood_ratio(items)
    # Assert
    assert logs == pytest.approx(np.log(nominal / mixture.proposal), rel=1e-13, abs=1e-13)


def test_sampling_inverts_the_proposal_and_reweighting_recovers_the_nominal_law():
    # Arrange: a skewed axis; the reweighted frequencies of a large sample estimate p.
    rng = np.random.default_rng(17)
    nominal = rng.dirichlet(np.ones(12))
    mixture = SiteMixture.build(nominal, {"v": np.arange(12.0)}, defensive=0.1, tops=(0.2,), band_shares=(0.3, 0.7))
    uniforms = rng.random(400_000)
    # Act
    items = mixture.sample(uniforms)
    weights = np.exp(mixture.log_likelihood_ratio(items))
    estimate = np.bincount(items, weights=weights, minlength=12) / items.size
    frequency = np.bincount(items, minlength=12) / items.size
    # Assert: the draw frequencies follow q, the weighted ones p (four binomial standard errors).
    assert frequency == pytest.approx(mixture.proposal, abs=4 * math.sqrt(0.25 / items.size))
    assert estimate == pytest.approx(nominal, abs=4 * mixture.max_weight * math.sqrt(0.25 / items.size))


def test_sampling_is_the_first_cumulative_entry_above_the_uniform():
    # Arrange: q = (0.25, 0.5, 0.25) exactly (one flat axis).
    mixture = SiteMixture.build(np.array([0.25, 0.5, 0.25]), {"v": np.zeros(3)})
    # Act
    items = mixture.sample([0.0, 0.2499, 0.25, 0.7499, 0.75, 0.9999])
    # Assert
    assert items.tolist() == [0, 0, 1, 1, 2, 2]


def test_sampling_refuses_uniforms_outside_the_unit_interval():
    # Arrange
    mixture = SiteMixture.build(_uniform(3), {"v": np.arange(3.0)})
    # Act / Assert
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        mixture.sample([1.0])


def test_the_fingerprint_changes_with_every_input_and_not_with_axis_order():
    # Arrange
    nominal = _uniform(10)
    a, b = np.arange(10.0), np.arange(10.0)[::-1]
    base = SiteMixture.build(nominal, {"a": a, "b": b})
    # Act
    reordered = SiteMixture.build(nominal, {"b": b, "a": a})
    changed = [SiteMixture.build(nominal, {"a": a, "b": b + 1e-9}),
               SiteMixture.build(nominal, {"a": a, "b": b}, defensive=0.11),
               SiteMixture.build(nominal, {"a": a, "b": b}, shares={"a": 0.4, "b": 0.6}),
               SiteMixture.build(nominal, {"a": a, "b": b}, tops=(1e-3, 1e-2), band_shares=(0.2, 0.5, 0.3)),
               SiteMixture.build(np.r_[0.2, np.full(9, 0.8 / 9)], {"a": a, "b": b})]
    # Assert
    assert reordered.fingerprint == base.fingerprint
    assert len({base.fingerprint, *(m.fingerprint for m in changed)}) == 1 + len(changed)
    assert base.to_dict()["fingerprint"] == base.fingerprint
    assert base.to_dict()["axes"] == {"a": 0.5, "b": 0.5}


def test_axes_may_be_supplied_lazily_one_at_a_time():
    # Arrange: a mapping that loads each axis on access, as large per-sub-basin tables are read.
    loaded = []

    class Lazy(dict):
        def __getitem__(self, key):
            loaded.append(key)
            return np.arange(6.0) * (1 + len(key))

    lazy = Lazy({"one": None, "three": None})
    # Act
    mixture = SiteMixture.build(_uniform(6), lazy)
    eager = SiteMixture.build(_uniform(6), {"one": np.arange(6.0) * 4, "three": np.arange(6.0) * 6})
    # Assert
    assert sorted(loaded) == ["one", "three"]
    assert mixture.ratio == pytest.approx(eager.ratio, rel=1e-15)


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"defensive": 0.0, "axes": {}}, "at least one axis"),
    ({"defensive": 1.2}, "defensive"),
    ({"defensive": -0.1}, "defensive"),
    ({"shares": {"v": 0.5}}, "sum to one"),
    ({"shares": {"w": 1.0}}, "name the axes"),
    ({"band_shares": (0.5, 0.5)}, "band_shares"),
    ({"band_shares": (0.5, 0.6, -0.1, 0.0)}, "band_shares"),
])
def test_build_refuses_malformed_arguments(kwargs, match):
    # Arrange
    arguments = {"axes": {"v": np.arange(4.0)}, **kwargs}
    axes = arguments.pop("axes")
    # Act / Assert
    with pytest.raises(ValueError, match=match):
        SiteMixture.build(_uniform(4), axes, **arguments)


def test_build_refuses_a_mismatched_axis_or_nominal_law():
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="one value per item"):
        SiteMixture.build(_uniform(4), {"v": np.arange(3.0)})
    with pytest.raises(ValueError, match="nominal"):
        SiteMixture.build(np.array([0.5, -0.1, 0.6]), {"v": np.arange(3.0)})
    with pytest.raises(ValueError, match="nominal"):
        SiteMixture.build(np.zeros(3), {"v": np.arange(3.0)})


def test_build_refuses_a_proposal_that_never_draws_an_item_of_positive_mass():
    # Arrange: no defensive share and an empty lower band leave three of four items undrawn.
    nominal = _uniform(4)
    # Act / Assert
    with pytest.raises(ValueError, match="never draws"):
        SiteMixture.build(nominal, {"v": np.arange(4.0)}, defensive=0.0, tops=(0.25,), band_shares=(0.0, 1.0))
    # Assert: a defensive share keeps every item drawn.
    assert SiteMixture.build(nominal, {"v": np.arange(4.0)}, defensive=0.1, tops=(0.25,),
                             band_shares=(0.0, 1.0)).max_weight == pytest.approx(10.0)


def test_build_refuses_band_tops_below_the_edge_tolerance():
    # Arrange / Act / Assert: a top this small is within the band-edge tolerance of zero.
    with pytest.raises(ValueError, match="tops"):
        SiteMixture.build(_uniform(4), {"v": np.arange(4.0)}, tops=(1e-11, 0.5), band_shares=(0.2, 0.4, 0.4))
