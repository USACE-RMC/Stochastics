"""Domain diagnostics: any set of placements scored on the footing GROW's own domain is."""

from __future__ import annotations

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")

from domain.grow.conftest import SMALL as ENV  # noqa: E402
from stochastics.domain.grow import diagnostics, layout  # noqa: E402
from stochastics.domain.grow import synthetic_env as se  # noqa: E402
from stochastics.domain.grow.build import Settings, evaluate, prepare  # noqa: E402


@pytest.fixture(scope="module")
def prepared(small_world):
    lay, area, soft, storms = small_world
    sites, _ = se.world(ENV, lay, storms, se.Scenario("none"))
    return prepare(lay, sites, area, Settings(lattice_km=16.0, master_seed=1, sampling_resamples=0, homogeneity_simulations=60), soft_spill=soft)


def test_mann_kendall_finds_a_trend_and_none_in_noise():
    years = np.arange(1980, 2025)
    rising = diagnostics.mann_kendall(0.02 * (years - 1980) + np.random.default_rng(0).normal(0, 0.05, years.size), years)
    flat = diagnostics.mann_kendall(np.random.default_rng(1).normal(0, 1, years.size), years)
    assert rising["p"] < 0.01 and rising["tau"] > 0.5 and rising["sen_slope"] == pytest.approx(0.02, rel=0.25)
    assert flat["p"] > 0.01
    assert np.isnan(diagnostics.mann_kendall(np.array([1.0, np.nan]))["p"])


def test_effective_sites_follow_the_design_effect():
    rng = np.random.default_rng(5)
    common = rng.normal(size=400)
    x = 0.6 * common[None, :] + 0.8 * rng.normal(size=(30, 400))
    rho = 0.36
    assert diagnostics.effective_sites(x) == pytest.approx(30 / (1 + 29 * rho), rel=0.15)
    assert diagnostics.effective_sites(rng.normal(size=(20, 400))) == pytest.approx(20, rel=0.2)


def test_a_polygon_and_a_region_become_the_layouts_placements(prepared):
    lay = prepared.layout
    everything = shapely.box(-1e7, -1e7, 1e7, 1e7)
    assert diagnostics.placements_in_polygon(lay, everything).all()
    keep = np.zeros(lay.count, bool)
    keep[[lay.home, (lay.home + 1) % lay.count]] = True
    assert np.array_equal(diagnostics.placements_of_region(lay, layout.placement_region(lay, keep)), keep)


def test_diagnose_scores_the_grown_domain_and_a_hand_drawn_one_on_one_footing(prepared):
    # Arrange: GROW's domain, and a box drawn across the divide
    lay = prepared.layout
    grown = evaluate(prepared, parent=False).keep
    drawn = diagnostics.placements_in_polygon(lay, shapely.box(-1e7, -1e7, 1e7, 1e7))

    # Act
    own, other = diagnostics.diagnose(prepared, grown), diagnostics.diagnose(prepared, drawn)

    # Assert: the same measures for both; only the drawn one holds placements behind the wall
    assert set(own) == set(other) == {"placements", "sites", "across_hard_barrier", "homogeneity", "similarity", "ratio", "effective_sites",
                                      "years", "trend", "parent"}
    assert own["across_hard_barrier"]["placements"] == 0 and other["across_hard_barrier"]["placements"] > 0
    assert own["placements"] == int(grown.sum()) and other["placements"] == lay.count and own["years"] == ENV.years
    assert own["homogeneity"]["h1"] < 1.0 and own["homogeneity"]["sites"] <= prepared.settings.homogeneity_sites
    assert set(own["similarity"]) == {"season", "width"} and own["similarity"]["season"]["beyond"] == 0.0
    assert 1.0 < own["effective_sites"] < own["homogeneity"]["sites"]
    assert own["parent"]["family"] == "GEV" and own["parent"]["growth"][0] < own["parent"]["growth"][2]
    assert own["ratio"][0] <= 1.0 <= own["ratio"][2]


def test_diagnose_refuses_a_domain_of_another_layout_or_without_a_site(prepared):
    with pytest.raises(ValueError, match="one boolean per placement"):
        diagnostics.diagnose(prepared, np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="no lattice site"):
        diagnostics.diagnose(prepared, np.zeros(prepared.layout.count, dtype=bool))
