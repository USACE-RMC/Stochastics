"""Per-year capacity draws, the failure-mode and segment designs, and the trigger kernel (report RMC-TR-2026-02).

The statistical tests use the report's verification case: an annual-maximum load GEV(70, 15, 0.05) (shape in the
report's sign; Hosking kappa = -0.05), reproduced by Poisson(10) events a year of the generalized Pareto that
Equations 15 to 17 give, against capacity N(140, 30) or the five failure modes of Table 4. Each Monte Carlo APF is
compared with the exact value by RMC.Numerics quadrature and with the report's table value, to four standard errors.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import pytest
from pynumerics.distributions import GeneralizedExtremeValue, GeneralizedPareto, Normal
from pynumerics.integration import integrate_adaptive_gauss_kronrod

from stochastics.apply.fragility import annual_failure_flags, governing_modes, trigger_elevations
from stochastics.fragility import ResponseCurve
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import (
    GridDeclaration,
    Recipe,
    RecipeCounts,
    RecipeManifest,
    RecipeValidationError,
    SeedDeclaration,
)
from stochastics.recipe.fragility import FRAGILITY, FragilityStructure, add_fragility
from stochastics.recipe.views import anchor_ticks
from stochastics.streams import resolve

GRID = GridDeclaration(time_step_hours=1.0, window_steps=72, critical_duration_hours=24.0)
RATE = 10.0
"""The report's Poisson rate (events a year)."""
GEV_LOCATION, GEV_SCALE, GEV_SHAPE = 70.0, 15.0, 0.05
"""The report's annual-maximum GEV in its own shape sign (Hosking kappa is the negative)."""
MODES = ((140.0, 30.0), (160.0, 10.0), (150.0, 20.0), (130.0, 35.0), (160.0, 15.0))
"""Report Table 4: the five failure modes PFM-1 to PFM-5, Normal (mean, standard deviation)."""
YEARS = 200_000
SEED = 20260211

# Report RMC-TR-2026-02 (QA edition) result tables.
TABLE_2_RS, TABLE_2_PER_YEAR, TABLE_2_PER_EVENT = 0.0522, 0.0524, 0.0711
TABLE_6_RS, TABLE_6_COMPETING = 0.1428, 0.1428
TABLE_8_RS, TABLE_8_METHOD_1 = 0.1428, 0.1433


def _token(name: str) -> str:
    """A content token for a named structure."""
    return hashlib.sha256(name.encode()).hexdigest() + "#0"


def _recipe(year_id: np.ndarray, years: int, *, master_seed: int = SEED) -> Recipe:
    """A single-pass IID recipe of ``year_id.size`` events laid over ``years`` synthetic years."""
    n = int(year_id.size)
    months = np.full(n, 6, dtype=np.int8)
    manifest = RecipeManifest(
        design="sst-iid", mode="PointEstimate", weight_scope="iid-event", normalization="unnormalized",
        counts=RecipeCounts(1, n, 0, None, years), grid=GRID,
        seeds=SeedDeclaration("stochastics-single-pass-v1", master_seed=master_seed), generator="stochastics",
        generator_version="0.3.0", configuration={}, inputs={"grid_fingerprint": GRID.fingerprint},
        annualization={"arrival_rate": RATE})
    columns = {
        "event_index": np.arange(n), "realization_id": np.zeros(n, dtype=np.int32),
        "event_in_realization": np.arange(n, dtype=np.int32), "stratum_id": np.full(n, -1, dtype=np.int32),
        "weight": np.full(n, 1.0 / n), "log_weight": np.zeros(n), "status": np.zeros(n, dtype=np.int8),
        "month": months, "event_start": anchor_ticks(GRID, months), "year_id": year_id.astype(np.int32),
        "block_id": np.full(n, -1, dtype=np.int32), "draw_id": np.full(n, None, dtype=object),
        "storm_index": np.zeros(n, dtype=np.int32), "placement_index": np.zeros(n, dtype=np.int32),
        "multiplier": np.ones(n), "basin_average_depth": np.ones(n), "pair_index": np.arange(n)}
    return Recipe.build(manifest, columns)


def _normal_curve(mean: float, sd: float, name: str, mode: str | None = None, **kwargs: Any) -> ResponseCurve:
    """A Normal capacity CDF on a fine grid (mean +- 8 sd)."""
    loads = np.linspace(mean - 8.0 * sd, mean + 8.0 * sd, 1601)
    return ResponseCurve(loads, Normal(mean, sd).cdf(loads), load_units="ft", structure=name, mode=mode, **kwargs)


def _mode_curves(name: str) -> list[ResponseCurve]:
    """The five failure modes of report Table 4 at one location."""
    return [_normal_curve(mean, sd, name, f"PFM-{k + 1}") for k, (mean, sd) in enumerate(MODES)]


def _annual_gev() -> GeneralizedExtremeValue:
    return GeneralizedExtremeValue(GEV_LOCATION, GEV_SCALE, -GEV_SHAPE)


def _event_gpa() -> GeneralizedPareto:
    """The conditional event distribution of report Equations 15 to 17 (Madsen et al.)."""
    location = GEV_LOCATION - GEV_SCALE / GEV_SHAPE * (1.0 - RATE ** -GEV_SHAPE)
    scale = GEV_SCALE * RATE ** -GEV_SHAPE
    return GeneralizedPareto(location, scale, -GEV_SHAPE)


def _integrate(f: Any, distribution: Any) -> float:
    """Return int f(x) dF(x) over the distribution's support (RMC.Numerics adaptive Gauss-Kronrod)."""
    lower = max(float(distribution.inverse_cdf(1e-15)), float(distribution.minimum))
    upper = float(distribution.inverse_cdf(1.0 - 1e-15))
    result = integrate_adaptive_gauss_kronrod(lambda x: f(x) * distribution.pdf(x), lower, upper)
    return float(result.value)


def _single_mode_cdf(x: float) -> float:
    return float(Normal(140.0, 30.0).cdf(x))


_MODE_DISTRIBUTIONS = [Normal(mean, sd) for mean, sd in MODES]


def _de_morgan_cdf(x: float) -> float:
    return 1.0 - math.prod(1.0 - float(d.cdf(x)) for d in _MODE_DISTRIBUTIONS)


def _within(estimate: float, target: float, se: float, label: str) -> None:
    assert abs(estimate - target) <= 4.0 * se, f"{label}: {estimate:.5f} vs {target:.5f} (4 SE = {4 * se:.5f})"


def _se(p: float, n: int) -> float:
    return math.sqrt(p * (1.0 - p) / n)


@pytest.fixture(scope="module")
def world() -> dict[str, Any]:
    """Poisson(10) years of conditional GPA event loads, ``YEARS`` synthetic years."""
    rng = np.random.default_rng(7)
    counts = rng.poisson(RATE, YEARS)
    year_id = np.repeat(np.arange(YEARS), counts)
    loads = np.asarray(_event_gpa().inverse_cdf(rng.random(year_id.size)), dtype=np.float64)
    return {"year_id": year_id, "loads": loads, "recipe": _recipe(year_id, YEARS)}


def test_the_event_distribution_reproduces_the_annual_maximum_gev() -> None:
    # Arrange / Act: Poisson(10) years of the report's GPA have a GEV annual maximum (RMC.Numerics conversion).
    gpa = _event_gpa()
    annual = GeneralizedExtremeValue.from_poisson_generalized_pareto(RATE, gpa.location, gpa.scale, gpa.shape)

    # Assert
    assert annual.location == pytest.approx(GEV_LOCATION, rel=1e-12)
    assert annual.scale == pytest.approx(GEV_SCALE, rel=1e-12)
    assert annual.shape == pytest.approx(-GEV_SHAPE, rel=1e-12)


def test_capacity_shared_within_year() -> None:
    # Arrange: years 0 and 1 hold two and three events, year 2 none, year 3 one.
    year_id = np.array([0, 0, 1, 1, 1, 3])
    recipe = _recipe(year_id, 4)
    token = _token("dam")

    # Act
    out = add_fragility(recipe, [FragilityStructure(token, _normal_curve(140.0, 30.0, "dam"))])

    # Assert: one uniform per year from the token's own stream, repeated on every event of the year
    u = out.events()[f"u__Fragility:{token}"]
    raw = MersenneTwister(derive_seed(SEED, f"Fragility.Capacity:{token}")).gen_rand_int32s(4)
    per_year = (raw.astype(np.float64) + 0.5) * 2.0 ** -32
    assert np.array_equal(u, per_year[year_id])
    assert u[0] == u[1] and u[2] == u[3] == u[4] and u[1] != u[2]
    assert np.all((u > 0.0) & (u < 1.0))
    slots = out.slots.lookup()
    assert slots[f"Fragility:{token}"]["kind"] == "uniform"
    assert slots[f"Fragility:{token}"]["cadence"] == "event"
    assert f"Fragility.Capacity:{token}" in {stream.name for stream in out.manifest.streams}
    assert resolve(f"Fragility.Capacity:{token}").status == "normative"


def test_recorded_streams_match_the_token_exactly() -> None:
    # Arrange: two tokens of one structure hash, #1 a string prefix of #10
    digest = hashlib.sha256(b"dam").hexdigest()
    one, ten = digest + "#1", digest + "#10"
    recipe = _recipe(np.array([0, 1, 1, 2]), 3)

    # Act
    out = add_fragility(recipe, [FragilityStructure(one, _normal_curve(140.0, 30.0, "dam")),
                                 FragilityStructure(ten, _normal_curve(150.0, 20.0, "dam"))])

    # Assert: each structure records only its own stream
    recorded = {item["token"]: item["streams"] for item in out.manifest.configuration[FRAGILITY]["structures"]}
    assert recorded[one] == [f"Fragility.Capacity:{one}"]
    assert recorded[ten] == [f"Fragility.Capacity:{ten}"]


def test_token_streams_independent_of_order() -> None:
    # Arrange
    year_id = np.arange(50) // 2
    recipe = _recipe(year_id, 25)
    a, b, c = (FragilityStructure(_token(n), _normal_curve(140.0, 30.0, n), segment="reach", sites=3)
               for n in ("a", "b", "c"))
    lone = FragilityStructure(_token("a"), _normal_curve(140.0, 30.0, "a"))
    other = FragilityStructure(_token("z"), _normal_curve(150.0, 20.0, "z"))

    # Act
    alone = add_fragility(recipe, [lone]).events()
    together = add_fragility(recipe, [other, lone]).events()
    forward = add_fragility(recipe, [a, b, c], design="segment-pick-one")
    backward = add_fragility(recipe, [c, a, b], design="segment-pick-one")

    # Assert: a structure's draws never depend on the other structures or their order
    column = f"u__Fragility:{_token('a')}"
    assert np.array_equal(alone[column], together[column])
    for token in (_token("a"), _token("b"), _token("c")):
        assert np.array_equal(forward.events()[f"u__Fragility:{token}"],
                              backward.events()[f"u__Fragility:{token}"])
    peaks = np.full(year_id.size, 1e6)
    tf, tb = trigger_elevations(forward, [a, b, c]), trigger_elevations(backward, [c, a, b])
    for token in tf:
        assert np.array_equal(tf[token], tb[token])
    assert np.array_equal(annual_failure_flags(forward, {t: peaks for t in tf}),
                          annual_failure_flags(backward, {t: peaks for t in tb}))


def test_apf_per_year_closed_form(world: dict[str, Any]) -> None:
    # Arrange
    token = _token("dam")
    structure = FragilityStructure(token, _normal_curve(140.0, 30.0, "dam"))
    exact = _integrate(_single_mode_cdf, _annual_gev())  # int F_C(x) f_L(x) dx

    # Act
    recipe = add_fragility(world["recipe"], [structure])
    flags = annual_failure_flags(recipe, {token: world["loads"]})

    # Assert
    apf = float(flags.mean())
    se = _se(apf, YEARS)
    assert flags.shape == (YEARS,)
    assert exact == pytest.approx(TABLE_2_RS, abs=5e-5)
    _within(apf, exact, se, "per-year APF vs exact")
    _within(apf, TABLE_2_PER_YEAR, se, "per-year APF vs report Table 2 (Algorithm 2)")
    _within(apf, TABLE_2_RS, se, "per-year APF vs report Table 2 (R-S integration)")


def test_per_event_inflation_documented(world: dict[str, Any]) -> None:
    # Arrange: the same events with every event its own "year" draw a capacity per event.
    token = _token("dam")
    structure = FragilityStructure(token, _normal_curve(140.0, 30.0, "dam"))
    year_id = world["year_id"]
    per_event = _recipe(np.arange(year_id.size), year_id.size)
    conditional = _integrate(_single_mode_cdf, _event_gpa())
    exact = -math.expm1(-RATE * conditional)  # 1 - exp(-lambda int F_C dG)

    # Act
    event_flags = annual_failure_flags(add_fragility(per_event, [structure]), {token: world["loads"]})
    annual = np.zeros(YEARS, dtype=bool)
    np.logical_or.at(annual, year_id, event_flags)
    year_flags = annual_failure_flags(add_fragility(world["recipe"], [structure]), {token: world["loads"]})

    # Assert: per-event draws inflate the APF to the report's 0.0711; per-year draws keep 0.0524
    apf = float(annual.mean())
    se = _se(apf, YEARS)
    _within(apf, exact, se, "per-event APF vs exact")
    _within(apf, TABLE_2_PER_EVENT, se, "per-event APF vs report Table 2 (Algorithm 3)")
    assert apf - float(year_flags.mean()) > 10.0 * se


def test_multi_mode_table(world: dict[str, Any]) -> None:
    # Arrange: five independent failure modes at one location (report Tables 4 and 6).
    token = _token("levee")
    structure = FragilityStructure(token, _mode_curves("levee"))
    exact = _integrate(_de_morgan_cdf, _annual_gev())

    # Act
    de_morgan = add_fragility(world["recipe"], [structure])
    competing = add_fragility(world["recipe"], [structure], design="competing-risks")
    p_de_morgan = float(annual_failure_flags(de_morgan, {token: world["loads"]}).mean())
    p_competing = float(annual_failure_flags(competing, {token: world["loads"]}).mean())
    modes = governing_modes(competing, [structure])[token]

    # Assert
    assert exact == pytest.approx(TABLE_6_RS, abs=5e-5)
    for label, apf in (("De Morgan", p_de_morgan), ("competing risks", p_competing)):
        se = _se(apf, YEARS)
        _within(apf, exact, se, f"{label} APF vs exact")
        _within(apf, TABLE_6_COMPETING, se, f"{label} APF vs report Table 6")
    events = competing.events()
    assert {f"u__Fragility:{token}.PFM-{k}" for k in range(1, 6)} <= set(events.names)
    assert f"u__Fragility:{token}" not in events.names
    assert set(np.unique(modes).tolist()) == {0, 1, 2, 3, 4}


def test_method1_method2_tables(world: dict[str, Any]) -> None:
    # Arrange: five breach sites on one segment, each with the five failure modes (report Section 8).
    sites = [FragilityStructure(_token(f"site-{k}"), _mode_curves(f"site-{k}"), segment="reach", sites=5)
             for k in range(5)]
    exact = _integrate(_de_morgan_cdf, _annual_gev())
    peaks = {site.token: world["loads"] for site in sites}

    # Act
    method_1 = add_fragility(world["recipe"], sites, design="segment-pick-one")
    method_2 = add_fragility(world["recipe"], sites, design="segment-downscale")
    p1 = float(annual_failure_flags(method_1, peaks).mean())
    p2 = float(annual_failure_flags(method_2, peaks).mean())

    # Assert: both reproduce the segment APF, not the length-effect 1 - (1 - F)^5
    se1, se2 = _se(p1, YEARS), _se(p2, YEARS)
    assert exact == pytest.approx(TABLE_8_RS, abs=5e-5)
    _within(p1, exact, se1, "Method 1 APF vs exact")
    _within(p1, TABLE_8_METHOD_1, se1, "Method 1 APF vs report Table 8 (Algorithm 6)")
    _within(p2, exact, se2, "Method 2 APF vs exact")
    _within(p2, TABLE_8_RS, se2, "Method 2 APF vs report Table 8 (R-S integration)")
    _within(p1, p2, math.hypot(se1, se2), "Method 1 vs Method 2")
    location = method_1.events()["fragility_location__reach"]
    year_of = world["year_id"]
    first = np.unique(year_of, return_index=True)[1]
    assert np.array_equal(location, location[first][np.searchsorted(year_of[first], year_of)])
    frequencies = np.bincount(location[first], minlength=5) / first.size
    assert np.all(np.abs(frequencies - 0.2) <= 4.0 * _se(0.2, first.size))
    triggers = trigger_elevations(method_1, sites)
    finite = np.vstack([np.isfinite(triggers[site.token]) for site in sites])
    assert np.all(finite.sum(axis=0) <= 1)


def test_percent_height_trigger_is_converted_at_each_site() -> None:
    # Arrange: one percent-height segment curve at two sites of different geometry (report Section 8.4).
    loads, probabilities = np.array([0.0, 50.0, 100.0]), np.array([0.0, 0.5, 1.0])
    sites = [FragilityStructure(_token(name), ResponseCurve(loads, probabilities, load_units="percent-height",
                                                            structure=name, toe=toe, top=top),
                                segment="reach", sites=2)
             for name, toe, top in (("upper", 100.0, 110.0), ("lower", 90.0, 96.0))]
    recipe = _recipe(np.arange(20), 20)

    # Act
    out = add_fragility(recipe, sites, design="segment-pick-one")
    triggers = trigger_elevations(out, sites)

    # Assert: elevation = toe + (h / 100) (top - toe), h the site's percent-height capacity
    events = out.events()
    for position, site in enumerate(sorted(sites, key=lambda s: s.token)):
        u = events[f"u__Fragility:{site.token}"]
        chosen = events["fragility_location__reach"] == position
        expected = site.curve.toe + site.curve.inverse(u) / 100.0 * (site.curve.top - site.curve.toe)
        assert np.array_equal(triggers[site.token][chosen], expected[chosen])
        assert np.all(np.isposinf(triggers[site.token][~chosen]))


def test_refuses_without_year_id() -> None:
    # Arrange
    structure = FragilityStructure(_token("dam"), _normal_curve(140.0, 30.0, "dam"))
    no_years = _recipe(np.full(4, -1), 0)

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        add_fragility(no_years, [structure])
    assert error.value.code == FRAGILITY
    with pytest.raises(ValueError, match="design"):
        add_fragility(_recipe(np.arange(3), 3), [structure], design="per-event")
    with pytest.raises(ValueError, match="token"):
        FragilityStructure("dam", _normal_curve(140.0, 30.0, "dam"))
    with pytest.raises(ValueError, match="segment"):
        add_fragility(_recipe(np.arange(3), 3), [structure], design="segment-pick-one")


def test_never_breach_above_top() -> None:
    # Arrange: the structure fails with probability at most 0.6, whatever the load.
    curve = ResponseCurve([100.0, 200.0], [0.0, 0.6], load_units="ft", structure="dam")
    token = _token("dam")
    years = 4000
    recipe = add_fragility(_recipe(np.arange(years), years), [FragilityStructure(token, curve)])

    # Act
    triggers = trigger_elevations(recipe, [FragilityStructure(token, curve)])[token]
    flags = annual_failure_flags(recipe, {token: np.full(years, 1e12)})

    # Assert
    u = recipe.events()[f"u__Fragility:{token}"]
    assert np.all(np.isposinf(triggers[u > 0.6]))
    assert np.all(np.isfinite(triggers[u <= 0.6]))
    assert np.array_equal(flags, u <= 0.6)
    _within(float(flags.mean()), 0.6, _se(0.6, years), "fraction that can fail")


def test_appending_a_structure_preserves_one_replayable_seed():
    base = _recipe(np.arange(4), 4)
    a, b = [FragilityStructure(_token(n), _normal_curve(140., 30., n)) for n in ("a", "b")]
    first = add_fragility(base, [a], master_seed=31)
    with pytest.raises(RecipeValidationError, match="master_seed"):
        add_fragility(first, [b], master_seed=32)
    appended = add_fragility(first, [b])
    joint = add_fragility(base, [a, b], master_seed=31)
    assert appended.manifest.configuration[FRAGILITY]["master_seed"] == 31
    for column in joint.events().names:
        if column.startswith("u__Fragility:"):
            np.testing.assert_array_equal(appended.events()[column], joint.events()[column])
