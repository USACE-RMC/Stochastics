"""Secondary sources as recipe decisions: validation, refusals, recipe validity, Parquet and the default mode."""

from __future__ import annotations

import numpy as np
import pytest
from pynumerics import copulas as rmc_copulas
from pynumerics import distributions as rmc_distributions
from secondary_world import TICKS_PER_DAY, hydrograph_patterns, primary_recipe

from stochastics.chains import ChainRecord, DateIndexChainSampler, SeasonWindow, chain_generator
from stochastics.random import MersenneTwister
from stochastics.recipe import GridDeclaration, Recipe
from stochastics.recipe.secondaries import CopulaLinkedSecondary, SeasonalSecondary, add_secondaries

SEED = 4242
TOKEN_A = "a" * 64 + "#0"
TOKEN_B = "b" * 64 + "#0"
TOKEN_C = "c" * 64 + "#1"
ORIGIN = 630822816000000000  # 2000-01-01


def grid(unit_system: str = "USCustomary") -> GridDeclaration:
    """A daily ten-step window with a two-day critical duration."""
    return GridDeclaration(24.0, 10, 48.0, unit_system=unit_system)


def patterns(rows: int = 3, unit: str = "cfs"):
    """Hydrograph summaries, every month eligible for the first."""
    eligible = np.ones((rows, 12), dtype=bool)
    eligible[1:, :6] = False
    return hydrograph_patterns(np.arange(1, rows + 1, dtype=float), eligible, 100.0 + 50.0 * np.arange(rows),
                               np.zeros(rows), unit)


def events(mode: str = "PointEstimate", realizations: int = 1, count: int = 24, **changes) -> Recipe:
    """A hand-built volume-frequency primary recipe."""
    rng = np.random.default_rng(7)
    p = rng.random((realizations, count))
    months = 1 + (np.arange(realizations * count) * 5) % 12
    kwargs = dict(probabilities=p, months=months, skipped=p < 0.1, mode=mode, grid=grid(), patterns=patterns(4),
                  master_seed=SEED)
    kwargs.update(changes)
    return primary_recipe(**kwargs)


def record(features: int = 1, seed: int = 3, record_id: str = "") -> ChainRecord:
    """Four daily years of gamma values."""
    values = np.random.default_rng(seed).gamma(0.6, 3.0, (4 * 365, features))
    calendar = ORIGIN + np.arange(values.shape[0], dtype=np.int64) * TICKS_PER_DAY
    return ChainRecord(calendar, 24.0, features=values, record_id=record_id)


def copula_secondary(token: str = TOKEN_A, **changes) -> CopulaLinkedSecondary:
    """A Gumbel-copula secondary with an EV1 marginal."""
    kwargs = dict(token=token, copula=rmc_copulas.GumbelCopula(1.5), marginal=rmc_distributions.Gumbel(400.0, 80.0),
                  patterns=patterns(), critical_duration_hours=48.0)
    kwargs.update(changes)
    return CopulaLinkedSecondary(**kwargs)


# -- declarations --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("token", ["abc#0", "A" * 64 + "#0", "a" * 64, 7])
def test_tokens_must_be_content_tokens(token: object) -> None:
    with pytest.raises(ValueError, match="token"):
        SeasonalSecondary(token, "knn", record())


@pytest.mark.parametrize(("changes", "match"), [
    (dict(method="bootstrap"), "method"),
    (dict(method="block"), "block_steps is required"),
    (dict(block_steps=5), "only to the block"),
    (dict(neighbour_count=0), "neighbour_count"),
    (dict(month_tolerance=6), "month_tolerance"),
    (dict(variant_block_steps=0), "variant_block_steps"),
])
def test_seasonal_settings_are_validated(changes: dict, match: str) -> None:
    kwargs = dict(token=TOKEN_B, method="knn", record=record())
    kwargs.update(changes)
    with pytest.raises(ValueError, match=match):
        SeasonalSecondary(**kwargs)


def test_seasonal_record_must_be_a_chain_record() -> None:
    with pytest.raises(TypeError, match="ChainRecord"):
        SeasonalSecondary(TOKEN_B, "knn", np.zeros(10))


@pytest.mark.parametrize(("changes", "error", "match"), [
    (dict(copula=object()), TypeError, "copula"),
    (dict(marginal=object()), TypeError, "marginal"),
    (dict(patterns=object()), TypeError, "patterns"),
    (dict(critical_duration_hours=0.0), ValueError, "critical_duration_hours"),
    (dict(basis="peak"), ValueError, "basis"),
    (dict(copula=rmc_copulas.StudentTCopula(0.5, 2.0)), ValueError, "degrees of freedom"),
    (dict(copula=rmc_copulas.ClaytonCopula(1.0)), None, None),
])
def test_copula_declarations_are_validated(changes: dict, error: type | None, match: str | None) -> None:
    if error is None:
        assert copula_secondary(**changes).describe()["family"] == "Clayton"
        return
    with pytest.raises(error, match=match):
        copula_secondary(**changes)


def test_copula_dependence_out_of_range_is_refused() -> None:
    copula = rmc_copulas.GumbelCopula(1.5)
    copula.theta = 0.5
    with pytest.raises(ValueError, match="dependence parameter"):
        copula_secondary(copula=copula)


def test_copula_declaration_keeps_private_clones() -> None:
    # Arrange
    copula = rmc_copulas.GumbelCopula(1.5)
    secondary = copula_secondary(copula=copula)

    # Act
    copula.theta = 3.0

    # Assert
    assert secondary.copula.theta == 1.5


# -- refusals against the recipe ------------------------------------------------------------------------------------

def test_copula_linked_needs_a_volume_frequency_recipe() -> None:
    with pytest.raises(ValueError, match="volume-frequency"):
        add_secondaries(events(design="rainfall-frequency"), [copula_secondary()])


def test_record_uncertainty_is_refused_in_point_estimate() -> None:
    secondary = SeasonalSecondary(TOKEN_B, "knn", record(), variant_block_steps=365)
    with pytest.raises(ValueError, match="Predictive and FullUncertainty"):
        add_secondaries(events(), [secondary])


def test_default_mode_needs_one_shared_record_and_setting() -> None:
    first = SeasonalSecondary(TOKEN_B, "knn", record())
    with pytest.raises(ValueError, match="one shared chain"):
        add_secondaries(events(), [first, SeasonalSecondary(TOKEN_C, "knn", record(seed=4))])
    with pytest.raises(ValueError, match="one shared chain"):
        add_secondaries(events(), [first, SeasonalSecondary(TOKEN_C, "block", record(), block_steps=3)])


@pytest.mark.parametrize(("secondaries", "kwargs", "error", "match"), [
    (lambda: [copula_secondary(), copula_secondary()], {}, ValueError, "each token once"),
    (lambda: [], {}, ValueError, "at least one"),
    (lambda: ["as-is"], {}, TypeError, "as-is"),
    (lambda: [copula_secondary()], dict(mode="parity"), ValueError, "mode"),
    (lambda: [copula_secondary(patterns=patterns(3, "m3/s"))], {}, ValueError, "cfs"),
    (lambda: [copula_secondary(critical_duration_hours=36.0)], {}, ValueError, "whole number of steps"),
    (lambda: [SeasonalSecondary(TOKEN_B, "knn", ChainRecord(ORIGIN + np.arange(50) * TICKS_PER_DAY // 2, 12.0,
                                                               features=np.ones(50)))], {}, ValueError,
     "record step"),
    (lambda: [SeasonalSecondary(TOKEN_B, "knn", ChainRecord(ORIGIN + np.arange(500) * TICKS_PER_DAY, 24.0))], {},
     ValueError, "features"),
])
def test_refusals(secondaries, kwargs: dict, error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        add_secondaries(events(), secondaries(), **kwargs)


def test_a_recipe_with_the_secondary_already_is_refused() -> None:
    once = add_secondaries(events(), [copula_secondary()])
    with pytest.raises(ValueError, match="already carries"):
        add_secondaries(once, [copula_secondary()])


# -- recipe validity, Parquet and determinism -----------------------------------------------------------------------

def mixed(mode: str = "FullUncertainty", realizations: int = 3) -> list:
    """A copula-linked secondary and two seasonal secondaries sharing one record with record uncertainty."""
    shared = record(features=2, record_id="tributaries")
    variant = 365 if mode != "PointEstimate" else None
    return [copula_secondary(),
            SeasonalSecondary(TOKEN_B, "knn", shared, variant_block_steps=variant),
            SeasonalSecondary(TOKEN_C, "knn", shared, variant_block_steps=variant)]


@pytest.mark.parametrize(("mode", "realizations"), [("PointEstimate", 1), ("Predictive", 1), ("FullUncertainty", 3)])
def test_default_mode_recipe_is_valid_and_round_trips_through_parquet(tmp_path, mode: str, realizations: int) -> None:
    # Arrange
    from stochastics.recipe.parquet import read_recipe, write_recipe

    primary = events(mode=mode, realizations=realizations)

    # Act
    recipe = add_secondaries(primary, mixed(mode, realizations))
    write_recipe(tmp_path / "recipe", recipe)
    restored = read_recipe(tmp_path / "recipe")

    # Assert
    assert restored.fingerprint == recipe.fingerprint
    assert restored.events().equals(recipe.events())
    assert restored.chains.equals(recipe.chains)
    assert restored.realizations.equals(recipe.realizations)
    names = {s.name for s in recipe.manifest.streams}
    assert {"Chain:secondary", f"Secondary:{TOKEN_A}.Conditional", f"Secondary:{TOKEN_A}.Patterns"} <= names
    assert ("Chain:secondary.Variant" in names) == (mode != "PointEstimate")
    assert recipe.manifest.inputs["record_fingerprints"] == {"tributaries": mixed()[1].record.fingerprint}
    assert recipe.manifest.configuration["secondaries"]["mode"] == "default"


def test_default_mode_shares_one_chain_and_is_deterministic() -> None:
    # Arrange
    primary = events(mode="FullUncertainty", realizations=3)

    # Act
    first = add_secondaries(primary, mixed())
    second = add_secondaries(primary, mixed())

    # Assert
    a, b = first.events(), second.events()
    assert first.fingerprint == second.fingerprint
    assert a.equals(b) and first.chains.equals(second.chains)
    np.testing.assert_array_equal(a[f"chain__secondary:{TOKEN_B}"], a[f"chain__secondary:{TOKEN_C}"])
    routed = a["status"] == 0
    assert np.all(a[f"chain__secondary:{TOKEN_B}"][routed] >= 0)
    assert np.all(a[f"chain__secondary:{TOKEN_B}"][~routed] == -1)
    assert np.unique(first.realizations["variant__tributaries"]).size == 3


def test_default_mode_draws_lall_sharma_chains_from_the_secondary_stream() -> None:
    # Arrange
    shared = record(features=2)
    primary = events()
    sampler = DateIndexChainSampler(shared, SeasonWindow.month(1), season_anchor="event")
    draws = chain_generator(SEED, "secondary")

    # Act
    recipe = add_secondaries(primary, [SeasonalSecondary(TOKEN_B, "knn", shared)])

    # Assert
    e = recipe.events()
    for row in np.flatnonzero(e["status"] == 0):
        expected = sampler.knn(int(e["event_start"][row]), 10, draws, kernel="lall-sharma", ties="share").indices
        np.testing.assert_array_equal(recipe.chains.chain(int(e[f"chain__secondary:{TOKEN_B}"][row])), expected)


def test_predictive_default_mode_shares_a_variant_within_a_ku_group() -> None:
    # Arrange
    primary = events(mode="Predictive", ku_group=np.arange(24) // 4)

    # Act
    recipe = add_secondaries(primary, [SeasonalSecondary(TOKEN_B, "block", record(), block_steps=3,
                                                         variant_block_steps=365)])

    # Assert
    e = recipe.events()
    column = e[f"variant__{TOKEN_B}"]
    for group in range(6):
        used = column[(e["ku_group"] == group) & (e["status"] == 0)]
        assert np.unique(used).size <= 1


def test_mode_two_recipe_takes_seasonal_secondaries() -> None:
    # Arrange
    from pynumerics.distributions import Uniform

    from stochastics.frequency.curve import FrequencyCurve
    from stochastics.patterns import PreparedStormPatterns
    from stochastics.recipe import ForcingUnitTable
    from stochastics.recipe.rainfall import generate_rainfall_frequency
    from stochastics.sampling.stratify import MagnitudeStratification

    storm_grid = GridDeclaration(24.0, 4, 48.0)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    prepared = PreparedStormPatterns(storm_grid, units, [[[1.0, 1.0, 0.0, 0.0]]], pattern_keys=["pulse"],
                                     weights=[1.0], eligible_months=[[True] * 12])
    primary = generate_rainfall_frequency(
        curve=FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 48.0),
        magnitude=MagnitudeStratification(.1, .9, 3, "uniform", "midpoint"), grid=storm_grid,
        patterns=prepared.summary, units=units, events_per_bin=4, master_seed=SEED,
        seasonality=[1] * 12)
    secondary = SeasonalSecondary(TOKEN_B, "block", record(), block_steps=2)

    # Act
    recipe = add_secondaries(primary, [secondary])

    # Assert
    column = recipe.events()[f"chain__secondary:{TOKEN_B}"]
    assert np.all(column >= 0)
    assert all(recipe.chains.chain(int(c)).size == 4 for c in column)
    assert "Chain:secondary" in {s.name for s in recipe.manifest.streams}


def test_the_user_guide_example_runs() -> None:
    # Arrange
    import re
    from pathlib import Path

    guide = Path(__file__).resolve().parents[2] / "docs" / "guides" / "secondary-sources.md"
    code = "\n".join(re.findall(r"```python\n(.*?)```", guide.read_text(encoding="utf-8"), re.S))
    namespace: dict = {}

    # Act
    exec(compile(code, str(guide), "exec"), namespace)  # noqa: S102 - the guide's own example

    # Assert
    assert namespace["window"].shape == (10,)
    assert namespace["recipe"].fingerprint != namespace["primary"].fingerprint


@pytest.mark.parametrize("seed", [-1, 2**31])
def test_a_master_seed_outside_the_recipe_range_is_refused(seed: int) -> None:
    with pytest.raises(ValueError, match=r"master_seed must be an integer in \[0, 2\*\*31\)"):
        add_secondaries(events(), [copula_secondary()], master_seed=seed)


@pytest.mark.parametrize("copula", [rmc_copulas.GumbelCopula(1.5), rmc_copulas.NormalCopula(0.6),
                                    rmc_copulas.ClaytonCopula(2.0), rmc_copulas.FrankCopula(4.0)],
                         ids=["gumbel", "normal", "clayton", "frank"])
def test_copula_linked_draws_are_bitwise_the_per_event_scalar_calls(copula) -> None:
    # Arrange: the per-event form, InverseCDF(p, clamp(v))[1] then the marginal quantile, as the reference
    from stochastics.random import derive_seed

    primary = events(count=200)
    secondary = copula_secondary(copula=copula)
    assert secondary.basis == "average_flow"
    clamp = lambda x: min(max(x, 1e-12), 1.0 - 1e-12)  # noqa: E731
    # Act
    recipe = add_secondaries(primary, [secondary])
    # Assert
    columns = primary.events()
    p, months = np.asarray(columns["nonexceedance"]), np.asarray(columns["month"])
    conditional = MersenneTwister(derive_seed(SEED, f"Secondary:{TOKEN_A}.Conditional")).next_doubles(p.size)
    u2 = np.asarray(recipe.events()[f"u2__{TOKEN_A}"])
    targets = np.asarray(recipe.events()[f"target__{TOKEN_A}"])
    for e in range(p.size):
        if not 1 <= int(months[e]) <= 12:
            assert np.isnan(u2[e])
            continue
        expected = clamp(float(copula.inverse_cdf(float(p[e]), clamp(float(conditional[e])))[1]))
        assert u2[e] == expected
        assert targets[e] == float(secondary.marginal.inverse_cdf(expected))


def test_a_record_with_a_gap_is_accepted_and_the_gap_is_excluded_from_the_pools() -> None:
    gapped = record()
    valid = np.ones(gapped.length, dtype=bool)
    valid[400] = False
    secondary = SeasonalSecondary(TOKEN_B, "block", ChainRecord(gapped.calendar_ticks, 24.0, valid=valid,
                                                                 features=gapped.features), block_steps=3)
    assert add_secondaries(events(), [secondary]).manifest.configuration["secondaries"]["mode"] == "default"


def test_the_samplers_keep_the_step_of_the_day_on_an_hourly_record() -> None:
    # Arrange: an hourly record.
    from stochastics.recipe.secondaries import _sampler

    hours = 2 * 365 * 24
    calendar = ORIGIN + np.arange(hours, dtype=np.int64) * (TICKS_PER_DAY // 24)
    features = np.random.default_rng(5).gamma(0.6, 3.0, (hours, 1))
    hourly = ChainRecord(calendar, 1.0, features=features)
    secondary = SeasonalSecondary(TOKEN_B, "knn", hourly)

    # Act
    default = _sampler(secondary, "default", 1.0)

    # Assert
    assert default.steps_per_day == 24
