"""The secondary-source apply kernels: copula-linked scaled hydrographs and seasonal gathers of one recipe event.

Every kernel is checked
against its definition on hand-built recipes: the pattern scaled by the recorded factor, and the record read at the
chain's positions through the realization's or the event's record variant.
"""

from __future__ import annotations

import numpy as np
import pytest
from pynumerics import copulas as rmc_copulas
from pynumerics import distributions as rmc_distributions
from secondary_world import TICKS_PER_DAY, primary_recipe

from stochastics.apply.secondaries import (
    SECONDARY_OPTIONS,
    secondary_record_indices,
    secondary_sources,
    write_copula_secondary_event,
    write_seasonal_secondary_event,
)
from stochastics.chains import ChainRecord
from stochastics.hydrograph_preparation import PreparedHydrographPatterns, primary_source_units
from stochastics.recipe import GridDeclaration
from stochastics.recipe.secondaries import CopulaLinkedSecondary, SeasonalSecondary, add_secondaries

SEED = 4242
COPULA = "a" * 64 + "#0"
CREEK = "b" * 64 + "#0"
BROOK = "c" * 64 + "#1"
ORIGIN = 630822816000000000  # 2000-01-01
GRID = GridDeclaration(24.0, 10, 48.0)
CALENDAR = ORIGIN + np.arange(4 * 365, dtype=np.int64) * TICKS_PER_DAY


def _prepared(grid: GridDeclaration = GRID) -> PreparedHydrographPatterns:
    """Three secondary hydrographs on the daily grid, the first eligible in every month."""
    rng = np.random.default_rng(11)
    eligible = np.ones((3, 12), dtype=bool)
    eligible[1:, :6] = False
    flows = rng.gamma(2.0, 40.0, (3, grid.window_steps))
    steps = round(grid.critical_duration_hours / grid.time_step_hours)
    starts = [int(np.argmax(np.convolve(row, np.ones(steps), "valid"))) for row in flows]
    peaks = [float(np.mean(row[s:s + steps])) for row, s in zip(flows, starts, strict=True)]
    return PreparedHydrographPatterns(grid, primary_source_units("Tributary"), flows, pattern_keys=["a", "b", "c"],
                                      weights=[1.0, 2.0, 3.0], eligible_months=eligible, peak_mean_flows=peaks,
                                      peak_start_steps=starts, critical_window_steps=steps)


def _record() -> ChainRecord:
    """Four daily years of two gamma series, the record the seasonal secondaries share."""
    values = np.random.default_rng(3).gamma(0.6, 3.0, (4 * 365, 2))
    return ChainRecord(CALENDAR, 24.0, features=values, record_id="tributaries")


def _recipe(mode: str = "PointEstimate", realizations: int = 1, secondary_mode: str = "default"):
    rng = np.random.default_rng(7)
    p = rng.random((realizations, 24))
    months = 1 + (np.arange(realizations * 24) * 5) % 12
    primary = primary_recipe(probabilities=p, months=months, skipped=p < 0.1, mode=mode, grid=GRID,
                             patterns=_prepared().summary, master_seed=SEED)
    record = _record()
    variant = None if mode == "PointEstimate" else 365
    creek = brook = record
    secondaries = [CopulaLinkedSecondary(COPULA, rmc_copulas.GumbelCopula(1.5), rmc_distributions.Gumbel(400.0, 80.0),
                                         _prepared().summary, 48.0),
                   SeasonalSecondary(CREEK, "knn", creek, variant_block_steps=variant),
                   SeasonalSecondary(BROOK, "knn", brook, variant_block_steps=variant)]
    return add_secondaries(primary, secondaries, mode=secondary_mode), record


def test_the_recipe_lists_its_secondaries() -> None:
    recipe, _ = _recipe()
    assert secondary_sources(recipe) == {COPULA: "copula-linked", CREEK: "seasonal-knn", BROOK: "seasonal-knn"}
    assert SECONDARY_OPTIONS == ("copula-linked", "seasonal-block", "seasonal-knn")


@pytest.mark.parametrize("scaling_mode", ["entire_pattern", "peak_duration_window"])
def test_a_copula_secondary_is_its_pattern_scaled_by_the_recorded_factor(scaling_mode: str) -> None:
    recipe, _ = _recipe()
    prepared = _prepared()
    events = recipe.events()
    routed = np.flatnonzero(events["status"] == 0)
    for row in routed:
        pattern = int(events[f"pattern_id__{COPULA}"][row])
        factor = float(events[f"scale_factor__{COPULA}"][row])
        expected = prepared.values[pattern].copy()
        if scaling_mode == "entire_pattern":
            expected = expected * factor
        else:
            start = int(prepared.summary["peak_start_step"][pattern])
            expected[start:start + 2] = expected[start:start + 2] * factor
        out = np.empty(GRID.window_steps)
        write_copula_secondary_event(recipe, int(events["event_index"][row]), COPULA, prepared, out,
                                     scaling_mode=scaling_mode)
        assert np.array_equal(out.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize(("mode", "realizations", "secondary_mode"), [
    ("PointEstimate", 1, "default"), ("Predictive", 1, "default"), ("FullUncertainty", 3, "default")])
def test_a_seasonal_secondary_reads_its_series_through_the_variant(mode: str, realizations: int,
                                                                   secondary_mode: str) -> None:
    recipe, record = _recipe(mode, realizations, secondary_mode)
    events = recipe.events()
    variants = 0
    for column, token in ((0, CREEK), (1, BROOK)):
        series = np.ascontiguousarray(record.features[:, column])
        record_id = recipe.manifest.configuration["secondaries"]["declarations"][token]["record_id"]
        for row in np.flatnonzero(events["status"] == 0):
            index = int(events["event_index"][row])
            positions = recipe.chains.chain(int(events[f"chain__secondary:{token}"][row])).astype(np.int64)
            name = f"variant__{record_id}"
            if name in events.names:
                positions = recipe.chains.chain(int(events[name][row])).astype(np.int64)[positions]
                variants += 1
            elif name in recipe.realizations.names:
                variant = recipe.realizations[name][int(events["realization_id"][row])]
                positions = recipe.chains.chain(int(variant)).astype(np.int64)[positions]
                variants += 1
            assert np.array_equal(secondary_record_indices(recipe, index, token), positions)
            out = np.empty(GRID.window_steps)
            write_seasonal_secondary_event(recipe, index, token, series, out,
                                           record=record if secondary_mode == "default" else None)
            assert np.array_equal(out.view(np.uint64), series[positions].view(np.uint64))
    assert (variants > 0) == (mode != "PointEstimate")


def test_refusals() -> None:
    recipe, record = _recipe()
    prepared = _prepared()
    events = recipe.events()
    routed = int(events["event_index"][np.flatnonzero(events["status"] == 0)[0]])
    skipped = int(events["event_index"][np.flatnonzero(events["status"] != 0)[0]])
    out = np.empty(GRID.window_steps)
    series = np.ascontiguousarray(record.features[:, 0])
    cases = [
        (lambda: write_copula_secondary_event(recipe, skipped, COPULA, prepared, out), ValueError, "routed"),
        (lambda: write_copula_secondary_event(recipe, 10_000, COPULA, prepared, out), ValueError, "outside"),
        (lambda: write_copula_secondary_event(recipe, True, COPULA, prepared, out), TypeError, "integer"),
        (lambda: write_copula_secondary_event(recipe, routed, CREEK, prepared, out), ValueError, "seasonal-knn"),
        (lambda: write_copula_secondary_event(recipe, routed, "d" * 64 + "#0", prepared, out), ValueError, "decides no"),
        (lambda: write_copula_secondary_event(recipe, routed, COPULA, _prepared(GridDeclaration(24.0, 10, 24.0)), out),
         ValueError, "SHA-256"),
        (lambda: write_copula_secondary_event(recipe, routed, COPULA, prepared, out, scaling_mode="peak"), ValueError,
         "scaling_mode"),
        (lambda: write_copula_secondary_event(recipe, routed, COPULA, prepared, np.empty(3)), TypeError, "shape"),
        (lambda: write_copula_secondary_event(recipe, routed, COPULA, prepared.summary, out), TypeError,
         "PreparedHydrographPatterns"),
        (lambda: write_seasonal_secondary_event(recipe, routed, COPULA, series, out), ValueError, "copula-linked"),
        (lambda: write_seasonal_secondary_event(recipe, skipped, CREEK, series, out), ValueError, "routed"),
        (lambda: write_seasonal_secondary_event(recipe, routed, CREEK, series[:5], out), ValueError, "outside"),
        (lambda: write_seasonal_secondary_event(recipe, routed, CREEK, series.astype(np.float32), out), TypeError,
         "float64"),
        (lambda: write_seasonal_secondary_event(recipe, routed, CREEK, series, out,
                                                record=ChainRecord(CALENDAR, 24.0, features=record.features * 2,
                                                                   record_id="tributaries")), ValueError, "fingerprint"),
        (lambda: write_seasonal_secondary_event(recipe, routed, CREEK, series, out, record="r"), TypeError, "ChainRecord"),
        (lambda: secondary_record_indices("recipe", routed, CREEK), TypeError, "Recipe"),
        (lambda: secondary_sources(None), TypeError, "Recipe"),
    ]
    for call, error, match in cases:
        with pytest.raises(error, match=match):
            call()


def test_a_recipe_without_secondaries_decides_none() -> None:
    rng = np.random.default_rng(7)
    p = rng.random((1, 6))
    primary = primary_recipe(probabilities=p, months=np.arange(1, 7), skipped=p < 0.0, mode="PointEstimate",
                             grid=GRID, patterns=_prepared().summary, master_seed=SEED)
    assert secondary_sources(primary) == {}


def test_a_missing_flow_the_gather_reads_is_refused() -> None:
    recipe, record = _recipe()
    events = recipe.events()
    routed = int(events["event_index"][np.flatnonzero(events["status"] == 0)[0]])
    positions = secondary_record_indices(recipe, routed, CREEK)
    series = np.ascontiguousarray(record.features[:, 0])
    out = np.empty(GRID.window_steps)
    gapped = series.copy()
    gapped[positions[3]] = np.nan
    stamp = r"20\d\d-\d\d-\d\dT00:00:00\.0000000"
    with pytest.raises(ValueError, match=rf"secondary '{CREEK}' series has a missing value \(NaN\) at record step "
                                         rf"{positions[3]}; a missing flow would be read as zero"):
        write_seasonal_secondary_event(recipe, routed, CREEK, gapped, out)
    # With the record, the missing flow is named by its time, and any valid step's gap is refused.
    unread = series.copy()
    unread[np.setdiff1d(np.arange(series.size), positions)[0]] = np.nan
    with pytest.raises(ValueError, match=rf"missing value \(NaN\) at {stamp}"):
        write_seasonal_secondary_event(recipe, routed, CREEK, unread, out, record=record)
    # Without the record, a gap the event does not read cannot reach it.
    write_seasonal_secondary_event(recipe, routed, CREEK, unread, out)
    assert np.array_equal(out, series[positions])
