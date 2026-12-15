"""The options of a storm-transposition study: defaults, the flat keys of earlier files, round trips, refusals and descriptions."""

from __future__ import annotations

import json

import pytest

from stochastics.recipe.options import (
    FLAT_KEYS,
    FLAT_TOKENS,
    STUDY_HAMON_COEFFICIENT,
    GrowSettings,
    NormalGridSettings,
    RainfallSampling,
    SstOptions,
)

EARLIER_DEFAULTS = {"arrival": "poisson", "normal_grid": "default", "storm_law": "seasonal", "temperature": "co-transposed",
                    "initial_conditions": "per-year", "arrival_rate": None, "state_pool": "all-days", "uncertainty": "storm-rate",
                    "erl": "computed", "critical_duration_hours": 72.0}
"""The flat choices earlier programs recorded for a default recipe."""

RICH = {
    "domain": {"method": "grow", "experimental": True, "grow": {"barriers": [{"layer": "WBDHU4.shp", "field": "huc4", "codes": ["1708", "1709"], "kind": "hard"},
                                                       {"layer": "eco.shp", "field": "L3", "codes": ["2"], "kind": "soft", "union_basin": True}],
                                          "share": 0.05, "ratio_cap": 1.5, "tolerance_season": 0.15, "h_accept": 0.5, "h_envelope": 1.5,
                                          "homogeneity_simulations": 400, "sampling_resamples": 150, "lattice_km": 16, "seed": 3}},
    "critical_duration_hours": 48,
    "normal_grid": {"source": "aorc-ari", "return_period": 10, "smoothing": 15},
    "arrivals": {"rate": "counted", "calibrator": "monte-carlo", "ties": "inclusive"},
    "parent": {"kind": "regional", "below_threshold": "scale"},
    "storm_sampling": {"law": "seasonal", "harmonics": 3, "target_depth_in": 1.5},
    "temperature": {"mode": "co-transposed", "pet": "hamon", "hamon_coefficient": 0.0055},
    "initial_conditions": {"mode": "per-event", "window": "date", "half_width_days": 15, "state_pool": {"pool": "gated", "gate_depth_in": 2, "gate_days": 10}},
    "sampling": {"design": "stratified", "strata": 8, "shallow_tail_mass": 0.2, "deep_tail_mass": 0.1, "plan": "latin-hypercube", "unit": "events", "count": 5000,
                 "seed": 7, "realizations": 50, "uncertainty_mode": "full-uncertainty", "rainfall": {"years": 10000, "seed": 1}},
    "catalog": {"selection": "groups", "per_year": 20, "separation_hours": 72},
    "uncertainty": {"method": "bootstrap", "erl": 80},
}
"""A recipe that changes every section."""


def test_the_defaults_are_todays_recipe():
    # Act
    options = SstOptions()

    # Assert
    assert options.flat_choices() == EARLIER_DEFAULTS
    assert options.changes_beyond_flat() == {}
    assert options.temperature.hamon_coefficient == STUDY_HAMON_COEFFICIENT == 0.0065
    assert options.sampling.rainfall.years == 20000 and options.sampling.rainfall.seed == 20261030
    assert options.normal_grid.name == "default" and options.normal_grid.preferred == "atlas14-100"
    assert options.domain.slam is None and options.domain.grow is None
    assert SstOptions.from_dict(None) == SstOptions.from_dict({}) == options


def test_every_default_row_says_it_is_the_default():
    rows = SstOptions().describe()

    assert rows and all(row.default for row in rows)
    assert len({row.key for row in rows}) == len(rows)


@pytest.mark.parametrize(("flat", "expected"), [
    ({"normal_grid": "atlas14-100"}, ("atlas14", 100.0)),
    ({"normal_grid": "aorc-2"}, ("aorc-ari", 2.0)),
    ({"normal_grid": "aorc-10"}, ("aorc-ari", 10.0)),
    ({"normal_grid": "aorc-mean"}, ("aorc-mean", None)),
    ({"normal_grid": "none"}, ("none", None)),
    ({"normal_grid": "atlas14-50"}, ("atlas14", 50.0)),
])
def test_an_earlier_grid_name_reads_as_its_source_and_return_period(flat, expected):
    # Act
    options = SstOptions.from_dict(flat)

    # Assert
    assert (options.normal_grid.source, options.normal_grid.return_period) == expected
    assert options.flat_choices()["normal_grid"] == flat["normal_grid"]


def test_the_flat_keys_of_an_earlier_file_set_their_sections():
    # Act
    options = SstOptions.from_dict({"arrival": "coupled", "arrival_rate": 10, "storm_law": "exposure", "temperature": "co-transposed",
                                    "initial_conditions": "per-year", "state_pool": "storm-starts", "uncertainty": "order statistics", "erl": 60,
                                    "critical_duration_hours": 48})

    # Assert
    assert options.arrivals.process == "water-year-coupled" and options.arrival == "coupled"
    assert options.arrivals.rate == "fixed" and options.arrival_rate == 10.0
    assert options.storm_sampling.law == "non-seasonal" and options.storm_law == "exposure"
    assert options.initial_conditions.state_pool.pool == "storm-starts" and options.state_pool == "storm-starts"
    assert options.uncertainty.method == "order-statistics" and options.erl == 60.0
    assert options.flat_choices() | {"arrival_rate": 10, "erl": 60} == {**EARLIER_DEFAULTS, "arrival": "coupled", "arrival_rate": 10, "storm_law": "exposure",
                                                                         "state_pool": "storm-starts", "uncertainty": "order statistics", "erl": 60,
                                                                         "critical_duration_hours": 48.0}
    assert set(FLAT_KEYS) == set(EARLIER_DEFAULTS)
    assert set(FLAT_TOKENS["normal_grid"]) == {"default", "atlas14-100", "aorc-mean", "aorc-2", "aorc-10", "none"}


def test_the_constructor_takes_flat_keys_and_sections():
    assert SstOptions(normal_grid="none").normal_grid.source == "none"
    assert SstOptions(erl=60).uncertainty.erl == 60.0
    assert SstOptions(normal_grid=NormalGridSettings(source="aorc-mean")).normal_grid.name == "aorc-mean"


@pytest.mark.parametrize("document", [RICH, {"domain": {"method": "slam", "slam": {"mode": "SIG", "significance": 0.05, "statistics": ["l-cv"],
                                                                                     "season_start": "0401", "season_end": "0930"}}},
                                      {"parent": {"kind": "user", "user": {"form": "annual", "family": "GeneralizedExtremeValue", "parameters": [3.0, 0.8, -0.1]}}},
                                      {"parent": {"kind": "user", "user": {"form": "pot-gpd", "threshold": 1.0, "scale": 0.6, "shape": 0.1, "rate": 8.0}},
                                       "sampling": {"design": "importance", "proposal_bands": [2.0, 4.0, 8.0], "magnitude_strata": 4}},
                                      {"initial_conditions": {"mode": "fixed", "state": "wet-autumn"}},
                                      {"catalog": {"selection": "pot", "threshold_in": 1.0, "per_year": 4}}])
def test_a_recipe_reads_back_from_its_mapping_and_its_json(document):
    # Arrange
    options = SstOptions.from_dict(document)

    # Act
    again = SstOptions.from_dict(json.loads(json.dumps(options.to_dict())))

    # Assert
    assert again == options and hash(again) == hash(options)
    assert again.describe() == options.describe()


def test_the_rich_recipe_holds_every_section_and_what_the_flat_keys_cannot_say():
    # Act
    options = SstOptions.from_dict(RICH)
    beyond = options.changes_beyond_flat()

    # Assert
    assert options.domain.grow.share == 0.05 and options.domain.grow.ratio_cap == 1.5 and options.domain.grow.tolerance_season == 0.15
    assert options.domain.grow.lattice_km == 16.0 and options.domain.grow.homogeneity_simulations == 400
    assert [barrier.kind for barrier in options.domain.grow.barriers] == ["hard", "soft"]
    assert options.domain.grow.barrier is options.domain.grow.barriers[0] and options.domain.grow.barriers[1].union_basin
    assert options.normal_grid.name == "aorc-10" and options.normal_grid.smoothing == 15.0
    assert options.arrivals.calibrator == "monte_carlo"
    assert beyond["normal_grid"] == {"smoothing": 15.0} and beyond["arrivals"]["rate"] == "counted"
    assert beyond["storm_sampling"] == {"harmonics": 3, "target_depth_in": 1.5} and beyond["temperature"] == {"hamon_coefficient": 0.0055}
    assert "process" not in beyond["arrivals"] and "uncertainty" not in beyond and "critical_duration_hours" not in beyond
    assert beyond["initial_conditions"]["state_pool"] == {"gate_depth_in": 2.0, "gate_days": 10.0}


def test_settings_that_differ_from_their_default_say_so_and_name_their_path():
    # Act
    rows = {row.key: row for row in SstOptions.from_dict(RICH).describe()}
    plain = {row.key: row for row in SstOptions().describe()}

    # Assert
    assert not rows["critical_duration_hours"].default and rows["critical_duration_hours"].value == "48 hours"
    assert rows["domain.method"].value == "GROW: homogeneous region growth" and not rows["domain.method"].default
    assert not rows["domain.grow.share"].default and rows["domain.grow.share"].value == "at most 5 % of a footprint across it"
    assert rows["domain.grow.normalized"].value == "the normalization ratio within 1.5" and not rows["domain.grow.normalized"].default
    assert rows["domain.grow.h_accept"].value == "the largest region with H1 below 0.5; envelope below 1.5" and not rows["domain.grow.h_accept"].default
    assert rows["domain.grow.rate"].default and rows["domain.grow.rate"].value == "10 storms a year"
    assert rows["domain.grow.tolerance_season"].value == "at most 15 % of storms in other months"
    labels = [row.label for row in SstOptions.from_dict(RICH).describe() if row.key == "domain.grow.barriers"]
    assert labels == ["Barrier, hard", "Barrier, soft", "Barrier buffer"]
    assert rows["parent.kind"].value == "Regional (GROW growth curve)" and rows["parent.below_threshold"].value == "Scale"
    assert rows["uncertainty.erl"].value == "80 years, stated"
    assert rows["sampling.design"].path == "routed" and plain["sampling.design"].path == "rainfall"
    assert all(row.path == "routed" for key, row in plain.items() if key.startswith("initial_conditions"))
    assert all(row.path == "rainfall" for key, row in plain.items() if key.startswith("sampling.rainfall"))
    assert plain["arrivals.calibrator"].path == "routed" and plain["arrivals.process"].path == "both"
    assert plain["temperature.hamon_coefficient"].note == "the apply kernel's default is 0.0055"
    assert "normal_grid.return_period" in plain and plain["normal_grid.return_period"].value == "100 years"


def test_with_options_changes_only_what_is_given():
    # Arrange
    options = SstOptions.from_dict({"normal_grid": {"source": "atlas14", "return_period": 50, "smoothing": 10}, "arrival_rate": 10})

    # Act
    changed = options.with_options(normal_grid="aorc-mean", arrival=None, storm_law="exposure", arrivals={"rate": "calibrated"})

    # Assert
    assert changed.normal_grid == NormalGridSettings(source="aorc-mean", smoothing=10.0)
    assert changed.arrivals.rate == "calibrated" and changed.arrivals.fixed_rate is None and changed.storm_law == "exposure"
    with pytest.raises(ValueError, match="Unknown"):
        options.with_options(arrivl="poisson")


@pytest.mark.parametrize(("document", "message"), [
    ({"normal_grids": "default"}, "Unknown recipe choices"),
    ({"normal_grid": {"source": "atlas"}}, r"normal_grid\.source"),
    ({"normal_grid": "atlas-100"}, "atlas14-<years>"),
    ({"normal_grid": {"source": "aorc-mean", "return_period": 2}}, "has no return period"),
    ({"normal_grid": {"source": "atlas14", "return_period": 1}}, "above 1 year"),
    ({"normal_grid": {"smoothing": -5}}, "smoothing"),
    ({"normal_grid": {"smooth": 5}}, r"Unknown keys in normal_grid"),
    ({"critical_duration_hours": 0}, "critical_duration_hours"),
    ({"critical_duration_hours": True}, "critical_duration_hours"),
    ({"critical_duration_hours": "72"}, "critical_duration_hours"),
    ({"arrivals": {"rate": "fixed"}}, "fixed_rate"),
    ({"arrivals": {"rate": "calibrated", "fixed_rate": 10}}, "fixed_rate is set"),
    ({"arrival_rate": -1}, "arrival_rate must be a positive"),
    ({"arrival_rate": True}, "arrival_rate must be a positive"),
    ({"arrivals": {"process": "geometric"}}, r"arrivals\.process"),
    ({"arrivals": {"calibrator": "guess"}}, r"arrivals\.calibrator"),
    ({"arrivals": {"ties": "loose"}}, r"arrivals\.ties"),
    ({"arrival_rate": 10, "arrivals": {"rate": "counted"}}, "given twice"),
    ({"parent": {"kind": "user"}}, "needs parent.user"),
    ({"parent": {"kind": "none", "below_threshold": "scale"}}, "applies only with a parent"),
    ({"parent": {"kind": "catalog-poisson-gpd", "user": {"form": "annual", "family": "Gumbel", "parameters": [1, 2]}}}, "parent.user is set"),
    ({"parent": {"kind": "user", "user": {"form": "annual", "family": "Gumbel", "parameters": [1]}}}, "2 parameters"),
    ({"parent": {"kind": "user", "user": {"form": "annual", "family": "Weibull3", "parameters": [1]}}}, r"parent\.user\.family"),
    ({"parent": {"kind": "user", "user": {"form": "pot-gpd", "threshold": 1, "scale": 0.5, "shape": 0.1}}}, r"parent\.user\.rate"),
    ({"parent": {"kind": "user", "user": {"form": "pot-gpd", "threshold": 1, "scale": -0.5, "shape": 0.1, "rate": 4}}}, r"parent\.user\.scale"),
    ({"parent": {"kind": "user", "user": {"form": "pot-gpd", "family": "Gumbel", "threshold": 1, "scale": 0.5, "shape": 0.1, "rate": 4}}}, "family"),
    ({"parent": {"kind": "regional"}}, "needs domain.method grow"),
    ({"domain": {"method": "grow", "experimental": True}, "parent": {"kind": "regional", "regional_family": "Gumbel"}}, r"parent\.regional_family"),
    ({"domain": {"method": "grow", "experimental": True}, "parent": {"kind": "regional", "regional_simulation": "copula"}}, r"parent\.regional_simulation"),
    ({"domain": {"method": "grow", "experimental": True}, "parent": {"kind": "regional", "regional_family": "PE3", "regional_simulation": "independent"}},
     "only the Z test reads it"),
    ({"parent": {"kind": "user", "user": {"form": "annual", "family": "Gumbel", "parameters": [1, 2]}, "regional_family": "PE3"}},
     "only parent.kind regional reads it"),
    ({"storm_sampling": {"law": "uniform"}}, r"storm_sampling\.law"),
    ({"storm_sampling": {"harmonics": 0}}, "harmonics"),
    ({"storm_sampling": {"target_depth_in": 0}}, "target_depth_in"),
    ({"temperature": {"mode": "none"}}, "temperature.pet none"),
    ({"temperature": {"mode": "observed"}}, r"temperature\.mode"),
    ({"temperature": {"pet": "none", "hamon_coefficient": 0.006}}, "applies only to Hamon"),
    ({"temperature": {"hamon_coefficient": 0}}, "hamon_coefficient"),
    ({"temperature": "observed"}, r"temperature\.mode"),
    ({"initial_conditions": {"mode": "fixed"}}, "needs initial_conditions.state"),
    ({"initial_conditions": {"mode": "fixed", "state": "s", "window": "season"}}, "no window or pool"),
    ({"initial_conditions": {"state": "s"}}, "state is set"),
    ({"initial_conditions": {"mode": "per-event", "window": "date"}}, "half_width_days"),
    ({"initial_conditions": {"half_width_days": 5}}, "only to the date window"),
    ({"initial_conditions": {"state_pool": {"pool": "gated", "floor_in": 1}}}, "does not read it"),
    ({"state_pool": "wettest"}, r"state_pool\.pool"),
    ({"arrival": "coupled", "initial_conditions": "per-event"}, "Coupled, block and whole arrivals"),
    ({"arrivals": {"process": "whole"}, "initial_conditions": {"mode": "fixed", "state": "s"}}, "need initial_conditions.mode per-year"),
    ({"sampling": {"design": "random"}}, r"sampling\.design"),
    ({"sampling": {"strata": 4}}, "stratified design"),
    ({"sampling": {"design": "stratified", "shallow_tail_mass": 0.6, "deep_tail_mass": 0.5}}, "sum must be below 1"),
    ({"sampling": {"design": "importance", "proposal_bands": [4.0, 2.0]}}, "must rise"),
    ({"sampling": {"magnitude_strata": 3}}, "importance design"),
    ({"sampling": {"design": "importance"}, "arrivals": {"process": "binomial"}}, "under Poisson arrivals"),
    ({"sampling": {"realizations": 10}}, "one realization"),
    ({"sampling": {"uncertainty_mode": "predictive"}}, "at least 2"),
    ({"sampling": {"count": 0}}, r"sampling\.count"),
    ({"sampling": {"rainfall": {"years": 0}}}, r"sampling\.rainfall\.years"),
    ({"sampling": {"rainfall": {"seed": -1}}}, r"sampling\.rainfall\.seed"),
    ({"sampling": {"rainfall": {"draws": 5}}}, r"Unknown keys in sampling\.rainfall"),
    ({"catalog": {"per_year": 10}}, "set catalog.selection"),
    ({"catalog": {"selection": "groups"}}, "needs catalog.per_year"),
    ({"catalog": {"selection": "pot"}}, "needs catalog.threshold_in"),
    ({"catalog": {"selection": "top", "per_year": 10, "threshold_in": 1}}, "no threshold"),
    ({"catalog": {"selection": "random", "per_year": 10}}, r"catalog\.selection"),
    ({"uncertainty": {"method": "delta"}}, r"uncertainty\.method"),
    ({"erl": -3.0}, "erl"),
    ({"erl": "estimated"}, "erl"),
    ({"domain": {"method": "box"}}, r"domain\.method"),
    ({"domain": {"method": "user", "grow": {}}}, "domain.grow is set"),
    ({"domain": {"method": "grow", "experimental": True, "slam": {}}}, "domain.slam is set"),
    ({"domain": {"method": "slam"}}, "target_area_ratio"),
    ({"domain": {"method": "slam", "slam": {"mode": "SIG"}}}, "significance"),
    ({"domain": {"method": "slam", "slam": {"mode": "none", "target_area_ratio": 10}}}, r"domain\.slam\.mode"),
    ({"domain": {"method": "slam", "slam": {"target_area_ratio": 1}}}, "ratio above 1"),
    ({"domain": {"method": "slam", "slam": {"target_area_ratio": 10, "composite": "max"}}}, "composite"),
    ({"domain": {"method": "slam", "slam": {"target_area_ratio": 10, "statistics": ["l-cv", "l-cv"]}}}, "statistics"),
    ({"domain": {"method": "slam", "slam": {"target_area_ratio": 10, "season_start": "0230"}}}, "season_start"),
    ({"domain": {"method": "slam", "slam": {"target_area_ratio": 10, "season_start": "0601", "season_end": "0301"}}}, "precedes"),
    ({"domain": {"method": "slam", "slam": {"target_area_ratio": 10, "trials": 0}}}, "trials"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"barriers": [{"layer": "a.shp", "field": "huc4", "codes": [], "kind": "hard"}]}}}, "at least one unit"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"barriers": [{"layer": "a.shp", "codes": ["1"], "kind": "hard"}]}}}, r"needs domain\.grow\.barriers\.field"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"barriers": [{"layer": "a.shp", "field": "f", "codes": ["1"]}]}}}, r"needs domain\.grow\.barriers\.kind"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"barriers": [{"layer": "a.shp", "field": "f", "codes": ["1"], "kind": "firm"}]}}}, "must be hard"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"barriers": {"layer": "a.shp", "field": "f", "codes": ["1"], "kind": "hard"}}}}, "must be a list"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"barriers": [{"layer": "a.shp", "field": "f", "codes": ["1"], "kind": "hard", "excluded_codes": ["2"]}]}}},
     "leaving its code out of codes"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"barriers": [{"layer": "a.shp", "field": "f", "codes": ["1"], "kind": "soft", "buffer": 4.0}]}}},
     "the buffer is always"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"share": 0.6}}}, r"domain\.grow\.share"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"normalized": "yes"}}}, r"domain\.grow\.normalized"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"ratio_cap": 1.0}}}, r"domain\.grow\.ratio_cap"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"tolerance_season": 0}}}, r"domain\.grow\.tolerance_season"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"tolerance_width": 1.0}}}, r"domain\.grow\.tolerance_width"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"h_accept": 2.0, "h_envelope": 1.0}}}, r"domain\.grow\.h_envelope"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"subsample": 1.0}}}, r"domain\.grow\.subsample"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"rungs": 0}}}, r"domain\.grow\.rungs"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"lattice_km": 3}}}, r"domain\.grow\.lattice_km"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"gates": {"h1": 2}}}}, "retired"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"indicators": []}}}, "retired"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"lattice": {"rule": "cells", "value": 9}}}}, "retired"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"storms_a_year": 5}}}, "retired"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"barrier": {"layer": "a.shp", "field": "f", "codes": ["1"]}}}}, r"domain\.grow\.barrier: retired, state domain\.grow\.barriers"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"tau": 0.05}}}, r"domain\.grow\.tau: retired.*h_accept"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"alpha": 0.1, "crossing_level": 0.05}}}, r"domain\.grow\.alpha: retired.*domain\.grow\.crossing_level: retired"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"null_worlds": 100}}}, r"domain\.grow\.null_worlds: retired.*homogeneity_simulations"),
    ({"domain": {"method": "grow", "experimental": True, "grow": {"envelope_resamples": 10}}}, r"domain\.grow\.envelope_resamples: retired.*h_envelope"),
])
def test_a_value_or_combination_that_cannot_run_is_refused_by_its_key(document, message):
    with pytest.raises(ValueError, match=message):
        SstOptions.from_dict(document)


def test_a_grown_domain_needs_the_experimental_opt_in():
    # Act
    opted = SstOptions.from_dict({"domain": {"method": "grow", "experimental": True}})
    rows = {row.key: row.value for row in opted.describe()}

    # Assert
    with pytest.raises(ValueError, match=r"grow domain method is experimental.*domain: \{method: grow, experimental: true\}"):
        SstOptions.from_dict({"domain": {"method": "grow"}})
    with pytest.raises(ValueError, match=r"domain\.experimental applies only to an experimental domain method \(grow\)"):
        SstOptions.from_dict({"domain": {"method": "user", "experimental": True}})
    with pytest.raises(TypeError, match=r"domain\.experimental must be true or false"):
        SstOptions.from_dict({"domain": {"method": "grow", "experimental": "yes"}})
    assert opted.domain.experimental is True and opted.to_dict()["domain"]["experimental"] is True
    assert rows["domain.experimental"] == "Opted in"
    assert SstOptions.from_dict({"domain": {"method": "user", "experimental": False}}).domain.experimental is None
    assert "domain.experimental" not in {row.key for row in SstOptions().describe()}


def test_a_grown_domain_takes_the_rebuilt_defaults():
    # Act
    grow = SstOptions.from_dict({"domain": {"method": "grow", "experimental": True}}).domain.grow

    # Assert
    assert grow == GrowSettings() and grow.barriers == () and grow.barrier is None
    assert (grow.share, grow.normalized, grow.ratio_cap, grow.h_accept, grow.h_envelope) == (0.10, True, 1.25, 1.0, 2.0)
    assert (grow.tolerance_season, grow.tolerance_width, grow.tolerance_day_share, grow.tolerance_level) == (0.10, 1.25, 0.10, 1.10)
    assert (grow.homogeneity_sites, grow.homogeneity_simulations, grow.sampling_resamples, grow.subsample) == (100, 500, 100, 0.8)
    assert (grow.rate, grow.lattice_km, grow.seed) == (10.0, 8.0, 0)


def test_a_removed_ratio_cap_and_raw_depths_survive_a_round_trip():
    # Arrange
    document = {"domain": {"method": "grow", "experimental": True, "grow": {"ratio_cap": None, "normalized": False,
                                                      "barriers": [{"layer": "a.shp", "field": "f", "codes": [7], "kind": "soft"}]}}}

    # Act
    options = SstOptions.from_dict(document)
    again = SstOptions.from_dict(options.to_dict())

    # Assert: null means no cap, and is written back; a code is kept as text
    block = options.to_dict()["domain"]["grow"]
    assert options.domain.grow.ratio_cap is None and block["ratio_cap"] is None and block["normalized"] is False
    assert block["barriers"] == [{"layer": "a.shp", "field": "f", "codes": ["7"], "kind": "soft", "union_basin": False}]
    assert again == options and again.domain.grow.to_build_settings().ratio_cap is None
    rows = {row.key: row.value for row in options.describe()}
    assert rows["domain.grow.normalized"] == "raw depths, the mean annual maximum within 10 %"


def test_rainfall_sampling_refuses_a_record_length_estimator():
    # Arrange
    document = {"years": 500, "erl_seed": 5, "erl_splits": 10}

    # Act / Assert: the measure's seed and draws belong to the study file's erl_measure block, so they are refused here by name
    with pytest.raises(ValueError, match=r"\['erl_seed', 'erl_splits'\].*erl_measure"):
        RainfallSampling.from_dict(document)


def test_grow_settings_map_onto_the_build_settings_field_by_field():
    # Arrange
    from dataclasses import asdict

    grow = GrowSettings(share=0.2, normalized=False, ratio_cap=1.4, tolerance_season=0.2, tolerance_width=1.5, tolerance_day_share=0.15,
                        tolerance_level=1.2, soft_penalty=2.0, smoothing_areas=3.0, rungs=8, refinements=2, h_accept=0.5, h_envelope=1.5,
                        homogeneity_sites=12, homogeneity_simulations=100, sampling_resamples=7, subsample=0.7, rate=20.0, lattice_km=16.0, seed=9)

    # Act
    settings = grow.to_build_settings(sectors=4, walls=False)

    # Assert: every build field is set, each from its option or the extra
    assert asdict(settings) == {"share": 0.2, "normalized": False, "ratio_cap": 1.4, "tolerance_season": 0.2, "tolerance_width": 1.5,
                                "tolerance_day_share": 0.15, "tolerance_level": 1.2, "tolerance_elevation_m": 500.0, "soft_penalty": 2.0,
                                "smoothing_areas": 3.0, "rungs": 8, "refinements": 2, "h_accept": 0.5, "h_envelope": 1.5, "homogeneity_sites": 12,
                                "homogeneity_simulations": 100, "sampling_resamples": 7, "subsample": 0.7, "lattice_km": 16.0, "sectors": 4,
                                "walls": False, "similarity": True, "master_seed": 9}
    with pytest.raises(ValueError, match="set by domain.grow"):
        grow.to_build_settings(h_accept=0.1)
    with pytest.raises(ValueError, match="set by domain.grow"):
        grow.to_build_settings(homogeneity_sites=50)
    with pytest.raises(ValueError, match="not build settings"):
        grow.to_build_settings(rate=10.0)


def test_a_grown_domain_is_tested_on_a_hundred_sites_and_500_simulations_by_default():
    # Act
    default = GrowSettings().to_build_settings()

    # Assert
    assert (default.homogeneity_sites, default.homogeneity_simulations, default.h_accept, default.h_envelope) == (100, 500, 1.0, 2.0)
    with pytest.raises(ValueError, match=r"domain\.grow\.homogeneity_sites"):
        GrowSettings(homogeneity_sites=1)
    with pytest.raises(ValueError, match=r"domain\.grow\.homogeneity_simulations"):
        GrowSettings(homogeneity_simulations=10)


def test_the_regional_family_reads_gev_as_the_default_and_keeps_auto_and_an_override():
    # Act
    gev = SstOptions.from_dict({"domain": {"method": "grow", "experimental": True}, "parent": {"kind": "regional", "regional_family": "GEV"}})
    plain = SstOptions.from_dict({"domain": {"method": "grow", "experimental": True}, "parent": {"kind": "regional"}})
    auto = SstOptions.from_dict({"domain": {"method": "grow", "experimental": True}, "parent": {"kind": "regional", "regional_family": "auto"}})
    override = SstOptions.from_dict({"domain": {"method": "grow", "experimental": True},
                                     "parent": {"kind": "regional", "regional_family": "KappaFour"}})
    independent = SstOptions.from_dict({"domain": {"method": "grow", "experimental": True},
                                        "parent": {"kind": "regional", "regional_simulation": "independent"}})

    # Assert
    assert gev == plain and gev.parent.regional_family is None and "regional_family" not in gev.parent.to_dict()
    assert auto.parent.regional_family == "auto" and SstOptions.from_dict(auto.to_dict()) == auto
    assert override.parent.regional_family == "KappaFour"
    assert SstOptions.from_dict(override.to_dict()) == override
    rows = {row.key: row for row in override.describe()}
    assert rows["parent.regional_family"].value == "KappaFour, stated" and not rows["parent.regional_family"].default
    rows = {row.key: row for row in auto.describe()}
    assert rows["parent.regional_family"].value.startswith("Hosking-Wallis Z") and not rows["parent.regional_family"].default
    rows = {row.key: row for row in plain.describe()}
    assert rows["parent.regional_family"].default and rows["parent.regional_family"].value.startswith("GEV")
    assert rows["parent.regional_simulation"].default and rows["parent.regional_simulation"].value == "Correlated sites"
    rows = {row.key: row for row in independent.describe()}
    assert not rows["parent.regional_simulation"].default


def test_the_parametric_design_reads_its_layout_with_defaults_left_out_of_the_record():
    # Arrange
    parent = {"kind": "catalog-pooled-gpd", "threshold": 1.0}

    # Act
    annual = SstOptions.from_dict({"parent": parent, "sampling": {"design": "parametric", "scope": "annual"}})
    plain = SstOptions.from_dict({"parent": parent, "sampling": {"design": "parametric"}})
    poisson = SstOptions.from_dict({"parent": {**parent, "season": "seasonal"},
                                    "sampling": {"design": "parametric", "scope": "poisson", "count": 50000}})

    # Assert: the defaults read as None, so the records of earlier studies keep their form
    assert annual == plain and plain.sampling.scope is None and plain.sampling.bins is None
    assert "scope" not in plain.sampling.to_dict() and "bins" not in plain.sampling.to_dict()
    assert plain.parent.season is None and "season" not in plain.parent.to_dict()
    assert poisson.sampling.scope == "poisson" and poisson.parent.season == "seasonal"
    assert SstOptions.from_dict(poisson.to_dict()) == poisson
    default = SstOptions().to_dict()
    assert all(key not in default["sampling"] for key in ("scope", "bins"))
    assert "season" not in default["parent"]
    rows = {row.key: row for row in plain.describe()}
    assert rows["sampling.scope"].default and rows["sampling.scope"].value == "Annual strata, 20 bins"
    assert rows["parent.season"].default and rows["parent.kind"].value.startswith("Catalog-derived (pooled")
    rows = {row.key: row for row in poisson.describe()}
    assert not rows["sampling.scope"].default and rows["parent.season"].value == "Two-season Coles point process"


@pytest.mark.parametrize(("document", "message"), [
    ({"sampling": {"design": "parametric"}}, "set parent.kind"),
    ({"parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}, "sampling": {"scope": "poisson"}}, "parametric design"),
    ({"parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}, "sampling": {"design": "parametric", "scope": "weekly"}},
     r"sampling\.scope"),
    ({"parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0},
      "sampling": {"design": "parametric", "scope": "poisson", "bins": 10}}, "annual scope"),
    ({"parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}, "sampling": {"design": "parametric", "count": 10001}},
     "whole number of years"),
    ({"parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}, "sampling": {"design": "parametric", "unit": "events"}},
     "synthetic years"),
    ({"parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0, "below_threshold": "scale"},
      "sampling": {"design": "parametric", "scope": "poisson"}}, "Poisson years take"),
    ({"parent": {"kind": "catalog-pooled-gpd", "season": "monthly"}}, r"parent\.season"),
    ({"parent": {"kind": "catalog-poisson-gpd", "season": "seasonal"}}, "only parent.kind catalog-pooled-gpd"),
    ({"parent": {"kind": "catalog-pooled-gpd", "experimental": True}}, "only parent.kind catalog-poisson-gpd"),
    # The storm-mark parent's rate counts storms (N_u / Y), not the pooled pair exceedances the pattern sampler draws at.
    ({"parent": {"kind": "catalog-poisson-gpd", "threshold": 1.0, "experimental": True}, "sampling": {"design": "parametric"}},
     "catalog-pooled-gpd"),
])
def test_the_parametric_settings_refuse_what_cannot_run(document, message):
    with pytest.raises(ValueError, match=message):
        SstOptions.from_dict(document)


def test_the_parametric_design_reads_its_pattern_pairing_with_the_default_left_out_of_the_record():
    # Arrange
    parent = {"kind": "catalog-pooled-gpd", "threshold": 1.0}

    # Act
    plain = SstOptions.from_dict({"parent": parent, "sampling": {"design": "parametric"}})
    knn = SstOptions.from_dict({"parent": parent, "sampling": {"design": "parametric", "pattern_pairing": "knn",
                                                               "pattern_neighbours": 20}})
    banded = SstOptions.from_dict({"parent": parent, "sampling": {"design": "parametric",
                                                                  "pattern_pairing": "rank-band"}})

    # Assert: knn, the default, reads as None; the settings round-trip and are described
    assert plain.sampling.pattern_pairing is None and "pattern_pairing" not in plain.sampling.to_dict()
    assert knn.sampling.pattern_pairing is None and knn.sampling.pattern_neighbours == 20
    assert banded.sampling.pattern_pairing == "rank-band"
    assert SstOptions.from_dict(banded.to_dict()) == banded and SstOptions.from_dict(knn.to_dict()) == knn
    rows = {row.key: row for row in plain.describe()}
    assert rows["sampling.pattern_pairing"].default
    assert rows["sampling.pattern_pairing"].value == "Nearest storms in severity, 50 storms"
    rows = {row.key: row for row in banded.describe()}
    assert not rows["sampling.pattern_pairing"].default and rows["sampling.pattern_pairing"].value == "Alignment bands"


@pytest.mark.parametrize(("sampling", "message"), [
    ({"pattern_pairing": "knn"}, "parametric design"),
    ({"design": "parametric", "pattern_pairing": "nearest"}, r"sampling\.pattern_pairing"),
    ({"design": "parametric", "pattern_neighbours": 0}, r"sampling\.pattern_neighbours"),
    ({"design": "parametric", "pattern_pairing": "rank-band", "pattern_neighbours": 10}, "kNN pattern pairing"),
])
def test_the_pattern_pairing_settings_refuse_what_cannot_run(sampling, message):
    with pytest.raises(ValueError, match=message):
        SstOptions.from_dict({"parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}, "sampling": sampling})


# -- the resamplers' law policies ---------------------------------------------------------------------------------

def test_the_resampler_policies_default_to_refit_and_stay_out_of_the_mapping() -> None:
    from stochastics.recipe.options import UncertaintySettings

    settings = UncertaintySettings(method="bootstrap")
    assert settings.count_law_policy == "refit" and settings.selection_weights_policy == "refit"
    assert "count_law" not in settings.to_dict() and "selection_weights" not in settings.to_dict()
    assert UncertaintySettings().to_dict() == {"method": "storm-rate", "erl": "computed"}


def test_the_resampler_policies_are_read_and_recorded() -> None:
    from stochastics.recipe.options import UncertaintySettings

    settings = UncertaintySettings.from_dict({"method": "bootstrap", "count_law": "fixed-shape",
                                              "selection_weights": "fixed"})
    assert settings.count_law_policy == "fixed-shape" and settings.selection_weights_policy == "fixed"
    assert settings.to_dict()["count_law"] == "fixed-shape" and settings.to_dict()["selection_weights"] == "fixed"
    rows = {row.key: row.value for row in SstOptions(uncertainty=settings).describe()}
    assert "uncertainty.count_law" in rows and "uncertainty.selection_weights" in rows


def test_an_unknown_policy_or_a_policy_beside_order_statistics_is_refused() -> None:
    from stochastics.recipe.options import UncertaintySettings

    with pytest.raises(ValueError, match="count_law"):
        UncertaintySettings(method="bootstrap", count_law="other")
    with pytest.raises(ValueError, match="selection_weights"):
        UncertaintySettings(method="bootstrap", selection_weights="other")
    with pytest.raises(ValueError, match="order-statistics"):
        UncertaintySettings(count_law="refit")


# -- the SST intervals ---------------------------------------------------------------------------------------------

def test_the_default_interval_is_the_storm_count_rate_interval() -> None:
    from stochastics.recipe.options import UncertaintySettings

    settings = UncertaintySettings()
    assert settings.method == "storm-rate" and settings.interval == "storm-rate"
    assert settings.to_dict() == {"method": "storm-rate", "erl": "computed"}
    assert settings.erl_value_policy == "h-zero" and settings.rate_c_policy == "computed"
    assert settings.overlap_policy is True and settings.overlap_tail_policy == "hold" and settings.level_value == 0.90


@pytest.mark.parametrize("given", ["annual-beta", "order-statistics", "order statistics"])
def test_the_annual_beta_reads_under_its_name_and_its_aliases_and_keeps_the_spelling(given) -> None:
    from stochastics.recipe.options import UncertaintySettings

    settings = UncertaintySettings(method=given)
    assert settings.interval == "annual-beta"
    assert settings.to_dict()["method"] == ("order-statistics" if given == "order statistics" else given)


def test_the_option_descriptions_label_the_annual_beta_not_qualified() -> None:
    # The annual Beta stays an option, labelled not qualified from the coverage cards.
    import inspect

    from stochastics.recipe.options import ParentSettings, UncertaintySettings

    for settings in (UncertaintySettings, ParentSettings):
        text = " ".join(inspect.getdoc(settings).split())
        assert "``annual-beta``, not qualified (over-covers)" in text
        assert "coverage cards" in text


def test_the_new_interval_keys_stay_out_of_the_mapping_until_stated() -> None:
    from stochastics.recipe.options import UncertaintySettings

    stated = UncertaintySettings.from_dict({"method": "storm-rate", "erl_value": "with-h", "rate_c": 1.2, "overlap": False,
                                            "overlap_tail": "read", "level": 0.8, "response_erl_factor": 0.5})
    assert stated.to_dict() == {"method": "storm-rate", "erl": "computed", "erl_value": "with-h", "rate_c": 1.2, "overlap": False,
                                "overlap_tail": "read", "level": 0.8, "response_erl_factor": 0.5}
    assert stated.rate_c_policy == 1.2 and stated.overlap_policy is False and stated.level_value == 0.8


@pytest.mark.parametrize(("document", "match"), [
    ({"method": "annual-beta", "rate_c": 1.1}, "rate_c"),
    ({"method": "bootstrap", "overlap": True}, "overlap"),
    ({"method": "annual-beta", "overlap_tail": "read"}, "overlap_tail"),
    ({"erl": 80, "erl_value": "with-h"}, "erl_value"),
    ({"erl_value": "half"}, "erl_value"),
    ({"rate_c": 0.0}, "rate_c"),
    ({"rate_c": "guess"}, "rate_c"),
    ({"overlap": "yes"}, "overlap"),
    ({"level": 1.0}, "level"),
    ({"level": 0.0}, "level"),
    ({"response_erl_factor": 0.0}, "response_erl_factor"),
    ({"response_erl_factor": 1.5}, "response_erl_factor"),
    ({"method": "storm-rate", "count_law": "refit"}, "count_law"),
])
def test_an_interval_key_outside_its_method_or_range_is_refused(document, match) -> None:
    from stochastics.recipe.options import UncertaintySettings

    with pytest.raises((ValueError, TypeError), match=match):
        UncertaintySettings.from_dict(document)


def test_the_parent_band_defaults_by_parent_kind_and_is_recorded_when_stated() -> None:
    from stochastics.recipe.options import ParentSettings

    assert ParentSettings(kind="catalog-pooled-gpd", threshold=1.0).band_policy == "refit"
    assert ParentSettings(kind="none").band_policy is None
    stated = ParentSettings(kind="catalog-pooled-gpd", threshold=1.0, band="annual-beta")
    assert stated.band_policy == "annual-beta" and stated.to_dict()["band"] == "annual-beta"
    assert "band" not in ParentSettings(kind="catalog-pooled-gpd", threshold=1.0).to_dict()
    with pytest.raises(ValueError, match="parent.band"):
        ParentSettings(kind="catalog-pooled-gpd", threshold=1.0, band="other")
    with pytest.raises(ValueError, match="parent.band refit"):
        ParentSettings(kind="regional", band="refit")
    with pytest.raises(ValueError, match="parent.band"):
        ParentSettings(kind="none", band="refit")


def test_the_consumer_estimator_keys_point_to_the_studys_measure() -> None:
    from stochastics.recipe.options import RainfallSampling

    with pytest.raises(ValueError, match="erl_measure"):
        RainfallSampling.from_dict({"erl_seed": 1})


def test_the_lapse_rate_is_off_by_default_and_leaves_the_records_of_a_default_recipe_alone():
    # Act
    options = SstOptions()

    # Assert: no lapse rate, nothing new in the mapping or among the settings beyond the flat keys, and no describe row.
    assert options.temperature.lapse_rate == "none" and options.temperature.elevation is None
    assert options.temperature.elevation_source is None
    assert options.to_dict()["temperature"] == {"mode": "co-transposed", "pet": "hamon", "hamon_coefficient": STUDY_HAMON_COEFFICIENT}
    assert options.changes_beyond_flat() == {}
    assert not any(row.key.startswith("temperature.lapse") or row.key == "temperature.elevation" for row in options.describe())


@pytest.mark.parametrize(("temperature", "rate", "source"), [
    ({"lapse_rate": 0.0065}, 0.0065, "prism"),
    ({"lapse_rate": "monthly-estimated"}, "monthly-estimated", "prism"),
    ({"lapse_rate": "monthly-estimated", "elevation": "dem"}, "monthly-estimated", "dem"),
    ({"lapse_rate": 0.005, "elevation": "prism", "pet": "none"}, 0.005, "prism"),
])
def test_a_lapse_rate_reads_back_and_names_its_elevation(temperature, rate, source):
    # Act
    options = SstOptions.from_dict({"temperature": temperature})
    again = SstOptions.from_dict(json.loads(json.dumps(options.to_dict())))
    rows = {row.key: row for row in options.describe()}

    # Assert
    assert options.temperature.lapse_rate == rate and options.temperature.elevation_source == source
    assert again == options
    assert options.changes_beyond_flat()["temperature"]["lapse_rate"] == rate
    assert not rows["temperature.lapse_rate"].default and rows["temperature.lapse_rate"].path == "both"
    assert rows["temperature.elevation"].path == "both"


@pytest.mark.parametrize(("temperature", "message"), [
    ({"lapse_rate": 0}, r"temperature\.lapse_rate"),
    ({"lapse_rate": -0.0065}, r"temperature\.lapse_rate"),
    ({"lapse_rate": 6.5}, r"temperature\.lapse_rate.*K/m"),
    ({"lapse_rate": True}, r"temperature\.lapse_rate"),
    ({"lapse_rate": "standard"}, r"temperature\.lapse_rate"),
    ({"lapse_rate": 0.0065, "elevation": "srtm"}, r"temperature\.elevation"),
    ({"elevation": "prism"}, r"temperature\.elevation applies only"),
    ({"mode": "none", "pet": "none", "lapse_rate": 0.0065}, r"temperature\.lapse_rate.*temperature\.mode none"),
])
def test_a_lapse_rate_that_cannot_run_is_refused_by_its_key(temperature, message):
    with pytest.raises(ValueError, match=message):
        SstOptions.from_dict({"temperature": temperature})
