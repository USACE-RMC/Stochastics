"""``atlas14_curve`` with a selectable estimation: the parametric bootstrap for RRFT's literal Table 9 settings.

The defaults (the linked asymptotic normal with Latin hypercube draws) stay byte for byte what they were; a bootstrap
estimate needs a specified effective record length, because the record-length solve uses the asymptotic sampler.
"""

from __future__ import annotations

import json

import pytest

from frequency.test_dst import BLAKELY, FIXTURES
from stochastics.frequency.enums import FrequencyUncertaintyMethod
from stochastics.frequency.extraction import atlas14_curve, fit_sibling_duration

OFFLINE = {"cache_dir": FIXTURES, "offline": True}


@pytest.fixture(scope="module")
def default_curve():
    return atlas14_curve(BLAKELY, duration_hours=72.0, **OFFLINE)


@pytest.fixture(scope="module")
def table9_curve():
    """RRFT's Table 9: the bootstrap at an ERL of 150 years, 1,000 realizations, seed 12345."""
    return atlas14_curve(BLAKELY, duration_hours=72.0, method="Bootstrap", estimation_method="MethodOfMoments",
                         record_length=150.0, realizations=1000, **OFFLINE)


def test_the_defaults_are_unchanged_and_record_no_estimation_method(default_curve) -> None:
    explicit = atlas14_curve(BLAKELY, duration_hours=72.0, method="LinkedAsymptoticNormal",
                             draw_design="LatinHypercube", **OFFLINE)
    assert json.dumps(explicit.record, sort_keys=True) == json.dumps(default_curve.record, sort_keys=True)
    assert "estimation_method" not in default_curve.record["estimate"]
    assert default_curve.record["estimate"]["method"] == "LinkedAsymptoticNormal"


def test_a_bootstrap_estimate_records_its_method_and_refits(table9_curve) -> None:
    estimate = table9_curve.record["estimate"]
    assert (estimate["method"], estimate["estimation_method"], estimate["realizations"], estimate["seed"]) == (
        "Bootstrap", "MethodOfMoments", 1000, 12345)
    assert table9_curve.record["erl"]["mode"] == "specified" and table9_curve.record["erl"]["years"] == 150.0
    model = table9_curve.curve
    assert model.method == FrequencyUncertaintyMethod.BOOTSTRAP and model.estimation_method == "MethodOfMoments"
    assert model.effective_record_length == 150.0
    rows = model.stored_ensemble.values
    assert 900 <= rows.shape[0] <= 1000  # failed refits are excluded, with a warning
    assert len({tuple(r) for r in rows.tolist()}) == rows.shape[0]  # each a refit of its own resample


def test_another_estimation_method_changes_the_ensemble(table9_curve) -> None:
    linear_moments = atlas14_curve(BLAKELY, duration_hours=72.0, method="Bootstrap", estimation_method="MethodOfLinearMoments",
                        record_length=150.0, realizations=1000, **OFFLINE)
    assert linear_moments.record["estimate"]["estimation_method"] == "MethodOfLinearMoments"
    assert linear_moments.curve.stored_ensemble.values.tolist() != table9_curve.curve.stored_ensemble.values.tolist()


def test_a_sibling_duration_keeps_the_source_estimation(table9_curve) -> None:
    sibling = fit_sibling_duration(table9_curve, 48.0, record_length=150.0, realizations=1000)
    assert sibling.record["estimate"]["method"] == "Bootstrap"
    assert sibling.record["estimate"]["estimation_method"] == "MethodOfMoments"


@pytest.mark.parametrize(("settings", "match"), [
    ({"method": "Bootstrap"}, "record_length"),
    ({"method": "Bootstrap", "record_length": 150.0, "estimation_method": "Guessing"}, "estimation_method"),
    ({"method": "LinkedAsymptoticNormal", "estimation_method": "MethodOfMoments"}, "Bootstrap"),
    ({"method": "Jackknife"}, "method"),
    ({"draw_design": "Sobol"}, "draw_design"),
    ({"method": "Bootstrap", "record_length": 150.0, "draw_design": "SimpleRandom"}, "draw_design"),
])
def test_bad_estimation_settings_are_refused_before_any_fetch(settings, match) -> None:
    def refuse(url: str) -> bytes:
        raise AssertionError("fetched before the arguments were checked")

    with pytest.raises(ValueError, match=match):
        atlas14_curve(BLAKELY, duration_hours=72.0, transport=refuse, cache_dir=None, **settings)
