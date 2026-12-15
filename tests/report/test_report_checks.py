"""The grading of the report templates: limits, the settings file, the banner."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from stochastics.study.report import checks as K
from stochastics.study.report import nonparametric_sst_rules as F
from stochastics.study.report import page as P


def check(status: str, section: str = "rainfall", title: str = "A check") -> K.Check:
    return K.Check("key", section, title, status, "1.0", "warn over 1, fail over 2", "It means this.", "Do that." if status in (K.WARN, K.FAIL) else "")


@pytest.mark.parametrize("statuses, state, headline", [
    ([K.PASS, K.PASS], "green", "Ready for production"),
    ([K.PASS, K.WARN], "amber", "Ready with review"),
    ([K.PASS, K.FAIL], "red", "Not ready for production"),
    ([K.PASS, K.NOT_AVAILABLE], "amber", "Not fully assessed"),
    ([K.NOT_AVAILABLE, K.NOT_AVAILABLE], "amber", "Not fully assessed"),
    ([K.PASS, K.WARN, K.NOT_AVAILABLE], "amber", "Not fully assessed"),
    ([K.PASS, K.FAIL, K.NOT_AVAILABLE], "red", "Not ready for production"),
    ([], "amber", "Not fully assessed"),
])
def test_the_banner_is_green_only_when_every_check_passed_and_none_is_missing(statuses, state, headline):
    # Act
    found = K.verdict([check(s) for s in statuses])

    # Assert
    assert found[:2] == (state, headline)


def test_the_not_fully_assessed_banner_names_the_count():
    # Arrange
    checks = [check(K.PASS), check(K.NOT_AVAILABLE), check(K.NOT_AVAILABLE), check(K.WARN)]

    # Act
    detail = K.verdict(checks)[2]

    # Assert
    assert "2 of 4 checks could not be made" in detail
    assert "1 warning" in detail


def test_a_run_with_no_metrics_is_not_cleared():
    pytest.importorskip("stochastics")
    # Act
    checks = F.evaluate({}, F.SstRecipe())

    # Assert
    assert K.summary(checks)[K.PASS] == 0
    assert K.verdict(checks)[0] == "amber"


def test_a_summary_counts_every_status():
    # Act
    counts = K.summary([check(K.PASS), check(K.PASS), check(K.WARN), check(K.NOT_AVAILABLE)])

    # Assert
    assert counts == {K.FAIL: 0, K.WARN: 1, K.PASS: 2, K.NOT_AVAILABLE: 1}


@dataclass(frozen=True)
class Limits:
    high: tuple[float, float] = (1.0, 2.0)


@pytest.mark.parametrize("value, low_is_bad, expected", [
    (0.5, False, K.PASS), (1.5, False, K.WARN), (2.5, False, K.FAIL), (0.5, True, K.FAIL), (1.5, True, K.WARN), (2.5, True, K.PASS),
    (float("nan"), False, K.NOT_AVAILABLE), (None, False, K.NOT_AVAILABLE),
])
def test_a_value_grades_against_its_limits(value, low_is_bad, expected):
    # Act / Assert
    limits = (2.0, 1.0) if low_is_bad else (1.0, 2.0)
    assert K.grade(value, limits, low_is_bad) == expected


@pytest.mark.parametrize("text, message", [
    ('{"high": 3}', "pair"),
    ('{"high": [1]}', "pair"),
    ('{"high": ["a", 2]}', "two numbers"),
    ('{"low": [1, 2]}', "low"),
])
def test_a_settings_file_with_a_bad_threshold_is_refused_by_name(tmp_path, text, message):
    # Arrange
    path = tmp_path / "limits.json"
    path.write_text(text, "utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        K.load_settings(Limits, path)


def test_no_settings_file_gives_the_defaults():
    # Act / Assert
    assert K.load_settings(Limits, None) == Limits()


def test_inverted_limits_are_refused_when_graded():
    # Arrange
    rule = K.Rule("key", "rainfall", "A check", "high", "{:.1f}", "It means this.", lambda r: "Do that.")

    # Act / Assert
    with pytest.raises(ValueError, match="inverted"):
        K.evaluate([rule], {"high": 1.5}, None, Limits((2.0, 1.0)))


def test_an_optional_rule_without_its_metric_is_left_out():
    # Arrange
    rule = K.Rule("key", "rainfall", "A check", "high", "{:.1f}", "It means this.", lambda r: "Do that.")

    # Act
    left_out = K.evaluate([rule], {}, None, Limits(), ("key",))
    kept = K.evaluate([rule], {}, None, Limits())

    # Assert
    assert left_out == []
    assert kept[0].status == K.NOT_AVAILABLE


def test_flags_show_each_flagged_check_with_its_fix_and_name_the_rest():
    # Arrange
    checks = [check(K.FAIL, title="Broken"), check(K.WARN, title="Odd"), check(K.PASS, title="Fine"), check(K.NOT_AVAILABLE, title="Unknown"), check(K.FAIL, "other", "Elsewhere")]

    # Act
    html = P.flags(checks, "rainfall", fix_label="What to do:")

    # Assert
    assert html.index("Fail: Broken") < html.index("Warning: Odd")
    assert "<b>What to do:</b> Do that." in html
    assert "Passed: Fine." in html and "Not checked: Unknown (the run wrote no table for it)." in html
    assert "Elsewhere" not in html


def test_a_percent_chip_follows_the_limits_it_is_given():
    # Act / Assert
    assert 'class="chip good"' in P.chip(4.9)
    assert 'class="chip warn"' in P.chip(-9.0)
    assert 'class="chip bad"' in P.chip(25.0)
    assert 'class="chip none"' in P.chip(float("nan"))
    assert 'class="chip good"' in P.chip(9.0, limits=(10.0, 20.0))


def test_a_document_is_complete_and_takes_the_host_head_from_the_caller():
    # Act
    page = P.document("A & B", "body{}", "<p>Hello</p>", script="<script></script>", head='<meta name="host" content="x">')
    plain = P.document("A", "", "<p>Hello</p>")

    # Assert
    assert page.startswith("<!doctype html>")
    assert "<title>A &amp; B</title>" in page and '<meta name="host" content="x">' in page
    assert page.index("</main>") < page.index("<script>") < page.index("</body>")
    assert "<script" not in plain


def test_the_settings_table_holds_its_rows():
    # Act
    table = P.settings_table("User defined", [("Rate", "<b>3</b>")])

    # Assert
    assert '<th colspan="2">User defined</th>' in table and '<th>Rate</th><td><b>3</b></td>' in table
    assert '<table class="anchors setup">' in table


def test_the_scorecard_lists_the_worst_first_with_the_fix_or_the_limit():
    # Act
    card = P.scorecard([check(K.PASS, title="Fine"), check(K.FAIL, title="Broken")])

    # Assert
    assert card.index("Broken") < card.index("Fine")
    assert "Do that." in card and "warn over 1, fail over 2" in card


def test_the_template_settings_hold_the_chip_limits_and_refuse_an_unknown_name(tmp_path):
    # Arrange
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps({"percent_chip": [2, 4]}), "utf-8")
    bad.write_text(json.dumps({"percent_chips": [2, 4]}), "utf-8")

    # Act
    settings = F.CheckSettings.from_file(good)

    # Assert
    assert settings.percent_chip == (2.0, 4.0)
    with pytest.raises(ValueError, match="percent_chips"):
        F.CheckSettings.from_file(bad)


def test_a_failed_banner_names_the_check_to_start_with():
    # Act
    detail = K.verdict([check(K.WARN, title="Odd"), check(K.FAIL, title="Broken"), check(K.FAIL, title="Also broken")])[2]

    # Assert
    assert detail.startswith("2 checks failed, so do not use these results for design yet.") and "Start with “Broken”" in detail


def test_a_flag_whose_meaning_states_the_value_does_not_repeat_it():
    # Arrange
    stated = K.Check("key", "rainfall", "Stated", K.WARN, "×1.20", "warn over 1.1", "The rates differ by a factor of ×1.20.", "Do that.")

    # Act
    html = P.flags([stated, check(K.WARN, title="Plain")], "rainfall")

    # Assert
    assert "<b>Warning: Stated</b>. The rates differ by a factor of ×1.20." in html
    assert "<b>Warning: Plain</b> (1.0). It means this." in html and "<b>Next step:</b> Do that." in html


def test_a_rule_meaning_takes_the_value_it_states():
    # Arrange
    rule = K.Rule("r", "rainfall", "R", "m", "{:.1f} %", "Off by {value}.", lambda recipe: "Do that.")

    @dataclass(frozen=True)
    class Limits:
        m: tuple = (1.0, 2.0)

    # Act
    found = K.evaluate([rule], {"m": 1.5}, None, Limits())[0]

    # Assert
    assert found.meaning == "Off by 1.5 %."
