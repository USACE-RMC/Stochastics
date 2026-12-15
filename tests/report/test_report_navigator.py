"""The scale navigator: two cards at a time from inert templates, a grouped list, and a strip of rated bars."""

from __future__ import annotations

import re

from stochastics.study.report.navigator import NAV_SCRIPT, NAV_STYLE, NavItem, navigator


def items():
    return [NavItem("Gage contributing areas", "gage-a", "Gage A", 3.0, '<article class="card" id="gage-a"><h3>Gage A</h3></article>'),
            NavItem("Gage contributing areas", "gage-b", "Gage B", -12.5, '<article class="card" id="gage-b"><h3>Gage B</h3></article>'),
            NavItem("Sub-basins", "sub-1", "Sub 1", 25.0, '<article class="card" id="sub-1"><h3>Sub 1</h3></article>'),
            NavItem("Sub-basins", "sub-2", "Sub 2", None, '<article class="card" id="sub-2"><h3>Sub 2</h3></article>')]


def test_every_card_is_an_inert_template_in_order_with_its_anchor():
    markup = navigator(items(), label="Gage areas and sub-basins")
    templates = re.findall(r'<template data-navi-card="(\d+)" data-navi-id="([^"]+)">(.*?)</template>', markup)
    assert [(int(i), anchor) for i, anchor, _ in templates] == [(0, "gage-a"), (1, "gage-b"), (2, "sub-1"), (3, "sub-2")]
    assert 'id="sub-1"' in templates[2][2]


def test_the_list_groups_the_scales_and_names_each_rating():
    markup = navigator(items(), label="Gage areas and sub-basins")
    groups = re.findall(r'<optgroup label="([^"]+)">(.*?)</optgroup>', markup)
    assert [g for g, _ in groups] == ["Gage contributing areas", "Sub-basins"]
    options = re.findall(r'<option value="(\d+)">([^<]+)</option>', markup)
    assert options == [("0", "Gage A (Excellent, +3.0 %)"), ("1", "Gage B (Fair, −12.5 %)"), ("2", "Sub 1 (Poor, +25.0 %)"), ("3", "Sub 2 (No observed)")]


def test_the_strip_holds_one_rated_bar_per_scale_with_a_gap_between_groups():
    markup = navigator(items(), label="Gage areas and sub-basins")
    bars = re.findall(r'<button type="button" class="navi-tick ([^"]+)" data-navi-go="(\d+)"', markup)
    assert bars == [("e", "0"), ("f", "1"), ("p gap", "2"), ("n", "3")]


def test_the_controls_are_real_buttons_with_labels_and_the_where_line_is_live():
    markup = navigator(items(), label="Gage areas and sub-basins")
    assert '<button type="button" class="navi-step" data-navi-prev aria-label="Previous two scales"' in markup
    assert '<button type="button" class="navi-step" data-navi-next aria-label="Next two scales"' in markup
    assert re.search(r'<label for="(navi-[a-z0-9-]+)">Go to a scale</label><select id="\1"', markup)
    assert 'aria-live="polite"' in markup and "data-navi-all" in markup


def test_no_items_draw_nothing_and_the_style_and_script_are_self_contained():
    assert navigator([], label="x") == ""
    assert "<script>" in NAV_SCRIPT and "http" not in NAV_SCRIPT
    assert ".navi-tick.e" in NAV_STYLE and ".navi-tick.p" in NAV_STYLE


def test_the_same_items_give_the_same_bytes():
    assert navigator(items(), label="Scales") == navigator(items(), label="Scales")
