"""The chart and page primitives: number formats, axes, charts on ordinary and awkward values."""

from __future__ import annotations

import math
import re

import pytest

from stochastics.study.report import charts as R

NAN = float("nan")


def test_a_rounded_value_keeps_its_significant_figures():
    # Act / Assert
    assert R.fmt(9.996) == "10.0"
    assert R.fmt(1234.0) == "1,234"
    assert R.fmt(0.001234) == "0.00123"
    assert R.fmt(-5.0) == "−5.00"
    assert R.fmt(0.0) == "0"
    assert R.fmt(NAN) == "–"


def test_fixed_decimals_group_thousands_and_dash_a_missing_value():
    # Act / Assert
    assert R.fmt_fixed(1234.5, 1) == "1,234.5"
    assert R.fmt_fixed(-1.0, 2) == "−1.00"
    assert R.fmt_fixed(NAN, 2) == "–"


@pytest.mark.parametrize("value, text", [(500.0, "500"), (2000.0, "2k"), (1500.0, "1.5k"), (1.5e6, "1.5M"), (999.6, "1k"), (999_960.0, "1M"), (0.5, "0.5")])
def test_an_axis_label_is_compact(value, text):
    # Act / Assert
    assert R.compact(value) == text


def test_helpers_format_coordinates_ids_and_text():
    # Act / Assert
    assert R.c(-0.04) == "0.0" and R.c(1.26) == "1.3"
    assert R.slug("West Fork + Denton") == "west-fork-denton"
    assert R.esc('<a "b">') == "&lt;a &quot;b&quot;&gt;"
    assert R.z_of_aep(0.5) == pytest.approx(0.0, abs=1e-12)
    assert len(R.month_ticks()) == 12 and R.month_ticks()[0] == (1.0, "J")


def test_axes_map_linearly_and_on_a_log_scale_and_centre_a_range_of_one_value():
    # Arrange
    linear, log, flat = R.Axis(0.0, 10.0, 100.0, 200.0, False), R.Axis(1.0, 100.0, 0.0, 10.0, True), R.Axis(5.0, 5.0, 0.0, 10.0, False)

    # Act / Assert
    assert linear(5.0) == 150.0
    assert log(10.0) == pytest.approx(5.0)
    assert flat(5.0) == 5.0


def test_bounds_enclose_the_values_and_ignore_what_cannot_be_drawn():
    # Act / Assert
    assert R.log_bounds([3.0, 40.0, -1.0, NAN]) == (2.0, 50.0)
    assert R.log_bounds([]) == (1.0, 10.0)
    assert R.linear_bounds([0.0, 10.0]) == (0.0, 10.0, 2.0)
    assert R.linear_bounds([NAN]) == (0.0, 1.0, 0.2)
    lo, hi, _ = R.linear_bounds([5.0, 5.0])
    assert lo < 5.0 < hi


def test_log_ticks_label_the_decades_on_a_wide_axis():
    # Act
    ticks = dict(R.log_ticks(1.0, 10000.0))

    # Assert
    assert ticks[1000.0] is True and ticks[2.0] is False


def test_a_log_chart_leaves_out_what_a_log_axis_cannot_draw():
    # Act
    chart = R.plot_chart([("a", [(1.0, 1.0), (2.0, 0.0), (3.0, NAN), (4.0, 2.0)])], "L", "r", "x", "y", logy=True)

    # Assert
    assert 'class="ln-a"' in chart and "nan" not in chart


def test_a_log_x_chart_takes_its_range_from_the_data():
    # Act
    chart = R.plot_chart([], "L", "r", "x", "y", points=[("a", [(3.0, 1.0), (4000.0, 2.0), (0.0, 3.0)])], logx=True, point_radius=1.3)

    # Assert
    assert chart.count('<circle class="pt-a"') == 2 and 'r="1.3"' in chart
    assert ">1k<" in chart


def test_linear_x_ticks_share_the_decimals_of_their_step():
    # Act
    chart = R.plot_chart([], "L", "r", "x", "y", points=[("a", [(0.0, 1.0), (140.0, 2.0)])])

    # Assert
    assert ">50<" in chart and ">50.0<" not in chart


@pytest.mark.parametrize(("hi", "label"), [(12.0, "2.5"), (1.2, "0.25"), (0.012, "0.0025")])
def test_a_tick_step_of_two_and_a_half_keeps_its_digits(hi, label):
    # Act
    chart = R.plot_chart([], "L", "r", "x", "y", points=[("a", [(0.0, 0.0), (hi, hi)])])

    # Assert
    assert f">{label}<" in chart


def test_a_chart_of_one_x_with_fixed_ticks_draws():
    # Act
    chart = R.plot_chart([("a", [(5.0, 1.0)])], "L", "r", "x", "y", points=[("a", [(5.0, 1.0)])], xticks=R.month_ticks())

    # Assert
    assert '<circle class="pt-a"' in chart


def test_a_chart_with_nothing_to_draw_says_so():
    # Act
    chart = R.plot_chart([("a", [(1.0, NAN)])], "L", "r", "x", "y")

    # Assert
    assert "No values in the tables" in chart


def test_marks_outside_a_fixed_range_are_clipped_to_the_frame():
    # Act
    chart = R.plot_chart([("a", [(0.0, 1.0), (100.0, 1.0)])], "L", "r", "x", "y", xrange=(0.0, 10.0))

    # Assert
    nested = re.search(r'<svg x="[^"]+" y="[^"]+" width="[^"]+" height="[^"]+" viewBox="[^"]+">(.*?)</svg>', chart)
    assert nested is not None and 'class="ln-a"' in nested.group(1)
    assert 'class="tick"' not in nested.group(1)


def test_lines_and_fills_clip_at_the_frame_itself():
    # Act
    chart = R.plot_chart([("a", [(0.0, -1.0), (1.0, 1.0)])], "L", "r", "x", "y", areas=[("b", [(0.0, -1.0), (1.0, 1.0)])], yrange=(0.0, 1.0))

    # Assert
    frame = re.search(r'<rect class="plot" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"/>', chart).groups()
    clips = re.findall(r'<svg x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)" viewBox', chart)
    assert clips == [frame, frame]


def test_a_point_off_the_axes_is_left_out_and_one_on_the_edge_stays_whole():
    # Act
    chart = R.plot_chart([], "L", "r", "x", "y", points=[("a", [(0.0, 0.0), (1.0, 1.0), (1.0, 5.0), (9.0, 0.5)])], xrange=(0.0, 1.0), yrange=(0.0, 1.0))

    # Assert
    assert chart.count('<circle class="pt-a"') == 2
    assert "<svg x=" not in chart


def test_filled_areas_and_bands_draw_on_their_axes():
    # Act
    chart = R.plot_chart([], "L", "r", "x", "y", areas=[("a", [(0.0, 1.0), (1.0, 2.0)])], bands=[("b", [(0.0, 1.0, 2.0), (1.0, 1.5, NAN), (2.0, 1.0, 3.0)])])

    # Assert
    assert 'class="fill-a"' in chart and 'class="fill-b"' in chart and "nan" not in chart


def test_bars_sit_side_by_side_with_a_reference_line():
    # Act
    chart = R.bar_chart([("a", [(1.0, 2.0), (2.0, 3.0)]), ("b", [(1.0, 1.0)])], "L", "r", "x", "y", line=[(1.0, 2.5), (2.0, 2.5)])

    # Assert
    assert chart.count('class="bar-a"') == 2 and chart.count('class="bar-b"') == 1 and 'class="ln-ref"' in chart


def test_no_bars_say_so():
    # Act / Assert
    assert "No values" in R.bar_chart([], "L", "r", "x", "y")


def test_a_forest_chart_draws_each_estimate_with_its_interval_and_the_line_at_one():
    # Act
    chart = R.forest_chart([("Row", [("a", 1.1, 0.9, 1.3), ("b", 0.8, 0.7, 0.9)])], "L", "x")

    # Assert
    assert ">Row<" in chart and 'class="pt-a"' in chart and 'class="pt-b"' in chart and 'class="ln-ref"' in chart


def test_a_lattice_places_sites_by_its_stride():
    # Arrange
    rows = [{"column": "0", "row": "0"}, {"column": "5", "row": "0"}, {"column": "10", "row": "5"}]

    # Act
    derived = R.lattice_map(rows, lambda r: 0.5, lambda r: "lat", "L")
    fixed = R.lattice_map(rows, lambda r: 0.5, lambda r: "lat", "L", stride=5)
    other = R.lattice_map(rows, lambda r: 0.5, lambda r: "lat", "L", stride=10)

    # Assert
    assert R.lattice_step(rows) == 5
    assert derived == fixed
    assert 'viewBox="0 0 24.0 16.0"' in fixed and 'viewBox="0 0 16.0 12.0"' in other


def test_a_lattice_of_one_site_and_of_none_draw():
    # Act / Assert
    assert R.lattice_step([{"column": "7", "row": "9"}]) == 1
    assert "No values" in R.lattice_map([], lambda r: 0.5, lambda r: "lat", "L")


def test_a_ratio_map_classes_each_sub_basin_and_gives_a_missing_ratio_the_neutral_class():
    # Arrange
    ring = [[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]]
    subbasins = {"A_B": ring, "C": ring, "D": ring}

    # Act
    chart = R.ratio_map(subbasins, {"A_B": 1.07, "C": 0.8, "D": NAN, "Elsewhere": 1.0}, "L")

    # Assert
    assert 'class="rm-hi1"' in chart and 'class="rm-lo3"' in chart and 'class="rm-none"' in chart
    assert "A B: +7.0 %" in chart and "D: no value" in chart and "Elsewhere" not in chart


def test_a_ratio_map_with_no_rings_says_so():
    # Act / Assert
    assert "No values" in R.ratio_map({}, {}, "L")


def test_a_map_frame_fits_the_width_and_turns_north_up():
    # Arrange
    frame = R.MapFrame([[[0, 0], [100, 200]]])

    # Act / Assert
    assert frame(0, 200) == (R.MAP_PAD, R.MAP_PAD)
    assert frame(100, 0)[0] == pytest.approx(R.MAP_W - R.MAP_PAD_RIGHT)
    assert "z" in R.ring_path(frame, [[[0, 0], [100, 0], [100, 100], [0, 0]]])
    assert R.ring_path(frame, [[[0, 0], [0, 0]]]) == ""


def test_markers_tell_the_series_apart_and_refuse_an_unknown_kind():
    # Act / Assert
    assert all(R.marker(k, 1.0, 2.0) for k in ("mod", "mod2", "obs", "full", "pre", "sq"))
    with pytest.raises(ValueError, match="other"):
        R.marker("other", 1.0, 2.0)


def test_a_banner_carries_its_state():
    # Act / Assert
    assert 'class="banner amber"' in R.banner("amber", "Head", "Detail <1>") and "Detail &lt;1&gt;" in R.banner("amber", "Head", "Detail <1>")


def test_a_plot_note_sits_in_the_corner_it_is_asked_for():
    # Act / Assert
    assert R.plot_note("") == ""
    assert 'text-anchor="end"' in R.plot_note("x", right=True) and 'text-anchor="start"' in R.plot_note("x")


def test_a_legend_entry_is_a_line_or_a_point():
    # Act / Assert
    assert 'class="ln-a"' in R.key("a", "T") and 'class="pt-a"' in R.key("a", "T", False)


def test_the_contents_count_what_a_folded_group_holds_and_do_not_escape_a_heading_twice():
    # Arrange
    body = '<h2 id="a">A &amp; B</h2><article class="card" id="c"><h3>Card</h3></article>'

    # Act
    panel, linked = R.linked_contents(body, "scales")

    # Assert
    assert "1 scales" in panel
    assert '<a class="c1" href="#a">A &amp; B</a>' in panel
    assert "&amp;amp;" not in panel
    assert 'href="#a"' in linked


def test_a_chart_is_repeatable_and_finite():
    # Arrange
    series = [("a", [(float(i), math.sin(i)) for i in range(10)])]

    # Act
    first, second = R.plot_chart(series, "L", "r", "x", "y"), R.plot_chart(series, "L", "r", "x", "y")

    # Assert
    assert first == second and "nan" not in first


def test_the_aep_axis_labels_the_decades_and_leaves_the_minor_ticks_unlabelled():
    # Act
    ticks = R.aep_ticks(1e-4, 0.99)
    labelled = [text for _, text in ticks if text]
    minor = [z for z, text in ticks if not text]

    # Assert: the BestFit majors, 0.99 to 1e-4, then the 2-to-9 multiples and 0.2 to 0.8 unlabelled
    assert labelled == ["0.99", "0.9", "0.5", "0.1", "0.01", "0.001", "0.0001"]
    assert len(minor) == len(set(minor)) and R.z_of_aep(0.2) in minor and R.z_of_aep(0.002) in minor and R.z_of_aep(0.98) in minor
    assert [z for z, _ in ticks] == sorted(z for z, _ in ticks)
    assert all(R.z_of_aep(0.99) <= z <= R.z_of_aep(1e-4) for z, _ in ticks)


def test_the_aep_axis_keeps_only_the_ticks_inside_its_range():
    labelled = [text for _, text in R.aep_ticks(0.001, 0.9) if text]
    assert labelled == ["0.9", "0.5", "0.1", "0.01", "0.001"]


def test_a_frame_draws_an_unlabelled_x_tick_as_a_minor_grid_line_and_labels_on_one_row():
    # Arrange
    xaxis, yaxis = R.Axis(0.0, 10.0, R.ML, R.W - R.MR, False), R.Axis(0.0, 1.0, R.H - R.MB, R.MT, False)

    # Act
    parts = "".join(R.frame(xaxis, yaxis, [(1.0, "a"), (2.0, ""), (3.0, "b")], [], "x", "y", stagger=False))

    # Assert
    assert parts.count('class="grid minor"') == 1 and parts.count('class="grid"') == 2
    rows = set(re.findall(r'<text class="tick" x="[^"]+" y="([^"]+)"', parts))
    assert len(rows) == 1
