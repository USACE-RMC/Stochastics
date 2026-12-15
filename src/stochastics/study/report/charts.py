"""The chart and page primitives of the recipe reports: inline SVG themed by CSS tokens, with one optional script for the contents panel.

Every report template and the period-of-record report draw with these, so one visual system holds across them. ``plot_chart`` is the general
chart (lines, points, filled areas and bands, log axes), ``bar_chart``, ``forest_chart``, ``lattice_map`` and ``ratio_map`` the special forms. The same inputs
give the same bytes. ``linked_contents`` builds a page's navigation from its own headings, so the two cannot drift apart. ``FONTS`` links a web font; the style names
system fallbacks, so a page reads the same offline.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Callable, Sequence
from itertools import pairwise
from statistics import NormalDist

__all__ = [
    "AEP_MAJOR",
    "BANNER_STYLE",
    "CONTENTS_SCRIPT",
    "CONTENTS_STYLE",
    "FONTS",
    "MAP_PAD",
    "MAP_PAD_RIGHT",
    "MAP_W",
    "MB",
    "ML",
    "MONTHS",
    "MR",
    "MT",
    "STYLE",
    "Axis",
    "H",
    "MapFrame",
    "W",
    "aep_ticks",
    "banner",
    "bar_chart",
    "c",
    "compact",
    "empty_chart",
    "esc",
    "fmt",
    "fmt_fixed",
    "forest_chart",
    "frame",
    "key",
    "lattice_map",
    "lattice_step",
    "linear_bounds",
    "linked_contents",
    "log_bounds",
    "log_ticks",
    "marker",
    "month_ticks",
    "plot_chart",
    "plot_note",
    "poly",
    "ratio_map",
    "ring_path",
    "slug",
    "svg",
    "z_of_aep",
]

_NORMAL = NormalDist()

MONTHS = "JFMAMJJASOND"
"""One-letter month labels of a seasonal axis."""

MAP_W = 360.0
"""A basin map's viewBox width."""

MAP_PAD = 10.0
"""A basin map's margin."""

MAP_PAD_RIGHT = 40.0
"""A basin map's right margin, which holds its labels."""

W = 340.0
"""The chart viewBox width."""

H = 220.0
"""The chart viewBox height."""

ML = 42.0
"""The chart's left margin."""

MR = 12.0
"""The chart's right margin."""

MT = 10.0
"""The chart's top margin."""

MB = 44.0
"""The chart's bottom margin."""

_NO_VALUES = "No values in the tables"


def esc(text: object) -> str:
    """Return a value HTML-escaped.

    Parameters
    ----------
    text : object
        The value.

    Returns
    -------
    str
        The escaped text, quotes included.
    """
    return html.escape(str(text), quote=True)


def fmt(value: float, digits: int = 3) -> str:
    """Format a value to significant figures with thousands separators.

    Parameters
    ----------
    value : float
        The value.
    digits : int, optional
        The significant figures. Default 3.

    Returns
    -------
    str
        The text; NaN is a dash.
    """
    if not math.isfinite(value):
        return "–"
    if value == 0:
        return "0"
    magnitude = math.floor(math.log10(abs(value)))
    decimals = max(0, digits - 1 - magnitude)
    rounded = round(value, decimals)
    if rounded and math.floor(math.log10(abs(rounded))) > magnitude:
        decimals = max(0, decimals - 1)
        rounded = round(value, decimals)
    return f"{rounded:,.{decimals}f}".replace("-", "−")


def fmt_fixed(value: float, decimals: int) -> str:
    """Format a value at fixed decimals.

    Parameters
    ----------
    value : float
        The value.
    decimals : int
        The decimals.

    Returns
    -------
    str
        The text; NaN is a dash.
    """
    if not math.isfinite(value):
        return "–"
    return f"{value:,.{decimals}f}".replace("-", "−")


def compact(value: float) -> str:
    """Return a compact axis label (``500``, ``2k``, ``10k``, ``1.5M``).

    Parameters
    ----------
    value : float
        The value.

    Returns
    -------
    str
        The label.
    """
    rounded = float(round(value)) if abs(value) >= 1 else value
    for scale, suffix in ((1e6, "M"), (1e3, "k")):
        if abs(rounded) >= scale * (1 - 5e-5):
            return f"{rounded / scale:.1f}".rstrip("0").rstrip(".") + suffix
    if abs(rounded) >= 1:
        return f"{rounded:.0f}"
    return f"{rounded:g}"


def c(value: float) -> str:
    """Format an SVG coordinate at one decimal.

    Parameters
    ----------
    value : float
        The coordinate.

    Returns
    -------
    str
        The text.
    """
    text = f"{value:.1f}"
    return "0.0" if text == "-0.0" else text


def slug(text: str) -> str:
    """Return an HTML id from a name.

    Parameters
    ----------
    text : str
        The name.

    Returns
    -------
    str
        Its lower-case letters and digits, joined by hyphens.
    """
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def z_of_aep(aep: float) -> float:
    """Return the standard-normal variate of a non-exceedance 1 − AEP.

    Parameters
    ----------
    aep : float
        The annual exceedance probability, strictly between 0 and 1.

    Returns
    -------
    float
        The variate.
    """
    return _NORMAL.inv_cdf(1.0 - aep)


AEP_MAJOR = (0.99, 0.9, 0.5, 0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6)
"""The labelled ticks of an AEP axis, the decades of RMC-BestFit's normal-probability axis."""


def _aep_text(aep: float) -> str:
    """Return an AEP as BestFit labels it: plain decimals, three significant figures in the far tails."""
    return format(aep, ".3g") if aep < 0.001 or aep > 0.999 else format(aep, ".6f").rstrip("0").rstrip(".")


def aep_ticks(low: float, high: float) -> list[tuple[float, str]]:
    """Return the ticks of a normal-probability AEP axis from ``low`` to ``high``, in RMC-BestFit's style.

    The decades of ``AEP_MAJOR`` are labelled; 0.2 to 0.8 and every 2 to 9 multiple inside a decade (and their complements near 1) are
    unlabelled minor ticks, which ``frame`` draws as lighter grid lines. Each tick is ``(z_of_aep(aep), label)``, in order of ``z``.

    Parameters
    ----------
    low, high : float
        The smallest and largest AEP shown.

    Returns
    -------
    list of tuple
        ``(z, label)``; an empty label is a minor tick.
    """
    minor = {0.2, 0.3, 0.4, 0.6, 0.7, 0.8}
    for exponent in range(2, 7):
        for multiplier in range(2, 10):
            minor.update((multiplier * 10.0 ** -exponent, 1.0 - multiplier * 10.0 ** -exponent))
    ticks = {round(aep, 12): _aep_text(aep) for aep in AEP_MAJOR}
    ticks.update({round(aep, 12): "" for aep in minor if round(aep, 12) not in ticks})
    inside = [(z_of_aep(aep), text) for aep, text in ticks.items() if low * (1 - 1e-9) <= aep <= high * (1 + 1e-9)]
    return sorted(inside)


class Axis:
    """A linear or logarithmic mapping of data values onto a pixel span.

    Parameters
    ----------
    lo, hi : float
        The data range; positive for a log axis.
    p0, p1 : float
        The pixels of ``lo`` and ``hi``.
    log : bool
        True for a log axis.
    """

    def __init__(self, lo: float, hi: float, p0: float, p1: float, log: bool) -> None:
        self.lo, self.hi, self.p0, self.p1, self.log = lo, hi, p0, p1, log

    def __call__(self, value: float) -> float:
        """Return a value's pixel; on a range of one value, the middle of the span.

        Parameters
        ----------
        value : float
            The value; positive on a log axis.

        Returns
        -------
        float
            The pixel.
        """
        a, b, v = self.lo, self.hi, value
        if a == b:
            return (self.p0 + self.p1) / 2.0
        if self.log:
            a, b, v = math.log10(a), math.log10(b), math.log10(v)
        return self.p0 + (v - a) / (b - a) * (self.p1 - self.p0)


def log_bounds(values: Sequence[float]) -> tuple[float, float]:
    """Return 1-2-5 bounds that enclose the positive values.

    Parameters
    ----------
    values : sequence of float
        The values; others are ignored.

    Returns
    -------
    tuple of float
        The lower and upper bound; 1 and 10 with no positive value.
    """
    positive = [v for v in values if v > 0 and math.isfinite(v)]
    if not positive:
        return 1.0, 10.0
    lo, hi = min(positive), max(positive)
    steps = [m * 10.0 ** k for k in range(-3, 9) for m in (1, 2, 5)]
    low = max([s for s in steps if s <= lo * (1 + 1e-12)], default=steps[0])
    high = min([s for s in steps if s >= hi * (1 - 1e-12)], default=steps[-1])
    if high <= low:
        high = low * 2
    return low, high


def log_ticks(lo: float, hi: float) -> list[tuple[float, bool]]:
    """Return a log axis's ticks.

    Parameters
    ----------
    lo, hi : float
        The axis range.

    Returns
    -------
    list of tuple
        (value, labelled) per tick at 1, 2 and 5 times a power of ten.
    """
    decades = math.log10(hi / lo)
    ticks = []
    for k in range(-3, 9):
        for m in (1, 2, 5):
            v = m * 10.0 ** k
            if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9):
                ticks.append((v, m == 1 or decades <= 2.2 or (m == 5 and decades <= 3.2)))
    return ticks


def linear_bounds(values: Sequence[float]) -> tuple[float, float, float]:
    """Return a padded linear range and a tick step that enclose the finite values.

    Parameters
    ----------
    values : sequence of float
        The values; others are ignored.

    Returns
    -------
    tuple of float
        The lower bound, the upper bound and the step; 0 to 1 by 0.2 with no finite value.
    """
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return 0.0, 1.0, 0.2
    lo, hi = min(finite), max(finite)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    raw = (hi - lo) / 5
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    return math.floor(lo / step) * step, math.ceil(hi / step) * step, step


def _linear_ticks(lo: float, hi: float, step: float) -> list[tuple[float, str]]:
    """Return a linear value axis's ticks, labelled at the fewest decimals that hold the step."""
    decimals = next(d for d in range(12) if abs(round(step, d) - step) < 1e-9 * step)
    return [(lo + i * step, fmt_fixed(lo + i * step, decimals)) for i in range(round((hi - lo) / step) + 1)]


def marker(kind: str, x: float, y: float) -> str:
    """Return one point marker; the shape tells the series apart as well as the color.

    Parameters
    ----------
    kind : str
        One of ``mod``, ``mod2``, ``obs``, ``full``, ``pre`` and ``sq``.
    x, y : float
        The marker's pixel.

    Returns
    -------
    str
        The SVG element.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the kinds.
    """
    if kind == "mod":
        r = 3.6
        return (f'<path class="m-mod" d="M{c(x)} {c(y - r)}L{c(x + r * 0.9)} {c(y + r * 0.6)}'
                f'L{c(x - r * 0.9)} {c(y + r * 0.6)}Z"/>')
    if kind == "mod2":
        # Smaller than the primary's triangle, so a point both runs share shows both marks.
        r = 2.6
        return (f'<path class="m-mod2" d="M{c(x)} {c(y - r)}L{c(x + r)} {c(y)}L{c(x)} {c(y + r)}'
                f'L{c(x - r)} {c(y)}Z"/>')
    if kind == "obs":
        return f'<circle class="m-obs" cx="{c(x)}" cy="{c(y)}" r="2.9"/>'
    if kind == "full":
        return f'<circle class="m-full" cx="{c(x)}" cy="{c(y)}" r="2.2"/>'
    if kind == "pre":
        return f'<circle class="m-pre" cx="{c(x)}" cy="{c(y)}" r="2.4"/>'
    if kind == "sq":
        return f'<rect class="m-obs" x="{c(x - 2)}" y="{c(y - 2)}" width="4" height="4"/>'
    raise ValueError(kind)


def frame(xaxis: Axis, yaxis: Axis, xticks: Sequence[tuple[float, str]], yticks: Sequence[tuple[float, str]],
          xlabel: str, ylabel: str, *, stagger: bool = True) -> list[str]:
    """Return the plot frame: background, grid, tick labels and axis titles.

    Parameters
    ----------
    xaxis, yaxis : Axis
        The axes.
    xticks, yticks : sequence of tuple
        (value, label) per tick; an empty label draws the grid line alone, an x tick's as a minor line (``grid minor``).
    xlabel, ylabel : str
        The axis titles.
    stagger : bool, optional
        True drops alternate x labels to a second row, for close ticks; False keeps one row, for spaced labels (``aep_ticks``).
        Default True.

    Returns
    -------
    list of str
        The SVG elements.
    """
    parts = [f'<rect class="plot" x="{c(ML)}" y="{c(MT)}" width="{c(W - ML - MR)}" height="{c(H - MT - MB)}"/>']
    for value, label in yticks:
        y = yaxis(value)
        parts.append(f'<line class="grid" x1="{c(ML)}" y1="{c(y)}" x2="{c(W - MR)}" y2="{c(y)}"/>')
        if label:
            parts.append(f'<text class="tick" x="{c(ML - 4)}" y="{c(y + 3.2)}" text-anchor="end">{esc(label)}</text>')
    labelled = 0
    for value, label in xticks:
        x = xaxis(value)
        if not label:
            parts.append(f'<line class="grid minor" x1="{c(x)}" y1="{c(MT)}" x2="{c(x)}" y2="{c(H - MB)}"/>')
            continue
        # Alternate labels drop to a second row so close tail ticks never overlap.
        row = 23 if stagger and labelled % 2 else 12
        labelled += 1
        parts.append(f'<line class="grid" x1="{c(x)}" y1="{c(MT)}" x2="{c(x)}" y2="{c(H - MB)}"/>')
        parts.append(f'<text class="tick" x="{c(x)}" y="{c(H - MB + row)}" text-anchor="middle">{esc(label)}</text>')
    parts.append(f'<text class="axis" x="{c((ML + W - MR) / 2)}" y="{c(H - 4)}" text-anchor="middle">{esc(xlabel)}</text>')
    parts.append(f'<text class="axis" x="10" y="{c((MT + H - MB) / 2)}" text-anchor="middle" '
                 f'transform="rotate(-90 10 {c((MT + H - MB) / 2)})">{esc(ylabel)}</text>')
    return parts


def svg(parts: Sequence[str], label: str, role: str, target: str) -> str:
    """Wrap chart parts in an SVG element.

    Parameters
    ----------
    parts : sequence of str
        The SVG elements.
    label : str
        The accessible label.
    role : str
        The ``data-role`` of the chart.
    target : str
        The ``data-target`` of the chart.

    Returns
    -------
    str
        The element.
    """
    return (f'<svg class="chart" data-role="{esc(role)}" data-target="{esc(target)}" viewBox="0 0 {c(W)} {c(H)}" '
            f'role="img" aria-label="{esc(label)}">' + "".join(parts) + "</svg>")


def empty_chart(label: str, role: str, target: str, message: str) -> str:
    """Return a chart frame holding only a message.

    Parameters
    ----------
    label : str
        The accessible label.
    role : str
        The ``data-role`` of the chart.
    target : str
        The ``data-target`` of the chart.
    message : str
        The message.

    Returns
    -------
    str
        The element.
    """
    parts = [f'<rect class="plot" x="{c(ML)}" y="{c(MT)}" width="{c(W - ML - MR)}" height="{c(H - MT - MB)}"/>',
             (f'<text class="axis" x="{c((ML + W - MR) / 2)}" y="{c((MT + H - MB) / 2)}" text-anchor="middle">'
              f'{esc(message)}</text>')]
    return svg(parts, label, role, target)


def plot_note(text: str, right: bool = False) -> str:
    """Return a short note written inside a top corner of the plot (e.g. ``no observed record``).

    Frequency charts rise to the right, so the note goes top-left; duration charts fall to the
    right, so it goes top-right (``right``), clear of the data either way.

    Parameters
    ----------
    text : str
        The note; empty draws nothing.
    right : bool, optional
        True for the top-right corner. Default False.

    Returns
    -------
    str
        The SVG element.
    """
    if not text:
        return ""
    x, anchor = (W - MR - 5, "end") if right else (ML + 5, "start")
    return f'<text class="tick pnote" x="{c(x)}" y="{c(MT + 12)}" text-anchor="{anchor}">{esc(text)}</text>'


class MapFrame:
    """Map canvas feet to viewBox units, north up, with the watershed fitted to the map's width.

    Parameters
    ----------
    rings : sequence of sequence of sequence of int
        The rings to fit, each a list of (x, y) points.
    """

    def __init__(self, rings: Sequence[Sequence[Sequence[int]]]) -> None:
        xs = [p[0] for r in rings for p in r]
        ys = [p[1] for r in rings for p in r]
        self.x0, self.y1 = min(xs), max(ys)
        self.scale = (MAP_W - MAP_PAD - MAP_PAD_RIGHT) / ((max(xs) - min(xs)) or 1)
        self.height = (max(ys) - min(ys)) * self.scale + 2 * MAP_PAD

    def __call__(self, x: float, y: float) -> tuple[float, float]:
        """Return a canvas point's viewBox position.

        Parameters
        ----------
        x, y : float
            The canvas point, feet.

        Returns
        -------
        tuple of float
            The viewBox position.
        """
        return MAP_PAD + (x - self.x0) * self.scale, MAP_PAD + (self.y1 - y) * self.scale


def ring_path(frame: MapFrame, rings: Sequence[Sequence[Sequence[int]]]) -> str:
    """Return SVG path data for rings: absolute first vertex, relative steps at 0.1 units.

    Parameters
    ----------
    frame : MapFrame
        The map's frame.
    rings : sequence of sequence of sequence of int
        The rings, each a list of (x, y) points.

    Returns
    -------
    str
        The path data; a ring of fewer than three distinct points is left out.
    """
    out = []
    for ring in rings:
        pts = []
        for x, y in ring:
            u, v = frame(x, y)
            q = (round(u * 10), round(v * 10))
            if not pts or pts[-1] != q:
                pts.append(q)
        if len(pts) > 1 and pts[0] == pts[-1]:
            pts.pop()
        if len(pts) < 3:
            continue
        parts = [f"M{pts[0][0] / 10:g} {pts[0][1] / 10:g}"]
        for (ax, ay), (bx, by) in pairwise(pts):
            parts.append(f"l{(bx - ax) / 10:g} {(by - ay) / 10:g}")
        out.append("".join(parts) + "z")
    return "".join(out).replace(" -", "-")


def poly(pts: Sequence[tuple[float, float]], xaxis: Axis, yaxis: Axis) -> str:
    """Return SVG path steps through data points.

    Parameters
    ----------
    pts : sequence of tuple of float
        The (x, y) points.
    xaxis, yaxis : Axis
        The axes.

    Returns
    -------
    str
        The steps, without the leading command.
    """
    return "L".join(f"{c(xaxis(x))} {c(yaxis(y))}" for x, y in pts)


def _drawable(value: float, log: bool) -> bool:
    """Return whether an axis can draw a value."""
    return math.isfinite(value) and (value > 0 or not log)


def _inside(value: float, axis: Axis) -> bool:
    """Return True for a value on an axis's range."""
    return min(axis.lo, axis.hi) <= value <= max(axis.lo, axis.hi)


def _clipped(parts: Sequence[str]) -> str:
    """Return marks in a nested SVG element, which clips them to the frame without an id on the page."""
    if not parts:
        return ""
    x, y, width, height = c(ML), c(MT), c(W - ML - MR), c(H - MT - MB)
    return f'<svg x="{x}" y="{y}" width="{width}" height="{height}" viewBox="{x} {y} {width} {height}">' + "".join(parts) + "</svg>"


def plot_chart(lines, label: str, role: str, xlabel: str, ylabel: str, *, points=(), areas=(), bands=(), xrange=None, yrange=None,
               logx: bool = False, logy: bool = False, xticks=None, point_radius: float = 1.8, marks=()) -> str:
    """Draw filled areas, bands, points and lines on one pair of axes, inside the frame.

    Lines and fills are clipped at the frame. A point outside the axes is left out, and one on the frame's edge keeps its shape. A non-finite value, or a non-positive value on a log axis, is left out. A series of one x draws in the middle of its axis. Without ``xrange`` and ``yrange`` the axes
    come from the data.

    Parameters
    ----------
    lines : sequence of tuple
        (css, [(x, y)]) per line.
    label : str
        The accessible label.
    role : str
        The ``data-role`` of the chart.
    xlabel, ylabel : str
        The axis titles.
    points : sequence of tuple, optional
        (css, [(x, y)]) per point cloud.
    areas : sequence of tuple, optional
        (css, [(x, y)]) per area filled down to the axis.
    bands : sequence of tuple, optional
        (css, [(x, low, high)]) per band.
    xrange, yrange : tuple of float, optional
        The axis ranges.
    logx, logy : bool, optional
        True for a log axis. Default False.
    xticks : sequence of tuple, optional
        (value, label) per x tick, which fixes the axis at ``xrange``.
    point_radius : float, optional
        The radius of a point. Default 1.8.
    marks : sequence of tuple, optional
        (kind, [(x, y)]) per set of ``marker`` shapes, drawn over everything else. Default none.

    Returns
    -------
    str
        The SVG element; an empty frame with a message when no value can be drawn.
    """
    def kept(series):
        return [(css, [(x, y) for x, y in pts if _drawable(x, logx) and _drawable(y, logy)]) for css, pts in series]

    lines, points, areas, marks = kept(lines), kept(points), kept(areas), kept(marks)
    bands = [(css, [(x, a, b) for x, a, b in pts if _drawable(x, logx) and _drawable(a, logy) and _drawable(b, logy)]) for css, pts in bands]
    xs = [x for _, pts in (*lines, *points, *areas, *marks) for x, _ in pts] + [x for _, pts in bands for x, _, _ in pts]
    ys = [y for _, pts in (*lines, *points, *areas, *marks) for _, y in pts] + [v for _, pts in bands for _, a, b in pts for v in (a, b)]
    if not xs:
        return empty_chart(label, role, "", _NO_VALUES)
    x0, x1 = xrange or ((min(xs), max(xs)) if not logx else log_bounds(xs))
    y0, y1 = yrange or (min(ys), max(ys))
    if logx:
        xaxis = Axis(x0, x1, ML, W - MR, True)
        ticks = [(v, compact(v)) for v, text in log_ticks(x0, x1) if text]
    elif xticks is None:
        lo, hi, step = linear_bounds([x0, x1])
        xaxis = Axis(lo, hi, ML, W - MR, False)
        ticks = _linear_ticks(lo, hi, step)
    else:
        if x0 == x1:
            x0, x1 = x0 - 1.0, x1 + 1.0
        xaxis = Axis(x0, x1, ML, W - MR, False)
        ticks = xticks
    if logy:
        lo, hi = log_bounds([*ys, y0, y1])
        yaxis = Axis(lo, hi, H - MB, MT, True)
        yticks = [(v, compact(v) if text else "") for v, text in log_ticks(lo, hi)]
    else:
        lo, hi, step = linear_bounds([y0, y1])
        yaxis = Axis(lo, hi, H - MB, MT, False)
        yticks = _linear_ticks(lo, hi, step)
    parts = frame(xaxis, yaxis, ticks, yticks, xlabel, ylabel)
    bottom = yaxis(yaxis.lo)
    fills = []
    for css, pts in areas:
        if len(pts) >= 2:
            fills.append(f'<path class="fill-{css}" d="M{c(xaxis(pts[0][0]))} {c(bottom)}L{poly(pts, xaxis, yaxis)}'
                         f'L{c(xaxis(pts[-1][0]))} {c(bottom)}Z"/>')
    for css, pts in bands:
        if len(pts) >= 2:
            upper = [(x, b) for x, _, b in pts]
            lower = [(x, a) for x, a, _ in reversed(pts)]
            fills.append(f'<path class="fill-{css}" d="M{poly(upper, xaxis, yaxis)}L{poly(lower, xaxis, yaxis)}Z"/>')
    parts.append(_clipped(fills))
    for css, pts in points:
        parts.extend(f'<circle class="pt-{css}" cx="{c(xaxis(x))}" cy="{c(yaxis(y))}" r="{point_radius:g}"/>'
                     for x, y in pts if _inside(x, xaxis) and _inside(y, yaxis))
    parts.append(_clipped([f'<path class="ln-{css}" fill="none" d="M{poly(pts, xaxis, yaxis)}"/>' for css, pts in lines if len(pts) >= 2]))
    parts.extend(marker(kind, xaxis(x), yaxis(y)) for kind, pts in marks for x, y in pts if _inside(x, xaxis) and _inside(y, yaxis))
    return svg(parts, label, role, "")


def month_ticks() -> list[tuple[float, str]]:
    """Return the month ticks of a seasonal axis.

    Returns
    -------
    list of tuple
        (month number, one-letter label) per month.
    """
    return [(float(m), MONTHS[m - 1]) for m in range(1, 13)]


def bar_chart(series: Sequence[tuple[str, Sequence[tuple[float, float]]]], label: str, role: str, xlabel: str, ylabel: str, *,
              line: Sequence[tuple[float, float]] | None = None, ticks: Sequence[tuple[float, str]] | None = None) -> str:
    """Draw side-by-side bars on integer positions, with an optional reference line.

    Parameters
    ----------
    series : sequence of tuple
        (css, [(x, y)]) per series.
    label : str
        The accessible label.
    role : str
        The ``data-role`` of the chart.
    xlabel, ylabel : str
        The axis titles.
    line : sequence of tuple of float, optional
        The reference line's (x, y) points.
    ticks : sequence of tuple, optional
        (value, label) per x tick; default each x.

    Returns
    -------
    str
        The SVG element; an empty frame with a message for no bars.
    """
    xs = sorted({x for _, pts in series for x, _ in pts})
    ys = [y for _, pts in series for _, y in pts] + [y for _, y in (line or [])]
    if not xs:
        return empty_chart(label, role, "", _NO_VALUES)
    xaxis = Axis(xs[0] - 0.7, xs[-1] + 0.7, ML, W - MR, False)
    lo, hi, step = linear_bounds([0.0, max(ys)])
    yaxis = Axis(lo, hi, H - MB, MT, False)
    parts = frame(xaxis, yaxis, ticks or [(x, f"{x:g}") for x in xs], _linear_ticks(lo, hi, step), xlabel, ylabel)
    unit = xaxis(1.0) - xaxis(0.0)
    width = 0.8 * unit / len(series)
    for k, (css, pts) in enumerate(series):
        for x, y in pts:
            left = xaxis(x) - 0.4 * unit + k * width
            parts.append(f'<rect class="bar-{css}" x="{c(left)}" y="{c(yaxis(y))}" width="{c(max(width - 0.4, 0.4))}" '
                         f'height="{c(max(yaxis(0.0) - yaxis(y), 0.0))}"><title>{x:g}: {y:.3g}</title></rect>')
    if line:
        parts.append(f'<path class="ln-ref" fill="none" d="M{poly(line, xaxis, yaxis)}"/>')
    return svg(parts, label, role, "")


def forest_chart(rows: Sequence[tuple[str, Sequence[tuple[str, float, float, float]]]], label: str, xlabel: str) -> str:
    """Draw estimates with intervals by row, with a reference line at 1.

    Parameters
    ----------
    rows : sequence of tuple
        (row label, [(css, estimate, low, high)]) per row.
    label : str
        The accessible label.
    xlabel : str
        The axis title.

    Returns
    -------
    str
        The SVG element.
    """
    values = [v for _, items in rows for _, e, a, b in items for v in (e, a, b)] + [1.0]
    lo, hi, step = linear_bounds([min(values), max(values)])
    left, right, top, row_height = 118.0, 12.0, 8.0, 15.0
    height = top + row_height * len(rows) + 34.0

    def x_at(v: float) -> float:
        return left + (v - lo) / (hi - lo) * (W - left - right)

    parts = [f'<rect class="plot" x="{c(left)}" y="{c(top)}" width="{c(W - left - right)}" height="{c(row_height * len(rows))}"/>']
    for i in range(round((hi - lo) / step) + 1):
        v = lo + i * step
        parts.append(f'<line class="grid" x1="{c(x_at(v))}" y1="{c(top)}" x2="{c(x_at(v))}" y2="{c(top + row_height * len(rows))}"/>'
                     f'<text class="tick" x="{c(x_at(v))}" y="{c(top + row_height * len(rows) + 11)}" text-anchor="middle">{fmt(v)}</text>')
    parts.append(f'<line class="ln-ref" x1="{c(x_at(1.0))}" y1="{c(top)}" x2="{c(x_at(1.0))}" y2="{c(top + row_height * len(rows))}"/>')
    for r, (name, items) in enumerate(rows):
        y = top + row_height * (r + 0.5)
        parts.append(f'<text class="tick" x="{c(left - 4)}" y="{c(y + 3)}" text-anchor="end">{esc(name)}</text>')
        offset = -2.5 * (len(items) - 1)
        for k, (css, e, a, b) in enumerate(items):
            yy = y + offset + 5.0 * k
            parts.append(f'<path class="ln-{css}" fill="none" d="M{c(x_at(a))} {c(yy)}L{c(x_at(b))} {c(yy)}"/>'
                         f'<circle class="pt-{css}" cx="{c(x_at(e))}" cy="{c(yy)}" r="2.2"/>')
    parts.append(f'<text class="axis" x="{c((left + W - right) / 2)}" y="{c(height - 6)}" text-anchor="middle">{esc(xlabel)}</text>')
    return (f'<svg class="chart" data-role="forest" viewBox="0 0 {c(W)} {c(height)}" role="img" aria-label="{esc(label)}">' + "".join(parts) + "</svg>")


def key(css: str, text: str, wide: bool = True) -> str:
    """Return one legend entry.

    Parameters
    ----------
    css : str
        The series' class suffix.
    text : str
        The entry's text.
    wide : bool, optional
        True for a line sample, False for a point. Default True.

    Returns
    -------
    str
        The list item.
    """
    mark = f'<path class="ln-{css}" fill="none" d="M1 6L17 6"/>' if wide else f'<circle class="pt-{css}" cx="6" cy="6" r="3"/>'
    box = "0 0 18 12" if wide else "0 0 12 12"
    return f'<li><svg viewBox="{box}" class="key{" wide" if wide else ""}">{mark}</svg>{esc(text)}</li>'


def lattice_step(rows: Sequence[dict[str, str]]) -> int:
    """Return the spacing of a lattice in grid cells: the greatest common divisor of its offsets.

    Parameters
    ----------
    rows : sequence of dict
        One row per site, with ``column`` and ``row`` in grid cells.

    Returns
    -------
    int
        The spacing; 1 for a single site.
    """
    columns, lines = [int(r["column"]) for r in rows], [int(r["row"]) for r in rows]
    return math.gcd(*(v - min(columns) for v in columns), *(v - min(lines) for v in lines)) or 1


def lattice_map(rows: Sequence[dict[str, str]], value: Callable[[dict[str, str]], float], css: Callable[[dict[str, str]], str], label: str, *,
                stride: int | None = None) -> str:
    """Draw a domain's lattice cells, one square per site.

    Parameters
    ----------
    rows : sequence of dict
        One row per site, with ``column`` and ``row`` in grid cells.
    value : collections.abc.Callable
        Returns a site's opacity.
    css : collections.abc.Callable
        Returns a site's class.
    label : str
        The accessible label.
    stride : int, optional
        The grid cells between neighbouring sites; default the spacing of ``rows``.

    Returns
    -------
    str
        The SVG element; an empty frame with a message for no sites.
    """
    if not rows:
        return empty_chart(label, "lattice", "", _NO_VALUES)
    stride = stride or lattice_step(rows)
    columns, lines = [int(r["column"]) for r in rows], [int(r["row"]) for r in rows]
    x0, y1 = min(columns), max(lines)
    size = 8.0
    width = (max(columns) - x0) / stride * size + size
    height = (y1 - min(lines)) / stride * size + size
    parts = [f'<rect class="{css(r)}" x="{c((int(r["column"]) - x0) / stride * size)}" y="{c((y1 - int(r["row"])) / stride * size)}" '
             f'width="{c(size)}" height="{c(size)}" opacity="{value(r):.2f}"/>' for r in rows]
    return f'<svg class="chart" viewBox="0 0 {c(width)} {c(height)}" role="img" aria-label="{esc(label)}">' + "".join(parts) + "</svg>"


def ratio_map(subbasins: dict[str, list], ratios: dict[str, float], label: str) -> str:
    """Draw sub-basins coloured by a diverging percent class of a ratio.

    Parameters
    ----------
    subbasins : dict
        A sub-basin's name to its rings.
    ratios : dict
        A sub-basin's name to its ratio. A non-finite ratio draws in the neutral class, and a name with no rings is left out.
    label : str
        The accessible label.

    Returns
    -------
    str
        The SVG element; an empty frame with a message for no rings.
    """
    rings = [ring for parts in subbasins.values() for ring in parts]
    if not rings:
        return empty_chart(label, "ratio-map", "", _NO_VALUES)
    map_frame = MapFrame(rings)
    parts = []
    for name, value in sorted(ratios.items()):
        if name not in subbasins:
            continue
        text = name.replace("_", " ")
        if math.isfinite(value):
            percent = 100.0 * (value - 1.0)
            css, title = f"rm-{'hi' if percent >= 0 else 'lo'}{min(3, int(abs(percent) // 5))}", f"{text}: {percent:+.1f} %"
        else:
            css, title = "rm-none", f"{text}: no value"
        parts.append(f'<path class="{css}" d="{ring_path(map_frame, subbasins[name])}"><title>{esc(title)}</title></path>')
    return f'<svg class="chart" viewBox="0 0 {c(MAP_W)} {c(map_frame.height)}" role="img" aria-label="{esc(label)}">' + "".join(parts) + "</svg>"


BANNER_STYLE = """
.banner{border-radius:10px;padding:14px 18px;margin:0 0 16px;border:2px solid}
.banner b{display:block;font-family:"Source Serif 4",Georgia,serif;font-size:1.5rem;font-weight:600;line-height:1.2}
.banner span{font-size:.95rem}
.banner.green{background:var(--good-bg);color:var(--good);border-color:var(--good)}
.banner.amber{background:var(--warn-bg);color:var(--warn);border-color:var(--warn)}
.banner.red{background:var(--bad-bg);color:var(--bad);border-color:var(--bad)}
"""
"""The style of a run's banner, for a template's page."""


def banner(state: str, headline: str, detail: str) -> str:
    """Return a page's status banner.

    Parameters
    ----------
    state : str
        The banner's class: ``red``, ``amber`` or ``green``.
    headline : str
        The headline.
    detail : str
        The line under it.

    Returns
    -------
    str
        The element.
    """
    return f'<div class="banner {esc(state)}" role="status"><b>{esc(headline)}</b><span>{esc(detail)}</span></div>'


_HEADING = re.compile(r'(<article class="card[^"]*"(?: id="([^"]+)")?>\s*)?<(h[23])((?:\s+[a-z-]+="[^"]*")*)>(.*?)</\3>', re.DOTALL)
_ID = re.compile(r'\sid="([^"]+)"')

CONTENTS_STYLE = """
html{scroll-behavior:smooth}
@media (prefers-reduced-motion: reduce){html{scroll-behavior:auto}}
h2[id],h3[id],article[id]{scroll-margin-top:14px}
a.self{color:inherit;text-decoration:none}
a.self:hover{text-decoration:underline}
a.self:hover::after{content:" #";color:var(--muted);font-weight:400}
.contents{position:fixed;z-index:5;right:max(12px,env(safe-area-inset-right,0px));bottom:calc(12px + env(safe-area-inset-bottom,0px));background:var(--surface);
border:1px solid var(--rule);border-radius:10px;padding:6px 12px;font-size:.84rem;width:auto;max-width:min(300px,calc(100vw - 24px));max-height:70vh;overflow:auto;
box-shadow:0 2px 10px var(--rule)}
.contents>summary{font-weight:600;padding:4px 0;cursor:pointer}
.contents nav{display:flex;flex-direction:column;gap:1px;padding:4px 0 8px}
.contents a{display:block;text-decoration:none;color:var(--ink);padding:3px 8px;border-radius:6px;border-left:2px solid transparent;overflow-wrap:anywhere}
.contents a:hover{background:var(--surface-2)}
.contents a.c1{font-weight:600;margin-top:6px}
.contents a.c2{padding-left:18px;color:var(--muted)}
.contents a.c3{padding-left:30px;color:var(--muted);font-size:.78rem}
.contents a.here{border-left-color:var(--link);color:var(--link);background:var(--surface-2)}
.contents details.leaves>summary{padding:2px 8px 2px 18px;color:var(--muted);cursor:pointer;font-size:.78rem}
@media (min-width:1120px){
body:has(.contents[open]){padding-left:270px}
.contents{top:calc(12px + env(safe-area-inset-top,0px));left:max(12px,env(safe-area-inset-left,0px));right:auto;bottom:auto;width:246px;max-width:none;
max-height:calc(100vh - 24px - env(safe-area-inset-top,0px));box-shadow:none}
.contents:not([open]){width:auto}
}
"""
"""The style of a page's linked headings and contents panel."""

CONTENTS_SCRIPT = (
    "<script>(()=>{const p=document.querySelector('.contents');if(!p)return;const w=()=>innerWidth<1120;if(w())p.open=false;"
    "const l=[...p.querySelectorAll('a')],m=new Map(l.map(a=>[a.getAttribute('href').slice(1),a]));"
    "l.forEach(a=>a.addEventListener('click',()=>{if(w())p.open=false}));"
    "if(!('IntersectionObserver'in window))return;"
    "const o=new IntersectionObserver(e=>{for(const x of e){if(!x.isIntersecting)continue;const a=m.get(x.target.id);if(!a)continue;"
    "l.forEach(k=>k.classList.remove('here'));a.classList.add('here');const d=a.closest('details.leaves');p.querySelectorAll('details.leaves').forEach(k=>{k.open=k===d});"
    "a.scrollIntoView({block:'nearest'})}},{rootMargin:'0px 0px -82% 0px'});"
    "m.forEach((a,i)=>{const t=document.getElementById(i);if(t)o.observe(t)})})();</script>"
)
"""Marks the section in view. The page works without it: only the highlight is lost."""


def linked_contents(body: str, leaves: str = "locations") -> tuple[str, str]:
    """Return a page's contents panel and its body with every heading linked to itself.

    ``h2`` headings are the top level and ``h3`` the sections; an ``h3`` inside a card is a leaf, folded under its section. A heading with no id gets one from its
    text, so every section can be linked to. A leaf that repeats its section's title is left out of the panel.

    Parameters
    ----------
    body : str
        The page's body.
    leaves : str, optional
        What a folded group of leaves counts. Default ``locations``.

    Returns
    -------
    tuple of str
        The contents panel and the body with its headings linked.
    """
    used = set(_ID.findall(body))
    entries: list[list] = []

    def unique(text: str) -> str:
        base, n, name = slug(text) or "section", 1, slug(text) or "section"
        while name in used:
            n += 1
            name = f"{base}-{n}"
        used.add(name)
        return name

    def replace(match: re.Match) -> str:
        article, article_id, tag, attributes, inner = match.groups()
        title = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
        found = _ID.search(attributes)
        if article is not None:
            target = article_id or (found.group(1) if found else None)
            added = "" if target else None
            if target is None:
                target = unique(title)
                added = f' id="{target}"'
            level = 3
        else:
            target = found.group(1) if found else unique(title)
            added = "" if found else f' id="{target}"'
            level = 1 if tag == "h2" else 2
        entries.append([level, target, title])
        return f'{article or ""}<{tag}{attributes}{added}><a class="self" href="#{target}">{inner}</a></{tag}>'

    linked = _HEADING.sub(replace, body)
    parts, folded = [], []

    def flush() -> None:
        if folded:
            parts.append(f'<details class="leaves"><summary>{len(folded)} {esc(leaves)}</summary>' + "".join(folded) + "</details>")
            folded.clear()

    previous = ""
    for level, target, title in entries:
        if level == 3:
            if title != previous:
                folded.append(f'<a class="c3" href="#{target}">{esc(title)}</a>')
            continue
        flush()
        parts.append(f'<a class="c{level}" href="#{target}">{esc(title)}</a>')
        previous = title
    flush()
    return f'<details class="contents" open><summary>Contents</summary><nav aria-label="Report contents">{"".join(parts)}</nav></details>', linked


FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&'
         'family=Source+Serif+4:opsz,wght@8..60,600&display=swap">')
"""The Google Fonts stylesheet; the style block names system fallbacks."""

STYLE = """
:root{--bg:#eaf0ef;--surface:#fbfdfc;--surface-2:#f1f5f4;--ink:#13242c;--muted:#56686f;--rule:#cbd7d8;
--mod:#1b5d8f;--mod2:#8a3a9e;--obs:#b5650f;--obs-light:#ddb67f;--grid:#dbe4e5;--plot:#f6f9f9;--forcing:#4f7f73;
--good:#22704a;--good-bg:#dcefe3;--warn:#87600a;--warn-bg:#f6ebcb;--bad:#a1322a;--bad-bg:#f6dcd8;--none-bg:#e6ebec;
--link:#165580;color-scheme:light}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#0d181d;--surface:#14232a;--surface-2:#192c34;
--ink:#e1ebec;--muted:#9bb0b6;--rule:#2a3e46;--mod:#6db0e8;--mod2:#d39ae6;--obs:#eaa64c;--obs-light:#80653d;--grid:#22363e;--plot:#112027;
--forcing:#7fb5a6;--good:#80d3a3;--good-bg:#173627;--warn:#e9c460;--warn-bg:#3a3014;--bad:#f1938a;--bad-bg:#43211d;
--none-bg:#22343b;--link:#8cc6f0;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0d181d;--surface:#14232a;--surface-2:#192c34;--ink:#e1ebec;--muted:#9bb0b6;--rule:#2a3e46;
--mod:#6db0e8;--mod2:#d39ae6;--obs:#eaa64c;--obs-light:#80653d;--grid:#22363e;--plot:#112027;--forcing:#7fb5a6;--good:#80d3a3;
--good-bg:#173627;--warn:#e9c460;--warn-bg:#3a3014;--bad:#f1938a;--bad-bg:#43211d;--none-bg:#22343b;--link:#8cc6f0;
color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Source Sans 3","Segoe UI",system-ui,-apple-system,sans-serif;
font-size:16px;line-height:1.5;-webkit-text-size-adjust:100%}
.page{max-width:1680px;margin:0 auto;padding-block:20px 48px;padding-left:max(16px,env(safe-area-inset-left,0px));
padding-right:max(16px,env(safe-area-inset-right,0px))}
h1,h2,h3{font-family:"Source Serif 4",Georgia,"Times New Roman",serif;line-height:1.2;margin:0}
h1{font-size:1.75rem;font-weight:600}h2{font-size:1.35rem;font-weight:600;margin:32px 0 10px}
h3{font-size:1.1rem;font-weight:600}
p{margin:8px 0}a{color:var(--link)}small{color:var(--muted);font-size:.78rem}
.eyebrow,.kind{text-transform:uppercase;letter-spacing:.08em;font-size:.72rem;color:var(--muted);margin:0 0 4px}
.lede{font-size:1.05rem;color:var(--ink)}
.note{font-size:.82rem;color:var(--muted)}
details>summary{cursor:pointer;font-weight:600;padding:6px 0}
.what{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:6px 14px;margin-top:14px}
.facts{margin:4px 0 8px}.facts>div{padding:6px 0;border-top:1px solid var(--rule)}
.facts dt{font-size:.75rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.facts dd{margin:2px 0 0;font-size:.9rem;overflow-wrap:anywhere}
nav.toc{margin:16px 0 0;display:flex;flex-wrap:wrap;gap:6px}
nav.toc a{font-size:.82rem;text-decoration:none;background:var(--surface);border:1px solid var(--rule);border-radius:999px;
padding:3px 10px;color:var(--ink)}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:10px 0;border:1px solid var(--rule);border-radius:8px;
background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:.84rem;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;text-align:left;border-bottom:1px solid var(--rule);vertical-align:top;white-space:nowrap}
thead th{background:var(--surface-2);font-weight:600;font-size:.78rem;color:var(--muted)}
tbody th{font-weight:600}tbody th small,td small{display:block;font-weight:400}
td.n,th.n{text-align:right}
table.wrap td,table.wrap th{white-space:normal;min-width:9rem;overflow-wrap:anywhere}
table.summary td small{display:inline;margin-left:4px}
.chip{display:inline-block;min-width:3.2em;text-align:center;padding:1px 7px;border-radius:999px;font-weight:600;
font-size:.82rem;font-variant-numeric:tabular-nums}
.chip.good{background:var(--good-bg);color:var(--good)}.chip.warn{background:var(--warn-bg);color:var(--warn)}
.chip.bad{background:var(--bad-bg);color:var(--bad)}.chip.none{background:var(--none-bg);color:var(--muted)}
.branch-title{font-size:1.05rem;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;font-family:inherit;
margin:28px 0 8px;border-bottom:2px solid var(--rule);padding-bottom:4px}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:14px;margin:12px 0}
.card .sub{margin:2px 0 0;font-size:.82rem;color:var(--muted);overflow-wrap:anywhere}
.card.pool{border-left:4px solid var(--mod)}
.stats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 12px;margin:12px 0}
.stat dt{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.stat dd{margin:1px 0 0;font-variant-numeric:tabular-nums;font-weight:600}
.stat dd small{font-weight:400}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:12px}
figure{margin:8px 0}figcaption{font-size:.85rem;font-weight:600;margin-bottom:2px}
.legend{list-style:none;padding:0;margin:4px 0;display:flex;flex-wrap:wrap;gap:4px 12px;font-size:.78rem;color:var(--muted)}
.legend li{display:flex;align-items:center;gap:4px}
svg.key{width:12px;height:12px;flex:none}svg.key.wide{width:18px}
svg.chart{display:block;width:100%;height:auto;max-height:78vh;max-width:980px}
.page p,.page .lede,.page ul.list,.page .note{max-width:80ch}
.chart .plot{fill:var(--plot);stroke:var(--rule);stroke-width:1}
.chart .grid{stroke:var(--grid);stroke-width:1;fill:none}.chart .grid.minor{stroke-dasharray:2 3;stroke-width:.7}
.chart .tick{fill:var(--muted);font-size:10px;font-family:"Source Sans 3","Segoe UI",system-ui,sans-serif;
font-variant-numeric:tabular-nums}
.chart .pnote{font-style:italic;fill:var(--ink)}
.chart .axis{fill:var(--muted);font-size:10.5px;font-family:"Source Sans 3","Segoe UI",system-ui,sans-serif}
.m-mod{fill:var(--mod);stroke:var(--surface);stroke-width:.6}
.m-mod2{fill:var(--mod2);stroke:var(--surface);stroke-width:.6}
.m-obs{fill:var(--obs);stroke:var(--surface);stroke-width:.6}
.m-full{fill:var(--obs-light);stroke:none}
.m-pre{fill:var(--surface);stroke:var(--obs-light);stroke-width:1.2}
.ln-all{stroke:var(--mod);stroke-width:1;stroke-dasharray:1.5 2;opacity:.8}
.ln-paired{stroke:var(--mod);stroke-width:2}
.ln-all2{stroke:var(--mod2);stroke-width:1;stroke-dasharray:4 2 1 2;opacity:.8}
.ln-paired2{stroke:var(--mod2);stroke-width:1.6;stroke-dasharray:7 2 1.5 2}
.ln-obs{stroke:var(--obs);stroke-width:1.6;stroke-dasharray:5 3}
.bar-mod{fill:var(--mod);opacity:.85}
.bar-mod2{fill:var(--mod2);opacity:.85}
.rv{display:inline-flex;align-items:center;gap:3px;margin-right:6px}.rv svg.key{width:10px;height:10px}
th.run{white-space:nowrap}th.run svg.key{width:10px;height:10px;vertical-align:-1px;margin-right:3px}
th.group{text-align:center;border-bottom:1px solid var(--rule)}
.bar-forcing{fill:var(--forcing)}
.hero{display:grid;grid-template-columns:1fr;gap:8px;margin:12px 0}
.hero>div{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:10px 14px}
.hero .big{display:block;font-family:"Source Serif 4",Georgia,serif;font-size:1.6rem;font-weight:600;
font-variant-numeric:tabular-nums}
.hero span:not(.big){font-size:.82rem;color:var(--muted)}
.list{padding-left:20px}.list li{margin:6px 0;overflow-wrap:anywhere}
p,dd,figcaption{overflow-wrap:anywhere}
table.summary tbody th{white-space:normal;min-width:9.5rem}
details.sub{margin-top:8px}details.sub summary{font-size:.88rem}
.vd{fill:none;stroke-width:1.6}.vd-r{stroke:var(--mod)}.vd-r2{stroke:var(--mod2)}.vd-a02{stroke-dasharray:5 3}
.vd-b10{fill:var(--good-bg)}.vd-b20{fill:var(--warn-bg)}
.vd-one{fill:none;stroke:var(--ink);stroke-width:1;stroke-dasharray:3 2;opacity:.55}
.card.regression{border-left:4px solid var(--obs)}
.note.warn{color:var(--warn)}
table.conf td.members,table.conf td.knobs{white-space:normal;min-width:8rem;overflow-wrap:anywhere}
table.conf td.members small{display:block}
code{font-size:.85em;overflow-wrap:anywhere}
@media (min-width:640px){.stats{grid-template-columns:repeat(4,minmax(0,1fr))}
.hero{grid-template-columns:repeat(3,1fr)}h1{font-size:2.1rem}}
"""
"""The page style: every color a token, redefined for dark mode."""
