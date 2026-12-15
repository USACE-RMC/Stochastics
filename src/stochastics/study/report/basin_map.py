"""Draw a basin map as inline SVG, plain or rated, from a map document.

``basin_map_svg`` turns a map document into one HTML block: a style block, an ``<svg>`` fitted to the
watershed with north up, and its legend. A map document is a JSON object of rings in a planar canvas whose
unit is the US survey foot, north up: ``boundary`` (the watershed's rings), ``subbasins`` (a name to its
rings) and, optionally, ``domain`` (the transposition domain's rings), ``lakes``, ``elements`` (a basin
model's schematic: a line from each element to its downstream element, reaches drawn heavier, dams across
their flow line) and ``gages`` (each symbol linking to its report card). ``map_document`` builds one from a
study's own polygon files, read as Stochastics' ``geometry`` step reads them and reprojected onto a
transverse Mercator centred on the watershed, so north is up at the basin.

With ``ratings`` the block becomes a model-quality view: every gage symbol and every sub-basin is coloured
by a rating class of the percent error of one metric in one phase, chosen with CSS-only radio tabs (no
script). The metrics and phases are the caller's: by default peak, 3-day and their worse against the
phases after and before a calibration, and a storm-transposition page passes its references and AEPs.
Everything is drawn once; the tabs only switch classes, so the block stays small. The same inputs give the
same bytes.

Rating classes (the USGS discharge-measurement rating names, thresholds widened for model error):

=========== ====== ======================
Class       Letter Absolute percent error
=========== ====== ======================
Excellent   E      at most 5
Good        G      above 5, at most 10
Fair        F      above 10, at most 20
Poor        P      above 20
No observed –      no value
=========== ====== ======================

The view's thresholds are model-error bands, not the USGS measurement criteria.

With ``regression`` a sub-basin whose node has no observed rating is rated instead by how many of its
modeled annual-peak quantiles fall inside the 90 % prediction intervals of the USGS regional regression
(``pi_class``: all inside, at least half, fewer than half), and drawn with a dashed outline in the class
colour (the same in every view) and its own legend entry, so it never reads as a gage rating.

With ``subbasin_ratings`` every sub-basin is graded on its own, on the same scale and in the same views as
the gages: by the gage it holds, or against the regional equations (``regional``, drawn with a dashed
outline), and a sub-basin with no reference stays "No observed". The gages inside sub-basins are drawn when
``interior`` asks for them.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from stochastics.study.report.charts import MapFrame as _Frame
from stochastics.study.report.charts import ring_path as _path

__all__ = [
    "CLUSTER_COLORS", "DAM_STEP", "DEFAULT_TITLE", "GAGE_SIZE", "INFLOW_MIN", "KINDS", "KIND_SHORT", "METRICS", "NO_RATING", "PAD", "PAD_RIGHT", "PHASES",
    "PI_CLASSES", "RATING_CLASSES", "SCALE_BAR_MILES", "TOKENS_DARK", "TOKENS_LIGHT", "W", "basin_map_svg", "c", "downstream_clusters", "esc", "load_map",
    "map_document", "pi_class", "rating_class", "slug",
]

METRICS = (("worst", "Worst"), ("peak", "Peak"), ("3day", "3-day"))
"""The default rated metrics in tab order: key and label."""

PHASES = (("after", "After"), ("before", "Before"))
"""The default rated phases in tab order: key and label."""

_METRIC_CODES = {"worst": "w", "peak": "p", "3day": "3"}
"""The class code of each default metric; any other metric's key is its code."""

_PHASE_CODES = {"after": "a", "before": "b"}
"""The class code of each default phase; any other phase's key is its code."""

RATING_CLASSES = (
    ("e", "E", "Excellent", 5.0),
    ("g", "G", "Good", 10.0),
    ("f", "F", "Fair", 20.0),
    ("p", "P", "Poor", math.inf),
)
"""Rating classes: CSS key, letter, name and the largest absolute percent error of the class."""

NO_RATING = ("n", "–", "No observed")
"""The class of a missing value."""

PI_CLASSES = (
    ("g", "I", "inside the 90 % prediction intervals", 1.0),
    ("f", "H", "at least half inside the 90 % prediction intervals", 0.5),
    ("p", "O", "mostly outside the 90 % prediction intervals", 0.0),
)
"""Regression-containment classes: CSS key, letter, name and the smallest inside fraction of the class."""

KINDS = (
    ("usgs", "USGS stream gage"),
    ("usace_inflow", "USACE computed inflow"),
    ("usace_release", "USACE reported release"),
    ("pool", "Lake level"),
)
"""Gage kinds in legend order."""

KIND_SHORT = {"usgs": "", "usace_inflow": "inflow", "usace_release": "release", "pool": "lake level"}
"""The kind word of the gage key (USGS gages show their site number instead)."""

W = 360.0
"""The viewBox width; at phone width one unit is about one CSS pixel."""

PAD = 10.0
"""The margin around the watershed in viewBox units."""

PAD_RIGHT = 40.0
"""The right margin, wider so the labels of the outlet gages fit."""

GAGE_SIZE = 4.6
"""The gage symbol half-size in viewBox units."""

CLUSTER_COLORS = 8
"""The categorical palette size of the sub-basin groups."""

DAM_STEP = 6.5
"""The screen distance of a dam's release (downstream) and lake-level (upstream) symbols from it."""

INFLOW_MIN = 13.0
"""The smallest screen distance of an inflow symbol from its dam (nearer inflow points are pushed upstream along the dam's flow line)."""

SCALE_BAR_MILES = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
"""The lengths a scale bar may take, miles: the longest that spans at most ``_SCALE_BAR_SHARE`` of the map's width."""

_SCALE_BAR_SHARE = 0.3
"""The largest share of the drawn width a scale bar spans."""

DEFAULT_TITLE = "Watershed and sub-basins"
"""The map's accessible title when the caller names none."""

_FEET_PER_METRE = 1200.0 / 3937.0
"""Metres per US survey foot."""


def slug(text: str) -> str:
    """Return an HTML id from a name: lower case, runs of other characters as one hyphen.

    Parameters
    ----------
    text : str
        The name.

    Returns
    -------
    str
        The id.
    """
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def esc(text: object) -> str:
    """Return a value HTML-escaped, quotes included.

    Parameters
    ----------
    text : object
        The value; its ``str``.

    Returns
    -------
    str
        The escaped text.
    """
    return html.escape(str(text), quote=True)


def c(value: float) -> str:
    """Return a viewBox coordinate at one decimal, never ``-0.0``.

    Parameters
    ----------
    value : float
        The coordinate.

    Returns
    -------
    str
        The coordinate as text.
    """
    text = f"{value:.1f}"
    return "0.0" if text == "-0.0" else text


def load_map(path: str | Path) -> dict:
    """Return a map document read from a JSON file.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.

    Returns
    -------
    dict
        The document.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rating_class(error: float | None) -> tuple[str, str, str]:
    """Return the rating class of a percent error.

    The bounds belong to the better class: exactly 5 % is Excellent, 10 % Good, 20 % Fair.

    Parameters
    ----------
    error : float or None
        The percent error; its sign is not read.

    Returns
    -------
    tuple of str
        The CSS key, the letter and the name; ``NO_RATING`` for None and NaN.
    """
    if error is None or not math.isfinite(error):
        return NO_RATING
    magnitude = abs(error)
    for key, letter, name, upper in RATING_CLASSES:
        if magnitude <= upper:
            return key, letter, name
    return RATING_CLASSES[-1][:3]


def pi_class(inside_fraction: float | None) -> tuple[str, str, str]:
    """Return the regression-containment class of the fraction of quantiles inside the prediction intervals.

    Parameters
    ----------
    inside_fraction : float or None
        The fraction of the modeled quantiles inside the intervals.

    Returns
    -------
    tuple of str
        The CSS key, the letter and the name: all inside is the first class, at least half the second, fewer than half the third;
        ``NO_RATING`` for None and NaN.
    """
    if inside_fraction is None or not math.isfinite(inside_fraction):
        return NO_RATING
    for key, letter, name, lower in PI_CLASSES:
        if inside_fraction >= lower - 1e-12:
            return key, letter, name
    return PI_CLASSES[-1][:3]


def _polygon_rings(polygon) -> list[list[tuple[float, float]]]:
    """Return a Stochastics polygon's rings as lists of (x, y) points."""
    return [list(zip(ring.x.tolist(), ring.y.tolist(), strict=True)) for ring in polygon.rings]


def _subbasin_polygons(subbasins: Path, field: str | None) -> list[tuple[str, object]]:
    """Return the sub-basins as (name, polygon): a file's features by ``field``, or a folder's GeoJSON files by name."""
    from stochastics.study.sst_steps.geometry import read_named_polygons, read_polygon

    if Path(subbasins).is_dir():
        return [(file.stem, read_polygon(file)) for file in sorted(Path(subbasins).glob("*.geojson"))]
    return read_named_polygons(Path(subbasins), field or "name")


def map_document(watershed: str | Path, subbasins: str | Path | None = None, subbasin_field: str | None = None, domain: str | Path | None = None) -> dict:
    """Return the map document of a study's own polygons, reprojected for drawing with north up.

    The polygons are read as Stochastics' ``geometry`` step reads them (``stochastics.study.sst_steps.geometry``: a GeoPackage, a GeoJSON
    file or any vector file GDAL reads, onto the catalog's EPSG:5070), then reprojected onto a transverse Mercator centred on the
    watershed's bounding box, in US survey feet rounded to the foot. The centre is rounded to a microdegree, so the same files give the
    same document.

    Parameters
    ----------
    watershed : str or pathlib.Path
        The watershed's polygon file; every feature together.
    subbasins : str or pathlib.Path, optional
        A folder of ``<name>.geojson`` files, or one polygon file whose ``subbasin_field`` labels each feature. Default None: the
        watershed alone, drawn as its own one sub-basin.
    subbasin_field : str, optional
        The attribute that labels a sub-basin file's features. Default ``name``.
    domain : str or pathlib.Path, optional
        The transposition domain's polygon file. Default None, no domain.

    Returns
    -------
    dict
        ``boundary`` (the watershed's rings), ``subbasins`` (a name to its rings, in the file's order; the watershed under its file's
        stem without sub-basins), ``domain`` (rings; only with ``domain``), empty ``lakes``, ``elements`` and ``gages``, ``crs`` (the
        drawing projection, a PROJ string) and ``units``.

    Raises
    ------
    ValueError
        If a file is refused by the readers.
    """
    from pyproj import Transformer
    from stochastics.study.sst_steps.geometry import CATALOG_CRS, read_polygon

    basin = _polygon_rings(read_polygon(Path(watershed)))
    parts = [(name, _polygon_rings(polygon)) for name, polygon in _subbasin_polygons(Path(subbasins), subbasin_field)] if subbasins is not None else []
    outline = _polygon_rings(read_polygon(Path(domain))) if domain is not None else None
    xs = [x for ring in basin for x, _ in ring]
    ys = [y for ring in basin for _, y in ring]
    lon, lat = Transformer.from_crs(CATALOG_CRS, "EPSG:4326", always_xy=True).transform((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)
    crs = f"+proj=tmerc +lat_0={lat:.6f} +lon_0={lon:.6f} +k=1 +x_0=0 +y_0=0 +datum=NAD83 +units=us-ft +no_defs"
    project = Transformer.from_crs(CATALOG_CRS, crs, always_xy=True)

    def drawn(rings: list[list[tuple[float, float]]]) -> list[list[list[int]]]:
        out = []
        for ring in rings:
            x, y = project.transform([p[0] for p in ring], [p[1] for p in ring])
            out.append([[round(u), round(v)] for u, v in zip(x, y, strict=True)])
        return out

    boundary = drawn(basin)
    document = {"version": 1, "crs": crs, "units": "US survey feet", "boundary": boundary,
                "subbasins": {name: drawn(rings) for name, rings in parts} if parts else {Path(watershed).stem: boundary},
                "lakes": [], "elements": {}, "gages": []}
    if outline is not None:
        document["domain"] = drawn(outline)
    return document


def _shape(kind: str, x: float, y: float, cls: str) -> str:
    """Return a gage symbol: triangle (USGS), circle (inflow), square (release), diamond (pool)."""
    if kind == "usgs":
        h = GAGE_SIZE * 1.15
        return (f'<path class="{cls}" d="M{c(x)} {c(y - h)}L{c(x + h)} {c(y + h * .72)}'
                f'L{c(x - h)} {c(y + h * .72)}z"/>')
    if kind == "usace_inflow":
        return f'<circle class="{cls}" cx="{c(x)}" cy="{c(y)}" r="{c(GAGE_SIZE)}"/>'
    if kind == "usace_release":
        s = GAGE_SIZE * .9
        return f'<rect class="{cls}" x="{c(x - s)}" y="{c(y - s)}" width="{c(2 * s)}" height="{c(2 * s)}"/>'
    d = GAGE_SIZE * 1.2
    return f'<path class="{cls}" d="M{c(x)} {c(y - d)}L{c(x + d)} {c(y)}L{c(x)} {c(y + d)}L{c(x - d)} {c(y)}z"/>'


def _key_shape(kind: str, cls: str) -> str:
    """Return a 14-pixel legend key of a gage kind."""
    return (f'<svg class="bm-key" viewBox="-8 -8 16 16" aria-hidden="true">'
            f'{_shape(kind, 0.0, 0.5 if kind == "usgs" else 0.0, cls)}</svg>')


def _layout(frame: _Frame, elements: dict, gages: list[dict]) -> dict:
    """Place the dam bars, the dam gage symbols and the dam labels in viewBox units.

    The flow direction at a dam is the line to its downstream element (the reach's far end when the
    reach starts at the dam). The bar is drawn across it, the release symbol a step downstream, the
    lake-level symbol a step upstream and the computed inflow at the inflow element, pushed upstream
    to ``INFLOW_MIN`` when nearer; the label sits beside the bar on the side facing east.

    Returns
    -------
    dict
        ``gages``: card id -> (x, y); ``dams``: dam -> (bar endpoints, (label point, text anchor)).
    """
    dams: dict[str, tuple] = {}
    flow: dict[str, tuple[float, float, float, float]] = {}
    for name, e in elements.items():
        if e["type"] != "reservoir":
            continue
        x, y = frame(e["x"], e["y"])
        down = elements.get(e["downstream"])
        ux, uy = 0.0, 1.0
        if down is not None:
            tx, ty = frame(down["x"], down["y"])
            if down["type"] == "reach" and "from_x" in down:
                fx, fy = frame(down["from_x"], down["from_y"])
                if math.hypot(fx - x, fy - y) > 1.0:
                    tx, ty = fx, fy
            length = math.hypot(tx - x, ty - y)
            if length > 0:
                ux, uy = (tx - x) / length, (ty - y) / length
        nx, ny = -uy, ux
        if nx < 0 or (nx == 0 and ny < 0):
            nx, ny = -nx, -ny
        bar = ((x - 4.5 * nx, y - 4.5 * ny), (x + 4.5 * nx, y + 4.5 * ny))
        label = ((x + 8.0 * nx, y + 8.0 * ny + 3.0), "start")
        dams[name] = (bar, label)
        flow[name] = (x, y, ux, uy)
    placed: dict[str, tuple[float, float]] = {}
    for gage in gages:
        x, y = frame(gage["x"], gage["y"])
        if gage["dam"] in flow:
            dx, dy, ux, uy = flow[gage["dam"]]
            if gage["kind"] == "usace_release":
                x, y = dx + DAM_STEP * ux, dy + DAM_STEP * uy
            elif gage["kind"] == "pool":
                x, y = dx - DAM_STEP * ux, dy - DAM_STEP * uy
            elif math.hypot(x - dx, y - dy) < INFLOW_MIN:
                x, y = dx - INFLOW_MIN * ux, dy - INFLOW_MIN * uy
        placed[gage["id"]] = (x, y)
    return {"gages": placed, "dams": dams}


def downstream_clusters(map_data: dict, nodes: Sequence[str]) -> dict[str, str]:
    """Return each sub-basin's first node reached going downstream through the document's elements.

    Parameters
    ----------
    map_data : dict
        The map document, with ``elements``.
    nodes : sequence of str
        The nodes.

    Returns
    -------
    dict of str to str
        Sub-basin to node; a sub-basin that reaches none is left out.
    """
    elements = map_data["elements"]
    wanted = set(nodes)
    out = {}
    for name in sorted(map_data["subbasins"]):
        current, seen = name, set()
        while current and current not in wanted and current not in seen and current in elements:
            seen.add(current)
            current = elements[current]["downstream"]
        if current in wanted:
            out[name] = current
    return out


def _gage_rating(gage: dict, ratings: dict) -> dict:
    """Return the metric→phase→error mapping of one gage.

    The gage's card id is looked up first; flow gages then fall back to their element (pools only
    by id, because a lake level is not a flow error).
    """
    if gage["id"] in ratings:
        return ratings[gage["id"]]
    if gage["kind"] != "pool":
        return ratings.get(gage["element"], {})
    return {}


def _node_rating(node: str, gages: list[dict], ratings: dict) -> dict:
    """Return the rating mapping of a cluster node: by element, else its first rated flow gage."""
    if node in ratings:
        return ratings[node]
    for gage in gages:
        if gage["element"] == node and gage["kind"] != "pool" and gage["id"] in ratings:
            return ratings[gage["id"]]
    return {}


def _has_rating(rating: dict) -> bool:
    """Return whether a rating mapping holds any finite value."""
    return any(v is not None and math.isfinite(v) for phases in rating.values() for v in (phases or {}).values())


def _combo(metric: str, phase: str) -> str:
    """Return the class suffix of a (metric, phase) view."""
    return _METRIC_CODES.get(metric, metric) + _PHASE_CODES.get(phase, phase)


def _classes(prefix: str, rating: dict, metrics: Sequence[tuple[str, str]], phases: Sequence[tuple[str, str]]) -> str:
    """Return the per-view rating classes of a rated item (``{prefix}-{view}-{class}``)."""
    out = []
    for metric, _ in metrics:
        for phase, _ in phases:
            value = (rating.get(metric) or {}).get(phase)
            out.append(f"{prefix}-{_combo(metric, phase)}-{rating_class(value)[0]}")
    return " ".join(out)


TOKENS_LIGHT = (
    "--bm-bg:#f7faf9;--bm-land:#e3ebe8;--bm-edge:#ffffff;--bm-boundary:#33474f;--bm-water:#9cc7e4;"
    "--bm-water-edge:#5c97c0;--bm-reach:#2f6f9f;--bm-link:#6c8fa6;--bm-conn:#a3b3b8;--bm-dam:#2a2f33;"
    "--bm-gage:#33474f;--bm-ink:#13242c;--bm-muted:#56686f;--bm-halo:#f7faf9;--bm-on:#ffffff;"
    "--bm-e:#1d6b3c;--bm-g:#5e9a1f;--bm-f:#b06d00;--bm-p:#b8322a;--bm-n:#6e7c82;"
    "--bm-c0:#d6e4f0;--bm-c1:#f1dcc4;--bm-c2:#d9ead3;--bm-c3:#ead6ee;--bm-c4:#f4eec5;--bm-c5:#cfe8e6;"
    "--bm-c6:#f2d4d4;--bm-c7:#dedbf0;")
"""The map tokens of the light theme."""

TOKENS_DARK = (
    "--bm-bg:#12212a;--bm-land:#1b2e36;--bm-edge:#12212a;--bm-boundary:#a9bdc3;--bm-water:#24506e;"
    "--bm-water-edge:#4f8fbd;--bm-reach:#7fbbe8;--bm-link:#5f8ba6;--bm-conn:#4a5f67;--bm-dam:#e8eef0;"
    "--bm-gage:#c9d6da;--bm-ink:#e1ebec;--bm-muted:#9bb0b6;--bm-halo:#12212a;--bm-on:#0d181d;"
    "--bm-e:#3fb871;--bm-g:#b6e07c;--bm-f:#f2b33d;--bm-p:#ff8a7a;--bm-n:#8d9ea4;"
    "--bm-c0:#23415a;--bm-c1:#4a3824;--bm-c2:#26432b;--bm-c3:#41294a;--bm-c4:#463f1c;--bm-c5:#1f4541;"
    "--bm-c6:#4a2a2a;--bm-c7:#332f52;")
"""The map tokens of the dark theme."""


def _style(p: str, rated: bool, grouped: bool, regressed: bool, metrics: Sequence[tuple[str, str]], phases: Sequence[tuple[str, str]],
           domain: bool) -> str:
    """Return the block's style: tokens for both themes, the marks and the view switches."""
    css = [
        f":root{{{TOKENS_LIGHT}}}",
        f'@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{{TOKENS_DARK}}}}}',
        f':root[data-theme="dark"]{{{TOKENS_DARK}}}',
        f"#{p}{{margin:12px 0}}",
        (f"#{p} .bm-fig{{margin:8px 0;background:var(--bm-bg);border:1px solid var(--bm-conn);border-radius:10px;"
         "overflow:hidden}"),
        f"#{p} .bm-scroll{{overflow-x:auto;-webkit-overflow-scrolling:touch;direction:rtl}}",
        f"#{p} svg.bm-svg{{display:block;direction:ltr;width:100%;min-width:520px;height:auto;max-height:82vh;margin:0 auto}}",
        f"#{p} .sb{{fill:var(--bm-land);stroke:var(--bm-edge);stroke-width:.6;stroke-linejoin:round}}",
        f"#{p} .wb{{fill:none;stroke:var(--bm-boundary);stroke-width:1.3;stroke-linejoin:round}}",
        f"#{p} .lk{{fill:var(--bm-water);stroke:var(--bm-water-edge);stroke-width:.5}}",
        f"#{p} .rch{{stroke:var(--bm-reach);stroke-width:1.8;stroke-linecap:round;fill:none}}",
        f"#{p} .lnk{{stroke:var(--bm-link);stroke-width:1;stroke-linecap:round;fill:none}}",
        f"#{p} .con{{stroke:var(--bm-conn);stroke-width:.7;stroke-dasharray:1.5 1.5;fill:none}}",
        f"#{p} .dam{{stroke:var(--bm-dam);stroke-width:3;stroke-linecap:butt}}",
        f"#{p} .gs{{fill:var(--bm-gage);stroke:var(--bm-bg);stroke-width:1.2;stroke-linejoin:round}}",
        f"#{p} .gs.no{{fill:var(--bm-bg);stroke:var(--bm-gage);stroke-width:1.2}}",
        f"#{p} .gs.dg{{fill:var(--bm-bg);stroke:var(--bm-gage);stroke-width:1.2;stroke-dasharray:2 1.4}}",
        (f"#{p} .lbl{{font:600 8px 'Source Sans 3','Segoe UI',system-ui,sans-serif;fill:var(--bm-ink);"
         "paint-order:stroke;stroke:var(--bm-halo);stroke-width:2.4px;stroke-linejoin:round}"),
        (f"#{p} .lt{{font:700 6.4px 'Source Sans 3','Segoe UI',system-ui,sans-serif;fill:var(--bm-on);"
         "text-anchor:middle;dominant-baseline:central;display:none;pointer-events:none}"),
        f"#{p} .small{{font:400 7px 'Source Sans 3','Segoe UI',system-ui,sans-serif;fill:var(--bm-muted)}}",
        f"#{p} .nb{{stroke:var(--bm-ink);stroke-width:1.2}}",
        f"#{p} a:focus-visible .gs,#{p} a:hover .gs{{stroke:var(--bm-ink)}}",
        (f"#{p} .bm-legend{{list-style:none;padding:0;margin:6px 0;display:flex;flex-wrap:wrap;gap:4px 14px;"
         "font-size:.8rem;color:var(--bm-muted)}"),
        f"#{p} .bm-legend li{{display:flex;align-items:center;gap:5px}}",
        f"#{p} svg.bm-key{{width:14px;height:14px;flex:none;overflow:visible}}",
        f"#{p} .bm-r{{position:absolute;opacity:0;width:1px;height:1px;pointer-events:none}}",
        f"#{p} .bm-tabs{{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:6px 0}}",
        (f"#{p} .bm-tabs>span{{font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;"
         "color:var(--bm-muted);min-width:4.2em}"),
        (f"#{p} .bm-tabs label{{font-size:.85rem;padding:4px 12px;border:1px solid var(--bm-conn);"
         "border-radius:999px;cursor:pointer;color:var(--bm-ink);background:var(--bm-bg);min-height:32px;"
         "display:inline-flex;align-items:center}"),
        f"#{p} table.bm-th{{border-collapse:collapse;font-size:.8rem;margin:6px 0;width:auto}}",
        (f"#{p} table.bm-th td,#{p} table.bm-th th{{padding:3px 8px;border-bottom:1px solid var(--bm-conn);"
         "text-align:left;white-space:nowrap}"),
        (f"#{p} .bm-chip{{display:inline-flex;align-items:center;justify-content:center;width:1.5em;"
         "height:1.5em;border-radius:50%;color:var(--bm-on);font-weight:700;font-size:.78rem}"),
    ]
    if domain:
        css.append(f"#{p} .dm{{fill:var(--bm-bg);stroke:var(--bm-boundary);stroke-width:1;stroke-dasharray:4 3}}")
    for key, _, _, _ in RATING_CLASSES + (NO_RATING + (0.0,),):
        css.append(f"#{p} .bm-chip.{key}{{background:var(--bm-{key})}}")
    css.append(f"#{p} .sb.rgo{{stroke:var(--bm-ink);stroke-width:.9;stroke-dasharray:3 1.6}}")
    css.append(f"#{p} .rgk{{fill:none;stroke:var(--bm-ink);stroke-width:1.5;stroke-dasharray:3 1.6}}")
    if regressed:
        css.append(f"#{p} .sb.rg{{stroke-width:1.5;stroke-dasharray:3 1.6;fill-opacity:.18}}")
        for key, _, _, _ in RATING_CLASSES:
            css.append(f"#{p} .sb.rg-{key}{{fill:var(--bm-{key});stroke:var(--bm-{key})}}")
    if grouped:
        rule = f"#{p}-m-groups:checked~.bm-fig " if rated else f"#{p} "
        for i in range(CLUSTER_COLORS):
            css.append(f"{rule}.c{i}{{fill:var(--bm-c{i})}}")
    if rated:
        for metric, _ in metrics:
            for phase, _ in phases:
                v = _combo(metric, phase)
                sel = f"#{p}-m-{metric}:checked~#{p}-ph-{phase}:checked~"
                css.append(f"{sel}.bm-fig .t-{v}{{display:inline}}")
                for key, _, _, _ in RATING_CLASSES + (NO_RATING + (0.0,),):
                    css.append(f"{sel}.bm-fig .s-{v}-{key}{{fill:var(--bm-{key});fill-opacity:.3}}")
                    css.append(f"{sel}.bm-fig .g-{v}-{key}{{fill:var(--bm-{key})}}")
                    css.append(f"{sel}details .k-{v}-{key}{{background:var(--bm-{key})}}")
                css.append(f"{sel}details .t-{v}{{display:inline}}")
        tabs = [m for m, _ in metrics] + (["groups"] if grouped else [])
        for metric in tabs:
            css.append(f"#{p}-m-{metric}:checked~.bm-tabs label[for={p}-m-{metric}]"
                       "{background:var(--bm-ink);color:var(--bm-bg);border-color:var(--bm-ink)}")
            css.append(f"#{p}-m-{metric}:focus-visible~.bm-tabs label[for={p}-m-{metric}]"
                       "{outline:2px solid var(--bm-reach);outline-offset:2px}")
        for phase, _ in phases:
            css.append(f"#{p}-ph-{phase}:checked~.bm-tabs label[for={p}-ph-{phase}]"
                       "{background:var(--bm-ink);color:var(--bm-bg);border-color:var(--bm-ink)}")
            css.append(f"#{p}-ph-{phase}:focus-visible~.bm-tabs label[for={p}-ph-{phase}]"
                       "{outline:2px solid var(--bm-reach);outline-offset:2px}")
        if grouped:
            css.append(f"#{p}-m-groups:checked~.bm-tabs.ph{{opacity:.45}}")
            css.append(f"#{p}-m-groups:checked~.bm-fig .lt{{display:none}}")
        css.append(f"#{p} .bm-keys{{font-size:.82rem;columns:2 10rem;column-gap:16px;padding:0;margin:6px 0;"
                   "list-style:none}")
        css.append(f"#{p} .bm-keys li{{break-inside:avoid;display:flex;align-items:center;gap:6px;padding:2px 0}}")
        css.append(f"#{p} .bm-keys .bm-chip{{background:var(--bm-n)}}")
        css.append(f"#{p} .bm-keys .lt{{display:none;position:static}}")
    return "<style>" + "".join(css) + "</style>"


def _scale_miles(frame: _Frame) -> float:
    """Return the longest of ``SCALE_BAR_MILES`` that spans at most ``_SCALE_BAR_SHARE`` of the drawn width, or the shortest."""
    room = _SCALE_BAR_SHARE * (W - PAD - PAD_RIGHT)
    fitting = [miles for miles in SCALE_BAR_MILES if miles * 5280 * frame.scale <= room]
    return fitting[-1] if fitting else SCALE_BAR_MILES[0]


def basin_map_svg(map_data: dict, *, clusters: dict[str, str] | None = None,
                  ratings: dict[str, dict[str, dict[str, float | None]]] | None = None,
                  anchors: dict[str, str] | None = None, id_prefix: str = "bm",
                  regression: dict[str, float] | None = None, phase_labels: dict[str, str] | None = None,
                  subbasin_ratings: dict[str, dict[str, dict[str, float | None]]] | None = None,
                  regional: set[str] | frozenset[str] = frozenset(), interior: bool = False,
                  diagnostic: set[str] | frozenset[str] = frozenset(), title: str = DEFAULT_TITLE,
                  label_placement: Mapping[str, tuple[float, float, str] | None] | None = None, scale_miles: float | None = None,
                  metrics: Sequence[tuple[str, str]] = METRICS, phases: Sequence[tuple[str, str]] = PHASES,
                  tab_titles: tuple[str, str] = ("Metric", "Phase"), note: str | None = None, show_domain: bool = False,
                  subbasin_titles: Mapping[str, str] | None = None) -> str:
    """Return the basin map as one HTML block: style, optional view tabs, ``<svg>`` and legend.

    Parameters
    ----------
    map_data : dict
        The map document (``load_map`` or ``map_document``). ``lakes``, ``elements`` and ``gages`` may be absent.
    clusters : dict of str to str, optional
        Sub-basin → the gaged element (cluster node) it drains to. Without ``ratings`` the
        sub-basins are shaded by group; with ``ratings`` each is filled by its node's rating and a
        "Groups" tab shows the groups.
    ratings : dict, optional
        Key → metric → phase → percent error or ``None``. A key is a gage's card id (``usgs-west-fork-j010``) or an element name;
        flow gages fall back from their id to their element, lake levels are rated only by id. An empty mapping rates the sub-basins
        of ``subbasin_ratings`` alone.
    anchors : dict of str to str, optional
        Card id or element → the HTML id the gage links to; default the card id of the map
        document (``slug(f"{kind}-{element}")``, the report's card-id rule).
    id_prefix : str
        The block's HTML id and the prefix of its radio ids (unique per page).
    regression : dict of str to float, optional
        Sub-basin → fraction of its modeled quantiles inside the USGS regional regression's 90 %
        prediction intervals (``pi_class``). Used only
        with ``ratings``, for a sub-basin whose node has no observed rating: it is filled by that
        rating's class in every view, drawn with a dashed outline and keyed in the legend as rated
        against the regional regression.
    phase_labels : dict of str to str, optional
        Tab labels of the phases when they compare something other than ``phases`` names, for example two storm-transposition
        configurations; default the labels of ``phases``.
    subbasin_ratings : dict, optional
        Sub-basin → metric → phase → percent error: each sub-basin's own grade, in place of its node's and of ``regression``. Used only with ``ratings``.
    regional : set of str, optional
        The sub-basins of ``subbasin_ratings`` graded against the regional equations: a dashed outline in every view.
    interior : bool, optional
        Draw the gages inside sub-basins (the map document marks them ``interior``); default False.
    diagnostic : set of str, optional
        The site numbers of the gages reported but not graded: an open, unrated mark, named so in its tooltip and the key.
    title : str, optional
        The map's accessible title. Default ``DEFAULT_TITLE``.
    label_placement : mapping, optional
        A gage label → its label's offset from the labelled point (dx, dy in viewBox units, text anchor), or None for no label (a USGS
        gage beside a labelled dam); USGS labels default to the right, dam labels beside the bar.
    scale_miles : float, optional
        The scale bar's length, miles. Default the longest of ``SCALE_BAR_MILES`` that spans at most three tenths of the map's width.
    metrics, phases : sequence of tuple of str, optional
        The rated views' two tab rows, (key, label) each, in tab order; the first of each is selected. Default ``METRICS`` and ``PHASES``.
    tab_titles : tuple of str, optional
        The titles of the two tab rows. Default ``("Metric", "Phase")``.
    note : str, optional
        The rated view's note under the rating table, as text. Default the gage-grading note.
    show_domain : bool, optional
        Draw the document's ``domain`` outline under the watershed and fit the map to both. Default False.
    subbasin_titles : mapping of str to str, optional
        A sub-basin's tooltip in place of its name. Default none.

    Returns
    -------
    str
        The HTML block.
    """
    p = id_prefix
    anchors = anchors or {}
    placements = label_placement or {}
    rated = ratings is not None
    grouped = bool(clusters)
    regression = regression or {}
    regressed = False
    domain = map_data.get("domain") if show_domain else None
    frame = _Frame(map_data["boundary"] + domain if domain else map_data["boundary"])
    height = frame.height
    gages = [g for g in map_data.get("gages", []) if interior or not g.get("interior")]
    elements = map_data.get("elements", {})
    lakes = map_data.get("lakes", [])

    nodes = sorted(set(clusters.values())) if grouped else []
    node_color = {n: i % CLUSTER_COLORS for i, n in enumerate(nodes)}

    parts: list[str] = []
    if domain:
        parts.append(f'<path class="dm" fill-rule="evenodd" d="{_path(frame, domain)}"><title>Transposition domain</title></path>')
    for name in sorted(map_data["subbasins"]):
        d = _path(frame, map_data["subbasins"][name])
        if not d:
            continue
        cls = ["sb"]
        node = clusters.get(name) if grouped else None
        if node is not None:
            cls.append(f"c{node_color[node]}")
        title_text = (subbasin_titles or {}).get(name, name) if node is None else f"{name} → {node}"
        if rated and subbasin_ratings is not None:
            cls.append(_classes("s", subbasin_ratings.get(name, {}), metrics, phases))
            if name in regional:
                cls.append("rgo")
                title_text += " · graded against the regional equations"
        elif rated:
            node_rating = _node_rating(node, gages, ratings) if node else {}
            value = regression.get(name)
            if not _has_rating(node_rating) and value is not None and math.isfinite(value):
                key, letter, label = pi_class(value)
                cls.append(f"rg rg-{key}")
                title_text += (f" · rated against the regional regression (no gage): {letter}, {label} "
                               f"({100 * value:.0f} % of quantiles inside)")
                regressed = True
            else:
                cls.append(_classes("s", node_rating, metrics, phases))
        parts.append(f'<path class="{" ".join(cls)}" d="{d}"><title>{esc(title_text)}</title></path>')
    for lake in lakes:
        parts.append(f'<path class="lk" d="{_path(frame, lake["rings"])}"><title>{esc(lake["name"].title())}'
                     "</title></path>")
    parts.append(f'<path class="wb" d="{_path(frame, map_data["boundary"])}"/>')

    lines = {"con": [], "lnk": [], "rch": []}
    for name in sorted(elements):
        e = elements[name]
        x, y = frame(e["x"], e["y"])
        if e["type"] == "reach" and "from_x" in e:
            fx, fy = frame(e["from_x"], e["from_y"])
            lines["rch"].append(f"M{c(fx)} {c(fy)}L{c(x)} {c(y)}")
        down = elements.get(e["downstream"]) if e["downstream"] else None
        if down is None:
            continue
        if down["type"] == "reach" and "from_x" in down:
            tx, ty = frame(down["from_x"], down["from_y"])
        else:
            tx, ty = frame(down["x"], down["y"])
        if (c(tx), c(ty)) == (c(x), c(y)):
            continue
        kind = "con" if e["type"] == "subbasin" else "lnk"
        lines[kind].append(f"M{c(x)} {c(y)}L{c(tx)} {c(ty)}")
    for kind in ("con", "lnk", "rch"):
        if lines[kind]:
            parts.append(f'<path class="{kind}" d="{"".join(lines[kind])}"/>')

    layout = _layout(frame, elements, gages)
    for name, (bar, _) in sorted(layout["dams"].items()):
        (ax, ay), (bx, by) = bar
        parts.append(f'<path class="dam" d="M{c(ax)} {c(ay)}L{c(bx)} {c(by)}"><title>{esc(name)} dam</title></path>')

    def href(gage: dict) -> str:
        return anchors.get(gage["id"], anchors.get(gage["element"], gage["id"]))

    def place(gage: dict) -> tuple[float, float]:
        return layout["gages"][gage["id"]]

    symbols, labels, keys = [], [], []
    kind_names = dict(KINDS)
    for gage in gages:
        x, y = place(gage)
        reported = gage["site"] in diagnostic
        rating = _gage_rating(gage, ratings) if rated and not reported else {}
        cls = "gs" + (" dg" if reported else "" if gage["observed"] else " no") + (" " + _classes("g", rating, metrics, phases) if rated and gage["observed"] and not reported else "")
        tooltip = f"{kind_names[gage['kind']]}: {gage['label']} ({gage['element']})"
        if gage["site"]:
            tooltip = f"{kind_names[gage['kind']]} {gage['site']}: {gage['station']}"
        if not gage["observed"]:
            tooltip += ", no observed record"
        if reported:
            tooltip += ", diagnostic, not graded"
        letters = []
        if rated and not reported:
            ly = y + (GAGE_SIZE * .3 if gage["kind"] == "usgs" else 0.0)
            for metric, _ in metrics:
                for phase, _ in phases:
                    v = _combo(metric, phase)
                    letter = rating_class((rating.get(metric) or {}).get(phase))[1]
                    letters.append(f'<text class="lt t-{v}" x="{c(x)}" y="{c(ly)}">{letter}</text>')
        symbols.append(f'<a href="#{esc(href(gage))}"><title>{esc(tooltip)}</title>'
                       f'{_shape(gage["kind"], x, y, cls)}{"".join(letters)}</a>')
        if rated:
            chips = []
            for metric, _ in metrics:
                for phase, _ in phases:
                    v = _combo(metric, phase)
                    key, letter, _ = rating_class((rating.get(metric) or {}).get(phase))
                    chips.append(f'<span class="lt t-{v}">{letter}</span>')
            chip_cls = " ".join(
                f"k-{_combo(m, ph)}-{rating_class((rating.get(m) or {}).get(ph))[0]}"
                for m, _ in metrics for ph, _ in phases)
            keys.append(f'<li>{_key_shape(gage["kind"], "gs")}<span class="bm-chip {chip_cls}">'
                        f'{"".join(chips)}</span><a href="#{esc(href(gage))}">{esc(gage["label"])} · '
                        f'{esc(KIND_SHORT[gage["kind"]] or gage["site"])}{" · diagnostic, not graded" if reported else ""}</a></li>')

    labelled = set()
    for gage in gages:
        if gage.get("interior"):
            continue
        if gage["kind"] == "usgs":
            x, y = frame(gage["x"], gage["y"])
            placement = placements.get(gage["label"], (7.0, 2.8, "start"))
            if placement is None:
                continue
            dx, dy, anchor = placement
            lx, ly = x + dx, y + dy
        elif gage["kind"] == "pool" and gage["dam"] not in labelled:
            labelled.add(gage["dam"])
            (lx, ly), anchor = layout["dams"][gage["dam"]][1]
            if placements.get(gage["label"]) is not None:
                x, y = frame(elements[gage["dam"]]["x"], elements[gage["dam"]]["y"])
                dx, dy, anchor = placements[gage["label"]]
                lx, ly = x + dx, y + dy
        else:
            continue
        labels.append(f'<a href="#{esc(href(gage))}"><text class="lbl" x="{c(lx)}" y="{c(ly)}" '
                      f'text-anchor="{anchor}">{esc(gage["label"])}</text></a>')

    # North arrow and a scale bar in the lower right.
    miles = scale_miles if scale_miles is not None else _scale_miles(frame)
    mile_units = 5280 * frame.scale
    sx1, sy = W - PAD, height - PAD - 2
    sx0 = sx1 - miles * mile_units
    parts_extra = [
        f'<path class="nb" d="M{c(sx0)} {c(sy)}H{c(sx1)}M{c(sx0)} {c(sy - 3)}V{c(sy)}M{c(sx1)} {c(sy - 3)}V{c(sy)}"/>',
        f'<text class="small" x="{c((sx0 + sx1) / 2)}" y="{c(sy - 4)}" text-anchor="middle">{miles:g} mi</text>',
        (f'<path class="nb" d="M{c(sx1 - 4)} {c(sy - 30)}L{c(sx1)} {c(sy - 40)}L{c(sx1 + 0)} {c(sy - 30)}z" '
         'style="fill:var(--bm-ink)"/>'),
        f'<text class="small" x="{c(sx1 - 2)}" y="{c(sy - 40 - 3)}" text-anchor="middle">N</text>',
    ]

    svg = (f'<svg class="bm-svg" viewBox="0 0 {c(W)} {c(height)}" role="img" aria-labelledby="{p}-t" '
           f'xmlns="http://www.w3.org/2000/svg"><title id="{p}-t">{esc(title)}</title>'
           + "".join(parts) + "".join(parts_extra) + "".join(labels) + "".join(symbols) + "</svg>")

    items = []
    if gages:
        for kind, name in KINDS:
            items.append(f"<li>{_key_shape(kind, 'gs')}{esc(name)}</li>")
        items.append(f'<li>{_key_shape("usgs", "gs no")}no observed record</li>')
    if elements or lakes:
        items.append('<li><svg class="bm-key" viewBox="-8 -8 16 16" aria-hidden="true"><path class="rch" '
                     'd="M-7 4L7 -4"/></svg>Reach</li>')
        items.append('<li><svg class="bm-key" viewBox="-8 -8 16 16" aria-hidden="true"><path class="dam" '
                     'd="M0 -6V6"/></svg>Dam</li>')
        items.append('<li><svg class="bm-key" viewBox="-8 -8 16 16" aria-hidden="true"><rect class="lk" '
                     'x="-7" y="-5" width="14" height="10" rx="3"/></svg>Lake</li>')
        items.append('<li><svg class="bm-key" viewBox="-8 -8 16 16" aria-hidden="true"><path class="con" '
                     'd="M-7 4L7 -4"/></svg>Sub-basin outlet link</li>')
    if domain:
        items.append('<li><svg class="bm-key" viewBox="-8 -8 16 16" aria-hidden="true"><rect class="wb" '
                     'x="-7" y="-5" width="14" height="10"/></svg>Watershed</li>')
        items.append('<li><svg class="bm-key" viewBox="-8 -8 16 16" aria-hidden="true"><rect class="dm" '
                     'x="-7" y="-5" width="14" height="10"/></svg>Transposition domain</li>')
    if regressed or regional:
        items.append('<li><svg class="bm-key" viewBox="-8 -8 16 16" aria-hidden="true"><rect class="rgk" '
                     'x="-7" y="-5" width="14" height="10"/></svg>rated against regional regression (no gage)</li>')
    legend = ['<ul class="bm-legend">', *items, "</ul>"] if items else []

    out = [f'<div class="bm" id="{p}">', _style(p, rated, grouped, regressed, metrics, phases, bool(domain))]
    if rated:
        for metric, _ in metrics:
            out.append(f'<input class="bm-r" type="radio" name="{p}-m" id="{p}-m-{metric}"'
                       + (" checked" if metric == metrics[0][0] else "") + ">")
        if grouped:
            out.append(f'<input class="bm-r" type="radio" name="{p}-m" id="{p}-m-groups">')
        for phase, _ in phases:
            out.append(f'<input class="bm-r" type="radio" name="{p}-ph" id="{p}-ph-{phase}"'
                       + (" checked" if phase == phases[0][0] else "") + ">")
        tabs = list(metrics) + ([("groups", "Groups")] if grouped else [])
        out.append(f'<div class="bm-tabs"><span>{esc(tab_titles[0])}</span>'
                   + "".join(f'<label for="{p}-m-{k}">{esc(n)}</label>' for k, n in tabs) + "</div>")
        out.append(f'<div class="bm-tabs ph"><span>{esc(tab_titles[1])}</span>'
                   + "".join(f'<label for="{p}-ph-{k}">{esc((phase_labels or {}).get(k, n))}</label>'
                             for k, n in phases) + "</div>")
    out.append(f'<figure class="bm-fig"><div class="bm-scroll">{svg}</div></figure>')
    out.extend(legend)
    if rated:
        rows = []
        bounds = ("|e| ≤ 5 %", "5 % < |e| ≤ 10 %", "10 % < |e| ≤ 20 %", "|e| > 20 %")
        for (key, letter, name, _), bound in zip(RATING_CLASSES, bounds, strict=True):
            rows.append(f'<tr><td><span class="bm-chip {key}">{letter}</span></td><td>{name}</td><td>{bound}</td></tr>')
        rows.append(f'<tr><td><span class="bm-chip n">{NO_RATING[1]}</span></td><td>{NO_RATING[2]}</td>'
                    "<td>no observed value</td></tr>")
        out.append('<table class="bm-th"><thead><tr><th></th><th>Rating</th><th>Percent error e</th></tr>'
                   f'</thead><tbody>{"".join(rows)}</tbody></table>')
        if note is not None:
            out.append(f'<p class="note">{esc(note)}</p>')
        else:
            grading = ("Every sub-basin is graded on its own: by the gage it holds, on that gage's peak and 3-day frequency errors, or, dashed, by its modeled annual-peak "
                       "quantiles against the regional equations at its own area, the mean percent error over the 2- to 100-year quantiles; the equations give no 3-day quantile, so a dashed sub-basin has "
                       "no 3-day grade and its Worst is its peak grade. The reservoir surfaces with no transform are not comparable to a regional peak and stay ungraded"
                       + (". A dashed gage mark is a diagnostic: reported on its card, not graded, and its sub-basin is graded without it" if diagnostic else "")
                       if subbasin_ratings is not None else
                       "A sub-basin takes the rating of the gaged element it drains to"
                       + ("; a dashed sub-basin, whose node has no observed rating, is rated instead against the "
                          "USGS regional regression (no gage) by how many of its modeled annual-peak quantiles fall "
                          "inside the regression's 90 % prediction intervals: green all, amber at least half, red "
                          "fewer than half, the same in every view" if regressed else ""))
            out.append('<p class="note">Ratings after the USGS discharge-measurement rating names, thresholds '
                       f"widened for model error. Worst is the larger error of peak and 3-day. {grading}.</p>")
        if keys:
            out.append('<details><summary>Gage key</summary><ul class="bm-keys">' + "".join(keys) + "</ul></details>")
    out.append("</div>")
    return "".join(out)
