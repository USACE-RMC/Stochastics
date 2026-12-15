"""The POT Storm Catalog Report of one basin, as one HTML page, from the tables of ``stochastics.study.sst_steps.pot_score``.

The report answers one question: which way of keeping storms, built from the complete hourly record, reproduces both the classic POT curve and the
basin's own record, at what size? It compares two catalogs, the deepest 10 domain storms a year and the storm groups that carry classic POT, each
calibrated to the basin's anchors, and reads top to bottom: setup and scorecard, the record and its gates, classic POT, the two catalogs against
POT and the record, the sub-basins, completeness (the selection line and the GPA ladder, when their tables exist), the rate, file size, and
method. ``pot_catalog_rules`` grades every diagnostic and names a fix for each flag.

The report reads tables and computes nothing; ``pot_score`` writes them. It is built from the template parts every report shares (``page``,
``charts``, ``checks``), so it flags, grades and draws like the Nonparametric SST Report.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from stochastics.study.setup import BasinSetup
from stochastics.study.sst_steps.pot_ladder import ladder_reach

from stochastics.study.report import charts as R
from stochastics.study.report import page as P
from stochastics.study.report import pot_catalog_rules as F
from stochastics.study.report import pot_panels as U

__all__ = ["CANDIDATES", "STYLE", "Report", "build_report", "load", "metrics"]

CANDIDATES = {
    "pot72": "Classic POT, 3 days (reference)", "pot96": "Classic POT, 4 days", "pot_daily": "Classic POT, midnight starts only",
    "list": "Today's domain list, every storm", "top10": "Top 10 a year", "top20": "Top 20 a year", "top30": "Top 30 a year",
    "groups": "Storm groups, every group", "groups10": "Storm groups, 10 a year", "groups20": "Storm groups, 20 a year", "groups30": "Storm groups, 30 a year",
    "old": "Old catalog, top 30, midnight starts",
}
"""The candidates' names on the page."""

RATES = {"count": "storms a year", "multiplier": "count × record multiplier", "calibrated": "calibrated to the record"}

ARM_CANDIDATES = {"top": "top10", "groups": "groups10"}

GRID_LABELS = {"atlas14-100": "Atlas 14 100-yr", "aorc-mean": "AORC mean", "aorc-10": "AORC 10-yr", "source": "no normalization"}

AEP_TICKS = (0.8, 0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.002)

SHAPE_T = (2, 5, 10, 25, 50, 100)

SUB_T = (1.25, 2, 5, 10, 25)

STYLE = P.STYLE + """
:root{--c-pot:#00877a;--c-top:#2f6fd0;--c-grp:#a0349e;--c-old:#7a8a90;--c-obs:#b5650f}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--c-pot:#3fc0b6;--c-top:#7fa0f5;--c-grp:#e88cba;--c-old:#9bb0b6;--c-obs:#e09a3c}}
:root[data-theme="dark"]{--c-pot:#3fc0b6;--c-top:#7fa0f5;--c-grp:#e88cba;--c-old:#9bb0b6;--c-obs:#e09a3c}
.ln-pot{stroke:var(--c-pot);stroke-width:2.2}.ln-top{stroke:var(--c-top);stroke-width:1.8;stroke-dasharray:6 3}.ln-grp{stroke:var(--c-grp);stroke-width:1.8;stroke-dasharray:2 2.5}
.ln-old{stroke:var(--c-old);stroke-width:1.4}.ln-p{stroke:var(--c-pot);stroke-width:1.8}.ln-xi{stroke:var(--c-top);stroke-width:1.8}
.pt-obs{fill:var(--c-obs);opacity:.7}.err-obs{stroke:var(--c-obs);stroke-width:1.4;fill:none}.fill-band{fill:var(--c-top);opacity:.15;stroke:none}
.pt-p{fill:var(--c-pot)}.pt-xi{fill:var(--c-top)}
.legend span{display:inline-flex;align-items:center;gap:6px;margin-right:14px;font-size:.85rem}.legend i{display:inline-block;width:18px;height:0;border-top:2px solid}
"""
"""The shared page style plus this report's curve tokens (light and dark)."""


@dataclass
class Report:
    """The tables of one basin's report.

    Parameters
    ----------
    setup : BasinSetup
        The basin's facts.
    run : dict
        ``run.json``: the run's settings, ``grid`` among them.
    compare : list of dict
        ``compare.csv``: each candidate catalog's depth against classic POT and the record, by return period.
    curves : list of dict
        ``curves.csv``: each candidate's frequency curve, by rate and normal grid.
    observed : list of dict
        ``observed.csv``: the basin's record quantiles with their 90 % band.
    ams : list of dict
        ``ams.csv``: the basin's annual maxima with their plotting positions.
    subbasins : list of dict
        ``subbasins.csv``: each candidate's delivery to every sub-basin.
    storage : list of dict
        ``storage.csv``: each candidate's file size, float32 and compressed.
    threshold : list of dict
        ``threshold.csv``: the threshold path, its block scores and shape.
    sites : list of dict
        ``sites.csv``: the Poisson count and arrival tests at the sampled placements.
    checks : list of Check, optional
        The graded checks, filled by ``load``. Default None.
    ladder : list of dict, optional
        ``gpa_ladder.csv``: each catalog's GPA ladder (``sst_steps.pot_ladder``), filled by ``load``; empty without the table.
    selection : list of dict, optional
        ``selection.csv``: the selection line's shares by candidate line and their basis (``pot_series.write_selection``), filled by
        ``load``; empty without the table.
    """

    setup: BasinSetup
    run: dict
    compare: list[dict]
    curves: list[dict]
    observed: list[dict]
    ams: list[dict]
    subbasins: list[dict]
    storage: list[dict]
    threshold: list[dict]
    sites: list[dict]
    checks: list = None
    ladder: list = None
    selection: list = None

    @property
    def grid(self) -> str:
        """The normal grid the run's curves are read on, ``run.json``'s ``grid``."""
        return self.run["grid"]


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def load(report_dir: Path, setup: BasinSetup, settings: F.CheckSettings | None = None) -> Report:
    """Read a basin's report tables and grade them.

    Parameters
    ----------
    report_dir : pathlib.Path
        The folder of the report's tables and its ``run.json``.
    setup : BasinSetup
        The basin's facts.
    settings : CheckSettings, optional
        The thresholds. Default the defaults.

    Returns
    -------
    Report
        The data layer, graded.
    """
    report_dir = Path(report_dir)
    data = Report(setup, json.loads((report_dir / "run.json").read_text("utf-8")), *(_rows(report_dir / f"{n}.csv") for n in
                  ("compare", "curves", "observed", "ams", "subbasins", "storage", "threshold", "sites")))
    data.ladder, data.selection = _rows(report_dir / "gpa_ladder.csv"), _rows(report_dir / "selection.csv")
    data.checks = F.checks(metrics(data), None, settings)
    return data


def _compare(data: Report, candidate: str, rate: str, variant: str | None = None) -> dict[float, dict]:
    variant = variant or data.grid
    return {_num(r["t_years"]): r for r in data.compare if r["candidate"] == candidate and r["rate"] == rate and r["variant"] == variant}


def _shape_line(data: Report) -> float:
    """The lowest threshold from which every block score p is at least 0.10."""
    path = [(_num(r["u_in"]), _num(r["p"])) for r in data.threshold]
    for i, (u, _) in enumerate(path):
        if all(p >= 0.10 for _, p in path[i:]):
            return u
    return math.nan


def _joint_found(data: Report, limit: float = 0.10) -> bool:
    """Whether some line at or above the shape line has Poisson counts at it and at every line above."""
    u = _shape_line(data)
    rows = [r for r in data.sites if not math.isfinite(u) or _num(r["line_in"]) >= u]
    return any(all(_num(r["share_rejecting"]) <= limit for r in rows[i:]) for i in range(len(rows)))


def _site_row(data: Report, limit: float = 0.10) -> dict | None:
    """The joint threshold's row: the lowest line at or above the shape line from which no line has more than ``limit`` of sites rejecting Poisson counts.

    With no such line, the line at or above the shape line with the most rejecting, so the check is graded on the worst it found.
    """
    u = _shape_line(data)
    rows = [r for r in data.sites if not math.isfinite(u) or _num(r["line_in"]) >= u]
    for i, row in enumerate(rows):
        if all(_num(r["share_rejecting"]) <= limit for r in rows[i:]):
            return row
    first = next((i for i, r in enumerate(rows) if _num(r["share_rejecting"]) <= limit), 0)
    return max(rows[first:], key=lambda r: _num(r["share_rejecting"])) if rows else None


def metrics(data: Report) -> dict[str, float]:
    """Return every metric the rules grade.

    Parameters
    ----------
    data : Report
        The data layer.

    Returns
    -------
    dict of str to float
        The metrics that have tables.
    """
    out: dict[str, float] = {}
    run = data.run
    if run.get("record_days_differing_from_day_counts") is not None:
        out["record_days"] = float(run["record_days_differing_from_day_counts"])
    gaps = [g["t00_gap_in"] for g in run.get("gates", {}).values() if g.get("t00_checked")]
    if gaps:
        out["t00_gap_in"] = max(gaps)
    pot96 = _compare(data, "pot96", "count").get(2.0)
    if pot96:
        out["separation_move"] = abs(_num(pot96["pct_vs_pot"]))
    row = _site_row(data)
    if row:
        out["dispersion_reject"] = _num(row["share_rejecting"])
        out["arrival_reject"] = _num(row["arrival_share_rejecting"])
    pot = _compare(data, "pot72", "count").get(2.0)
    if pot and pot["pct_vs_observed"]:
        out["pot_above_record"] = abs(_num(pot["pct_vs_observed"]))
    for key, candidate in ARM_CANDIDATES.items():
        rows = _compare(data, candidate, "calibrated")
        if not rows:
            continue
        out[f"{key}_shape"] = max(abs(_num(rows[t]["pct_vs_pot_calibrated"])) for t in SHAPE_T if t in rows)
        out[f"{key}_inside"] = float(sum(rows[t]["inside_observed_band"] == "1" for t in (2, 5, 10, 25) if t in rows))
        out[f"{key}_calibration"] = abs(1 - _num(rows[2.0]["factor"]))
        subs = [abs(_num(r["pct_vs_pot_calibrated"])) for r in data.subbasins if r["candidate"] == candidate and r["rate"] == "calibrated" and _num(r["t_years"]) in SUB_T
                and r["pct_vs_pot_calibrated"] != ""]
        if subs:
            out[f"{key}_subbasins"] = max(subs)
        size = [_num(r["gb_compressed"]) for r in data.storage if r["candidate"] == candidate]
        if size:
            out[f"{key}_storage"] = size[0]
    for key, candidate in ARM_CANDIDATES.items():
        rows = [{"rung": _num(r["rung"]), "holds": r["holds"] == "1"} for r in (data.ladder or []) if r["candidate"] == candidate]
        if rows:
            out[f"{key}_ladder"] = ladder_reach(rows)["reach_pairs_per_year"]
    return out


def _frequency_chart(lines: list, label: str, data: Report, *, observed: bool = True) -> str:
    """Depth against AEP on the normal-probability axis, with the basin's annual maxima and the observed 90 % band."""
    aep_min, aep_max = 0.002, 0.8
    marks = [(_num(r["aep"]), _num(r["depth_in"])) for r in data.ams] if observed else []
    whiskers = [(1 / _num(r["t_years"]), _num(r["depth_in"]), _num(r["low_in"]), _num(r["high_in"])) for r in data.observed] if observed else []
    drawn = [(css, [(p, v) for p, v in pts if aep_min <= p <= aep_max and v > 0]) for css, pts in lines]
    values = [v for _, pts in drawn for _, v in pts] + [v for p, v in marks if aep_min <= p <= aep_max] + [x for _, v, a, b in whiskers for x in (v, a, b)]
    if not values:
        return R.empty_chart(label, "freq", "", "No values in the tables")
    xaxis = R.Axis(R.z_of_aep(aep_max), R.z_of_aep(aep_min), R.ML, R.W - R.MR, False)
    lo, hi = R.log_bounds(values)
    yaxis = R.Axis(lo, hi, R.H - R.MB, R.MT, True)
    parts = R.frame(xaxis, yaxis, [(R.z_of_aep(a), f"{a:g}") for a in AEP_TICKS], [(v, R.compact(v) if text else "") for v, text in R.log_ticks(lo, hi)],
                    "Annual exceedance probability", f"{_window(data)}-hour basin depth, in")

    def xy(p: float, v: float) -> str:
        return f"{R.c(xaxis(R.z_of_aep(p)))} {R.c(yaxis(v))}"

    for css, pts in drawn:
        if len(pts) >= 2:
            parts.append(f'<path class="ln-{css}" fill="none" d="M' + "L".join(xy(p, v) for p, v in pts) + '"/>')
    parts.extend(R.marker("obs", xaxis(R.z_of_aep(p)), yaxis(v)) for p, v in marks if aep_min <= p <= aep_max)
    for p, v, a, b in whiskers:
        x = R.c(xaxis(R.z_of_aep(p)))
        parts.append(f'<path class="err-obs" d="M{x} {R.c(yaxis(a))}L{x} {R.c(yaxis(b))}"/>')
    return R.svg(parts, label, "freq", "")


def _window(data: Report) -> int:
    """The window's length in hours, from the run."""
    return int(data.run.get("window_hours", 0)) or int(data.run.get("separation_hours", 0))


def _curve(data: Report, candidate: str, rate: str) -> list[tuple[float, float]]:
    return sorted(((_num(r["aep"]), _num(r["depth_in"])) for r in data.curves if r["candidate"] == candidate and r["rate"] == rate and r["variant"] == data.grid), reverse=True)


def _legend(items: list[tuple[str, str]]) -> str:
    return '<p class="legend">' + "".join(f'<span><i style="border-color:var(--c-{css})"></i>{R.esc(text)}</span>' for css, text in items) + "</p>"


def _table(head: list[str], rows: list[list[str]], numeric_from: int = 1) -> str:
    cells = "".join("<tr>" + "".join(f'<td class="n">{c}</td>' if i >= numeric_from else f"<th>{c}</th>" for i, c in enumerate(row)) + "</tr>" for row in rows)
    heads = "".join(f'<th class="n">{h}</th>' if i >= numeric_from else f"<th>{h}</th>" for i, h in enumerate(head))
    return f'<div class="scroll"><table><thead><tr>{heads}</tr></thead><tbody>{cells}</tbody></table></div>'


def _pct(value) -> str:
    v = _num(value)
    return "" if not math.isfinite(v) else P.chip(v, f"{v:+.1f} %", (1.0, 2.0))


def _section_header(data: Report) -> str:
    counts = F.summary(data.checks)
    run, setup = data.run, data.setup
    shape = _shape_line(data)
    chosen = [("Record", f"AORC hourly, every hour 1979-02-01 to 2024-12-31, {run['years']:.3f} years of window starts"),
              ("Window", "72 hours, every start hour"), ("Placements", f"{run['placements']:,} on the study mask"),
              ("Normal grid", R.esc(GRID_LABELS.get(data.grid, data.grid)) + ", no normalization as an arm"),
              ("Separation", "3 days between event starts at one placement, the recipe's setting"),
              ("Threshold u", (f"{_num(_site_row(data)['line_in']):g} in, the higher of the shape line ({shape:g} in) and the lowest line with Poisson counts"
                               if _site_row(data) and math.isfinite(shape) and _joint_found(data) else
                               f"none: no line from the shape line ({shape:g} in) up keeps Poisson counts at every line above; worst at "
                               f"{_num(_site_row(data)['line_in']):g} in" if _site_row(data) and math.isfinite(shape) else "not found")),
              ("Anchors", ", ".join(f"T{float(t):g} {v:.2f} in" for t, v in sorted(run["anchors"][data.grid].items(), key=lambda kv: float(kv[0])))),
              ("Sub-basins", f"{run['subbasins']}, on {run.get('sampled', 0):,} sampled placements")]
    return (R.banner(*F.verdict(data.checks)) + f'<p class="eyebrow">{R.esc(setup.basin)}</p><h1>POT Storm Catalog Report</h1>'
            '<p class="lede">Which way of keeping storms, built from the complete hourly record, reproduces both the classic POT curve and the basin\'s own record, and at what size? '
            "Two catalogs are compared, each calibrated to the basin's anchors: the deepest 10 domain storms a year, and storm groups that carry classic POT.</p>"
            + P.settings_table("This run", chosen)
            + f'<div class="hero"><div><span class="big">{counts[F.FAIL]}</span><span>checks failed</span></div><div><span class="big">{counts[F.WARN]}</span><span>warnings</span></div>'
            f'<div><span class="big">{counts[F.PASS]}</span><span>checks passed</span></div></div>' + P.scorecard(data.checks))


def _section_record(data: Report) -> str:
    run = data.run
    gates = [[R.esc(v), f"{g['t00_gap_in']:.1e} in" if g["t00_checked"] else "no daily cube"] for v, g in run.get("gates", {}).items()]
    rows = [["Days of the hourly record whose sum differs from the daily totals", f"{run.get('record_days_differing_from_day_counts', 'n/a')}"],
            ["Cell-hours missing from the store, read as dry", f"{run.get('missing_cell_hours', 0):,}"],
            ["Cell-hours corrected by the hourly QC rules", f"{run.get('corrected_cell_hours', 0):,}"],
            ["Compressed hourly record", f"{run['record_bytes'] / 1e9:.2f} GB for {run['record_days']:,} days"]]
    return (P.part(data.checks, "record", "The record and its gates", "Every hour of the AORC store is read once, screened by the daily record's QC rules, and written as one "
                   f"lossless frame of 16-bit counts a day. The {_window(data)}-hour depth at every start hour and placement is then computed from it.")
            + _table(["Gate", "Value"], rows) + _table(["Grid", "Largest gap at midnight starts against the daily cube"], gates))


def _section_pot(data: Report) -> str:
    charts, sites = U.threshold_panels(data.threshold), U.poisson_table(data.sites)
    pot72, pot96, daily = (_compare(data, c, "count") for c in ("pot72", "pot96", "pot_daily"))
    rows = [[f"{t:g}", f"{_num(pot72[t]['depth_in']):.2f}", _pct(pot96[t]["pct_vs_pot"]) if t in pot96 else "", _pct(daily[t]["pct_vs_pot"]) if t in daily else ""] for t in sorted(pot72)]
    return (P.part(data.checks, "pot", "Classic POT", f"At each placement a start is an event if its {_window(data)}-hour depth is the deepest there within {data.run.get('separation_hours', _window(data)) - 1} hours either side. "
                   "Pooled over every placement, that is the reference curve: what space for time says the basin should see.")
            + charts + "<h3 id=\"poisson\">Poisson tests at the sampled placements</h3><p>Annual counts of events above each line, and arrivals against an exact seasonal Poisson "
            "expectation. Below about 2 in counts are underdispersed: a year holds only so many events 3 days apart.</p>" + sites
            + "<h3 id=\"separation\">Separation and start times</h3>" + _table(["T, yr", "Classic POT, in", "4 days against 3", "Midnight starts only against hourly"], rows))


def _section_arms(data: Report) -> str:
    lines = [("pot", _curve(data, "pot72", "calibrated")), ("top", _curve(data, "top10", "calibrated")), ("grp", _curve(data, "groups10", "calibrated"))]
    chart = ("<figure><figcaption>Calibrated curves against the basin's annual maxima and their 90 % band</figcaption>" + _frequency_chart(lines, "Calibrated curves and the record", data)
             + _legend([("pot", "Classic POT, calibrated"), ("top", "Top 10 a year, calibrated"), ("grp", "Storm groups, 10 a year, calibrated"), ("obs", "Annual maxima and 90 % band")]) + "</figure>")
    raw = [("pot", _curve(data, "pot72", "count")), ("top", _curve(data, "top10", "count")), ("grp", _curve(data, "groups10", "count")), ("old", _curve(data, "old", "count"))]
    chart_raw = ("<figure><figcaption>The same catalogs at their counted rates</figcaption>" + _frequency_chart(raw, "Counted curves and the record", data)
                 + _legend([("pot", "Classic POT"), ("top", "Top 10 a year"), ("grp", "Storm groups, 10 a year"), ("old", "Old catalog")]) + "</figure>")
    rows = []
    for candidate, label in CANDIDATES.items():
        for rate in ("count", "multiplier", "calibrated"):
            comp = _compare(data, candidate, rate)
            if not comp:
                continue
            shape_key = "pct_vs_pot_calibrated" if rate == "calibrated" else "pct_vs_pot"
            worst = max((abs(_num(comp[t][shape_key])) for t in SHAPE_T if t in comp), default=math.nan)
            inside = sum(comp[t]["inside_observed_band"] == "1" for t in (2, 5, 10, 25) if t in comp)
            storms = comp[2.0]["storms"] or ""
            rows.append([R.esc(label), R.esc(RATES[rate]), f"{int(float(storms)):,}" if storms else "", f"{_num(comp[2.0]['factor']):.3f}", P.chip(worst, f"{worst:.1f} %", (1.0, 2.0)),
                         _pct(comp[2.0]["pct_vs_observed"]), _pct(comp[10.0]["pct_vs_observed"]), f"{inside} of 4"])
    table = _table(["Catalog", "Rate", "Storms", "Factor", "Largest gap to POT, T 2 to 100", "Against record, T 2", "T 10", "Inside the record's band"], rows, numeric_from=2)
    return (P.part(data.checks, "arms", "Two catalogs against classic POT and the record",
                   "The top-10 catalog keeps the 10 deepest domain storms a year, each read at one start hour at every placement. Storm groups keep today's 4-day list as 143-hour "
                   "blocks, and every placement reads its own deepest 72 hours inside, which is what classic POT counts. Calibrated, each curve is shifted to the basin's anchors; "
                   "what is left between them is shape.")
            + f'<div class="grid2">{chart}{chart_raw}</div>' + "<h3 id=\"candidates\">Every candidate</h3><p>Against POT, a counted or multiplied rate is read against the counted POT curve, and a calibrated "
            "one against POT calibrated to the same anchors. Against the record, depths are read against the basin's own Weibull depths.</p>" + table)


def _section_subbasins(data: Report) -> str:
    rows = []
    for candidate, label in CANDIDATES.items():
        for rate in ("count", "multiplier", "calibrated"):
            own = [r for r in data.subbasins if r["candidate"] == candidate and r["rate"] == rate]
            if not own:
                continue
            key = "pct_vs_pot_calibrated" if rate == "calibrated" else "pct_vs_pot"
            worst = [max((abs(_num(r[key])) for r in own if _num(r["t_years"]) == t and r[key] != ""), default=math.nan) for t in SUB_T]
            rows.append([R.esc(label), R.esc(RATES[rate])] + [P.chip(w, f"{w:.1f} %", (2.0, 4.0)) for w in worst])
    return (P.part(data.checks, "subbasins", "Sub-basins", f"What each catalog delivers to every one of the {data.run['subbasins']} sub-basins, read from the hourly record at the "
                   f"{data.run.get('sampled', 0):,} sampled placements, against classic POT on the same placements. The worst sub-basin at each return period:")
            + _table(["Catalog", "Rate"] + [f"T {t:g}" for t in SUB_T], rows, numeric_from=2))


def _section_completeness(data: Report) -> str:
    """The selection line v and each catalog's GPA ladder, or nothing when neither table exists."""
    if not data.ladder and not data.selection:
        return ""
    parts = []
    if data.selection:
        basis = data.selection[0]["basis"]
        chosen = [r for r in data.selection if r["chosen"] == "1"]
        limit = 100 * _num(data.selection[0]["epsilon"])
        line = (f"v = {_num(chosen[0]['line_in']):g} in" if chosen else "no candidate line")
        parts.append(f"<h3 id=\"selection\">Selection line</h3><p>{line}, on {R.esc(basis)} shares: the highest line at which storms with a "
                     f"mark below it supply at most {limit:g} % of the worst {'element' if basis == 'routed' else 'sub-basin'}'s annual maxima. "
                     "Routed shares are used where routed flows exist; rainfall shares understate them.</p>"
                     + _table(["Line, in", "Median share", "Worst share", "Worst", "Chosen"],
                              [[f"{_num(r['line_in']):g}", f"{100 * _num(r['median_share']):.2f} %", f"{100 * _num(r['worst_share']):.2f} %",
                                R.esc(r["worst_name"]), "v" if r["chosen"] == "1" else ""] for r in data.selection]))
    if data.ladder:
        parts.append("<h3 id=\"ladder\">GPA ladder</h3><p>At thresholds set by placed basin pairs a year, the exceedances' exact L-moments give a "
                     "GPA (Hosking's k; negative is a heavy tail) and, through the rate at the threshold, a GEV for annual maxima, read against the "
                     "catalog's exact annual curve at T = 10 to 100 years. A rung holds when its k is within 0.05 of the rarest rung's and its GEV "
                     "within 5 %.</p>" + U.ladder_table(data.ladder, CANDIDATES))
    return (P.part(data.checks, "completeness", "Completeness", "Which storms the catalog must keep. The selection line v is automated by the "
                   "2 % worst-sub-basin share rule, and the GPA ladder finds the depth down to which the catalog is complete: annual maxima are "
                   "GEV only where it is complete to AEP 0.8, about 1.6 placed pairs a year, so selection keeps storms down to about 3.")
            + "".join(parts))


def _section_rate(data: Report) -> str:
    obs = _table(["T, yr", "Observed depth, in", "90 % band, in"], [[f"{_num(r['t_years']):g}", f"{_num(r['depth_in']):.2f}", f"{_num(r['low_in']):.2f} to {_num(r['high_in']):.2f}"]
                                                                    for r in data.observed])
    return (P.part(data.checks, "rate", "The rate and the basin's record",
                   "Calibration back-solves the rate that makes a catalog's curve meet the basin's annual maxima at the anchors, the median over the anchors. On a catalog "
                   "built by POT from the complete record, the factor measures how many storms the basin sees against the domain's average placement, plus the record's noise. "
                   "The rate shifts the curve; it does not change its shape.")
            + "<h3 id=\"observed\">The basin's record</h3><p>The basin's own " + f"{_window(data)}-hour annual maxima at every start hour, calendar years 1980 to 2024, with a 90 % band from resampling "
            "whole years.</p>" + obs)


def _section_storage(data: Report) -> str:
    rows = [[R.esc(CANDIDATES.get(r["candidate"], "The whole hourly record" if r["candidate"] == "record" else r["candidate"])), R.esc(r["kind"]), f"{int(float(r['storms'])):,}",
             f"{_num(r['mb_float32']):.2f}", f"{_num(r['mb_compressed']):.3f}", f"{_num(r['gb_float32']):.2f}", f"{_num(r['gb_compressed']):.3f}"] for r in data.storage]
    return (P.part(data.checks, "storage", "File size", "Today a storm is stored as 4-byte numbers over the whole grid, and most of its cell-hours are dry. AORC itself stores "
                   "16-bit counts; stored that way and compressed, nothing is lost. A catalog can also be a list of start hours into the one compressed record.")
            + _table(["Catalog", "Kind", "Storms or days", "MB each today", "MB each compressed", "GB today", "GB compressed"], rows, numeric_from=2))


def _section_method(data: Report) -> str:
    return ('<h2 class="branch-title" id="method">Method</h2><p>Built by <code>sst_steps.hour_pass</code> and <code>sst_steps.pot_score</code> from the AORC store through the study\'s '
            "sampling map. Depths are the masked mean of each " + f"{_window(data)}-hour window at each placement, normalized by the run's normal grid. Classic POT keeps, at each placement, every start "
            "deeper than any other within 71 hours either side, the first of equal depths. Today's domain list keeps the deepest window of the whole domain, blocking 95 hours either side. "
            "Storm groups keep that list by day and read, at each placement, the deepest of the 72 starts from the day before to the day after. Curves are exact: every storm at every "
            "placement, no sampling. Calibrated rates use the strict exceedance at the committed anchors, the median over the anchors.</p>"
            f'<p class="note">Built {R.esc(data.run.get("built", ""))}.</p>')


def build_report(report_dir: Path, setup: BasinSetup, settings: F.CheckSettings | None = None, *, head: str = "") -> str:
    """Return the POT Storm Catalog Report of one basin as a complete HTML page.

    Parameters
    ----------
    report_dir : pathlib.Path
        The folder of the report's tables and its ``run.json``.
    setup : BasinSetup
        The basin's facts.
    settings : CheckSettings, optional
        The thresholds. Default the defaults.
    head : str, optional
        Markup added to the page's head, for what a host needs.

    Returns
    -------
    str
        A complete HTML page.
    """
    data = load(report_dir, setup, settings)
    body = (_section_header(data) + _section_record(data) + _section_pot(data) + _section_arms(data) + _section_subbasins(data) + _section_completeness(data) + _section_rate(data)
            + _section_storage(data) + _section_method(data))
    panel, linked = R.linked_contents(body, "sections")
    return P.document(f"{setup.short_name} POT Storm Catalog", STYLE, f"{panel}{linked}", script=R.CONTENTS_SCRIPT, head=head)
