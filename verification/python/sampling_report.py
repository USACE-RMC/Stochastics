"""Rebuild the sampling verification tables and frequency overlays from the saved experiment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECEIPT = Path(__file__).parent / "receipts" / "is_vs_plain_monte_carlo.json"
PAGE = ROOT / "docs" / "reference" / "sampling-verification.md"
EVENTS = "parametric SST, events"
YEARS = "parametric SST, Poisson years"
CATALOG = "nonparametric SST"
MAGNITUDE = "Mode 2 magnitude"
PLAIN = "plain (nominal bands)"
BAND = "IID band proposal, ordinary"


def comparison(rows: list[dict], problem: str) -> list[tuple[dict, dict]]:
    """Match the two estimators at the same response, independently of receipt order."""
    def series(name: str) -> dict:
        return {r["level"]: r for r in rows if r["problem"] == problem and r["estimator"] == name}

    plain, band = series(PLAIN), series(BAND)
    if not plain or plain.keys() != band.keys() or any(plain[x]["truth"] != band[x]["truth"] for x in plain):
        raise ValueError(f"Missing or mismatched plain and IS levels for {problem}")
    return [(plain[x], band[x]) for x in sorted(plain)]


def gain(ratio: float) -> str:
    """Plain variance divided by design variance at a common budget."""
    if ratio >= 1e6:
        return f"{round(ratio, -4):,.0f}×"
    return f"{ratio:.3g}×"


def spread(row: dict) -> str:
    """Standard deviation of one estimate relative to the target."""
    return f"{row['run_sd'] / row['truth']:.1%}"


def comparison_table(rows: list[dict], problem: str) -> str:
    lines = ["| Response (mm) | Target | MC spread | IS spread | Change in spread | Variance gain |",
             "|---:|---:|---:|---:|---:|---:|"]
    for plain, band in comparison(rows, problem):
        change = band["run_sd"] / plain["run_sd"] - 1
        direction = "less" if change < 0 else "more"
        lines.append(f"| {plain['level']:.1f} | {plain['truth']:.4%} | {spread(plain)} | {spread(band)} | "
                     f"{abs(change):.0%} {direction} | {gain(band['variance_ratio'])} |")
    return "\n".join(lines)


def method(name: str) -> str:
    """Use short names in the tables while retaining the full experiment labels in JSON."""
    labels = {
        PLAIN: "Plain MC", "plain (uniform, 1 stratum)": "Plain MC",
        "uniform-4": "Storm depth, 4 strata", "enumerated-5": "Pair depth, 5 strata",
        BAND: "Band IS, ordinary", "IID band proposal, self-normalized": "Band IS, self-normalized",
        "fixed-quota band design": "Fixed band quotas",
        "importance_weighted": "Importance weighted", "uniform_in_probability": "Uniform in probability",
        "midpoint": "Midpoint", "uniform_in_variate": "Uniform in variate",
    }
    name = name.replace("self_normalized", "self-normalized")
    if name.startswith("IID parent bins, "):
        _, exponent, norm = name.split(", ")
        return f"Parent-bin IS, {norm}, {exponent}"
    if name.startswith("fixed-quota parent strata, "):
        _, rule, exponent = name.split(", ")
        return f"Fixed quotas, {labels[rule].lower()}, {exponent}"
    return labels[name]


def tables(receipt: dict) -> dict[str, str]:
    """Keep biased quadrature rules out of the precision comparisons."""
    rows = receipt["rows"]
    result = {"events": comparison_table(rows, EVENTS), "years": comparison_table(rows, YEARS)}
    biased = ["| Experiment | Rule | Target | Mean estimate | Difference from target |", "|---|---|---:|---:|---:|"]
    for problem, key in [(EVENTS, "event-designs"), (YEARS, "year-designs"),
                         (CATALOG, "catalog"), (MAGNITUDE, "magnitude")]:
        group = [r for r in rows if r["problem"] == problem]
        target = min(r["truth"] for r in group)
        lines = ["| Design | Mean estimate | Spread | Variance gain | Effective hits |", "|---|---:|---:|---:|---:|"]
        if problem == MAGNITUDE:
            n = receipt["budgets"]["magnitude_draws"]
            sd = math.sqrt(target * (1 - target) / n)
            lines.append(f"| Plain MC (exact) | {target:.6%} | {sd / target:,.1%} | 1× | — |")
        for row in group:
            if row["truth"] != target:
                continue
            name = row["estimator"]
            estimate = f"{row['mean']:.8%}" if problem == MAGNITUDE else f"{row['mean']:.4%}"
            if "midpoint" in name or "uniform_in_variate" in name:
                label = "SST events" if problem == EVENTS else "Mode 2"
                reference = f"{target:.6%}" if problem == MAGNITUDE else f"{target:.4%}"
                biased.append(f"| {label} | {method(name)} | {reference} | {estimate} | "
                              f"{row['mean'] / target - 1:+.1%} |")
                continue
            ess = row.get("ess_year" if problem == YEARS else "ess_event")
            hits = "—" if ess is None else f"{ess:.1f}"
            lines.append(f"| {method(name)} | {estimate} | {spread(row)} | {gain(row['variance_ratio'])} | {hits} |")
        result[key] = "\n".join(lines)
    result["quadrature"] = "\n".join(biased)
    return result


def update_tables(text: str, receipt: dict) -> str:
    """Replace only the marked Markdown, leaving the surrounding explanation intact."""
    for name, table in tables(receipt).items():
        start, end = f"<!-- begin {name} -->", f"<!-- end {name} -->"
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError(f"Expected one {name} table")
        a = text.index(start) + len(start)
        b = text.index(end, a)
        text = text[:a] + "\n\n" + table + "\n\n" + text[b:]
    return text


def frequency_plot(receipt: dict, problem: str, path: Path) -> None:
    """Overlay the means and the empirical pointwise ranges at the five tested responses."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    annual = problem == YEARS
    plain, band = zip(*comparison(receipt["rows"], problem), strict=True)
    levels = [r["level"] for r in plain]
    truth = [r["truth"] for r in plain]
    unit = "Annual" if annual else "Event"
    budget = receipt["budgets"]["poisson_years" if annual else "parametric_events"]
    runs = receipt["replications"]["parametric"]
    ink, muted, grid = "#132e45", "#465d70", "#dce5eb"
    mc, importance = "#bc551c", "#00756e"
    fig = Figure(figsize=(11, 5.5), dpi=180, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.046, .916, f"{unit} exceedance probability", fontsize=21, weight="bold", color=ink)
    fig.text(.046, .852, f"{runs} runs  ·  {budget:,} {'Poisson years' if annual else 'storms'} per run"
             "  ·  Shading covers the middle 80% of estimates", fontsize=12, color=muted)
    ax = fig.add_axes([.094, .161, .525, .538])
    ax.set_xscale("log")
    ticks = [30, 10, 5, 2, 1, .5] if annual else [10, 5, 2, 1, .5, .2, .1]
    ax.set_xticks([x / 100 for x in ticks], [f"{x:g}%" for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim((.42, .002) if annual else (.15, .00055))
    ax.set_ylim(levels[0] - 4, levels[-1] + 4)
    ax.set_yticks(levels, [f"{x:.1f}" for x in levels])
    ax.set_xlabel(f"{unit} exceedance probability   ·   rarer to the right", fontsize=12, color=ink, labelpad=10)
    ax.set_ylabel("Response (mm)", fontsize=12, color=ink, labelpad=9)
    ax.tick_params(length=0, labelsize=11, colors=muted, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=grid, linewidth=.8)
    series = [(plain, "Plain MC", mc, "o"), (band, "Band IS", importance, "D")]
    for rows, label, color, marker in series:
        ax.fill_betweenx(levels, [r["p10"] for r in rows], [r["p90"] for r in rows],
                         facecolor=color, alpha=.24 if rows is plain else .44, linewidth=0)
        means = [r["mean"] for r in rows]
        ax.plot(means, levels, color=color, lw=2.8 if rows is plain else 2.2)
        ax.plot(means, levels, marker, color=color, label=label, ms=10 if rows is plain else 5,
                markeredgewidth=1.6, markerfacecolor="white" if rows is plain else color,
                zorder=4 if rows is plain else 5)
    ax.plot(truth, levels, color=ink, linestyle=(0, (4, 3)), lw=1.35, zorder=3, label="Target")
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.025), frameon=False, ncol=3,
              fontsize=11, labelcolor=ink, borderaxespad=0, handletextpad=.6, columnspacing=1.8)

    # At the last response, separate the nearly coincident means on one linear probability scale.
    fig.add_artist(Line2D([.656, .656], [.10, .785], color=grid, lw=1))
    x = .69
    fig.text(x, .733, f"At {levels[-1]:.1f} mm", fontsize=16, weight="bold", color=ink)
    fig.text(x, .677, f"Target probability   {truth[-1]:.4%}", fontsize=11.5, color=muted)
    detail = fig.add_axes([x, .297, .265, .335])
    detail.set_axis_off()
    low = min(rows[-1]["p10"] for rows, *_ in series)
    high = max(rows[-1]["p90"] for rows, *_ in series)
    pad = (high - low) * .05
    detail.set(xlim=(low - pad, high + pad), ylim=(0, 2))
    for (rows, label, color, marker), y in zip(series, (1.36, .34), strict=True):
        r = rows[-1]
        detail.text(0, (y + .3) / 2, label, transform=detail.transAxes, fontsize=11, weight="bold", color=color)
        detail.text(1, (y + .3) / 2, f"{r['p10']:.3%} – {r['p90']:.3%}", transform=detail.transAxes,
                    fontsize=11, color=ink, ha="right")
        detail.plot([r["p10"], r["p90"]], [y, y], color=color, lw=7, solid_capstyle="round", alpha=.45)
        detail.plot(r["mean"], y, marker, ms=9, color=color, mec="white", mew=1.3)
    reduction = 1. - band[-1]["run_sd"] / plain[-1]["run_sd"]
    fig.text(x, .215, f"{abs(reduction):.0%} {'less' if reduction > 0 else 'more'} spread", fontsize=17,
             weight="bold", color=importance)
    fig.text(x, .15, "Standard deviation relative to target", fontsize=10.5, color=muted)
    fig.text(x, .093, f"{spread(plain[-1])}  →  {spread(band[-1])}", fontsize=13, color=ink, weight="bold")
    fig.savefig(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    parser.add_argument("--page", type=Path, default=PAGE)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    page = update_tables(args.page.read_text(encoding="utf-8"), receipt)
    for problem, name in [(EVENTS, "is-events"), (YEARS, "is-years")]:
        frequency_plot(receipt, problem, args.page.with_name(name + ".png"))
    args.page.write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
