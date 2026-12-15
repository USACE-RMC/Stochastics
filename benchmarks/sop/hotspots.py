"""Rank the steps of timed SST study runs by their share of wall time and by peak memory, with the owner of each step's module.

Reads the receipts ``run_timed.py`` writes. Per study, each step's wall time is the median over runs of its last
attempt in each run, its peak memory the largest seen in any run; shares are of the sum of the step medians. The table
is the measured half of a hotspot list; the proposed optimization and the expected gain are written by hand beside
it, from the step profiles. ``--owners`` names who owns each module, from a JSON file kept with the list.

Usage::

    python benchmarks/sop/hotspots.py PERF/receipts/sop-study-duwamish-sop-v1-*.json PERF/receipts/sop-study-duwamish-sop-v2-*.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median

__all__ = ["STEP_MODULES", "owner", "rank", "step_medians"]

STEP_MODULES = {
    **dict.fromkeys(("archive_geometry", "archive_fetch", "sampling_map", "archive_stats", "archive_rank", "archive_catalog",
                     "pot_record", "pot_threshold", "pot_catalog"), "catalog_build"),
    "catalog": "catalog", "domain": "domain", "geometry": "geometry", "aorc_stack": "stack", "normal_grid": "grids",
    "totals": "measure", "qaqc": "qaqc", "record": "record", "measure": "measure", "erl": "erl", "tables": "tables",
    "atlas14": "atlas14", "gage_reference": "gage_reference", "temperature_record": "temperature_record", "meteorology": "met",
    "normalized_catalog": "normalized_catalog", "report": "report",
}
"""The ``study.sst_steps`` module whose ``run`` each step calls."""


def owner(module: str, owners: Mapping[str, str]) -> str:
    """Return who owns a dotted module: the value of the longest matching prefix in ``owners``, or ``external``."""
    matches = [prefix for prefix in owners if module == prefix or module.startswith(prefix + ".")]
    return owners[max(matches, key=len)] if matches else "external"


def rank(rows: Sequence[Mapping], key: str) -> list[dict]:
    """Return the rows largest ``key`` first, each with its ``share`` of the total and the ``cumulative_share``."""
    total = sum(row[key] for row in rows) or 1.0
    ranked, running = [], 0.0
    for row in sorted(rows, key=lambda row: -row[key]):
        running += row[key] / total
        ranked.append({**row, "share": row[key] / total, "cumulative_share": running})
    return ranked


def step_medians(receipt: Mapping) -> list[dict]:
    """Return each step's median wall, CPU and vCPU over the runs (the last attempt of each run) and its largest peak."""
    per_step: dict[str, list[Mapping]] = {}
    for run in receipt["runs"]:
        last = {}
        for step in run["steps"]:
            last[step["step"]] = step
        for name, step in last.items():
            per_step.setdefault(name, []).append(step)

    def middle(values):
        values = [value for value in values if value is not None]
        return median(values) if values else None

    return [{"step": name, "runs": len(steps),
             "wall_seconds": middle(step["wall_seconds"] for step in steps),
             "cpu_seconds": middle(step.get("cpu_seconds") for step in steps),
             "vcpu": middle(step.get("vcpu") for step in steps),
             "peak_rss_gb": max((step["peak_rss_gb_sampled"] for step in steps if step["peak_rss_gb_sampled"] is not None), default=None),
             "other_busy_cores": middle(step.get("other_busy_cores") for step in steps)}
            for name, steps in per_step.items()]


def table(receipt: Mapping, owners: Mapping[str, str] | None = None) -> str:
    """Return one study's ranked steps as a Markdown table, with an owner column when ``owners`` maps module prefixes to owners."""
    rows = rank(step_medians(receipt), "wall_seconds")
    lines = [f"### {receipt['study']} ({len(receipt['runs'])} runs)", "",
             "| Step | Module | Owner | Wall (median) | Share | Cumulative | CPU s | vCPU | Peak GB | Other load (cores) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        module = f"stochastics.study.sst_steps.{STEP_MODULES.get(row['step'], row['step'])}"
        cpu = "" if row["cpu_seconds"] is None else f"{row['cpu_seconds']:.0f}"
        vcpu = "" if row["vcpu"] is None else f"{row['vcpu']:.2f}"
        other = "" if row["other_busy_cores"] is None else f"{row['other_busy_cores']:.1f}"
        peak = "" if row["peak_rss_gb"] is None else f"{row['peak_rss_gb']:.2f}"
        lines.append(f"| {row['step']} | `{module.rsplit('.', 1)[-1]}` | {owner(module, owners or {})} | {row['wall_seconds']:.1f} s | "
                     f"{row['share']:.1%} | {row['cumulative_share']:.1%} | {cpu} | {vcpu} | {peak} | {other} |")
    total = sum(row["wall_seconds"] for row in rows)
    peak = max((row["peak_rss_gb"] for row in rows if row["peak_rss_gb"] is not None), default=0.0)
    lines += ["", f"Sum of step medians {total:.0f} s; largest step peak {peak:.2f} GB."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the ranked tables of the given run receipts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("receipts", nargs="+", type=Path)
    parser.add_argument("--owners", type=Path, default=None, help="a JSON object of module prefix to owner, for the owner column")
    args = parser.parse_args(argv)
    owners = json.loads(args.owners.read_text(encoding="utf-8")) if args.owners else None
    for path in args.receipts:
        print(table(json.loads(path.read_text(encoding="utf-8")), owners))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
