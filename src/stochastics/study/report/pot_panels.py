"""The threshold diagnostics of a POT catalog, drawn the same way on every page that shows them.

A POT catalog's threshold is read from three panels against the threshold u: the block score test's p on a log axis, the GPD shape ξ with its
band, and the modified scale σ* with its band, flat above a true threshold. Beside them stand the Poisson tests at the sampled placements, line
by line, and the GPA ladder of each catalog (``stochastics.study.sst_steps.pot_ladder``). The POT Storm Catalog Report, the Nonparametric SST
Report's catalog selection and the early-exit page of a stopped run draw them through this module. It reads no file: each function takes the
rows of its table, as ``csv.DictReader`` gives them; a page leaves out what it has no table for.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from stochastics.study.report import charts as R
from stochastics.study.report import page as P

__all__ = ["PANEL_STYLE", "ladder_table", "number", "poisson_table", "table", "threshold_panels"]

PANEL_STYLE = """
:root{--c-pnl-p:#00877a;--c-pnl-xi:#2f6fd0}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--c-pnl-p:#3fc0b6;--c-pnl-xi:#7fa0f5}}
:root[data-theme="dark"]{--c-pnl-p:#3fc0b6;--c-pnl-xi:#7fa0f5}
.ln-p{stroke:var(--c-pnl-p);stroke-width:1.8}.ln-xi{stroke:var(--c-pnl-xi);stroke-width:1.8}.pt-p{fill:var(--c-pnl-p)}.pt-xi{fill:var(--c-pnl-xi)}
.fill-band{fill:var(--c-pnl-xi);opacity:.15;stroke:none}
"""
"""The panels' marks, light and dark, for a page whose own style does not draw them."""


def number(value: object) -> float:
    """Return a table cell as a number.

    Parameters
    ----------
    value : object
        The cell.

    Returns
    -------
    float
        The number; NaN for an empty or unreadable cell.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def table(head: Sequence[str], rows: Sequence[Sequence[str]], numeric_from: int = 1) -> str:
    """Return a table in its scroller: a heading cell then data cells per row.

    Parameters
    ----------
    head : sequence of str
        The column titles, as markup.
    rows : sequence of sequence of str
        The cells, as markup.
    numeric_from : int, optional
        The first column that is numeric, right-aligned. Default 1.

    Returns
    -------
    str
        The markup.
    """
    cells = "".join("<tr>" + "".join(f'<td class="n">{c}</td>' if i >= numeric_from else f"<th>{c}</th>" for i, c in enumerate(row)) + "</tr>" for row in rows)
    heads = "".join(f'<th class="n">{h}</th>' if i >= numeric_from else f"<th>{h}</th>" for i, h in enumerate(head))
    return f'<div class="scroll"><table><thead><tr>{heads}</tr></thead><tbody>{cells}</tbody></table></div>'


def threshold_panels(rows: Sequence[Mapping[str, str]]) -> str:
    """Return the three threshold panels: the block score test's p, the GPD shape ξ and the modified scale σ*, against u.

    Parameters
    ----------
    rows : sequence of mapping
        The threshold path: ``u_in``, ``p``, ``xi``, ``xi_lo``, ``xi_hi``, ``scale_star``, ``scale_star_lo`` and ``scale_star_hi`` (the
        columns of ``pot_threshold.csv`` and of the POT report's ``threshold.csv``).

    Returns
    -------
    str
        The figure; each panel an empty frame with a message without rows.
    """
    path = [(number(r["u_in"]), max(number(r["p"]), 1e-4)) for r in rows]
    xi = [(number(r["u_in"]), number(r["xi"])) for r in rows]
    xi_band = [(number(r["u_in"]), number(r["xi_lo"]), number(r["xi_hi"])) for r in rows]
    star = [(number(r["u_in"]), number(r["scale_star"])) for r in rows]
    star_band = [(number(r["u_in"]), number(r["scale_star_lo"]), number(r["scale_star_hi"])) for r in rows]
    return ('<figure class="quad"><figure><figcaption>Threshold test, block score p</figcaption>'
            + R.plot_chart([("p", path)], "Block score test p against threshold", "threshold-p", "Threshold u, in", "p", points=[("p", path)], logy=True, yrange=(1e-4, 1.0))
            + '</figure><figure><figcaption>GPD shape ξ, 90 % band by whole years</figcaption>'
            + R.plot_chart([("xi", xi)], "GPD shape against threshold", "threshold-xi", "Threshold u, in", "ξ", bands=[("band", xi_band)])
            + '</figure><figure><figcaption>Modified scale σ*, flat above a true threshold</figcaption>'
            + R.plot_chart([("xi", star)], "Modified scale against threshold", "threshold-star", "Threshold u, in", "σ*, in", bands=[("band", star_band)]) + "</figure></figure>")


def poisson_table(rows: Sequence[Mapping[str, str]]) -> str:
    """Return the Poisson tests at the sampled placements, one row per line.

    Parameters
    ----------
    rows : sequence of mapping
        ``line_in``, ``sites``, ``dispersion``, ``share_rejecting``, ``arrival_ratio`` and ``arrival_share_rejecting`` (the columns of
        ``pot_sites.csv`` and of the POT report's ``sites.csv``).

    Returns
    -------
    str
        The table; its head alone without rows.
    """
    return table(["Line, in", "Sampled placements tested", "Mean dispersion", "Share rejecting Poisson", "Arrival ratio", "Share with clusters"],
                 [[f"{number(r['line_in']):g}", r["sites"], f"{number(r['dispersion']):.2f}", f"{100 * number(r['share_rejecting']):.1f} %", f"{number(r['arrival_ratio']):.2f}",
                   f"{100 * number(r['arrival_share_rejecting']):.1f} %"] for r in rows])


def ladder_table(rows: Sequence[Mapping[str, str]], names: Mapping[str, str] | None = None) -> str:
    """Return each catalog's GPA ladder, one row per rung.

    Parameters
    ----------
    rows : sequence of mapping
        The rows of ``gpa_ladder.csv``: ``candidate`` and ``stochastics.study.sst_steps.pot_ladder.LADDER_COLUMNS``.
    names : mapping of str to str, optional
        A candidate's name on the page. Default the candidate as written.

    Returns
    -------
    str
        The table; its head alone without rows.
    """
    names = names or {}
    body = [[R.esc(names.get(r["candidate"], r["candidate"])), f"{number(r['rung']):g}", f"{number(r['pairs_per_year']):.2f}",
             f"{number(r['u_in']):.2f}", f"{number(r['k']):+.3f}", f"{number(r['modified_scale_in']):.3f}",
             P.chip(number(r["pot_gev_pct"]), f"{number(r['pot_gev_pct']):+.1f} %", (2.0, 5.0)), "yes" if r["holds"] == "1" else "no"] for r in rows]
    return table(["Catalog", "Rung, pairs a year", "Pairs a year at u", "u, in", "k", "α + k u, in", "GEV against exact", "Holds"], body, numeric_from=1)
