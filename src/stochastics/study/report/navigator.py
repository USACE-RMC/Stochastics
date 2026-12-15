"""A navigator through many scale cards: two at a time, a grouped list to jump with, and a strip of rated bars.

A report with dozens or hundreds of sub-basins or gage areas draws each scale's card once, as an inert ``<template>``; the navigator's
script clones two of them into view at a time, so a large basin's page opens without laying out every chart. The arrows step two scales,
the list jumps to any scale (grouped, each named with its rating), and the strip shows every scale as one bar coloured by its rating
(``basin_map.rating_class``: Excellent within 5 %, Good within 10 %, Fair within 20 %, Poor beyond), so the weak fits can be seen and
reached at once. *Show all* lays every card out, for printing or searching the page. A link to a card's anchor (the contents panel's)
brings that card into view. The arrow keys step while the focus is inside the navigator. Without scripts the cards stay unrendered and a
note says so.

The markup reads no file and the same items give the same bytes. ``NAV_STYLE`` uses the page's colour tokens (``charts.STYLE``) and
``NAV_SCRIPT`` loads nothing from another host.
"""

from __future__ import annotations

from dataclasses import dataclass

from stochastics.study.report import charts as R
from stochastics.study.report.basin_map import RATING_CLASSES, rating_class

__all__ = ["NAV_JS", "NAV_SCRIPT", "NAV_STYLE", "NavItem", "navigator", "with_navigator"]


@dataclass(frozen=True)
class NavItem:
    """One scale of a navigator.

    Parameters
    ----------
    group : str
        The group the list files it under, in order of first appearance.
    anchor : str
        The card's id, which links reach it by.
    title : str
        The scale's name.
    error : float or None
        The percent error the bar and the list rate; None for a scale with nothing to rate.
    card : str
        The card's markup.
    """

    group: str
    anchor: str
    title: str
    error: float | None
    card: str


def _rated(item: NavItem) -> tuple[str, str]:
    """Return an item's rating key and its list text."""
    key, _, name = rating_class(item.error)
    if key == "n":
        return key, f"{item.title} ({name})"
    return key, f"{item.title} ({name}, {'+' if item.error > 0 else '−' if item.error < 0 else ''}{abs(item.error):.1f} %)"


_ARROW = ('<svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" '
          'stroke-linecap="round" stroke-linejoin="round"><path d="{d}"/></svg>')


def navigator(items: list[NavItem], *, label: str) -> str:
    """Return the navigator of a list of scale cards.

    Parameters
    ----------
    items : list of NavItem
        The scales, in the order the arrows step through them.
    label : str
        What the scales are, for the strip's accessible name and the list's id.

    Returns
    -------
    str
        The markup; empty for no items.
    """
    if not items:
        return ""
    ident = "navi-" + R.slug(label)
    groups: dict[str, list[str]] = {}
    ticks = []
    for i, item in enumerate(items):
        key, text = _rated(item)
        groups.setdefault(item.group, []).append(f'<option value="{i}">{R.esc(text)}</option>')
        gap = " gap" if i and items[i - 1].group != item.group else ""
        ticks.append(f'<button type="button" class="navi-tick {key}{gap}" data-navi-go="{i}" title="{R.esc(text)}" aria-label="{R.esc(text)}"></button>')
    options = "".join(f'<optgroup label="{R.esc(group)}">{"".join(opts)}</optgroup>' for group, opts in groups.items())
    key_items = "".join(f'<span><i class="navi-tick {k}"></i>{R.esc(name)}, within {upper:g} %</span>' for k, _, name, upper in RATING_CLASSES[:-1])
    key_items += f'<span><i class="navi-tick p"></i>Poor, beyond {RATING_CLASSES[-2][3]:g} %</span>'
    cards = "".join(f'<template data-navi-card="{i}" data-navi-id="{R.esc(item.anchor)}">{item.card}</template>' for i, item in enumerate(items))
    return (f'<div class="navi" data-navi>'
            f'<div class="navi-bar">'
            f'<button type="button" class="navi-step" data-navi-prev aria-label="Previous two scales">{_ARROW.format(d="M12.5 4 6.5 10l6 6")}</button>'
            f'<div class="navi-pick"><label for="{ident}">Go to a scale</label><select id="{ident}" data-navi-select>{options}</select></div>'
            f'<span class="navi-where" data-navi-where aria-live="polite"></span>'
            f'<button type="button" class="navi-step" data-navi-next aria-label="Next two scales">{_ARROW.format(d="M7.5 4l6 6-6 6")}</button>'
            f'<button type="button" class="navi-all" data-navi-all aria-pressed="false">Show all</button>'
            f'</div>'
            f'<div class="navi-strip" role="group" aria-label="{R.esc(label)}, each bar one scale coloured by its rating">{"".join(ticks)}</div>'
            f'<div class="navi-key">{key_items}<span><i class="navi-tick n"></i>Not rated</span></div>'
            f'<noscript><p class="note">Turn on scripts to step through the {len(items)} scales.</p></noscript>'
            f'<div class="grid2 navi-panels" data-navi-panels></div>'
            f'<div hidden>{cards}</div>'
            f'</div>')


NAV_STYLE = """
.navi-bar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:10px 12px;margin:10px 0 0}
.navi-step,.navi-all{display:inline-flex;align-items:center;justify-content:center;min-width:44px;height:44px;border-radius:10px;border:1px solid var(--rule);
background:var(--surface-2);color:var(--ink);font:inherit;cursor:pointer}
.navi-all{padding:0 12px;font-size:.85rem}
.navi-step:hover,.navi-all:hover{border-color:var(--mod)}
.navi-step:disabled{opacity:.4;cursor:default}
.navi-all[aria-pressed="true"]{background:var(--mod);color:var(--surface);border-color:var(--mod)}
.navi-pick{flex:1 1 240px;min-width:0;display:flex;flex-direction:column;gap:2px}
.navi-pick label{font-size:.78rem;color:var(--muted)}
.navi-pick select{height:44px;border-radius:10px;border:1px solid var(--rule);background:var(--surface-2);color:var(--ink);font:inherit;padding:0 10px;width:100%}
.navi-where{font-size:.85rem;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.navi-strip{display:flex;gap:2px;align-items:flex-end;margin:10px 0 2px;padding:6px 2px 0;overflow-x:auto}
.navi-strip .navi-tick{flex:1 0 6px;min-width:6px;height:22px;border:0;border-radius:2px;padding:0;cursor:pointer}
.navi-tick{background:var(--none-bg)}
.navi-tick.e{background:var(--good)}.navi-tick.g{background:var(--good-bg);box-shadow:inset 0 0 0 1px var(--good)}
.navi-tick.f{background:var(--warn-bg);box-shadow:inset 0 0 0 1px var(--warn)}.navi-tick.p{background:var(--bad)}
.navi-strip .navi-tick.on{height:34px;outline:2px solid var(--ink);outline-offset:1px}
.navi-strip .navi-tick.gap{margin-left:10px}
.navi-key{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.78rem;color:var(--muted);margin:2px 0 10px}
.navi-key span{display:inline-flex;align-items:center;gap:5px}
.navi-key i{display:inline-block;width:10px;height:14px;border-radius:2px}
.navi-panels{grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr))}
@media (max-width:520px){.navi-where{width:100%}}
"""
"""The navigator's style, on the page's colour tokens."""

NAV_JS = (
    "(()=>{for(const n of document.querySelectorAll('[data-navi]')){"
    "const T=[...n.querySelectorAll('template[data-navi-card]')],P=n.querySelector('[data-navi-panels]'),S=n.querySelector('[data-navi-select]'),"
    "W=n.querySelector('[data-navi-where]'),B=[...n.querySelectorAll('[data-navi-go]')],A=n.querySelector('[data-navi-all]'),"
    "L=n.querySelector('[data-navi-prev]'),R=n.querySelector('[data-navi-next]'),N=T.length;let s=0,all=false;"
    "const show=()=>{const k=all?T.map((_,i)=>i):[s,s+1].filter(i=>i<N);P.replaceChildren(...k.map(i=>T[i].content.cloneNode(true)));"
    "S.value=String(s);W.textContent=all?`All ${N} scales`:(k.length>1?`Scales ${s+1} and ${s+2} of ${N}`:`Scale ${s+1} of ${N}`);"
    "B.forEach((b,i)=>b.classList.toggle('on',!all&&(i===s||i===s+1)));L.disabled=all||s<=0;R.disabled=all||s+2>=N;"
    "A.setAttribute('aria-pressed',String(all));A.textContent=all?'Show two':'Show all'};"
    "const go=i=>{s=Math.max(0,Math.min(i,Math.max(0,N-2)));all=false;show()};"
    "L.addEventListener('click',()=>go(s-2));R.addEventListener('click',()=>go(s+2));S.addEventListener('change',()=>go(Number(S.value)));"
    "B.forEach((b,i)=>b.addEventListener('click',()=>go(i)));A.addEventListener('click',()=>{all=!all;show()});"
    "n.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowLeft'&&s>0){go(s-2);e.preventDefault()}"
    "else if(e.key==='ArrowRight'&&s+2<N){go(s+2);e.preventDefault()}});"
    "const hash=()=>{const id=decodeURIComponent(location.hash.slice(1)),i=T.findIndex(t=>t.dataset.naviId===id);"
    "if(i<0)return;go(i);requestAnimationFrame(()=>{const el=document.getElementById(id);if(el)el.scrollIntoView()})};"
    "addEventListener('hashchange',hash);show();hash()}})();"
)
"""The navigator's code: every navigator on the page, its cards cloned from their templates on demand."""

NAV_SCRIPT = f"<script>{NAV_JS}</script>"
"""The navigator's code as a script element, for a page with no other script."""


def with_navigator(script: str) -> str:
    """Return a page's one script element with the navigator's code added, or the navigator's own element when the page has none.

    Parameters
    ----------
    script : str
        The page's script element, ``<script>…</script>``, or empty.

    Returns
    -------
    str
        One script element.
    """
    return script.removesuffix("</script>") + NAV_JS + "</script>" if script else NAV_SCRIPT
