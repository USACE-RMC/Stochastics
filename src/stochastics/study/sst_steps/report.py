"""The ``report`` step: the Nonparametric SST page of a study, from the tables the rainfall steps write.

It is the last of ``sst_steps.STEPS``; the page is drawn by the report family in ``stochastics.study.report``
(``nonparametric_sst``). The study file's ``checks`` block, which the study keeps as written, is read here into
``report.nonparametric_sst_rules.CheckSettings`` (``report_checks``).

Beside the tables it writes ``basin_setup.json``, the basin's facts, and ``run_inputs.json``, what the page shows of the run's inputs: the
watershed's and the sub-basins' files, the field that labels a sub-basin file, the domain's file, and the catalog with the selection its own
provenance records. The page reads both, as it reads the tables.

A domain the ``domain`` step built (``slam`` or ``grow``) has its ``stochastics.domain-build`` record copied into the tables folder as
``domain_build.json``, the record the page's transposition-domain section and its domain row read; ``run_inputs.json`` then also holds
``domain_build`` (method, qualification, and the grown domain's placements the ``geometry`` step dropped off the catalog's data).
The copy is marked by ``COPIED_MARK`` beside it; a later run of a user polygon removes a marked copy (and only a marked one, so a
record another program put in the tables folder stays), so the page never draws an earlier built domain for a user polygon.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stochastics.study.sst_study import SstStudy

    from stochastics.study.report.nonparametric_sst_rules import CheckSettings

__all__ = ["COPIED_MARK", "report_checks", "report_settings", "run", "run_inputs"]

COPIED_MARK = "domain_build.copied"
"""The mark, beside the tables folder's ``domain_build.json``, that the record is the domain step's copy."""


def report_checks(study: SstStudy) -> CheckSettings | None:
    """Return a study's report thresholds.

    Parameters
    ----------
    study : SstStudy
        The study; its ``checks`` is the study file's block, or thresholds already read.

    Returns
    -------
    CheckSettings or None
        The thresholds, or None for the defaults.

    Raises
    ------
    ValueError
        If the block names an unknown threshold or a value out of range.
    """
    from stochastics.study.report.nonparametric_sst_rules import CheckSettings

    checks = study.checks
    return CheckSettings.from_dict(checks) if isinstance(checks, dict) else checks


def report_settings(study: SstStudy) -> dict:
    """Return what shapes the page: the basin's facts, the recipe, and the thresholds when the study changes any.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    dict
        The step's settings, which enter its digest.
    """
    from stochastics.study.sst import recipe_record

    from stochastics.study.report.nonparametric_sst_rules import CheckSettings

    settings = {"setup": asdict(study.setup), "recipe": recipe_record(study.recipe)}
    checks = report_checks(study)
    if checks is not None and checks != CheckSettings():
        settings["checks"] = asdict(checks)
    return settings


def run_inputs(study: SstStudy) -> dict:
    """Return what the page shows of a run's inputs: file names, the sub-basin field, and the catalog's own record of its selection.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    dict
        ``watershed``, ``subbasins`` (None without them), ``subbasin_field`` (None for a folder of GeoJSON files), ``domain`` and
        ``catalog``: its file, storms, block length and separation in hours, and selection, where the blob is built; ``uncertainty``,
        the limits as ``stochastics.recipe.study.resolve_uncertainty`` resolved them (method, opt-in and qualification); and, where the
        tables wrote them, ``arrivals`` (the count law of a law other than Poisson, ``arrivals.json``), ``limits``
        (``limits.json``) and ``parent`` (``parent.json``).
    """
    catalog: dict = {"file": Path(study.catalog).name}
    if Path(study.catalog).exists():
        from stochastics.catalog.blob import read_blob_header

        header = read_blob_header(study.catalog)
        catalog |= {"storms": len(header.storms), "duration_hours": float(header.duration_hours),
                    "separation_hours": float(header.time_separation_hours), "selection": str((header.provenance or {}).get("selection") or "")}
    inputs = {"watershed": Path(study.watershed).name, "subbasins": Path(study.subbasins).name if study.subbasins is not None else None,
              "subbasin_field": study.subbasin_field, "domain": Path(study.domain).name, "catalog": catalog,
              "uncertainty": study.uncertainty.record}
    for key in ("arrivals", "limits", "parent"):
        path = study.tables / f"{key}.json"
        if path.exists():
            inputs[key] = json.loads(path.read_text("utf-8"))
    built = _built_domain(study)
    return inputs | ({"domain_build": built} if built is not None else {})


def _built_domain(study: SstStudy) -> dict | None:
    """Return the built domain's method, qualification and dropped placements; None for a user polygon or before the domain step ran."""
    if study.recipe.domain.method == "user":
        return None
    from stochastics.study.sst_steps import domain as domain_step

    path = domain_step.record_path(study)
    if not path.exists():
        return None
    record = json.loads(path.read_text("utf-8"))
    dropped = None
    if Path(study.geometry).exists():
        import numpy as np

        with np.load(study.geometry) as masks:
            if "placements_dropped" in masks:
                dropped = int(masks["placements_dropped"][0])
    return {"method": record.get("method"), "qualification": record.get("qualification"), "placements_dropped": dropped}


def run(study: SstStudy, progress) -> None:
    """Write ``basin_setup.json``, ``run_inputs.json`` and the map beside the tables, and the page ``report.html``.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        Not counted; the page is one piece of work.

    Raises
    ------
    FileNotFoundError
        If the domain step's record of a built domain is absent.
    """
    from stochastics.study.report.nonparametric_sst import build_report

    study.out_dir.mkdir(parents=True, exist_ok=True)
    copy, mark = study.tables / "domain_build.json", study.tables / COPIED_MARK
    if study.recipe.domain.method != "user":
        from stochastics.study.sst_steps import domain as domain_step

        study.tables.mkdir(parents=True, exist_ok=True)
        mark.write_text(f"{domain_step.record_path(study)}\n", "utf-8")  # first: a copy cut short is still a marked one
        shutil.copyfile(domain_step.record_path(study), copy)
    elif mark.exists():  # an earlier built domain's copy; a user polygon has no build record
        copy.unlink(missing_ok=True)
        mark.unlink()
    (study.out_dir / "basin_setup.json").write_bytes((json.dumps(asdict(study.setup), indent=1) + "\n").encode("utf-8"))
    (study.out_dir / "run_inputs.json").write_bytes((json.dumps(run_inputs(study), indent=1, sort_keys=True) + "\n").encode("utf-8"))
    target = study.out_dir / "gis" / "map.json"
    if study.basin_map is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(study.basin_map, target)
    else:  # no prepared map: draw this study's own watershed, sub-basins and domain, so the page's maps are drawn
        drawn = _own_map(study)
        if drawn is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((json.dumps(drawn, separators=(",", ":")) + "\n").encode("utf-8"))
    from stochastics.study.report.sst_gates import read_gates

    gates = read_gates(study.out_dir)
    if gates and gates.get("stopped_at"):
        page = early_exit_page(study)
    else:
        page = build_report(study.out_dir, study.recipe, study.setup, report_checks(study))
    (study.out_dir / "report.html").write_bytes(page.encode("utf-8"))


def early_exit_page(study: SstStudy) -> str:
    """Return the page of a run a gate stopped (``recipes.early_exit``), with the basin and domain map drawn from its own polygons.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str
        The page. A map the polygons cannot give is left out, so a stop caused by an input still gets its page.
    """
    from stochastics.study.report import basin_map
    from stochastics.study.report.early_exit import build_early_exit

    drawn = _own_map(study)
    map_html = "" if drawn is None else basin_map.basin_map_svg(drawn, title=f"{study.setup.basin} and its transposition domain", show_domain=True)
    return build_early_exit(study.out_dir, study.setup, map_html=map_html)


def _own_map(study: SstStudy) -> dict | None:
    """Return the map document of this study's own watershed, sub-basins and domain (``basin_map.map_document``), or None when the polygons cannot give one."""
    from stochastics.study.report import basin_map

    try:
        return basin_map.map_document(study.watershed, study.subbasins, study.subbasin_field, study.domain if Path(study.domain).exists() else None)
    except (OSError, ValueError, ImportError):
        return None
