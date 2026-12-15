"""The steps that build a study's catalog from the AORC archive, from its watershed and domain alone, and the gates that stop a run early.

A study whose file holds a ``catalog_build`` block (``sst_study.CatalogBuild``) builds its own catalog; these steps do nothing for any
other study. Both methods start alike:

``archive_geometry``  the watershed and domain in longitude and latitude, the inputs gate's *domain contains the basin*, and the scan geometry
                      (``gridded.mirror.geometry.build_scan_geometry``), written once per pair of input files.
``archive_fetch``     every precipitation chunk the windows read (``gridded.scan.scan_chunk_keys``), after its budget: the inputs gate's *disk space*
                      fails when the fetch would leave less than ``CatalogBuild.min_free_gb`` free, and *AORC chunks* when objects are
                      still missing after it.
``sampling_map``      the 4-km SHG sampling map of the domain (``gridded.mirror.extract.build_sampling_map``), the grid the catalog is
                      written on (``measure.catalog_grid``).

``archive-top`` then mirrors a stormhub build:

``archive_stats``     the storm statistics of every window start (``gridded.mirror.stats.run_storm_stats``).
``archive_rank``      the stormhub ranking (``gridded.mirror.ranking.run_storm_ranking``).
``archive_catalog``   the top ``CatalogBuild.top`` storms by overall rank through ``stochastics gridded catalog``; the catalog gate's *stormhub
                      parity* warns when fewer than ``PARITY_SHARE`` of a stormhub build's top storms are among them. When the recipe
                      co-transposes temperature, the storms' temperature chunks are fetched first (the gate's *temperature chunks*,
                      failing when they would not fit at once) and the catalog carries each storm's daily temperature, filled
                      by the hour-day-cell rule (``--temperature-gap-fill``).

``pot-groups`` runs after the study's geometry, record and normal grids, on the POT recipe's hourly sample:

``pot_record``        the daily record and cube (``day_cube``) and the hourly pass (``hour_pass``), each reused while its stamp is current.
``pot_threshold``     the threshold and Poisson tables (``pot_score.threshold_tables``) and the threshold, stability first
                      (``pot_fit.stable_threshold``) or stated: the threshold gate fails with no stable line or a rate under ``FAIL_RATE`` pairs a
                      placement a year at it, and warns on Poisson counts and a score test that never reaches 0.10.
``pot_catalog``       every storm group at least the threshold deep (``pot_build.build``), with each storm's temperature when the recipe
                      co-transposes it, and its GPA ladder: the catalog gate fails under ``FAIL_STORMS_PER_YEAR`` storms a year or a ladder
                      that holds above ``pot_ladder.FAIL_PAIRS`` pairs a year, and warns below ``pot_ladder.PASS_PAIRS``.

Each step writes what the report reads into the study's tables: ``pot_threshold.csv``, ``pot_sites.csv``,
``pot_threshold_choice.json``, ``gpa_ladder.csv``, ``catalog_selection.json`` and ``parity.csv``. A step's run report and the lines it
prints go to ``archive/`` under ``data_dir``.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from stochastics.study.sst_run import GateVerdict
from stochastics.study.sst_study import SstStudy

__all__ = ["BUILD_TEMPERATURE_GAP_FILL", "CONTAINMENT_TOLERANCE", "FAIL_RATE", "FAIL_STORMS_PER_YEAR", "PARITY_SHARE", "POISSON_SHARE", "containment", "lonlat_inputs",
           "parity", "run_fetch", "run_geometry", "run_pot_catalog", "run_pot_record", "run_pot_threshold", "run_rank", "run_sampling_map",
           "run_stats", "run_top_catalog", "skip", "threshold_verdicts"]

CONTAINMENT_TOLERANCE = 0.001
"""The share of the watershed's area that may lie outside the domain before the inputs gate fails: digitizing slivers only."""

FAIL_RATE = -math.log(0.2)
"""Pairs a placement a year at the threshold below which the threshold gate fails: the AEP 0.8 completeness bound, about 1.6."""

POISSON_SHARE = 0.10
"""The share of sampled placements rejecting Poisson counts at the threshold above which the threshold gate warns."""

FAIL_STORMS_PER_YEAR = 3.0
"""Storms a record year below which the catalog gate fails: too few to place a frequent end."""

PARITY_SHARE = 0.95
"""The share of a stormhub build's top storms the catalog must hold before the catalog gate's *stormhub parity* warns."""

BUILD_TEMPERATURE_GAP_FILL = "hour-day-cell"
"""The gap fill a POT co-catalog's temperature is built with (``stochastics.catalog.blob.TEMPERATURE_GAP_FILL``): a model binds only
finite temperatures, and a block read unfilled keeps NaN where the archive never covers a cell or drops an hour."""

STAGED_COMPRESSION = 4.0
"""A cautious zstd ratio of staged float32 temperature blocks, for the disk check of a fetch done a year at a time: Duwamish's 2,186
storms staged at about 5 to 1."""

LAST_HOUR = "T23"
"""The fetch reaches the last hour of the last start day, so the hourly record reads whole days."""


def skip(study: SstStudy, method: str | None = None) -> str | None:
    """Return why a build step has nothing to do: the study builds no catalog, or builds it by the other method.

    Parameters
    ----------
    study : SstStudy
        The study.
    method : str, optional
        The method the step belongs to; None for the steps both methods run.

    Returns
    -------
    str or None
        The reason, or None when the step applies.
    """
    build = study.catalog_build
    if build is None:
        return "the study supplies its catalog"
    if method is not None and build.method != method:
        return f"the study builds its catalog by {build.method}"
    return None


def _folder(study: SstStudy) -> Path:
    """Return the study's archive folder, created."""
    study.archive_dir.mkdir(parents=True, exist_ok=True)
    return study.archive_dir


def _geometry_path(study: SstStudy) -> Path:
    """Return the scan geometry's folder, ``<name>.geometry`` in the archive folder."""
    return study.archive_dir / f"{study.name}.geometry"


def _cache(study: SstStudy):
    """Return the study's chunk cache: its ``aorc_cache``, else the Stochastics default root, reading the build's further roots too."""
    from stochastics.gridded.cache import ChunkCache, default_cache_root

    roots = list(study.catalog_build.read_cache_dirs) if study.catalog_build is not None else []
    return ChunkCache(study.aorc_cache if study.aorc_cache is not None else default_cache_root(), read_roots=roots)


def _fetcher(study: SstStudy, cache):
    """Return the anonymous HTTPS fetcher of the AORC stores into ``cache``: the public bucket over kept-alive connections, one a
    download thread, closed when each fetch ends (``StoreFetcher``'s own source)."""
    from stochastics.gridded.fetch import StoreFetcher

    return StoreFetcher(cache, max_workers=study.catalog_build.fetch_workers)


def _write_json(path: Path, document) -> None:
    """Write a JSON document, LF endings, keys in their order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(document, indent=1, default=str) + "\n").encode("utf-8"))


def _write_csv(path: Path, header, rows) -> None:
    """Write a CSV table with LF endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _shapely(polygon):
    """Return a package polygon as a shapely geometry, its rings combined even-odd (outer boundaries and holes alike)."""
    import shapely

    shape = None
    for ring in polygon.rings:
        part = shapely.Polygon(np.column_stack([ring.x, ring.y]))
        shape = part if shape is None else shape.symmetric_difference(part)
    return shape


def lonlat_inputs(study: SstStudy) -> tuple[Path, Path]:
    """Return the watershed and domain as GeoJSON in longitude and latitude, which the scan geometry reads.

    A GeoJSON input is used as it is (GeoJSON is longitude and latitude); any other polygon file is read with every feature together
    (``geometry.read_polygon``) and written to the archive folder in WGS 84.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    tuple of pathlib.Path
        The watershed's and the domain's GeoJSON files.
    """
    paths = []
    for role, source in (("watershed", Path(study.watershed)), ("domain", Path(study.domain))):
        if source.suffix.lower() in (".geojson", ".json"):
            paths.append(source)
            continue
        import shapely
        from pyproj import Transformer
        from shapely.ops import transform

        from stochastics.study.sst_steps.geometry import read_polygon

        to_lonlat = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True).transform
        polygon = transform(to_lonlat, _shapely(read_polygon(source)))
        target = _folder(study) / f"{role}.geojson"
        feature = {"type": "Feature", "properties": {"name": role, "source": source.name}, "geometry": json.loads(shapely.to_geojson(polygon))}
        _write_json(target, {"type": "FeatureCollection", "features": [feature]})
        paths.append(target)
    return paths[0], paths[1]


def containment(study: SstStudy) -> float:
    """Return the share of the watershed's area outside the domain, on the catalog's equal-area projection.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    float
        The share, 0 when the domain holds the whole watershed.
    """
    from stochastics.study.sst_steps.geometry import read_polygon

    watershed, domain = _shapely(read_polygon(study.watershed)), _shapely(read_polygon(study.domain))
    return float(watershed.difference(domain).area / watershed.area)


def run_geometry(study: SstStudy, progress) -> list[GateVerdict]:
    """Grade the inputs gate's *domain contains the basin*, then build the scan geometry unless the folder already holds the one of these files.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        The run's progress.

    Returns
    -------
    list of GateVerdict
        The containment verdict.
    """
    outside = containment(study)
    held = outside <= CONTAINMENT_TOLERANCE
    verdict = GateVerdict("inputs", "domain-contains-basin", "The transposition domain contains the basin", "pass" if held else "fail", outside,
                          f"fail when more than {CONTAINMENT_TOLERANCE:.1%} of the basin lies outside",
                          f"{outside:.2%} of the basin's area lies outside the domain.",
                          "Enlarge the domain so it holds the whole basin; a storm can only be transposed onto the basin from inside it.")
    if not held:
        return [verdict]
    from stochastics.gridded.mirror.geometry import PROBE_YEAR, build_scan_geometry, probe_plan
    from stochastics.gridded.scan_geometry import read_geometry, write_geometry

    watershed, domain = lonlat_inputs(study)
    path = _geometry_path(study)
    if path.is_dir():
        import hashlib

        existing = read_geometry(path)
        if (existing.domain.sha256, existing.watershed.sha256) == tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (domain, watershed)):
            return [verdict]
        import shutil

        shutil.rmtree(path)
    cache = _cache(study)
    fetcher = _fetcher(study, cache)
    fetcher.probe_stores([PROBE_YEAR])
    fetcher.ensure_metadata(PROBE_YEAR)
    fetcher.fetch({PROBE_YEAR: list(probe_plan(cache, domain).keys)}, progress=lambda done, total: progress.count(done, total))
    write_geometry(path, build_scan_geometry(cache, domain, watershed))
    return [verdict]


def _fetch_plan(study: SstStudy, cache, fetcher) -> dict:
    """Return the chunk keys by store year that the windows of the build's period read, every store's metadata cached."""
    from stochastics.gridded.scan import parse_hour, scan_chunk_keys, touched_store_years
    from stochastics.gridded.scan_geometry import read_geometry

    build = study.catalog_build
    first, last = parse_hour(build.first_start), parse_hour(build.last_start[:10] + LAST_HOUR)
    duration = study.duration_hours
    snapshot = fetcher.probe_stores(touched_store_years(first, last, duration))
    absent = sorted(year for year, entry in snapshot.items() if entry is None)
    if absent:
        raise ValueError(f"Study {study.name}: the AORC archive has no store for {', '.join(map(str, absent))}, which the windows from "
                         f"{build.first_start} through {build.last_start} read; choose a period inside the archive's years.")
    for year in sorted(snapshot):
        fetcher.ensure_metadata(year)
    return scan_chunk_keys(cache, read_geometry(_geometry_path(study)).grid.window, first, last, duration)


def run_fetch(study: SstStudy, progress) -> list[GateVerdict]:
    """Fetch every precipitation chunk the build reads after its budget, grading the inputs gate's *disk space* and *AORC chunks*.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        Counts objects fetched.

    Returns
    -------
    list of GateVerdict
        The disk-space verdict, and the chunks verdict when the fetch ran.
    """
    from dataclasses import asdict

    build = study.catalog_build
    cache = _cache(study)
    fetcher = _fetcher(study, cache)
    keys = _fetch_plan(study, cache, fetcher)
    budget = fetcher.budget(keys)
    after_gb = (budget.free_disk_bytes - budget.bytes_estimated) / 1e9
    room = after_gb >= build.min_free_gb or budget.objects_to_fetch == 0
    space = GateVerdict("inputs", "disk-space", "The chunk cache's volume has room for the fetch", "pass" if room else "fail", after_gb,
                        f"fail when under {build.min_free_gb:g} GB would stay free",
                        f"{budget.objects_to_fetch:,} objects, about {budget.bytes_estimated / 1e9:.1f} GB, to fetch; {after_gb:.1f} GB free after.",
                        "Free space on the cache's volume, or point aorc_cache at a volume with room, then rerun.")
    document = {"budget": asdict(budget), "fetch": None}
    if not room:
        _write_json(_folder(study) / "fetch.json", document)
        return [space]
    result = fetcher.fetch(keys, progress=lambda done, total: progress.count(done, total))
    remaining = fetcher.budget(keys).objects_to_fetch
    document["fetch"] = asdict(result)
    _write_json(_folder(study) / "fetch.json", document)
    chunks = GateVerdict("inputs", "aorc-chunks", "Every AORC chunk the windows read is cached", "pass" if remaining == 0 else "fail", float(remaining),
                         "fail when any object is still missing", f"{result.fetched:,} fetched, {result.skipped:,} already cached, "
                         f"{remaining:,} still missing.", "Rerun the run; the fetch resumes. A persistent gap means the source is unreachable.")
    return [space, chunks]


def run_sampling_map(study: SstStudy, progress) -> None:
    """Build the domain's 4-km sampling map at ``study.sampling_map``, unless it is the map of this geometry and duration.

    A map the study supplies (one outside its archive folder, which earlier products such as a POT record were built through) is only
    read, never rebuilt or removed.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        The run's progress.
    """
    import shutil

    from stochastics.gridded.mirror.extract import build_sampling_map, read_sampling_map, write_sampling_map
    from stochastics.gridded.scan_geometry import read_geometry
    from stochastics.gridded.stamps import read_store_coordinates

    path = Path(study.sampling_map)
    if path.exists() and path.resolve().parent != study.archive_dir.resolve():
        read_sampling_map(path)  # a supplied map: checked, kept as it is
        return
    geometry = read_geometry(_geometry_path(study))
    if path.is_dir():
        existing = read_sampling_map(path)
        if existing.geometry_fingerprint == geometry.fingerprint and existing.band_count == study.duration_hours:
            return
        shutil.rmtree(path)
    _, domain = lonlat_inputs(study)
    coordinates = read_store_coordinates(_cache(study), geometry.probe.year)
    write_sampling_map(path, build_sampling_map(geometry, domain, coordinates.latitude, coordinates.longitude, band_count=study.duration_hours))


def run_stats(study: SstStudy, progress) -> None:
    """Write the storm statistics of every window start, ``storm-stats.csv`` in the archive folder.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        Counts calendar years.
    """
    from stochastics.gridded.mirror.stats import run_storm_stats

    build = study.catalog_build
    report = run_storm_stats(_geometry_path(study), _cache(study).root, build.first_start, build.last_start, _folder(study) / "storm-stats.csv",
                             duration_h=study.duration_hours, check_every_h=build.check_every_hours, workers=build.workers,
                             progress=lambda done, total, year: progress.count(done, total))
    _write_json(_folder(study) / "stats.json", {"rows": report.rows, "windows": report.windows, "elapsed_seconds": report.elapsed_seconds,
                                                "peak_rss_bytes": report.peak_rss_bytes, "inputs_fingerprint": report.inputs_fingerprint})


def run_rank(study: SstStudy, progress) -> None:
    """Rank the statistics as stormhub does, ``ranked-storms.csv`` in the archive folder.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        The run's progress.
    """
    from stochastics.gridded.mirror.ranking import run_storm_ranking

    build = study.catalog_build
    run_storm_ranking(_folder(study) / "storm-stats.csv", _folder(study) / "ranked-storms.csv", threshold_in=build.rank_threshold_in,
                      duration_h=study.duration_hours, profile=build.ranking_profile)


def _ranked_dates(path: Path) -> list[str]:
    """Return a ranking table's window starts in rank order."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["por_rank"]))
    return [row["storm_date"] for row in rows]


def parity(ours: Path, stormhub: Path, top: int) -> dict:
    """Return how many of a stormhub build's top storms a ranking's top storms hold.

    Parameters
    ----------
    ours : pathlib.Path
        This build's ``ranked-storms.csv``.
    stormhub : pathlib.Path
        The stormhub build's ``ranked-storms.csv``, or a folder holding it.
    top : int
        The storms compared from each, by overall rank.

    Returns
    -------
    dict
        ``compared``, ``shared``, ``share`` and the rank-1 storms of each.
    """
    theirs_path = Path(stormhub)
    if theirs_path.is_dir():
        found = sorted(theirs_path.rglob("ranked-storms.csv"))
        if not found:
            raise FileNotFoundError(f"No ranked-storms.csv under {theirs_path}.")
        theirs_path = found[0]
    mine, theirs = _ranked_dates(ours)[:top], _ranked_dates(theirs_path)[:top]
    compared = min(len(mine), len(theirs))
    shared = len(set(mine[:compared]) & set(theirs[:compared]))
    return {"compared": compared, "shared": shared, "share": shared / compared if compared else math.nan,
            "first_ours": mine[0] if mine else "", "first_stormhub": theirs[0] if theirs else "",
            # named within the stormhub build's folder, never by a machine path, since parity.csv is a table of the page
            "stormhub_ranking": theirs_path.relative_to(stormhub).as_posix() if Path(stormhub).is_dir() else theirs_path.name}


def run_top_catalog(study: SstStudy, progress) -> list[GateVerdict]:
    """Write the catalog of the top storms by overall rank (``stochastics gridded catalog``) and grade the catalog gate.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        The run's progress.

    Returns
    -------
    list of GateVerdict
        The storms-a-year verdict, the *temperature chunks* verdict when the recipe co-transposes temperature (the catalog then
        carries each storm's daily temperature, ``CatalogBuild.temperature_days`` days from its storm date), and the stormhub
        parity verdict when the build names a stormhub build. A temperature fetch with no room fails the gate before the
        catalog is built.
    """
    import io

    from stochastics.cli.gridded import run_command

    build = study.catalog_build
    folder = _folder(study)
    ranked = len(_ranked_dates(folder / "ranked-storms.csv"))
    top = min(build.top, ranked)
    study.catalog.parent.mkdir(parents=True, exist_ok=True)
    warm: list[GateVerdict] = []
    temperature: list[str] = []
    if study.recipe.temperature.mode == "co-transposed":
        dates = [datetime.fromisoformat(text) for text in _ranked_dates(folder / "ranked-storms.csv")[:top]]
        warm = _top_temperature(study, dates)
        if warm[0].grade == "fail":
            return warm
        # Filled as the POT build fills it (a model binds only finite temperatures), on the sampling map the fetch was
        # planned on, read from the caches the chunks may sit in.
        temperature = ["--temperature-days", str(build.temperature_days), "--temperature-gap-fill", BUILD_TEMPERATURE_GAP_FILL,
                       "--sampling-map", str(study.sampling_map),
                       *(part for root in build.read_cache_dirs for part in ("--read-cache-dir", str(root)))]
    out = io.StringIO()
    status = run_command(["catalog", "--geometry", str(_geometry_path(study)), "--storm-stats", str(folder / "storm-stats.csv"),
                          "--ranked-storms", str(folder / "ranked-storms.csv"), "--top", str(top), "--record-years", repr(build.record_years),
                          "--duration", str(study.duration_hours), "--cache-dir", str(_cache(study).root), "--workers", str(build.workers),
                          "--codec", "zstd-f32", "--out", str(study.catalog), "--report", str(folder / "catalog.json"), *temperature], out)
    (folder / "catalog.log").write_text(out.getvalue(), "utf-8")
    if status != 0:
        raise RuntimeError(f"Study {study.name}: the catalog command ended with status {status}; see {folder / 'catalog.log'}.")
    per_year = top / build.record_years
    verdicts = [_storms_verdict(per_year, top), *warm]
    selection = {"label": build.label, "method": build.method, "selection": "top", "storms": top, "storms_per_year": per_year,
                 "record_years": build.record_years, "ranking_profile": build.ranking_profile, "u_in": None}
    if build.stormhub is not None:
        found = parity(folder / "ranked-storms.csv", build.stormhub, top)
        _write_csv(study.tables / "parity.csv", ["metric", "value"], [[key, value] for key, value in found.items()])
        selection["parity_share"] = found["share"]
        good = found["share"] >= PARITY_SHARE
        verdicts.append(GateVerdict("catalog", "stormhub-parity", "The catalog holds the stormhub build's top storms", "pass" if good else "warn",
                                    found["share"], f"warn under {PARITY_SHARE:.0%}",
                                    f"{found['shared']:,} of the stormhub build's top {found['compared']:,} storms are in the catalog.",
                                    "Compare the two rankings' statistics; a different domain, watershed or ranking profile moves storms."))
    _write_json(study.tables / "catalog_selection.json", selection)
    return verdicts


def _storms_verdict(per_year: float, storms: int) -> GateVerdict:
    """Return the catalog gate's *storms a year*."""
    enough = per_year >= FAIL_STORMS_PER_YEAR
    return GateVerdict("catalog", "storms-per-year", "The catalog holds enough storms a year", "pass" if enough else "fail", per_year,
                       f"fail under {FAIL_STORMS_PER_YEAR:g}", f"{storms:,} storms, {per_year:.1f} a record year.",
                       "Lower the threshold or widen the domain so the catalog reaches the frequent end.")


def run_pot_record(study: SstStudy, progress) -> None:
    """Build the POT recipe's daily record and cube and its hourly pass, each reused while its stamp is current.

    Parameters
    ----------
    study : SstStudy
        The study, after its geometry, record and normal grids.
    progress : Progress
        Counts days read.
    """
    from stochastics.study.sst_steps import day_cube, hour_pass

    workers = study.catalog_build.workers
    day_cube.run(study, progress, workers=workers)
    hour_pass.run(study, progress, workers=workers)


def _grid_name(study: SstStudy) -> str:
    """Return the stored name of the study's normal grid, the field POT runs on."""
    from stochastics.study.sst_steps.common import resolved_grid, stored_grid

    return stored_grid(resolved_grid(study))


def threshold_verdicts(choice, site_rows) -> list[GateVerdict]:
    """Return the threshold gate's verdicts of a threshold choice and the Poisson table.

    Parameters
    ----------
    choice : ThresholdChoice
        The threshold (``pot_fit.stable_threshold``, or a stated one).
    site_rows : sequence of sequence
        The Poisson table's rows (``pot_score.SITE_COLUMNS``).

    Returns
    -------
    list of GateVerdict
        *Stable threshold*, *rate at the threshold*, *Poisson counts* and *score test*, the last three ``not available`` with no threshold.
    """
    found = choice.u_in is not None
    verdicts = [GateVerdict("threshold", "threshold-stable", "A threshold whose GPD is stable", "pass" if found else "fail",
                            choice.u_in, "fail when no line is stable", choice.reason,
                            "Read the threshold plots: widen the domain or lengthen the record so the shape settles, or state a threshold.")]
    if not found:
        return verdicts + [GateVerdict("threshold", name, label, "not available", None, line, "No threshold was chosen.", "")
                           for name, label, line in (("rate-at-threshold", "Pairs a year at the threshold", f"fail under {FAIL_RATE:.2f}"),
                                                     ("poisson-counts", "Poisson counts at the threshold", f"warn over {POISSON_SHARE:.0%}"),
                                                     ("score-test", "The score test reaches 0.10", "warn when it never does"))]
    rate = choice.rate_at_u
    verdicts.append(GateVerdict("threshold", "rate-at-threshold", "Pairs a year at the threshold", "pass" if rate >= FAIL_RATE else "fail", rate,
                                f"fail under {FAIL_RATE:.2f} (AEP 0.8 completeness)", f"{rate:.2f} placed pairs a placement a year above {choice.u_in:g} in.",
                                "The threshold is too high to reach the frequent end; state a lower one."))
    rows = sorted((r for r in site_rows if float(r[0]) >= choice.u_in), key=lambda r: float(r[0]))
    if rows:
        share, dispersion = float(rows[0][3]), float(rows[0][2])
        fix = ("Counts vary more than Poisson (overdispersed): expect the frequent end to run high under Poisson arrivals; consider a "
               "count law with overdispersion." if dispersion > 1.0 else
               "Counts are more regular than Poisson (underdispersed): Poisson arrivals give too many years without a storm, so expect "
               "the frequent end to run low; consider a count law with less spread than Poisson.")
        verdicts.append(GateVerdict("threshold", "poisson-counts", "Poisson counts at the threshold", "pass" if share <= POISSON_SHARE else "warn", share,
                                    f"warn over {POISSON_SHARE:.0%} of placements", f"{share:.1%} of sampled placements reject Poisson counts at "
                                    f"{float(rows[0][0]):g} in (dispersion {dispersion:.2f}).", fix))
    else:
        verdicts.append(GateVerdict("threshold", "poisson-counts", "Poisson counts at the threshold", "not available", None,
                                    f"warn over {POISSON_SHARE:.0%} of placements", "No line of the Poisson table is at or above the threshold.", ""))
    low = "score-test-under-0.10" in choice.flags
    verdicts.append(GateVerdict("threshold", "score-test", "The score test reaches 0.10 at some line", "warn" if low else "pass", None,
                                "warn when no line reaches 0.10", "The blocked score test stays under 0.10 at every line." if low
                                else "The blocked score test reaches 0.10.",
                                "The test over-rejects at 45 years; read the shape and modified-scale plots before trusting the line."))
    return verdicts


def run_pot_threshold(study: SstStudy, progress) -> list[GateVerdict]:
    """Write the threshold and Poisson tables, choose the threshold and grade the threshold gate.

    Parameters
    ----------
    study : SstStudy
        The study, after ``pot_record``.
    progress : Progress
        The run's progress.

    Returns
    -------
    list of GateVerdict
        The threshold gate's verdicts (``threshold_verdicts``).
    """
    from stochastics.study.sst_steps.hour_pass import START_DAYS
    from stochastics.study.sst_steps.pot_fit import ThresholdChoice, stable_threshold
    from stochastics.study.sst_steps.pot_score import SITE_COLUMNS, THRESHOLD_COLUMNS, threshold_tables

    stream = np.load(study.pot_dir / "hourly" / f"stream_{_grid_name(study)}.npz")
    placements = int(np.load(study.pot_dir / "placements.npz")["row_shift"].size)
    threshold_rows, site_rows = threshold_tables(stream, years=START_DAYS / 365.25, placements=placements)
    _write_csv(study.tables / "pot_threshold.csv", THRESHOLD_COLUMNS, threshold_rows)
    _write_csv(study.tables / "pot_sites.csv", SITE_COLUMNS, site_rows)
    stated = study.catalog_build.threshold
    rows = [dict(zip(THRESHOLD_COLUMNS, row)) for row in threshold_rows]
    if stated == "stable":
        choice = stable_threshold(rows)
    else:
        above = [r for r in rows if r["u_in"] <= stated]
        rate = above[-1]["rate"] if above else None
        choice = ThresholdChoice(float(stated), f"{stated:g} in, stated in the study file.", rate, stable_threshold(rows).flags)
    _write_json(study.tables / "pot_threshold_choice.json", choice.to_dict())
    return threshold_verdicts(choice, site_rows)


def _temperature_plan(study: SstStudy, dates: list[datetime]) -> tuple[dict, object, object]:
    """Return the temperature chunks the storms dated ``dates`` read that the cache lacks, by store year, their fetch budget and the fetcher."""
    from stochastics.gridded.mirror.extract import read_sampling_map
    from stochastics.gridded.temperature import DailyTemperatureExtractor

    cache = _cache(study)
    with DailyTemperatureExtractor(cache, read_sampling_map(study.sampling_map), days=study.catalog_build.temperature_days) as extractor:
        planned = extractor.required_chunks(dates)
    keys = {year: [k for k in names if not (cache.is_cached(year, k) or cache.is_absent(year, k))] for year, names in planned.items()}
    keys = {year: names for year, names in keys.items() if names}
    fetcher = _fetcher(study, cache)
    return keys, fetcher.budget(keys), fetcher


def _top_temperature(study: SstStudy, dates: list[datetime]) -> list[GateVerdict]:
    """Fetch the temperature chunks the top catalog's storms read, grading the catalog gate's *temperature chunks*.

    A top catalog is written by one command that reads every chunk from the cache, so the chunks must fit on disk at once; a
    fetch that would leave less than ``CatalogBuild.temperature_floor_gb`` free fails the gate before the catalog is built.
    """
    build = study.catalog_build
    keys, budget, fetcher = _temperature_plan(study, dates)
    after_gb = (budget.free_disk_bytes - budget.bytes_estimated) / 1e9
    if budget.objects_to_fetch and after_gb < build.temperature_floor_gb:
        return [GateVerdict("catalog", "temperature-chunks", "The temperature chunks the storms read are cached", "fail", after_gb,
                            f"fail when under {build.temperature_floor_gb:g} GB would stay free",
                            f"{budget.objects_to_fetch:,} temperature objects, about {budget.bytes_estimated / 1e9:.1f} GB, would leave "
                            f"{after_gb:.1f} GB free; a top catalog reads every chunk from the cache at once.",
                            "Free space on the cache's volume, or point aorc_cache at a volume with room, then rerun.")]
    if budget.objects_to_fetch:
        fetcher.fetch(keys)
    return [GateVerdict("catalog", "temperature-chunks", "The temperature chunks the storms read are cached", "pass",
                        float(budget.objects_to_fetch), "fail when the fetch has no room",
                        f"{budget.objects_to_fetch:,} temperature objects fetched for {len(dates):,} storms.", "")]


def _temperature_source(study: SstStudy, starts: np.ndarray, hours: int) -> tuple[object | None, list[GateVerdict]]:
    """Fetch the temperature chunks the kept storms read when the recipe co-transposes temperature, grading the catalog gate's *temperature chunks*."""
    if study.recipe.temperature.mode == "none":
        return None, []
    from stochastics.gridded.mirror.extract import read_sampling_map

    from stochastics.study.sst_steps.day_cube import FIRST_DAY
    from stochastics.study.sst_steps.pot_build import TemperatureSource

    build = study.catalog_build
    cache = _cache(study)
    first = datetime.fromisoformat(f"{FIRST_DAY}T00:00:00")
    dates = [first + timedelta(hours=int(start)) for start in np.sort(starts)]
    keys, budget, fetcher = _temperature_plan(study, dates)
    after_gb = (budget.free_disk_bytes - budget.bytes_estimated) / 1e9
    if budget.objects_to_fetch and after_gb < build.temperature_floor_gb:
        # Too large to hold at once: fetch a store year at a time, stage the blocks compressed, and drop each year's chunks
        # after its last storm (pot_build.TemperatureSource.staging). The peak is two years in flight plus the staged blocks.
        per_object = budget.bytes_estimated / budget.objects_to_fetch
        years_in_flight = 2 * max(len(names) for names in keys.values()) * per_object
        rows, columns = read_sampling_map(study.sampling_map).shape
        staged = len(dates) * build.temperature_days * rows * columns * 4 / STAGED_COMPRESSION
        staged_gb = (budget.free_disk_bytes - years_in_flight - staged) / 1e9
        if staged_gb < build.temperature_floor_gb:
            return None, [GateVerdict("catalog", "temperature-chunks", "The temperature chunks the storms read are cached", "fail", staged_gb,
                                      f"fail when under {build.temperature_floor_gb:g} GB would stay free",
                                      f"{budget.objects_to_fetch:,} temperature objects, about {budget.bytes_estimated / 1e9:.1f} GB; even "
                                      f"fetched a year at a time they would leave {staged_gb:.1f} GB free.",
                                      "Free space on the cache's volume, then rerun.")]
        source = TemperatureSource(cache.root, read_cache_dirs=tuple(build.read_cache_dirs), days=build.temperature_days, workers=build.workers,
                                   gap_fill=BUILD_TEMPERATURE_GAP_FILL,
                                   staging=study.work / "temperature-staging", fetch_workers=build.fetch_workers)
        return source, [GateVerdict("catalog", "temperature-chunks", "The temperature chunks the storms read are cached", "pass",
                                    float(budget.objects_to_fetch), "fail when the fetch has no room",
                                    f"{budget.objects_to_fetch:,} temperature objects, about {budget.bytes_estimated / 1e9:.1f} GB, do not fit at "
                                    f"once, so each year is fetched, its storms staged and its chunks dropped; {staged_gb:.1f} GB stays free.", "")]
    if budget.objects_to_fetch:
        fetcher.fetch(keys)
    return TemperatureSource(cache.root, read_cache_dirs=tuple(build.read_cache_dirs), days=build.temperature_days, workers=build.workers,
                             gap_fill=BUILD_TEMPERATURE_GAP_FILL), [
        GateVerdict("catalog", "temperature-chunks", "The temperature chunks the storms read are cached", "pass", float(budget.objects_to_fetch),
                    "fail when the fetch has no room", f"{budget.objects_to_fetch:,} temperature objects fetched.", "")]


def ladder_verdict(ladder: list[dict]) -> GateVerdict:
    """Grade the catalog gate's *ladder reach* from a GPA ladder, rarest rung first.

    The ladder tests completeness: rungs hold from the rarest down until the catalog stops keeping the shallower storms, so a reach that
    ends short of the frequent end fails (under 1.6 pairs a year) or warns. A ladder that misses already at its rarest rung says
    something else: the catalog's tail differs from the GEV in shape at every depth, not that shallow storms are missing, so it warns
    with the miss and the run goes on.

    Parameters
    ----------
    ladder : list of dict
        ``pot_ladder.gpa_ladder``'s rows, rarest rung first; each needs ``rung``, ``holds`` and ``pot_gev_pct``.

    Returns
    -------
    GateVerdict
        The *ladder reach* verdict, its value the reach in placed pairs a year.
    """
    from stochastics.study.sst_steps.pot_ladder import PASS_PAIRS, ladder_reach

    graded = ladder_reach(ladder)
    reach = graded["reach_pairs_per_year"]
    line = f"warn under {PASS_PAIRS:g}, fail under 1.6 pairs a year (AEP 0.8); warn when the rarest rung misses"
    if ladder and not ladder[0]["holds"]:
        miss = abs(float(ladder[0]["pot_gev_pct"]))
        return GateVerdict("catalog", "ladder-reach", "The catalog is complete down to the frequent end", "warn", reach, line,
                           f"The GPA ladder misses already at its rarest rung ({miss:.1f} % from the GEV), so the catalog's tail differs from "
                           "the GEV in shape at every depth rather than missing its shallow storms.",
                           "Read the ladder table and the threshold plots: a higher threshold or a domain nearer the basin may bring the tail "
                           "onto the GEV.")
    return GateVerdict("catalog", "ladder-reach", "The catalog is complete down to the frequent end", graded["grade"], reach, line,
                       f"The GPA ladder holds down to {reach:g} placed pairs a year.",
                       "Lower the threshold so the catalog keeps the shallower storm groups.")


def run_pot_catalog(study: SstStudy, progress) -> list[GateVerdict]:
    """Write the catalog of every storm group at least the threshold deep, its GPA ladder, and grade the catalog gate.

    Parameters
    ----------
    study : SstStudy
        The study, after ``pot_threshold``.
    progress : Progress
        Counts storms written.

    Returns
    -------
    list of GateVerdict
        *Storms a year*, the GPA ladder's reach, and *temperature chunks* when the recipe co-transposes temperature.
    """
    from stochastics.study.sst_steps.hour_pass import START_DAYS
    from stochastics.study.sst_steps.pot_build import build, chosen_storms, select_groups
    from stochastics.study.sst_steps.pot_ladder import gpa_ladder, write_ladder
    from stochastics.study.sst_steps.pot_score import rows_curve
    from stochastics.study.sst_steps.site_pot import BIN_IN

    settings = study.catalog_build
    u = json.loads((study.tables / "pot_threshold_choice.json").read_text("utf-8"))["u_in"]
    years = START_DAYS / 365.25
    starts, _, hours = chosen_storms(study, "groups", threshold_in=u)
    verdicts = [_storms_verdict(starts.size / years, int(starts.size))]
    if verdicts[0].grade == "fail":
        return verdicts
    temperature, more = _temperature_source(study, starts, hours)
    verdicts += more
    if any(v.grade == "fail" for v in more):
        return verdicts
    study.catalog.parent.mkdir(parents=True, exist_ok=True)
    build(study, "groups", None, study.catalog, threshold_in=u, temperature=temperature, progress=progress)
    day_max = np.load(study.pot_dir / "hourly" / f"day_max_{_grid_name(study)}.npy", mmap_mode="r")
    days, _ = select_groups(day_max, threshold_in=u)
    ladder = gpa_ladder(rows_curve([np.asarray(day_max[d - 1:d + 2]).max(axis=0) for d in days], years), bin_in=BIN_IN)
    write_ladder(study.tables / "gpa_ladder.csv", {"catalog": ladder})
    verdicts.append(ladder_verdict(ladder))
    reach = verdicts[-1].value
    _write_json(study.tables / "catalog_selection.json", {"label": settings.label, "method": settings.method, "selection": "pot", "u_in": u,
                                                          "storms": int(starts.size), "storms_per_year": starts.size / years, "record_years": years,
                                                          "ladder_reach_pairs_per_year": reach,
                                                          "temperature": None if temperature is None else settings.temperature_days})
    return verdicts
