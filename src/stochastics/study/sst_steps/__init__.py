"""The ordered steps of a storm-transposition study, from its catalog through its report tables to its page.

The last step, ``report`` (``sst_steps.report``), draws the Nonparametric SST page from the tables the other steps write, through the
report family in ``stochastics.study.report``; it runs after a gate stops the run too, and then draws the early-exit page. Importing this package needs neither the catalog tools nor the numerical libraries: a step's module loads when it runs. ``STEPS`` is what
``sst_run.run_study`` runs. A step's ``reads`` are the files it depends on that no earlier step writes; what an earlier step writes reaches
it through that step's digest. ``normal_grid`` runs after ``geometry``, whose sub-basin masks choose the AORC grids' smoothing. ``record`` runs after ``qaqc``, whose patch it applies; a study that supplies its record skips it, so the move changes no digest. ``tables`` runs before ``atlas14``, which reads its ``arf.csv``, and after ``erl``, whose ``erl.csv`` it reads. ``temperature_record`` runs
just before ``meteorology``, which reads the record's temperature it forms; it is skipped when temperature is off, the study supplies its
record series or ``meteorology`` is skipped, and a skipped step enters no later step's digest, so those studies do not rerun.
A skipped step removes the tables it writes (``erl``, ``atlas14``, ``gage_reference`` and ``meteorology``), so the page never draws an
earlier run's copy; the ``erl`` step's run also removes ``erl_test_c.csv``, whose grade reads the measure it replaces.

A setting enters a step's digest only when it differs from its default, so a study stamped before the setting existed, which used the
default, keeps its digests and does not rerun: the recipe's flat choices (``sst.recipe_record``) and, beyond them, every other recipe
setting that differs; the critical duration of the stack, the record and the grids; the smoothing, return periods and duration of the
grids; the QA/QC properties; the sub-basin field; the record-length measure's seed and draws (``erl_measure``); and the temperature's
lapse rate and terrain, which enter the ``meteorology`` step's digest alone, with the DEM among its reads.
"""

from __future__ import annotations

from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from stochastics.study.sst_run import Step
from stochastics.study.sst_study import DEFAULT_DURATION_HOURS, ErlMeasureSettings, SstStudy

__all__ = ["BUILD_STEPS", "POT_STEPS", "STEPS"]


def _module(name: str):
    """Return a step's module."""
    return import_module(f"{__name__}.{name}")


def _runs(name: str, function: str = "run"):
    """Return a step's ``run``, its module loaded when called; it returns what the function returns, a gate's verdicts or None."""

    def run(study: SstStudy, progress):
        return getattr(_module(name), function)(study, progress)

    return run


def _exists(study: SstStudy, *paths) -> list:
    """Return the paths that exist."""
    return _module("common").existing(*paths)


def _record_tables(study: SstStudy) -> list:
    """Return the record's tables and climatology that a supplied record leaves in place."""
    names = ("scales.csv", "por_ams.csv", "por_storms.csv", "por_storm_counts.csv", "por_scale_storms.csv", "por_timing.csv")
    return _exists(study, study.anchor_ams, study.climatology / "basin_storms.csv", study.climatology / "monthly_rates.csv", *(study.tables / name for name in names))


def _recipe(study: SstStudy) -> dict:
    """Return the study's choices that shape the numbers.

    The flat choices as studies stamped before the options schema held them, the critical duration only when it differs from the
    default, and ``options``, every other setting that differs from its default, only when one does, so those studies keep their digests.
    """
    from stochastics.study.sst import recipe_record

    recipe = recipe_record(study.recipe)
    if recipe["critical_duration_hours"] == DEFAULT_DURATION_HOURS:
        del recipe["critical_duration_hours"]
    return {"recipe": recipe, "years": study.years, "anchors_t": study.anchors_t, "diagnostic_anchors_t": study.diagnostic_anchors_t}


def _duration(study: SstStudy, settings: dict) -> dict:
    """Return a step's settings with the critical duration when it differs from the default."""
    hours = study.recipe.critical_duration_hours
    return settings if hours == DEFAULT_DURATION_HOURS else settings | {"critical_duration_hours": hours}


def _normal_settings(study: SstStudy) -> dict:
    """Return the normal grids' choices: the smoothing, and the duration and return periods when they differ from the defaults."""
    grid = study.recipe.normal_grid
    settings = {"years": study.years, "atlas14_sha256": study.atlas14_sha256, "atlas14_cut": study.atlas14_cut, "smoothing": grid.smoothing}
    if grid.atlas14_return_period != 100.0:
        settings["atlas14_return_period"] = grid.atlas14_return_period
    if grid.aorc_return_period != 2.0:
        settings["aorc_return_period"] = grid.aorc_return_period
    return _duration(study, settings)


def _qaqc_settings(study: SstStudy) -> dict | None:
    """Return the QA/QC properties when the study changes any."""
    if study.qaqc is None:
        return None
    from stochastics.study.sst_steps.qaqc import QaqcSettings

    return None if study.qaqc == QaqcSettings() else asdict(study.qaqc)


def _qaqc_step_settings(study: SstStudy) -> dict:
    """Return the ``qaqc`` step's choices: the QA/QC properties when the study changes any, and the isolated-total rule's settings
    at every value, since the step is the one product that reads them (``isolated_totals``); a POT record's stamp holds neither."""
    from stochastics.study.sst_steps.isolated_totals import IsolatedTotalSettings

    return {"qaqc": _qaqc_settings(study), "isolated_totals": asdict(study.isolated_totals or IsolatedTotalSettings())}


def _geometry_reads(study: SstStudy) -> list:
    """Return the polygons the masks are drawn from, with each shapefile's companion files; a built domain reaches the step through
    the ``domain`` step's digest."""
    paths = [study.watershed, study.domain if study.recipe.domain.method == "user" else None, study.subbasins]
    sidecars = [path.with_suffix(suffix) for path in paths if path is not None and path.suffix.lower() == ".shp" for suffix in (".dbf", ".shx", ".prj")]
    return _exists(study, *paths, *sidecars)


def _tables_settings(study: SstStudy) -> dict:
    """Return the choices that shape the tables: the recipe's, the areas, and any anchor sets, observation record and basin index.

    The anchor sets, the observation record and the basin index enter only when the study has them, so studies stamped before they
    existed keep their digests.
    """
    settings = _recipe(study) | {"areas": study.subbasin_areas}
    if study.observation is not None:
        settings["observation"] = asdict(study.observation)
    if study.basin_index is not None:
        settings["basin_index"] = study.basin_index
    return settings | {"anchor_sets": study.anchor_sets} if study.anchor_sets else settings


def _normal_grids(study: SstStudy, progress) -> list | None:
    """Write the Atlas 14 grid, where the study has the file, and the AORC grids: the 2-year, 10-year and mean grids of the stability
    test (``grids.AORC_SET``; a quantile grid only when the record holds its return period), and the recipe's own AORC return period
    when it is none of them, which a record too short for it refuses; return the inputs gate's verdict on a named grid's coverage."""
    common, grids = _module("common"), _module("grids")
    span = study.years[1] - study.years[0] + 1
    aorc = [(statistic, ari) for _, statistic, ari in grids.AORC_SET if statistic == "mean" or ari <= span]
    if all(ari != study.recipe.normal_grid.aorc_return_period for _, statistic, ari in grids.AORC_SET if statistic == "quantile"):
        aorc.append(("quantile", study.recipe.normal_grid.aorc_return_period))
    total, done = len(aorc) + (study.atlas14 is not None), 0
    if study.atlas14 is not None:
        _module("normal").phase_grid(study)
        done += 1
        progress.count(done, total)
    for statistic, ari in aorc:
        grids.write_grids(study, ari=ari, statistic=statistic, progress=common.NO_PROGRESS)
        done += 1
        progress.count(done, total)
    return _normal_coverage(study)


def _normal_coverage(study: SstStudy) -> list | None:
    """Return the inputs gate's verdict on a named normal grid's coverage: the share of the domain's data cells it fills, not reads.

    Atlas 14 has no values over the Great Lakes or across a border; the grid fills those cells. A named grid is used with up to
    ``common.FILLED_SHARE_LIMIT`` of its data cells filled, with a warning, and refused beyond it. The default choice and ``none``
    grade nothing (the default falls back to the AORC grid on any gap).
    """
    from stochastics.study.sst_run import GateVerdict

    common, name = _module("common"), study.recipe.normal_grid.name
    if name in ("default", "none"):
        return None
    share = common.normal_gap_share(name, common.data_valid(study), study.normals)
    limit = common.FILLED_SHARE_LIMIT
    grade = "fail" if share is None or share > limit else "warn" if share > 0 else "pass"
    found = "The grid is missing." if share is None else f"{share:.1%} of the domain's data cells hold filled values, not the grid's own."
    return [GateVerdict("inputs", "normal-grid-coverage", f"The {name} normal grid covers the domain", grade, share,
                        f"warn on any filled cell, fail over {limit:.0%}", found,
                        "Filled cells (over lakes or across a border) take neighbouring values; shrink the domain to the grid's coverage, "
                        "or choose the AORC mean grid.")]


def _record_skip(study: SstStudy) -> str | None:
    """Return why the ``record`` step has nothing to do."""
    return "the study supplies its record tables" if study.record_supplied else None


def _erl_settings(study: SstStudy) -> dict:
    """Return the ``erl`` step's choices: the recipe's, and the measure's seed and draws when the study's ``erl_measure`` differs from
    the defaults, so studies stamped before the block existed keep their digests."""
    settings = _recipe(study)
    if study.erl_measure != ErlMeasureSettings():
        settings["erl_measure"] = asdict(study.erl_measure)
    return settings


def _erl_skip(study: SstStudy) -> str | None:
    """Return why the ``erl`` step has nothing to do: a stated record length and an interval that reads no overlap curve."""
    settings = study.recipe.uncertainty
    if study.recipe.erl == "computed" or (settings.method == "storm-rate" and settings.overlap_policy):
        return None
    return f"the recipe states an effective record length of {study.recipe.erl:g} years and its interval reads no overlap curve"


def _gage_skip(study: SstStudy) -> str | None:
    """Return why the ``gage_reference`` step has nothing to do: no gage reference, or a critical duration its 3-day sums do not measure."""
    if study.gage_reference is None:
        return "the study names no gage reference"
    if study.recipe.critical_duration_hours != DEFAULT_DURATION_HOURS:
        return f"the GHCN gages' daily record gives 3-day sums, which measure a 72-hour critical duration, not {study.recipe.critical_duration_hours:g} hours"
    return None


def _gage_files(study: SstStudy) -> tuple:
    """Return the gage reference's fixed inputs: the watershed, the domain, the GHCN inventory and station list, and the PRISM normal.

    The station files are not among them: the inventory and the list choose the gages, and the step fetches a missing file during its
    run, so a cache that grows, or that another study shares, does not rerun it; the files it read are digested in its tables' source.
    """
    block = study.gage_reference
    if block is None:
        return ()
    return (study.watershed, study.domain, block.ghcn_dir / "ghcnd-inventory.txt", block.ghcn_dir / "ghcnd-stations.txt", block.prism_normal)


def _arf_settings(study: SstStudy) -> dict:
    """Return the study's ``arf`` block when it is not the default, so a study without one keeps its stamps."""
    return {} if study.arf == type(study.arf)() else {"arf": asdict(study.arf)}


def _gage_settings(study: SstStudy) -> dict | None:
    """Return the gage reference's choices, its paths by file name, so moving the cache does not rerun the step."""
    if study.gage_reference is None:
        return None
    settings = asdict(study.gage_reference)
    settings.pop("prism_dem", None)  # the lapse rate's terrain, which the reference never reads
    return settings | {name: Path(settings[name]).name for name in ("ghcn_dir", "prism_normal")}


def _domain_reads(study: SstStudy) -> list:
    """Return what a built domain is read from: the watershed and the SLAM archive folder, or the GROW grid's record, masks, the member's
    placements and cube (its exceedance tables are a cache of the cube, keyed by their identity) and the layer of the recipe's barrier,
    with a shapefile's companion files."""
    source = study.domain_source
    if source is None:
        return []
    paths = [study.watershed, source.slam_archive]
    if source.grow_grid is not None:
        grid, member = source.grow_grid, source.grow_member
        paths += [grid / "grid.json", grid / "geometry.npz", grid / f"placements_{member}.npz", grid / f"cube_{member}.npy"]
        if study.recipe.domain.method == "grow" and study.recipe.domain.grow.normalized and study.recipe.normal_grid.source != "none":
            paths += [grid / "day_counts.npy", grid / "wet.npy", study.atlas14]      # the normal grid the level is read on
    if study.recipe.domain.method == "grow" and study.recipe.domain.grow.barrier is not None:
        for spec in study.grow_barrier_specs():
            layer = Path(spec["layer"])
            paths += [layer, *(layer.with_suffix(suffix) for suffix in (".dbf", ".shx", ".prj", ".cpg") if layer.suffix.lower() == ".shp")]
    return _exists(study, *paths)


def _domain_settings(study: SstStudy) -> dict:
    """Return the domain's choices: the recipe's domain section, the years and the GROW member, and for GROW the normal grid its level reads."""
    source = study.domain_source
    settings = {"domain": study.recipe.domain.to_dict(), "years": study.years, "member": None if source is None else source.grow_member}
    if study.recipe.domain.method == "grow":
        settings |= {"normal_grid": study.recipe.normal_grid.to_dict(), "duration_hours": study.recipe.critical_duration_hours}
    return settings


def _tables(study: SstStudy, *patterns: str) -> list:
    """Return the study's tables that match the patterns: a step's ``outputs``, which a skipped step removes."""
    return sorted({path for pattern in patterns for path in study.tables.glob(pattern)}) if study.tables.is_dir() else []


def _arf_nureg_skip(study: SstStudy) -> str | None:
    """Return why the ``arf_nureg`` step has nothing to do: the tables hold no record ARF (``arf.csv``) to compare."""
    return None if (study.tables / "arf.csv").exists() else "the tables hold no arf.csv, the record's ARF the comparison reads"


def _atlas14_skip(study: SstStudy) -> str | None:
    """Return why the ``atlas14`` step has nothing to do."""
    return "the study has no Atlas 14 file" if study.atlas14 is None else None


def _meteorology_skip(study: SstStudy) -> str | None:
    """Return why the ``meteorology`` step has nothing to do: temperature off in the recipe, or no catalog that holds temperature."""
    if study.recipe.temperature.mode == "none":
        return "the recipe sets temperature none"
    if study.temperature is not None:
        return None
    if not study.catalog.exists():
        return "the catalog is not built yet, so it holds no temperature to read"
    from stochastics.catalog.blob import read_blob_header

    return None if read_blob_header(study.catalog).temperature is not None else "neither the study nor its catalog holds temperature"


def _temperature_record_skip(study: SstStudy) -> str | None:
    """Return why the ``temperature_record`` step has nothing to do: temperature off, a supplied record series, or no ``meteorology`` to
    read it."""
    return _module("temperature_record").skip(study) or _meteorology_skip(study)


def _build_skip(method: str | None = None):
    """Return a build step's ``skip``: it applies only to a study whose ``catalog_build`` uses ``method`` (either, when None)."""
    return lambda study: _module("catalog_build").skip(study, method)


def _build_settings(*names: str):
    """Return a build step's ``settings``: the named fields of the study's ``catalog_build`` and the critical duration."""

    def settings(study: SstStudy) -> dict | None:
        build = study.catalog_build
        if build is None:
            return None
        return {name: str(getattr(build, name)) if isinstance(getattr(build, name), Path) else getattr(build, name) for name in names} | {
            "duration_hours": study.recipe.critical_duration_hours}

    return settings


def _build_reads(study: SstStudy) -> list:
    """Return the polygons a build reads: the watershed and the domain, with a shapefile's companion files."""
    paths = [study.watershed, study.domain]
    sidecars = [path.with_suffix(suffix) for path in paths if path.suffix.lower() == ".shp" for suffix in (".dbf", ".shx", ".prj")]
    return _exists(study, *paths, *sidecars)


def _top_settings(study: SstStudy) -> dict | None:
    """Return the ``archive_catalog`` step's choices: the build's, and the temperature only when the recipe co-transposes it, so a
    study set to none keeps its earlier digest."""
    settings = _build_settings("storms_per_year", "stormhub", "label")(study)
    if settings is None or study.recipe.temperature.mode != "co-transposed":
        return settings
    return settings | {"temperature": "co-transposed", "temperature_days": study.catalog_build.temperature_days}


BUILD_STEPS = (
    Step("archive_geometry", "materializing", _runs("catalog_build", "run_geometry"), reads=_build_reads, settings=_build_settings("method"),
         skip=_build_skip()),
    Step("archive_fetch", "materializing", _runs("catalog_build", "run_fetch"), settings=_build_settings("first_start", "last_start", "min_free_gb"),
         skip=_build_skip()),
    Step("sampling_map", "materializing", _runs("catalog_build", "run_sampling_map"), skip=_build_skip()),
    Step("archive_stats", "materializing", _runs("catalog_build", "run_stats"), settings=_build_settings("first_start", "last_start", "check_every_hours"),
         skip=_build_skip("archive-top")),
    Step("archive_rank", "materializing", _runs("catalog_build", "run_rank"), settings=_build_settings("ranking_profile", "rank_threshold_in"),
         skip=_build_skip("archive-top")),
    Step("archive_catalog", "materializing", _runs("catalog_build", "run_top_catalog"), settings=_top_settings,
         skip=_build_skip("archive-top"), outputs=lambda s: _tables(s, "parity.csv")),
)
"""The steps that build an archive catalog, from the study's watershed and domain; they come after ``catalog`` and before ``domain``."""

POT_STEPS = (
    Step("pot_record", "materializing", _runs("catalog_build", "run_pot_record"), settings=lambda s: _duration(s, {"years": s.years}),
         skip=_build_skip("pot-groups")),
    Step("pot_threshold", "materializing", _runs("catalog_build", "run_pot_threshold"), settings=_build_settings("threshold"),
         skip=_build_skip("pot-groups"), outputs=lambda s: _tables(s, "pot_threshold.csv", "pot_sites.csv", "pot_threshold_choice.json")),
    Step("pot_catalog", "materializing", _runs("catalog_build", "run_pot_catalog"), version=2,
         settings=lambda s: _build_settings("temperature_days", "label")(s) | {"temperature": s.recipe.temperature.mode} if s.catalog_build else None,
         skip=_build_skip("pot-groups"), outputs=lambda s: _tables(s, "gpa_ladder.csv")),
)
"""The steps that build a POT storm-group catalog, after the study's normal grids and before the storms' totals."""


def _report_reads(study: SstStudy) -> list:
    """Return the ``report`` step's reads: the prepared basin map, when the study names one that exists."""
    return [path for path in (study.basin_map,) if path is not None and Path(path).exists()]


def _meteorology_settings(study: SstStudy) -> dict:
    """Return the ``meteorology`` step's choices: the Hamon coefficient, latitude and regions, and the lapse rate, its terrain and
    the rule that fills the terrain's gaps (``met.TERRAIN_FILL``) only when a rate is set, so studies stamped before the rate
    existed keep their digests and a lapse-adjusted study stamped before the fill reruns the step."""
    settings = {"hamon_coefficient": study.hamon_coefficient, "latitude": study.latitude, "regions": study.setup.regions}
    temperature = study.recipe.temperature
    if temperature.lapse_rate == "none":
        return settings
    return settings | {"lapse_rate": temperature.lapse_rate, "elevation": temperature.elevation_source,
                       "terrain_fill": "nearest-covered-cell"}


STEPS = (
    Step("catalog", "materializing", _runs("catalog"), reads=lambda s: _exists(s, s.stormhub), settings=lambda s: {"years": s.catalog_years}, skip=lambda s: _module("catalog").skip(s)),
    *BUILD_STEPS,
    Step("domain", "materializing", _runs("domain"), reads=_domain_reads, settings=_domain_settings, skip=lambda s: _module("domain").skip(s)),
    Step("geometry", "materializing", _runs("geometry"), reads=_geometry_reads, settings=lambda s: {"subbasin_field": s.subbasin_field} if s.subbasins_file else None,
         skip=lambda s: _module("geometry").skip(s)),
    Step("aorc_stack", "materializing", _runs("stack"), settings=lambda s: _duration(s, {"years": s.years})),
    Step("normal_grid", "materializing", _normal_grids, version=2, reads=lambda s: _exists(s, s.atlas14, s.geometry if s.geometry_supplied else None), settings=_normal_settings),
    *POT_STEPS,
    Step("totals", "validating", _runs("measure", "run_totals")),
    Step("qaqc", "validating", _runs("isolated_totals"), version=2, reads=lambda s: _exists(s, s.record_series), settings=_qaqc_step_settings,
         outputs=lambda s: _tables(s, "qaqc_totals.csv")),
    Step("record", "validating", _runs("record"), reads=lambda s: _exists(s, s.record_series), settings=lambda s: _duration(s, {"years": s.years}), skip=_record_skip),
    Step("measure", "running", _runs("isolated_totals", "run_measure"), reads=_record_tables, settings=_recipe),
    Step("erl", "running", _runs("erl"), settings=_erl_settings, skip=_erl_skip,
         outputs=lambda s: _tables(s, "erl.csv", "erl_terms.csv", "erl_radial.csv", "overlap.csv", "erl_test_c.csv")),
    Step("tables", "running", _runs("tables"), version=5, reads=_record_tables, settings=_tables_settings),
    Step("atlas14", "running", _runs("atlas14"), version=2, settings=lambda s: {"areas": s.subbasin_areas} | _arf_settings(s), skip=_atlas14_skip, outputs=lambda s: _tables(s, "atlas14.csv", "arf_fit.csv", "arf_trend.csv")),
    Step("gage_reference", "running", _runs("gage_reference"), version=3, reads=lambda s: _exists(s, *_gage_files(s)), settings=lambda s: {"gage_reference": _gage_settings(s), "years": s.years} | _arf_settings(s), skip=_gage_skip,
         outputs=lambda s: _tables(s, "gage_*.csv")),
    Step("temperature_record", "running", _runs("temperature_record"), version=1, settings=lambda s: {"years": s.years}, skip=_temperature_record_skip),
    Step("meteorology", "running", _runs("met"), reads=lambda s: _exists(s, s.temperature, s.record_series, s.met_record, s.elevation_path),
         settings=_meteorology_settings, skip=_meteorology_skip,
         outputs=lambda s: _tables(s, "met_monthly_*.csv", "met_quantiles_*.csv", "met_density_*.csv", "rain_volume_*.csv", "met_lapse_*.csv")),
    Step("normalized_catalog", "writing_results", _runs("normalized_catalog"), version=2, settings=lambda s: {"payload": s.normalized_catalog},
         skip=lambda s: _module("normalized_catalog").skip(s), outputs=lambda s: _module("normalized_catalog").outputs(s)),
    Step("arf_nureg", "writing_results", _runs("atlas14", "run_nureg"), settings=lambda s: {"areas": s.subbasin_areas, "atlas14": s.atlas14 is not None} | _arf_settings(s),
         skip=_arf_nureg_skip, outputs=lambda s: _tables(s, "arf_nureg.csv")),
    Step("parametric", "writing_results", _runs("parametric"), settings=_recipe, skip=lambda s: _module("parametric").skip(s),
         outputs=lambda s: _module("parametric").outputs(s)),
    Step("report", "writing_results", _runs("report"), version=2, reads=_report_reads, settings=lambda s: _module("report").report_settings(s),
         after_stop=True),
)
"""The recipe's steps, in order: the rainfall steps, then ``normalized_catalog``, which no other rainfall step's digest reads, so a
study that turns it on reruns nothing else, then ``arf_nureg``, the record's ARF against NUREG/CR-7271 from ``arf.csv`` alone (so a
study without Atlas 14 has it; it stands late so that adding it reran no costly step of an earlier study), then ``parametric``, the
parametric design's curves from the normalized blob (skipped under every other design, so it enters no digest there), then
``report``, which draws the page."""
