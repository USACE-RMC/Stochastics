"""The effective record length of the SST catalog, c and the overlap curve: the SST pre-process's measure, tabled.

With Y the record's years, X_t(z) the record year t's sum of its storms' F_i(z), F_i(z) storm i's share of placements deeper
than z, and rho_eff(z) = Var_t X_t(z) / E_t X_t(z) read at the curve's depth at the seven graded AEPs (0.95 to 0.05) and
averaged with the trapezoid weights into rho_bar_eff, the step reports two record lengths:

    at H = 0:   ERL = max(Y, Y / rho_bar_eff),
    with H:     ERL = Y (1 - rho + H) / (rho (1 - rho) + H),   rho = min(1, rho_bar_eff),

H the true between-placement variance of L-CV over its at-site sampling variance, on the stride-5 field. The intervals read
the H = 0 value unless ``uncertainty.erl_value`` says ``with-h``: the coverage cards graded H = 0
(``docs/technical-reference/effective-record-length.md``). A domain that is the basin reads Y by rule. The step also writes c, the curve's rate over the catalog's
storm rate, and the overlap curve kappa(z), which the storm-rate interval reads.

Known behaviour. On worlds of independent point storms rho_bar_eff is near the hit probability by construction, so the
record is near Y over it (about 900 years at a hit probability of 0.05): the measure reads what such a catalog holds.
Twentyfold tile inflation no longer enters rho_bar_eff, which reads the curve's own placements; H still reads the stride-5
field. H's NaN on sparse tiles is fixed by the guard: H reads placements wet in at least 10 record years.

Phases, one run:

``exceedance``  each storm's F at every scale's curve levels, from one pass of the curve's storm-by-placement depths, cached as
                ``exceedance_path``; ``overlap.csv``.
``field``       the annual maximum at the design basin's support at every fifth valid placement, cached as ``field_path``.
``measure``     ``erl.csv``, ``erl_terms.csv`` and ``erl_radial.csv`` (the superseded correlation reading, a diagnostic).

The arithmetic is ``stochastics.uncertainty.erl``; this step builds the passes, caches them and writes the tables, and its
names re-export the module's.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stochastics.study.sst_steps.bootstrap import storm_year_labels
from stochastics.study.sst_steps.common import (
    NO_PROGRESS,
    Table,
    num,
    omit,
    resolved_grid,
    stored_grid,
)
from stochastics.study.sst_steps.measure import (
    correlate,
    correlation_spectrum,
    geometry,
    load_grid,
    load_normal,
)
from stochastics.study.sst_study import ErlMeasureSettings, SstStudy
from stochastics.uncertainty.erl import (
    GRADED_AEPS,
    GRADED_WEIGHTS,
    INTERVAL_Z,
    KAPPA_MIN_CAPABLE,
    JACKKNIFE_DELETE,
    JACKKNIFE_SPLITS,
    MIN_YEARS,
    between_variance,
    detrended,
    effective_years,
    guarded_interval,
    guarded_reading,
    half_splits,
    interval,
    jackknife_keep,
    l_moment_ratio,
    mean_correlation,
    overlap_curve,
    pooled_overlap,
    pooled_record,
    read,
    record_maxima,
    sampling_variance,
    storm_rate_c,
    varying,
)

__all__ = [
    "INTERVAL_Z", "JACKKNIFE_DELETE", "JACKKNIFE_DRAWS", "JACKKNIFE_SPLITS", "MIN_YEARS", "SAMPLING_DRAWS", "SEED", "SPLITS", "STRIDE", "band_aeps",
    "between_variance", "curve_stem", "detrended", "effective_years", "exceedance_path", "exceedance_terms", "field_path", "half_splits", "interval",
    "jackknife_keep", "l_moment_ratio", "mean_correlation", "measure", "needs_overlap", "read", "record_maxima", "run", "sampling_variance", "varying",
    "exceedance_years", "kappa_guard", "write_exceedance", "write_field", "write_overlap",
]

SCRIPT = "stochastics.study.sst_steps.erl"

STRIDE = 5
"""Every placement on this lattice of row and column shifts."""

SEED = ErlMeasureSettings.seed
"""The seed of the measure's draws; the default of the study's ``erl_measure.seed``, and a run reads its study's."""

SPLITS = ErlMeasureSettings.splits
"""The disjoint-year half splits behind the between-placement variance; the default of the study's ``erl_measure.splits``, and a run
reads its study's."""

SAMPLING_DRAWS = ErlMeasureSettings.resamples
"""The year resamples behind the at-site sampling variance; the default of ``erl_measure.resamples``."""

JACKKNIFE_DRAWS = ErlMeasureSettings.jackknife
"""The delete-d jackknife draws of the between-placement variance; the default of ``erl_measure.jackknife``."""

RADII_KM = (0.0, 20.0, 50.0, 100.0, 200.0, 300.0, 400.0, 600.0, 800.0, 1000.0, np.inf)
"""The domains read outward from the basin's home placement; the last is the whole domain."""


def field_path(study: SstStudy, grid: str) -> Path:
    """Return the cache of a grid's annual maxima.

    Parameters
    ----------
    study : SstStudy
        The study, whose work folder holds the cache.
    grid : str
        The normal grid.

    Returns
    -------
    pathlib.Path
        ``erl-field-<grid>.npz`` in the work folder.
    """
    return study.work / f"erl-field-{grid}.npz"


def write_field(study: SstStudy, grid_name: str, progress=NO_PROGRESS) -> None:
    """Accumulate the annual maximum of every lattice placement over the storms and cache it.

    Each storm's corrected total is read at the design basin's support, on the normal grid, at every ``STRIDE``-th placement; a
    catalog year with no storm at a placement reads -1 in the cache.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid_name : str
        The recipe's normal grid.
    progress : Progress, optional
        Counts the storms.
    """
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    _, subs, rows, columns = geometry(study, grid)
    cells, weights = subs[-1]
    kernel = np.zeros(shape)
    kernel.flat[cells] = weights
    kernel /= kernel.sum()
    keep = (rows % STRIDE == 0) & (columns % STRIDE == 0)
    rows, columns = rows[keep], columns[keep]
    normal = load_normal(study, stored_grid(grid_name), shape)
    pad, spectrum = correlation_spectrum((kernel if normal is None else kernel * normal)[None], shape)
    labels = storm_year_labels([s.storm_date for s in header.storms], header.duration_hours)
    years, block = np.unique(labels, return_inverse=True)
    maxima = np.full((years.size, rows.size), -1.0, dtype=np.float32)
    totals = np.load(study.totals_qc, mmap_mode="r")
    for j in range(totals.shape[0]):
        field = np.asarray(totals[j])
        depth = np.maximum(correlate(field if normal is None else field / normal, spectrum, pad, rows, columns)[0], 0.0).astype(np.float32)
        maxima[block[j]] = np.maximum(maxima[block[j]], depth)
        progress.count(j + 1, totals.shape[0])
    target = field_path(study, grid_name)
    temporary = target.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, maxima=maxima, rows=rows, columns=columns, years=years, cell_km=np.array(grid.cell_width / 1000.0))
    temporary.replace(target)


def exceedance_path(study: SstStudy, stem: str) -> Path:
    """Return the cache of a measure's storm exceedances.

    Parameters
    ----------
    study : SstStudy
        The study, whose work folder holds the cache.
    stem : str
        The measure, ``<grid>-qc``.

    Returns
    -------
    pathlib.Path
        ``erl-exceedance-<stem>.npz`` in the work folder.
    """
    return study.work / f"erl-exceedance-{stem}.npz"


def band_aeps() -> np.ndarray:
    """Return the AEPs the exceedance pass reads: every AEP of the written curves and the seven graded AEPs, descending.

    Returns
    -------
    numpy.ndarray
        The AEPs.
    """
    from stochastics.study.sst_steps.tables import AEP_GRID

    return np.array(sorted(set(AEP_GRID) | set(GRADED_AEPS), reverse=True))


def curve_stem(study: SstStudy) -> str:
    """Return the measure the study's curve is: its resolved normal grid, with the QA/QC corrections.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str
        ``<grid>-qc``, ``source-qc`` for the catalog as found.
    """
    return f"{stored_grid(resolved_grid(study))}-qc"


def exceedance_years(header) -> np.ndarray:
    """Return each storm's record year for the pooled exceedance: the calendar year its window starts.

    It is the year the catalog's observation history counts a storm in (``sst_steps.limits.observation_history``, which the
    catalog bootstrap and jackknife resample by), and the year the coverage cards graded rho_eff on. The field
    pass behind H keeps the record's annual-maximum year (``bootstrap.storm_year_labels``, the year of the window's last step).

    Parameters
    ----------
    header : BlobHeader
        The catalog header.

    Returns
    -------
    numpy.ndarray
        The years, as integers.
    """
    return np.array([s.storm_date.year for s in header.storms], dtype=np.int64)


def write_exceedance(study: SstStudy, progress=NO_PROGRESS) -> None:
    """Pass the curve's storm-by-placement depths once and cache each storm's F at every scale's curve levels.

    F_i(z) is storm i's share of placements strictly deeper than z, read at the depth of the curve (the study's measure, every
    storm law, every scale) at each AEP of ``band_aeps``. The cache holds F as float32 ``(laws, storms, scales, aeps)``, the levels,
    each storm's deepest placement per scale, its record year (``exceedance_years``), its exposure rate and each law's storm masses.

    Parameters
    ----------
    study : SstStudy
        The study; the measure step's ``<grid>-qc.npz`` must exist.
    progress : Progress, optional
        Counts the storms.
    """
    from stochastics.study.sst_steps.links import study_link
    from stochastics.study.sst_steps.measure import scale_depths, storm_laws
    from stochastics.study.sst_steps.tables import Measure, quantiles_at

    stem = curve_stem(study)
    measured = Measure(study, stem, study_link(study))
    header, _ = load_grid(study)
    aeps = band_aeps()
    laws, scales, storms = measured.laws, measured.labels, len(header.storms)
    levels = np.full((len(laws), len(scales), aeps.size), np.nan)
    for a, law in enumerate(laws):
        curve = measured.link_survival(law)
        for k in range(len(scales)):
            levels[a, k] = quantiles_at(curve[k], measured.rates[law], aeps, measured.link)
    table = np.zeros((len(laws), storms, len(scales), aeps.size), dtype=np.float32)
    tops = np.zeros((storms, len(scales)))
    placements = 0
    variant = stored_grid(resolved_grid(study))
    for j, depth in scale_depths(study, variant, qc=True):
        placements = depth.shape[1]
        for k in range(len(scales)):
            row = np.sort(np.asarray(depth[k], dtype=np.float64))
            tops[j, k] = row[-1]
            for a in range(len(laws)):
                finite = np.isfinite(levels[a, k])
                table[a, j, k, finite] = 1.0 - np.searchsorted(row, levels[a, k, finite], side="right") / row.size
        progress.count(j + 1, storms)
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    masses = storm_laws(exposure, measured.data["weights"])
    labels = exceedance_years(header)
    target = exceedance_path(study, stem)
    temporary = target.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, table=table, levels=levels, aeps=aeps, tops=tops, years=labels, exposure=exposure,
                        laws=np.array(laws), scales=np.array(scales), rates=np.array([measured.rates[law] for law in laws]),
                        masses=np.stack([masses[law] for law in laws]), placements=np.array(placements))
    temporary.replace(target)


def kappa_guard(kappa: np.ndarray, capable: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the overlap curve the intervals read from the one read on the catalog: rare levels pooled down.

    kappa is read once per catalog (``exceedance_terms``), never per world or replicate: read per world it is unstable at the
    rare end, where few storms reach a level. A level with fewer than ``KAPPA_MIN_CAPABLE`` (40) capable storms reads kappa at
    the deepest level no deeper than it that holds 40, or at the shallowest level where none does
    (``stochastics.uncertainty.erl.pooled_overlap``). The minimum was chosen on two study basins and is not tested independently; it is a count of storms, not an effective sample size; pooling down is conservative only where kappa falls with
    depth; and the AEPs rarer than 0.05 that a band reports pool further from their own depth.

    Parameters
    ----------
    kappa : numpy.ndarray
        The overlap curve at each level of one storm law and scale, as the catalog reads it.
    capable : numpy.ndarray
        The storms whose deepest placement exceeds each level.
    levels : numpy.ndarray
        The levels' depths.

    Returns
    -------
    kappa : numpy.ndarray
        The kappa the intervals read.
    depth : numpy.ndarray
        The depth each level's kappa was read at.
    """
    return pooled_overlap(kappa, capable, levels, KAPPA_MIN_CAPABLE)


def exceedance_terms(study: SstStudy) -> dict:
    """Return rho_eff, the record at H = 0, c and kappa from the cached exceedances (``write_exceedance``).

    rho_eff is read on the design basin's scale under the recipe's storm law, at the seven graded AEPs, with the storms' weights
    w_i = N q_i; the storms outside the record's years are left out of X but keep their place in the curve. kappa is read for every
    law and scale at every cached AEP. c is each law's rate over the catalog's storm rate.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    dict
        ``reading`` (``pooled_record``), ``law``, ``years``, ``placements``, ``rate``, ``storm_rate`` and ``c`` (of the recipe's law),
        ``graded`` (the graded columns), ``aeps``, ``laws``, ``scales``, ``levels``, ``kappa`` ``(laws, scales, aeps)``, ``kappa_bar``
        ``(laws, scales)`` and ``c_by_law``.
    """
    from stochastics.study.sst_study import BASIN_SCALE

    with np.load(exceedance_path(study, curve_stem(study))) as data:
        cached = {key: data[key] for key in data.files}
    laws, scales = [str(s) for s in cached["laws"]], [str(s) for s in cached["scales"]]
    aeps = cached["aeps"]
    graded = np.array([int(np.flatnonzero(np.isclose(aeps, a, rtol=0.0, atol=1e-12))[0]) for a in GRADED_AEPS])
    first, last = study.years
    years = last - first + 1
    year_index = np.asarray(cached["years"], dtype=np.int64) - first
    storms = year_index.size
    law = study.recipe.storm_law
    a = laws.index(law)
    basin = scales.index(BASIN_SCALE)
    table = cached["table"].astype(np.float64)
    weights = {name: storms * cached["masses"][i] for i, name in enumerate(laws)}
    placements = int(cached["placements"])
    reading = pooled_record(table[a, :, basin][:, graded], year_index, years, placements=placements, storm_weights=weights[law])
    kappa = np.full((len(laws), len(scales), aeps.size), np.nan)
    kappa_read = np.full((len(laws), len(scales), aeps.size), np.nan)
    kappa_depth = np.full((len(laws), len(scales), aeps.size), np.nan)
    capable = np.zeros((len(laws), len(scales), aeps.size), dtype=np.int64)
    kappa_bar = np.full((len(laws), len(scales)), np.nan)
    level_weights = np.asarray(GRADED_WEIGHTS)
    for i, name in enumerate(laws):
        for k in range(len(scales)):
            levels = cached["levels"][i, k]
            capable[i, k] = (cached["tops"][:, k][:, None] > np.where(np.isfinite(levels), levels, np.inf)[None, :]).sum(axis=0)
            kappa_read[i, k] = overlap_curve(table[i, :, k], cached["tops"][:, k], levels, storm_weights=weights[name])
            kappa[i, k], kappa_depth[i, k] = kappa_guard(kappa_read[i, k], capable[i, k], levels)
            at = kappa[i, k, graded]
            finite = np.isfinite(at)
            if finite.any():
                kappa_bar[i, k] = float(np.dot(level_weights[finite], at[finite]) / level_weights[finite].sum())
    storm_rate = float(cached["exposure"].sum())
    c_by_law = {name: storm_rate_c(float(cached["rates"][i]), cached["exposure"]) for i, name in enumerate(laws)}
    return {"reading": reading, "stem": curve_stem(study), "law": law, "years": years, "placements": placements, "rate": float(cached["rates"][a]),
            "storm_rate": storm_rate, "c": c_by_law[law], "graded": graded, "aeps": aeps, "laws": laws, "scales": scales,
            "levels": cached["levels"], "kappa": kappa, "kappa_read": kappa_read, "kappa_depth": kappa_depth, "kappa_bar": kappa_bar, "capable": capable,
            "c_by_law": c_by_law}


def write_overlap(study: SstStudy, terms: dict) -> None:
    """Write ``overlap.csv``: kappa and kappa_bar of every law and scale at every AEP the band reads, and c of each law.

    Parameters
    ----------
    study : SstStudy
        The study.
    terms : dict
        ``exceedance_terms``.
    """
    graded = set(terms["graded"].tolist())
    table = Table("overlap.csv", ["law", "scale", "aep", "graded", "level_in", "capable", "kappa_read", "kappa_level_in", "kappa", "kappa_bar", "c"], [
        f"generator: {SCRIPT}",
        ("overlap: kappa(z) = E[F^2] / E[F] over the storms whose deepest placement exceeds z, F a storm's share of placements deeper than z, at the "
         f"curve's depth z at each AEP (measure {curve_stem(study)}); kappa_bar its weighted mean at the graded AEPs "
         f"{', '.join(f'{a:g}' for a in GRADED_AEPS)}; the storm-rate interval's record at an AEP is n kappa_bar / kappa"),
        f"c: the law's rate over the catalog's storm rate ({terms['storm_rate']:.6g} storms a year), rate Y / N with every storm exposed alike",
        "graded: an AEP the coverage cards graded; the others are ungraded; capable: the storms whose deepest placement exceeds the level",
        (f"kappa is read once on this catalog; kappa_read as the catalog reads it at the level; kappa the value the intervals read, pooled "
         f"down to kappa_level_in, the deepest level no deeper than it with at least {KAPPA_MIN_CAPABLE} capable storms (the shallowest where none "
         "has); kappa_bar the weighted mean of kappa at the graded AEPs")])
    for i, law in enumerate(terms["laws"]):
        for k, scale in enumerate(terms["scales"]):
            for q, aep in enumerate(terms["aeps"]):
                level, kappa = terms["levels"][i, k, q], terms["kappa"][i, k, q]
                if not np.isfinite(level):
                    continue
                table.add(law=law, scale=scale, aep=num(float(aep)), graded="true" if q in graded else "false", level_in=num(round(float(level), 3)),
                          capable=int(terms["capable"][i, k, q]) if "capable" in terms else "",
                          kappa_read=num(round(float(terms["kappa_read"][i, k, q]), 6)) if np.isfinite(terms["kappa_read"][i, k, q]) else "",
                          kappa_level_in=num(round(float(terms["kappa_depth"][i, k, q]), 3)) if np.isfinite(terms["kappa_depth"][i, k, q]) else "",
                          kappa=num(round(float(kappa), 6)) if np.isfinite(kappa) else "",
                          kappa_bar=num(round(float(terms["kappa_bar"][i, k]), 6)) if np.isfinite(terms["kappa_bar"][i, k]) else "",
                          c=num(round(terms["c_by_law"][law], 6)))
    table.write(study.tables)


def measure(study: SstStudy, grid_name: str, terms: dict | None = None) -> dict:
    """Write ``erl.csv``, ``erl_terms.csv`` and ``erl_radial.csv`` and return the whole-domain reading.

    ``erl.csv`` carries both record lengths, max(Y, Y / rho_bar_eff) at H = 0 and the form with H at min(1, rho_bar_eff), their
    terms and the guard's counts, and ``erl_years``, the one the recipe's ``uncertainty.erl_value`` names for the intervals.
    ``erl_terms.csv`` carries rho_eff and the basin's kappa at the graded AEPs. ``erl_radial.csv`` keeps the superseded correlation
    reading by radius as a diagnostic; no interval reads it.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid_name : str
        The normal grid whose cached field is read (``field_path``).
    terms : dict, optional
        ``exceedance_terms``; read from the cache when not given.

    Returns
    -------
    dict
        The whole-domain reading: ``rho_eff``, ``years_h0``, ``years_with_h``, ``erl_years`` and the H terms.

    Raises
    ------
    ValueError
        If the record holds fewer than ``MIN_YEARS`` years.
    """
    terms = exceedance_terms(study) if terms is None else terms
    with np.load(field_path(study, grid_name)) as data:
        maxima, rows, columns, years, cell_km = (data[key] for key in ("maxima", "rows", "columns", "years", "cell_km"))
    values = record_maxima(maxima, years, study.years)
    distance = np.hypot(rows, columns) * float(cell_km)
    sampled = study.erl_measure
    rng = np.random.default_rng(sampled.seed)
    jackknife_keep(values.shape[0])
    y = values.shape[0]
    pooled = terms["reading"]
    rho = pooled["rho_eff"]
    h = guarded_reading(values, rng, sampled.splits, sampled.resamples)
    with_h = float(y) if pooled["basin_rule"] else effective_years(y, rho, h["h"])
    low, high = (float(y), float(y)) if pooled["basin_rule"] else guarded_interval(h, rho, rng, sampled.jackknife)
    choice = study.recipe.uncertainty.erl_value_policy
    chosen = pooled["years_h0"] if choice == "h-zero" else with_h
    header = [f"generator: {SCRIPT}",
              ("measure: at H = 0, ERL = max(Y, Y / rho_bar_eff); with H, ERL = Y (1 - rho + H) / (rho (1 - rho) + H) at rho = min(1, rho_bar_eff); "
               "rho_bar_eff the weighted mean over the graded AEPs of Var_t X_t / E_t X_t, X_t the record year's sum of its storms' share of placements "
               f"deeper than the curve's level (measure {terms.get('stem', '')}, scale BA, law {terms['law']}); H = tau2 / v on the stride-{STRIDE} field of "
               f"normal grid {grid_name}, tau2 the covariance across placements of L-CV in disjoint years ({sampled.splits} half splits, floored at 0), v "
               "the at-site year-resampled variance of L-CV"),
              (f"guard: H reads the placements wet in at least {MIN_YEARS} record years (h_placements; guard_removed the others), and skips a split or "
               "resample that leaves a kept placement dry (guard_skipped)"),
              (f"erl_years: the record the intervals read, uncertainty.erl_value {choice}; clamped: rho_bar_eff >= 1, so the record is Y; basin: the "
               "domain is the basin, whose record is Y by rule"),
              (f"lower, upper: the form with H at tau2 plus and minus {INTERVAL_Z} standard errors of a delete-{y - jackknife_keep(y)} jackknife; "
               f"c: the curve's rate over the catalog's storm rate, rate {terms['rate']:.6g}, {terms['storm_rate']:.6g} storms a year")]
    table = Table("erl.csv", ["years", "placements", "rho_eff", "clamped", "basin", "h_placements", "guard_removed", "guard_skipped", "tau2", "v",
                              "h", "erl_h0_years", "erl_with_h_years", "erl_years", "erl_value", "lower_years", "upper_years", "c"], header)
    table.add(years=y, placements=terms["placements"], rho_eff=num(round(rho, 6)), clamped="true" if pooled["clamped"] else "false",
              basin="true" if pooled["basin_rule"] else "false", h_placements=h["sites"], guard_removed=h["removed"],
              guard_skipped=h["skipped_splits"] + h["skipped_resamples"], tau2=num(round(h["tau2"], 6)), v=num(round(h["v"], 6)),
              h=num(round(h["h"], 3)), erl_h0_years=num(round(pooled["years_h0"], 1)), erl_with_h_years=num(round(with_h, 1)),
              erl_years=num(round(chosen, 1)), erl_value=choice, lower_years=num(round(low, 1)), upper_years=num(round(high, 1)),
              c=num(round(terms["c"], 6)))
    table.write(study.tables)
    a = terms["laws"].index(terms["law"])
    basin = terms["scales"].index("BA")
    rows_table = Table("erl_terms.csv", ["aep", "weight", "level_in", "rho_eff", "capable", "kappa_level_in", "kappa", "factor"], [
        f"generator: {SCRIPT}",
        (f"terms of erl.csv at the graded AEPs, scale BA, law {terms['law']}: rho_eff = Var_t X_t / E_t X_t (ddof 1); kappa the overlap curve "
         "(overlap.csv); factor kappa_bar / kappa, the storm-rate interval's record over the ERL at the AEP; terms, never record lengths")])
    for q, index in enumerate(terms["graded"]):
        kappa = terms["kappa"][a, basin, index]
        rows_table.add(aep=num(GRADED_AEPS[q]), weight=num(round(GRADED_WEIGHTS[q], 6)), level_in=num(round(float(terms["levels"][a, basin, index]), 3)),
                       rho_eff=num(round(float(pooled["per_level"][q]), 6)), capable=int(terms["capable"][a, basin, index]),
                       kappa_level_in=num(round(float(terms["kappa_depth"][a, basin, index]), 3)), kappa=num(round(float(kappa), 6)),
                       factor=num(round(float(terms["kappa_bar"][a, basin] / kappa), 6)))
    rows_table.write(study.tables)
    radial = Table("erl_radial.csv", ["radius_km", "placements", "rho", "h", "erl_years", "dependence_years"], [
        f"generator: {SCRIPT}",
        ("diagnostic only: the superseded correlation reading, ERL = Y (1 - rho + H) / (rho (1 - rho) + H), rho the mean pair correlation of annual maxima "
         f"on Normal scores, on the stride-{STRIDE} field; no interval reads it"),
        "radius: the domain read as the placements within this distance of the basin's home placement; blank is the whole domain"])
    for radius in RADII_KM:
        inside = distance <= radius
        if not inside.any():
            radial.add(radius_km=num(radius), placements=0, rho="", h="", erl_years="", dependence_years="")
            continue
        measured = read(values[:, inside], rng, sampled.splits, sampled.resamples)
        radial.add(radius_km=num(radius) if np.isfinite(radius) else "", placements=measured["sites"], rho=num(round(measured["rho"], 4)),
                   h=num(round(measured["h"], 3)) if np.isfinite(measured["h"]) else "",
                   erl_years=num(round(measured["erl"], 1)) if np.isfinite(measured["erl"]) else "", dependence_years=num(round(measured["dependence"], 1)))
    radial.write(study.tables)
    whole = {"rho_eff": rho, "years_h0": pooled["years_h0"], "years_with_h": with_h, "erl_years": chosen, "tau2": h["tau2"], "v": h["v"], "h": h["h"],
             "c": terms["c"], "basin_rule": pooled["basin_rule"], "clamped": pooled["clamped"]}
    print(f"[erl] {json.dumps(whole)} interval {low:.1f} {high:.1f}", flush=True)
    return whole


def needs_overlap(study: SstStudy) -> bool:
    """Return whether the study's interval reads the overlap curve: the storm-rate interval with ``overlap`` in force.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    bool
        Whether it does.
    """
    settings = study.recipe.uncertainty
    return settings.method == "storm-rate" and settings.overlap_policy


def run(study: SstStudy, progress=NO_PROGRESS) -> None:
    """Run the ``erl`` step: the exceedance pass, then, with a computed record length, the field pass and the measure.

    With a stated record length the step still writes ``overlap.csv`` when the storm-rate interval reads it, and no ``erl.csv``.
    An earlier ``erl_test_c.csv``, graded on a measure this replaced, is removed.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the storms of each pass.

    Raises
    ------
    ValueError
        If the record holds fewer than ``MIN_YEARS`` years.
    """
    omit(study.tables, "erl_test_c.csv")
    write_exceedance(study, progress)
    terms = exceedance_terms(study)
    write_overlap(study, terms)
    if study.recipe.erl != "computed":
        omit(study.tables, "erl.csv", "erl_terms.csv", "erl_radial.csv")
        return
    grid = resolved_grid(study)
    write_field(study, grid, progress)
    measure(study, grid, terms)
