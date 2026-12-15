"""The measure step's whole-block phases as they stood before the critical duration, kept verbatim to prove the refactor changed no byte.

``phase_measure``, ``phase_points`` and ``phase_timing`` below are the module's functions before it learned critical windows; they call
the module's unchanged helpers. ``test_study_sst_windows`` runs them and today's functions on a catalog whose storms fit the
critical duration and compares the files byte for byte.

Amended once, 2026-11-03: the basin pass and the hyetographs read the basin's own mask (``geometry``'s last), not the sub-basins' mean,
the rule the module adopted then.
"""

from __future__ import annotations

import time

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS, catalog_blocks
from stochastics.study.sst_steps.measure import (
    BASIN_GIVEN_IN,
    BINS,
    MONTH_DEPTHS_IN,
    SEED,
    SYNTHETIC_YEARS,
    correlate,
    depth_bins,
    depth_spectra,
    draw_years,
    fit_weights_and_rates,
    fixed_rates,
    geometry,
    load_grid,
    load_normal,
    scale_matrix,
    scale_table,
    storm_groups,
)
from stochastics.study.sst_study import BASIN_SCALE, SstStudy


def phase_measure(study: SstStudy, variant: str, qc: bool = False, rate: float | None = None, progress=NO_PROGRESS) -> int:
    """Run the basin pass and the scale pass of one variant and write ``<variant>[-qc][-l<rate>].npz``; ``rate`` fixes the arrival rate."""
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    names, subs, row_shift, column_shift = geometry(study, grid)
    _, members = scale_table(study)
    matrix, labels = scale_matrix(names, subs, members)
    basin = labels.index(BASIN_SCALE)
    normal = load_normal(study, variant, shape)
    totals = np.load(study.totals_qc if qc else study.totals, mmap_mode="r")
    output = (f"{variant}-qc" if qc else variant) + (f"-l{rate:g}" if rate else "")
    storms = totals.shape[0]
    placements = row_shift.size
    _weights_sum, pad, spectra = depth_spectra(subs, normal, shape)
    started = time.perf_counter()

    # the basin pass, on the basin's own mask
    basin_spectrum = spectra[-1:]
    arrays = []
    for j in range(storms):
        field = np.asarray(totals[j])
        arrays.append(correlate(field if normal is None else field / normal, basin_spectrum, pad, row_shift,
                                column_shift)[0])
        progress.count(j + 1, 2 * storms)
    fit = fit_weights_and_rates(study, arrays, header)
    source_km, group = storm_groups(np.array([int(np.argmax(a)) for a in arrays]), row_shift, column_shift,
                                    grid.cell_width / 1000.0)
    del arrays
    if rate:
        # The one change since the copy: a fixed rate carries each law's factor (the seasonal weights normalized over the mass above
        # the matched depth), as ``measure.fixed_rates`` gives it.
        fit["rates"] = fixed_rates(fit, rate)
    print(f"[{variant}] basin pass {time.perf_counter() - started:.0f} s: lambda {fit['rates']}", flush=True)

    # the scale pass
    cells = np.concatenate([c for c, _ in subs])
    cell_order, _cell_inverse = np.unique(cells, return_inverse=True)
    months = np.array([s.storm_date.month for s in header.storms])
    laws = list(fit["laws"])
    counts = np.zeros((len(laws), 2, len(labels), BINS + 1))
    month_mass = np.zeros((len(laws), 12, len(MONTH_DEPTHS_IN), len(labels)))
    second = np.zeros((len(laws), len(BASIN_GIVEN_IN), len(labels), len(labels)))
    first = np.zeros((len(laws), len(BASIN_GIVEN_IN), len(labels)))
    ratio = np.zeros((len(laws), len(BASIN_GIVEN_IN), len(labels)))
    given_mass = np.zeros((len(laws), len(BASIN_GIVEN_IN)))
    storm_max = np.zeros((storms, len(labels)))
    best_placement = np.zeros(storms, dtype=np.int64)
    median_placement = np.zeros(storms, dtype=np.int64)
    rng = np.random.default_rng(SEED)
    draws = {law: draw_years(rng, fit["laws"][law], fit["rates"][law], placements) for law in laws}
    year_max = {law: np.zeros((SYNTHETIC_YEARS, len(labels)), dtype=np.float32) for law in laws}
    by_storm = {law: np.argsort(draws[law][0], kind="stable") for law in laws}
    splits = {law: np.searchsorted(draws[law][0][by_storm[law]], np.arange(storms + 1)) for law in laws}
    cell_rows, cell_columns = np.divmod(cell_order, grid.columns)
    reach = np.zeros(pad, dtype=bool)
    reach[row_shift % pad[0], column_shift % pad[1]] = True
    cell_max = np.zeros(cell_order.size)
    gain = np.ones(cell_order.size) if normal is None else normal.flat[cell_order]
    print(f"[{variant}] {storms} storms x {placements} placements, {len(labels)} scales", flush=True)
    for j in range(storms):
        field = np.asarray(totals[j]) if normal is None else np.asarray(totals[j]) / normal
        depth = matrix @ correlate(field, spectra, pad, row_shift, column_shift)
        bins = depth_bins(depth)
        offset = np.arange(len(labels))[:, None] * (BINS + 1)
        tally = np.bincount((bins + offset).ravel(), minlength=len(labels) * (BINS + 1)).reshape(len(labels), BINS + 1)
        at_basin = depth[basin]
        storm_max[j] = depth.max(axis=1)
        order = np.argsort(at_basin, kind="stable")
        best_placement[j], median_placement[j] = order[-1], order[order.size // 2]
        for a, law in enumerate(laws):
            mass = fit["laws"][law][j] / placements
            counts[a, group[j]] += mass * tally
            for k, t in enumerate(MONTH_DEPTHS_IN):
                month_mass[a, months[j] - 1, k] += mass * (depth > t).sum(axis=1)
        for k, t in enumerate(BASIN_GIVEN_IN):
            kept = depth[:, at_basin > t]
            if kept.shape[1] == 0:
                continue
            product = kept @ kept.T
            total, shares = kept.sum(axis=1), (kept / kept[basin]).sum(axis=1)
            for a, law in enumerate(laws):
                mass = fit["laws"][law][j] / placements
                second[a, k] += mass * product
                first[a, k] += mass * total
                ratio[a, k] += mass * shares
                given_mass[a, k] += mass * kept.shape[1]
        for law in laws:
            chosen = by_storm[law][splits[law][j]:splits[law][j + 1]]
            if chosen.size:
                np.maximum.at(year_max[law], draws[law][2][chosen],
                              depth[:, draws[law][1][chosen]].T.astype(np.float32))
        descending = np.argsort(field, axis=None)[::-1]
        open_cells = np.arange(cell_order.size)
        for begin in range(0, descending.size, 512):
            batch = descending[begin:begin + 512]
            batch_rows, batch_columns = np.divmod(batch, grid.columns)
            hit = reach[(batch_rows[:, None] - cell_rows[open_cells]) % pad[0],
                        (batch_columns[:, None] - cell_columns[open_cells]) % pad[1]]
            found = hit.any(axis=0)
            where = hit.argmax(axis=0)[found]
            taken = open_cells[found]
            cell_max[taken] = np.maximum(cell_max[taken], field.flat[batch[where]] * gain[taken])
            open_cells = open_cells[~found]
            if open_cells.size == 0:
                break
        progress.count(storms + j + 1, 2 * storms)
    study.work.mkdir(parents=True, exist_ok=True)
    temporary = study.work / f"{output}.tmp.npz"
    np.savez_compressed(temporary, labels=np.array(labels), laws=np.array(laws), group=group, source_km=source_km,
                        months=months,
                        counts=counts, month_mass=month_mass, second=second, first=first, ratio=ratio,
                        given_mass=given_mass, storm_max=storm_max, best_placement=best_placement,
                        median_placement=median_placement, cell_order=cell_order, cell_max=cell_max,
                        rates=np.array([fit["rates"][law] for law in laws]), weights=fit["weights"],
                        theta=fit["theta"], placements=placements,
                        **{f"year_max_{law}": year_max[law] for law in laws})
    temporary.replace(study.work / f"{output}.npz")
    print(f"[{output}] done {time.perf_counter() - started:.0f} s", flush=True)
    return 0


def phase_points(study: SstStudy, variant: str, qc: bool = False, progress=NO_PROGRESS) -> int:
    """Write the exact depth bins of every watershed cell, exposure law: the point curves of the reduction factors."""
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    _names, subs, row_shift, column_shift = geometry(study, grid)
    normal = load_normal(study, variant, shape)
    totals = np.load(study.totals_qc if qc else study.totals, mmap_mode="r")
    output = f"{variant}-qc" if qc else variant
    cells = np.unique(np.concatenate([c for c, _ in subs]))
    rows, columns = np.divmod(cells, grid.columns)
    target_rows = rows[:, None] + row_shift[None, :]
    target_columns = columns[:, None] + column_shift[None, :]
    gain = np.ones((cells.size, 1)) if normal is None else normal.flat[cells][:, None]
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    q = exposure / exposure.sum()
    offset = np.arange(cells.size)[:, None] * (BINS + 1)
    mass = np.zeros((cells.size, BINS + 1))
    started = time.perf_counter()
    for j in range(totals.shape[0]):
        field = np.asarray(totals[j]) if normal is None else np.asarray(totals[j]) / normal
        bins = depth_bins(field[target_rows, target_columns] * gain)
        tally = np.bincount((bins + offset).ravel(), minlength=mass.size).reshape(mass.shape)
        mass += q[j] / row_shift.size * tally
        progress.count(j + 1, totals.shape[0])
    np.savez_compressed(study.work / f"{output}-points.npz", cells=cells, mass=mass)
    print(f"[{output} points] done {time.perf_counter() - started:.0f} s", flush=True)
    return 0


def phase_timing(study: SstStudy, progress=NO_PROGRESS) -> int:
    """Write each storm's hourly basin hyetograph at its deepest and its median placement (source catalog); a storm of fewer hours is zero after its last."""
    header, grid = load_grid(study)
    _names, subs, row_shift, column_shift = geometry(study, grid)
    measure = np.load(study.work / "source-qc.npz")
    cells, weights = subs[-1]
    rows, columns = np.divmod(cells, grid.columns)
    out = np.zeros((len(header.storms), 2, 72))
    for j, storm, block in catalog_blocks(study.catalog):
        for k, placement in enumerate((measure["best_placement"][j], measure["median_placement"][j])):
            out[j, k, :storm.steps] = (block[:, rows + row_shift[placement], columns + column_shift[placement]] @ weights
                                       ) / weights.sum()
        progress.count(j + 1, len(header.storms))
    np.save(study.work / "storm_hyetographs.npy", out)
    return 0
