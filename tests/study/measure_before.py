"""The measure step's pair classes and phases as they stood before it measured every variant in one pass, kept verbatim to prove the
refactor changed no byte.

``WholeBlocks``, ``CriticalWindows``, ``pair_measure``, ``scale_depths``, ``phase_measure``, ``phase_points``, ``phase_timing`` and ``run``
below are the module's code at commit 3116b4eab (2026-11-03), one variant and one decode of the catalog per pass, with ``correlate`` as it
stood then (every row transformed back by ``irfft2``); they call the module's unchanged helpers. ``test_study_sst_windows`` runs them and today's functions on catalogs of whole blocks and of storm groups, with
QA/QC patches, normal grids and a fixed rate, and compares every array byte for byte.
"""

from __future__ import annotations

import time

import numpy as np

from stochastics.study.sst_steps.common import (
    HOURS,
    NO_PROGRESS,
    Offset,
    catalog_blocks,
)
from stochastics.study.sst_steps.measure import (
    BASIN_GIVEN_IN,
    BINS,
    CELL_CHUNK_VALUES,
    MONTH_DEPTHS_IN,
    SEED,
    SYNTHETIC_YEARS,
    choose_windows,
    critical_steps,
    depth_bins,
    depth_spectra,
    draw_years,
    fit_weights_and_rates,
    fixed_rates,
    geometry,
    load_grid,
    load_normal,
    load_windows,
    measure_variants,
    point_grids,
    qaqc_patches,
    scale_matrix,
    scale_table,
    storm_groups,
    variant_parts,
    window_totals,
    windows_path,
)
from stochastics.study.sst_study import BASIN_SCALE, SstStudy


def correlate(field: np.ndarray, spectra: np.ndarray, pad: tuple[int, int], row_shift: np.ndarray,
              column_shift: np.ndarray) -> np.ndarray:
    """Return ``sum_c k(c) field(c + d)`` per kernel at each shift, ``(n, placements)``, rounding noise clipped at 0."""
    from scipy import fft

    product = fft.rfft2(field, s=pad, workers=-1) * spectra
    surfaces = fft.irfft2(product, s=pad, axes=(-2, -1), workers=-1)
    return np.maximum(surfaces[:, row_shift % pad[0], column_shift % pad[1]], 0.0)


class WholeBlocks:
    """The pairs of a catalog whose storms fit the critical duration, each storm measured by its stored total field.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid : Grid
        The catalog grid.
    subs : list of tuple
        Each mask's cells and weights, the basin's last (``geometry``).
    normal : numpy.ndarray or None
        The variant's normal grid; None for the catalog as found.
    qc : bool
        Whether to read the corrected totals.
    row_shift, column_shift : numpy.ndarray
        The placement shifts.
    """

    def __init__(self, study: SstStudy, grid, subs: list, normal: np.ndarray | None, qc: bool, row_shift: np.ndarray,
                 column_shift: np.ndarray) -> None:
        self.totals = np.load(study.totals_qc if qc else study.totals, mmap_mode="r")
        self.normal, self.row_shift, self.column_shift, self.columns = normal, row_shift, column_shift, grid.columns
        self.weights_sum, self.pad, self.spectra = depth_spectra(subs, normal, (grid.rows, grid.columns))
        self.cells = np.unique(np.concatenate([c for c, _ in subs]))
        self.gain = np.ones(self.cells.size) if normal is None else normal.flat[self.cells]

    def field(self, j: int) -> np.ndarray:
        """Return storm ``j``'s F = T / A."""
        return np.asarray(self.totals[j]) if self.normal is None else np.asarray(self.totals[j]) / self.normal

    def basin(self):
        """Yield ``(storm, basin depth at every placement)``, on the basin's own mask."""
        spectrum = self.spectra[-1:]
        for j in range(self.totals.shape[0]):
            yield j, correlate(self.field(j), spectrum, self.pad, self.row_shift, self.column_shift)[0]

    def scales(self, matrix: np.ndarray, cells: bool = True):
        """Yield ``(storm, (scales, placements) depths, each watershed cell's largest depth or None)``."""
        pad = self.pad
        cell_rows, cell_columns = np.divmod(self.cells, self.columns)
        reach = np.zeros(pad, dtype=bool)
        reach[self.row_shift % pad[0], self.column_shift % pad[1]] = True
        for j in range(self.totals.shape[0]):
            field = self.field(j)
            depth = matrix @ correlate(field, self.spectra, pad, self.row_shift, self.column_shift)
            if not cells:
                yield j, depth, None
                continue
            largest = np.zeros(self.cells.size)
            descending = np.argsort(field, axis=None)[::-1]
            open_cells = np.arange(self.cells.size)
            for begin in range(0, descending.size, 512):
                batch = descending[begin:begin + 512]
                batch_rows, batch_columns = np.divmod(batch, self.columns)
                hit = reach[(batch_rows[:, None] - cell_rows[open_cells]) % pad[0],
                            (batch_columns[:, None] - cell_columns[open_cells]) % pad[1]]
                found = hit.any(axis=0)
                where = hit.argmax(axis=0)[found]
                taken = open_cells[found]
                largest[taken] = field.flat[batch[where]] * self.gain[taken]
                open_cells = open_cells[~found]
                if open_cells.size == 0:
                    break
            yield j, depth, largest

    def cell_depths(self):
        """Yield ``(storm, (cells, placements) depth on every watershed cell)``."""
        rows, columns = np.divmod(self.cells, self.columns)
        target_rows = rows[:, None] + self.row_shift[None, :]
        target_columns = columns[:, None] + self.column_shift[None, :]
        gain = self.gain[:, None]
        for j in range(self.totals.shape[0]):
            yield j, self.field(j)[target_rows, target_columns] * gain


class CriticalWindows:
    """The pairs of a catalog of storms longer than the critical duration, each measured on its own deepest window.

    The pair (j, d) reads the window s*(j, d) of ``steps`` steps whose basin depth is deepest at placement d, the earliest of
    tied windows (``choose_windows``). The basin
    depths of every window come from one batched FFT correlation over the box the placements reach; the chosen windows' depths
    at every sub-basin and cell from the watershed cells gathered at each placement's shift.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid : Grid
        The catalog grid.
    subs : list of tuple
        Each mask's cells and weights, the basin's last (``geometry``).
    normal : numpy.ndarray or None
        The variant's normal grid; None for the catalog as found.
    qc : bool
        Whether the blocks take the QA/QC patch, as the corrected totals do.
    row_shift, column_shift : numpy.ndarray
        The placement shifts.
    steps : int
        The critical duration in steps.
    """

    def __init__(self, study: SstStudy, grid, subs: list, normal: np.ndarray | None, qc: bool, row_shift: np.ndarray,
                 column_shift: np.ndarray, steps: int) -> None:
        from scipy import fft

        self.study, self.qc, self.steps, self.placements = study, qc, steps, row_shift.size
        self.cells = np.unique(np.concatenate([c for c, _ in subs]))
        self.gain = np.ones(self.cells.size) if normal is None else normal.flat[self.cells]
        weights_sum = np.array([w.sum() for _, w in subs])
        weights = np.zeros((self.cells.size, len(subs)))
        for k, (cells, w) in enumerate(subs):
            weights[np.searchsorted(self.cells, cells), k] = w / weights_sum[k]
        self.weights = weights * self.gain[:, None]
        rows, columns = np.divmod(self.cells, grid.columns)
        top, left = int(rows.min() + row_shift.min()), int(columns.min() + column_shift.min())
        height = int(rows.max() + row_shift.max()) + 1 - top
        width = int(columns.max() + column_shift.max()) + 1 - left
        if top < 0 or left < 0 or top + height > grid.rows or left + width > grid.columns:
            raise ValueError("A sub-basin cell leaves the grid at some placement: the sub-basins must lie in the region watershed.")
        self.box = (slice(top, top + height), slice(left, left + width))
        self.pad = (fft.next_fast_len(height, real=True), fft.next_fast_len(width, real=True))
        self.normal = None if normal is None else normal[self.box]
        kernel = np.zeros(self.pad)
        kernel[rows - rows.min(), columns - columns.min()] = self.weights[:, -1]
        self.spectrum = np.conj(fft.rfft2(kernel))
        self.shift = (row_shift - row_shift.min(), column_shift - column_shift.min())
        self.cell_offset = (rows - rows.min()) * self.pad[1] + (columns - columns.min())
        self.placement_offset = self.shift[0] * self.pad[1] + self.shift[1]
        self.starts: np.ndarray | None = None

    def fields(self, block: np.ndarray, patch: tuple | None = None) -> np.ndarray:
        """Return F = T / A of every window of a block over the box the placements reach, ``(windows, *pad)``, zero-padded.

        ``patch`` is the storm's QA/QC patch, ``(step, row, column, value written)``; a cell outside the box changes no pair.
        """
        part = block[:, self.box[0], self.box[1]]
        if patch is not None:
            part = part.copy()
            step, row, column, value = patch
            row, column = row - self.box[0].start, column - self.box[1].start
            keep = (row >= 0) & (row < part.shape[1]) & (column >= 0) & (column < part.shape[2])
            part[step[keep], row[keep], column[keep]] = value[keep]
        out = np.zeros((max(1, part.shape[0] - self.steps + 1), *self.pad))
        totals = out[:, :part.shape[1], :part.shape[2]]
        window_totals(part, self.steps, totals)
        if self.normal is not None:
            totals /= self.normal
        return out

    def blocks(self):
        """Yield ``(storm, F of every window)`` of every catalog storm, with the QA/QC patch when the variant is corrected."""
        patches = qaqc_patches(self.study) if self.qc else {}
        for j, _storm, block in catalog_blocks(self.study.catalog):
            yield j, self.fields(block, patches.get(j))

    def basin_depths(self, fields: np.ndarray) -> np.ndarray:
        """Return the basin depth of every window at every placement, ``(windows, placements)``, rounding noise clipped at 0."""
        from scipy import fft

        product = fft.rfft2(fields, axes=(-2, -1), workers=-1) * self.spectrum
        surfaces = fft.irfft2(product, s=self.pad, axes=(-2, -1), workers=-1)
        return np.maximum(surfaces[:, self.shift[0], self.shift[1]], 0.0)

    def cell_values(self, fields: np.ndarray, starts: np.ndarray):
        """Yield ``(cells, F)``: F at a run of watershed cells' shifts in each placement's window, ``(chunk, placements)``."""
        flat = fields.reshape(-1)
        base = starts.astype(np.int64) * (self.pad[0] * self.pad[1]) + self.placement_offset
        chunk = max(1, CELL_CHUNK_VALUES // self.placements)
        for begin in range(0, self.cells.size, chunk):
            chosen = slice(begin, min(begin + chunk, self.cells.size))
            yield chosen, flat[self.cell_offset[chosen, None] + base[None, :]]

    def subbasin_depths(self, fields: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``(sub-basins, placements)`` depths of the windows ``starts`` and each watershed cell's largest F."""
        depths = np.zeros((self.weights.shape[1], self.placements))
        largest = np.empty(self.cells.size)
        for chosen, values in self.cell_values(fields, starts):
            depths += self.weights[chosen].T @ values
            largest[chosen] = values.max(axis=1)
        return depths, largest

    def basin(self):
        """Yield ``(storm, basin depth of the chosen window at every placement)``; ``starts`` holds the choice after the pass."""
        starts = []
        for j, fields in self.blocks():
            depths = self.basin_depths(fields)
            start = choose_windows(depths)
            starts.append(start.astype(np.int16))
            yield j, depths[start, np.arange(self.placements)]
        self.starts = np.stack(starts)

    def window_starts(self) -> np.ndarray:
        """Return the window starts, ``(storms, placements)``, choosing them by a basin pass when no pass has."""
        if self.starts is None:
            for _ in self.basin():
                pass
        return self.starts

    def scales(self, matrix: np.ndarray, cells: bool = True):
        """Yield ``(storm, (scales, placements) depths, each watershed cell's largest depth or None)`` of the chosen windows."""
        starts = self.window_starts()
        for j, fields in self.blocks():
            depths, largest = self.subbasin_depths(fields, starts[j])
            yield j, matrix @ depths, (largest * self.gain if cells else None)

    def cell_depths(self):
        """Yield ``(storm, (cells, placements) depth on every watershed cell)`` of the chosen windows."""
        starts = self.window_starts()
        for j, fields in self.blocks():
            out = np.empty((self.cells.size, self.placements))
            for chosen, values in self.cell_values(fields, starts[j]):
                np.multiply(values, self.gain[chosen, None], out=out[chosen])
            yield j, out


def pair_measure(study: SstStudy, header, grid, subs: list, normal: np.ndarray | None, qc: bool, row_shift: np.ndarray,
                 column_shift: np.ndarray) -> WholeBlocks | CriticalWindows:
    """Return the measure of a variant's pairs: whole blocks, or critical windows when a storm is longer than the critical duration."""
    steps = critical_steps(header.storms, study.recipe.critical_duration_hours)
    if steps is None:
        return WholeBlocks(study, grid, subs, normal, qc, row_shift, column_shift)
    return CriticalWindows(study, grid, subs, normal, qc, row_shift, column_shift, steps)


def scale_depths(study: SstStudy, variant: str, qc: bool = False):
    """Yield ``(storm, depth)``, ``depth`` the ``(scales, placements)`` depths of ``phase_measure``'s scale pass."""
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    names, subs, row_shift, column_shift = geometry(study, grid)
    _, members = scale_table(study)
    matrix, _ = scale_matrix(names, subs, members)
    pairs = pair_measure(study, header, grid, subs, load_normal(study, variant, shape), qc, row_shift, column_shift)
    stem = f"{variant}-qc" if qc else variant
    if isinstance(pairs, CriticalWindows) and windows_path(study, stem).exists():
        pairs.starts = load_windows(study, stem, len(header.storms), row_shift.size)
    for j, depth, _ in pairs.scales(matrix, cells=False):
        yield j, depth


def phase_measure(study: SstStudy, variant: str, qc: bool = False, rate: float | None = None, progress=NO_PROGRESS) -> int:
    """Run the basin pass and the scale pass of one variant and write ``<variant>[-qc][-l<rate>].npz``; ``rate`` fixes the arrival rate."""
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    names, subs, row_shift, column_shift = geometry(study, grid)
    _, members = scale_table(study)
    matrix, labels = scale_matrix(names, subs, members)
    basin = labels.index(BASIN_SCALE)
    normal = load_normal(study, variant, shape)
    pairs = pair_measure(study, header, grid, subs, normal, qc, row_shift, column_shift)
    stem = f"{variant}-qc" if qc else variant
    output = stem + (f"-l{rate:g}" if rate else "")
    storms = len(header.storms)
    placements = row_shift.size
    started = time.perf_counter()

    # the basin pass
    arrays = []
    for j, depths in pairs.basin():
        arrays.append(depths)
        progress.count(j + 1, 2 * storms)
    if isinstance(pairs, CriticalWindows):
        study.work.mkdir(parents=True, exist_ok=True)
        temporary = study.work / f"{stem}-windows.tmp.npy"
        np.save(temporary, pairs.starts)
        temporary.replace(windows_path(study, stem))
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
    cell_order = pairs.cells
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
    cell_max = np.zeros(cell_order.size)
    windows = f", {pairs.steps}-step windows" if isinstance(pairs, CriticalWindows) else ""
    print(f"[{variant}] {storms} storms x {placements} placements, {len(labels)} scales{windows}", flush=True)
    for j, depth, largest in pairs.scales(matrix):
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
        np.maximum(cell_max, largest, out=cell_max)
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
    pairs = pair_measure(study, header, grid, subs, normal, qc, row_shift, column_shift)
    output = f"{variant}-qc" if qc else variant
    if isinstance(pairs, CriticalWindows):
        pairs.starts = load_windows(study, output, len(header.storms), row_shift.size)
    cells = pairs.cells
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    q = exposure / exposure.sum()
    offset = np.arange(cells.size)[:, None] * (BINS + 1)
    mass = np.zeros((cells.size, BINS + 1))
    started = time.perf_counter()
    for j, depths in pairs.cell_depths():
        bins = depth_bins(depths)
        tally = np.bincount((bins + offset).ravel(), minlength=mass.size).reshape(mass.shape)
        mass += q[j] / row_shift.size * tally
        progress.count(j + 1, len(header.storms))
    np.savez_compressed(study.work / f"{output}-points.npz", cells=cells, mass=mass)
    print(f"[{output} points] done {time.perf_counter() - started:.0f} s", flush=True)
    return 0


def phase_timing(study: SstStudy, progress=NO_PROGRESS) -> int:
    """Write each storm's hourly basin hyetograph at its deepest and its median placement (source catalog).

    A storm of fewer hours than the hyetograph is zero after its last; with windows, the hyetograph is the placement's window.
    """
    header, grid = load_grid(study)
    _names, subs, row_shift, column_shift = geometry(study, grid)
    measure = np.load(study.work / "source-qc.npz")
    cells, weights = subs[-1]
    rows, columns = np.divmod(cells, grid.columns)
    steps = critical_steps(header.storms, study.recipe.critical_duration_hours)
    if steps is None:
        out = np.zeros((len(header.storms), 2, max(HOURS, *(s.steps for s in header.storms))))
        windows = None
    else:
        out = np.zeros((len(header.storms), 2, steps))
        windows = load_windows(study, "source-qc", len(header.storms), row_shift.size)
    for j, storm, block in catalog_blocks(study.catalog):
        for k, placement in enumerate((measure["best_placement"][j], measure["median_placement"][j])):
            if windows is None:
                out[j, k, :storm.steps] = (block[:, rows + row_shift[placement], columns + column_shift[placement]] @ weights
                                           ) / weights.sum()
                continue
            hours = block[int(windows[j, placement]):int(windows[j, placement]) + steps]
            out[j, k, :hours.shape[0]] = (hours[:, rows + row_shift[placement], columns + column_shift[placement]] @ weights
                                          ) / weights.sum()
        progress.count(j + 1, len(header.storms))
    np.save(study.work / "storm_hyetographs.npy", out)
    return 0


def run(study: SstStudy, progress) -> None:
    """Run the ``measure`` step: every measure, the point curves and the timing."""
    from stochastics.catalog.blob import read_blob_header

    storms = len(read_blob_header(study.catalog).storms)
    variants, grids = measure_variants(study), point_grids(study)
    total = 2 * storms * len(variants) + storms * len(grids) + storms
    done = 0
    for variant in variants:
        grid, qc, rate = variant_parts(variant)
        phase_measure(study, grid, qc, rate, Offset(progress, done, total))
        done += 2 * storms
    for grid in grids:
        phase_points(study, grid, True, Offset(progress, done, total))
        done += storms
    phase_timing(study, Offset(progress, done, total))
