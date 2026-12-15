"""The measure step's critical duration: storms longer than it measured on each pair's deepest window.

A small grid with three weighted sub-basins, an irregular placement set and a normal grid. Storm groups are ``GROUP`` hours and the
critical duration ``CRITICAL`` hours, so each group has ``GROUP - CRITICAL + 1`` windows.
"""

from __future__ import annotations

import dataclasses
import math
import shutil
from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("stochastics")

import measure_before as before_one_pass
import whole_block_measure as before
from stochastics.gridded.assemble import CatalogGrid, StormBlock
from stochastics.catalog.blob import BlobProvenance, write_blob

from stochastics.study.setup import BasinSetup
from stochastics.study.sst import SstRecipe
from stochastics.study.sst_steps import measure
from stochastics.study.sst_study import BASIN_SCALE, SUBBASIN_MEAN, SstStudy

ROWS, COLUMNS = 22, 28
GROUP, CRITICAL = 13, 6
NAMES = ("upper", "middle", "lower")
GRID = "test-grid"


def indices(rows, columns) -> np.ndarray:
    r, c = np.meshgrid(rows, columns, indexing="ij")
    return (r.ravel() * COLUMNS + c.ravel()).astype(np.int32)


def geometry_arrays() -> dict:
    rng = np.random.default_rng(11)
    parts = [indices(np.arange(9, 14), np.arange(11, 13)), indices(np.arange(9, 14), np.arange(13, 16)), indices(np.arange(9, 14), np.arange(16, 18))]
    basin = np.sort(np.concatenate(parts))
    notch = set(indices(np.arange(0, 4), np.arange(0, 6)).tolist())
    domain = np.array([c for c in range(ROWS * COLUMNS) if c not in notch], dtype=np.int32)
    arrays = {"names": np.array(NAMES)}
    for key, cells in (("watershed", basin), ("region_watershed", basin), ("domain", domain)):
        arrays[f"{key}_cells"], arrays[f"{key}_weights"], arrays[f"{key}_area"] = cells, np.ones(cells.size), np.array([cells.size * 16e6])
    for i, cells in enumerate(parts):
        arrays[f"sub{i}_cells"], arrays[f"sub{i}_weights"] = cells, rng.uniform(0.4, 1.0, cells.size)
        arrays[f"sub{i}_area"] = np.array([cells.size * 16e6])
    return arrays


def moving_storm(rng: np.random.Generator, hours: int, active: tuple[int, int] | None = None) -> np.ndarray:
    """A rain cell crossing the grid over a light rain that covers it in every active hour."""
    y, x = np.mgrid[0:ROWS, 0:COLUMNS]
    row, column = rng.uniform(4, 18), rng.uniform(0, 12)
    speed_row, speed_column = rng.uniform(-0.6, 0.6), rng.uniform(0.8, 1.8)
    peak, width = rng.uniform(0.6, 1.5), rng.uniform(8.0, 24.0)
    block = np.zeros((hours, ROWS, COLUMNS))
    first, last = active or (0, hours)
    for t in range(first, last):
        centre = (row + speed_row * t, column + speed_column * t)
        block[t] = peak * np.exp(-((y - centre[0]) ** 2 + (x - centre[1]) ** 2) / width) + rng.uniform(0.01, 0.03)
    return block.astype(np.float32)


def storm_dates(count: int) -> list[datetime]:
    return [datetime(1980, 1, 10) + timedelta(days=37 * j + 365 * (j // 9)) for j in range(count)]  # noqa: DTZ001 - naive UTC


def write_study(root, blocks: list[np.ndarray], critical: float = CRITICAL) -> SstStudy:
    """Write a catalog of ``blocks`` and every input the measure reads, and return its study."""
    root.mkdir(parents=True, exist_ok=True)
    grid = CatalogGrid(0.0, 0.0, 4000.0, 4000.0, rows=ROWS, columns=COLUMNS, crs_token="EPSG:5070")
    storms = [StormBlock(date, block, footprint_row=0, footprint_column=0, source_row=11, source_column=14,
                         source_basin_average_depth=float(block.sum(axis=0).mean()), exposure_years=45.0)
              for date, block in zip(storm_dates(len(blocks)), blocks, strict=True)]
    write_blob(root / "catalog.catalog", grid, storms, 45.0, provenance=BlobProvenance(selection="a test fixture"))
    study = SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45, cell_km=4.0), root / "basin.geojson", root / "domain.geojson",
                     root / "data", root / "out", catalog=root / "catalog.catalog", geometry=root / "geometry.npz", geometry_supplied=True,
                     anchor_ams=root / "ams.csv", recipe=SstRecipe(normal_grid="none", critical_duration_hours=critical))
    np.savez(study.geometry, **geometry_arrays())
    study.scales_csv.parent.mkdir(parents=True, exist_ok=True)
    study.scales_csv.write_text("scale,subbasin\n" + "".join(f"{BASIN_SCALE},{n}\n" for n in NAMES) + "UP,upper\nUP,middle\n", "utf-8")
    rng = np.random.default_rng(3)
    (root / "ams.csv").write_text("ams_in\n" + "".join(f"{v!r}\n" for v in rng.uniform(0.6, 2.6, 45).tolist()), "utf-8")
    study.climatology.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"{(datetime(1981, 1, 1) + timedelta(days=41 * k)).isoformat()}Z,{2.5 + k % 4}\n" for k in range(40))  # noqa: DTZ001
    (study.climatology / "basin_storms.csv").write_text("first_step_end_utc,depth_in\n" + rows, "utf-8")
    study.normals.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:ROWS, 0:COLUMNS]
    np.savez(study.normals / f"{GRID}.npz", values=0.8 + 0.3 * np.sin(y / 5.0) * np.cos(x / 7.0) + 0.01 * x)
    return study


def correct(study: SstStudy, entries: list[tuple[int, int, int, int, float]] = ()) -> None:
    """Write the QA/QC patch (storm, step, row, column, value written) and the corrected totals it makes."""
    measure.phase_totals(study)
    storm, step, row, column, value = (np.array([e[k] for e in entries]) for k in range(5)) if entries else (np.zeros(0, int),) * 4 + (np.zeros(0),)
    np.savez_compressed(study.work / measure.QAQC_PATCH, storm=storm.astype(np.int32), step=step.astype(np.int16), row=row.astype(np.int16),
                        column=column.astype(np.int16), rule=np.array(["isolated"] * len(entries)), found_in=value.astype(np.float32),
                        written_in=value.astype(np.float32))
    totals = np.load(study.totals)
    for j, _storm, block in measure.catalog_blocks(study.catalog):
        patched = block.copy()
        for e in entries:
            if e[0] == j:
                patched[e[1], e[2], e[3]] = np.float32(e[4])
        totals[j] = patched.sum(axis=0, dtype=np.float64)
    np.save(study.totals_qc, totals)


def find_peak(depths: np.ndarray, steps: int) -> tuple[float, int]:
    """``RainfallDurationMetrics.FindPeak`` for a whole number of steps: the running sum, a later window kept only when strictly deeper."""
    total = 0.0
    for i in range(steps):
        total += depths[i]
    best, start = total, 0
    for s in range(1, depths.size - steps + 1):
        total += depths[s + steps - 1] - depths[s - 1]
        if total > best:
            best, start = total, s
    return best, start


def setting(study: SstStudy, variant: str, qc: bool = False):
    header, grid = measure.load_grid(study)
    names, subs, row_shift, column_shift = measure.geometry(study, grid)
    _, members = measure.scale_table(study)
    matrix, labels = measure.scale_matrix(names, subs, members)
    normal = measure.load_normal(study, variant, (grid.rows, grid.columns))
    pairs = measure.pair_measure(study, header, grid, subs, normal, qc, row_shift, column_shift)
    return header, grid, subs, row_shift, column_shift, matrix, labels, normal, pairs


def brute_force(block: np.ndarray, subs: list, normal: np.ndarray, row_shift, column_shift, placement: int) -> np.ndarray:
    """Return the hourly sub-basin depths ``(hours, sub-basins)`` of one pair by direct sums over the cells."""
    out = np.zeros((block.shape[0], len(subs)))
    for k, (cells, w) in enumerate(subs):
        rows, columns = np.divmod(cells, COLUMNS)
        moved = (rows + row_shift[placement], columns + column_shift[placement])
        kernel = w * normal.flat[cells] / w.sum()
        out[:, k] = (block[:, moved[0], moved[1]].astype(np.float64) / normal[moved]) @ kernel
    return out


@pytest.fixture(scope="module")
def groups(tmp_path_factory):
    rng = np.random.default_rng(17)
    study = write_study(tmp_path_factory.mktemp("groups"), [moving_storm(rng, GROUP) for _ in range(16)])
    correct(study)
    return study


def test_a_catalog_that_fits_the_critical_duration_writes_the_bytes_it_wrote_before(tmp_path):
    # Arrange: storms of the critical duration, one an hour short, with a correction and a normal grid.
    rng = np.random.default_rng(23)
    blocks = [moving_storm(rng, CRITICAL - 1 if j == 3 else CRITICAL) for j in range(18)]
    study = write_study(tmp_path, blocks)
    correct(study, [(2, 1, 10, 13, 0.25), (5, 0, 3, 4, 2.0)])
    runs = [("source", False, None), (GRID, False, None), ("source", True, None), (GRID, True, None), (GRID, True, 10.0)]

    def outputs():
        found = {}
        for variant, qc, rate in runs:
            name = (f"{variant}-qc" if qc else variant) + (f"-l{rate:g}" if rate else "")
            with np.load(study.work / f"{name}.npz") as data:
                found[name] = {key: data[key] for key in data.files}
        for variant in ("source", GRID):
            with np.load(study.work / f"{variant}-qc-points.npz") as data:
                found[f"{variant}-points"] = {key: data[key] for key in data.files}
        found["timing"] = {"out": np.load(study.work / "storm_hyetographs.npy")}
        return found

    def run(module):
        for variant, qc, rate in runs:
            module.phase_measure(study, variant, qc, rate)
        for variant in ("source", GRID):
            module.phase_points(study, variant, True)
        module.phase_timing(study)
        return outputs()

    # Act
    today, earlier = run(measure), run(before)

    # Assert
    assert measure.critical_steps(measure.load_grid(study)[0].storms, CRITICAL) is None
    assert not list(study.work.glob("*-windows.npy"))
    assert today.keys() == earlier.keys()
    for name, arrays in earlier.items():
        assert today[name].keys() == arrays.keys(), name
        for key, value in arrays.items():
            assert today[name][key].dtype == value.dtype and today[name][key].shape == value.shape, (name, key)
            assert today[name][key].tobytes() == value.tobytes(), (name, key)


@pytest.mark.parametrize("hours", [GROUP, CRITICAL], ids=["storm groups", "whole blocks"])
@pytest.mark.parametrize("batch_bytes", [None, 1], ids=["one batch", "a batch a grid"])
def test_the_one_pass_step_writes_the_bytes_of_one_variant_at_a_time(tmp_path, monkeypatch, hours, batch_bytes):
    # Arrange: six AORC normal grids, a QA/QC patch on two storms, and the recipe's fixed rate beside the sensitivity rate.
    rng = np.random.default_rng(41)
    study = write_study(tmp_path, [moving_storm(rng, hours) for _ in range(16)])
    study = dataclasses.replace(study, recipe=SstRecipe(normal_grid="aorc-mean", critical_duration_hours=CRITICAL, arrival_rate=7.0))
    y, x = np.mgrid[0:ROWS, 0:COLUMNS]
    for k, name in enumerate(n for aorc in measure.AORC_GRIDS for n in (aorc, f"{aorc}-odd", f"{aorc}-even")):
        values = 0.7 + 0.1 * k + 0.25 * np.sin((y + k) / 4.0) * np.cos((x - k) / 6.0)
        np.savez(study.normals / f"{name}.npz", values=values, raw=values)
    correct(study, [(2, 1, 10, 13, 0.25), (7, 3, 12, 15, 1.5)])
    if batch_bytes is not None:
        monkeypatch.setattr(measure, "BASIN_PASS_BYTES", batch_bytes)
    kept = {"qaqc_patch.npz", "storm_totals.npy", "storm_totals_qc.npy", "storm_quality.npy", measure.STORM_WINDOWS}

    def run(module) -> dict:
        module.run(study, measure.NO_PROGRESS)
        found = {}
        for path in sorted(study.work.iterdir()):
            if path.name in kept:
                continue
            if path.suffix == ".npz":
                with np.load(path) as data:
                    found[path.name] = {key: data[key] for key in data.files}
            else:
                found[path.name] = {"array": np.load(path)}
            path.unlink()
        return found

    # Act
    earlier, today = run(before_one_pass), run(measure)

    # Assert
    variants = measure.measure_variants(study)
    assert len(variants) == 14 and "aorc-mean-qc-l7" in variants and len(measure.point_grids(study)) == 4
    assert today.keys() == earlier.keys() and len(earlier) == 14 + 4 + 1 + (len({measure.variant_parts(v)[:2] for v in variants}) if hours == GROUP else 0)
    for name, arrays in earlier.items():
        assert today[name].keys() == arrays.keys(), name
        for key, value in arrays.items():
            assert today[name][key].dtype == value.dtype and today[name][key].shape == value.shape, (name, key)
            assert today[name][key].tobytes() == value.tobytes(), (name, key)


@pytest.mark.parametrize("field_kind", ["dense", "one cell", "dry"])
@pytest.mark.parametrize("shape, doubled", [((22, 28), True), ((187, 120), True), ((275, 439), True), ((22, 28), False), ((170, 106), False),
                                            ((228, 417), False)], ids=["test grid", "Duwamish grid", "Trinity grid", "test box", "Duwamish box",
                                                                       "Trinity box"])
def test_the_rows_read_back_equal_irfft2(shape, doubled, field_kind):
    # Arrange: the padded grids of the whole-block path and the tight boxes of the window path, on dense, sparse and dry fields.
    from scipy import fft

    rng = np.random.default_rng(13)
    pad = tuple(fft.next_fast_len((2 if doubled else 1) * n, real=True) for n in shape)
    field = {"dense": rng.exponential(1.0, shape), "one cell": np.zeros(shape), "dry": np.zeros(shape)}[field_kind]
    if field_kind == "one cell":
        field[shape[0] // 3, shape[1] // 2] = 1.75
    kernels = np.zeros((3, *shape))
    kernels[:, : shape[0] // 2, : shape[1] // 2] = rng.uniform(0.0, 1.0, (3, shape[0] // 2, shape[1] // 2))
    spectra = np.conj(fft.rfft2(kernels, s=pad, axes=(-2, -1)))
    row_shift, column_shift = rng.integers(-shape[0] // 2, shape[0] // 2, 500), rng.integers(-shape[1] // 2, shape[1] // 2, 500)
    rows = np.unique(row_shift % pad[0])
    product = fft.rfft2(field, s=pad, workers=-1) * spectra

    # Act
    found = measure.correlate(field, spectra, pad, row_shift, column_shift)
    back = measure.inverse_rows(product, pad, rows)

    # Assert: the same bits as the frozen transforms, signed zeros included.
    assert found.tobytes() == before_one_pass.correlate(field, spectra, pad, row_shift, column_shift).tobytes()
    assert back.tobytes() == fft.irfft2(product, s=pad, axes=(-2, -1), workers=-1)[:, rows].tobytes()


def test_the_sorted_scatter_max_equals_the_ufunc_at_form():
    # Arrange: repeated rows, ties and zeros, as the synthetic years draw them.
    rng = np.random.default_rng(5)
    rows = rng.integers(0, 40, 600)
    values = np.round(rng.exponential(1.0, (600, 7)), 2).astype(np.float32)
    values[::9] = 0.0
    expected = np.zeros((50, 7), dtype=np.float32)
    expected[::3] = 0.5

    # Act
    found = expected.copy()
    np.maximum.at(expected, rows, values)
    measure.scatter_max(found, rows, values)

    # Assert
    assert found.tobytes() == expected.tobytes()


def test_a_group_whose_rain_lies_in_one_window_measures_as_the_catalog_of_those_windows(tmp_path):
    # Arrange: each group rains in every cell for CRITICAL hours from its own start and nowhere else; the twin catalog holds those hours.
    rng = np.random.default_rng(29)
    starts = rng.integers(0, GROUP - CRITICAL + 1, 14)
    spans = [moving_storm(rng, CRITICAL) for _ in starts]
    group_blocks = []
    for start, span in zip(starts.tolist(), spans, strict=True):
        block = np.zeros((GROUP, ROWS, COLUMNS), dtype=np.float32)
        block[start:start + CRITICAL] = span
        group_blocks.append(block)
    grouped, windowed = write_study(tmp_path / "groups", group_blocks), write_study(tmp_path / "spans", spans)
    runs = [("source", False), (GRID, False), ("source", True), (GRID, True)]

    def run(study):
        correct(study)
        for variant, qc in runs:
            measure.phase_measure(study, variant, qc)
        measure.phase_points(study, GRID, True)
        measure.phase_timing(study)

    # Act
    run(grouped)
    run(windowed)

    # Assert
    for variant, qc in runs:
        name = f"{variant}-qc" if qc else variant
        assert (np.load(grouped.work / f"{name}-windows.npy") == starts[:, None]).all(), name
        with np.load(grouped.work / f"{name}.npz") as found, np.load(windowed.work / f"{name}.npz") as expected:
            assert found.files == expected.files
            for key in expected.files:
                if expected[key].dtype.kind in "iuU":
                    assert np.array_equal(found[key], expected[key]), (name, key)
                else:
                    assert np.allclose(found[key], expected[key], rtol=1e-6 if key.startswith("year_max") else 1e-10, atol=1e-12), (name, key)
    with np.load(grouped.work / f"{GRID}-qc-points.npz") as found, np.load(windowed.work / f"{GRID}-qc-points.npz") as expected:
        assert np.array_equal(found["cells"], expected["cells"])
        assert np.allclose(found["mass"], expected["mass"], rtol=1e-10, atol=1e-15)
    timing, expected = np.load(grouped.work / "storm_hyetographs.npy"), np.load(windowed.work / "storm_hyetographs.npy")
    assert timing.shape == (len(starts), 2, CRITICAL)
    assert np.allclose(timing, expected[:, :, :CRITICAL], rtol=1e-12) and not expected[:, :, CRITICAL:].any()


def test_a_groups_total_field_is_its_deepest_window(tmp_path):
    rng = np.random.default_rng(8)
    spans = [(2, 2 + CRITICAL), (5, 5 + CRITICAL), (0, CRITICAL)]
    blocks = [moving_storm(rng, GROUP, span) for span in spans]
    study = write_study(tmp_path, blocks)
    measure.phase_totals(study)
    totals, starts = np.load(study.totals), np.load(study.work / measure.STORM_WINDOWS)
    for j, (first, last) in enumerate(spans):
        assert starts[j] <= first and starts[j] + CRITICAL >= last
        np.testing.assert_allclose(totals[j], blocks[j][first:last].sum(axis=0, dtype=np.float64), rtol=1e-12, atol=1e-12)


def test_the_fast_path_equals_brute_force_over_storms_placements_and_starts(groups):
    # Arrange
    _, _, subs, row_shift, column_shift, matrix, labels, normal, pairs = setting(groups, GRID)
    area = np.eye(len(subs))[-1]  # the basin reads its own mask, the last
    blocks = [block.copy() for _, _, block in measure.catalog_blocks(groups.catalog)]

    # Act
    basin = dict(pairs.basin())
    scales = {j: depth for j, depth, _ in pairs.scales(matrix)}
    cells = dict(pairs.cell_depths())

    # Assert
    assert pairs.starts.shape == (len(blocks), row_shift.size) and len(np.unique(pairs.starts)) > 3
    for j, block in enumerate(blocks):
        for placement in range(row_shift.size):
            hourly = brute_force(block, subs, normal, row_shift, column_shift, placement)
            depth, start = find_peak(hourly @ area, CRITICAL)
            for s in range(GROUP - CRITICAL + 1):
                assert hourly[s:s + CRITICAL].sum(axis=0) @ area <= depth * (1.0 + 1e-12)
            assert pairs.starts[j, placement] == start, (j, placement)
            assert basin[j][placement] == pytest.approx(depth, rel=1e-11)
            assert np.allclose(scales[j][:, placement], matrix @ hourly[start:start + CRITICAL].sum(axis=0), rtol=1e-11, atol=1e-14)
            rows, columns = np.divmod(pairs.cells, COLUMNS)
            moved = (rows + row_shift[placement], columns + column_shift[placement])
            window = block[start:start + CRITICAL].sum(axis=0, dtype=np.float64)
            assert np.allclose(cells[j][:, placement], window[moved] / normal[moved] * normal.flat[pairs.cells], rtol=1e-12)
    assert labels[-3:] == [BASIN_SCALE, "UP", SUBBASIN_MEAN]
    weight = np.array([w.sum() for _, w in subs[:-1]])
    assert matrix[labels.index(BASIN_SCALE)].tolist() == [0.0] * (len(subs) - 1) + [1.0]
    np.testing.assert_allclose(matrix[-1], [*(weight / weight.sum()), 0.0])


def test_the_gathered_window_depths_equal_the_correlation_of_each_window(groups):
    # Arrange
    *_, subs, row_shift, column_shift, _, _, normal, pairs = setting(groups, GRID)
    _, pad, spectra = measure.depth_spectra(subs, normal, (ROWS, COLUMNS))
    basin_spectrum = spectra[-1:]
    _, _, block = next(measure.catalog_blocks(groups.catalog))
    block = block.copy()

    # Act
    fields = pairs.fields(block)
    surfaces = pairs.basin_depths(fields)
    totals = measure.window_totals(block, CRITICAL)

    # Assert
    assert fields.shape[0] == totals.shape[0] == GROUP - CRITICAL + 1
    for s in range(totals.shape[0]):
        field = totals[s] / normal
        gathered, largest = pairs.subbasin_depths(fields, np.full(row_shift.size, s))
        assert np.allclose(gathered, measure.correlate(field, spectra, pad, row_shift, column_shift), rtol=1e-10, atol=1e-13)
        assert np.allclose(surfaces[s], measure.correlate(field, basin_spectrum, pad, row_shift, column_shift)[0], rtol=1e-10, atol=1e-13)
        rows, columns = np.divmod(pairs.cells, COLUMNS)
        assert np.allclose(largest, [field[rows[c] + row_shift, columns[c] + column_shift].max() for c in range(rows.size)], rtol=1e-15)


def test_the_window_choice_keeps_the_earliest_of_tied_windows(tmp_path):
    # Arrange: one field at the first and the last hour (two equal windows), and three hours of rain (four windows hold them all).
    rng = np.random.default_rng(31)
    field = moving_storm(rng, 1)[0]
    twice = np.zeros((GROUP, ROWS, COLUMNS), dtype=np.float32)
    twice[0] = twice[-1] = field
    inside = np.zeros((GROUP, ROWS, COLUMNS), dtype=np.float32)
    inside[5:8] = moving_storm(rng, 3)
    study = write_study(tmp_path, [twice, inside])
    _, _, subs, row_shift, column_shift, _, _, normal, pairs = setting(study, GRID)
    area = np.eye(len(subs))[-1]  # the basin reads its own mask, the last
    noisy = np.array([[1.0, 0.5], [1.0 + 1e-14, 0.5], [0.9, 0.5 + 1e-6]])

    def hyetograph(block: np.ndarray, placement: int) -> np.ndarray:
        """The basin's hourly depths, each hour summed exactly, so identical hours tie as a running sum keeps them."""
        cells, w = subs[int(np.argmax(area))]
        rows, columns = np.divmod(cells, COLUMNS)
        moved = (rows + row_shift[placement], columns + column_shift[placement])
        terms = block[:, moved[0], moved[1]].astype(np.float64) / normal[moved] * (w * normal.flat[cells] / w.sum())
        return np.array([math.fsum(hour) for hour in terms])

    # Act
    list(pairs.basin())
    chosen = [find_peak(hyetograph(block, p), CRITICAL)[1] for block in (twice, inside) for p in (0, row_shift.size // 2, row_shift.size - 1)]

    # Assert: the first window no later window strictly exceeds is kept.
    assert chosen == [0, 0, 0, 2, 2, 2]
    assert (pairs.starts[0] == 0).all() and (pairs.starts[1] == 2).all()
    assert measure.choose_windows(noisy).tolist() == [0, 2]
    assert measure.choose_windows(np.zeros((4, 3))).tolist() == [0, 0, 0]


def test_a_corrected_variant_reads_each_block_with_its_qaqc_patch(tmp_path):
    # Arrange
    rng = np.random.default_rng(37)
    blocks = [moving_storm(rng, GROUP) for _ in range(3)]
    study = write_study(tmp_path, blocks)
    correct(study, [(1, 4, 10, 13, 3.5), (1, 9, 12, 15, 0.0)])
    *_, normal, pairs = setting(study, GRID, qc=True)
    patched = blocks[1].copy()
    patched[4, 10, 13], patched[9, 12, 15] = 3.5, 0.0

    # Act
    found = dict(pairs.blocks())

    # Assert
    expected = measure.window_totals(patched, CRITICAL) / normal
    height, width = expected.shape[1:]
    assert np.array_equal(found[1][:, :height, :width], expected)
    assert np.array_equal(found[0][:, :height, :width], measure.window_totals(blocks[0], CRITICAL) / normal)
    assert not found[1][:, height:].any() and not found[1][:, :, width:].any()


@pytest.mark.parametrize("hours, steps", [(72.0, None), (6.0, None), (4.0, 4), (3.0, 3)])
def test_the_critical_steps_are_none_when_every_storm_fits(hours, steps):
    from stochastics.catalog.blob import BlobStorm

    storms = [BlobStorm(datetime(2000, 1, 1), 1.0, 45.0, 1.0, 0, 0, 0, 0, 6, 2, 2, 0)]  # noqa: DTZ001

    assert measure.critical_steps(storms, hours) == steps


def test_a_critical_duration_that_is_not_whole_steps_is_refused():
    from stochastics.catalog.blob import BlobStorm

    storms = [BlobStorm(datetime(2000, 1, 1), 2.0, 45.0, 1.0, 0, 0, 0, 0, 6, 2, 2, 0)]  # noqa: DTZ001

    with pytest.raises(ValueError, match="whole number"):
        measure.critical_steps(storms, 5.0)


@pytest.mark.parametrize("hours", [0.0, -6.0, float("nan"), True, "72"])
def test_a_recipe_refuses_a_critical_duration_that_is_not_a_positive_number(hours):
    with pytest.raises(ValueError, match="critical_duration_hours"):
        SstRecipe(critical_duration_hours=hours)


def test_the_recipe_reads_its_critical_duration():
    assert SstRecipe().critical_duration_hours == 72.0
    assert repr(SstRecipe.from_dict({"critical_duration_hours": 48}).critical_duration_hours) == "48.0"


def test_the_scale_depths_read_the_measures_windows_or_choose_them_again(groups, tmp_path):
    # Arrange: the bootstrap's scale depths read the windows the measure wrote, or choose them again when they are missing.
    measure.phase_measure(groups, GRID, True)
    expected = {j: depth for j, depth in measure.scale_depths(groups, GRID, qc=True)}
    saved = groups.work / f"{GRID}-qc-windows.npy"
    shutil.move(saved, tmp_path / saved.name)

    # Act
    chosen = {j: depth for j, depth in measure.scale_depths(groups, GRID, qc=True)}
    shutil.move(tmp_path / saved.name, saved)

    # Assert
    assert chosen.keys() == expected.keys()
    for j, depth in expected.items():
        assert np.array_equal(chosen[j], depth)
