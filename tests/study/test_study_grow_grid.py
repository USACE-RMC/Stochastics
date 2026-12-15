"""GROW on a search grid: the lattice, the cubes' identity on reuse, the refined placements, the exceedance-table cache, the spill
of storms across the barrier, and the record's barrier buffer, on a tiny synthetic grid with the AORC passes replaced."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stochastics")

import stochastics.gridded.cache as cache_mod
import stochastics.gridded.mirror.extract as extract_mod
from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask
from stochastics.domain.grow import barrier as barrier_mod
from stochastics.domain.grow import layout as layout_mod
from stochastics.domain.grow.build import Settings

from stochastics.study.sst_steps import grow_domain, search_grid
from stochastics.study.sst_steps.day_cube import COUNT_TO_IN

ROWS, COLUMNS, CELL = 14, 14, 4000.0
MEMBER = "m"
DAYS = 70
"""Days of the synthetic record from the cube's first day (1979-02-01), all in water year 1979."""


def write_grid(root: Path, *, fingerprint: str = "map-a", outside_from: int = 10) -> None:
    """Write a planned grid as ``search_grid.write_grid`` leaves it: geometry, placements and the record."""
    grid = Grid(0.0, 0.0, CELL, CELL, ROWS, COLUMNS, "EPSG:5070")
    cells = [grid.flat_index(5 + r, 5 + c) for r in range(2) for c in range(2)]
    mask = CellWeightMask(grid, cells, np.ones(len(cells)), len(cells) * grid.cell_area)
    outside = np.zeros((ROWS, COLUMNS))
    outside[:, outside_from:] = 1.0
    sampled = np.ones((ROWS, COLUMNS), dtype=bool)
    lay = layout_mod.layout(mask, outside, sampled)
    np.savez(root / "geometry.npz", sampled=sampled, **{f"{MEMBER}_cells": mask.cell_indices, f"{MEMBER}_weights": mask.weights,
                                                         f"{MEMBER}_area": np.array([mask.total_area]), f"{MEMBER}_outside": outside.astype(np.float32)})
    np.savez(root / f"placements_{MEMBER}.npz", row_shift=lay.row_shift, column_shift=lay.column_shift, spill=lay.spill, home=lay.home,
             lattice=search_grid.lattice_placements(lay))
    record = {"name": "g", "grid": {"origin_x": 0.0, "origin_y": 0.0, "rows": ROWS, "columns": COLUMNS, "cell": CELL, "lower_left_shg": [0, 0]},
              "map_fingerprint": fingerprint,
              "members": {MEMBER: {"barrier": "barrier.json", "buffer_km": 4.0, "buffer_scope": "local", "strip_km": 20.0, "lattice_km": 8.0}}}
    (root / "grid.json").write_text(json.dumps(record), "utf-8")



def plan_barrier(root: Path) -> None:
    """Record ``barrier.json``'s barrier in the grid's member, with its layer's digest, as ``search_grid.plan_grid`` does."""
    record = json.loads((root / "grid.json").read_text("utf-8"))
    record["members"][MEMBER]["barrier_spec"] = barrier_mod.identified(json.loads((root / "barrier.json").read_text("utf-8")))
    (root / "grid.json").write_text(json.dumps(record), "utf-8")

@pytest.fixture
def passes(monkeypatch):
    """Replace the AORC store, the extractor and the day-total pass; count the passes run."""
    calls = {"days": 0}
    totals = np.random.default_rng(11).integers(1, 500, size=(DAYS, ROWS, COLUMNS)).astype(np.uint16)

    class Extractor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def day_totals(extractor, first, days, day_path, flags_path, *, sampled, progress):
        calls["days"] += 1
        np.save(day_path, totals)
        return {"days": DAYS}

    monkeypatch.setattr(extract_mod, "read_sampling_map", lambda path: SimpleNamespace(band_count=72, source_index=np.zeros((ROWS, COLUMNS))))
    monkeypatch.setattr(extract_mod, "StormExtractor", Extractor)
    monkeypatch.setattr(cache_mod, "ChunkCache", lambda root: None)
    monkeypatch.setattr(search_grid, "day_totals", day_totals)
    return SimpleNamespace(calls=calls, totals=totals)


def built(tmp_path: Path, passes) -> Path:
    """Return a grid folder whose day totals and cubes are built."""
    write_grid(tmp_path)
    search_grid.build_cubes(tmp_path, "g", tmp_path / "cache", workers=1)
    return tmp_path


def test_the_lattice_is_the_one_the_build_reads_anchored_at_the_basin():
    # Arrange
    grid = Grid(0.0, 0.0, CELL, CELL, 9, 9, "EPSG:5070")
    lay = layout_mod.layout(CellWeightMask(grid, [grid.flat_index(4, 4)], [1.0], grid.cell_area), np.zeros((9, 9)))

    # Act
    sites = search_grid.lattice_placements(lay)

    # Assert: every second placement in both directions from the basin's own, as stochastics.domain.grow.layout.lattice at 8 km.
    dr, dc = lay.row_shift[sites] - lay.row_shift[lay.home], lay.column_shift[sites] - lay.column_shift[lay.home]
    assert lay.home in sites and (dr % 2 == 0).all() and (dc % 2 == 0).all()
    assert np.array_equal(sites, layout_mod.lattice(lay, layout_mod.lattice_step(Settings().lattice_km, lay.cell_km)))
    assert search_grid.LATTICE_KM == Settings().lattice_km and search_grid.LATTICE_CELLS * CELL / 1000.0 == search_grid.LATTICE_KM


def test_the_cubes_are_built_once_and_reused_while_their_identity_holds(tmp_path, passes):
    # Arrange
    root = built(tmp_path, passes)
    cube = root / f"cube_{MEMBER}.npy"
    written = cube.stat().st_mtime_ns

    # Act
    search_grid.build_cubes(root, "g", root / "cache", workers=1)

    # Assert: one day-total pass, the cube kept, every product's identity recorded, the cube on the lattice placements.
    stored = json.loads((root / search_grid.IDENTITY).read_text("utf-8"))
    record = json.loads((root / "grid.json").read_text("utf-8"))
    assert passes.calls["days"] == 1 and cube.stat().st_mtime_ns == written
    assert stored == search_grid.cube_identity(root, record)
    assert np.load(cube).shape == (DAYS, np.load(root / f"placements_{MEMBER}.npz")["lattice"].size)


def test_a_grid_replanned_into_the_folder_refuses_the_earlier_cubes(tmp_path, passes):
    # Arrange: the cubes of one plan, then another sampling map written into the same folder (a further strip).
    root = built(tmp_path, passes)
    write_grid(root, fingerprint="map-b")

    # Act / Assert: the earlier day totals no longer match, and nothing is paired with them.
    with pytest.raises(ValueError, match=r"day_counts\.npy was built from another sampling map or other placements"):
        search_grid.build_cubes(root, "g", root / "cache", workers=1)


def test_other_placements_refuse_the_earlier_cube(tmp_path, passes):
    # Arrange: the same map, but the member's placements change (a barrier moved), so the cube's columns are other placements.
    root = built(tmp_path, passes)
    write_grid(root, outside_from=8)
    stored = json.loads((root / search_grid.IDENTITY).read_text("utf-8"))

    # Act / Assert
    with pytest.raises(ValueError, match=rf"outside_{MEMBER}\.npy was built from another sampling map or other placements"):
        search_grid.build_cubes(root, "g", root / "cache", workers=1)
    assert stored["day_counts"] == search_grid.cube_identity(root, json.loads((root / "grid.json").read_text("utf-8")))["day_counts"]


def test_cubes_written_before_the_identity_check_are_refused_unless_adopted(tmp_path, passes):
    # Arrange
    root = built(tmp_path, passes)
    (root / search_grid.IDENTITY).unlink()

    # Act / Assert
    with pytest.raises(ValueError, match="written before the identity check.*adopt_unstamped=True"):
        search_grid.build_cubes(root, "g", root / "cache", workers=1)
    search_grid.build_cubes(root, "g", root / "cache", workers=1, adopt_unstamped=True)
    assert passes.calls["days"] == 1
    assert json.loads((root / search_grid.IDENTITY).read_text("utf-8")) == search_grid.cube_identity(root, json.loads((root / "grid.json").read_text("utf-8")))


def test_refined_placements_land_no_mask_cell_on_a_cell_without_data(tmp_path):
    # Arrange: the last three columns never wet.
    write_grid(tmp_path)
    record = json.loads((tmp_path / "grid.json").read_text("utf-8"))
    wet = np.ones((ROWS, COLUMNS), dtype=bool)
    wet[:, -3:] = False
    before = np.load(tmp_path / f"placements_{MEMBER}.npz")["row_shift"].size

    # Act
    search_grid.refine_placements(tmp_path, MEMBER, wet, record)

    # Assert
    z = np.load(tmp_path / f"placements_{MEMBER}.npz")
    cells = np.load(tmp_path / "geometry.npz")[f"{MEMBER}_cells"]
    rows, columns = np.divmod(cells, COLUMNS)
    assert record["members"][MEMBER]["placements_on_data"] == z["row_shift"].size < before
    for dr, dc in zip(z["row_shift"], z["column_shift"], strict=True):
        assert wet[rows + dr, columns + dc].all()
    assert record["members"][MEMBER]["lattice_on_data"] == z["lattice"].size


def test_load_layout_reads_the_written_placements(tmp_path):
    # Arrange
    write_grid(tmp_path)

    # Act
    layout, outside, record = grow_domain.load_layout(tmp_path, MEMBER)

    # Assert
    z = np.load(tmp_path / f"placements_{MEMBER}.npz")
    assert np.array_equal(layout.row_shift, z["row_shift"]) and layout.home == int(z["home"]) and layout.cell_km == 4.0
    assert outside.shape == (ROWS, COLUMNS) and record["map_fingerprint"] == "map-a"


def test_site_tables_name_layout_placements_and_rebuild_for_another_rate(tmp_path, passes, monkeypatch):
    # Arrange
    root = built(tmp_path, passes)
    built_count = {"n": 0}
    real = __import__("stochastics.domain.grow.exceedances", fromlist=["exceedance_tables"]).exceedance_tables

    def counted(*args, **kwargs):
        built_count["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr("stochastics.domain.grow.exceedances.exceedance_tables", counted)
    years = np.array([1979])

    # Act
    first = grow_domain.site_tables(root, MEMBER, rate=1.0, years=years)
    again = grow_domain.site_tables(root, MEMBER, rate=1.0, years=years)
    other = grow_domain.site_tables(root, MEMBER, rate=2.0, years=years)

    # Assert: the tables' placements are layout indices of lattice sites; the same inputs read the cache, another rate rebuilds.
    lattice = np.load(root / f"placements_{MEMBER}.npz")["lattice"]
    assert set(first.placement.tolist()) <= set(lattice.tolist()) and np.array_equal(first.placement, again.placement)
    assert np.array_equal(first.events, again.events, equal_nan=True) and other.rate == 2.0
    assert built_count["n"] == 2


def test_site_tables_written_before_the_identity_are_rebuilt(tmp_path, passes):
    # Arrange: a cache of another rate with no identity, as earlier builds wrote it.
    root = built(tmp_path, passes)
    stale = grow_domain.site_tables(root, MEMBER, rate=2.0, years=np.array([1979]))
    with np.load(root / f"pot_{MEMBER}.npz") as z:
        np.savez(root / f"pot_{MEMBER}.npz", **{key: z[key] for key in z.files if key != "identity"})

    # Act
    fresh = grow_domain.site_tables(root, MEMBER, rate=1.0, years=np.array([1979]))

    # Assert
    assert stale.rate == 2.0 and fresh.rate == 1.0


def test_storm_spill_is_the_share_of_each_storms_window_from_across_the_barrier(tmp_path, passes):
    # Arrange
    root = built(tmp_path, passes)
    sites = grow_domain.site_tables(root, MEMBER, rate=1.0, years=np.array([1979]))
    keep = np.ones(int(np.load(root / f"placements_{MEMBER}.npz")["row_shift"].size), dtype=bool)

    # Act
    spill = grow_domain.storm_spill(root, MEMBER, sites, keep)

    # Assert: the counts recomputed from the two cubes.
    lattice = np.load(root / f"placements_{MEMBER}.npz")["lattice"]
    cube, across = np.load(root / f"cube_{MEMBER}.npy"), np.load(root / f"outside_{MEMBER}.npy")
    column = {int(p): k for k, p in enumerate(lattice)}
    events = over = 0
    for i, placement in enumerate(sites.placement):
        start = sites.day[i][sites.day[i] >= 0]
        k = column[int(placement)]
        window = lambda a: a[start, k].astype(float) + a[start + 1, k] + a[start + 2, k]  # noqa: E731
        events += start.size
        over += int((window(across) / np.maximum(window(cube), 1e-9) > 0.5).sum())
    assert spill["events"] == events > 0 and spill["over_half"] == over > 0
    assert all(row["share"] > 0.5 for row in spill["worst"])
    assert np.abs(np.load(root / f"cube_{MEMBER}.npy")).max() <= passes.totals.max() * COUNT_TO_IN + 1e-6


def test_run_refuses_a_lattice_other_than_the_grids(tmp_path):
    # Arrange
    write_grid(tmp_path)

    # Act / Assert
    with pytest.raises(ValueError, match="16 km lattice, but the grid g holds tables on its 8 km lattice"):
        grow_domain.run(tmp_path, MEMBER, tmp_path / "basin.geojson", tmp_path / "barrier.json", tmp_path / "out", settings=Settings(lattice_km=16.0))


def _square(x: float, y: float, half: float) -> list:
    return [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half], [x - half, y - half]]


def test_run_records_the_buffer_it_computes_and_refuses_a_record_that_states_another(tmp_path):
    # Arrange: a basin and a barrier unit near (-96, 40), the record stating 6 km where the local buffer is one 4 km cell.
    pytest.importorskip("pyogrio")
    write_grid(tmp_path)
    feature = lambda ring, code: {"type": "Feature", "properties": {"code": code}, "geometry": {"type": "Polygon", "coordinates": [ring]}}  # noqa: E731
    (tmp_path / "basin.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature(_square(-96.0, 40.0, 0.05), "b")]}), "utf-8")
    (tmp_path / "units.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature(_square(-96.0, 40.0, 1.0), "u")]}), "utf-8")
    (tmp_path / "barrier.json").write_text(json.dumps({"layer": str(tmp_path / "units.geojson"), "field": "code", "codes": ["u"], "buffer_km": 6.0}), "utf-8")
    plan_barrier(tmp_path)

    # Act / Assert
    with pytest.raises(ValueError, match="barrier.json states a buffer of 6 km, but the local buffer the build computes is 4 km"):
        grow_domain.run(tmp_path, MEMBER, tmp_path / "basin.geojson", tmp_path / "barrier.json", tmp_path / "out")


def test_run_builds_a_domain_end_to_end_and_writes_its_record_region_and_map(tmp_path, monkeypatch):
    # Arrange: a 30 x 30 grid with a 6 x 6 basin, the barrier past column 22, and a homogeneous random record over the full span.
    pytest.importorskip("pyogrio")
    pytest.importorskip("matplotlib")
    from stochastics.study.sst_steps.day_cube import FIRST_DAY, LAST_DAY

    rows = columns = 30
    grid = Grid(0.0, 0.0, CELL, CELL, rows, columns, "EPSG:5070")
    cells = [grid.flat_index(12 + r, 8 + c) for r in range(6) for c in range(6)]
    mask = CellWeightMask(grid, cells, np.ones(len(cells)), len(cells) * grid.cell_area)
    outside = np.zeros((rows, columns))
    outside[:, 22:] = 1.0
    sampled = np.ones((rows, columns), dtype=bool)
    lay = layout_mod.layout(mask, outside, sampled)
    np.savez(tmp_path / "geometry.npz", sampled=sampled, **{f"{MEMBER}_cells": mask.cell_indices, f"{MEMBER}_weights": mask.weights,
                                                             f"{MEMBER}_area": np.array([mask.total_area]), f"{MEMBER}_outside": outside.astype(np.float32)})
    np.savez(tmp_path / f"placements_{MEMBER}.npz", row_shift=lay.row_shift, column_shift=lay.column_shift, spill=lay.spill, home=lay.home,
             lattice=search_grid.lattice_placements(lay))
    feature = lambda ring, code: {"type": "Feature", "properties": {"code": code}, "geometry": {"type": "Polygon", "coordinates": [ring]}}  # noqa: E731
    (tmp_path / "basin.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature(_square(-96.0, 40.0, 0.12), "b")]}), "utf-8")
    (tmp_path / "units.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature(_square(-96.0, 40.0, 1.0), "u")]}), "utf-8")
    spec = {"layer": str(tmp_path / "units.geojson"), "field": "code", "codes": ["u"]}
    (tmp_path / "barrier.json").write_text(json.dumps(spec), "utf-8")
    record = {"name": "g", "grid": {"origin_x": 0.0, "origin_y": 0.0, "rows": rows, "columns": columns, "cell": CELL, "lower_left_shg": [0, 0]},
              "map_fingerprint": "map-e2e", "members": {MEMBER: {"barrier": "barrier.json", "barrier_spec": barrier_mod.identified(spec), "buffer_km": 4.0,
                                                                 "buffer_scope": "local", "strip_km": 20.0, "lattice_km": 8.0}}}
    (tmp_path / "grid.json").write_text(json.dumps(record), "utf-8")
    days = int((np.datetime64(LAST_DAY, "D") - np.datetime64(FIRST_DAY, "D")).astype(int)) + 1
    totals = np.random.default_rng(5).gamma(0.3, 120.0, size=(days, rows, columns)).clip(0, 60000).astype(np.uint16)
    monkeypatch.setattr(extract_mod, "read_sampling_map", lambda path: SimpleNamespace(band_count=72, source_index=np.zeros((rows, columns))))
    monkeypatch.setattr(cache_mod, "ChunkCache", lambda root: None)
    monkeypatch.setattr(search_grid, "day_totals", lambda extractor, first, n, day_path, flags_path, *, sampled, progress:
                        np.save(day_path, totals) or {"days": n})

    class Extractor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(extract_mod, "StormExtractor", Extractor)
    search_grid.build_cubes(tmp_path, "g", tmp_path / "cache", workers=1)
    settings = Settings(sampling_resamples=2, homogeneity_sites=20, homogeneity_simulations=20, master_seed=3)

    # Act
    out = grow_domain.run(tmp_path, MEMBER, tmp_path / "basin.geojson", tmp_path / "barrier.json", tmp_path / "out", settings=settings)

    # Assert: the record keeps its format, the domain holds the basin, every sector says who set its edge, the barrier and its
    # scope are the ones planned, and the map and timing files are written.
    written = json.loads((tmp_path / "out" / f"domain_build_{MEMBER}.json").read_text("utf-8"))
    assert written == json.loads(json.dumps(out)) and written["format"] == "stochastics.domain-build"
    assert written["version"] == "2.0" and written["barrier"]["kind"] == "hard" and written["soft_barrier"] is None
    assert written["qualification"] == "unqualified" and written["experimental"] is True      # labelled as the study's step labels it
    assert written["barrier"]["units"] == [{"layer": spec["layer"], "field": "code", "codes": ["u"], "buffer_km": 4.0, "scope": "local"}]
    assert len(written["edges"]) == 8 and all(e["set_by"] for e in written["edges"])
    assert 7 <= written["homogeneity"]["sites"] <= 20 and written["homogeneity"]["discordancy_critical"] > 0
    assert written["membership"]["subsamples"] == 2 and written["spill"]["domain"]["max_share"] <= 0.1 + 1e-9
    # With no Atlas 14 file the level is read on the record's own mean annual maximum by cell, the grid's AORC-mean normal.
    assert written["normal_grid"]["grid"] == "aorc-mean" and written["normal_grid"]["basin_normal_in"] > 0
    assert written["similarity"]["level"] == "normal grid ratio" and "level" in written["similarity"]["parts"]
    assert written["grid"]["placements"] == lay.count
    assert (tmp_path / "out" / f"map_{MEMBER}.png").stat().st_size > 0 and (tmp_path / "out" / f"run_{MEMBER}.json").exists()


def test_run_refuses_a_grid_without_its_buffer_scope(tmp_path):
    # Arrange: a grid planned before the scope was recorded.
    write_grid(tmp_path)
    record = json.loads((tmp_path / "grid.json").read_text("utf-8"))
    del record["members"][MEMBER]["buffer_scope"]
    (tmp_path / "grid.json").write_text(json.dumps(record), "utf-8")
    (tmp_path / "barrier.json").write_text(json.dumps({"layer": "units.geojson", "field": "code", "codes": ["u"]}), "utf-8")
    (tmp_path / "basin.geojson").write_text("{}", "utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="records no buffer_scope"):
        grow_domain.run(tmp_path, MEMBER, tmp_path / "basin.geojson", tmp_path / "barrier.json", tmp_path / "out")
