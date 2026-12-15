"""The study options the rainfall path runs through the Stochastics resolvers: the built domains, the catalog on a grown domain's
placements, and the experimental opt-in passed through to the resolvers' gate."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.gridded.assemble import CatalogGrid, StormBlock
from stochastics.catalog.blob import BlobProvenance, write_blob
from stochastics.geometry.grid import Grid
from stochastics.geometry.placements import ValidPlacementRegion
from stochastics.recipe.study import DomainResult
from test_study_sst_options import write_file
from test_study_sst_steps import COLUMNS, ROWS

from stochastics.study.setup import BasinSetup
from stochastics.study.sst import SstRecipe, rainfall_refusals, refused_options
from stochastics.study.sst_steps import STEPS, geometry, measure
from stochastics.study.sst_steps import domain as domain_step
from stochastics.study.sst_study import DomainSource, SstStudy

CELL = 4000.0
BASIN_ROWS, BASIN_COLUMNS = (10, 16), (14, 22)
"""The basin's cells on the catalog grid (rows 10-15, columns 14-21)."""

NO_DATA_COLUMN = 0
"""The catalog column without data."""


def write_catalog(path) -> None:
    """Two storms on the 4 km grid of ``test_study_sst_steps``, with no data in column ``NO_DATA_COLUMN``."""
    grid = CatalogGrid(0.0, 0.0, CELL, CELL, rows=ROWS, columns=COLUMNS, crs_token="EPSG:5070")
    storms = [StormBlock(datetime(1980 + j, 6, 1), np.full((72, ROWS, COLUMNS), 0.01 * (j + 1), dtype=np.float32), footprint_row=0,  # noqa: DTZ001
                         footprint_column=0, source_row=12, source_column=18, source_basin_average_depth=0.72 * (j + 1), exposure_years=45.0)
              for j in range(2)]
    valid = np.ones((ROWS, COLUMNS))
    valid[:, NO_DATA_COLUMN] = 0.0
    write_blob(path, grid, storms, 45.0, provenance=BlobProvenance(selection="a test fixture"), data_valid=valid)

BARRIER = {"layer": "eco.shp", "field": "F", "codes": ["1"], "kind": "hard"}

PLANNED = BARRIER | {"layer_sha256": "eco-digest"}
"""The barrier as a grid plan records it, with its layer's digest (the tests stand ``layer_sha256`` in for the layer)."""
"""The test barrier: one unit of a layer beside the study file."""

GROW = {"method": "grow", "experimental": True, "grow": {"rate": 10.0, "homogeneity_simulations": 20, "lattice_km": 8.0, "barriers": [BARRIER]}}


def _barrier_fields(layout, outside, specs, basin, scope):
    """Stand in for ``grow_domain.barrier_fields``: the layout as it is, no soft spill, and the hard entry of the first barrier."""
    units = [{"layer": spec["layer"], "field": spec["field"], "codes": spec["codes"], "buffer_km": 4.0, "scope": scope} for spec in specs]
    return layout, None, {"kind": "hard", "units": units, "geometry": "buffered"}, None


SLAM = {"method": "slam", "slam": {"target_area_ratio": 2.0}}
GROW_SOURCE = {"grow_grid": "grid", "grow_member": "basin"}


@pytest.mark.parametrize("domain", [{"method": "user"}, SLAM, GROW], ids=["user", "slam", "grow"])
@pytest.mark.parametrize("extra", [{}, {"arrivals": {"rate": "counted"}}, {"storm_law": "exposure", "normal_grid": "none"}],
                         ids=["defaults", "counted", "exposure"])
def test_rainfall_refusals_empty_for_wired_options(domain, extra):
    # Arrange
    recipe = SstRecipe.from_dict({"domain": domain} | extra)

    # Act / Assert: the built domains are wired (the domain step), so nothing of these recipes is refused.
    assert rainfall_refusals(recipe) == [] and refused_options(recipe) == {}


def test_the_refusals_left_name_only_consumers_the_rainfall_path_lacks():
    # Arrange
    recipe = SstRecipe.from_dict({"domain": GROW, "arrivals": {"process": "binomial"}, "parent": {"kind": "regional"},
                                  "uncertainty": {"method": "bootstrap"}})

    # Act
    refused = refused_options(recipe)

    # Assert: the domain, the count law, the parent and the catalog limits under the count law all run (each replicate refits the law);
    # only a synthetic-year layout is refused, and the report's remark and the study's refusal read the same table.
    assert refused == {} and rainfall_refusals(recipe) == []
    layout = SstRecipe.from_dict({"arrivals": {"process": "block"}, "uncertainty": {"method": "bootstrap"}})
    assert sorted(refused_options(layout)) == ["arrivals.process"]
    assert rainfall_refusals(layout) == list(refused_options(layout).values())


@pytest.mark.parametrize(("method", "source", "message"), [
    (GROW, None, "domain_source"),
    (SLAM, {"grow_grid": "grid"}, "slam_archive"),
    (GROW, {"grow_grid": "grid"}, "lacks grow_member"),
])
def test_a_built_domain_needs_its_source_in_the_study(tmp_path, method, source, message):
    keys = {"recipe": {"domain": method}}
    if source is not None:
        keys["domain_source"] = source
    with pytest.raises(ValueError, match=message):
        SstStudy.from_file(write_file(tmp_path, **keys))


def test_a_built_domain_reads_its_polygon_from_the_domain_step(tmp_path):
    # Act: the study file names no domain polygon; the domain step writes it.
    path = write_file(tmp_path, recipe={"domain": GROW}, domain_source=GROW_SOURCE)
    document = json.loads(path.read_text("utf-8"))
    del document["domain"]
    path.write_text(json.dumps(document), "utf-8")
    study = SstStudy.from_file(path)

    # Assert
    assert study.domain == domain_step.outline_path(study)
    assert study.domain_source.grow_grid == (tmp_path / "grid").resolve()
    with pytest.raises(ValueError, match="built, not supplied"):
        SstStudy.from_file(write_file(tmp_path, recipe={"domain": GROW}, domain_source=GROW_SOURCE))
    with pytest.raises(ValueError, match="domain_source"):
        SstStudy.from_file(write_file(tmp_path, domain_source=GROW_SOURCE))


def test_the_domain_step_runs_before_the_geometry_and_is_skipped_for_a_user_polygon(tmp_path):
    names = [step.name for step in STEPS]
    assert names.index("domain") == names.index("geometry") - 1
    step = STEPS[names.index("domain")]
    assert "polygon" in step.skip(SstStudy.from_file(write_file(tmp_path)))


def _lonlat_box(path, x0, y0, x1, y1):
    """Write a GeoJSON box given in EPSG:5070 metres, in longitude and latitude."""
    from pyproj import Transformer

    to_degrees = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    xs, ys = to_degrees.transform([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0])
    ring = [[float(x), float(y)] for x, y in zip(xs, ys, strict=True)]
    path.write_text(json.dumps({"type": "Polygon", "coordinates": [ring]}), "utf-8")


def _grown(study, offsets, *, cell=CELL, origin=(-8000.0, -8000.0)):
    """A grown domain whose placements move the basin by the given (row, column) cell offsets, on a search grid of its own."""
    import shapely

    grid = Grid(origin[0], origin[1], cell, cell, 60, 80, "EPSG:5070")
    scale = CELL / cell
    anchor = (round((BASIN_ROWS[0] * CELL - origin[1]) / cell), round((BASIN_COLUMNS[0] * CELL - origin[0]) / cell))
    flat = sorted((anchor[0] + round(r * scale)) * grid.columns + anchor[1] + round(c * scale) for r, c in offsets)
    region = ValidPlacementRegion(grid, np.array(flat, dtype=np.int64), anchor[0], anchor[1], 0.0)
    polygon = shapely.box(0.0, 0.0, COLUMNS * CELL, ROWS * CELL)
    record = {"format": "stochastics.domain-build", "version": "1.0", "method": "grow", "qualification": "unqualified"}
    return DomainResult("grow", polygon, region, record, qualification="unqualified", regional=(0.2, 0.1, 0.12))


@pytest.fixture
def grown_study(tmp_path):
    catalog = tmp_path / "study.catalog"
    write_catalog(catalog)
    _lonlat_box(tmp_path / "basin.geojson", BASIN_COLUMNS[0] * CELL, BASIN_ROWS[0] * CELL, BASIN_COLUMNS[1] * CELL, BASIN_ROWS[1] * CELL)
    recipe = SstRecipe.from_dict({"domain": GROW})
    source = DomainSource(grow_grid=tmp_path / "grid", grow_member="basin", barrier_layer=tmp_path / "eco.shp")
    study = SstStudy("grown", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45, cell_km=4.0), tmp_path / "basin.geojson",
                     tmp_path / "data" / "domain" / "domain.geojson", tmp_path / "data", tmp_path / "out", catalog=catalog, recipe=recipe,
                     domain_source=source)
    return study


def test_grow_catalog_on_valid_region(grown_study, monkeypatch):
    # Arrange: a grown domain of every other shift inside +-3 cells, two shifts that would carry the basin off the catalog grid
    # and one that would put it on the column without data.
    off = {(-12, 0), (0, 25), (0, -14)}
    offsets = [(r, c) for r in range(-3, 4) for c in range(-3, 4) if (r + c) % 2 == 0] + sorted(off)
    result = _grown(grown_study, offsets)
    monkeypatch.setattr(domain_step, "resolve", lambda study: result)

    # Act: the domain step, then the geometry step on the catalog grid, then the measure's placements.
    domain_step.run(grown_study, None)
    geometry.run(grown_study, None)
    grid = Grid(0.0, 0.0, CELL, CELL, ROWS, COLUMNS, "EPSG:5070")
    _, _, rows, columns = measure.geometry(grown_study, grid)

    # Assert: every placement the catalog is built on is a placement of the region, and every region placement that keeps the
    # basin on the catalog's data is one.
    region = result.valid_placement_region
    allowed = {region.offset_of(int(p)) for p in region.placement_indices}
    found = set(zip(rows.tolist(), columns.tolist(), strict=True))
    assert found <= allowed
    assert found == allowed - off
    saved = np.load(grown_study.geometry)
    assert int(saved["placements_dropped"][0]) == 3
    assert domain_step.outline_path(grown_study).exists()
    from stochastics.recipe.watershed import WatershedRecord, watershed_record

    assert WatershedRecord.from_arrays(saved) == watershed_record(grown_study.watershed)  # the study's watershed file


def test_a_region_on_a_finer_grid_maps_to_catalog_cells_and_a_misaligned_one_is_refused(grown_study):
    # Arrange
    from stochastics.geometry.mask import CellWeightMask

    grid = Grid(0.0, 0.0, CELL, CELL, ROWS, COLUMNS, "EPSG:5070")
    cells = np.array([r * COLUMNS + c for r in range(*BASIN_ROWS) for c in range(*BASIN_COLUMNS)])
    watershed = CellWeightMask(grid, cells, np.ones(cells.size), cells.size * CELL * CELL)
    valid = np.ones((ROWS, COLUMNS), dtype=bool)
    fine = _grown(grown_study, [(0, 0), (1, -2), (-2, 3)], cell=2000.0).valid_placement_region

    # Act
    rows, columns, dropped = domain_step.catalog_placements(fine, watershed, valid)

    # Assert
    assert sorted(zip(rows.tolist(), columns.tolist(), strict=True)) == [(-2, 3), (0, 0), (1, -2)] and dropped == 0
    odd = ValidPlacementRegion(Grid(0.0, 0.0, 3000.0, 3000.0, 60, 80, "EPSG:5070"), np.array([5, 6]), 0, 5, 0.0)
    with pytest.raises(ValueError, match="whole number of catalog cells"):
        domain_step.catalog_placements(odd, watershed, valid)
    other = ValidPlacementRegion(Grid(0.0, 0.0, CELL, CELL, 60, 80, "EPSG:32614"), np.array([5]), 0, 5, 0.0)
    with pytest.raises(ValueError, match="EPSG:32614"):
        domain_step.catalog_placements(other, watershed, valid)


def test_experimental_uncertainty_requires_flag(tmp_path):
    # The Stochastics gate refuses the circular jackknife without the opt-in; the study passes the settings through to it.
    with pytest.raises(ValueError, match="experimental"):
        SstStudy.from_file(write_file(tmp_path, recipe={"uncertainty": {"method": "jackknife"}}))

    # With the opt-in the gate passes, and the study keeps the resolver's result, which the run records; under a count law other than
    # Poisson the limits load too (each deletion reads the law).
    study = SstStudy.from_file(write_file(tmp_path, recipe={"storm_sampling": {"law": "non-seasonal"}, "uncertainty": {"method": "jackknife", "experimental": True}}))
    assert study.uncertainty.record == {"method": "jackknife", "experimental": True, "qualification": "unqualified-rainfall-jackknife"}
    lawful = SstStudy.from_file(write_file(tmp_path, recipe={"uncertainty": {"method": "jackknife", "experimental": True},
                                                             "arrivals": {"process": "empirical"}}))
    assert lawful.uncertainty.method == "jackknife"


def test_a_slam_domain_is_rasterized_as_a_user_polygon_is(grown_study, monkeypatch, tmp_path):
    # Arrange: a SLAM outline over the whole catalog grid, in longitude and latitude.
    import shapely
    from pyproj import Transformer

    study = replace(grown_study, recipe=SstRecipe.from_dict({"domain": SLAM}), domain_source=DomainSource(slam_archive=tmp_path))
    to_degrees = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    corners = [to_degrees.transform(x, y) for x, y in ((0, 0), (COLUMNS * CELL, 0), (COLUMNS * CELL, ROWS * CELL), (0, ROWS * CELL))]
    record = {"format": "stochastics.domain-build", "version": "1.0", "method": "slam"}
    monkeypatch.setattr(domain_step, "resolve", lambda s: DomainResult("slam", shapely.Polygon(corners), None, record))

    # Act
    domain_step.run(study, None)
    geometry.run(study, None)
    _, _, rows, columns = measure.geometry(study, Grid(0.0, 0.0, CELL, CELL, ROWS, COLUMNS, "EPSG:5070"))

    # Assert: no placements of its own; the measure reads the valid placements in the rasterized outline, off the no-data column.
    assert "placement_rows" not in np.load(study.geometry) and not domain_step.region_path(study).exists()
    assert rows.size > 0 and int(columns.min()) + BASIN_COLUMNS[0] > NO_DATA_COLUMN
    assert json.loads(domain_step.record_path(study).read_text("utf-8"))["method"] == "slam"


@pytest.mark.parametrize("process", ["block", "whole"])
def test_a_year_layout_is_refused_for_its_own_reason(process):
    # Act
    text = refused_options(SstRecipe.from_dict({"arrivals": {"process": process}}))["arrivals.process"]

    # Assert: a layout of events into record water years, which the exact curves (no synthetic years) cannot honour; not a count law.
    assert f"arrivals.process {process}: a synthetic-year layout, not a count law" in text
    assert "lay no synthetic years" in text and ("lay_block_years" in text and "lay_whole_years" in text)
    assert "no table of it reads a count law" not in text
    assert "Poisson" in text if process == "block" else "unthinned" in text


def test_the_domain_step_reads_the_members_cube_placements_and_barrier_layer(grown_study, tmp_path):
    # Arrange
    from stochastics.study import sst_steps

    grid = tmp_path / "grid"
    grid.mkdir()
    layer = tmp_path / "eco.shp"
    for path in (grid / "grid.json", grid / "geometry.npz", grid / "placements_basin.npz", grid / "cube_basin.npy", grid / "day_counts.npy",
                 grid / "wet.npy", layer, *(layer.with_suffix(s) for s in (".dbf", ".shx", ".prj", ".cpg"))):
        path.write_bytes(b"x")

    # Act
    reads = {Path(path).name for path in sst_steps._domain_reads(grown_study)}
    settings = sst_steps._domain_settings(grown_study)

    # Assert: the barrier layer is the one domain.grow.barriers names, with every companion file its digest covers, and the
    # day totals the record's normal grid is read from; the step's choices carry the normal grid and the duration it is read at.
    assert {"grid.json", "geometry.npz", "placements_basin.npz", "cube_basin.npy", "eco.shp", "eco.dbf", "eco.shx", "eco.prj",
            "eco.cpg", "day_counts.npy", "wet.npy"} <= reads
    assert settings["normal_grid"] == grown_study.recipe.normal_grid.to_dict()
    assert settings["duration_hours"] == grown_study.recipe.critical_duration_hours


def test_a_built_domain_without_its_data_folder_names_only_the_missing_folder(tmp_path):
    # Arrange: a built domain's outline lives under data_dir, so the study names neither.
    path = write_file(tmp_path, recipe={"domain": GROW}, domain_source=GROW_SOURCE)
    document = json.loads(path.read_text("utf-8"))
    del document["domain"], document["data_dir"]
    path.write_text(json.dumps(document), "utf-8")

    # Act / Assert: the error names data_dir, never the domain the step would have built.
    with pytest.raises(ValueError, match=r"Missing study keys: \['data_dir'\]"):
        SstStudy.from_file(path)


def test_the_grow_source_reads_its_years_from_the_tables(grown_study, monkeypatch):
    # Arrange: tables built on 1990-2000, not the record's default years.
    import types

    from stochastics.domain.grow import barrier as barrier_mod

    from stochastics.study.sst_steps import grow_domain

    layout = types.SimpleNamespace(grid=types.SimpleNamespace(cell_width=CELL))
    sites = types.SimpleNamespace(years=np.arange(1990, 2001))
    planned = {"buffer_scope": "local", "barrier_spec": PLANNED}
    monkeypatch.setattr(barrier_mod, "layer_sha256", lambda path: "eco-digest")
    monkeypatch.setattr(grow_domain, "load_layout", lambda grid_dir, member: (layout, None, {"name": "g", "members": {member: planned}}))
    monkeypatch.setattr(grow_domain, "site_tables", lambda grid_dir, member, rate: sites)
    monkeypatch.setattr(grow_domain, "_outline", lambda watershed: "basin")
    monkeypatch.setattr(barrier_mod, "layer_sha256", lambda path: "eco-digest")
    monkeypatch.setattr(grow_domain, "barrier_fields", _barrier_fields)
    normal = {}
    monkeypatch.setattr(grow_domain, "normal_ratio", lambda grid_dir, layout, **kwargs: normal.update(kwargs) or ("ratio", {"grid": "aorc-mean"}))
    captured = {}
    import stochastics.recipe.study as study_mod

    monkeypatch.setattr(study_mod, "GrowSource", lambda *args, **kwargs: captured.update(kwargs) or kwargs)

    # Act
    domain_step._grow_source(grown_study)

    # Assert
    assert captured["years"] == [1990, 2000]
    assert captured["series"] == grow_domain.SERIES
    # The level is read on the study's own normal grid, at its duration, over the tables' years.
    assert captured["ratio"] == "ratio" and captured["normal_grid"] == {"grid": "aorc-mean"}
    assert normal["source"] == grown_study.recipe.normal_grid.source and normal["hours"] == grown_study.recipe.critical_duration_hours
    assert normal["years"].tolist() == list(range(1990, 2001)) and normal["atlas14"] == grown_study.atlas14


def test_the_domain_step_keeps_the_sites_annual_maxima_the_regional_parent_reads(grown_study, monkeypatch):
    from stochastics.study.sst_steps import parent

    # Arrange: a grown domain with its regional ratios and its sites' annual maxima, NaN where a year holds no positive maximum.
    result = _grown(grown_study, [(0, 0), (1, 1)])
    sites = np.array([[2.5, np.nan, 3.25], [1.0, 4.0, 2.0]])
    monkeypatch.setattr(domain_step, "resolve", lambda study: replace(result, site_maxima=sites))

    # Act
    domain_step.run(grown_study, None)
    grown = parent._grown_domain(grown_study)

    # Assert: the parent step reads back the sites bit for bit (NaN kept) beside the regional ratios.
    assert np.array_equal(grown.site_maxima, sites, equal_nan=True) and grown.regional == (0.2, 0.1, 0.12)


def test_a_region_without_its_sites_reads_back_none(grown_study, monkeypatch):
    from stochastics.study.sst_steps import parent

    # Arrange: a grown domain the builder returned without site maxima.
    result = _grown(grown_study, [(0, 0)])
    monkeypatch.setattr(domain_step, "resolve", lambda study: result)

    # Act
    domain_step.run(grown_study, None)

    # Assert
    assert parent._grown_domain(grown_study).site_maxima is None


def test_a_study_names_its_barrier_in_the_options_not_in_a_barrier_file(tmp_path):
    # Arrange: the retired domain_source key, and a grown domain without domain.grow.barriers.
    with_file = write_file(tmp_path, recipe={"domain": GROW}, domain_source=GROW_SOURCE | {"grow_barrier": "barrier.json"})
    unnamed = {"method": "grow", "experimental": True, "grow": {"rate": 10.0, "homogeneity_simulations": 20, "lattice_km": 8.0}}

    # Act / Assert
    with pytest.raises(ValueError, match=r"grow_barrier.*domain\.grow\.barriers"):
        SstStudy.from_file(with_file)
    with pytest.raises(ValueError, match=r"domain\.grow\.barriers"):
        SstStudy.from_file(write_file(tmp_path, recipe={"domain": unnamed}, domain_source=GROW_SOURCE))


def test_a_relative_barrier_layer_is_found_beside_the_study_file(tmp_path):
    # Arrange
    path = write_file(tmp_path, recipe={"domain": GROW}, domain_source=GROW_SOURCE)
    document = json.loads(path.read_text("utf-8"))
    del document["domain"]
    path.write_text(json.dumps(document), "utf-8")

    # Act
    study = SstStudy.from_file(path)

    # Assert: the recipe keeps the layer as written (its digest is the same on every machine); the study resolves it.
    assert study.recipe.domain.grow.barrier.layer == "eco.shp"
    spec = {"layer": str((tmp_path / "eco.shp").resolve()), "field": "F", "codes": ["1"], "union_basin": False, "kind": "hard"}
    assert study.grow_barrier_spec() == spec and study.grow_barrier_specs() == [spec]
    assert study.domain_source.barrier_layers == ((tmp_path / "eco.shp").resolve(),)


def _grid_source(grown_study, monkeypatch, planned):
    """Run the GROW source of the domain step on a grid whose member record is ``planned``."""
    import types

    from stochastics.domain.grow import barrier as barrier_mod

    from stochastics.study.sst_steps import grow_domain

    layout = types.SimpleNamespace(grid=types.SimpleNamespace(cell_width=CELL))
    monkeypatch.setattr(grow_domain, "load_layout", lambda grid_dir, member: (layout, None, {"name": "g", "members": {member: planned}}))
    monkeypatch.setattr(grow_domain, "site_tables", lambda grid_dir, member, rate: types.SimpleNamespace(years=np.arange(1990, 2001)))
    monkeypatch.setattr(grow_domain, "_outline", lambda watershed: "basin")
    monkeypatch.setattr(barrier_mod, "layer_sha256", lambda path: "eco-digest")
    monkeypatch.setattr(grow_domain, "barrier_fields", _barrier_fields)
    monkeypatch.setattr(grow_domain, "normal_ratio", lambda grid_dir, layout, **kwargs: (None, {"grid": "none"}))
    import stochastics.recipe.study as study_mod

    monkeypatch.setattr(study_mod, "GrowSource", lambda *args, **kwargs: kwargs)
    return domain_step._grow_source(grown_study)


def test_a_grid_without_its_buffer_scope_is_refused(grown_study, monkeypatch):
    # Act / Assert: a grid planned before the scope was recorded cannot say which buffer its strip was sampled against.
    with pytest.raises(ValueError, match=r"buffer_scope.*re-plan"):
        _grid_source(grown_study, monkeypatch, {"barrier_spec": BARRIER})


def test_a_grid_planned_on_another_barrier_is_refused_naming_what_differs(grown_study, monkeypatch):
    # Arrange
    planned = {"buffer_scope": "local", "barrier_spec": PLANNED | {"codes": ["1", "2"]}}

    # Act / Assert
    with pytest.raises(ValueError, match=r"codes"):
        _grid_source(grown_study, monkeypatch, planned)


def test_the_grid_source_carries_the_options_barrier_and_the_local_scope(grown_study, monkeypatch):
    # Act
    source, _ = _grid_source(grown_study, monkeypatch, {"buffer_scope": "local", "barrier_spec": PLANNED})

    # Assert
    unit = source["barrier"]["units"][0]
    assert source["barrier"]["kind"] == "hard" and unit["codes"] == ["1"] and unit["scope"] == "local" and unit["buffer_km"] == 4.0
    assert source["soft_barrier"] is None and source["soft_spill"] is None


REGION_FIELDS = {
    "format": "U", "version": "U", "origin": "f", "cell": "f", "shape": "i", "crs": "U", "placement_indices": "i",
    "anchor": "i", "coverage_tolerance": "f", "qualification": "U", "regional": "f", "site_maxima": "f",
    "weights": "f", "usable": "b", "site_count": "i",
}
"""The frozen ``stochastics.grow-region`` 1.0 fields and their numpy kinds: what the parametric storm-transposition parent reads."""


def test_the_region_file_keeps_its_frozen_contract(grown_study, monkeypatch):
    # Arrange: three sites, the last with too few positive maxima to fit.
    from stochastics.domain.grow import homogeneity

    result = _grown(grown_study, [(0, 0), (1, 1)])
    sites = np.array([[2.5, np.nan, 3.25, 1.5], [1.0, 4.0, 2.0, 3.0], [np.nan, np.nan, np.nan, 2.0]])
    monkeypatch.setattr(domain_step, "resolve", lambda study: replace(result, site_maxima=sites))

    # Act
    domain_step.run(grown_study, None)

    # Assert: exactly the frozen fields, of their kinds; the weights are each usable site's record length (Hosking and Wallis eq. 4.3).
    ratios = homogeneity.site_ratios(sites)
    with np.load(domain_step.region_path(grown_study)) as data:
        assert sorted(data.files) == sorted(REGION_FIELDS)
        for name, kind in REGION_FIELDS.items():
            assert data[name].dtype.kind == kind, (name, data[name].dtype)
        assert str(data["format"]) == domain_step.REGION_FORMAT == "stochastics.grow-region" and str(data["version"]) == "1.0"
        assert np.array_equal(data["usable"], ratios.usable) and int(data["site_count"]) == int(ratios.usable.sum())
        assert np.array_equal(data["weights"], np.where(ratios.usable, ratios.n, 0).astype(np.float64))
        assert tuple(data["regional"]) == (0.2, 0.1, 0.12) and str(data["qualification"]) == result.qualification


def test_a_region_file_of_another_major_version_is_refused(grown_study, monkeypatch):
    from stochastics.study.sst_steps import parent

    # Arrange
    result = _grown(grown_study, [(0, 0)])
    monkeypatch.setattr(domain_step, "resolve", lambda study: result)
    domain_step.run(grown_study, None)
    path = domain_step.region_path(grown_study)
    with np.load(path) as data:
        fields = {name: data[name] for name in data.files}
    np.savez(path, **(fields | {"version": np.array("2.0")}))

    # Act / Assert
    with pytest.raises(ValueError, match=r"stochastics\.grow-region 2\.0"):
        parent._grown_domain(grown_study)



def test_a_grid_recorded_with_its_barriers_full_paths_still_reads(grown_study, monkeypatch):
    # Arrange: a member record written before the barrier was recorded by name, its layer and file as absolute paths
    planned = {"buffer_scope": "local", "barrier": "/old/volume/grid/barrier.json",
               "barrier_spec": PLANNED | {"layer": "/old/volume/wbd/eco.shp"}}

    # Act
    source, _ = _grid_source(grown_study, monkeypatch, planned)

    # Assert: the barrier is identified by its digest, so the paths are not read
    assert source["barrier"]["units"][0]["codes"] == ["1"]
