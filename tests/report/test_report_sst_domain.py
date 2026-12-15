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
from stochastics.study.setup import BasinSetup
from stochastics.study.sst import SstRecipe
from stochastics.study.sst_steps import domain as domain_step
from stochastics.study.sst_steps import geometry
from stochastics.study.sst_study import DomainSource, SstStudy

from stochastics.study.report import nonparametric_sst as B
from stochastics.study.sst_steps import report

from test_report_nonparametric_sst import (
    _row,
    _setup_box,
    write_basin,
    write_grow_build,
)
from test_report_sst_steps import COLUMNS, ROWS

CELL = 4000.0
BASIN_ROWS, BASIN_COLUMNS = (10, 16), (14, 22)
"""The basin's cells on the catalog grid (rows 10-15, columns 14-21)."""

NO_DATA_COLUMN = 0
"""The catalog column without data."""


def write_catalog(path) -> None:
    """Two storms on the 4 km grid of ``test_recipes_sst_steps``, with no data in column ``NO_DATA_COLUMN``."""
    grid = CatalogGrid(0.0, 0.0, CELL, CELL, rows=ROWS, columns=COLUMNS, crs_token="EPSG:5070")
    storms = [StormBlock(datetime(1980 + j, 6, 1), np.full((72, ROWS, COLUMNS), 0.01 * (j + 1), dtype=np.float32), footprint_row=0,  # noqa: DTZ001
                         footprint_column=0, source_row=12, source_column=18, source_basin_average_depth=0.72 * (j + 1), exposure_years=45.0)
              for j in range(2)]
    valid = np.ones((ROWS, COLUMNS))
    valid[:, NO_DATA_COLUMN] = 0.0
    write_blob(path, grid, storms, 45.0, provenance=BlobProvenance(selection="a test fixture"), data_valid=valid)

BARRIER = {"layer": "eco.shp", "field": "F", "codes": ["1"], "kind": "hard"}
"""The test barrier: one unit of a layer beside the study file."""

GROW = {"method": "grow", "experimental": True, "grow": {"rate": 10.0, "homogeneity_simulations": 20, "lattice_km": 8.0, "barriers": [BARRIER]}}
SLAM = {"method": "slam", "slam": {"target_area_ratio": 2.0}}
GROW_SOURCE = {"grow_grid": "grid", "grow_member": "basin"}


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


def test_the_report_marks_as_not_run_exactly_what_the_study_refuses():
    # Arrange
    recipe = SstRecipe.from_dict({"domain": GROW, "arrivals": {"process": "block"}, "uncertainty": {"method": "bootstrap"}})

    class Data:
        pass

    data = Data()
    data.recipe = recipe

    # Act / Assert: the layout is refused and marked; the limits under it are not (they run under every count law).
    assert B._refused_note(data, "arrivals.process").startswith("not run")
    assert B._refused_note(data, "uncertainty.method") == B._refused_note(data, "domain.method") == ""


def test_the_page_reads_the_built_domain_record_and_its_dropped_placements(grown_study, monkeypatch, tmp_path):
    # Arrange: a page's tables, and a grown domain whose record is a full rebuilt GROW record that drops three placements.
    root = write_basin(tmp_path / "page")
    record = json.loads(write_grow_build(root).joinpath("sst", "rainfall", "domain_build.json").read_text("utf-8"))
    (root / "sst" / "rainfall" / "domain_build.json").unlink()
    record |= {"qualification": "unqualified"}
    off = {(-12, 0), (0, 25), (0, -14)}
    result = _grown(grown_study, [(0, 0), (1, 1), *sorted(off)])
    result = DomainResult("grow", result.polygon, result.valid_placement_region, record, qualification="unqualified")
    monkeypatch.setattr(domain_step, "resolve", lambda study: result)
    study = replace(grown_study, out_dir=root / "sst", setup=BasinSetup.from_file(root / "basin_setup.json"))
    domain_step.run(study, None)
    geometry.run(study, None)

    # Act
    report.run(study, None)
    page = (study.out_dir / "report.html").read_text("utf-8")
    inputs = json.loads((study.out_dir / "run_inputs.json").read_text("utf-8"))

    # Assert: the record reached the tables folder the page reads, so the transposition-domain section is drawn, and the domain
    # row takes its qualification from the record and names the placements dropped.
    assert json.loads((study.tables / "domain_build.json").read_text("utf-8")) == record
    assert inputs["domain_build"] == {"method": "grow", "qualification": "unqualified", "placements_dropped": 3}
    assert 'id="transposition-domain"' in page and "The domain holds 3,456 placements" in page
    row = _row(_setup_box(page), "Domain polygon")
    assert "built by the domain step (GROW, unqualified); 3 of its placements dropped off the catalog&#x27;s data" in row \
        or "built by the domain step (GROW, unqualified); 3 of its placements dropped off the catalog's data" in row


def test_the_domain_label_follows_the_record_not_a_fixed_word():
    # Arrange
    recipe = SstRecipe.from_dict({"domain": GROW})

    class Data:
        pass

    data = Data()
    data.recipe, data.domain_build = recipe, {}
    data.inputs = {"watershed": "basin.geojson", "domain": "domain.geojson", "domain_build": {"method": "grow", "qualification": "qualified 2027",
                                                                                             "placements_dropped": 0}}

    # Act
    rows = dict(B._basin_inputs(data))

    # Assert
    assert "(GROW, qualified 2027)" in rows["Domain polygon"] and "dropped" not in rows["Domain polygon"]


def test_a_user_rerun_after_a_built_domain_removes_the_copied_record_and_keeps_anyone_elses(grown_study, monkeypatch, tmp_path):
    # Arrange: a grown run's page, then the same study rerun with its own polygon.
    root = write_basin(tmp_path / "page")
    record = json.loads(write_grow_build(root).joinpath("sst", "rainfall", "domain_build.json").read_text("utf-8"))
    (root / "sst" / "rainfall" / "domain_build.json").unlink()
    result = _grown(grown_study, [(0, 0), (1, 1)])
    monkeypatch.setattr(domain_step, "resolve", lambda study: DomainResult("grow", result.polygon, result.valid_placement_region, record,
                                                                             qualification="unqualified"))
    grown = replace(grown_study, out_dir=root / "sst", setup=BasinSetup.from_file(root / "basin_setup.json"))
    domain_step.run(grown, None)
    geometry.run(grown, None)
    report.run(grown, None)
    assert 'id="transposition-domain"' in (grown.out_dir / "report.html").read_text("utf-8")
    user = replace(grown, recipe=SstRecipe(), domain_source=None, domain=grown.built_domain)

    # Act
    report.run(user, None)

    # Assert: the copy and its mark are gone, so the page draws no transposition section for the user polygon.
    assert not (user.tables / "domain_build.json").exists() and not (user.tables / report.COPIED_MARK).exists()
    assert 'id="transposition-domain"' not in (user.out_dir / "report.html").read_text("utf-8")

    # A record another program put in the tables folder (no mark) stays.
    (user.tables / "domain_build.json").write_text(json.dumps(record), "utf-8")
    report.run(user, None)
    assert (user.tables / "domain_build.json").exists() and 'id="transposition-domain"' in (user.out_dir / "report.html").read_text("utf-8")


def test_a_copy_cut_short_is_still_marked_so_a_user_rerun_removes_it(grown_study, monkeypatch, tmp_path):
    # Arrange: a grown run whose record copy fails part way.
    root = write_basin(tmp_path / "page")
    record = json.loads(write_grow_build(root).joinpath("sst", "rainfall", "domain_build.json").read_text("utf-8"))
    (root / "sst" / "rainfall" / "domain_build.json").unlink()
    result = _grown(grown_study, [(0, 0), (1, 1)])
    monkeypatch.setattr(domain_step, "resolve", lambda study: DomainResult("grow", result.polygon, result.valid_placement_region, record,
                                                                             qualification="unqualified"))
    grown = replace(grown_study, out_dir=root / "sst", setup=BasinSetup.from_file(root / "basin_setup.json"))
    domain_step.run(grown, None)
    geometry.run(grown, None)

    def cut_short(source, target):
        Path(target).write_text("{", "utf-8")
        raise OSError("interrupted")

    monkeypatch.setattr(report.shutil, "copyfile", cut_short)

    # Act
    with pytest.raises(OSError, match="interrupted"):
        report.run(grown, None)

    # Assert: the half-written copy carries the mark, so a user rerun takes it away.
    assert (grown.tables / report.COPIED_MARK).exists()
    monkeypatch.undo()
    user = replace(grown, recipe=SstRecipe(), domain_source=None, domain=grown.built_domain)
    report.run(user, None)
    assert not (user.tables / "domain_build.json").exists() and not (user.tables / report.COPIED_MARK).exists()
