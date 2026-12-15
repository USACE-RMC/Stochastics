"""A study's options from its file to its steps: the schema read and checked at load, the basin inputs, and every option the rainfall path wires.

The schema itself, its defaults, flat keys, round trips and refusals, is tested in Stochastics (``tests/recipe/test_options.py``); these
tests hold what the predecessor package does with it.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.gridded.assemble import CatalogGrid, StormBlock
from stochastics.catalog.blob import BlobProvenance, write_blob
from stochastics.study.sst import SstRecipe
from stochastics.study.sst_run import Step, run_study
from stochastics.study.sst_steps import (
    STEPS,
    common,
    erl,
    geometry,
    measure,
    qaqc,
    tables,
)
from stochastics.study.sst_steps.qaqc import QaqcSettings
from stochastics.study.sst_study import ErlMeasureSettings, SstStudy
from stochastics.study.setup import BasinSetup

from stochastics.study.report import nonparametric_sst as B
from stochastics.study.sst_steps import report
from stochastics.study.report.nonparametric_sst_rules import CheckSettings
from stochastics.study.sst_run import load_study

from test_report_sst_steps import write_catalog, write_geometry, write_record

STEP = {s.name: s for s in STEPS}
EARLIER = {"arrival": "poisson", "arrival_rate": None, "critical_duration_hours": 72.0, "erl": "computed", "initial_conditions": "per-year", "normal_grid": "default",
           "state_pool": "all-days", "storm_law": "seasonal", "temperature": "co-transposed", "uncertainty": "order statistics"}
"""The recipe record of a default study before the options schema."""


def write_file(tmp_path, **keys) -> Path:
    catalog = tmp_path / "study.catalog"
    catalog.write_bytes(b"blob")
    document = {"name": "test", "basin": {"basin": "Test Basin", "short_name": "Test", "record": "AORC", "record_period": "1980-2024", "record_years": 45},
                "watershed": "basin.geojson", "domain": "domain.geojson", "data_dir": "data", "out_dir": "out", "catalog": "study.catalog"} | keys
    path = tmp_path / "study.json"
    path.write_text(json.dumps(document), "utf-8")
    return path


def test_the_qaqc_and_check_blocks_set_their_properties_and_refuse_an_unknown_one(tmp_path):
    # Act
    study = load_study(write_file(tmp_path, qaqc={"hourly_hard_limit_in": 12.0}, checks={"field_p": [0.2, 0.1]}))
    plain = load_study(write_file(tmp_path, qaqc={}, checks={}))

    # Assert: each reaches its step's digest only when it changes something.
    assert study.qaqc == QaqcSettings(hourly_hard_limit_in=12.0) and study.checks == CheckSettings(field_p=(0.2, 0.1))
    assert STEP["qaqc"].settings(study)["qaqc"]["hourly_hard_limit_in"] == 12.0 and STEP["qaqc"].settings(plain)["qaqc"] is None
    assert STEP["report"].settings(study)["checks"]["field_p"] == (0.2, 0.1) and "checks" not in STEP["report"].settings(plain)
    with pytest.raises(ValueError, match="hard_limit"):
        SstStudy.from_file(write_file(tmp_path, qaqc={"hard_limit": 12.0}))
    with pytest.raises(ValueError, match="field_q"):
        load_study(write_file(tmp_path, checks={"field_q": [0.2, 0.1]}))


def tiny_catalog(path: Path, hours: int = 72, rows: int = 20, columns: int = 20) -> None:
    grid = CatalogGrid(1_000_000.0, 1_000_000.0, 4000.0, 4000.0, rows=rows, columns=columns, crs_token="EPSG:5070")
    block = np.full((hours, rows, columns), 0.01, dtype=np.float32)
    storm = StormBlock(datetime(2000, 6, 1), block, footprint_row=0, footprint_column=0, source_row=5, source_column=5, source_basin_average_depth=0.7,
                       exposure_years=45.0)
    write_blob(path, grid, [storm], 45.0, provenance=BlobProvenance(selection="one storm"), duration_hours=float(hours), data_valid=np.ones((rows, columns), dtype=bool))


def write_polygons(tmp_path: Path) -> dict[str, Path]:
    """Write two sub-basins and their watershed as shapefiles and as GeoJSON, in longitude and latitude, and a domain over the grid."""
    shapely = pytest.importorskip("shapely")
    raw = pytest.importorskip("pyogrio.raw")
    from pyproj import Transformer

    to_degrees = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)

    def degrees(box):
        return shapely.transform(box, lambda xy: np.column_stack(to_degrees.transform(xy[:, 0], xy[:, 1])))

    parts = [degrees(shapely.box(1_010_000, 1_010_000, 1_030_000, 1_046_000)), degrees(shapely.box(1_030_000, 1_010_000, 1_053_000, 1_046_000))]
    whole = degrees(shapely.box(1_000_000, 1_000_000, 1_080_000, 1_080_000))
    out = {"sub_shp": tmp_path / "subbasins.shp", "basin_shp": tmp_path / "basin.shp", "folder": tmp_path / "subbasins", "basin_json": tmp_path / "basin.geojson",
           "domain": tmp_path / "domain.geojson"}
    wkb = np.array([shapely.to_wkb(p) for p in parts], dtype=object)
    raw.write(out["sub_shp"], wkb, [np.array(["A", "B"], dtype=object), np.array([1, 2])], fields=["HUC12", "order"], geometry_type="Polygon", crs="EPSG:4326",
              driver="ESRI Shapefile")
    raw.write(out["basin_shp"], wkb, [np.array([1, 2])], fields=["part"], geometry_type="Polygon", crs="EPSG:4326", driver="ESRI Shapefile")
    out["folder"].mkdir()
    for name, part in zip(("A", "B"), parts, strict=True):
        (out["folder"] / f"{name}.geojson").write_text(json.dumps({"type": "Feature", "properties": {}, "geometry": json.loads(shapely.to_geojson(part))}), "utf-8")
    features = [{"type": "Feature", "properties": {}, "geometry": json.loads(shapely.to_geojson(p))} for p in parts]
    out["basin_json"].write_text(json.dumps({"type": "FeatureCollection", "features": features}), "utf-8")
    out["domain"].write_text(json.dumps({"type": "Feature", "properties": {}, "geometry": json.loads(shapely.to_geojson(whole))}), "utf-8")
    return out


def masks_of(tmp_path: Path, name: str, watershed: Path, subbasins: Path, domain: Path, field: str | None = None) -> dict:
    catalog = tmp_path / "tiny.catalog"
    if not catalog.exists():
        tiny_catalog(catalog)
    study = SstStudy(name, BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), watershed, domain, tmp_path / name, tmp_path / f"{name}-out", catalog=catalog,
                     subbasins=subbasins, subbasin_field=field, geometry=tmp_path / f"{name}.npz")
    geometry.run(study, common.NO_PROGRESS)
    with np.load(study.geometry) as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="module")
def wired(tmp_path_factory):
    """A basin-only study through the real steps with every rainfall option away from its default."""
    root = tmp_path_factory.mktemp("wired")
    catalog = root / "catalog.catalog"
    write_catalog(catalog)
    recipe = SstRecipe.from_dict({"normal_grid": "none", "arrivals": {"rate": "counted"}, "storm_sampling": {"harmonics": 3, "target_depth_in": 1.5},
                                  "sampling": {"rainfall": {"years": 500, "seed": 7, "rate_resamples": 100, "null_draws": 200}}})
    study = SstStudy("wired", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45, cell_km=4.0), root / "basin.geojson", root / "domain.geojson", root / "data",
                     root / "out", catalog=catalog, geometry=root / "geometry.npz", geometry_supplied=True, recipe=recipe,
                     erl_measure=ErlMeasureSettings(seed=5, splits=10, resamples=20, jackknife=10))
    write_geometry(study.geometry)
    write_record(study)
    run_study(study, [Step("totals", "validating", measure.run_totals), Step("qaqc", "validating", qaqc.run), Step("measure", "running", measure.run),
                      Step("erl", "running", erl.run), Step("tables", "running", tables.run), Step("report", "writing_results", report.run)], emit=lambda *_, **__: None)
    return study


def test_the_page_names_the_counted_rate_and_lists_the_changed_settings(wired):
    # Act
    page = (wired.out_dir / "report.html").read_text("utf-8")
    inputs = json.loads((wired.out_dir / "run_inputs.json").read_text("utf-8"))

    # Assert
    assert "Nonparametric SST at the counted rate" in page and "SST, no normalization, counted λ" in page and "Rate (counted)" in page
    assert "takes the counted rate instead" in page
    assert inputs["watershed"] == "basin.geojson" and inputs["catalog"]["selection"] == "a test fixture" and inputs["catalog"]["storms"] == 46
    box = page.split('id="setup"')[1].split('<div class="hero">')[0]
    assert "Counted, the storm-count likelihood" in box and "<th>Seasonal harmonics</th><td class=\"n\">3</td>" in box
    assert B.load(wired.out_dir, wired.recipe).variant == "source-qc-counted"
