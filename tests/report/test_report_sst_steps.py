"""A basin-only study, one mask named ``Whole basin``, from a small synthetic catalog to its report, through the real steps."""

from __future__ import annotations

import gzip
import json
import shutil
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.gridded.assemble import CatalogGrid, StormBlock
from stochastics.catalog.blob import BlobProvenance, write_blob
from stochastics.study.sst import SstRecipe
from stochastics.study.sst_run import Step, run_study
from stochastics.study.sst_steps import (
    climatology,
    common,
    erl,
    gage_reference,
    measure,
    qaqc,
    record,
    tables,
)
from stochastics.study.sst_steps.geometry import WHOLE_BASIN
from stochastics.study.sst_study import BASIN_SCALE, GageReference, SstStudy
from stochastics.study.setup import BasinSetup

from stochastics.study.sst_steps import report

ROWS, COLUMNS, STORMS = 30, 40, 46
HOURS = 72
AREA = 1000.0


def write_catalog(path) -> None:
    rng = np.random.default_rng(5)
    grid = CatalogGrid(0.0, 0.0, 4000.0, 4000.0, rows=ROWS, columns=COLUMNS, crs_token="EPSG:5070")
    storms = []
    y, x = np.mgrid[0:ROWS, 0:COLUMNS]
    for j in range(STORMS):
        date = datetime(1980, 1, 15) + timedelta(days=357 * j)  # noqa: DTZ001 - a storm date is naive UTC
        centre_y, centre_x = rng.uniform(5, 25), rng.uniform(5, 35)
        field = rng.uniform(2.0, 14.0) * np.exp(-((y - centre_y) ** 2 + (x - centre_x) ** 2) / 90.0)
        hours = HOURS - 1 if j == STORMS - 1 else HOURS  # a stormhub storm can lack an hour, as one of Duwamish's does
        block = np.repeat(field[None] / hours, hours, axis=0).astype(np.float32)
        storms.append(StormBlock(date, block, footprint_row=0, footprint_column=0, source_row=int(centre_y), source_column=int(centre_x),
                                 source_basin_average_depth=float(field.mean()), exposure_years=45.0))
    write_blob(path, grid, storms, 45.0, provenance=BlobProvenance(selection="a test fixture"))


def write_geometry(path) -> None:
    def indices(rows, columns):
        r, c = np.meshgrid(rows, columns, indexing="ij")
        return (r.ravel() * COLUMNS + c.ravel()).astype(np.int32)

    arrays = {"names": np.array([WHOLE_BASIN])}
    basin = indices(np.arange(10, 16), np.arange(14, 22))
    domain = indices(np.arange(0, ROWS), np.arange(0, COLUMNS))
    for key, cells in (("watershed", basin), ("region_watershed", basin), ("sub0", basin), ("domain", domain)):
        arrays[f"{key}_cells"] = cells
        arrays[f"{key}_weights"] = np.ones(cells.size)
        arrays[f"{key}_area"] = np.array([cells.size * 16.0])
    np.savez(path, **arrays)


def write_record(study: SstStudy) -> None:
    rng = np.random.default_rng(7)
    start = np.datetime64("1979-10-01T01:00:00", "s")
    stamps = start + np.arange(24 * 365 * 46) * np.timedelta64(3600, "s")
    rain = np.zeros(stamps.size)
    for centre in range(500, stamps.size - 200, 1500):
        rain[centre:centre + 24] = rng.uniform(0.02, 0.15)
    scales = {BASIN_SCALE: [WHOLE_BASIN]}
    labels = {BASIN_SCALE: "Test Basin (basin average)"}
    record.write_tables(study, stamps, {BASIN_SCALE: rain}, {BASIN_SCALE: rain}, scales, labels, {WHOLE_BASIN: AREA}, ["generator: a test fixture"])
    climatology.write(study, stamps, rain, "record: a test fixture")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("basin-only")
    catalog = root / "catalog.catalog"
    write_catalog(catalog)
    study = SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45, cell_km=4.0), root / "basin.geojson", root / "domain.geojson", root / "data", root / "out",
                     catalog=catalog, geometry=root / "geometry.npz", geometry_supplied=True, recipe=SstRecipe(normal_grid="none"))
    write_geometry(study.geometry)
    write_record(study)
    outcomes = run_study(study, [Step("totals", "validating", measure.run_totals), Step("qaqc", "validating", qaqc.run), Step("measure", "running", measure.run),
                                 Step("erl", "running", erl.run), Step("tables", "running", tables.run), Step("report", "writing_results", report.run)],
                         emit=lambda *_, **__: None)
    return study, outcomes


def test_the_basin_only_report_holds_one_basin_card_and_no_whole_basin_name(built):
    # Arrange
    study = built[0]

    # Act
    page = (study.out_dir / "report.html").read_text("utf-8")

    # Assert
    assert "Test Basin" in page
    assert WHOLE_BASIN not in page
    assert (study.out_dir / "basin_setup.json").exists()


def test_anchor_sets_keep_the_run_and_rescale_its_curves(built, tmp_path):
    # Arrange: the built run's measures, read with two sets into a copy of its tables
    import shutil

    from stochastics.study.sst_study import CALIBRATION_ANCHORS

    shutil.copytree(built[0].out_dir, tmp_path / "out")
    study = replace(built[0], out_dir=tmp_path / "out", anchor_sets={"reordered": (10.0, 2.0, 5.0), "T 10": (10.0,)})
    measures = {v: tables.Measure(study, v) for v in measure.measure_variants(study) if (study.work / f"{v}.npz").exists()}
    series = tables.record(study)[0]

    # Act
    tables.write_anchor_sets(study, measures, series)
    report.run(study, common.NO_PROGRESS)

    # Assert: the calibration row is the run, a reordered set is the same set, and one anchor is its own G6 rate
    rows = common.read_commented_csv(study.tables / "anchor_sets.csv")
    for variant, law in sorted({(r["variant"], r["law"]) for r in rows}):
        m = measures[variant]
        mine = [r for r in rows if r["variant"] == variant and r["law"] == law]
        run = [r for r in mine if r["set"] == CALIBRATION_ANCHORS]
        assert [float(r["lambda_ratio"]) for r in run] == [1.0] * len(tables.ANCHOR_AEPS)
        assert float(run[0]["lambda_per_year"]) == pytest.approx(m.rates[law], abs=1e-4)
        assert [r["basin_percent"] for r in mine if r["set"] == "reordered"] == [r["basin_percent"] for r in run]
        recorded = {float(r["aep"]): 100.0 * (float(r["ratio"]) - 1.0) for r in common.read_commented_csv(study.tables / "anchors.csv")
                    if r["variant"] == variant and r["law"] == law and r["scale"] == BASIN_SCALE}
        assert {float(r["aep"]): float(r["basin_percent"]) for r in run} == pytest.approx(recorded, abs=0.02)
        anchors = {float(r["anchor_t_years"]): float(r["lambda_t_per_year"]) for r in common.read_commented_csv(study.tables / "lambda_anchors.csv")
                   if r["variant"] == variant and r["law"] == law}
        ten = next(r for r in mine if r["set"] == "T 10")
        assert float(ten["lambda_ratio"]) == pytest.approx(anchors[10.0] / np.median([anchors[t] for t in study.anchors_t]), rel=2e-3)
        assert ten["subbasin_median_percent"] == ""
    assert "Anchor sensitivity" in (study.out_dir / "report.html").read_text("utf-8")


BOX = (-100.0, 35.0, -99.0, 36.0)
GAGES = 14
FIRST_DAY = np.datetime64("1975-01-01")
LAST_DAY = np.datetime64("2024-12-31")


def write_grid(path, values) -> None:
    import rasterio
    from rasterio.transform import from_origin

    with rasterio.open(path, "w", driver="GTiff", height=values.shape[0], width=values.shape[1], count=1, dtype="float64", crs="EPSG:4269",
                       transform=from_origin(BOX[0] - 1.0, BOX[3] + 1.0, 0.05, 0.05), nodata=-9999.0) as target:
        target.write(values, 1)


def write_ghcn(folder) -> None:
    rng = np.random.default_rng(11)
    (folder / "by_station").mkdir(parents=True)
    days = np.arange(FIRST_DAY, LAST_DAY + np.timedelta64(1, "D"))
    stamps = [str(d).replace("-", "") for d in days]
    common_storm = rng.gumbel(40.0, 12.0, days.size // 365 + 2)
    stations, inventory = [], []
    for k in range(GAGES):
        name = f"USC{k:08d}"
        latitude, longitude = 35.1 + 0.058 * k, -99.9 + 0.058 * k
        stations.append(f"{name} {latitude:8.4f} {longitude:9.4f} {300.0 + 60.0 * k:6.1f}    GAGE {k}".ljust(85))
        inventory.append(f"{name} {latitude:8.4f} {longitude:9.4f} PRCP {1975} {2024}")
        rain = rng.exponential(2.0, days.size) * (rng.random(days.size) < 0.25)
        for year in range(50):
            rain[120 + 365 * year] += common_storm[year] * rng.uniform(5.0, 9.0) * (1.0 + 0.02 * k)
        lines = [f"{name},{s},PRCP,{int(v)},,,X," for s, v in zip(stamps, rain.tolist(), strict=True)]
        with gzip.open(folder / "by_station" / f"{name}.csv.gz", "wt", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n")
    (folder / "ghcnd-stations.txt").write_text("\n".join(stations) + "\n", "utf-8")
    (folder / "ghcnd-inventory.txt").write_text("\n".join(inventory) + "\n", "utf-8")


@pytest.fixture(scope="module")
def gaged(built, tmp_path_factory):
    root = tmp_path_factory.mktemp("gages")
    write_ghcn(root / "ghcn")
    east, north = np.meshgrid(np.arange(60), np.arange(60))
    write_grid(root / "normal.tif", 800.0 + 10.0 * east + 5.0 * north)
    # A copy of the basin-only study, so its tables, watershed and page stay as the module's other tests read them.
    source = built[0]
    shutil.copytree(source.data_dir, root / "data")
    shutil.copytree(source.out_dir, root / "out")
    study = replace(source, watershed=root / "basin.geojson", domain=root / "domain.geojson", data_dir=root / "data", out_dir=root / "out")
    for path, (west, south, far_east, far_north) in ((study.watershed, (-99.8, 35.2, -99.2, 35.8)), (study.domain, BOX)):
        ring = [[west, south], [far_east, south], [far_east, far_north], [west, far_north], [west, south]]
        path.write_text(json.dumps({"type": "Polygon", "coordinates": [ring]}), "utf-8")
    lines = "".join(f"por,{BASIN_SCALE},{aep},0.85\n" for aep in tables.ARF_AEPS)
    (study.tables / "arf.csv").write_text("variant,scale,aep,arf\n" + lines, "utf-8")
    chosen = replace(study, gage_reference=GageReference(root / "ghcn", root / "normal.tif", realizations=40, simulations=20))
    gage_reference.run(chosen, offline=True)
    return chosen


def test_the_report_draws_the_gages_when_it_has_them(gaged):
    report.run(gaged, None)
    page = (gaged.out_dir / "report.html").read_text("utf-8")

    assert "GHCN gage reference" in page
    assert "err-gage" in page
    assert "AEP 0.001" in page


def test_the_gage_reference_is_drawn_and_never_graded_by_a_shape_rule(gaged):
    from stochastics.study.report.nonparametric_sst_rules import RULES

    report.run(gaged, None)
    page = (gaged.out_dir / "report.html").read_text("utf-8")

    assert "gage-shape" not in {rule.key for rule in RULES}
    assert "reduced to the area the same way Atlas 14 is" in page
    assert "areal reductions would give" not in page


def test_the_report_writes_the_map_of_the_studys_own_polygons(gaged):
    # Act
    report.run(gaged, None)

    # Assert: a study without a prepared map gets one from its watershed, so the page's maps are drawn
    drawn = json.loads((gaged.out_dir / "gis" / "map.json").read_text("utf-8"))
    assert drawn["boundary"] and drawn["subbasins"]
    assert 'id="scale-grades"' in (gaged.out_dir / "report.html").read_text("utf-8")
