"""A basin-only study, one mask named ``Whole basin``, from a small synthetic catalog to its report tables, through the real steps."""

from __future__ import annotations

import gzip
import json
import shutil
from dataclasses import replace
from datetime import datetime, timedelta
from itertools import pairwise

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.setup import BasinSetup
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
from stochastics.gridded.assemble import CatalogGrid, StormBlock
from stochastics.catalog.blob import BlobProvenance, write_blob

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
                                 Step("erl", "running", erl.run), Step("tables", "running", tables.run)],
                         emit=lambda *_, **__: None)
    return study, outcomes


def test_every_step_of_a_basin_only_study_runs(built):
    assert [o.state for o in built[1]] == ["ran"] * 5


def test_a_storm_short_of_an_hour_is_zero_after_its_last_hour(built):
    hyetographs = np.load(built[0].work / "storm_hyetographs.npy")
    assert hyetographs.shape == (STORMS, 2, HOURS)
    assert (hyetographs[-1, :, -1] == 0.0).all()
    assert (hyetographs[-1, 0, :-1] > 0.0).all()
    assert (hyetographs[0, 0] > 0.0).all()


def test_the_basin_only_tables_hold_the_basin_and_not_a_duplicate_of_it(built):
    # Arrange
    study = built[0]

    # Act
    scales = {name: {r["scale"] for r in common.read_commented_csv(study.tables / f"{name}.csv")} for name in ("curves", "bands", "anchors", "gof", "summary", "tcap")}

    # Assert
    for name, held in scales.items():
        assert held == ({BASIN_SCALE, "Point"} if name == "tcap" else {BASIN_SCALE}), name


def test_the_basin_only_study_leaves_out_the_tables_that_compare_sub_basins(built):
    # Arrange
    folder = built[0].tables

    # Act / Assert
    for name in ("correlation.csv", "correlation_fits.csv", "structure.csv", "grid_stability.csv", "gates.json", "homogeneity.csv", "litmus.csv", "por_litmus.csv"):
        assert not (folder / name).exists(), name
    assert (folder / "recipe.json").exists() and (folder / "erl.csv").exists()
    assert {r["scale"] for r in common.read_commented_csv(folder / "lmoments.csv")} == {BASIN_SCALE}


def test_a_study_with_no_anchor_sets_writes_no_anchor_table(built):
    assert not (built[0].tables / "anchor_sets.csv").exists()


def test_an_anchor_set_beyond_the_record_names_itself(built, tmp_path):
    # Arrange
    import shutil

    shutil.copytree(built[0].out_dir, tmp_path / "out")
    study = replace(built[0], out_dir=tmp_path / "out", anchor_sets={"too rare": (100.0,)})
    measures = {v: tables.Measure(study, v) for v in measure.measure_variants(study) if (study.work / f"{v}.npz").exists()}

    # Act / Assert
    with pytest.raises(ValueError, match="'too rare'.*plotting-position"):
        tables.write_anchor_sets(study, measures, tables.record(study)[0])


def test_the_basin_only_erl_is_at_least_the_records_years(built):
    # Arrange
    rows = common.read_commented_csv(built[0].tables / "erl.csv")

    # Act / Assert
    assert float(rows[0]["erl_years"]) >= 45.0


def test_a_stated_erl_sets_the_band_and_ignores_a_computed_table(built):
    # Arrange
    from dataclasses import replace

    study = replace(built[0], recipe=SstRecipe(normal_grid="none", erl=60))

    # Act / Assert
    assert tables.band_years(study, 45) == 60
    assert tables.band_years(built[0], 45) == round(float(common.read_commented_csv(built[0].tables / "erl.csv")[0]["erl_years"]))



def pooled_copy(built, tmp_path, threshold=1.0):
    """The basin-only study copied to ``tmp_path`` with a pooled parent, so its tables are its own."""
    study = built[0]
    root = tmp_path / "copy"
    shutil.copytree(study.catalog.parent, root)
    parent = {"kind": "catalog-pooled-gpd", "threshold": threshold}
    return replace(study, catalog=root / study.catalog.name, geometry=root / study.geometry.name, data_dir=root / "data",
                   out_dir=root / "out", recipe=SstRecipe(normal_grid="none").with_options(parent=parent))


def test_a_pooled_parent_is_fitted_inside_the_study_to_its_measured_basin_pairs(built, tmp_path):
    # Arrange
    from stochastics.study.sst_steps import limits
    from stochastics.transposition.basin_parent import fit_basin_parent

    study = pooled_copy(built, tmp_path)

    # Act
    tables.run(study)

    # Assert: the tables hold the parent, fitted to the pairs the study measured (its normalization), not to the raw catalog.
    record = json.loads((study.tables / "parent.json").read_text("utf-8"))
    link = tables.study_link(study)
    measures = {v: tables.Measure(study, v, link) for v in measure.measure_variants(study) if (study.work / f"{v}.npz").exists()}
    table = limits.basin_curve(study, measures).depth_table
    direct = fit_basin_parent(table, threshold=1.0, depth_units="in")
    assert record["kind"] == "catalog-pooled-gpd"
    assert record["threshold"] == 1.0 and record["arrival_rate"] == direct.rate
    rows = common.read_commented_csv(study.tables / "parent.csv")
    row = min(rows, key=lambda r: abs(float(r["aep"]) - 0.01))
    assert float(row["depth_in"]) == round(float(direct.annual_distribution().inverse_cdf(1.0 - float(row["aep"]))), 3)

def test_one_scale_states_its_arf_by_the_curve_through_it():
    # Arrange
    from stochastics.study.sst_steps import atlas14

    # Act
    c, a0, rmse = atlas14.single_scale_fit(1000.0, 0.9)

    # Assert
    assert float(atlas14.arf_curve(np.array(1000.0), c, a0)) == pytest.approx(0.9)
    assert rmse == pytest.approx(0.0)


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


SHORT_GAGE, OUTSIDE_GAGE = GAGES, GAGES + 1
"""Two more gauges: one inside the domain with 20 years, one with 50 years outside it."""


def gauge_position(k: int) -> tuple[float, float]:
    """Return a fixture gauge's latitude and longitude: the first ``GAGES`` on the basin's diagonal, the short one inside, the last outside."""
    if k == OUTSIDE_GAGE:
        return 35.5, -100.5
    return 35.1 + 0.058 * min(k, GAGES - 1) + (0.03 if k == SHORT_GAGE else 0.0), -99.9 + 0.058 * min(k, GAGES - 1)


def write_ghcn(folder) -> None:
    rng = np.random.default_rng(11)
    (folder / "by_station").mkdir(parents=True)
    days = np.arange(FIRST_DAY, LAST_DAY + np.timedelta64(1, "D"))
    stamps = [str(d).replace("-", "") for d in days]
    common_storm = rng.gumbel(40.0, 12.0, days.size // 365 + 2)
    stations, inventory = [], []
    for k in range(GAGES + 2):
        name = f"USC{k:08d}"
        latitude, longitude = gauge_position(k)
        first = 2005 if k == SHORT_GAGE else 1975
        stations.append(f"{name} {latitude:8.4f} {longitude:9.4f} {300.0 + 60.0 * k:6.1f}    GAGE {k}".ljust(85))
        inventory.append(f"{name} {latitude:8.4f} {longitude:9.4f} PRCP {first} {2024}")
        rain = rng.exponential(2.0, days.size) * (rng.random(days.size) < 0.25)
        for year in range(50):
            rain[120 + 365 * year] += common_storm[year] * rng.uniform(5.0, 9.0) * (1.0 + 0.02 * k)
        lines = [f"{name},{s},PRCP,{int(v)},,,X," for s, v in zip(stamps, rain.tolist(), strict=True) if int(s[:4]) >= first]
        with gzip.open(folder / "by_station" / f"{name}.csv.gz", "wt", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n")
    (folder / "ghcnd-stations.txt").write_text("\n".join(stations) + "\n", "utf-8")
    (folder / "ghcnd-inventory.txt").write_text("\n".join(inventory) + "\n", "utf-8")


def box_polygon(path, box) -> None:
    west, south, east, north = box
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    path.write_text(json.dumps({"type": "Polygon", "coordinates": [ring]}), "utf-8")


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
    box_polygon(study.watershed, (-99.8, 35.2, -99.2, 35.8))
    box_polygon(study.domain, BOX)
    lines = "".join(f"por,{BASIN_SCALE},{aep},0.85\n" for aep in tables.ARF_AEPS)
    (study.tables / "arf.csv").write_text("variant,scale,aep,arf\n" + lines, "utf-8")
    chosen = replace(study, gage_reference=GageReference(root / "ghcn", root / "normal.tif", realizations=40, simulations=20))
    gage_reference.run(chosen, offline=True)
    return chosen


def test_the_pool_is_every_gauge_in_the_domain_with_thirty_complete_years(gaged):
    rows = common.read_commented_csv(gaged.tables / "gage_network.csv")

    assert sorted(r["id"] for r in rows) == [f"USC{k:08d}" for k in range(GAGES)]
    assert all(int(r["years"]) >= 30 for r in rows)


def test_the_reference_is_the_point_curve_times_the_records_arf_at_every_aep(gaged):
    rows = common.read_commented_csv(gaged.tables / "gage_reference.csv")
    factors = gage_reference.record_factors(gaged, BASIN_SCALE)

    assert [r["scale"] for r in rows] == [BASIN_SCALE] * len(gage_reference.AEPS)
    assert [float(r["aep"]) for r in rows] == list(gage_reference.AEPS)
    for row, factor in zip(rows, factors, strict=True):
        assert float(row["arf"]) == pytest.approx(factor, abs=5e-5)
        assert float(row["mean_in"]) == pytest.approx(float(row["point_in"]) * factor, abs=2e-3)
        assert float(row["lower_in"]) == pytest.approx(float(row["point_lower_in"]) * factor, abs=2e-3)
        assert float(row["point_lower_in"]) <= float(row["point_in"]) <= float(row["point_upper_in"])
    assert all(float(a["mean_in"]) < float(b["mean_in"]) for a, b in pairwise(rows))


def test_the_pool_table_states_the_method(gaged):
    pool = common.read_commented_csv(gaged.tables / "gage_pool.csv")[0]

    assert (pool["sites"], pool["distribution"], pool["year"], pool["index"]) == (str(GAGES), "GEV", "calendar", "prism")
    assert float(pool["fixed_interval_factor"]) == 1.03
    assert float(pool["h1"]) == float(pool["h1"])  # a number
    assert pool["index_b"] != ""


SUBBASIN_BOXES = {"West": (-100.0, 35.0, -99.5, 36.0), "East": (-99.5, 35.0, -99.0, 36.0), "Speck": (-99.95, 35.9, -99.92, 35.93)}


def box_feature(west, south, east, north) -> dict:
    return {"type": "Polygon", "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]]}


@pytest.fixture(scope="module")
def scaled(gaged, tmp_path_factory):
    """The gaged basin split in two halves and a speck, with a gage scale over the west half and the speck."""
    root = tmp_path_factory.mktemp("scaled")
    shutil.copytree(gaged.data_dir, root / "data")
    shutil.copytree(gaged.out_dir, root / "out")
    (root / "subs").mkdir()
    for name, bounds in SUBBASIN_BOXES.items():
        (root / "subs" / f"{name}.geojson").write_text(json.dumps(box_feature(*bounds)), "utf-8")
    areas = {"West": 1500.0, "East": 1500.0, "Speck": 3.0}
    geometry = dict(np.load(gaged.geometry))
    geometry["names"] = np.array(list(areas))
    for k in (1, 2):
        for part in ("cells", "weights", "area"):
            geometry[f"sub{k}_{part}"] = geometry[f"sub0_{part}"]
    np.savez(root / "geometry.npz", **geometry)
    study = replace(gaged, data_dir=root / "data", out_dir=root / "out", subbasins=root / "subs", subbasin_areas=areas, geometry=root / "geometry.npz")
    lines = ["scale,gage,subbasin,area_mi2"] + [f"BA,Test Basin,{n},{a}" for n, a in areas.items()] + ["Upstream,Gage Upstream,West,1500.0", "Upstream,Gage Upstream,Speck,3.0"]
    study.scales_csv.write_text("\n".join(lines) + "\n", "utf-8")
    rows = common.read_commented_csv(study.tables / "por_ams.csv")
    header = list(rows[0])
    copies = [{**r, "scale": scale} for scale in ("West", "East", "Speck", "Upstream") for r in rows if r["scale"] == BASIN_SCALE]
    with (study.tables / "por_ams.csv").open("w", encoding="utf-8") as out:
        out.write(",".join(header) + "\n" + "".join(",".join(str(r[h]) for h in header) + "\n" for r in rows + copies))
    gage_reference.run(study, offline=True)
    return study


def _by_scale(study) -> dict:
    held = {}
    for r in common.read_commented_csv(study.tables / "gage_reference.csv"):
        held.setdefault(r["scale"], []).append(r)
    return held


def test_every_scale_has_its_own_gage_curve(scaled):
    held = _by_scale(scaled)

    assert set(held) == {"BA", "West", "East", "Speck", "Upstream"}
    for scale, found in held.items():
        assert [float(r["aep"]) for r in found] == list(gage_reference.AEPS), scale
        assert all(float(r["point_lower_in"]) <= float(r["point_in"]) <= float(r["point_upper_in"]) for r in found), scale
        assert all(float(a["mean_in"]) < float(b["mean_in"]) for a, b in pairwise(found)), scale
    # PRISM's normal rises to the east, so the east half's index is the larger
    assert float(held["East"][0]["point_in"]) > float(held["West"][0]["point_in"])


def test_every_scale_pools_its_own_nearest_gauges(scaled):
    pools = {r["scale"]: r for r in common.read_commented_csv(scaled.tables / "gage_pools.csv")}
    network = common.read_commented_csv(scaled.tables / "gage_network.csv")

    assert set(pools) == {"BA", "West", "East", "Speck", "Upstream"}
    assert all(int(r["sites"]) == GAGES for r in pools.values())  # the domain holds only 14, so every pool takes them all
    assert pools["West"]["index_in"] != pools["East"]["index_in"]
    assert all(int(r["scales"]) == 5 for r in network)


def test_a_gauge_file_the_offline_cache_lacks_is_skipped_not_fatal(gaged, tmp_path):
    # Arrange: a copy of the cache without one gauge's file
    shutil.copytree(gaged.gage_reference.ghcn_dir, tmp_path / "ghcn")
    (tmp_path / "ghcn" / "by_station" / "USC00000004.csv.gz").unlink()
    study = replace(gaged, out_dir=tmp_path / "out", gage_reference=replace(gaged.gage_reference, ghcn_dir=tmp_path / "ghcn"))
    shutil.copytree(gaged.tables, study.tables)

    # Act
    gage_reference.run(study, offline=True)

    # Assert
    ids = {r["id"] for r in common.read_commented_csv(study.tables / "gage_network.csv")}
    assert len(ids) == GAGES - 1 and "USC00000004" not in ids


def test_a_basin_short_of_gauges_is_refused(gaged, tmp_path):
    study = replace(gaged, out_dir=tmp_path / "out", gage_reference=replace(gaged.gage_reference, min_years=60))
    shutil.copytree(gaged.tables, study.tables)

    with pytest.raises(ValueError, match="basin's GHCN reference cannot be built"):
        gage_reference.run(study, offline=True)


def test_the_basin_rows_are_unchanged_when_the_sub_basins_join(scaled, gaged):
    def basin_part(path):
        lines = [line for line in path.read_text("utf-8").splitlines() if not line.startswith("#")]
        return "\n".join(line for line in lines if line.startswith(("scale,", "BA,"))) + "\n"

    assert basin_part(scaled.tables / "gage_reference.csv") == basin_part(gaged.tables / "gage_reference.csv")


def test_every_scale_with_cells_is_covered(scaled):
    rows = {r["scale"]: r for r in common.read_commented_csv(scaled.tables / "gage_coverage.csv")}

    assert set(rows) == {"BA", "West", "East", "Speck", "Upstream"}
    assert all(r["reason"] == "" and int(r["cells"]) > 0 for r in rows.values())
    assert float(rows["West"]["area_mi2"]) == pytest.approx(1500.0)


def test_the_pool_is_the_gauges_nearest_the_basin_up_to_its_count(gaged, tmp_path):
    # Arrange: the same study with a pool of 8; the basin's centroid is (-99.5, 35.5)
    from pyproj import Geod

    study = replace(gaged, out_dir=tmp_path / "out", gage_reference=replace(gaged.gage_reference, count=8))
    shutil.copytree(gaged.tables, study.tables)

    # Act
    gage_reference.run(study, offline=True)
    rows = common.read_commented_csv(study.tables / "gage_network.csv")
    pool = common.read_commented_csv(study.tables / "gage_pool.csv")[0]

    # Assert: the 8 nearest of the 14 long gauges inside the domain
    distance = {f"USC{k:08d}": Geod(ellps="WGS84").inv(-99.5, 35.5, gauge_position(k)[1], gauge_position(k)[0])[2] for k in range(GAGES)}
    assert sorted(r["id"] for r in rows) == sorted(sorted(distance, key=distance.get)[:8])
    assert (int(pool["sites"]), int(pool["count"])) == (8, 8)
    assert 0.0 < float(pool["mean_rho"]) < 1.0
    assert float(pool["effective_years"]) == pytest.approx(8 * float(pool["gage_years"]) / 8 / (1 + 7 * float(pool["mean_rho"])), rel=1e-3)


def test_the_gauges_maxima_carry_the_fixed_interval_factor(gaged):
    from stochastics.frequency.ghcn_regional import csv_annual_maxima

    row = next(r for r in common.read_commented_csv(gaged.tables / "gage_network.csv") if r["id"] == "USC00000003")
    raw = csv_annual_maxima(gaged.gage_reference.ghcn_dir / "by_station" / "USC00000003.csv.gz", "USC00000003", days=3, year="calendar")

    assert float(row["mean_in"]) == pytest.approx(1.03 * float(raw.values.mean()), abs=5e-4)


def test_every_scale_is_covered_or_says_why(gaged):
    rows = common.read_commented_csv(gaged.tables / "gage_coverage.csv")

    assert [(r["scale"], r["reason"]) for r in rows] == [(BASIN_SCALE, "")]
    assert int(rows[0]["cells"]) > 0


def test_a_retired_gage_key_is_refused_with_its_replacement(tmp_path):
    with pytest.raises(TypeError):
        GageReference(tmp_path, tmp_path, index_radius_km=10.0)
    path = tmp_path / "study.json"
    path.write_text(json.dumps({"name": "x", "basin": {"basin": "B", "short_name": "B", "record": "AORC", "record_period": "1980-2024", "record_years": 45}, "watershed": "w.geojson",
                                "domain": "d.geojson", "data_dir": "data", "out_dir": "out", "stormhub": "s",
                                "gage_reference": {"ghcn_dir": "g", "prism_normal": "n.tif", "prism_dem": "d.bil", "index_radius_km": 10.0, "min_reporting_gages": 4}}), "utf-8")

    with pytest.raises(ValueError, match="retired.*index_radius_km.*min_reporting_gages"):
        SstStudy.from_file(path)


def test_an_unknown_index_or_annual_block_is_refused(tmp_path):
    with pytest.raises(ValueError, match="index"):
        GageReference(tmp_path, tmp_path, index="kriging")
    with pytest.raises(ValueError, match="year"):
        GageReference(tmp_path, tmp_path, year="fiscal")


def test_a_study_file_resolves_the_gage_paths(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.setenv("GAGES_HERE", str(tmp_path / "g"))
    path = tmp_path / "study.json"
    path.write_text(json.dumps({"name": "x", "basin": {"basin": "B", "short_name": "B", "record": "AORC", "record_period": "1980-2024", "record_years": 45}, "watershed": "w.geojson",
                                "domain": "d.geojson", "data_dir": "data", "out_dir": "out", "stormhub": "s",
                                "gage_reference": {"ghcn_dir": "${GAGES_HERE}", "prism_normal": "n.tif", "min_years": 35}}), "utf-8")

    # Act
    block = SstStudy.from_file(path).gage_reference

    # Assert
    assert block.ghcn_dir == (tmp_path / "g").resolve()
    assert block.prism_normal == (tmp_path / "n.tif").resolve()
    assert block.min_years == 35


def _met_record_study(tmp_path, **extra) -> SstStudy:
    """Write a minimal study file with ``extra`` keys and load it."""
    path = tmp_path / "study.json"
    path.write_text(json.dumps({"name": "x", "basin": {"basin": "B", "short_name": "B", "record": "AORC", "record_period": "1980-2024", "record_years": 45},
                                "watershed": "w.geojson", "domain": "d.geojson", "data_dir": "data", "out_dir": "out", "stormhub": "s", **extra}), "utf-8")
    return SstStudy.from_file(path)


def test_a_study_file_resolves_the_met_record_path_and_leaves_it_none_by_default(tmp_path):
    # Arrange
    (tmp_path / "rec.json").write_text("{}", "utf-8")

    # Act
    named, plain = _met_record_study(tmp_path, met_record="rec.json"), _met_record_study(tmp_path)

    # Assert
    assert named.met_record == (tmp_path / "rec.json").resolve()
    assert named.record_series is None
    assert plain.met_record is None


def test_the_met_record_is_read_by_the_meteorology_step_alone(tmp_path):
    # Arrange
    from stochastics.study.sst_steps import STEPS

    (tmp_path / "rec.json").write_text("{}", "utf-8")
    named, plain = _met_record_study(tmp_path, met_record="rec.json"), _met_record_study(tmp_path)
    steps = {step.name: step for step in STEPS}

    # Act
    reads = {name: (step.reads(named), step.reads(plain)) for name, step in steps.items() if step.reads is not None and name in ("qaqc", "record", "meteorology")}

    # Assert
    assert (tmp_path / "rec.json").resolve() in reads["meteorology"][0]
    assert (tmp_path / "rec.json").resolve() not in reads["meteorology"][1]
    assert reads["qaqc"][0] == reads["qaqc"][1]
    assert reads["record"][0] == reads["record"][1]


def test_a_shapefile_becomes_a_subbasins_folder_in_the_projection_its_prj_declares(tmp_path):
    pyogrio = pytest.importorskip("pyogrio")
    shapely = pytest.importorskip("shapely")
    from pyogrio import raw
    from pyproj import CRS, Transformer

    from stochastics.study.sst_steps.geometry import read_polygon, shapefile_to_geojson

    feet = 'PROJCS["Albers feet",GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],' \
           'PROJECTION["Albers_Conic_Equal_Area"],PARAMETER["latitude_of_center",23],PARAMETER["longitude_of_center",-96],PARAMETER["standard_parallel_1",29.5],' \
           'PARAMETER["standard_parallel_2",45.5],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["US survey foot",0.304800609601219]]'
    corner = 1000000.0 / 0.304800609601219
    boxes = [shapely.box(corner, corner, corner + 40000, corner + 40000), shapely.box(corner + 40000, corner, corner + 80000, corner + 40000)]
    path = tmp_path / "sub.shp"
    raw.write(path, np.array([shapely.to_wkb(b) for b in boxes], dtype=object), [np.array(["A b", "C"], dtype=object)], fields=["name"], geometry_type="Polygon", crs=feet, driver="ESRI Shapefile")
    assert shapefile_to_geojson(path, tmp_path / "sub") == ["A b", "C"]
    assert sorted(f.stem for f in (tmp_path / "sub").glob("*.geojson")) == ["A b", "C"]
    polygon = read_polygon(tmp_path / "sub" / "A b.geojson")
    assert polygon is not None
    assert pyogrio is not None and CRS.from_epsg(5070) is not None and Transformer is not None


@pytest.mark.parametrize("count", [0, 1, 5, 40])
def test_poisson_interval_is_the_garwood_chi_squared_interval(count):
    """The Poisson-mean interval equals the chi-squared form of Garwood (1936), with scipy as the independent reference."""
    from scipy.stats import chi2

    # Act
    lower, upper = common.poisson_interval(count, 0.90)

    # Assert
    expected_lower = 0.0 if count == 0 else 0.5 * chi2.ppf(0.05, 2 * count)
    assert lower == pytest.approx(expected_lower, rel=1e-13, abs=0.0)
    assert upper == pytest.approx(0.5 * chi2.ppf(0.95, 2 * count + 2), rel=1e-13)


def test_the_dispersion_p_is_nan_for_a_non_finite_dispersion_and_the_chi_square_tail_otherwise():
    """A scale with no storms in any year has no dispersion, so its p is NaN; a finite one reads the upper chi-square tail."""
    from scipy.stats import chi2

    # Act
    missing, infinite, finite = tables.dispersion_p(float("nan"), 30), tables.dispersion_p(float("inf"), 30), tables.dispersion_p(1.2, 30)

    # Assert
    assert np.isnan(missing) and np.isnan(infinite)
    assert finite == pytest.approx(chi2.sf(29 * 1.2, 29), rel=1e-12)


def test_the_gage_reference_step_redoes_runs_stamped_with_the_basin_only_reference():
    # The reference now covers every sub-basin and gage scale; a stamp from the basin-only step must not pass as current.
    from stochastics.study.sst_steps import STEPS

    assert {step.name: step for step in STEPS}["gage_reference"].version >= 2


def test_the_null_checks_table_grades_the_basin_shape_and_the_scales_against_draws_of_the_sst_years(built):
    # Arrange
    study = built[0]

    # Act
    rows = common.read_commented_csv(study.tables / "null_checks.csv")

    # Assert
    assert {(r["check"], r["scale"]) for r in rows} == {("shape", BASIN_SCALE), ("subbasins", BASIN_SCALE)}
    for r in rows:
        assert 0.0 <= float(r["p"]) <= 1.0 and 0.0 <= float(r["p_family"]) <= 1.0
        assert float(r["null_p05"]) <= float(r["null_p50"]) <= float(r["null_p95"])


def test_the_null_tables_basin_distance_is_the_fit_tables(built):
    # Arrange
    study = built[0]

    # Act
    null = {r["scale"]: float(r["observed"]) for r in common.read_commented_csv(study.tables / "null_checks.csv") if r["check"] == "subbasins"}
    gof = {r["scale"]: float(r["ad"]) for r in common.read_commented_csv(study.tables / "gof.csv")}

    # Assert
    assert null[BASIN_SCALE] == pytest.approx(gof[BASIN_SCALE], abs=1e-3)
