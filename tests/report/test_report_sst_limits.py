"""The catalog limits and the parent of the rainfall path: Stochastics' exact curve built from the measure, its estimators, and a parent
beside the nonparametric curve, on the basin-only synthetic study."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst import SstRecipe
from stochastics.study.sst_run import Step, run_study
from stochastics.study.sst_steps import (
    erl,
    limits,
    measure,
    qaqc,
    tables,
)
from stochastics.study.sst_study import BASIN_SCALE, SstStudy
from stochastics.study.setup import BasinSetup

from stochastics.study.report import nonparametric_sst as B
from stochastics.study.sst_steps import report

from test_report_sst_steps import write_catalog, write_geometry, write_record

REPLICATES = 40
SITE_MAXIMA = np.array([[2.1, 3.4, 2.8, 4.0, 3.1, 2.6, 3.7, 2.9, 3.3, 2.4, 3.9, 3.0],
                        [2.3, 3.1, 2.7, 3.8, np.nan, 2.5, 3.5, 3.0, 3.6, 2.2, 4.2, 2.8],
                        [1.9, 3.6, 2.9, 4.4, 3.2, 2.7, 3.4, 2.6, 3.1, 2.5, 3.8, 3.3]])
"""Three grown-domain sites' annual maxima, (sites, years), one year without a positive maximum: the region whose Z chooses the family."""

GEV = {"kind": "user", "user": {"form": "annual", "family": "GeneralizedExtremeValue", "parameters": [3.0, 0.8, -0.1]}}


def make_study(root, recipe: dict, **keys) -> SstStudy:
    catalog = root / "catalog.catalog"
    write_catalog(catalog)
    study = SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45, cell_km=4.0), root / "basin.geojson", root / "domain.geojson",
                     root / "data", root / "out", catalog=catalog, geometry=root / "geometry.npz", geometry_supplied=True,
                     recipe=SstRecipe.from_dict({"normal_grid": "none", **recipe}), **keys)
    write_geometry(study.geometry)
    write_record(study)
    return study


def run_steps(study: SstStudy, *, with_tables: bool = True) -> None:
    steps = [Step("totals", "validating", measure.run_totals), Step("qaqc", "validating", qaqc.run), Step("measure", "running", measure.run),
             Step("erl", "running", erl.run)]
    if with_tables:
        steps += [Step("tables", "running", tables.run), Step("report", "writing_results", report.run)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(limits, "REPLICATES", REPLICATES)
        run_study(study, steps, emit=lambda *_, **__: None)


@pytest.fixture(scope="module")
def bootstrapped(tmp_path_factory):
    study = make_study(tmp_path_factory.mktemp("bootstrap"), {"storm_sampling": {"law": "non-seasonal"}, "uncertainty": {"method": "bootstrap"}, "parent": GEV})
    run_steps(study)
    return study


@pytest.fixture(scope="module")
def basin_curve(bootstrapped):
    """Return the source measure's exact curve of the basin, as the step builds it."""
    from stochastics.catalog.blob import load_blob

    study = bootstrapped
    m = tables.Measure(study, "source")
    header, grid = measure.load_grid(study)
    catalog = load_blob(study.catalog, mapped=True)[0]
    region, index = limits._region(study, grid)
    depths = np.zeros((len(header.storms), index.size))
    for j, depth in measure.scale_depths(study, "source"):
        depths[j] = depth[m.index[BASIN_SCALE]]
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    rate = m.rates["exposure"]
    curve = limits.exact_curve(catalog.with_arrival_rate(rate, "calibrated"), limits.observation_history(study, catalog),
                               limits.scale_mask(study, grid, BASIN_SCALE), region, index, depths, exposure / exposure.sum(), None)
    return curve, m.survival("exposure")[m.index[BASIN_SCALE]], rate


def test_the_parent_curve_is_the_resolvers_annual_law(bootstrapped):
    from stochastics.recipe.study import resolve_parent

    # Arrange
    study = bootstrapped
    rows = [line.split(",") for line in (study.tables / "parent.csv").read_text("utf-8").splitlines() if not line.startswith("#")][1:]
    aeps = np.array([float(r[2]) for r in rows])

    # Act
    expected = resolve_parent(study.recipe, catalog=None, domain=None).quantile(aeps)

    # Assert: the GEV quantiles, rounded as the table writes them, at the basin only, with the limits around them.
    assert np.allclose([float(r[3]) for r in rows], np.round(expected, 3), atol=0, rtol=0)
    assert {r[1] for r in rows} == {BASIN_SCALE} and all(float(r[4]) <= float(r[3]) <= float(r[5]) for r in rows if r[4] and r[5] and r[4] != 'nan' and r[5] != 'nan')
    page = (study.out_dir / "report.html").read_text("utf-8")
    assert 'id="parent"' in page and json.loads((study.tables / "parent.json").read_text("utf-8"))["kind"] == "user"


def test_without_a_parent_no_row_or_section_is_written(tmp_path):
    # Arrange
    study = make_study(tmp_path, {})
    run_steps(study)

    # Assert
    page = (study.out_dir / "report.html").read_text("utf-8")
    assert not (study.tables / "parent.csv").exists() and not (study.tables / "limits.json").exists() and 'id="parent"' not in page
    assert json.loads((study.out_dir / "run_inputs.json").read_text("utf-8"))["uncertainty"]["method"] == "storm-rate"


def test_the_page_names_the_catalog_limits():
    # Arrange
    class Data:
        pass

    data = Data()
    data.recipe = SstRecipe.from_dict({"storm_sampling": {"law": "non-seasonal"}, "uncertainty": {"method": "jackknife", "experimental": True}})

    # Act / Assert
    assert B._band_text(data) == ("circular delete-5 jackknife of the catalog (experimental); count law refit, seasonal weights refit "
                                  "in each replicate")
    data.recipe = SstRecipe.from_dict({"uncertainty": {"method": "bootstrap", "count_law": "fixed-shape", "selection_weights": "fixed"}})
    assert B._band_text(data) == ("complete-year bootstrap of the catalog; count law shape held, seasonal weights held in each "
                                  "replicate")


def test_the_run_inputs_record_the_resolvers_limits(bootstrapped):
    # Arrange
    inputs = json.loads((bootstrapped.out_dir / "run_inputs.json").read_text("utf-8"))

    # Assert: the page's inputs hold the resolver's result and the limits record the tables step wrote.
    assert inputs["uncertainty"] == {"method": "bootstrap", "experimental": False, "qualification": "unqualified-rainfall-bootstrap"}
    assert inputs["limits"]["method"] == "bootstrap"
