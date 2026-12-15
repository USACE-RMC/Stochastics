"""The ``parametric`` study step: the pooled-GPD parent's magnitudes on the catalog's patterns, beside the nonparametric curve."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stochastics")

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels, rebind  # noqa: E402
from stochastics.recipe import GridDeclaration  # noqa: E402
from stochastics.recipe.options import SstOptions  # noqa: E402
from stochastics.recipe.parametric import parametric_rainfall_curves  # noqa: E402
from stochastics.recipe.study import BundleGeometry  # noqa: E402
from stochastics.study.setup import BasinSetup  # noqa: E402
from stochastics.study.sst import refused_options  # noqa: E402
from stochastics.study.sst_steps import STEPS, common, parametric  # noqa: E402
from stochastics.study.sst_study import SstStudy  # noqa: E402
from stochastics.transposition.basin_parent import fit_basin_parent  # noqa: E402
from stochastics.transposition.designs import ParametricTranspositionDesign  # noqa: E402

AEPS = (0.5, 0.1, 0.02, 0.01)
"""The AEPs the fixture's curves are read at."""


def options(**sampling) -> SstOptions:
    """Parametric options on the pooled parent at 1 mm, in Poisson years unless the sampling says otherwise; ten kNN donors (the
    fixture has 24 storms above the threshold)."""
    block = {"design": "parametric", "scope": "poisson", "count": 3000, "seed": 13, "pattern_neighbours": 10} | sampling
    return SstOptions.from_dict({"critical_duration_hours": CRITICAL_DURATION_HOURS, "sampling": block,
                                 "parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}})


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels: a two-cell watershed, each cell a sub-basin."""
    return parametric_kernels()


@pytest.fixture(scope="module")
def geometry(kernels):
    """The kernels' geometry, as a study's geometry.npz reads."""
    return BundleGeometry(("west", "east"), kernels.watershed, kernels.placement_region, tuple(kernels.sub_basin_masks))


@pytest.fixture(scope="module")
def result(kernels, geometry):
    """The step's curves of the synthetic catalog."""
    return parametric.parametric_curves(options(), kernels.catalog, geometry, depth_units="mm", aeps=AEPS)


def make_study(tmp_path, recipe: SstOptions | None = None, payload: str | None = "zstd-f32") -> SstStudy:
    """A study of the given recipe."""
    (tmp_path / "catalog").mkdir(exist_ok=True)
    (tmp_path / "catalog" / "test.catalog").touch()
    return SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "basin.geojson",
                    tmp_path / "domain.geojson", tmp_path / "data", tmp_path / "out", catalog=tmp_path / "catalog" / "test.catalog",
                    normalized_catalog=payload, **({} if recipe is None else {"recipe": recipe}))


def test_the_study_runs_the_parametric_design_on_the_pooled_parent_only():
    # Arrange
    user = SstOptions.from_dict({"sampling": {"design": "parametric", "scope": "poisson"},
                                 "parent": {"kind": "user", "user": {"form": "annual", "family": "GeneralizedExtremeValue",
                                                                     "parameters": [2.0, 0.6, 0.1]}}})

    # Act
    pooled_refusals, user_refusals = refused_options(options()), refused_options(user)

    # Assert
    assert "sampling.design" not in pooled_refusals
    assert "catalog-pooled-gpd" in user_refusals["sampling.design"]
    with pytest.raises(ValueError, match="catalog-pooled-gpd"):
        SstOptions.from_dict({"sampling": {"design": "parametric"}, "parent": {"kind": "catalog-poisson-gpd", "threshold": 1.0,
                                                                              "experimental": True}})


def test_a_parametric_study_needs_the_normalized_catalog(tmp_path):
    # Arrange: without a grid there is no normalized blob, so no QA/QC patch either
    ungridded = SstOptions.from_dict({"normal_grid": {"source": "none"}, "sampling": {"design": "parametric", "scope": "poisson"},
                                      "parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}})

    # Act / Assert
    with pytest.raises(ValueError, match="normalized_catalog"):
        make_study(tmp_path, options(), payload=None)
    with pytest.raises(ValueError, match="other than none"):
        make_study(tmp_path, ungridded)
    assert make_study(tmp_path, options()).recipe.sampling.design == "parametric"


def test_the_curves_are_the_recipe_generators_on_the_pooled_parent(kernels, result):
    # Arrange: the same parent, design, kernels and seed, called directly
    fit = fit_basin_parent(kernels, threshold=1.0, depth_units="mm", critical_duration_hours=CRITICAL_DURATION_HOURS)
    rated = rebind(kernels, fit.rated_catalog(kernels.catalog))
    design = ParametricTranspositionDesign(fit.definition(), "mm", parametric.BAND_ENDS, minimum_pattern_depth=fit.threshold,
                                           pattern_neighbours=10)
    window = max(int(s.steps) for s in kernels.catalog.storms) + 1
    grid = GridDeclaration(1.0, window, CRITICAL_DURATION_HOURS, unit_system="Metric")

    # Act
    direct = parametric_rainfall_curves(design, rated.catalog, rated, grid=grid, scope="poisson", master_seed=13, years=3000,
                                        storm_rate=fit.operative_storm_rate, aeps=AEPS, sub_basin_names=["west", "east"])

    # Assert: bit for bit, and the patterns start at the threshold
    assert result.curves.scales == ("basin", "west", "east")
    np.testing.assert_array_equal(result.curves.level_at_aep, direct.level_at_aep)
    assert result.curves.recipe.manifest.fingerprint == direct.recipe.manifest.fingerprint
    assert result.design.minimum_pattern_depth == result.parent.fit.threshold == 1.0


def test_a_catalog_of_storms_shorter_than_the_critical_duration_is_refused(kernels, geometry):
    # Arrange: four-hour storms read at six hours
    longer = SstOptions.from_dict({"critical_duration_hours": 6.0, "sampling": {"design": "parametric", "scope": "poisson"},
                                   "parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}})

    # Act / Assert
    with pytest.raises(ValueError, match="60 storms are shorter"):
        parametric.parametric_curves(longer, kernels.catalog, geometry, depth_units="mm", aeps=AEPS)


def test_the_parent_step_leaves_the_parent_to_the_parametric_step(tmp_path):
    # Arrange: a parametric study with a parent table from an earlier run
    from stochastics.study.sst_steps import parent

    study = make_study(tmp_path, options())
    study.tables.mkdir(parents=True)
    (study.tables / "parent.csv").write_text("kind" + chr(10), "utf-8")

    # Act
    parent.run(study, {}, {})

    # Assert: one fit on the page, the parametric step's
    assert not (study.tables / "parent.csv").exists()


def test_sub_basins_that_do_not_partition_the_watershed_leave_the_basin_curve_alone(tmp_path, kernels, geometry):
    # Arrange: the east sub-basin moved off the watershed, so the masks no longer tile it
    from stochastics.geometry import CellWeightMask

    grid = kernels.catalog.grid
    apart = BundleGeometry(("west", "east"), geometry.watershed, geometry.region,
                           (geometry.sub_basins[0], CellWeightMask(grid, [5], [1.0], 1.0)))

    # Act
    alone = parametric.parametric_curves(options(), kernels.catalog, apart, depth_units="mm", aeps=AEPS)
    whole = parametric.parametric_curves(options(), kernels.catalog, geometry, depth_units="mm", aeps=AEPS)
    parametric.write(SimpleNamespace(tables=tmp_path, recipe=options()), alone)

    # Assert: the basin curve is the partitioned run's, bit for bit; no sub-basin row; the record says why
    assert "partition" in alone.sub_basins and whole.sub_basins is None
    np.testing.assert_array_equal(alone.curves.level_at_aep[0], whole.curves.level_at_aep[0])
    rows = common.read_commented_csv(tmp_path / parametric.CURVES)
    assert {r["scale"] for r in rows} == {"BA"}
    assert json.loads((tmp_path / parametric.RECORD).read_text("utf-8"))["sub_basins"].startswith("not drawn: Error")


def test_the_annual_scope_draws_count_over_bins_years_a_stratum(kernels, geometry):
    # Act
    annual = parametric.parametric_curves(options(scope="annual", count=400, bins=20), kernels.catalog, geometry, depth_units="mm",
                                          aeps=AEPS)

    # Assert
    assert annual.curves.scope == "annual"
    assert annual.curves.recipe.manifest.weight_scope == "fixed-quota-annual"
    assert np.isfinite(annual.curves.level_at_aep[0]).all()


def test_the_step_writes_the_curve_table_and_its_record(tmp_path, kernels, result):
    # Arrange
    study = SimpleNamespace(tables=tmp_path, recipe=options())

    # Act
    parametric.write(study, result)

    # Assert
    rows = common.read_commented_csv(tmp_path / parametric.CURVES)
    assert {r["scale"] for r in rows} == {"BA", "west", "east"} and len(rows) == 3 * len(AEPS)
    basin = [float(r["depth_in"]) for r in rows if r["scale"] == "BA"]
    np.testing.assert_allclose(basin, np.round(result.curves.level_at_aep[0], 3))
    record = json.loads((tmp_path / parametric.RECORD).read_text("utf-8"))
    assert record["parent"]["kind"] == "catalog-pooled-gpd" and record["scope"] == "poisson"
    assert record["design"]["minimum_pattern_depth"] == 1.0
    assert record["recipe_fingerprint"] == result.curves.recipe.manifest.fingerprint
    # What a routed recipe needs to restore this parent and call the same generator with the same arguments
    identity, layout = record["fit_identity"], record["layout"]
    assert identity["catalog_content_fingerprint"] == kernels.catalog.content_fingerprint  # before the re-rating
    assert len(identity["pair_table_context_fingerprint"]) == 64
    assert identity["threshold_source"] == "stated"
    assert layout == {"generator": "generate_sst_poisson_years", "scope": "poisson", "bins": None, "years": 3000, "master_seed": 13,
                      "below_threshold": "empirical", "storm_rate": result.storm_rate, "band_ends": [0.5, 1.0]}


def test_the_step_defers_with_a_retrying_warning_until_the_normalized_catalog_is_written(tmp_path, monkeypatch):
    # Arrange: a parametric study whose normalized catalog is not written
    monkeypatch.setattr(common, "resolved_grid", lambda study: "atlas14-100")
    study = make_study(tmp_path, options())

    # Act
    verdicts = parametric.run(study)

    # Assert
    assert [(v.check, v.grade, v.retry) for v in verdicts] == [(parametric.CHECK, "warn", True)]
    assert not (study.tables / parametric.CURVES).exists()


def test_the_step_stands_after_the_normalized_catalog_and_is_skipped_under_another_design(tmp_path):
    # Arrange
    names = [s.name for s in STEPS]
    step = {s.name: s for s in STEPS}["parametric"]

    # Act
    exact = step.skip(make_study(tmp_path))

    # Assert
    assert names.index("normalized_catalog") < names.index("arf_nureg") < names.index("parametric") == names.index("report") - 1
    assert exact == "the recipe's sampling design is exact, not parametric"
    assert step.skip(make_study(tmp_path, options())) is None


def regional_options(**sampling) -> SstOptions:
    """Parametric options on the regional parent of a grown domain, in the annual scope, its family stated."""
    block = {"design": "parametric", "count": 3000, "seed": 13, "pattern_neighbours": 10} | sampling
    return SstOptions.from_dict({"critical_duration_hours": CRITICAL_DURATION_HOURS, "sampling": block,
                                 "domain": {"method": "grow", "experimental": True}, "parent": {"kind": "regional", "regional_family": "GEV"}})


def test_the_regional_parent_runs_the_parametric_design_in_the_annual_scope_only():
    # Arrange / Act
    refusals = refused_options(regional_options())

    # Assert: the study runs it; Poisson years are refused at the options, an annual law having no event rate
    assert "sampling.design" not in refusals
    with pytest.raises(ValueError, match="annual"):
        regional_options(scope="poisson")


def test_the_regional_curves_are_the_recipe_generators_on_the_regional_annual_law(kernels, geometry):
    # Arrange: the regional parent of a grown domain's ratios at a stated index, and the same draw called directly
    from stochastics.recipe.study import DomainResult, resolve_parent

    options = regional_options()
    domain = DomainResult("grow", None, kernels.placement_region, None, qualification="unqualified", regional=(0.2, 0.15, 0.15))
    parent = resolve_parent(options, catalog=None, domain=domain, basin_index=2.0, depth_units="mm")

    # Act
    result = parametric.parametric_curves(options, kernels.catalog, geometry, depth_units="mm", aeps=AEPS, parent=parent)

    # Assert: annual strata of the regional law on every pattern, at the catalog's own rate; no fit, no pattern floor
    assert result.curves.scope == "annual" and result.parent.kind == "regional" and result.parent.fit is None
    assert result.design.minimum_pattern_depth == 0.0
    assert result.storm_rate == pytest.approx(float(kernels.catalog.operative_arrival_rate))
    assert result.identity["threshold_source"] == "regional"
    depths = result.curves.level_at_aep[0]
    assert np.all(np.diff(depths) > 0)
    with pytest.raises(ValueError, match="resolved regional parent"):
        parametric.parametric_curves(options, kernels.catalog, geometry, depth_units="mm", aeps=AEPS)
