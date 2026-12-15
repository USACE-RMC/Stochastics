"""stochastics.recipe.study: the resolvers that turn the SST study options into domains, arrivals, parents and limits."""

from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")
pytest.importorskip("rasterio")
pytest.importorskip("pyproj")

from domain import slam_fixture as fixture  # noqa: E402
from domain.grow.test_layout import block, box  # noqa: E402
from domain.grow.conftest import EVENTS, tables  # noqa: E402
from stochastics.catalog.catalog import StormCatalog  # noqa: E402
from stochastics.catalog.observation import CatalogObservationHistory, CatalogObservationYear  # noqa: E402
from stochastics.catalog.storm import CatalogStorm  # noqa: E402
from stochastics.geometry import Grid  # noqa: E402
from stochastics.random import MersenneTwister  # noqa: E402
from stochastics.recipe.options import SstOptions  # noqa: E402
from stochastics.recipe.study import (  # noqa: E402
    DOMAIN_BUILD_FORMAT,
    DOMAIN_BUILD_VERSION,
    REGIONAL_CANDIDATES,
    Z_CRITICAL,
    DomainResult,
    GrowSource,
    SlamSource,
    resolve_arrivals,
    resolve_domain,
    resolve_parent,
    resolve_uncertainty,
    select_regional_family,
)
from stochastics.domain.grow import build as build_mod  # noqa: E402
from stochastics.domain.grow import homogeneity, layout  # noqa: E402
from stochastics.transposition.arrivals import (  # noqa: E402
    BinomialArrivals,
    EmpiricalYearArrivals,
    NegativeBinomialArrivals,
    PoissonArrivals,
    WaterYearCoupledArrivals,
)
from stochastics.uncertainty.fitted_parent import (  # noqa: E402
    FixedThresholdRainfallParent,
    RainfallParentObservationAssumptions,
)
from transposition.test_depth_table import make_kernels  # noqa: E402

WATER_YEARS = np.arange(1981, 2021)
"""The record's 40 water years."""

OVERDISPERSED = np.array([0, 9, 1, 2, 0, 7, 3, 0, 1, 11, 2, 0, 4, 1, 0, 8, 2, 1, 0, 6,
                          3, 0, 1, 10, 0, 2, 5, 0, 1, 3, 0, 9, 2, 1, 0, 4, 7, 0, 2, 1])
"""Per-water-year storm counts whose variance is well above their mean (the negative-binomial record)."""

UNDERDISPERSED = np.array([3, 4, 3, 3, 4, 3, 2, 3, 4, 3, 3, 3, 4, 3, 3, 2, 3, 4, 3, 3,
                           4, 3, 3, 3, 2, 4, 3, 3, 3, 4, 3, 3, 4, 3, 2, 3, 3, 4, 3, 3])
"""Per-water-year storm counts whose variance is well below their mean (the binomial record)."""

RATE = 2.5
"""The declared storms a year."""


def _storms(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each record storm's water year and a reference depth (deterministic, every storm above 1 in)."""
    years = np.repeat(WATER_YEARS, counts)
    depths = 1.0 + (np.arange(years.size) * 0.618034) % 3.0
    return years, depths


def _arrival_options(process: str) -> SstOptions:
    return SstOptions(arrivals={"process": process})


def _resolved(process: str):
    """Return the options' model at the declared rate (the whole-year law at its record's mean)."""
    counts = UNDERDISPERSED if process == "binomial" else OVERDISPERSED
    years, depths = _storms(OVERDISPERSED)
    rate = float(counts.mean()) if process == "whole" else RATE
    if process == "water-year-coupled":
        return resolve_arrivals(_arrival_options(process), rate=rate, storm_water_years=years, storm_depths=depths,
                                water_years=WATER_YEARS), rate
    return resolve_arrivals(_arrival_options(process), rate=rate, record_counts=counts), rate


EXPECTED = {"poisson": PoissonArrivals, "negative-binomial": NegativeBinomialArrivals, "binomial": BinomialArrivals,
            "empirical": EmpiricalYearArrivals, "water-year-coupled": WaterYearCoupledArrivals, "block": PoissonArrivals,
            "whole": EmpiricalYearArrivals}


@pytest.mark.parametrize("process", sorted(EXPECTED))
def test_each_arrival_process_resolves(process: str) -> None:
    model, rate = _resolved(process)
    assert isinstance(model, EXPECTED[process])
    assert model.mean == pytest.approx(rate, rel=1e-12)
    if process in ("negative-binomial", "binomial", "water-year-coupled"):
        assert not model.is_poisson  # the record's dispersion reached the model


def test_the_count_parameters_come_from_the_record() -> None:
    nb, _ = _resolved("negative-binomial")
    binomial, _ = _resolved("binomial")
    assert nb.variance > nb.mean and binomial.variance < binomial.mean
    assert binomial.trials >= UNDERDISPERSED.max()


def test_arrivals_refuse_a_missing_record_and_a_whole_year_rate_off_the_record() -> None:
    with pytest.raises(ValueError, match="record_counts"):
        resolve_arrivals(_arrival_options("negative-binomial"), rate=RATE)
    years, depths = _storms(OVERDISPERSED)
    with pytest.raises(ValueError, match="storm_depths"):
        resolve_arrivals(_arrival_options("water-year-coupled"), rate=RATE, storm_water_years=years, water_years=WATER_YEARS)
    with pytest.raises(ValueError, match="whole"):
        resolve_arrivals(_arrival_options("whole"), rate=RATE, record_counts=OVERDISPERSED)
    with pytest.raises(ValueError, match="rate"):
        resolve_arrivals(_arrival_options("poisson"), rate=-1.0)
    with pytest.raises(TypeError, match="options"):
        resolve_arrivals({"arrivals": {}}, rate=RATE)
    with pytest.raises(ValueError, match="both given"):
        resolve_arrivals(_arrival_options("empirical"), rate=RATE, record_counts=OVERDISPERSED, storm_water_years=years,
                         water_years=WATER_YEARS)
    with pytest.raises(ValueError, match="non-negative whole numbers"):
        resolve_arrivals(_arrival_options("empirical"), rate=RATE, record_counts=OVERDISPERSED + 0.5)
    # the storms' water years count the record when no counts are given
    counted = resolve_arrivals(_arrival_options("empirical"), rate=RATE, storm_water_years=years, water_years=WATER_YEARS)
    assert np.array_equal(counted.record_counts, OVERDISPERSED)


def test_every_process_names_its_year_layout() -> None:
    from stochastics.recipe import sst
    from stochastics.recipe.options import ARRIVAL_PROCESSES
    from stochastics.recipe.study import ARRIVAL_LAYOUTS

    assert set(ARRIVAL_LAYOUTS) == set(ARRIVAL_PROCESSES)
    assert ARRIVAL_LAYOUTS["block"] is sst.lay_block_years and ARRIVAL_LAYOUTS["whole"] is sst.lay_whole_years
    assert ARRIVAL_LAYOUTS["poisson"] is sst.lay_poisson_years and ARRIVAL_LAYOUTS["binomial"] is sst.lay_years
    with pytest.raises(TypeError):
        ARRIVAL_LAYOUTS["poisson"] = sst.lay_years


def _laid_counts(model, years: int, seed: int) -> np.ndarray:
    """Return the event count of each of ``years`` synthetic years, vectorized over the years."""
    stream = MersenneTwister(seed)
    if isinstance(model, WaterYearCoupledArrivals):
        rows = np.minimum((stream.next_doubles(years) * model.water_years.size).astype(np.int64), model.water_years.size - 1)
        activities = model.draw_activities(rows, stream.next_doubles(years * model.class_count))
        return np.asarray(model.count_ppf(stream.next_doubles(years), activities), dtype=np.float64)
    return np.asarray(model.count_ppf(stream.next_doubles(years)), dtype=np.float64)


@pytest.mark.parametrize("process", sorted(EXPECTED))
def test_laid_years_match_model_pmf(process: str) -> None:
    model, _ = _resolved(process)
    years = 20_000
    counts = _laid_counts(model, years, seed=20261111)
    mean, variance = float(counts.mean()), float(counts.var())
    fourth = float(np.mean((counts - mean) ** 4))
    assert abs(mean - model.mean) <= 4.0 * math.sqrt(model.variance / years)
    assert abs(variance - model.variance) <= 4.0 * math.sqrt((fourth - variance ** 2) / years)


# -- domains ------------------------------------------------------------------------------------------------------

class _Day:
    def __init__(self, rainrate: np.ndarray) -> None:
        self.latitude = fixture.LATITUDE
        self.longitude = fixture.LONGITUDE
        self.rainrate = rainrate


def _read_day(day: np.datetime64) -> _Day:
    year = int(str(day)[:4])
    return _Day(fixture.daily_precipitation(year, int((day - np.datetime64(f"{year}-01-01")) / np.timedelta64(1, "D"))))


@pytest.fixture(scope="module")
def slam_result(tmp_path_factory) -> DomainResult:
    options = SstOptions(critical_duration_hours=24, domain={"method": "slam", "slam": {"target_area_ratio": 2.0, "trials": 50, "seed": 3}})
    days = [day for year in fixture.YEARS[:4] for day in fixture.days(year)]
    return resolve_domain(options, aorc_source=SlamSource(days, _read_day), watershed=fixture.WATERSHED,
                          work_dir=tmp_path_factory.mktemp("slam"))


GROW_GRID = Grid(0.0, 0.0, 4000.0, 4000.0, 20, 30, "EPSG:5070")
"""A 4 km grid, 80 by 120 km."""

GROW_BASIN = shapely.box(16000.0, 32000.0, 28000.0, 44000.0)
"""The 12 by 12 km basin, three cells a side, in the grid's metres."""


@pytest.fixture(scope="module")
def grow_result(tmp_path_factory) -> DomainResult:
    lay = layout.layout(block(GROW_GRID, 8, 4, 3), layout.outside_coverage(box(0, 0, 80, 80), GROW_GRID))
    sites = tables(lay.row_shift, lay.column_shift, 0)
    sites.placement = np.arange(lay.count)
    options = SstOptions(domain={"method": "grow", "experimental": True, "grow": {"rate": float(EVENTS), "homogeneity_simulations": 40, "sampling_resamples": 2,
                                                            "lattice_km": 4.0, "seed": 7}},
                         parent={"kind": "regional"})
    return resolve_domain(options, aorc_source=GrowSource(lay, sites, basin="fixture"), watershed=GROW_BASIN,
                          work_dir=tmp_path_factory.mktemp("grow"))


def test_slam_domain_small_synthetic(slam_result: DomainResult) -> None:
    assert slam_result.method == "slam" and slam_result.qualification is None
    assert not slam_result.polygon.is_empty
    assert slam_result.polygon.contains(shapely.geometry.shape(fixture.WATERSHED["features"][0]["geometry"]).centroid)
    assert slam_result.valid_placement_region is None  # the runner rasterizes the outline on its catalog grid
    assert slam_result.record["domain"]["area_ratio"] == pytest.approx(slam_result.run.similarity[0].area_ratio)
    written = json.loads(slam_result.paths["record"].read_text(encoding="utf-8"))
    assert written == slam_result.record
    assert json.loads(slam_result.paths["domain"].read_text(encoding="utf-8"))["format"] == "stochastics.domain.transposition-domain"


def test_slam_refuses_a_subset_of_statistics_and_a_missing_record() -> None:
    options = SstOptions(critical_duration_hours=24,
                         domain={"method": "slam", "slam": {"target_area_ratio": 2.0, "statistics": ["l-cv"]}})
    with pytest.raises(ValueError, match="domain.slam.statistics"):
        resolve_domain(options, aorc_source=SlamSource([], _read_day), watershed=fixture.WATERSHED, work_dir=None)
    options = SstOptions(critical_duration_hours=24, domain={"method": "slam", "slam": {"target_area_ratio": 2.0}})
    with pytest.raises(TypeError, match="aorc_source"):
        resolve_domain(options, aorc_source=None, watershed=fixture.WATERSHED, work_dir=None)


def test_grow_domain_labelled_unqualified(grow_result: DomainResult) -> None:
    assert grow_result.method == "grow" and grow_result.qualification == "unqualified"
    assert grow_result.record["qualification"] == "unqualified" and grow_result.record["experimental"] is True
    assert grow_result.polygon.contains(GROW_BASIN.buffer(-1.0))
    region = grow_result.valid_placement_region
    assert region.placement_indices.size == int(grow_result.run.keep.sum())
    assert len(grow_result.regional) == 3 and all(math.isfinite(v) for v in grow_result.regional)
    maxima = grow_result.site_maxima
    assert maxima.ndim == 2 and maxima.shape[0] >= 2 and not np.any(maxima <= 0.0)
    assert grow_result.regional == homogeneity.regional_ratios(homogeneity.site_ratios(maxima))
    assert json.loads(grow_result.paths["record"].read_text(encoding="utf-8")) == grow_result.record


def test_a_study_without_a_normal_grid_builds_on_raw_depths_and_the_record_keeps_what_the_level_was_read_on() -> None:
    # Arrange
    lay = layout.layout(block(GROW_GRID, 8, 4, 3), layout.outside_coverage(box(0, 0, 80, 80), GROW_GRID))
    sites = tables(lay.row_shift, lay.column_shift, 0)
    sites.placement = np.arange(lay.count)
    options = SstOptions(domain={"method": "grow", "experimental": True, "grow": {"rate": float(EVENTS), "homogeneity_simulations": 40, "sampling_resamples": 2,
                                                            "lattice_km": 4.0, "seed": 7}})
    none = {"source": "none", "grid": "none", "statistic": None, "uncovered_share": None}
    wired = {"source": "aorc-mean", "grid": "aorc-mean", "statistic": "mean annual maximum 72-hour depth", "uncovered_share": 0.0}

    # Act
    raw = resolve_domain(options, aorc_source=GrowSource(lay, sites, normal_grid=none), watershed=GROW_BASIN, work_dir=None)
    normal = resolve_domain(options, aorc_source=GrowSource(lay, sites, ratio=np.ones(lay.count), normal_grid=wired), watershed=GROW_BASIN,
                            work_dir=None)

    # Assert: no normal grid means the catalog is not normalized, whatever domain.grow.normalized says.
    assert options.domain.grow.normalized and raw.record["settings"]["normalized"] is False
    assert raw.record["similarity"]["level"] == "mean annual maximum" and raw.record["normal_grid"] == none
    assert normal.record["settings"]["normalized"] is True and normal.record["similarity"]["level"] == "normal grid ratio"
    assert normal.record["normal_grid"] == wired


def test_grow_refuses_tables_built_at_another_rate() -> None:
    lay = layout.layout(block(GROW_GRID, 8, 4, 3), layout.outside_coverage(box(0, 0, 80, 80), GROW_GRID))
    sites = tables(lay.row_shift, lay.column_shift, 0)
    sites.placement = np.arange(lay.count)
    options = SstOptions(domain={"method": "grow", "experimental": True, "grow": {"rate": 10.0, "homogeneity_simulations": 40, "lattice_km": 4.0}})
    with pytest.raises(ValueError, match="domain.grow.rate"):
        resolve_domain(options, aorc_source=GrowSource(lay, sites), watershed=GROW_BASIN, work_dir=None)


def test_domain_record_has_format_and_version(slam_result: DomainResult, grow_result: DomainResult) -> None:
    assert (DOMAIN_BUILD_FORMAT, DOMAIN_BUILD_VERSION) == ("stochastics.domain-build", "2.0")
    for result in (slam_result, grow_result):
        assert result.record["format"] == DOMAIN_BUILD_FORMAT and result.record["version"] == DOMAIN_BUILD_VERSION
        assert result.record["method"] == result.method
    # the GROW record writer itself carries them, ahead of its earlier keys
    lay = layout.layout(block(GROW_GRID, 8, 4, 3), layout.outside_coverage(box(0, 0, 80, 80), GROW_GRID))
    out = build_mod.record(grow_result.run, lay, basin="fixture", watershed=GROW_BASIN)
    assert list(out)[:3] == ["format", "version", "method"]


def test_a_user_domain_passes_its_polygon_through() -> None:
    polygon = shapely.box(0.0, 0.0, 1.0, 1.0)
    result = resolve_domain(SstOptions(), aorc_source=None, watershed=None, work_dir=None, polygon=polygon)
    assert result.method == "user" and result.polygon is polygon and result.record is None
    with pytest.raises(ValueError, match="polygon"):
        resolve_domain(SstOptions(), aorc_source=None, watershed=None, work_dir=None)


# -- parents ------------------------------------------------------------------------------------------------------

def test_regional_parent_requires_grow(grow_result: DomainResult) -> None:
    with pytest.raises(ValueError, match="domain.method grow"):
        SstOptions(parent={"kind": "regional"})
    options = SstOptions(domain={"method": "grow", "experimental": True}, parent={"kind": "regional"})
    user = DomainResult(method="user", polygon=GROW_BASIN, valid_placement_region=None, record=None)
    with pytest.raises(ValueError, match="domain.method grow"):
        resolve_parent(options, catalog=None, domain=user, basin_index=2.0)
    with pytest.raises(ValueError, match="basin_index or rainfall_curve"):
        resolve_parent(options, catalog=None, domain=grow_result)


def test_regional_parent_quantile_equals_index_times_growth(grow_result: DomainResult) -> None:
    options = SstOptions(domain={"method": "grow", "experimental": True}, parent={"kind": "regional", "regional_family": "GEV"})
    index = 2.75
    parent = resolve_parent(options, catalog=make_kernels().catalog, domain=grow_result, basin_index=index)
    aeps = np.array([0.5, 0.1, 0.02, 0.01, 0.002])
    expected = index * homogeneity.growth_curve("GEV", grow_result.regional, aeps)
    np.testing.assert_allclose(parent.quantile(aeps), expected, rtol=1e-12, atol=0.0)
    assert parent.qualification == "unqualified" and parent.event is not None
    assert parent.record["qualification"] == "unqualified" and parent.record["experimental"] is True
    assert parent.definition.interpretation == "annual_gev"
    assert parent.record["basin_index"] == index and parent.record["basin_index_source"] == "supplied"
    assert parent.record["distribution"] == "GEV"
    selection = parent.record["family_selection"]
    assert selection["rule"] == "gev-fixed" and selection["family"] == "GEV"
    assert "report_only" not in selection or set(selection["report_only"]["z"]) <= set(REGIONAL_CANDIDATES)


# The North Cascades region of Hosking's LMOMENTS package (CASCADES.DAT): record lengths and L-moment ratios of 19 sites.
CASCADES_N = [98, 59, 90, 61, 65, 86, 78, 72, 67, 99, 49, 61, 69, 73, 70, 66, 59, 74, 82]
CASCADES_MEAN = [19.685, 62.580, 40.852, 46.045, 45.021, 31.042, 80.143, 41.305, 30.585, 32.932, 17.560, 69.518, 47.653,
                 102.501, 52.413, 79.696, 44.643, 58.655, 39.024]
CASCADES_LCV = [0.1209, 0.0915, 0.1124, 0.1032, 0.0967, 0.1328, 0.1008, 0.1143, 0.1107, 0.1179, 0.1308, 0.1119, 0.1018,
                0.1025, 0.1054, 0.1174, 0.1115, 0.1003, 0.1046]
CASCADES_T3 = [0.0488, 0.0105, 0.0614, 0.0417, -0.0134, -0.0176, 0.0943, 0.0555, 0.0478, 0.0492, 0.0940, -0.0429, 0.0435,
               0.0182, -0.0224, 0.0124, -0.0346, 0.0446, 0.0128]
CASCADES_T4 = [0.1433, 0.1569, 0.1541, 0.1429, 0.1568, 0.1206, 0.1967, 0.1210, 0.1371, 0.0900, 0.1273, 0.0927, 0.1446,
               0.1047, 0.1664, 0.1317, 0.1032, 0.1450, 0.1583]


def test_the_z_rule_chooses_the_published_cascades_family() -> None:
    # Arrange: the Z printed in CASCADES.OUT (LMOMENTS 3.04, PROGRAM XTEST, 500 simulations): GNO and PE3 are acceptable.
    published = {"GLO": 3.46, "GEV": -2.94, "GNO": -1.51, "PE3": -1.60}

    # Act
    selection = select_regional_family(published)

    # Assert
    assert selection.family == "GNO" and selection.acceptable == ("GNO", "PE3")
    assert selection.rule == "hosking-wallis-z" and selection.critical_value == Z_CRITICAL == 1.64
    assert selection.to_dict()["z"] == published


def test_the_z_rule_on_numerics_simulations_of_the_cascades_region() -> None:
    # Arrange: RMC.Numerics' own Z of the Cascades region (independent sites, 500 simulations).
    from pynumerics.regional import RegionalData, RegionalHomogeneityTest

    data = RegionalData([f"site{i}" for i in range(19)], CASCADES_N, CASCADES_MEAN, CASCADES_LCV, CASCADES_T3, CASCADES_T4)
    z = RegionalHomogeneityTest(data, 500, 12345).z

    # Act
    selection = select_regional_family({name: z[name] for name in REGIONAL_CANDIDATES})

    # Assert: the published choice, and GPA, which the rule does not consider, is left out.
    assert selection.family == "GNO" and set(selection.acceptable) == {"GNO", "PE3"}
    assert "GPA" not in selection.z


def test_the_z_rule_falls_back_to_the_kappa_and_counts_an_unfitted_candidate_as_unacceptable() -> None:
    # Act
    none_fit = select_regional_family({"GLO": 3.1, "GEV": 2.2, "GNO": -1.9, "PE3": -4.0})
    unfitted = select_regional_family({"GLO": 0.4, "GEV": -2.0, "GNO": -2.5})

    # Assert
    assert none_fit.family == "KappaFour" and none_fit.acceptable == ()
    assert unfitted.family == "GLO" and unfitted.unfitted == ("PE3",)
    with pytest.raises(ValueError, match="candidates"):
        select_regional_family({"GLO": 0.4, "GPA": 0.1})
    with pytest.raises(ValueError, match="finite"):
        select_regional_family({"GLO": float("nan")})
    with pytest.raises(ValueError, match="critical_value"):
        select_regional_family({"GLO": 0.4}, critical_value=0.0)


def _drawn_region(family: str, parameters: list[float], seed: int, sites: int = 20, years: int = 60) -> DomainResult:
    """A grown domain whose sites' annual maxima are drawn from one known family, each site at its own index."""
    from pynumerics.distributions import create_distribution

    rng = np.random.default_rng(seed)
    uniforms = rng.random((sites, years))
    scale = rng.uniform(0.5, 2.0, sites)[:, None]
    maxima = np.asarray(create_distribution(family, parameters).inverse_cdf(uniforms.ravel())).reshape(uniforms.shape) * scale
    regional = homogeneity.regional_ratios(homogeneity.site_ratios(maxima))
    return DomainResult("grow", None, None, None, qualification="unqualified", regional=regional, site_maxima=maxima)


REGIONAL_AUTO = SstOptions(domain={"method": "grow", "experimental": True}, parent={"kind": "regional", "regional_family": "auto"},
                           sampling={"rainfall": {"homogeneity_simulations": 200, "seed": 11}})
"""The automatic regional family at 200 simulated regions."""


@pytest.mark.parametrize(("family", "parameters", "chosen"), [
    ("GeneralizedLogistic", [10.0, 2.0, -0.2], "GLO"),
    ("GeneralizedExtremeValue", [10.0, 3.0, -0.1], "GEV"),
])
def test_z_chooses_the_family_a_region_was_drawn_from(family: str, parameters: list[float], chosen: str) -> None:
    # Arrange
    domain = _drawn_region(family, parameters, seed=1)
    index = 3.0

    # Act
    parent = resolve_parent(REGIONAL_AUTO, catalog=None, domain=domain, basin_index=index)

    # Assert
    selection = parent.record["family_selection"]
    assert parent.record["distribution"] == chosen and selection["family"] == chosen
    assert selection["rule"] == "hosking-wallis-z" and selection["acceptable"][0] == chosen
    assert set(selection["z"]) == set(REGIONAL_CANDIDATES) and abs(selection["z"][chosen]) <= Z_CRITICAL
    assert selection["simulation"] == "correlated" and selection["simulations"] == 200 and selection["sites"] == 20
    aeps = np.array([0.5, 0.1, 0.01, 0.001])
    expected = index * homogeneity.growth_curve(chosen, domain.regional, aeps)
    np.testing.assert_allclose(parent.quantile(aeps), expected, rtol=1e-12, atol=0.0)
    # the same seed gives the same Z; independent sites (RMC.Numerics REGTST) reach the same family here
    assert resolve_parent(REGIONAL_AUTO, catalog=None, domain=domain, basin_index=index).record == parent.record
    independent = SstOptions(domain={"method": "grow", "experimental": True}, parent={"kind": "regional", "regional_family": "auto",
                                                                "regional_simulation": "independent"},
                             sampling={"rainfall": {"homogeneity_simulations": 200, "seed": 11}})
    record = resolve_parent(independent, catalog=None, domain=domain, basin_index=index).record["family_selection"]
    assert record["family"] == chosen and record["simulation"] == "independent"


def test_the_default_family_is_the_gev_and_its_z_is_only_reported() -> None:
    # Arrange: a region drawn from the GLO, which Z would choose.
    domain = _drawn_region("GeneralizedLogistic", [10.0, 2.0, -0.2], seed=1)
    options = SstOptions(domain={"method": "grow", "experimental": True}, parent={"kind": "regional"},
                         sampling={"rainfall": {"homogeneity_simulations": 200, "seed": 11}})

    # Act
    parent = resolve_parent(options, catalog=None, domain=domain, basin_index=3.0)

    # Assert: the GEV is fitted all the same; the Z of every candidate is recorded, the GEV's flagged as not acceptable.
    selection = parent.record["family_selection"]
    assert parent.record["distribution"] == "GEV" and selection == {**selection, "rule": "gev-fixed", "family": "GEV"}
    report = selection["report_only"]
    assert set(report["z"]) == set(REGIONAL_CANDIDATES) and report["gev_acceptable"] is (abs(report["z"]["GEV"]) <= Z_CRITICAL)
    assert report["simulations"] == 200 and report["simulation"] == "correlated"
    aeps = np.array([0.5, 0.1, 0.01])
    np.testing.assert_allclose(parent.quantile(aeps), 3.0 * homogeneity.growth_curve("GEV", domain.regional, aeps), rtol=1e-12)


def test_a_region_no_three_parameter_family_fits_takes_the_kappa() -> None:
    # Arrange: sites drawn from a kappa far from the GLO, GEV, GNO and PE3 lines.
    from pynumerics.regional import RegionalGrowthCurve

    domain = _drawn_region("KappaFour", [10.0, 3.0, 0.3, 0.8], seed=2)
    l_cv, t3, t4 = domain.regional

    # Act
    parent = resolve_parent(REGIONAL_AUTO, catalog=None, domain=domain, basin_index=2.0)

    # Assert
    selection = parent.record["family_selection"]
    assert selection["family"] == "KappaFour" and selection["acceptable"] == []
    assert all(abs(z) > Z_CRITICAL for z in selection["z"].values())
    assert parent.annual.type_name == "KappaFour" and parent.record["distribution"] == "KappaFour"
    growth = RegionalGrowthCurve.from_ratios("KAP", l_cv, t3, t4)
    aeps = np.array([0.5, 0.1, 0.01])
    np.testing.assert_allclose(parent.quantile(aeps), 2.0 * growth.growth_factors(1.0 - aeps), rtol=1e-9, atol=0.0)


def test_a_stated_family_runs_no_z_and_auto_needs_the_sites() -> None:
    # Arrange: a domain read back with its ratios only, as a runner's region file holds it.
    drawn = _drawn_region("GeneralizedExtremeValue", [10.0, 3.0, -0.1], seed=1)
    ratios_only = DomainResult("grow", None, None, None, qualification="unqualified", regional=drawn.regional)
    stated = SstOptions(domain={"method": "grow", "experimental": True}, parent={"kind": "regional", "regional_family": "PE3"})

    # Act
    parent = resolve_parent(stated, catalog=None, domain=ratios_only, basin_index=2.0)

    # Assert
    assert parent.record["family_selection"] == {"rule": "stated", "family": "PE3"}
    np.testing.assert_allclose(parent.quantile(0.01), 2.0 * homogeneity.growth_curve("PE3", drawn.regional, np.array([0.01]))[0],
                               rtol=1e-12)
    with pytest.raises(ValueError, match="site_maxima"):
        resolve_parent(REGIONAL_AUTO, catalog=None, domain=ratios_only, basin_index=2.0)


def test_the_basin_index_is_the_mean_annual_maximum_of_the_sst_curve(grow_result: DomainResult) -> None:
    # Arrange
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve

    curve = ExactRainfallFrequencyCurve(TranspositionDepthTable.create(make_kernels(), 1.5), "in")
    options = SstOptions(domain={"method": "grow", "experimental": True}, parent={"kind": "regional", "regional_family": "GEV"})

    # Act
    exact = resolve_parent(options, catalog=None, domain=grow_result, rainfall_curve=curve)
    both = resolve_parent(options, catalog=None, domain=grow_result, basin_index=2.0, rainfall_curve=curve)

    # Assert
    index = curve.annual_maximum_mean()
    assert index > 0.0 and exact.record["basin_index"] == index and exact.record["basin_index_source"] == "exact-sst-curve"
    assert exact.record["basin_index_curve"] == curve.fingerprint
    expected = index * homogeneity.growth_curve("GEV", grow_result.regional, np.array([0.01]))[0]
    assert exact.quantile(0.01) == pytest.approx(expected, rel=1e-12)
    assert both.record["basin_index"] == 2.0 and both.record["basin_index_source"] == "supplied"
    assert both.record["basin_index_exact"] == index
    with pytest.raises(ValueError, match="depth_units"):
        resolve_parent(options, catalog=None, domain=grow_result, rainfall_curve=curve, depth_units="mm")
    with pytest.raises(TypeError, match="rainfall_curve"):
        resolve_parent(options, catalog=None, domain=grow_result, rainfall_curve=curve.measure)
    with pytest.raises(ValueError, match="basin_index"):
        resolve_parent(options, catalog=None, domain=grow_result, basin_index=-1.0)


def test_no_parent_and_a_user_parent() -> None:
    assert resolve_parent(SstOptions(), catalog=None, domain=None) is None
    options = SstOptions(parent={"kind": "user", "user": {"form": "annual", "family": "GeneralizedExtremeValue",
                                                          "parameters": [3.0, 0.8, -0.1]}})
    parent = resolve_parent(options, catalog=make_kernels().catalog, domain=None)
    assert parent.quantile(0.01) == parent.annual.inverse_cdf(0.99)
    aeps = np.array([[0.5, 0.1], [0.01, 0.002]])
    many = parent.quantile(aeps)
    assert many.shape == (2, 2) and many.tolist() == [[parent.quantile(a) for a in row] for row in aeps.tolist()]
    assert parent.definition.interpretation == "annual_gev"
    catalog = make_kernels().catalog
    rate = catalog.operative_arrival_rate
    pot = SstOptions(parent={"kind": "user", "user": {"form": "pot-gpd", "threshold": 1.0, "scale": 0.5, "shape": 0.1, "rate": rate}})
    parent = resolve_parent(pot, catalog=catalog, domain=None)
    assert parent.event.arrival_rate == rate and parent.definition.interpretation == "pot_gpd"
    # the annual law is the Poisson-GPD annual maximum: AEP 1 - exp(-rate S(x))
    x = parent.quantile(0.01)
    survival = (1.0 + 0.1 * (x - 1.0) / 0.5) ** (-1.0 / 0.1)
    assert 1.0 - math.exp(-rate * survival) == pytest.approx(0.01, rel=1e-9)


YEARS_OBSERVED = 12
"""The fitted parent's complete observed years, 2000 to 2011."""


def _original(depths: np.ndarray, *, weights=None) -> tuple[StormCatalog, CatalogObservationHistory]:
    """One storm a year on 1 January, one cell, every exposure the observed years (record-count rate), and its history."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    storms = [CatalogStorm(np.full((3, 1, 1), depth / 3.0, dtype=np.float32), 0, 0, 1.0, datetime(2000 + i, 1, 1), 0, 0,
                           float(depth), float(YEARS_OBSERVED)) for i, depth in enumerate(depths)]
    catalog = StormCatalog(grid, storms, float(YEARS_OBSERVED), 3.0, 1.0,
                           **({} if weights is None else {"selection_weights": weights, "selection_weight_source": "test"}))
    history = CatalogObservationHistory(catalog, [
        CatalogObservationYear(y, "complete", "archive", "one-cell", "complete synthetic year", selection_threshold=1.0)
        for y in range(2000, 2000 + YEARS_OBSERVED)])
    return catalog, history


ASSUMPTIONS = RainfallParentObservationAssumptions(True, True, True, "Synthetic complete stationary independent Poisson-GPD "
                                                                     "observation declaration.")
DEPTHS = np.array([1.2, 1.5, 1.9, 2.4, 3.1, 4.0, 1.35, 2.05, 2.8, 1.62, 5.2, 1.27])
FITTED = {"kind": "catalog-poisson-gpd", "threshold": 1.1, "experimental": True}


def _fit(options: SstOptions, catalog: StormCatalog, history: CatalogObservationHistory, **extra):
    return resolve_parent(options, catalog=catalog, domain=None, history=history, assumptions=ASSUMPTIONS,
                          source_identity="archive", **extra)


def test_the_catalog_poisson_gpd_parent_is_the_fixed_threshold_fitted_parent() -> None:
    catalog, history = _original(DEPTHS)
    parent = _fit(SstOptions(parent=FITTED), catalog, history)
    reference = FixedThresholdRainfallParent(catalog, history, DEPTHS, 1.1, "archive", parent.record["magnitude_definition"],
                                             "in", 1.0, ASSUMPTIONS, experimental=True).source_fit
    assert (parent.fit.scale, parent.fit.shape, parent.fit.effective_arrival_rate) == (reference.scale, reference.shape, 1.0)
    gev = reference.copy_gev_parameters()
    assert parent.annual.parameters.tolist() == [gev[0], gev[1], -gev[2]]
    assert parent.quantile(0.01) == pytest.approx(reference.annual_quantile(0.01), rel=1e-12)
    # every storm is above the threshold, so the counted rate is the catalog's and the event law resolves at it
    assert parent.event is not None and parent.event.arrival_rate == catalog.operative_arrival_rate
    assert parent.qualification == FixedThresholdRainfallParent.QUALIFICATION_STATUS
    assert parent.record["experimental"] is True and parent.record["magnitudes"].startswith("the source basin-average depth")
    assert parent.record["depth_units"] == "in" and parent.record["storms"] == DEPTHS.size
    # a threshold above some storms counts fewer: the rate is no longer the catalog's and no event law is resolved
    higher = _fit(SstOptions(parent={**FITTED, "threshold": 1.3}), catalog, history)
    assert higher.fit.storm_count == 10 and higher.event is None


def test_the_fitted_parent_is_refused_without_its_opt_in_threshold_and_record_count_catalog() -> None:
    catalog, history = _original(DEPTHS)
    with pytest.raises(ValueError, match="experimental"):
        _fit(SstOptions(parent={"kind": "catalog-poisson-gpd", "threshold": 1.1}), catalog, history)
    with pytest.raises(ValueError, match="parent.threshold"):
        _fit(SstOptions(parent={"kind": "catalog-poisson-gpd", "experimental": True}), catalog, history)
    with pytest.raises(ValueError, match="parent.threshold"):
        SstOptions(parent={"kind": "user", "threshold": 1.0, "user": {"form": "annual", "family": "Gumbel", "parameters": [1, 2]}})
    with pytest.raises(ValueError, match="calibrated"):
        _fit(SstOptions(parent=FITTED), catalog.with_arrival_rate(2.0, "calibrated"), history)
    weighted, weighted_history = _original(DEPTHS, weights=np.linspace(1.0, 2.0, DEPTHS.size))
    with pytest.raises(ValueError, match="selection-weighted"):
        _fit(SstOptions(parent=FITTED), weighted, weighted_history)
    with pytest.raises(ValueError, match="history"):
        resolve_parent(SstOptions(parent=FITTED), catalog=catalog, domain=None, assumptions=ASSUMPTIONS, source_identity="archive")
    with pytest.raises(ValueError, match="storm 2"):
        _fit(SstOptions(parent=FITTED), catalog, history, magnitudes=np.where(np.arange(DEPTHS.size) == 2, -1.0, DEPTHS),
             magnitude_definition="supplied")
    with pytest.raises(ValueError, match="magnitude_definition"):
        _fit(SstOptions(parent=FITTED), catalog, history, magnitudes=DEPTHS)
    with pytest.raises(ValueError, match="one depth per catalog storm"):
        _fit(SstOptions(parent=FITTED), catalog, history, magnitudes=DEPTHS[:5], magnitude_definition="supplied")


def _several_a_year(depths: np.ndarray, years: int = YEARS_OBSERVED) -> tuple[StormCatalog, CatalogObservationHistory]:
    """Storms cycling through the observed years (several a year), one cell, every exposure the observed years, and its history."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    storms = [CatalogStorm(np.full((3, 1, 1), depth / 3.0, dtype=np.float32), 0, 0, 1.0,
                           datetime(1980 + i % years, 1 + (i // years) % 12, 1), 0, 0, float(depth),
                           float(years)) for i, depth in enumerate(depths)]
    catalog = StormCatalog(grid, storms, float(years), 3.0, 1.0)
    history = CatalogObservationHistory(catalog, [
        CatalogObservationYear(y, "complete", "archive", "one-cell", "complete synthetic year", selection_threshold=0.5)
        for y in range(1980, 1980 + years)])
    return catalog, history


def test_the_score_test_chooses_the_fitted_parents_threshold_and_records_its_path() -> None:
    from stochastics.transposition.threshold import score_test_threshold

    # Arrange: 45 years of storms, uniform depths below 1.5 in and a GPD above it, eight a year
    rng = np.random.default_rng(4)
    depths = np.round(np.r_[rng.uniform(0.6, 1.5, 180), 1.5 + rng.pareto(5.0, 180) * 2.0], 2)
    catalog, history = _several_a_year(depths, 45)
    candidates = [0.7, 1.0, 1.5, 2.0, 2.5]
    options = SstOptions(parent={"kind": "catalog-poisson-gpd", "threshold": "score-test", "threshold_candidates": candidates,
                                 "experimental": True})

    # Act
    parent = _fit(options, catalog, history)

    # Assert: the threshold is the selector's on the storms blocked by year, and the fit is the stated fit at it
    blocks = [i % 45 for i in range(depths.size)]
    expected = score_test_threshold(depths, blocks, candidates, bin_width=0.01, block_count=45)
    assert expected.threshold is not None and expected.threshold >= 1.5
    assert parent.record["threshold"] == expected.threshold
    assert parent.record["threshold_selection"] == expected.to_dict()
    stated = _fit(SstOptions(parent={**FITTED, "threshold": expected.threshold}), catalog, history)
    assert (parent.fit.scale, parent.fit.shape) == (stated.fit.scale, stated.fit.shape)
    assert options.to_dict()["parent"]["threshold_candidates"] == candidates


def test_the_score_test_threshold_is_refused_without_candidates_or_when_none_passes() -> None:
    with pytest.raises(ValueError, match="threshold_candidates"):
        SstOptions(parent={"kind": "catalog-poisson-gpd", "threshold": "score-test", "experimental": True})
    with pytest.raises(ValueError, match="ascending"):
        SstOptions(parent={"kind": "catalog-poisson-gpd", "threshold": "score-test", "threshold_candidates": [2.0, 1.0]})
    with pytest.raises(ValueError, match="whole number of 0.01"):
        SstOptions(parent={"kind": "catalog-poisson-gpd", "threshold": "score-test", "threshold_candidates": [1.0, 2.005]})
    with pytest.raises(ValueError, match="only with parent.threshold score-test"):
        SstOptions(parent={"kind": "catalog-poisson-gpd", "threshold": 1.0, "threshold_candidates": [1.0, 2.0]})
    with pytest.raises(ValueError, match="or 'score-test'"):
        SstOptions(parent={"kind": "catalog-poisson-gpd", "threshold": "auto"})
    # A two-regime sample that no low candidate fits as one GPD, tested only at the low candidates
    rng = np.random.default_rng(8)
    depths = np.round(np.r_[rng.uniform(0.6, 1.0, 300), 1.0 + rng.pareto(2.0, 300) * 0.3], 2)
    catalog, history = _several_a_year(depths, 45)
    options = SstOptions(parent={"kind": "catalog-poisson-gpd", "threshold": "score-test", "threshold_candidates": [0.6, 0.7, 0.8],
                                 "experimental": True})
    with pytest.raises(ValueError, match="no candidate reaches p 0.1"):
        _fit(options, catalog, history)


# -- uncertainty --------------------------------------------------------------------------------------------------

def test_uncertainty_resolves_and_records_the_opt_in() -> None:
    assert resolve_uncertainty(SstOptions()).method == "storm-rate"
    assert resolve_uncertainty(SstOptions()).qualification == "graded-sst-storm-rate-aep-0.95-0.05"
    # The annual-beta band (and its order-statistics spelling) is the annual-scale Beta, not the event-scale parity reference.
    for name in ("annual-beta", "order-statistics"):
        assert resolve_uncertainty(SstOptions(uncertainty={"method": name})).qualification == "unqualified-annual-order-statistic-beta"
    bootstrap = resolve_uncertainty(SstOptions(uncertainty={"method": "bootstrap"}))
    assert bootstrap.experimental is False and bootstrap.qualification == "unqualified-rainfall-bootstrap"
    with pytest.raises(ValueError, match="experimental"):
        SstOptions(uncertainty={"method": "jackknife"})
    jackknife = resolve_uncertainty(SstOptions(uncertainty={"method": "jackknife", "experimental": True}))
    assert jackknife.experimental is True and jackknife.record == {"method": "jackknife", "experimental": True,
                                                                     "qualification": "unqualified-rainfall-jackknife"}


def test_the_pooled_catalog_parent_is_the_basin_parent_of_the_pairs():
    # Arrange
    from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
    from stochastics.transposition.basin_parent import fit_basin_parent

    kernels = parametric_kernels()
    options = SstOptions.from_dict({"critical_duration_hours": CRITICAL_DURATION_HOURS,
                                    "parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}})
    fit = fit_basin_parent(kernels, threshold=1.0, depth_units="mm", critical_duration_hours=CRITICAL_DURATION_HOURS)

    # Act
    parent = resolve_parent(options, catalog=kernels.catalog, domain=None, kernels=kernels, depth_units="mm")

    # Assert: the definition, annual law and record are the fit's; the event law binds the re-rated catalog
    assert parent.kind == "catalog-pooled-gpd" and parent.fit == fit
    assert parent.definition.to_dict() == fit.definition().to_dict()
    assert parent.annual.inverse_cdf(0.99) == fit.annual_distribution().inverse_cdf(0.99)
    assert parent.event.threshold == 1.0 and parent.event.arrival_rate == fit.rate
    assert parent.record["storm_rate"] == fit.operative_storm_rate and parent.record["below_threshold"] == "empirical"
    assert parent.record["basin_parent"]["method"] == "basin-parent"
    with pytest.raises(ValueError, match="needs catalog and kernels"):
        resolve_parent(options, catalog=kernels.catalog, domain=None)
    seasonal = SstOptions.from_dict({"critical_duration_hours": CRITICAL_DURATION_HOURS,
                                     "parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0, "season": "seasonal"}})
    with pytest.raises(ValueError, match="two seasons"):
        resolve_parent(seasonal, catalog=kernels.catalog, domain=None, kernels=kernels, depth_units="mm")
    unset = SstOptions.from_dict({"parent": {"kind": "catalog-pooled-gpd"}})
    with pytest.raises(ValueError, match="needs parent.threshold"):
        resolve_parent(unset, catalog=kernels.catalog, domain=None, kernels=kernels)


def test_the_seasonal_pooled_parent_takes_stated_change_points():
    # Arrange
    from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
    from stochastics.transposition.basin_parent import fit_basin_parent

    kernels = parametric_kernels()
    document = {"critical_duration_hours": CRITICAL_DURATION_HOURS,
                "parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0, "season": "seasonal",
                           "change_points": [100, 250]}}
    fit = fit_basin_parent(kernels, threshold=1.0, depth_units="mm", season="seasonal", change_points=(100, 250),
                           critical_duration_hours=CRITICAL_DURATION_HOURS)

    # Act
    options = SstOptions.from_dict(document)
    parent = resolve_parent(options, catalog=kernels.catalog, domain=None, kernels=kernels, depth_units="mm")

    # Assert: the points reach the fit, which records them as stated; the options round-trip them
    assert options.parent.change_points == (100, 250)
    assert parent.fit == fit and parent.fit.change_point_rule == "stated"
    assert SstOptions.from_dict(options.to_dict()).parent == options.parent
    with pytest.raises(ValueError, match="parent.change_points"):
        SstOptions(parent={"kind": "catalog-pooled-gpd", "threshold": 1.0, "change_points": [100, 250]})
    with pytest.raises(ValueError, match="parent.change_points"):
        SstOptions(parent={"kind": "catalog-pooled-gpd", "threshold": 1.0, "season": "seasonal",
                           "change_points": [250, 100]})
    with pytest.raises(ValueError, match="parent.change_points"):
        SstOptions(parent={"kind": "catalog-pooled-gpd", "threshold": 1.0, "season": "seasonal",
                           "change_points": [100]})


def test_the_storm_rate_default_is_refused_at_load_under_the_coupled_count_law() -> None:
    coupled = {"arrivals": {"process": "water-year-coupled"}}
    with pytest.raises(ValueError, match="annual-beta or bootstrap"):
        resolve_uncertainty(SstOptions.from_dict(coupled))
    assert resolve_uncertainty(SstOptions.from_dict(coupled | {"uncertainty": {"method": "annual-beta"}})).method == "annual-beta"
