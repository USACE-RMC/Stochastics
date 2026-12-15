"""Recipe slices: a planned cloud-compute run is the whole run, bit for bit.

A cloud-compute run decides once. The planner generates the whole recipe at one master seed (the layout of its mode),
writes it, and cuts its rows into slice files; every event job reads its slice and the recipe's side tables and takes
its rows; the fan-in joins the jobs' responses with the whole recipe. These tests plan every family and mode the
generators write (Mode 1 and Mode 2 in all three modes with knowledge sources, copula-linked and seasonal
secondaries; every fixed-quota storm-transposition design and every event sampler, with catalog and rate knowledge
uncertainty; the chain designs, horizons and event windows, with record knowledge uncertainty) and prove:

- the slices' rows, concatenated, are the recipe's rows bit for bit, the recipe fingerprint is unchanged, and the
  slices rebuild the recipe's own chunks under their recorded content digests;
- every job reads exactly its rows (one row, or one chain), with the recipe's manifest and side tables;
- the forcing a job materializes from its rows equals the forcing the whole run materializes;
- the fan-in over the jobs' responses is the whole run's event table and assembled curves, absent jobs included;
- and the refusals: a missing, altered or misnumbered slice, another recipe, a split chain, a rows view where the
  whole run is needed, an oversized single chunk, and every retired per-event identifier.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from apply import test_secondary_apply as secondary_tests
from kernel_cases import NAMES, PARAMETRIC_BAND_ENDS, parametric_parent
from pynumerics.distributions import Uniform
from recipe import test_chain_drivers as chains_tests
from recipe import test_rainfall_generator as rainfall_tests
from recipe import test_rainfall_knowledge_generator as knowledge_tests
from recipe import test_volume_generator as volume_tests
from recipe.test_sst_generators import Bound, _fixture_sampler

from stochastics.catalog.bootstrap import PoissonRateSource, StormCatalogSource
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import from_weight_scope
from stochastics.postprocess.table import EventTable
from stochastics.recipe import EventStatus, Recipe, RecipeRows, RecipeValidationError
from stochastics.recipe.parquet import MANIFEST_FILE, read_recipe, write_recipe
from stochastics.recipe.secondaries import SeasonalSecondary, add_secondaries
from stochastics.recipe.slices import (
    DEFAULT_EVENTS_PER_SLICE,
    PLANNER_ROW_LIMIT,
    SLICE_INDEX_CONTRACT,
    SLICE_INDEX_FILE,
    SliceIndex,
    check_plan_size,
    job_rows_of,
    join_slices,
    read_job,
    read_slice,
    read_slice_index,
    write_slices,
)
from stochastics.recipe.sst import (
    generate_sst_annual_maxima,
    generate_sst_fixed_quota,
    generate_sst_iid,
    generate_sst_parent_events,
)
from stochastics.responses import ResponseMetadata, ResponseStatus, ResponseTable, RoutedResponses
from stochastics.sampling import parent_strata as sst_parent
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import (
    EnumeratedDepthDesign,
    ParametricTranspositionDesign,
    UniformTranspositionDesign,
)

TARGET = {"outlet/peak": {"units": "cfs", "harvest": "peak"}}
"""The one routed target of the toy responses."""


def _fixed_quota(design_name: str, **changes: object) -> Recipe:
    """A fixed-quota storm-transposition recipe of one of the designs."""
    b = _bound()
    parent, _, hours = parametric_parent(b)  # type: ignore[arg-type]
    ends = PARAMETRIC_BAND_ENDS
    strata = MagnitudeStratification(min_aep=0.01, max_aep=0.9, number_of_bins=3, scale="uniform",
                                     rule="uniform_in_probability")
    importance = MagnitudeStratification(min_aep=0.001, max_aep=0.9, number_of_bins=3, scale="normal",
                                         rule="importance_weighted")
    designs = {"uniform": (UniformTranspositionDesign(2), 1.0),
               "enumerated": (EnumeratedDepthDesign(2, 0.5, 0.5), 1.0),
               "parametric": (ParametricTranspositionDesign(parent, "mm", ends, pattern_pairing="rank-band"), hours),
               "parent-strata": (ParametricTranspositionDesign(parent, "mm", ends, magnitude=strata, pattern_pairing="rank-band"), hours),
               "parent-strata-importance": (ParametricTranspositionDesign(parent, "mm", ends, magnitude=importance,
                                                                          pattern_depth_exponent=1.0, pattern_pairing="rank-band"), hours)}
    design, duration = designs[design_name]
    kwargs: dict = dict(grid=b.grid(duration), events_per_stratum=5, master_seed=31)
    kwargs.update(changes)
    return generate_sst_fixed_quota(design, b.catalog, b.kernels, **kwargs)  # type: ignore[arg-type]


def _same(left: object, right: object) -> bool:
    """Return whether two arrays are equal, floats by their bits."""
    a, b = np.asarray(left), np.asarray(right)
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return a.shape == b.shape and a.astype(np.float64).tobytes() == b.astype(np.float64).tobytes()
    return a.shape == b.shape and a.tolist() == b.tolist()


# -- the planned families ----------------------------------------------------------------------------------------

_BOUND: list[Bound] = []


def _bound() -> Bound:
    """The first kernels-fixture case, bound once."""
    if not _BOUND:
        _BOUND.append(Bound(NAMES[0]))
    return _BOUND[0]


def _storm_year_source() -> StormCatalogSource:
    """The year-block bootstrap over the fixture's storm years alone (the small fixture catalog spans a long record,
    so a complete-record resample would often draw no storm, which the designs refuse)."""
    return StormCatalogSource(sorted({storm.storm_date.year for storm in _bound().catalog.storms}))


def _parent_sampler() -> object:
    """A three-bin parent-strata sampler over the fixture's IID sampler."""
    return sst_parent.create_parent_sampler(_fixture_sampler(), sst_parent.make_stratification(number_of_bins=3))


def _secondaries(mode: str, realizations: int = 1, secondary_mode: str = "default") -> Recipe:
    """A volume-frequency primary with a copula-linked and two seasonal secondaries."""
    return secondary_tests._recipe(mode, realizations, secondary_mode)[0]


def _daily_grid() -> object:
    """The daily ten-step grid of the secondary apply tests, for a rainfall primary."""
    from stochastics.recipe import GridDeclaration

    return GridDeclaration(24.0, 10, 48.0)


def _daily_curve() -> object:
    """A uniform depth curve at the daily grid's two-day critical duration."""
    from pynumerics.distributions import Uniform

    from stochastics.frequency.curve import FrequencyCurve

    return FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 48.0)


def _daily_patterns() -> object:
    """One rainfall pulse on the daily grid."""
    from stochastics.patterns import PreparedStormPatterns

    base = rainfall_tests.prepared()
    return PreparedStormPatterns(_daily_grid(), base.units, [[[1.0, 1.0] + [0.0] * 8]], pattern_keys=["pulse"],
                                 weights=[1.0], eligible_months=[[True] * 12])


PLANS: dict[str, Callable[[], Recipe]] = {
    # Mode 1 (volume frequency).
    "mode1-point": lambda: volume_tests.generate(),
    "mode1-point-importance": lambda: volume_tests.generate(
        magnitude=MagnitudeStratification(.01, .9, 3, "normal", "importance_weighted"), events_per_bin=5),
    "mode1-full-uncertainty": lambda: volume_tests.generate(curve=volume_tests.curve(uncertain=True),
                                                            mode="FullUncertainty", realizations=5),
    "mode1-predictive": lambda: volume_tests.generate(curve=volume_tests.curve(uncertain=True), mode="Predictive"),
    "mode1-secondaries-point": lambda: _secondaries("PointEstimate"),
    "mode1-secondaries-predictive": lambda: _secondaries("Predictive"),
    "mode1-secondaries-full-uncertainty": lambda: _secondaries("FullUncertainty", 3),
    # Mode 2 (rainfall frequency).
    "mode2-point": lambda: rainfall_tests.generate(),
    "mode2-full-uncertainty": lambda: knowledge_tests.generate(),
    "mode2-predictive": lambda: knowledge_tests.generate(mode="Predictive", realizations=None,
                                                        per_event_seam=True),
    "mode2-seasonal-secondary": lambda: add_secondaries(
        rainfall_tests.generate(events_per_bin=3, grid=_daily_grid(), patterns=_daily_patterns().summary,
                                units=_daily_patterns().units, curve=_daily_curve()),
        [SeasonalSecondary(secondary_tests.CREEK, "block", secondary_tests._record(), block_steps=2)]),
    # Storm transposition: every fixed-quota design, with catalog and rate knowledge uncertainty.
    **{f"sst-{name}": (lambda name=name: _fixed_quota(name))
       for name in ("uniform", "enumerated", "parametric", "parent-strata", "parent-strata-importance")},
    "sst-uniform-full-uncertainty": lambda: _fixed_quota("uniform", mode="FullUncertainty", realizations=3),
    "sst-uniform-catalog-uncertainty": lambda: _fixed_quota("uniform", mode="FullUncertainty", realizations=3,
                                                            catalog_uncertainty=_storm_year_source()),
    "sst-parametric-rate-uncertainty": lambda: _fixed_quota("parametric", mode="FullUncertainty", realizations=3,
                                                            rate_uncertainty=PoissonRateSource(Uniform(5.0, 10.0))),
    "sst-uniform-predictive": lambda: _fixed_quota("uniform", mode="Predictive", knowledge_groups=5,
                                                   catalog_uncertainty=_storm_year_source()),
    # Storm transposition: the event samplers.
    "sst-iid-events": lambda: generate_sst_iid(_fixture_sampler(), grid=_bound().grid(2.0), master_seed=17,
                                               events=23),
    "sst-iid-years": lambda: generate_sst_iid(_fixture_sampler(), grid=_bound().grid(2.0), master_seed=17, years=9),
    "sst-annual-maxima": lambda: generate_sst_annual_maxima(_fixture_sampler(), below_threshold="zero-event",
                                                            grid=_bound().grid(2.0), master_seed=17, years=11),
    "sst-parent-iid-years": lambda: generate_sst_parent_events(_parent_sampler(), weight_scope="iid-event",
                                                               grid=_bound().grid(2.0), master_seed=8, years=7),
    "sst-parent-annual": lambda: generate_sst_parent_events(_parent_sampler(), weight_scope="annual-maximum",
                                                            grid=_bound().grid(2.0), master_seed=8, events=12),
    "sst-parent-fixed-quota": lambda: generate_sst_parent_events(_parent_sampler(), weight_scope="fixed-quota-event",
                                                                 grid=_bound().grid(2.0), master_seed=8, events=12),
    "sst-parent-fixed-quota-annual": lambda: generate_sst_parent_events(
        _parent_sampler(), weight_scope="fixed-quota-annual", grid=_bound().grid(2.0), master_seed=8, events=12),
    # Chains: event windows and horizons, with record knowledge uncertainty.
    "chain-inflow-windows": lambda: chains_tests.inflow_windows(),
    "chain-inflow-horizons": lambda: chains_tests.inflow_windows(structure="horizons", window_steps=None, months=None,
                                                                 horizon_years=2, method="stationary",
                                                                 block_steps=None, mean_block_steps=6.0),
    "chain-continuous": lambda: chains_tests.continuous(),
    "chain-continuous-full-uncertainty": lambda: chains_tests.continuous(mode="FullUncertainty", realizations=3,
                                                                         record_uncertainty=True),
    "chain-inflow-predictive": lambda: chains_tests.inflow_windows(mode="Predictive", record_uncertainty=True),
}
"""Every planned run: a builder of the whole recipe the planner writes."""

_BUILT: dict[str, Recipe] = {}


def _recipe(name: str) -> Recipe:
    """The whole recipe of a plan, built once per session."""
    if name not in _BUILT:
        _BUILT[name] = PLANS[name]()
    return _BUILT[name]


def _plan(tmp_path: Path, recipe: Recipe, **options: object) -> tuple[Path, Path, SliceIndex]:
    """Write a plan: the recipe directory, then its slices (three jobs per slice unless given)."""
    folder, slices = tmp_path / "plan" / "recipe", tmp_path / "plan" / "slices"
    write_recipe(folder, recipe)
    job = job_rows_of(recipe)
    options.setdefault("events_per_slice", 3 * job)
    return folder, slices, write_slices(recipe, slices, **options)


def _responses(recipe: Recipe, rows: Recipe | None = None) -> RoutedResponses:
    """Toy responses of a recipe's rows (or of a view's): a value read from each routed row's own decisions."""
    events = (rows or recipe).events()
    names = events.names
    column = next((n for n in ("target", "basin_average_depth", "magnitude", "scale_factor") if n in names), None)
    if column is not None:
        value = np.asarray(events[column], dtype=np.float64)
    else:  # a chain row: its own chain reference and window start
        chain = next(n for n in names if n.startswith("chain__"))
        value = np.asarray(events[chain], dtype=np.float64) + (np.asarray(events["event_start"]) % 997) / 997.0
    routed = events["status"] == EventStatus.ROUTE
    columns = {"event_index": events["event_index"], "realization_id": events["realization_id"],
               "target_id": np.array(["outlet/peak"] * events.rows, dtype=object),
               "value": np.where(routed, value, np.nan),
               "status": np.where(routed, ResponseStatus.ROUTED, ResponseStatus.NOT_ROUTED).astype(np.int8)}
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="test", model_identity="a" * 64,
                                targets=TARGET, generator="stochastics", generator_version="0.3.0")
    return RoutedResponses(metadata, ResponseTable(columns))


def _merged(recipe: Recipe, parts: list[RoutedResponses]) -> RoutedResponses:
    """One response table from the jobs' tables, in any order."""
    columns = {name: np.concatenate([part.table[name] for part in parts]) for name in parts[0].table.names}
    return RoutedResponses(parts[0].metadata, ResponseTable(columns))


# -- slices are the recipe -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(PLANS))
def test_the_slices_are_the_recipe_rows_bit_for_bit(tmp_path: Path, name: str) -> None:
    # Arrange
    recipe = _recipe(name)

    # Act
    folder, slices, index = _plan(tmp_path, recipe)
    declared = read_recipe(folder, events=False)
    joined = join_slices(slices, recipe=declared)

    # Assert: the rows, the fingerprint, the recorded chunk digests and the index's own layout.
    whole, rebuilt = recipe.events(), joined.events()
    assert whole.names == rebuilt.names
    assert all(_same(whole[c], rebuilt[c]) for c in whole.names)
    assert joined.fingerprint == recipe.fingerprint == index.recipe_fingerprint
    assert [c.content_sha256 for c in joined.chunks] == [r.content_sha256 for r in declared.manifest.chunks]
    assert not declared.materialized and declared.fingerprint == recipe.fingerprint
    assert index.events == whole.rows and index.routed == int(np.count_nonzero(whole["status"] == 0))
    assert read_slice_index(slices) == index
    for record in index.slices:
        rows = slice(record.first_event, record.last_event + 1)
        assert (record.realization_first, record.realization_last) == \
            (int(whole["realization_id"][rows].min()), int(whole["realization_id"][rows].max()))


@pytest.mark.parametrize("name", list(PLANS))
def test_every_job_reads_exactly_its_rows(tmp_path: Path, name: str) -> None:
    # Arrange
    recipe = _recipe(name)
    folder, slices, index = _plan(tmp_path, recipe, first_job_number=1)
    declared = read_recipe(folder, events=False)
    whole = recipe.events()

    # Act
    views = [read_job(slices, index.job_of(number), recipe=declared, index=index)
             for number in range(1, index.jobs + 1)]

    # Assert: a view is the whole run's rows under the whole run's manifest and side tables.
    expected_rows = job_rows_of(recipe)
    for job, view in enumerate(views):
        start, stop = job * expected_rows, min((job + 1) * expected_rows, whole.rows)
        assert isinstance(view, RecipeRows) and (view.start, view.stop) == (start, stop)
        assert view.fingerprint == recipe.fingerprint
        assert view.realizations.content_sha256 == recipe.realizations.content_sha256
        assert view.chains.content_sha256 == recipe.chains.content_sha256
        part = view.events()
        assert all(_same(part[c], whole[c][start:stop]) for c in whole.names)
    if recipe.manifest.design.startswith("chain-"):
        from stochastics.apply.chains import chain_groups

        groups = chain_groups(recipe)
        assert len(views) == len(groups)
        for view, group in zip(views, groups, strict=True):
            assert sorted(view.events()["event_index"].tolist()) == sorted(group.event_indices.tolist())


def test_a_full_uncertainty_slice_crosses_realizations(tmp_path: Path) -> None:
    # Arrange: five realizations of four rows, sliced by three rows.
    recipe = _recipe("mode1-full-uncertainty")

    # Act
    _, _, index = _plan(tmp_path, recipe, events_per_slice=3)

    # Assert
    assert any(r.realization_first != r.realization_last for r in index.slices)


def test_the_default_slice_is_a_thousand_rows_of_whole_jobs(tmp_path: Path) -> None:
    # Arrange: a horizon of two years (two rows), and one-row events.
    horizons, events = _recipe("chain-inflow-horizons"), _recipe("mode1-point")

    # Act
    by_chain = write_slices(horizons, tmp_path / "a")
    by_row = write_slices(events, tmp_path / "b")

    # Assert
    assert DEFAULT_EVENTS_PER_SLICE == 1000
    assert (by_chain.rows_per_job, by_chain.events_per_slice) == (2, 1000)
    assert (by_row.rows_per_job, by_row.events_per_slice) == (1, 1000)
    assert len(by_row.slices) == 1 and by_row.jobs == events.events().rows


def test_rows_per_job_groups_rows_and_never_splits_a_chain(tmp_path: Path) -> None:
    # Arrange
    events, horizons = rainfall_tests.generate(events_per_bin=5), _recipe("chain-inflow-horizons")

    # Act
    index = write_slices(events, tmp_path / "a", rows_per_job=3, events_per_slice=6)

    # Assert
    assert (index.jobs, index.job_rows(1), index.job_rows(index.jobs - 1)[1]) == \
        (-(-events.events().rows // 3), (3, 6), events.events().rows)
    assert job_rows_of(horizons, 4) == 4
    with pytest.raises(RecipeValidationError) as error:
        job_rows_of(horizons, 3)
    assert error.value.code == "slice-groups"
    with pytest.raises(RecipeValidationError) as error:
        write_slices(events, tmp_path / "b", rows_per_job=3, events_per_slice=4)
    assert error.value.code == "slices"


def test_slicing_is_deterministic(tmp_path: Path) -> None:
    # Arrange
    recipe = _recipe("sst-uniform-full-uncertainty")

    # Act
    write_slices(recipe, tmp_path / "a", events_per_slice=7)
    write_slices(recipe, tmp_path / "b", events_per_slice=7)

    # Assert
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert files == sorted(p.name for p in (tmp_path / "b").iterdir())
    assert all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files)


# -- the forcing a job materializes -----------------------------------------------------------------------------

def _rainfall_forcing(recipe: Recipe, rows: Recipe, prepared: object) -> dict[int, np.ndarray]:
    """Every routed row's materialized Mode 2 forcing."""
    from stochastics.apply import write_rainfall_event

    out = {}
    events = rows.events()
    for index, status in zip(events["event_index"].tolist(), events["status"].tolist(), strict=True):
        if status == EventStatus.ROUTE:
            buffer = np.empty((prepared.units.rows, recipe.manifest.grid.window_steps))  # type: ignore[attr-defined]
            write_rainfall_event(rows, int(index), prepared, buffer)  # type: ignore[arg-type]
            out[int(index)] = buffer
    return out


def _volume_forcing(recipe: Recipe, rows: Recipe, prepared: object) -> dict[int, np.ndarray]:
    """Every routed row's materialized Mode 1 primary inflows."""
    from stochastics.apply.hydrograph import write_volume_event

    out = {}
    events = rows.events()
    for index, status in zip(events["event_index"].tolist(), events["status"].tolist(), strict=True):
        if status == EventStatus.ROUTE:
            buffer = np.empty(recipe.manifest.grid.window_steps)
            write_volume_event(rows, int(index), prepared, buffer)  # type: ignore[arg-type]
            out[int(index)] = buffer
    return out


@pytest.mark.parametrize(("name", "forcing", "prepared"), [
    ("mode2-point", _rainfall_forcing, rainfall_tests.prepared),
    ("mode2-full-uncertainty", _rainfall_forcing, knowledge_tests._prepared),
    ("mode2-predictive", _rainfall_forcing, knowledge_tests._prepared),
    ("mode1-point", _volume_forcing, volume_tests.prepared),
    ("mode1-full-uncertainty", _volume_forcing, volume_tests.prepared),
    ("mode1-predictive", _volume_forcing, volume_tests.prepared),
])
def test_a_job_materializes_the_whole_runs_forcing(tmp_path: Path, name: str, forcing: Callable, prepared: Callable
                                                   ) -> None:
    # Arrange
    recipe = _recipe(name)
    folder, slices, index = _plan(tmp_path, recipe)
    declared, patterns = read_recipe(folder, events=False), prepared()

    # Act
    jobs: dict[int, np.ndarray] = {}
    for job in range(index.jobs):
        jobs.update(forcing(recipe, read_job(slices, job, recipe=declared, index=index), patterns))
    whole = forcing(recipe, recipe, patterns)

    # Assert
    assert jobs.keys() == whole.keys() and whole
    assert all(_same(jobs[e], whole[e]) for e in whole)


@pytest.mark.parametrize("name", ["mode1-secondaries-point", "mode1-secondaries-predictive",
                                  "mode1-secondaries-full-uncertainty",
                                  "mode2-seasonal-secondary"])
def test_a_job_materializes_the_whole_runs_secondary_inflows(tmp_path: Path, name: str) -> None:
    # Arrange
    from stochastics.apply.secondaries import (
        secondary_sources,
        write_copula_secondary_event,
        write_seasonal_secondary_event,
    )

    recipe = _recipe(name)
    folder, slices, index = _plan(tmp_path, recipe)
    declared = read_recipe(folder, events=False)
    window = recipe.manifest.grid.window_steps
    record, prepared = secondary_tests._record(), secondary_tests._prepared()
    columns = {secondary_tests.CREEK: 0, secondary_tests.BROOK: 1}

    def inflows(rows: Recipe) -> dict[tuple[str, int], np.ndarray]:
        """Every routed row's secondary inflows."""
        out = {}
        events = rows.events()
        for token, option in secondary_sources(recipe).items():
            for index_, status in zip(events["event_index"].tolist(), events["status"].tolist(), strict=True):
                if status != EventStatus.ROUTE:
                    continue
                buffer = np.empty(window)
                if option == "copula-linked":
                    write_copula_secondary_event(rows, int(index_), token, prepared, buffer)
                else:
                    series = np.ascontiguousarray(record.features[:, columns[token]])
                    write_seasonal_secondary_event(rows, int(index_), token, series, buffer,
                                                   record=record)
                out[(token, int(index_))] = buffer
        return out

    # Act
    jobs: dict = {}
    for job in range(index.jobs):
        jobs.update(inflows(read_job(slices, job, recipe=declared, index=index)))
    whole = inflows(recipe)

    # Assert
    assert jobs.keys() == whole.keys() and whole
    assert all(_same(jobs[k], whole[k]) for k in whole)


@pytest.mark.parametrize("name", ["chain-inflow-windows", "chain-inflow-horizons", "chain-continuous",
                                  "chain-continuous-full-uncertainty", "chain-inflow-predictive"])
def test_a_chain_job_gathers_the_whole_runs_chain(tmp_path: Path, name: str) -> None:
    # Arrange
    from stochastics.apply.chains import chain_groups, gather_chain

    recipe = _recipe(name)
    record = chains_tests.met_record()
    folder, slices, index = _plan(tmp_path, recipe)
    declared = read_recipe(folder, events=False)

    # Act / Assert: each job's one chain gathers what the whole run's chain gathers.
    for job, group in enumerate(chain_groups(recipe)):
        view = read_job(slices, job, recipe=declared, index=index)
        (own,) = chain_groups(view)
        options = {} if name.startswith("chain-continuous") else dict(names="flow", features="flow", series="flow")
        mine, theirs = gather_chain(view, record, own, **options), gather_chain(recipe, record, group, **options)
        assert own.event_indices.tolist() == group.event_indices.tolist()
        assert _same(mine.source_indices, theirs.source_indices)
        assert all(_same(mine.values[k], theirs.values[k]) for k in theirs.values)


def test_a_storm_transposition_job_writes_the_whole_runs_hyetograph(tmp_path: Path) -> None:
    # Arrange
    recipe, kernels = _recipe("sst-parametric"), _bound().kernels
    folder, slices, index = _plan(tmp_path, recipe)
    declared = read_recipe(folder, events=False)

    def hyetographs(rows: Recipe) -> dict[int, np.ndarray]:
        """Every routed row's transposed hyetograph of the first sub-basin."""
        e = rows.events()
        return {int(i): kernels.transposed_hyetograph(int(s), int(p), 0, float(m))
                for i, s, p, m, st in zip(e["event_index"], e["storm_index"], e["placement_index"], e["multiplier"],
                                          e["status"], strict=True) if st == EventStatus.ROUTE}

    # Act
    jobs: dict = {}
    for job in range(index.jobs):
        jobs.update(hyetographs(read_job(slices, job, recipe=declared, index=index)))

    # Assert
    whole = hyetographs(recipe)
    assert jobs.keys() == whole.keys() and whole
    assert all(_same(jobs[k], whole[k]) for k in whole)


# -- the fan-in --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(PLANS))
def test_the_fan_in_of_the_jobs_is_the_whole_run(tmp_path: Path, name: str) -> None:
    # Arrange
    recipe = _recipe(name)
    folder, slices, index = _plan(tmp_path, recipe)
    declared = read_recipe(folder, events=False)
    plan = read_recipe(folder)
    measure = from_weight_scope(recipe.manifest.weight_scope)
    levels = np.linspace(0.0, 50.0, 26)

    # Act: every job's responses, gathered in reverse order, joined with the planner's recipe.
    parts = [_responses(recipe, read_job(slices, job, recipe=declared, index=index))
             for job in reversed(range(index.jobs))]
    table = EventTable.from_recipe(plan, _merged(recipe, parts))
    whole = EventTable.from_recipe(recipe, _responses(recipe))

    # Assert: the event table and the assembled curves are the whole run's, bit for bit.
    for field in ("event_index", "realization_id", "stratum_id", "weight", "log_weight", "year_id", "values"):
        assert _same(getattr(table, field), getattr(whole, field)), field
    try:
        theirs = assemble(whole, measure, levels=levels, aeps=[0.5, 0.1])
    except ValueError as error:  # a run its measure does not assemble refuses the fan-in alike
        with pytest.raises(ValueError, match=str(error)[:40]):
            assemble(table, measure, levels=levels, aeps=[0.5, 0.1])
        return
    mine = assemble(table, measure, levels=levels, aeps=[0.5, 0.1])
    for a, b in zip(mine.realizations, theirs.realizations, strict=True):
        for x, y in zip(a, b, strict=True):
            assert _same(x.aep_at_level, y.aep_at_level) and _same(x.level_at_aep, y.level_at_aep)


@pytest.mark.parametrize("name", ["mode2-point", "sst-parent-strata-importance", "sst-iid-years",
                                  "chain-inflow-horizons", "mode1-full-uncertainty"])
def test_an_absent_job_is_missing_with_its_planned_weight(tmp_path: Path, name: str) -> None:
    # Arrange: drop the first routed job's responses.
    recipe = _recipe(name)
    folder, slices, index = _plan(tmp_path, recipe)
    declared, plan = read_recipe(folder, events=False), read_recipe(folder)
    parts, dropped = [], None
    for job in range(index.jobs):
        view = read_job(slices, job, recipe=declared, index=index)
        if dropped is None and bool(np.any(view.events()["status"] == EventStatus.ROUTE)):
            dropped = view.events()["event_index"]
            continue
        parts.append(_responses(recipe, view))

    # Act
    table = EventTable.from_recipe(plan, _merged(recipe, parts))

    # Assert: the weights are the planner's; the absent rows' responses are missing.
    whole = recipe.events()
    assert _same(table.weight, whole["weight"])
    assert dropped is not None
    assert np.all(np.isnan(table.values[dropped]))


# -- refusals ----------------------------------------------------------------------------------------------------

def test_a_missing_altered_or_misnumbered_slice_is_refused(tmp_path: Path) -> None:
    # Arrange
    recipe = _recipe("mode2-point")
    folder, slices, index = _plan(tmp_path, recipe, events_per_slice=2)
    declared = read_recipe(folder, events=False)
    first = slices / index.slices[0].file
    data = first.read_bytes()

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        read_slice(slices, len(index.slices), recipe=declared)
    assert error.value.code == "slice-number"
    with pytest.raises(RecipeValidationError) as error:
        read_job(slices, index.jobs, recipe=declared)
    assert error.value.code == "slice-job"
    with pytest.raises(RecipeValidationError) as error:
        index.job_of(index.jobs)
    assert error.value.code == "slice-job"
    first.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(RecipeValidationError) as error:
        read_slice(slices, 0, recipe=declared)
    assert error.value.code == "member-digest"
    first.unlink()
    with pytest.raises(RecipeValidationError) as error:
        read_slice(slices, 0, recipe=declared)
    assert error.value.code == "member-missing"
    # Another slice's file in this slice's place names another slice.
    first.write_bytes((slices / index.slices[1].file).read_bytes())
    document = json.loads((slices / SLICE_INDEX_FILE).read_bytes())
    document["slices"][0]["sha256"] = index.slices[1].sha256
    document["index_fingerprint"] = "0" * 64
    (slices / SLICE_INDEX_FILE).write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(RecipeValidationError) as error:
        read_slice_index(slices)
    assert error.value.code == "fingerprint"


def test_a_slice_of_another_recipe_is_refused(tmp_path: Path) -> None:
    # Arrange
    _, slices, _ = _plan(tmp_path, _recipe("mode2-point"))
    other = tmp_path / "other"
    write_recipe(other, _recipe("mode1-point"))

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        read_slice(slices, 0, recipe=read_recipe(other, events=False))
    assert error.value.code == "slice-recipe"


def test_a_slice_index_of_another_contract_is_refused(tmp_path: Path) -> None:
    # Arrange
    _, slices, index = _plan(tmp_path, _recipe("mode2-point"))
    document = index.to_document()

    # Act / Assert
    assert document["contract"] == SLICE_INDEX_CONTRACT
    for change in ({"contract": "stochastics.recipe"}, {"version": "2.0"}):
        with pytest.raises(RecipeValidationError) as error:
            SliceIndex.from_document({**document, **change})
        assert error.value.code == "contract"
    with pytest.raises(RecipeValidationError) as error:
        SliceIndex.from_document({k: v for k, v in document.items() if k != "slices"})
    assert error.value.code == "slice-index"


def test_a_rows_view_is_refused_where_the_whole_run_is_needed(tmp_path: Path) -> None:
    # Arrange
    recipe = _recipe("mode2-point")
    view = recipe.rows(1, 3)

    # Act / Assert
    assert isinstance(view, RecipeRows) and view.events()["event_index"].tolist() == [1, 2]
    with pytest.raises(RecipeValidationError) as error:
        EventTable.from_recipe(view, _responses(recipe, view))
    assert error.value.code == "rows-view"
    with pytest.raises(RecipeValidationError) as error:
        write_slices(view, tmp_path / "slices")
    assert error.value.code == "rows-view"
    with pytest.raises(RecipeValidationError) as error:
        view.rechunk()
    assert error.value.code == "rows-view"
    for start, stop in ((2, 2), (-1, 2), (0, recipe.events().rows + 1)):
        with pytest.raises(RecipeValidationError) as error:
            recipe.rows(start, stop)
        assert error.value.code == "rows-range"


def test_an_oversized_single_chunk_plan_is_refused() -> None:
    # Act / Assert
    check_plan_size(PLANNER_ROW_LIMIT, "PointEstimate", chunked=False)
    check_plan_size(PLANNER_ROW_LIMIT + 1, "PointEstimate", chunked=True)
    check_plan_size(PLANNER_ROW_LIMIT + 1, "FullUncertainty", chunked=False)
    with pytest.raises(RecipeValidationError) as error:
        check_plan_size(PLANNER_ROW_LIMIT + 1, "Predictive", chunked=False)
    assert error.value.code == "plan-size"


@pytest.mark.parametrize("change", ["layout", "seeds", "event"])
def test_a_retired_per_event_recipe_is_refused(tmp_path: Path, change: str) -> None:
    # Arrange: a written recipe whose manifest names the retired layout, its seeds or one event's place.
    folder = tmp_path / "recipe"
    write_recipe(folder, _recipe("mode2-point"))
    document = json.loads((folder / MANIFEST_FILE).read_bytes())
    if change == "layout":
        document["seeds"]["stream_layout"] = "cc-per-event"
    elif change == "seeds":
        document["seeds"]["cc_seeds"] = {"event_seed": 1, "realization_seed": 2, "block": 3}
    else:
        document["configuration"]["cc_event"] = {"event_index": 0, "event_count": 4, "realization_index": 0,
                                                 "realization_count": 1}
    (folder / MANIFEST_FILE).write_text(json.dumps(document), encoding="utf-8")

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        read_recipe(folder)
    assert error.value.code == "retired-layout"
    assert "decide once" in str(error.value)


def test_the_retired_layout_is_refused_in_memory() -> None:
    # Arrange
    from dataclasses import replace

    from stochastics.recipe import SeedDeclaration

    manifest = _recipe("mode2-point").manifest

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        SeedDeclaration("cc-per-event", master_seed=1)
    assert error.value.code == "retired-layout"
    with pytest.raises(RecipeValidationError) as error:
        replace(manifest, configuration={**manifest.configuration, "cc_event": {}})
    assert error.value.code == "retired-layout"
    assert SeedDeclaration("stochastics-single-pass-v1", master_seed=1).to_document()["cc_seeds"] is None
