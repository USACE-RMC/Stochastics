"""FullUncertainty recipes driven by a bootstrap-estimated curve (RRFT Algorithm 2; RMC-RFA full uncertainty).

The curve's parametric bootstrap at its effective record length (``FrequencyCurve._estimate_bootstrap``) serves its
replicates as the stored ensemble, every row with weight zero (the ``ParameterSet`` default). Realization *r* of the
recipe reads the row ``curve_row[r]``: row *r* itself when the recipe holds as many realizations as the curve rows, the
seeded draw over uniform steps otherwise (no positive weight). Every magnitude is checked against the closed form of
its own row, computed with the pynumerics distribution directly, never through the generator's own helpers.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from pynumerics.distributions import GeneralizedExtremeValue, LogPearsonTypeIII
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.enums import FrequencyUncertaintyMethod
from stochastics.hydrograph_preparation import FlowSeries, HydrographEntry, prepare_hydrograph_patterns, primary_source_units
from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import EventTable
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import ForcingUnitTable, GridDeclaration
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.recipe.volume import generate_volume_frequency
from stochastics.sampling.stratify import MagnitudeStratification

SEED = 777
ROWS = 100  # the curve estimates at least 100 replicates; RRFT Algorithm 2 defaults to 100
SEASONALITY = [1, 1, 2, 3, 3, 2, 2, 2, 1, 1, 1, 1]
_CURVES: dict[tuple, FrequencyCurve] = {}


def _bootstrap(parent, variable: str, estimation: str = "MethodOfMoments", basis: str = "BasinAverage",
               erl: float = 60.0) -> FrequencyCurve:
    """A bootstrap-estimated curve of ``ROWS`` replicates (estimated once per configuration)."""
    key = (type(parent).__name__, tuple(parent.parameters), variable, estimation, basis, erl)
    if key not in _CURVES:
        curve = FrequencyCurve.from_distribution(parent, variable, "USCustomary", 2.0, basis)
        curve.is_uncertain = True
        curve.method = FrequencyUncertaintyMethod.BOOTSTRAP
        curve.effective_record_length = erl
        curve.realizations = ROWS
        curve.prng_seed = 12345
        curve.estimation_method = estimation
        curve.estimate()
        _CURVES[key] = curve
    return _CURVES[key]


def _depth_curve(estimation: str = "MethodOfMoments") -> FrequencyCurve:
    return _bootstrap(GeneralizedExtremeValue(2.2, 0.5, -0.1), "PrecipitationDepth", estimation)


def _storms():
    """One sub-basin and two two-hour storms on a four-step grid."""
    from stochastics.patterns import PreparedStormPatterns  # noqa: PLC0415

    grid = GridDeclaration(1.0, 4, 2.0)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    return PreparedStormPatterns(grid, units, [[[1.0, 1.0, 0.0, 0.0]], [[0.5, 1.5, 0.5, 0.0]]],
                                 pattern_keys=["front", "convective"], weights=[1.0, 2.0],
                                 eligible_months=[[True] * 12, [True] * 12])


def _rainfall(curve: FrequencyCurve | None = None, realizations: int = ROWS, seed: int = SEED, bins: int = 5,
              events_per_bin: int = 4):
    data = _storms()
    return generate_rainfall_frequency(
        curve=curve or _depth_curve(), magnitude=MagnitudeStratification(1e-4, 0.9, bins, "normal",
                                                                         "importance_weighted", 0.2),
        grid=data.grid, patterns=data.summary, units=data.units, events_per_bin=events_per_bin, master_seed=seed,
        seasonality=SEASONALITY, mode="FullUncertainty", realizations=realizations)


def _uniform_step_rows(count: int, rows: int, seed: int) -> np.ndarray:
    """The rows a zero-weight ensemble serves to ``count`` realizations: uniform steps, ``floor(u * rows)``."""
    uniforms = np.asarray(MersenneTwister(derive_seed(seed, "FrequencyCurve.Uncertainty")).next_doubles(count))
    return np.minimum(np.floor(uniforms * rows).astype(np.int64), rows - 1)


def _closed_form(family, row: np.ndarray, nonexceedance: np.ndarray) -> np.ndarray:
    return np.asarray(family(*row.tolist()).inverse_cdf(nonexceedance), dtype=np.float64)


# -- Mode 2 (RRFT Algorithm 2) --------------------------------------------------------------------------------------

@pytest.mark.parametrize("estimation", ["MethodOfMoments", "MaximumLikelihood"])
def test_each_realization_reads_its_own_bootstrap_row(estimation: str) -> None:
    curve = _depth_curve(estimation)
    served = curve.stored_ensemble
    assert served.values.shape[0] == ROWS and np.all(served.row_weights == 0.0)

    recipe = _rainfall(curve)
    events, realizations = recipe.events(), recipe.realizations

    np.testing.assert_array_equal(realizations["curve_row"], np.arange(ROWS))
    assert recipe.manifest.seeds.stream_layout == "stochastics-full-uncertainty-v1"
    assert recipe.manifest.counts.realizations == ROWS and events.rows == ROWS * 5 * 4
    for r in range(ROWS):
        mask = events["realization_id"] == r
        expected = _closed_form(GeneralizedExtremeValue, served.values[r], events["nonexceedance"][mask])
        np.testing.assert_allclose(events["magnitude"][mask], expected, rtol=1e-12)
        np.testing.assert_array_equal(events["target"][mask], events["magnitude"][mask])  # basin average: no ARF


@pytest.mark.parametrize("count", [60, 150])
def test_a_realization_count_other_than_the_rows_draws_rows_over_uniform_steps(count: int) -> None:
    curve = _depth_curve()
    recipe = _rainfall(curve, realizations=count)
    rows = recipe.realizations["curve_row"]

    np.testing.assert_array_equal(rows, _uniform_step_rows(count, ROWS, SEED))
    twin = curve.clone()
    twin.initialize(count, derive_seed(SEED, "FrequencyCurve.Uncertainty"))
    events = recipe.events()
    for r in range(count):
        mask = events["realization_id"] == r
        expected = _closed_form(GeneralizedExtremeValue, curve.stored_ensemble.values[rows[r]],
                                events["nonexceedance"][mask])
        np.testing.assert_allclose(events["magnitude"][mask], expected, rtol=1e-12)
        np.testing.assert_array_equal(events["magnitude"][mask],
                                      twin.get_realization(r).inverse_cdf(events["nonexceedance"][mask]))


def test_zero_row_weights_do_not_reach_the_event_weights() -> None:
    recipe = _rainfall()
    events, strata = recipe.events(), recipe.strata
    assert strata.rows == ROWS * 5
    for r in range(ROWS):
        in_realization = events["realization_id"] == r
        weights = events["weight"][in_realization]
        assert np.all(np.isfinite(weights)) and np.all(weights > 0.0)
        assert abs(weights.sum() - 1.0) < 1e-12
        masses = strata["mass"][strata["realization_id"] == r]
        bins = events["stratum_id"][in_realization]
        # Each bin's events carry the bin's mass, whatever the (zero) row weight the realization read.
        np.testing.assert_allclose(np.bincount(bins, weights=weights, minlength=5), masses, rtol=1e-12)
    np.testing.assert_array_equal(strata["mass"][:5], strata["mass"][5:10])  # the same strata in every realization


def _rows_digest(rows: np.ndarray) -> str:
    """The persisted-ensemble digest of drawn rows (contracts: fitness NaN and weight 0 per row), written out here."""
    import hashlib  # noqa: PLC0415
    import struct  # noqa: PLC0415

    digest = hashlib.sha256(b"stored-frequency-parameter-sets-v1\0")
    digest.update(struct.pack("<Q", rows.shape[0]))
    for row in rows:
        digest.update(struct.pack("<Q", row.size))
        digest.update(struct.pack(f"<{row.size}d", *row.tolist()))
        digest.update(struct.pack("<Q", 0xFFF8000000000000))  # .NET double.NaN
        digest.update(struct.pack("<d", 0.0))
    return digest.hexdigest()


def test_the_recipe_is_reproducible_and_round_trips() -> None:
    first, second = _rainfall(), _rainfall()
    assert first.fingerprint == second.fingerprint
    assert first.events().content_sha256 == second.events().content_sha256
    # A drawn ensemble has no import digest; the recipe identifies it by its recorded rows.
    assert _depth_curve().ensemble_digest == ""
    assert first.manifest.inputs["frequency_ensemble_sha256"] == _rows_digest(_depth_curve().results.parameter_sets)
    assert first.manifest.inputs["frequency_curve_content_hash"] == _depth_curve().content_hash()
    with tempfile.TemporaryDirectory() as folder:
        write_recipe(Path(folder) / "recipe", first)
        back = read_recipe(Path(folder) / "recipe")
    assert back.fingerprint == first.fingerprint
    assert back.events().content_sha256 == first.events().content_sha256
    np.testing.assert_array_equal(back.realizations["curve_row"], first.realizations["curve_row"])


def test_another_estimation_method_or_seed_changes_the_decisions() -> None:
    base = _rainfall()
    other_method = _rainfall(_depth_curve("MaximumLikelihood"))
    other_seed = _rainfall(seed=SEED + 1)
    assert (other_method.manifest.inputs["frequency_ensemble_sha256"]
            != base.manifest.inputs["frequency_ensemble_sha256"])
    assert other_method.fingerprint != base.fingerprint
    assert not np.array_equal(other_method.events()["magnitude"], base.events()["magnitude"])
    assert other_seed.fingerprint != base.fingerprint
    # At equal counts the rows are the identity whatever the seed; at another count the seeded draw moves with it.
    np.testing.assert_array_equal(other_seed.realizations["curve_row"], np.arange(ROWS))
    moved = _rainfall(realizations=60, seed=SEED + 1).realizations["curve_row"]
    np.testing.assert_array_equal(moved, _uniform_step_rows(60, ROWS, SEED + 1))
    assert not np.array_equal(moved, _rainfall(realizations=60).realizations["curve_row"])


def test_the_realization_curves_follow_their_rows() -> None:
    curve = _depth_curve()
    recipe = _rainfall(curve, bins=12, events_per_bin=40)
    events = recipe.events()
    table = EventTable.from_arrays(events["magnitude"], events["weight"], stratum_id=events["stratum_id"],
                                   realization_id=events["realization_id"], mode="FullUncertainty",
                                   targets=["Basin/Depth"], design="rainfall-frequency")
    aeps = np.array([0.1, 0.01, 0.001])
    result = assemble(table, measures.StratifiedAnnual(), aeps=aeps, level_nodes=200)
    assert result.mode == "FullUncertainty" and result.realization_count == ROWS
    for r, realization in enumerate(result.realizations[0]):
        exact = _closed_form(GeneralizedExtremeValue, curve.stored_ensemble.values[r], 1.0 - aeps)
        # A stratified estimate of the depth's own survival: within 15 % of the row's quantile.
        np.testing.assert_allclose(realization.level_at_aep, exact, rtol=0.15)
    assert np.all(np.diff(result.level_at_aep[0]) > 0.0)  # ascending as the AEP falls


# -- Mode 1 (RMC-RFA full uncertainty) ------------------------------------------------------------------------------

def _hydrographs():
    grid = GridDeclaration(1.0, 4, 2.0)
    entries = [HydrographEntry("pulse", series=FlowSeries.regular(0, 1.0, [2.0, 2.0, 0.0, 0.0])),
               HydrographEntry("ramp", series=FlowSeries.regular(0, 1.0, [0.0, 1.0, 2.0, 4.0]), weight=3.0)]
    preparation = prepare_hydrograph_patterns(entries, time_step_hours=1.0, window_steps=4, critical_duration_hours=2.0)
    return preparation.to_prepared(grid, primary_source_units("Inflow"))


def _flow_curve() -> FrequencyCurve:
    return _bootstrap(LogPearsonTypeIII(3.0, 0.2, 0.1), "AverageFlow", erl=80.0)


def _volume(realizations: int = ROWS, seed: int = SEED):
    data = _hydrographs()
    return generate_volume_frequency(curve=_flow_curve(), magnitude=MagnitudeStratification(1e-4, 0.9, 5, "normal",
                                                                                            "importance_weighted", 0.2),
                                     grid=data.grid, patterns=data.summary, units=data.units, events_per_bin=4,
                                     master_seed=seed, seasonality=SEASONALITY, mode="FullUncertainty",
                                     realizations=realizations)


def test_mode1_each_realization_reads_its_own_bootstrap_row() -> None:
    curve = _flow_curve()
    served = curve.stored_ensemble
    assert served.values.shape[0] == ROWS and np.all(served.row_weights == 0.0)
    recipe = _volume()
    events = recipe.events()
    np.testing.assert_array_equal(recipe.realizations["curve_row"], np.arange(ROWS))
    for r in range(ROWS):
        mask = events["realization_id"] == r
        expected = _closed_form(LogPearsonTypeIII, served.values[r], events["nonexceedance"][mask])
        np.testing.assert_allclose(events["magnitude"][mask], expected, rtol=1e-12)
        weights = events["weight"][mask]
        assert np.all(weights > 0.0) and abs(weights.sum() - 1.0) < 1e-12


def test_mode1_other_counts_reproducibility_and_round_trip() -> None:
    recipe = _volume(realizations=60)
    np.testing.assert_array_equal(recipe.realizations["curve_row"], _uniform_step_rows(60, ROWS, SEED))
    assert _volume(realizations=60).fingerprint == recipe.fingerprint
    with tempfile.TemporaryDirectory() as folder:
        write_recipe(Path(folder) / "recipe", recipe)
        back = read_recipe(Path(folder) / "recipe")
    assert back.fingerprint == recipe.fingerprint
    assert back.events().content_sha256 == recipe.events().content_sha256
