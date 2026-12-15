"""Full-uncertainty extras: configurable band percentiles, persisted realization curves and the computed curve."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from stochastics.postprocess import measures
from stochastics.postprocess import results as results_13
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import EventTable
from stochastics.postprocess.traces import (
    REALIZATION_CURVES_CONTRACT,
    REALIZATION_CURVES_VERSION,
    read_realization_curves,
    write_realization_curves,
)

AEPS = [0.5, 0.1, 0.01]
LEVELS = np.linspace(0.0, 30.0, 16)


def _full(band_percentiles=(), weights=None):
    rng = np.random.default_rng(5)
    r = np.repeat(np.arange(6), 40)
    values = np.column_stack([rng.gamma(2.0, 4.0 + r), rng.gamma(2.0, 3.0 + r)])
    table = EventTable.from_arrays(values, np.full(240, 1 / 40), realization_id=r, mode="FullUncertainty",
                                   targets=["Dam/Outflow", "Dam/Elevation"])
    return assemble(table, measures.StratifiedAnnual(), aeps=AEPS, levels=LEVELS, band_percentiles=band_percentiles,
                    realization_weights=weights)


def _point():
    rng = np.random.default_rng(6)
    values = np.column_stack([rng.gamma(2.0, 6.5, 400), rng.gamma(2.0, 5.5, 400)])
    table = EventTable.from_arrays(values, np.full(400, 1 / 400), targets=["Dam/Outflow", "Dam/Elevation"])
    return assemble(table, measures.StratifiedAnnual(), aeps=AEPS, levels=LEVELS)


# -- band percentiles -----------------------------------------------------------------------------------------------

def test_extra_band_percentiles_are_the_type_7_percentiles_of_the_realization_levels() -> None:
    curve = _full(band_percentiles=(0.025, 0.975))
    for t in range(2):
        levels = np.stack([c.level_at_aep for c in curve.realizations[t]])
        for k in (0.025, 0.975):
            np.testing.assert_allclose(curve.summaries[f"percentile_{k!r}"][t], np.percentile(levels, 100 * k, axis=0),
                                       rtol=1e-12)


def test_band_percentiles_leave_the_results_table_unchanged() -> None:
    plain, banded = _full(), _full(band_percentiles=(0.025, 0.975))
    a, b = results_13.curves_table(plain), results_13.curves_table(banded)
    assert a.schema.equals(b.schema)
    for name in a.schema.names:  # NaN-aware, column by column
        np.testing.assert_array_equal(np.asarray(a[name].to_pylist()), np.asarray(b[name].to_pylist()))
    assert set(banded.summaries) - set(plain.summaries) == {"percentile_0.025", "percentile_0.975"}


def test_weighted_bands_use_the_realization_weights() -> None:
    weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 20.0])
    weighted = _full(band_percentiles=(0.9,), weights=weights)
    unweighted = _full(band_percentiles=(0.9,))
    assert not np.allclose(weighted.summaries["percentile_0.9"], unweighted.summaries["percentile_0.9"])


def test_band_percentiles_are_refused_in_a_single_pass_and_outside_0_1() -> None:
    with pytest.raises(ValueError, match="band_percentiles"):
        rng = np.random.default_rng(1)
        assemble(EventTable.from_arrays(rng.gamma(2.0, 4.0, 40), np.full(40, 1 / 40)), measures.StratifiedAnnual(),
                 aeps=AEPS, levels=LEVELS, band_percentiles=(0.1,))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _full(band_percentiles=(1.5,))


# -- persisted realization curves -----------------------------------------------------------------------------------

def test_realization_curves_round_trip_bit_for_bit(tmp_path: Path) -> None:
    curve = _full(band_percentiles=(0.025, 0.975))
    first = write_realization_curves(tmp_path / "a", curve)
    second = write_realization_curves(tmp_path / "b", curve)
    assert [p.name for p in first] == ["a.realizations.parquet", "a.realizations.csv"]
    for x, y in zip(first, second):
        assert x.read_bytes() == y.read_bytes()
    back = read_realization_curves(first[0])
    assert back.metadata["contract"] == REALIZATION_CURVES_CONTRACT
    assert back.metadata["version"] == REALIZATION_CURVES_VERSION
    assert back.targets == ("Dam/Outflow", "Dam/Elevation") and back.realization_count == 6
    for t, target in enumerate(back.targets):
        for r in range(6):
            one = back.realization(target, r)
            source = curve.realizations[t][r]
            np.testing.assert_array_equal(one["levels"], source.levels)
            np.testing.assert_array_equal(one["aep_at_level"], source.aep_at_level)
            np.testing.assert_array_equal(one["aeps"], source.aeps)
            np.testing.assert_array_equal(one["level_at_aep"], source.level_at_aep)
    assert back.band_percentiles == (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
    aeps, levels = back.band("Dam/Outflow", 0.975)
    np.testing.assert_array_equal(levels, curve.summaries["percentile_0.975"][0])
    _, p50 = back.band("Dam/Elevation", 0.5)
    np.testing.assert_array_equal(p50, curve.summaries["p50"][1])
    assert back.computed("Dam/Outflow") is None and back.metadata["computed"] == "none"


def test_the_computed_curve_is_the_paired_point_estimate_run(tmp_path: Path) -> None:
    full, point = _full(), _point()
    parquet, _ = write_realization_curves(tmp_path / "c", full, computed=point)
    back = read_realization_curves(parquet)
    assert back.metadata["computed"] == "point-estimate-run"
    assert back.metadata["computed_measure"] == point.measure
    for t, target in enumerate(back.targets):
        computed = back.computed(target)
        np.testing.assert_array_equal(computed["level_at_aep"], point.level_at_aep[t])
        np.testing.assert_array_equal(computed["aep_at_level"], point.aep_at_level[t])
        np.testing.assert_array_equal(computed["levels"], point.levels[t])


def test_refusals(tmp_path: Path) -> None:
    full, point = _full(), _point()
    with pytest.raises(ValueError, match="FullUncertainty"):
        write_realization_curves(tmp_path / "x", point)
    with pytest.raises(ValueError, match="PointEstimate"):
        write_realization_curves(tmp_path / "x", full, computed=full)
    rng = np.random.default_rng(2)
    other = assemble(EventTable.from_arrays(rng.gamma(2.0, 4.0, 40), np.full(40, 1 / 40), targets=["Spillway/Flow"]),
                     measures.StratifiedAnnual(), aeps=AEPS, levels=LEVELS)
    with pytest.raises(ValueError, match="targets"):
        write_realization_curves(tmp_path / "x", full, computed=other)
    with pytest.raises(TypeError):
        write_realization_curves(tmp_path / "x", object())
    assert not math.isnan(float(full.realization_count))


def test_a_band_percentile_equal_to_a_fixed_band_is_written_once(tmp_path: Path) -> None:
    curve = _full(band_percentiles=(0.5, 0.975))
    back = read_realization_curves(write_realization_curves(tmp_path / "d", curve)[0])
    assert back.band_percentiles == (0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
    aeps, levels = back.band("Dam/Outflow", 0.5)
    assert aeps.size == len(AEPS)
    np.testing.assert_array_equal(levels, curve.summaries["p50"][0])


def test_caller_metadata_cannot_overwrite_the_written_keys(tmp_path: Path) -> None:
    curve = _full()
    for key in ("targets", "realization_count", "band_percentiles", "mode", "computed", "ordinate_grid_sha256",
                "contract", "version"):
        with pytest.raises(ValueError, match=key):
            write_realization_curves(tmp_path / "m", curve, metadata={key: "x"})
    parquet, _ = write_realization_curves(tmp_path / "m", curve, metadata={"results_sha256": "a" * 64})
    assert read_realization_curves(parquet).metadata["results_sha256"] == "a" * 64
