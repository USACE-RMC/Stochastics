"""The curve comparison: an importance run against its naive run, with Monte Carlo standard errors."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from stochastics.postprocess import compare, measures
from stochastics.postprocess import results as results_13
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.compare import (
    COMPARISON_CONTRACT,
    COMPARISON_VERSION,
    FLAG_DELTA_METHOD,
    FLAG_INTERPOLATED,
    FLAG_OUTSIDE_CANDIDATE,
    CurveComparison,
    compare_curves,
    read_curve_comparison,
    write_curve_comparison,
)
from stochastics.postprocess.table import EventTable

LEVELS = np.linspace(0.0, 8.0, 33)
AEPS = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def _naive(seed: int, n: int = 4000, scale: float = 1.0, levels=LEVELS, targets=("Dam/Outflow",)):
    """Equal-weight events of an Exponential(1) response (times ``scale``): the naive Monte Carlo run."""
    rng = np.random.default_rng(seed)
    values = scale * rng.exponential(1.0, (n, len(targets)))
    table = EventTable.from_arrays(values if len(targets) > 1 else values[:, 0], np.full(n, 1.0 / n),
                                   targets=list(targets), design="rainfall-frequency")
    return assemble(table, measures.StratifiedAnnual(), aeps=AEPS, levels=levels), table


def _importance(seed: int, n: int = 4000, levels=LEVELS):
    """Importance draws of the same law from an Exponential(1/2) proposal, weighted by the likelihood ratio."""
    rng = np.random.default_rng(seed)
    values = rng.exponential(2.0, n)
    weights = np.exp(-values) / (0.5 * np.exp(-0.5 * values)) / n
    table = EventTable.from_arrays(values, weights, targets=["Dam/Outflow"], design="rainfall-frequency")
    return assemble(table, measures.StratifiedAnnual(weighted_errors=True), aeps=AEPS, levels=levels), table


def _rows(comparison: CurveComparison, axis: str, target: str = "Dam/Outflow") -> dict[str, np.ndarray]:
    table = comparison.table
    element, _, output_type = target.rpartition("/")
    keep = ((np.asarray(table["axis"].to_pylist()) == axis)
            & (np.asarray(table["element"].to_pylist()) == element)
            & (np.asarray(table["output_type"].to_pylist()) == output_type))
    return {name: np.asarray(table[name].to_pylist())[keep] for name in table.schema.names}


def test_two_independent_naive_runs_give_standard_normal_z() -> None:
    inside = 0
    pairs = 200
    for k in range(pairs):
        a, _ = _naive(1000 + k, n=500, levels=np.array([0.0, 1.0, 2.0]))
        b, _ = _naive(5000 + k, n=500, levels=np.array([0.0, 1.0, 2.0]))
        rows = _rows(compare_curves(a, b), "aep-at-level")
        assert rows["supported"][1]
        inside += abs(rows["z"][1]) < 1.96
    # 95 % nominal; binomial(200, 0.95) lies in [181, 197] with probability above 0.999.
    assert 181 <= inside <= 197


def test_importance_and_naive_runs_of_one_law_agree_within_their_errors() -> None:
    naive, _ = _naive(7)
    importance, _ = _importance(8)
    comparison = compare_curves(importance, naive)
    rows = _rows(comparison, "aep-at-level")
    supported = rows["supported"]
    assert supported.sum() >= 20
    assert np.all(np.abs(rows["z"][supported]) < 4.0)
    np.testing.assert_allclose(rows["difference"], rows["candidate"] - rows["reference"])
    np.testing.assert_allclose(rows["difference_se"], np.hypot(rows["candidate_se"], rows["reference_se"]))
    np.testing.assert_allclose(rows["x"], LEVELS)
    # Both estimates sit near the closed form exp(-x) where the naive run supports them.
    truth = np.exp(-rows["x"])
    assert np.all(np.abs(rows["reference"][supported] - truth[supported])
                  <= 5 * rows["reference_se"][supported] + 1e-12)
    summary = comparison.summary()["Dam/Outflow"]
    assert summary["supported_nodes"] == supported.sum()
    assert summary["max_abs_z"] == pytest.approx(np.max(np.abs(rows["z"][supported])))
    assert 0.0 <= summary["share_within_z_limit"] <= 1.0 and summary["rms_z"] > 0.0
    assert summary["supported_aep_min"] == pytest.approx(rows["reference"][supported].min())


def test_a_shifted_candidate_is_detected() -> None:
    naive, _ = _naive(11)
    shifted, _ = _naive(12, scale=1.15)
    rows = _rows(compare_curves(shifted, naive), "aep-at-level")
    assert np.nanmax(np.abs(rows["z"][rows["supported"]])) > 6.0


def test_nodes_the_naive_run_does_not_support_are_kept_with_nan_z() -> None:
    naive, _ = _naive(13, n=300)
    importance, _ = _importance(14)
    rows = _rows(compare_curves(importance, naive, max_reference_relative_se=0.25), "aep-at-level")
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = rows["reference_se"] / rows["reference"]
    expected = np.isfinite(relative) & (rows["reference"] > 0) & (relative <= 0.25)
    np.testing.assert_array_equal(rows["supported"], expected)
    assert not expected.all() and expected.any()
    assert np.all(np.isnan(rows["z"][~expected]))
    assert rows["x"].size == LEVELS.size


def test_level_at_aep_rows_carry_a_delta_method_standard_error() -> None:
    naive, _ = _naive(15, n=20000, levels=np.linspace(0.0, 10.0, 201))
    importance, _ = _importance(16, n=20000, levels=np.linspace(0.0, 10.0, 201))
    comparison = compare_curves(importance, naive)
    rows = _rows(comparison, "level-at-aep")
    np.testing.assert_allclose(np.sort(rows["x"])[::-1], rows["x"])
    np.testing.assert_allclose(rows["x"], AEPS)
    assert np.all(rows["flags"] & FLAG_DELTA_METHOD)
    supported = rows["supported"]
    assert supported.sum() >= 5
    # Exponential(1): level = -ln(AEP); dAEP/dlevel = -AEP, so SE_level = SE_AEP / AEP with SE_AEP = sqrt(p(1-p)/n).
    p = rows["x"][supported]
    expected = np.sqrt(p * (1 - p) / 20000) / p
    np.testing.assert_allclose(rows["reference_se"][supported], expected, rtol=0.35)
    assert np.all(np.abs(rows["reference"][supported] + np.log(p)) <= 6 * expected)
    assert comparison.metadata["level_standard_error"] == "delta-method"


def test_a_candidate_on_another_grid_is_interpolated_and_flagged() -> None:
    naive, _ = _naive(17)
    importance, _ = _importance(18, levels=np.linspace(0.0, 6.0, 23))  # nodes off the reference grid
    rows = _rows(compare_curves(importance, naive), "aep-at-level")
    inside = rows["x"] <= 6.0
    off_grid = inside & ~np.isin(rows["x"], np.linspace(0.0, 6.0, 23))
    assert off_grid.sum() > 20 and np.all(rows["flags"][off_grid] & FLAG_INTERPOLATED)
    assert np.all(rows["flags"][~inside] & FLAG_OUTSIDE_CANDIDATE)
    assert np.all(np.isnan(rows["candidate"][~inside])) and not rows["supported"][~inside].any()
    assert np.all(np.abs(rows["z"][rows["supported"]]) < 4.0)


def test_same_grid_reads_are_exact_and_unflagged() -> None:
    naive, _ = _naive(19)
    importance, _ = _importance(20)
    rows = _rows(compare_curves(importance, naive), "aep-at-level")
    np.testing.assert_array_equal(rows["candidate"], importance.aep_at_level[0])
    np.testing.assert_array_equal(rows["reference_se"], naive.standard_error[0])
    assert not np.any(rows["flags"] & (FLAG_INTERPOLATED | FLAG_OUTSIDE_CANDIDATE))


def test_levels_override_per_target() -> None:
    naive, _ = _naive(21)
    importance, _ = _importance(22)
    chosen = np.array([0.5, 1.0, 2.0, 3.0])
    for levels in (chosen, {"Dam/Outflow": chosen}):
        rows = _rows(compare_curves(importance, naive, levels=levels), "aep-at-level")
        np.testing.assert_allclose(rows["x"], chosen)


def test_files_tables_and_results_compare_the_same(tmp_path: Path) -> None:
    naive, naive_table = _naive(23)
    importance, importance_table = _importance(24)
    paths = []
    for name, (curve, table) in {"naive": (naive, naive_table), "importance": (importance, importance_table)}.items():
        metadata = results_13.metadata_for(curve, table, generator_version="0.3.0", extra={"unit_system": "us"})
        paths.append(results_13.write_frequency_curves(tmp_path / name, results_13.curves_table(curve), metadata)[0])
    from_results = compare_curves(importance, naive)
    from_files = compare_curves(paths[1], str(paths[0]))
    from_tables = compare_curves(results_13.curves_table(importance), results_13.curves_table(naive))
    for other in (from_files, from_tables):
        for name in from_results.table.schema.names:
            np.testing.assert_array_equal(np.asarray(other.table[name].to_pylist()),
                                          np.asarray(from_results.table[name].to_pylist()))
    assert from_files.metadata["reference_events_sha256"] == results_13.events_sha256(naive_table)
    assert from_files.metadata["candidate_unit_system"] == "us"


def test_write_is_byte_identical_and_reads_back(tmp_path: Path) -> None:
    naive, _ = _naive(25, targets=("Dam/Outflow", "Dam/Elevation"))
    other, _ = _naive(26, targets=("Dam/Outflow", "Dam/Elevation"))
    comparison = compare_curves(other, naive)
    assert comparison.targets == ("Dam/Outflow", "Dam/Elevation")
    first = write_curve_comparison(tmp_path / "a", comparison)
    second = write_curve_comparison(tmp_path / "b", comparison)
    assert [p.name for p in first] == ["a.comparison.parquet", "a.comparison.csv"]
    for x, y in zip(first, second):
        assert x.read_bytes() == y.read_bytes()
    back = read_curve_comparison(first[0])
    assert back.targets == comparison.targets
    assert back.metadata == comparison.metadata
    assert back.metadata["contract"] == COMPARISON_CONTRACT and back.metadata["version"] == COMPARISON_VERSION
    assert back.table.schema.equals(comparison.table.schema)
    for name in comparison.table.schema.names:  # NaN-aware, column by column
        np.testing.assert_array_equal(np.asarray(back.table[name].to_pylist()),
                                      np.asarray(comparison.table[name].to_pylist()))
    assert back.summary() == comparison.summary()
    csv = first[1].read_text(encoding="utf-8")
    assert csv.startswith("# ") and "difference_se" in csv


def test_targets_select_and_mismatches_are_refused() -> None:
    naive, _ = _naive(27, targets=("Dam/Outflow", "Dam/Elevation"))
    single, _ = _naive(28)
    assert compare_curves(single, naive).targets == ("Dam/Outflow",)
    assert compare_curves(naive, naive, targets=["Dam/Elevation"]).targets == ("Dam/Elevation",)
    with pytest.raises(ValueError, match="Dam/Elevation"):
        compare_curves(single, naive, targets=["Dam/Elevation"])
    renamed, _ = _naive(29, targets=("Spillway/Outflow",))
    with pytest.raises(ValueError, match="no target"):
        compare_curves(renamed, naive)


def test_full_uncertainty_and_bad_settings_are_refused() -> None:
    naive, _ = _naive(30)
    rng = np.random.default_rng(31)
    r = np.repeat(np.arange(3), 40)
    full = assemble(EventTable.from_arrays(rng.exponential(1.0, 120), np.full(120, 1 / 40), realization_id=r,
                                           mode="FullUncertainty", targets=["Dam/Outflow"]),
                    measures.StratifiedAnnual(), aeps=AEPS, levels=LEVELS)
    with pytest.raises(ValueError, match="FullUncertainty"):
        compare_curves(full, naive)
    with pytest.raises(ValueError, match="FullUncertainty"):
        compare_curves(naive, full)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="max_reference_relative_se"):
            compare_curves(naive, naive, max_reference_relative_se=bad)
        with pytest.raises(ValueError, match="z_limit"):
            compare_curves(naive, naive, z_limit=bad)
    with pytest.raises(ValueError, match="levels"):
        compare_curves(naive, naive, levels=[2.0, 1.0])
    with pytest.raises(TypeError):
        compare_curves(object(), naive)


def test_unit_systems_that_differ_are_refused(tmp_path: Path) -> None:
    naive, table = _naive(32)
    paths = []
    for units in ("us", "si"):
        metadata = results_13.metadata_for(naive, table, generator_version="0.3.0", extra={"unit_system": units})
        paths.append(results_13.write_frequency_curves(tmp_path / units, results_13.curves_table(naive), metadata)[0])
    with pytest.raises(ValueError, match="unit"):
        compare_curves(paths[0], paths[1])


def test_module_is_reachable_from_the_package() -> None:
    import stochastics.postprocess as postprocess

    assert postprocess.compare is compare


def test_command_line_compares_two_curves_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from stochastics.cli.main import main  # noqa: PLC0415

    naive, naive_table = _naive(33)
    importance, importance_table = _importance(34)
    files = {}
    for name, (curve, table) in {"naive": (naive, naive_table), "importance": (importance, importance_table)}.items():
        metadata = results_13.metadata_for(curve, table, generator_version="0.3.0")
        files[name] = results_13.write_frequency_curves(tmp_path / name, results_13.curves_table(curve), metadata)[0]
    status = main(["postprocess", "compare", "--candidate", str(files["importance"]), "--reference",
                   str(files["naive"]), "--out", str(tmp_path / "cmp"), "--max-reference-relative-se", "0.3",
                   "--z-limit", "2.5", "--target", "Dam/Outflow"])
    assert status == 0
    written = read_curve_comparison(tmp_path / "cmp.comparison.parquet")
    expected = compare_curves(files["importance"], files["naive"], max_reference_relative_se=0.3, z_limit=2.5)
    assert written.metadata == expected.metadata
    assert written.summary() == expected.summary()
    assert (tmp_path / "cmp.comparison.csv").exists()
    printed = capsys.readouterr().out
    assert "Dam/Outflow" in printed and "max |z|" in printed and "cmp.comparison.parquet" in printed
    assert main(["postprocess", "compare", "--candidate", str(files["importance"]), "--reference",
                 str(files["naive"]), "--out", str(tmp_path / "bad"), "--target", "Spillway/Outflow"]) == 2
    assert "Spillway/Outflow" in capsys.readouterr().err
    assert main(["postprocess"]) == 2


# -- reach, slope, mapping keys, names and unreadable files ------------------------------------------------------

def _annual(seed: int, n: int = 4000, rate: float = 0.5):
    """A run whose curve never reaches AEP 0.5: the annualizing rate caps the AEP near 1 - exp(-rate)."""
    rng = np.random.default_rng(seed)
    table = EventTable.from_arrays(rng.exponential(1.0, n), np.full(n, 1.0 / n), targets=["Dam/Outflow"],
                                   lambda_basin=rate)
    return assemble(table, measures.StratifiedAnnual(), aeps=[0.9, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005],
                    levels=LEVELS)


def test_aep_nodes_beyond_a_curves_reach_are_never_supported() -> None:
    candidate, reference = _annual(1), _annual(2)
    assert np.max(reference.aep_at_level[0]) < 0.5  # the level at AEP 0.9 and 0.5 is a clamp, not an estimate
    rows = _rows(compare_curves(candidate, reference), "level-at-aep")
    beyond = rows["x"] > np.max(reference.aep_at_level[0])
    np.testing.assert_array_equal(rows["x"][beyond], [0.9, 0.5])
    assert not rows["supported"][beyond].any() and np.all(np.isnan(rows["z"][beyond]))
    assert np.all(np.isnan(rows["reference"][beyond]))
    assert np.all(rows["flags"][beyond] & compare.FLAG_OUTSIDE_REFERENCE)
    assert rows["supported"][~beyond].any()
    # A candidate that never reaches a node the reference reaches gives no z there either.
    lifted = _rows(compare_curves(_annual(3, rate=0.3), _annual(4, rate=2.0)), "level-at-aep")
    out = lifted["x"] == 0.5
    assert np.all(lifted["flags"][out] & FLAG_OUTSIDE_CANDIDATE) and not lifted["supported"][out].any()


def test_the_delta_method_carries_the_slope() -> None:
    # Exponential with mean 2: level = -2 ln AEP, so |dlevel/dln AEP| = 2 and SE_level = 2 SE_AEP / AEP.
    naive, _ = _naive(35, n=20000, scale=2.0, levels=np.linspace(0.0, 20.0, 201))
    rows = _rows(compare_curves(naive, naive), "level-at-aep")
    p = rows["x"][rows["supported"]]
    assert p.size >= 5
    np.testing.assert_allclose(rows["reference_se"][rows["supported"]], 2 * np.sqrt(p * (1 - p) / 20000) / p,
                               rtol=0.35)


def test_a_levels_mapping_must_name_compared_targets() -> None:
    naive, _ = _naive(36)
    with pytest.raises(ValueError, match="Dam/outflow"):
        compare_curves(naive, naive, levels={"Dam/outflow": [1.0, 2.0]})


def test_element_and_output_type_are_copied_from_the_input() -> None:
    naive, _ = _naive(37)
    table = results_13.curves_table(naive)
    element = pa_column(table, "element", "Reach/A")
    table = table.set_column(table.schema.get_field_index("element"), "element", element)
    table = table.set_column(table.schema.get_field_index("output_type"), "output_type",
                             pa_column(table, "output_type", ""))
    comparison = compare_curves(table, table)
    assert comparison.targets == ("Reach/A",)
    assert set(comparison.table["element"].to_pylist()) == {"Reach/A"}
    assert set(comparison.table["output_type"].to_pylist()) == {""}
    assert comparison.summary()["Reach/A"]["supported_nodes"] > 0


def pa_column(table, name: str, value: str):
    import pyarrow as pa  # noqa: PLC0415

    return pa.array([value] * table.num_rows, type=table.schema.field(name).type)


def test_command_line_returns_2_on_a_missing_or_unreadable_file(tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    from stochastics.cli.main import main  # noqa: PLC0415

    naive, table = _naive(38)
    path = results_13.write_frequency_curves(tmp_path / "naive", results_13.curves_table(naive),
                                             results_13.metadata_for(naive, table, generator_version="0.3.0"))[0]
    garbage = tmp_path / "garbage.curves.parquet"
    garbage.write_bytes(b"not parquet")
    for missing in (tmp_path / "nope.curves.parquet", garbage):
        assert main(["postprocess", "compare", "--candidate", str(missing), "--reference", str(path),
                     "--out", str(tmp_path / "cmp")]) == 2
        assert "stochastics postprocess compare:" in capsys.readouterr().err
    assert not (tmp_path / "cmp.comparison.parquet").exists()


def test_a_level_grid_that_does_not_span_the_sample_keeps_the_reached_levels() -> None:
    # Both runs reach AEP 0.5 and 0.2 (levels near 0.69 and 1.6), below the level grid's first node: real estimates
    # whose AEP error cannot be read on the grid, so they are kept unsupported, never blanked as beyond reach.
    grid = np.linspace(2.0, 8.0, 25)
    rows = _rows(compare_curves(_naive(39, levels=grid)[0], _naive(40, levels=grid)[0]), "level-at-aep")
    high = rows["x"] >= 0.2
    np.testing.assert_allclose(rows["reference"][high], -np.log(rows["x"][high]), atol=0.1)
    assert np.all(np.isfinite(rows["candidate"][high]))
    assert not np.any(rows["flags"][high] & (FLAG_OUTSIDE_CANDIDATE | compare.FLAG_OUTSIDE_REFERENCE))
    assert not rows["supported"][high].any()


def test_command_line_returns_2_when_the_output_cannot_be_written(tmp_path: Path,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    from stochastics.cli.main import main  # noqa: PLC0415

    naive, table = _naive(41)
    path = results_13.write_frequency_curves(tmp_path / "naive", results_13.curves_table(naive),
                                             results_13.metadata_for(naive, table, generator_version="0.3.0"))[0]
    assert main(["postprocess", "compare", "--candidate", str(path), "--reference", str(path),
                 "--out", str(path / "cmp")]) == 2  # the parent is a file
    assert "stochastics postprocess compare:" in capsys.readouterr().err


def test_the_slope_beside_a_clamped_node_ignores_the_clamp() -> None:
    # The same runs assembled with and without the AEP nodes they never reach give the same level errors at the
    # reached nodes: the delta-method slope is taken over the reached nodes only.
    def annual(seed: int, aeps):
        rng = np.random.default_rng(seed)
        table = EventTable.from_arrays(rng.exponential(1.0, 4000), np.full(4000, 1 / 4000), targets=["Dam/Outflow"],
                                       lambda_basin=0.5)
        return assemble(table, measures.StratifiedAnnual(), aeps=aeps, levels=LEVELS)

    reached = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005]
    full = _rows(compare_curves(annual(1, [0.9, 0.5] + reached), annual(2, [0.9, 0.5] + reached)), "level-at-aep")
    bare = _rows(compare_curves(annual(1, reached), annual(2, reached)), "level-at-aep")
    keep = full["x"] <= 0.2
    for name in ("candidate_se", "reference_se", "z"):
        np.testing.assert_array_equal(full[name][keep], bare[name])
