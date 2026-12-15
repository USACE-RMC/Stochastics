"""The QA/QC rule for storm totals far above their neighbours: corrected at the ratio, or stopping the run at the QA/QC gate.

The basin-only study's catalog is rewritten with one cell of storm 3 raining 90 in over 72 hours, 1.25 in an hour, under the
hourly isolation floor every hour, as a mountain cell of a real AORC storm did.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, replace
from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("stochastics")

from test_study_sst_steps import COLUMNS, HOURS, ROWS, STORMS, built  # noqa: F401 - the fixture this module builds on

from stochastics.gridded.assemble import CatalogGrid, StormBlock
from stochastics.catalog.blob import BlobProvenance, write_blob
from stochastics.study.sst_steps import STEPS, common, isolated_totals, measure
from stochastics.study.sst_steps.isolated_totals import IsolatedTotalSettings, split_settings
from stochastics.study.sst_steps.qaqc import QaqcSettings

SPIKE = (3, 12, 18, 90.0)
"""Storm, row, column and 72-hour total of the spiked cell, inside the basin's placements."""


def write_spiked(path, spike=SPIKE, dry: int = 0) -> None:
    """Write the fixture's catalog with one spiked cell; ``dry`` zeroes the spike's neighbourhood of that half-width."""
    rng = np.random.default_rng(5)
    grid = CatalogGrid(0.0, 0.0, 4000.0, 4000.0, rows=ROWS, columns=COLUMNS, crs_token="EPSG:5070")
    storms = []
    y, x = np.mgrid[0:ROWS, 0:COLUMNS]
    for j in range(STORMS):
        date = datetime(1980, 1, 15) + timedelta(days=357 * j)  # noqa: DTZ001 - a storm date is naive UTC
        centre_y, centre_x = rng.uniform(5, 25), rng.uniform(5, 35)
        field = rng.uniform(2.0, 14.0) * np.exp(-((y - centre_y) ** 2 + (x - centre_x) ** 2) / 90.0)
        hours = HOURS - 1 if j == STORMS - 1 else HOURS
        block = np.repeat(field[None] / hours, hours, axis=0).astype(np.float32)
        if j == spike[0]:
            r, c = spike[1], spike[2]
            if dry:
                block[:, r - dry:r + dry + 1, c - dry:c + dry + 1] = 0.0
            block[:, r, c] = spike[3] / hours
        storms.append(StormBlock(date, block, footprint_row=0, footprint_column=0, source_row=int(centre_y), source_column=int(centre_x),
                                 source_basin_average_depth=float(field.mean()), exposure_years=45.0))
    write_blob(path, grid, storms, 45.0, provenance=BlobProvenance(selection="a test fixture"))


def spiked_study(built, tmp_path, dry: int = 0, **changes):  # noqa: F811 - the imported fixture
    study = built[0]
    root = tmp_path / "copy"
    shutil.copytree(study.catalog.parent, root)
    write_spiked(root / study.catalog.name, dry=dry)
    copy = replace(study, catalog=root / study.catalog.name, geometry=root / study.geometry.name, data_dir=root / "data",
                   out_dir=root / "out", **changes)
    measure.run_totals(copy, common.NO_PROGRESS)
    return copy


def _patch(study):
    with np.load(study.work / "qaqc_patch.npz") as patch:
        return {key: patch[key].copy() for key in patch.files}


def test_an_isolated_storm_total_is_corrected_hour_by_hour_and_recorded(built, tmp_path):  # noqa: F811
    # Arrange
    study = spiked_study(built, tmp_path)

    # Act
    verdicts = isolated_totals.run(study)

    # Assert: each of the cell's hours takes its neighbours' hourly median, in the patch the later steps apply
    patch = _patch(study)
    mine = (patch["rule"] == "total_isolated") & (patch["storm"] == SPIKE[0])
    assert mine.sum() == HOURS and set(zip(patch["row"][mine].tolist(), patch["column"][mine].tolist(), strict=True)) == {SPIKE[1:3]}
    assert np.allclose(patch["found_in"][mine], SPIKE[3] / HOURS)
    totals = np.load(study.totals_qc)
    assert totals[SPIKE[0], SPIKE[1], SPIKE[2]] == pytest.approx(float(patch["written_in"][mine].sum()), rel=1e-5)
    assert totals[SPIKE[0], SPIKE[1], SPIKE[2]] < 0.2 * SPIKE[3]
    rows = common.read_commented_csv(study.tables / "qaqc_totals.csv")
    assert [(r["storm"], r["row"], r["column"]) for r in rows] == [tuple(str(v) for v in SPIKE[:3])]
    assert float(rows[0]["found_in"]) == pytest.approx(SPIKE[3], rel=1e-4) and float(rows[0]["ratio"]) >= 5.0
    rule = next(r for r in common.read_commented_csv(study.tables / "qaqc_rules.csv") if r["rule"] == "total_isolated")
    assert (rule["severity"], rule["corrected"]) == ("error", "1")
    assert verdicts is None  # corrected under the bins, so no depth warning either
    assert isolated_totals.run_measure(study, common.NO_PROGRESS) is None


def test_a_total_beside_a_dry_median_is_corrected_to_its_dry_neighbours(built, tmp_path):  # noqa: F811
    # Arrange: the spike's 7 by 7 neighbourhood rains nothing, so its median is 0 and its ratio unbounded
    study = spiked_study(built, tmp_path, dry=3)

    # Act
    isolated_totals.run(study)

    # Assert
    rows = common.read_commented_csv(study.tables / "qaqc_totals.csv")
    assert [(r["row"], r["column"], r["ratio"]) for r in rows] == [(str(SPIKE[1]), str(SPIKE[2]), "inf")]
    assert np.load(study.totals_qc)[SPIKE[0], SPIKE[1], SPIKE[2]] == 0.0


def test_under_warn_an_isolated_total_stops_the_study_at_the_qaqc_gate_naming_the_cell(built, tmp_path):  # noqa: F811
    # Arrange
    study = spiked_study(built, tmp_path, isolated_totals=IsolatedTotalSettings(rule="warn"))

    # Act
    verdicts = isolated_totals.run(study)

    # Assert: a failed gate naming the storm, the cell, its total and its neighbours' median, and the remedy; nothing corrected
    gate = next(v for v in verdicts if v.check == "total-isolated")
    assert (gate.gate, gate.grade) == ("catalog", "fail")
    assert f"storm {SPIKE[0]}" in gate.detail and f"row {SPIKE[1]}, column {SPIKE[2]}" in gate.detail and "90.00 in" in gate.detail
    assert "median" in gate.detail and "total_isolated" in gate.fix
    assert not (_patch(study)["rule"] == "total_isolated").any()
    assert ("depth-bins", "warn") in [(v.check, v.grade) for v in verdicts]  # left at 90 in, deeper than the bins


def test_the_correction_ratio_is_a_setting(built, tmp_path):  # noqa: F811
    # Arrange: a ratio the spike does not reach
    study = spiked_study(built, tmp_path, isolated_totals=IsolatedTotalSettings(ratio=1000.0))

    # Act
    verdicts = isolated_totals.run(study)

    # Assert: left as found, a warning as before, so the depth check warns of the 90 in total
    assert not (_patch(study)["rule"] == "total_isolated").any()
    assert [(v.check, v.grade) for v in verdicts] == [("depth-bins", "warn")]
    assert not (study.tables / "qaqc_totals.csv").exists()


def test_the_measure_turns_a_depth_beyond_its_bins_into_a_failed_catalog_gate(built, tmp_path):  # noqa: F811
    # Arrange: the spike left in place, so the measure meets a depth beyond its 80 in bins
    study = spiked_study(built, tmp_path, isolated_totals=IsolatedTotalSettings(ratio=1000.0))
    isolated_totals.run(study)

    # Act
    verdicts = isolated_totals.run_measure(study, common.NO_PROGRESS)

    # Assert: a gate, not a crash, with the depth and the remedy
    assert [(v.gate, v.check, v.grade) for v in verdicts] == [("catalog", "depth-bins", "fail")]
    assert "80 in" in verdicts[0].line and "total_isolated" in verdicts[0].fix


def test_a_study_with_nothing_flagged_keeps_its_qaqc_output_bit_for_bit(built, tmp_path):  # noqa: F811
    # Arrange: the fixture's own catalog, which holds no isolated total, under either rule and under the qaqc step alone
    from stochastics.study.sst_steps import qaqc as qaqc_step

    study = built[0]
    outputs = {}
    for mode in ("correct", "warn", "qaqc only"):
        root = tmp_path / mode.replace(" ", "-")
        shutil.copytree(study.catalog.parent, root)
        copy = replace(study, catalog=root / study.catalog.name, geometry=root / study.geometry.name, data_dir=root / "data",
                       out_dir=root / "out", isolated_totals=None if mode == "qaqc only" else IsolatedTotalSettings(rule=mode))

        # Act
        assert (qaqc_step.run(copy) if mode == "qaqc only" else isolated_totals.run(copy)) is None
        outputs[mode] = (np.load(copy.totals_qc).tobytes(), {k: v.tobytes() for k, v in _patch(copy).items()},
                         {name: (copy.tables / name).read_bytes() for name in ("qaqc_rules.csv", "qaqc_storms.csv", "qaqc_checks.csv")})

    # Assert: the same totals, patch and tables as the qaqc step writes alone
    assert outputs["correct"] == outputs["warn"] == outputs["qaqc only"]


def test_the_rules_settings_are_read_from_the_qaqc_block_and_kept_out_of_qaqc_settings():
    # Act
    block, settings = split_settings({"isolation_floor_in": 5.0, "total_isolated": "warn", "total_correct_ratio": 6.0})
    only, defaults = split_settings({"total_isolated": "correct"})

    # Assert
    assert block == {"isolation_floor_in": 5.0} and settings == IsolatedTotalSettings(rule="warn", ratio=6.0)
    assert only is None and defaults == IsolatedTotalSettings()
    assert "total_isolated" not in {f for f in QaqcSettings.__dataclass_fields__}
    with pytest.raises(ValueError, match="total_isolated"):
        IsolatedTotalSettings(rule="ignore")
    with pytest.raises(ValueError, match="total_correct_ratio"):
        IsolatedTotalSettings(ratio=1.0)


def test_changing_the_ratio_stales_the_qaqc_step_and_no_pot_product(built, tmp_path):  # noqa: F811
    # Arrange: two copies of a study, the second at another correction ratio
    from stochastics.study.sst_run import _Hashes, _digest
    from stochastics.study.sst_steps import pot_stamps

    study = built[0]
    other = replace(study, isolated_totals=IsolatedTotalSettings(ratio=6.0))
    steps = {s.name: s for s in STEPS}

    # Act
    digests = [_digest(steps["qaqc"], s, "", _Hashes(s)) for s in (study, other)]
    records = [json.dumps(asdict(pot_stamps.qaqc_settings(s)), sort_keys=True) for s in (study, other)]  # the QA/QC part of record_inputs

    # Assert: the qaqc step's digest holds the ratio; the POT record's stamp, which holds the QA/QC properties, does not
    assert digests[0] != digests[1]
    assert records[0] == records[1]


@pytest.mark.parametrize("message", ["A depth of 87.0349 exceeds the 80.0 in the bins hold.",
                                     "A depth above 87.035 in exceeds the 80.0 in the bins hold.",
                                     "A depth of inf exceeds the 80.0 in the bins hold."])
def test_both_of_the_measures_bin_refusals_become_the_gate(built, tmp_path, monkeypatch, message):  # noqa: F811
    # Arrange: the measure refusing in the form depth_bins writes and in the form of its point tally
    def refuse(study, progress):
        raise ValueError(message)

    monkeypatch.setattr(measure, "run", refuse)

    # Act
    verdicts = isolated_totals.run_measure(built[0], common.NO_PROGRESS)

    # Assert
    assert [(v.check, v.grade) for v in verdicts] == [("depth-bins", "fail")]


def test_a_corrected_storms_finding_row_names_the_deepest_hour_left(built, tmp_path):  # noqa: F811
    # Act
    study = spiked_study(built, tmp_path)
    isolated_totals.run(study)

    # Assert: the storm is listed with the corrected cell-hours as errors and the deepest hourly value the patch leaves
    row = next(r for r in common.read_commented_csv(study.tables / "qaqc_storms.csv") if r["storm"] == str(SPIKE[0]))
    assert int(row["errors"]) >= HOURS and float(row["largest_found_in"]) == pytest.approx(round(SPIKE[3] / HOURS, 2))
    patch = _patch(study)
    assert float(row["largest_after_in"]) == pytest.approx(round(float(patch["written_in"][patch["storm"] == SPIKE[0]].max()), 2))
    assert float(row["largest_after_in"]) < SPIKE[3] / HOURS


def test_a_qaqc_block_that_is_not_an_object_is_refused(tmp_path):
    # Arrange
    from stochastics.study.sst_study import SstStudy

    document = {"name": "basin", "basin": {"basin": "Test", "short_name": "T", "record": "AORC", "record_period": "1980-2024",
                                           "record_years": 45},
                "watershed": "watershed.geojson", "domain": "domain.geojson", "data_dir": "data", "out_dir": "out", "qaqc": None}
    (tmp_path / "study.json").write_text(json.dumps(document), "utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="JSON object"):
        SstStudy.from_file(tmp_path / "study.json")


def test_warn_identifies_without_stopping_when_qaqc_corrects_nothing(built, tmp_path):  # noqa: F811
    # Arrange: QA/QC set to identify only
    study = spiked_study(built, tmp_path, qaqc=QaqcSettings(correct=False), isolated_totals=IsolatedTotalSettings(rule="warn"))

    # Act
    verdicts = isolated_totals.run(study) or []

    # Assert: listed, not corrected, and no failed gate
    assert "total-isolated" not in [v.check for v in verdicts]
    assert not (_patch(study)["rule"] == "total_isolated").any()
