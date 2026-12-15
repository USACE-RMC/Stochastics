"""A named normal grid with filled gaps: accepted up to a share of the domain's data cells, and graded by the inputs gate."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_steps.common import FILLED_SHARE_LIMIT, choose_normal, normal_covers, normal_gap_share


def write_grid(folder, name, gaps):
    np.savez(folder / f"{name}.npz", values=np.ones(gaps.shape), gaps=gaps)


def test_a_named_grid_with_a_few_filled_cells_is_chosen_and_its_share_reported(tmp_path):
    valid = np.ones((10, 10), dtype=bool)
    gaps = np.zeros((10, 10), dtype=bool)
    gaps[0, :5] = True                      # 5 % of the data cells filled
    write_grid(tmp_path, "atlas14-100", gaps)
    assert normal_gap_share("atlas14-100", valid, tmp_path) == pytest.approx(0.05)
    assert choose_normal("atlas14-100", valid, tmp_path) == "atlas14-100"
    assert not normal_covers("atlas14-100", valid, tmp_path)   # strict coverage, as the default choice reads it


def test_a_named_grid_filled_beyond_the_limit_is_refused(tmp_path):
    valid = np.ones((10, 10), dtype=bool)
    gaps = np.zeros((10, 10), dtype=bool)
    gaps[:2, :] = True                       # 20 %
    assert 0.20 > FILLED_SHARE_LIMIT
    write_grid(tmp_path, "atlas14-100", gaps)
    with pytest.raises(FileNotFoundError, match="does not cover"):
        choose_normal("atlas14-100", valid, tmp_path)


def test_the_default_choice_still_falls_back_on_any_gap(tmp_path):
    valid = np.ones((10, 10), dtype=bool)
    gaps = np.zeros((10, 10), dtype=bool)
    gaps[0, 0] = True
    write_grid(tmp_path, "atlas14-100", gaps)
    write_grid(tmp_path, "aorc-mean", np.zeros((10, 10), dtype=bool))
    assert choose_normal("default", valid, tmp_path) == "aorc-mean"


def test_gaps_off_the_data_cells_do_not_count(tmp_path):
    valid = np.zeros((10, 10), dtype=bool)
    valid[5:, :] = True
    gaps = np.zeros((10, 10), dtype=bool)
    gaps[:5, :] = True
    write_grid(tmp_path, "atlas14-100", gaps)
    assert normal_gap_share("atlas14-100", valid, tmp_path) == 0.0


def test_the_inputs_gate_warns_on_filled_cells_of_a_named_grid(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from stochastics.study import sst_steps
    from stochastics.study.sst_steps import common

    gaps = np.zeros((10, 10), dtype=bool)
    gaps[0, :4] = True
    write_grid(tmp_path, "atlas14-100", gaps)
    monkeypatch.setattr(common, "data_valid", lambda study: np.ones((10, 10), dtype=bool))
    study = SimpleNamespace(recipe=SimpleNamespace(normal_grid=SimpleNamespace(name="atlas14-100")), normals=tmp_path)
    (verdict,) = sst_steps._normal_coverage(study)
    assert (verdict.gate, verdict.check, verdict.grade, verdict.value) == ("inputs", "normal-grid-coverage", "warn", pytest.approx(0.04))
    study.recipe.normal_grid.name = "default"
    assert sst_steps._normal_coverage(study) is None
