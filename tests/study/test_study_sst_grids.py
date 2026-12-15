"""The AORC grids' smoothing: the split-year test on a planted field, one width for every grid of a study, and the grids a short record holds."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from stochastics.study.sst_steps import grids


def column_masks(shape, bands=4):
    """Return masks of equal column bands over a grid."""
    columns = np.array_split(np.arange(shape[1]), bands)
    rows = np.arange(shape[0])
    return [((rows[:, None] * shape[1] + c[None, :]).ravel(), np.ones(rows.size * c.size)) for c in columns]


def test_a_sharp_gradient_both_halves_hold_keeps_the_record_unsmoothed():
    # Arrange: a 3:1 step across the basin, the same in both halves, so any filter blurs what the held-out half keeps.
    field = np.where(np.arange(40)[None, :] < 20, 1.0, 3.0) * np.ones((30, 1))
    masks = column_masks(field.shape)

    # Act
    width, spreads = grids.choose_width(field, field.copy(), masks)

    # Assert
    assert width == 0.0 and spreads["0"] == 0.0
    assert grids.split_year_spread(field, field, masks, 40.0) > 0.0


def test_fewer_than_the_sub_basins_the_test_needs_keep_the_fixed_width():
    # Act / Assert
    field = np.ones((10, 10))
    assert grids.choose_width(field, field, column_masks(field.shape, 2)) == (grids.SMOOTH_KM, {})


def test_every_grid_shares_the_two_year_grids_width(tmp_path):
    # Arrange
    study = SimpleNamespace(tables=tmp_path)

    # Act
    before = grids.study_width(study)
    (tmp_path / "normal_grids.json").write_text(json.dumps({"grids": {"aorc-2": {"smooth_km": 10.0}}}), "utf-8")

    # Assert
    assert before is None and grids.study_width(study) == 10.0


def test_a_short_record_skips_the_aorc_grids_it_cannot_hold(monkeypatch):
    # Arrange: a six-year record, too short for the 10-year grid, and a recipe that names no AORC return period.
    from stochastics.study import sst_steps
    from stochastics.study.sst_steps import common

    written = []
    monkeypatch.setattr(grids, "write_grids", lambda study, ari, statistic, progress: written.append((statistic, ari)))
    monkeypatch.setattr(sst_steps, "_normal_coverage", lambda study: None)
    recipe = SimpleNamespace(normal_grid=SimpleNamespace(aorc_return_period=2.0))
    study = SimpleNamespace(years=(1980, 1985), atlas14=None, recipe=recipe)

    # Act
    sst_steps._normal_grids(study, common.NO_PROGRESS)

    # Assert: the 2-year grid and the mean only; the recipe's own return period would still be refused by write_grids.
    assert written == [("quantile", 2.0), ("mean", 2.0)]
