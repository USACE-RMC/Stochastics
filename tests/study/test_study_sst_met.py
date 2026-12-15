"""The meteorology step's correlation of temperature fields with NaN cells: the direct sum at every placement, not one NaN spread by the FFT.

A co-catalog's temperature block is NaN past the cells its storm's placements read. Two kernels on a small grid, placements inside it.
"""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.study.sst_steps import measure, met

SHAPE = (40, 52)


def setting():
    rng = np.random.default_rng(29)
    kernels = np.zeros((2, *SHAPE))
    kernels[0, 5:12, 6:15] = rng.uniform(0.1, 1.0, (7, 9))
    kernels[1, 8:11, 9:13] = rng.uniform(0.1, 1.0, (3, 4))
    kernels /= kernels.sum(axis=(1, 2), keepdims=True)
    row_shift, column_shift = rng.integers(-5, 25, 400), rng.integers(-6, 30, 400)
    field = rng.uniform(30.0, 90.0, SHAPE)
    return kernels, row_shift, column_shift, field


def direct_sum(kernels, row_shift, column_shift, field) -> np.ndarray:
    surface = np.zeros((len(kernels), row_shift.size))
    for k, kernel in enumerate(kernels):
        rows, columns = np.nonzero(kernel)
        for p, (dr, dc) in enumerate(zip(row_shift, column_shift, strict=True)):
            surface[k, p] = np.sum(kernel[rows, columns] * field[rows + dr, columns + dc])
    return surface


def test_a_placement_reaching_a_missing_cell_is_nan_and_every_other_the_direct_sum():
    # Arrange: a band of missing cells that some placements of each kernel reach and others do not.
    kernels, row_shift, column_shift, field = setting()
    field[30:, :] = np.nan
    field[:, 45:] = np.nan
    pad, spectra = measure.correlation_spectrum(kernels, SHAPE)
    cells = met.MissingCells(kernels, SHAPE, row_shift, column_shift)

    # Act
    found = cells.correlate(field, spectra, pad)

    # Assert: the NaN placements are those the direct sum makes NaN, and only them; the FFT alone spreads the NaN everywhere.
    expected = direct_sum(kernels, row_shift, column_shift, field)
    assert 0 < np.isnan(expected).sum() < expected.size
    np.testing.assert_array_equal(np.isnan(found), np.isnan(expected))
    np.testing.assert_allclose(found, expected, rtol=0.0, atol=1e-10)
    assert np.isnan(measure.correlate(field, spectra, pad, row_shift, column_shift)).all()


def test_the_pair_moments_leave_out_the_placements_not_kept():
    # Arrange: three regions' surfaces with NaN where a placement reads a gap; the last region keeps none.
    rng = np.random.default_rng(31)
    surface = rng.uniform(30.0, 90.0, (3, 50))
    keep = rng.uniform(size=(3, 50)) > 0.3
    keep[2] = False
    surface[~keep] = np.nan

    # Act
    mean, square = met.pair_moments(surface, keep)

    # Assert
    for r in range(2):
        np.testing.assert_allclose([mean[r], square[r]], [surface[r, keep[r]].mean(), (surface[r, keep[r]] ** 2).mean()], rtol=1e-14)
    assert mean[2] == 0.0 and square[2] == 0.0


def test_a_field_with_no_missing_cell_is_correlated_as_it_is():
    # Arrange
    kernels, row_shift, column_shift, field = setting()
    pad, spectra = measure.correlation_spectrum(kernels, SHAPE)
    cells = met.MissingCells(kernels, SHAPE, row_shift, column_shift)

    # Act
    found = cells.correlate(field, spectra, pad)

    # Assert
    assert found.tobytes() == measure.correlate(field, spectra, pad, row_shift, column_shift).tobytes()


def test_a_cell_nan_on_every_day_is_unread_and_one_nan_on_one_day_is_a_missing_hour():
    # Arrange
    from stochastics.study.sst_steps.met import unread_cells

    block = np.ones((28, 3, 4))
    block[:, 0, :] = np.nan
    block[5, 2, 1] = np.nan

    # Act
    unread = unread_cells(block)

    # Assert
    assert unread[0].all() and not unread[1:].any()


class _Read(Exception):
    """Raised by the stand-in record loader with the path it was given."""


def _loader(path):
    raise _Read(path)


def test_the_step_reads_the_met_record_before_the_record_series(tmp_path, monkeypatch):
    # Arrange
    import met_fixture

    met_fixture.install(monkeypatch)
    monkeypatch.setattr(met, "load_record", _loader)
    study = met_fixture.study(tmp_path)
    study.met_record, study.record_series = tmp_path / "met.json", tmp_path / "series.json"

    # Act
    with pytest.raises(_Read) as read:
        met.write_variant(study, met_fixture.VARIANT)

    # Assert
    assert read.value.args[0] == tmp_path / "met.json"


def test_without_a_met_record_the_step_reads_the_record_series(tmp_path, monkeypatch):
    # Arrange
    import met_fixture

    met_fixture.install(monkeypatch)
    monkeypatch.setattr(met, "load_record", _loader)
    study = met_fixture.study(tmp_path)
    study.met_record, study.record_series = None, tmp_path / "series.json"

    # Act
    with pytest.raises(_Read) as read:
        met.write_variant(study, met_fixture.VARIANT)

    # Assert
    assert read.value.args[0] == tmp_path / "series.json"


def test_the_record_side_reads_every_member_the_record_holds():
    assert met.record_members(["A", "B"], {"A": 0, "B": 1}, {"A": 1.0, "B": 2.0}) == ["A", "B"]


def test_a_member_that_is_the_whole_of_the_others_and_absent_from_the_record_is_left_out():
    # A sub-basins folder that also holds the watershed polygon lists the basin itself as one more member.
    assert met.record_members(["A", "W", "B"], {"A": 0, "B": 1}, {"A": 1.0, "W": 3.0, "B": 2.0}) == ["A", "B"]


def test_any_other_member_absent_from_the_record_is_refused():
    with pytest.raises(ValueError, match="C"):
        met.record_members(["A", "B", "C"], {"A": 0, "B": 1}, {"A": 1.0, "B": 2.0, "C": 0.5})
