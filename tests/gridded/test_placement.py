"""Tests for FFT placement scoring against brute force and the reference operation order.

The first five tests carry over the brute-force pins of the reference scan's test suite:
correlation against direct sums, an edge-mass regression, correlation rather than
convolution, valid-placement containment, and the stride lattice.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

scipy_fft = pytest.importorskip("scipy.fft")

import stochastics.gridded.placement as placement  # noqa: E402
from stochastics.gridded.placement import (  # noqa: E402
    FFT_DIRECT_GATE,
    HOME_IDENTITY_GATE,
    KernelSpectrum,
    brute_force_placements,
    correlate_all_placements,
    correlate_with_kernels,
    fft_direct_gate,
    fft_pad_shape,
    home_identity_gate,
    kernel_spectrum,
    score_surfaces,
    strided_lattice_mask,
    valid_placement_mask,
)


def _random_case(seed: int, grid: tuple[int, int] = (14, 19),
                 kernel: tuple[int, int] = (4, 6)) -> tuple[np.ndarray, np.ndarray]:
    """Return three gamma-distributed fields with dry cells and a random anchored binary kernel."""
    rng = np.random.default_rng(seed)
    fields = rng.gamma(0.6, 8.0, size=(3, *grid))
    fields[:, rng.random(grid) < 0.2] = 0.0
    kern = rng.random(kernel) < 0.55
    kern[0, 0] = True
    return fields, kern


def _spectrum(kernel: np.ndarray, grid: tuple[int, int], workers: int = 1) -> KernelSpectrum:
    """Return a kernel spectrum at the kernel's own FFT size."""
    return kernel_spectrum(kernel, grid, fft_pad_shape(grid, [kernel.shape]), workers=workers)


def _same_bits(first: np.ndarray, second: np.ndarray) -> bool:
    """Return True when two float64 arrays are identical bit for bit."""
    return bool(np.array_equal(np.ascontiguousarray(first).view(np.uint64),
                               np.ascontiguousarray(second).view(np.uint64)))


def test_correlation_matches_brute_force_everywhere() -> None:
    """Every placement of every field equals the direct weighted sum."""
    fields, kern = _random_case(20260911)
    spectrum = _spectrum(kern, fields.shape[1:])
    surfaces = correlate_all_placements(fields, spectrum)
    for index in range(fields.shape[0]):
        reference = brute_force_placements(fields[index], kern.astype(float))
        assert reference.shape == spectrum.out_shape
        assert np.max(np.abs(surfaces[index] - reference)) < 1e-9 * max(1.0, np.abs(reference).max())


def test_edge_mass_regression_matches_brute_force() -> None:
    """Edge-mass regression: mass in opposite corners gives the brute-force surface, and placement (0, 0) holds only the origin cell's mass."""
    field = np.zeros((1, 10, 12))
    field[0, -1, -1] = 1000.0
    field[0, 0, 0] = 1.0
    kern = np.ones((3, 4), dtype=bool)
    surface = correlate_all_placements(field, _spectrum(kern, field.shape[1:]))[0]
    reference = brute_force_placements(field[0], kern.astype(float))
    assert np.max(np.abs(surface - reference)) < 1e-9
    assert abs(surface[0, 0] - 1.0) < 1e-9


def test_correlation_is_not_convolution() -> None:
    """An asymmetric kernel reads the field at placement plus kernel offset."""
    field = np.zeros((1, 6, 6))
    field[0, 2, 3] = 5.0
    kern = np.zeros((2, 3), dtype=bool)
    kern[1, 2] = True
    surface = correlate_all_placements(field, _spectrum(kern, field.shape[1:]))[0]
    assert abs(surface[1, 1] - 5.0) < 1e-9
    assert np.sum(np.abs(surface) > 1e-9) == 1


def test_valid_placement_mask_matches_direct_containment() -> None:
    """A placement is valid exactly when every kernel cell of non-zero weight is a valid cell."""
    rng = np.random.default_rng(7)
    valid = rng.random((12, 15)) < 0.7
    kern = rng.random((3, 4)) < 0.6
    kern[1, 1] = True
    fractional = np.where(kern, rng.uniform(0.05, 1.0, kern.shape), 0.0)
    for kernel in (kern, fractional):
        got = valid_placement_mask(valid, kernel)
        h, w = kernel.shape
        for i in range(valid.shape[0] - h + 1):
            for j in range(valid.shape[1] - w + 1):
                assert got[i, j] == bool(np.all(valid[i : i + h, j : j + w][kern])), (i, j)


def test_strided_lattice_is_top_left_multiples_of_stride() -> None:
    """The stride lattice keeps placements whose row and column are multiples of the stride."""
    mask = strided_lattice_mask((7, 9), stride=4)
    assert set(zip(*np.nonzero(mask))) == {(0, 0), (0, 4), (0, 8), (4, 0), (4, 4), (4, 8)}
    with pytest.raises(ValueError):
        strided_lattice_mask((7, 9), stride=0)


def test_pad_shape_reproduces_the_reference_fft_size() -> None:
    """The 748 by 465 grid with a 56 by 128 kernel pads to 810 by 600; several kernels use the largest dimensions."""
    assert fft_pad_shape((748, 465), [(56, 128)]) == (810, 600)
    expected = (scipy_fft.next_fast_len(748 + 60 - 1, real=True), scipy_fft.next_fast_len(465 + 128 - 1, real=True))
    assert fft_pad_shape((748, 465), [(56, 128), (60, 100)]) == expected
    with pytest.raises(ValueError):
        fft_pad_shape((10, 10), [(11, 2)])
    with pytest.raises(ValueError):
        fft_pad_shape((10, 10), [])


def test_reference_operation_order_is_reproduced_bitwise() -> None:
    """Surfaces equal the reference sequence rfft2, in-place product, irfft2, crop, in-place division."""
    fields, kern = _random_case(20260912, grid=(40, 33), kernel=(9, 7))
    grid = fields.shape[1:]
    pad = (scipy_fft.next_fast_len(grid[0] + kern.shape[0] - 1, real=True),
           scipy_fft.next_fast_len(grid[1] + kern.shape[1] - 1, real=True))
    out_shape = (grid[0] - kern.shape[0] + 1, grid[1] - kern.shape[1] + 1)
    kernel_hat = np.conj(scipy_fft.rfft2(kern.astype(np.float64), s=pad, workers=2))
    spectrum_reference = scipy_fft.rfft2(fields, s=pad, axes=(-2, -1), workers=2)
    spectrum_reference *= kernel_hat
    reference = scipy_fft.irfft2(spectrum_reference, s=pad, axes=(-2, -1), workers=2)[..., : out_shape[0], : out_shape[1]]
    reference /= float(kern.sum())
    spectrum = _spectrum(kern, grid, workers=2)
    assert (spectrum.pad, spectrum.out_shape, spectrum.weight_sum) == (pad, out_shape, float(kern.sum()))
    assert spectrum.grid_shape == grid
    surfaces = correlate_all_placements(fields, spectrum, workers=2)
    score_surfaces(surfaces, np.ones(out_shape, dtype=bool), (0, 0), spectrum.weight_sum)
    assert _same_bits(surfaces, reference)


def test_shared_field_spectrum_equals_single_kernel_surfaces_bitwise() -> None:
    """Scoring two kernels from one field transform reproduces each single-kernel surface exactly."""
    fields, binary = _random_case(20260913, grid=(31, 27), kernel=(6, 8))
    rng = np.random.default_rng(20260914)
    fractional = rng.random((9, 5))
    fractional[rng.random((9, 5)) < 0.3] = 0.0
    fractional[0, 0] = 0.5
    grid = fields.shape[1:]
    pad = fft_pad_shape(grid, [binary.shape, fractional.shape])
    for workers in (1, 2):
        spectra = [kernel_spectrum(binary, grid, pad, workers), kernel_spectrum(fractional, grid, pad, workers)]
        shared = correlate_with_kernels(fields, spectra, workers=workers)
        for surface, spectrum in zip(shared, spectra):
            assert surface.shape == (3, *spectrum.out_shape)
            assert _same_bits(surface, correlate_all_placements(fields, spectrum, workers=workers))


def test_kernels_with_different_pads_cannot_share_a_transform() -> None:
    """A shared transform needs one FFT size and one grid."""
    fields, kern = _random_case(1)
    grid = fields.shape[1:]
    first = _spectrum(kern, grid)
    second = kernel_spectrum(kern, grid, (first.pad[0] + 2, first.pad[1]))
    with pytest.raises(ValueError):
        correlate_with_kernels(fields, [first, second])
    with pytest.raises(ValueError):
        correlate_with_kernels(fields, [])


def test_scores_take_the_first_row_major_maximum() -> None:
    """Ties resolve to the first maximum in row-major order among valid placements."""
    surfaces = np.array([[[1.0, 3.0, 9.0, 2.0], [4.0, 5.0, 0.0, 9.0], [7.0, 9.0, 1.0, 1.0]]])
    scores = score_surfaces(surfaces.copy(), np.ones((3, 4), dtype=bool), (1, 1), 2.0)
    assert (scores.best_value.tolist(), scores.best_row.tolist(), scores.best_col.tolist()) == ([4.5], [0], [2])
    assert scores.home_value.tolist() == [2.5]
    assert scores.best_row.dtype == np.int32 and scores.best_col.dtype == np.int32
    mask = np.ones((3, 4), dtype=bool)
    mask[0, 2] = False
    later = score_surfaces(surfaces.copy(), mask, (1, 1), 2.0)
    assert (later.best_row.tolist(), later.best_col.tolist()) == ([1], [3])


def test_invalid_placements_never_win() -> None:
    """The global maximum at an invalid placement is ignored, even when it is infinite."""
    rng = np.random.default_rng(20260915)
    surfaces = rng.random((4, 5, 6))
    surfaces[:, 2, 3] = np.inf
    mask = rng.random((5, 6)) < 0.5
    mask[2, 3] = False
    mask[0, 0] = True
    scores = score_surfaces(surfaces.copy(), mask, (0, 0), 1.0)
    for batch in range(4):
        values = np.where(mask, surfaces[batch], -np.inf)
        flat_index = int(np.argmax(values))
        assert (scores.best_row[batch], scores.best_col[batch]) == divmod(flat_index, 6)
        assert mask[scores.best_row[batch], scores.best_col[batch]]
        assert scores.best_value[batch] == values.reshape(-1)[flat_index]


def test_score_surfaces_divides_before_taking_the_maximum() -> None:
    """Two values that differ before division and tie after it resolve to the earlier placement."""
    weight = 0.75
    first = 1.8
    while True:
        second = float(np.nextafter(first, np.inf))
        if first / weight == second / weight:
            break
        first = second
    surfaces = np.array([[[first, second]]])
    scores = score_surfaces(surfaces, np.ones((1, 2), dtype=bool), (0, 1), weight)
    assert (scores.best_row.tolist(), scores.best_col.tolist()) == ([0], [0])
    assert scores.best_value.tolist() == [first / weight]
    assert scores.home_value.tolist() == [second / weight]


def test_second_lattice_is_scored_with_unit_weight() -> None:
    """Scoring the stride lattice on already divided surfaces with weight 1.0 reproduces reference scores."""
    fields, kern = _random_case(20260916, grid=(30, 34), kernel=(5, 7))
    spectrum = _spectrum(kern, fields.shape[1:])
    valid_cells = np.random.default_rng(20260917).random(fields.shape[1:]) < 0.98
    valid_full = valid_placement_mask(valid_cells, kern)
    valid_s4 = valid_full & strided_lattice_mask(spectrum.out_shape)
    assert valid_s4.any()
    reference = correlate_all_placements(fields, spectrum).copy()
    reference /= spectrum.weight_sum
    flat = reference.reshape(3, -1)
    surfaces = correlate_all_placements(fields, spectrum)
    full = score_surfaces(surfaces, valid_full, (2, 3), spectrum.weight_sum)
    strided = score_surfaces(surfaces, valid_s4, (2, 3), 1.0)
    for scores, mask in ((full, valid_full), (strided, valid_s4)):
        masked = np.where(~mask.reshape(-1)[None, :], -np.inf, flat)
        best = np.argmax(masked, axis=1)
        assert _same_bits(scores.best_value, masked[np.arange(3), best])
        assert scores.best_row.tolist() == (best // spectrum.out_shape[1]).tolist()
        assert scores.best_col.tolist() == (best % spectrum.out_shape[1]).tolist()
        assert _same_bits(scores.home_value, reference[:, 2, 3])


def test_score_surfaces_validation() -> None:
    """Bad surfaces, masks, homes, and weights raise ValueError."""
    surfaces = np.ones((2, 3, 4))
    mask = np.ones((3, 4), dtype=bool)
    with pytest.raises(ValueError):
        score_surfaces(surfaces.copy(), np.zeros((3, 4), dtype=bool), (0, 0), 1.0)
    with pytest.raises(ValueError):
        score_surfaces(surfaces.copy(), np.ones((4, 3), dtype=bool), (0, 0), 1.0)
    with pytest.raises(ValueError):
        score_surfaces(surfaces.copy(), mask, (3, 0), 1.0)
    with pytest.raises(ValueError):
        score_surfaces(surfaces.copy(), mask, (0, 0), 0.0)
    with pytest.raises(ValueError):
        score_surfaces(surfaces.astype(np.float32), mask, (0, 0), 1.0)


def test_gates_are_small_on_random_fields_and_large_on_corruption() -> None:
    """Both gates pass on exact FFT output and fail on perturbed surfaces or home series."""
    fields, kern = _random_case(20260918, grid=(24, 29), kernel=(5, 6))
    spectrum = _spectrum(kern, fields.shape[1:])
    valid = valid_placement_mask(np.ones(fields.shape[1:], dtype=bool), kern)
    home = (2, 3)
    surfaces = correlate_all_placements(fields, spectrum)
    scores = score_surfaces(surfaces, valid, home, spectrum.weight_sum)
    h, w = kern.shape
    for index in range(3):
        assert fft_direct_gate(fields[index], kern, surfaces[index], valid, spectrum.weight_sum) <= FFT_DIRECT_GATE
        assert fft_direct_gate(fields[index], kern, surfaces[index] + 1e-3, valid, spectrum.weight_sum) > 1e-6
    exact_home = np.array([np.sum(fields[index, 2 : 2 + h, 3 : 3 + w] * kern) / spectrum.weight_sum for index in range(3)])
    assert home_identity_gate(exact_home, scores.home_value) <= HOME_IDENTITY_GATE
    assert home_identity_gate(exact_home, scores.home_value * (1.0 + 1e-6)) > HOME_IDENTITY_GATE


def test_fft_direct_gate_samples_every_step_th_valid_placement() -> None:
    """With 154 valid placements and 77 probes, only even-numbered valid placements are checked."""
    field = np.random.default_rng(20260919).random((13, 17))
    kern = np.ones((3, 4), dtype=bool)
    valid = np.ones((11, 14), dtype=bool)
    surface = brute_force_placements(field, kern.astype(float)) / 12.0
    unsampled = surface.copy()
    unsampled.reshape(-1)[3] += 1.0
    sampled = surface.copy()
    sampled.reshape(-1)[4] += 1.0
    assert fft_direct_gate(field, kern, unsampled, valid, 12.0, probe_placements=77) == 0.0
    assert fft_direct_gate(field, kern, sampled, valid, 12.0, probe_placements=77) > 0.5


def test_home_identity_gate_uses_a_unit_floor() -> None:
    """Relative differences divide by max(abs(exact), 1)."""
    exact = np.array([0.5, 100.0])
    fft = np.array([0.501, 100.1])
    expected = max(abs(0.501 - 0.5) / 1.0, abs(100.1 - 100.0) / 100.0)
    assert home_identity_gate(exact, fft) == expected
    with pytest.raises(ValueError):
        home_identity_gate(exact, fft[:1])


def test_brute_force_placements_closed_form() -> None:
    """A 2 by 2 box over 0..11 sums four neighbours."""
    field = np.arange(12, dtype=float).reshape(3, 4)
    assert brute_force_placements(field, np.ones((2, 2))).tolist() == [[10.0, 14.0, 18.0], [26.0, 30.0, 34.0]]


def test_kernel_spectrum_and_correlation_validation() -> None:
    """Pads below the reference size, empty weights, oversized kernels, and mismatched fields raise ValueError."""
    fields, kern = _random_case(3)
    grid = fields.shape[1:]
    with pytest.raises(ValueError):
        kernel_spectrum(kern, grid, (grid[0] + kern.shape[0] - 2, 64))
    with pytest.raises(ValueError):
        kernel_spectrum(np.zeros((2, 2)), grid, (32, 32))
    with pytest.raises(ValueError):
        kernel_spectrum(np.ones((15, 2)), grid, (64, 64))
    with pytest.raises(ValueError):
        kernel_spectrum(np.ones(3), grid, (64, 64))
    spectrum = _spectrum(kern, grid)
    with pytest.raises(ValueError):
        correlate_all_placements(fields.astype(np.float32), spectrum)
    with pytest.raises(ValueError):
        correlate_all_placements(fields[:, :-1, :], spectrum)


def test_correlation_rejects_non_finite_fields() -> None:
    """A batch holding a NaN or an infinite value raises ValueError in both correlation functions."""
    fields, kern = _random_case(20260920)
    spectrum = _spectrum(kern, fields.shape[1:])
    for value in (np.nan, np.inf, -np.inf):
        poisoned = fields.copy()
        poisoned[1, 6, 9] = value
        with pytest.raises(ValueError, match="finite"):
            correlate_all_placements(poisoned, spectrum)
        with pytest.raises(ValueError, match="finite"):
            correlate_with_kernels(poisoned, [spectrum])


def test_fft_direct_gate_returns_infinity_for_a_nan_probe() -> None:
    """A NaN at a probed placement makes the FFT-direct gate return infinity, which never passes."""
    field = np.random.default_rng(20260921).random((13, 17))
    kern = np.ones((3, 4), dtype=bool)
    valid = np.ones((11, 14), dtype=bool)
    surface = brute_force_placements(field, kern.astype(float)) / 12.0
    surface.reshape(-1)[4] = np.nan
    result = fft_direct_gate(field, kern, surface, valid, 12.0, probe_placements=77)
    assert result == math.inf
    assert not result <= FFT_DIRECT_GATE


def test_home_identity_gate_returns_infinity_for_nan_inputs() -> None:
    """A NaN in either home series makes the home identity gate return infinity, which never passes."""
    exact = np.array([0.5, 100.0])
    fft = np.array([0.501, 100.1])
    for first, second in ((np.array([np.nan, 100.0]), fft), (exact, np.array([0.501, np.nan]))):
        result = home_identity_gate(first, second)
        assert result == math.inf
        assert not result <= HOME_IDENTITY_GATE


def test_float32_kernel_weights_are_summed_in_float64() -> None:
    """A float32 kernel's weight sum is taken in float64, so a uniform 10 mm field passes the home identity gate."""
    kernel = (1.0 - np.random.default_rng(20260922).random((56, 128))).astype(np.float32)
    grid = (60, 132)
    spectrum = _spectrum(kernel, grid)
    assert spectrum.weight_sum == float(kernel.astype(np.float64).sum())
    field = np.full((1, *grid), 10.0)
    valid = valid_placement_mask(np.ones(grid, dtype=bool), kernel)
    scores = score_surfaces(correlate_all_placements(field, spectrum), valid, (2, 3), spectrum.weight_sum)
    assert home_identity_gate(np.array([10.0]), scores.home_value) <= HOME_IDENTITY_GATE


def _same_array(first: np.ndarray, second: np.ndarray) -> bool:
    """Return True when two arrays have one dtype and shape and identical bytes."""
    first, second = np.ascontiguousarray(first), np.ascontiguousarray(second)
    return first.dtype == second.dtype and first.shape == second.shape and first.tobytes() == second.tobytes()


@pytest.mark.parametrize("private", [True, False], ids=["private-backend", "public-functions"])
@pytest.mark.parametrize("fraction_shape", [(7, 9), (5, 16)], ids=["shared-size", "own-size"])
def test_correlation_workspace_surfaces_equal_the_public_correlations_bitwise(
        monkeypatch: pytest.MonkeyPatch, private: bool, fraction_shape: tuple[int, int]) -> None:
    """Uncropped workspace surfaces equal correlate_with_kernels, or correlate_all_placements per size, bit for bit."""
    grid = (37, 45)
    rng = np.random.default_rng(20260915)
    binary = rng.random((6, 9)) < 0.6
    binary[0, 0] = True
    fraction = rng.random(fraction_shape)
    pad = fft_pad_shape(grid, [binary.shape])
    shared = fft_pad_shape(grid, [binary.shape, fraction.shape]) == pad
    assert shared is (fraction_shape == (7, 9))
    spectra = [kernel_spectrum(binary, grid, pad),
               kernel_spectrum(fraction, grid, pad if shared else fft_pad_shape(grid, [fraction.shape]))]
    if private:
        assert all(placement._private_fft(grid, spectrum.pad) is not None for spectrum in spectra)
    else:
        monkeypatch.setattr(placement, "_private_fft", lambda grid_shape, size: None)
    workspace = placement._CorrelationWorkspace(spectra, 4)
    fields = rng.gamma(0.6, 8.0, size=(7, *grid))
    fields[:, rng.random(grid) < 0.3] = 0.0
    for start, stop in ((0, 4), (4, 7), (2, 3)):
        count = stop - start
        workspace.fields[:count] = fields[start:stop]
        surfaces = workspace.correlate(count)
        if shared:
            expected = correlate_with_kernels(fields[start:stop], spectra)
        else:
            expected = [correlate_all_placements(fields[start:stop], spectrum) for spectrum in spectra]
        for surface, reference, spectrum in zip(surfaces, expected, spectra):
            assert surface.shape == (count, *spectrum.pad) and surface.flags.c_contiguous
            assert _same_array(surface[:, : spectrum.out_shape[0], : spectrum.out_shape[1]], reference)


def test_placement_scorer_equals_score_surfaces_bitwise_on_both_lattices() -> None:
    """Gathered scores of undivided padded surfaces equal score_surfaces on a lattice and on a second, divided lattice."""
    rng = np.random.default_rng(20260917)
    out_shape, pad, home, weight = (23, 31), (27, 36), (3, 4), 13.0
    valid = rng.random(out_shape) < 0.6
    valid[home] = valid[0, 0] = True
    lattice = valid & strided_lattice_mask(out_shape)
    full_scorer = placement._PlacementScorer(valid, home, weight, pad, 8)
    lattice_scorer = placement._PlacementScorer(lattice, home, weight, pad, 8)
    for levels in (1, 3, 0):
        if levels:
            padded = rng.integers(0, levels, size=(5, *pad)).astype(np.float64) * 7.25
        else:
            padded = rng.gamma(0.6, 8.0, size=(5, *pad))
        original = padded.copy()
        surfaces = padded[:, : out_shape[0], : out_shape[1]].copy()
        full = score_surfaces(surfaces, valid, home, weight)
        stride4 = score_surfaces(surfaces, lattice, home, 1.0)
        for scorer, expected in ((full_scorer, full), (lattice_scorer, stride4)):
            actual = scorer.score(padded)
            for name in ("best_value", "best_row", "best_col", "home_value"):
                assert _same_array(getattr(actual, name), getattr(expected, name)), (levels, name)
        assert _same_array(padded, original)


def test_private_fft_is_none_when_no_backend_module_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a matching private backend module, workspaces fall back to the public scipy.fft functions."""
    monkeypatch.setattr(placement, "_PRIVATE_FFT_MODULES", (("scipy.fft._no_such_backend", "module"),))
    placement._private_fft.cache_clear()
    try:
        assert placement._private_fft((14, 19), (16, 24)) is None
    finally:
        placement._private_fft.cache_clear()


def test_workspace_and_scorer_reject_invalid_arguments() -> None:
    """Workspaces need spectra of one grid and a positive batch; scorers need a fitting mask, home, weight, and surfaces."""
    grid = (14, 19)
    spectrum = _spectrum(np.ones((4, 6), dtype=bool), grid)
    taller = _spectrum(np.ones((4, 6), dtype=bool), (15, 19))
    valid = np.ones(spectrum.out_shape, dtype=bool)
    workspace = placement._CorrelationWorkspace([spectrum], 2)
    scorer = placement._PlacementScorer(valid, (0, 0), 24.0, spectrum.pad, 2)
    calls = [
        lambda: placement._CorrelationWorkspace([], 2),
        lambda: placement._CorrelationWorkspace([spectrum, taller], 2),
        lambda: placement._CorrelationWorkspace([spectrum], 0),
        lambda: workspace.correlate(0),
        lambda: workspace.correlate(3),
        lambda: placement._PlacementScorer(valid.astype(np.int8), (0, 0), 24.0, spectrum.pad, 2),
        lambda: placement._PlacementScorer(np.zeros_like(valid), (0, 0), 24.0, spectrum.pad, 2),
        lambda: placement._PlacementScorer(valid, (valid.shape[0], 0), 24.0, spectrum.pad, 2),
        lambda: placement._PlacementScorer(valid, (0, 0), 0.0, spectrum.pad, 2),
        lambda: placement._PlacementScorer(valid, (0, 0), 24.0, (5, 5), 2),
        lambda: placement._PlacementScorer(valid, (0, 0), 24.0, spectrum.pad, 0),
        lambda: scorer.score(np.zeros((3, *spectrum.pad))),
        lambda: scorer.score(np.zeros((2, *spectrum.pad), dtype=np.float32)),
        lambda: scorer.score(np.zeros((2, spectrum.pad[0] + 1, spectrum.pad[1]))),
        lambda: scorer.score(np.zeros((2, *spectrum.pad))[:, ::-1]),
    ]
    for call in calls:
        with pytest.raises(ValueError):
            call()
