"""The FFT pair table of the parametric path: the generic table's measure with exact depths for drawn pairs.

``TranspositionDepthTable.create(..., method="fft")`` evaluates every (storm, placement) pair's peak-duration depth by
FFT correlation of the storm's hourly fields with the watershed weights; the pair order, nominal probabilities and
dry pairs equal the generic table's, the depths agree to round-off, and ``pair_peaks`` gives the exact-order depth
and peak start of any pair bit for bit. The sampler built on it draws its bands from the FFT depths and writes the
exact depth, start, target and multiplier of every drawn pair, and a parametric run's basin curve equals the exact
table's run.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.recipe import GridDeclaration
from stochastics.recipe.parametric import parametric_rainfall_curves
from stochastics.sampling.events import create_event_sampler
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.depth_table import DEPTH_METHODS, TranspositionDepthTable, context_fingerprint
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.scaling import compute_scale_factor

RELATIVE = 1e-12
"""The largest relative difference allowed between an FFT pair depth and the exact one."""


def planar_kernels(storms: int = 24, seed: int = 5) -> ResponseKernels:
    """Prepared kernels of a two-dimensional catalog: localized storms (dry cells and dry pairs) over an irregular basin.

    A 14 by 17 grid; each storm is six hourly fields of gamma depths inside a random rectangle (dry elsewhere), with
    some fields scaled to tiny depths; the watershed is an irregular 5 by 4 mask with fractional weights and two
    sub-basins, placed anywhere in the full-grid domain.
    """
    rows, columns, steps = 14, 17, 6
    rng = np.random.default_rng(seed)
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=rows, columns=columns, crs="TEST")
    out = []
    for k in range(storms):
        block = np.zeros((steps, rows, columns))
        top, left = int(rng.integers(0, rows - 3)), int(rng.integers(0, columns - 3))
        height, width = int(rng.integers(2, 6)), int(rng.integers(2, 7))
        core = block[:, top:top + height, left:left + width]
        core[...] = rng.gamma(1.5, 2.0, size=core.shape)
        block[rng.random(steps) < 0.3] = 0.0
        if k % 7 == 3:
            block *= 1e-9
        date = datetime(1990, 1, 1) + timedelta(days=int(rng.integers(0, 20 * 365)))
        out.append(CatalogStorm(block.astype(np.float32), 0, 0, 1.0, date, 0, 0, float(block.sum(0).max()), 20.0))
    catalog = StormCatalog(grid, out, 20.0, 2.0, 1.0)
    cells = [r * columns + c for r in range(5) for c in range(4) if (r + c) % 5 != 4]
    weights = [0.25 + 0.75 * ((r * 3 + c) % 4) / 3 for r in range(5) for c in range(4) if (r + c) % 5 != 4]
    basin = CellWeightMask(grid, cells, weights, float(sum(weights)))
    west = [i for i, cell in enumerate(cells) if cell % columns < 2]
    east = [i for i, cell in enumerate(cells) if cell % columns >= 2]
    sub_basins = [CellWeightMask(grid, [cells[i] for i in part], [weights[i] for i in part],
                                 float(sum(weights[i] for i in part))) for part in (west, east)]
    domain = CellWeightMask(grid, list(range(rows * columns)), [1.0] * (rows * columns), float(rows * columns))
    return ResponseKernels(catalog, basin, valid_placements(basin, domain), sub_basins).prepare()


@pytest.fixture(scope="module")
def kernels() -> ResponseKernels:
    """The two-dimensional catalog's kernels."""
    return planar_kernels()


@pytest.mark.parametrize("duration", [2.0, 2.5, 6.0])
def test_the_fft_table_is_the_generic_measure_with_round_off_depths(kernels, duration):
    # Arrange
    exact = TranspositionDepthTable.create(kernels, duration)

    # Act
    fft = TranspositionDepthTable.create(kernels, duration, method="fft")

    # Assert
    assert exact.method == "exact" and fft.method == "fft" and DEPTH_METHODS == ("exact", "fft")
    assert fft.storm_indices.tobytes() == exact.storm_indices.tobytes()
    assert fft.placement_indices.tobytes() == exact.placement_indices.tobytes()
    assert fft.nominal_probabilities.tobytes() == exact.nominal_probabilities.tobytes()
    dry = exact.depths == 0.0
    assert dry.any() and np.array_equal(fft.depths == 0.0, dry)
    assert np.all(fft.peak_start_hours[dry] == 0.0)
    tiny = exact.depths[~dry] < 1e-6
    assert tiny.any()
    np.testing.assert_allclose(fft.depths, exact.depths, rtol=RELATIVE, atol=0.0)


def test_pair_peaks_are_the_exact_order_values_bit_for_bit(kernels):
    # Arrange
    exact = TranspositionDepthTable.create(kernels, 2.5)
    fft = TranspositionDepthTable.create(kernels, 2.5, method="fft")
    pairs = np.random.default_rng(0).integers(0, exact.pair_count, 400)

    # Act
    depths, starts = fft.pair_peaks(pairs)
    again = fft.pair_peaks(pairs[::-1])

    # Assert
    assert depths.tobytes() == exact.depths[pairs].tobytes()
    assert starts.tobytes() == exact.peak_start_hours[pairs].tobytes()
    assert again[0].tobytes() == exact.depths[pairs[::-1]].tobytes()
    assert [d.tobytes() for d in exact.pair_peaks(pairs)] == [depths.tobytes(), starts.tobytes()]
    with pytest.raises(ValueError, match="pair"):
        fft.pair_peaks([exact.pair_count])


def test_the_method_is_bound_into_the_fingerprints(kernels):
    # Arrange
    exact = TranspositionDepthTable.create(kernels, 2.0)

    # Act
    fft = TranspositionDepthTable.create(kernels, 2.0, method="fft")

    # Assert
    assert fft.context_fingerprint != exact.context_fingerprint
    assert fft.metric_fingerprint != exact.metric_fingerprint
    assert fft.context_fingerprint == context_fingerprint(kernels, 2.0, method="fft")
    assert exact.context_fingerprint == context_fingerprint(kernels, 2.0)
    rebound = fft.rebind(kernels)
    assert rebound.method == "fft" and rebound.context_fingerprint == fft.context_fingerprint
    with pytest.raises(ValueError, match="critical duration"):
        TranspositionDepthTable.create(kernels, None, method="fft")
    with pytest.raises(ValueError, match="method"):
        TranspositionDepthTable.create(kernels, 2.0, method="direct")


def test_the_fft_sampler_draws_the_exact_bands_and_writes_exact_drawn_rows(kernels):
    # Arrange
    parent = RainfallParentDefinition.annual_gev(4.0, 1.5, 0.1, 2.0, "mm")
    ends = (0.3, 0.6, 0.9, 1.0)
    exact = create_event_sampler(kernels, depth_units="mm", critical_duration_hours=2.0, band_probability_ends=ends,
                                 parent=parent, depth_method="exact", pattern_pairing="rank-band")
    sampler = create_event_sampler(kernels, depth_units="mm", critical_duration_hours=2.0, band_probability_ends=ends,
                                   parent=parent, pattern_pairing="rank-band")
    uniforms = np.random.default_rng(1).random((2000, 4))

    # Act
    rows = sampler.sample_rows(*uniforms.T)
    reference = exact.sample_rows(*uniforms.T)

    # Assert: no pair sits within round-off of a band edge here, so the bands and every draw agree
    assert sampler.depth_table.method == "fft" and exact.depth_table.method == "exact"
    assert [b.pair_count for b in sampler.bands] == [b.pair_count for b in exact.bands]
    assert [b.nominal_probability for b in sampler.bands] == [b.nominal_probability for b in exact.bands]
    pairs = rows[:, 0].astype(np.int64)
    table = exact.depth_table
    assert rows[:, 4].tobytes() == table.depths[pairs].tobytes()
    assert rows[:, 5].tobytes() == table.peak_start_hours[pairs].tobytes()
    multipliers = [compute_scale_factor(d, t) for d, t in zip(rows[:, 4].tolist(), rows[:, 6].tolist(), strict=True)]
    assert rows[:, 7].tolist() == multipliers
    assert rows.tobytes() == reference.tobytes()
    event = sampler.sample(*uniforms[7])
    assert event.catalog_depth == float(table.depths[event.pair_index])
    selected = sampler.select_pattern_rows(np.full(5, 0.2), uniforms[:5, 1], uniforms[:5, 2])
    assert selected[:, 4].tobytes() == table.depths[selected[:, 0].astype(np.int64)].tobytes()
    support = sampler.copy_support_rows(pairs[:20])
    assert support[:, 4].tobytes() == table.depths[pairs[:20]].tobytes()


def test_the_plain_sampler_and_the_whole_block_table_stay_exact(kernels):
    # Act
    plain = create_event_sampler(kernels, depth_units="mm", critical_duration_hours=None, band_probability_ends=[1.0], pattern_pairing="rank-band")

    # Assert
    assert plain.depth_table.method == "exact"


def test_the_design_defaults_to_fft_and_keeps_the_method_out_of_its_document():
    # Arrange
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")

    # Act
    design = ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), pattern_pairing="rank-band")
    exact = ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), depth_method="exact", pattern_pairing="rank-band")

    # Assert
    assert design.depth_method == "fft" and exact.depth_method == "exact"
    assert exact.to_dict() == design.to_dict() and "depth_method" not in design.to_dict()
    assert ParametricTranspositionDesign.from_dict(exact.to_dict()).depth_method == "fft"
    assert exact.clone().depth_method == "exact"
    with pytest.raises(ValueError, match="depth method"):
        ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), depth_method="direct", pattern_pairing="rank-band")


@pytest.mark.parametrize("scaling_mode", ["entire_pattern", "peak_duration_window"])
def test_a_parametric_run_with_fft_depths_reads_the_exact_basin_curve(scaling_mode):
    # Arrange
    kernels = parametric_kernels()
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    magnitude = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=10, scale="uniform",
                                        rule="uniform_in_probability")
    grid = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
    aeps = (0.3, 0.1, 0.02, 0.005)
    runs = {}

    # Act
    for method in DEPTH_METHODS:
        design = ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), scaling_mode, magnitude=magnitude,
                                               depth_method=method, pattern_pairing="rank-band")
        runs[method] = parametric_rainfall_curves(design, kernels.catalog, kernels, grid=grid, scope="annual",
                                                  master_seed=11, events_per_stratum=50, aeps=aeps)

    # Assert
    exact, fft = runs["exact"], runs["fft"]
    assert fft.recipe.events()["multiplier"].tobytes() == exact.recipe.events()["multiplier"].tobytes()
    assert fft.deepest_pair_depth == exact.deepest_pair_depth
    np.testing.assert_allclose(fft.values[:, 0], exact.values[:, 0], rtol=RELATIVE, atol=0.0)
    np.testing.assert_allclose(fft.curves.level_at_aep[0], exact.curves.level_at_aep[0], rtol=RELATIVE, atol=0.0)
