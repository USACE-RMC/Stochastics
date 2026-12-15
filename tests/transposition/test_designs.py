"""``transposition.designs``: the sampling-design seam, the uniform design, the enumerated-depth strata and design.

The tests that need an event loop (the uniform canary, the mass gate, the determinism ladder) run one here
(``drive``: per realization one storm stream and one placement stream, strata in order, events in order,
``pi_s / E_s`` weights, a filled realization state per realization under catalog uncertainty) and compare what
the loop would assemble: events, weights, raw weights and basin depths. This implementation is serial, so there
is no thread-count ladder; the prepared-bundle test is in ``test_prepared.py``; the configuration round trip is the
dictionary round trip, and a configuration change resets the prepared tables.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.bootstrap import StormCatalogSource
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.catalog.stratification import StormCatalogStratification
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.random import MersenneTwister, derive_seed, seed_vector
from stochastics.transposition.designs import (
    DESIGN_TYPES,
    EnumeratedDepthDesign,
    EnumeratedDepthStratification,
    ParametricTranspositionDesign,
    TranspositionRealizationState,
    TranspositionSamplingDesign,
    UniformTranspositionDesign,
)
from stochastics.transposition.enumeration import TranspositionEnumeration
from stochastics.transposition.kernels import ResponseKernels

GRID = Grid(0.0, 0.0, 1.0, 1.0, 6, 7, "TEST")


def flat(row: int, column: int) -> int:
    """The grid's row-major flat index."""
    return row * GRID.columns + column


def block(steps: int, rows: int, columns: int, phase: float, mean: float, amplitude: float) -> np.ndarray:
    """``(float)(mean + amplitude * sin(0.7 i + phase))`` over the flat block."""
    values = [mean + amplitude * math.sin(0.7 * i + phase) for i in range(steps * rows * columns)]
    return np.array(values, dtype=np.float32).reshape((steps, rows, columns))


def make_catalog(steps: tuple[int, ...] = (2, 3, 2, 2, 2), mean: float = 0.6, amplitude: float = 0.5,
                 dates: tuple[datetime, ...] | None = None) -> StormCatalog:
    """The five-storm test catalog: non-uniform exposure, three full-grid and two clipped footprints."""
    if dates is None:
        dates = (datetime(1998, 5, 1), datetime(2001, 9, 1), datetime(2005, 6, 1), datetime(2010, 8, 1),
                 datetime(2015, 4, 1))
    shapes = ((6, 7, 0, 0, 0.0, 2, 2, 6.0, 40.0), (4, 5, 1, 1, 1.3, 3, 3, 9.0, 150.0), (6, 7, 0, 0, 2.1, 2, 3, 3.0, 40.0),
              (5, 6, 0, 0, 0.4, 2, 2, 12.0, 33.0), (6, 7, 0, 0, 3.0, 3, 2, 1.5, 12.0))
    storms = []
    for i, (rows, columns, footprint_row, footprint_column, phase, source_row, source_column, depth,
            years) in enumerate(shapes):
        storms.append(CatalogStorm(block(steps[i], rows, columns, phase, mean, amplitude), footprint_row,
                                   footprint_column, 1.0, dates[i], source_row, source_column, depth, years))
    return StormCatalog(GRID, storms, 40.0, 72.0, 24.0)


def make_toy_catalog() -> StormCatalog:
    """The enumerated-design tests' toy catalog (smaller amplitudes, more steps, other dates)."""
    return make_catalog((3, 4, 2, 3, 2), 0.3, 0.25, (datetime(1998, 5, 2), datetime(2001, 9, 14),
                                                    datetime(2005, 6, 30), datetime(2010, 8, 21),
                                                    datetime(2015, 4, 7)))


def make_watershed() -> CellWeightMask:
    """The four-cell unit-weight watershed."""
    return CellWeightMask(GRID, [flat(2, 2), flat(2, 3), flat(3, 2), flat(3, 3)], [1.0] * 4, 4.0)


def make_domain() -> CellWeightMask:
    """The full-grid unit-weight domain."""
    return CellWeightMask(GRID, list(range(GRID.cell_count)), [1.0] * GRID.cell_count, float(GRID.cell_count))


def make_kernels(catalog: StormCatalog) -> ResponseKernels:
    """Prepared kernels over the watershed and the full-grid domain."""
    watershed = make_watershed()
    return ResponseKernels(catalog, watershed, valid_placements(watershed, make_domain())).prepare()


def uniform_prepared(strata: int) -> tuple[UniformTranspositionDesign, StormCatalog, ResponseKernels]:
    """A prepared uniform design over the uniform-test catalog."""
    catalog = make_catalog()
    kernels = make_kernels(catalog)
    design = UniformTranspositionDesign(strata)
    design.prepare(catalog, kernels)
    return (design, catalog, kernels)


def enumerated_prepared(strata: int, shallow: float = 0.4, deep: float = 0.02,
                        ) -> tuple[EnumeratedDepthDesign, StormCatalog, ResponseKernels]:
    """A prepared enumerated-depth design over the toy catalog."""
    catalog = make_toy_catalog()
    kernels = make_kernels(catalog)
    design = EnumeratedDepthDesign(strata, shallow, deep)
    design.prepare(catalog, kernels)
    return (design, catalog, kernels)


def bits(values: object) -> list[int]:
    """Return float64 bit patterns."""
    return np.asarray(values, dtype=np.float64).view(np.uint64).tolist()


def drive(design: TranspositionSamplingDesign, catalog: StormCatalog, kernels: ResponseKernels, realizations: int,
          events_per_stratum: int, seed: int, uncertain: bool = False) -> dict[str, np.ndarray]:
    """Run the event loop: what a simulation would hand the assembler, per realization."""
    design.prepare(catalog, kernels)
    strata = design.stratum_count
    storm_seeds = seed_vector(seed, "Storms", realizations)
    placement_seeds = seed_vector(seed, "Placements", realizations)
    source = None
    if uncertain:
        source = StormCatalogSource()
        source.initialize(catalog, realizations, derive_seed(seed, "Catalog.Uncertainty"))
    shape = (realizations, strata, events_per_stratum)
    out = {name: np.zeros(shape, dtype=np.int64) for name in ("storms", "placements", "bins")}
    out.update({name: np.zeros(shape, dtype=np.float64) for name in ("weights", "raw_weights", "depths")})
    for r in range(realizations):
        storms_random = MersenneTwister(int(storm_seeds[r]))
        placements_random = MersenneTwister(int(placement_seeds[r]))
        state = None
        masses = design.stratum_masses
        if source is not None:
            state = design.create_realization_state()
            design.fill_realization_state(state, source.multiplicities(r))
            masses = design.stratum_masses_of(state)
        for s in range(strata):
            for e in range(events_per_stratum):
                storm = design.sample_storm(s, storms_random.next_double(), state)
                placement = design.sample_placement(s, storm, placements_random.next_double())
                out["storms"][r, s, e] = storm
                out["placements"][r, s, e] = placement
                out["bins"][r, s, e] = s
                out["weights"][r, s, e] = float(masses[s]) / events_per_stratum
                out["raw_weights"][r, s, e] = design.compute_raw_weight(storm, placement, 1.0)
                out["depths"][r, s, e] = design.evaluate_basin_depth(kernels, storm, placement, 1.0)
    return out


def assert_runs_bitwise(expected: dict[str, np.ndarray], actual: dict[str, np.ndarray], label: str) -> None:
    """Assert two driver runs are bit-identical."""
    assert expected.keys() == actual.keys()
    for name, values in expected.items():
        if values.dtype.kind == "f":
            assert bits(values) == bits(actual[name]), f"{label}: {name}"
        else:
            assert values.tolist() == actual[name].tolist(), f"{label}: {name}"


# -- the seam (TranspositionSamplingDesignTests) -----------------------------------------------------

class StubDesign(TranspositionSamplingDesign):
    """A minimal design inheriting every default."""

    class State(TranspositionRealizationState):
        """The stub's state."""

        __slots__ = ()

    stratum_count = 1
    stratum_masses = np.array([1.0])
    is_prepared = True

    def prepare(self, catalog: StormCatalog, kernels: ResponseKernels) -> None:
        return None

    def sample_storm(self, stratum_index: int, uniform: float,
                     state: TranspositionRealizationState | None = None) -> int:
        return 0

    def sample_placement(self, stratum_index: int, storm_index: int, uniform: float) -> int:
        return 0

    def create_realization_state(self) -> TranspositionRealizationState:
        return StubDesign.State()

    def fill_realization_state(self, state: TranspositionRealizationState, storm_multiplicities: object) -> None:
        return None

    def stratum_masses_of(self, state: TranspositionRealizationState) -> np.ndarray:
        return self.stratum_masses

    def validate(self) -> tuple[bool, list[str]]:
        return (True, [])

    def to_dict(self) -> dict:
        return {"type": "StubDesign"}

    def clone(self) -> TranspositionSamplingDesign:
        return StubDesign()


def test_virtual_defaults_uniform_proposal_semantics() -> None:
    design = StubDesign()
    assert not design.uses_multipliers
    assert design.has_unit_raw_weights
    assert design.depth_scratch_length == 0
    assert design.sample_multiplier(3, 0.9) == 1.0
    assert design.sample_placed_multiplier(0, 3, 17, 0.9) == 1.0
    assert design.compute_raw_weight(3, 17, 1.0) == 1.0
    assert design.stratum_masses_of(design.create_realization_state())[0] == 1.0


def test_from_dict_dispatch_matrix() -> None:
    design = TranspositionSamplingDesign.from_dict(UniformTranspositionDesign(3).to_dict())
    assert isinstance(design, UniformTranspositionDesign)
    assert design.strata_count == 3
    with pytest.raises(TypeError):
        TranspositionSamplingDesign.from_dict(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NoSuchDesign"):
        TranspositionSamplingDesign.from_dict({"type": "NoSuchDesign"})
    with pytest.raises(ValueError, match="Parent definition"):
        TranspositionSamplingDesign.from_dict({"type": "ParametricTranspositionDesign"})
    assert DESIGN_TYPES == ("UniformTranspositionDesign", "EnumeratedDepthDesign", "ParametricTranspositionDesign")


def test_default_evaluation_and_hyetograph_hooks_are_the_kernels() -> None:
    design, catalog, kernels = uniform_prepared(1)
    placement = int(kernels.valid_placements(1)[0])
    assert design.evaluate_basin_depth(kernels, 1, placement, 1.25) == kernels.basin_average_depth(1, placement, 1.25)
    watershed = make_watershed()
    with_basins = ResponseKernels(catalog, watershed, valid_placements(watershed, make_domain()), [watershed]).prepare()
    buffer = np.full(6, np.nan)
    design.write_hyetograph(with_basins, 1, placement, 0, 2.0, buffer, 1)
    steps = with_basins.transposed_hyetograph(1, placement, 0, 2.0).tolist()
    assert bits(buffer) == bits([0.0, *steps, 0.0, 0.0])


# -- the uniform design (UniformTranspositionDesignTests) --------------------------------------------

def reference_sample_storm(catalog: StormCatalog, members: np.ndarray, uniform: float) -> int:
    """The Layer 1 storm-selection arithmetic, hand-coded."""
    max_rate = 0.0
    for member in members:
        max_rate = max(max_rate, 1.0 / catalog.storms[member].exposure_years)
    running, cumulative = 0.0, []
    for member in members:
        running += 1.0 / catalog.storms[member].exposure_years / max_rate
        cumulative.append(running)
    target = uniform * cumulative[-1]
    for i, value in enumerate(cumulative):
        if value > target:
            return int(members[i])
    return int(members[-1])


def test_uniform_prepare_base_masses_match_stratification_bitwise() -> None:
    design, catalog, _ = uniform_prepared(2)
    stratification = StormCatalogStratification(catalog, 2)
    assert design.is_prepared
    assert design.stratum_count == 2
    assert bits(design.stratum_masses) == bits(stratification.stratum_masses)


def test_uniform_sampling_matches_analyzer_arithmetic_bitwise() -> None:
    design, catalog, kernels = uniform_prepared(2)
    stratification = StormCatalogStratification(catalog, 2)
    storms_random = MersenneTwister(derive_seed(20260918, "Storms"))
    placements_random = MersenneTwister(derive_seed(20260918, "Placements"))
    for s in range(2):
        members = stratification.storms_in_stratum(s)
        for _ in range(250):
            storm_uniform = storms_random.next_double()
            placement_uniform = placements_random.next_double()
            storm = design.sample_storm(s, storm_uniform)
            assert storm == reference_sample_storm(catalog, members, storm_uniform)
            placements = kernels.valid_placements(storm)
            expected = placements[min(int(placement_uniform * placements.size), placements.size - 1)]
            assert design.sample_placement(s, storm, placement_uniform) == expected


def test_uniform_defaults_no_multipliers_unit_weights() -> None:
    design = UniformTranspositionDesign()
    assert not design.uses_multipliers
    assert design.has_unit_raw_weights
    assert design.sample_multiplier(0, 0.75) == 1.0
    assert design.compute_raw_weight(0, 0, 1.0) == 1.0
    assert design.strata_count == 1


def test_uniform_realization_state_identity_fill_bit_identical_to_base() -> None:
    design, catalog, _ = uniform_prepared(2)
    born = design.create_realization_state()
    filled = design.create_realization_state()
    design.fill_realization_state(filled, [1] * len(catalog.storms))
    assert bits(design.stratum_masses_of(born)) == bits(design.stratum_masses)
    assert bits(design.stratum_masses_of(filled)) == bits(design.stratum_masses)
    for s in range(2):
        assert bits(filled.tables[s]) == bits(design.base_tables[s])
        for i in range(500):
            uniform = (i + 0.5) / 500.0
            expected = design.sample_storm(s, uniform)
            assert design.sample_storm(s, uniform, born) == expected
            assert design.sample_storm(s, uniform, filled) == expected


def test_uniform_realization_state_multiset_fill_reweights_and_excludes() -> None:
    design, catalog, _ = uniform_prepared(2)
    stratification = StormCatalogStratification(catalog, 2)
    upper = stratification.storms_in_stratum(1)
    multiplicities = [1] * len(catalog.storms)
    multiplicities[upper[0]] = 0
    multiplicities[upper[1]] = 3
    state = design.create_realization_state()
    design.fill_realization_state(state, multiplicities)
    for i in range(2000):
        assert design.sample_storm(1, (i + 0.5) / 2000.0, state) != upper[0]
    weighted_total = 0.0
    for i, storm in enumerate(catalog.storms):
        weighted_total += multiplicities[i] / storm.exposure_years
    lower_mass = 0.0
    for member in stratification.storms_in_stratum(0):
        lower_mass += multiplicities[member] / catalog.storms[member].exposure_years
    masses = design.stratum_masses_of(state)
    assert masses[0] == pytest.approx(lower_mass / weighted_total, abs=1e-15)
    assert bits([masses[1]]) == bits([1.0 - masses[0]])

    emptied = [1] * len(catalog.storms)
    for member in upper:
        emptied[member] = 0
    emptied_state = design.create_realization_state()
    design.fill_realization_state(emptied_state, emptied)
    emptied_masses = design.stratum_masses_of(emptied_state)
    assert emptied_masses[1] == 0.0
    assert bits([emptied_masses[0]]) == bits([1.0])
    for i in range(200):
        uniform = (i + 0.5) / 200.0
        assert design.sample_storm(1, uniform, emptied_state) == design.sample_storm(1, uniform)

    with pytest.raises(TypeError):
        design.fill_realization_state(None, multiplicities)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        design.fill_realization_state(design.create_realization_state(), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        design.fill_realization_state(design.create_realization_state(), [1, 1])
    with pytest.raises(ValueError, match="negative"):
        design.fill_realization_state(design.create_realization_state(), [1, 1, -1, 1, 1])
    # Every multiplicity zero is the zero-rate realization: zero mass in every stratum.
    zero_rate = design.create_realization_state()
    design.fill_realization_state(zero_rate, [0] * len(catalog.storms))
    assert design.stratum_masses_of(zero_rate).tolist() == [0.0] * design.stratum_count


def test_uniform_states_of_another_design_are_refused() -> None:
    design, _, _ = uniform_prepared(2)
    other, _, _ = uniform_prepared(1)
    enumerated, _, _ = enumerated_prepared(2, 0.02, 0.02)
    with pytest.raises(ValueError, match="does not belong"):
        design.fill_realization_state(other.create_realization_state(), [1] * 5)
    with pytest.raises(ValueError, match="does not belong"):
        design.fill_realization_state(enumerated.create_realization_state(), [1] * 5)
    with pytest.raises(ValueError, match="does not belong"):
        design.sample_storm(0, 0.5, enumerated.create_realization_state())
    with pytest.raises(ValueError):
        design.stratum_masses_of(enumerated.create_realization_state())
    with pytest.raises(ValueError):
        design.sample_storm(2, 0.5)
    with pytest.raises(ValueError):
        design.sample_storm(-1, 0.5)


def test_uniform_state_views_are_read_only_and_states_independent() -> None:
    design, _, _ = uniform_prepared(2)
    first = design.create_realization_state()
    second = design.create_realization_state()
    design.fill_realization_state(first, [0, 1, 2, 1, 3])
    assert bits(second.tables[0]) == bits(design.base_tables[0])
    with pytest.raises(ValueError):
        first.masses[0] = 0.5
    with pytest.raises(ValueError):
        first.tables[0][0] = 0.5
    with pytest.raises(ValueError):
        design.base_tables[0][0] = 0.5
    # The views cannot be made writeable again: the state's own storage is read-only.
    for view in (first.masses, first.tables[0], second.tables[1]):
        with pytest.raises(ValueError):
            view.flags.writeable = True


def test_a_refused_fill_leaves_the_state_unchanged() -> None:
    catalog = make_catalog()
    kernels = make_kernels(catalog)
    design = EnumeratedDepthDesign(2, 0.4, 0.4)
    design.prepare(catalog, kernels)
    state = design.create_realization_state()
    design.fill_realization_state(state, [1, 2, 0, 1, 3])
    tables = [table.tobytes() for table in state.tables]
    masses = state.masses.tobytes()
    # A refused replicate (a negative multiplicity) leaves the state at the last fill.
    with pytest.raises(ValueError, match="negative"):
        design.fill_realization_state(state, [0, 0, -1, 0, 0])
    assert [table.tobytes() for table in state.tables] == tables
    assert state.masses.tobytes() == masses


def test_uniform_configuration_validate_serialize_clone_reset() -> None:
    assert UniformTranspositionDesign().validate() == (True, [])
    is_valid, messages = UniformTranspositionDesign(0).validate()
    assert not is_valid and any("strata count" in message for message in messages)
    design = UniformTranspositionDesign(4)
    restored = TranspositionSamplingDesign.from_dict(design.to_dict())
    assert isinstance(restored, UniformTranspositionDesign) and restored.strata_count == 4
    assert restored.to_dict() == design.to_dict()
    assert UniformTranspositionDesign.from_dict({"type": "UniformTranspositionDesign"}).strata_count == 1
    with pytest.raises(ValueError):
        UniformTranspositionDesign.from_dict({"type": "EnumeratedDepthDesign"})
    clone = design.clone()
    clone.strata_count = 9
    assert design.strata_count == 4
    unprepared = UniformTranspositionDesign()
    assert not unprepared.is_prepared and unprepared.stratification is None
    for action in (lambda: unprepared.stratum_count, lambda: unprepared.stratum_masses,
                   lambda: unprepared.sample_storm(0, 0.5), lambda: unprepared.sample_placement(0, 0, 0.5),
                   unprepared.create_realization_state):
        with pytest.raises(RuntimeError):
            action()
    prepared, _, _ = uniform_prepared(2)
    prepared.strata_count = 2
    assert prepared.is_prepared
    prepared.strata_count = 3
    assert not prepared.is_prepared
    assert "strata_count=3" in repr(prepared)


def test_uniform_prepare_checks_its_arguments() -> None:
    catalog = make_catalog()
    kernels = make_kernels(catalog)
    with pytest.raises(TypeError):
        UniformTranspositionDesign().prepare(None, kernels)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        UniformTranspositionDesign().prepare(catalog, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="different catalog"):
        UniformTranspositionDesign().prepare(make_catalog(), kernels)
    watershed = make_watershed()
    unprepared = ResponseKernels(catalog, watershed, valid_placements(watershed, make_domain()))
    with pytest.raises(RuntimeError, match="Prepare the kernels"):
        UniformTranspositionDesign().prepare(catalog, unprepared)
    with pytest.raises(ValueError, match=r"\[1, 5\]"):
        UniformTranspositionDesign(6).prepare(catalog, kernels)


# -- the enumerated-depth stratification (EnumeratedDepthStratificationTests) ------------------------

def make_enumeration() -> tuple[TranspositionEnumeration, StormCatalog]:
    """The enumeration over the uniform-test catalog."""
    catalog = make_catalog()
    return (TranspositionEnumeration.enumerate(make_kernels(catalog)), catalog)


def distinct_depths(enumeration: TranspositionEnumeration) -> list[float]:
    """The distinct enumerated depths, ascending."""
    return sorted(set(enumeration.sorted_depths.tolist()))


def test_boundaries_match_full_sort_construction_exactly() -> None:
    enumeration, _ = make_enumeration()
    stratification = EnumeratedDepthStratification(enumeration, 5, 0.5, 1e-3)
    distinct = distinct_depths(enumeration)
    for s, target in enumerate(stratification.tail_mass_targets):
        expected = enumeration.max_depth
        for depth in distinct:
            if enumeration.exceedance_mass(depth) <= target:
                expected = depth
                break
        assert bits([stratification.realized_boundaries[s]]) == bits([expected]), s
        position = distinct.index(expected)
        if position > 0:
            assert enumeration.exceedance_mass(distinct[position - 1]) > target


def test_bands_value_membership_and_exhaustive_coverage() -> None:
    enumeration, catalog = make_enumeration()
    stratification = EnumeratedDepthStratification(enumeration, 4, 0.4, 5e-3)
    assert int(stratification.stratum_pair_counts.sum()) == enumeration.pair_count
    boundaries = stratification.realized_boundaries
    for j in range(len(catalog.storms)):
        positions = stratification.slice_bounds(j)
        assert positions[0] == enumeration.segment_offsets[j]
        assert positions[4] == enumeration.segment_offsets[j + 1]
        for s in range(4):
            for i in range(int(positions[s]), int(positions[s + 1])):
                depth = enumeration.sorted_depths[i]
                band = 0
                while band < 3 and depth >= boundaries[band]:
                    band += 1
                assert band == s, (i, j)
            is_member = j in stratification.storms_in_stratum(s).tolist()
            assert (positions[s + 1] - positions[s] > 0) == is_member
            assert stratification.count_in_stratum(j, s) == positions[s + 1] - positions[s]


def test_masses_match_pooled_computation_with_exact_residual() -> None:
    enumeration, catalog = make_enumeration()
    stratification = EnumeratedDepthStratification(enumeration, 4, 0.4, 5e-3)
    boundaries = stratification.realized_boundaries
    offsets = enumeration.segment_offsets
    pooled = [0.0] * 4
    for j, storm in enumerate(catalog.storms):
        size = int(offsets[j + 1] - offsets[j])
        pair_weight = 1.0 / storm.exposure_years / catalog.exposure_sum / size
        for i in range(int(offsets[j]), int(offsets[j + 1])):
            band = 0
            while band < 3 and enumeration.sorted_depths[i] >= boundaries[band]:
                band += 1
            pooled[band] += pair_weight
    masses = stratification.stratum_masses
    for s in range(4):
        assert masses[s] > 0.0
        assert masses[s] == pytest.approx(pooled[s], abs=1e-15)
    accounted = 0.0
    for s in range(1, 4):
        accounted += masses[s]
    assert bits([masses[0]]) == bits([1.0 - accounted])
    assert float(masses.sum()) == pytest.approx(1.0, abs=1e-15)


def test_collapses_single_stratum_and_single_cut() -> None:
    enumeration, _ = make_enumeration()
    single = EnumeratedDepthStratification(enumeration, 1, 0.5, 1e-3)
    pair = EnumeratedDepthStratification(enumeration, 2, 1e-2, 1e-2)
    assert single.realized_boundaries.size == 0 and single.tail_mass_targets.size == 0
    assert bits(single.stratum_masses) == bits([1.0])
    assert single.stratum_pair_counts[0] == enumeration.pair_count
    assert pair.realized_boundaries.size == 1
    assert pair.tail_mass_targets[0] == 1e-2
    assert enumeration.exceedance_mass(pair.realized_boundaries[0]) <= 1e-2


def test_two_strata_refuse_distinct_tail_mass_targets() -> None:
    # With K = 2 the single cut is both tau_1 = shallow and tau_{K-1} = deep, so the two targets must agree; a
    # shallow target that differs from the deep one cannot apply and is refused rather than silently ignored.
    enumeration, _ = make_enumeration()
    with pytest.raises(ValueError, match="Two strata have a single cut"):
        EnumeratedDepthStratification(enumeration, 2, 0.5, 1e-2)
    is_valid, messages = EnumeratedDepthDesign(2, 0.5, 1e-2).validate()
    assert not is_valid and any("Two strata have a single cut" in m for m in messages)
    assert EnumeratedDepthDesign(2, 1e-2, 1e-2).validate()[0]
    # K = 1 has no cut and K >= 3 uses both targets: neither is affected.
    assert EnumeratedDepthDesign(1, 0.5, 1e-2).validate()[0]
    assert EnumeratedDepthDesign(3, 0.5, 1e-2).validate()[0]


def test_targets_are_log_spaced_and_anchored() -> None:
    enumeration, _ = make_enumeration()
    stratification = EnumeratedDepthStratification(enumeration, 5, 0.5, 1e-3)
    targets = stratification.tail_mass_targets
    assert targets[0] == 0.5 and targets[-1] == 1e-3
    for s in (2, 3):
        fraction = (5 - 1.0 - s) / (5 - 2.0)
        expected = math.exp(math.log(1e-3) + (math.log(0.5) - math.log(1e-3)) * fraction)
        assert bits([targets[s - 1]]) == bits([expected])


def test_colliding_cuts_throw_on_empty_stratum() -> None:
    enumeration, _ = make_enumeration()
    with pytest.raises(ValueError, match="received no"):
        EnumeratedDepthStratification(enumeration, 3, 2e-12, 1e-12)


def test_fingerprint_deterministic_and_sensitive() -> None:
    enumeration, _ = make_enumeration()
    first = EnumeratedDepthStratification(enumeration, 4, 0.4, 5e-3)
    second = EnumeratedDepthStratification(enumeration, 4, 0.4, 5e-3)
    different = EnumeratedDepthStratification(enumeration, 5, 0.4, 5e-3)
    assert len(first.fingerprint) == 64
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint != different.fingerprint


def test_construction_argument_matrix() -> None:
    enumeration, _ = make_enumeration()
    with pytest.raises(TypeError):
        EnumeratedDepthStratification(None, 2, 0.5, 1e-3)  # type: ignore[arg-type]
    for strata, shallow, deep in ((0, 0.5, 1e-3), (2, 0.0, 1e-3), (2, 1.0, 1e-3), (2, 0.5, 0.0), (2, 0.5, 0.6),
                                  (3, 0.5, 0.5), (2, math.nan, 1e-3), (2, 0.5, math.inf)):
        with pytest.raises(ValueError):
            EnumeratedDepthStratification(enumeration, strata, shallow, deep)
    stratification = EnumeratedDepthStratification(enumeration, 2, 0.5, 0.5)
    for action in (lambda: stratification.storms_in_stratum(2), lambda: stratification.slice_bounds(5),
                   lambda: stratification.count_in_stratum(0, -1)):
        with pytest.raises(ValueError):
            action()
    assert "strata_count=2" in repr(stratification)


def test_empty_enumeration_is_refused() -> None:
    catalog = make_catalog()
    empty = TranspositionEnumeration(catalog, np.zeros(6, dtype=np.int64), [], [], [math.nan] * 5, [-1] * 5)
    with pytest.raises(ValueError, match="no"):
        EnumeratedDepthStratification(empty, 1, 0.5, 1e-3)


# -- the enumerated-depth design (EnumeratedDepthDesignTests) ----------------------------------------

@pytest.mark.parametrize("uncertain", [False, True], ids=["point", "full-uncertainty"])
def test_uniform_canary_k1_bit_identical_through_the_driver_loop(uncertain: bool) -> None:
    catalog = make_toy_catalog()
    kernels = make_kernels(catalog)
    uniform = drive(UniformTranspositionDesign(1), catalog, kernels, 3, 12, 42, uncertain)
    enumerated = drive(EnumeratedDepthDesign(1), catalog, kernels, 3, 12, 42, uncertain)
    assert_runs_bitwise(uniform, enumerated, "canary")


def test_k1_structural_collapse_tables_and_placements() -> None:
    enumerated, catalog, kernels = enumerated_prepared(1)
    uniform = UniformTranspositionDesign(1)
    uniform.prepare(catalog, kernels)
    assert enumerated.stratum_count == 1
    assert bits(enumerated.stratum_masses) == bits([1.0])
    assert bits(enumerated.base_tables[0]) == bits(uniform.base_tables[0])
    for i in range(4000):
        uniform_draw = (i + 0.5) / 4000.0
        assert enumerated.sample_storm(0, uniform_draw) == uniform.sample_storm(0, uniform_draw)
    for j in range(len(catalog.storms)):
        assert enumerated.placement_lists[0][j] is kernels.valid_placements(j)
        for i in range(500):
            uniform_draw = (i + 0.5) / 500.0
            assert enumerated.sample_placement(0, j, uniform_draw) == uniform.sample_placement(0, j, uniform_draw)


def test_conditional_identity_reproduces_exceedance_ladder() -> None:
    design, catalog, _ = enumerated_prepared(4)
    stratification = design.stratification
    enumeration = design.enumeration
    assert stratification is not None and enumeration is not None
    offsets = enumeration.segment_offsets
    depths = enumeration.sorted_depths
    for k in range(21):
        z = enumeration.min_depth + (enumeration.max_depth - enumeration.min_depth) * k / 20.0
        composed = 0.0
        for j, storm in enumerate(catalog.storms):
            size = int(offsets[j + 1] - offsets[j])
            above = int(np.count_nonzero(depths[int(offsets[j]):int(offsets[j + 1])] >= z))
            composed += 1.0 / storm.exposure_years * above / size
        composed /= catalog.exposure_sum
        through_strata = 0.0
        for s in range(stratification.strata_count):
            for j in stratification.storms_in_stratum(s).tolist():
                size = int(offsets[j + 1] - offsets[j])
                positions = stratification.slice_bounds(j)
                above = int(np.count_nonzero(depths[int(positions[s]):int(positions[s + 1])] >= z))
                through_strata += 1.0 / catalog.storms[j].exposure_years * above / size
        through_strata /= catalog.exposure_sum
        assert through_strata == pytest.approx(composed, rel=1e-12, abs=1e-16)
        assert composed == pytest.approx(enumeration.exceedance_mass(z), rel=1e-12, abs=1e-16)


def test_sampling_matches_conditional_table_arithmetic() -> None:
    design, catalog, _ = enumerated_prepared(3, 0.4, 0.05)
    stratification = design.stratification
    enumeration = design.enumeration
    assert stratification is not None and enumeration is not None
    offsets = enumeration.segment_offsets
    for s in range(3):
        members = stratification.storms_in_stratum(s).tolist()
        weights = []
        for j in members:
            size = int(offsets[j + 1] - offsets[j])
            weights.append(1.0 / catalog.storms[j].exposure_years * (stratification.count_in_stratum(j, s) / size))
        max_weight = max(weights)
        running, cumulative = 0.0, []
        for weight in weights:
            running += weight / max_weight
            cumulative.append(running)
        for i in range(4000):
            uniform_draw = (i + 0.5) / 4000.0
            target = uniform_draw * cumulative[-1]
            expected = next((members[k] for k, value in enumerate(cumulative) if value > target), members[-1])
            assert design.sample_storm(s, uniform_draw) == expected
        for j in members:
            positions = stratification.slice_bounds(j)
            expected_list = sorted(enumeration.sorted_placements[int(positions[s]):int(positions[s + 1])].tolist())
            for i in range(200):
                uniform_draw = (i + 0.5) / 200.0
                expected = expected_list[min(int(uniform_draw * len(expected_list)), len(expected_list) - 1)]
                assert design.sample_placement(s, j, uniform_draw) == expected


def test_run_mass_conservation_pi_over_events_weights() -> None:
    catalog = make_toy_catalog()
    kernels = make_kernels(catalog)
    design = EnumeratedDepthDesign(4, 0.4, 0.02)
    run = drive(design, catalog, kernels, 1, 8, 42)
    total = 0.0
    for weight, stratum, raw in zip(run["weights"].ravel().tolist(), run["bins"].ravel().tolist(),
                                    run["raw_weights"].ravel().tolist(), strict=True):
        total += weight
        assert bits([weight]) == bits([design.stratum_masses[stratum] / 8])
        assert raw == 1.0
    assert total == pytest.approx(1.0, abs=max(1e-12, run["weights"].size * 2.220446049250313e-16))
    assert design.stratum_count == 4


def test_enumerated_realization_state_identity_fill_bit_identical_to_base() -> None:
    design, catalog, _ = enumerated_prepared(4)
    born = design.create_realization_state()
    filled = design.create_realization_state()
    design.fill_realization_state(filled, [1] * len(catalog.storms))
    assert bits(design.stratum_masses_of(born)) == bits(design.stratum_masses)
    assert bits(design.stratum_masses_of(filled)) == bits(design.stratum_masses)
    for s in range(design.stratum_count):
        assert bits(filled.tables[s]) == bits(design.base_tables[s])
        for i in range(500):
            uniform = (i + 0.5) / 500.0
            expected = design.sample_storm(s, uniform)
            assert design.sample_storm(s, uniform, born) == expected
            assert design.sample_storm(s, uniform, filled) == expected


def test_enumerated_realization_state_multiset_fill_reweights_and_excludes() -> None:
    design, catalog, _ = enumerated_prepared(3, 0.4, 0.05)
    stratification = design.stratification
    enumeration = design.enumeration
    assert stratification is not None and enumeration is not None
    deep_members = stratification.storms_in_stratum(2).tolist()
    multiplicities = [1] * len(catalog.storms)
    if len(deep_members) > 1:
        multiplicities[deep_members[0]] = 0
        multiplicities[deep_members[1]] = 3
    else:
        multiplicities[deep_members[0]] = 3
    state = design.create_realization_state()
    design.fill_realization_state(state, multiplicities)
    if multiplicities[deep_members[0]] == 0:
        for i in range(2000):
            assert design.sample_storm(2, (i + 0.5) / 2000.0, state) != deep_members[0]
    weighted_total = 0.0
    for i, storm in enumerate(catalog.storms):
        weighted_total += multiplicities[i] / storm.exposure_years
    masses = design.stratum_masses_of(state)
    offsets = enumeration.segment_offsets
    accounted = 0.0
    for s in (1, 2):
        expected = 0.0
        for j in stratification.storms_in_stratum(s).tolist():
            size = int(offsets[j + 1] - offsets[j])
            expected += multiplicities[j] / catalog.storms[j].exposure_years * (
                stratification.count_in_stratum(j, s) / size)
        assert masses[s] == pytest.approx(expected / weighted_total, abs=1e-15)
        accounted += masses[s]
    assert bits([masses[0]]) == bits([1.0 - accounted])

    emptied = [1] * len(catalog.storms)
    for member in deep_members:
        emptied[member] = 0
    emptied_state = design.create_realization_state()
    design.fill_realization_state(emptied_state, emptied)
    emptied_masses = design.stratum_masses_of(emptied_state)
    assert emptied_masses[2] == 0.0
    assert float(emptied_masses.sum()) == pytest.approx(1.0, abs=1e-15)
    for i in range(200):
        uniform = (i + 0.5) / 200.0
        assert design.sample_storm(2, uniform, emptied_state) == design.sample_storm(2, uniform)

    negative = [1] * len(catalog.storms)
    negative[2] = -1
    with pytest.raises(TypeError):
        design.fill_realization_state(None, multiplicities)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        design.fill_realization_state(design.create_realization_state(), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        design.fill_realization_state(design.create_realization_state(), [1, 1])
    with pytest.raises(ValueError, match="negative"):
        design.fill_realization_state(design.create_realization_state(), negative)
    # Every multiplicity zero is the zero-rate realization: zero mass in every stratum.
    zero_rate = design.create_realization_state()
    design.fill_realization_state(zero_rate, [0] * len(catalog.storms))
    assert design.stratum_masses_of(zero_rate).tolist() == [0.0] * design.stratum_count


def test_enumerated_stratum_zero_losing_every_member_moves_the_residual_up() -> None:
    # Storm 0 (depth 1 everywhere, rate 1/10) holds every shallow pair; storm 1 (depth 5, rate 1/40, mass 0.2)
    # sits wholly above the cut at 0.4, so dropping storm 0 empties stratum 0 while stratum 1 keeps a member.
    storms = [CatalogStorm(np.full((1, 6, 7), value, dtype=np.float32), 0, 0, 1.0, datetime(2000 + i, 1, 1), 2, 2,
                           value, years) for i, (value, years) in enumerate(((1.0, 10.0), (5.0, 40.0)))]
    catalog = StormCatalog(GRID, storms, 40.0, 72.0, 24.0)
    design = EnumeratedDepthDesign(2, 0.4, 0.4)
    design.prepare(catalog, make_kernels(catalog))
    stratification = design.stratification
    assert stratification is not None
    assert stratification.realized_boundaries.tolist() == [5.0]
    assert [stratification.storms_in_stratum(s).tolist() for s in (0, 1)] == [[0], [1]]
    assert design.stratum_masses[1] == pytest.approx(0.2, abs=1e-15)
    state = design.create_realization_state()
    design.fill_realization_state(state, [0, 1])
    assert design.stratum_masses_of(state).tolist() == [0.0, 1.0]
    assert state.tables[0].tolist() == [0.0]
    for i in range(50):
        assert design.sample_storm(0, (i + 0.5) / 50, state) == 0
    design.fill_realization_state(state, [0, 0])
    assert design.stratum_masses_of(state).tolist() == [0.0, 0.0]


def test_enumerated_placement_requires_a_member_storm() -> None:
    design, catalog, _ = enumerated_prepared(3, 0.4, 0.05)
    stratification = design.stratification
    assert stratification is not None
    outsiders = sorted(set(range(len(catalog.storms))) - set(stratification.storms_in_stratum(2).tolist()))
    if outsiders:
        with pytest.raises(ValueError, match="no pair"):
            design.sample_placement(2, outsiders[0], 0.5)
    with pytest.raises(ValueError):
        design.sample_placement(0, 99, 0.5)
    with pytest.raises(ValueError):
        design.sample_placement(3, 0, 0.5)


@pytest.mark.parametrize("strata", [1, 2])
def test_enumerated_prepare_refuses_a_storm_without_placements(strata: int) -> None:
    """A storm with no valid placement would lose (K >= 2) or renormalize away (K = 1) its exposure mass."""
    # Arrange
    toy = make_toy_catalog()
    tiny = CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.0, datetime(2002, 1, 1), 0, 0, 1.0, 40.0)
    catalog = StormCatalog(GRID, [*toy.storms, tiny], 40.0, 72.0, 24.0)
    kernels = make_kernels(catalog)
    assert kernels.storms_without_placements == (len(toy.storms),)
    # Act / Assert
    with pytest.raises(ValueError, match="no valid placement"):
        EnumeratedDepthDesign(strata, 0.4, 0.05).prepare(catalog, kernels)


def test_prepare_caches_on_binding_identity() -> None:
    design, catalog, kernels = enumerated_prepared(3, 0.4, 0.05)
    first = design.stratification
    design.prepare(catalog, kernels)
    assert design.stratification is first
    fresh = make_kernels(catalog)
    design.prepare(catalog, fresh)
    assert design.stratification is not first
    design.strata_count = 2
    design.shallow_tail_mass = 0.05
    assert not design.is_prepared
    design.prepare(catalog, fresh)
    assert design.is_prepared and design.stratum_count == 2
    with pytest.raises(ValueError, match="different catalog"):
        design.prepare(make_toy_catalog(), fresh)


def test_prepare_from_a_given_enumeration_matches_the_sweep() -> None:
    swept, catalog, kernels = enumerated_prepared(3, 0.4, 0.05)
    given = EnumeratedDepthDesign(3, 0.4, 0.05)
    given.prepare(catalog, kernels, TranspositionEnumeration.enumerate(kernels))
    assert given.stratification is not None and swept.stratification is not None
    assert given.stratification.fingerprint == swept.stratification.fingerprint
    for s in range(3):
        assert bits(given.base_tables[s]) == bits(swept.base_tables[s])
    other = make_toy_catalog()
    with pytest.raises(ValueError, match="different catalog"):
        EnumeratedDepthDesign(2).prepare(catalog, kernels, TranspositionEnumeration.enumerate(make_kernels(other)))
    with pytest.raises(TypeError):
        EnumeratedDepthDesign(2).prepare(catalog, kernels, "enumeration")  # type: ignore[arg-type]
    narrow = make_watershed()
    shifted = ResponseKernels(catalog, narrow, valid_placements(narrow, CellWeightMask(
        GRID, list(range(21)), [1.0] * 21, 21.0))).prepare()
    with pytest.raises(ValueError, match="another binding"):
        EnumeratedDepthDesign(2).prepare(catalog, kernels, TranspositionEnumeration.enumerate(shifted))


def test_run_repeats_bit_for_bit_with_the_enumeration_active() -> None:
    catalog = make_toy_catalog()
    kernels = make_kernels(catalog)
    for uncertain in (False, True):
        first = drive(EnumeratedDepthDesign(4, 0.4, 0.02), catalog, kernels, 3, 6, 42, uncertain)
        second = drive(EnumeratedDepthDesign(4, 0.4, 0.02), catalog, make_kernels(catalog), 3, 6, 42, uncertain)
        assert_runs_bitwise(first, second, f"uncertain={uncertain}")


def test_enumerated_configuration_validate_serialize_clone_reset() -> None:
    assert EnumeratedDepthDesign().validate()[0]
    for kwargs in ({"strata_count": 0}, {"shallow_tail_mass": 1.0}, {"shallow_tail_mass": 0.0},
                   {"deep_tail_mass": 0.0}, {"deep_tail_mass": 0.6}, {"strata_count": 3, "deep_tail_mass": 0.5},
                   {"shallow_tail_mass": math.nan}):
        assert not EnumeratedDepthDesign(**kwargs).validate()[0], kwargs
    assert EnumeratedDepthDesign(strata_count=2, deep_tail_mass=0.5).validate()[0]
    design = EnumeratedDepthDesign(20, 0.5, 1e-6)
    restored = TranspositionSamplingDesign.from_dict(design.to_dict())
    assert isinstance(restored, EnumeratedDepthDesign)
    assert (restored.strata_count, restored.shallow_tail_mass, restored.deep_tail_mass) == (20, 0.5, 1e-6)
    assert restored.to_dict() == design.to_dict()
    defaults = EnumeratedDepthDesign.from_dict({"type": "EnumeratedDepthDesign"})
    assert (defaults.strata_count, defaults.shallow_tail_mass, defaults.deep_tail_mass) == (1, 0.5, 1e-6)
    clone = design.clone()
    clone.strata_count = 9
    assert design.strata_count == 20
    unprepared = EnumeratedDepthDesign()
    assert not unprepared.is_prepared
    assert unprepared.stratification is None and unprepared.enumeration is None
    for action in (lambda: unprepared.stratum_count, lambda: unprepared.stratum_masses,
                   lambda: unprepared.sample_storm(0, 0.5), lambda: unprepared.sample_placement(0, 0, 0.5),
                   unprepared.create_realization_state):
        with pytest.raises(RuntimeError):
            action()
    assert not design.uses_multipliers and design.has_unit_raw_weights
    assert design.compute_raw_weight(0, 0, 1.0) == 1.0
    prepared, _, _ = enumerated_prepared(3, 0.4, 0.05)
    prepared.shallow_tail_mass = 0.4
    assert prepared.is_prepared
    prepared.shallow_tail_mass = 0.3
    assert not prepared.is_prepared
    prepared2, _, _ = enumerated_prepared(3, 0.4, 0.05)
    prepared2.deep_tail_mass = 0.01
    assert not prepared2.is_prepared
    assert "strata_count=3" in repr(prepared2)


def test_enumerated_clone_shares_the_prepared_tables() -> None:
    design, catalog, kernels = enumerated_prepared(3, 0.4, 0.05)
    clone = design.clone()
    assert clone.is_prepared and clone.stratification is design.stratification
    clone.prepare(catalog, kernels)
    assert clone.stratification is design.stratification
    clone.strata_count = 2
    assert not clone.is_prepared and design.is_prepared


# -- the parametric design (ParametricTranspositionDesignTests) ------------------------------------------

def test_parametric_alignment_and_serialization_keep_fixed_quota_weights() -> None:
    from stochastics.sampling.parent import RainfallParentDefinition
    from transposition.test_scaling import make_kernels as make_scaler_kernels
    kernels = make_scaler_kernels()
    parent = RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 2, "mm")
    design = ParametricTranspositionDesign(parent, "mm", [0.2, 0.5, 1.0], pattern_pairing="rank-band")
    design.prepare(kernels.catalog, kernels)
    storm = design.sample_storm(0, 0.5)
    placement = design.sample_placement(0, storm, 0.5)
    factor = design.sample_placed_multiplier(0, storm, placement, 0.5)
    restored = TranspositionSamplingDesign.from_dict(design.to_dict())
    restored.prepare(kernels.catalog, kernels)
    clone = design.clone()
    clone.prepare(kernels.catalog, kernels)
    assert design.stratum_count == 1
    assert design.stratum_masses[0] == 1
    assert design.has_unit_raw_weights and design.uses_multipliers
    assert factor * 10 == pytest.approx(10 - 2 * math.log(0.5), abs=1e-13)
    assert restored.sample_placed_multiplier(0, storm, placement, 0.5) == factor
    assert clone.sample_placed_multiplier(0, storm, placement, 0.5) == factor
    assert design.compute_raw_weight(storm, placement, factor) == 1.0
    assert design.evaluate_basin_depth(kernels, storm, placement, factor) == 10 * factor
    with pytest.raises(NotImplementedError):
        design.sample_multiplier(storm, 0.5)
    with pytest.raises(NotImplementedError):
        design.create_realization_state()
    with pytest.raises(NotImplementedError):
        design.sample_storm(0, 0.5, TranspositionRealizationState())


def test_parametric_foreign_band_pair_rejects_a_misaligned_magnitude_request() -> None:
    from stochastics.sampling.parent import RainfallParentDefinition
    from transposition.test_depth_table import make_kernels as make_depth_table_kernels
    source = make_depth_table_kernels()
    kernels = ResponseKernels(source.catalog, source.watershed, source.placement_region, [source.watershed]).prepare()
    design = ParametricTranspositionDesign(RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.5, "mm"), "mm",
                                           [0.2, 0.5, 1.0], pattern_pairing="rank-band")
    design.prepare(kernels.catalog, kernels)
    with pytest.raises(ValueError, match="severity band"):
        design.sample_placed_multiplier(0, 0, 0, 0.5)


def test_parametric_configuration_validates_and_refuses_before_prepare() -> None:
    from stochastics.sampling.parent import RainfallParentDefinition
    from stochastics.sampling.stratify import MagnitudeStratification
    parent = RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.5, "mm")
    with pytest.raises(ValueError, match="depth units"):
        ParametricTranspositionDesign(parent, "in", [1.0], pattern_pairing="rank-band")
    with pytest.raises(ValueError, match="Unknown scaling mode"):
        ParametricTranspositionDesign(parent, "mm", [1.0], "sideways", pattern_pairing="rank-band")
    with pytest.raises(ValueError, match="tilt"):
        ParametricTranspositionDesign(parent, "mm", [1.0], pattern_depth_exponent=1.0, pattern_pairing="rank-band")
    with pytest.raises(ValueError, match="Minimum pattern depth"):
        ParametricTranspositionDesign(parent, "mm", [1.0], minimum_pattern_depth=-1.0, pattern_pairing="rank-band")
    with pytest.raises(ValueError, match="band ends"):
        ParametricTranspositionDesign(parent, "mm", [0.5], pattern_pairing="rank-band")
    with pytest.raises(ValueError, match="skipping"):
        ParametricTranspositionDesign(parent, "mm", [1.0], magnitude=MagnitudeStratification(skip_event_aep=0.5), pattern_pairing="rank-band")
    design = ParametricTranspositionDesign(parent, "mm", [1.0], "PeakDurationWindow", pattern_pairing="rank-band")
    assert design.scaling_mode == "peak_duration_window"
    with pytest.raises(RuntimeError, match="Prepare"):
        design.stratum_count
    with pytest.raises(RuntimeError, match="Prepare"):
        design.sample_storm(0, 0.5)
    assert design.compute_raw_weight(0, 0, 1.0) == 1.0


def test_parametric_magnitude_strata_draw_parent_first_and_tilt_raw_weights() -> None:
    from stochastics.sampling.parent import RainfallParentDefinition
    from stochastics.sampling.stratify import MagnitudeStratification
    from transposition.test_depth_table import make_kernels as make_depth_table_kernels
    source = make_depth_table_kernels()
    kernels = ResponseKernels(source.catalog, source.watershed, source.placement_region, [source.watershed]).prepare()
    magnitude = MagnitudeStratification(0.01, 0.9, 3, "uniform", "uniform_in_probability")
    design = ParametricTranspositionDesign(RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.5, "mm"), "mm", [1.0],
                                           magnitude=magnitude, pattern_depth_exponent=1.0, pattern_pairing="rank-band")
    design.prepare(kernels.catalog, kernels)
    magnitude.initialize()
    assert design.stratum_masses.tolist() == [b.weight for b in magnitude.stratification_bins]
    assert not design.has_unit_raw_weights
    assert design.compute_raw_weight(0, 0, 1.0) == design.parent_sampler.conditional_ratio(0)
    with pytest.raises(NotImplementedError, match="parent-first"):
        design.sample_storm(0, 0.5)
    with pytest.raises(NotImplementedError, match="parent-first"):
        design.sample_placed_multiplier(0, 0, 0, 0.5)
    window = ParametricTranspositionDesign(RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.0, "mm"), "mm", [1.0],
                                           "peak_duration_window", pattern_pairing="rank-band")
    window.prepare(kernels.catalog, kernels)
    assert window.depth_scratch_length == 3
    scratch = np.zeros(window.depth_scratch_length)
    assert window.evaluate_basin_depth(kernels, 0, 0, 2.0, scratch) == pytest.approx(20.0)
    with pytest.raises(TypeError, match="scratch"):
        window.evaluate_basin_depth(kernels, 0, 0, 2.0)


@pytest.mark.parametrize("kind", ["uniform", "enumerated"])
def test_a_replicate_without_a_storm_bearing_year_is_a_zero_rate_realization(kind: str) -> None:
    # A year-block replicate that draws only empty observation years has every multiplicity zero: a legitimate
    # realization of rate 0 and no events. Its state carries zero mass in every stratum, and storms still draw
    # through the base tables (their rows weigh zero).
    if kind == "uniform":
        design, catalog, _ = uniform_prepared(2)
    else:
        design, catalog, _ = enumerated_prepared(2, 0.4, 0.4)
    state = design.create_realization_state()
    design.fill_realization_state(state, [0] * len(catalog.storms))
    masses = design.stratum_masses_of(state)
    assert masses.tolist() == [0.0] * design.stratum_count
    for s in range(design.stratum_count):
        assert design.sample_storm(s, 0.5, state) == design.sample_storm(s, 0.5)
