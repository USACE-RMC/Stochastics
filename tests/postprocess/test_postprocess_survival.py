"""The survival kernel: the independent benchmarks, the Numerics encodings, the worked example and the edges."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest
from inputs import FIXTURES_ROOT

from stochastics.postprocess import survival

SIMULATION = FIXTURES_ROOT / "simulation"
SKIP_MASS = 0.02


def _columns(name: str) -> dict[str, np.ndarray]:
    """Read a commented benchmark CSV into float columns (empty fields NaN)."""
    with (SIMULATION / name).open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row and not row[0].startswith("#")]
    return {key: np.array([math.nan if row[i] == "" else float(row[i]) for row in rows[1:]])
            for i, key in enumerate(rows[0])}


def _tpt(policy: str) -> survival.Prepared:
    """The ``tpt`` benchmark's event set with its skip mass, as the verification adds it."""
    table = _columns("tpt_event_table.csv")
    n = table["Value"].size
    values = np.concatenate([[math.nan], table["Value"]])
    weights = np.concatenate([[SKIP_MASS], table["Weight"]])
    bins = np.concatenate([[0], table["Bin"].astype(np.int64)])
    channels = np.concatenate([[survival.CHANNEL_SKIPPED_MASS], np.zeros(n, dtype=np.int8)])
    return survival.prepare(values, weights, bins, channels, policy)


# -- the independent benchmarks ------------------------------------------------------------------------------------

@pytest.mark.parametrize(("policy", "aep", "se"), [("renormalize_within_bin", "AepRenormalize", "SeRenormalize"),
                                                   ("treat_as_non_exceeding", "AepNonExceeding", "SeNonExceeding")])
def test_tpt_benchmark_exceedance_and_errors(policy: str, aep: str, se: str) -> None:
    # The independent numpy estimator at the verification's 1e-12.
    expected = _columns("tpt_expected_aep.csv")
    prepared = _tpt(policy)
    np.testing.assert_allclose(survival.exceedance_at(prepared, expected["Level"]), expected[aep], rtol=0, atol=1e-12)
    np.testing.assert_allclose(survival.standard_errors_at(prepared, expected["Level"]), expected[se], rtol=0,
                               atol=1e-12)


def test_tpt_benchmark_levels_and_masses() -> None:
    expected = _columns("tpt_expected_levels.csv")
    scalars = dict(zip(*(_columns_text("tpt_expected_scalars.csv"))))
    renormalized = _tpt("renormalize_within_bin")
    # Above the probability of exceeding the lone smallest value (it holds mass) the generalized inverse is that
    # value, in the benchmark as here.
    np.testing.assert_allclose(survival.levels_at(renormalized, expected["Aep"]), expected["LevelRenormalize"],
                               rtol=0, atol=1e-9)
    assert renormalized.unaccounted_mass == pytest.approx(float(scalars["UnaccountedMassRenormalize"]), abs=1e-15)
    assert renormalized.non_exceeding_mass == pytest.approx(float(scalars["NonExceedingMassRenormalize"]), abs=1e-15)
    treated = _tpt("treat_as_non_exceeding")
    assert treated.non_exceeding_mass == pytest.approx(float(scalars["NonExceedingMassTreatAsNonExceeding"]),
                                                       abs=1e-15)


def _columns_text(name: str) -> tuple[list[str], list[str]]:
    """Read a two-column commented CSV as text."""
    with (SIMULATION / name).open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row and not row[0].startswith("#")][1:]
    return [row[0] for row in rows], [row[1] for row in rows]


def test_stratified_curve_benchmark_at_1e12() -> None:
    # The RMC 2022 R routine's assembled stage-frequency curve: each stage in its bin at the bin weight / 500.
    events = _columns("stratified_events.csv")
    bins_table = _columns("stratified_bins_normal.csv")
    curve = _columns("stratified_curve.csv")
    bins = events["Bin"].astype(np.int64) - 1
    prepared = survival.prepare(events["Stage"], bins_table["Weight"][bins] / 500.0, bins)
    np.testing.assert_allclose(survival.exceedance_at(prepared, curve["Stage"]), curve["Aep"], rtol=0, atol=1e-12)


def test_six_draw_bernoulli_variance_is_two_over_forty_five() -> None:
    # Three sampled non-exceeding draws and three routed values in one bin: at x = 2.5 the bin fraction is 1/3,
    # so Var = 1 * (1/3)(2/3) / 5 = 2/45.
    prepared = survival.prepare([math.nan] * 3 + [2.0, 3.0, 4.0], [1.0 / 6.0] * 6, [0] * 6,
                                [survival.CHANNEL_SKIPPED_DRAW] * 3 + [survival.CHANNEL_ROUTED] * 3)
    assert survival.standard_errors_at(prepared, [2.5])[0] == pytest.approx(math.sqrt(2.0 / 45.0), rel=1e-15)


# -- the worked example and the encodings ---------------------------------------------------------------------------

def _worked(channel: int) -> survival.Prepared:
    """The design's worked example: eight events in two bins, one missing, one skipped event of weight 0.10."""
    values = [0.0, 0.0, 120.0, math.nan, 340.0, 510.0, 260.0, 340.0, math.nan]
    weights = [0.2, 0.2, 0.2, 0.2, 0.025, 0.025, 0.025, 0.025, 0.10]
    bins = [0, 0, 0, 0, 1, 1, 1, 1, 1]
    channels = [0, 0, 0, 1, 0, 0, 0, 0, channel]
    return survival.prepare(values, weights, bins, channels)


def test_worked_example_survival_support_atom_and_variance() -> None:
    prepared = _worked(survival.CHANNEL_SKIPPED_MASS)
    s = survival.exceedance_at(prepared, [300.0, 120.0, 0.0])
    np.testing.assert_allclose(s, [0.075, 0.1, 0.1 + 0.8 / 3.0], rtol=1e-15)
    np.testing.assert_array_equal(prepared.support_values, [510.0, 340.0, 260.0, 120.0, 0.0])
    assert prepared.floor_is_atom and prepared.floor_exceedance == pytest.approx(0.1 + 0.8 / 3.0, rel=1e-15)
    assert prepared.non_exceeding_mass == pytest.approx(0.1) and prepared.unaccounted_mass == 0.0
    levels = survival.levels_at(prepared, [0.5, 0.09, 0.01])
    assert levels[0] == 0.0 and levels[2] == 510.0 and levels[1] == pytest.approx(290.0, abs=0.1)
    assert survival.standard_errors_at(prepared, [300.0])[0] == pytest.approx(0.025, rel=1e-12)


def test_worked_example_sampled_draw_channel_changes_the_variance() -> None:
    # The skip as a sampled draw of bin 1 raises M_1 to 5 and the bin's mass to 0.2.
    mass = survival.standard_errors_at(_worked(survival.CHANNEL_SKIPPED_MASS), [300.0])[0]
    draw = survival.standard_errors_at(_worked(survival.CHANNEL_SKIPPED_DRAW), [300.0])[0]
    assert draw == pytest.approx(math.sqrt(0.04 * 0.375 * 0.625 / 4.0), rel=1e-12) and draw != mass


def test_empirical_encoding_is_a_survival_function_matching_the_level_read() -> None:
    prepared = _worked(survival.CHANNEL_SKIPPED_MASS)
    distribution = survival.to_empirical(prepared)
    assert distribution.probability_order == "Descending"
    aeps = np.array([0.6, 0.3, 0.2, 0.09, 0.05, 0.03])
    via_cdf = np.array([distribution.inverse_cdf(1.0 - a) for a in aeps])
    np.testing.assert_allclose(via_cdf, survival.levels_at(prepared, aeps), rtol=1e-9)
    # The atom: every probability above the threshold reads the floor.
    assert distribution.inverse_cdf(1.0 - 0.5) == 0.0
    # Beyond the largest value the table holds its smallest position (the end hold the level read uses).
    assert distribution.cdf(600.0) == pytest.approx(1.0 - 0.025, rel=1e-15)


@pytest.mark.parametrize("value", [0.0, 4.0, -2.0])
@pytest.mark.parametrize("weights", [[0.5, 0.5], [0.0, 0.0], [0.0, 0.2]])
@pytest.mark.parametrize("policy", survival.MISSING_EVENT_POLICIES)
def test_all_tied_atom_has_constant_levels_and_empirical_quantiles(value, weights, policy) -> None:
    # Independent point-mass truth; zero weights remain routed observations under the native contract.
    prepared = survival.prepare([value, value, math.nan], [*weights, 0.3], [0, 1, 1],
                                missing_event_policy=policy)
    probabilities = [1e-12, 0.1, 0.5, 1.0 - 1e-12]
    expected = np.full(4, value)
    for logarithmic in (False, True):
        # No interpolation is needed, including zero/negative constant levels in log mode.
        np.testing.assert_array_equal(prepared._assembler.compute_levels(probabilities, logarithmic), expected)
        np.testing.assert_array_equal(survival.levels_at(prepared, probabilities, logarithmic), expected)
        distribution = survival.to_empirical(prepared, logarithmic)
        assert distribution is not None
        np.testing.assert_array_equal([distribution.inverse_cdf(1.0 - a) for a in probabilities], expected)
    assert prepared.floor_is_atom and prepared.floor_exceedance == 0.0
    assert survival.exceedance_at(prepared, [value])[0] == 0.0
    assert survival.exceedance_at(prepared, [value + 1.0])[0] == 0.0


@pytest.mark.parametrize("values,weights,bins", [([], [], []), ([4.0], [0.0], [0]),
                                                ([math.nan, math.nan], [0.5, 0.5], [0, 0])])
def test_no_routed_event_or_a_lone_event_without_mass_has_no_curve(values, weights, bins) -> None:
    prepared = survival.prepare(values, weights, bins)
    assert np.isnan(survival.levels_at(prepared, [0.5, 0.1])).all()
    assert np.isnan(prepared._assembler.compute_levels([0.5, 0.1])).all()
    assert survival.to_empirical(prepared) is None and survival.support_table(prepared) is None
    assert math.isnan(prepared.floor_exceedance)


@pytest.mark.parametrize("values,weights,bins", [([4.0], [1.0], [0]), ([4.0, math.nan], [0.5, 0.5], [0, 0])])
def test_a_lone_event_holding_mass_is_its_value_at_every_probability(values, weights, bins) -> None:
    # The lone support point is the floor atom with no larger outcome, as for an all-tied ensemble.
    prepared = survival.prepare(values, weights, bins)
    probabilities = [1e-12, 0.1, 0.5, 1.0 - 1e-12]
    np.testing.assert_array_equal(survival.levels_at(prepared, probabilities), np.full(4, 4.0))
    np.testing.assert_array_equal(prepared._assembler.compute_levels(probabilities), np.full(4, 4.0))
    distribution = survival.to_empirical(prepared)
    assert distribution is not None
    np.testing.assert_array_equal([distribution.inverse_cdf(1.0 - a) for a in probabilities], np.full(4, 4.0))
    assert prepared.floor_is_atom and prepared.floor_exceedance == 0.0


def test_logarithmic_encoding_interpolates_log_levels() -> None:
    prepared = survival.prepare([10.0, 100.0, 1000.0], [0.3, 0.3, 0.4], [0, 0, 0])
    distribution = survival.to_empirical(prepared, is_logarithmic=True)
    np.testing.assert_allclose(distribution.inverse_cdf(1.0 - 0.45), survival.levels_at(prepared, [0.45], True)[0],
                               rtol=1e-12)


def test_tail_effective_sample_size_is_kish_over_exceeding_events() -> None:
    prepared = survival.prepare([1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4], [0, 0, 0, 0])
    ess = survival.tail_effective_sample_size(prepared, [0.5, 2.5, 4.0])
    np.testing.assert_allclose(ess, [1.0 / 0.3, 0.49 / 0.25, 0.0], rtol=1e-14)


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"values": [1.0], "weights": [-1.0], "bins": [0]}, "weight"),
    ({"values": [1.0], "weights": [1.0], "bins": [-1]}, "bin"),
    ({"values": [1.0], "weights": [1.0], "bins": [0], "channels": [9]}, "Channel"),
    ({"values": [math.inf], "weights": [1.0], "bins": [0]}, "finite or NaN"),
    ({"values": [1.0, 2.0], "weights": [1.0], "bins": [0]}, "same length"),
])
def test_prepare_refuses_each_violated_rule(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        survival.prepare(**kwargs)


def test_levels_at_refuses_probabilities_outside_the_open_interval() -> None:
    prepared = survival.prepare([1.0, 2.0], [0.5, 0.5], [0, 0])
    with pytest.raises(ValueError):
        survival.levels_at(prepared, [0.0])
    with pytest.raises(TypeError):
        survival.levels_at(prepared, None)


def test_skipped_mass_bins_are_ignored() -> None:
    # A skipped-mass event's bin (even negative) is not read.
    prepared = survival.prepare([1.0, math.nan], [0.5, 0.5], [0, -1], [0, survival.CHANNEL_SKIPPED_MASS])
    assert prepared.non_exceeding_mass == 0.5


def test_renormalize_surrenders_the_mass_of_a_bin_whose_valid_events_weigh_nothing() -> None:
    # Bin 0: one valid event of weight 0 and one missing event of weight 0.5; bin 1: one valid event of 0.5.
    prepared = survival.prepare([5.0, np.nan, 7.0], [0.0, 0.5, 0.5], [0, 0, 1])
    assert prepared.unaccounted_mass == 0.5
    total = survival.exceedance_at(prepared, [0.0])[0] + prepared.unaccounted_mass + prepared.non_exceeding_mass
    assert total == 1.0


def test_a_single_heavy_smallest_event_is_an_atom_read_at_its_generalized_inverse() -> None:
    # The floor 0 holds half the mass on its own: every exceedance probability above S(0) = 0.5 reads 0.
    prepared = survival.prepare([0.0, 1.0, 2.0], [0.5, 0.25, 0.25], [0, 0, 0])
    assert prepared.floor_is_atom and prepared.floor_exceedance == 0.5
    assert survival.levels_at(prepared, [0.8, 0.6]).tolist() == [0.0, 0.0]
    assembler = survival.TotalProbabilityAssembler()
    for value, weight in ((0.0, 0.5), (1.0, 0.25), (2.0, 0.25)):
        assembler.add(value, weight, 0)
    assert assembler.compute_levels([0.8, 0.6]).tolist() == [0.0, 0.0]
    empirical = survival.to_empirical(prepared)
    assert empirical.inverse_cdf(0.2) == 0.0


def test_a_tied_floor_without_mass_is_not_an_atom() -> None:
    # Two tied smallest events of zero weight hold no mass: the floor is not an atom.
    prepared = survival.prepare([0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.5, 0.5], [0, 0, 0, 0])
    assert not prepared.floor_is_atom


def test_self_normalized_errors_linearize_the_ratio_of_each_bin() -> None:
    # Self-normalized rows (w_i = pi_j raw_i / sum raw) estimate a ratio: its linearized variance is
    # M / (M - 1) sum_i (w_i (1(v_i > x) - p_j))^2, p_j the bin's weighted exceedance fraction.
    rng = np.random.default_rng(3)
    values = rng.exponential(size=60)
    raw = rng.uniform(0.2, 3.0, size=60)
    bins = np.repeat([0, 1], 30)
    masses = np.array([0.7, 0.3])
    weights = masses[bins] * raw / np.bincount(bins, raw)[bins]
    prepared = survival.prepare(values, weights, bins)
    levels = np.array([0.5, 1.0, 2.0])
    expected = []
    for x in levels:
        variance = 0.0
        for j in (0, 1):
            w, above = weights[bins == j], values[bins == j] > x
            p = w[above].sum() / w.sum()
            variance += w.size / (w.size - 1) * float(np.sum((w * (above - p)) ** 2))
        expected.append(math.sqrt(variance))
    got = survival.standard_errors_at(prepared, levels, "self-normalized")
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert not np.allclose(got, survival.standard_errors_at(prepared, levels, True))


def test_self_normalized_errors_of_equal_weights_are_the_binomial_form() -> None:
    rng = np.random.default_rng(4)
    values = rng.exponential(size=40)
    prepared = survival.prepare(values, np.full(40, 1.0 / 40), np.zeros(40, dtype=np.int64))
    levels = np.array([0.3, 1.0, 2.5])
    np.testing.assert_allclose(survival.standard_errors_at(prepared, levels, "self-normalized"),
                               survival.standard_errors_at(prepared, levels), rtol=1e-12)


def test_an_unknown_error_form_is_refused() -> None:
    prepared = survival.prepare([1.0, 2.0, 3.0], [0.2, 0.3, 0.5], [0, 0, 0])
    with pytest.raises(ValueError, match="weighted"):
        survival.standard_errors_at(prepared, [1.5], "ratio")
