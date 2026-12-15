"""Count laws and the seasonal storm law in the complete-year resamplers, checked against closed forms and brute force."""

from __future__ import annotations

import math

import numpy as np
import pytest
from uncertainty_world import complete_year_world

from stochastics.catalog.seasonal import fit_seasonal_selection_weights
from stochastics.transposition.arrivals import (
    EmpiricalYearArrivals,
    NegativeBinomialArrivals,
    PoissonArrivals,
    record_count_law,
    year_class_counts,
)
from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve, ExactRainfallMeasure
from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife
from stochastics.uncertainty.laws import RecordStorms, SeasonalRefit
from stochastics.uncertainty.smaller_sample import CompleteYearRainfallSmallerSample

GRID = np.array([0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0])
AEPS = np.array([0.9, 0.5, 0.2, 0.1, 0.05])


def _world():
    return complete_year_world()


def _curve(arrivals=None, catalog=None, reference_depths=None) -> ExactRainfallFrequencyCurve:
    """The world's exact curve at its own rate, under a count law and a catalog of choice."""
    world = _world()
    base = world.curve.depth_table
    table = base if catalog is None else base.rebind(base.kernels.with_catalog(catalog))
    return ExactRainfallFrequencyCurve(table, "mm", world.history if catalog is None else _history(catalog),
                                       arrivals=arrivals, reference_depths=reference_depths)


def _history(catalog):
    from uncertainty_world import history_for

    return history_for(catalog, _world().fixture)


def _record(seed: int = 4, storms: int = 30) -> RecordStorms:
    """A clustered (over-dispersed) record of basin storms over the history's complete years, with dates."""
    years = np.array(_world().history.complete_years, dtype=np.int64)
    rng = np.random.default_rng(seed)
    storm_years = rng.choice(years, storms, p=rng.dirichlet(np.full(years.size, 0.4)))
    depths = rng.gamma(2.0, 4.0, storms)
    days = rng.uniform(1.0, 365.0, storms)
    return RecordStorms(water_years=years, storm_water_years=storm_years, storm_depths=depths, storm_days=days,
                        class_boundaries=(4.0, 9.0), start_month=1)


def _multiplicities(seed: int) -> list[int]:
    n = len(_world().history.complete_years)
    draws = np.random.default_rng(seed).integers(0, n, n)
    return np.bincount(draws, minlength=n).tolist()


def _draw(multiplicities: list[int]) -> list[int]:
    years = _world().history.complete_years
    return [years[i] for i, m in enumerate(multiplicities) for _ in range(m)]


# -- the curve under a count law --------------------------------------------------------------------------------

def test_an_infinite_shape_negative_binomial_is_the_poisson_curve_bit_for_bit() -> None:
    poisson = _world().curve
    nb = _curve(NegativeBinomialArrivals(1.0, math.inf))
    assert nb.fingerprint == poisson.fingerprint
    assert nb.copy_depth_rows(GRID).tolist() == poisson.copy_depth_rows(GRID).tolist()
    seed, draws = 7, 25
    a = CompleteYearRainfallBootstrap(poisson, "record_count").run(draws, seed, GRID)
    b = CompleteYearRainfallBootstrap(nb, "record_count", count_law="refit", record=_record()).run(draws, seed, GRID)
    assert a.fingerprint == b.fingerprint
    assert a.copy_depth_rows().tobytes() == b.copy_depth_rows().tobytes()
    assert a.copy_summary_rows().tobytes() == b.copy_summary_rows().tobytes()


def test_a_poisson_model_is_todays_curve_bit_for_bit() -> None:
    poisson = _world().curve
    curve = _curve(PoissonArrivals(3.0))
    assert curve.fingerprint == poisson.fingerprint and type(curve.measure) is ExactRainfallMeasure


def test_the_negative_binomial_curve_is_its_closed_form() -> None:
    k = 1.7
    curve = _curve(NegativeBinomialArrivals(1.0, k))
    rate = curve.arrival_rate
    for x in GRID.tolist():
        s = curve.survival(x)
        expected = 1.0 - (1.0 + rate * s / k) ** (-k)
        assert curve.annual_exceedance_probability(x) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    # The quantile is the generalized inverse of the linked annual curve on the atoms.
    for aep in AEPS.tolist():
        q = curve.annual_quantile(aep)
        assert curve.annual_exceedance_probability(q) <= aep
        below = curve.support_depths[curve.support_depths < q]
        if below.size:
            assert curve.annual_exceedance_probability(float(below[-1])) > aep


def test_a_fixed_shape_replicate_is_the_closed_form_at_its_rate() -> None:
    k = 1.7
    poisson = CompleteYearRainfallBootstrap(_world().curve, "record_count")
    linked = CompleteYearRainfallBootstrap(_curve(NegativeBinomialArrivals(1.0, k)), "record_count",
                                           count_law="fixed-shape")
    draw = _draw(_multiplicities(3))
    p, q = poisson.resample(draw), linked.resample(draw)
    assert q.arrival_rate == p.arrival_rate
    for x in GRID.tolist():
        s = p.survival(x)
        expected = 1.0 - (1.0 + p.arrival_rate * s / k) ** (-k)
        assert q.annual_exceedance_probability(x) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert linked.blocks.law_record["count_law"] == "fixed-shape"
    assert linked.blocks.law_record["uncertainty"] == "conditional"


def test_a_refit_replicate_refits_the_shape_on_its_record_years() -> None:
    record = _record()
    curve = _curve(record_count_law("negative-binomial", 1.0, storm_water_years=record.storm_water_years,
                                    water_years=record.water_years))
    boot = CompleteYearRainfallBootstrap(curve, "record_count", count_law="refit", record=record)
    multiplicities = _multiplicities(5)
    replicate = boot.resample(_draw(multiplicities))
    counts = np.repeat(np.bincount(np.searchsorted(record.water_years, record.storm_water_years),
                                   minlength=record.water_years.size), multiplicities)
    direct = record_count_law("negative-binomial", replicate.arrival_rate, record_counts=counts)
    assert replicate.count_model.shape == direct.shape
    for x in GRID.tolist():
        assert replicate.annual_exceedance_probability(x) == pytest.approx(
            float(direct.annual_aep(replicate.survival(x))), rel=1e-12, abs=1e-15)
    assert boot.blocks.law_record["uncertainty"] == "full"


def test_refit_on_the_identity_resample_reproduces_the_original_fit() -> None:
    record = _record()
    model = record_count_law("negative-binomial", 1.0, storm_water_years=record.storm_water_years,
                             water_years=record.water_years)
    curve = _curve(model)
    boot = CompleteYearRainfallBootstrap(curve, "record_count", count_law="refit", record=record)
    replicate = boot.resample(list(_world().history.complete_years))
    assert replicate.count_model.shape == pytest.approx(model.shape, rel=1e-12)
    for x in GRID.tolist():
        assert replicate.annual_exceedance_probability(x) == pytest.approx(curve.annual_exceedance_probability(x),
                                                                           rel=1e-12, abs=1e-15)


def test_the_empirical_law_is_its_direct_enumeration() -> None:
    record = _record()
    counts = np.bincount(np.searchsorted(record.water_years, record.storm_water_years), minlength=record.water_years.size)
    curve = _curve(EmpiricalYearArrivals(1.0, counts))
    boot = CompleteYearRainfallBootstrap(curve, "record_count", count_law="refit", record=record)
    multiplicities = _multiplicities(8)
    replicate = boot.resample(_draw(multiplicities))
    resampled = np.repeat(counts, multiplicities)
    a = min(1.0, replicate.arrival_rate / resampled.mean())
    for x in GRID.tolist():
        s = replicate.survival(x)
        # One record year at a time: keep each of its n_t events with probability a; the year is dry below x.
        enumerated = 1.0 - float(np.mean([(1.0 - a * s) ** n for n in resampled.tolist()]))
        assert replicate.annual_exceedance_probability(x) == pytest.approx(enumerated, rel=1e-12, abs=1e-15)


def _classes(depths: np.ndarray, boundaries) -> np.ndarray:
    """0 below the lowest boundary, c from boundary c up to the next."""
    return np.where(depths < boundaries[0], 0, np.searchsorted(boundaries, depths, side="right"))


def test_the_coupled_law_is_its_direct_enumeration_with_its_class_split() -> None:
    record = _record()
    model = record_count_law("water-year-coupled", 1.0, storm_water_years=record.storm_water_years,
                             storm_depths=record.storm_depths, water_years=record.water_years,
                             class_boundaries=record.class_boundaries)
    curve = _curve(model)
    boot = CompleteYearRainfallBootstrap(curve, "record_count", count_law="refit", record=record)
    multiplicities = _multiplicities(11)
    replicate = boot.resample(_draw(multiplicities))
    rate = replicate.arrival_rate
    # Brute force: the replicate's pairs, their masses and classes, and the coupled law refit on the drawn water years.
    table = curve.depth_table
    years = boot.years
    storm_year = boot.blocks.storm_years
    placements = np.bincount(table.storm_indices, minlength=len(table.catalog.storms))
    m = np.array([multiplicities[storm_year[s]] for s in table.storm_indices.tolist()], dtype=np.float64)
    mass = m / placements[table.storm_indices]
    mass = mass / mass.sum()
    classes = _classes(table.depths, record.class_boundaries)
    drawn = [y for i, y in enumerate(years) for _ in range(multiplicities[i])]
    labels = np.arange(len(drawn))
    storm_rows = [(k, d) for k, y in enumerate(drawn)
                  for wy, d in zip(record.storm_water_years.tolist(), record.storm_depths.tolist(), strict=True)
                  if wy == y]
    counts = year_class_counts([r[0] for r in storm_rows], [r[1] for r in storm_rows], record.class_boundaries, labels)
    refit = record_count_law("water-year-coupled", rate, storm_water_years=[r[0] for r in storm_rows],
                             storm_depths=[r[1] for r in storm_rows], water_years=labels,
                             class_boundaries=record.class_boundaries)
    assert np.array_equal(refit.record_counts, counts)
    shape, gamma_rate = refit.activity_parameters()
    for x in GRID.tolist():
        split = np.array([mass[(table.depths > x) & (classes == c)].sum() for c in range(3)])
        product = np.exp(-rate * split[0]) * np.ones(len(drawn))
        for c in range(2):
            if math.isinf(float(refit.shapes[c])):
                product *= np.exp(-rate * split[c + 1])
            else:
                product *= (1.0 + rate * split[c + 1] / gamma_rate[:, c]) ** (-shape[:, c])
        enumerated = 1.0 - float(product.mean())
        assert replicate.annual_exceedance_probability(x) == pytest.approx(enumerated, rel=1e-10, abs=1e-14)


def test_a_coupled_law_needs_its_record() -> None:
    record = _record()
    model = record_count_law("water-year-coupled", 1.0, storm_water_years=record.storm_water_years,
                             storm_depths=record.storm_depths, water_years=record.water_years,
                             class_boundaries=record.class_boundaries)
    with pytest.raises(ValueError, match="record"):
        CompleteYearRainfallBootstrap(_curve(model), "record_count", count_law="fixed-shape")


# -- refusals ---------------------------------------------------------------------------------------------------

def test_a_refit_without_its_record_or_with_another_years_record_is_refused() -> None:
    curve = _curve(NegativeBinomialArrivals(1.0, 2.0))
    with pytest.raises(ValueError, match="record"):
        CompleteYearRainfallBootstrap(curve, "record_count", count_law="refit")
    record = _record()
    shifted = RecordStorms(water_years=record.water_years + 1, storm_water_years=record.storm_water_years + 1,
                           storm_depths=record.storm_depths, storm_days=record.storm_days, start_month=1)
    with pytest.raises(ValueError, match="water years"):
        CompleteYearRainfallBootstrap(curve, "record_count", count_law="refit", record=shifted)
    with pytest.raises(ValueError, match="count_law"):
        CompleteYearRainfallBootstrap(curve, "record_count", count_law="other", record=record)


def test_a_weighted_catalog_needs_a_declared_selection_policy() -> None:
    catalog = _world().catalog.with_selection_weights(np.linspace(0.5, 2.0, 13), "test-weights")
    curve = _curve(catalog=catalog)
    with pytest.raises(ValueError, match="selection"):
        CompleteYearRainfallBootstrap(curve, "record_count")
    with pytest.raises(ValueError, match="selection_weights"):
        CompleteYearRainfallBootstrap(curve, "record_count", selection_weights="other")
    with pytest.raises(ValueError, match="seasonal"):
        CompleteYearRainfallBootstrap(curve, "record_count", selection_weights="refit")


# -- the seasonal storm law -------------------------------------------------------------------------------------

def test_equal_selection_weights_are_the_unweighted_bootstrap_bit_for_bit() -> None:
    catalog = _world().catalog.with_selection_weights(np.full(13, 2.0), "equal")
    plain = CompleteYearRainfallBootstrap(_world().curve, "record_count").run(30, 5, GRID)
    fixed = CompleteYearRainfallBootstrap(_curve(catalog=catalog), "record_count", selection_weights="fixed").run(30, 5, GRID)
    assert plain.copy_depth_rows().tobytes() == fixed.copy_depth_rows().tobytes()
    assert plain.copy_summary_rows().tobytes() == fixed.copy_summary_rows().tobytes()


def _brute_force(curve: ExactRainfallFrequencyCurve, weights: np.ndarray, multiplicities: list[int],
                 scale: float) -> ExactRainfallMeasure:
    """The replicate as an explicit list: every drawn year's storms repeated, each pair at s_i / placements."""
    table = curve.depth_table
    storms = table.catalog.storms
    boot = CompleteYearRainfallBootstrap(_world().curve, "record_count")
    storm_year = boot.blocks.storm_years
    placements = np.bincount(table.storm_indices, minlength=len(storms))
    depths, masses = [], []
    for pair, (storm, depth) in enumerate(zip(table.storm_indices.tolist(), table.depths.tolist(), strict=True)):
        for _ in range(multiplicities[storm_year[storm]]):
            depths.append(depth)
            masses.append(weights[storm] / placements[storm])
    total = sum(masses)
    n = len(multiplicities)
    selection = sum(multiplicities[storm_year[i]] * weights[i] for i in range(len(storms)))
    order = np.argsort(depths, kind="stable")
    return ExactRainfallMeasure(np.array(depths)[order], np.array(masses)[order] / total, scale * selection / n)


def test_fixed_weights_are_the_brute_force_reweighting() -> None:
    catalog = _world().catalog.with_selection_weights(np.linspace(0.5, 2.0, 13), "test-weights")
    curve = _curve(catalog=catalog)
    boot = CompleteYearRainfallBootstrap(curve, "record_count", selection_weights="fixed")
    n = len(_world().history.complete_years)
    weights = np.asarray(catalog.selection_weights)
    scale = curve.arrival_rate / (float(weights.sum()) / n)
    for seed in (1, 2, 3):
        multiplicities = _multiplicities(seed)
        replicate = boot.resample(_draw(multiplicities))
        brute = _brute_force(curve, weights, multiplicities, scale)
        assert replicate.arrival_rate == pytest.approx(brute.rate, rel=1e-13)
        for x in GRID.tolist():
            assert replicate.annual_exceedance_probability(x) == pytest.approx(brute.annual_exceedance_probability(x),
                                                                               rel=1e-12, abs=1e-15)
    assert boot.blocks.law_record["selection_weights"] == "fixed"
    assert boot.blocks.law_record["uncertainty"] == "conditional"


def _seasonal_world(threshold: float = 3.0):
    """A catalog weighted by the seasonal fit of a record, and the refit specification."""
    world = _world()
    record = _record(seed=9, storms=40)
    curve = world.curve
    table = curve.depth_table
    storms = table.catalog.storms
    days = np.array([(s.storm_date - s.storm_date.replace(month=1, day=1)).days + 1.0 for s in storms])
    placements = np.bincount(table.storm_indices, minlength=len(storms))
    above = np.bincount(table.storm_indices[table.depths > threshold], minlength=len(storms)) / placements
    exposure = np.array([1.0 / s.exposure_years for s in storms])
    observed = record.storm_depths > threshold
    fit = fit_seasonal_selection_weights(days, exposure * above, record.storm_days[observed], harmonics=1)
    catalog = world.catalog.with_selection_weights(fit.weights, fit.source())
    seasonal = SeasonalRefit(threshold=threshold, storm_days=days, harmonics=1)
    return catalog, record, seasonal, fit


def test_a_seasonal_refit_on_the_identity_resample_reproduces_the_weights() -> None:
    catalog, record, seasonal, _ = _seasonal_world()
    curve = _curve(catalog=catalog)
    boot = CompleteYearRainfallBootstrap(curve, "record_count", selection_weights="refit", record=record,
                                         seasonal=seasonal)
    replicate = boot.resample(list(_world().history.complete_years))
    np.testing.assert_allclose(replicate.selection_weights, np.asarray(catalog.selection_weights), rtol=1e-9)
    assert replicate.arrival_rate == pytest.approx(curve.arrival_rate, rel=1e-9)
    for x in GRID.tolist():
        assert replicate.annual_exceedance_probability(x) == pytest.approx(curve.annual_exceedance_probability(x),
                                                                           rel=1e-9, abs=1e-14)
    assert boot.blocks.law_record["uncertainty"] == "full"


def _direct_seasonal_fit(boot, curve, record, seasonal, multiplicities):
    """The tilt fitted directly to a replicate's baseline masses and its observed storms (repeated with their years)."""
    table = curve.depth_table
    storms = table.catalog.storms
    storm_year = boot.blocks.storm_years
    m = np.array([multiplicities[storm_year[i]] for i in range(len(storms))], dtype=np.float64)
    placements = np.bincount(table.storm_indices, minlength=len(storms))
    above = np.bincount(table.storm_indices[table.depths > seasonal.threshold], minlength=len(storms)) / placements
    exposure = np.array([1.0 / s.exposure_years for s in storms])
    year_index = {y: i for i, y in enumerate(boot.years)}
    observed = record.storm_depths > seasonal.threshold
    weight = np.array([multiplicities[year_index[int(y)]] for y in record.storm_water_years[observed]], dtype=float)
    keep = weight > 0
    fit = fit_seasonal_selection_weights(seasonal.storm_days, m * exposure * above, record.storm_days[observed][keep],
                                         observed_weights=weight[keep], harmonics=1)
    return fit, m, above


def test_a_seasonal_refit_replicate_is_the_fit_on_its_own_years() -> None:
    catalog, record, seasonal, _ = _seasonal_world()
    curve = _curve(catalog=catalog)
    boot = CompleteYearRainfallBootstrap(curve, "record_count", selection_weights="refit", record=record,
                                         seasonal=seasonal)
    original = np.asarray(catalog.selection_weights)
    fitted = held = 0
    for seed in range(13, 60):
        multiplicities = _multiplicities(seed)
        replicate = boot.resample(_draw(multiplicities))
        try:
            fit, m, above = _direct_seasonal_fit(boot, curve, record, seasonal, multiplicities)
        except ValueError:
            # No tilt of the replicate's own storms reaches its observed moments: the catalog's weights are held.
            np.testing.assert_array_equal(replicate.selection_weights, original)
            held += 1
            continue
        # Normalized so the replicate's mass above the threshold is the held weights' mass above it.
        factor = float((m * original * above).sum() / (m * fit.weights * above).sum())
        np.testing.assert_allclose(replicate.selection_weights, fit.weights * factor, rtol=1e-12)
        fitted += 1
    assert fitted > 0 and held > 0
    assert boot.blocks.law_record["seasonal_weights_held"] == held


# -- the jackknife and the smaller samples share the law --------------------------------------------------------

def test_jackknife_deletions_refit_on_the_retained_years() -> None:
    record = _record()
    curve = _curve(record_count_law("negative-binomial", 1.0, storm_water_years=record.storm_water_years,
                                    water_years=record.water_years))
    jack = CircularYearRainfallJackknife(curve, "record_count", count_law="refit", record=record, experimental=True)
    deletion = jack.delete(0, 5)
    kept = np.isin(record.water_years, deletion.retained_years)
    counts = np.bincount(np.searchsorted(record.water_years, record.storm_water_years),
                         minlength=record.water_years.size)[kept]
    direct = record_count_law("negative-binomial", deletion.arrival_rate, record_counts=counts)
    for x in GRID.tolist():
        assert deletion.annual_exceedance_probability(x) == pytest.approx(
            float(direct.annual_aep(deletion.survival(x))), rel=1e-12, abs=1e-15)
    assert jack.run(AEPS, 5, 0.9).intervals.copy_rows().shape[0] == AEPS.size


def test_smaller_samples_read_the_law() -> None:
    k = 1.7
    resampler = CompleteYearRainfallSmallerSample(_curve(NegativeBinomialArrivals(1.0, k)), "record_count",
                                                  "with_replacement", experimental=True, count_law="fixed-shape")
    replicate = resampler.resample(_draw(_multiplicities(2))[:6])
    for x in GRID.tolist():
        s = replicate.survival(x)
        expected = 1.0 - (1.0 + replicate.arrival_rate * s / k) ** (-k)
        assert replicate.annual_exceedance_probability(x) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_a_seeded_run_reads_every_replicate_through_its_law() -> None:
    record = _record()
    curve = _curve(record_count_law("negative-binomial", 1.0, storm_water_years=record.storm_water_years,
                                    water_years=record.water_years))
    boot = CompleteYearRainfallBootstrap(curve, "record_count", count_law="refit", record=record)
    result = boot.run(12, 3, GRID)
    rows = result.copy_depth_rows()
    for r, draw in enumerate(result.copy_sampled_year_rows().tolist()):
        np.testing.assert_array_equal(rows[r], boot.resample(draw).copy_depth_rows(GRID))
    assert result.fingerprint != CompleteYearRainfallBootstrap(_world().curve, "record_count").run(12, 3, GRID).fingerprint


def test_a_shared_refit_cache_changes_no_replicate_and_no_held_count() -> None:
    # Arrange: the seasonal law with the coupled count law, refit per replicate, twice: two curves of the same catalog and
    # record (as two scales of a study) with one cache between them, and without a cache.
    catalog, record, seasonal, _ = _seasonal_world()
    model = record_count_law("water-year-coupled", 1.0, storm_water_years=record.storm_water_years,
                             storm_depths=record.storm_depths, water_years=record.water_years,
                             class_boundaries=record.class_boundaries)
    reference = _world().curve.depth_table.depths

    def bootstrap(cache):
        curve = _curve(arrivals=model, catalog=catalog, reference_depths=reference)
        return CompleteYearRainfallBootstrap(curve, "record_count", selection_weights="refit", record=record,
                                             seasonal=seasonal, refit_cache=cache)

    cache: dict = {}

    # Act
    plain_draws, plain = bootstrap(None).run_quantiles(40, 11, AEPS)
    first_boot, second_boot = bootstrap(cache), bootstrap(cache)
    first_draws, first = first_boot.run_quantiles(40, 11, AEPS)
    entries = len(cache)
    second_draws, second = second_boot.run_quantiles(40, 11, AEPS)
    plain_boot = bootstrap(None)
    plain_boot.run_quantiles(40, 11, AEPS)

    # Assert: the same draws and quantiles bit for bit, every refit computed once, the held counts replayed.
    np.testing.assert_array_equal(first_draws, plain_draws)
    np.testing.assert_array_equal(second_draws, plain_draws)
    np.testing.assert_array_equal(first, plain)
    np.testing.assert_array_equal(second, plain)
    assert entries > 0 and len(cache) == entries
    assert first_boot.blocks.law_record == second_boot.blocks.law_record == plain_boot.blocks.law_record
