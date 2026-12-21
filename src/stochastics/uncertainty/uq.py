"""Rainfall forcing resampling and the separate legacy routed-response preview.

The complete-year rainfall functions are the dictionary surface of the classes in
``stochastics.uncertainty`` (``exact_curve``, ``bootstrap``, ``jackknife``,
``smaller_sample``, ``fitted_parent``): they take and return those objects (the handles
under ``native``), with stable product keys, array types and metadata texts. They use declared complete observation years, including observed
years without retained storms, and omit declared archive gaps. Prepared physical
depths are reused. Numerical exactness is conditional on the catalog and does not
qualify interval coverage. Circular jackknife limits retain raw/enforced results and
unavailable states; delete-one year influence is a separate depth-unit diagnostic.

The legacy year-block preview below resamples the declared observation years, the
years without a storm included, and keeps its cached routed-response reweighting
behavior. Those NumPy-only helpers do not replace the complete-year rainfall bootstrap.
Their percentile bands are conditional on the cached event sample, and routing
uncertainty qualification remains outside the complete-year rainfall product.

The reweighting algebra assumes the cached run's storm selection was
exposure-weighted within each stratum: replicate b re-draws storm ``s``
proportional to ``m_s * a_s`` against the base ``a_s``, so each cached event
carries the importance ratio ``m_s`` of its sampled storm, self-normalized
within its stratum against the replicate's stratum masses. Two stratum-mass
conventions are supported: storm-partition strata rescale to the replicate's
exposure shares (``stratum_of_storm``), while pair strata — depth bands a storm
can span — carry base masses from the cached run's record and estimate the
variant mass of band ``s`` as ``pi_s * mean_s(m)`` (``stratum_masses``), the
Monte Carlo image of the exact realization-state fill of the transposition
designs. A band whose every cached event lost its storm carries exactly zero
variant mass, mirroring the designs' empty-band rule. A skipped or failed event's response may be NaN;
NaN never exceeds a level, so its probability mass lands in the non-exceeding
channel exactly as the total-probability assembler treats skip mass. A failed routed
event would instead follow the run's missing-event policy (renormalize
within bin by default), which this arithmetic does not reproduce: the cached
committed runs carry zero failures, and the fast path's identity gate fails
loudly if that ever changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pynumerics.statistics import column_means, column_percentiles
from pynumerics.statistics import effective_sample_size as effective_sample_size_of

from stochastics.random import generator


__all__ = [
    "YEAR_BLOCK_STREAM",
    "PreviewBands",
    "delete_rainfall_years",
    "evaluate_rainfall_deletion",
    "evaluate_rainfall_replicate",
    "evaluate_rainfall_smaller_sample",
    "prepare_rainfall_bootstrap",
    "prepare_rainfall_jackknife",
    "prepare_rainfall_smaller_sample",
    "make_rainfall_root_assumptions",
    "rainfall_normalized_roots",
    "rainfall_deletion_quantiles",
    "rainfall_replicate_quantiles",
    "rainfall_smaller_sample_quantiles",
    "rainfall_year_influence",
    "resample_rainfall_bootstrap",
    "resample_rainfall_smaller_sample",
    "run_rainfall_bootstrap",
    "run_rainfall_jackknife",
    "run_rainfall_smaller_sample",
    "rainfall_sample_size_candidates",
    "select_rainfall_sample_size",
    "make_rainfall_parent_assumptions",
    "prepare_rainfall_fitted_parent",
    "bind_rainfall_parent_patterns",
    "rainfall_fitted_parent_observations",
    "resample_rainfall_fitted_parent",
    "evaluate_rainfall_parent_refit",
    "run_rainfall_fitted_parent",
    "effective_sample_size",
    "levels_at_exceedance",
    "percentile_bands",
    "replicate_event_weights",
    "reweighted_annual_curves",
    "year_block_bootstrap_preview",
    "year_block_multiplicities",
]


YEAR_BLOCK_STREAM = "UQPreview:YearBlocks"
"""The PCG64 stream (``stochastics.random.generator``) of the legacy year-block draws."""


@dataclass(frozen=True)
class PreviewBands:
    """The labeled preview product: percentile bands over replicate annual curves.

    Parameters
    ----------
    levels : numpy.ndarray
        The response levels the curves are read at, ascending.
    lower : numpy.ndarray
        The lower Efron percentile band, per level.
    median : numpy.ndarray
        The median replicate curve, per level.
    upper : numpy.ndarray
        The upper Efron percentile band, per level.
    mean : numpy.ndarray
        The replicate mean curve, per level.
    curves : numpy.ndarray
        Every replicate annual exceedance curve, shape ``(n_bootstrap, levels)``.
    basin_rates : numpy.ndarray
        Each replicate's annualizing rate ``lambda_basin_b``.
    effective_sample_sizes : numpy.ndarray
        Each replicate's reweighting effective sample size.
    band_probabilities : tuple of float
        The (lower, upper) band probabilities the bands were read at.
    random_stream : dict, optional
        The year draws' stream, ``{"generator", "master_seed", "stream"}``.
    """

    levels: np.ndarray
    lower: np.ndarray
    median: np.ndarray
    upper: np.ndarray
    mean: np.ndarray
    curves: np.ndarray
    basin_rates: np.ndarray
    effective_sample_sizes: np.ndarray
    band_probabilities: tuple[float, float]
    random_stream: dict | None = None


def year_block_multiplicities(storm_years: np.ndarray, n_bootstrap: int,
                              seed: int, *, observation_years: Any) -> np.ndarray:
    """Draw year-block multiplicities over the observed years: storms travel with their year.

    Each replicate resamples the observation years with replacement, the years without
    a storm included (as many draws as there are observed years), and counts how many
    times each storm's year was drawn, so the replicate storm count varies as a
    complete-year bootstrap's does.

    Parameters
    ----------
    storm_years : numpy.ndarray
        Per-storm calendar years (integers), in catalog order.
    n_bootstrap : int
        The number of replicates B.
    seed : int
        The master seed of the PCG64 stream ``YEAR_BLOCK_STREAM`` (``stochastics.random.generator``); identical
        seeds reproduce identical draws.
    observation_years : int or sequence of int
        The observed years: their count (the occupied years first, ascending, then the empty
        years), or the calendar years themselves (each storm year among them).

    Returns
    -------
    numpy.ndarray
        Multiplicities of shape ``(n_bootstrap, storm_count)``, int64.

    Raises
    ------
    ValueError
        If no storms are given, ``n_bootstrap`` is not positive, or the observation years
        are fewer than the occupied years or miss a storm year.
    """
    years = np.asarray(storm_years)
    if years.size == 0:
        raise ValueError("At least one storm year is required.")
    if n_bootstrap < 1:
        raise ValueError("The bootstrap replicate count must be at least 1.")
    distinct, storm_to_year = np.unique(years, return_inverse=True)
    if isinstance(observation_years, (int, np.integer)) and not isinstance(observation_years, bool):
        n_years = int(observation_years)
        if n_years < distinct.size:
            raise ValueError(f"observation_years ({n_years}) is fewer than the {distinct.size} years holding storms.")
    else:
        declared = np.unique(np.asarray(list(observation_years), dtype=np.int64))
        if not bool(np.all(np.isin(distinct, declared))):
            raise ValueError("observation_years must hold every storm year.")
        storm_to_year = np.searchsorted(declared, years.astype(np.int64))
        n_years = declared.size
    rng = generator(int(seed), YEAR_BLOCK_STREAM)
    draws = rng.integers(0, n_years, size=(n_bootstrap, n_years))
    multiplicities = np.empty((n_bootstrap, years.size), dtype=np.int64)
    for b in range(n_bootstrap):
        year_counts = np.bincount(draws[b], minlength=n_years)
        multiplicities[b] = year_counts[storm_to_year]
    return multiplicities


def effective_sample_size(weights: np.ndarray) -> float:
    """Compute the reweighting effective sample size ``(sum w)^2 / sum w^2`` (``Statistics.EffectiveSampleSize``).

    Parameters
    ----------
    weights : numpy.ndarray
        Non-negative event weights (any common scale).

    Returns
    -------
    float
        The effective sample size; 0.0 when every weight is zero.

    Raises
    ------
    ValueError
        If a weight is negative or not finite.
    """
    w = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(w) & (w >= 0.)):
        raise ValueError("Weights must be finite and non-negative.")
    peak = float(w.max(initial=0.))
    if not peak:
        return 0.0
    # The size depends on the relative weights alone. Scaling by a power of two is exact, so the result keeps its
    # bits while neither the sum's square nor the squares can underflow or overflow.
    return effective_sample_size_of(np.ldexp(w, -np.frexp(peak)[1]))


def _index_vector(values, name: str, size: int, limit: int) -> np.ndarray:
    """Validate indices before indexing or allocating bins."""
    indices = np.asarray(values)
    if (indices.shape != (size,) or indices.dtype.kind not in "iu" or
            np.any(indices < 0) or np.any(indices >= limit)):
        raise ValueError(f"{name} must hold {size} integer indices in [0, {limit}).")
    return indices.astype(np.int64, copy=False)


def replicate_event_weights(storm_indices: np.ndarray, multiplicities: np.ndarray,
                            exposure_years: np.ndarray, *,
                            basin_hit_probability: float = 1.0,
                            stratum_of_storm: np.ndarray | None = None,
                            bin_indices: np.ndarray | None = None,
                            stratum_masses: np.ndarray | None = None,
                            basin_rate: float | None = None,
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn replicate storm multiplicities into event weights and annualizing rates.

    For replicate b: each cached event's raw weight is the multiplicity of its
    sampled storm, self-normalized within its stratum and scaled by the
    replicate's variant stratum mass. Storm-partition strata
    (``stratum_of_storm``) rescale the masses to the replicate's exposure shares
    ``pi_s(b) = sum_{i in s} m_i a_i / sum_i m_i a_i``; pair strata
    (``stratum_masses``) estimate ``pi_s(b)`` as ``pi_s * mean_s(m)`` normalized
    across strata, the Monte Carlo image of the designs' exact
    realization-state fill, and a band whose every cached event lost its storm
    carries exactly zero mass (the designs' empty-band rule). The replicate
    rate is ``basin_hit_probability * sum_i m_i a_i`` by default, or the
    ratio-first rescaling ``basin_rate * (sum_i m_i a_i / sum_i a_i)`` when the
    cached run's base rate is given (the calibrated-rate convention).

    Parameters
    ----------
    storm_indices : numpy.ndarray
        Per-event sampled catalog storm indices.
    multiplicities : numpy.ndarray
        Replicate multiplicities from ``year_block_multiplicities``, shape
        ``(n_bootstrap, storm_count)``.
    exposure_years : numpy.ndarray
        Per-storm exposure windows Y_i (years), catalog order.
    basin_hit_probability : float, optional
        The top-hat thinning probability p of ``lambda_basin = p * sum m a``
        (default 1.0, the spatial convention); unused when ``basin_rate`` is
        given.
    stratum_of_storm : numpy.ndarray, optional
        Per-storm stratum indices of a storm-partition stratification. None,
        the default, treats the run as single-stratum unless ``stratum_masses``
        is given.
    bin_indices : numpy.ndarray, optional
        Per-event stratum indices of the cached run; required with either
        stratification.
    stratum_masses : numpy.ndarray, optional
        The cached run's base stratum masses ``pi_s`` for pair-strata designs,
        whose depth bands are not storm partitions. Mutually exclusive with
        ``stratum_of_storm``.
    basin_rate : float, optional
        The cached run's base annualizing rate ``lambda_basin``; when given,
        replicate rates rescale it ratio-first by the exposure-mass ratio.

    Returns
    -------
    weights : numpy.ndarray
        Per-replicate event weights, shape ``(n_bootstrap, events)``, summing
        to 1 over each replicate's non-dropped mass.
    basin_rates : numpy.ndarray
        Per-replicate annualizing rates ``lambda_b``.
    ess : numpy.ndarray
        Per-replicate reweighting effective sample sizes, of the event weights the replicate uses.

    Raises
    ------
    ValueError
        If indices fall outside the catalog, exposures are nonpositive or nonfinite,
        multiplicities are not finite non-negative integer counts of the declared shape,
        the stratification inputs are inconsistent, a replicate carries no
        storms, a storm-partition replicate leaves a stratum with zero weight,
        or a pair-strata replicate zeroes every band.
    """
    exposure = np.asarray(exposure_years, dtype=np.float64)
    if exposure.ndim != 1 or not exposure.size or not np.all(np.isfinite(exposure) & (exposure > 0.)):
        raise ValueError("exposure_years must be a nonempty vector of finite positive years.")
    m = np.asarray(multiplicities, dtype=np.float64)
    if (m.ndim != 2 or m.shape[1] != exposure.size or not m.shape[0]
            or not np.all(np.isfinite(m) & (m >= 0.) & (m == np.floor(m)))):
        raise ValueError("multiplicities must hold one non-negative integer per replicate and exposure.")
    storms = _index_vector(storm_indices, "storm_indices", np.size(storm_indices), exposure.size)
    if not storms.size:
        raise ValueError("storm_indices must include at least one cached event.")
    if basin_rate is None and not 0. <= basin_hit_probability <= 1.:
        raise ValueError("basin_hit_probability must be a probability in [0, 1].")
    rates = 1.0 / exposure
    if stratum_masses is not None and stratum_of_storm is not None:
        raise ValueError("stratum_of_storm and stratum_masses are mutually exclusive; "
                         "pair strata are not storm partitions.")
    if stratum_masses is not None:
        if bin_indices is None:
            raise ValueError("bin_indices is required when stratum_masses is given.")
        base_masses = np.asarray(stratum_masses, dtype=np.float64)
        if (base_masses.ndim != 1 or not np.all(np.isfinite(base_masses) & (base_masses >= 0.))
                or not np.any(base_masses > 0.)):
            raise ValueError("Pair stratum masses must be a non-negative finite vector with positive mass.")
        bins = _index_vector(bin_indices, "bin_indices for stratum masses", storms.size, base_masses.size)
        strata = None
        n_strata = base_masses.size
    elif stratum_of_storm is not None:
        if bin_indices is None:
            raise ValueError("bin_indices is required when stratum_of_storm is given.")
        base_masses = None
        strata = _index_vector(stratum_of_storm, "stratum_of_storm", rates.size, rates.size)
        n_strata = int(strata.max()) + 1
        bins = _index_vector(bin_indices, "bin_indices", storms.size, n_strata)
        if not np.array_equal(bins, strata[storms]):
            raise ValueError("bin_indices disagree with the storm partition.")
    else:
        base_masses = None
        strata = np.zeros(rates.size, dtype=np.int64)
        bins = np.zeros(storms.size, dtype=np.int64)
        n_strata = 1
    if basin_rate is not None and not (np.isfinite(basin_rate) and basin_rate > 0.0):
        raise ValueError("basin_rate must be positive.")
    base_exposure_mass = float(np.sum(rates))

    n_bootstrap = m.shape[0]
    weights = np.empty((n_bootstrap, storms.size))
    basin_rates = np.empty(n_bootstrap)
    ess = np.empty(n_bootstrap)
    counts = np.bincount(bins, minlength=n_strata).astype(np.float64)
    for b in range(n_bootstrap):
        weighted_rates = m[b] * rates
        total_mass = float(np.sum(weighted_rates))
        if total_mass <= 0.0:
            raise ValueError(f"Replicate {b} carries no storms.")
        basin_rates[b] = (basin_rate * (total_mass / base_exposure_mass)
                          if basin_rate is not None
                          else basin_hit_probability * total_mass)
        raw = m[b][storms]
        omega = weights[b]
        if base_masses is not None:
            stratum_sums = np.bincount(bins, weights=raw, minlength=n_strata)
            variant = base_masses * np.divide(stratum_sums, counts,
                                              out=np.zeros(n_strata), where=counts > 0)
            variant_total = float(np.sum(variant))
            if variant_total <= 0.0:
                raise ValueError(f"Replicate {b} zeroes every stratum's cached events.")
            variant /= variant_total
            scale = np.divide(variant, stratum_sums, out=np.zeros(n_strata),
                              where=stratum_sums > 0.0)
            omega[:] = raw * scale[bins]
        else:
            for s in range(n_strata):
                in_stratum = bins == s
                stratum_sum = float(np.sum(raw[in_stratum]))
                if stratum_sum <= 0.0:
                    raise ValueError(
                        f"Replicate {b} leaves stratum {s} with zero weight; "
                        "every cached event of that stratum sampled a dropped storm.")
                stratum_mass = float(np.sum(weighted_rates[strata == s])) / total_mass
                omega[in_stratum] = stratum_mass * raw[in_stratum] / stratum_sum
        ess[b] = effective_sample_size(omega)
    return weights, basin_rates, ess


def reweighted_annual_curves(responses: np.ndarray, storm_indices: np.ndarray,
                             multiplicities: np.ndarray, exposure_years: np.ndarray,
                             levels: np.ndarray, *, basin_hit_probability: float = 1.0,
                             stratum_of_storm: np.ndarray | None = None,
                             bin_indices: np.ndarray | None = None,
                             stratum_masses: np.ndarray | None = None,
                             basin_rate: float | None = None,
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reweight cached event responses into replicate annual exceedance curves.

    For replicate b the event weights and annualizing rate come from
    ``replicate_event_weights``; the per-storm read
    ``p_b(x) = sum omega_e 1(response_e > x)`` annualizes through
    ``AEP = 1 - exp(-lambda_b * p)``.

    Parameters
    ----------
    responses : numpy.ndarray
        Per-event peak responses of one recording target (NaN for skipped or
        failed events; NaN never exceeds a level, so that mass counts as
        non-exceeding).
    storm_indices : numpy.ndarray
        Per-event sampled catalog storm indices.
    multiplicities : numpy.ndarray
        Replicate multiplicities from ``year_block_multiplicities``, shape
        ``(n_bootstrap, storm_count)``.
    exposure_years : numpy.ndarray
        Per-storm exposure windows Y_i (years), catalog order.
    levels : numpy.ndarray
        Response levels to read the curves at, ascending.
    basin_hit_probability : float, optional
        The top-hat thinning probability p of ``lambda_basin = p * sum m a``
        (default 1.0, the spatial convention).
    stratum_of_storm : numpy.ndarray, optional
        Per-storm stratum indices for storm-partition stratified runs. None,
        the default, treats the run as single-stratum unless ``stratum_masses``
        is given.
    bin_indices : numpy.ndarray, optional
        Per-event stratum indices of the cached run; required with either
        stratification.
    stratum_masses : numpy.ndarray, optional
        The cached run's base stratum masses for pair-strata designs
        (see ``replicate_event_weights``).
    basin_rate : float, optional
        The cached run's base annualizing rate for ratio-first replicate rates
        (see ``replicate_event_weights``).

    Returns
    -------
    curves : numpy.ndarray
        Annual exceedance curves, shape ``(n_bootstrap, levels)``.
    basin_rates : numpy.ndarray
        Per-replicate annualizing rates ``lambda_b``.
    ess : numpy.ndarray
        Per-replicate reweighting effective sample sizes.

    Raises
    ------
    ValueError
        If a replicate leaves a storm-partition stratum with zero weight, a
        pair-strata replicate zeroes every band, or the stratified inputs are
        inconsistent.
    """
    values = np.asarray(responses, dtype=np.float64)
    grid = np.asarray(levels, dtype=np.float64)
    weights, basin_rates, ess = replicate_event_weights(
        storm_indices, multiplicities, exposure_years,
        basin_hit_probability=basin_hit_probability,
        stratum_of_storm=stratum_of_storm, bin_indices=bin_indices,
        stratum_masses=stratum_masses, basin_rate=basin_rate)
    exceeds = values[:, None] > grid[None, :]
    curves = np.empty((weights.shape[0], grid.size))
    for b in range(weights.shape[0]):
        curves[b] = -np.expm1(-basin_rates[b] * (weights[b] @ exceeds))
    return curves, basin_rates, ess


def percentile_bands(curves: np.ndarray, *, lower: float = 0.05,
                     upper: float = 0.95) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read Efron percentile bands across replicate curves, per level.

    Parameters
    ----------
    curves : numpy.ndarray
        Replicate curves, shape ``(n_bootstrap, levels)``.
    lower : float, optional
        The lower band probability (default 0.05).
    upper : float, optional
        The upper band probability (default 0.95).

    Returns
    -------
    lower_band : numpy.ndarray
        The per-level lower percentile read.
    median : numpy.ndarray
        The per-level median read.
    upper_band : numpy.ndarray
        The per-level upper percentile read.
    mean : numpy.ndarray
        The per-level replicate mean.

    Raises
    ------
    ValueError
        If the band probabilities are not ordered inside (0, 1).
    """
    if not 0.0 < lower < upper < 1.0:
        raise ValueError("Band probabilities must satisfy 0 < lower < upper < 1.")
    stack = np.asarray(curves, dtype=np.float64)
    table, _ = column_percentiles(stack, [lower, 0.5, upper])
    mean, _ = column_means(stack)
    return table[0], table[1], table[2], mean


def levels_at_exceedance(responses: np.ndarray, weights: np.ndarray,
                         exceedance_probabilities: np.ndarray, *,
                         logarithmic: bool = False) -> np.ndarray:
    """Invert a weighted event sample into levels at exceedance probabilities.

    This is the total-probability assembler's level read over one bin
    (``stochastics.postprocess.survival.levels_at``): merged distinct responses, descending, at
    cumulative-inclusive exceedance positions, read by RMC.Numerics ``OrderedPairedData.GetXFromY`` in
    standard-normal quantile space (levels in log space when the run's level grid is logarithmic), with
    probabilities outside the supported range clamping to the end levels and a probability above the
    exceedance of a smallest value that holds mass returning that value. NaN responses never form support points;
    their weight simply never accumulates, exactly as the assembler treats skipped and failed events.

    Parameters
    ----------
    responses : numpy.ndarray
        Per-event peak responses of one recording target (NaN allowed).
    weights : numpy.ndarray
        Per-event probability-mass weights (one replicate's weights from
        ``replicate_event_weights``, or the cached run's own weights).
    exceedance_probabilities : numpy.ndarray
        Per-storm exceedance probabilities to read at, each inside (0, 1).
    logarithmic : bool, optional
        Interpolate levels in log space (default False, the assembler's linear
        level-grid convention).

    Returns
    -------
    numpy.ndarray
        The level at each probability; NaN everywhere when fewer than two events carry
        mass, and the tied value everywhere for an all-tied sample.

    Raises
    ------
    ValueError
        If a probability lies outside the open interval (0, 1), or the shapes
        disagree.
    """
    values = np.asarray(responses, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    probabilities = np.asarray(exceedance_probabilities, dtype=np.float64)
    if values.shape != mass.shape:
        raise ValueError("responses and weights must share one shape.")
    if np.any(~(probabilities > 0.0) | ~(probabilities < 1.0)):
        raise ValueError("Exceedance probabilities must lie in the open interval (0, 1).")

    # The total-probability assembler's own read, over one bin: NaN responses are non-exceeding mass and
    # zero-mass events (an empty bootstrap band's zero-weighted draws) never form support points.
    from stochastics.postprocess.survival import levels_at, prepare  # noqa: PLC0415  (no import cycle at load)

    prepared = prepare(values.ravel(), mass.ravel(), np.zeros(values.size, dtype=np.int64),
                       missing_event_policy="treat_as_non_exceeding")
    return np.asarray(levels_at(prepared, probabilities.ravel(), is_logarithmic=logarithmic),
                      dtype=np.float64).reshape(probabilities.shape)


def year_block_bootstrap_preview(responses: np.ndarray, storm_indices: np.ndarray,
                                 storm_years: np.ndarray, exposure_years: np.ndarray,
                                 levels: np.ndarray, *, n_bootstrap: int = 1000,
                                 seed: int, basin_hit_probability: float = 1.0,
                                 stratum_of_storm: np.ndarray | None = None,
                                 bin_indices: np.ndarray | None = None,
                                 stratum_masses: np.ndarray | None = None,
                                 basin_rate: float | None = None,
                                 lower: float = 0.05, upper: float = 0.95,
                                 observation_years: Any = None) -> PreviewBands:
    """Run the whole labeled preview: year blocks, reweighting, and bands.

    See the module docstring for what this preview is — and deliberately is
    not. Inputs come straight from an exported event log's flat arrays (responses,
    storm indices) and the catalog's storm dates and exposure windows.

    Parameters
    ----------
    responses : numpy.ndarray
        Per-event peak responses of one recording target (NaN allowed).
    storm_indices : numpy.ndarray
        Per-event sampled catalog storm indices.
    storm_years : numpy.ndarray
        Per-storm calendar years, catalog order.
    exposure_years : numpy.ndarray
        Per-storm exposure windows Y_i (years), catalog order.
    levels : numpy.ndarray
        Response levels to read the curves at, ascending.
    n_bootstrap : int, optional
        The number of replicates B (default 1,000).
    seed : int
        The generator seed (keyword-only; the caller owns seed provenance).
    basin_hit_probability : float, optional
        The top-hat thinning probability p (default 1.0).
    stratum_of_storm, bin_indices, stratum_masses, basin_rate : optional
        The stratified-run and rate inputs of ``replicate_event_weights``.
    lower, upper : float, optional
        The Efron band probabilities (defaults 0.05 and 0.95).
    observation_years : int or sequence of int, optional
        The observed years resampled (``year_block_multiplicities``); by default the common
        exposure window, which must then be a whole number of years.

    Returns
    -------
    PreviewBands
        The labeled preview bands and replicate diagnostics.

    Raises
    ------
    ValueError
        If ``observation_years`` is omitted and the exposure windows are not one common whole
        number of years.
    """
    if observation_years is None:
        windows = np.unique(np.asarray(exposure_years, dtype=np.float64))
        if windows.size != 1 or not float(windows[0]).is_integer() or windows[0] < 1:
            raise ValueError("The exposure windows declare no common whole number of observed years; pass "
                             "observation_years.")
        observation_years = int(windows[0])
    multiplicities = year_block_multiplicities(storm_years, n_bootstrap, seed, observation_years=observation_years)
    curves, basin_rates, ess = reweighted_annual_curves(
        responses, storm_indices, multiplicities, exposure_years, levels,
        basin_hit_probability=basin_hit_probability,
        stratum_of_storm=stratum_of_storm, bin_indices=bin_indices,
        stratum_masses=stratum_masses, basin_rate=basin_rate)
    lower_band, median, upper_band, mean = percentile_bands(curves, lower=lower, upper=upper)
    return PreviewBands(
        levels=np.asarray(levels, dtype=np.float64),
        lower=lower_band, median=median, upper=upper_band, mean=mean,
        curves=curves, basin_rates=basin_rates, effective_sample_sizes=ess,
        band_probabilities=(lower, upper),
        random_stream={"generator": "PCG64", "master_seed": int(seed), "stream": YEAR_BLOCK_STREAM})


def _bootstrap_integer(value, name, *, minimum=-(2**31)):
    """Refuse silent truncation or Int32 overflow (the reference signatures take ``int``)."""
    from numbers import Integral
    if isinstance(value, bool) or not isinstance(value, Integral) or not minimum <= value < 2**31:
        raise ValueError(f"{name} must be an integer in [{minimum}, {2**31 - 1}].")
    return int(value)


def _doubles(values):
    """Copy values into a one-dimensional float64 array (a scalar becomes one element)."""
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"Expected a 1-D array; got shape {array.shape}.")
    return array.copy()


def _year_labels(sampled_years):
    """Validate one-dimensional Int32 integer year labels."""
    years = np.asarray(sampled_years)
    if (years.ndim != 1 or years.dtype.kind not in "iu"
            or (years.size and (int(years.min()) < -(2**31) or int(years.max()) >= 2**31))):
        raise ValueError("sampled_years must be a one-dimensional array of Int32 integer year labels.")
    return years.astype(np.int64).tolist()


def _bootstrap_metadata(bootstrap, *, years=None):
    """Carry the resampling identity and the original rainfall and history binding."""
    from stochastics.uncertainty.bootstrap import rate_policy_name
    from stochastics.uncertainty.exact_curve import _rainfall_metadata
    return {
        "method_version": bootstrap.METHOD_VERSION,
        "fingerprint": bootstrap.fingerprint,
        "qualification_status": bootstrap.qualification_status,
        "observation_year_count": int(bootstrap.observation_year_count),
        "years": [int(year) for year in (bootstrap.years if years is None else years)],
        "rate_policy": rate_policy_name(bootstrap.rate_policy),
        "rate_scale": float(bootstrap.rate_scale),
        "original_curve": _rainfall_metadata(bootstrap.original_curve),
    }


def _rate_source_name(token):
    """Return the ``ArrivalRateSource`` member name of a provenance token."""
    from stochastics._dotnet import ARRIVAL_RATE_SOURCE_NAMES
    return ARRIVAL_RATE_SOURCE_NAMES[token]


def _replicate_metadata(replicate):
    """Retain occurrence and finite-support semantics, including all-empty draws."""
    from stochastics.uncertainty.bootstrap import rate_policy_name
    bootstrap = replicate.bootstrap
    return {
        "method_version": bootstrap.METHOD_VERSION,
        "fingerprint": replicate.fingerprint,
        "qualification_status": bootstrap.qualification_status,
        "bootstrap": _bootstrap_metadata(bootstrap),
        "storm_count": int(replicate.storm_count),
        "exposure_sum": float(replicate.exposure_sum),
        "arrival_rate": float(replicate.arrival_rate),
        "rate_source": _rate_source_name(replicate.rate_source),
        "rate_policy": rate_policy_name(replicate.rate_policy),
        "rate_scale": float(replicate.rate_scale),
        "zero_annual_mass": float(replicate.zero_annual_mass),
        "maximum_depth": float(replicate.maximum_depth),
        "support_count": int(replicate.support_depths.size),
        "is_empty": bool(replicate.is_empty),
    }


def prepare_rainfall_bootstrap(curve, *, rate_policy):
    """Prepare exact rainfall resampling over declared complete observation years.

    Parameters
    ----------
    curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        Exact rainfall curve bound to an explicit observation history.
        The catalog record years and a common storm exposure must match the number
        of complete years up to rounding tolerance. Unequal exposures, partial years,
        and changing source, spatial support or selection threshold are refused;
        declared unobserved years are omitted.
    rate_policy : {"record_count", "scale_catalog_rate"}
        Required occurrence-rate contract. Record count permits only record-count
        provenance and recomputes storms per sampled year. Scale catalog rate
        fixes the original rate/count-rate ratio and applies it to each replicate;
        it preserves calibrated or user-specified provenance without refitting it.

    Returns
    -------
    stochastics.uncertainty.bootstrap.CompleteYearRainfallBootstrap
        The preparation reusing the curve's physical depths. Observed empty years
        are retained. Uncertainty coverage is unqualified.
    """
    if rate_policy not in ("record_count", "scale_catalog_rate"):
        raise ValueError("rate_policy must be record_count or scale_catalog_rate.")
    from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
    return CompleteYearRainfallBootstrap(curve, rate_policy)


def resample_rainfall_bootstrap(bootstrap, sampled_years):
    """Construct a rainfall replicate from an explicit complete-year draw.

    Parameters
    ----------
    bootstrap : stochastics.uncertainty.bootstrap.CompleteYearRainfallBootstrap
        Preparation returned by prepare_rainfall_bootstrap.
    sampled_years : array_like
        One-dimensional integer calendar-year labels, with exactly as many draws
        as complete observation years. Repeated labels keep every storm in the
        selected year; only declared complete years may be selected.

    Returns
    -------
    stochastics.uncertainty.bootstrap.RainfallBootstrapReplicate
        The replicate with exact finite depth support. Drawing only observed
        empty years produces zero occurrence and zero annual quantiles,
        including the zero-AEP quantile.
    """
    years = _year_labels(sampled_years)  # validate the labels before touching the preparation
    return bootstrap.resample(years)


def evaluate_rainfall_replicate(replicate, depths, *, convention="strict"):
    """Evaluate an exact rainfall replicate at a caller-supplied depth grid.

    Parameters
    ----------
    replicate : stochastics.uncertainty.bootstrap.RainfallBootstrapReplicate
        Replicate returned by resample_rainfall_bootstrap.
    depths : array_like
        One-dimensional finite nonnegative depths in the original curve's units.
    convention : str, default "strict"
        Strict > or inclusive >= exceedance. An all-empty draw has zero event
        survival and intensity; its inclusive annual exceedance at zero is one.

    Returns
    -------
    dict
        Depth, event_survival, exceedance_intensity and annual_exceedance arrays;
        sampled_years and year_multiplicities arrays; convention and metadata.
    """
    from stochastics.uncertainty.exact_curve import _rainfall_convention, _rainfall_grid
    mode = _rainfall_convention(convention)
    rows = np.ascontiguousarray(replicate.copy_depth_rows(_rainfall_grid(depths), mode)).reshape(-1, 4)
    return {
        "depth": rows[:, 0], "event_survival": rows[:, 1],
        "exceedance_intensity": rows[:, 2], "annual_exceedance": rows[:, 3],
        "sampled_years": replicate.sampled_years.astype(np.int64),
        "year_multiplicities": replicate.year_multiplicities.astype(np.int64),
        "convention": convention, "metadata": _replicate_metadata(replicate),
    }


def rainfall_replicate_quantiles(replicate, aeps):
    """Invert the replicate's full annual distribution at its exact depth atoms.

    Parameters
    ----------
    replicate : stochastics.uncertainty.bootstrap.RainfallBootstrapReplicate
        Replicate returned by resample_rainfall_bootstrap.
    aeps : array_like
        One-dimensional annual exceedance probabilities in [0, 1]. Zero gives
        the replicate's finite ceiling; an all-empty replicate always gives zero.

    Returns
    -------
    dict
        Aep and depth arrays with replicate and original observation provenance.
        The finite support ceiling does not establish climatological tail support.
    """
    from stochastics.uncertainty.exact_curve import _rainfall_grid
    grid = _rainfall_grid(aeps)
    return {"aep": grid.copy(), "depth": replicate.quantiles(grid), "metadata": _replicate_metadata(replicate)}


def run_rainfall_bootstrap(bootstrap, depths, *, n_bootstrap=1000, seed=12345,
                           convention="strict"):
    """Draw complete-year rainfall replicates and return bulk exact curves.

    Parameters
    ----------
    bootstrap : stochastics.uncertainty.bootstrap.CompleteYearRainfallBootstrap
        Preparation returned by prepare_rainfall_bootstrap.
    depths : array_like
        One-dimensional finite nonnegative depths in the original curve's units.
    n_bootstrap : int, default 1000
        Positive replicate count. Every replicate draws the complete-year count
        with replacement; smaller-sample bootstrap is a separate method.
    seed : int, default 12345
        Signed Int32 Mersenne Twister seed. Identical inputs reproduce the year draws.
    convention : str, default "strict"
        Strict > or inclusive >= exceedance, including annual zero-mass semantics.

    Returns
    -------
    dict
        Depth vector; event_survival, exceedance_intensity and annual_exceedance
        matrices shaped (replicates, depths); sampled_years and year_multiplicities
        matrices shaped (replicates, complete years); storm_count, exposure_sum,
        arrival_rate, zero_annual_mass and maximum_depth vectors; and metadata.
        Metadata retains rate policy, original rate provenance and observation,
        metric and result fingerprints. No interval or effective record length
        is estimated. Coverage remains unqualified.
    """
    count = _bootstrap_integer(n_bootstrap, "n_bootstrap", minimum=1)
    native_seed = _bootstrap_integer(seed, "seed")
    from stochastics.uncertainty.exact_curve import _rainfall_convention, _rainfall_grid
    mode = _rainfall_convention(convention)
    grid = _rainfall_grid(depths)
    result = bootstrap.run(count, native_seed, grid, mode)
    rows = result.copy_depth_rows().reshape(count, len(depths), 4)
    summary = result.copy_summary_rows().reshape(count, 5)
    metadata = {
        "method_version": bootstrap.METHOD_VERSION, "fingerprint": result.fingerprint,
        "qualification_status": bootstrap.qualification_status,
        "bootstrap": _bootstrap_metadata(bootstrap), "n_bootstrap": int(result.replicate_count),
        "seed": int(result.seed), "convention": convention,
    }
    return {
        "depth": grid.copy(),
        "event_survival": rows[:, :, 1], "exceedance_intensity": rows[:, :, 2],
        "annual_exceedance": rows[:, :, 3],
        "sampled_years": result.copy_sampled_year_rows().reshape(count, -1),
        "year_multiplicities": result.copy_year_multiplicity_rows().reshape(count, -1),
        "storm_count": summary[:, 0].astype(np.int64), "exposure_sum": summary[:, 1],
        "arrival_rate": summary[:, 2], "zero_annual_mass": summary[:, 3],
        "maximum_depth": summary[:, 4], "metadata": metadata,
    }


def _read_only_arrays(product):
    """Freeze copied arrays; metadata remains an ordinary JSON-ready dict."""
    for value in product.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return product


def _smaller_sample_metadata(sampler):
    """Return the bootstrap metadata of a smaller-sample sampler, with its sampling mode."""
    from stochastics.uncertainty.smaller_sample import SAMPLING_MODE_NAMES
    metadata = _bootstrap_metadata(sampler, years=sampler.copy_years())
    metadata["sampling"] = SAMPLING_MODE_NAMES[sampler.mode_code]
    metadata["experimental"] = bool(sampler.experimental)
    return metadata


def _smaller_replicate_metadata(replicate):
    """Return the metadata of one smaller-sample replicate."""
    from stochastics.uncertainty.bootstrap import rate_policy_name
    sampler = replicate.sampler
    return {
        "method_version": sampler.METHOD_VERSION,
        "fingerprint": replicate.fingerprint,
        "qualification_status": sampler.qualification_status,
        "experimental": bool(sampler.experimental),
        "sampler": _smaller_sample_metadata(sampler),
        "sample_year_count": int(replicate.sample_year_count),
        "storm_count": int(replicate.storm_count),
        "exposure_sum": float(replicate.exposure_sum),
        "arrival_rate": float(replicate.arrival_rate),
        "rate_source": _rate_source_name(replicate.rate_source),
        "rate_policy": rate_policy_name(replicate.rate_policy),
        "rate_scale": float(replicate.rate_scale),
        "zero_annual_mass": float(replicate.zero_annual_mass),
        "maximum_depth": float(replicate.maximum_depth),
        "support_count": int(replicate.support_depths.size),
        "is_empty": bool(replicate.is_empty),
    }


def prepare_rainfall_smaller_sample(curve, *, rate_policy, sampling, experimental=False):
    """Prepare complete-year sampling with an explicit replacement and rate policy.

    ``sampling`` is ``with_replacement`` (year bootstrap) or
    ``without_replacement`` (distinct year subsampling). The preparation
    shares ordinary bootstrap eligibility, including real observed empty years
    and omitted archive gaps. Sampling does not establish iid years or coverage.
    ``rate_policy`` is ``record_count`` or conditional ``scale_catalog_rate``.

    Parameters
    ----------
    curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        Exact rainfall curve with explicit complete-year history.
    rate_policy : str
        Record count or fixed catalog-rate scaling, declared explicitly.
    sampling : str
        With-replacement bootstrap or without-replacement year subsampling.
    experimental : bool, default False
        The opt-in to this experimental method, which fails its coverage checks: it is refused without it, and
        every product made from the preparation records ``"experimental": true`` in its metadata.

    Returns
    -------
    stochastics.uncertainty.smaller_sample.CompleteYearRainfallSmallerSample
        The preparation with complete-year and physical and rate provenance.
    """
    if rate_policy not in ("record_count", "scale_catalog_rate"):
        raise ValueError("rate_policy must be record_count or scale_catalog_rate.")
    if sampling not in ("with_replacement", "without_replacement"):
        raise ValueError("sampling must be with_replacement or without_replacement.")
    from stochastics.uncertainty.smaller_sample import CompleteYearRainfallSmallerSample
    return CompleteYearRainfallSmallerSample(curve, rate_policy, sampling, experimental=experimental)


def resample_rainfall_smaller_sample(sampler, sampled_years):
    """Construct an explicit m-year draw, preserving the exposure and rate semantics.

    Calendar-year labels must be complete observed years. A draw has 1 <= m <= n
    years; duplicates are allowed only with replacement. Every storm stays with
    its original year. Rates use m years, including selected empty years.
    The separate ordinary bootstrap continues to require exactly n draws.

    Parameters
    ----------
    sampler : stochastics.uncertainty.smaller_sample.CompleteYearRainfallSmallerSample
        Preparation from prepare_rainfall_smaller_sample.
    sampled_years : array_like
        One-dimensional Int32 calendar-year labels, with 1 <= m <= n.

    Returns
    -------
    stochastics.uncertainty.smaller_sample.RainfallSmallerSampleReplicate
        The replicate retaining exact support and the selected-year exposure.
    """
    years = _year_labels(sampled_years)  # validate the labels before touching the preparation
    return sampler.resample(years)


def evaluate_rainfall_smaller_sample(replicate, depths, *, convention="strict"):
    """Copy exact m-year rainfall curves and draw metadata as read-only arrays.

    Parameters
    ----------
    replicate : stochastics.uncertainty.smaller_sample.RainfallSmallerSampleReplicate
        The smaller-sample replicate.
    depths : array_like
        One-dimensional finite nonnegative depths in the original curve units.
    convention : str, default "strict"
        Strict > or inclusive >= exceedance, retaining annual zero mass.

    Returns
    -------
    dict
        Depth, survival, intensity, annual-AEP, year arrays and metadata.
    """
    from stochastics.uncertainty.exact_curve import _rainfall_convention, _rainfall_grid
    rows = np.ascontiguousarray(replicate.copy_depth_rows(
        _rainfall_grid(depths), _rainfall_convention(convention))).reshape(-1, 4)
    return _read_only_arrays({
        "depth": rows[:, 0], "event_survival": rows[:, 1],
        "exceedance_intensity": rows[:, 2], "annual_exceedance": rows[:, 3],
        "sampled_years": replicate.copy_sampled_years(),
        "year_multiplicities": replicate.copy_year_multiplicities(),
        "convention": convention, "metadata": _smaller_replicate_metadata(replicate),
    })


def rainfall_smaller_sample_quantiles(replicate, aeps):
    """Copy full-support quantiles without asserting a quantile root.

    Parameters
    ----------
    replicate : stochastics.uncertainty.smaller_sample.RainfallSmallerSampleReplicate
        The smaller-sample replicate.
    aeps : array_like
        One-dimensional annual exceedance probabilities in [0, 1].

    Returns
    -------
    dict
        Read-only AEP/depth arrays and replicate provenance metadata.
    """
    from stochastics.uncertainty.exact_curve import _rainfall_grid
    grid = _rainfall_grid(aeps)
    return _read_only_arrays({"aep": grid.copy(), "depth": replicate.quantiles(grid),
                              "metadata": _smaller_replicate_metadata(replicate)})


def _smaller_result_product(result):
    """Return the read-only arrays of a smaller-sample result."""
    count, m = int(result.replicate_count), int(result.sample_year_count)
    n, q = int(result.sampler.observation_year_count), int(result.depths.size)
    rows = result.copy_depth_rows().reshape(count, q, 4)
    summary = result.copy_summary_rows().reshape(count, 5)
    return _read_only_arrays({
        "depth": result.copy_depths(),
        "event_survival": rows[:, :, 1], "exceedance_intensity": rows[:, :, 2],
        "annual_exceedance": rows[:, :, 3],
        "sampled_years": result.copy_sampled_year_rows().reshape(count, m),
        "year_multiplicities": result.copy_year_multiplicity_rows().reshape(count, n),
        "storm_count": summary[:, 0].astype(np.int64), "exposure_sum": summary[:, 1],
        "arrival_rate": summary[:, 2], "zero_annual_mass": summary[:, 3],
        "maximum_depth": summary[:, 4],
        "metadata": _smaller_result_metadata(result),
        "native": result,
    })


def _smaller_result_metadata(result):
    """Return the metadata of a smaller-sample result."""
    sampler = result.sampler
    return {
        "method_version": sampler.METHOD_VERSION, "fingerprint": result.fingerprint,
        "qualification_status": sampler.qualification_status, "experimental": bool(sampler.experimental),
        "sampler": _smaller_sample_metadata(sampler),
        "sample_year_count": int(result.sample_year_count), "n_replicates": int(result.replicate_count),
        "seed": int(result.seed), "convention": "Strict" if result.convention == "strict" else "Inclusive",
    }


def run_rainfall_smaller_sample(sampler, depths, *, sample_year_count, n_replicates=1000,
                                 seed=12345, convention="strict"):
    """Run year bootstrap or subsampling and bulk-copy exact curves and diagnostics.

    Curves have shape (B, Q), labels (B, m), multiplicities (B, n), and summaries
    (B,). ``native`` retains the result for normalized-root construction. Arrays
    are read-only copies. No ERL or coverage qualification is computed.

    Parameters
    ----------
    sampler : stochastics.uncertainty.smaller_sample.CompleteYearRainfallSmallerSample
        The complete-year smaller-sample preparation.
    depths : array_like
        One-dimensional finite nonnegative physical reporting thresholds.
    sample_year_count : int
        Selected complete-year count m, with 1 <= m <= n.
    n_replicates : int, default 1000
        Positive replicate count B, including empty/failed states.
    seed : int, default 12345
        Signed Int32 year-selection seed.
    convention : str, default "strict"
        Strict > or inclusive >= threshold exceedance.

    Returns
    -------
    dict
        Read-only curve/draw/summary arrays, metadata and the result handle (``native``).
    """
    m = _bootstrap_integer(sample_year_count, "sample_year_count", minimum=1)
    count = _bootstrap_integer(n_replicates, "n_replicates", minimum=1)
    native_seed = _bootstrap_integer(seed, "seed")
    from stochastics.uncertainty.exact_curve import _rainfall_convention, _rainfall_grid
    return _smaller_result_product(sampler.run(m, count, native_seed, _rainfall_grid(depths),
                                               _rainfall_convention(convention)))


def make_rainfall_root_assumptions(*, independent_stationary_complete_years,
                                 positive_finite_year_variance, fixed_rate_factor, evidence,
                                 missingness_ignorable=False, year_boundary_independence=False,
                                 smooth_interior_slope_magnitude=float("nan"),
                                 smooth_interior_evidence=""):
    """Declare evidence for a root; the classes validate rather than infer conditions.

    Fixed-depth intensity/annual-AEP roots use the complete-year mean CLT.
    Depth/log-depth roots additionally require a declared smooth interior target
    and slope. Finite empirical atoms do not establish this condition. Gap and
    year-boundary assumptions are explicit. Calibrated rate factors are fixed
    conditionally, with fitting uncertainty outside this construction.

    Parameters
    ----------
    independent_stationary_complete_years : bool
        Explicit declaration of an iid stationary observation-year law.
    positive_finite_year_variance : bool
        Explicit declaration of finite positive limiting contribution variance.
    fixed_rate_factor : bool
        Explicit declaration that rate factor k is fixed conditionally.
    evidence : str
        Nonempty scientific rationale identifying the target and observation law.
    missingness_ignorable : bool, default False
        Required assurance for excluding declared observation gaps.
    year_boundary_independence : bool, default False
        Required assurance for year blocks with crossing-year retained events.
    smooth_interior_slope_magnitude : float, default NaN
        Positive finite magnitude of a declared negative intensity slope.
    smooth_interior_evidence : str, default ""
        Evidence for the smooth positive unique interior quantile limiting law.

    Returns
    -------
    stochastics.uncertainty.smaller_sample.RainfallRootAssumptions
        The immutable assumptions and their evidence fingerprint.
    """
    flags = (independent_stationary_complete_years, positive_finite_year_variance,
             fixed_rate_factor, missingness_ignorable, year_boundary_independence)
    if any(not isinstance(value, (bool, np.bool_)) for value in flags):
        raise ValueError("Root assumption flags must be explicit booleans.")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("evidence must be a nonempty string identifying the target and observation law.")
    if not isinstance(smooth_interior_evidence, str):
        raise ValueError("smooth_interior_evidence must be a string.")
    from stochastics.uncertainty.smaller_sample import RainfallRootAssumptions
    return RainfallRootAssumptions(*(bool(value) for value in flags[:3]), evidence,
                                   bool(missingness_ignorable), bool(year_boundary_independence),
                                   float(smooth_interior_slope_magnitude), str(smooth_interior_evidence))


def rainfall_normalized_roots(result, *, statistic, ordinate, assumptions, alpha=.05):
    """Export sqrt(m) centered roots and their reversed-endpoint interval.

    ``statistic`` is intensity/annual_aep at a fixed depth or depth/log_depth at
    a fixed AEP. ``result`` accepts the bulk product or its result handle.
    Every estimate/root and failure status is retained. Unavailable roots have
    NaN limits; no failed draws are dropped, limits clamped, or zeros floored.
    These conditional candidates remain unqualified for coverage.

    Parameters
    ----------
    result : dict or stochastics.uncertainty.smaller_sample.RainfallSmallerSampleResult
        Smaller-sample bulk product or its result handle.
    statistic : str
        Intensity/annual_aep at depth, or depth/log_depth at annual AEP.
    ordinate : float
        Fixed nonnegative depth or fixed annual AEP in [0, 1].
    assumptions : stochastics.uncertainty.smaller_sample.RainfallRootAssumptions
        Declarations from make_rainfall_root_assumptions.
    alpha : float, default .05
        Two-sided noncoverage probability strictly between zero and one.

    Returns
    -------
    dict
        Read-only raw/transformed estimates, roots, interval, per-draw statuses,
        reasons and provenance metadata and the roots handle (``native``).
    """
    _rainfall_root_statistic(statistic)
    from stochastics.uncertainty.smaller_sample import RainfallNormalizedRoots
    native_result = result["native"] if isinstance(result, dict) else result
    roots = RainfallNormalizedRoots.create(native_result, statistic, float(ordinate), assumptions)
    return _normalized_roots_product(roots, alpha)


def _rainfall_root_statistic(statistic):
    """Return ``statistic`` after checking it names a supported root statistic."""
    if statistic not in ("intensity", "annual_aep", "depth", "log_depth"):
        raise ValueError("statistic must be intensity, annual_aep, depth or log_depth.")
    return statistic


def _normalized_roots_product(roots, alpha):
    """Return the read-only arrays of normalized roots and their interval at ``alpha``."""
    assumptions = roots.assumptions
    return _read_only_arrays({
        "estimate": roots.copy_estimates(),
        "raw_estimate": roots.copy_raw_estimates(),
        "root": roots.copy_roots(),
        "interval": roots.invert(float(alpha)),
        "replicate_status": np.array([str(status) for status in roots.replicate_statuses]),
        "metadata": {"method_version": roots.METHOD_VERSION,
                     "fingerprint": roots.fingerprint, "statistic": roots.statistic_name,
                     "ordinate": float(roots.ordinate),
                     "full_estimate": (float(roots.full_estimate) if np.isfinite(float(roots.full_estimate)) else None),
                     "raw_full_estimate": (float(roots.raw_full_estimate) if np.isfinite(float(roots.raw_full_estimate)) else None),
                     "is_available": bool(roots.is_available), "status": roots.status,
                     "interval_status": roots.interval_status(float(alpha)),
                     "qualification_status": roots.qualification_status,
                     "experimental": bool(roots.result.sampler.experimental),
                     "assumptions": {
                         "fingerprint": assumptions.fingerprint, "evidence": assumptions.evidence,
                         "independent_stationary_complete_years": bool(assumptions.independent_stationary_complete_years),
                         "positive_finite_year_variance": bool(assumptions.positive_finite_year_variance),
                         "fixed_rate_factor": bool(assumptions.fixed_rate_factor),
                         "missingness_ignorable": bool(assumptions.missingness_ignorable),
                         "year_boundary_independence": bool(assumptions.year_boundary_independence),
                         "smooth_interior_slope_magnitude": (float(assumptions.smooth_interior_slope_magnitude)
                                                              if np.isfinite(float(assumptions.smooth_interior_slope_magnitude)) else None),
                         "smooth_interior_evidence": assumptions.smooth_interior_evidence,
                     },
                     "result": _smaller_result_metadata(roots.result), "alpha": float(alpha)},
        "native": roots,
    })


def rainfall_sample_size_candidates(observation_year_count, *, rule="fixed"):
    """Copy the m sizes for fixed gamma {.5,.7,.9} or geometric .75 candidates.

    Fixed sizes use floor(n**gamma) in gamma order with duplicates removed.
    Geometric sizes use ceil(.75**j*n) from n through one, descending and
    deduplicated. n counts complete observed years, including real empty years.

    Parameters
    ----------
    observation_year_count : int
        Positive complete observed-year count n.
    rule : str, default "fixed"
        Fixed-power or geometric candidate rule.

    Returns
    -------
    numpy.ndarray
        Read-only integer sample sizes with duplicates removed.
    """
    n = _bootstrap_integer(observation_year_count, "observation_year_count", minimum=1)
    if rule not in ("fixed", "geometric"):
        raise ValueError("rule must be fixed or geometric.")
    from stochastics.uncertainty.smaller_sample import fixed_candidates, geometric_candidates
    array = fixed_candidates(n) if rule == "fixed" else geometric_candidates(n)
    array.setflags(write=False)
    return array


def select_rainfall_sample_size(sampler, *, statistic, ordinate, assumptions,
                              n_replicates=1000, seed=12345, alpha=.05):
    """Select on adjacent normalized-root KS distances, retaining every candidate.

    The .75 geometric grid is deduplicated. The largest exact minimizer is
    selected. Unsupported candidates and adjacent comparisons retain failure
    status and NaNs. ``candidates`` includes roots, intervals and every draw
    product. With-replacement use is conditional Bickel-Sakov; the subset
    comparison remains a separately labeled heuristic. Selection supplies no
    ERL and must be repeated inside each outer validation world.

    Parameters
    ----------
    sampler : stochastics.uncertainty.smaller_sample.CompleteYearRainfallSmallerSample
        Complete-year preparation with its declared sampling mode.
    statistic : str
        Intensity/annual_aep at depth, or depth/log_depth at annual AEP.
    ordinate : float
        Fixed physical depth or fixed annual exceedance probability.
    assumptions : stochastics.uncertainty.smaller_sample.RainfallRootAssumptions
        Declared limiting-law conditions and evidence.
    n_replicates : int, default 1000
        Positive draw count retained separately at every candidate size.
    seed : int, default 12345
        Signed Int32 seed for the selection experiment.
    alpha : float, default .05
        Noncoverage probability used to export each candidate's raw interval.

    Returns
    -------
    dict
        Every candidate/draw product, read-only adjacent KS/status and tied-size
        arrays, selection scope/provenance metadata and the selection handle (``native``).
    """
    count = _bootstrap_integer(n_replicates, "n_replicates", minimum=1)
    native_seed = _bootstrap_integer(seed, "seed")
    _rainfall_root_statistic(statistic)
    from stochastics.uncertainty.smaller_sample import select
    selection = select(sampler, count, native_seed, statistic, float(ordinate), assumptions)
    adjacent = selection.copy_adjacent_rows().reshape(-1, 3)
    candidates = []
    for roots in selection.candidates:
        candidate = _normalized_roots_product(roots, alpha)
        candidate["draws"] = _smaller_result_product(roots.result)
        candidates.append(candidate)
    return _read_only_arrays({
        "candidates": candidates,
        "adjacent_larger_m": adjacent[:, 0].astype(np.int64),
        "adjacent_smaller_m": adjacent[:, 1].astype(np.int64),
        "adjacent_ks": adjacent[:, 2],
        "adjacent_status": np.array([str(status) for status in selection.adjacent_statuses]),
        "minimizing_sample_year_counts": np.fromiter(selection.minimizing_sample_year_counts, dtype=np.int64),
        "metadata": {"fingerprint": selection.fingerprint,
                     "selected_sample_year_count": int(selection.selected_sample_year_count),
                     "selection_scope": selection.selection_scope,
                     "qualification_status": selection.qualification_status,
                     "experimental": bool(sampler.experimental),
                     "sampler": _smaller_sample_metadata(sampler), "seed": native_seed,
                     "n_replicates": count, "alpha": float(alpha)},
        "native": selection,
    })


def make_rainfall_parent_assumptions(*, complete_above_threshold_observation,
                                   independent_stationary_years, poisson_gpd_observation_law,
                                   evidence, missingness_ignorable=False,
                                   year_boundary_independence=False,
                                   overlapping_storm_windows_justified=False,
                                   support_justification=""):
    """Declare original-storm observation-law evidence for fixed-threshold refits.

    Parameters
    ----------
    complete_above_threshold_observation : bool
        Explicit completeness declaration for original storms above the threshold.
    independent_stationary_years : bool
        Explicit declaration of independent stationary complete observed years.
    poisson_gpd_observation_law : bool
        Explicit declaration of a Poisson count and GPD excess observation law.
    evidence : str
        Nonempty rationale identifying the observation regime and limiting target.
    missingness_ignorable : bool, default False
        Explicit support for excluding declared gaps without changing the target.
    year_boundary_independence : bool, default False
        Explicit support for independent blocks despite crossing-year storms.
    overlapping_storm_windows_justified : bool, default False
        Explicit support for treating overlapping windows as storm observations.
    support_justification : str, default ""
        Evidence for the declared missingness, boundary or overlapping treatment.

    Returns
    -------
    stochastics.uncertainty.fitted_parent.RainfallParentObservationAssumptions
        Immutable evidence declarations, conditional and unqualified.
    """
    flags = (complete_above_threshold_observation, independent_stationary_years,
             poisson_gpd_observation_law, missingness_ignorable,
             year_boundary_independence, overlapping_storm_windows_justified)
    if any(not isinstance(value, (bool, np.bool_)) for value in flags):
        raise ValueError("Parent observation-law flags must be explicit booleans.")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("evidence must be a nonempty observation-law rationale.")
    if not isinstance(support_justification, str):
        raise ValueError("support_justification must be a string.")
    from stochastics.uncertainty.fitted_parent import RainfallParentObservationAssumptions
    return RainfallParentObservationAssumptions(
        *(bool(value) for value in flags[:3]), evidence,
        *(bool(value) for value in flags[3:]), support_justification)


def prepare_rainfall_fitted_parent(catalog, history, storm_magnitudes, *, threshold,
                                 source_identity, magnitude_definition, depth_units,
                                 hit_probability, assumptions, experimental=False):
    """Prepare fixed-threshold original-storm Poisson–GPD parent refitting.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The original-storm catalog, whose scalar order and dates are retained.
    history : stochastics.catalog.observation.CatalogObservationHistory
        Explicit original complete-year history, including observed empty years.
    storm_magnitudes : array_like
        One finite nonnegative original observed scalar per catalog storm.
    threshold : float
        Fixed strict-exceedance threshold in the declared scalar depth units.
    source_identity : str
        Scientific source identity of the original scalar observations.
    magnitude_definition : str
        Scientific depth/duration/support definition of the observed scalars.
    depth_units : str
        Units of original rainfall magnitudes and the threshold.
    hit_probability : float
        Explicit fixed basin thinning probability, applied once to the count rate.
        Use one for already observed fixed-basin depths; values below one need
        separately justified independent thinning of original domain scalar marks.
    assumptions : stochastics.uncertainty.fitted_parent.RainfallParentObservationAssumptions
        Observation-law declarations and supporting evidence.
    experimental : bool, default False
        The opt-in to this experimental method, which fails its coverage checks: it is refused without it, and
        every product made from the preparation records ``"experimental": true`` in its metadata.

    Returns
    -------
    stochastics.uncertainty.fitted_parent.FixedThresholdRainfallParent
        The fixed-threshold source fit and coupled complete-year preparation.
        Original values at/below threshold remain in its audit. No threshold
        reselection, hit-probability refit or ERL estimation is performed.
    """
    from stochastics.uncertainty.fitted_parent import FixedThresholdRainfallParent
    return FixedThresholdRainfallParent(catalog, history, _doubles(storm_magnitudes), float(threshold),
                                        source_identity, magnitude_definition, depth_units,
                                        float(hit_probability), assumptions, experimental=experimental)


def _finite_json_scalar(value):
    """Return ``value`` as a float, or None when it is not finite (JSON has no NaN)."""
    value = float(value)
    return value if np.isfinite(value) else None


def _fitted_parent_metadata(parent):
    """Return the metadata of a fitted rainfall parent."""
    from stochastics.catalog.observation import observation_history_metadata
    assumptions = parent.assumptions
    return {
        "method_version": parent.METHOD_VERSION, "fingerprint": parent.fingerprint,
        "qualification_status": parent.qualification_status,
        "experimental": bool(parent.experimental),
        "threshold_policy": "fixed", "threshold": float(parent.threshold),
        "hit_probability": float(parent.hit_probability),
        "source_identity": parent.source_identity,
        "magnitude_definition": parent.magnitude_definition, "depth_units": parent.depth_units,
        "observation_year_count": int(parent.observation_year_count), "storm_count": int(parent.storm_count),
        "catalog_fingerprint": parent.catalog.content_fingerprint,
        "observation_history": observation_history_metadata(parent.history),
        "shape_convention": "hydrologic-xi;Numerics-kappa=-xi",
        "assumptions": {
            "fingerprint": assumptions.fingerprint, "evidence": assumptions.evidence,
            "complete_above_threshold_observation": bool(assumptions.complete_above_threshold_observation),
            "independent_stationary_years": bool(assumptions.independent_stationary_years),
            "poisson_gpd_observation_law": bool(assumptions.poisson_gpd_observation_law),
            "missingness_ignorable": bool(assumptions.missingness_ignorable),
            "year_boundary_independence": bool(assumptions.year_boundary_independence),
            "overlapping_storm_windows_justified": bool(assumptions.overlapping_storm_windows_justified),
            "support_justification": assumptions.support_justification,
        },
    }


def rainfall_fitted_parent_observations(parent):
    """Copy the original-storm scalar audit and complete observation-year universe.

    Parameters
    ----------
    parent : stochastics.uncertainty.fitted_parent.FixedThresholdRainfallParent
        Fixed-threshold fitted-parent preparation.

    Returns
    -------
    dict
        Read-only original storm index, start year, magnitude, strict-selection
        flag and complete-year arrays plus preparation metadata. Placements and
        synthetic events are not converted into observational units.
    """
    rows = parent.copy_original_storm_rows().reshape(-1, 4)
    return _read_only_arrays({
        "storm_index": rows[:, 0].astype(np.int64), "storm_year": rows[:, 1].astype(np.int64),
        "magnitude": rows[:, 2], "selected": rows[:, 3].astype(bool),
        "years": parent.copy_years(), "metadata": _fitted_parent_metadata(parent),
    })


def resample_rainfall_fitted_parent(parent, sampled_years):
    """Refit original storm magnitudes and occurrence from one explicit n-year draw.

    Parameters
    ----------
    parent : stochastics.uncertainty.fitted_parent.FixedThresholdRainfallParent
        Fixed-threshold complete-year preparation.
    sampled_years : array_like
        Exactly n complete original-year labels with replacement. Empty observed
        years remain exposure units; missing years are unavailable labels.

    Returns
    -------
    stochastics.uncertainty.fitted_parent.RainfallParentRefit
        Refit with coupled count/rate/parameters, raw values and failures.
    """
    years = _year_labels(sampled_years)  # validate the labels before touching the preparation
    return parent.resample(years)


def _parent_refit_metadata(refit):
    """Return the metadata of a parent refit."""
    return {
        "fingerprint": refit.fingerprint, "qualification_status": refit.qualification_status,
        "experimental": bool(refit.parent.experimental),
        "parent": _fitted_parent_metadata(refit.parent),
        "observation_year_count": int(refit.observation_year_count),
        "storm_count": int(refit.storm_count) if int(refit.storm_count) >= 0 else None,
        "domain_arrival_rate": _finite_json_scalar(refit.domain_arrival_rate),
        "effective_arrival_rate": _finite_json_scalar(refit.effective_arrival_rate), "threshold": float(refit.threshold),
        "scale": _finite_json_scalar(refit.scale), "shape": _finite_json_scalar(refit.shape),
        "upper_endpoint": _finite_json_scalar(refit.upper_endpoint),
        "has_valid_parameters": bool(refit.has_valid_parameters), "is_available": bool(refit.is_available),
        "has_original_pattern_identity": bool(refit.has_original_pattern_identity),
        "status": refit.status, "warnings": [str(warning) for warning in refit.warnings],
    }


def evaluate_rainfall_parent_refit(refit, depths, *, aeps=()):
    """Copy usable and raw diagnostic parent laws with coupled refit provenance.

    Parameters
    ----------
    refit : stochastics.uncertainty.fitted_parent.RainfallParentRefit
        Source fit or explicit coupled-year refit, including unavailable fits.
    depths : array_like
        One-dimensional finite depths, with negative values permitted for CDF reads.
    aeps : array_like, optional
        One-dimensional annual exceedance probabilities for exact parent quantiles.

    Returns
    -------
    dict
        Read-only depth/AEP arrays, usable and raw annual CDF/quantile arrays,
        selected original magnitudes, sampled-year/multiplicity arrays, tail GEV
        parameters and JSON-compatible metadata. Unavailable usable laws are NaN;
        raw laws preserve supported diagnostics without making them available.
    """
    grid, probabilities = _doubles(depths), _doubles(aeps)
    return _read_only_arrays({
        "depth": grid.copy(), "aep": probabilities.copy(),
        "annual_cdf": refit.copy_annual_cdfs(grid, False),
        "raw_annual_cdf": refit.copy_annual_cdfs(grid, True),
        "annual_quantile": refit.copy_annual_quantiles(probabilities, False),
        "raw_annual_quantile": refit.copy_annual_quantiles(probabilities, True),
        "sampled_years": refit.copy_sampled_years(),
        "year_multiplicities": refit.copy_year_multiplicities(),
        "storm_multiplicities": (refit.copy_original_storm_multiplicities()
                                 if refit.has_original_pattern_identity else np.empty(0, dtype=np.int32)),
        "magnitudes": refit.copy_magnitudes(),
        "fit_parameters": refit.copy_fit_row(),
        "gev_parameters": refit.copy_gev_parameters(),
        "metadata": _parent_refit_metadata(refit),
    })


def bind_rainfall_parent_patterns(refit, depth_table, *, critical_duration_hours, depth_units,
                                 basin_magnitude_evidence, band_probability_ends,
                                 proposal_probabilities=None, minimum_pattern_depth=0.):
    """Bind an eligible fitted basin parent to its same-record original patterns.

    Parameters
    ----------
    refit : stochastics.uncertainty.fitted_parent.RainfallParentRefit
        Source fit or coupled year refit with original storm identities.
        Parametric worlds and failed fits cannot supply original patterns.
    depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
        Existing TranspositionDepthTable from the exact source catalog.
        Its physical depths and geometry are reused unchanged.
    critical_duration_hours : float
        Explicit basin-magnitude duration, matching the prepared table exactly.
    depth_units : str
        Explicit units matching the fitted scalar data.
    basin_magnitude_evidence : str
        Evidence that the original scalar marks represent the same basin and
        duration. Nonunit domain hit thinning requires another mapping and fails.
    band_probability_ends : array_like
        Increasing event-sampler alignment-band ends terminating at one.
    proposal_probabilities : array_like or None, default None
        Optional positive proposal probabilities for the alignment bands.
    minimum_pattern_depth : float, default 0
        Strict minimum pattern depth, with no change to the fitted rate.

    Returns
    -------
    dict
        The event sampler (``native``, a ``stochastics.sampling.events.SstEventSampler``),
        read-only original-storm multiplicities and metadata linking the refit, source
        table, evidence and binding fingerprints. The sampler uses exactly the eligible
        original-year multiset and its N/n.

    Notes
    -----
    Binding requires record-count occurrence and hit probability one. Original
    scalars at or below the fitted threshold have zero pattern multiplicity.
    No calibrated-rate uncertainty or domain-to-basin transformation is inferred.
    """
    sampler = refit.bind_same_record_patterns(
        depth_table, float(critical_duration_hours), depth_units, basin_magnitude_evidence,
        _doubles(band_probability_ends),
        None if proposal_probabilities is None else _doubles(proposal_probabilities),
        float(minimum_pattern_depth))
    return _read_only_arrays({
        "native": sampler, "storm_multiplicities": refit.copy_original_storm_multiplicities(),
        "metadata": {"fingerprint": refit.pattern_binding_fingerprint(sampler, basin_magnitude_evidence),
                     "sampler_fingerprint": sampler.context_fingerprint,
                     "qualification_status": refit.qualification_status,
                     "experimental": bool(refit.parent.experimental),
                     "refit": _parent_refit_metadata(refit), "arrival_rate": float(sampler.arrival_rate),
                     "critical_duration_hours": float(critical_duration_hours), "depth_units": depth_units,
                     "basin_magnitude_evidence": basin_magnitude_evidence},
    })


def run_rainfall_fitted_parent(parent, depths, *, aeps=(), method="coupled_year",
                               n_replicates=1000, seed=12345, alpha=.05):
    """Run same-record parent refits and preserve every conditional fit row.

    Parameters
    ----------
    parent : stochastics.uncertainty.fitted_parent.FixedThresholdRainfallParent
        Fixed-threshold original-storm parent preparation.
    depths : array_like
        One-dimensional finite physical depths for conditional annual CDF reads.
    aeps : array_like, optional
        Annual exceedance probabilities for parent quantiles and percentile limits.
    method : str, default "coupled_year"
        Coupled complete-year bootstrap or same-exposure parametric bootstrap.
    n_replicates : int, default 1000
        Positive retained refit count B; failed rows are never removed or redrawn.
    seed : int, default 12345
        Signed Int32 seed for the declared observation resampling experiment.
    alpha : float, default .05
        Two-sided noncoverage probability for raw annual-quantile percentile limits.

    Returns
    -------
    dict
        Read-only B-row counts/rates/parameters, fit availability/status, raw law
        matrices, complete-year draws, all-row mean annual CDF and quantile limits,
        explicit aggregation statuses, metadata and the result (``native``). No
        successful row filtering, quantile averaging, ERL or coverage qualification occurs.
    """
    if method not in ("coupled_year", "parametric"):
        raise ValueError("method must be coupled_year or parametric.")
    count = _bootstrap_integer(n_replicates, "n_replicates", minimum=1)
    native_seed = _bootstrap_integer(seed, "seed")
    grid, probabilities = _doubles(depths), _doubles(aeps)
    result = (parent.run_coupled(count, native_seed) if method == "coupled_year"
              else parent.run_parametric(count, native_seed))
    rows = result.copy_fit_rows().reshape(count, 8)
    n = int(parent.observation_year_count) if method == "coupled_year" else 0
    return _read_only_arrays({
        "depth": grid.copy(), "aep": probabilities.copy(),
        "fit_parameters": rows,
        "storm_count": rows[:, 0], "observation_year_count": rows[:, 1],
        "domain_arrival_rate": rows[:, 2], "effective_arrival_rate": rows[:, 3],
        "threshold": rows[:, 4], "scale": rows[:, 5], "shape": rows[:, 6], "upper_endpoint": rows[:, 7],
        "fit_available": result.copy_fit_availability().astype(bool),
        "fit_status": np.array([str(refit.status) for refit in result.refits]),
        "sampled_years": result.copy_sampled_year_rows().reshape(count, n),
        "year_multiplicities": result.copy_year_multiplicity_rows().reshape(count, n),
        "storm_multiplicities": (result.copy_original_storm_multiplicity_rows()
                                 .reshape(count, len(parent.catalog.storms))
                                 if method == "coupled_year" else np.empty((count, 0), dtype=np.int32)),
        "raw_annual_cdf": result.copy_annual_cdf_rows(grid).reshape(count, len(grid)),
        "raw_annual_quantile": result.copy_annual_quantile_rows(probabilities).reshape(count, len(probabilities)),
        "mean_annual_cdf": result.mean_annual_cdf(grid),
        "annual_quantile_interval": result.annual_quantile_intervals(probabilities, float(alpha)).reshape(len(probabilities), 2),
        "annual_quantile_interval_status": np.array([str(status) for status in result.annual_quantile_interval_statuses(probabilities, float(alpha))]),
        "metadata": {
            "method_version": parent.METHOD_VERSION, "fingerprint": result.fingerprint,
            "qualification_status": result.qualification_status, "experimental": bool(parent.experimental),
            "parent": _fitted_parent_metadata(parent),
            "method": result.method, "n_replicates": int(result.replicate_count), "seed": int(result.seed),
            "alpha": float(alpha), "is_available": bool(result.is_available), "status": result.status,
            "mean_annual_cdf_status": result.mean_annual_cdf_status(grid),
            "fit_warnings": [[str(warning) for warning in refit.warnings] for refit in result.refits],
        }, "native": result,
    })


def _jackknife_metadata(jackknife):
    """Reuse the complete-year metadata schema with the original labels."""
    metadata = _bootstrap_metadata(jackknife, years=jackknife.copy_years())
    metadata["experimental"] = bool(jackknife.experimental)
    return metadata


def _deletion_metadata(deletion):
    """Preserve the retained-year denominator, rate source and finite support."""
    from stochastics.uncertainty.bootstrap import rate_policy_name
    jackknife = deletion.jackknife
    return {
        "method_version": jackknife.METHOD_VERSION,
        "fingerprint": deletion.fingerprint,
        "qualification_status": jackknife.qualification_status,
        "experimental": bool(jackknife.experimental),
        "jackknife": _jackknife_metadata(jackknife),
        "start_index": int(deletion.start_index),
        "delete_count": int(deletion.delete_count),
        "retained_year_count": int(deletion.retained_year_count),
        "storm_count": int(deletion.storm_count),
        "exposure_sum": float(deletion.exposure_sum),
        "arrival_rate": float(deletion.arrival_rate),
        "rate_source": _rate_source_name(deletion.rate_source),
        "rate_policy": rate_policy_name(deletion.rate_policy),
        "rate_scale": float(deletion.rate_scale),
        "zero_annual_mass": float(deletion.zero_annual_mass),
        "maximum_depth": float(deletion.maximum_depth),
        "support_count": int(deletion.support_depths.size),
        "is_empty": bool(deletion.is_empty),
    }


def _jackknife_status_names(codes):
    """Name the status codes with the ``RainfallJackknifeStatus`` members."""
    from stochastics.uncertainty.jackknife import JACKKNIFE_STATUS_NAMES
    return np.asarray([JACKKNIFE_STATUS_NAMES[int(code)] for code in codes], dtype=str)


def prepare_rainfall_jackknife(curve, *, rate_policy, experimental=False):
    """Prepare circular rainfall deletions over complete original observation years.

    Parameters
    ----------
    curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        Exact rainfall curve with explicit complete-year history. As for
        prepare_rainfall_bootstrap, record years and common storm exposure must
        match the complete-year count; partial years, unequal exposures and
        changing observation regimes are refused. Empty complete years remain
        in the universe and declared unobserved gaps are omitted.
    rate_policy : {"record_count", "scale_catalog_rate"}
        Required occurrence contract. Record count computes retained storms per
        retained year. Scale catalog rate fixes the original rate/count-rate
        ratio and preserves the original rate source without refitting it.
    experimental : bool, default False
        The opt-in to this experimental method, which fails its coverage checks: it is refused without it, and
        every product made from the preparation records ``"experimental": true`` in its metadata.

    Returns
    -------
    stochastics.uncertainty.jackknife.CircularYearRainfallJackknife
        The preparation reusing prepared physical depths. Circular adjacency follows
        the chronological complete-year positions, possibly across missing calendar
        years. Coverage remains unqualified.
    """
    if rate_policy not in ("record_count", "scale_catalog_rate"):
        raise ValueError("rate_policy must be record_count or scale_catalog_rate.")
    from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife
    return CircularYearRainfallJackknife(curve, rate_policy, experimental=experimental)


def delete_rainfall_years(jackknife, *, start_index, delete_count=5):
    """Remove one circular block of complete years and retain its exact rainfall law.

    Parameters
    ----------
    jackknife : stochastics.uncertainty.jackknife.CircularYearRainfallJackknife
        Preparation returned by prepare_rainfall_jackknife.
    start_index : int
        Zero-based position in the chronological complete-year universe. The
        deleted block wraps at its end; gaps are never selected as zero years.
    delete_count : int, default 5
        Number of positions to delete, one of 1, 3, 5 or 7. The complete-year
        count n must exceed this number. Delete-one is for influence inspection.

    Returns
    -------
    stochastics.uncertainty.jackknife.RainfallJackknifeDeletion
        The deletion with original deleted/retained labels, exposure denominator
        n-d, fixed rate factor and exact selected support. An all-empty retained
        catalog is a valid zero-occurrence curve.
    """
    start = _bootstrap_integer(start_index, "start_index", minimum=0)
    count = _bootstrap_integer(delete_count, "delete_count", minimum=1)
    return jackknife.delete(start, count)


def evaluate_rainfall_deletion(deletion, depths, *, convention="strict"):
    """Evaluate a circular deletion's exact rainfall curve in bulk.

    Parameters
    ----------
    deletion : stochastics.uncertainty.jackknife.RainfallJackknifeDeletion
        Deletion returned by delete_rainfall_years.
    depths : array_like
        One-dimensional finite nonnegative thresholds in the original depth units.
    convention : str, default "strict"
        Strict > or inclusive >= exceedance. Inclusive annual exceedance at zero
        is one, including a deletion retaining no storms or only dry storms.

    Returns
    -------
    dict
        Depth, event_survival, exceedance_intensity and annual_exceedance arrays;
        deleted_years in circular order, retained_years in original chronological
        order and year_multiplicities aligned to the original year universe in the jackknife metadata;
        convention and metadata. Metadata distinguishes empty occurrence from a
        positive-rate dry catalog and preserves each deletion's support ceiling.
    """
    from stochastics.uncertainty.exact_curve import _rainfall_convention, _rainfall_grid
    mode = _rainfall_convention(convention)
    rows = np.ascontiguousarray(deletion.copy_depth_rows(_rainfall_grid(depths), mode)).reshape(-1, 4)
    return {
        "depth": rows[:, 0], "event_survival": rows[:, 1],
        "exceedance_intensity": rows[:, 2], "annual_exceedance": rows[:, 3],
        "deleted_years": deletion.copy_deleted_years(),
        "retained_years": deletion.copy_retained_years(),
        "year_multiplicities": deletion.copy_year_multiplicities(),
        "convention": convention, "metadata": _deletion_metadata(deletion),
    }


def rainfall_deletion_quantiles(deletion, aeps):
    """Invert a circular deletion's full annual distribution at exact depth atoms.

    Parameters
    ----------
    deletion : stochastics.uncertainty.jackknife.RainfallJackknifeDeletion
        Deletion returned by delete_rainfall_years.
    aeps : array_like
        One-dimensional annual exceedance probabilities in [0, 1]. Queries need
        not be ordered. Zero gives the deletion's own finite support ceiling;
        every quantile is zero when the deletion retains no storms.

    Returns
    -------
    dict
        Aep and depth arrays with complete observation, deletion, rate and support
        provenance. This exact inversion does not interpolate across depth atoms
        or imply climatological support beyond the retained catalog.
    """
    from stochastics.uncertainty.exact_curve import _rainfall_grid
    grid = _rainfall_grid(aeps)
    return {"aep": grid.copy(), "depth": deletion.quantiles(grid), "metadata": _deletion_metadata(deletion)}


def run_rainfall_jackknife(jackknife, aeps, *, delete_count=5, confidence_level=.95):
    """Return circular deletion quantiles and raw/enforced log intervals.

    Parameters
    ----------
    jackknife : stochastics.uncertainty.jackknife.CircularYearRainfallJackknife
        Preparation returned by prepare_rainfall_jackknife.
    aeps : array_like
        Nonempty one-dimensional finite grid in [0, 1], strictly decreasing from
        common to rare. This grid defines monotonic enforcement and the result
        fingerprint; exact quantiles always use the full prepared support.
    delete_count : int, default 5
        Circular deletion size, one of 3, 5 or 7. Five is the frozen reference;
        three and seven are declared sensitivity choices. Delete-one cannot
        produce intervals. If n <= d the result reports ShortRecord.
    confidence_level : float, default 0.95
        Finite two-sided confidence level strictly between zero and one.

    Returns
    -------
    dict
        Aep and full_estimate vectors; deletion_quantiles shaped (deletions, Q);
        deleted_years and retained_years label matrices; retained_year_count,
        storm_count, exposure_sum, arrival_rate, zero_annual_mass and maximum_depth
        vectors; mean_deletion_log, se_log_raw, se_log, lower_raw, upper_raw, lower,
        upper, status_code and status vectors; and metadata with the full-catalog
        ceiling, confidence, grid identity, observation history and fixed rate
        provenance. Unavailable estimates stay NaN without flooring or dropping
        states. Short records have zero deletion rows. Enforcement applies
        SE monotonicity, limit monotonicity and the finite ceiling in that order;
        nonfinite raw limits remain inspectable. Coverage remains unqualified.
    """
    count = _bootstrap_integer(delete_count, "delete_count", minimum=1)
    from stochastics.uncertainty.exact_curve import _rainfall_grid
    grid = _rainfall_grid(aeps)
    result = jackknife.run(grid, count, float(confidence_level))
    deletion_count = int(result.deletion_count)
    ordinate_count = int(grid.size)
    retained_count = max(int(jackknife.observation_year_count) - count, 0)
    intervals = result.intervals.copy_rows().reshape(ordinate_count, 10)
    summary = result.copy_deletion_summary_rows().reshape(deletion_count, 6)
    status_codes = intervals[:, 9].astype(np.int32)
    return {
        "aep": intervals[:, 0], "full_estimate": intervals[:, 1],
        "mean_deletion_log": intervals[:, 2], "se_log_raw": intervals[:, 3],
        "se_log": intervals[:, 4], "lower_raw": intervals[:, 5],
        "upper_raw": intervals[:, 6], "lower": intervals[:, 7], "upper": intervals[:, 8],
        "status_code": status_codes, "status": _jackknife_status_names(status_codes),
        "deleted_years": result.copy_deleted_year_rows().reshape(deletion_count, count),
        "retained_years": result.copy_retained_year_rows().reshape(deletion_count, retained_count),
        "deletion_quantiles": result.copy_deletion_quantile_rows().reshape(deletion_count, ordinate_count),
        "retained_year_count": summary[:, 0].astype(np.int64),
        "storm_count": summary[:, 1].astype(np.int64), "exposure_sum": summary[:, 2],
        "arrival_rate": summary[:, 3], "zero_annual_mass": summary[:, 4],
        "maximum_depth": summary[:, 5],
        "metadata": {
            "method_version": jackknife.METHOD_VERSION, "fingerprint": result.fingerprint,
            "qualification_status": result.qualification_status,
            "experimental": bool(jackknife.experimental),
            "jackknife": _jackknife_metadata(jackknife),
            "delete_count": int(result.delete_count), "deletion_count": deletion_count,
            "confidence_level": float(result.confidence_level),
            "maximum_depth": float(result.intervals.maximum_depth),
        },
    }


def rainfall_year_influence(jackknife, aeps):
    """Return delete-one rainfall influence in depth units, separately from intervals.

    Parameters
    ----------
    jackknife : stochastics.uncertainty.jackknife.CircularYearRainfallJackknife
        Preparation returned by prepare_rainfall_jackknife.
    aeps : array_like
        Nonempty one-dimensional finite annual-AEP grid in [0, 1], strictly
        decreasing from common to rare. All depth estimates use exact support.

    Returns
    -------
    dict
        Aep and full_estimate vectors, original deleted_years, deletion_quantiles
        and influence matrices shaped (deletions, Q), status_code and status
        vectors, and observation/rate/result metadata. Influence equals
        (n-1) times the difference between mean deletion depth and deletion depth,
        in the original depth units. Zero depths are valid. A one-year record
        reports ShortRecord and zero deletion rows. No intervals, log SEs,
        effective event counts or equivalent years are returned.
    """
    from stochastics.uncertainty.exact_curve import _rainfall_grid
    grid = _rainfall_grid(aeps)
    result = jackknife.influence(grid)
    deletion_count = int(result.deletion_count)
    ordinate_count = int(grid.size)
    status_codes = result.copy_status_codes()
    return {
        "aep": grid.copy(),
        "full_estimate": result.copy_full_estimates(),
        "deleted_years": result.copy_deleted_years(),
        "deletion_quantiles": result.copy_deletion_quantile_rows().reshape(deletion_count, ordinate_count),
        "influence": result.copy_influence_rows().reshape(deletion_count, ordinate_count),
        "status_code": status_codes, "status": _jackknife_status_names(status_codes),
        "metadata": {
            "method_version": jackknife.METHOD_VERSION, "fingerprint": result.fingerprint,
            "qualification_status": result.qualification_status,
            "experimental": bool(jackknife.experimental),
            "jackknife": _jackknife_metadata(jackknife), "delete_count": 1,
            "deletion_count": deletion_count, "maximum_depth": float(jackknife.original_curve.maximum_depth),
        },
    }
