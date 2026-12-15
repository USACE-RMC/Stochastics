"""Rainfall-only importance replicates of parametric SST on the Trinity River above Dallas: three parents, no routing.

The question is whether a parametric SST run of 10,000 or 20,000 importance-sampled events estimates every
sub-basin's average precipitation, and the whole basin's, at AEP 0.01 and 0.001 at least as precisely as the naive
run FFRD studies make today: 2,000 synthetic years at the record rate, whose standard error at an annual exceedance
probability ``P`` is ``SE_MC(P) = sqrt(P (1 - P) / 2000)``. The answer here is measured, not predicted: 200
independent importance replicates per design and size, graded against a large naive reference run of each target
law. Nothing is routed; the rainfall of an event at sub-basin ``k`` is its target basin depth times the pattern's
share ratio ``S_jk / D_j`` (entire-pattern scaling: the multiplier is ``target / D_j``), with ``S_jk`` the pair's
FFT critical-duration (72-hour) sub-basin depth and ``D_j`` the pair's FFT basin depth of the same table.

**The three target laws** are the Parametric SST study's kNN runs (pattern pairing ``knn``, ``K`` = 50 storms), rebuilt
from their recipes' design records over the study's FFT pair table:

- ``a14-poisson``: the Atlas 14 GEV times the areal reduction factor, mapped to an event law at the record rate and run
  as Poisson years (the run ``psst-a14-y-knn``; no rate is left below its threshold);
- ``a14-annual``: the same parent in annual strata, one annual-maximum event a year (``psst-a14-knn``: 40 bins on the
  normal scale from AEP 0.99 to 1e-5, uniform in probability; an annual draw below the parent's threshold is a year
  without rain);
- ``pot-poisson``: the pooled peaks-over-threshold GPD above 1 in at its fitted rate, run as Poisson years together
  with the catalog's own events at or below the threshold at the rest of the storm rate (``psst-pot-knn``, the
  ``empirical`` below-threshold rule; patterns of at least 1 in).

**The designs.** Every importance design keeps the target model and changes only how it is sampled, with the package's
own samplers: the parent magnitude is stratified (``MagnitudeStratification`` with fixed equal quotas, the parent
strata of ``SstParentSampler``), and the pattern of each magnitude is drawn inside its kNN donor set ``N_K(d)`` in
proportion to its donor mass times a site tilt ``h_j`` (``PatternPairing.select(..., tilt=SiteMixture)``), each row
carrying its conditional ratio. The tilt is a ``SiteMixture`` over the table's pairs with one severity axis per
sub-basin, the share ratio ``S_jk / D_j``. The annual mode keeps the study's 40 annual bins; the two Poisson modes,
whose recipe generator lays parent strata over Poisson years only with the nominal bin masses, are stratified on the
event law instead (``fixed-quota-event``, 40 bins on the normal scale from event non-exceedance 0.5 to ``1 - 1e-6``,
uniform in probability) and annualized through the Poisson link. For ``pot-poisson`` the catalog's below-threshold
events are a fixed finite sum, so their exceedance rate at every level is evaluated exactly from the table
(``_BelowThreshold``, the generator's own rule) and added to the parent's estimated rate; the importance budgets are
parent events only. Each design is compared with the same strata untilted and with plain naive sampling.

Each row is composed from the package's sampling members in the order ``SstParentSampler`` composes them (the bin's
probabilities, the survival, the parent quantile, the donor draw), because the sampler's row writer evaluates every
drawn pair's exact basin depth through the catalog blocks, which millions of rows cannot afford; the scripts checks
that the composition gives the sampler's rows (targets, pairs, parent weights and conditional ratios) bit for bit on
a sample of each tilted design before any replicate is drawn. The naive draws are the event sampler's law under kNN
pairing: a uniform event survival, its parent quantile and an untilted donor draw.

**The search** is small and predicted, never fitted on the scored replicates: a pilot of 1,000,000 parent rows per
mode drawn under one broad tilt (defensive share 0.2, equal axis shares, the default bands) predicts, for every
candidate tilt ``h'``, the stratified delta-method variance at the reference levels through the second-moment identity
``E_q'[w'^2 g] = E_q0[w0 w' g]``, the candidate's conditional ratio of a pilot row being its donor window's mean
``h'`` over ``h'_j``. The grid crosses the defensive share (0.1, 0.2), three band shapes (``BAND_SHAPES``, on the
default band tops) and the axis shares: equal, or a minimax re-weighting that raises the share of the worst-predicted
sites (``alpha_k <- alpha_k r_k^2``, ``MINIMAX_ITERATIONS`` steps, the best step kept). The candidate whose largest
predicted ratio over the 44 sites at 10,000 events is smallest is the mode's design.

**Estimation and grading.** Every replicate is read with the water-year cell estimator (``estimate_cells``) under the
mode's count law: Poisson for the two Poisson modes (link ``1 - exp(-Lambda)``), identity for the annual mode, with the
bins as strata of known mass and the conditional ratios as within-stratum weights. The conditional ratios are exact
likelihood ratios (each averages one under the tilt within a stratum), so the graded estimate is the ordinary one
(``normalization="ordinary"``: the stratum mean of ``w 1(x > q)``, unbiased); the self-normalized share, whose
``O(1/n)`` bias tilted designs expose, is read beside it and its ``|z|`` reported. Rainfall does not depend on the
record water year (the year only sets initial conditions for routing), so one cell holds every event. Per site and
AEP the empirical standard error over the replicates at the reference level is graded against ``SE_MC(P)`` at 2,000
years (at most 1.0 passes; up to 1.25 is similar and flagged), and divided by the standard error of a naive run of
100,000 events (``TENFOLD_EVENTS``; information only). The bias gate is ``|z| <= 3``, ``z`` the replicate mean less
the reference over the combined standard error of the two. The largest conditional ratio, the largest event weight
over the mean weight and the Kish effective size of every replicate are reported.

The reference of each mode is a naive Monte Carlo of the target law (``REFERENCE_EVENTS`` parent events of the Poisson
modes, ``REFERENCE_YEARS`` annual years), its level at each AEP and its own standard error recorded; the basin's
exceedance at its level is also evaluated in closed form from the parent (the basin depth is the target), a check of
the reference.

Inputs: the Trinity example harness (``--harness``, the folder holding
``run_parametric_sst.py``; the catalog, geometry, prepared kernels and FFT pair table are its cached binding), the
sub-basin pair-depth axes (``--axes``, one ``<sub-basin>.npz`` per sub-basin with ``depths``, one float32 per basin
pair in the table's order, and the table's ``basin_context_fingerprint``) and the study's runs (``--runs``). Outputs
go to ``--out``; the summary is written to ``--receipt``. Every random number comes from ``stochastics.random.generator``
streams of the master seed ``MASTER_SEED`` named ``ParametricImportance:<mode>:<stage>...``.

Usage::

    python verification/python/sst_parametric_importance_rainfall.py --harness <the trinity_above_dallas_2026 \
        example folder> --axes <the sub-basin depth axes folder> --runs <the routed runs folder> \
        --out <the output folder> --receipt verification/python/receipts/sst_parametric_importance_rainfall.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil

AEPS = (0.01, 0.001)
SIZES = (10_000, 20_000)
FFRD_YEARS = 2_000
"""The synthetic years of the naive FFRD-style baseline the importance runs are graded against."""
TENFOLD_EVENTS = 100_000
"""The events of the tenfold naive run (information only)."""
SIMILAR = 1.25
"""Ratios above 1.0 and up to this are similar precision, flagged."""
REPLICATES = 200
BINS = 40
MASTER_SEED = 20261113
NEIGHBOURS = 50
EVENT_STRATA = {"type": "MagnitudeStratification", "min_aep": 1e-6, "max_aep": 0.5, "number_of_bins": BINS,
                "scale": "normal", "rule": "uniform_in_probability", "skip_event_aep": None}
"""The event-law strata of the Poisson modes: 40 bins on the normal scale of event non-exceedance 0.5 to 1 - 1e-6."""
REFERENCE_EVENTS = 20_000_000
"""Parent events of the naive reference of a Poisson mode."""
REFERENCE_YEARS = 20_000_000
"""Years of the naive reference of the annual mode."""
REFERENCE_KEEP = 300_000
"""The largest reference values kept per site (enough to hold every exceedance of AEP 0.01)."""
CHUNK = 1_000_000
PILOT_ROWS = 1_000_000
PILOT = {"defensive": 0.2, "bands": "default", "shares": "equal"}
"""The broad tilt the pilot rows are drawn under."""
DEFENSIVE = (0.1, 0.2)
BAND_SHAPES = {"default": (0.1, 0.5, 0.3, 0.1), "tail": (0.05, 0.25, 0.35, 0.35), "flat": (0.25, 0.25, 0.25, 0.25)}
"""Each axis component's draws over its four bands (nominal masses 0.9, 0.09, 0.009 and 0.001), lowest first."""
MINIMAX_ITERATIONS = 8
CRITICAL_DURATION_HOURS = 72.0

MODES: dict[str, dict[str, Any]] = {
    "a14-poisson": {"run": "psst-a14-y-knn", "count_law": "poisson"},
    "a14-annual": {"run": "psst-a14-knn", "count_law": "annual"},
    "pot-poisson": {"run": "psst-pot-knn", "count_law": "poisson"},
}


def stream(mode: str, *parts: object) -> np.random.Generator:
    """Return the named generator of a stage of a mode."""
    from stochastics.random import generator

    return generator(MASTER_SEED, ":".join(["ParametricImportance", mode, *[str(p) for p in parts]]))


def write_json(path: Path, value: object) -> None:
    """Write JSON with LF line endings on every platform."""
    path.write_bytes((json.dumps(value, indent=1, sort_keys=False) + "\n").encode("utf-8"))


def rounded(values: Any, digits: int = 5) -> Any:
    """Return floats (or nested lists of floats) rounded to ``digits`` significant digits for the receipt."""
    if isinstance(values, (list, tuple, np.ndarray)):
        return [rounded(v, digits) for v in (values.tolist() if isinstance(values, np.ndarray) else values)]
    value = float(values)
    if not math.isfinite(value) or value == 0.0:
        return value if math.isfinite(value) else None
    return float(f"{value:.{digits}g}")


def free_gb() -> float:
    """Return the free physical memory in GB."""
    return psutil.virtual_memory().available / 1e9


# ---------------------------------------------------------------------------------------------------------------------
# the binding, the axes and the tilt arithmetic
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Binding:
    """The study's catalog, kernels and FFT pair table, the sub-basin names and the share ratios ``S / D``."""

    harness: Any
    catalog: Any
    kernels: Any
    table: Any
    names: list[str]
    ratio: np.ndarray = field(repr=False)
    nominal: np.ndarray = field(repr=False)
    depths: np.ndarray = field(repr=False)


def load_binding(harness_dir: Path, axes_dir: Path) -> Binding:
    """Load the harness binding and every sub-basin's share ratio, checking each axis against the table."""
    sys.path.insert(0, str(harness_dir))
    import run_parametric_sst as harness
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.prepared import cached_prepared

    catalog, _ = harness.python_catalog(harness.record_rate())
    watershed, _, subs, region, names = harness.R.load_geometry(harness.WORK / "geometry.npz", catalog.grid)
    kernels, _ = cached_prepared(catalog, watershed, region, subs, harness.TABLE_CACHE)
    table, _ = TranspositionDepthTable.cached(kernels, CRITICAL_DURATION_HOURS, harness.TABLE_CACHE, method="fft")
    depths = np.asarray(table.depths, dtype=np.float64)
    ratio = np.empty((depths.size, len(names)), dtype=np.float32)
    wet = depths > 0.0
    for k, name in enumerate(names):
        with np.load(axes_dir / f"{name}.npz") as data:
            if str(data["basin_context_fingerprint"]) != table.context_fingerprint:
                raise ValueError(f"The axis of {name} is not over the table {table.context_fingerprint}.")
            if list(data["members"]) != [name]:
                raise ValueError(f"The axis file of {name} holds {list(data['members'])}.")
            values = np.asarray(data["depths"], dtype=np.float64)
        if values.size != depths.size or not bool(np.all(np.isfinite(values) & (values >= 0.0))):
            raise ValueError(f"The axis of {name} must hold one finite non-negative depth per pair.")
        if bool(np.any(values[~wet] > 0.0)):
            raise ValueError(f"The axis of {name} holds rain on a pair of zero basin depth.")
        column = np.zeros(depths.size)
        np.divide(values, depths, out=column, where=wet)
        ratio[:, k] = column
    return Binding(harness, catalog, kernels, table, list(names), ratio,
                   np.asarray(table.nominal_probabilities, dtype=np.float64), depths)


class LazyAxes(Mapping):
    """The share-ratio axes of ``SiteMixture.build``, each converted to float64 on access."""

    def __init__(self, binding: Binding) -> None:
        self._binding = binding
        self._index = {name: k for k, name in enumerate(binding.names)}

    def __getitem__(self, name: str) -> np.ndarray:
        return np.ascontiguousarray(self._binding.ratio[:, self._index[name]], dtype=np.float64)

    def __iter__(self) -> Iterator[str]:
        return iter(self._binding.names)

    def __len__(self) -> int:
        return len(self._binding.names)


@dataclass
class Bands:
    """Each axis's severity band of every pair (``severity_bands`` on the default tops) and the bands' masses."""

    band: np.ndarray = field(repr=False)
    masses: np.ndarray


def axis_bands(binding: Binding) -> Bands:
    """Return every axis's band of every pair, on the nominal law and the default band tops."""
    from stochastics.sampling.site_mixture import DEFAULT_BAND_TOPS, severity_bands

    band = np.empty((len(binding.names), binding.nominal.size), dtype=np.int8)
    masses = np.empty((len(binding.names), len(DEFAULT_BAND_TOPS) + 1))
    axes = LazyAxes(binding)
    for k, name in enumerate(binding.names):
        b, m = severity_bands(axes[name], binding.nominal, DEFAULT_BAND_TOPS)
        band[k] = b
        masses[k] = m
    return Bands(band, masses)


def tilt_ratio(binding: Binding, bands: Bands, alpha: np.ndarray, defensive: float,
               band_shares: tuple[float, ...]) -> np.ndarray:
    """Return a candidate tilt's ``h`` of every pair: the ``SiteMixture`` formula on the cached bands.

    Used for prediction only; the replicates draw through ``SiteMixture.build``, whose ratio this must equal.
    """
    shares = np.array(band_shares, dtype=np.float64)
    mixed = np.zeros(binding.nominal.size)
    for k in range(alpha.size):
        if alpha[k] <= 0.0:
            continue
        masses = bands.masses[k]
        used = np.where(masses > 0.0, shares, 0.0)
        total = math.fsum(used.tolist())
        density = (np.divide(used / total, masses, out=np.zeros_like(used), where=masses > 0.0)
                   if total > 0.0 else np.ones_like(used))
        mixed += alpha[k] * density[bands.band[k]]
    h = defensive + (1.0 - defensive) * mixed
    return h / math.fsum((binding.nominal * h).tolist())


def build_mixture(binding: Binding, alpha: np.ndarray, defensive: float, band_shares: tuple[float, ...]) -> Any:
    """Build the ``SiteMixture`` of a configuration over the table's pairs."""
    from stochastics.sampling.site_mixture import SiteMixture

    shares = {name: float(a) for name, a in zip(binding.names, alpha.tolist(), strict=True)}
    # The shares must sum to one within 1e-12: put the rounding remainder on the largest share.
    largest = max(shares, key=shares.get)
    shares[largest] += 1.0 - math.fsum(shares.values())
    return SiteMixture.build(binding.nominal, LazyAxes(binding), shares=shares, defensive=defensive,
                             band_shares=band_shares)


# ---------------------------------------------------------------------------------------------------------------------
# a mode: its target law and its draws
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Mode:
    """One target law: its design record, prepared sampler, strata and below-threshold events."""

    key: str
    count_law: str
    design_record: dict
    strata_record: dict
    catalog: Any
    kernels: Any
    table: Any
    sampler: Any
    magnitude: Any
    below: Any
    storm_rate: float

    @property
    def annual(self) -> bool:
        """Whether the strata are on the annual law (one event a year)."""
        return self.count_law == "annual"

    @property
    def pairing(self) -> Any:
        """The kNN donor index of the target law."""
        return self.sampler.pairing

    @property
    def parent(self) -> Any:
        """The resolved parent event law."""
        return self.sampler.parent

    @property
    def rate(self) -> float:
        """The parent's event rate."""
        return float(self.parent.arrival_rate)

    @property
    def below_rate(self) -> float:
        """The rate of the catalog's events at or below the threshold (zero without any)."""
        return 0.0 if self.below is None else float(self.below.rate)


def prepare_mode(key: str, binding: Binding, runs: Path) -> Mode:
    """Rebuild a mode's design from its run's recipe record, prepare it and attach the strata and the below events."""
    from stochastics.recipe.sst import _BelowThreshold
    from stochastics.sampling.stratify import MagnitudeStratification
    from stochastics.transposition.designs import ParametricTranspositionDesign

    spec = MODES[key]
    recipe = json.loads((runs / spec["run"] / "recipes" / "B" / "recipe.json").read_text(encoding="utf-8"))
    record = recipe["configuration"]["design"]
    if record["pattern_pairing"] != "knn" or record["pattern_neighbours"] != NEIGHBOURS:
        raise ValueError(f"{spec['run']} is not a kNN run of K = {NEIGHBOURS}.")
    strata = record["magnitude"] if spec["count_law"] == "annual" else dict(EVENT_STRATA)
    if strata is None:
        raise ValueError(f"{spec['run']} records no annual strata.")
    storm_rate = float(binding.catalog.arrival_rate)
    reference_rate = record["parent"].get("reference_arrival_rate")
    catalog, kernels, table = binding.catalog, binding.kernels, binding.table
    if reference_rate is not None and float(reference_rate) != storm_rate:
        catalog = binding.catalog.with_arrival_rate(float(reference_rate), "user_specified")
        kernels = binding.kernels.with_catalog(catalog)
        table = binding.table.rebind(kernels)
    design = ParametricTranspositionDesign.from_dict({**record, "magnitude": strata})
    design.bind_depth_table(table)
    design.prepare(catalog, kernels)
    magnitude = MagnitudeStratification.from_dict(strata)
    magnitude.initialize()
    below = None
    if spec["count_law"] == "poisson" and recipe["configuration"].get("below_threshold") == "empirical":
        below = _BelowThreshold(table, design.sampler.parent.threshold, storm_rate, design.sampler.parent.arrival_rate)
        recorded = recipe["configuration"]["below_threshold_events"]["rate"]
        if not math.isclose(below.rate, recorded, rel_tol=1e-12):
            raise ValueError(f"The below-threshold rate {below.rate!r} is not the recipe's {recorded!r}.")
        if below.rate == 0.0:
            below = None
    return Mode(key, spec["count_law"], record, strata, catalog, kernels, table, design.sampler, magnitude, below,
                storm_rate)


def annual_survival(probability: np.ndarray, rate: float) -> np.ndarray:
    """Return the event survivals of annual non-exceedances, ``-log(F) / lambda``, as the parent strata form them."""
    from stochastics._dotnet.netmath import _log

    return np.array([-_log(p) for p in probability.tolist()], dtype=np.float64) / rate


def quantiles(parent: Any, survivals: np.ndarray) -> np.ndarray:
    """Return the parent's quantiles of event survivals as the parent strata evaluate them."""
    values = parent._quantile_array(np.asarray(survivals, dtype=np.float64))
    return parent.quantile_rows(survivals) if values is None else values


@dataclass
class Draws:
    """A batch of rows: their parent bins, parent weights, conditional ratios, targets, pairs and site values."""

    bins: np.ndarray
    parent_weight: np.ndarray
    ratio: np.ndarray
    targets: np.ndarray
    pairs: np.ndarray
    values: np.ndarray = field(repr=False)
    nominal_cond: np.ndarray | None = None


def site_values(binding: Binding, targets: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Return each row's basin depth (column 0) and sub-basin depths: the target times the pair's share ratio."""
    values = np.zeros((targets.size, len(binding.names) + 1), dtype=np.float64)
    routed = pairs >= 0
    values[routed, 0] = targets[routed]
    values[routed, 1:] = targets[routed, None] * binding.ratio[pairs[routed]]
    return values


def draw_bins(mode: Mode, binding: Binding, bins: list[int], magnitude_uniforms: list[np.ndarray],
              pattern_uniforms: list[np.ndarray], tilt: Any) -> Draws:
    """Draw fixed-quota rows of the given bins as ``SstParentSampler`` composes them, with or without a tilt."""
    probabilities, weights, bin_ids = [], [], []
    for b, mu in zip(bins, magnitude_uniforms, strict=True):
        p, w = mode.magnitude.sample_bin(b, mu)
        probabilities.append(p)
        weights.append(w)
        bin_ids.append(np.full(p.size, b, dtype=np.int64))
    probability = np.concatenate(probabilities)
    weight = np.concatenate(weights)
    pattern = np.concatenate(pattern_uniforms)
    survival = annual_survival(probability, mode.rate) if mode.annual else 1.0 - probability
    targets = np.zeros(probability.size)
    event = survival <= 1.0 if mode.annual else np.ones(probability.size, dtype=bool)
    targets[event] = quantiles(mode.parent, survival[event])
    if mode.annual:
        event &= targets > 0.0
        targets[~event] = 0.0
    pairs = np.full(probability.size, -1, dtype=np.int64)
    ratio = np.ones(probability.size)
    nominal_cond = np.full(probability.size, np.nan)
    if event.any():
        chosen = mode.pairing.select(targets[event], pattern[event], tilt=tilt)
        pairs[event] = chosen.pair_index
        ratio[event] = chosen.nominal_probability / chosen.proposal_probability
        nominal_cond[event] = chosen.nominal_probability
    return Draws(np.concatenate(bin_ids), weight, ratio, targets, pairs, site_values(binding, targets, pairs),
                 nominal_cond)


def draw_stratified(mode: Mode, binding: Binding, events: int, rng: np.random.Generator, tilt: Any) -> Draws:
    """Draw ``events`` rows in equal fixed quotas over the mode's bins."""
    per_bin = events // BINS
    if per_bin * BINS != events:
        raise ValueError(f"{events} events do not split into {BINS} equal quotas.")
    bins = list(range(BINS))
    return draw_bins(mode, binding, bins, [rng.random(per_bin) for _ in bins], [rng.random(per_bin) for _ in bins],
                     tilt)


def draw_naive(mode: Mode, binding: Binding, rng: np.random.Generator, *, events: int | None = None,
               years: int | None = None) -> tuple[np.ndarray, int]:
    """Draw naive events of the target law; return the site values of every event and the parent event count.

    A Poisson mode draws a Poisson count of parent events over ``years`` (or exactly ``events``) and, under the
    empirical rule, a Poisson count of catalog events below the threshold (their pairs by nominal probability,
    unscaled); the annual mode draws one annual non-exceedance a year.
    """
    if mode.annual:
        count = int(years)
        survival = annual_survival(rng.random(count), mode.rate)
        event = survival <= 1.0
        targets = np.zeros(count)
        targets[event] = quantiles(mode.parent, survival[event])
        event &= targets > 0.0
        targets[~event] = 0.0
        pairs = np.full(count, -1, dtype=np.int64)
        if event.any():
            pairs[event] = mode.pairing.select(targets[event], rng.random(int(event.sum()))).pair_index
        return site_values(binding, targets, pairs), count
    count = int(events) if events is not None else int(rng.poisson(mode.rate * years))
    # Survivals in (0, 1], as the event sampler forms them from uniforms in [0, 1).
    survival = 1.0 - rng.random(count)
    targets = quantiles(mode.parent, survival)
    pairs = mode.pairing.select(targets, rng.random(count)).pair_index
    values = site_values(binding, targets, pairs)
    if mode.below is not None and years is not None:
        extra = int(rng.poisson(mode.below.rate * years))
        picked = mode.below.pairs[np.minimum(np.searchsorted(mode.below.cumulative, rng.random(extra), side="right"),
                                             mode.below.pairs.size - 1)]
        depths = binding.depths[picked]
        values = np.vstack([values, site_values(binding, depths, picked)])
    return values, count


# ---------------------------------------------------------------------------------------------------------------------
# the reference
# ---------------------------------------------------------------------------------------------------------------------

class BelowSite:
    """The exact exceedance rate of the catalog's below-threshold events at any level of one site."""

    def __init__(self, mode: Mode, binding: Binding, site: int) -> None:
        below = mode.below
        depths = binding.depths[below.pairs]
        values = depths if site == 0 else depths * binding.ratio[below.pairs, site - 1]
        order = np.argsort(values, kind="stable")
        self.sorted = values[order]
        # tail[i]: the rate of the events from sorted[i] up, summed from the deep end.
        self.tail = np.concatenate([np.cumsum((below.masses * below.pair_rate)[order][::-1])[::-1], [0.0]])

    def rate(self, level: np.ndarray) -> np.ndarray:
        """Return the rate of the below-threshold events strictly above each level."""
        return self.tail[np.searchsorted(self.sorted, np.asarray(level, dtype=np.float64), side="right")]


def run_reference(mode: Mode, binding: Binding) -> dict:
    """Run the naive reference of a mode; return each site's levels, probabilities and standard errors."""
    sites = len(binding.names) + 1
    rng = stream(mode.key, "reference")
    total = REFERENCE_YEARS if mode.annual else REFERENCE_EVENTS
    kept = np.empty((sites, 0), dtype=np.float64)
    done = 0
    while done < total:
        count = min(CHUNK, total - done)
        if mode.annual:
            values, _ = draw_naive(mode, binding, rng, years=count)
        else:
            values, _ = draw_naive(mode, binding, rng, events=count)
        joined = np.concatenate([kept, values.T], axis=1)
        if joined.shape[1] > REFERENCE_KEEP:
            joined = -np.partition(-joined, REFERENCE_KEEP - 1, axis=1)[:, :REFERENCE_KEEP]
        kept = joined
        done += count
    kept = np.sort(kept, axis=1)
    levels = np.empty((sites, len(AEPS)))
    probability = np.empty_like(levels)
    error = np.empty_like(levels)
    below_share = np.zeros_like(levels)
    below_rate = np.zeros_like(levels)
    for k in range(sites):
        below = BelowSite(mode, binding, k) if mode.below is not None else None
        candidates = kept[k]
        exceed = (candidates.size - np.searchsorted(candidates, candidates, side="right")).astype(np.float64)
        share = exceed / total
        if mode.annual:
            annual = share
        else:
            extra = below.rate(candidates) if below is not None else 0.0
            annual = -np.expm1(-(mode.rate * share + extra))
        if annual[0] < max(AEPS):
            raise ValueError(f"{mode.key}: keep more reference values; site {k} reaches only AEP {annual[0]!r}.")
        for t, aep in enumerate(AEPS):
            index = int(np.flatnonzero(annual >= aep)[-1])
            p_event = share[index]
            levels[k, t] = candidates[index]
            probability[k, t] = annual[index]
            if mode.annual:
                error[k, t] = math.sqrt(p_event * (1.0 - p_event) / total)
            else:
                error[k, t] = (1.0 - annual[index]) * mode.rate * math.sqrt(p_event * (1.0 - p_event) / total)
                if below is not None:
                    below_rate[k, t] = float(below.rate(np.array([candidates[index]]))[0])
                    below_share[k, t] = below_rate[k, t] / (mode.rate * p_event + below_rate[k, t])
        del below
    return {"levels": levels, "probability": probability, "standard_error": error, "below_share": below_share,
            "below_rate": below_rate, "count": total}


# ---------------------------------------------------------------------------------------------------------------------
# estimation and prediction
# ---------------------------------------------------------------------------------------------------------------------

def bin_masses(draws: Draws) -> np.ndarray:
    """Return the bins' target masses: the sums of their rows' parent weights."""
    masses = np.bincount(draws.bins, weights=draws.parent_weight, minlength=BINS)
    if abs(masses.sum() - 1.0) > 1e-9:
        raise ValueError(f"The bin masses sum to {masses.sum()!r}, not one.")
    return masses


def estimate(mode: Mode, reference: dict, values: np.ndarray, *, weights: np.ndarray | None = None,
             strata: np.ndarray | None = None, masses: np.ndarray | None = None, naive: bool = False,
             normalization: str = "ordinary") -> np.ndarray:
    """Return the annual exceedance estimate of every site at its reference levels (sites by AEPs)."""
    from stochastics.sampling.cells import estimate_cells

    sites = values.shape[1]
    out = np.empty((sites, len(AEPS)))
    cells = np.zeros(values.shape[0], dtype=np.int64)
    rate = mode.rate + (mode.below_rate if naive else 0.0)
    for k in range(sites):
        levels = reference["levels"][k]
        if mode.annual:
            result = estimate_cells(cells, values[:, k], levels, weights=weights, strata=strata,
                                    stratum_masses=masses, count_law="annual", normalization=normalization)
            out[k] = result.probability
        else:
            result = estimate_cells(cells, values[:, k], levels, weights=weights, strata=strata,
                                    stratum_masses=masses, rate=rate, count_law="poisson",
                                    normalization=normalization)
            if mode.below is not None and not naive:
                # The below-threshold events are a finite catalog sum: their rate is exact at every level.
                intensity = mode.rate * result.cell_probability[0] + reference["below_rate"][k]
                out[k] = -np.expm1(-intensity)
            else:
                out[k] = result.probability
    return out


@dataclass
class Pilot:
    """The pilot rows sorted by bin, their windows on the donor axis and per-bin sums."""

    draws: Draws
    lo: np.ndarray
    hi: np.ndarray
    starts: np.ndarray
    counts: np.ndarray
    masses: np.ndarray
    w0: np.ndarray
    exceed: list[np.ndarray] = field(repr=False)


def make_pilot(mode: Mode, binding: Binding, reference: dict, tilt: Any) -> Pilot:
    """Draw the pilot rows under the broad tilt and index them for prediction."""
    draws = draw_stratified(mode, binding, PILOT_ROWS, stream(mode.key, "pilot"), tilt)
    routed = draws.pairs >= 0
    lo = np.zeros(draws.pairs.size, dtype=np.int64)
    hi = np.zeros(draws.pairs.size, dtype=np.int64)
    lo[routed], hi[routed], _ = mode.pairing._windows(draws.targets[routed])
    starts = np.flatnonzero(np.r_[True, draws.bins[1:] != draws.bins[:-1]])
    counts = np.diff(np.r_[starts, draws.bins.size])
    w0 = draws.ratio / np.repeat(np.add.reduceat(draws.ratio, starts) / counts, counts)
    exceed = [draws.values > reference["levels"][:, t][None, :] for t in range(len(AEPS))]
    return Pilot(draws, lo, hi, starts, counts, bin_masses(draws), w0, exceed)


def candidate_ratio(mode: Mode, pilot: Pilot, h: np.ndarray | None) -> np.ndarray:
    """Return a candidate tilt's conditional ratio of every pilot row: its window's mean ``h`` over ``h_j``."""
    if h is None:
        return np.ones(pilot.draws.pairs.size)
    pairing = mode.pairing
    ordered = pairing._masses * h[pairing._pairs]
    tilted = np.concatenate([[0.0], np.cumsum(ordered)])
    plain = np.concatenate([[0.0], np.cumsum(pairing._masses)])
    ratio = np.ones(pilot.draws.pairs.size)
    routed = pilot.draws.pairs >= 0
    lo, hi = pilot.lo[routed], pilot.hi[routed]
    window_mean = (tilted[hi] - tilted[lo]) / (plain[hi] - plain[lo])
    ratio[routed] = window_mean / h[pilot.draws.pairs[routed]]
    return ratio


def predict(mode: Mode, reference: dict, pilot: Pilot, w_candidate: np.ndarray, events: int) -> np.ndarray:
    """Return the predicted FFRD ratio of every site and AEP at ``events`` stratified events."""
    per_bin = events / BINS
    product = pilot.w0 * w_candidate
    ratios = np.empty((pilot.exceed[0].shape[1], len(AEPS)))
    for t, aep in enumerate(AEPS):
        x = pilot.exceed[t]
        hit = np.add.reduceat(pilot.w0[:, None] * x, pilot.starts, axis=0) / pilot.counts[:, None]
        a1 = np.add.reduceat(product[:, None] * x, pilot.starts, axis=0) / pilot.counts[:, None]
        # The ordinary within-bin mean of exact ratios: Var(w' 1) = E_q0[w0 w' 1] - P^2.
        variance_bin = a1 - hit ** 2
        variance = np.sum(pilot.masses[:, None] ** 2 * np.maximum(variance_bin, 0.0), axis=0) / per_bin
        annual = reference["probability"][:, t]
        if mode.annual:
            se = np.sqrt(variance)
        else:
            se = (1.0 - annual) * mode.rate * np.sqrt(variance)
        ratios[:, t] = se / np.sqrt(annual * (1.0 - annual) / FFRD_YEARS)
    return ratios


def search(mode: Mode, binding: Binding, bands: Bands, reference: dict, pilot: Pilot) -> dict:
    """Predict the untilted strata and every grid candidate; return the table and the chosen configuration."""
    rows = []
    untilted = predict(mode, reference, pilot, candidate_ratio(mode, pilot, None), SIZES[0])
    rows.append({"design": "untilted", "worst": float(untilted.max()), "worst_sub_basin": float(untilted[1:].max()),
                 "median": float(np.median(untilted)), "basin": rounded(untilted[0])})
    best = None
    sites = len(binding.names)
    for defensive in DEFENSIVE:
        for shape, band_shares in BAND_SHAPES.items():
            alpha = np.full(sites, 1.0 / sites)
            for step in range(MINIMAX_ITERATIONS + 1):
                h = tilt_ratio(binding, bands, alpha, defensive, band_shares)
                ratios = predict(mode, reference, pilot, candidate_ratio(mode, pilot, h), SIZES[0])
                row = {"design": "tilted", "defensive": defensive, "bands": shape,
                       "shares": "equal" if step == 0 else f"minimax step {step}",
                       "worst": float(ratios.max()), "worst_sub_basin": float(ratios[1:].max()),
                       "median": float(np.median(ratios)), "basin": rounded(ratios[0])}
                rows.append(row)
                if best is None or row["worst"] < best["row"]["worst"]:
                    best = {"row": row, "alpha": alpha.copy(), "defensive": defensive, "band_shares": band_shares,
                            "predicted": ratios}
                worst_site = ratios[1:].max(axis=1)
                alpha = alpha * worst_site ** 2
                alpha = np.maximum(alpha / alpha.sum(), 1e-4 / sites)
                alpha = alpha / alpha.sum()
            print(f"[{mode.key}] grid defensive {defensive} bands {shape}: best so far {best['row']['worst']:.3f}",
                  flush=True)
    return {"rows": rows, "best": best, "untilted": untilted}


# ---------------------------------------------------------------------------------------------------------------------
# the fidelity check and the replicates
# ---------------------------------------------------------------------------------------------------------------------

def fidelity(mode: Mode, binding: Binding, mixture: Any) -> dict:
    """Check the composed rows against ``SstParentSampler.sample_fixed_quota_bin`` on a tilted sample, bit for bit."""
    from stochastics.transposition.designs import ParametricTranspositionDesign

    record = {**mode.design_record, "magnitude": mode.strata_record, "pattern_tilt": mixture.to_dict()}
    design = ParametricTranspositionDesign.from_dict(record, pattern_tilt=mixture)
    design.bind_depth_table(mode.table)
    design.prepare(mode.catalog, mode.kernels)
    sampler = design.parent_sampler
    rng = stream(mode.key, "fidelity")
    checked = 0
    for b in (BINS - 1, BINS // 2, 0):
        mu, pu = rng.random(4), rng.random(4)
        rows = sampler.sample_fixed_quota_bin(b, mu, pu, annual=mode.annual, zero_below_threshold=True)
        mine = draw_bins(mode, binding, [b], [mu], [pu], mixture)
        expected_pairs = rows[:, 0].astype(np.int64)
        same = (np.array_equal(rows[:, 6], mine.targets) and np.array_equal(expected_pairs, mine.pairs)
                and np.array_equal(rows[:, 9], mine.parent_weight)
                and np.array_equal(rows[:, 12], np.where(mine.pairs >= 0, mine.ratio, 1.0)))
        if not same:
            raise AssertionError(f"{mode.key}: the composed rows of bin {b} are not the parent sampler's.\n"
                                 f"{rows[:, [0, 6, 9, 12]]}\n{mine.pairs} {mine.targets} {mine.parent_weight} "
                                 f"{mine.ratio}")
        checked += rows.shape[0]
    del design, sampler
    gc.collect()
    return {"rows": checked, "bitwise": True}


def replicate_set(mode: Mode, binding: Binding, reference: dict, design: str, events: int, tilt: Any) -> dict:
    """Run the replicates of one design and size; return the estimates and the weight diagnostics."""
    estimates = np.empty((REPLICATES, len(binding.names) + 1, len(AEPS)))
    self_normalized = np.empty_like(estimates)
    max_ratio = np.empty(REPLICATES)
    max_weight = np.empty(REPLICATES)
    kish = np.empty(REPLICATES)
    counts = np.empty(REPLICATES)
    for r in range(REPLICATES):
        rng = stream(mode.key, design, events, r)
        if design == "naive":
            if mode.annual:
                values, parent_count = draw_naive(mode, binding, rng, years=events)
            else:
                values, parent_count = draw_naive(mode, binding, rng, years=FFRD_YEARS)
            estimates[r] = self_normalized[r] = estimate(mode, reference, values, naive=True)
            max_ratio[r] = max_weight[r] = 1.0
            kish[r] = values.shape[0]
            counts[r] = values.shape[0]
            continue
        draws = draw_stratified(mode, binding, events, rng, tilt)
        masses = bin_masses(draws)
        for target, normalization in ((estimates, "ordinary"), (self_normalized, "self-normalized")):
            target[r] = estimate(mode, reference, draws.values, weights=draws.ratio, strata=draws.bins,
                                 masses=masses, normalization=normalization)
        weight = draws.parent_weight * draws.ratio
        max_ratio[r] = float(draws.ratio.max())
        max_weight[r] = float(weight.max() / weight.mean())
        kish[r] = float(weight.sum() ** 2 / np.dot(weight, weight))
        counts[r] = events
    return {"estimates": estimates, "self_normalized": self_normalized, "max_ratio": max_ratio, "max_weight": max_weight, "kish": kish,
            "events": counts}


def grade(mode: Mode, binding: Binding, reference: dict, result: dict, predicted: np.ndarray | None) -> dict:
    """Return the per-site grades of a replicate set and their summary."""
    estimates = result["estimates"]
    mean = estimates.mean(axis=0)
    spread = estimates.std(axis=0, ddof=1)
    ref_p, ref_se = reference["probability"], reference["standard_error"]
    baseline = np.sqrt(ref_p * (1.0 - ref_p) / FFRD_YEARS)
    tenfold_years = TENFOLD_EVENTS if mode.annual else TENFOLD_EVENTS / (mode.rate + mode.below_rate)
    tenfold = np.sqrt(ref_p * (1.0 - ref_p) / tenfold_years)
    ratio = spread / baseline
    z = (mean - ref_p) / np.sqrt(spread ** 2 / REPLICATES + ref_se ** 2)
    other = result["self_normalized"]
    other_spread = other.std(axis=0, ddof=1)
    other_z = (other.mean(axis=0) - ref_p) / np.sqrt(other_spread ** 2 / REPLICATES + ref_se ** 2)
    names = ["basin", *binding.names]
    summary: dict[str, Any] = {"events_mean": float(result["events"].mean())}
    for t, aep in enumerate(AEPS):
        subs = ratio[1:, t]
        summary[f"aep_{aep:g}"] = {
            "worst_sub_basin_ratio": float(subs.max()), "worst_sub_basin": names[1 + int(subs.argmax())],
            "median_sub_basin_ratio": float(np.median(subs)), "basin_ratio": float(ratio[0, t]),
            "tenfold_worst_sub_basin": float((spread[1:, t] / tenfold[1:, t]).max()),
            "tenfold_basin": float(spread[0, t] / tenfold[0, t]),
            "failing": [names[k] for k in range(ratio.shape[0]) if ratio[k, t] > SIMILAR],
            "similar": [names[k] for k in range(ratio.shape[0]) if 1.0 < ratio[k, t] <= SIMILAR],
            "max_abs_z": float(np.abs(z[:, t]).max()),
            "bias_failing": [names[k] for k in range(ratio.shape[0]) if abs(z[k, t]) > 3.0],
            "self_normalized_max_abs_z": float(np.abs(other_z[:, t]).max()),
            "self_normalized_worst_sub_basin_ratio": float((other_spread[1:, t] / baseline[1:, t]).max()),
            "self_normalized_bias_failing": [names[k] for k in range(ratio.shape[0]) if abs(other_z[k, t]) > 3.0]}
        if predicted is not None:
            summary[f"aep_{aep:g}"]["predicted_worst"] = float(predicted[:, t].max())
    summary["passes"] = all(not summary[f"aep_{a:g}"]["failing"] and not summary[f"aep_{a:g}"]["similar"]
                            for a in AEPS)
    summary["bias_passes"] = all(not summary[f"aep_{a:g}"]["bias_failing"] for a in AEPS)
    summary["max_conditional_ratio"] = float(result["max_ratio"].max())
    summary["max_weight_over_mean"] = float(result["max_weight"].max())
    summary["kish_ess"] = {"min": float(result["kish"].min()), "median": float(np.median(result["kish"])),
                           "max": float(result["kish"].max())}
    sites = {names[k]: {"ratio": rounded(ratio[k]), "tenfold": rounded(spread[k] / tenfold[k]), "z": rounded(z[k], 3),
                        "self_normalized_z": rounded(other_z[k], 3),
                        "mean": rounded(mean[k]), "se": rounded(spread[k])} for k in range(len(names))}
    return {"summary": summary, "sites": sites}


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------

def run_mode(key: str, binding: Binding, bands: Bands, pilot_tilt: Any, args: argparse.Namespace) -> dict:
    """Run every stage of one mode and return its receipt section."""
    clock = {}
    start = time.perf_counter()
    mode = prepare_mode(key, binding, args.runs)
    clock["prepare_seconds"] = time.perf_counter() - start
    print(f"[{key}] prepared: rate {mode.rate:.6g}, threshold {mode.parent.threshold:.6g}, below rate "
          f"{mode.below_rate:.6g}; free {free_gb():.1f} GB", flush=True)

    start = time.perf_counter()
    reference = run_reference(mode, binding)
    clock["reference_seconds"] = time.perf_counter() - start
    # The basin's annual exceedance is known in closed form (the basin depth is the target): a check of the reference.
    exact = np.array([-math.expm1(-(mode.rate * mode.parent.survival(float(x)) + reference["below_rate"][0, t]))
                      for t, x in enumerate(reference["levels"][0])])
    exact_z = (reference["probability"][0] - exact) / reference["standard_error"][0]
    print(f"[{key}] reference in {clock['reference_seconds']:.0f} s; basin exact z {exact_z.round(2).tolist()}",
          flush=True)

    start = time.perf_counter()
    pilot = make_pilot(mode, binding, reference, pilot_tilt)
    found = search(mode, binding, bands, reference, pilot)
    clock["search_seconds"] = time.perf_counter() - start
    best = found["best"]
    del pilot
    gc.collect()

    start = time.perf_counter()
    mixture = build_mixture(binding, best["alpha"], best["defensive"], best["band_shares"])
    check_h = tilt_ratio(binding, bands, best["alpha"] / best["alpha"].sum(), best["defensive"], best["band_shares"])
    formula_difference = float(np.max(np.abs(check_h - mixture.ratio) / mixture.ratio))
    del check_h
    clock["mixture_seconds"] = time.perf_counter() - start
    checked = fidelity(mode, binding, mixture)
    print(f"[{key}] chosen {best['row']}; mixture max weight {mixture.max_weight:.3g}; fidelity {checked}", flush=True)

    start = time.perf_counter()
    graded = {}
    plans = [("tilted", n, mixture) for n in SIZES] + [("untilted", n, None) for n in SIZES] + \
        [("naive", FFRD_YEARS * 10 if mode.annual else FFRD_YEARS, None)]
    for design, size, tilt in plans:
        began = time.perf_counter()
        result = replicate_set(mode, binding, reference, design, size, tilt)
        scale = math.sqrt(SIZES[0] / size)
        predicted = (best["predicted"] * scale if design == "tilted" else
                     found["untilted"] * scale if design == "untilted" else None)
        label = f"{design}-{size}" if design != "naive" else (f"naive-{size}-years")
        graded[label] = grade(mode, binding, reference, result, predicted)
        graded[label]["seconds"] = time.perf_counter() - began
        s = graded[label]["summary"]
        print(f"[{key}] {label}: worst {s['aep_0.01']['worst_sub_basin_ratio']:.3f}/"
              f"{s['aep_0.001']['worst_sub_basin_ratio']:.3f}, basin {s['aep_0.01']['basin_ratio']:.3f}/"
              f"{s['aep_0.001']['basin_ratio']:.3f}, |z| {s['aep_0.01']['max_abs_z']:.2f}/"
              f"{s['aep_0.001']['max_abs_z']:.2f} ({graded[label]['seconds']:.0f} s)", flush=True)
    clock["replicate_seconds"] = time.perf_counter() - start

    names = ["basin", *binding.names]
    section = {
        "run": MODES[key]["run"], "count_law": mode.count_law, "parent": mode.design_record["parent"],
        "parent_rate": mode.rate, "threshold": float(mode.parent.threshold), "below_threshold_rate": mode.below_rate,
        "strata": mode.strata_record, "pattern_pairing": {"rule": "knn", "neighbours": NEIGHBOURS},
        "reference": {"draws": reference["count"], "unit": "years" if mode.annual else "parent events",
                      "basin_exact_probability": rounded(exact), "basin_exact_z": rounded(exact_z, 3),
                      "sites": {names[k]: {"level": rounded(reference["levels"][k]),
                                           "probability": rounded(reference["probability"][k]),
                                           "standard_error": rounded(reference["standard_error"][k]),
                                           **({"below_share": rounded(reference["below_share"][k], 3)}
                                              if mode.below is not None else {})}
                                for k in range(len(names))}},
        "search": {"pilot_rows": PILOT_ROWS, "pilot_tilt": PILOT, "candidates": found["rows"],
                   "chosen": {**best["row"], "axis_shares": {n: rounded(a, 4) for n, a in
                                                             zip(binding.names, best["alpha"].tolist(), strict=True)}}},
        "mixture": {**mixture.to_dict(), "formula_max_relative_difference": formula_difference},
        "fidelity": checked, "designs": graded, "seconds": clock,
    }
    del mode, mixture, reference
    gc.collect()
    return section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--axes", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--modes", nargs="*", default=list(MODES))
    parser.add_argument("--merge", type=Path, help="an earlier result.json whose other modes are kept")
    parser.add_argument("--smoke", action="store_true", help="a small trial of every stage; writes no receipt")
    args = parser.parse_args()
    if args.smoke:
        global REPLICATES, REFERENCE_EVENTS, REFERENCE_YEARS, REFERENCE_KEEP, PILOT_ROWS, MINIMAX_ITERATIONS
        REPLICATES, REFERENCE_EVENTS, REFERENCE_YEARS, REFERENCE_KEEP = 3, 2_000_000, 1_000_000, 100_000
        PILOT_ROWS, MINIMAX_ITERATIONS = 200_000, 1
    args.out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    binding = load_binding(args.harness, args.axes)
    print(f"[load] {binding.nominal.size} pairs, {len(binding.names)} sub-basins in {time.perf_counter() - began:.0f} s;"
          f" free {free_gb():.1f} GB", flush=True)
    start = time.perf_counter()
    bands = axis_bands(binding)
    sites = len(binding.names)
    pilot_tilt = build_mixture(binding, np.full(sites, 1.0 / sites), PILOT["defensive"], BAND_SHAPES[PILOT["bands"]])
    pilot_check = tilt_ratio(binding, bands, np.full(sites, 1.0 / sites), PILOT["defensive"],
                             BAND_SHAPES[PILOT["bands"]])
    pilot_difference = float(np.max(np.abs(pilot_check - pilot_tilt.ratio) / pilot_tilt.ratio))
    del pilot_check
    print(f"[tilt] bands and pilot mixture in {time.perf_counter() - start:.0f} s; formula difference "
          f"{pilot_difference:.2e}", flush=True)
    receipt: dict[str, Any] = {
        "script": "verification/python/sst_parametric_importance_rainfall.py", "master_seed": MASTER_SEED,
        "generator": "PCG64 (stochastics.random.generator), streams ParametricImportance:<mode>:<stage>",
        "catalog_fingerprint": binding.catalog.content_fingerprint,
        "depth_table": binding.table.context_fingerprint, "pairs": int(binding.nominal.size),
        "sub_basins": binding.names, "aeps": list(AEPS), "sizes": list(SIZES), "replicates": REPLICATES,
        "bins": BINS, "ffrd_years": FFRD_YEARS, "tenfold_events": TENFOLD_EVENTS, "similar": SIMILAR,
        "grid": {"defensive": list(DEFENSIVE), "band_shapes": {k: list(v) for k, v in BAND_SHAPES.items()},
                 "minimax_iterations": MINIMAX_ITERATIONS},
        "pilot_tilt": {**pilot_tilt.to_dict(), "formula_max_relative_difference": pilot_difference},
        "notes": [
            "One cell holds every event: rainfall does not depend on the record water year.",
            "The Poisson modes are stratified on the event law (fixed-quota-event strata) and annualized through the "
            "Poisson link; the annual mode keeps the study's 40 annual bins (identity link).",
            "pot-poisson: the catalog's below-threshold events enter the importance estimates as their exact rate "
            "(a finite catalog sum); the importance budgets are parent events. The naive runs draw them.",
            "The naive Poisson runs are 2,000 synthetic years (about 20,000 events, the FFRD baseline itself); the "
            "naive annual run is 20,000 years (20,000 events).",
            "Sub-basin depths are the FFT 72-hour pair depths scaled by target / D_j, D_j the FFT basin depth.",
        ],
        "modes": {},
    }
    if args.merge is not None:
        earlier = json.loads(args.merge.read_text(encoding="utf-8"))
        receipt["modes"] = earlier["modes"]
        receipt["seconds_earlier"] = earlier.get("seconds", 0.0) + earlier.get("seconds_earlier", 0.0)
    for key in args.modes:
        if free_gb() < 6.0:
            raise MemoryError(f"Only {free_gb():.1f} GB free before {key}.")
        receipt["modes"][key] = run_mode(key, binding, bands, pilot_tilt, args)
        write_json(args.out / "progress.json", receipt)
    receipt["seconds"] = time.perf_counter() - began
    write_json(args.out / "result.json", receipt)
    if not args.smoke:
        write_json(args.receipt, receipt)
    print(f"[done] {receipt['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
