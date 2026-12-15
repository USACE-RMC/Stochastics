"""Build a GROW domain: walls, a similarity surface, a region of influence grown from the basin and its heterogeneity test.

GROW (homogeneous region growth) decides which placements of a basin belong to its storm-transposition domain. It follows
Hosking and Wallis (1997): screen the sites, form the region from site characteristics, test the region formed with the
heterogeneity measure, fit the regional distribution. The region is grown round one target, the basin, as a region of
influence (Burn 1990), and the limits storm transposition sets apply first.

1. **Sites and samples.** A site is a placement on a lattice anchored at the basin (``Settings.lattice_km``). Its sample is
   the annual-maximum 72-hour basin-average depth of its exceedance table (``exceedances.Sites``).
2. **Hard limits.** A placement with more than ``share`` of its footprint across a hard barrier is behind a wall
   (``layout.presumed_alike``): it is never a candidate and no path passes through it. With normalized depths, a site whose
   normalization ratio on the catalog's normal grid lies beyond ``ratio_cap`` (or one over it) is not a candidate either.
3. **Similarity.** Each remaining site's storms are set against the basin's by season, width, wettest-day share, level and,
   where given, elevation, each in units of its tolerance and smoothed over ``smoothing_areas`` basin areas
   (``similarity.surface``). A site whose dissimilarity, the largest of these, is above 1 is not a candidate.
4. **Growth.** The candidates join by cost distance from the reference disc (``similarity.join_order``): nearest first,
   through storms like the basin's before storms less like them, round walls and never through them. A soft barrier
   lengthens the way across it (``soft_penalty`` times the share of the footprint across), so the sites across it join
   last and are the first left out when the test asks for a smaller region; it never stops a site from being a
   candidate. The order is a nested family of connected regions, each holding the basin.
5. **Acceptance.** ``rungs`` regions of the family, equal shares of the reachable candidates, are tested from the largest
   down with Hosking and Wallis's ``H1`` on the region's annual maxima (``homogeneity.regional_test``, correlated sites, at
   most ``homogeneity_sites`` sites, every region thinned as the largest is), down to the first with
   ``H1 < h_accept`` (1: acceptably homogeneous). Between that region and the one refused before it the edge is placed by
   ``refinements`` bisections. The **domain** is the largest region accepted; the **envelope** is the largest tested with
   ``H1 < h_envelope`` (2: not definitely heterogeneous). When no region passes, the domain is the reference disc and the
   record says so. ``H1`` chooses the domain, so the domain's own ``H1`` is low by construction: ``selection`` reads it
   again against homogeneous worlds run through the same ``search``, and the record carries that value beside it.
6. **The domain's placements.** Every placement of the native grid takes the answer of its nearest lattice site, a
   placement behind a wall is left out, and the reference disc (one basin area of placements nearest the basin) is
   always in. The result is the 8-connected component that holds the basin's own placement.
7. **Screen and report.** The discordancy ``D_i`` of the whole candidate region's tested sites, and of the domain's, is
   reported with ``H1``, ``H2``, ``H3`` and ``Z``; no site is removed on ``D_i`` alone (Hosking and Wallis, section 3.2).
8. **The regional parent** is the GEV fitted to the domain's regional L-moment ratios. Its bounds come from simulated
   regions (``homogeneity.growth_bounds``) of the domain's sites one basin side apart (``bound_sites``), whose
   footprints do not overlap, joined by a t copula: the correlation from Kendall's tau, the degrees of freedom by
   pairwise likelihood. The simulated ratios of estimate to truth are applied to the whole domain's curve. A domain
   too small to hold a second such site is simulated as the basin's own site alone.
9. **Stability.** The rule is run again on subsamples of whole water years (``subsample`` of them, drawn without
   replacement, so no year is tied): each placement's **membership** is the share of subsamples whose domain holds it.

Each direction's edge says what set it: a wall, a tolerance (and which), the ratio cap, ``H1`` at a soft barrier (the
sites left out there lie across it), ``H1`` elsewhere, or the edge of the data. The hand-drawn domain of a study is never an input; ``record`` takes one only to draw it on a map.
``record`` writes the build as the plain dictionary a report reads.

The settings ``walls`` and ``similarity`` switch the hard limits and the similarity surface off. They exist to show what
each constrains; a study leaves them on.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from stochastics.random import generator
from stochastics.domain.grow import homogeneity
from stochastics.domain.grow import layout as layout_mod
from stochastics.domain.grow import similarity
from stochastics.domain.grow.exceedances import Sites

__all__ = ["AEPS", "BUFFER_SCOPES", "DOMAIN_BUILD_FORMAT", "DOMAIN_BUILD_VERSION", "MIN_REFERENCE_SITES", "MIN_TEST_SITES", "PARENT_FAMILY",
           "SECTOR_NAMES", "DomainBuild", "Prepared", "Rule", "Settings", "bound_sites", "bound_spacing", "buffer_barrier", "build", "evaluate",
           "finite_or_none", "prepare",
           "record", "rule", "search", "selection"]

AEPS = np.array([0.1, 0.02, 0.01])
"""The annual exceedance probabilities the parent is reported at."""

DOMAIN_BUILD_FORMAT = "stochastics.domain-build"
"""The format identifier of a domain-build record (``record``, and the SLAM record of ``stochastics.recipe.study``)."""

DOMAIN_BUILD_VERSION = "2.0"
"""The record's version. 2.0 is the region-of-influence build: its ``candidates``, ``ladder``, ``envelope``, ``screen`` and
``similarity`` blocks replace the scan's ``cuts`` and the crossing's ``crossing`` of the 1.x records, and its ``edges`` name
what set each direction's edge."""

SECTOR_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
"""The eight bearing sectors from the basin, north first, clockwise."""

MIN_REFERENCE_SITES = 4
"""The fewest lattice sites the reference disc must hold: below it the basin is too small for its lattice and its own
storms cannot be read; ``prepare`` refuses it (use a finer lattice)."""

MIN_TEST_SITES = 7
"""The fewest sites a region is tested on. A smaller region is recorded as untested and is not accepted on a test."""

PARENT_FAMILY = "GEV"
"""The regional parent's family: the annual law of a Poisson process of generalized Pareto exceedances."""

BUFFER_SCOPES = ("local", "global")
"""How the barrier is opened to hold the basin: only at the basin, or along its whole length."""

_REASONS = ("wall", "ratio cap", "tolerance: season", "tolerance: width", "tolerance: day_share", "tolerance: level", "tolerance: elevation",
            "H1 at the soft barrier", "unreachable", "H1", "data edge")
"""What can set an edge, in the order ties are broken."""


@dataclass(frozen=True)
class Settings:
    """The settings of a GROW build.

    Parameters
    ----------
    share : float, default 0.10
        The largest share of a footprint across a hard barrier.
    normalized : bool, default True
        Whether the catalog's depths are normalized (iso-percentile). The level is then the normal grid's normalization
        ratio (``prepare``'s ``ratio``), held by ``ratio_cap``, and is not read without that ratio; raw, it is the mean
        annual maximum, held by ``tolerance_level``.
    ratio_cap : float or None, default 1.25
        The largest normalization ratio of a candidate, and one over the smallest; None sets no cap.
    tolerance_season : float, default 0.10
        The largest share of storms in other months.
    tolerance_width : float, default 1.25
        The largest ratio of storm correlation lengths.
    tolerance_day_share : float, default 0.10
        The largest difference in the wettest day's share of the 72-hour depth.
    tolerance_level : float, default 1.10
        The largest ratio of mean annual maxima, for raw depths.
    tolerance_elevation_m : float, default 500.0
        The largest difference in mean footprint elevation, where elevations are given.
    soft_penalty : float, default 1.0
        What a footprint wholly across a soft barrier adds to the dissimilarity the order of joining reads: with 1, a
        kilometre across a soft barrier counts as two. It never stops a site from being a candidate.
    smoothing_areas : float, default 2.0
        The basin areas of the disc each characteristic is averaged over.
    rungs : int, default 12
        The regions tested: equal shares of the reachable candidates.
    refinements : int, default 3
        Bisections between the last region refused and the first accepted, which place the edge to within
        ``1 / (rungs * 2 ** refinements)`` of the reachable candidates.
    h_accept : float, default 1.0
        The domain is the largest region with ``H1`` below this.
    h_envelope : float, default 2.0
        The envelope is the largest region with ``H1`` below this.
    homogeneity_sites : int, default 100
        The most sites a region is tested on (``similarity.thinned_sites``). The largest region sets the thinning; a
        smaller region is tested on the same thinned sites, and on finer ones only below half this number.
    homogeneity_simulations : int, default 500
        Simulated regions behind ``H`` and ``Z``, and behind the parent's bounds.
    sampling_resamples : int, default 100
        Subsamples of whole water years behind the membership.
    subsample : float, default 0.8
        The share of the water years each subsample holds.
    lattice_km : float, default 8.0
        The site spacing: a whole number of grid cells, the sites being ``layout.lattice`` at that step.
    sectors : int, default 8
        Bearing sectors the edges are reported by.
    walls : bool, default True
        False ignores the hard barrier and the ratio cap.
    similarity : bool, default True
        False ignores the similarity surface and the soft barrier.
    master_seed : int, default 0
        The study's seed; every draw is a named stream of it.
    """

    share: float = 0.10
    normalized: bool = True
    ratio_cap: float | None = 1.25
    tolerance_season: float = 0.10
    tolerance_width: float = 1.25
    tolerance_day_share: float = 0.10
    tolerance_level: float = 1.10
    tolerance_elevation_m: float = 500.0
    soft_penalty: float = 1.0
    smoothing_areas: float = 2.0
    rungs: int = 12
    refinements: int = 3
    h_accept: float = 1.0
    h_envelope: float = 2.0
    homogeneity_sites: int = 100
    homogeneity_simulations: int = 500
    sampling_resamples: int = 100
    subsample: float = 0.8
    lattice_km: float = 8.0
    sectors: int = 8
    walls: bool = True
    similarity: bool = True
    master_seed: int = 0

    def __post_init__(self) -> None:
        """Refuse a setting out of range."""
        if not 0.0 <= float(self.share) <= 1.0:
            raise ValueError(f"share must lie in [0, 1]; got {self.share!r}.")
        if not float(self.h_accept) <= float(self.h_envelope):
            raise ValueError(f"h_accept ({self.h_accept:g}) must not exceed h_envelope ({self.h_envelope:g}).")
        if int(self.rungs) < 1 or int(self.refinements) < 0:
            raise ValueError(f"rungs must be at least 1 and refinements at least 0; got {self.rungs!r} and {self.refinements!r}.")
        if int(self.homogeneity_sites) < MIN_TEST_SITES:
            raise ValueError(f"homogeneity_sites must be at least {MIN_TEST_SITES}; got {self.homogeneity_sites!r}.")
        if not 0.0 < float(self.subsample) < 1.0:
            raise ValueError(f"subsample must lie strictly between 0 and 1; got {self.subsample!r}.")
        if not (float(self.smoothing_areas) > 0.0 and float(self.soft_penalty) >= 0.0):
            raise ValueError("smoothing_areas must be positive and soft_penalty not negative.")
        self.tolerances()

    def tolerances(self) -> similarity.Tolerances:
        """Return the tolerances these settings hold.

        Returns
        -------
        similarity.Tolerances
            The tolerances; no ratio cap where ``walls`` is off.
        """
        return similarity.Tolerances(season=float(self.tolerance_season), width=float(self.tolerance_width), day_share=float(self.tolerance_day_share),
                                     level=float(self.tolerance_level), ratio_cap=self.ratio_cap if self.walls else None,
                                     elevation_m=float(self.tolerance_elevation_m))


def buffer_barrier(units, watershed, cell_size: float, *, scope: str = "local") -> tuple[object, float]:
    """Return the barrier opened to hold the whole watershed, and the buffer applied.

    ``local`` (the default) unions the units with the watershed grown by one cell, so the barrier opens only where the basin
    crosses it: a basin with a lobe across its own divide does not move the divide anywhere else. ``global`` grows the whole
    barrier by the watershed's furthest boundary point outside it plus one cell, which moves every stretch of the barrier
    by that distance; it is kept as an option, and the buffer it applies is returned so a record can report it.

    Parameters
    ----------
    units : shapely.Geometry
        The barrier's units, merged (``barrier.read_units``).
    watershed : shapely.Geometry
        The basin's outline, in the same coordinates.
    cell_size : float
        One grid cell, in the same length unit.
    scope : {"local", "global"}, default "local"
        Where the barrier is opened.

    Returns
    -------
    tuple
        ``(buffered, buffer)``: the opened barrier, and the distance it was grown by (one cell for ``local``; the
        watershed's furthest point outside the units plus one cell for ``global``).

    Raises
    ------
    ValueError
        If ``scope`` is not one of ``BUFFER_SCOPES`` or ``cell_size`` is not positive.
    """
    import shapely

    if scope not in BUFFER_SCOPES:
        raise ValueError(f"scope must be one of {BUFFER_SCOPES}; got {scope!r}.")
    if not float(cell_size) > 0:
        raise ValueError(f"cell_size must be positive; got {cell_size!r}.")
    if scope == "local":
        return units.union(watershed.buffer(float(cell_size))), float(cell_size)
    outside = shapely.points(shapely.get_coordinates(watershed.boundary))
    buffer = float(max(0.0, shapely.distance(units, outside).max())) + float(cell_size)
    return units.buffer(buffer), buffer


@dataclass
class Prepared:
    """What every run of the rule on a layout shares: the geometry, the walls, the smoothing and the yearly sums.

    Instances are built by ``prepare``.

    Parameters
    ----------
    layout : layout.Layout
        The placements; its spill share is read against the hard barrier.
    sites : Sites
        The lattice sites' tables.
    settings : Settings
        The settings.
    within, reference, home : numpy.ndarray
        Per placement: within the walls and connected to the basin, the reference disc, and the basin's own placement.
    sector : numpy.ndarray
        Per placement: the bearing sector.
    rows, columns : numpy.ndarray
        Per site: whole lattice coordinates from the basin.
    site_within, site_reference : numpy.ndarray
        Per site: within the walls, and in the reference disc.
    site_of : numpy.ndarray
        Per placement: the index of its nearest lattice site, -1 where that lattice point is not a site.
    home_site : int
        The site at the basin's own placement.
    weights : scipy.sparse matrix
        The smoothing weights over the sites within the walls.
    summaries : similarity.Summaries
        The sites' yearly sums.
    ratio, soft_spill, elevation_m : numpy.ndarray or None
        Per site: the normal grid's normalization ratio, the footprint share across a soft barrier, and the mean elevation.
    basin_area_km2 : float
        The basin's area.
    """

    layout: layout_mod.Layout
    sites: Sites
    settings: Settings
    within: np.ndarray
    reference: np.ndarray
    home: np.ndarray
    sector: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    site_within: np.ndarray
    site_reference: np.ndarray
    site_of: np.ndarray
    home_site: int
    weights: object
    summaries: similarity.Summaries
    ratio: np.ndarray | None
    soft_spill: np.ndarray | None
    elevation_m: np.ndarray | None
    basin_area_km2: float


@dataclass
class Rule:
    """One run of the rule on a set of water years.

    Parameters
    ----------
    surface : similarity.Surface
        The sites' distances from the basin.
    candidate : numpy.ndarray
        Per site: within every wall and tolerance.
    order : numpy.ndarray
        The reachable candidates in the order they join.
    cost : numpy.ndarray
        Per site: the cost distance from the reference disc, km.
    ladder : list of dict
        The regions tested, in the order tested (the rungs largest first, then the bisections): ``sites``, ``share`` of
        the reachable candidates, ``tested`` sites and their ``thinning``, ``refined`` (a bisection), ``h1``, ``h2``,
        ``h3``, ``z`` and ``discordant``; ``h1`` None for a region too small to test or one the simulation could not fit.
    domain_size, envelope_size : int
        The sites of the domain and of the envelope along ``order``.
    accepted : bool
        Whether a tested region passed ``h_accept``; False where the domain is the reference disc by default.
    site_keep, site_envelope : numpy.ndarray
        Per site: in the domain, in the envelope.
    keep, envelope : numpy.ndarray
        Per placement: the domain, the envelope.
    test : homogeneity.RegionalTest or None
        The accepted region's test.
    screen : homogeneity.RegionalTest or None
        The whole reachable region's test.
    tested_sites, screen_sites : numpy.ndarray
        The site indices those two tests read.
    selection : dict or None
        The search read against homogeneous worlds run through the same search (``selection``); None where it was not asked
        for or the family cannot be simulated.
    """

    surface: similarity.Surface
    candidate: np.ndarray
    order: np.ndarray
    cost: np.ndarray
    ladder: list
    domain_size: int
    envelope_size: int
    accepted: bool
    site_keep: np.ndarray
    site_envelope: np.ndarray
    keep: np.ndarray
    envelope: np.ndarray
    test: object = None
    screen: object = None
    tested_sites: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    screen_sites: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    selection: dict | None = None


@dataclass
class DomainBuild:
    """A built GROW domain.

    Parameters
    ----------
    keep : numpy.ndarray
        Booleans per native placement: the domain.
    region : stochastics.geometry.placements.ValidPlacementRegion
        The domain's placements, for the catalog.
    envelope : numpy.ndarray
        Booleans per native placement: the largest region not definitely heterogeneous.
    within : numpy.ndarray
        The placements within the walls.
    reference : numpy.ndarray
        The reference disc.
    rule : Rule
        The rule on the whole record.
    membership : numpy.ndarray
        Per placement, the share of the year subsamples whose domain holds it; all NaN with no subsample.
    edges : list of dict
        Per sector: what set the edge, the counts behind that, the edge distance and its spread over the subsamples.
    parent : dict
        The regional growth factors and their bounds.
    homogeneity : dict or None
        ``H1``, ``H2``, ``H3``, ``Z`` and the discordant sites of the domain's tested sites; None where it is too small.
    screen : dict or None
        The same of the whole reachable candidate region.
    settings : Settings
        The settings.
    subsamples : int, default 0
        The year subsamples behind the membership.
    """

    keep: np.ndarray
    region: object
    envelope: np.ndarray
    within: np.ndarray
    reference: np.ndarray
    rule: Rule
    membership: np.ndarray
    edges: list
    parent: dict
    homogeneity: dict | None
    screen: dict | None
    settings: Settings
    subsamples: int = 0


def _site_array(name: str, values, sites: Sites, layout: layout_mod.Layout) -> np.ndarray | None:
    """Return a per-site array given per site or per placement, or None."""
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    if array.shape == (sites.size,):
        return array
    if array.shape == (layout.count,):
        return array[np.asarray(sites.placement, dtype=np.int64)]
    raise ValueError(f"{name} must hold one value per site ({sites.size}) or per placement ({layout.count}); got shape {array.shape}.")


def prepare(layout: layout_mod.Layout, sites: Sites, basin_area_km2: float, settings: Settings | None = None, *,
            ratio: np.ndarray | None = None, soft_spill: np.ndarray | None = None, elevation_m: np.ndarray | None = None) -> Prepared:
    """Prepare a layout for its runs of the rule: the walls, the reference disc, the lattice and the smoothing.

    Parameters
    ----------
    layout : layout.Layout
        Every placement on the search grid, with its spill share against the hard barrier (zero everywhere where the
        study names none).
    sites : Sites
        The lattice sites' tables; ``sites.placement`` holds their layout indices.
    basin_area_km2 : float
        The basin's area.
    settings : Settings, optional
        The settings. Default ``Settings()``.
    ratio : numpy.ndarray, optional
        The normalization ratio of a normal grid, per site or per placement: the basin's footprint-mean normal over the
        placement's, 1 at the basin. Read only with normalized depths; without it no level and no ratio cap is read.
    soft_spill : numpy.ndarray, optional
        The share of each footprint across a soft barrier, per site or per placement.
    elevation_m : numpy.ndarray, optional
        The mean elevation of each footprint, per site or per placement.

    Returns
    -------
    Prepared
        The shared state.

    Raises
    ------
    ValueError
        If a site is off the lattice of ``settings.lattice_km`` (``layout.lattice``), the reference disc holds fewer than
        ``MIN_REFERENCE_SITES`` lattice sites, the tables hold no site at the basin's own placement, or a per-site array
        has another length.
    """
    settings = settings or Settings()
    within = layout_mod.presumed_alike(layout, settings.share) if settings.walls else layout_mod.connected(layout, np.ones(layout.count, dtype=bool))
    home = np.zeros(layout.count, dtype=bool)
    home[layout.home] = True
    d_home = layout_mod.geodesic_km(layout, within, home)
    reference = layout_mod.reference_disc(layout, d_home, basin_area_km2)
    ni = np.asarray(sites.placement, dtype=np.int64)
    step = layout_mod.lattice_step(settings.lattice_km, layout.cell_km)
    rows, columns = similarity.lattice_coordinates(layout.row_shift, layout.column_shift, layout.home, ni, step)
    site_within, site_reference = within[ni], reference[ni]
    if int(site_reference.sum()) < MIN_REFERENCE_SITES:
        raise ValueError(f"The basin's reference disc holds {int(site_reference.sum())} lattice sites, fewer than "
                         f"{MIN_REFERENCE_SITES}: a {basin_area_km2:g} km2 basin is too small for a {settings.lattice_km:g} km "
                         "lattice; give sites on a finer lattice.")
    radius_steps = math.sqrt(settings.smoothing_areas * float(basin_area_km2) / math.pi) / settings.lattice_km
    weights = similarity.smoothing(rows, columns, radius_steps, site_within)
    # Each placement's nearest lattice point, and the site there.
    lr = np.rint((layout.row_shift - layout.row_shift[layout.home]) / step).astype(np.int64)
    lc = np.rint((layout.column_shift - layout.column_shift[layout.home]) / step).astype(np.int64)
    r0, c0 = min(int(rows.min()), int(lr.min())), min(int(columns.min()), int(lc.min()))
    raster = np.full((max(int(rows.max()), int(lr.max())) - r0 + 1, max(int(columns.max()), int(lc.max())) - c0 + 1), -1, dtype=np.int64)
    raster[rows - r0, columns - c0] = np.arange(ni.size)
    site_of = raster[lr - r0, lc - c0]
    if site_of[layout.home] < 0:
        raise ValueError("The tables hold no site at the basin's own placement; build them on the lattice anchored at the basin (layout.lattice).")
    return Prepared(layout, sites, settings, within, reference, home, layout_mod.sector_of(layout, settings.sectors), rows, columns,
                    site_within, site_reference, site_of, int(site_of[layout.home]), weights, similarity.Summaries.of(sites),
                    _site_array("ratio", ratio, sites, layout), _site_array("soft_spill", soft_spill, sites, layout),
                    _site_array("elevation_m", elevation_m, sites, layout), float(basin_area_km2))


def _placements(prepared: Prepared, site_keep: np.ndarray) -> np.ndarray:
    """Return the native placements of a set of sites: each takes its nearest site's answer, within the walls, with the reference disc."""
    p = prepared
    keep = (p.site_of >= 0) & site_keep[np.maximum(p.site_of, 0)] & p.within
    return layout_mod.connected(p.layout, keep | p.reference)


def _test(prepared: Prepared, members: np.ndarray, maxima: np.ndarray, seed: int, level: int | None = None):
    """Return a region's thinned sites, their thinning level and their regional test, or None where it cannot be run."""
    s = prepared.settings
    chosen, stride = similarity.thinned_sites(prepared.rows, prepared.columns, members, s.homogeneity_sites, level=level,
                                              floor=max(MIN_TEST_SITES, s.homogeneity_sites // 2))
    if chosen.size < MIN_TEST_SITES:
        return chosen, stride, None
    try:
        test = homogeneity.regional_test(maxima[chosen], simulations=s.homogeneity_simulations, correlated=True, seed=seed,
                                         on_unfitted="drop")
    except (ValueError, ArithmeticError, RuntimeError):
        return chosen, stride, None
    # A measure that is not a number says nothing of the region: it is a test that could not be run, not a refusal.
    return chosen, stride, test if math.isfinite(test.h1) else None


def _measures(test, sites: int) -> dict | None:
    """Return a regional test as record values, or None."""
    if test is None:
        return None
    measured = np.asarray(test.discordancy, dtype=float)
    finite = measured[np.isfinite(measured)]
    critical = homogeneity.discordancy_critical(max(1, finite.size))
    return {"sites": int(sites), "h1": float(test.h1), "h2": float(test.h2), "h3": float(test.h3),
            "z": {k: float(v) for k, v in test.z.items()}, "discordant": int((finite > critical).sum()),
            "discordancy_critical": float(critical), "regional": [float(v) for v in test.regional], "fallback": test.fallback}


def search(sizes, h1, *, h_accept: float, h_envelope: float, refinements: int) -> tuple[int | None, int | None]:
    """Walk a family of nested regions from the largest and return the sizes of the domain and of the envelope.

    The regions are tested in the order given until one reads ``H1`` below ``h_accept``. Between that region and the last
    one refused, the edge is then found by bisection. The envelope is the largest region tested with ``H1`` below
    ``h_envelope``. The rule and its replay in simulated worlds (``selection``) both walk through this function, so the
    replay repeats the search exactly.

    A region that cannot be tested is read two ways, both towards the smaller domain. On the ladder it is passed over:
    it is neither accepted nor the region the bisection starts from, and the walk goes on to the next smaller one. In a
    bisection it counts as refused, so the edge moves towards the accepted region.

    Parameters
    ----------
    sizes : sequence of int
        The ladder's region sizes, largest first.
    h1 : callable
        ``h1(size, refined)`` returns the region's ``H1``, or None where it cannot be tested; ``refined`` marks a bisection.
    h_accept, h_envelope : float
        The acceptance values of the domain and of the envelope.
    refinements : int
        The bisections.

    Returns
    -------
    tuple
        ``(domain, envelope)``: the sizes, each None where no region tested passed.

    Examples
    --------
    >>> values = {100: 2.4, 75: 1.3, 50: 0.2, 62: 0.7, 68: 1.1, 65: 0.9}
    >>> search([100, 75, 50, 25], lambda size, refined: values[size], h_accept=1.0, h_envelope=2.0, refinements=3)
    (65, 75)
    """
    domain = envelope = failed = None
    for size in sizes:
        value = h1(int(size), False)
        if value is None:
            continue
        if envelope is None and value < h_envelope:
            envelope = int(size)
        if value < h_accept:
            domain = int(size)
            break
        failed = int(size)                                          # the smallest region tested that is not accepted
    if domain is not None and failed is not None:
        for _ in range(int(refinements)):
            middle = (domain + failed) // 2
            if middle <= domain or middle >= failed:
                break
            value = h1(middle, True)
            if value is not None and value < h_accept:
                domain = middle
            else:
                failed = middle
            if value is not None and value < h_envelope:
                envelope = max(envelope or 0, middle)
    return domain, envelope


def selection(prepared: Prepared, order: np.ndarray, sizes, maxima: np.ndarray, level: int | None, domain_size: int | None,
              observed: float | None, seed: int) -> dict | None:
    """Return the search read against homogeneous worlds run through the same search.

    ``H1`` chooses the domain, so the domain's own ``H1`` is below ``h_accept`` by construction and is not the ``H1`` of a
    region fixed in advance. Here the whole family (every region the search can test, on the sites it would test them on)
    is simulated homogeneous (``homogeneity.nested_null``), with the sites' correlation shrunk toward its distance law, and
    ``search`` is run in each world. Three things are read from those worlds:

    - ``whole_kept``, the share that keep the largest region: one less the chance that a homogeneous family is cut;
    - ``cut_p``, the share whose domain is no larger than the one found: how often a homogeneous family is cut this far;
    - ``h1_selected``, the domain's ``H1`` as a normal score of its rank among the worlds' own selected ``H1`` (a world
      that accepts no region ranks above every value). Under a homogeneous family it is standard normal whatever the
      search did, so Hosking and Wallis's readings of 1 and 2 apply to it as they do to the ``H1`` of one region.

    Parameters
    ----------
    prepared : Prepared
        The layout's shared state.
    order : numpy.ndarray
        The reachable candidates in the order they join.
    sizes : sequence of int
        The ladder's sizes, largest first.
    maxima : numpy.ndarray
        The sites' annual maxima on the years of the run.
    level : int or None
        The thinning level of the family's largest region.
    domain_size : int or None
        The size the search accepted on the record; None where it accepted none.
    observed : float or None
        That region's ``H1``.
    seed : int
        The seed of the simulated worlds.

    Returns
    -------
    dict or None
        ``worlds``, ``regions``, ``sites``, ``whole_kept``, ``none_accepted``, ``null_h1_mean``, ``cut_p`` and
        ``h1_selected``; None where the largest region cannot be tested or the family cannot be simulated.
    """
    from pynumerics.distributions import standard_z

    p, s = prepared, prepared.settings
    sizes = [int(size) for size in sizes]
    floor = max(MIN_TEST_SITES, s.homogeneity_sites // 2)
    tested = {}
    for size in similarity.search_sizes(sizes, s.refinements):
        chosen, _ = similarity.thinned_sites(p.rows, p.columns, order[:size], s.homogeneity_sites, level=level, floor=floor)
        if chosen.size >= MIN_TEST_SITES:
            tested[size] = chosen
    if not sizes or sizes[0] not in tested:
        return None
    union = np.unique(np.concatenate(list(tested.values())))
    ordered = [sizes[0]] + [size for size in tested if size != sizes[0]]
    x, y = p.columns[union] * s.lattice_km, p.rows[union] * s.lattice_km
    apart = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    try:
        dependence, _ = homogeneity.shrunk_correlation(maxima[union], x, y, float(apart[apart > 0].min()))
        worlds = homogeneity.nested_null(maxima[union], [np.searchsorted(union, tested[size]) for size in ordered],
                                         correlation=dependence, simulations=max(20, s.homogeneity_simulations), seed=seed)
    except (ValueError, ArithmeticError, RuntimeError):
        return None
    column = {size: k for k, size in enumerate(ordered)}
    count = worlds.shape[0]
    chosen_size, chosen_h1 = np.zeros(count, dtype=np.int64), np.full(count, np.inf)
    for w in range(count):
        def h1(size: int, refined: bool, row=worlds[w]):
            value = row[column[size]] if size in column else np.nan
            return float(value) if np.isfinite(value) else None

        found, _ = search(sizes, h1, h_accept=s.h_accept, h_envelope=s.h_envelope, refinements=s.refinements)
        if found is not None:
            chosen_size[w], chosen_h1[w] = found, worlds[w, column[found]]
    accepted = np.isfinite(chosen_h1)
    out = {"worlds": int(count), "regions": len(ordered), "sites": int(union.size), "whole_kept": float((chosen_size == sizes[0]).mean()),
           "none_accepted": float((~accepted).mean()), "null_h1_mean": float(chosen_h1[accepted].mean()) if accepted.any() else None,
           "cut_p": None, "h1_selected": None}
    if domain_size is not None and observed is not None and np.isfinite(observed):
        out["cut_p"] = float((chosen_size <= int(domain_size)).mean())
        rank = (chosen_h1 < observed).sum() + 0.5 * (chosen_h1 == observed).sum()
        out["h1_selected"] = float(standard_z(float((rank + 0.5) / (count + 1))))
    return out


def rule(prepared: Prepared, years_index: np.ndarray | None = None, *, seed: int | None = None, selected: bool = False) -> Rule:
    """Run the rule on a set of water years: the surface, the order, the ladder of regions and the domain.

    Parameters
    ----------
    prepared : Prepared
        The layout's shared state.
    years_index : numpy.ndarray, optional
        Water-year positions; default every year.
    seed : int, optional
        The seed of the simulated regions; default the settings' master seed.
    selected : bool, default False
        Whether the search is also read against homogeneous worlds run through it (``selection``).

    Returns
    -------
    Rule
        The surface, the candidates, the order, the regions tested and the domain.
    """
    p, s = prepared, prepared.settings
    master = s.master_seed if seed is None else int(seed)
    years = np.arange(p.summaries.year_count) if years_index is None else np.asarray(years_index, dtype=np.int64)
    found = similarity.surface(p.summaries.readings(years), p.weights, p.home_site, p.site_within, p.summaries.lags_km, s.tolerances(),
                               normalized=s.normalized, ratio=p.ratio, elevation_m=p.elevation_m,
                               soft_spill=p.soft_spill if s.similarity else None, soft_penalty=s.soft_penalty, active=s.similarity)
    with np.errstate(invalid="ignore"):
        candidate = p.site_within & (found.total <= 1.0 + 1e-12)
    order, cost = similarity.join_order(p.rows, p.columns, candidate, p.site_reference, found.joining, s.lattice_km)
    floor = int(p.site_reference.sum())
    maxima = p.summaries.maxima[:, years]
    ladder, level, tests = [], None, {}
    sizes = similarity.ladder_sizes(order.size, floor, s.rungs)

    def tested(size: int, refined: bool):
        # Every region is thinned from the level of the family's largest, so its tested sites depend on the region alone.
        nonlocal level
        chosen, used, test = _test(p, order[:size], maxima, master, level)
        if level is None:
            level = used
        entry = {"sites": int(size), "share": float(size / max(1, order.size)), "tested": int(chosen.size), "thinning": int(used),
                 "refined": refined}
        entry.update({"h1": None, "h2": None, "h3": None, "z": None, "discordant": None} if test is None else
                     {k: v for k, v in _measures(test, chosen.size).items() if k in ("h1", "h2", "h3", "z", "discordant")})
        ladder.append(entry)
        tests[size] = (chosen, test)
        return None if test is None else float(test.h1)

    domain_size, envelope_size = search(sizes, tested, h_accept=s.h_accept, h_envelope=s.h_envelope, refinements=s.refinements)
    screen_sites, screen = tests[sizes[0]]
    accepted_sites, accepted_test = tests[domain_size] if domain_size is not None else (np.zeros(0, dtype=np.int64), None)
    read = (selection(p, order, sizes, maxima, level, domain_size, None if accepted_test is None else float(accepted_test.h1), master)
            if selected else None)
    accepted = domain_size is not None
    if domain_size is None:
        domain_size = floor
    if envelope_size is None:
        envelope_size = domain_size
    site_keep = np.zeros(p.rows.size, dtype=bool)
    site_keep[order[:domain_size]] = True
    site_keep |= p.site_reference
    site_envelope = np.zeros(p.rows.size, dtype=bool)
    site_envelope[order[:envelope_size]] = True
    site_envelope |= site_keep
    return Rule(found, candidate, order, cost, ladder, int(domain_size), int(envelope_size), accepted, site_keep, site_envelope,
                _placements(p, site_keep), _placements(p, site_envelope), accepted_test, screen, accepted_sites, screen_sites, read)


def _reasons(prepared: Prepared, found: Rule) -> list[dict]:
    """Return, per sector, what set the domain's edge and how far the domain reaches."""
    from scipy import ndimage

    p, s = prepared, prepared.settings
    r0, c0 = int(p.rows.min()) - 1, int(p.columns.min()) - 1
    shape = (int(p.rows.max()) - r0 + 2, int(p.columns.max()) - c0 + 2)
    index = np.full(shape, -1, dtype=np.int64)
    index[p.rows - r0, p.columns - c0] = np.arange(p.rows.size)
    domain = np.zeros(shape, dtype=bool)
    domain[p.rows - r0, p.columns - c0] = found.site_keep
    frontier = ndimage.binary_dilation(domain, structure=np.ones((3, 3), dtype=bool)) & ~domain
    fr, fc = np.nonzero(frontier)
    site = index[fr, fc]
    held = np.maximum(site, 0)
    names = list(found.surface.parts)
    leading = found.surface.leading()
    part_max = np.zeros(p.rows.size)
    for name in names:
        part_max = np.fmax(part_max, np.where(np.isfinite(found.surface.parts[name]), found.surface.parts[name], 0.0))
    in_order = np.zeros(p.rows.size, dtype=bool)
    in_order[found.order] = True
    reason = np.empty(site.size, dtype=object)
    for k in range(site.size):
        i = int(held[k])
        if site[k] < 0:
            reason[k] = "data edge"
        elif not p.site_within[i]:
            reason[k] = "wall"
        elif not found.candidate[i] and part_max[i] > 1.0 + 1e-12 and leading[i] >= 0:
            name = names[int(leading[i])]
            reason[k] = "ratio cap" if (name == "level" and s.normalized) else f"tolerance: {name}"
        elif not in_order[i]:
            reason[k] = "unreachable"
        elif s.similarity and p.soft_spill is not None and p.soft_spill[i] > s.share + layout_mod.SHARE_TOLERANCE:
            reason[k] = "H1 at the soft barrier"
        else:
            reason[k] = "H1"
    turn = 2.0 * math.pi / s.sectors
    frontier_sector = np.round(np.arctan2((fc + c0).astype(float), (fr + r0).astype(float)) / turn).astype(np.int64) % s.sectors
    site_sector = np.round(np.arctan2(p.columns.astype(float), p.rows.astype(float)) / turn).astype(np.int64) % s.sectors
    reach = np.hypot(p.rows, p.columns) * s.lattice_km
    edges = []
    for sector in range(s.sectors):
        here = frontier_sector == sector
        counts = {name: int((reason[here] == name).sum()) for name in _REASONS if (reason[here] == name).any()}
        kept = found.site_keep & (site_sector == sector)
        set_by = max(counts, key=lambda name: (counts[name], -_REASONS.index(name))) if counts else "no sites"
        edges.append({"sector": SECTOR_NAMES[sector] if s.sectors == 8 else str(sector), "set_by": set_by, "frontier": counts,
                      "edge_km": float(reach[kept].max()) if kept.any() else None})
    return edges


def _edge_km(prepared: Prepared, site_keep: np.ndarray) -> np.ndarray:
    """Return each sector's farthest kept site from the basin, km; NaN where the sector holds none."""
    p, s = prepared, prepared.settings
    turn = 2.0 * math.pi / s.sectors
    site_sector = np.round(np.arctan2(p.columns.astype(float), p.rows.astype(float)) / turn).astype(np.int64) % s.sectors
    reach = np.hypot(p.rows, p.columns) * s.lattice_km
    return np.array([float(reach[site_keep & (site_sector == k)].max()) if (site_keep & (site_sector == k)).any() else np.nan
                     for k in range(s.sectors)])


def _quantiles(values: np.ndarray) -> list:
    """Return the 5, 50 and 95 % points of the finite values, or Nones."""
    finite = values[np.isfinite(values)]
    return [float(np.quantile(finite, q)) for q in (0.05, 0.5, 0.95)] if finite.size else [None, None, None]


def bound_spacing(prepared: Prepared) -> int:
    """Return the lattice steps between the sites the parent's bounds are simulated on: one basin side, at least one step.

    Parameters
    ----------
    prepared : Prepared
        The shared state.

    Returns
    -------
    int
        ``sqrt(basin area) / lattice_km``, rounded, and at least 1.
    """
    return max(1, int(round(math.sqrt(prepared.basin_area_km2) / prepared.settings.lattice_km)))


def bound_sites(prepared: Prepared, site_keep: np.ndarray) -> np.ndarray:
    """Return a region's sites one basin side apart in rows and columns, counted from the basin's own site.

    A basin-average depth is the mean over a footprint of one basin area, so the footprints of neighbouring lattice
    sites overlap and their annual maxima are in part the same storm cells. Sites one basin side apart
    (``bound_spacing`` lattice steps) have footprints that do not overlap: what joins them is the storms' own extent
    and the year's weather, which is the dependence a copula of the sites is meant to carry. The basin's own site is
    always one of them.

    Parameters
    ----------
    prepared : Prepared
        The shared state.
    site_keep : numpy.ndarray
        Per site: in the region.

    Returns
    -------
    numpy.ndarray
        The indices of the region's sites on that coarser lattice, ascending.
    """
    step = bound_spacing(prepared)
    rows, columns = np.asarray(prepared.rows, dtype=np.int64), np.asarray(prepared.columns, dtype=np.int64)
    return np.flatnonzero(np.asarray(site_keep, dtype=bool) & (rows % step == 0) & (columns % step == 0))


def _parent(prepared: Prepared, found: Rule, maxima: np.ndarray, seed: int, bounds: bool = True) -> dict:
    """Return the domain's regional GEV growth factors, with their simulated bounds where asked."""
    s = prepared.settings
    members = np.flatnonzero(found.site_keep)
    out: dict = {"family": PARENT_FAMILY, "aeps": AEPS.tolist(), "sites": int(members.size), "growth": None, "lower_90": None, "upper_90": None,
                 "rmse": None, "regional": None, "simulated_sites": None, "spacing_km": None, "copula": None, "freedom": None}
    try:
        regional = homogeneity.regional_ratios(homogeneity.site_ratios(maxima[members]))
        out["regional"] = [float(v) for v in regional]
        out["growth"] = homogeneity.growth_curve(PARENT_FAMILY, regional, AEPS).tolist()
    except (ValueError, ArithmeticError, RuntimeError):
        return out
    chosen = bound_sites(prepared, found.site_keep)
    if bounds and chosen.size >= 1:
        try:
            if chosen.size == 1:
                # A domain of about one basin area: one footprint's worth of record, simulated as that site alone.
                copula, freedom = "none", math.inf
                simulated = homogeneity.growth_bounds(maxima[chosen], PARENT_FAMILY, AEPS, simulations=s.homogeneity_simulations, seed=seed)
            else:
                # Sites whose footprints do not overlap, joined by a t copula: a year is large or small at every site together.
                dependence = homogeneity.rank_correlation(maxima[chosen])
                freedom = homogeneity.copula_freedom(maxima[chosen], dependence)
                copula = "gaussian" if math.isinf(freedom) else "t"
                simulated = homogeneity.growth_bounds(maxima[chosen], PARENT_FAMILY, AEPS, simulations=s.homogeneity_simulations, seed=seed,
                                                      correlation=dependence, freedom=freedom)
        except (ValueError, ArithmeticError, RuntimeError):
            return out
        scale = np.asarray(out["growth"]) / simulated.growth          # the bounds' ratios, centred on the whole domain's curve
        out.update({"lower_90": (simulated.lower * scale).tolist(), "upper_90": (simulated.upper * scale).tolist(),
                    "rmse": simulated.rmse.tolist(), "simulated_sites": int(simulated.sites),
                    "spacing_km": float(bound_spacing(prepared) * s.lattice_km), "copula": copula,
                    "freedom": None if math.isinf(freedom) else float(freedom)})
    return out


def evaluate(prepared: Prepared, *, years: np.ndarray | None = None, sampling_resamples: int | None = None,
             seed: int | None = None, parent: bool = True) -> DomainBuild:
    """Build the domain on a set of water years, with its membership, its edges and its parent.

    Parameters
    ----------
    prepared : Prepared
        The layout's shared state.
    years : numpy.ndarray, optional
        The record as positions of water years; default every year once.
    sampling_resamples : int, optional
        Subsamples behind the membership; default the settings'.
    seed : int, optional
        The seed of the simulated regions and the subsamples; default the settings' master seed.
    parent : bool, default True
        False skips the parent's simulated bounds (its growth factors are still fitted).

    Returns
    -------
    DomainBuild
        The domain, its envelope, its edges, its membership and its parent.
    """
    p, s = prepared, prepared.settings
    base = np.arange(p.summaries.year_count) if years is None else np.asarray(years, dtype=np.int64)
    count = s.sampling_resamples if sampling_resamples is None else int(sampling_resamples)
    master = s.master_seed if seed is None else int(seed)
    found = rule(p, base, seed=master, selected=True)
    edges = _reasons(p, found)
    membership = np.full(p.layout.count, np.nan)
    if count > 0:
        membership = np.zeros(p.layout.count)
        drawn_edges = np.full((count, s.sectors), np.nan)
        size = max(homogeneity.MINIMUM_SITE_YEARS, int(round(s.subsample * base.size)))
        for b in range(count):
            rng = generator(master, f"grow/subsample/{b}")
            drawn = np.sort(rng.choice(base.size, size=min(size, base.size), replace=False))
            again = rule(p, base[drawn], seed=master)
            membership += again.keep
            drawn_edges[b] = _edge_km(p, again.site_keep)
        membership /= count
        for k, edge in enumerate(edges):
            edge["sampling_km"] = _quantiles(drawn_edges[:, k])
    maxima = p.summaries.maxima[:, base]
    regional_parent = _parent(p, found, maxima, master, bounds=parent)
    measured = _measures(found.test, found.tested_sites.size)
    if measured is None and found.site_keep.sum() >= MIN_TEST_SITES:
        chosen, _, test = _test(p, np.flatnonzero(found.site_keep), maxima, master)
        measured = _measures(test, chosen.size)
    return DomainBuild(found.keep, layout_mod.placement_region(p.layout, found.keep), found.envelope, p.within, p.reference, found, membership,
                       edges, regional_parent, measured, _measures(found.screen, found.screen_sites.size), s, max(0, count))


def build(layout: layout_mod.Layout, sites: Sites, basin_area_km2: float, settings: Settings | None = None, *,
          ratio: np.ndarray | None = None, soft_spill: np.ndarray | None = None, elevation_m: np.ndarray | None = None) -> DomainBuild:
    """Build the domain of a basin on its layout and its sites' exceedance tables: ``evaluate(prepare(...))``.

    Parameters
    ----------
    layout : layout.Layout
        Every placement on the search grid, with its spill share against the hard barrier.
    sites : Sites
        The lattice sites' tables; ``sites.placement`` holds their layout indices.
    basin_area_km2 : float
        The basin's area.
    settings : Settings, optional
        The settings. Default ``Settings()``.
    ratio, soft_spill, elevation_m : numpy.ndarray, optional
        The normalization ratio of a normal grid, the footprint share across a soft barrier and the mean footprint
        elevation, per site or per placement (``prepare``).

    Returns
    -------
    DomainBuild
        The domain, its envelope, its edges, its membership and its parent.
    """
    return evaluate(prepare(layout, sites, basin_area_km2, settings, ratio=ratio, soft_spill=soft_spill, elevation_m=elevation_m))


def finite_or_none(value, digits: int = 6):
    """Return a value rounded for a JSON record, or None when it is not finite (JSON has no NaN or infinity).

    Parameters
    ----------
    value : float
        The value.
    digits : int, default 6
        Decimal places kept.

    Returns
    -------
    float or None
        The rounded value, or None.
    """
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def _plain(value):
    """Return a record value with every non-finite float replaced by None, through lists, tuples and dictionaries."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _rounded(value, digits: int = 6):
    """Return floats rounded through lists and dictionaries, other values as they are."""
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v, digits) for v in value]
    if isinstance(value, float | np.floating):
        return finite_or_none(value, digits)
    return value


def record(result: DomainBuild, layout: layout_mod.Layout, *, basin: str, watershed, barrier: dict | None = None,
           soft_barrier: dict | None = None, previous: tuple[str, object] | None = None, series: str = "", years=(),
           spill: dict | None = None, normal_grid: dict | None = None) -> dict:
    """Return the build as the plain dictionary a report reads (``domain_build.json``).

    Parameters
    ----------
    result : DomainBuild
        The build.
    layout : layout.Layout
        Its layout, for the grid's coordinates.
    basin : str
        The basin's name.
    watershed : shapely.Geometry
        The basin's outline in the grid's coordinates.
    barrier : dict, optional
        The hard barrier: ``layer``, ``field``, ``codes``, ``buffer_km`` and ``geometry`` (shapely, the opened barrier).
    soft_barrier : dict, optional
        The soft barrier, with the same keys.
    previous : tuple, optional
        ``(label, geometry)`` of a domain to draw beside the result on a map, such as a hand-drawn one; never read otherwise.
    series : str, optional
        What each site's series is.
    years : sequence of int, optional
        The first and last water years.
    spill : dict, optional
        The domain's spill report (``layout.spill_report`` with the barrier's outside raster).
    normal_grid : dict, optional
        What the normalization ratio was read on (a study step's record of its normal grid), written as ``normal_grid``.

    Returns
    -------
    dict
        The format identifier (``DOMAIN_BUILD_FORMAT``) and version, outlines in longitude and latitude where the grid's CRS
        is projected, the settings, the basin's own characteristics, the candidates, the ladder of regions, the edges by
        sector, the homogeneity measures, the parent, the membership counts and the spill report. Every non-finite number
        is written as None (``null``), so ``json.dumps(..., allow_nan=False)`` accepts the record.
    """
    import shapely

    found = result.rule
    polygon = layout_mod.union_polygon(layout, result.keep)
    envelope = layout_mod.union_polygon(layout, result.envelope)
    crs = layout.grid.crs
    try:
        from pyproj import CRS
        from pyproj.exceptions import CRSError

        projected = bool(CRS.from_user_input(crs).is_projected)
    except CRSError:  # an opaque CRS token (a test grid's "T") names no coordinates to convert
        projected = False

    def outline(geometry, scale: float = 1.0):
        simple = geometry.simplify(2 * layout.grid.cell_width * scale)
        if projected:
            from pyproj import Transformer

            to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            simple = shapely.transform(simple, lambda xy: np.column_stack(to_lonlat.transform(xy[:, 0], xy[:, 1])))
        return shapely.geometry.mapping(shapely.set_precision(simple, 0.001))

    def barrier_entry(entry):
        if not entry:
            return None
        return {k: v for k, v in entry.items() if k != "geometry"} | {"outline": outline(entry["geometry"], 4.0)}

    surface = found.surface
    total = surface.total
    sites = int(total.size)
    within = np.isfinite(total)
    beyond = {name: int((np.where(np.isfinite(values), values, 0.0)[within] > 1.0 + 1e-12).sum()) for name, values in surface.parts.items()}
    basin_values = {"season": [finite_or_none(v, 4) for v in surface.basin.get("season", [])],
                    "width_km": finite_or_none(surface.basin.get("width_km"), 3), "day_share": finite_or_none(surface.basin.get("day_share"), 4),
                    "index": finite_or_none(surface.basin.get("index"), 4), "elevation_m": finite_or_none(surface.basin.get("elevation_m"), 1)}
    in_domain = found.site_keep
    spread = {name: [finite_or_none(v, 4) for v in np.nanquantile(values[in_domain], [0.5, 0.95, 1.0])] if np.isfinite(values[in_domain]).any()
              else [None, None, None] for name, values in surface.parts.items()}
    ratio = surface.ratio
    ratio_range = ([finite_or_none(v, 4) for v in np.nanquantile(ratio[in_domain], [0.0, 0.5, 1.0])]
                   if ratio is not None and np.isfinite(ratio[in_domain]).any() else None)
    membership = result.membership
    sampled = bool(np.isfinite(membership).any())
    out = {
        "format": DOMAIN_BUILD_FORMAT,
        "version": DOMAIN_BUILD_VERSION,
        "method": "grow",
        "basin": {"name": basin, "area_km2": round(watershed.area / 1e6), "outline": outline(watershed, 0.25), "storms": basin_values},
        "domain": {"placements": int(result.keep.sum()), "reference_disc": int(result.reference.sum()),
                   "placements_sha256": hashlib.sha256(np.asarray(result.region.placement_indices, dtype=np.int64).tobytes()).hexdigest(),
                   "area_km2": round(polygon.area / 1e6), "outline": outline(polygon), "sites": int(in_domain.sum()),
                   "accepted": bool(found.accepted), "ratio": ratio_range, "dissimilarity": spread},
        "envelope": {"placements": int(result.envelope.sum()), "area_km2": round(envelope.area / 1e6), "outline": outline(envelope),
                     "sites": int(found.site_envelope.sum())},
        "previous": ({"label": previous[0], "area_km2": round(previous[1].area / 1e6), "outline": outline(previous[1])} if previous else None),
        "barrier": barrier_entry(barrier),
        "soft_barrier": barrier_entry(soft_barrier),
        "settings": asdict(result.settings),
        "series": series, "years": [int(y) for y in years],
        "candidates": {"sites": sites, "within_walls": int(within.sum()), "placements_within_walls": int(result.within.sum()),
                       "beyond_tolerance": beyond, "candidates": int(found.candidate.sum()), "reachable": int(found.order.size)},
        "similarity": {"parts": list(surface.parts), "tolerances": asdict(result.settings.tolerances()),
                       "level": ("not read" if "level" not in surface.parts else
                                 "normal grid ratio" if result.settings.normalized else "mean annual maximum")},
        "normal_grid": normal_grid,
        "ladder": _rounded(found.ladder),
        "edges": _rounded(result.edges, 3),
        "homogeneity": _rounded(result.homogeneity),
        "screen": _rounded(result.screen),
        "selection": _rounded(found.selection),
        "parent": _rounded(result.parent),
        "membership": ({"subsamples": int(result.subsamples), "always": int((membership >= 1.0).sum()),
                        "ever": int((membership > 0).sum()), "between_0.1_and_0.9": int(((membership > 0.1) & (membership < 0.9)).sum())}
                       if sampled else None),
        "spill": None if spill is None else {
            "domain": {k: round(float(v), 6) for k, v in spill["domain"].items()},
            "largest_reach_km": round(float(np.max(spill["placements"]["reach_km"], initial=0.0)), 3),
            "storms": spill.get("storms")},
    }
    return _plain(out)
