"""How like the basin each site's storms are, and the order in which sites join a growing region.

Hosking and Wallis (1997, chapter 4) form a region from site characteristics and keep the at-site frequency statistics for
the test of the region formed. The characteristics here are those of a storm catalog. Each is a quantity a transposed
storm carries with it, and none is an L-moment ratio of the annual maxima, which the test reads:

- **season**: the share of a site's storms in each water month. The distance from the basin is half the summed absolute
  difference of the shares: the share of storms that would have to fall in other months for the two to agree.
- **width**: the storm correlation length (``exceedances.correlation_length`` of the mean log depth ratios at the tables'
  lags). The distance is the absolute log ratio of the two lengths.
- **day share**: the mean share of a storm's 72-hour depth that falls in its wettest day, where the tables hold it. The
  distance is the absolute difference.
- **level**: how deep the site's storms are. Normalized, it is the normalization ratio, the factor a storm moved from the
  site to the basin is multiplied by: the ratio of the catalog's normal grid, footprint mean over footprint mean, which the
  caller gives. Without that ratio the level is not read. Raw, it is the site's mean annual maximum against the basin's.
  The distance is the absolute log ratio.
- **elevation**: the mean elevation of the site's footprint, where the caller gives it. The distance is the absolute
  difference.

Each distance is divided by its tolerance, so 1 is the largest difference taken as alike (``Tolerances``). A site's
readings are noisy on a 45-year record, so each characteristic is first averaged over the sites within a radius
(``smoothing``, by default the radius of a disc of two basin areas), and the basin's own value is that average at the
basin's own placement. A site's **dissimilarity** is the largest of its distances; a site is a candidate where it is at
most 1. The order of joining reads the dissimilarity plus a penalty times the share of the site's footprint across a soft
barrier, so a soft barrier delays a site and never bars it.

**The order of joining** (``join_order``) is a region of influence grown round the basin (Burn 1990) through the
passable sites: those within every wall and tolerance. Sites join by cost distance from the reference disc, the shortest
path through passable lattice neighbours with each step's length multiplied by one plus the mean dissimilarity of its
two ends. A near site joins before a far one, a site reached through storms like the basin's before one reached through
storms less like them, and a site behind a wall only by a path round it. The order is a best-first search from a heap,
as the SLAM port grows its domains (``stochastics.domain.similarity_domains``); the priority is the accumulated cost
where SLAM's is each anchor's own similarity. Every prefix of the order is a connected region that holds the basin.

``thinned_sites`` thins a region's sites for the heterogeneity test by halving them on lattices anchored at the basin until at
most a set number remain, so lattices of different spacing test the same sites wherever both need thinning.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from stochastics.domain.grow.exceedances import MONTHS, Sites, annual_maxima, correlation_length

__all__ = ["PARTS", "Summaries", "Surface", "Tolerances", "join_order", "ladder_sizes", "lattice_coordinates", "search_sizes", "smoothing",
           "surface", "thinned_sites"]

PARTS = ("season", "width", "day_share", "level", "elevation")
"""The characteristics, in the order the record lists them."""

_FORWARD = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)))
"""The four forward steps of the 8-connected lattice, with their lengths in lattice steps."""


@dataclass(frozen=True)
class Tolerances:
    """The largest difference from the basin taken as alike, by characteristic.

    Parameters
    ----------
    season : float, default 0.10
        The share of storms in other months.
    width : float, default 1.25
        The ratio of storm correlation lengths.
    day_share : float, default 0.10
        The difference in the wettest day's share of the 72-hour depth.
    level : float, default 1.10
        The ratio of mean annual maxima, for raw depths.
    ratio_cap : float or None, default 1.25
        The largest normalization ratio (and one over the smallest), for normalized depths; None sets no limit.
    elevation_m : float, default 500.0
        The difference in mean footprint elevation, metres.
    """

    season: float = 0.10
    width: float = 1.25
    day_share: float = 0.10
    level: float = 1.10
    ratio_cap: float | None = 1.25
    elevation_m: float = 500.0

    def __post_init__(self) -> None:
        """Refuse a tolerance that is not a positive size."""
        for name in ("season", "day_share", "elevation_m"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0.0):
                raise ValueError(f"The {name} tolerance must be positive; got {getattr(self, name)!r}.")
        for name in ("width", "level"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 1.0):
                raise ValueError(f"The {name} tolerance is a ratio above 1; got {getattr(self, name)!r}.")
        if self.ratio_cap is not None and not (math.isfinite(self.ratio_cap) and self.ratio_cap > 1.0):
            raise ValueError(f"The ratio cap is a ratio above 1, or None for no cap; got {self.ratio_cap!r}.")


@dataclass
class Summaries:
    """Each site's yearly sums, from which a characteristic is read on any set of water years.

    Instances are built by ``Summaries.of``.

    Parameters
    ----------
    maxima : numpy.ndarray
        ``(sites, years)`` annual maxima, NaN where a year holds no event.
    months : numpy.ndarray
        ``(sites, years, 12)`` events by water month.
    lnr_sum, lnr_count : numpy.ndarray
        ``(sites, lags, years)`` summed log depth ratios and the readings summed.
    day_sum, day_count : numpy.ndarray or None
        ``(sites, years)`` summed wettest-day shares and the events summed; None where the tables hold none.
    lags_km : numpy.ndarray
        The width lags.
    """

    maxima: np.ndarray
    months: np.ndarray
    lnr_sum: np.ndarray
    lnr_count: np.ndarray
    day_sum: np.ndarray | None
    day_count: np.ndarray | None
    lags_km: np.ndarray

    @classmethod
    def of(cls, sites: Sites) -> Summaries:
        """Return the yearly sums of some tables.

        Parameters
        ----------
        sites : Sites
            The exceedance tables.

        Returns
        -------
        Summaries
            The sums.
        """
        maxima = annual_maxima(sites.events, np.arange(sites.year_count))
        maxima = np.where(maxima > 0, maxima, np.nan)
        months = np.stack([(sites.month == j).sum(-1) for j in range(MONTHS)], axis=-1).astype(np.float64)
        finite = np.isfinite(sites.lnr)
        lnr_sum = np.where(finite, sites.lnr, 0.0).sum(-1)
        day_sum = day_count = None
        if sites.peak_share is not None:
            held = np.isfinite(sites.peak_share)
            day_sum, day_count = np.where(held, sites.peak_share, 0.0).sum(-1), held.sum(-1).astype(np.float64)
        return cls(maxima, months, lnr_sum, finite.sum(-1).astype(np.float64), day_sum, day_count, np.asarray(sites.lags_km, dtype=np.float64))

    @property
    def size(self) -> int:
        """The number of sites."""
        return int(self.maxima.shape[0])

    @property
    def year_count(self) -> int:
        """The number of water years."""
        return int(self.maxima.shape[1])

    def readings(self, years_index: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Return each site's raw readings on a set of water years.

        Parameters
        ----------
        years_index : numpy.ndarray, optional
            Water-year positions; default every year.

        Returns
        -------
        dict
            ``months`` ``(sites, 12)`` events by month, ``lnr_sum`` and ``lnr_count`` ``(sites, lags)``, ``maxima_sum``
            and ``maxima_count`` ``(sites,)``, and ``day_sum`` and ``day_count`` ``(sites,)`` where the tables hold the
            wettest-day share.
        """
        years = np.arange(self.year_count) if years_index is None else np.asarray(years_index, dtype=np.int64)
        maxima = self.maxima[:, years]
        held = np.isfinite(maxima)
        out = {"months": self.months[:, years].sum(1), "lnr_sum": self.lnr_sum[:, :, years].sum(-1),
               "lnr_count": self.lnr_count[:, :, years].sum(-1), "maxima_sum": np.where(held, maxima, 0.0).sum(1),
               "maxima_count": held.sum(1).astype(np.float64)}
        if self.day_sum is not None:
            out["day_sum"], out["day_count"] = self.day_sum[:, years].sum(1), self.day_count[:, years].sum(1)
        return out


def lattice_coordinates(row_shift: np.ndarray, column_shift: np.ndarray, home: int, placement: np.ndarray,
                        step: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the sites' whole lattice coordinates from the basin's own placement.

    Parameters
    ----------
    row_shift, column_shift : numpy.ndarray
        Every placement's shifts (``layout.Layout``).
    home : int
        The basin's own placement.
    placement : numpy.ndarray
        The sites' placements.
    step : int
        The lattice step in cells.

    Returns
    -------
    tuple of numpy.ndarray
        ``(rows, columns)``, whole lattice steps north and east of the basin.

    Raises
    ------
    ValueError
        If a site is not on the lattice of ``step`` cells anchored at the basin.
    """
    dr = np.asarray(row_shift, dtype=np.int64)[placement] - int(row_shift[home])
    dc = np.asarray(column_shift, dtype=np.int64)[placement] - int(column_shift[home])
    if np.any(dr % step) or np.any(dc % step):
        raise ValueError(f"{int(((dr % step != 0) | (dc % step != 0)).sum())} of the {dr.size} sites are not on the lattice of {step} cells "
                         "anchored at the basin (layout.lattice); build the tables on that lattice.")
    return dr // step, dc // step


def smoothing(rows: np.ndarray, columns: np.ndarray, radius_steps: float, usable: np.ndarray):
    """Return the weights that average a reading over the usable sites within a radius of each site.

    Parameters
    ----------
    rows, columns : numpy.ndarray
        The sites' lattice coordinates.
    radius_steps : float
        The radius in lattice steps; a site always reads itself.
    usable : numpy.ndarray
        Booleans: the sites averaged over. A site that is not usable has an empty row.

    Returns
    -------
    scipy.sparse.csr_matrix
        ``(sites, sites)`` of ones: row ``i`` marks the usable sites within the radius of site ``i``.
    """
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    usable = np.asarray(usable, dtype=bool)
    points = np.column_stack([rows, columns]).astype(np.float64)
    chosen = np.flatnonzero(usable)
    count = points.shape[0]
    if chosen.size == 0:
        return csr_matrix((count, count))
    tree = cKDTree(points[chosen])
    pairs = tree.query_pairs(float(radius_steps) + 1e-9, output_type="ndarray")
    tail = np.concatenate([chosen[pairs[:, 0]], chosen[pairs[:, 1]], chosen])
    head = np.concatenate([chosen[pairs[:, 1]], chosen[pairs[:, 0]], chosen])
    return csr_matrix((np.ones(tail.size), (tail, head)), shape=(count, count))


def _averaged(weights, total: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Return summed readings over summed counts within each site's radius, NaN where no reading falls in it."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (weights @ total) / (weights @ count)


@dataclass
class Surface:
    """Each site's distances from the basin, in tolerances.

    Parameters
    ----------
    parts : dict
        By characteristic, ``(sites,)`` distances over their tolerance; NaN where a site holds no reading. A characteristic
        the tables or the caller do not hold, or one switched off, is absent.
    total : numpy.ndarray
        Each site's dissimilarity: its largest distance; NaN at a site outside ``usable``. A site is a candidate where it
        is at most 1.
    joining : numpy.ndarray
        The dissimilarity the order of joining reads: ``total`` plus the soft-barrier penalty. A soft barrier makes a site
        join later; it never stops a site from being a candidate.
    basin : dict
        The basin's own values: ``season`` (month shares), ``width_km``, ``day_share``, ``index`` (mean annual maximum)
        and ``elevation_m``, each where read.
    ratio : numpy.ndarray
        Each site's normalization ratio as the level reads it: the caller's, or the basin's mean annual maximum over the
        site's smoothed one.
    """

    parts: dict
    total: np.ndarray
    joining: np.ndarray
    basin: dict = field(default_factory=dict)
    ratio: np.ndarray | None = None

    def leading(self) -> np.ndarray:
        """Return the characteristic with the largest distance at each site.

        Returns
        -------
        numpy.ndarray
            Per site, an index into the names of ``parts``; -1 where the site holds no reading.
        """
        names = list(self.parts)
        if not names:
            return np.full(self.total.shape, -1, dtype=np.int64)
        stacked = np.stack([np.where(np.isfinite(self.parts[name]), self.parts[name], -np.inf) for name in names])
        return np.where(np.isfinite(stacked).any(0), stacked.argmax(0), -1)


def surface(readings: dict, weights, home: int, usable: np.ndarray, lags_km: np.ndarray, tolerances: Tolerances, *,
            normalized: bool = True, ratio: np.ndarray | None = None, elevation_m: np.ndarray | None = None,
            soft_spill: np.ndarray | None = None, soft_penalty: float = 1.0, active: bool = True) -> Surface:
    """Return each site's dissimilarity from the basin.

    Parameters
    ----------
    readings : dict
        The sites' raw readings (``Summaries.readings``).
    weights : scipy.sparse matrix
        The smoothing weights (``smoothing``).
    home : int
        The site at the basin's own placement, whose smoothed readings are the basin's own values.
    usable : numpy.ndarray
        Booleans: the sites within every wall.
    lags_km : numpy.ndarray
        The width lags.
    tolerances : Tolerances
        The tolerances.
    normalized : bool, default True
        Whether the depths are normalized: the level is then the normalization ratio against ``tolerances.ratio_cap``; raw,
        it is the mean annual maximum against ``tolerances.level``.
    ratio : numpy.ndarray, optional
        Each site's normalization ratio from a normal grid, 1 at the basin; read only when ``normalized``. Default the
        basin's mean annual maximum over the site's smoothed one.
    elevation_m : numpy.ndarray, optional
        Each site's mean footprint elevation.
    soft_spill : numpy.ndarray, optional
        Each site's share of its footprint across a soft barrier.
    soft_penalty : float, default 1.0
        The dissimilarity added per unit of that share.
    active : bool, default True
        False reads no characteristic (every distance is left out) and keeps the soft penalty alone: the rule with its
        similarity surface switched off.

    Returns
    -------
    Surface
        The distances by characteristic, the dissimilarity and the basin's own values.

    Raises
    ------
    ValueError
        If the basin's own site is outside ``usable``, or holds no annual maximum.
    """
    usable = np.asarray(usable, dtype=bool)
    home = int(home)
    if not usable[home]:
        raise ValueError("The basin's own site is not usable, so the basin's own storms cannot be read.")
    months = readings["months"]
    with np.errstate(divide="ignore", invalid="ignore"):
        smoothed = weights @ months
        shares = smoothed / smoothed.sum(1, keepdims=True)
        basin_shares = shares[home]
        season = 0.5 * np.abs(shares - basin_shares).sum(1) / tolerances.season
        length = correlation_length((_averaged(weights, readings["lnr_sum"], readings["lnr_count"])).T, lags_km)
        basin_length = float(length[home])
        width = np.abs(np.log(length / basin_length)) / math.log(tolerances.width)
        index = _averaged(weights, readings["maxima_sum"], readings["maxima_count"])
        basin_index = float(index[home])
    if not math.isfinite(basin_index) or basin_index <= 0.0:
        raise ValueError("The sites round the basin hold no annual maximum, so the basin's own storms cannot be read.")
    parts: dict[str, np.ndarray] = {"season": season}
    basin: dict = {"season": basin_shares, "index": basin_index}
    if math.isfinite(basin_length):
        parts["width"] = width
        basin["width_km"] = basin_length
    if "day_sum" in readings:
        with np.errstate(divide="ignore", invalid="ignore"):
            day = _averaged(weights, readings["day_sum"], readings["day_count"])
            basin_day = float(day[home])
        if math.isfinite(basin_day):
            parts["day_share"] = np.abs(day - basin_day) / tolerances.day_share
            basin["day_share"] = basin_day
    with np.errstate(divide="ignore", invalid="ignore"):
        own_ratio = basin_index / index
    if normalized:
        # The cap is a limit on the normalization the catalog applies, so it is read on the normal grid's ratio and on nothing else.
        level_ratio = own_ratio if ratio is None else np.asarray(ratio, dtype=np.float64)
        if ratio is not None and tolerances.ratio_cap is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                parts["level"] = np.abs(np.log(level_ratio)) / math.log(tolerances.ratio_cap)
    else:
        level_ratio = own_ratio
        with np.errstate(divide="ignore", invalid="ignore"):
            parts["level"] = np.abs(np.log(own_ratio)) / math.log(tolerances.level)
    if elevation_m is not None:
        height = np.asarray(elevation_m, dtype=np.float64)
        basin_height = float(height[home])
        if math.isfinite(basin_height):
            parts["elevation"] = np.abs(height - basin_height) / tolerances.elevation_m
            basin["elevation_m"] = basin_height
    ordered = {name: parts[name] for name in PARTS if name in parts} if active else {}
    if ordered:
        stacked = np.stack([np.where(np.isfinite(v), v, 0.0) for v in ordered.values()])
        total = stacked.max(0)
    else:
        total = np.zeros(months.shape[0])
    joining = total if soft_spill is None else total + float(soft_penalty) * np.asarray(soft_spill, dtype=np.float64)
    return Surface(ordered, np.where(usable, total, np.nan), np.where(usable, joining, np.nan), basin, level_ratio)


def join_order(rows: np.ndarray, columns: np.ndarray, passable: np.ndarray, reference: np.ndarray, dissimilarity: np.ndarray,
               step_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the sites in the order they join the region, and each site's cost distance from the reference disc.

    Parameters
    ----------
    rows, columns : numpy.ndarray
        The sites' lattice coordinates.
    passable : numpy.ndarray
        Booleans: the sites a path may visit. The reference sites are passable.
    reference : numpy.ndarray
        Booleans: the reference disc's sites, where every path starts.
    dissimilarity : numpy.ndarray
        Each site's dissimilarity (``Surface.total``); a step between 8-connected sites costs its length times one plus
        the mean of its two ends' dissimilarity.
    step_km : float
        The lattice spacing.

    Returns
    -------
    tuple of numpy.ndarray
        ``(order, cost)``: the reachable sites by rising cost (ties by site index, the cost rounded to a millimetre), and
        each site's cost in kilometres, ``inf`` where no path reaches it.

    Raises
    ------
    ValueError
        If no site is a reference site.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    ref = np.asarray(reference, dtype=bool)
    if not ref.any():
        raise ValueError("At least one site must be a reference site.")
    go = np.asarray(passable, dtype=bool) | ref
    count = rows.size
    weight = np.where(np.isfinite(dissimilarity), dissimilarity, 0.0)
    r0, c0 = int(rows.min()), int(columns.min())
    raster = np.full((int(rows.max()) - r0 + 1, int(columns.max()) - c0 + 1), -1, dtype=np.int64)
    raster[rows - r0, columns - c0] = np.arange(count)
    allowed = np.zeros(raster.shape, dtype=bool)
    allowed[rows - r0, columns - c0] = go
    tails, heads, costs = [], [], []
    height, width = raster.shape
    for dr, dc, length in _FORWARD:
        a0, a1 = max(0, -dr), height - max(0, dr)
        b0, b1 = max(0, -dc), width - max(0, dc)
        near = raster[a0:a1, b0:b1]
        far = raster[a0 + dr:a1 + dr, b0 + dc:b1 + dc]
        both = allowed[a0:a1, b0:b1] & allowed[a0 + dr:a1 + dr, b0 + dc:b1 + dc]
        tail, head = near[both], far[both]
        tails.append(tail)
        heads.append(head)
        costs.append(float(step_km) * length * (1.0 + 0.5 * (weight[tail] + weight[head])))
    tail, head, cost = np.concatenate(tails), np.concatenate(heads), np.concatenate(costs)
    graph = coo_matrix((np.r_[cost, cost], (np.r_[tail, head], np.r_[head, tail])), shape=(count, count)).tocsr()
    distance = dijkstra(graph, directed=True, indices=np.flatnonzero(ref), min_only=True)
    distance[ref] = 0.0
    reach = np.flatnonzero(np.isfinite(distance))
    order = reach[np.lexsort((reach, np.round(distance[reach], 6)))]
    return order, distance


def ladder_sizes(reach: int, floor: int, rungs: int) -> list[int]:
    """Return the region sizes tried, largest first: equal shares of the reachable sites, none below the reference disc.

    Parameters
    ----------
    reach : int
        The reachable sites.
    floor : int
        The reference disc's sites, the smallest region.
    rungs : int
        The number of equal shares.

    Returns
    -------
    list of int
        Distinct sizes, descending.

    Examples
    --------
    >>> ladder_sizes(100, 10, 4)
    [100, 75, 50, 25]
    >>> ladder_sizes(100, 40, 4)
    [100, 75, 50, 40]
    """
    return sorted({min(int(reach), max(int(floor), int(round(k * reach / rungs)))) for k in range(1, int(rungs) + 1)}, reverse=True)


def search_sizes(sizes: Sequence[int], refinements: int) -> list[int]:
    """Return every region size a search over a ladder can test.

    These are the rungs and each midpoint a bisection between two neighbouring rungs can reach in ``refinements`` halvings.

    Parameters
    ----------
    sizes : sequence of int
        The ladder's sizes.
    refinements : int
        The bisections after the first acceptance.

    Returns
    -------
    list of int
        Distinct sizes, descending.

    Examples
    --------
    >>> search_sizes([100, 50], 2)
    [100, 87, 75, 62, 50]
    """
    found = {int(size) for size in sizes}

    def between(low: int, high: int, depth: int) -> None:
        middle = (low + high) // 2
        if depth <= 0 or middle <= low or middle >= high:
            return
        found.add(middle)
        between(low, middle, depth - 1)
        between(middle, high, depth - 1)

    rungs = sorted(found)
    for low, high in zip(rungs[:-1], rungs[1:], strict=True):
        between(low, high, int(refinements))
    return sorted(found, reverse=True)


def thinned_sites(rows: np.ndarray, columns: np.ndarray, members: np.ndarray, cap: int, *, level: int | None = None,
                  floor: int = 0) -> tuple[np.ndarray, int]:
    """Return a region's sites thinned for the heterogeneity test, and the level they were thinned to.

    Level 0 is every site. Each level keeps half the sites of the one before, on a lattice anchored at the basin: an odd
    level is the checkerboard of the even level below it, and level ``2 j`` is the lattice of stride ``2 ** j``. The
    levels are nested, and a lattice of half the spacing holds the same sites two levels up, so two lattices test the same
    sites wherever both are thinned.

    With no ``level``, the level is the first at which at most ``cap`` of the members remain. With one (the level of a
    larger region of the same family), that level is kept, so the smaller region is tested on a subset of the larger
    one's sites; it is lowered only while fewer than ``floor`` sites remain.

    Parameters
    ----------
    rows, columns : numpy.ndarray
        The sites' lattice coordinates from the basin's own site.
    members : numpy.ndarray
        The region's site indices.
    cap : int
        The most sites tested.
    level : int, optional
        The level of a larger region of the same family.
    floor : int, default 0
        With ``level``: the fewest sites tested before a finer level is taken.

    Returns
    -------
    tuple
        ``(sites, level)``: the kept members, in the order given, and the level.
    """
    members = np.asarray(members, dtype=np.int64)
    r, c = rows[members], columns[members]

    def at(step: int) -> np.ndarray:
        stride = 2 ** (step // 2)
        on = (r % stride == 0) & (c % stride == 0)
        if step % 2:
            on &= (r // stride + c // stride) % 2 == 0
        return members[on]

    if level is None:
        step = 0
        while True:
            keep = at(step)
            if keep.size <= int(cap) or keep.size <= 1:
                return keep, step
            step += 1
    step = int(level)
    keep = at(step)
    while step > 0 and keep.size < int(floor):
        finer = at(step - 1)
        if finer.size > int(cap):
            break
        step, keep = step - 1, finer
    return keep, step