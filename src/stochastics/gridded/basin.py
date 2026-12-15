"""Plan and run bounded fixed-basin AORC scans with reusable annual summaries.

No precipitation is fetched implicitly. Source stamps mark interval ends; window
starts own their calendar year. Missing positive support invalidates a window.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
import os

import numpy as np

from stochastics._kernels.gridded import weighted_cell_sums, window_sums
from stochastics.gridded._basin_artifacts import digest, read_product, write_product
from stochastics.gridded.basin_geometry import BasinDefinition, _frozen
from stochastics.gridded.basin_reader import BasinBlockReader, _basin_chunk_plan
from stochastics.gridded.cache import ChunkCache, _input_entry_mismatch, inputs_fingerprint
from stochastics.gridded.conventions import DecodeConvention, FILL_VALUE, SCALE_FACTOR
from stochastics.gridded.scan_geometry import GeometryGrid
from stochastics.gridded.scan import (_duration, _integer, numeric_environment, scan_years,
                   touched_store_years, uncached_objects)

__all__ = ["BasinScanPlan", "BasinScanResult", "plan_basin_scan", "scan_basin", "read_basin_scan"]

_HOUR = np.timedelta64(3600, "s")


@dataclass(frozen=True, eq=False)
class BasinScanPlan:
    """Prepared geometry, date range, durations and pinned numerical/source policy.

    Construct with ``plan_basin_scan``; acquisition and computation are separate.
    ``chunk_keys`` lists only positive-support precipitation tiles.

    Parameters
    ----------
    basin : BasinDefinition
        Prepared geometry and weights.
    first_start, last_start : numpy.datetime64
        Inclusive UTC window starts.
    durations_h : tuple of int
        Sorted distinct durations.
    include_cell_maxima : bool
        Whether annual cell maxima are retained.
    decode_convention : str
        Native count decoding policy.
    flag_threshold_mm : float
        Hourly quality threshold, reported without filtering.
    chunk_keys : dict
        Positive-support tile keys by store year.
    availability : dict
        Relevant source-store snapshot entries.
    environment : dict
        Numerical library versions pinned by the plan.
    coordinate_entries : tuple, default ()
        Source metadata and coordinate digests establishing spatial alignment.
    """

    basin: BasinDefinition
    first_start: np.datetime64
    last_start: np.datetime64
    durations_h: tuple[int, ...]
    include_cell_maxima: bool
    decode_convention: str
    flag_threshold_mm: float
    chunk_keys: dict
    availability: dict
    environment: dict
    coordinate_entries: tuple = ()

    def __post_init__(self):
        """Keep source pins, numerical policy and chunk lists immutable after planning."""
        object.__setattr__(self,"durations_h",tuple(self.durations_h))
        object.__setattr__(self,"chunk_keys",MappingProxyType({int(y):tuple(keys) for y,keys in self.chunk_keys.items()}))
        object.__setattr__(self,"availability",MappingProxyType({str(y):None if value is None else MappingProxyType(dict(value))
                                                               for y,value in self.availability.items()}))
        object.__setattr__(self,"environment",MappingProxyType(dict(self.environment)))
        object.__setattr__(self,"coordinate_entries",tuple(tuple(entry) for entry in self.coordinate_entries))

    @property
    def identity(self):
        """Canonical scan settings; selection and return periods do not enter them."""
        return dict(basin=self.basin.fingerprint, first_start=str(self.first_start),
                    last_start=str(self.last_start), durations_h=self.durations_h,
                    include_cell_maxima=self.include_cell_maxima, decode_convention=self.decode_convention,
                    flag_threshold_mm=self.flag_threshold_mm, environment=dict(self.environment), revision=2)

    @property
    def scan_id(self):
        """Content identifier of the requested computation."""
        return digest(self.identity)

    @property
    def worker_memory_bytes(self):
        """Conservative working-memory estimate including decoded bounding-box blocks."""
        cells = self.basin.cell_indices.size
        bbox = self.basin.grid.rows * self.basin.grid.columns
        return int(64*2**20 + 4*144*bbox + 7*(144+max(self.durations_h))*cells*8)


@dataclass(frozen=True, eq=False)
class BasinScanResult:
    """Compact summaries, annual maxima and provenance from a fixed-basin scan.

    ``cell_maxima_mm`` is (years, durations, positive cells), or None for a
    top-storm-only scan. A year is eligible only when every requested window is
    complete and the scan covers all calendar-year starts. Arrays are read-only.

    Parameters
    ----------
    plan : BasinScanPlan
        Computation and source policy.
    starts : numpy.ndarray
        Inclusive hourly window starts.
    depths_mm : dict
        Basin totals by duration, with NaN for invalid windows.
    years : numpy.ndarray
        Calendar years in ascending order.
    eligible_years : numpy.ndarray
        Common complete-year eligibility.
    basin_maxima_mm : numpy.ndarray
        Annual basin maxima, shaped years by durations.
    cell_maxima_mm : numpy.ndarray or None
        Independent annual cell maxima, shaped years by durations by cells.
    quality : tuple
        Per-year incomplete and flagged observation counts.
    input_entries : tuple
        Pinned source object identities.
    fingerprint : str
        Scan and source content identity.
    work_dir : pathlib.Path
        Completed checkpoint and summary directory.
    years_reused : tuple, default ()
        Checkpoints reused in this invocation.
    """

    plan: BasinScanPlan
    starts: np.ndarray
    depths_mm: dict
    years: np.ndarray
    eligible_years: np.ndarray
    basin_maxima_mm: np.ndarray
    cell_maxima_mm: np.ndarray | None
    quality: tuple
    input_entries: tuple
    fingerprint: str
    work_dir: Path
    years_reused: tuple = ()


def plan_basin_scan(basin, *, first_start, last_start, cache=None, durations_h=(24,48,72),
                    include_cell_maxima=True, decode_convention="store-declared", flag_threshold_mm=254.0):
    """Plan cached metadata and positive-support tiles without reading precipitation.

    Parameters
    ----------
    basin : BasinDefinition
        Prepared fixed basin and optional named subbasins.
    first_start, last_start : str or numpy.datetime64
        Inclusive whole-hour UTC window starts.
    cache : ChunkCache, optional
        Probed source cache.
    durations_h : sequence of int, default (24, 48, 72)
        Accumulation durations in hours.
    include_cell_maxima : bool, default True
        Retain independently timed cell annual maxima for empirical ARF.
    decode_convention : str, default "store-declared"
        Existing AORC decode policy.
    flag_threshold_mm : float, default 254
        Hourly values at or above this threshold are reported and retained.

    Returns
    -------
    BasinScanPlan
        Reusable acquisition/computation plan.
    """
    cache = cache or ChunkCache()
    years = scan_years(first_start, last_start)
    durations = tuple(sorted(set(_duration(d) for d in durations_h)))
    if not durations or not np.isfinite(flag_threshold_mm) or flag_threshold_mm <= 0:
        raise ValueError("durations_h must be nonempty and flag_threshold_mm positive and finite.")
    convention = decode_convention.value if isinstance(decode_convention, DecodeConvention) else decode_convention
    DecodeConvention.from_token(convention)
    if convention == "legacy-float32" and max(durations) > 20000:
        raise ValueError("legacy-float32 exact accumulation supports at most 20000 hours.")
    keys,coordinates = _basin_chunk_plan(cache, basin, years[0].first_start, years[-1].last_start, max(durations))
    snapshot = cache.read_snapshot()
    availability = {str(y): snapshot[y] for y in touched_store_years(first_start,last_start,max(durations))}
    return BasinScanPlan(basin, years[0].first_start, years[-1].last_start, durations,
                         bool(include_cell_maxima), convention, float(flag_threshold_mm),
                         keys, availability, numeric_environment(),coordinates)


def _units(counts, convention):
    """Exact integer accumulation units, with fill represented separately by callers."""
    valid = counts != FILL_VALUE
    if np.any((counts < 0) & valid):
        raise ValueError("Negative observed AORC precipitation on positive basin support.")
    values = np.where(valid, counts, 0).astype(np.int64)
    if convention == "legacy-float32":
        values = np.rint((values*SCALE_FACTOR).astype(np.float32).astype(np.float64)*2**27).astype(np.int64)
    return values, valid


def _millimetres(values, convention):
    """Decode exact count or binary32 lattice sums once."""
    if convention == "exact-decimal":
        return values / 10.0
    return values * (2.0**-27 if convention == "legacy-float32" else SCALE_FACTOR)


def _availability(cache, years):
    """Require a probed decision for each relevant store, including absent stores."""
    snapshot = cache.read_snapshot()
    return {str(y): snapshot[y] for y in years}


def _check_sources(cache, entries, availability):
    """Refuse stale checkpoints using relevant availability and manifest identities."""
    if _availability(cache, map(int, availability)) != availability:
        raise ValueError("Source availability changed since the basin checkpoint.")
    mismatch = _input_entry_mismatch(cache, entries)
    if mismatch:
        raise ValueError("Source changed since the basin checkpoint: " + mismatch)


def _year_scan(plan, year, cache, path):
    """One worker: scalar hourly means and bounded exact cell rolling sums."""
    stores = touched_store_years(year.first_start, year.last_start, max(plan.durations_h))
    availability = _availability(cache, stores)
    reader = BasinBlockReader(cache, plan.basin, years=stores)
    n = year.window_count
    longest = max(plan.durations_h)
    hourly = np.empty(n+longest-1, dtype=np.float64)
    complete = np.empty(hourly.size, dtype=bool)
    cell_max = np.full((len(plan.durations_h), plan.basin.cell_indices.size), -1, dtype=np.int64)
    carry = np.empty((0, plan.basin.cell_indices.size), dtype=np.int64)
    carry_valid = np.empty(0, dtype=bool)
    offset = flagged = 0
    for _, counts in reader.blocks(year.first_stamp, year.last_stamp(longest)):
        values, valid = _units(counts, plan.decode_convention)
        good = valid.all(axis=1)
        length = len(values)
        means = np.empty((length, 1), dtype=np.float64)
        weighted_cell_sums(np.ascontiguousarray(values, dtype=np.float64),
                           np.ascontiguousarray(plan.basin.weights[None, :], dtype=np.float64), means)
        hourly[offset:offset+length] = means[:, 0]
        complete[offset:offset+length] = good
        flagged += int(np.count_nonzero(valid & (_millimetres(values, plan.decode_convention) >= plan.flag_threshold_mm)))
        if plan.include_cell_maxima:
            joined = np.concatenate((carry, values))
            all_good = np.concatenate((carry_valid, good))
            prefix = np.empty((len(joined)+1, joined.shape[1]), dtype=np.int64)
            prefix[0] = 0
            np.cumsum(joined, axis=0, out=prefix[1:])
            bad = np.r_[0, np.cumsum(~all_good)]
            for j, duration in enumerate(plan.durations_h):
                count = len(joined)-duration+1
                if count <= 0:
                    continue
                starts = offset-len(carry)+np.arange(count)
                keep = (starts >= 0) & (starts < n) & (bad[duration:]-bad[:-duration] == 0)
                if keep.any():
                    sums = prefix[duration:]-prefix[:-duration]
                    cell_max[j] = np.maximum(cell_max[j], sums[keep].max(axis=0))
            carry = joined[-(longest-1):].copy() if longest > 1 else joined[:0]
            carry_valid = all_good[-(longest-1):].copy() if longest > 1 else all_good[:0]
        offset += length
    depths = []
    bad = np.r_[0, np.cumsum(~complete)]
    for duration in plan.durations_h:
        # Each window is summed afresh, left to right in time, so no prefix drift or BLAS blocking enters.
        sums = np.empty(n, dtype=np.float64)
        window_sums(hourly, duration, sums)
        sums = _millimetres(sums, plan.decode_convention)
        sums[(bad[duration:]-bad[:-duration])[:n] != 0] = np.nan
        depths.append(sums)
    depths = np.asarray(depths)
    maxima = np.array([np.nanmax(row) if np.isfinite(row).any() else np.nan for row in depths])
    full = (year.first_start == np.datetime64(f"{year.year}-01-01T00")
            and year.last_start == np.datetime64(f"{year.year}-12-31T23"))
    arrays = dict(depths=depths, basin_maxima=maxima, eligible=np.array(full and complete.all()))
    if plan.include_cell_maxima:
        arrays["cell_maxima"] = np.where(cell_max >= 0, _millimetres(cell_max,plan.decode_convention), np.nan)
    metadata = dict(scan_id=plan.scan_id, year=year.year, availability=availability,
                    input_entries=sorted(set(reader.input_entries()) | {e for e in plan.coordinate_entries if e[0] in stores}),
                    quality=dict(incomplete_hours=int((~complete).sum()), flagged_cell_hours=flagged,
                                 partial_year=not full))
    _check_sources(cache, metadata["input_entries"], availability)
    write_product(path, "basin-year", metadata, arrays)
    return metadata, arrays


def _geometry_arrays(basin):
    """Persist geometry without pickle or user-controlled NPZ member names."""
    arrays = dict(fractions=basin.fractions, cell_areas_m2=basin.cell_areas_m2)
    arrays.update({f"sub_{i}": values for i,values in enumerate(basin.subbasin_fractions.values())})
    return arrays


def scan_basin(plan, *, cache=None, work_root=None, workers=None, memory_budget_mb=768):
    """Scan cached AORC once per year and atomically resume matching checkpoints.

    Parameters
    ----------
    plan : BasinScanPlan
        Plan from ``plan_basin_scan``.
    cache : ChunkCache, optional
        Cache containing every needed precipitation object or recorded absence.
    work_root : path-like, optional
        Parent of the content-addressed work directory; defaults to cache/work/basins.
    workers : int, optional
        Requested year workers, capped by the memory budget (at most four by default).
    memory_budget_mb : float, default 768
        Conservative total working-memory budget in MiB; refuses if one worker cannot fit.

    Returns
    -------
    BasinScanResult
        Complete reusable summary. Incomplete years remain explicitly ineligible.
    """
    cache = cache or ChunkCache()
    years = scan_years(plan.first_start, plan.last_start)
    retained = len(years)*len(plan.durations_h)*plan.basin.cell_indices.size*8 if plan.include_cell_maxima else 0
    budget = float(memory_budget_mb)*2**20
    if not np.isfinite(budget) or budget < 128*2**20 + retained + plan.worker_memory_bytes:
        raise ValueError("The memory budget cannot fit one basin scan worker and retained summaries.")
    capacity = int((budget-128*2**20-retained)//plan.worker_memory_bytes)
    requested = min(4,os.cpu_count() or 1) if workers is None else _integer(workers,"workers")
    if requested < 1:
        raise ValueError("workers must be positive.")
    count = min(requested,capacity,len(years))
    if dict(plan.environment) != numeric_environment():
        raise ValueError("Numeric environment changed; prepare a new basin scan plan.")
    _check_sources(cache, plan.coordinate_entries, plan.availability)
    work = Path(work_root) if work_root is not None else cache.root/"work"/"basins"
    work = work/plan.scan_id
    completed = {}
    reused = []
    pending = []
    for year in years:
        path = work/str(year.year)
        if path.with_suffix(".json").exists():
            meta, arrays = read_product(path,"basin-year")
            if meta["scan_id"] != plan.scan_id:
                raise ValueError("Basin checkpoint belongs to a different plan.")
            _check_sources(cache, meta["input_entries"],meta["availability"])
            completed[year.year] = meta,arrays
            reused.append(year.year)
        else:
            pending.append(year)
    if pending and uncached_objects(cache, plan.chunk_keys):
        raise ValueError("Needed basin precipitation chunks are not cached; fetch the plan before scanning.")
    def run(year):
        return year.year, _year_scan(plan, year, cache, work/str(year.year))
    with ThreadPoolExecutor(max_workers=count) as executor:
        for year, result in executor.map(run,pending):
            completed[year] = result
    arrays = _geometry_arrays(plan.basin)
    arrays["depths"] = np.concatenate([completed[y.year][1]["depths"] for y in years],axis=1)
    arrays["basin_maxima"] = np.array([completed[y.year][1]["basin_maxima"] for y in years])
    arrays["eligible"] = np.array([completed[y.year][1]["eligible"] for y in years])
    if plan.include_cell_maxima:
        arrays["cell_maxima"] = np.array([completed[y.year][1]["cell_maxima"] for y in years])
    entries = sorted({tuple(e) for y in years for e in completed[y.year][0]["input_entries"]})
    metadata = dict(settings=plan.identity, grid=asdict(plan.basin.grid), weighting=plan.basin.weighting,
                    subbasins=list(plan.basin.subbasin_fractions), availability=plan.availability,
                    coordinate_entries=plan.coordinate_entries,
                    chunk_keys={str(k):v for k,v in plan.chunk_keys.items()}, input_entries=entries,
                    inputs_fingerprint=inputs_fingerprint(entries),
                    quality=[completed[y.year][0]["quality"] for y in years])
    write_product(work/"summary","basin-scan",metadata,arrays)
    return _result(work, metadata, arrays, tuple(reused))


def _result(work, meta, arrays, reused=()):
    """Construct immutable runtime results from checked product arrays."""
    settings = meta["settings"]
    basin = BasinDefinition(GeometryGrid(**meta["grid"]), arrays["fractions"], arrays["cell_areas_m2"],
                            {name:arrays[f"sub_{i}"] for i,name in enumerate(meta["subbasins"])},meta["weighting"])
    if basin.fingerprint != settings["basin"]:
        raise ValueError("Basin geometry fingerprint differs from summary.")
    plan = BasinScanPlan(basin,np.datetime64(settings["first_start"],"s"),np.datetime64(settings["last_start"],"s"),
                        tuple(settings["durations_h"]),settings["include_cell_maxima"],settings["decode_convention"],
                        settings["flag_threshold_mm"],{int(k):v for k,v in meta["chunk_keys"].items()},
                        meta["availability"],settings["environment"],tuple(map(tuple,meta["coordinate_entries"])))
    fingerprint = digest(dict(plan=plan.scan_id,inputs=meta["inputs_fingerprint"],availability=meta["availability"]))
    years = scan_years(plan.first_start,plan.last_start)
    starts = np.arange(plan.first_start,plan.last_start+_HOUR,_HOUR)
    return BasinScanResult(plan,_frozen(starts,starts.dtype),
        MappingProxyType({d:_frozen(arrays["depths"][i]) for i,d in enumerate(plan.durations_h)}),
        _frozen([y.year for y in years],np.int64),_frozen(arrays["eligible"],bool),
        _frozen(arrays["basin_maxima"]),_frozen(arrays["cell_maxima"]) if "cell_maxima" in arrays else None,
        tuple(MappingProxyType(q) for q in meta["quality"]),tuple(map(tuple,meta["input_entries"])),
        fingerprint,Path(work),reused)


def read_basin_scan(path):
    """Read a digest-checked summary directory without reopening the source archive.

    Parameters
    ----------
    path : path-like
        ``BasinScanResult.work_dir`` from a completed scan.

    Returns
    -------
    BasinScanResult
        Standalone geometry, summaries and pinned source provenance.
    """
    path = Path(path)
    meta, arrays = read_product(path/"summary","basin-scan")
    return _result(path,meta,arrays)
