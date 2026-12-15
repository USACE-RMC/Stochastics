"""Select historical fixed-basin storms and extract their native hourly templates.

``select_top_storms`` ranks a basin scan's windows greedily. With ``forced_dates`` it either puts
every forced window in the selection and fills the rest by rank (``"enter"``), or ranks only the
windows the forced dates admit (``"replace-candidates"``); the dates are read and resolved as
``stochastics.gridded.assemble`` reads and resolves the forced dates of a catalog, with the
basin depth in place of the statistics-row mean. The selection flags each storm as forced or
not and as one the ranking alone would have selected, and the template product keeps the flags.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType, SimpleNamespace

import numpy as np

from stochastics._kernels.gridded import weighted_cell_sums

from stochastics.gridded.basin import BasinScanPlan, _check_sources, _geometry_arrays, _millimetres, _units
from stochastics.gridded.basin_geometry import BasinDefinition, _frozen
from stochastics.gridded.scan_geometry import GeometryGrid
from stochastics.gridded._basin_artifacts import read_product, write_product
from stochastics.gridded.basin_reader import BasinBlockReader, _basin_chunk_plan
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.scan import _duration, _integer, touched_store_years

__all__ = ["StormSelection", "StormTemplates", "select_top_storms", "extract_storm_templates",
           "write_storm_templates", "read_storm_templates"]
_HOUR = np.timedelta64(3600,"s")


@dataclass(frozen=True, eq=False)
class StormSelection:
    """Descending complete positive storm windows and their source scan identity.

    Parameters
    ----------
    starts : numpy.ndarray
        UTC window starts in descending depth order.
    depths_mm : numpy.ndarray
        Corresponding basin accumulations.
    duration_h : int
        Core duration in hours.
    minimum_separation_h : int
        Enforced minimum start separation.
    requested_count : int
        Requested maximum storm count.
    reason : str
        Completion or insufficient-window explanation.
    scan : BasinScanResult or object
        Source scan, or its standalone provenance restored with templates.
    forced : tuple of bool, default ()
        One flag per storm, true for a forced storm; empty when no forced dates were given.
    would_have_ranked : tuple of bool, default ()
        One flag per storm; empty when no forced dates were given. For a forced storm, true when
        the ranking alone would have selected it, or a window fewer than the separation from it
        (which the forced window displaces); every storm that is not forced came from the
        ranking and is true, including a fill storm that entered only because forced storms
        displaced ranked ones.
    forced_dates : tuple, default ()
        The forced date text that named or admitted each storm, or None; empty when no forced
        dates were given.
    forced_mode : str, default ""
        ``"enter"`` or ``"replace-candidates"``; empty when no forced dates were given.
    """

    starts: np.ndarray
    depths_mm: np.ndarray
    duration_h: int
    minimum_separation_h: int
    requested_count: int
    reason: str
    scan: object
    forced: tuple = ()
    would_have_ranked: tuple = ()
    forced_dates: tuple = ()
    forced_mode: str = ""

    @property
    def statistical(self) -> np.ndarray:
        """Flags of the storms that rate and seasonality statistics count: not forced, or would have ranked."""
        if not self.forced:
            return np.ones(len(self.starts), dtype=bool)
        return ~np.array(self.forced, dtype=bool) | np.array(self.would_have_ranked, dtype=bool)


@dataclass(frozen=True, eq=False)
class StormTemplates:
    """Native incremental rainfall, end stamps, original dates and basin provenance.

    ``basin_mm`` and every ``subbasin_mm`` member have shape (storms, hours).
    Padding is explicit and retained; ``core_offset_h`` locates the ranked window.
    These data have not been normalized to a sampled frequency-curve magnitude.

    Parameters
    ----------
    selection : StormSelection
        Ranked windows and provenance.
    basin : BasinDefinition
        Geometry and weights used for extraction.
    end_stamps : numpy.ndarray
        Hourly interval ends, shaped storms by hours.
    basin_mm : numpy.ndarray
        Native basin-average hourly increments.
    subbasin_mm : dict
        Named subbasin hourly increments.
    core_offset_h : int
        Number of padding hours preceding the ranked core.
    input_entries : tuple
        Extracted source object identities.
    flagged_cell_hours : tuple
        Retained implausible-value counts per storm.
    """

    selection: StormSelection
    basin: object
    end_stamps: np.ndarray
    basin_mm: np.ndarray
    subbasin_mm: dict
    core_offset_h: int
    input_entries: tuple
    flagged_cell_hours: tuple

    def to_pattern_templates(self):
        """Return the portable pattern templates of these storms (the ``StormPatternSet`` adapter's input).

        Returns
        -------
        stochastics.transposition.templates.PatternTemplates
            Equal-weight entries eligible in every month, in millimetres, each starting at its first
            hour's start (the end stamp less one hour) and named with its original window start; the
            basin's physical sub-basin areas come along for the model binding's area check.
        """
        from stochastics.transposition.templates import PatternTemplates
        return PatternTemplates.from_storm_templates(self)

def _select_indices(starts_h, depths, count, separation):
    """Greedy global descending selection with earliest ties and start separation."""
    count = _integer(count,"count")
    separation = _integer(separation,"minimum_separation_h")
    starts_h = np.asarray(starts_h)
    depths = np.asarray(depths)
    if (count < 1 or separation < 1 or starts_h.ndim != 1 or depths.shape != starts_h.shape
            or np.any(np.diff(starts_h) <= 0)):
        raise ValueError("Selection needs positive count/separation and strictly increasing matching starts.")
    remaining = np.where(np.isfinite(depths) & (depths > 0), depths, -np.inf)
    selected = []
    for _ in range(count):
        if not len(remaining):
            break
        index = int(np.argmax(remaining))
        if not np.isfinite(remaining[index]):
            break
        selected.append(index)
        remaining[np.abs(starts_h-starts_h[index]) < separation] = -np.inf
    return np.array(selected,dtype=np.int64)


def _forced_selection(starts, starts_h, depths, count, separation, forced_dates, mode):
    """Return the selected indices and their forced flags, ranked flags and date texts for forced dates."""
    from stochastics.gridded.assemble import (
        FORCED_DATE_MODES,
        ForcedDate,
        forced_candidate_mask,
        parse_forced_dates,
        resolve_forced_dates,
    )

    if mode not in FORCED_DATE_MODES:
        raise ValueError(f"forced_mode must be one of {FORCED_DATE_MODES}; got {mode!r}.")
    given = forced_dates if isinstance(forced_dates, str) else tuple(forced_dates)
    dates = (given if not isinstance(given, str) and given and all(isinstance(d, ForcedDate) for d in given)
             else parse_forced_dates(given))
    complete = np.isfinite(depths)
    if mode == "replace-candidates":
        admitted = forced_candidate_mask(dates, starts) & complete
        indices = _select_indices(starts_h, np.where(admitted, depths, np.nan), count, separation)
        texts = [next(d.text for d in dates if d.first_start <= starts[i] <= d.last_start) for i in indices.tolist()]
        return indices, [False] * len(indices), [True] * len(indices), texts
    if len(dates) > count:
        raise ValueError(f"{len(dates)} forced dates do not fit in a selection of {count} storms.")
    rows = np.flatnonzero(complete)
    try:
        chosen = rows[resolve_forced_dates(dates, starts[rows], depths[rows])]
    except ValueError as error:
        raise ValueError(f"{error} (the basin scan's complete windows are the rows searched)") from None
    for first in range(len(chosen)):
        for second in range(first + 1, len(chosen)):
            if abs(int(starts_h[chosen[first]]) - int(starts_h[chosen[second]])) < separation:
                raise ValueError(f"The forced dates {dates[first].text!r} and {dates[second].text!r} select windows "
                                 f"closer than the {separation}-hour separation.")
    ranked = set(_select_indices(starts_h, depths, count, separation).tolist())
    remaining = depths.copy()
    for index in chosen.tolist():
        remaining[np.abs(starts_h - starts_h[index]) < separation] = np.nan
    fill = (_select_indices(starts_h, remaining, count - len(chosen), separation) if count > len(chosen)
            else np.empty(0, dtype=np.int64))
    indices = np.concatenate([chosen.astype(np.int64), fill])
    order = np.lexsort((starts_h[indices], -depths[indices]))
    flags = [True] * len(chosen) + [False] * len(fill)
    # A forced window would have ranked when it is a ranked window or displaces one (closer than the separation).
    ranked_hours = np.array(sorted(int(starts_h[index]) for index in ranked), dtype=np.int64)
    would = [bool(np.any(np.abs(ranked_hours - int(starts_h[index])) < separation)) for index in chosen.tolist()]
    would += [True] * len(fill)
    texts = [date.text for date in dates] + [None] * len(fill)
    return (indices[order], [flags[i] for i in order.tolist()], [would[i] for i in order.tolist()],
            [texts[i] for i in order.tolist()])


def select_top_storms(scan, *, duration_h=72, count=5, minimum_separation_h=None, forced_dates=None,
                      forced_mode="enter"):
    """Rank historical basin windows using compact summaries and no archive reads.

    Parameters
    ----------
    scan : BasinScanResult
        Completed fixed-basin scan.
    duration_h : int, default 72
        One scanned duration.
    count : int, default 5
        Maximum number of templates.
    minimum_separation_h : int, optional
        Minimum distance between starts; defaults to duration and cannot be shorter.
        Nonoverlap does not establish meteorological independence.
    forced_dates : str or sequence, optional
        Forced storm dates, as ``stochastics.gridded.assemble.parse_forced_dates`` reads them,
        or parsed ``ForcedDate`` values. An exact start must be a complete window of the scan;
        a window selects its complete window with the largest basin depth, the earliest on a
        tie. None, the default, selects by rank alone.
    forced_mode : {"enter", "replace-candidates"}, default "enter"
        ``"enter"`` selects every forced window, at most ``count`` of them at least
        ``minimum_separation_h`` apart, and fills the rest by rank from the windows at least
        that far from every forced one; ``"replace-candidates"`` ranks only the complete
        windows the forced dates admit, so a forced date can be left out.

    Returns
    -------
    StormSelection
        Selected starts, depths, provenance and a reason if fewer storms are available; with
        forced dates, also the forced and would-have-ranked flags of each storm.

    Raises
    ------
    ValueError
        If the duration was not scanned, the separation is shorter than the duration, or the
        forced dates cannot be met.
    """
    duration = _duration(duration_h)
    separation = duration if minimum_separation_h is None else _integer(minimum_separation_h,"minimum_separation_h")
    if separation < duration or duration not in scan.depths_mm:
        raise ValueError("Selection needs a scanned duration and separation at least that duration.")
    starts_h = scan.starts.astype("datetime64[h]").astype(np.int64)
    if forced_dates is None:
        indices = _select_indices(starts_h,scan.depths_mm[duration],count,separation)
        reason = "complete" if len(indices) == count else "fewer complete positive separated windows than requested"
        return StormSelection(_frozen(scan.starts[indices],"datetime64[s]"),_frozen(scan.depths_mm[duration][indices]),
                              duration,separation,count,reason,scan)
    depths = np.asarray(scan.depths_mm[duration], dtype=np.float64)
    count = _integer(count,"count")
    indices, flags, would, texts = _forced_selection(np.asarray(scan.starts).astype("datetime64[s]"), starts_h, depths,
                                                     count, separation, forced_dates, forced_mode)
    reason = "complete" if len(indices) == count else "fewer complete positive separated windows than requested"
    return StormSelection(_frozen(scan.starts[indices],"datetime64[s]"),_frozen(scan.depths_mm[duration][indices]),
                          duration,separation,count,reason,scan,tuple(flags),tuple(would),tuple(texts),forced_mode)


def extract_storm_templates(selection, *, basin=None, cache=None, padding_before_h=0, padding_after_h=0):
    """Read only selected windows and optional padding as native hourly increments.

    Parameters
    ----------
    selection : StormSelection
        Windows selected from a pinned basin scan.
    basin : BasinDefinition, optional
        The exact scanned basin; defaults to selection.scan.plan.basin.
    cache : ChunkCache, optional
        Source cache. Changed scan inputs are refused before extraction.
    padding_before_h, padding_after_h : int, default 0
        Explicit context hours. Missing core or padding support is rejected.

    Returns
    -------
    StormTemplates
        Original rainfall amounts, basin/subbasin series and end-of-hour stamps.
    """
    cache = cache or ChunkCache()
    scan = selection.scan
    basin = basin or scan.plan.basin
    if basin.fingerprint != scan.plan.basin.fingerprint:
        raise ValueError("Template basin differs from the scanned basin.")
    before = _integer(padding_before_h,"padding_before_h")
    after = _integer(padding_after_h,"padding_after_h")
    if min(before,after) < 0:
        raise ValueError("Padding must be nonnegative.")
    _check_sources(cache,scan.input_entries,scan.plan.availability)
    n = len(selection.starts)
    hours = selection.duration_h+before+after
    stamps = np.empty((n,hours),dtype="datetime64[s]")
    basin_mm = np.empty((n,hours))
    subs = {name:np.empty((n,hours)) for name in basin.subbasin_weights}
    entries = set()
    flags = []
    for i,start in enumerate(selection.starts):
        first = start-before*_HOUR
        last = start+(selection.duration_h+after)*_HOUR
        _,coordinate_entries = _basin_chunk_plan(cache,basin,first,first,hours)
        entries.update(coordinate_entries)
        reader = BasinBlockReader(cache,basin,years=touched_store_years(first,first,hours))
        position = flagged = 0
        for stamp,counts in reader.blocks(first+_HOUR,last):
            units,valid = _units(counts,scan.plan.decode_convention)
            if not valid.all():
                raise ValueError("Incomplete basin support in selected storm or requested padding.")
            values = _millimetres(units,scan.plan.decode_convention)
            end = position+len(values)
            stamps[i,position:end] = stamp+np.arange(len(values))*_HOUR
            names = tuple(basin.subbasin_weights)
            stacked = np.ascontiguousarray(np.vstack([basin.weights]+[basin.subbasin_weights[k] for k in names]),
                                           dtype=np.float64)
            means = np.empty((len(values),len(stacked)))
            weighted_cell_sums(np.ascontiguousarray(values,dtype=np.float64),stacked,means)
            basin_mm[i,position:end] = means[:,0]
            for v,name in enumerate(names,1):
                subs[name][i,position:end] = means[:,v]
            flagged += int(np.count_nonzero(values >= scan.plan.flag_threshold_mm))
            position = end
        entries.update(reader.input_entries())
        flags.append(flagged)
    return StormTemplates(selection,basin,_frozen(stamps,stamps.dtype),_frozen(basin_mm),
                          MappingProxyType({k:_frozen(v) for k,v in subs.items()}),before,
                          tuple(sorted(entries)),tuple(flags))


def write_storm_templates(templates, path):
    """Write standalone templates as a digest-checked JSON/NPZ product pair.

    Parameters
    ----------
    templates : StormTemplates
        Native templates from extraction.
    path : path-like
        Product stem; .json and .npz extensions are assigned by the writer.

    Returns
    -------
    str
        Product content fingerprint.
    """
    selection = templates.selection
    scan = selection.scan
    basin = templates.basin
    arrays = _geometry_arrays(basin)
    arrays.update(starts=selection.starts,depths=selection.depths_mm,end_stamps=templates.end_stamps,
                  basin_mm=templates.basin_mm)
    arrays.update({f"rain_{i}":v for i,v in enumerate(templates.subbasin_mm.values())})
    metadata = dict(grid=asdict(basin.grid),weighting=basin.weighting,subbasins=list(basin.subbasin_fractions),
                    settings=scan.plan.identity,availability=scan.plan.availability,
                    coordinate_entries=scan.plan.coordinate_entries,
                    scan_fingerprint=scan.fingerprint,scan_inputs=scan.input_entries,
                    input_entries=templates.input_entries,flagged_cell_hours=templates.flagged_cell_hours,
                    duration_h=selection.duration_h,minimum_separation_h=selection.minimum_separation_h,
                    requested_count=selection.requested_count,reason=selection.reason,
                    core_offset_h=templates.core_offset_h,depth_unit="mm",stamp_convention="interval-end")
    if selection.forced:
        metadata.update(forced=list(selection.forced),would_have_ranked=list(selection.would_have_ranked),
                        forced_dates=list(selection.forced_dates),forced_mode=selection.forced_mode)
    return write_product(path,"storm-templates",metadata,arrays)


def read_storm_templates(path):
    """Read standalone templates without the source cache or a full scan summary.

    Parameters
    ----------
    path : path-like
        Product stem, .json or .npz path.

    Returns
    -------
    StormTemplates
        Digest-verified data ready for model binding.
    """
    meta,arrays = read_product(path,"storm-templates")
    basin = BasinDefinition(GeometryGrid(**meta["grid"]),arrays["fractions"],arrays["cell_areas_m2"],
                            {name:arrays[f"sub_{i}"] for i,name in enumerate(meta["subbasins"])},meta["weighting"])
    settings = meta["settings"]
    if basin.fingerprint != settings["basin"]:
        raise ValueError("Template geometry fingerprint differs from source scan.")
    plan = BasinScanPlan(basin,np.datetime64(settings["first_start"],"s"),np.datetime64(settings["last_start"],"s"),
                        tuple(settings["durations_h"]),settings["include_cell_maxima"],settings["decode_convention"],
                        settings["flag_threshold_mm"],{},meta["availability"],settings["environment"],
                        tuple(map(tuple,meta["coordinate_entries"])))
    source = SimpleNamespace(plan=plan,fingerprint=meta["scan_fingerprint"],input_entries=tuple(map(tuple,meta["scan_inputs"])))
    selection = StormSelection(_frozen(arrays["starts"],"datetime64[s]"),_frozen(arrays["depths"]),
                               meta["duration_h"],meta["minimum_separation_h"],meta["requested_count"],meta["reason"],source,
                               tuple(meta.get("forced",())),tuple(meta.get("would_have_ranked",())),
                               tuple(meta.get("forced_dates",())),meta.get("forced_mode",""))
    return StormTemplates(selection,basin,_frozen(arrays["end_stamps"],"datetime64[s]"),_frozen(arrays["basin_mm"]),
                          MappingProxyType({name:_frozen(arrays[f"rain_{i}"]) for i,name in enumerate(meta["subbasins"])}),
                          meta["core_offset_h"],tuple(map(tuple,meta["input_entries"])),tuple(meta["flagged_cell_hours"]))
