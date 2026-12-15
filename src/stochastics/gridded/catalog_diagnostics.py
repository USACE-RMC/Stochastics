"""Compute event concentration diagnostics, explicitly separate from frequency ARFs."""
from __future__ import annotations

import csv
import hashlib
from datetime import datetime, timedelta
import os
from pathlib import Path
import numpy as np

from stochastics._kernels.gridded import weighted_cell_sums, window_sums

from stochastics.catalog.blob import (BlobIntegrityError, BlobStorm, _byte_view, _read_block, _read_doubles,
                   _stream_grid_presence, _stream_prefix, _stream_region,
                   _stream_storm_fields, read_blob_header)
from stochastics.gridded.scan import _duration, _integer

__all__ = ["catalog_table_diagnostics", "catalog_storm_diagnostics"]


def catalog_table_diagnostics(table, *, basin_fingerprint, expected_basin_fingerprint):
    """Report native recorded mean/max ratios without interpreting them as ARFs.

    Parameters
    ----------
    table : path-like or iterable of mappings
        Existing statistics CSV or rows containing mean and max.
    basin_fingerprint, expected_basin_fingerprint : str
        Matching caller-verified identities of the table basin and requested basin.
        The legacy table cannot establish this identity by itself.

    Returns
    -------
    tuple of dict
        Original fields plus event ratio and explicit native weighting, rounding,
        best-placement and unknown-completeness labels. No historical top-k claim.
    """
    if not basin_fingerprint or basin_fingerprint != expected_basin_fingerprint:
        raise ValueError("Recorded table basin identity does not match the requested basin.")
    if isinstance(table,(str,os.PathLike)):
        with open(table,newline="",encoding="utf-8-sig") as stream:
            table = list(csv.DictReader(stream))
    rows = []
    for source in table:
        mean, maximum = float(source["mean"]),float(source["max"])
        valid = np.isfinite(mean) and np.isfinite(maximum) and mean >= 0 and maximum > 0
        rows.append(dict(source, event_ratio=mean/maximum if valid else None,
                         status="ok" if valid else "invalid_or_zero_depth",kind="recorded_event_ratio",
                         basin_fingerprint=basin_fingerprint,weighting="native-recorded",
                         rounding="native-recorded",placement="native-recorded-best",
                         completeness="unknown"))
    return tuple(rows)


def _reduce(index, storm, block, rows, cols, weights, duration, identity, unit, fingerprint,
            validity=None, validity_fingerprint=None):
    """Reduce one bounded block on explicit support and one native accumulation grid."""
    row = dict(storm_index=index,storm_date=storm.storm_date.isoformat(),kind="catalog_event_ratio",
               basin_fingerprint=identity,catalog_fingerprint=fingerprint,depth_unit=unit,
               completeness="unknown",duration_h=duration,status="ok",event_ratio=None,
               basin_depth=None,maximum_cell_depth=None,window_start=None,
               validity_fingerprint=validity_fingerprint)
    rr,cc = rows-storm.footprint_row,cols-storm.footprint_column
    if np.any(rr < 0) or np.any(cc < 0) or np.any(rr >= storm.rows) or np.any(cc >= storm.columns):
        row["status"] = "insufficient_footprint"
        return row
    if validity is not None and not validity[rows,cols].all():
        row.update(status="known_unobserved_support",completeness="known_incomplete")
        return row
    if not np.isfinite(storm.step_hours) or storm.step_hours <= 0:
        row["status"] = "incompatible_time_step"
        return row
    steps = duration/storm.step_hours
    if steps != int(steps) or steps < 1:
        row["status"] = "incompatible_time_step"
        return row
    steps = int(steps)
    if storm.steps < steps:
        row["status"] = "insufficient_duration"
        return row
    values = block[:,rr,cc].astype(np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        row["status"] = "invalid_values"
        return row
    # Each cell's window is summed afresh in time order, then cells are weighted in cell order.
    count = len(values)-steps+1
    by_cell = np.empty((values.shape[1],count))
    for c in range(values.shape[1]):
        window_sums(np.ascontiguousarray(values[:,c]),steps,by_cell[c])
    sums = np.ascontiguousarray(by_cell.T)
    means = np.empty((count,1))
    weighted_cell_sums(sums,np.ascontiguousarray(np.asarray(weights,dtype=np.float64)[None,:]),means)
    means = means[:,0]
    best = int(np.argmax(means))
    maximum = float(sums[best].max())
    row.update(basin_depth=float(means[best]),maximum_cell_depth=maximum,
               event_ratio=float(means[best])/maximum if maximum > 0 else None,
               window_start=(storm.storm_date+timedelta(hours=best*storm.step_hours)).isoformat())
    if maximum == 0:
        row["status"] = "zero_depth"
    return row


def catalog_storm_diagnostics(catalog, *, grid, weights, basin_fingerprint, depth_unit, duration_h=72, offset=(0,0)):
    """Reduce a verified blob or loaded catalog at home or explicit integer offsets.

    Parameters
    ----------
    catalog : path-like or stochastics.catalog.StormCatalog
        Blob paths are hashed in full in the same streaming pass as diagnostics; a loaded
        catalog carries its own content fingerprint.
    grid : stochastics.geometry.Grid
        Grid on which caller-rasterized weights are defined; must equal catalog grid.
    weights : array-like
        Nonnegative area weights shaped like grid, with positive total.
    basin_fingerprint : str
        Identity of the caller's basin/mask preparation.
    depth_unit : str
        Explicit native depth unit ("mm" or "in"); no rescaling is performed.
    duration_h : int, default 72
        Duration; must be a whole number of a storm's native steps.
    offset : pair of int, default (0, 0)
        Shift of the watershed sampling cells on the catalog grid. Informational
        storm source-centroid fields never imply a translation.

    Returns
    -------
    tuple of dict
        Per-storm ratios of basin depth to the largest cell accumulation in the
        same peak-basin window. Catalogs lack per-hour observation masks, so
        completeness remains unknown even when the block is finite. Known invalid
        support in a blob's data-valid grid is refused and that grid is separately
        fingerprinted because it lies outside the catalog content fingerprint.
    """
    duration = _duration(duration_h)
    values = np.asarray(weights,dtype=float)
    if (values.shape != grid.shape or not np.isfinite(values).all() or np.any(values < 0)
            or values.sum() <= 0 or not basin_fingerprint or depth_unit not in ("mm","in")):
        raise ValueError("Diagnostics need finite nonnegative grid weights, basin identity and explicit depth units.")
    if len(offset) != 2:
        raise ValueError("offset must contain row and column offsets.")
    rows,cols = np.nonzero(values > 0)
    w = values[rows,cols]/values.sum()
    rows = rows + _integer(offset[0],"row offset")
    cols = cols + _integer(offset[1],"column offset")
    result = []
    if isinstance(catalog,(str,os.PathLike)):
        source = Path(catalog)
        header = read_blob_header(source)
        if grid != header.grid:
            raise ValueError("Diagnostic mask grid differs from the catalog grid.")
        buffer = np.empty(max([s.value_count for s in header.storms]+[1]),dtype="<f4")
        stream = _stream_prefix(grid,header.record_years,header.arrival_rate,header.arrival_rate_source,
                                header.duration_hours,header.time_separation_hours)
        with source.open("rb",buffering=0) as handle:
            validity = validity_fingerprint = None
            if header.data_valid is not None:
                span = header.data_valid
                raw = _read_doubles(handle,header.payload_offset+span.offset,span.count,source)
                validity_fingerprint = hashlib.sha256(_byte_view(raw)).hexdigest()
                if not np.isin(raw,[0.,1.]).all():
                    raise ValueError("Catalog data-valid grid must contain only zero or one.")
                validity = raw.reshape(grid.shape).astype(bool)
            for span in (header.nominal_occurrence,header.climatology_adjustment):
                _stream_grid_presence(stream,None if span is None else span.count)
                if span is not None:
                    _stream_region(stream,handle,header.payload_offset+span.offset,span.nbytes,_byte_view(buffer),source)
            stream.int32(len(header.storms))
            for i,storm in enumerate(header.storms):
                block = _read_block(handle,header,i,source,buffer)  # decoded into the buffer when compressed
                _stream_storm_fields(stream,storm)
                stream.raw(_byte_view(block))
                result.append(_reduce(i,storm,block.reshape(storm.shape),rows,cols,w,duration,
                                      basin_fingerprint,depth_unit,header.content_fingerprint,validity,validity_fingerprint))
        if stream.hexdigest() != header.content_fingerprint:
            raise BlobIntegrityError("Catalog diagnostic pass did not reproduce the catalog content fingerprint.")
    else:
        if grid != catalog.grid:
            raise ValueError("Diagnostic mask grid differs from the catalog grid.")
        for i,s in enumerate(catalog.storms):
            date = datetime(1,1,1)+timedelta(seconds=s.storm_date_ticks//10_000_000)
            storm = BlobStorm(date,s.step_hours,s.exposure_years,s.source_basin_average_depth,s.source_row,
                              s.source_column,s.footprint_row,s.footprint_column,s.steps,s.footprint_rows,
                              s.footprint_columns,0)
            result.append(_reduce(i,storm,s.block,rows,cols,w,duration,basin_fingerprint,depth_unit,
                                  catalog.content_fingerprint))
    for row in result:
        row["offset"] = tuple(map(int,offset))
    return tuple(result)
