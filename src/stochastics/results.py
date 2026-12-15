"""Write and read the frequency-curve results of a stochastic simulation run.

The frequency-curve results (contract Section 12,
``stochastics.results.frequency-curves`` 1.2) are the frozen routed products
of one stochastic simulation run, whichever model produced it: per-target
annual frequency curves in both axis orientations and, for storm-transposition
runs, per-event peak responses that join back to the Section 10 event manifest
by ``event_id``. Each artifact is Parquet primary
with a CSV twin, embeds the same metadata, and is byte-for-byte reproducible.

- ``curves_table`` builds the curves table from a run's results export.
- ``responses_table`` builds the responses table from a run's event-log export.
- ``manifest_from_event_log`` builds the Section 10 event-manifest table of the
  distinct logged events.
- ``write_frequency_curves`` and ``write_responses`` write an artifact and its
  CSV twin.
- ``read_frequency_curves`` and ``read_responses`` read them back with metadata.
- ``file_sha256`` hashes a written artifact for cross-artifact metadata pins, and ``files_sha256``
  an ordered set of them.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pynumerics.statistics import column_means, column_percentiles

from stochastics.gridded._files import is_sha256, replace_with_retry, reserved_partial
from stochastics.gridded._files import sha256_file as file_sha256
from stochastics.identity import sha256_hex
from stochastics.gridded.manifest import (
    MANIFEST_CONTRACT,
    MANIFEST_CONTRACT_VERSION,
    event_ids,
    manifest_table,
)

__all__ = [
    "RESULTS_CONTRACT",
    "RESULTS_CONTRACT_VERSION",
    "curves_table",
    "file_sha256",
    "files_sha256",
    "manifest_from_event_log",
    "read_frequency_curves",
    "read_responses",
    "responses_table",
    "write_frequency_curves",
    "write_responses",
]

# Stable file-format identifier (contracts Section 0.1).
RESULTS_CONTRACT = "stochastics.results.frequency-curves"
"""Contract identifier of frequency-curve results."""

RESULTS_CONTRACT_VERSION = "1.2"
"""Version written for the contract; readers accept major version 1. Revision 1.1
made the storm-transposition entries (``catalog_fingerprint``, ``lambda_basin``,
``basin_hit_probability``) conditional on the design name so rainfall-frequency runs
could write the same artifact. Revision 1.2 requires them in every artifact again:
a transposition design carries its values, and the designs without a storm catalog
(``RainfallFrequencySimulation``, ``VolumeFrequencySimulation``) carry the sentinels
``""``, ``nan`` and ``nan``. Their 1.1 artifacts, which omit the entries, stay
readable."""

_CURVES_FIELDS = [
    pa.field("element", pa.string(), nullable=False),
    pa.field("output_type", pa.string(), nullable=False),
    pa.field("axis", pa.string(), nullable=False),
    pa.field("x", pa.float64(), nullable=False),
    pa.field("value", pa.float64(), nullable=False),
    pa.field("standard_error", pa.float64(), nullable=False),
    pa.field("p05", pa.float64(), nullable=False),
    pa.field("p25", pa.float64(), nullable=False),
    pa.field("p50", pa.float64(), nullable=False),
    pa.field("p75", pa.float64(), nullable=False),
    pa.field("p95", pa.float64(), nullable=False),
    pa.field("realization_count", pa.int32(), nullable=False),
]
CURVES_SCHEMA = pa.schema(_CURVES_FIELDS)
"""Schema of the curves table, in contract column order."""

_PERCENTILES = (5, 25, 50, 75, 95)
# Stable file-format identifier (contracts Section 0.1).
_METADATA_KEY = "stochastics"
_METADATA_FIELDS = ("contract", "version", "design", "strata_count", "events_per_stratum",
                    "seed", "unit_system", "configuration_hash", "generator",
                    "generator_version")
_TRANSPOSITION_METADATA_FIELDS = ("catalog_fingerprint", "lambda_basin",
                                  "basin_hit_probability")
_NON_TRANSPOSITION_DESIGNS = frozenset({"RainfallFrequencySimulation", "VolumeFrequencySimulation"})
"""Designs without a storm catalog; their transposition entries carry the sentinels."""
_FLOAT_METADATA = ("lambda_basin", "basin_hit_probability")
_INT_METADATA = ("strata_count", "events_per_stratum", "seed")
_CSV_BATCH_ROWS = 8784


def files_sha256(paths: Sequence[str | os.PathLike[str]]) -> str:
    """Return the SHA-256 of the files' digests joined by newlines, in order (one file: its own digest).

    Parameters
    ----------
    paths : sequence of path-like
        The files, at least one.

    Returns
    -------
    str
        The lower-case hexadecimal digest.

    Raises
    ------
    ValueError
        If ``paths`` is empty.
    """
    digests = [file_sha256(path) for path in paths]
    if not digests:
        raise ValueError("files_sha256 needs at least one file.")
    if len(digests) == 1:
        return digests[0]
    return sha256_hex("\n".join(digests).encode("ascii"))


def _ensemble_mean(curves: Sequence[np.ndarray]) -> np.ndarray:
    """Average realization curves node by node over their finite members (RMC.Numerics ``Statistics.ColumnMeans``).

    Each node's finite members are summed sequentially in realization order and divided by their count (a
    running sum, so the result does not depend on a library's summation order): non-finite member values
    (a realization with fewer than two support points reports NaN levels) are excluded, NaN where no member is
    finite. With every member finite it is the plain mean.
    """
    stacked = np.stack([np.asarray(curve, dtype=np.float64) for curve in curves])
    means, _ = column_means(stacked)
    return means


def _percentile_rows(curves: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Return the per-node ensemble percentiles, one array per percentile level.

    Percentiles interpolate linearly on zero-based ranks (type 7) through RMC.Numerics ``Statistics.Percentile``,
    the routine ``FrequencyEnsembleResult.GetLevelPercentilesAtAep`` calls, over the finite members of each node
    (NaN where none is finite), as that member excludes non-finite members. Every node goes through one
    ``Statistics.ColumnPercentiles`` call.
    """
    stacked = np.stack([np.asarray(curve, dtype=np.float64) for curve in curves])
    table, _ = column_percentiles(stacked, [k / 100.0 for k in _PERCENTILES])
    return list(table)


def curves_table(results: Mapping[str, Any]) -> pa.Table:
    """Build the contract curves table from converted run results.

    One row per (recording target, axis, grid node): ``aep-at-level`` rows read
    the annual AEP on the run's level grid in ascending level order, then
    ``level-at-aep`` rows read levels on the run's annual AEP grid in
    descending annual AEP order (a driver grid stored ascending is reversed on
    write). Single-pass runs (one realization) carry the
    realization curve as ``value``, the reference delta-method standard errors on
    the ``aep-at-level`` rows, and NaN percentile columns; full-uncertainty runs
    carry the expected-probability mean as ``value``, NaN standard errors, and
    type 7 ensemble percentiles.

    Parameters
    ----------
    results : collections.abc.Mapping
        Converted results from a run's results export.

    Returns
    -------
    pyarrow.Table
        The table with schema ``CURVES_SCHEMA``.

    Raises
    ------
    ValueError
        If the results hold no targets, or a target retains no realization
        curves.
    """
    targets = results["targets"]
    if not targets:
        raise ValueError("The results hold no recording targets.")
    columns: dict[str, list[Any]] = {field.name: [] for field in CURVES_SCHEMA}

    def add_axis(target: Mapping[str, Any], axis: str, x_grid: np.ndarray,
                 curves: Sequence[np.ndarray], standard_errors: np.ndarray | None) -> None:
        count = int(target["realization_count"])
        if count == 1:
            values = np.asarray(curves[0], dtype=np.float64)
            percentiles = [np.full(len(x_grid), np.nan)] * len(_PERCENTILES)
        else:
            values = _ensemble_mean(curves)
            percentiles = _percentile_rows(curves)
        if standard_errors is None or len(standard_errors) == 0 or count != 1:
            errors = np.full(len(x_grid), np.nan)
        else:
            errors = np.asarray(standard_errors, dtype=np.float64)
        columns["element"].extend([target["element"]] * len(x_grid))
        columns["output_type"].extend([target["output_type"]] * len(x_grid))
        columns["axis"].extend([axis] * len(x_grid))
        columns["x"].extend(float(value) for value in x_grid)
        columns["value"].extend(float(value) for value in values)
        columns["standard_error"].extend(float(value) for value in errors)
        for name, level_values in zip(("p05", "p25", "p50", "p75", "p95"), percentiles):
            columns[name].extend(float(value) for value in level_values)
        columns["realization_count"].extend([count] * len(x_grid))

    for target in targets:
        if not target["aep_curves"] or not target["level_curves"]:
            raise ValueError(f"Target {target['element']!r} retains no realization curves; "
                             "run with full-ensemble retention.")
        add_axis(target, "aep-at-level", np.asarray(target["levels"], dtype=np.float64),
                 target["aep_curves"], np.asarray(target["standard_errors"], dtype=np.float64))
        # The contract fixes level-at-aep rows descending in annual AEP; the
        # driver stores its grid ascending, so the rows reverse on write.
        aeps = np.asarray(target["exceedance_probabilities"], dtype=np.float64)
        level_curves = target["level_curves"]
        if len(aeps) > 1 and aeps[0] < aeps[-1]:
            aeps = aeps[::-1]
            level_curves = [np.asarray(curve, dtype=np.float64)[::-1] for curve in level_curves]
        add_axis(target, "level-at-aep", aeps, level_curves, None)

    arrays = []
    for field in CURVES_SCHEMA:
        if field.name == "realization_count":
            arrays.append(pa.array(np.asarray(columns[field.name], dtype=np.int32), type=field.type))
        elif pa.types.is_floating(field.type):
            arrays.append(pa.array(np.asarray(columns[field.name], dtype=np.float64), type=field.type))
        else:
            arrays.append(pa.array(columns[field.name], type=field.type))
    return pa.Table.from_arrays(arrays, schema=CURVES_SCHEMA)


def _response_column(element: str, output_type: str) -> str:
    """Return the response column name of one recording target."""
    return f"peak__{element}__{output_type}"


def responses_table(log: Mapping[str, Any], catalog_fingerprint: str) -> pa.Table:
    """Build the contract responses table from an exported event log.

    One row per logged event in log order: the Section 10 ``event_id``, the
    realization index, and one ``peak__<element>__<output_type>`` column per
    recording target. Peaks of skipped and failed events are NaN.

    Parameters
    ----------
    log : collections.abc.Mapping
        A run's exported event log.
    catalog_fingerprint : str
        Content fingerprint of the run's bound catalog, 64 lower-case
        hexadecimal characters.

    Returns
    -------
    pyarrow.Table
        The responses table: ``event_id`` (string), ``realization`` (int32),
        and one float64 peak column per recording target in run order.

    Raises
    ------
    ValueError
        If the log holds no rows or no recording targets.
    """
    rows = len(log["storm_indices"])
    if rows == 0:
        raise ValueError("The event log holds no rows.")
    names = log["target_element_names"]
    types = log["target_output_types"]
    if not names:
        raise ValueError("The event log holds no recording targets.")
    identifiers = event_ids(catalog_fingerprint, log["storm_indices"],
                            log["placement_indices"], log["multipliers"])
    unrouted = np.asarray(log["skipped"], dtype=bool) | np.asarray(log["failed"], dtype=bool)
    fields = [pa.field("event_id", pa.string(), nullable=False),
              pa.field("realization", pa.int32(), nullable=False)]
    arrays = [pa.array(identifiers, type=pa.string()),
              pa.array(np.asarray(log["realization_indices"], dtype=np.int32), type=pa.int32())]
    for name, output_type, outcomes in zip(names, types, log["outcomes"]):
        peaks = np.asarray(outcomes, dtype=np.float64).copy()
        peaks[unrouted] = np.nan
        fields.append(pa.field(_response_column(name, output_type), pa.float64(), nullable=False))
        arrays.append(pa.array(peaks, type=pa.float64()))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


def manifest_from_event_log(
    log: Mapping[str, Any],
    *,
    catalog_fingerprint: str,
    storm_dates: Sequence[str],
    grid_columns: int,
    lambda_basin: float,
    design: str,
    depth_unit: str,
    generator: str,
    generator_version: str,
    basin_hit_probability: float = 1.0,
) -> tuple[pa.Table, dict[str, Any]]:
    """Build the Section 10 event manifest of the distinct logged events.

    Each distinct (storm, placement, multiplier) draw becomes one manifest row
    in first-occurrence log order; repeated draws fold their probability masses
    into one row. The annual AEP of each event is the Poisson composition
    ``1 - exp(-lambda_basin * G(d))``, with ``G`` the weighted
    greater-or-equal exceedance of the event's basin-average depth under the
    log's own design measure, clamped to at most 1 like the reference assembler.

    Parameters
    ----------
    log : collections.abc.Mapping
        A run's exported single-pass event log;
        logs holding more than one realization are refused, because a manifest
        describes one design measure.
    catalog_fingerprint : str
        Content fingerprint of the run's bound catalog.
    storm_dates : sequence of str
        ``YYYY-MM-DDTHH:MM:SS`` storm dates indexed by catalog storm index.
    grid_columns : int
        Column count of the catalog grid, for decoding flat placement indices.
    lambda_basin : float
        The run's annualizing basin rate, in events per year.
    design : str
        The manifest design label, one of the contract designs, normally
        ``"uniform-mc"`` for a uniform storm-transposition run. The metadata's
        ``normalization`` follows the design: ``"stratified-is"`` declares
        ``self-normalized-within-stratum`` (the log carries exact per-stratum
        masses), every other design ``unnormalized``.
    depth_unit : str
        The catalog's depth unit, for example ``"in"``.
    generator : str
        Producing tool, recorded in the metadata.
    generator_version : str
        Producing tool version, recorded in the metadata.
    basin_hit_probability : float, default 1.0
        Thinning probability used to compute ``lambda_basin``.

    Returns
    -------
    table : pyarrow.Table
        The manifest table, checked by
        ``stochastics.gridded.manifest.manifest_table``.
    metadata : dict
        The contract metadata, ready for
        ``stochastics.gridded.manifest.write_event_manifest``.

    Raises
    ------
    ValueError
        If the log spans more than one realization, holds no rows, or a storm
        index has no storm date.
    """
    realizations = np.asarray(log["realization_indices"], dtype=np.int32)
    if len(realizations) == 0:
        raise ValueError("The event log holds no rows.")
    if realizations.min() != realizations.max():
        raise ValueError("The event log spans more than one realization; a manifest "
                         "describes one design measure.")
    storms = np.asarray(log["storm_indices"], dtype=np.int32)
    placements = np.asarray(log["placement_indices"], dtype=np.int32)
    multipliers = np.asarray(log["multipliers"], dtype=np.float64)
    weights = np.asarray(log["weights"], dtype=np.float64)
    depths = np.asarray(log["basin_average_depths"], dtype=np.float64)
    strata = np.asarray(log["bin_indices"], dtype=np.int32)
    if int(storms.max()) >= len(storm_dates):
        raise ValueError(f"Storm index {int(storms.max())} has no storm date; "
                         f"{len(storm_dates)} dates were given.")

    identifiers = event_ids(catalog_fingerprint, storms, placements, multipliers)
    order = np.argsort(depths, kind="stable")[::-1]
    cumulative = np.cumsum(weights[order])
    # G(d) with greater-or-equal semantics: the accumulated mass through the
    # last event whose depth still reaches d, clamped like the reference assembler.
    ranks = np.searchsorted(-depths[order], -depths, side="right") - 1
    exceedance = np.minimum(cumulative[ranks], 1.0)
    aep_annual = -np.expm1(-float(lambda_basin) * exceedance)

    first_rows: dict[str, int] = {}
    folded_weights: dict[str, float] = {}
    for row, identifier in enumerate(identifiers):
        if identifier in folded_weights:
            folded_weights[identifier] += float(weights[row])
        else:
            first_rows[identifier] = row
            folded_weights[identifier] = float(weights[row])
    kept = np.fromiter(first_rows.values(), dtype=np.int64, count=len(first_rows))
    columns = {
        "event_id": np.array([identifiers[row] for row in kept], dtype=object),
        "storm_index": storms[kept],
        "storm_date": np.array([storm_dates[int(index)] for index in storms[kept]], dtype=object),
        "placement_index": placements[kept],
        "placement_row": (placements[kept] // int(grid_columns)).astype(np.int32),
        "placement_col": (placements[kept] % int(grid_columns)).astype(np.int32),
        "multiplier": multipliers[kept],
        "weight": np.array([folded_weights[identifiers[row]] for row in kept], dtype=np.float64),
        "stratum": np.array([str(int(value)) for value in strata[kept]], dtype=object),
        "design": np.array([design] * len(kept), dtype=object),
        "catalog_fingerprint": np.array([catalog_fingerprint] * len(kept), dtype=object),
        "basin_average_depth": depths[kept],
        "aep_annual": aep_annual[kept],
    }
    metadata = {
        "contract": MANIFEST_CONTRACT,
        "version": MANIFEST_CONTRACT_VERSION,
        "lambda_basin": float(lambda_basin),
        "basin_hit_probability": float(basin_hit_probability),
        "depth_unit": depth_unit,
        # Stratified-IS logs carry the exact per-stratum masses (each
        # stratum's weights sum to its probability mass), which the contract
        # names self-normalized-within-stratum; the other designs' weights are
        # their raw definitions, the contract's unnormalized reading.
        "normalization": ("self-normalized-within-stratum"
                          if design == "stratified-is" else "unnormalized"),
        "generator": generator,
        "generator_version": generator_version,
    }
    return manifest_table(columns), metadata


def _checked_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int]:
    """Return results metadata sorted by key after checking it against the contract."""
    document: dict[str, str | int] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or "\r" in key or "\n" in key:
            raise ValueError(f"Metadata keys must be single-line strings; got {key!r}.")
        if key in _FLOAT_METADATA:
            document[key] = repr(float(value))
        elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            document[key] = int(value)
        elif isinstance(value, str) and "\r" not in value and "\n" not in value:
            document[key] = value
        else:
            raise ValueError(f"Metadata {key} must be a single-line string or an integer; got {value!r}.")
    missing = [key for key in _METADATA_FIELDS + _TRANSPOSITION_METADATA_FIELDS if key not in document]
    if missing:
        raise ValueError(f"Results metadata lacks {missing}.")
    if document["contract"] != RESULTS_CONTRACT or document["version"] != RESULTS_CONTRACT_VERSION:
        raise ValueError(f"Results metadata must name contract {RESULTS_CONTRACT!r} version "
                         f"{RESULTS_CONTRACT_VERSION!r}; got contract {document['contract']!r} "
                         f"version {document['version']!r}.")
    # Contract 1.2: every design carries the transposition entries; a driver without a storm
    # catalog carries the sentinels, and every other design carries real values.
    sentinel = document["design"] in _NON_TRANSPOSITION_DESIGNS
    fingerprint = document["catalog_fingerprint"]
    if sentinel and fingerprint != "":
        raise ValueError(f"Metadata catalog_fingerprint of {document['design']}, which binds no storm catalog, "
                         f"must be the empty sentinel; got {fingerprint!r}.")
    if not sentinel and (not isinstance(fingerprint, str) or not fingerprint):
        raise ValueError(f"Metadata catalog_fingerprint must name the bound storm catalog of design "
                         f"{document['design']!r}; got {fingerprint!r}.")
    for key in _FLOAT_METADATA:
        parsed = float(str(document[key]))
        if sentinel and not np.isnan(parsed):
            raise ValueError(f"Metadata {key} of {document['design']}, which binds no storm catalog, must be "
                             f"the sentinel nan; got {document[key]!r}.")
        if not sentinel and (not np.isfinite(parsed) or parsed < 0.0):
            raise ValueError(f"Metadata {key} must be a finite non-negative number; got {document[key]!r}.")
    for key in _INT_METADATA:
        if not isinstance(document[key], int):
            raise ValueError(f"Metadata {key} must be an integer; got {document[key]!r}.")
    if "flags" in document:
        try:
            flags = json.loads(str(document["flags"]))
        except ValueError as error:
            raise ValueError(f"Metadata flags must be a JSON array; got {document['flags']!r}.") from error
        if not isinstance(flags, list) or not all(
                isinstance(flag, dict) and all(isinstance(flag.get(k), str) for k in ("source", "code", "severity",
                                                                                      "message"))
                for flag in flags):
            raise ValueError("Metadata flags must be a JSON array of {source, code, severity, message} records.")
    if "manifest_sha256" in document and not is_sha256(str(document["manifest_sha256"])):
        raise ValueError("Metadata manifest_sha256 must be 64 lower-case hexadecimal characters; "
                         f"got {document['manifest_sha256']!r}.")
    return dict(sorted(document.items()))


def _write_artifact(stem: str | os.PathLike[str], suffix: str, table: pa.Table,
                    metadata: Mapping[str, Any], checker: Any = None) -> tuple[Path, Path]:
    """Write one results artifact as Parquet and its CSV twin, atomically (``checker`` validates the metadata)."""
    document = (checker or _checked_metadata)(metadata)
    if table.num_rows == 0:
        raise ValueError("A results artifact needs at least one row.")
    checked = table.replace_schema_metadata(None).combine_chunks()
    if any(column.null_count for column in checked.columns):
        raise ValueError("Results columns must not hold nulls; encode undefined reads as NaN.")
    base = Path(stem)
    parquet_path = base.with_name(base.name + f".{suffix}.parquet")
    csv_path = base.with_name(base.name + f".{suffix}.csv")

    annotated = checked.replace_schema_metadata(
        {_METADATA_KEY: json.dumps(document, sort_keys=True, ensure_ascii=False)})
    # Each write stages in a partial of its own, so concurrent writers of one stem never
    # share a staged file; a writer that fails removes only its own partial.
    with reserved_partial(parquet_path) as temporary:
        pq.write_table(annotated, str(temporary), version="2.6", compression="zstd",
                       use_dictionary=False, write_statistics=True)
        with open(temporary, "r+b") as handle:
            os.fsync(handle.fileno())
        replace_with_retry(temporary, parquet_path)

    names = checked.schema.names
    columns = [checked.column(name).to_numpy(zero_copy_only=False) for name in names]
    floating = [pa.types.is_floating(field.type) for field in checked.schema]
    with reserved_partial(csv_path) as temporary:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            for key, value in document.items():
                handle.write(f"# {key}: {value}\n")
            handle.write(",".join(names) + "\n")
            for start in range(0, checked.num_rows, _CSV_BATCH_ROWS):
                stop = min(start + _CSV_BATCH_ROWS, checked.num_rows)
                cells: list[list[str]] = []
                for is_float, values in zip(floating, columns):
                    part = values[start:stop]
                    if is_float:
                        cells.append([repr(value) for value in part.tolist()])
                    else:
                        cells.append([str(value) for value in part.tolist()])
                handle.write("".join(",".join(row) + "\n" for row in zip(*cells)))
            handle.flush()
            os.fsync(handle.fileno())
        replace_with_retry(temporary, csv_path)
    return parquet_path, csv_path


def write_frequency_curves(stem: str | os.PathLike[str], table: pa.Table,
                           metadata: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write the curves artifact as Parquet and its CSV twin.

    The Parquet file stores the metadata as JSON with sorted keys under the
    key-value entry ``stochastics``; the CSV twin starts with one
    ``# key: value`` line per metadata entry in sorted key order, then the
    header and rows with LF line endings and shortest round-trip floats. Both
    files are written atomically.

    Parameters
    ----------
    stem : str or os.PathLike
        Output stem; the files are ``<stem>.curves.parquet`` and
        ``<stem>.curves.csv``.
    table : pyarrow.Table
        Curves table from ``curves_table``.
    metadata : collections.abc.Mapping
        The contract metadata: ``contract``, ``version``,
        ``catalog_fingerprint``, ``design``, ``strata_count``,
        ``events_per_stratum``, ``seed``, ``lambda_basin``,
        ``basin_hit_probability``, ``unit_system``, ``configuration_hash``,
        ``generator``, ``generator_version``, and optionally
        ``manifest_sha256``. A driver without a storm catalog
        (``RainfallFrequencySimulation``, ``VolumeFrequencySimulation``) carries
        the sentinels ``catalog_fingerprint=""`` and ``lambda_basin`` and
        ``basin_hit_probability`` equal to nan.

    Returns
    -------
    parquet_path : pathlib.Path
        Path of the Parquet file written.
    csv_path : pathlib.Path
        Path of the CSV twin written.

    Raises
    ------
    ValueError
        If the table does not carry the curves schema or the metadata violates
        the contract.
    """
    if not isinstance(table, pa.Table) or not table.schema.equals(CURVES_SCHEMA):
        raise ValueError("The table does not have the curves schema; build it with curves_table.")
    return _write_artifact(stem, "curves", table, metadata)


def write_responses(stem: str | os.PathLike[str], table: pa.Table,
                    metadata: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write the responses artifact as Parquet and its CSV twin.

    Parameters
    ----------
    stem : str or os.PathLike
        Output stem; the files are ``<stem>.responses.parquet`` and
        ``<stem>.responses.csv``.
    table : pyarrow.Table
        Responses table from ``responses_table``.
    metadata : collections.abc.Mapping
        The contract metadata, as for ``write_frequency_curves``.

    Returns
    -------
    parquet_path : pathlib.Path
        Path of the Parquet file written.
    csv_path : pathlib.Path
        Path of the CSV twin written.

    Raises
    ------
    ValueError
        If the table does not carry a responses layout (``event_id``,
        ``realization``, then float64 peak columns) or the metadata violates
        the contract.
    """
    if not isinstance(table, pa.Table) or table.schema.names[:2] != ["event_id", "realization"]:
        raise ValueError("The table does not have the responses layout; build it with responses_table.")
    for field in table.schema:
        if field.name in ("event_id", "realization"):
            continue
        if not field.name.startswith("peak__") or not pa.types.is_floating(field.type):
            raise ValueError(f"Response column {field.name!r} must be a float64 peak__ column.")
    return _write_artifact(stem, "responses", table, metadata)


def _read_artifact(parquet_path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray],
                                                                  dict[str, Any]]:
    """Read one results artifact and its checked metadata from Parquet."""
    path = Path(parquet_path)
    table = pq.read_table(str(path))
    raw = table.schema.metadata
    if not raw or (raw or {}).get(_METADATA_KEY.encode("utf-8")) is None:
        raise ValueError(f"{path} carries no {_METADATA_KEY} metadata.")
    try:
        document = json.loads((raw or {}).get(_METADATA_KEY.encode("utf-8")).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} has malformed {_METADATA_KEY} metadata: {error}") from error
    named = document.get("contract")
    if named != RESULTS_CONTRACT:
        raise ValueError(f"{path} does not follow contract {RESULTS_CONTRACT!r}; its metadata "
                         f"names {named!r}.")
    version = str(document.get("version", ""))
    if not version.startswith("1."):
        raise ValueError(f"{path} names version {version!r}; this reader accepts major version 1.")
    columns = {name: table.column(name).to_numpy(zero_copy_only=False)
               for name in table.column_names}
    metadata: dict[str, Any] = dict(document)
    for key in _FLOAT_METADATA:
        if key in metadata:
            metadata[key] = float(metadata[key])
    return columns, metadata


def read_frequency_curves(parquet_path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray],
                                                                         dict[str, Any]]:
    """Read a curves artifact and its metadata from Parquet.

    Parameters
    ----------
    parquet_path : str or os.PathLike
        Path of the ``.curves.parquet`` file.

    Returns
    -------
    columns : dict
        Column name to NumPy array in contract order.
    metadata : dict
        The metadata entries; ``lambda_basin`` and ``basin_hit_probability``
        are parsed back to float.

    Raises
    ------
    ValueError
        If the file carries no results metadata, names another contract or
        major version, or lacks a contract column.
    """
    columns, metadata = _read_artifact(parquet_path)
    missing = [name for name in CURVES_SCHEMA.names if name not in columns]
    if missing:
        raise ValueError(f"{Path(parquet_path)} lacks curves columns {missing}.")
    return columns, metadata


def read_responses(parquet_path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray],
                                                                  dict[str, Any]]:
    """Read a responses artifact and its metadata from Parquet.

    Parameters
    ----------
    parquet_path : str or os.PathLike
        Path of the ``.responses.parquet`` file.

    Returns
    -------
    columns : dict
        Column name to NumPy array: ``event_id``, ``realization``, then one
        float64 array per ``peak__`` column.
    metadata : dict
        The metadata entries, as for ``read_frequency_curves``.

    Raises
    ------
    ValueError
        If the file carries no results metadata, names another contract or
        major version, or lacks the identity columns.
    """
    columns, metadata = _read_artifact(parquet_path)
    missing = [name for name in ("event_id", "realization") if name not in columns]
    if missing:
        raise ValueError(f"{Path(parquet_path)} lacks responses columns {missing}.")
    return columns, metadata
