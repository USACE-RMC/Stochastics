"""The sampling-diagnostics product: weight health per cell, stratum and run.

Contract ``stochastics.sampling-diagnostics`` version 1.0, one Parquet file ``<stem>.sampling-diagnostics.parquet``
beside the frequency-curve results it diagnoses (never inside them). For the water-year cell measure: one row per
pseudo-year cell, one per cell and stratum, and one for the run (``cell = -1``, ``stratum = -1``). For the stratified
measure of the fixed-quota magnitude designs (the rainfall- and volume-frequency recipes), which lay no cells: one
row per magnitude bin (``cell = -1``, ``stratum`` the bin) and the run row (``stratum_diagnostics``). The columns
are those of ``stochastics.sampling.cells.cell_diagnostics``: ``cell``, ``stratum``, ``events``, ``weight_sum``,
``ess`` (the Kish size of the relative weights), ``ess_ratio`` (``ess`` over ``events``), ``max_weight_share`` and
``warning`` (bits 1 degenerate, 2 dominant, 4 empty). The schema metadata key ``stochastics.sampling-diagnostics``
holds a JSON document with ``contract``, ``version``, ``measure``, ``pseudo_years`` (0 for the stratified measure)
and the join keys: ``results_sha256`` (the SHA-256 of the results Parquet file the diagnostics belong to),
``events_sha256`` (the event table's fingerprint, ``stochastics.postprocess.results.events_sha256``) and
``recipe_fingerprint``.

These are diagnostics of the simulation's weights. They describe Monte Carlo precision only; they carry no catalog
information and no equivalent record length.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from stochastics.postprocess.measures import StratifiedAnnual, WaterYearCells
from stochastics.postprocess.table import CHANNEL_NONE, EventTable
from stochastics.sampling.cells import cell_diagnostics, stratum_diagnostics

__all__ = [
    "SAMPLING_DIAGNOSTICS_CONTRACT",
    "SAMPLING_DIAGNOSTICS_VERSION",
    "read_sampling_diagnostics",
    "sampling_diagnostics",
    "write_sampling_diagnostics",
]

SAMPLING_DIAGNOSTICS_CONTRACT = "stochastics.sampling-diagnostics"
"""The contract identifier (also the schema metadata key)."""
SAMPLING_DIAGNOSTICS_VERSION = "1.0"
"""The contract version this module writes."""

_COLUMNS = (("cell", pa.int64()), ("stratum", pa.int64()), ("events", pa.int64()), ("weight_sum", pa.float64()),
            ("ess", pa.float64()), ("ess_ratio", pa.float64()), ("max_weight_share", pa.float64()),
            ("warning", pa.int64()))
_SCHEMA = pa.schema([pa.field(name, kind, nullable=False) for name, kind in _COLUMNS])


def sampling_diagnostics(table: EventTable, measure: WaterYearCells | StratifiedAnnual) -> dict[str, Any]:
    """Return the weight diagnostics of a single pass (every event the measure reads).

    Parameters
    ----------
    table : stochastics.postprocess.table.EventTable
        A single pass: laid over pseudo-years for the water-year cell measure, stratified over magnitude bins for
        the stratified measure.
    measure : stochastics.postprocess.measures.WaterYearCells or stochastics.postprocess.measures.StratifiedAnnual
        The measure the curves were assembled with.

    Returns
    -------
    dict
        The diagnostics columns, and ``measure`` and ``pseudo_years`` (0 for the stratified measure) for the
        metadata.

    Raises
    ------
    TypeError
        If the measure is neither of the two.
    ValueError
        If the table holds more than one realization, an event outside every pseudo-year (cell measure), or an
        event read without a stratum (stratified measure).
    """
    if not isinstance(measure, (WaterYearCells, StratifiedAnnual)):
        raise TypeError("Sampling diagnostics read the water-year cell measure or the stratified measure; got "
                        f"{type(measure).__name__}.")
    if len(table.realizations) != 1:
        raise ValueError("Sampling diagnostics read a single pass.")
    rows = table.realization_rows(int(table.realizations[0]))
    # An event that enters no target (channel none on every target) carries no weight.
    active = np.any(table.channel[rows] != CHANNEL_NONE, axis=1)
    if isinstance(measure, StratifiedAnnual):
        strata = table.stratum_id[rows][active]
        if bool(np.any(strata < 0)):
            raise ValueError("Every event the stratified measure reads needs a stratum (a magnitude bin).")
        logs = table.log_weight[rows][active]
        relative = table.weight[rows][active] * np.exp(logs - (logs.max() if logs.size else 0.0))
        columns = stratum_diagnostics(relative, strata.astype(np.int64))
        return {"columns": columns, "measure": measure.name, "pseudo_years": 0}
    cells = table.year_id[rows][active]
    if bool(np.any(cells < 0)):
        raise ValueError("Every event needs a pseudo-year (lay_cells).")
    count = table.synthetic_years if table.synthetic_years else int(cells.max()) + 1
    inputs = measure.inputs(table.weight[rows][active], table.log_weight[rows][active],
                            table.stratum_id[rows][active], cells, int(count),
                            raw_weights=None if table.raw_weight is None else table.raw_weight[rows][active],
                            weight_scope=table.weight_scope)
    columns = cell_diagnostics(inputs["cells"], inputs["weights"], strata=inputs["strata"])
    return {"columns": columns, "measure": measure.name, "pseudo_years": int(measure.pseudo_years)}


def write_sampling_diagnostics(stem: str | os.PathLike[str], diagnostics: Mapping[str, Any], *, results_sha256: str,
                               events_sha256: str, recipe_fingerprint: str) -> Path:
    """Write the diagnostics product, byte-for-byte reproducible.

    Parameters
    ----------
    stem : str or os.PathLike
        Output stem; the file is ``<stem>.sampling-diagnostics.parquet``.
    diagnostics : collections.abc.Mapping
        The result of ``sampling_diagnostics``.
    results_sha256 : str
        The SHA-256 of the results Parquet file diagnosed (``stochastics.results.file_sha256``).
    events_sha256 : str
        The event table's fingerprint.
    recipe_fingerprint : str
        The recipe's fingerprint.

    Returns
    -------
    pathlib.Path
        The Parquet file.

    Raises
    ------
    ValueError
        If a join key is not a 64-character lower-case hexadecimal digest, or the columns do not match the contract.
    """
    keys = {"results_sha256": results_sha256, "events_sha256": events_sha256, "recipe_fingerprint": recipe_fingerprint}
    for name, value in keys.items():
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} must be a 64-character lower-case hexadecimal digest; got {value!r}.")
    columns = diagnostics["columns"]
    if set(columns) != {name for name, _ in _COLUMNS}:
        raise ValueError(f"The diagnostics columns must be {[name for name, _ in _COLUMNS]}.")
    arrays = [pa.array(np.asarray(columns[name], dtype=np.int64 if pa.types.is_integer(kind) else np.float64),
                       type=kind) for name, kind in _COLUMNS]
    document = {"contract": SAMPLING_DIAGNOSTICS_CONTRACT, "version": SAMPLING_DIAGNOSTICS_VERSION,
                "measure": str(diagnostics["measure"]), "pseudo_years": int(diagnostics["pseudo_years"]), **keys}
    table = pa.Table.from_arrays(arrays, schema=_SCHEMA).replace_schema_metadata(
        {SAMPLING_DIAGNOSTICS_CONTRACT: json.dumps(document, sort_keys=True)})
    base = Path(stem)
    path = base.with_name(base.name + ".sampling-diagnostics.parquet")
    pq.write_table(table, str(path), version="2.6", compression="zstd", use_dictionary=False, write_statistics=True)
    return path


def read_sampling_diagnostics(path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read a diagnostics product and its metadata.

    Parameters
    ----------
    path : str or os.PathLike
        The Parquet file.

    Returns
    -------
    columns : dict
        The columns as NumPy arrays.
    metadata : dict
        The contract document.

    Raises
    ------
    ValueError
        If the file does not follow the contract (major version 1).
    """
    table = pq.read_table(str(path))
    raw = (table.schema.metadata or {}).get(SAMPLING_DIAGNOSTICS_CONTRACT.encode())
    if raw is None:
        raise ValueError(f"{path} is not a {SAMPLING_DIAGNOSTICS_CONTRACT} product.")
    document = json.loads(raw.decode("utf-8"))
    if document.get("contract") != SAMPLING_DIAGNOSTICS_CONTRACT or not str(document.get("version", "")).startswith(
            "1."):
        raise ValueError(f"{path} names {document.get('contract')!r} version {document.get('version')!r}; this "
                         "reader accepts major version 1.")
    return {name: table.column(name).to_numpy() for name in table.column_names}, document
