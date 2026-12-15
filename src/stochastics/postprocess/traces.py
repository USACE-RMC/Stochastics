"""Persisted full-uncertainty curves: every realization's curve, every band and the computed curve.

The frequency-curve results table (``results``) holds a full-uncertainty run's summaries: the mean AEP, the expected
level and the fixed ``p05`` to ``p95`` bands. ``write_realization_curves`` keeps the rest of the ensemble beside it,
in the contract ``stochastics.postprocess.realization-curves`` 1.0:

- each realization's own curve, on both axes (RRFT's "all traces" and "one trace");
- every band level the assembly summarized: the fixed five and any ``band_percentiles`` asked of ``assemble``
  (``percentile_<k>``), weighted as the fixed bands are;
- optionally the *computed* curve: the curve of a paired ``PointEstimate`` run over the same design and seed, the
  parent's point-estimate parameters (RMC-RFA's "Median only" curve). It is never the median of the realizations,
  which is the ``p50`` band. The writer checks the pair's mode and targets; that it shares the design and seed is
  the caller's to ensure.

``read_realization_curves`` reads the file back as a ``RealizationCurves``. Two writes of one assembly are
byte-identical (Parquet and its CSV twin, written as the results artifacts are).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from stochastics import results as _results
from stochastics.postprocess.assemble import CurveResult
from stochastics.postprocess.uncertainty.ensemble import BAND_PERCENTILES

__all__ = [
    "REALIZATION_CURVES_COLUMNS",
    "REALIZATION_CURVES_CONTRACT",
    "REALIZATION_CURVES_SCHEMA",
    "REALIZATION_CURVES_VERSION",
    "RealizationCurves",
    "read_realization_curves",
    "write_realization_curves",
]

REALIZATION_CURVES_CONTRACT = "stochastics.postprocess.realization-curves"
"""The contract identifier written into the file's metadata."""

REALIZATION_CURVES_VERSION = "1.0"
"""The contract version."""

REALIZATION_CURVES_COLUMNS = ("element", "output_type", "series", "realization_id", "percentile", "axis", "x", "value")
"""The table's columns, in order."""

REALIZATION_CURVES_SCHEMA = pa.schema([
    pa.field("element", pa.string(), nullable=False), pa.field("output_type", pa.string(), nullable=False),
    pa.field("series", pa.string(), nullable=False), pa.field("realization_id", pa.int32(), nullable=False),
    pa.field("percentile", pa.float64(), nullable=False), pa.field("axis", pa.string(), nullable=False),
    pa.field("x", pa.float64(), nullable=False), pa.field("value", pa.float64(), nullable=False)])
"""The table's Arrow schema."""

_METADATA_KEY = "stochastics"
_PREFIX = "percentile_"


def _split(target: str) -> tuple[str, str]:
    """Split a target id at its last slash (results 1.3 convention)."""
    element, slash, output_type = target.rpartition("/")
    return (element, output_type) if slash else (target, "")


def _bands(curve: CurveResult) -> list[tuple[float, str]]:
    """The band levels the assembly summarized, ascending, once each (a fixed band's name wins over ``percentile_``)."""
    levels: dict[float, str] = {}
    for name in curve.summaries:
        if name.startswith(_PREFIX):
            levels.setdefault(float(name[len(_PREFIX):]), name)
    for name, k in BAND_PERCENTILES.items():
        if name in curve.summaries:
            levels[float(k)] = name
    return sorted(levels.items())


@dataclass(frozen=True)
class RealizationCurves:
    """A full-uncertainty run's realization curves, bands and computed curve, as written.

    Parameters
    ----------
    targets : tuple of str
        The target ids, in the assembly's order.
    table : pyarrow.Table
        The rows, with schema ``REALIZATION_CURVES_SCHEMA``.
    metadata : dict
        The contract, version and the run's identity.
    """

    targets: tuple[str, ...]
    table: pa.Table = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)
    _columns: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _rows(self, target: str, series: str) -> dict[str, np.ndarray]:
        if target not in self.targets:
            raise KeyError(f"Target {target!r} is not in the file; it holds {list(self.targets)}.")
        element, output_type = _split(target)
        if not self._columns:  # read the columns once
            self._columns.update({name: self.table[name].to_numpy(zero_copy_only=False)
                                  for name in REALIZATION_CURVES_COLUMNS})
        columns = self._columns
        keep = (columns["element"] == element) & (columns["output_type"] == output_type) & (columns["series"] == series)
        return {name: values[keep] for name, values in columns.items()}

    @property
    def realization_count(self) -> int:
        """The realizations of each target."""
        return int(self.metadata["realization_count"])

    @property
    def band_percentiles(self) -> tuple[float, ...]:
        """The band levels in the file, ascending."""
        return tuple(float(k) for k in json.loads(self.metadata["band_percentiles"]))

    def realization(self, target: str, index: int) -> dict[str, np.ndarray]:
        """Return one realization's curve of a target.

        Parameters
        ----------
        target : str
            The target id.
        index : int
            The realization, in ``[0, realization_count)``.

        Returns
        -------
        dict
            ``levels`` and ``aep_at_level`` (the AEP at each level), ``aeps`` and ``level_at_aep``.

        Raises
        ------
        KeyError
            If the target is not in the file.
        IndexError
            If the realization is out of range.
        """
        if not 0 <= int(index) < self.realization_count:
            raise IndexError(f"Realization {index} is outside [0, {self.realization_count}).")
        rows = self._rows(target, "realization")
        mine = rows["realization_id"] == int(index)
        return _axes(rows, mine)

    def band(self, target: str, percentile: float) -> tuple[np.ndarray, np.ndarray]:
        """Return a band of a target: the level at each AEP node at a percentile of the realizations.

        Parameters
        ----------
        target : str
            The target id.
        percentile : float
            One of ``band_percentiles``.

        Returns
        -------
        aeps : numpy.ndarray
            The AEP nodes.
        levels : numpy.ndarray
            The band's level at each.

        Raises
        ------
        KeyError
            If the target or the percentile is not in the file.
        """
        rows = self._rows(target, "band")
        mine = np.isclose(rows["percentile"].astype(np.float64), float(percentile), rtol=0.0, atol=1e-12)
        if not mine.any():
            raise KeyError(f"No band at {percentile!r}; the file holds {list(self.band_percentiles)}.")
        return rows["x"][mine].astype(np.float64), rows["value"][mine].astype(np.float64)

    def computed(self, target: str) -> dict[str, np.ndarray] | None:
        """Return the computed (point-estimate) curve of a target, or None when none was attached.

        Parameters
        ----------
        target : str
            The target id.

        Returns
        -------
        dict or None
            ``levels``, ``aep_at_level``, ``aeps`` and ``level_at_aep`` of the paired point-estimate run.
        """
        rows = self._rows(target, "computed")
        if not rows["x"].size:
            return None
        return _axes(rows, np.ones(rows["x"].size, dtype=bool))


def _axes(rows: dict[str, np.ndarray], mine: np.ndarray) -> dict[str, np.ndarray]:
    """Split selected rows into their two axes."""
    on_levels = mine & (rows["axis"] == "aep-at-level")
    on_aeps = mine & (rows["axis"] == "level-at-aep")
    return {"levels": rows["x"][on_levels].astype(np.float64), "aep_at_level": rows["value"][on_levels].astype(np.float64),
            "aeps": rows["x"][on_aeps].astype(np.float64), "level_at_aep": rows["value"][on_aeps].astype(np.float64)}


def _append(columns: dict[str, list[Any]], element: str, output_type: str, series: str, realization: int,
            percentile: float, axis: str, x: Any, value: Any) -> None:
    """Append one curve's rows on one axis."""
    x = np.asarray(x, dtype=np.float64)
    m = x.size
    columns["element"] += [element] * m
    columns["output_type"] += [output_type] * m
    columns["series"] += [series] * m
    columns["realization_id"] += [realization] * m
    columns["percentile"] += [percentile] * m
    columns["axis"] += [axis] * m
    columns["x"] += x.tolist()
    columns["value"] += np.asarray(value, dtype=np.float64).tolist()


def _checked(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return the metadata sorted by key after checking it."""
    document: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, bool) or not isinstance(value, (str, int, float)) or (
                isinstance(value, float) and not math.isfinite(value)) or (
                isinstance(value, str) and ("\n" in value or "\r" in value)):
            raise ValueError(f"Metadata {key} must be a single-line string or a finite number; got {value!r}.")
        document[str(key)] = value
    if document.get("contract") != REALIZATION_CURVES_CONTRACT or document.get("version") != REALIZATION_CURVES_VERSION:
        raise ValueError("The metadata must name the realization-curves contract and version.")
    return dict(sorted(document.items()))


def write_realization_curves(stem: str | os.PathLike, curve: CurveResult, *, computed: CurveResult | None = None,
                             metadata: Mapping[str, Any] | None = None) -> tuple[Path, Path]:
    """Write a full-uncertainty run's realization curves, bands and computed curve.

    Parameters
    ----------
    stem : str or os.PathLike
        Output stem; the files are ``<stem>.realizations.parquet`` and ``<stem>.realizations.csv``.
    curve : CurveResult
        A ``FullUncertainty`` assembly.
    computed : CurveResult, optional
        The paired ``PointEstimate`` run over the same design and seed, with the same targets: its curves are the
        computed curve.
    metadata : collections.abc.Mapping, optional
        Further single-line entries (for example the results file's fingerprints); a key the writer itself writes is
        refused.

    Returns
    -------
    parquet_path : pathlib.Path
        The Parquet file.
    csv_path : pathlib.Path
        The CSV twin.

    Raises
    ------
    TypeError
        If ``curve`` or ``computed`` is not a ``CurveResult``.
    ValueError
        If ``curve`` is not a ``FullUncertainty`` assembly, ``computed`` is not a ``PointEstimate`` run or carries
        other targets, or the metadata is not single-line text and finite numbers or names a key the writer writes.
    """
    if not isinstance(curve, CurveResult) or (computed is not None and not isinstance(computed, CurveResult)):
        raise TypeError("curve and computed must be CurveResult assemblies.")
    if curve.mode != "FullUncertainty":
        raise ValueError(f"Realization curves come from a FullUncertainty assembly; this one is {curve.mode}.")
    if computed is not None and computed.mode != "PointEstimate":
        raise ValueError(f"The computed curve is a PointEstimate run's; this one is {computed.mode}.")
    if computed is not None and tuple(computed.targets) != tuple(curve.targets):
        raise ValueError(f"The computed run's targets {list(computed.targets)} differ from the run's "
                         f"{list(curve.targets)}.")
    bands = _bands(curve)
    columns: dict[str, list[Any]] = {name: [] for name in REALIZATION_CURVES_COLUMNS}
    for t, target in enumerate(curve.targets):
        element, output_type = _split(target)
        for r, realization in enumerate(curve.realizations[t]):
            _append(columns, element, output_type, "realization", r, math.nan, "aep-at-level", realization.levels,
                    realization.aep_at_level)
            _append(columns, element, output_type, "realization", r, math.nan, "level-at-aep", realization.aeps,
                    realization.level_at_aep)
        for k, name in bands:
            _append(columns, element, output_type, "band", -1, k, "level-at-aep", curve.aeps, curve.summaries[name][t])
        if computed is not None:
            _append(columns, element, output_type, "computed", -1, math.nan, "aep-at-level", computed.levels[t],
                    computed.aep_at_level[t])
            _append(columns, element, output_type, "computed", -1, math.nan, "level-at-aep", computed.aeps,
                    computed.level_at_aep[t])
    table = pa.Table.from_pydict(columns, schema=REALIZATION_CURVES_SCHEMA)
    from stochastics._version import __version__  # noqa: PLC0415
    from stochastics.postprocess.results import ordinate_grid_sha256  # noqa: PLC0415

    document: dict[str, Any] = {
        "contract": REALIZATION_CURVES_CONTRACT, "version": REALIZATION_CURVES_VERSION, "generator": "stochastics",
        "generator_version": __version__, "mode": curve.mode, "measure": curve.measure,
        "realization_count": curve.realization_count, "targets": json.dumps(list(curve.targets)),
        "band_percentiles": json.dumps([k for k, _ in bands]),
        "ordinate_grid_sha256": ordinate_grid_sha256(curve.levels, curve.aeps),
        "computed": "none" if computed is None else "point-estimate-run",
    }
    if computed is not None:
        document.update(computed_measure=computed.measure,
                        computed_ordinate_grid_sha256=ordinate_grid_sha256(computed.levels, computed.aeps))
    fingerprint = curve.provenance.get("recipe_fingerprint")
    if isinstance(fingerprint, str) and fingerprint:
        document["recipe_fingerprint"] = fingerprint
    taken = sorted(set(metadata or {}) & (set(document) | {"computed_measure", "computed_ordinate_grid_sha256",
                                                            "recipe_fingerprint"}))
    if taken:
        raise ValueError(f"metadata may not set the written keys {taken}.")
    document.update(metadata or {})
    return _results._write_artifact(stem, "realizations", table, document, checker=_checked)


def read_realization_curves(path: str | os.PathLike) -> RealizationCurves:
    """Read a file written by ``write_realization_curves``.

    Parameters
    ----------
    path : str or os.PathLike
        The ``.realizations.parquet`` file.

    Returns
    -------
    RealizationCurves
        The curves, bands and computed curve.

    Raises
    ------
    ValueError
        If the file names another contract or major version, or has another schema.
    """
    stored = pq.read_table(str(path))
    raw = stored.schema.metadata or {}
    if (raw or {}).get(_METADATA_KEY.encode("utf-8")) is None:
        raise ValueError(f"{path} carries no realization-curves metadata.")
    metadata = json.loads((raw or {}).get(_METADATA_KEY.encode("utf-8")).decode("utf-8"))
    if metadata.get("contract") != REALIZATION_CURVES_CONTRACT or not str(metadata.get("version", "")).startswith("1."):
        raise ValueError(f"{path} is not a {REALIZATION_CURVES_CONTRACT} 1.x file.")
    table = stored.replace_schema_metadata(None)
    if not table.schema.equals(REALIZATION_CURVES_SCHEMA):
        raise ValueError(f"{path} does not have the realization-curves schema.")
    return RealizationCurves(targets=tuple(json.loads(metadata["targets"])), table=table, metadata=dict(metadata))
