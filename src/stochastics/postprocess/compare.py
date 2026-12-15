"""Compare one run's frequency curves against another's, with Monte Carlo standard errors.

The usual pair is an importance-sampling run (the *candidate*) and the naive Monte Carlo run of the same law (the
*reference*). ``compare_curves`` reads both, from an assembly (``assemble.CurveResult``), a results 1.3 table
(``results.curves_table``) or a ``.curves.parquet`` file, and reports, target by target:

- on the ``aep-at-level`` axis, the AEP of each run at the reference's level nodes, their recorded Monte Carlo
  standard errors, the difference (candidate minus reference), its standard error ``sqrt(se_c**2 + se_r**2)`` (the
  runs are independent), the ``z`` score and the relative difference;
- on the ``level-at-aep`` axis, the level of each run at the reference's AEP nodes, with a delta-method standard error
  ``SE_AEP / |dAEP/dlevel|``, the slope taken from the run's own level-at-AEP curve in log AEP.

A node is *supported* when the reference holds a finite positive AEP whose relative standard error is at most
``max_reference_relative_se`` and the candidate holds a finite value: the curves are compared only where the naive run
supports them. An AEP node a run's curve never reaches, where the assembler clamped the level to the sample's end
(the run's own below-support or ceiling flag), is outside that run's reach and its value is NaN. Unsupported nodes are kept, with a NaN ``z``. A run read off its own grid is interpolated (log AEP, linear in level; relative standard
errors linear in level) and flagged. Full-uncertainty curves carry no Monte Carlo standard error and are refused.

The comparison is a report, never a verdict: ``z_limit`` only sets the share reported by ``CurveComparison.summary``.
``write_curve_comparison`` writes the contract ``stochastics.postprocess.curve-comparison`` 1.0 (Parquet and its CSV
twin, byte-for-byte reproducible); ``read_curve_comparison`` reads it back.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from stochastics import results as _results
from stochastics.postprocess.assemble import CurveResult

__all__ = [
    "COMPARISON_COLUMNS",
    "COMPARISON_CONTRACT",
    "COMPARISON_SCHEMA",
    "COMPARISON_VERSION",
    "FLAG_DELTA_METHOD",
    "FLAG_INTERPOLATED",
    "FLAG_OUTSIDE_CANDIDATE",
    "FLAG_OUTSIDE_REFERENCE",
    "CurveComparison",
    "compare_curves",
    "read_curve_comparison",
    "write_curve_comparison",
]

COMPARISON_CONTRACT = "stochastics.postprocess.curve-comparison"
"""The contract identifier written into a comparison's metadata."""

COMPARISON_VERSION = "1.0"
"""The contract version."""

FLAG_INTERPOLATED = 1
"""A run's value at the node was interpolated from its own grid."""

FLAG_OUTSIDE_CANDIDATE = 2
"""The node lies outside the candidate's grid; its candidate value is NaN."""

FLAG_DELTA_METHOD = 4
"""The standard errors of the row are delta-method level errors (every ``level-at-aep`` row)."""

FLAG_OUTSIDE_REFERENCE = 8
"""The node lies outside the reference's grid (a ``levels`` override); its reference value is NaN."""

COMPARISON_COLUMNS = ("element", "output_type", "axis", "x", "candidate", "reference", "difference", "candidate_se",
                      "reference_se", "difference_se", "z", "relative_difference", "supported", "flags")
"""The comparison table's columns, in order."""

COMPARISON_SCHEMA = pa.schema(
    [pa.field(name, pa.string(), nullable=False) for name in COMPARISON_COLUMNS[:3]]
    + [pa.field(name, pa.float64(), nullable=False) for name in COMPARISON_COLUMNS[3:12]]
    + [pa.field("supported", pa.bool_(), nullable=False), pa.field("flags", pa.int32(), nullable=False)])
"""The comparison table's Arrow schema."""

_METADATA_KEY = "stochastics"
_CLAMP_FLAGS = 1 | 2  # postprocess.errors FLAG_BELOW_SUPPORT | FLAG_AT_CEILING on a run's level-at-AEP rows
_SIDE_KEYS = ("contract", "version", "mode", "measure", "design", "recipe_fingerprint", "events_sha256",
              "responses_sha256", "ordinate_grid_sha256", "unit_system", "generator", "generator_version")


@dataclass(frozen=True)
class _Target:
    """One target's curves: levels ascending; AEP nodes descending; its element and output type as read."""

    element: str
    output_type: str
    levels: np.ndarray
    aep: np.ndarray
    se: np.ndarray
    aeps: np.ndarray
    level_at_aep: np.ndarray
    aep_flags: np.ndarray


@dataclass(frozen=True)
class _Curves:
    """A run's targets, its mode and the metadata it records."""

    targets: dict[str, _Target]
    mode: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CurveComparison:
    """The comparison of a candidate run's curves against a reference run's.

    Parameters
    ----------
    targets : tuple of str
        The target ids compared, in the reference's order.
    table : pyarrow.Table
        One row per target and node, with schema ``COMPARISON_SCHEMA``: the ``aep-at-level`` rows of each target
        (levels ascending), then its ``level-at-aep`` rows (AEP descending).
    metadata : dict
        The contract and version, the settings, the readings used and what each run records (keys prefixed
        ``candidate_`` and ``reference_``).
    """

    targets: tuple[str, ...]
    table: pa.Table = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, dict[str, float]]:
        """Summarize the supported ``aep-at-level`` nodes of each target.

        Returns
        -------
        dict
            Target id to ``supported_nodes``, ``supported_aep_min`` and ``supported_aep_max`` (the reference's AEPs;
            NaN without a supported node), and over the supported nodes with a finite ``z`` (a node where both
            standard errors are 0 has none): ``max_abs_z``, ``rms_z`` and ``share_within_z_limit`` (the share with
            ``|z|`` at most the metadata's ``z_limit``), each NaN when no node qualifies.
        """
        z_limit = float(self.metadata["z_limit"])
        columns = {name: np.asarray(self.table[name].to_pylist()) for name in ("element", "output_type", "axis",
                                                                                "reference", "z", "supported")}
        pairs = list(dict.fromkeys(zip(columns["element"].tolist(), columns["output_type"].tolist())))
        out: dict[str, dict[str, float]] = {}
        for target, (element, output_type) in zip(self.targets, pairs, strict=True):
            keep = ((columns["axis"] == "aep-at-level") & (columns["element"] == element)
                    & (columns["output_type"] == output_type) & columns["supported"].astype(bool))
            z = columns["z"][keep].astype(np.float64)
            finite = z[np.isfinite(z)]
            reference = columns["reference"][keep].astype(np.float64)
            out[target] = {
                "supported_nodes": int(keep.sum()),
                "supported_aep_min": float(reference.min()) if reference.size else math.nan,
                "supported_aep_max": float(reference.max()) if reference.size else math.nan,
                "max_abs_z": float(np.max(np.abs(finite))) if finite.size else math.nan,
                "share_within_z_limit": float(np.mean(np.abs(finite) <= z_limit)) if finite.size else math.nan,
                "rms_z": float(np.sqrt(np.mean(finite ** 2))) if finite.size else math.nan,
            }
        return out


def _split(target: str) -> tuple[str, str]:
    """Split a target id at its last slash (results 1.3 convention)."""
    element, slash, output_type = target.rpartition("/")
    return (element, output_type) if slash else (target, "")


def _join(element: str, output_type: str) -> str:
    """Join an element and an output type into a target id."""
    return f"{element}/{output_type}" if output_type else element


def _from_result(curve: CurveResult) -> _Curves:
    """Read an assembly."""
    from stochastics.postprocess.results import ordinate_grid_sha256  # noqa: PLC0415

    aeps = np.asarray(curve.aeps, dtype=np.float64)
    order = np.argsort(-aeps, kind="stable")
    targets = {}
    for t, target in enumerate(curve.targets):
        element, output_type = _split(target)
        targets[target] = _Target(element=element, output_type=output_type,
                                  levels=np.asarray(curve.levels[t], dtype=np.float64),
                                  aep=np.asarray(curve.aep_at_level[t], dtype=np.float64),
                                  se=np.asarray(curve.standard_error[t], dtype=np.float64),
                                  aeps=aeps[order], level_at_aep=np.asarray(curve.level_at_aep[t], np.float64)[order],
                                  aep_flags=np.asarray(curve.flags[t], dtype=np.int64)[order])
    metadata = {"mode": curve.mode, "measure": curve.measure,
                "ordinate_grid_sha256": ordinate_grid_sha256(curve.levels, curve.aeps)}
    fingerprint = curve.provenance.get("recipe_fingerprint")
    if isinstance(fingerprint, str) and fingerprint:
        metadata["recipe_fingerprint"] = fingerprint
    return _Curves(targets=targets, mode=curve.mode, metadata=metadata)


def _from_columns(columns: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> _Curves:
    """Read a results 1.3 table's columns."""
    missing = [name for name in ("element", "output_type", "axis", "x", "value", "standard_error") if name not in columns]
    if missing:
        raise ValueError(f"The curves table lacks the results columns {missing}.")
    element = np.asarray(columns["element"]).astype(str)
    output_type = np.asarray(columns["output_type"]).astype(str)
    axis = np.asarray(columns["axis"]).astype(str)
    x = np.asarray(columns["x"], dtype=np.float64)
    value = np.asarray(columns["value"], dtype=np.float64)
    se = np.asarray(columns["standard_error"], dtype=np.float64)
    flags = np.asarray(columns.get("flags", np.zeros(x.size)), dtype=np.int64)
    targets: dict[str, _Target] = {}
    seen: list[tuple[str, str]] = []
    for pair in zip(element.tolist(), output_type.tolist()):
        if pair not in seen:
            seen.append(pair)
    for e, o in seen:
        own = (element == e) & (output_type == o)
        on_levels, on_aeps = own & (axis == "aep-at-level"), own & (axis == "level-at-aep")
        level_order = np.argsort(x[on_levels], kind="stable")
        aep_order = np.argsort(-x[on_aeps], kind="stable")
        targets[_join(e, o)] = _Target(element=e, output_type=o, levels=x[on_levels][level_order],
                                       aep=value[on_levels][level_order],
                                       se=se[on_levels][level_order], aeps=x[on_aeps][aep_order],
                                       level_at_aep=value[on_aeps][aep_order], aep_flags=flags[on_aeps][aep_order])
    mode = metadata.get("mode")
    if not isinstance(mode, str):
        expected = np.asarray(columns.get("expected", np.full(x.size, math.nan)), dtype=np.float64)
        mode = "FullUncertainty" if np.isfinite(expected).any() else "PointEstimate"
    kept = {key: metadata[key] for key in _SIDE_KEYS if key in metadata and _plain(metadata[key])}
    return _Curves(targets=targets, mode=mode, metadata=kept)


def _plain(value: Any) -> bool:
    """Whether a metadata value is a single-line string or a finite number."""
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        return "\n" not in value and "\r" not in value
    return isinstance(value, (int, float)) and math.isfinite(value)


def _read(source: Any, side: str) -> _Curves:
    """Read one run from an assembly, a results table or a curves file."""
    if isinstance(source, CurveResult):
        return _from_result(source)
    if isinstance(source, pa.Table):
        raw = source.schema.metadata or {}
        metadata = json.loads((raw or {}).get(_METADATA_KEY.encode("utf-8")).decode("utf-8")) if (raw or {}).get(_METADATA_KEY.encode("utf-8")) is not None else {}
        columns = {name: source.column(name).to_numpy(zero_copy_only=False) for name in source.column_names}
        return _from_columns(columns, metadata)
    if isinstance(source, (str, os.PathLike)):
        from stochastics.postprocess.results import read_frequency_curves  # noqa: PLC0415

        columns, metadata = read_frequency_curves(source)
        return _from_columns(columns, metadata)
    raise TypeError(f"The {side} must be a CurveResult, a results curves table or a .curves.parquet path; got "
                    f"{type(source).__name__}.")


def _positive(value: Any, name: str) -> float:
    """Return a finite positive float or refuse it."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number; got {value!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number; got {value!r}.") from error
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number; got {value!r}.")
    return number


def _grid(values: Any, target: str) -> np.ndarray:
    """Return a strictly ascending finite level grid or refuse it."""
    grid = np.asarray(values, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0):
        raise ValueError(f"levels for {target!r} must be a nonempty, finite, strictly ascending sequence.")
    return grid


def _locate(source: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the bracket index, the fraction, the exact-node mask and the outside mask of nodes on an ascending grid."""
    n = source.size
    outside = (nodes < source[0]) | (nodes > source[-1]) if n else np.ones(nodes.shape, dtype=bool)
    position = np.searchsorted(source, nodes, side="left")
    exact = np.zeros(nodes.shape, dtype=bool)
    if n:
        clipped = np.clip(position, 0, n - 1)
        exact = (source[clipped] == nodes) & ~outside
    lower = np.clip(np.searchsorted(source, nodes, side="right") - 1, 0, max(n - 2, 0))
    upper = np.minimum(lower + 1, n - 1)
    span = source[upper] - source[lower] if n else np.zeros(nodes.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = np.where(span > 0.0, (nodes - source[lower]) / np.where(span > 0.0, span, 1.0), 0.0)
    return lower, fraction, exact, outside


def _aep_at(target: _Target, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a run's AEP and standard error at levels, the interpolated mask and the outside mask."""
    source, aep, se = target.levels, target.aep, target.se
    lower, fraction, exact, outside = _locate(source, levels)
    if source.size == 0:
        nan = np.full(levels.shape, math.nan)
        return nan, nan.copy(), np.zeros(levels.shape, bool), outside
    upper = np.minimum(lower + 1, source.size - 1)
    a0, a1 = aep[lower], aep[upper]
    positive = (a0 > 0.0) & (a1 > 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_read = np.exp(np.log(np.where(positive, a0, 1.0))
                          + fraction * (np.log(np.where(positive, a1, 1.0)) - np.log(np.where(positive, a0, 1.0))))
        linear = a0 + fraction * (a1 - a0)
        value = np.where(positive, log_read, linear)
        r0 = np.where(a0 > 0.0, se[lower] / np.where(a0 > 0.0, a0, 1.0), math.nan)
        r1 = np.where(a1 > 0.0, se[upper] / np.where(a1 > 0.0, a1, 1.0), math.nan)
        relative = r0 + fraction * (r1 - r0)
        error = np.where(positive, relative * value, se[lower] + fraction * (se[upper] - se[lower]))
    position = np.clip(np.searchsorted(source, levels, side="left"), 0, source.size - 1)
    value = np.where(exact, aep[position], value)
    error = np.where(exact, se[position], error)
    value = np.where(outside, math.nan, value)
    error = np.where(outside, math.nan, error)
    return value, error, ~exact & ~outside, outside


def _level_at(target: _Target, aeps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a run's level and delta-method standard error at AEP nodes, the interpolated and outside masks."""
    valid = (target.aeps > 0.0) & np.isfinite(target.aeps)
    log_aeps = np.log(target.aeps[valid])[::-1]
    levels = target.level_at_aep[valid][::-1]
    nodes = np.log(aeps)
    lower, fraction, exact, outside = _locate(log_aeps, nodes)
    # A node whose level the assembler clamped to the sample's end (its own below-support or ceiling flag, on the node
    # or on either bracketing node) is beyond the run's reach: the level there is no estimate.
    clamped = (target.aep_flags[valid][::-1] & _CLAMP_FLAGS) != 0
    if clamped.size:
        on_node = clamped[np.clip(np.searchsorted(log_aeps, nodes, side="left"), 0, clamped.size - 1)]
        bracket = clamped[lower] | clamped[np.minimum(lower + 1, clamped.size - 1)]
        outside = outside | np.where(exact, on_node, bracket)
    if log_aeps.size == 0:
        nan = np.full(aeps.shape, math.nan)
        return nan, nan.copy(), np.zeros(aeps.shape, bool), outside
    upper = np.minimum(lower + 1, log_aeps.size - 1)
    level = levels[lower] + fraction * (levels[upper] - levels[lower])
    position = np.clip(np.searchsorted(log_aeps, nodes, side="left"), 0, log_aeps.size - 1)
    level = np.where(exact, levels[position], level)
    level = np.where(outside, math.nan, level)
    kept = ~clamped if clamped.size else np.ones(log_aeps.shape, dtype=bool)
    if int(kept.sum()) > 1:
        # dlevel / dln(AEP) over the reached nodes only: a clamped level is no point of the curve.
        slope = np.full(log_aeps.shape, math.nan)
        slope[kept] = np.gradient(levels[kept], log_aeps[kept])
        slope_at = slope[lower] + fraction * (slope[upper] - slope[lower])
        slope_at = np.where(exact, slope[position], slope_at)
    else:
        slope_at = np.full(aeps.shape, math.nan)
    aep_here, se_here, _, beyond = _aep_at(target, np.where(np.isfinite(level), level, target.levels[0]
                                                            if target.levels.size else 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = np.where(aep_here > 0.0, se_here / np.where(aep_here > 0.0, aep_here, 1.0), math.nan)
        # SE_level = SE_AEP / |dAEP/dlevel| = (SE_AEP / AEP) * |dlevel/dln AEP|, read at the run's own level.
        error = relative * np.abs(slope_at)
    error = np.where(outside | beyond | ~np.isfinite(level), math.nan, error)
    return level, error, ~exact & ~outside, outside


def _rows(element: str, output_type: str, axis: str, x: np.ndarray, candidate: np.ndarray, reference: np.ndarray,
          candidate_se: np.ndarray, reference_se: np.ndarray, reference_relative: np.ndarray, flags: np.ndarray,
          max_relative: float) -> dict[str, list[Any]]:
    """Build one target's rows on one axis."""
    difference = candidate - reference
    with np.errstate(invalid="ignore", divide="ignore"):
        difference_se = np.hypot(candidate_se, reference_se)
        supported = (np.isfinite(reference) & np.isfinite(reference_relative) & (reference_relative <= max_relative)
                     & np.isfinite(candidate))
        if axis == "aep-at-level":
            supported &= reference > 0.0
        z = np.where(supported & np.isfinite(difference_se) & (difference_se > 0.0),
                     difference / np.where(difference_se > 0.0, difference_se, 1.0), math.nan)
        relative_difference = np.where(np.isfinite(reference) & (reference != 0.0),
                                       difference / np.where(reference != 0.0, reference, 1.0), math.nan)
    m = x.size
    return {"element": [element] * m, "output_type": [output_type] * m, "axis": [axis] * m, "x": x.tolist(),
            "candidate": candidate.tolist(), "reference": reference.tolist(), "difference": difference.tolist(),
            "candidate_se": candidate_se.tolist(), "reference_se": reference_se.tolist(),
            "difference_se": difference_se.tolist(), "z": z.tolist(),
            "relative_difference": relative_difference.tolist(), "supported": supported.tolist(),
            "flags": flags.astype(np.int32).tolist()}


def compare_curves(candidate: CurveResult | pa.Table | str | os.PathLike, reference: CurveResult | pa.Table | str |
                   os.PathLike, *, targets: Sequence[str] | None = None,
                   levels: Any = None, max_reference_relative_se: float = 0.5,
                   z_limit: float = 3.0) -> CurveComparison:
    """Compare a candidate run's frequency curves against a reference run's, node by node.

    Parameters
    ----------
    candidate : CurveResult, pyarrow.Table, str or os.PathLike
        The run under test (usually the importance run): an assembly, a results 1.3 curves table or a
        ``.curves.parquet`` file.
    reference : CurveResult, pyarrow.Table, str or os.PathLike
        The run it is compared against (usually the naive Monte Carlo run of the same law), in the same forms.
    targets : sequence of str, optional
        The target ids to compare. Default every target both runs carry, in the reference's order.
    levels : array_like or mapping, optional
        The level nodes of the ``aep-at-level`` rows: one strictly ascending grid for every target, or a mapping of
        target id to grid. Default the reference's own level grid of each target.
    max_reference_relative_se : float, default 0.5
        A node is supported when the reference's relative standard error there is at most this.
    z_limit : float, default 3.0
        The ``|z|`` bound whose share ``CurveComparison.summary`` reports; never a pass or fail of this call.

    Returns
    -------
    CurveComparison
        The comparison table, its metadata and its summary.

    Raises
    ------
    TypeError
        If a run is not one of the accepted forms.
    ValueError
        If a run is a FullUncertainty curve, the runs record different unit systems, a requested target is missing
        from either run, the runs share no target, or a setting or level grid is invalid.

    Examples
    --------
    >>> comparison = compare_curves("importance.curves.parquet", "naive.curves.parquet")  # doctest: +SKIP
    >>> comparison.summary()["Dam/Outflow"]["max_abs_z"]  # doctest: +SKIP
    1.7
    """
    max_relative = _positive(max_reference_relative_se, "max_reference_relative_se")
    z_bound = _positive(z_limit, "z_limit")
    run_c, run_r = _read(candidate, "candidate"), _read(reference, "reference")
    for side, run in (("candidate", run_c), ("reference", run_r)):
        if run.mode == "FullUncertainty":
            raise ValueError(f"The {side} is a FullUncertainty curve, which carries no Monte Carlo standard error; "
                             "compare single-pass runs.")
    units_c, units_r = run_c.metadata.get("unit_system"), run_r.metadata.get("unit_system")
    if units_c is not None and units_r is not None and units_c != units_r:
        raise ValueError(f"The runs record different unit systems ({units_c!r} and {units_r!r}).")
    if targets is None:
        chosen = [t for t in run_r.targets if t in run_c.targets]
        if not chosen:
            raise ValueError("The runs share no target: the candidate carries "
                             f"{sorted(run_c.targets)}, the reference {sorted(run_r.targets)}.")
    else:
        if isinstance(targets, str):
            targets = [targets]
        chosen = list(dict.fromkeys(targets))
        for target in chosen:
            for side, run in (("candidate", run_c), ("reference", run_r)):
                if target not in run.targets:
                    raise ValueError(f"Target {target!r} is not in the {side}.")
    columns: dict[str, list[Any]] = {name: [] for name in COMPARISON_COLUMNS}
    if isinstance(levels, Mapping):
        unknown = [key for key in levels if key not in chosen]
        if unknown:
            raise ValueError(f"levels names targets that are not compared: {unknown}; compared: {chosen}.")
    for target in chosen:
        c, r = run_c.targets[target], run_r.targets[target]
        element, output_type = r.element, r.output_type
        if levels is None:
            grid = r.levels
        elif isinstance(levels, Mapping):
            grid = _grid(levels[target], target) if target in levels else r.levels
        else:
            grid = _grid(levels, target)
        aep_c, se_c, interpolated_c, outside_c = _aep_at(c, grid)
        aep_r, se_r, interpolated_r, outside_r = _aep_at(r, grid)
        with np.errstate(invalid="ignore", divide="ignore"):
            relative_r = np.where(aep_r > 0.0, se_r / np.where(aep_r > 0.0, aep_r, 1.0), math.nan)
        flags = (np.where(interpolated_c | interpolated_r, FLAG_INTERPOLATED, 0)
                 | np.where(outside_c, FLAG_OUTSIDE_CANDIDATE, 0) | np.where(outside_r, FLAG_OUTSIDE_REFERENCE, 0))
        for name, values in _rows(element, output_type, "aep-at-level", grid, aep_c, aep_r, se_c, se_r, relative_r,
                                  flags, max_relative).items():
            columns[name].extend(values)

        nodes = r.aeps[(r.aeps > 0.0) & np.isfinite(r.aeps)]
        level_c, lse_c, li_c, lo_c = _level_at(c, nodes)
        level_r, lse_r, li_r, lo_r = _level_at(r, nodes)
        aep_ref, se_ref, _, _ = _aep_at(r, np.where(np.isfinite(level_r), level_r, r.levels[0] if r.levels.size
                                                    else 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            relative_ref = np.where(np.isfinite(level_r) & (aep_ref > 0.0),
                                    se_ref / np.where(aep_ref > 0.0, aep_ref, 1.0), math.nan)
        level_flags = (FLAG_DELTA_METHOD | np.where(li_c | li_r, FLAG_INTERPOLATED, 0)
                       | np.where(lo_c, FLAG_OUTSIDE_CANDIDATE, 0) | np.where(lo_r, FLAG_OUTSIDE_REFERENCE, 0))
        for name, values in _rows(element, output_type, "level-at-aep", nodes, level_c, level_r, lse_c, lse_r,
                                  relative_ref, np.asarray(level_flags), max_relative).items():
            columns[name].extend(values)

    table = pa.Table.from_pydict(columns, schema=COMPARISON_SCHEMA)
    from stochastics._version import __version__  # noqa: PLC0415

    metadata: dict[str, Any] = {
        "contract": COMPARISON_CONTRACT, "version": COMPARISON_VERSION, "generator": "stochastics",
        "generator_version": __version__, "targets": json.dumps(chosen),
        "max_reference_relative_se": max_relative, "z_limit": z_bound,
        "difference": "candidate-minus-reference", "difference_standard_error": "independent-runs",
        "aep_interpolation": "log-aep-linear-in-level", "level_standard_error": "delta-method",
    }
    for side, run in (("candidate", run_c), ("reference", run_r)):
        for key, value in run.metadata.items():
            metadata[f"{side}_{key}"] = value
    return CurveComparison(targets=tuple(chosen), table=table, metadata=_checked(metadata))


def _checked(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return comparison metadata sorted by key after checking it."""
    document: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or "\n" in key or "\r" in key:
            raise ValueError(f"Comparison metadata keys must be single-line strings; got {key!r}.")
        if not _plain(value):
            raise ValueError(f"Comparison metadata {key} must be a single-line string or a finite number; got "
                             f"{value!r}.")
        document[key] = value
    if document.get("contract") != COMPARISON_CONTRACT or document.get("version") != COMPARISON_VERSION:
        raise ValueError(f"Comparison metadata must name contract {COMPARISON_CONTRACT!r} version "
                         f"{COMPARISON_VERSION!r}.")
    for key in ("targets", "z_limit", "max_reference_relative_se"):
        if key not in document:
            raise ValueError(f"Comparison metadata lacks {key!r}.")
    return dict(sorted(document.items()))


def write_curve_comparison(stem: str | os.PathLike, comparison: CurveComparison) -> tuple[Path, Path]:
    """Write a comparison as Parquet and its CSV twin, byte-for-byte reproducible.

    Parameters
    ----------
    stem : str or os.PathLike
        Output stem; the files are ``<stem>.comparison.parquet`` and ``<stem>.comparison.csv``.
    comparison : CurveComparison
        The comparison from ``compare_curves``.

    Returns
    -------
    parquet_path : pathlib.Path
        The Parquet file (its metadata in the schema under ``stochastics``).
    csv_path : pathlib.Path
        The CSV twin (metadata as ``# key: value`` header lines).

    Raises
    ------
    TypeError
        If ``comparison`` is not a CurveComparison.
    ValueError
        If its table does not have ``COMPARISON_SCHEMA`` or its metadata violates the contract.
    """
    if not isinstance(comparison, CurveComparison):
        raise TypeError("comparison must be a CurveComparison.")
    if not comparison.table.schema.equals(COMPARISON_SCHEMA):
        raise ValueError("The comparison table does not have COMPARISON_SCHEMA.")
    return _results._write_artifact(stem, "comparison", comparison.table, comparison.metadata, checker=_checked)


def read_curve_comparison(path: str | os.PathLike) -> CurveComparison:
    """Read a comparison written by ``write_curve_comparison``.

    Parameters
    ----------
    path : str or os.PathLike
        The ``.comparison.parquet`` file.

    Returns
    -------
    CurveComparison
        The comparison, its table, metadata and summary as written.

    Raises
    ------
    ValueError
        If the file names another contract or major version, or does not have ``COMPARISON_SCHEMA``.
    """
    stored = pq.read_table(str(path))
    raw = stored.schema.metadata or {}
    if (raw or {}).get(_METADATA_KEY.encode("utf-8")) is None:
        raise ValueError(f"{path} carries no comparison metadata.")
    metadata = json.loads((raw or {}).get(_METADATA_KEY.encode("utf-8")).decode("utf-8"))
    if metadata.get("contract") != COMPARISON_CONTRACT or not str(metadata.get("version", "")).startswith("1."):
        raise ValueError(f"{path} is not a {COMPARISON_CONTRACT} 1.x artifact.")
    table = stored.replace_schema_metadata(None)
    if not table.schema.equals(COMPARISON_SCHEMA):
        raise ValueError(f"{path} does not have the comparison schema.")
    return CurveComparison(targets=tuple(json.loads(metadata["targets"])), table=table, metadata=dict(metadata))
