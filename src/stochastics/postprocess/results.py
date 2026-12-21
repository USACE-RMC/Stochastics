"""The frequency-curve results contract 1.5: the post-processor's curves table, writer, reader and fingerprints.

Contract ``stochastics.results.frequency-curves`` (the identifier is unchanged), version 1.5: every 1.2 column
in its 1.2 order (``element``, ``output_type``, ``axis``, ``x``, ``value``, ``standard_error``, ``p05`` ...
``p95``, ``realization_count``), so a 1.2 reader reads a 1.5 artifact, followed by the columns 1.3 added
(``RESULTS_13_COLUMNS``). Version 1.4 kept the 1.3 table and changed the Beta metadata only: Beta limits are the
annual-scale order-statistic law (``uncertainty.beta``), recorded by ``erl_years_input``, ``erl_provenance`` and
``beta_method``; the event-scale keys ``n_eff_events``, ``basin_hit_rate`` and ``hit_fraction`` are refused on
write. Version 1.5 keeps the table and adds two products: ``storm-rate``, the storm-count rate interval of an SST
curve (``uncertainty.rate``), which records ``erl_years_input``, ``erl_provenance``, ``rate_c``, ``rate_c_provenance``,
``rate_method``, ``overlap`` and ``graded_aep_range``; and ``parent-refit``, a parametric curve's simulate-and-refit band
(``stochastics.uncertainty.parent_band``), which records ``record_years``, ``record_years_unrounded``, ``replicates``,
``seed_stream`` and ``parent_kind``. ``erl_value`` (``h-zero`` or ``with-h``) records which computed record length an
interval read. ``beta-erl`` keeps its meaning and is never relabelled. 1.2, 1.3 and 1.4 artifacts still read, their keys
unchanged. ``aep-at-level`` rows read the AEP on each target's level grid ascending, then
``level-at-aep`` rows read levels on the AEP grid in descending AEP (a grid stored ascending is reversed on write).

A single pass writes its realization curve as ``value``; full uncertainty writes the mean AEP on the
``aep-at-level`` rows and, on the ``level-at-aep`` rows, the expected-probability level (the
``UncertaintyAnalysisResults`` mean curve, also in ``expected``) with the 1.2 mean of realization levels kept in
``mean_of_levels`` (metadata ``level_value_definition``). At most one uncertainty product (Beta limits at an
input equivalent record length, the year-block bootstrap or the circular jackknife) fills the limit columns; the
products are side by side, never combined. Undefined reads are NaN, never nulls.

``ess_annual`` holds the simulation effective years ``P (1 - P) / SE^2``: the Monte Carlo precision of the
estimate, expressed as independent synthetic years. It is not catalog information and not an equivalent record
length: it never serves as the sample size of a Beta interval and never stands in for the ERL (an ERL is one lumped
scalar per catalog, an input). It is computed on the ``aep-at-level`` rows of the water-year cell measure
(``measures.WaterYearCells``) and of the stratified measure read without an annualizing rate (the rainfall- and
volume-frequency designs, ``measures.StratifiedAnnual``) where the estimate lies strictly between 0 and 1 and its
standard error is positive; every other row holds NaN and
carries the flag bit ``errors.FLAG_ESS_ANNUAL_UNAVAILABLE`` (128), so the NaN is explicit rather than silent. The
same rows of the cell measure carry ``errors.FLAG_PLUGIN_BIAS`` (256) where the relative plug-in correction exceeds
``measures.PLUGIN_BIAS_LIMIT``. A 1.2 artifact read through ``read_frequency_curves`` has no 1.3 columns; its filled
``flags`` stay zero.

The metadata adds the estimator identity, the input fingerprints (``ordinate_grid_sha256``, ``events_sha256``,
``recipe_fingerprint``, ``responses_sha256``, ``blocks_sha256``, ``seeds_sha256``,
``catalog_year_universe_sha256``), the loaded RMC.Numerics assembly (``numerics_version``, ``numerics_sha256``),
the equivalent-record-length input and its provenance when Beta limits are attached (never an estimate), and the
year-block bootstrap's ``seed`` (with ``master_seed`` and ``seed_stream`` when the seed was derived under the stream
``postprocess:bootstrap``).
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from stochastics import results as _results
from stochastics.postprocess import errors
from stochastics.postprocess.assemble import CurveResult
from stochastics.postprocess.measures import PLUGIN_BIAS_LIMIT
from stochastics.postprocess.table import EventTable

__all__ = [
    "RESULTS_13_COLUMNS",
    "RESULTS_13_SCHEMA",
    "RESULTS_13_VERSION",
    "RESULTS_VERSION",
    "curves_table",
    "events_sha256",
    "metadata_for",
    "ordinate_grid_sha256",
    "read_frequency_curves",
    "write_frequency_curves",
]

RESULTS_13_VERSION = "1.3"
"""The contract version that introduced the columns of ``RESULTS_13_COLUMNS`` (still read)."""

RESULTS_VERSION = "1.5"
"""The contract version this module writes: the 1.3 columns, Beta metadata on the annual scale only, and the storm-rate and
parent-refit products."""

_RETIRED_BETA_KEYS = ("n_eff_events", "basin_hit_rate", "hit_fraction")
"""The event-scale Beta's metadata keys, which 1.3 artifacts may carry and 1.4 and later artifacts never do."""

RESULTS_13_COLUMNS = ("lower", "upper", "lower_enforced", "upper_enforced", "se_log_raw", "se_log_enforced",
                      "ess_event", "ess_annual", "unaccounted_mass", "non_exceeding_mass", "status", "flags",
                      "mean_of_levels", "expected", "support_failure_fraction")
"""The columns 1.3 adds after the 1.2 columns, in order."""

_INT_COLUMNS = ("status", "flags")
RESULTS_13_SCHEMA = pa.schema(list(_results.CURVES_SCHEMA) + [
    pa.field(name, pa.int32() if name in _INT_COLUMNS else pa.float64(), nullable=False)
    for name in RESULTS_13_COLUMNS])
"""The schema of the 1.3 curves table."""

_REQUIRED = ("contract", "version", "measure", "exceedance", "inversion", "uncertainty_method", "method_version",
             "ordinate_grid_sha256", "events_sha256", "recipe_fingerprint", "numerics_version", "numerics_sha256",
             "ensemble_reader", "level_value_definition", "mode", "generator", "generator_version", "platform")
_UNCERTAINTY_METHODS = ("none", "beta-erl", "storm-rate", "parent-refit", "year-block-bootstrap", "realization-ensemble",
                        "circular-jackknife")
_PRODUCT_KEYS = ("erl_years_input", "erl_provenance", "erl_value", "beta_method", "rate_method", "rate_c", "rate_c_provenance", "overlap",
                 "graded_aep_range", "record_years", "record_years_unrounded", "replicates", "parent_kind", "blocks_sha256", "seeds_sha256",
                 "catalog_year_universe_sha256", "seed", "master_seed", "seed_stream", "n_replicates", "rate_policy", "delete_count",
                 "experimental")
"""The uncertainty product's provenance keys the metadata carries."""
_LEVEL_DEFINITIONS = ("realization", "expected-probability", "mean-of-levels")
METHOD_VERSION = "stochastics-postprocess-v1"


def ordinate_grid_sha256(levels: Any, aeps: Any) -> str:
    """Fingerprint the ordinate grids: the SHA-256 of the level grids then the AEP grid, little-endian float64.

    Parameters
    ----------
    levels : array_like
        The level grids, one row per target.
    aeps : array_like
        The AEP grid.

    Returns
    -------
    str
        The 64-character lower-case hexadecimal digest.
    """
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(levels, dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(aeps, dtype="<f8").tobytes())
    return digest.hexdigest()


def events_sha256(table: EventTable) -> str:
    """Fingerprint an event table's columns, little-endian, in a fixed order.

    The columns are the event index, realization, stratum, weight, log weight, year, block, channels and values,
    then the target ids joined by newlines.

    Parameters
    ----------
    table : stochastics.postprocess.table.EventTable
        The table.

    Returns
    -------
    str
        The 64-character lower-case hexadecimal digest.
    """
    digest = hashlib.sha256()
    for array, dtype in ((table.event_index, "<i8"), (table.realization_id, "<i4"), (table.stratum_id, "<i4"),
                         (table.weight, "<f8"), (table.log_weight, "<f8"), (table.year_id, "<i4"),
                         (table.block_id, "<i4"), (table.channel, "<i1"), (table.values, "<f8")):
        digest.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
    digest.update("\n".join(table.targets).encode("utf-8"))
    return digest.hexdigest()


def _split(target: str) -> tuple[str, str]:
    """Split a target id ``<element>/<output type>`` (an id without a slash has an empty output type).

    The split is at the last slash: element names are user text and may hold one, output types never do.
    """
    element, slash, output_type = target.rpartition("/")
    return (element, output_type) if slash else (target, "")


def _uncertainty_rows(product: Any, aeps: np.ndarray) -> dict[str, np.ndarray]:
    """Return a product's limit columns on the AEP grid (NaN where it holds no row)."""
    columns = {name: np.full(aeps.size, math.nan) for name in ("lower", "upper", "lower_enforced",
                                                                "upper_enforced", "se_log_raw", "se_log_enforced",
                                                                "support_failure_fraction")}
    columns["status"] = np.zeros(aeps.size, dtype=np.int32)
    columns["flags"] = np.zeros(aeps.size, dtype=np.int32)
    if product is None:
        return columns
    product_aeps = np.asarray(product.aeps, dtype=np.float64)
    position = {float(a): i for i, a in enumerate(product_aeps.tolist())}
    index = np.array([position.get(float(a), -1) for a in aeps.tolist()])
    found = index >= 0
    take = index[found]
    if hasattr(product, "rows") and hasattr(product, "delete_count"):  # circular jackknife
        rows = product.rows
        for name, column in (("se_log_raw", 3), ("se_log_enforced", 4), ("lower", 5), ("upper", 6),
                             ("lower_enforced", 7), ("upper_enforced", 8)):
            columns[name][found] = rows[take, column]
        columns["status"][found] = rows[take, 9].astype(np.int32)
    elif hasattr(product, "lower_enforced"):  # year-block bootstrap
        for name in ("lower", "upper", "lower_enforced", "upper_enforced", "support_failure_fraction"):
            columns[name][found] = np.asarray(getattr(product, name))[take]
    else:  # Beta limits
        columns["lower"][found] = product.lower[take]
        columns["upper"][found] = product.upper[take]
        columns["flags"][found] = product.flags[take]
    return columns


def curves_table(curve: CurveResult, uncertainty: Any = None) -> pa.Table:
    """Build the 1.3 curves table of an assembly, with at most one uncertainty product.

    Parameters
    ----------
    curve : stochastics.postprocess.assemble.CurveResult
        The assembly.
    uncertainty : object, optional
        One product read on the same AEP grid: ``uncertainty.beta.BetaLimits``,
        ``uncertainty.bootstrap.BootstrapResult`` or ``uncertainty.jackknife.JackknifeResult`` (for the first
        target; products of other targets are attached by assembling those targets separately).

    Returns
    -------
    pyarrow.Table
        The table with schema ``RESULTS_13_SCHEMA``.

    Raises
    ------
    ValueError
        If a sequence of products is given (products are never combined) or the product names another target.
    """
    if isinstance(uncertainty, Sequence):
        if len(uncertainty) > 1:
            raise ValueError("At most one uncertainty product per artifact: the products are side by side, never "
                             "combined.")
        uncertainty = uncertainty[0] if uncertainty else None
    target_of_product = getattr(uncertainty, "target", None)
    if target_of_product is not None and target_of_product not in curve.targets:
        raise ValueError(f"The uncertainty product names target {target_of_product!r}, not in the curve.")
    columns: dict[str, list[Any]] = {field.name: [] for field in RESULTS_13_SCHEMA}
    full = curve.mode == "FullUncertainty"
    count = curve.realization_count

    def extend(name: str, values: Any) -> None:
        columns[name].extend(np.asarray(values).tolist())

    for t, target in enumerate(curve.targets):
        element, output_type = _split(target)
        levels = curve.levels[t]
        nodes = levels.size
        extend("element", [element] * nodes)
        extend("output_type", [output_type] * nodes)
        extend("axis", ["aep-at-level"] * nodes)
        extend("x", levels)
        extend("value", curve.aep_at_level[t])
        extend("standard_error", curve.standard_error[t])
        for name in ("p05", "p25", "p50", "p75", "p95"):
            extend(name, np.full(nodes, math.nan))
        extend("realization_count", np.full(nodes, count, dtype=np.int32))
        for name in ("lower", "upper", "lower_enforced", "upper_enforced", "se_log_raw", "se_log_enforced",
                     "mean_of_levels", "expected", "support_failure_fraction"):
            extend(name, np.full(nodes, math.nan))
        ess_annual = np.full(nodes, math.nan) if curve.ess_annual is None else curve.ess_annual[t]
        extend("ess_annual", ess_annual)
        extend("ess_event", curve.ess_event[t])
        extend("unaccounted_mass", np.full(nodes, curve.unaccounted_mass[t]))
        extend("non_exceeding_mass", np.full(nodes, curve.non_exceeding_mass[t]))
        extend("status", np.zeros(nodes, dtype=np.int32))
        level_flags = np.where(np.isfinite(ess_annual), 0, errors.FLAG_ESS_ANNUAL_UNAVAILABLE).astype(np.int32)
        if curve.relative_plugin_correction is not None:
            correction = curve.relative_plugin_correction[t]
            level_flags |= np.where(np.isfinite(correction) & (correction > PLUGIN_BIAS_LIMIT),
                                    errors.FLAG_PLUGIN_BIAS, 0).astype(np.int32)
        extend("flags", level_flags)

        aeps = curve.aeps
        order = np.arange(aeps.size)
        if aeps.size > 1 and aeps[0] < aeps[-1]:
            order = order[::-1]
        a = aeps[order]
        product = uncertainty if (target_of_product is None and t == 0) or target_of_product == target else None
        limits = _uncertainty_rows(product, a)
        m = a.size
        extend("element", [element] * m)
        extend("output_type", [output_type] * m)
        extend("axis", ["level-at-aep"] * m)
        extend("x", a)
        extend("value", curve.level_at_aep[t][order])
        extend("standard_error", np.full(m, math.nan))
        for name in ("p05", "p25", "p50", "p75", "p95"):
            extend(name, curve.summaries[name][t][order] if full else np.full(m, math.nan))
        extend("realization_count", np.full(m, count, dtype=np.int32))
        for name in ("lower", "upper", "lower_enforced", "upper_enforced", "se_log_raw", "se_log_enforced"):
            extend(name, limits[name])
        extend("ess_event", np.full(m, math.nan))
        extend("ess_annual", np.full(m, math.nan))
        extend("unaccounted_mass", np.full(m, curve.unaccounted_mass[t]))
        extend("non_exceeding_mass", np.full(m, curve.non_exceeding_mass[t]))
        extend("status", limits["status"])
        extend("flags", (curve.flags[t][order] | limits["flags"] | errors.FLAG_ESS_ANNUAL_UNAVAILABLE).astype(np.int32))
        extend("mean_of_levels", curve.summaries["mean_of_levels"][t][order] if full else np.full(m, math.nan))
        extend("expected", curve.summaries["expected"][t][order] if full else np.full(m, math.nan))
        failure = curve.summaries["support_failure_fraction"][t][order] if full else limits["support_failure_fraction"]
        extend("support_failure_fraction", failure)
    arrays = []
    for field in RESULTS_13_SCHEMA:
        values = columns[field.name]
        if pa.types.is_integer(field.type):
            arrays.append(pa.array(np.asarray(values, dtype=np.int32), type=field.type))
        elif pa.types.is_floating(field.type):
            arrays.append(pa.array(np.asarray(values, dtype=np.float64), type=field.type))
        else:
            arrays.append(pa.array(values, type=field.type))
    return pa.Table.from_arrays(arrays, schema=RESULTS_13_SCHEMA)


def metadata_for(curve: CurveResult, table: EventTable, *, uncertainty: Any = None, responses_sha256: str = "",
                 generator: str = "stochastics", generator_version: str | None = None,
                 extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the 1.5 metadata of an assembly, its fingerprints and its uncertainty product.

    Parameters
    ----------
    curve : stochastics.postprocess.assemble.CurveResult
        The assembly.
    table : stochastics.postprocess.table.EventTable
        The table it was assembled from.
    uncertainty : object, optional
        The attached product.
    responses_sha256 : str, optional
        The SHA-256 of the responses file(s) (``stochastics.results.file_sha256``).
    generator : str, default 'stochastics'
        The producer.
    generator_version : str, optional
        The producer's version (the package version by default).
    extra : collections.abc.Mapping, optional
        Further entries (for example ``unit_system``).

    Returns
    -------
    dict
        The metadata, ready for ``write_frequency_curves``.
    """
    from pynumerics import NUMERICS_SHA256, NUMERICS_VERSION  # noqa: PLC0415  (identity of the loaded assembly)

    from stochastics._version import __version__  # noqa: PLC0415

    provenance = dict(curve.provenance)
    product = dict(getattr(uncertainty, "provenance", {}) or {})
    method = product.get("uncertainty_method") or provenance.get("uncertainty_method") or "none"
    document: dict[str, Any] = {
        "contract": _results.RESULTS_CONTRACT, "version": RESULTS_VERSION, "measure": curve.measure,
        "exceedance": str(provenance.get("exceedance", "strict")),
        "inversion": str(product.get("inversion", provenance.get("inversion", "interpolated"))),
        "uncertainty_method": method, "method_version": METHOD_VERSION,
        "ordinate_grid_sha256": ordinate_grid_sha256(curve.levels, curve.aeps), "events_sha256": events_sha256(table),
        "recipe_fingerprint": table.recipe_fingerprint, "responses_sha256": responses_sha256,
        "numerics_version": str(NUMERICS_VERSION), "numerics_sha256": str(NUMERICS_SHA256),
        "ensemble_reader": "uncertainty-analysis-results" if curve.mode == "FullUncertainty" else "none",
        "level_value_definition": provenance.get("level_value_definition", "realization"),
        "mode": curve.mode, "design": table.design, "generator": generator,
        "generator_version": generator_version or __version__, "platform": sys.platform,
        "realization_count": curve.realization_count,
    }
    for key in ("normalization", "positions", "missing_event_policy"):
        if key in provenance:
            document[key] = str(provenance[key])
    if curve.measure == "water-year-cells":
        for key in ("count_law", "pseudo_years", "cell_rate", "stratum_masses"):
            if key in provenance:
                document[key] = provenance[key]
    if math.isfinite(table.lambda_basin):
        document["lambda_basin"] = float(table.lambda_basin)
    if "stream" in product and "seed_stream" not in product:
        product["seed_stream"] = product["stream"]
    for key in _PRODUCT_KEYS:
        if key in product:
            document[key] = product[key]
    if extra:
        document.update(extra)
    return document


def _checked_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int]:
    """Return 1.5 metadata sorted by key after checking it (floats as shortest round-trip text)."""
    document: dict[str, str | int] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or "\r" in key or "\n" in key:
            raise ValueError(f"Metadata keys must be single-line strings; got {key!r}.")
        if isinstance(value, bool) or isinstance(value, np.bool_):
            document[key] = str(bool(value)).lower()
        elif isinstance(value, (int, np.integer)):
            document[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            document[key] = repr(float(value))
        elif isinstance(value, str) and "\r" not in value and "\n" not in value:
            document[key] = value
        else:
            raise ValueError(f"Metadata {key} must be a single-line string or a number; got {value!r}.")
    missing = [key for key in _REQUIRED if key not in document]
    if missing:
        raise ValueError(f"Results {RESULTS_VERSION} metadata lacks {missing}.")
    if document["contract"] != _results.RESULTS_CONTRACT or document["version"] != RESULTS_VERSION:
        raise ValueError(f"Results metadata must name contract {_results.RESULTS_CONTRACT!r} version "
                         f"{RESULTS_VERSION!r}.")
    retired = [key for key in _RETIRED_BETA_KEYS if key in document]
    if retired:
        raise ValueError(f"Results {RESULTS_VERSION} metadata does not carry the event-scale Beta's {retired}: the Beta "
                         "limits are annual-scale and record only erl_years_input and erl_provenance.")
    if document["uncertainty_method"] not in _UNCERTAINTY_METHODS:
        raise ValueError(f"uncertainty_method must be one of {_UNCERTAINTY_METHODS}.")
    if document["level_value_definition"] not in _LEVEL_DEFINITIONS:
        raise ValueError(f"level_value_definition must be one of {_LEVEL_DEFINITIONS}.")
    if document["uncertainty_method"] == "beta-erl" and "erl_years_input" not in document:
        raise ValueError("Beta limits record their equivalent record length input (erl_years_input).")
    if document["uncertainty_method"] == "storm-rate":
        lacking = [key for key in ("erl_years_input", "rate_c") if key not in document]
        if lacking:
            raise ValueError(f"Storm-rate limits record their record length and c ({', '.join(lacking)} missing).")
    if document["uncertainty_method"] == "parent-refit":
        lacking = [key for key in ("record_years", "replicates", "seed_stream", "parent_kind") if key not in document]
        if lacking:
            raise ValueError(f"Parent-refit limits record their record, replicates, stream and parent ({', '.join(lacking)} missing).")
    return dict(sorted(document.items()))


def write_frequency_curves(stem: str | os.PathLike[str], table: pa.Table,
                           metadata: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write a 1.5 curves artifact as Parquet and its CSV twin, byte-for-byte reproducible.

    Parameters
    ----------
    stem : str or os.PathLike
        Output stem; the files are ``<stem>.curves.parquet`` and ``<stem>.curves.csv``.
    table : pyarrow.Table
        The table from ``curves_table``.
    metadata : collections.abc.Mapping
        The metadata from ``metadata_for`` (or equivalent entries).

    Returns
    -------
    parquet_path : pathlib.Path
        The Parquet file.
    csv_path : pathlib.Path
        The CSV twin.

    Raises
    ------
    ValueError
        If the table does not carry the 1.3 schema or the metadata violates the contract.
    """
    if not isinstance(table, pa.Table) or not table.schema.equals(RESULTS_13_SCHEMA):
        raise ValueError("The table does not have the 1.3 curves schema; build it with curves_table.")
    return _results._write_artifact(stem, "curves", table, metadata, checker=_checked_metadata)


def read_frequency_curves(parquet_path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read a 1.2, 1.3, 1.4 or 1.5 curves artifact; 1.2 artifacts gain the 1.3 columns as NaN (zero for the integers).

    Parameters
    ----------
    parquet_path : str or os.PathLike
        The ``.curves.parquet`` file.

    Returns
    -------
    columns : dict
        Column name to NumPy array: every 1.3 column.
    metadata : dict
        The metadata; numeric texts of 1.3 artifacts are parsed back to floats.

    Raises
    ------
    ValueError
        If the file names another contract or major version, or lacks a 1.2 column.
    """
    columns, metadata = _results.read_frequency_curves(parquet_path)
    rows = len(columns["x"])
    for name in RESULTS_13_COLUMNS:
        if name not in columns:
            columns[name] = np.zeros(rows, dtype=np.int32) if name in _INT_COLUMNS else np.full(rows, math.nan)
    for key in ("erl_years_input", "n_eff_events", "lambda_basin", "rate_c", "record_years_unrounded"):
        if key in metadata and isinstance(metadata[key], str):
            metadata[key] = float(metadata[key])
    return columns, metadata
