"""Portable SST products: summaries, aligned IID events, annual draws and pair weights for external consumers.

The JSON/NPZ product writers and readers over the samplers of ``stochastics.sampling.events`` and
``stochastics.sampling.parent_strata``. The contract identifiers are stable format identifiers, kept
byte for byte for compatibility with existing products:
``stochastics.sst.preparation`` (catalog summaries, band settings and optional chunked pair weights),
``stochastics.sst.events`` (IID event likelihoods), ``stochastics.sst.annual-maxima`` (direct
annual draws) and ``stochastics.sst.parent-events`` (written by
``stochastics.sampling.parent_strata.export_parent_events``), at version 1.1 (1.0 readable). The
manifests record the parent definition and the magnitude stratification as their
``XElement`` text, so a product is byte-identical
on every platform for the same inputs (``numpy.savez`` stamps every member 1980-01-01, so no writing time
enters the bytes). The parent's formatted text keeps CRLF line breaks on every platform, so the
bytes are the same everywhere.

IID event likelihoods, fixed-quota contributions and annual weights have different scopes; each
product records its scope and the reader refuses a mismatch. Consumers own Poisson counts and
simulated occurrence times; source dates describe patterns. Observed basin statistics are never
inferred from catalog depths. Reading needs only Python and NumPy.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics._dotnet import ARRIVAL_RATE_SOURCE_NAMES

if TYPE_CHECKING:
    from stochastics.catalog.storm import CatalogStorm
    from stochastics.sampling.events import SstEventSampler

__all__ = [
    "EVENT_COLUMNS",
    "PRODUCT_CONTRACTS",
    "PRODUCT_VERSION",
    "export_annual_maxima",
    "export_events",
    "export_preparation",
    "iter_pair_chunks",
    "read_product",
]

PRODUCT_VERSION: str = "1.1"
"""The version the writers record (the reader also accepts 1.0)."""

# Stable file-format identifiers (contracts Section 0.1).
PRODUCT_CONTRACTS: tuple[str, ...] = ("stochastics.sst.events", "stochastics.sst.preparation",
                                      "stochastics.sst.annual-maxima", "stochastics.sst.parent-events")
"""The SST product contract identifiers."""

EVENT_COLUMNS: tuple[str, ...] = (
    "pair_index", "storm_index", "placement_index", "band_index", "catalog_depth", "peak_start_hours",
    "target_depth", "multiplier", "parent_event_survival", "nominal_band_probability", "proposal_band_probability",
    "conditional_storm_probability", "conditional_placement_probability", "conditional_likelihood_ratio",
    "event_likelihood_ratio", "log_event_likelihood_ratio", "nominal_pair_probability", "proposal_pair_probability")
"""The IID event columns, in ``SampleRows`` order."""

_VERSION = PRODUCT_VERSION
_COLUMNS = EVENT_COLUMNS



class _BoundArrays(dict):
    """Dictionary-compatible event columns carrying their generating context."""

    def __init__(self, values: Mapping[str, np.ndarray], identity: str) -> None:
        super().__init__(values)
        self.sampling_identity = identity


def _require_context(actual: object, expected: str) -> None:
    """Reject mistaken attribution before any product directory is created."""
    if actual != expected:
        raise ValueError("Batch sampling context differs from the supplied sampler; regenerate the batch with that "
                         "sampler.")


def _support_reference(sampler: Any, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> dict:
    """Fetch the authoritative support and the generic quantile replay from the prepared sampler."""
    from stochastics.validation import survivals
    indices = np.unique(arrays["pair_index"][arrays["pair_index"] >= 0])
    if np.any(indices >= metadata["pair_count"]):
        raise ValueError("Pair identities exceed prepared support.")
    reference = {"rows": np.asarray(sampler.copy_support_rows(indices), dtype=np.float64).reshape(-1, 8)}
    aligned = getattr(sampler, "aligned_sampler", sampler)
    if aligned.pairing is not None:
        # kNN pairing: each event's conditional probabilities at its own magnitude, recomputed from its donor set.
        active = arrays["pair_index"] >= 0
        nominal, proposal = aligned.pairing.conditional_probabilities(
            arrays["target_depth"][active], arrays["pair_index"][active],
            float(getattr(sampler, "pattern_depth_exponent", 0.0)), tilt=getattr(sampler, "pattern_tilt", None))
        reference["conditional"] = np.column_stack([nominal, proposal])
    if metadata["parent"] is not None and metadata["parent"]["resolved_law"] != "gpd":
        active = arrays["pair_index"] >= 0
        reference["parent_depths"] = aligned.parent.quantile_rows(survivals(arrays, metadata)[active])
    return reference


def _finite(value: float) -> float | None:
    """Encode undefined or unbounded scalar diagnostics as JSON null."""
    number = float(value)
    return number if math.isfinite(number) else None


def _json(value: Any) -> bytes:
    """Return canonical strict JSON bytes for metadata and lightweight identities."""
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _plain(value: Any) -> Any:
    """Convert NumPy summaries and explicitly tag nonfinite diagnostics for strict JSON."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": "nan" if math.isnan(value) else "positive-infinity" if value > 0 else "negative-infinity"}
    return value


def _digest(path: Path) -> str:
    """Hash a file with bounded memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _round_trip_date(storm: CatalogStorm) -> str:
    """Return ``DateTime.ToString("o")`` of a storm's naive date (seven fractional digits from the ticks)."""
    date = storm.storm_date
    fraction = storm.storm_date_ticks % 10_000_000
    return (f"{date.year:04d}-{date.month:02d}-{date.day:02d}T{date.hour:02d}:{date.minute:02d}:{date.second:02d}"
            f".{fraction:07d}")


def _metadata(sampler: SstEventSampler) -> dict[str, Any]:
    """Describe source, probability and parent settings without sampling events."""
    table, parent = sampler.depth_table, sampler.parent
    catalog = table.catalog
    storms = [{"index": j, "date": _round_trip_date(s), "steps": int(s.steps), "step_hours": float(s.step_hours),
               "exposure_years": float(s.exposure_years), "source_depth": float(s.source_basin_average_depth),
               "source_row": int(s.source_row), "source_column": int(s.source_column),
               "footprint": [int(s.footprint_row), int(s.footprint_column), int(s.footprint_rows),
                             int(s.footprint_columns)]}
              for j, s in enumerate(catalog.storms)]
    if catalog.has_selection_weights:
        for storm, weight in zip(storms, catalog.selection_weights.tolist(), strict=True):
            storm["selection_weight"] = weight
    multiplicities = [int(c) for c in sampler.storm_multiplicities]
    bands = [{"index": int(b.index), "nominal_probability": float(b.nominal_probability),
              "proposal_probability": float(b.proposal_probability), "parent_cdf_lower": float(b.parent_cdf_lower),
              "parent_cdf_upper": float(b.parent_cdf_upper), "minimum_catalog_depth": _finite(b.minimum_catalog_depth),
              "maximum_catalog_depth": _finite(b.maximum_catalog_depth), "pair_count": int(b.pair_count)}
             for b in sampler.bands]
    parent_doc = None if parent is None else {
        "interpretation": parent.definition.interpretation_name, "definition_xml": parent.definition.to_xml(),
        "resolved_law": "gpd" if parent.is_generalized_pareto else "annual-cdf-quantile-adapter",
        "threshold": float(parent.threshold), "scale": _finite(parent.scale), "hydrologic_shape": _finite(parent.shape),
        "upper_endpoint": _finite(parent.upper_endpoint), "upper_unbounded": math.isinf(float(parent.upper_endpoint)),
        "reference_arrival_rate": (None if parent.definition.reference_arrival_rate is None
                                   else float(parent.definition.reference_arrival_rate)),
        "arrival_rate": float(parent.arrival_rate), "no_event_probability": float(parent.no_event_probability)}
    context = {
        "version": _VERSION, "weight_scope": "iid-event",
        "arrival_rate": float(sampler.arrival_rate if parent is None else parent.arrival_rate),
        "depth_units": str(sampler.depth_units),
        "critical_duration_hours": None if table.critical_duration_hours is None
        else float(table.critical_duration_hours),
        "excluded_dry_shape_probability": float(sampler.excluded_dry_shape_probability), "parent": parent_doc,
        "bands": bands, "eligible_shape_probability": float(sampler.eligible_shape_probability),
        "minimum_pattern_depth": float(sampler.minimum_pattern_depth),
        **({"pattern_pairing": "knn", "pattern_neighbours": int(sampler.pattern_neighbours)}
           if sampler.pattern_pairing == "knn" else {}),
        "storm_multiplicities": multiplicities, "pair_count": int(table.pair_count),
        "catalog": {**({"selection_weight_source": catalog.selection_weight_source}
                       if catalog.has_selection_weights else {}),
                    "fingerprint": str(catalog.content_fingerprint), "record_years": float(catalog.record_years),
                    "arrival_rate": float(catalog.arrival_rate),
                    "operative_arrival_rate": float(catalog.operative_arrival_rate),
                    "arrival_rate_source": ARRIVAL_RATE_SOURCE_NAMES[catalog.arrival_rate_source],
                    "exposure_sum": float(catalog.exposure_sum),
                    "rate_coherence_delta": _finite(catalog.rate_coherence_delta),
                    "duration_hours": float(catalog.duration_hours),
                    "time_separation_hours": float(catalog.time_separation_hours),
                    "source_depth_interpretation": "catalog-selection-score", "storms": storms},
        "observed_basin_summary": {"status": "not-supplied"}, "diagnostics": None, "calibration": None,
        "semantics": {"event_ratio": "nominal_band/proposal_band; conditional factors equal one",
                      "annual_log_weight": "sum of every event log ratio; empty year log weight is zero",
                      "counts": "consumer-owned Poisson; target and proposal use the same arrival_rate",
                      "ordinary_is": "divide weighted sums by total simulated years, not by sum of weights",
                      "source_dates": "pattern provenance, not simulated occurrence times",
                      "parent_recovery": "above threshold; zero-event years have maximum zero"}}
    identities = {"catalog_legacy": str(catalog.content_fingerprint), "rainfall": str(catalog.rainfall_fingerprint),
                  "metrics": str(table.metric_fingerprint), "binding": str(table.context_fingerprint),
                  "sampling": str(sampler.context_fingerprint)}
    exposures = [[s["exposure_years"] for s in storms], multiplicities]
    if catalog.has_selection_weights:
        exposures.append([s["selection_weight"] for s in storms])
    for key, value in {"exposures": exposures,
                       "parent_rate": [parent_doc, context["arrival_rate"], context["depth_units"],
                                       context["critical_duration_hours"]],
                       "proposal": bands}.items():
        identities[key] = hashlib.sha256(_json(value)).hexdigest()
    context["identities"] = identities
    return context


def _directory(path: str | Path) -> Path:
    """Create a new product directory without replacing an existing product."""
    folder = Path(path)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Product directory is not empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _write_arrays(folder: Path, name: str, arrays: Mapping[str, Any]) -> dict[str, Any]:
    """Write an uncompressed array product and its strict shape/dtype/checksum descriptor."""
    values = {str(k): np.asarray(v) for k, v in arrays.items()}
    if any(v.dtype.hasobject for v in values.values()):
        raise ValueError("Portable arrays cannot contain Python objects.")
    path = folder / name
    np.savez(path, **values)
    return {"file": name, "sha256": _digest(path),
            "columns": {k: {"shape": list(v.shape), "dtype": v.dtype.str} for k, v in values.items()}}


def _validate_annual(arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> None:
    """Validate direct nominal annual magnitudes independently of IID event weights."""
    names = {"pair_index", "storm_index", "placement_index", "band_index", "catalog_depth", "peak_start_hours",
             "conditional_storm_probability", "conditional_placement_probability", "annual_cdf_probability",
             "uncensored_gev_depth", "target_depth", "multiplier", "annual_likelihood_ratio",
             "log_annual_likelihood_ratio"}
    if set(arrays) != names or any(a.shape != (metadata["record_count"],) for a in arrays.values()):
        raise ValueError("Annual columns differ from the versioned schema.")
    if metadata.get("weight_scope") != "annual-maximum" or metadata.get("below_threshold") not in ("zero-event",
                                                                                                  "scale"):
        raise ValueError("Direct annual scope and lower-threshold policy must be explicit.")
    if any(not np.all(np.isfinite(a)) for a in arrays.values()):
        raise ValueError("Direct annual columns must be finite.")
    for name in ("pair_index", "storm_index", "placement_index", "band_index"):
        if arrays[name].dtype.kind not in "iu" or np.any(arrays[name] < -1):
            raise ValueError("Annual pattern identities must be integers with -1 for an empty year.")
    active = arrays["pair_index"] >= 0
    if (np.any(arrays["target_depth"] < 0) or np.any(arrays["multiplier"] < 0)
            or np.any(arrays["catalog_depth"][active] <= 0)):
        raise ValueError("Annual rainfall and factors must be nonnegative, with positive selected pattern depths.")
    if not np.all(arrays["annual_likelihood_ratio"] == 1) or not np.all(arrays["log_annual_likelihood_ratio"] == 0):
        raise ValueError("Direct nominal annual sampling has unit annual likelihoods.")
    if not np.allclose(arrays["catalog_depth"] * arrays["multiplier"], arrays["target_depth"], rtol=1e-12, atol=0):
        raise ValueError("Annual target and pattern multiplier disagree.")
    if (np.any(arrays["pair_index"] >= metadata["pair_count"])
            or np.any(arrays["band_index"][active] >= len(metadata["bands"]))):
        raise ValueError("Annual pattern identities are outside prepared support.")
    p = arrays["annual_cdf_probability"]
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError("Annual CDF probabilities must lie strictly in (0,1).")
    expected_active = (-np.log(p) <= metadata["arrival_rate"] if metadata["below_threshold"] == "zero-event"
                       else np.ones(len(p), dtype=bool))
    if (not np.array_equal(active, expected_active)
            or not np.allclose(arrays["target_depth"][active], arrays["uncensored_gev_depth"][active], rtol=1e-12,
                               atol=0)):
        raise ValueError("Annual depths disagree with the declared lower-threshold law.")


def export_annual_maxima(sampler: SstEventSampler, batch: Mapping[str, Any], path: str | Path, *,
                         provenance: Mapping[str, Any] | None = None) -> Path:
    """Write direct annual draws with an explicit annual probability scope.

    Parameters
    ----------
    sampler : stochastics.sampling.events.SstEventSampler
        The prepared sampler supplying nominal conditional patterns.
    batch : dict
        The unmodified result of ``sample_annual_maxima``.
    path : path-like
        A new or empty product directory.
    provenance : dict, optional
        Seed and consumer provenance.

    Returns
    -------
    pathlib.Path
        The checked JSON/NPZ annual product (``stochastics.sst.annual-maxima``), distinct from IID
        event products.
    """
    _require_context(batch.get("sampling_identity"), str(sampler.context_fingerprint))
    metadata = _metadata(sampler)
    arrays = {k: np.asarray(v) for k, v in batch["arrays"].items()}
    metadata.update(contract="stochastics.sst.annual-maxima", weight_scope=batch["weight_scope"],
                    below_threshold=batch["below_threshold"], record_count=len(arrays["pair_index"]),
                    provenance=provenance or {},
                    semantics={"annual_ratio": "one: direct nominal GEV magnitudes with nominal conditional patterns",
                               "empty_year": "pair index -1; only under explicit zero-event threshold policy",
                               "source_dates": "pattern provenance, not simulated occurrence times"})
    _validate_annual(arrays, metadata)
    from stochastics.validation import validate_parent_support
    support = _support_reference(sampler, arrays, metadata)
    validate_parent_support(arrays, metadata, support)
    folder = _directory(path)
    metadata["selected_support"] = _write_arrays(folder, "support.npz", support)
    metadata["arrays"] = _write_arrays(folder, "arrays.npz", arrays)
    (folder / "manifest.json").write_bytes(_json(metadata))
    return folder


def _validate_events(arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> None:
    """Validate portable event probabilities without any sampler."""
    if metadata.get("weight_scope") != "iid-event":
        raise ValueError("An SST event product must have iid-event weight scope.")
    donors = {"donor_pair_count", "donor_storm_count"} if metadata.get("pattern_pairing") == "knn" else set()
    if set(arrays) != set(_COLUMNS) | donors:
        raise ValueError("Event columns differ from the versioned SST event schema.")
    count = metadata["record_count"]
    if any(a.shape != (count,) for a in arrays.values()):
        raise ValueError("Event column lengths disagree with record_count.")
    for key in _COLUMNS[:4]:
        if arrays[key].dtype.kind not in "iu" or np.any(arrays[key] < 0):
            raise ValueError("Event identities must be nonnegative integer arrays.")
    indices = arrays["band_index"]
    if (np.any(indices >= len(metadata["bands"])) or np.any(arrays["pair_index"] >= metadata["pair_count"])
            or np.any(arrays["storm_index"] >= len(metadata["catalog"]["storms"]))):
        raise ValueError("Event band/pair/storm identities are outside the prepared support.")
    for prefix in ("nominal", "proposal"):
        expected = np.array([b[prefix + "_probability"] for b in metadata["bands"]])[indices]
        if not np.allclose(expected, arrays[prefix + "_band_probability"], rtol=1e-12, atol=0):
            raise ValueError("Event band probabilities disagree with the sampler binding.")
    for key in ("catalog_depth", "target_depth", "multiplier", "peak_start_hours"):
        if not np.all(np.isfinite(arrays[key]) & (arrays[key] >= 0)):
            raise ValueError("Event depths, multiplier and peak start must be finite and nonnegative.")
    if not np.allclose(arrays["catalog_depth"] * arrays["multiplier"], arrays["target_depth"], rtol=1e-12, atol=0):
        raise ValueError("Event target depth differs from catalog depth times multiplier.")
    for key in ("nominal_band_probability", "proposal_band_probability", "conditional_storm_probability",
                "conditional_placement_probability"):
        if not np.all(np.isfinite(arrays[key]) & (arrays[key] > 0) & (arrays[key] <= 1)):
            raise ValueError("Event component probabilities must lie in (0,1].")
    if not np.allclose(arrays["conditional_likelihood_ratio"], 1, rtol=0, atol=0):
        raise ValueError("This schema uses nominal conditional sampling with ratio one.")
    expected_log = np.log(arrays["nominal_band_probability"]) - np.log(arrays["proposal_band_probability"])
    if not np.allclose(expected_log, arrays["log_event_likelihood_ratio"], rtol=1e-12, atol=1e-14):
        raise ValueError("Full event log ratios disagree with band probabilities.")
    with np.errstate(over="ignore"):
        if not np.allclose(np.exp(expected_log), arrays["event_likelihood_ratio"], rtol=1e-12, atol=0):
            raise ValueError("Full event ratios disagree with log ratios.")
    for prefix in ("nominal", "proposal"):
        expected = (arrays[prefix + "_band_probability"] * arrays["conditional_storm_probability"]
                    * arrays["conditional_placement_probability"])
        if not np.allclose(expected, arrays[prefix + "_pair_probability"], rtol=1e-12, atol=0):
            raise ValueError("Pair probabilities disagree with their components.")


def export_events(sampler: SstEventSampler, batch: Mapping[str, Any], path: str | Path, *,
                  provenance: Mapping[str, Any] | None = None) -> Path:
    """Write a versioned IID event product for an external Poisson consumer.

    Parameters
    ----------
    sampler : stochastics.sampling.events.SstEventSampler
        The sampler that produced the batch.
    batch : dict
        The unmodified columns returned by ``sample_events``.
    path : path-like
        A new or empty output directory; existing products are not overwritten.
    provenance : dict, optional
        JSON-compatible seed, source and consumer provenance supplied by the caller.

    Returns
    -------
    pathlib.Path
        The product directory holding ``manifest.json``, ``arrays.npz`` and ``support.npz``
        (``stochastics.sst.events``).
    """
    metadata = _metadata(sampler)
    metadata.update(contract="stochastics.sst.events", record_count=len(batch["pair_index"]),
                    provenance=provenance or {})
    values = {k: np.asarray(v) for k, v in batch.items()}
    _validate_events(values, metadata)
    _require_context(getattr(batch, "sampling_identity", None), str(sampler.context_fingerprint))
    from stochastics.validation import validate_parent_support
    support = _support_reference(sampler, values, metadata)
    validate_parent_support(values, metadata, support)
    _json(metadata)
    folder = _directory(path)
    metadata["selected_support"] = _write_arrays(folder, "support.npz", support)
    metadata["arrays"] = _write_arrays(folder, "arrays.npz", values)
    (folder / "manifest.json").write_bytes(_json(metadata))
    return folder


def export_preparation(sampler: SstEventSampler, path: str | Path, *, pair_chunk_size: int = 250000,
                       include_pairs: bool = True, observed_scan: Any = None,
                       diagnostics: Mapping[str, Any] | None = None, calibration: Mapping[str, Any] | None = None,
                       provenance: Mapping[str, Any] | None = None) -> Path:
    """Export catalog summaries, probability settings and optional chunked pair weights.

    Parameters
    ----------
    sampler : stochastics.sampling.events.SstEventSampler
        The prepared IID sampler.
    path : path-like
        A new or empty product directory.
    pair_chunk_size : int, default 250000
        The maximum pair rows per NPZ chunk, limiting transfer memory.
    include_pairs : bool, default True
        Write the optional pair tables; False produces a compact summary product.
    observed_scan : object, optional
        A fixed-basin ``BasinScanResult``. Observed and independent point maxima keep their own
        units, quality, exposure and source fingerprint.
    diagnostics : dict, optional
        JSON-compatible analyzer diagnostics.
    calibration : dict, optional
        JSON-compatible calibration provenance.
    provenance : dict, optional
        Additional caller-owned JSON provenance.

    Returns
    -------
    pathlib.Path
        The product directory (``stochastics.sst.preparation``). The pair metrics can be reused when
        statistical settings change.

    Raises
    ------
    ValueError
        If ``pair_chunk_size`` is not a positive integer.
    """
    if isinstance(pair_chunk_size, bool) or int(pair_chunk_size) != pair_chunk_size or pair_chunk_size <= 0:
        raise ValueError("pair_chunk_size must be a positive integer.")
    metadata = _metadata(sampler)
    metadata.update(contract="stochastics.sst.preparation", diagnostics=diagnostics, calibration=calibration,
                    provenance=provenance or {}, pair_chunks=[])
    arrays = {"band_" + key: np.array([b[key] for b in metadata["bands"]], dtype=np.float64)
              for key in ("nominal_probability", "proposal_probability", "parent_cdf_lower", "parent_cdf_upper")}
    arrays["storm_exposure_years"] = np.array([s["exposure_years"] for s in metadata["catalog"]["storms"]])
    arrays["storm_multiplicities"] = np.array(metadata["storm_multiplicities"], dtype=np.int32)
    catalog_storms = metadata["catalog"]["storms"]
    if "selection_weight" in catalog_storms[0]:
        arrays["storm_selection_weights"] = np.array([s["selection_weight"] for s in catalog_storms])
    if observed_scan is not None:
        scan = observed_scan
        metadata["observed_basin_summary"] = {
            "status": "supplied", "interpretation": "observed-fixed-basin", "fingerprint": scan.fingerprint,
            "depth_units": "mm", "durations_hours": list(scan.plan.durations_h),
            "first_start": str(scan.plan.first_start), "last_start": str(scan.plan.last_start),
            "weighting": "physical-area", "quality": list(scan.quality), "source_entries": list(scan.input_entries),
            "complete_year_count": int(np.count_nonzero(scan.eligible_years)),
            "point_maxima_interpretation": "independently timed cell annual maxima"}
        arrays.update(observed_starts=scan.starts, observed_years=scan.years, observed_eligible_years=scan.eligible_years,
                      observed_basin_annual_maxima_mm=scan.basin_maxima_mm)
        for duration, depths in scan.depths_mm.items():
            arrays[f"observed_basin_depth_{duration}h_mm"] = depths
        if scan.cell_maxima_mm is not None:
            arrays["observed_cell_annual_maxima_mm"] = scan.cell_maxima_mm
    _json(metadata)
    folder = _directory(path)
    exposures = arrays["storm_exposure_years"]
    rates = 1 / exposures
    if "storm_selection_weights" in arrays:
        rates = rates * arrays["storm_selection_weights"]
    nominal_storms = (rates / rates.max()) / np.sum(rates / rates.max())
    multiplicities = arrays["storm_multiplicities"]
    eligible_mass = float(np.sum(nominal_storms * multiplicities)) * metadata["eligible_shape_probability"]
    storm_maxima = np.full(len(exposures), -np.inf)
    storm_totals = np.zeros(len(exposures))
    storm_counts = np.zeros(len(exposures), dtype=np.int64)
    minimum, maximum = math.inf, -math.inf
    weighted_parts, dry_parts = [], []
    for start in range(0, metadata["pair_count"], int(pair_chunk_size)):
        count = min(int(pair_chunk_size), metadata["pair_count"] - start)
        rows = np.asarray(sampler.depth_table.copy_rows(start, count), dtype=np.float64).reshape(-1, 5)
        storm = rows[:, 0].astype(np.int32)
        np.maximum.at(storm_maxima, storm, rows[:, 2])
        np.add.at(storm_totals, storm, rows[:, 2])
        storm_counts += np.bincount(storm, minlength=len(exposures))
        minimum = min(minimum, float(rows[:, 2].min()))
        maximum = max(maximum, float(rows[:, 2].max()))
        weighted_parts.append(float(np.sum(rows[:, 2] * rows[:, 4])))
        dry_parts.append(float(np.sum(rows[rows[:, 2] == 0, 4])))
        if include_pairs:
            band_index = np.full(count, -1, dtype=np.int32)
            nominal, proposal = np.zeros(count), np.zeros(count)
            ratio, log_ratio = np.full(count, np.nan), np.full(count, np.nan)
            for band in metadata["bands"]:
                if band["pair_count"] == 0:
                    continue
                selected = ((rows[:, 2] >= band["minimum_catalog_depth"]) & (rows[:, 2] <= band["maximum_catalog_depth"])
                            & (multiplicities[storm] > 0))
                band_index[selected] = band["index"]
                nominal[selected] = rows[selected, 4] * multiplicities[storm[selected]] / eligible_mass
                proposal[selected] = nominal[selected] * band["proposal_probability"] / band["nominal_probability"]
                ratio[selected] = band["nominal_probability"] / band["proposal_probability"]
                log_ratio[selected] = math.log(band["nominal_probability"]) - math.log(band["proposal_probability"])
            values = {"pair_index": np.arange(start, start + count, dtype=np.int32), "storm_index": storm,
                      "placement_index": rows[:, 1].astype(np.int32), "depth": rows[:, 2],
                      "peak_start_hours": rows[:, 3], "base_nominal_probability": rows[:, 4], "band_index": band_index,
                      "nominal_pair_probability": nominal, "proposal_pair_probability": proposal,
                      "event_likelihood_ratio": ratio, "log_event_likelihood_ratio": log_ratio}
            descriptor = _write_arrays(folder, f"pairs-{len(metadata['pair_chunks']):05d}.npz", values)
            descriptor.update(first_pair=start, row_count=count)
            metadata["pair_chunks"].append(descriptor)
    arrays["storm_maximum_transposed_depth"] = storm_maxima
    arrays["storm_mean_transposed_depth"] = storm_totals / storm_counts
    metadata["transposed_depth_summary"] = {
        "measure": "base exposure-weighted storm/uniform placement; includes dry pairs",
        "depth_units": metadata["depth_units"], "critical_duration_hours": metadata["critical_duration_hours"],
        "minimum": minimum, "maximum": maximum, "nominal_mean": math.fsum(weighted_parts),
        "dry_probability": math.fsum(dry_parts)}
    metadata["arrays"] = _write_arrays(folder, "arrays.npz", arrays)
    (folder / "manifest.json").write_bytes(_json(metadata))
    return folder


def _read_arrays(folder: Path, descriptor: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Validate one bounded product file and copy its named arrays without pickle."""
    name = descriptor.get("file")
    if not isinstance(name, str) or not name or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("Array file must be a simple local filename.")
    path = folder / name
    if _digest(path) != descriptor["sha256"]:
        raise ValueError("Array checksum mismatch.")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(descriptor["columns"]):
            raise ValueError("Array columns disagree with the manifest.")
        arrays = {k: archive[k] for k in archive.files}
    for key, array in arrays.items():
        shape = descriptor["columns"][key]
        if list(array.shape) != shape["shape"] or array.dtype.str != shape["dtype"] or array.dtype.hasobject:
            raise ValueError("Array shape or dtype disagrees with the manifest.")
    return arrays


def read_product(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read a checked SST JSON/NPZ product with Python and NumPy only.

    Parameters
    ----------
    path : path-like
        The directory holding ``manifest.json`` and its referenced array product.

    Returns
    -------
    tuple
        The metadata dictionary and the NumPy arrays. Pair chunks stay lazy and are read separately
        with ``iter_pair_chunks``. Unknown versions and weight scopes fail.

    Raises
    ------
    ValueError
        If the contract, the version, the scope, the band coverage, a checksum or a reconstructed
        probability law is invalid.
    """
    folder = Path(path)
    metadata = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if metadata.get("version") not in ("1.0", _VERSION) or metadata.get("contract") not in PRODUCT_CONTRACTS:
        raise ValueError("Unknown SST product contract or version.")
    expected_scope = "annual-maximum" if metadata["contract"] == "stochastics.sst.annual-maxima" else "iid-event"
    if metadata["contract"] == "stochastics.sst.parent-events":
        if metadata.get("weight_scope") not in ("iid-event", "annual-maximum", "fixed-quota-event",
                                                "fixed-quota-annual"):
            raise ValueError("Unsupported SST product weight scope.")
    elif metadata.get("weight_scope") != expected_scope:
        raise ValueError("Unsupported SST product weight scope.")
    rate = metadata.get("arrival_rate")
    if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("The operative arrival rate must be finite and positive.")
    bands = metadata.get("bands", [])
    lower = 0.0
    for band in bands:
        pi, alpha = band["nominal_probability"], band["proposal_probability"]
        if not math.isfinite(pi) or not math.isfinite(alpha) or min(pi, alpha) < 0 or (pi > 0) != (alpha > 0):
            raise ValueError("Band proposal support differs from nominal support.")
        if band["parent_cdf_lower"] != lower or not math.isclose(band["parent_cdf_upper"] - lower, pi, rel_tol=1e-12,
                                                                 abs_tol=1e-15):
            raise ValueError("Parent intervals disagree with actual band masses.")
        lower = band["parent_cdf_upper"]
    if lower != 1 or not math.isclose(math.fsum(b["proposal_probability"] for b in bands), 1, rel_tol=1e-12):
        raise ValueError("Band probabilities do not cover the complete parent.")
    if metadata.get("parent") is not None and metadata["parent"]["arrival_rate"] != rate:
        raise ValueError("Parent and catalog sampling rates differ.")
    arrays = _read_arrays(folder, metadata["arrays"])
    if metadata["contract"] == "stochastics.sst.events":
        _validate_events(arrays, metadata)
    if metadata["contract"] == "stochastics.sst.annual-maxima":
        _validate_annual(arrays, metadata)
    if metadata["contract"] == "stochastics.sst.parent-events":
        from stochastics.sampling.parent_strata import _validate
        _validate(arrays, metadata)
    if metadata["contract"] != "stochastics.sst.preparation":
        from stochastics.validation import validate_parent_support
        support = _read_arrays(folder, metadata["selected_support"]) if "selected_support" in metadata else None
        validate_parent_support(arrays, metadata, support)
    return metadata, arrays


def iter_pair_chunks(path: str | Path) -> Iterator[dict[str, np.ndarray]]:
    """Yield checked pair-table chunks without loading the whole pair catalog.

    Parameters
    ----------
    path : path-like
        A portable SST preparation directory.

    Yields
    ------
    dict
        NumPy pair columns, including the base, nominal and proposal probabilities. Excluded dry or
        zero-multiplicity pairs have band -1 and probability zero.

    Raises
    ------
    ValueError
        If the product is not a preparation, or a chunk is missing, out of order or inconsistent.
    """
    metadata, _ = read_product(path)
    if metadata["contract"] != "stochastics.sst.preparation":
        raise ValueError("Pair tables require a preparation product.")
    expected_start = 0
    for descriptor in metadata["pair_chunks"]:
        if descriptor["first_pair"] != expected_start:
            raise ValueError("Pair chunks are not contiguous.")
        arrays = _read_arrays(Path(path), descriptor)
        count = descriptor["row_count"]
        if (any(a.shape != (count,) for a in arrays.values())
                or not np.array_equal(arrays["pair_index"], np.arange(expected_start, expected_start + count))):
            raise ValueError("Pair chunk rows disagree with the manifest.")
        eligible = arrays["band_index"] >= 0
        for prefix in ("nominal", "proposal"):
            mass = arrays[prefix + "_pair_probability"]
            if not np.all(np.isfinite(mass) & (mass >= 0)) or np.any(mass[~eligible] != 0):
                raise ValueError("Pair probabilities must be finite, nonnegative and zero for excluded pairs.")
        if not np.allclose(arrays["nominal_pair_probability"][eligible],
                           arrays["proposal_pair_probability"][eligible] * arrays["event_likelihood_ratio"][eligible],
                           rtol=1e-12, atol=0):
            raise ValueError("Pair likelihoods disagree with nominal/proposal probabilities.")
        expected_start += count
        yield arrays
    if metadata["pair_chunks"] and expected_start != metadata["pair_count"]:
        raise ValueError("Pair chunks do not cover the complete preparation.")
