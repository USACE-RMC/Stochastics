"""Write depth-duration-frequency tables and fit frequency curves on the pure kernels.

Owns the ``stochastics.frequency.ddf-table`` 1.0 artifact — the
areal-averaged table with its published 90 percent bounds as a Parquet and CSV
twin carrying the dataset vintage and the sampling provenance — and the thin
dictionary adapter over the precipitation-frequency kernels (``fit``,
``record_length``, ``curve``): the method-of-percentiles GEV fit, the Atlas 14
width-matching record length solved from the published 1000-yr
confidence-interval width (with the documented assumed fallback when bounds are
unavailable; not an equivalent record length of a storm catalog), and the
expected (posterior-predictive) curve computed from the curve model's parameter
ensemble and refit into a smooth GEV. Every adapter call is deterministic under
its seed and returns plain dictionaries with the implementation's identity
attached (``package_version`` and ``package_sha256``: the package version and the
digest of the ``stochastics.frequency`` sources).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from stochastics._units import normalize_depth_units
from stochastics._dotnet import format_g17
from stochastics.frequency._provenance import implementation_provenance
from stochastics.frequency.areal import ArealDdfTable
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.enums import DepthBasis, FrequencyUncertaintyMethod, FrequencyVariable, ParameterDrawDesign
from stochastics.frequency.enums import UnitSystem as _UnitSystem
from stochastics.frequency.fit import fit_gev_to_quantiles
from stochastics.frequency.expected import refit_deviation_warning
from stochastics.frequency.record_length import ASSUMED_EQUIVALENT_RECORD_LENGTH, EquivalentRecordLengthOptions
from stochastics.frequency.record_length import solve_equivalent_record_length as _solve_record_length
from stochastics.frequency.views import ensemble_parameters, gev_quantiles
from pynumerics.distributions import GeneralizedExtremeValue

__all__ = [
    "DDF_CONTRACT",
    "DDF_CONTRACT_VERSION",
    "assumed_record_length",
    "expected_curve",
    "fit_gev",
    "read_ddf_table",
    "solve_equivalent_record_length",
    "write_ddf_table",
]

# Stable file-format identifiers (contracts Section 0.1).
DDF_CONTRACT = "stochastics.frequency.ddf-table"
"""Contract identifier embedded in every table artifact."""

DDF_CONTRACT_VERSION = "1.0"
"""Contract version this module writes; its readers accept major version 1."""

# Stable file-format identifier (contracts Section 0.1).
_METADATA_KEY = "stochastics"
"""Parquet schema-metadata key carrying the artifact metadata JSON."""


def write_ddf_table(stem: str | os.PathLike[str], table: ArealDdfTable, *,
                    boundary_source: str,
                    extra_metadata: Mapping[str, Any] | None = None) -> tuple[Path, Path]:
    """Write an areal table as the versioned Parquet and CSV twin artifact.

    Parameters
    ----------
    stem : str or os.PathLike
        The artifact stem; ``<stem>.ddf.parquet`` and ``<stem>.ddf.csv`` are
        written atomically beside each other.
    table : ArealDdfTable
        The areal-averaged table with bounds and sampling provenance.
    boundary_source : str
        The watershed-boundary provenance recorded in the metadata (for
        example the staged GeoJSON's repository path).
    extra_metadata : Mapping, optional
        Additional scalar metadata keys recorded verbatim (within major 1):
        single-line strings, integers, or floats. A float without a finite
        value (NaN or an infinity) has no decimal form, so its entry is
        omitted.

    Returns
    -------
    tuple of Path
        The Parquet path and the CSV twin path.

    Raises
    ------
    ValueError
        When the table's cell size is not positive and finite, the table holds
        no rows, or a metadata key or value is not a single-line string, an
        integer, or a float.

    Examples
    --------
    >>> from stochastics.frequency import curves
    >>> curves.write_ddf_table("out/blakely", table, boundary_source="gis/watershed-boundary.geojson")  # doctest: +SKIP
    (WindowsPath('out/blakely.ddf.parquet'), WindowsPath('out/blakely.ddf.csv'))
    """
    import pyarrow as pa

    if not (math.isfinite(table.cell_size_degrees) and table.cell_size_degrees > 0.0):
        raise ValueError(f"cell_size_degrees must be positive and finite, not {table.cell_size_degrees!r}")
    durations = np.repeat(np.asarray(table.durations_hours, dtype=np.float64),
                          len(table.aeps))
    aeps = np.tile(np.asarray(table.aeps, dtype=np.float64), len(table.durations_hours))
    arrow = pa.table({
        "duration_hours": pa.array(durations, type=pa.float64()),
        "aep": pa.array(aeps, type=pa.float64()),
        "mean": pa.array(np.asarray(table.mean, dtype=np.float64).reshape(-1), type=pa.float64()),
        "lower": pa.array(np.asarray(table.lower, dtype=np.float64).reshape(-1), type=pa.float64()),
        "upper": pa.array(np.asarray(table.upper, dtype=np.float64).reshape(-1), type=pa.float64()),
    })
    metadata: dict[str, Any] = {
        "contract": DDF_CONTRACT,
        "version": DDF_CONTRACT_VERSION,
        "units": table.units,
        "series": table.series,
        "cell_size_degrees": float(table.cell_size_degrees),
        "cell_count": len(table.weights),
        "weight_fingerprint": table.weight_fingerprint,
        "boundary_source": boundary_source,
    }
    for key, value in sorted(table.dataset.items()):
        metadata[f"dataset_{key}"] = value
    if extra_metadata:
        for key, value in sorted(extra_metadata.items()):
            metadata[key] = value
    return _write_twin(stem, "ddf", arrow, metadata)


def _write_twin(stem: str | os.PathLike[str], suffix: str, table: Any,
                metadata: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write a Parquet and CSV twin atomically (the shared results recipe)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from stochastics.gridded._files import replace_with_retry, reserved_partial

    document: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or "\r" in key or "\n" in key:
            raise ValueError(f"metadata keys must be single-line strings; got {key!r}")
        if isinstance(value, float):
            if not math.isfinite(value):
                # No decimal string round-trips NaN or an infinity (contracts Section 0), so an
                # optional entry without a finite value is omitted, as Section 12.3 omits an
                # optional entry that does not apply.
                continue
            document[key] = repr(value)
        elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            document[key] = int(value)
        elif isinstance(value, str) and "\r" not in value and "\n" not in value:
            document[key] = value
        else:
            raise ValueError(f"metadata {key} must be a single-line string, an integer, or a float; got {value!r}")

    checked = table.replace_schema_metadata(None).combine_chunks()
    if checked.num_rows == 0:
        raise ValueError("a table artifact needs at least one row")
    base = Path(stem)
    parquet_path = base.with_name(base.name + f".{suffix}.parquet")
    csv_path = base.with_name(base.name + f".{suffix}.csv")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    annotated = checked.replace_schema_metadata(
        {_METADATA_KEY: json.dumps(document, sort_keys=True, ensure_ascii=False)})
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
            for key in sorted(document):
                handle.write(f"# {key}: {document[key]}\n")
            handle.write(",".join(names) + "\n")
            rows = []
            for is_float, values in zip(floating, columns):
                rows.append([repr(v) if is_float else str(v) for v in values.tolist()])
            handle.write("".join(",".join(row) + "\n" for row in zip(*rows)))
            handle.flush()
            os.fsync(handle.fileno())
        replace_with_retry(temporary, csv_path)
    return parquet_path, csv_path


def read_ddf_table(parquet_path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read a table artifact back as columns and metadata.

    Parameters
    ----------
    parquet_path : str or os.PathLike
        The ``<stem>.ddf.parquet`` artifact.

    Returns
    -------
    tuple
        The column arrays keyed by name, and the metadata document.

    Raises
    ------
    ValueError
        When the artifact's contract identifier or major version disagrees.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(str(parquet_path))
    raw = (table.schema.metadata or {}).get(_METADATA_KEY.encode("utf-8"))
    if raw is None:
        raise ValueError(f"{parquet_path} carries no {_METADATA_KEY} metadata")
    metadata = json.loads(raw.decode("utf-8"))
    if metadata.get("contract") != DDF_CONTRACT:
        raise ValueError(f"{parquet_path} has contract {metadata.get('contract')!r}; expected {DDF_CONTRACT}")
    version = str(metadata.get("version", ""))
    if version.split(".")[0] != DDF_CONTRACT_VERSION.split(".")[0]:
        raise ValueError(f"{parquet_path} has version {version!r}; this reader implements major version 1.")
    columns = {name: table.column(name).to_numpy(zero_copy_only=False) for name in table.schema.names}
    return columns, metadata


def fit_gev(aeps: Any, depths: Any, *, units: str | None = None) -> dict[str, Any]:
    """Fit a GEV to (AEP, depth) pairs by the method of percentiles (``fit_gev_to_quantiles``).

    Parameters
    ----------
    aeps : array_like
        Annual exceedance probabilities, strictly monotone in (0, 1).
    depths : array_like
        Depths at those AEPs, strictly increasing with rarity.
    units : str, optional
        The depths' units (``"english"``/``"in"`` or ``"metric"``/``"mm"``,
        for example a table's ``units``); carried in the result so the
        simulation seam converts to the basin's units instead of guessing.

    Returns
    -------
    dict
        The fitted Hosking parameters (``xi``, ``alpha``, ``kappa``), the
        quantile-space ``rmse``, ``point_count``, ``kappa_at_bound``, the
        covered ``minimum_aep`` and ``maximum_aep``, the depth ``units``
        (``"in"``, ``"mm"``, or None), and the implementation's identity
        (``package_version``, ``package_sha256``).

    Raises
    ------
    ValueError
        If ``units`` is not a recognized depth-unit label, or the pairs are refused by
        ``fit_gev_to_quantiles`` (too few, out of range, or not monotone).

    Examples
    --------
    >>> from stochastics.frequency import curves
    >>> fit = curves.fit_gev([0.5, 0.1, 0.01, 0.001], [4.4, 6.5, 12.3, 17.5])
    >>> sorted(fit)[:3]
    ['alpha', 'package_sha256', 'package_version']
    """
    canonical_units = normalize_depth_units(units)
    result = fit_gev_to_quantiles(aeps, depths)
    return {
        "xi": float(result.xi), "alpha": float(result.alpha), "kappa": float(result.kappa),
        "units": canonical_units,
        "rmse": float(result.root_mean_square_error), "point_count": int(result.point_count),
        "kappa_at_bound": bool(result.kappa_at_bound),
        "minimum_aep": float(result.minimum_aep), "maximum_aep": float(result.maximum_aep),
        **implementation_provenance(),
    }


def solve_equivalent_record_length(fitted: Mapping[str, float], aeps: Any, lower: Any,
                                   upper: Any, *, anchor_aep: float = 0.001,
                                   realizations: int = 10000, seed: int = 12345,
                                   minimum_record_length: float = 10.0,
                                   maximum_record_length: float = 5000.0,
                                   solver_tolerance: float = 1e-6, method: str | None = None,
                                   draw_design: str | None = None) -> dict[str, Any]:
    """Solve the Atlas 14 width-matching record length from published bound widths.

    The adapter over ``record_length.solve_equivalent_record_length``: the record length of a
    published precipitation-frequency curve, solved from its confidence bounds; it is not the
    equivalent record length of a storm catalog, which the package never computes.

    Parameters
    ----------
    fitted : Mapping
        The fitted parameters (``xi``, ``alpha``, ``kappa``), typically a
        ``fit_gev`` result.
    aeps : array_like
        The published bound-row AEPs; one row must equal the anchor.
    lower : array_like
        The published lower (5th percentile) bound depths per row.
    upper : array_like
        The published upper (95th percentile) bound depths per row.
    anchor_aep : float, optional
        The anchor AEP whose width is matched (default 0.001, the 1000-yr row).
    realizations : int, optional
        Monte Carlo parameter sets per width evaluation (default 10,000).
    seed : int, optional
        The strictly positive pseudo-random seed (default 12345).
    minimum_record_length : float, optional
        The record-length policy floor in years (default 10).
    maximum_record_length : float, optional
        The record-length policy cap in years (default 5,000).
    solver_tolerance : float, optional
        The relative solver tolerance on the log record length.
    method : str, optional
        The sampler's method by its member name, ``"AsymptoticNormal"`` or
        ``"LinkedAsymptoticNormal"``; None takes the curve model's default (a new
        ``FrequencyCurve``'s ``method``, ``LinkedAsymptoticNormal``).
    draw_design : str, optional
        ``"SimpleRandom"`` or ``"LatinHypercube"``; None takes the curve model's default
        (``LatinHypercube``).

    Returns
    -------
    dict
        The solved ``record_length`` (``assumed`` False) with the target and
        achieved widths, invalid-draw accounting, clamp flags, solve passes,
        per-AEP ``diagnostics`` rows, ``warnings``, and the implementation's identity.

    Raises
    ------
    ValueError
        When ``method`` or ``draw_design`` names no supported member, or the solve refuses its
        options or bounds.
    RuntimeError
        When the asymptotic covariance cannot be formed for the fitted shape, or more than half
        of the draws are invalid at the minimum record length.
    """
    if method is None or draw_design is None:
        # The solve takes the curve model's sampler, so an estimate at the solved length
        # stores an ensemble that reproduces the solved width.
        defaults = FrequencyCurve()
        method = defaults.method.value if method is None else method
        draw_design = defaults.draw_design.value if draw_design is None else draw_design
    options = EquivalentRecordLengthOptions(
        anchor_aep=float(anchor_aep), realizations=int(realizations), seed=int(seed),
        minimum_record_length=float(minimum_record_length), maximum_record_length=float(maximum_record_length),
        solver_tolerance=float(solver_tolerance),
        method=_enum_member(FrequencyUncertaintyMethod, method, "method", ("AsymptoticNormal", "LinkedAsymptoticNormal")),
        draw_design=_enum_member(ParameterDrawDesign, draw_design, "draw_design", ("SimpleRandom", "LatinHypercube")))
    result = _solve_record_length(_gev(fitted), aeps, lower, upper, options)
    return {
        "record_length": float(result.record_length), "assumed": False,
        "target_width": float(result.target_width), "achieved_width": float(result.achieved_width),
        "anchor_aep": float(result.anchor_aep), "realizations": int(result.realizations),
        "seed": int(result.seed), "invalid_draw_count": int(result.invalid_draw_count),
        "invalid_draw_fraction": float(result.invalid_draw_fraction),
        "clamped_at_minimum": bool(result.clamped_at_minimum),
        "clamped_at_maximum": bool(result.clamped_at_maximum),
        "solve_passes": int(result.solve_passes),
        "diagnostics": [{"aep": float(row.aep), "published_width": float(row.published_width),
                         "implied_width": float(row.implied_width)}
                        for row in result.width_diagnostics],
        "warnings": [str(warning) for warning in result.warnings],
        **implementation_provenance(),
    }


def assumed_record_length() -> dict[str, Any]:
    """Return the documented assumed record length for bounds-free curves.

    Returns
    -------
    dict
        The assumed ``record_length`` (``ASSUMED_EQUIVALENT_RECORD_LENGTH``, 150 years) with
        ``assumed`` True, so reports distinguish it from a solved length, and the
        implementation's identity.

    Examples
    --------
    >>> from stochastics.frequency import curves
    >>> curves.assumed_record_length()["record_length"]
    150.0
    """
    return {"record_length": float(ASSUMED_EQUIVALENT_RECORD_LENGTH), "assumed": True, **implementation_provenance()}


def expected_curve(fitted: Mapping[str, float], record_length: float, *,
                   realizations: int = 10000, seed: int = 12345,
                   output_aeps: Any | None = None,
                   allow_extrapolation_beyond_fit: bool = False,
                   fitted_minimum_aep: float | None = None,
                   fitted_maximum_aep: float | None = None) -> dict[str, Any]:
    """Compute the expected (posterior-predictive) curve and its smooth refit.

    The result is the simulation input: pass it to the screening or rainfall
    facades, which use its tabulated distribution (exact at every ladder node)
    and convert its depth units to the basin's. The refit is a smooth
    parametric summary for reporting.

    The ensemble is the curve model's: a ``FrequencyCurve`` estimated with a new
    curve's default sampler (linked asymptotic normal, Latin hypercube draws), so
    the screening pipeline and an Atlas 14 curve built from the same inputs give
    the same expected curve. (``expected.expected_curve``, the
    ``PrecipitationFrequency.ExpectedCurve`` counterpart, draws plain simple-random sets
    instead.)

    Parameters
    ----------
    fitted : Mapping
        The fitted parameters (``xi``, ``alpha``, ``kappa``), optionally with
        the depth ``units`` a ``fit_gev`` result carries.
    record_length : float
        The equivalent record length in years (solved or assumed), within
        [10, 10,000].
    realizations : int, optional
        Parameter sets in the ensemble (default 10,000), within [100, 1,000,000].
    seed : int, optional
        The strictly positive pseudo-random seed (default 12345).
    output_aeps : array_like, optional
        The output AEP ladder, at least three distinct values within
        [1E-9, 0.999] in any order (results follow the caller's order); None uses the
        curve model's default (0.99 to 1e-8).
    allow_extrapolation_beyond_fit : bool, optional
        Opt in to GEV extrapolation beyond the fitted table's covered range
        (warnings name the onsets); False refuses with an error.
    fitted_minimum_aep : float, optional
        The rarest AEP the fitted table covered (enables the extrapolation
        gate; supply both ends or neither). A fit's ``minimum_aep`` and
        ``maximum_aep`` supply both ends; None skips the gate, and the
        result then warns that its ladder is unchecked.
    fitted_maximum_aep : float, optional
        The most frequent AEP the fitted table covered.

    Returns
    -------
    dict
        The ``output_aeps`` and ensemble-``mean_depths``, the depth ``units``
        carried from ``fitted``, the smooth ``refit`` parameters,
        ``failed_realizations``, the refit-window deviation diagnostic,
        ``warnings``, and the implementation's identity.

    Raises
    ------
    ValueError
        When the output ladder extends beyond the fitted range without
        ``allow_extrapolation_beyond_fit``, only one fitted-range end is given,
        the ends are invalid, or the output AEPs repeat.
    RuntimeError
        From the curve's estimate, when the record length, the realizations or
        the output AEPs lie outside the model's domain, when every sampled set
        is invalid, or when the parameter covariance cannot be formed (for
        example κ ≥ 1/2).
    """
    ladder = ([float(a) for a in FrequencyCurve.default_probability_ordinates()] if output_aeps is None
              else [float(a) for a in output_aeps])
    warnings = _extrapolation_warnings(ladder, fitted_minimum_aep, fitted_maximum_aep,
                                       bool(allow_extrapolation_beyond_fit), format_g17)
    order = sorted(range(len(ladder)), key=lambda i: ladder[i], reverse=True)
    descending = [ladder[i] for i in order]
    if any(not later < earlier for earlier, later in zip(descending, descending[1:])):
        raise ValueError("Output AEPs must be distinct.")

    units = normalize_depth_units(fitted.get("units"))
    defaults = FrequencyCurve()
    # The estimate reads neither the unit system nor the duration; both only label the curve.
    curve = FrequencyCurve.from_distribution(_gev(fitted), FrequencyVariable.PRECIPITATION_DEPTH,
                                             _UnitSystem.METRIC if units == "mm" else _UnitSystem.US_CUSTOMARY, 24.0,
                                             DepthBasis.POINT)
    curve.is_uncertain = True
    curve.method = defaults.method
    curve.draw_design = defaults.draw_design
    curve.effective_record_length = float(record_length)
    curve.realizations = int(realizations)
    curve.prng_seed = int(seed)
    curve.probability_ordinates = descending
    curve.estimate()

    mean_descending = curve.results.mean_curve
    mean_depths = [0.0] * len(ladder)
    for k, i in enumerate(order):
        mean_depths[i] = float(mean_descending[k])
    warnings += [str(warning) for warning in curve.estimation_warnings]
    parameters = ensemble_parameters(curve)
    low, high = gev_quantiles(parameters, 0.999).min(), gev_quantiles(parameters, 1e-9).max()
    if low > 0.0 and math.log10(high / low) > 12.0:
        warnings.append("Warning: The ensemble quantile range spans more than 12 decades; "
                        "the internal mean-curve grid resolution is thin across it.")

    window = [(a, d) for a, d in zip(ladder, mean_depths) if 1e-7 <= a <= 0.5]
    if len(window) < 3:
        window = list(zip(ladder, mean_depths))
    refit = fit_gev_to_quantiles([a for a, _ in window], [d for _, d in window], relative=True)
    deviation = max(abs(float(refit.distribution.inverse_cdf(1.0 - a)) - d) / abs(d) for a, d in window)
    deviation_warning = refit_deviation_warning(deviation)
    if deviation_warning is not None:
        warnings.append(deviation_warning)
    stored = curve.stored_ensemble
    return {
        "output_aeps": ladder, "mean_depths": mean_depths, "units": units,
        "refit": {"xi": float(refit.xi), "alpha": float(refit.alpha), "kappa": float(refit.kappa)},
        "failed_realizations": int(curve.results.parameter_sets.shape[0]) - (0 if stored is None else stored.size),
        "maximum_refit_relative_deviation": deviation,
        "warnings": warnings,
        **implementation_provenance(),
    }


def _gev(fitted: Mapping[str, float]) -> GeneralizedExtremeValue:
    """Build a GEV from fitted Hosking parameters."""
    return GeneralizedExtremeValue(float(fitted["xi"]), float(fitted["alpha"]), float(fitted["kappa"]))


def _extrapolation_warnings(ladder: list[float], fitted_minimum_aep: float | None,
                            fitted_maximum_aep: float | None, allow: bool, format_double: Any) -> list[str]:
    """Apply the kernel's extrapolation gate to an output ladder, with the kernel's words.

    Parameters
    ----------
    ladder : list of float
        The output AEPs, in the caller's order.
    fitted_minimum_aep : float or None
        The fitted table's rarest AEP, or None with ``fitted_maximum_aep`` to skip the gate.
    fitted_maximum_aep : float or None
        The fitted table's most frequent AEP.
    allow : bool
        Accept extrapolation beyond the fitted range, with warnings naming the onsets.
    format_double : callable
        The number formatter (``SerializationUtilities.FormatDouble``: .NET's G17 text).

    Returns
    -------
    list of str
        The gate's warnings.

    Raises
    ------
    ValueError
        When only one end is supplied, an end lies outside (0, 1), the ends are out of
        order, or the ladder extends beyond the range without ``allow``.
    """
    rare, frequent = min(ladder), max(ladder)
    if (fitted_minimum_aep is None) != (fitted_maximum_aep is None):
        raise ValueError("Supply both fitted-range ends or neither.")
    if fitted_minimum_aep is None:
        return ["Warning: No fitted AEP range was supplied, so the output ladder (AEP " + format_g17(rare)
                + " to " + format_g17(frequent) + ") is not checked for extrapolation beyond the fitted table; "
                "supply fittedMinimumAep and fittedMaximumAep to check it."]
    if not (0.0 < fitted_minimum_aep < 1.0 and 0.0 < fitted_maximum_aep < 1.0):
        raise ValueError("fitted_minimum_aep and fitted_maximum_aep must lie strictly inside (0, 1).")
    if fitted_minimum_aep >= fitted_maximum_aep:
        raise ValueError("The fitted minimum AEP must be smaller than the fitted maximum AEP.")
    beyond_rare, beyond_frequent = rare < fitted_minimum_aep, frequent > fitted_maximum_aep
    if (beyond_rare or beyond_frequent) and not allow:
        raise ValueError("The output ladder extends beyond the fitted AEP range [" + format_g17(fitted_minimum_aep)
                         + ", " + format_g17(fitted_maximum_aep) + "]; set allowExtrapolationBeyondFit to "
                         "accept GEV extrapolation beyond those onsets.")
    warnings = []
    if beyond_rare:
        warnings.append("Warning: The output ladder extrapolates beyond the fitted rare end; GEV extrapolation "
                        "begins at AEP " + format_g17(fitted_minimum_aep) + ".")
    if beyond_frequent:
        warnings.append("Warning: The output ladder extrapolates beyond the fitted frequent end; GEV extrapolation "
                        "begins at AEP " + format_g17(fitted_maximum_aep) + ".")
    return warnings


def _enum_member(enum_type: Any, name: str, parameter: str, allowed: tuple[str, ...]) -> Any:
    """Return an enum member by its member name, refusing names outside the allowed set."""
    if name not in allowed:
        raise ValueError(f"{parameter} must be one of {', '.join(allowed)}, not {name!r}")
    return enum_type(name)
