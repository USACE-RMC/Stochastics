"""Construct supplied precipitation hazards through the shared Numerics-backed frequency library.

Certain tables retain their source support; explicitly supplied magnitude distributions use
co-monotonic uncertain-table semantics. Parametric inputs are explicit distributions,
with optional uncertainty from the existing frequency sampler or an imported parameter ensemble.
No distribution is fitted to a table and no uncertainty is inferred from deterministic values.
"""

from __future__ import annotations

import math
import hashlib
import json
from numbers import Real
from typing import Any

import numpy as np

from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.expected import default_output_aeps
from stochastics.frequency.tabular import (EmpiricalDistribution, TabularFrequencyCurve,
                                          UncertainPairedData, create_tabulated_curve)
from stochastics.frequency.enums import ExtrapolationSides
from pynumerics.distributions import create_distribution, FAMILIES
from stochastics.frequency.ensemble import ParameterEnsemble

__all__ = ["SuppliedFrequencyValidationError", "supplied_frequency_catalog",
           "build_supplied_frequency", "preview_supplied_frequency"]

_FAMILIES = {
    "GeneralizedExtremeValue": ("Generalized extreme value", (("Xi", "Location"), ("Alpha", "Scale"),
                                                              ("Kappa", "Hosking shape"))),
    "GeneralizedPareto": ("Generalized Pareto", (("Xi", "Location (threshold)"), ("Alpha", "Scale"),
                                                 ("Kappa", "Hosking shape"))),
    "Gumbel": ("Gumbel", (("Xi", "Location"), ("Alpha", "Scale"))),
    "Normal": ("Normal", (("Mu", "Mean"), ("Sigma", "Standard deviation"))),
    "LogNormal": ("Lognormal (base 10)", (("Mu", "Mean of log10 depth"), ("Sigma", "Standard deviation of log10 depth"))),
    "LnNormal": ("Lognormal (real-space moments)", (("Mean", "Mean depth"),
                                                     ("StandardDeviation", "Standard deviation of depth"))),
    "PearsonTypeIII": ("Pearson type III", (("Mu", "Mean"), ("Sigma", "Standard deviation"), ("Gamma", "Skewness"))),
    "LogPearsonTypeIII": ("Log-Pearson type III (base 10)",
                          (("Mu", "Mean of log10 depth"), ("Sigma", "Standard deviation of log10 depth"),
                           ("Gamma", "Skewness of log10 depth"))),
    "KappaFour": ("Four-parameter kappa", (("Xi", "Location"), ("Alpha", "Scale"), ("Kappa", "Hosking shape"),
                                           ("Hondo", "Second shape"))),
}
"""The supplied families: label and the (Numerics parameter name, label) pairs, static so the catalog needs no runtime."""

_METHODS = ("LinkedAsymptoticNormal", "AsymptoticNormal")
_DESIGNS = ("LatinHypercube", "SimpleRandom")
_REQUIRED_FREQUENT_AEP = 0.9
_REQUIRED_RARE_AEP = 1e-8


class SuppliedFrequencyValidationError(ValueError):
    """A supplied-definition validation failure with a machine-readable field address.

    Parameters
    ----------
    field : str
        The offending field, using source-style brackets or dotted indices. Source definition
        fields receive a ``definition.`` prefix; duration, units and basis remain top-level.
    message : str
        The diagnostic without the field prefix.

    Attributes
    ----------
    field : str
        Dotted field address, for example ``definition.rows.1.depth``.
    message : str
        The diagnostic for display.
    """

    def __init__(self, field: str, message: str) -> None:
        self.field = field.replace("[", ".").replace("]", "")
        if self.field.split(".")[0] not in (
                "definition", "duration_hours", "unit_system", "basis", "name", "description", "curve"):
            self.field = "definition." + self.field
        self.message = message
        super().__init__(f"{field}: {message}")


def supplied_frequency_catalog() -> dict:
    """Return static capabilities of the supplied-precipitation facade without starting .NET.

    Returns
    -------
    dict
        Ordered family and parameter descriptors, supported estimated-uncertainty methods
        and draw designs, deterministic table settings, and the required screening coverage.
        LogNormal and LogPearsonTypeIII use base-10 log parameters; LnNormal uses real-space
        moments. Estimated asymptotic uncertainty is exposed for GEV only; each listed
        family also accepts a certain definition or an imported parameter ensemble.
    """
    families = []
    for family, (label, parameters) in _FAMILIES.items():
        families.append({
            "name": family, "label": label,
            "parameters": [
                {"name": name, "label": parameter_label, "description": parameter_label}
                for name, parameter_label in parameters
            ],
            "uncertainty_methods": [
                {"name": method, "label": "Linked asymptotic normal" if method.startswith("Linked")
                 else "Asymptotic normal", "draw_designs": list(_DESIGNS),
                 "estimation_methods": ["MaximumLikelihood"]}
                for method in _METHODS
            ] if family == "GeneralizedExtremeValue" else [],
            "supports_imported_ensemble": True,
        })
    return {"families": families,
            "tabular": {"uncertainty_modes": ["none", "magnitude"], "value_transform": "None",
                        "probability_transform": "NormalZ", "extrapolation": "None",
                        "magnitude_families": ["Uniform", "LogNormal"],
                        "extension_modes": ["normal_z"], "uncertain_extension": False},
            "required_coverage": {"frequent_aep": _REQUIRED_FREQUENT_AEP, "rare_aep": _REQUIRED_RARE_AEP}}


def _object(value: Any, field: str) -> dict:
    """Return ``value`` when it is a JSON object, else refuse it under ``field``."""
    if not isinstance(value, dict):
        raise SuppliedFrequencyValidationError(field, "expected an object.")
    return value


def _supported_fields(value: dict, allowed: set[str], field: str) -> None:
    """Refuse any key of ``value`` outside ``allowed``, naming it under ``field``."""
    for key in value:
        if key not in allowed:
            raise SuppliedFrequencyValidationError(f"{field}.{key}", "unsupported field.")


def _number(value: Any, field: str) -> float:
    """Return ``value`` as a finite ``float``, refusing booleans, text and nonfinite numbers."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise SuppliedFrequencyValidationError(field, "expected a finite number, not a boolean or text.")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise SuppliedFrequencyValidationError(field, "expected a finite number.") from error
    if not math.isfinite(number):
        raise SuppliedFrequencyValidationError(field, "expected a finite number.")
    return number


def _integer(value: Any, field: str, minimum: int, maximum: int) -> int:
    """Return ``value`` as an ``int`` in ``[minimum, maximum]``, refusing floats and booleans."""
    number = _number(value, field)
    if not isinstance(value, (int, np.integer)) or not minimum <= number <= maximum:
        raise SuppliedFrequencyValidationError(field, f"expected an integer in [{minimum}, {maximum}].")
    return int(value)


def _numbers(value: Any, field: str, count: int | None = None) -> list[float]:
    """Return a JSON array of finite numbers, of exactly ``count`` values when ``count`` is given."""
    if not isinstance(value, (list, tuple)) or (count is not None and len(value) != count):
        suffix = "" if count is None else f" with {count} values"
        raise SuppliedFrequencyValidationError(field, f"expected an array{suffix}.")
    return [_number(number, f"{field}[{index}]") for index, number in enumerate(value)]


def _parameters(family: str, values: Any, field: str) -> tuple[Any, list[float]]:
    """Return the distribution of ``family`` at ``values`` and the checked parameter list."""
    parameters = _numbers(values, field, len(FAMILIES[family].parameter_names))
    try:
        parent = create_distribution(family, parameters)
        if not parent.parameters_valid:
            raise ValueError("the distribution parameters are invalid")
    except (ValueError, RuntimeError) as error:
        raise SuppliedFrequencyValidationError(field, str(error)) from error
    return parent, parameters


def _table(rows: Any) -> EmpiricalDistribution:
    """Return the tabulated curve of AEP/depth rows (AEPs strictly decreasing, depths strictly increasing)."""
    if not isinstance(rows, (list, tuple)) or len(rows) < 2:
        raise SuppliedFrequencyValidationError("rows", "provide at least two AEP/depth pairs.")
    aeps, depths = [], []
    for index, raw in enumerate(rows):
        row = _object(raw, f"rows[{index}]")
        _supported_fields(row, {"aep", "depth"}, f"rows[{index}]")
        aep = _number(row.get("aep"), f"rows[{index}].aep")
        depth = _number(row.get("depth"), f"rows[{index}].depth")
        if not 0.0 < aep < 1.0 or (aeps and aep >= aeps[-1]):
            raise SuppliedFrequencyValidationError(f"rows[{index}].aep",
                                                   "AEPs must lie in (0, 1) and strictly decrease.")
        if depth < 0.0 or (depths and depth <= depths[-1]):
            raise SuppliedFrequencyValidationError(f"rows[{index}].depth",
                                                   "depths must be nonnegative and strictly increase.")
        # Numerics stores non-exceedance probabilities, so values lost at that boundary are not support.
        if not 0.0 < 1.0 - aep < 1.0 or (aeps and 1.0 - aep <= 1.0 - aeps[-1]):
            raise SuppliedFrequencyValidationError(f"rows[{index}].aep",
                                                   "distinct interior non-exceedance nodes cannot be represented.")
        aeps.append(aep)
        depths.append(depth)
    return create_tabulated_curve(aeps, depths)


def _estimate(curve: FrequencyCurve, uncertainty: dict) -> None:
    """Refuse an estimated-uncertainty block whose family, method or draw design is not supported."""
    if curve.parent_distribution.type_name != "GeneralizedExtremeValue" or uncertainty.get("method") not in _METHODS:
        raise SuppliedFrequencyValidationError("uncertainty.method",
                                               "use a catalog-supported method for this family.")
    if uncertainty.get("draw_design") not in _DESIGNS:
        raise SuppliedFrequencyValidationError("uncertainty.draw_design", "use a catalog-supported draw design.")
    if uncertainty.get("estimation_method") != "MaximumLikelihood":
        raise SuppliedFrequencyValidationError("uncertainty.estimation_method",
                                               "asymptotic covariance requires MaximumLikelihood.")
    length = _number(uncertainty.get("effective_record_length"), "uncertainty.effective_record_length")
    if not FrequencyCurve.MINIMUM_RECORD_LENGTH <= length <= FrequencyCurve.MAXIMUM_RECORD_LENGTH:
        raise SuppliedFrequencyValidationError("uncertainty.effective_record_length",
                                               "expected a value in [10, 10000] years.")
    width = _number(uncertainty.get("confidence_interval_width"), "uncertainty.confidence_interval_width")
    if not 0.0 < width < 1.0:
        raise SuppliedFrequencyValidationError("uncertainty.confidence_interval_width",
                                               "expected a value strictly inside (0, 1).")
    count = _integer(uncertainty.get("realizations"), "uncertainty.realizations",
                     FrequencyCurve.MINIMUM_REALIZATIONS, FrequencyCurve.MAXIMUM_REALIZATIONS)
    seed = _integer(uncertainty.get("seed"), "uncertainty.seed", 1, 2147483647)
    curve.is_uncertain = True
    curve.method = uncertainty["method"]
    curve.draw_design = uncertainty["draw_design"]
    curve.estimation_method = uncertainty["estimation_method"]
    curve.effective_record_length = length
    curve.realizations = count
    curve.prng_seed = seed
    curve.confidence_interval_width = width
    try:
        curve.estimate()
    except (ValueError, RuntimeError) as error:
        raise SuppliedFrequencyValidationError("uncertainty", str(error)) from error


def _magnitude_table(rows: Any, uncertainty: dict, **descriptors: Any) -> TabularFrequencyCurve:
    """Validate a coherent positive magnitude family, then delegate quantiles to Numerics.

    Ordered Uniform endpoints guarantee ordered quantiles for every common percentile.
    Shared lognormal standard deviation and ordered log means guarantee the same property.
    Other distributions and crossing envelopes are refused, never repaired.
    """
    width = _number(uncertainty.get("confidence_interval_width"), "uncertainty.confidence_interval_width")
    if not 0 < width < 1:
        raise SuppliedFrequencyValidationError("uncertainty.confidence_interval_width", "expected a value in (0, 1).")
    if not isinstance(rows, (list, tuple)) or len(rows) < 2:
        raise SuppliedFrequencyValidationError("rows", "provide at least two uncertain magnitude nodes.")
    aeps, distributions, parameters = [], [], []
    family = None
    for index, raw in enumerate(rows):
        field = f"rows[{index}]"
        row = _object(raw, field)
        _supported_fields(row, {"aep", "distribution"}, field)
        aep = _number(row.get("aep"), field + ".aep")
        if not 0 < aep < 1 or (aeps and aep >= aeps[-1]) or not 0 < 1-aep < 1 or (aeps and 1-aep <= 1-aeps[-1]):
            raise SuppliedFrequencyValidationError(field + ".aep", "provide strictly decreasing representable AEPs in (0, 1).")
        record = _object(row.get("distribution"), field + ".distribution")
        _supported_fields(record, {"family", "parameters"}, field + ".distribution")
        current = record.get("family")
        if current not in ("Uniform", "LogNormal") or (family is not None and current != family):
            raise SuppliedFrequencyValidationError(field + ".distribution.family", "use one supported magnitude family throughout: Uniform or LogNormal.")
        values = _numbers(record.get("parameters"), field + ".distribution.parameters", 2)
        if current == "Uniform":
            valid = 0 <= values[0] < values[1] and (not parameters or all(a > b for a, b in zip(values, parameters[-1])))
        else:
            valid = values[1] > 0 and (not parameters or (values[0] > parameters[-1][0] and values[1] == parameters[-1][1]))
        if not valid:
            raise SuppliedFrequencyValidationError(field + ".distribution.parameters",
                "Uniform bounds must be nonnegative, ordered and strictly increase with rarity; LogNormal means must strictly increase with a shared positive log10 standard deviation.")
        distributions.append(create_distribution(current, values))
        aeps.append(aep)
        parameters.append(values)
        family = current
    result = TabularFrequencyCurve(UncertainPairedData([1-a for a in aeps], distributions), **descriptors)
    result.source_aeps = aeps
    result.confidence_interval_width = width
    return result


def _extend_table(parent: EmpiricalDistribution, extension: Any) -> EmpiricalDistribution:
    """Materialize only the explicit boundary nodes through the owner's NormalZ extrapolator."""
    extension = _object(extension, "extension")
    _supported_fields(extension, {"mode", "frequent_aep", "rare_aep"}, "extension")
    if extension.get("mode") != "normal_z":
        raise SuppliedFrequencyValidationError("extension.mode", "only explicit normal_z extension is supported for certain tables.")
    frequent = _number(extension.get("frequent_aep"), "extension.frequent_aep")
    rare = _number(extension.get("rare_aep"), "extension.rare_aep")
    source = parent.source_aeps.tolist()
    if not 0 < rare <= source[-1] < source[0] <= frequent < 1 or not 0 < 1-rare < 1:
        raise SuppliedFrequencyValidationError("extension", "bounds must be representable interior AEPs containing the supplied support.")
    parent.extrapolation = ExtrapolationSides.BOTH
    aeps, depths = source[:], parent.x_values.tolist()
    for aep in (frequent, rare):
        if aep not in aeps:
            value = float(parent.inverse_cdf(1-aep))
            if not math.isfinite(value) or value < 0:
                raise SuppliedFrequencyValidationError("extension", "the owner extrapolator produces negative or nonfinite precipitation at the requested bound.")
            aeps.append(aep)
            depths.append(value)
    return create_tabulated_curve(aeps, depths)


def _import(curve: FrequencyCurve, uncertainty: dict) -> None:
    """Check an imported parameter-ensemble block and attach it, with its seed and interval width, to the curve."""
    rows = uncertainty.get("parameter_sets")
    if not isinstance(rows, (list, tuple)) or not rows:
        raise SuppliedFrequencyValidationError("uncertainty.parameter_sets", "provide at least one parameter row.")
    values = [_parameters(curve.parent_distribution.type_name, row, f"uncertainty.parameter_sets[{i}]")[1]
              for i, row in enumerate(rows)]
    weights = uncertainty.get("weights")
    if weights is not None:
        weights = _numbers(weights, "uncertainty.weights", len(values))
        for index, weight in enumerate(weights):
            if weight < 0.0:
                raise SuppliedFrequencyValidationError(f"uncertainty.weights[{index}]", "weights must be nonnegative.")
    if "seed" in uncertainty:
        curve.prng_seed = _integer(uncertainty["seed"], "uncertainty.seed", 1, 2147483647)
    if "confidence_interval_width" in uncertainty:
        width = _number(uncertainty["confidence_interval_width"], "uncertainty.confidence_interval_width")
        if not 0.0 < width < 1.0:
            raise SuppliedFrequencyValidationError("uncertainty.confidence_interval_width",
                                                   "expected a value strictly inside (0, 1).")
        curve.confidence_interval_width = width
    try:
        curve.estimate_ensemble(ParameterEnsemble(curve.parent_distribution.type_name, values, weights))
    except (ValueError, RuntimeError) as error:
        raise SuppliedFrequencyValidationError("uncertainty.parameter_sets", str(error)) from error


def build_supplied_frequency(definition: dict, *, duration_hours: float, unit_system: str,
                             basis: str, name: str = "", description: str = "") -> FrequencyCurve | TabularFrequencyCurve:
    """Build and validate a supplied precipitation curve without fitting its parent.

    Parameters
    ----------
    definition : dict
        ``kind=tabular`` with strictly decreasing ``rows`` of ``aep`` and increasing
        nonnegative ``depth``, or ``kind=parametric`` with a catalog ``family`` and ordered
        ``parameters``. ``uncertainty.mode`` explicitly selects ``none``, ``estimate`` or
        ``imported``. Estimated settings are all required; imported rows optionally carry
        weights, seed (default 12345), and confidence interval width (default 0.9).
        Magnitude tables use ``uncertainty.mode=magnitude`` and a required reporting
        ``confidence_interval_width``. Each row is ``{aep, distribution: {family, parameters}}``;
        supported coherent families are Uniform or shared-SD base-10 LogNormal. Certain tables
        may opt into explicit ``extension={mode:normal_z, frequent_aep, rare_aep}`` bounds.
        Unsupported definition, row and uncertainty fields are refused.
    duration_hours : float
        The strictly positive precipitation duration.
    unit_system : str
        ``us`` for inches or ``si`` for millimetres.
    basis : str
        ``point`` or ``areal``. Areal input already represents basin-average precipitation;
        this constructor applies no areal reduction.
    name : str, optional
        Display name, excluded from content identity.
    description : str, optional
        Display description, excluded from content identity.

    Returns
    -------
    FrequencyCurve
        An estimated curve (mode only when certain), retaining supplied source nodes or
        parameter rows and the unit, duration and basis descriptors in its content hash.

    Raises
    ------
    ValueError
        With a field address for malformed input, unsupported uncertainty, invalid
        distribution parameters, or nonfinite/negative preview precipitation.
    """
    definition = _object(definition, "definition")
    duration = _number(duration_hours, "duration_hours")
    if duration <= 0:
        raise SuppliedFrequencyValidationError("duration_hours", "expected a positive duration.")
    if unit_system not in ("us", "si"):
        raise SuppliedFrequencyValidationError("unit_system", "expected 'us' or 'si'.")
    if basis not in ("point", "areal"):
        raise SuppliedFrequencyValidationError("basis", "expected 'point' or 'areal'.")
    if not isinstance(name, str) or not isinstance(description, str):
        raise SuppliedFrequencyValidationError("name" if not isinstance(name, str) else "description", "expected text.")
    uncertainty = _object(definition.get("uncertainty"), "uncertainty")
    mode = uncertainty.get("mode")
    if mode not in ("none", "estimate", "imported", "magnitude"):
        raise SuppliedFrequencyValidationError("uncertainty.mode", "expected 'none', 'estimate', 'imported' or 'magnitude'.")
    allowed_uncertainty = {
        "none": {"mode"},
        "magnitude": {"mode", "confidence_interval_width"},
        "estimate": {"mode", "method", "draw_design", "estimation_method", "effective_record_length",
                     "realizations", "seed", "confidence_interval_width"},
        "imported": {"mode", "parameter_sets", "weights", "seed", "confidence_interval_width"},
    }
    for key in uncertainty:
        if key not in allowed_uncertainty[mode]:
            raise SuppliedFrequencyValidationError(f"uncertainty.{key}", f"not supported for mode '{mode}'.")
    kind = definition.get("kind")
    if kind == "tabular":
        _supported_fields(definition, {"kind", "rows", "uncertainty", "extension"}, "definition")
        if mode == "magnitude":
            if "extension" in definition:
                raise SuppliedFrequencyValidationError("extension", "uncertain magnitude tables do not support native extrapolation; supply actual outer nodes.")
            curve = _magnitude_table(definition.get("rows"), uncertainty, name=name, description=description,
                unit_system="USCustomary" if unit_system == "us" else "Metric", duration_hours=duration,
                depth_basis="Point" if basis == "point" else "BasinAverage")
            preview_supplied_frequency(curve)
            return curve
        if mode != "none":
            raise SuppliedFrequencyValidationError("uncertainty.mode",
                                                   "a supplied deterministic table supports only 'none'.")
        parent = _table(definition.get("rows"))
        if "extension" in definition:
            parent = _extend_table(parent, definition["extension"])
    elif kind == "parametric":
        if mode == "magnitude":
            raise SuppliedFrequencyValidationError("uncertainty.mode", "magnitude uncertainty requires an uncertain table.")
        _supported_fields(definition, {"kind", "family", "parameters", "uncertainty"}, "definition")
        family = definition.get("family")
        if not isinstance(family, str) or family not in _FAMILIES:
            raise SuppliedFrequencyValidationError("family",
                                                   "select a supported family from supplied_frequency_catalog().")
        parent, _ = _parameters(family, definition.get("parameters"), "parameters")
    else:
        raise SuppliedFrequencyValidationError("kind", "expected 'tabular' or 'parametric'.")
    curve = FrequencyCurve.from_distribution(parent, "PrecipitationDepth",
                                             "USCustomary" if unit_system == "us" else "Metric", duration,
                                             "Point" if basis == "point" else "BasinAverage")
    curve.name, curve.description = name, description
    if mode == "estimate":
        _estimate(curve, uncertainty)
    elif mode == "imported":
        _import(curve, uncertainty)
    else:
        curve.estimate()
    preview_supplied_frequency(curve)
    return curve


def _depths(values: Any, field: str) -> list[float] | None:
    """Return depths as a list of floats, or None, refusing a nonfinite or negative value."""
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    invalid = np.flatnonzero(~np.isfinite(array) | (array < 0.0))
    if invalid.size:
        raise SuppliedFrequencyValidationError(f"{field}[{int(invalid[0])}]",
                                               "precipitation must be finite and nonnegative.")
    return array.tolist()


def preview_supplied_frequency(curve: FrequencyCurve | TabularFrequencyCurve, *, definition: dict | None = None) -> dict:
    """Preview a supplied curve on supported AEP nodes through Numerics.

    Parameters
    ----------
    curve : FrequencyCurve or TabularFrequencyCurve
        The constructed precipitation curve. An uncertain curve must already be estimated.
    definition : dict, optional
        The supplied definition the curve was built from (as ``build_supplied_frequency`` takes it).
        When given, the preview records its SHA-256 (sorted-key compact JSON) as
        ``source_definition_sha256``; otherwise that entry is None.

    Returns
    -------
    dict
        AEPs and mode depths; nullable mean, lower and upper depths and parameter sets;
        exact source rows for a table; support coverage, warnings and ``definition_sha256``.
        A table includes its source nodes and only ladder nodes within its supplied range.
        Parametric definitions use the library ladder; their support is mathematical,
        with no observed-record coverage implied.

    Raises
    ------
    ValueError
        If the curve is invalid, is not precipitation, or a preview depth is negative or nonfinite.
    """
    if isinstance(curve, TabularFrequencyCurve):
        preview = _preview_magnitude(curve)
        preview["source_definition_sha256"] = _definition_hash(definition)
        return preview
    if not isinstance(curve, FrequencyCurve):
        raise SuppliedFrequencyValidationError("curve", "expected a FrequencyCurve.")
    valid, messages = curve.validate()
    if not valid or curve.variable.value != "PrecipitationDepth":
        raise SuppliedFrequencyValidationError("curve", "expected a valid precipitation curve. " + " ".join(messages))
    parent = curve.parent_distribution
    ladder = default_output_aeps()
    warnings = list(curve.estimation_warnings)
    source_rows = None
    mean = lower = upper = parameter_sets = None
    if isinstance(parent, EmpiricalDistribution):
        source_aeps = parent.source_aeps
        if source_aeps is None:
            source_aeps = 1.0 - parent.probabilities
        source_rows = [{"aep": float(aep), "depth": float(depth)}
                       for aep, depth in zip(source_aeps, parent.x_values, strict=True)]
        frequent, rare = float(source_aeps[0]), float(source_aeps[-1])
        aeps = np.array(sorted(set(source_aeps.tolist()) | {
            float(aep) for aep in ladder if rare <= aep <= frequent}, reverse=True))
        mode = parent.inverse_cdf(1.0 - aeps)
        warnings.append("This supplied table is deterministic; parameter uncertainty is not represented.")
    else:
        aeps = ladder
        frequent, rare = float(aeps[0]), float(aeps[-1])
        mode = parent.inverse_cdf(1.0 - aeps)
        warnings.append("Supplied parametric quantiles describe the stated distribution; no source record was fitted.")
        if curve.is_uncertain:
            summary = curve.results if np.array_equal(curve.probability_ordinates, aeps) else curve.summarize_at(aeps)
            mean = summary.mean_curve
            if summary.confidence_intervals is not None:
                lower, upper = summary.confidence_intervals[:, 0], summary.confidence_intervals[:, 1]
            stored = curve.stored_ensemble
            parameter_sets = None if stored is None else stored.values.tolist()
            warnings.append("Uncertainty represents the supplied parameter ensemble." if curve.ensemble_imported
                            else "Uncertainty uses the caller-supplied effective record length and sampling settings.")
        else:
            warnings.append("Parameter uncertainty is not represented.")
    complete = ((frequent >= _REQUIRED_FREQUENT_AEP or math.isclose(frequent, _REQUIRED_FREQUENT_AEP, rel_tol=1e-12))
                and (rare <= _REQUIRED_RARE_AEP or math.isclose(rare, _REQUIRED_RARE_AEP, rel_tol=1e-8)))
    if not complete:
        warnings.append("Source coverage is incomplete for AEP 0.9 through 1e-8; no values outside the supplied "
                        "support are previewed.")
    extension = None
    if definition is not None and definition.get("extension") is not None:
        source_rows = definition["rows"]
        extension = {**definition["extension"], "onset_frequent_aep": source_rows[0]["aep"],
                     "onset_rare_aep": source_rows[-1]["aep"]}
        warnings.append("Explicit NormalZ end-segment extension is limited to the stated bounds; original source rows are unchanged. A run may require coverage through AEP 0.99 independently of rainfall coverage through 0.9.")
    return {"aeps": aeps.tolist(), "mode_depths": _depths(mode, "mode_depths"),
            "mean_depths": _depths(mean, "mean_depths"), "lower_depths": _depths(lower, "lower_depths"),
            "upper_depths": _depths(upper, "upper_depths"), "source_rows": source_rows,
            "coverage": {"frequent_aep": frequent, "rare_aep": rare,
                         "required_frequent_aep": _REQUIRED_FREQUENT_AEP, "required_rare_aep": _REQUIRED_RARE_AEP,
                         "complete": complete},
            "warnings": warnings, "definition_sha256": curve.content_hash(), "parameter_sets": parameter_sets,
            "point_estimate": "supplied_parent", "extension": extension,
            "source_definition_sha256": _definition_hash(definition)}


def _definition_hash(definition: dict | None) -> str | None:
    """Return the SHA-256 of the canonical JSON of a supplied definition, or None without one."""
    return None if definition is None else hashlib.sha256(json.dumps(definition,
        allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _preview_magnitude(curve: TabularFrequencyCurve) -> dict:
    """Return the preview document of a tabular magnitude-uncertainty curve."""
    valid, messages = curve.validate()
    if not valid or curve.variable.value != "PrecipitationDepth":
        raise SuppliedFrequencyValidationError("curve", "expected a valid precipitation curve. " + " ".join(messages))
    source = np.asarray(getattr(curve, "source_aeps", 1.0-curve.curve.x_values))
    frequent, rare = float(source[0]), float(source[-1])
    aeps = np.asarray(sorted(set(source.tolist()) | {float(a) for a in default_output_aeps() if rare <= a <= frequent}, reverse=True))
    width = getattr(curve, "confidence_interval_width", .9)
    depths = [_depths(curve._wrap(p).inverse_cdf(1.0-aeps), "magnitude_depths") for p in ((1-width)/2, .5, (1+width)/2)]
    rows = [{"aep": float(a), "depth": float(d.inverse_cdf(.5)),
             "distribution": {"family": d.type_name, "parameters": list(d.parameters)}} for a, d in zip(source, curve.curve.distributions)]
    complete = frequent >= _REQUIRED_FREQUENT_AEP and rare <= _REQUIRED_RARE_AEP
    return {"aeps": aeps.tolist(), "mode_depths": depths[1], "mean_depths": None,
            "lower_depths": depths[0], "upper_depths": depths[2], "source_rows": rows,
            "coverage": {"frequent_aep": frequent, "rare_aep": rare, "required_frequent_aep": _REQUIRED_FREQUENT_AEP,
                         "required_rare_aep": _REQUIRED_RARE_AEP, "complete": complete},
            "warnings": ["Magnitude uncertainty uses one common percentile at every node. The point estimate is the co-monotonic median; an expected mean curve is not implemented. No uncertainty in AEP is represented.",
                         "Actual sampled simulation support is checked separately and may require AEP 0.99."],
            "definition_sha256": curve.content_hash(), "parameter_sets": None,
            "point_estimate": "co_monotonic_median", "extension": None}
