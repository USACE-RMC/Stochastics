"""The Atlas 14 width-matching record-length solve (``PrecipitationFrequency.SolveEquivalentRecordLength``).

The record length ``n`` whose GEV sampling uncertainty reproduces a published curve's confidence
width at an anchor AEP: ``width(n)``, the type-7 5th-to-95th percentile spread of the anchor
quantile over a fixed common-random-number pool of parameter draws, is matched to the published
``upper - lower`` at the anchor by Brent root finding in ``ln n``.

This is not the equivalent record length of a storm catalog: the package never computes or
reports that quantity. The solve here reads a published
precipitation-frequency curve and its 90 percent bounds and returns the record length that
reproduces their width, the input the expected-curve and frequency-curve estimates take.

The draw pool is fixed at the lower bracket, where draw validity
is scarcest; a root outside ``[minimum, maximum]`` is reported at the bound with a warning; after
the first pass the width over all draws valid at the solution is compared with the pool's, and a
discrepancy above 0.5 % triggers exactly one re-fix pass on the widened pool, bracketed
``[n1, maximum]`` (or, when the widened pool narrows the spread, keeps the first solution with a
warning). The per-row diagnostics give each published row's implied width at the final length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics._dotnet import format_g17
from stochastics.frequency._common import argument_error, null_error, require_list
from stochastics.frequency.enums import FrequencyUncertaintyMethod, ParameterDrawDesign
from stochastics.frequency.sampler import (
    EXPECTED_CURVE_REMEDY,
    ParameterSampler,
    coerce_draw_design,
    coerce_method,
    parameter_quantiles,
    validity_mask,
)
from stochastics._dotnet.netmath import _exp, _log
from pynumerics.roots import brent_solve
from pynumerics.statistics import percentile
from pynumerics.distributions import GeneralizedExtremeValue
from pynumerics.errors import net_errors

__all__ = [
    "ASSUMED_EQUIVALENT_RECORD_LENGTH",
    "EquivalentRecordLengthOptions",
    "EquivalentRecordLengthResult",
    "WidthDiagnosticRow",
    "solve_equivalent_record_length",
]

ASSUMED_EQUIVALENT_RECORD_LENGTH = 150.0
"""The assumed record length in years reported when published bounds are unavailable (``AssumedEquivalentRecordLength``)."""

_ANCHOR_MATCH_TOLERANCE = 1e-12
"""The anchor row must match the anchor AEP within this absolute tolerance (bounds are never interpolated)."""


@dataclass(frozen=True)
class EquivalentRecordLengthOptions:
    """The settings of the width-matching solve (``EquivalentRecordLengthOptions``).

    Parameters
    ----------
    anchor_aep : float, optional
        The anchor AEP whose published width is matched (default 0.001).
    realizations : int, optional
        The parameter sets per width evaluation (default 10,000; at least 100).
    seed : int, optional
        The positive seed (default 12345).
    minimum_record_length : float, optional
        The policy floor and the pool's lower bracket, in years (default 10; at least 10).
    maximum_record_length : float, optional
        The policy cap in years (default 5,000; above the minimum).
    solver_tolerance : float, optional
        Brent's absolute tolerance on ``ln n`` (default 1e-6).
    method : FrequencyUncertaintyMethod or str, optional
        The sampler's method (default ``ASYMPTOTIC_NORMAL``); the bootstrap is refused.
    draw_design : ParameterDrawDesign or str, optional
        The sampler's draw design (default ``SIMPLE_RANDOM``).
    """

    anchor_aep: float = 0.001
    realizations: int = 10000
    seed: int = 12345
    minimum_record_length: float = 10.0
    maximum_record_length: float = 5000.0
    solver_tolerance: float = 1e-6
    method: FrequencyUncertaintyMethod = FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL
    draw_design: ParameterDrawDesign = ParameterDrawDesign.SIMPLE_RANDOM

    def __post_init__(self) -> None:
        """Coerce the method and design from their member names."""
        object.__setattr__(self, "method", coerce_method(self.method))
        object.__setattr__(self, "draw_design", coerce_draw_design(self.draw_design))

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the options (``Validate``).

        Returns
        -------
        tuple of (bool, list of str)
            The validity flag and the ``"Error: ..."`` messages.
        """
        messages = []
        anchor = float(self.anchor_aep)
        if math.isnan(anchor) or anchor <= 0.0 or anchor >= 1.0:
            messages.append("Error: AnchorAep must lie strictly inside (0, 1).")
        if int(self.realizations) < 100:
            messages.append("Error: Realizations must be at least 100.")
        if int(self.seed) <= 0:
            messages.append("Error: Seed must be strictly positive for reproducible sampling.")
        minimum = float(self.minimum_record_length)
        if math.isnan(minimum) or math.isinf(minimum) or minimum < 10.0:
            messages.append("Error: MinimumRecordLength must be at least 10 years (the bootstrap-analysis floor).")
        maximum = float(self.maximum_record_length)
        if math.isnan(maximum) or math.isinf(maximum) or maximum <= minimum:
            messages.append("Error: MaximumRecordLength must exceed MinimumRecordLength.")
        tolerance = float(self.solver_tolerance)
        if math.isnan(tolerance) or math.isinf(tolerance) or tolerance <= 0.0:
            messages.append("Error: SolverTolerance must be positive and finite.")
        if self.method is FrequencyUncertaintyMethod.BOOTSTRAP:
            messages.append("Error: Method must be an asymptotic-normal method; the record-length solve draws parameter "
                            "sets.")
        return all(not m.startswith("Error:") for m in messages), messages

    def to_dict(self) -> dict[str, Any]:
        """Return the options as a JSON-ready dictionary.

        Returns
        -------
        dict
            The fields by name, the enums by their member names.
        """
        return {"anchor_aep": self.anchor_aep, "realizations": self.realizations, "seed": self.seed,
                "minimum_record_length": self.minimum_record_length,
                "maximum_record_length": self.maximum_record_length, "solver_tolerance": self.solver_tolerance,
                "method": self.method.value, "draw_design": self.draw_design.value}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> EquivalentRecordLengthOptions:
        """Rebuild options from ``to_dict`` output; missing fields take the defaults.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        EquivalentRecordLengthOptions
            The options.
        """
        defaults = cls()
        return cls(float(values.get("anchor_aep", defaults.anchor_aep)),
                   int(values.get("realizations", defaults.realizations)), int(values.get("seed", defaults.seed)),
                   float(values.get("minimum_record_length", defaults.minimum_record_length)),
                   float(values.get("maximum_record_length", defaults.maximum_record_length)),
                   float(values.get("solver_tolerance", defaults.solver_tolerance)),
                   values.get("method", defaults.method), values.get("draw_design", defaults.draw_design))


@dataclass(frozen=True)
class WidthDiagnosticRow:
    """One published row's width check at the solved record length (``WidthDiagnosticRow``).

    Parameters
    ----------
    aep : float
        The row's AEP.
    published_width : float
        The published ``upper - lower`` at the row.
    implied_width : float
        The 5th-to-95th percentile spread of the row's quantile over the final pool.
    """

    aep: float
    published_width: float
    implied_width: float

    def to_dict(self) -> dict[str, float]:
        """Return the row as a dictionary.

        Returns
        -------
        dict
            ``aep``, ``published_width`` and ``implied_width``.
        """
        return {"aep": self.aep, "published_width": self.published_width, "implied_width": self.implied_width}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> WidthDiagnosticRow:
        """Rebuild a row from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        WidthDiagnosticRow
            The row.
        """
        return cls(float(values["aep"]), float(values["published_width"]), float(values["implied_width"]))


@dataclass(frozen=True)
class EquivalentRecordLengthResult:
    """The outcome of the width-matching solve (``EquivalentRecordLengthResult``).

    Parameters
    ----------
    record_length : float
        The solved (or clamped) record length in years.
    target_width : float
        The published anchor width.
    achieved_width : float
        The pool's anchor width at the record length.
    anchor_aep : float
        The anchor AEP.
    realizations : int
        The parameter sets per width evaluation.
    seed : int
        The seed.
    invalid_draw_count : int
        The draws invalid at the solved record length.
    invalid_draw_fraction : float
        ``invalid_draw_count / realizations``.
    clamped_at_minimum : bool
        Whether the record length clamped at the minimum.
    clamped_at_maximum : bool
        Whether the record length clamped at the maximum.
    solve_passes : int
        One, or two when the pool was re-fixed.
    width_diagnostics : tuple of WidthDiagnosticRow
        One row per published AEP.
    warnings : tuple of str
        The solve's warnings.
    """

    record_length: float
    target_width: float
    achieved_width: float
    anchor_aep: float
    realizations: int
    seed: int
    invalid_draw_count: int
    invalid_draw_fraction: float
    clamped_at_minimum: bool
    clamped_at_maximum: bool
    solve_passes: int
    width_diagnostics: tuple[WidthDiagnosticRow, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Copy the diagnostics and warnings into tuples."""
        object.__setattr__(self, "width_diagnostics", tuple(self.width_diagnostics))
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a JSON-ready dictionary.

        Returns
        -------
        dict
            The fields by name; ``width_diagnostics`` as a list of row dictionaries.
        """
        return {"record_length": self.record_length, "target_width": self.target_width,
                "achieved_width": self.achieved_width, "anchor_aep": self.anchor_aep,
                "realizations": self.realizations, "seed": self.seed, "invalid_draw_count": self.invalid_draw_count,
                "invalid_draw_fraction": self.invalid_draw_fraction, "clamped_at_minimum": self.clamped_at_minimum,
                "clamped_at_maximum": self.clamped_at_maximum, "solve_passes": self.solve_passes,
                "width_diagnostics": [row.to_dict() for row in self.width_diagnostics],
                "warnings": list(self.warnings)}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> EquivalentRecordLengthResult:
        """Rebuild a result from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        EquivalentRecordLengthResult
            The result.
        """
        return cls(float(values["record_length"]), float(values["target_width"]), float(values["achieved_width"]),
                   float(values["anchor_aep"]), int(values["realizations"]), int(values["seed"]),
                   int(values["invalid_draw_count"]), float(values["invalid_draw_fraction"]),
                   bool(values["clamped_at_minimum"]), bool(values["clamped_at_maximum"]), int(values["solve_passes"]),
                   tuple(WidthDiagnosticRow.from_dict(row) for row in values.get("width_diagnostics", ())),
                   tuple(str(w) for w in values.get("warnings", ())))


def _row_width(fitted: GeneralizedExtremeValue, sets: np.ndarray, mask: np.ndarray, non_exceedance: float) -> float:
    """Return the sorted 5th-95th percentile spread of the pooled rows' quantiles (``RowWidth``)."""
    # Statistics.Percentile sorts the quantiles once and reads both Type-7 positions from them.
    with net_errors():
        upper, lower = percentile(parameter_quantiles(fitted, sets[mask], non_exceedance), [0.95, 0.05])
    return float(upper) - float(lower)


def _solve_width_on_pool(fitted: GeneralizedExtremeValue, sampler: ParameterSampler, mask: np.ndarray,
                         anchor_non_exceedance: float, target: float, options: EquivalentRecordLengthOptions,
                         lower_record_length: float) -> tuple[float, float, bool, bool]:
    """Run one Brent pass in ``ln n`` on a fixed pool, clamping at the policy bounds (``SolveWidthOnPool``)."""

    def width_at(sample_size: float) -> float:
        return _row_width(fitted, sampler.sets(sample_size), mask, anchor_non_exceedance)

    log_target = _log(target)

    def residual(log_sample_size: float) -> float:
        return _log(width_at(_exp(log_sample_size))) - log_target

    log_minimum = _log(lower_record_length)
    log_maximum = _log(options.maximum_record_length)
    if residual(log_minimum) <= 0.0:
        return (lower_record_length, width_at(lower_record_length),
                lower_record_length <= options.minimum_record_length, False)
    if residual(log_maximum) >= 0.0:
        return options.maximum_record_length, width_at(options.maximum_record_length), False, True
    with net_errors():
        log_solution = brent_solve(residual, log_minimum, log_maximum, options.solver_tolerance)
    record_length = _exp(log_solution)
    return record_length, width_at(record_length), False, False


def solve_equivalent_record_length(fitted: GeneralizedExtremeValue, aeps: Any, lower_depths: Any, upper_depths: Any,
                                   options: EquivalentRecordLengthOptions | None = None) -> EquivalentRecordLengthResult:
    """Solve the record length whose sampling uncertainty reproduces a published width (Atlas 14 width matching).

    The counterpart of ``PrecipitationFrequency.SolveEquivalentRecordLength``. This is not the
    equivalent record length of a storm catalog, which the package never computes; it is the record length of a published precipitation-frequency curve, solved from its
    confidence bounds.

    Parameters
    ----------
    fitted : GeneralizedExtremeValue
        The fitted GEV (for example ``fit_gev_to_quantiles(...).distribution``).
    aeps : sequence of float
        The published bound-row AEPs, each strictly inside (0, 1); one row must equal the anchor
        AEP within 1e-12.
    lower_depths : sequence of float
        The published lower (5th percentile) bounds per row, positive and finite.
    upper_depths : sequence of float
        The published upper (95th percentile) bounds per row, finite and above the lower bounds.
    options : EquivalentRecordLengthOptions, optional
        The solve options; None uses the defaults (plain simple-random draws, 10,000 sets, seed
        12345, minimum 10 and maximum 5,000 years, anchor 0.001).

    Returns
    -------
    EquivalentRecordLengthResult
        The solved (or clamped) record length with the widths, the draw accounting, the per-row
        diagnostics and the warnings.

    Raises
    ------
    TypeError
        If ``fitted`` or a series is None, or ``fitted`` is not a GEV.
    ValueError
        If the options are invalid, the series differ in length or are out of range, the anchor
        row is absent or matched twice, or a bound pair is inverted.
    RuntimeError
        If the asymptotic covariance cannot be computed for the fitted shape (κ ≥ 1/2, or
        unresolved near that boundary or at strongly negative shapes; the message names the shape
        and a remedy that does not rely on an assumed record length), or more than half of the
        draws are invalid at the minimum record length.

    Examples
    --------
    >>> from stochastics.frequency.record_length import EquivalentRecordLengthOptions, solve_equivalent_record_length
    >>> from pynumerics.distributions import GeneralizedExtremeValue
    >>> fitted = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    >>> result = solve_equivalent_record_length(fitted, [0.1, 0.001], [5.5, 8.0], [6.9, 13.0],
    ...                                         EquivalentRecordLengthOptions(realizations=500))
    >>> result.solve_passes in (1, 2)
    True
    """
    options = EquivalentRecordLengthOptions() if options is None else options
    is_valid, messages = options.validate()
    if not is_valid:
        raise argument_error("The options are invalid: " + " ".join(messages), "options")
    if fitted is None:
        raise null_error("fitted")
    if not isinstance(fitted, GeneralizedExtremeValue):
        raise TypeError("fitted must be a GeneralizedExtremeValue.")
    aep_values = require_list(aeps, 1, "aeps")
    lower_values = require_list(lower_depths, 1, "lower_depths")
    upper_values = require_list(upper_depths, 1, "upper_depths")
    if len(aep_values) != len(lower_values) or len(aep_values) != len(upper_values):
        raise argument_error("AEPs and bound series must have the same length.", "upper_depths")
    anchor_index = -1
    for i, aep in enumerate(aep_values):
        if math.isnan(aep) or aep <= 0.0 or aep >= 1.0:
            raise argument_error(f"AEP at index {i} must lie strictly inside (0, 1).", "aeps")
        lower = lower_values[i]
        if not (lower > 0.0) or math.isnan(lower) or math.isinf(lower):
            raise argument_error(f"Lower bound at index {i} must be positive and finite.", "lower_depths")
        upper = upper_values[i]
        if math.isnan(upper) or math.isinf(upper) or upper <= lower:
            raise argument_error(f"Upper bound at index {i} must be finite and above the lower bound.", "upper_depths")
        if abs(aep - options.anchor_aep) <= _ANCHOR_MATCH_TOLERANCE:
            if anchor_index >= 0:
                raise argument_error("The anchor AEP matches more than one supplied row.", "aeps")
            anchor_index = i
    if anchor_index < 0:
        raise argument_error("No supplied AEP row matches the anchor AEP " + format_g17(options.anchor_aep)
                             + " within 1e-12; the published bounds at the anchor are required (bounds are never "
                             "interpolated).", "aeps")

    target = upper_values[anchor_index] - lower_values[anchor_index]
    count = int(options.realizations)
    anchor_non_exceedance = 1.0 - options.anchor_aep
    warnings: list[str] = []
    sampler = ParameterSampler(options.method, options.draw_design, fitted, count, int(options.seed),
                               EXPECTED_CURVE_REMEDY)

    # Fix the draw pool at the lower bracket, where validity is scarcest.
    mask = validity_mask(fitted, sampler.sets(options.minimum_record_length))
    invalid_at_minimum = count - int(np.count_nonzero(mask))
    if invalid_at_minimum * 2 > count:
        raise RuntimeError("More than half of the sampled parameter sets are invalid at the minimum record length "
                           + format_g17(options.minimum_record_length) + " years (" + str(invalid_at_minimum)
                           + " of " + str(count) + "); the asymptotic sampling is unreliable this close to the "
                           "parameter-validity boundary.")

    solve_passes = 1
    record_length, achieved, clamped_low, clamped_high = _solve_width_on_pool(
        fitted, sampler, mask, anchor_non_exceedance, target, options, options.minimum_record_length)

    # Full-pool accounting at the solution, with one optional pool re-fix.
    final_mask = validity_mask(fitted, sampler.sets(record_length))
    invalid_at_solution = count - int(np.count_nonzero(final_mask))
    if not clamped_low and not clamped_high:
        width_all_draws = _row_width(fitted, sampler.sets(record_length), final_mask, anchor_non_exceedance)
        if abs(width_all_draws - achieved) > 0.005 * achieved:
            solve_passes = 2
            if width_all_draws > target:
                # The widened pool is valid only from the pass-1 solution upward.
                mask = final_mask
                record_length, achieved, clamped_low, clamped_high = _solve_width_on_pool(
                    fitted, sampler, mask, anchor_non_exceedance, target, options, record_length)
                final_mask = validity_mask(fitted, sampler.sets(record_length))
                invalid_at_solution = count - int(np.count_nonzero(final_mask))
            else:
                warnings.append("Warning: the draws valid at the solved record length narrow the anchor spread, which "
                                "would move the solution below the record lengths where those draws are valid; the "
                                "first pass's solution on the smaller pool is kept.")
    if invalid_at_solution * 100 > count:
        warnings.append("Warning: " + str(invalid_at_solution) + " of " + str(count) + " parameter draws are invalid "
                        "at the solved record length; the percentile spread excludes them.")
    if clamped_low:
        warnings.append("Warning: The published anchor width " + format_g17(target) + " exceeds the spread even at "
                        "the minimum record length " + format_g17(options.minimum_record_length)
                        + " years; the record length clamps at the minimum.")
    if clamped_high:
        warnings.append("Warning: The published anchor width " + format_g17(target) + " is narrower than the spread "
                        "even at the maximum record length " + format_g17(options.maximum_record_length)
                        + " years; the record length clamps at the maximum.")

    # Per-row implied widths over the final solve pool at the final length.
    solve_sets = sampler.sets(record_length)
    diagnostics = tuple(WidthDiagnosticRow(aep, upper_values[j] - lower_values[j],
                                           _row_width(fitted, solve_sets, mask, 1.0 - aep))
                        for j, aep in enumerate(aep_values))
    return EquivalentRecordLengthResult(record_length, target, achieved, options.anchor_aep, count, int(options.seed),
                                        invalid_at_solution, invalid_at_solution / count, clamped_low, clamped_high,
                                        solve_passes, diagnostics, tuple(warnings))
