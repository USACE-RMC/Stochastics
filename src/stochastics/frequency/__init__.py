"""Acquire, areally average, and fit precipitation-frequency curves for screening.

The subpackage owns the national screening path's frequency data: point
depth-duration-frequency quantiles with their published 90 percent bounds from
the NOAA Atlas 14 precipitation frequency data server (``atlas14``), exact
mask-weighted areal averaging over a watershed boundary (``areal``), and the
versioned table artifact plus the dictionary adapter for fitting and record-length
solving (``curves``). ``atlas14_curve`` (``extraction``) runs the whole path over a
boundary and returns an ``Atlas14Curve`` (``curves_model``): the estimated curve
model with its provenance record and view documents (``views``). ``dst_atlas14_curve``
(``dst``) runs it at the dam screening tool's fixed settings, ``regional_curve``
(``ghcn_regional``) builds a regional curve from GHCN-Daily gauges, and
``standard_storm`` (``design_storms``) builds NOAA Atlas 14 temporal-distribution and
NRCS design storms as pattern templates.

Every step runs on the package's frequency kernels:
the GEV quantile fit (``fit``), the parameter-set
samplers (``sampler``), the Atlas 14 width-matching record-length solve
(``record_length``; not a catalog equivalent record length), the expected curve and
ensemble summaries (``expected``), the frequency-curve hazard (``curve``) and the
tabular curve (``tabular``), the NUREG/CR-7271 areal-reduction table (``arf_table``)
and the critical duration (``duration``), with their enums (``enums``). Importing the
package does not need the optional extras: pyarrow, pyproj and shapely
(the ``frequency`` extra) load when a table artifact, a projection or a region is first
needed.

Three names exist in both layers: ``solve_equivalent_record_length``, ``expected_curve``
and ``validate_aep_range`` name the data plane's dictionary adapters here (``curves``,
``facades``), and the kernels' result-object functions in ``record_length``,
``expected`` and ``fit``.
"""

from __future__ import annotations

from stochastics.frequency.areal import (
    ArealDdfTable,
    SamplingCells,
    areal_average,
    read_crs84_rings,
    sampling_cells,
)
from stochastics.frequency.arf_table import (
    ArealReductionFactor,
    ArealReductionSource,
    ArealReductionTable,
    areal_reduction_table,
    estimate_areal_reduction,
    estimate_factor,
)
from stochastics.frequency.atlas14 import (
    Atlas14CacheError,
    Atlas14CoverageError,
    Atlas14OfflineMissError,
    Atlas14UnavailableError,
    PointDdfTable,
    fetch_point_table,
    is_cached,
)
from stochastics.frequency.curve import EstimationCancelled, FrequencyCurve, FrequencyCurveUncertaintyOptions
from stochastics.frequency.curves import (
    assumed_record_length,
    expected_curve,
    fit_gev,
    read_ddf_table,
    solve_equivalent_record_length,
    write_ddf_table,
)
from stochastics.frequency.curves_model import Atlas14Curve
from stochastics.frequency.design_storms import (
    DesignStorm,
    DesignStormDataUnavailableError,
    StandardCurve,
    TemporalDistributionTable,
    atlas14_temporal_curve,
    fetch_temporal_distribution,
    nest_with_ddf,
    nrcs_type_curve,
    standard_storm,
)
from stochastics.frequency.dst import dst_atlas14_curve
from stochastics.frequency.duration import CriticalDurationResult, estimate_critical_duration
from stochastics.frequency.enums import (
    DepthBasis,
    ExtrapolationSides,
    FrequencyUncertaintyMethod,
    FrequencyVariable,
    Huc2Region,
    ParameterDrawDesign,
    UnitSystem,
)
from stochastics.frequency.expected import ExpectedCurveResult, UncertaintySummary, default_output_aeps, summarize_ensemble
from stochastics.frequency.extraction import (
    Atlas14Cancelled,
    RecordLengthBelowFloor,
    atlas14_curve,
    fit_sibling_duration,
    rerun_with_record_length,
)
from stochastics.frequency.facades import critical_duration, validate_aep_range
from stochastics.frequency.fit import AepRangeValidation, GevQuantileFitResult, fit_gev_to_quantiles
from stochastics.frequency.ghcn_regional import RegionalCurve, regional_curve
from stochastics.frequency.record_length import (
    EquivalentRecordLengthOptions,
    EquivalentRecordLengthResult,
    WidthDiagnosticRow,
)
from stochastics.frequency.sampler import ParameterSampler, sample_gev_parameter_sets, sample_parameter_sets
from stochastics.frequency.tabular import (
    EmpiricalDistribution,
    TabularFrequencyCurve,
    UncertainPairedData,
    create_tabulated_curve,
)

__all__ = [
    "AepRangeValidation",
    "ArealDdfTable",
    "ArealReductionFactor",
    "ArealReductionSource",
    "ArealReductionTable",
    "Atlas14CacheError",
    "Atlas14Cancelled",
    "Atlas14CoverageError",
    "Atlas14Curve",
    "Atlas14OfflineMissError",
    "Atlas14UnavailableError",
    "CriticalDurationResult",
    "DepthBasis",
    "DesignStorm",
    "DesignStormDataUnavailableError",
    "EmpiricalDistribution",
    "EquivalentRecordLengthOptions",
    "EquivalentRecordLengthResult",
    "EstimationCancelled",
    "ExpectedCurveResult",
    "ExtrapolationSides",
    "FrequencyCurve",
    "FrequencyCurveUncertaintyOptions",
    "FrequencyUncertaintyMethod",
    "FrequencyVariable",
    "GevQuantileFitResult",
    "Huc2Region",
    "ParameterDrawDesign",
    "ParameterSampler",
    "PointDdfTable",
    "RecordLengthBelowFloor",
    "RegionalCurve",
    "SamplingCells",
    "StandardCurve",
    "TabularFrequencyCurve",
    "TemporalDistributionTable",
    "UncertainPairedData",
    "UncertaintySummary",
    "UnitSystem",
    "WidthDiagnosticRow",
    "areal_average",
    "areal_reduction_table",
    "assumed_record_length",
    "atlas14_curve",
    "atlas14_temporal_curve",
    "create_tabulated_curve",
    "critical_duration",
    "default_output_aeps",
    "dst_atlas14_curve",
    "estimate_areal_reduction",
    "estimate_critical_duration",
    "estimate_factor",
    "expected_curve",
    "fetch_point_table",
    "fetch_temporal_distribution",
    "fit_gev",
    "fit_gev_to_quantiles",
    "fit_sibling_duration",
    "is_cached",
    "nest_with_ddf",
    "nrcs_type_curve",
    "read_crs84_rings",
    "read_ddf_table",
    "regional_curve",
    "rerun_with_record_length",
    "sample_gev_parameter_sets",
    "sample_parameter_sets",
    "sampling_cells",
    "solve_equivalent_record_length",
    "standard_storm",
    "summarize_ensemble",
    "validate_aep_range",
    "write_ddf_table",
]
"""The data plane's public names and the kernels' names."""
