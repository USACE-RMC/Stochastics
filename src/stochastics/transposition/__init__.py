"""Storm transposition: kernels, enumeration, depth table, patterns, cache, designs, analyzer, rate, assembler.

``kernels``, ``enumeration``, ``depth_table``, ``patterns`` and ``prepared``
hold the prepared kernels and the pair measure; ``selection`` and
``designs`` (the selection tables and the uniform and enumerated-depth sampling designs) are
the transposition designs; ``analyzer`` (the depth-frequency analyzer with its diagnostics and the
ceiling predictors), ``rate`` (the Poisson-GPD mapping and the arrival-rate calibrator) and
``assembler`` (the total-probability assembler) evaluate the curves; ``scaling`` (the
pattern scaling and the storm scaler) and the parametric design draw
through the event samplers of ``stochastics.sampling``; ``templates`` holds the portable storm pattern
templates; ``basin_parent`` fits the basin-average parent to the pooled (storm, placement) depths. The main names
are re-exported here.
"""

from stochastics.transposition.analyzer import (
    CredibleRangeDiagnostics,
    StormTranspositionAnalyzer,
    StormTranspositionAnalyzerResult,
)
from stochastics.transposition.assembler import TotalProbabilityAssembler
from stochastics.transposition.basin_parent import BasinParentFit, fit_basin_parent
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import (
    EnumeratedDepthDesign,
    EnumeratedDepthStratification,
    ParametricTranspositionDesign,
    TranspositionRealizationState,
    TranspositionSamplingDesign,
    UniformTranspositionDesign,
)
from stochastics.transposition.enumeration import TranspositionEnumeration, enumerate_depths
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import (
    HistoricStormPattern,
    HistoricStormSelection,
    extract_historic_patterns,
    find_peak,
    rank_historic_storms,
)
from stochastics.transposition.prepared import load_prepared, load_prepared_bundle, save_prepared
from stochastics.transposition.rate import ArrivalRateCalibration, ArrivalRateCalibrator
from stochastics.transposition.scaling import SstStormScaler
from stochastics.transposition.storm_selection import (
    SelectedStorm,
    SignificanceThreshold,
    StormCandidate,
    StormSelectionResult,
    select_diverse_storms,
    select_historic_storms,
    significance_threshold,
)
from stochastics.transposition.templates import PatternTemplate, PatternTemplates

__all__ = [
    "ArrivalRateCalibration",
    "ArrivalRateCalibrator",
    "BasinParentFit",
    "CredibleRangeDiagnostics",
    "EnumeratedDepthDesign",
    "EnumeratedDepthStratification",
    "HistoricStormPattern",
    "HistoricStormSelection",
    "ParametricTranspositionDesign",
    "PatternTemplate",
    "PatternTemplates",
    "ResponseKernels",
    "SelectedStorm",
    "SignificanceThreshold",
    "SstStormScaler",
    "StormCandidate",
    "StormSelectionResult",
    "StormTranspositionAnalyzer",
    "StormTranspositionAnalyzerResult",
    "TotalProbabilityAssembler",
    "TranspositionDepthTable",
    "TranspositionEnumeration",
    "TranspositionRealizationState",
    "TranspositionSamplingDesign",
    "UniformTranspositionDesign",
    "enumerate_depths",
    "extract_historic_patterns",
    "find_peak",
    "fit_basin_parent",
    "load_prepared",
    "load_prepared_bundle",
    "rank_historic_storms",
    "save_prepared",
    "select_diverse_storms",
    "select_historic_storms",
    "significance_threshold",
]
