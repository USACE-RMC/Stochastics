"""Documentation gate: every public object carries a complete NumPy-style docstring.

Public objects are the functions and classes named in each public module's ``__all__``,
together with the methods, properties, classmethods and staticmethods those classes define.
Validation uses ``numpydoc.validate``, the checker behind the NumPy and SciPy documentation
builds. A text check also scans every docstring in the source files behind the public modules
for Sphinx roles, which the documentation site does not render, and for planning labels that
public text never cites.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import itertools
import re
from pathlib import Path

import pytest
from numpydoc import validate as numpydoc_validate

PUBLIC_MODULES = (
    "stochastics.catalog.inspection",
    "stochastics.sampling.inspection",
    "stochastics",
    "stochastics.identity",
    "stochastics.random",
    "stochastics.streams",
    "stochastics.knowledge",
    "stochastics.knowledge.epistemic",
    "stochastics.knowledge.sources",
    "stochastics.knowledge.outer_loop",
    "stochastics.patterns",
    "stochastics.pattern_preparation",
    "stochastics.apply",
    "stochastics.apply.materialized",
    "stochastics.contracts.materialized",
    "stochastics.exports.materialized",
    "stochastics.recipe.rainfall",
    "stochastics.recipe.single_quantile",
    "stochastics.recipe.volume",
    "stochastics.hydrograph_preparation",
    "stochastics.apply.hydrograph",
    "stochastics.apply.frequency",
    "stochastics.apply.chains",
    "stochastics.apply.secondaries",
    "stochastics.apply.temperature",
    "stochastics.apply.pool",
    "stochastics.recipe.temperature",
    "stochastics.recipe.initial_conditions",
    "stochastics.recipe.seasonal_window",
    "stochastics.recipe.state_pools",
    "stochastics.recipe.ic_diagnostics",
    "stochastics.records.states",
    "stochastics.validation",
    "stochastics.contracts",
    "stochastics.contracts.forcing_units",
    "stochastics.contracts.pattern_summary",
    "stochastics.contracts.patterns",
    "stochastics.contracts.random_slots",
    "stochastics.cli.main",
    "stochastics.cli.gridded",
    "stochastics.cli.catalog",
    "stochastics.cli.basin",
    "stochastics.domain",
    "stochastics.domain.watershed",
    "stochastics.domain.stages",
    "stochastics.domain.similarity",
    "stochastics.domain.domains",
    "stochastics.domain.grid",
    "stochastics.domain.pipeline",
    "stochastics.study",
    "stochastics.study.report.basin_map",
    "stochastics.study.report.charts",
    "stochastics.study.report.checks",
    "stochastics.study.report.early_exit",
    "stochastics.study.report.navigator",
    "stochastics.study.report.nonparametric_sst",
    "stochastics.study.report.nonparametric_sst_rules",
    "stochastics.study.report.page",
    "stochastics.study.report.pot_catalog",
    "stochastics.study.report.pot_catalog_rules",
    "stochastics.study.report.pot_panels",
    "stochastics.study.report.sst_gates",
    "stochastics.study.report.tables",
    "stochastics.study.setup",
    "stochastics.study.sst",
    "stochastics.study.sst_run",
    "stochastics.study.sst_study",
    "stochastics.study.sst_steps",
    "stochastics.study.sst_steps.archive_pass",
    "stochastics.study.sst_steps.atlas14",
    "stochastics.study.sst_steps.bootstrap",
    "stochastics.study.sst_steps.catalog",
    "stochastics.study.sst_steps.climatology",
    "stochastics.study.sst_steps.common",
    "stochastics.study.sst_steps.day_cube",
    "stochastics.study.sst_steps.domain",
    "stochastics.study.sst_steps.erl",
    "stochastics.study.sst_steps.forcing",
    "stochastics.study.sst_steps.gage_reference",
    "stochastics.study.sst_steps.geometry",
    "stochastics.study.sst_steps.ghcn",
    "stochastics.study.sst_steps.grids",
    "stochastics.study.sst_steps.grow_domain",
    "stochastics.study.sst_steps.hour_pass",
    "stochastics.study.sst_steps.kernels",
    "stochastics.study.sst_steps.limits",
    "stochastics.study.sst_steps.links",
    "stochastics.study.sst_steps.measure",
    "stochastics.study.sst_steps.met",
    "stochastics.study.sst_steps.normal",
    "stochastics.study.sst_steps.null_checks",
    "stochastics.study.sst_steps.parent",
    "stochastics.study.sst_steps.pot_build",
    "stochastics.study.sst_steps.pot_fit",
    "stochastics.study.sst_steps.pot_ladder",
    "stochastics.study.sst_steps.pot_score",
    "stochastics.study.sst_steps.pot_series",
    "stochastics.study.sst_steps.pot_stamps",
    "stochastics.study.sst_steps.pot_tools",
    "stochastics.study.sst_steps.qaqc",
    "stochastics.study.sst_steps.record",
    "stochastics.study.sst_steps.report",
    "stochastics.study.sst_steps.search_grid",
    "stochastics.study.sst_steps.site_pot",
    "stochastics.study.sst_steps.stack",
    "stochastics.study.sst_steps.tables",
    "stochastics.domain.grow",
    "stochastics.domain.grow.barrier",
    "stochastics.domain.grow.homogeneity",
    "stochastics.domain.grow.layout",
    "stochastics.domain.grow.exceedances",
    "stochastics.domain.grow.similarity",
    "stochastics.domain.grow.build",
    "stochastics.domain.grow.synthetic_env",
    "stochastics.domain.grow.diagnostics",
    "stochastics.geometry",
    "stochastics.geometry.grid",
    "stochastics.geometry.polygon",
    "stochastics.geometry.mask",
    "stochastics.geometry.rasterize",
    "stochastics.geometry.placements",
    "stochastics.geometry.lens",
    "stochastics.geometry.index_grid",
    "stochastics.geometry.elevation",
    "stochastics.frequency.ensemble",
    "stochastics.transposition",
    "stochastics.transposition.kernels",
    "stochastics.transposition.enumeration",
    "stochastics.transposition.depth_table",
    "stochastics.transposition.patterns",
    "stochastics.transposition.prepared",
    "stochastics.transposition.selection",
    "stochastics.transposition.designs",
    "stochastics.transposition.assembler",
    "stochastics.transposition.rate",
    "stochastics.transposition.basin_parent",
    "stochastics.transposition.arrivals",
    "stochastics.transposition.analyzer",
    "stochastics.transposition.scaling",
    "stochastics.transposition.templates",
    "stochastics.frequency.fit",
    "stochastics.frequency.enums",
    "stochastics.frequency.sampler",
    "stochastics.frequency.record_length",
    "stochastics.frequency.tabular",
    "stochastics.frequency.expected",
    "stochastics.frequency.curve",
    "stochastics.frequency.supplied",
    "stochastics.frequency.arf_table",
    "stochastics.frequency.duration",
    "stochastics.frequency",
    "stochastics.frequency.atlas14",
    "stochastics.frequency.areal",
    "stochastics.frequency.huc2",
    "stochastics.frequency.curves",
    "stochastics.frequency.curves_model",
    "stochastics.frequency.extraction",
    "stochastics.frequency.views",
    "stochastics.frequency.facades",
    "stochastics.frequency.arf",
    "stochastics.frequency.regional",
    "stochastics.frequency.ghcn_regional",
    "stochastics.frequency.dst",
    "stochastics.frequency.design_storms",
    "stochastics.transposition.storm_selection",
    # The fragility and system-response curves and their readers.
    "stochastics.fragility",
    "stochastics.fragility.curves",
    "stochastics.fragility.readers",
    "stochastics.recipe.fragility",
    "stochastics.apply.fragility",
    # The data plane inherited from the predecessor data plane: the geometry front end, the archive and the catalog modules.
    "stochastics.geometry.spatial",
    "stochastics.gridded",
    "stochastics.gridded.aorc",
    "stochastics.gridded.cache",
    "stochastics.gridded.fetch",
    "stochastics.gridded.s3",
    "stochastics.gridded.conventions",
    "stochastics.gridded.decode",
    "stochastics.gridded.stamps",
    "stochastics.gridded.accumulate",
    "stochastics.gridded.placement",
    "stochastics.gridded.decluster",
    "stochastics.gridded.candidates",
    "stochastics.gridded.scan_geometry",
    "stochastics.gridded.index_kernel",
    "stochastics.gridded.manifest",
    "stochastics.gridded.mirror.geometry",
    "stochastics.gridded.mirror.stats",
    "stochastics.gridded.mirror.ranking",
    "stochastics.gridded.mirror.extract",
    "stochastics.gridded.scan",
    "stochastics.gridded.products",
    "stochastics.gridded.assemble",
    "stochastics.gridded.quality",
    "stochastics.gridded.basin_geometry",
    "stochastics.gridded.basin_partition",
    "stochastics.gridded.basin_reader",
    "stochastics.gridded.basin",
    "stochastics.gridded.storms",
    "stochastics.gridded.basin_series",
    "stochastics.gridded.pot",
    "stochastics.gridded.maximum",
    "stochastics.gridded.catalog_diagnostics",
    "stochastics.gridded.catalog_exposure",
    "stochastics.gridded.temperature",
    "stochastics.catalog",
    "stochastics.catalog.storm",
    "stochastics.catalog.catalog",
    "stochastics.catalog.blob",
    "stochastics.catalog.temperature",
    "stochastics.catalog.readers",
    "stochastics.catalog.stratification",
    "stochastics.catalog.bootstrap",
    "stochastics.catalog.seasonal",
    "stochastics.results",
    "stochastics.sampling.parent",
    "stochastics.sampling.events",
    "stochastics.sampling.annual",
    "stochastics.sampling.cells",
    "stochastics.sampling.site_mixture",
    "stochastics.transposition.importance",
    "stochastics.recipe.importance",
    "stochastics.recipe.cells",
    "stochastics.chains",
    "stochastics.chains.block_length",
    "stochastics.chains.record",
    "stochastics.chains.season",
    "stochastics.chains.sampler",
    # The record readers that feed the chains.
    "stochastics.records",
    "stochastics.records.series",
    "stochastics.records.aorc",
    "stochastics.records.nwis",
    "stochastics.records.ghcn",
    "stochastics.records.tables",
    "stochastics.records.align",
    "stochastics.records.pool_duration",
    "stochastics.records.seasonality",
    "stochastics.sampling.pattern_pairing",
    "stochastics.sampling.parent_strata",
    "stochastics.sampling.products",
    "stochastics.sampling.stratify",
    "stochastics.uncertainty.uq",
    "stochastics.uncertainty.products",
    # The rainfall-uncertainty classes: the observation history, the exact curve, the resamplers, the Beta
    # intervals and the fitted parent.
    "stochastics.catalog.observation",
    "stochastics.uncertainty.exact_curve",
    "stochastics.uncertainty.bootstrap",
    "stochastics.uncertainty.jackknife",
    "stochastics.uncertainty.laws",
    "stochastics.uncertainty.batched",
    "stochastics.uncertainty.smaller_sample",
    "stochastics.uncertainty.beta_intervals",
    "stochastics.uncertainty.fitted_parent",
    "stochastics.uncertainty.erl",
    "stochastics.uncertainty.parent_band",
    # The event recipe and the routed responses.
    "stochastics.recipe",
    "stochastics.recipe.schema",
    "stochastics.recipe.model",
    "stochastics.recipe.parquet",
    "stochastics.recipe.slices",
    "stochastics.recipe.views",
    "stochastics.recipe.sst",
    "stochastics.recipe.parametric",
    "stochastics.recipe.chain_drivers",
    "stochastics.recipe.options",
    "stochastics.recipe.study",
    "stochastics.recipe.secondaries",
    "stochastics.recipe.point_table",
    "stochastics.recipe.sampling_plan",
    "stochastics.responses",
    "stochastics.responses.model",
    "stochastics.responses.parquet",
    "stochastics.responses.join",
    "stochastics.responses.legacy",
    # The HEC-HMS text formats.
    "stochastics.exports.hms_gage",
    "stochastics.exports.hms_grid",
    "stochastics.exports.hms_met",
    "stochastics.exports.storms_csv",
    # The frequency-curve post-processor.
    "stochastics.postprocess",
    "stochastics.postprocess.table",
    "stochastics.postprocess.survival",
    "stochastics.postprocess.grids",
    "stochastics.postprocess.errors",
    "stochastics.postprocess.measures",
    "stochastics.postprocess.assemble",
    "stochastics.postprocess.uncertainty",
    "stochastics.postprocess.uncertainty.ensemble",
    "stochastics.postprocess.uncertainty.bootstrap",
    "stochastics.postprocess.uncertainty.enforce",
    "stochastics.postprocess.uncertainty.beta",
    "stochastics.postprocess.uncertainty.rate",
    "stochastics.postprocess.uncertainty.jackknife",
    "stochastics.postprocess.distribution",
    "stochastics.postprocess.diagnostics",
    "stochastics.postprocess.results",
    "stochastics.cli.postprocess",
    # The writers for the formats other models read.
    "stochastics.exports.dss",
    "stochastics.exports.rainyday",
    "stochastics.exports.stac",
    "stochastics.exports.thumbnails",
    # Isopercentile normalization.
    "stochastics.normalization",
    "stochastics.normalization.isopercentile",
    "stochastics.normalization.raster",
    # The curve comparison (an importance run against its naive run).
    "stochastics.postprocess.compare",
    # The files other FFRD plugins read.
    "stochastics.recipe.basin_files",
    "stochastics.exports.ffrd",
    "stochastics.recipe.parameter_sets",
    # Moving a study to another folder or volume.
    "stochastics.study.relocate",
    # The full-uncertainty extras and the observed-maximum overlay.
    "stochastics.postprocess.traces",
    "stochastics.postprocess.overlay",
    # The study and frequency commands.
    "stochastics.cli.study",
    "stochastics.cli.frequency",
    # Storm totals far above their neighbours (the QA/QC step's isolated-total rule).
    "stochastics.study.sst_steps.isolated_totals",
    # Packages and modules registered with an explicit __all__ for the documentation.
    "stochastics.gridded.mirror",
    "stochastics.cli",
    "stochastics.exports",
    "stochastics.recipe.watershed",
    "stochastics.sampling",
    "stochastics.sampling.jobs",
    "stochastics.sampling.plan",
    "stochastics.study.report",
    "stochastics.study.sst_steps.catalog_build",
    "stochastics.study.sst_steps.normalized_catalog",
    "stochastics.study.sst_steps.parametric",
    "stochastics.study.sst_steps.temperature_record",
    "stochastics.transposition.threshold",
    "stochastics.uncertainty",
)
"""Modules whose ``__all__`` lists public objects."""

OPTIONAL_DEPENDENCIES: dict[str, str] = {
    "stochastics.gridded": "scipy",
    "stochastics.gridded.basin_geometry": "zstandard",
    "stochastics.gridded.basin_partition": "shapely",
    "stochastics.gridded.basin_reader": "zstandard",
    "stochastics.gridded.basin": "zstandard",
    "stochastics.gridded.storms": "zstandard",
    "stochastics.gridded.basin_series": "zstandard",
    "stochastics.gridded.pot": "zstandard",
    "stochastics.gridded.catalog_diagnostics": "pyarrow",
    "stochastics.results": "pyarrow",
    "stochastics.gridded.decode": "zstandard",
    "stochastics.gridded.stamps": "zstandard",
    "stochastics.gridded.placement": "scipy",
    "stochastics.gridded.candidates": "pyarrow",
    "stochastics.gridded.scan_geometry": "zstandard",
    "stochastics.gridded.index_kernel": "zstandard",
    "stochastics.gridded.mirror": "rioxarray",
    "stochastics.gridded.mirror.geometry": "rioxarray",
    "stochastics.gridded.mirror.stats": "rasterio",
    "stochastics.gridded.mirror.ranking": "pyarrow",
    "stochastics.gridded.mirror.extract": "zstandard",
    "stochastics.gridded.scan": "pyarrow",
    "stochastics.gridded.products": "pyarrow",
    "stochastics.cli.gridded": "zstandard",
    "stochastics.cli.catalog": "zstandard",
    "stochastics.cli.basin": "zstandard",
    "stochastics.cli": "zstandard",
    "stochastics.gridded.manifest": "pyarrow",
    "stochastics.recipe.parquet": "pyarrow",
    "stochastics.recipe.views": "pyarrow",
    "stochastics.recipe.sst": "pyarrow",
    "stochastics.recipe.parametric": "pyarrow",
    "stochastics.responses.parquet": "pyarrow",
    "stochastics.postprocess.results": "pyarrow",
    "stochastics.postprocess.diagnostics": "pyarrow",
}
"""Public modules that import an optional package at load time; the gate skips them when it is absent."""

ENFORCED_CHECKS = frozenset({
    "GL02", "GL03", "GL05", "GL06", "GL07", "GL08", "GL09", "GL10",
    "SS01", "SS02", "SS03", "SS04", "SS05", "SS06",
    "PR01", "PR02", "PR03", "PR04", "PR05", "PR06", "PR07", "PR08", "PR09", "PR10",
    "RT01", "RT02", "RT03", "RT04", "RT05",
    "YD01",
})
"""numpydoc checks that fail the build. GL01 is excluded because the house style starts the
summary on the opening line; ES01, SA01 and EX01 are not global requirements (EX01 is
enforced for ``EXAMPLES_REQUIRED``)."""

EXAMPLES_REQUIRED = frozenset({
    "stochastics.geometry.grid.Grid",
    "stochastics.geometry.polygon.Polygon",
    "stochastics.geometry.polygon.Ring",
    "stochastics.geometry.mask.CellWeightMask",
    "stochastics.geometry.rasterize.rasterize",
    "stochastics.geometry.placements.valid_placements",
    "stochastics.geometry.lens.circle_intersection_area",
    "stochastics.geometry.index_grid.index_rings",
    "stochastics.geometry.index_grid.fractional_kernel",
    "stochastics.catalog.storm.CatalogStorm",
    "stochastics.catalog.catalog.StormCatalog",
    "stochastics.catalog.catalog.make_grid",
    "stochastics.catalog.catalog.make_storm",
    "stochastics.catalog.catalog.make_catalog",
    "stochastics.catalog.readers.read_wkb_polygon",
    "stochastics.catalog.blob.data_validity_fingerprint",
    "stochastics.frequency.ensemble.ParameterEnsemble",
    "stochastics.frequency.design_storms.standard_storm",
    "stochastics.frequency.design_storms.nest_with_ddf",
    "stochastics.transposition.storm_selection.select_historic_storms",
    "stochastics.transposition.storm_selection.select_diverse_storms",
    "stochastics._dotnet.format_g17",
    "stochastics.transposition.kernels.ResponseKernels",
    "stochastics.transposition.enumeration.TranspositionEnumeration",
    "stochastics.transposition.depth_table.TranspositionDepthTable",
    "stochastics.transposition.patterns.find_peak",
})
"""Entry points whose docstrings must include an Examples section."""

SPHINX_ROLE = re.compile(r":(func|class|meth|mod|attr|obj|data|exc|ref):")
"""Sphinx cross-reference roles, which the documentation site does not render."""

PLANNING_LABEL = re.compile(
    r"(?i:\b(?:phases?|sessions?|tasks?|decisions?)[ -]?\d+[a-z]?\b)|\bS\d+\b|\b1[01][a-i]\b"
    r"|\bA-S\d+\b|\bA-G\b|\bB-[A-Z]+\d+\b|(?i:\bdecisions?\s+D\d+\b)|\bD[1-9]\b"
    r"|\b[IJ]\d{1,2}\b|\bG\d\b|(?i:\btoys? \d+\b)")
"""Planning labels public text never cites: phase, session, task and decision numbers (any case), the
short session (``S`` and digits, upper case, so an ``s3://`` URL scheme is not one) and phase-letter forms,
the development-session codes (``A-S`` and ``B-`` codes) and decision labels (``decision D`` and a digit, or
the bare code), and invariant, gate and toy labels of a design note (``I`` or ``J`` and digits, ``G`` and one
digit, ``toy`` and a number); ``tests/test_public_labels.py`` refuses the same codes in every public file."""

_G6 = ("G6 names the study's anchor-matched arrival-rate estimator (lambda_T = -ln(1 - 1/T) / S(Q_T) at the record's "
       "Weibull anchors), the g6 column of its tables; it is not a planning label.")

DOCSTRING_TEXT_ALLOWLIST: dict[tuple[str, str], str] = {
    ("stochastics/study/sst_steps/bootstrap.py:<module>", "G6"): _G6,
    ("stochastics/study/sst_steps/bootstrap.py:replicate_rate", "G6"): _G6,
    ("stochastics/study/sst_steps/links.py:<module>", "G6"): _G6,
    ("stochastics/study/sst_steps/links.py:AnnualLink.anchor_rate", "G6"): _G6,
    ("stochastics/study/sst_steps/links.py:AnnualLink", "G6"): _G6,
    ("stochastics/study/sst_steps/measure.py:<module>", "G6"): _G6,
    ("stochastics/study/sst_steps/measure.py:count_law_rates", "G6"): _G6,
    ("stochastics/study/sst_steps/measure.py:fit_weights_and_rates", "G6"): _G6,
    ("stochastics/study/sst_steps/tables.py:<module>", "G6"): _G6,
    ("stochastics/study/sst_steps/tables.py:resolve", "G6"): _G6,
    ("stochastics/study/sst_steps/tables.py:write_anchor_sets", "G6"): _G6,
    ("stochastics/study/sst_steps/tables.py:write_lambda", "G6"): _G6,
}
"""Accepted matches of ``SPHINX_ROLE`` or ``PLANNING_LABEL``, keyed by ``(location, matched
text)`` exactly as the text check reports them, each mapped to a comment explaining why the
text is acceptable."""


def _is_public_member(member: object) -> bool:
    """Return True for a function, classmethod, staticmethod or property with a getter."""
    if inspect.isfunction(member) or isinstance(member, (classmethod, staticmethod)):
        return True
    return isinstance(member, property) and member.fget is not None


def _module_available(module_name: str) -> bool:
    """Return True unless the module needs an optional package that is not installed."""
    dependency = OPTIONAL_DEPENDENCIES.get(module_name)
    return dependency is None or importlib.util.find_spec(dependency) is not None


def _own(obj: object) -> bool:
    """Return True for an object the package defines; re-exported ``pynumerics`` wrappers are gated there."""
    return str(getattr(obj, "__module__", "")).split(".")[0] == "stochastics"


def _public_object_names() -> list[str]:
    """Return the importable qualified names of every public function, class and class member."""
    names: set[str] = set()
    for module_name in PUBLIC_MODULES:
        if not _module_available(module_name):
            continue
        module = importlib.import_module(module_name)
        for name in module.__all__:
            obj = getattr(module, name)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)) or not _own(obj):
                continue
            qualified = f"{obj.__module__}.{obj.__qualname__}"
            names.add(qualified)
            if inspect.isclass(obj):
                for member_name, member in vars(obj).items():
                    if not member_name.startswith("_") and _is_public_member(member):
                        names.add(f"{qualified}.{member_name}")
    return sorted(names)


def _enforced_errors(qualified_name: str) -> list[str]:
    """Return formatted enforced numpydoc errors for one object."""
    result = numpydoc_validate.validate(qualified_name)
    return [f"{code}: {message}" for code, message in result["errors"] if code in ENFORCED_CHECKS]


def _joined(prefix: str, name: str) -> str:
    """Return a dotted name extended by one more part."""
    return f"{prefix}.{name}" if prefix else name


def _collect_docstrings(node: ast.AST, prefix: str, label: str, found: list[tuple[str, str]]) -> None:
    """Append ``(location, text)`` for the docstrings in a syntax-tree node and everything under it."""
    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        text = ast.get_docstring(node, clean=False)
        if text:
            found.append((f"{label}:{prefix or '<module>'}", text))
    for field in ("body", "orelse", "finalbody"):
        statements = getattr(node, field, None)
        if not isinstance(statements, list):
            continue
        for before, after in itertools.pairwise(statements):
            if (isinstance(before, (ast.Assign, ast.AnnAssign)) and isinstance(after, ast.Expr)
                    and isinstance(after.value, ast.Constant) and isinstance(after.value.value, str)):
                target = before.targets[0] if isinstance(before, ast.Assign) else before.target
                found.append((f"{label}:{_joined(prefix, ast.unparse(target))}", after.value.value))
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            _collect_docstrings(child, _joined(prefix, child.name), label, found)
        else:
            _collect_docstrings(child, prefix, label, found)


def _source_docstrings(module_name: str) -> list[tuple[str, str]]:
    """Return ``(location, text)`` for every docstring in the source files behind a public module."""
    module = importlib.import_module(module_name)
    files = {Path(inspect.getfile(module)).resolve()}
    for name in getattr(module, "__all__", []):
        obj = getattr(module, name)
        if (inspect.isfunction(obj) or inspect.isclass(obj)) and _own(obj):
            files.add(Path(inspect.getfile(inspect.unwrap(obj))).resolve())
    root = Path(inspect.getfile(importlib.import_module("stochastics"))).resolve().parent.parent
    found: list[tuple[str, str]] = []
    for path in sorted(files):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        _collect_docstrings(tree, "", path.relative_to(root).as_posix(), found)
    return found


@pytest.mark.parametrize("qualified_name", _public_object_names())
def test_public_docstring_is_complete(qualified_name: str) -> None:
    """Every public object passes the enforced numpydoc checks."""
    problems = _enforced_errors(qualified_name)
    assert not problems, f"{qualified_name}:\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("qualified_name", sorted(EXAMPLES_REQUIRED))
def test_entry_point_has_examples(qualified_name: str) -> None:
    """Primary entry points show usage in an Examples section."""
    result = numpydoc_validate.validate(qualified_name)
    codes = {code for code, _ in result["errors"]}
    assert "EX01" not in codes, f"{qualified_name} needs an Examples section."


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_public_module_has_docstring_and_all(module_name: str) -> None:
    """Every public module explains its purpose and declares its public names."""
    if not _module_available(module_name):
        pytest.skip(f"{module_name} needs {OPTIONAL_DEPENDENCIES[module_name]}, which is not installed.")
    module = importlib.import_module(module_name)
    assert module.__doc__ and module.__doc__.strip(), f"{module_name} has no module docstring."
    assert isinstance(module.__all__, list) and module.__all__, f"{module_name} declares no __all__."


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_docstrings_cite_no_sphinx_roles_or_planning_labels(module_name: str) -> None:
    """Docstrings behind a public module use no Sphinx roles and cite no planning labels."""
    if not _module_available(module_name):
        pytest.skip(f"{module_name} needs {OPTIONAL_DEPENDENCIES[module_name]}, which is not installed.")
    problems = [
        f"{location}: {match.group(0)!r}"
        for location, text in _source_docstrings(module_name)
        for pattern in (SPHINX_ROLE, PLANNING_LABEL)
        for match in pattern.finditer(text)
        if (location, match.group(0)) not in DOCSTRING_TEXT_ALLOWLIST
    ]
    assert not problems, "Sphinx roles or planning labels in docstrings:\n  " + "\n  ".join(problems)


def test_docstring_text_allowlist_entries_give_reasons() -> None:
    """Every accepted match in ``DOCSTRING_TEXT_ALLOWLIST`` explains why the text is acceptable."""
    unexplained = [key for key, reason in DOCSTRING_TEXT_ALLOWLIST.items() if not reason.strip()]
    assert not unexplained, f"Allowlist entries without an explanation: {unexplained}"
