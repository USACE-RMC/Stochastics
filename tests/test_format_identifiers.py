"""The format-identifier gate: every persisted identifier the package writes, byte for byte.

Contract identifiers, metadata keys, manifest and cache names, generator names, the event-id context
and the binding magic are file formats (contracts Section 0): a reader compares them byte for byte, so
a changed identifier is a new format. The gate scans every string constant of the package source
(docstrings excluded) and compares it with ``STOCHASTICS`` exactly: every whitespace-free constant beginning
with ``stochastics`` is a persisted identifier of this package's own contracts, each with its contract section, or
one of the few names that are never written into a file (the ``importlib`` package name, the HTTP User-Agent prefix
and the worker thread names).

A second check refuses the names of the projects this package grew out of anywhere in the package source or its
bundled data, docstrings included, so no writer can emit them.

A new persisted identifier is added to its set deliberately, with its contract section.
"""
import ast
from pathlib import Path

import stochastics

PACKAGE = Path(stochastics.__file__).resolve().parent

STOCHASTICS = frozenset({
    "stochastics.sampling-diagnostics",  # water-year cell weight diagnostics 1.0 (Section 44)
    "stochastics.site-mixture.v1",  # the site-mixture proposal identity stream (stochastics.sampling.site_mixture)
    "stochastics.sampling.plan",  # opt-in fixed sampling assignments 1.0
    "stochastics.sampling.job-assignments",  # plan-owned seeds.json job mapping 1.0
    "stochastics-plan-v1",  # explicit-plan recipe stream layout
    "stochastics-single-pass-v1",  # single-pass recipe stream layout (Section 30)
    "stochastics-full-uncertainty-v1",  # outer-realization recipe stream layout (Section 30)
    "stochastics.forcing.materialized",  # standalone forcing contract (Section 41)
    "stochastics_metadata",  # NetCDF canonical manifest attribute (Section 41.4)
    "stochastics_fingerprint",  # NetCDF content identity attribute (Section 41.4)
    "stochastics:content_sha256",  # STAC asset semantic identity (Section 41.4)
    "stochastics:event_index",  # STAC original event index (Section 41.4)
    "stochastics:recipe_fingerprint",  # STAC original recipe identity (Section 41.4)
    "stochastics:sources",  # STAC original source hashes (Section 41.4)
    "stochastics:unit_table_fingerprint",  # STAC field unit identity (Section 41.4)
    "stochastics:units",  # STAC physical units (Section 41.4)
    "stochastics:variable",  # STAC physical variable (Section 41.4)
    "stochastics",  # the prepared kernels cache's generator (Section 23) and the version key of scan year summaries
    "stochastics.gridded.storms",  # the pattern-template producer (Section 24)
    "stochastics.gridded.basin-partition",  # the reconciled sub-basin partition report (basin-forcing contracts)
    "stochastics.gridded.basin-series",  # the hourly AORC basin series (basin-forcing contracts)
    "stochastics.storm-catalog.v1",  # the content-fingerprint stream (Section 0.1)
    "stochastics.storm-catalog.rainfall.v1",  # the rainfall-fingerprint stream (Section 0.1)
    "stochastics.enumerated-depth-stratification.v1",  # the stratification fingerprint stream (Section 0.1)
    "stochastics.event.v1",  # the event identity stream (Section 0.1)
    "stochastics.catalog.temperature.v1",  # the temperature fingerprint magic of a 2.0 catalog blob (Section 9.8)
    "stochastics.domain.transposition-domain",  # the transposition-domain GeoJSON 1.0 (Section 38)
    "stochastics.domain-build",  # the domain-build record 1.0 of a SLAM or GROW domain (region.build.record, recipe.study)
    "stochastics.forcing-units",  # the standalone forcing-unit table (Section 32.1)
    "stochastics.forcing.forced-storms",  # the forced-storms record beside a catalog blob (Section 36)
    "stochastics.fragility.response-curve",  # the response-curve record 1.0
    "stochastics.frequency.arf-table",  # the bundled areal-reduction table (Section 27)
    "stochastics.ic-window/1.2",  # the seasonal-kernel window fingerprint context (Section 30.11)
    "stochastics.state-pool/1.0",  # the drawn-storm state pool fingerprint context (Section 30.11)
    "stochastics.frequency.curve",  # the frequency curve 1.0 (Section 26)
    "stochastics.frequency.regional-screening",  # the regional precipitation-frequency screening 1.0
    "stochastics.frequency.regional-curve",  # the GHCN-Daily regional curve record 1.0 (ghcn_regional)
    "stochastics.frequency.regional-gages",  # the GHCN-Daily regional curve's gauge list 1.0 (ghcn_regional)
    "stochastics.frequency.tabular",  # the supplied magnitude table 1.0 (Section 26.1)
    "stochastics.frequency.atlas14-temporal-cache",  # the Atlas 14 temporal-distribution cache manifest 1.0
    "stochastics.frequency.nrcs-distributions",  # a pinned NRCS 24-hour distribution table 1.0
    "stochastics.frequency.design_storms",  # the producer of design-storm pattern templates
    "stochastics.normalization.isopercentile",  # the isopercentile normalization record 2.0 (Section 37)
    "stochastics.numerics.parameter-ensemble",  # the parameter ensemble 1.0 (Section 25)
    "stochastics.pattern-summary",  # the standalone pattern summary (Section 32.2)
    "stochastics.pattern.v1",  # prepared rainfall grid content framing (Section 30.7)
    "stochastics.patterns",  # the standalone prepared-patterns archive (Section 33)
    "stochastics.patterns.array.v1",  # the context of that archive's array content stream (Section 33)
    "stochastics.prepared-kernels.v1",  # the prepared kernels cache's binding magic (Section 23)
    "stochastics.random-slots",  # the standalone random-slot declaration (Section 32.3)
    "stochastics.records.flood-seasonality",  # flood seasonality from a daily flow record 1.0
    "stochastics.records.pool-duration",  # starting-pool duration from a daily pool record 1.0
    "stochastics.recipe",  # the event recipe (Section 30)
    "stochastics.recipe.slice-index",  # the slice index of a cloud-compute plan (Section 30.10)
    "stochastics.recipe.stored-point-mean",  # exact expected-curve document (Section 30.9)
    "stochastics.recipe.stored-point-table",  # exact native median document (Section 30.9)
    "stochastics.recipe.study.regional-z",  # the named stream of the regional parent's Z simulations, never written
    "stochastics.recipe.study-recipe",  # the composed study recipe's configuration record (Section 51)
    "stochastics.recipe.table.v1",  # the context of the recipe tables' canonical content stream (Section 30.7)
    "stochastics.responses",  # the routed responses (Section 31)
    "stochastics.transposition.arrival-rate-calibration",  # the arrival-rate calibration 1.0 (Section 39)
    "stochastics.transposition.depth-table",  # the pair depth table cache 1.0 (Section 43)
    "stochastics.transposition.exact-pairs",  # the exact-pair cache 1.0 (Section 43.4)
    "stochastics.transposition.pattern-templates",  # the pattern templates 1.0 (Section 24)
    "stochastics.transposition.patterns",  # the pattern-template producer (Section 24)
    "stochastics.transposition.prepared-kernels",  # the prepared kernels cache 1.3 (Section 23)
    "stochastics-postprocess-v1",  # the frequency-curve results 1.3 method_version (Section 12)
    "stochastics.results.response-distribution",  # the single-quantile response distribution 1.0
    "stochastics.frequency",  # importlib package name: resources and the source digest, never written
    "stochastics/",  # the HTTP User-Agent prefix, never written
    "stochastics-fft",  # worker thread name prefixes and names, never written
    "stochastics-scan-memory",
    "stochastics-scan-year",
    "stochastics-storm-stats",
    "stochastics.grow-region",  # the grown-domain region 1.0 (region.npz, sst_steps.domain; contracts Section 45)
    "stochastics.domain.grow.exceedances",
    "stochastics.study.sst_steps",  # the POT stages' code digest: the module names it hashes (study.sst_steps.pot_stamps)
    "stochastics.gridded.aorc",
    "stochastics.gridded.cache",
    "stochastics.gridded.mirror.extract",
    "stochastics.postprocess.curve-comparison",  # the curve comparison 1.0 (Section 53)
    "stochastics.postprocess.realization-curves",  # the realization curves 1.0 (Section 54)
    "stochastics.postprocess.empirical-overlay",  # the empirical annual-maximum overlay 1.0 (Section 55)
    "stochastics.hms.storms-table",  # the HEC-HMS storms table 1.0, recorded in its sidecar (Section 49)
    "stochastics-forcing",  # a persisted contract or generator identifier
    "stochastics-rainfall-product-v1",  # a persisted contract or generator identifier
    "stochastics.forcing.",  # a persisted contract or generator identifier
    "stochastics.forcing.blob",  # a persisted contract or generator identifier
    "stochastics.forcing.candidates",  # a persisted contract or generator identifier
    "stochastics.forcing.catalog-blob",  # a persisted contract or generator identifier
    "stochastics.forcing.chunk-cache",  # a persisted contract or generator identifier
    "stochastics.forcing.event-manifest",  # a persisted contract or generator identifier
    "stochastics.forcing.hourly-flags",  # a persisted contract or generator identifier
    "stochastics.forcing.scan",  # a persisted contract or generator identifier
    "stochastics.forcing.scan-checkpoint",  # a persisted contract or generator identifier
    "stochastics.forcing.scan-geometry",  # a persisted contract or generator identifier
    "stochastics.forcing.shg-sampling-map",  # a persisted contract or generator identifier
    "stochastics.forcing.stats-checkpoint",  # a persisted contract or generator identifier
    "stochastics.frequency.atlas14-cache",  # a persisted contract or generator identifier
    "stochastics.frequency.atlas14-curve",  # a persisted contract or generator identifier
    "stochastics.frequency.cells",  # a persisted contract or generator identifier
    "stochastics.frequency.ddf-table",  # a persisted contract or generator identifier
    "stochastics.frequency.ddf-view",  # a persisted contract or generator identifier
    "stochastics.frequency.frequency-plot",  # a persisted contract or generator identifier
    "stochastics.frequency.tabular-results",  # a persisted contract or generator identifier
    "stochastics.results.frequency-curves",  # a persisted contract or generator identifier
    "stochastics.sst.annual-maxima",  # a persisted contract or generator identifier
    "stochastics.sst.events",  # a persisted contract or generator identifier
    "stochastics.sst.parent-events",  # a persisted contract or generator identifier
    "stochastics.sst.preparation",  # a persisted contract or generator identifier
    "stochastics.state-record",  # a persisted contract or generator identifier
    "stochastics.study.sst_steps.atlas14",  # a study step's generator name
    "stochastics.study.sst_steps.bootstrap",  # a study step's generator name
    "stochastics.study.sst_steps.catalog",  # a study step's generator name
    "stochastics.study.sst_steps.climatology",  # a study step's generator name
    "stochastics.study.sst_steps.erl",  # a study step's generator name
    "stochastics.study.sst_steps.grids",  # a study step's generator name
    "stochastics.study.sst_steps.met",  # a study step's generator name
    "stochastics.study.sst_steps.normal",  # a study step's generator name
    "stochastics.study.sst_steps.parent",  # a study step's generator name
    "stochastics.study.sst_steps.pot_build",  # a study step's generator name
    "stochastics.study.sst_steps.qaqc",  # a study step's generator name
    "stochastics.study.sst_steps.record",  # a study step's generator name
    "stochastics.study.sst_steps.stack",  # a study step's generator name
    "stochastics.study.sst_steps.tables",  # a study step's generator name
})
"""The ``stochastics`` constants of the package: persisted identifiers and the unwritten names."""

RETIRED = frozenset({"cc-per-event", "cc_seeds", "cc_event", "cc-seeds"})
"""The identifiers of the retired per-event cloud-compute layout (Section 30.10): never written again, never reused
for another meaning; a reader refuses a recipe naming the layout, non-null ``cc_seeds`` or a ``cc_event`` record."""

RETIRED_HOMES = frozenset({"recipe/schema.py", "recipe/model.py"})
"""The only source files that may name a retired identifier: the registry that lists them and the reader that refuses
them (and writes the always-null ``cc_seeds`` field)."""

FORMER_NAMES = ("hydro" + "forcing", "hydro" + "logics", "pyh" + "cat", ("ydro" + "logics").encode().hex())
"""The names of the projects this package grew out of, a short form and a name written in hexadecimal (assembled so
this file does not carry them), which no source file or bundled data file may contain."""


def _constants() -> set[str]:
    """Return every whitespace-free string constant of the package source outside docstrings."""
    return {value for values in _constants_by_file().values() for value in values}


def _constants_by_file() -> dict[str, set[str]]:
    """Return the whitespace-free string constants outside docstrings of each package source file."""
    by_file: dict[str, set[str]] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        found: set[str] = set()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                      if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                      and node.body and isinstance(node.body[0], ast.Expr)
                      and isinstance(node.body[0].value, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and id(node) not in docstrings:
                value = node.value.decode("latin-1") if isinstance(node.value, bytes) else node.value
                if isinstance(value, str) and value and not any(ch.isspace() for ch in value):
                    found.add(value)
        by_file[path.relative_to(PACKAGE).as_posix()] = found
    return by_file


def test_stochastics_identifiers_are_byte_identical() -> None:
    # Arrange
    constants = _constants()

    # Act
    found = {value for value in constants if value.startswith("stochastics")}

    # Assert
    assert found - STOCHASTICS == set(), "new or changed stochastics identifiers"
    assert STOCHASTICS - found == set(), "stochastics identifiers removed or renamed"


def test_no_source_or_data_file_names_the_former_package() -> None:
    # Arrange
    files = sorted(path for path in PACKAGE.rglob("*") if path.is_file() and "__pycache__" not in path.parts)

    # Act
    offenders = [str(path.relative_to(PACKAGE)) for path in files
                 if any(name.encode("ascii") in path.read_bytes().lower() for name in FORMER_NAMES)]

    # Assert
    assert offenders == []


def test_bundled_areal_reduction_table_names_its_contract() -> None:
    # Arrange
    text = (PACKAGE / "frequency" / "data" / "nureg_cr7271_arf.json").read_text(encoding="utf-8")

    # Act / Assert
    assert '"contract": "stochastics.frequency.arf-table"' in text


def test_retired_identifiers_live_only_in_their_registry_and_reader() -> None:
    # Arrange
    from stochastics.recipe.schema import RETIRED_IDENTIFIERS, RETIRED_STREAM_LAYOUTS, STREAM_LAYOUTS

    # Act
    homes = {name for name, values in _constants_by_file().items() if values & RETIRED}

    # Assert: listed once, refused by the reader, never written as a layout and never reused elsewhere.
    assert set(RETIRED_IDENTIFIERS) == RETIRED
    assert set(RETIRED_STREAM_LAYOUTS) <= RETIRED and not set(STREAM_LAYOUTS) & RETIRED
    assert homes <= RETIRED_HOMES, sorted(homes - RETIRED_HOMES)
