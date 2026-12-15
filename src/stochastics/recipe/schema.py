"""The vocabulary of the event recipe (contract ``stochastics.recipe`` 1.0): identifiers, enumerations, columns.

Every name a recipe writes is defined here once: the contract identifier and version, the designs, modes,
weight scopes, normalizations and stream layouts of the manifest, the event status codes, and the column
schemas of each member table (the event chunks with their per-design column groups, the realization, strata
and chain tables, and the pattern-summary, forcing-unit and random-slot tables the recipe was decided against).
"""

from __future__ import annotations

from enum import IntEnum

from stochastics._enum import ValueEnumType
from stochastics.recipe._columns import ColumnSpec

__all__ = [
    "ANCHOR_YEAR",
    "CHAIN_COLUMNS",
    "CORE_COLUMNS",
    "DESIGNS",
    "DESIGN_REQUIRED_COLUMNS",
    "DESIGN_WEIGHT_SCOPES",
    "DRIVER_SOURCES",
    "EVENT_CADENCE_KU_COLUMNS",
    "EVENT_GROUP_COLUMNS",
    "EVENT_PREFIX_COLUMNS",
    "EventStatus",
    "MODES",
    "NORMALIZATIONS",
    "PATTERN_COLUMNS",
    "REALIZATION_COLUMNS",
    "REALIZATION_PREFIX_COLUMNS",
    "RECIPE_CONTRACT",
    "RECIPE_VERSION",
    "RECORD_READ_KINDS",
    "RETIRED_IDENTIFIERS",
    "RETIRED_STREAM_LAYOUTS",
    "SLOT_CADENCES",
    "SLOT_COLUMNS",
    "SLOT_KINDS",
    "SLOT_PREFIXES",
    "STRATA_COLUMNS",
    "STREAM_LAYOUTS",
    "UNIT_COLUMNS",
    "UNIT_KINDS",
    "UNIT_SYSTEMS",
    "WEIGHT_SCOPES",
]

RECIPE_CONTRACT = "stochastics.recipe"
"""Contract identifier of the event recipe (contracts Section 29)."""

RECIPE_VERSION = "1.0"
"""The version written; readers accept major version 1 and ignore unknown columns and fields within it."""

ANCHOR_YEAR = 2001
"""The calendar year of event windows in the frequency recipes."""

DESIGNS = ("rainfall-frequency", "volume-frequency", "sst-uniform", "sst-enumerated-depth", "sst-parametric",
           "sst-iid", "sst-annual-maxima", "chain-continuous", "chain-inflow-events", "rainfall-single-quantile",
           "sst-site-mixture")
"""The sampling designs a recipe may declare (manifest ``design``). ``rainfall-single-quantile`` holds one event at
a fixed AEP per realization (the rainfall single-quantile design, an additive member of version 1);
``sst-site-mixture`` holds importance-sampled catalog pairs (``stochastics.transposition.importance``), routed
through their uniform-design view (``stochastics.recipe.importance.routing_recipe``)."""

MODES = ("PointEstimate", "Predictive", "FullUncertainty")
"""The simulation modes (manifest ``mode``)."""

WEIGHT_SCOPES = ("fixed-quota-event", "iid-event", "annual-maximum", "fixed-quota-annual", "nominal-year",
                 "fixed-aep-realization")
"""The weight scopes: the four of the sampling products (contracts Section 28) plus ``nominal-year`` and
``fixed-aep-realization`` (one fixed-AEP event per realization, every event of the run weighing ``1 / R``; the
weights of the whole run sum to one)."""

NORMALIZATIONS = ("self-normalized-within-stratum", "unnormalized")
"""The weight normalizations (as in the event manifest, contracts Section 10)."""

STREAM_LAYOUTS = ("stochastics-single-pass-v1", "stochastics-full-uncertainty-v1", "stochastics-plan-v1")
"""How each stream's per-event values were drawn (manifest ``seeds.stream_layout``)."""

RETIRED_STREAM_LAYOUTS = ("cc-per-event",)
"""Stream layouts a reader refuses (code ``retired-layout``) and no writer emits. ``cc-per-event`` gave every
cloud-compute event seeds of its own, so a cloud-compute run decided differently from the whole run; a run now
decides once at one master seed and is sliced for its event jobs (``stochastics.recipe.slices``)."""

RETIRED_IDENTIFIERS = ("cc-per-event", "cc_seeds", "cc_event", "cc-seeds")
"""Identifiers of the retired per-event layout, never reused for anything else: the layout, the manifest's seeds
field (always null now, kept so every fingerprint stays unchanged), the configuration record of one event's place
in its run, and the refusal code of its seeds."""

UNIT_SYSTEMS = ("USCustomary", "Metric")
"""The unit systems of the model grid declaration."""

DESIGN_WEIGHT_SCOPES: dict[str, tuple[str, ...]] = {
    "rainfall-frequency": ("fixed-quota-event",),
    "volume-frequency": ("fixed-quota-event",),
    "sst-uniform": ("fixed-quota-event",),
    "sst-enumerated-depth": ("fixed-quota-event",),
    "sst-site-mixture": ("fixed-quota-event",),
    "sst-parametric": ("fixed-quota-event", "fixed-quota-annual", "iid-event", "annual-maximum"),
    "sst-iid": ("iid-event",),
    "sst-annual-maxima": ("annual-maximum",),
    "chain-continuous": ("nominal-year",),
    "chain-inflow-events": ("nominal-year",),
    "rainfall-single-quantile": ("fixed-aep-realization",),
}
"""The weight scopes each design admits."""


class EventStatus(IntEnum, metaclass=ValueEnumType):
    """Event status codes of the recipe's ``status`` column.

    The two skip channels differ in how an assembler counts the event: a skipped mass joins no stratum, a
    skipped draw keeps its stratum membership for the variance.
    """

    ROUTE = 0
    """Route the event."""
    SKIPPED_MASS = 1
    """Not routed; the weight is non-exceeding mass outside every stratum (the frequency recipes' skip AEP)."""
    SKIPPED_DRAW = 2
    """Not routed; a sampled non-exceeding draw that keeps its stratum (storm transposition's minimum depth)."""
    ZERO_MASS = 3
    """Not routed and weightless (an empty band of a catalog bootstrap); the weight is zero."""


CORE_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("event_index", "int64"),
    ColumnSpec("realization_id", "int32"),
    ColumnSpec("event_in_realization", "int32"),
    ColumnSpec("stratum_id", "int32"),
    ColumnSpec("weight", "float64"),
    ColumnSpec("log_weight", "float64"),
    ColumnSpec("status", "int8"),
    ColumnSpec("month", "int8"),
    ColumnSpec("event_start", "int64"),
    ColumnSpec("year_id", "int32"),
    ColumnSpec("block_id", "int32"),
    ColumnSpec("draw_id", "string?"),
)
"""The columns every event chunk carries, in contract order."""

EVENT_GROUP_COLUMNS: dict[str, tuple[ColumnSpec, ...]] = {
    "magnitude": (ColumnSpec("nonexceedance", "float64"), ColumnSpec("magnitude", "float64"),
                  ColumnSpec("areal_factor", "float64"), ColumnSpec("target", "float64")),
    "pattern": (ColumnSpec("pattern_id", "int32"), ColumnSpec("scale_factor", "float64")),
    "sst": (ColumnSpec("storm_index", "int32"), ColumnSpec("placement_index", "int32"),
            ColumnSpec("multiplier", "float64"), ColumnSpec("raw_weight", "float64"),
            ColumnSpec("basin_average_depth", "float64"), ColumnSpec("pair_index", "int64")),
    "event_date": (ColumnSpec("driver_date", "int64"), ColumnSpec("driver_position", "int64"),
                   ColumnSpec("driver_source", "int8"), ColumnSpec("resampled_date", "int64"),
                   ColumnSpec("temperature_date", "int64")),
    "basin_file": (ColumnSpec("basin_file", "int32"),),
    "parameter_set": (ColumnSpec("parameter_set", "int32"),),
}
"""The named column groups of the event chunks, in contract order (each column optional unless the design
requires it). The ``event_date`` group is the coherent event date (contracts Section 30.11): the driver date D,
its position in a declared driver record, its source, the resampled date D' every record-read value of the
event is read at, and the day whose temperature record the event reads (contracts Section 30.15). The
``basin_file`` group is the HEC-HMS basin model of the event: its row in the basin index whose SHA-256 the inputs
record as ``basin_index_sha256`` (``stochastics.recipe.basin_files``, contracts Section 47), -1 on an unrouted row. The ``parameter_set`` group is the event's member of a small ensemble of calibrated parameter sets:
its index in the input ``parameter_set_labels`` (``stochastics.recipe.parameter_sets``), -1 on an unrouted row."""

DRIVER_SOURCES = {"synthetic": 0, "record": 1, "pattern": 2, "catalog": 3}
"""The ``driver_source`` codes of the ``event_date`` group."""

EVENT_CADENCE_KU_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("curve_row", "int32"),
    ColumnSpec("seasonality", "float64x12"),
    ColumnSpec("rate_scale", "float64"),
    ColumnSpec("lambda_basin", "float64"),
    ColumnSpec("multiplicities_ref", "int64"),
    ColumnSpec("ku_group", "int32"),
)
"""Realization-scoped values carried per event in ``Predictive`` recipes (the realization ARF is the magnitude
group's ``areal_factor``). ``ku_group`` names the knowledge-uncertainty draw an event belongs to: events of one
group share every realization-scoped value, and the post-processor groups a ``Predictive`` pass by it (never by a
value). It is required whenever a ``Predictive`` recipe carries another of these columns, a ``variant__`` column
or a realization-cadence slot column."""

SLOT_PREFIXES: dict[str, str] = {"u__": "uniform", "seed__": "seed", "pct__": "percentile", "row__": "row",
                                 "ic__": "initial-condition", "pool__": "record"}
"""Model-held column prefixes and the slot kind each requires. ``ic__`` carries a supplied initial-condition value
and ``pool__`` a record-read starting pool elevation, both read from a state record at the event's resampled date
(contracts Section 30.11)."""

EVENT_PREFIX_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("chain__", "int64"),
    ColumnSpec("u2__", "float64"),
    ColumnSpec("target__", "float64"),
    ColumnSpec("pattern_id__", "int32"),
    ColumnSpec("scale_factor__", "float64"),
    ColumnSpec("u__", "float64"),
    ColumnSpec("seed__", "int32"),
    ColumnSpec("pct__", "float64"),
    ColumnSpec("row__", "int32"),
    ColumnSpec("ic__", "float64"),
    ColumnSpec("pool__", "float64"),
    ColumnSpec("variant__", "int64"),
    ColumnSpec("diag__", "float64"),
    ColumnSpec("fragility_location__", "int32"),
)
"""Column families of the event chunks: chain references, copula-linked secondaries, model-held slots, record
variants (``Predictive``), diagnostics and the breach site a levee segment evaluates in the event's synthetic year
(``fragility_location__<segment>``, a site index in the segment's token order). A name is the prefix followed by a
non-empty role, token or slot."""

DESIGN_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "rainfall-frequency": ("nonexceedance", "magnitude", "areal_factor", "target", "pattern_id", "scale_factor"),
    "volume-frequency": ("nonexceedance", "magnitude", "areal_factor", "target", "pattern_id", "scale_factor"),
    "sst-uniform": ("storm_index", "placement_index", "multiplier", "raw_weight", "basin_average_depth"),
    "sst-enumerated-depth": ("storm_index", "placement_index", "multiplier", "raw_weight", "basin_average_depth"),
    "sst-site-mixture": ("storm_index", "placement_index", "multiplier", "raw_weight", "basin_average_depth"),
    "sst-parametric": ("storm_index", "placement_index", "multiplier", "basin_average_depth", "target"),
    "sst-iid": ("storm_index", "placement_index", "multiplier", "basin_average_depth", "pair_index"),
    "sst-annual-maxima": ("storm_index", "placement_index", "multiplier", "basin_average_depth", "pair_index"),
    "chain-continuous": (),
    "chain-inflow-events": (),
    "rainfall-single-quantile": ("nonexceedance", "magnitude", "areal_factor", "target", "pattern_id",
                                 "scale_factor"),
}
"""Event columns each design requires (the chain designs also require at least one ``chain__`` column)."""

REALIZATION_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("realization_id", "int32"),
    ColumnSpec("curve_row", "int32"),
    ColumnSpec("areal_factor", "float64"),
    ColumnSpec("seasonality", "float64x12"),
    ColumnSpec("rate_scale", "float64"),
    ColumnSpec("lambda_basin", "float64"),
    ColumnSpec("multiplicities_ref", "int64"),
)
"""The columns of ``realizations.parquet``, in contract order."""

REALIZATION_PREFIX_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("variant__", "int64"),
    ColumnSpec("pct__", "float64"),
    ColumnSpec("row__", "int32"),
)
"""Column families of the realization table: record variants and realization-cadence model slots."""

STRATA_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("realization_id", "int32"),
    ColumnSpec("stratum_id", "int32"),
    ColumnSpec("mass", "float64"),
    ColumnSpec("events", "int32"),
)
"""The columns of ``strata.parquet``: the mass w_j or pi_s and the event count M_j or E_s of each stratum."""

CHAIN_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("chain_id", "int64"),
    ColumnSpec("offset", "int64"),
    ColumnSpec("length", "int32"),
    ColumnSpec("source_index", "list<int32>"),
)
"""The columns of ``chains.parquet``: one row per chain, its CSR offset and length, and its source indices."""

PATTERN_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("pattern_id", "int32"),
    ColumnSpec("pattern_key", "string"),
    ColumnSpec("kind", "string"),
    ColumnSpec("weight", "float64"),
    ColumnSpec("eligible_months", "boolx12"),
    ColumnSpec("peak_value", "float64"),
    ColumnSpec("peak_start_step", "int32"),
    ColumnSpec("value_unit", "string"),
    ColumnSpec("content_hash", "string"),
)
"""The pattern-summary columns (``stochastics.pattern-summary`` 1.0) a recipe embeds as ``patterns.parquet``."""

UNIT_KINDS = ("subbasin", "source", "reservoir_pool", "record_series")
"""The forcing-unit kinds."""

UNIT_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("unit_id", "string"),
    ColumnSpec("name", "string"),
    ColumnSpec("kind", "string"),
    ColumnSpec("area", "float64"),
    ColumnSpec("area_fraction", "float64"),
    ColumnSpec("geometry", "binary?"),
    ColumnSpec("crs", "string?"),
    ColumnSpec("declared_order", "int32"),
)
"""The forcing-unit columns (``stochastics.forcing-units`` 1.0) a recipe embeds as ``units.parquet``."""

SLOT_KINDS = ("uniform", "seed", "percentile", "row", "initial-condition", "record")
"""The kinds of model-held random inputs: ``initial-condition`` and ``record`` slots take values read from a state
record at the event's resampled date (event cadence only)."""

RECORD_READ_KINDS = ("initial-condition", "record")
"""The slot kinds whose values a state record supplies (``ic__`` and ``pool__``); a recipe may carry any subset."""

SLOT_CADENCES = ("event", "realization")
"""The cadences of model-held random inputs."""

SLOT_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("slot", "string"),
    ColumnSpec("kind", "string"),
    ColumnSpec("cadence", "string"),
    ColumnSpec("group", "string?"),
    ColumnSpec("row_count", "int32"),
    ColumnSpec("row_weights", "list<float64>"),
)
"""The random-slot columns (``stochastics.random-slots`` 1.0) a recipe embeds as ``slots.parquet``."""
