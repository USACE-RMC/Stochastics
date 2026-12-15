"""The event recipe (contract ``stochastics.recipe`` 1.0): every sampling decision of a stochastic run.

A recipe holds one row per event (stratum, weight, status, month and window start, and the design's decisions:
magnitude, areal factor, pattern and scale factor, storm, placement and multiplier, chain references, and the
uniforms, seeds, percentiles and rows of model-held random inputs), the values constant within a realization,
the stratum masses, the resampled-record chains, the tables the decisions were made against, and a manifest
recording the design, mode, weight scope, seeds and input fingerprints. A model routes the rows and returns
``stochastics.responses``; the post-processor joins the two on the positional ``event_index``.

- ``stochastics.recipe.schema``: identifiers, enumerations, status codes and column schemas.
- ``stochastics.recipe.model``: the manifest, the tables, the ``Recipe`` with its validation, chunking and
  fingerprints (NumPy only).
- ``stochastics.recipe.parquet``: the directory form, ``recipe.json`` plus Parquet members (needs pyarrow).
- ``stochastics.recipe.slices``: a whole recipe cut into per-block slice files for the event jobs of a
  cloud-compute run, with the slice index and the rows view each job reads (needs pyarrow).
- ``stochastics.recipe.views``: the event-manifest view (contracts Section 10), the storm-transposition
  sampling-product view (Section 28), and recipes built from an exported event log.
- ``stochastics.recipe.rainfall``: point-estimate rainfall-frequency decisions using the shared
  Numerics samplers, paired with ``stochastics.patterns`` and deterministic ``stochastics.apply``.
- ``stochastics.recipe.single_quantile``: rainfall single-quantile decisions, one event at a fixed AEP per
  realization at that realization's parameter-row quantile.

The names below need NumPy only; the Parquet and view modules import pyarrow.
"""

from stochastics.recipe.model import (
    ChainTable,
    ChunkRecord,
    ForcingUnitTable,
    GridDeclaration,
    MemberRecord,
    PatternSummaryTable,
    RandomSlotTable,
    RealizationTable,
    Recipe,
    RecipeChunk,
    RecipeCounts,
    RecipeManifest,
    RecipeRows,
    RecipeValidationError,
    SeedDeclaration,
    StrataTable,
    StreamRecord,
    chunk_events,
    draw_ids,
)
from stochastics._magnitude_errors import UnrepresentableQuantileError
from stochastics.recipe.schema import RECIPE_CONTRACT, RECIPE_VERSION, EventStatus

__all__ = [
    "RECIPE_CONTRACT",
    "RECIPE_VERSION",
    "ChainTable",
    "ChunkRecord",
    "EventStatus",
    "ForcingUnitTable",
    "GridDeclaration",
    "MemberRecord",
    "PatternSummaryTable",
    "RandomSlotTable",
    "RealizationTable",
    "Recipe",
    "RecipeChunk",
    "RecipeCounts",
    "RecipeManifest",
    "RecipeRows",
    "RecipeValidationError",
    "SeedDeclaration",
    "StrataTable",
    "StreamRecord",
    "UnrepresentableQuantileError",
    "chunk_events",
    "draw_ids",
]
