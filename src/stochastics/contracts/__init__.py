"""The standalone interchange contracts a model and this package exchange beside the event recipe.

- ``stochastics.forcing-units`` 1.0 (``ForcingUnitsDocument``): the units that receive forcing, on a declared
  model grid, in the holder's declared order.
- ``stochastics.pattern-summary`` 1.0 (``PatternSummaryDocument``): one row per pattern, computed by the pattern
  holder on the grid and over the units of a forcing-units document.
- ``stochastics.patterns`` 1.0 (``PatternsArchive``): the prepared storm grids with their summary, units, grid
  and source series, checked through ``stochastics.patterns.PreparedStormPatterns``.
- ``stochastics.random-slots`` 1.0 (``RandomSlotsDocument``): the model-held random inputs a model asks the seed
  authority to drive.

The three tables are the tables a recipe embeds (``stochastics.recipe.ForcingUnitTable``,
``PatternSummaryTable`` and ``RandomSlotTable``) and carry the same canonical content SHA-256, so a standalone
document and a recipe decided against it name each other by fingerprint. Each manifest's
``document_fingerprint`` covers its decision fields with the producer reduced to its ``name``: other producer
fields are provenance, so equal content gives an equal fingerprint whichever build produced it. Every refusal
raises ``stochastics.recipe.RecipeValidationError`` (a ``ValueError``) whose ``code`` names the violated rule.
"""

from stochastics.contracts.forcing_units import FORCING_UNITS_CONTRACT, FORCING_UNITS_VERSION, ForcingUnitsDocument
from stochastics.contracts.pattern_summary import (
    PATTERN_SUMMARY_CONTRACT,
    PATTERN_SUMMARY_VERSION,
    PatternSummaryDocument,
)
from stochastics.contracts.patterns import PATTERNS_CONTRACT, PATTERNS_VERSION, PatternsArchive
from stochastics.contracts.random_slots import RANDOM_SLOTS_CONTRACT, RANDOM_SLOTS_VERSION, RandomSlotsDocument

__all__ = [
    "FORCING_UNITS_CONTRACT",
    "FORCING_UNITS_VERSION",
    "PATTERNS_CONTRACT",
    "PATTERNS_VERSION",
    "PATTERN_SUMMARY_CONTRACT",
    "PATTERN_SUMMARY_VERSION",
    "RANDOM_SLOTS_CONTRACT",
    "RANDOM_SLOTS_VERSION",
    "ForcingUnitsDocument",
    "PatternSummaryDocument",
    "PatternsArchive",
    "RandomSlotsDocument",
]
