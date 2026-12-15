"""The routed responses (contract ``stochastics.responses`` 1.0) and their join with a recipe.

A model that routes a recipe returns one response table: one row per (event, recording target) keyed by the
recipe's positional ``event_index``, with the harvested value, a status and the recipe's fingerprint.
``stochastics.responses.join.join`` checks the pair and lays out the event table the post-processor assembles
from, assigning each cell its assembler channel.

- ``stochastics.responses.model``: the table, its metadata and status codes (NumPy only).
- ``stochastics.responses.parquet``: Parquet writing and reading, the long form and the wide twin (needs
  pyarrow).
- ``stochastics.responses.join``: the join and its channel codes.
- ``stochastics.responses.legacy``: responses from an exported event log and from the results responses
  artifact.
"""

from stochastics.responses.join import EventTableInputs, join
from stochastics.responses.model import (
    RESPONSES_CONTRACT,
    RESPONSES_VERSION,
    ResponseMetadata,
    ResponseStatus,
    ResponseTable,
    ResponsesValidationError,
    RoutedResponses,
)

__all__ = [
    "RESPONSES_CONTRACT",
    "RESPONSES_VERSION",
    "EventTableInputs",
    "ResponseMetadata",
    "ResponseStatus",
    "ResponseTable",
    "ResponsesValidationError",
    "RoutedResponses",
    "join",
]
