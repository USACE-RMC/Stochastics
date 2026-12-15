"""Fixed strings hashed into fingerprints and identifiers.

Each value is the first field of a hash stream: a catalog's content and rainfall fingerprints, a stratification's
fingerprint, an event's identity, a scan's and a statistics run's identifiers. Files, caches and other
implementations hold those hashes, so a new value is a new fingerprint for every catalog, event and stratification.
"""

from __future__ import annotations

__all__ = ["CATALOG_CONTENT_SALT", "CATALOG_RAINFALL_SALT", "EVENT_ID_CONTEXT", "SCAN_ID_CONTRACT", "STATS_ID_CONTRACT", "STRATIFICATION_SALT"]

CATALOG_CONTENT_SALT = "stochastics.storm-catalog.v1"
"""The first field of a storm catalog's content-fingerprint stream (contracts Section 9.3)."""

CATALOG_RAINFALL_SALT = "stochastics.storm-catalog.rainfall.v1"
"""The first field of a storm catalog's rainfall-fingerprint stream (contracts Section 9.3)."""

STRATIFICATION_SALT = "stochastics.enumerated-depth-stratification.v1"
"""The first field of an enumerated-depth stratification's fingerprint stream."""

EVENT_ID_CONTEXT = "stochastics.event.v1"
"""The first field of an event's identity stream (the event manifest's ``event_id``, a recipe's ``draw_id``)."""

SCAN_ID_CONTRACT = "stochastics.forcing.scan-checkpoint"
"""The ``contract`` member of the document a scan identifier hashes (``gridded.candidates.scan_id``)."""

STATS_ID_CONTRACT = "stochastics.forcing.stats-checkpoint"
"""The ``contract`` member of a statistics run's identity (``gridded.mirror.stats``), which its run identifier hashes."""
