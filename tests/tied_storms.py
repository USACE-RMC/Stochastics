"""Test data the catalog blob tests share: storms whose source depths tie.

``tests/forcing/test_blob.py`` checks the storms that a blob header keeps for every top-k count, and
``tests/catalog/test_blob_catalog.py`` checks that loading a blob keeps the top-k storms. The ``pythonpath`` setting of the pytest configuration puts this directory on the
import path.
"""

from __future__ import annotations

from datetime import datetime

__all__ = ["TIED_STORMS", "TIED_TOP"]

TIED_STORMS = (
    (datetime(1990, 5, 1), 5, 4.25),
    (datetime(1991, 7, 4), 2, 6.0),
    (datetime(1993, 3, 3, 12), 4, 4.25),
    (datetime(1993, 3, 3, 12), 6, 4.25),
    (datetime(1995, 10, 10), 1, 6.0),
    (datetime(1998, 1, 1), 3, 4.25),
    (datetime(1999, 9, 9), 7, 1.5),
)
"""Storm date, source rank, and source depth of seven storms in catalog order. Within each depth tie the source ranks
run against catalog order, as a ranking of rounded means may order them; storms 2 and 3 share a date."""

TIED_TOP = {1: [1], 2: [1, 4], 3: [0, 1, 4], 4: [0, 1, 2, 4], 5: [0, 1, 2, 3, 4], 6: [0, 1, 2, 3, 4, 5],
            7: [0, 1, 2, 3, 4, 5, 6]}
"""Catalog indices of the storms a top-k truncation keeps: depth descending, ties by catalog order."""
