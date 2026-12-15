"""The total-probability assembler, at its storm-transposition import path.

The assembler moved to ``stochastics.postprocess.survival``, the frequency-curve post-processor's survival
kernel; this module keeps the names importable from ``stochastics.transposition.assembler`` (the analyzer and the
exact rainfall measure use them), unchanged in arithmetic.
"""

from __future__ import annotations

from stochastics.postprocess.survival import (
    _POSITION_CAP,
    MISSING_EVENT_POLICIES,
    TotalProbabilityAssembler,
    _first_index_above,
    _intro_sort,
    create_aep_grid,
    create_level_grid,
    sort_pairs,
)

__all__ = [
    "MISSING_EVENT_POLICIES",
    "TotalProbabilityAssembler",
    "create_aep_grid",
    "create_level_grid",
    "sort_pairs",
]

# The private helpers stay reachable for the compiled-kernel and analyzer tests that address them here.
_PRIVATE = (_POSITION_CAP, _first_index_above, _intro_sort)
