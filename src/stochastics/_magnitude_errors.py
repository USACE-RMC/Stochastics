"""The named error of a frequency magnitude that cannot be represented.

A leaf module with no package imports, so the apply kernels (``stochastics.apply.frequency``, which raises it) and the
recipe package (``stochastics.recipe``, which re-exports it) both import it without either importing the other.
"""

from __future__ import annotations

__all__ = ["UnrepresentableQuantileError"]


class UnrepresentableQuantileError(ValueError):
    """A frequency curve's quantile at a sampled probability is not finite and nonnegative.

    A ``ValueError``, so a caller that catches ``ValueError`` is unchanged; the message is the one the magnitude read
    always gave.
    """
