"""Normal scores of a series or of each row of a table, under an explicit tie rule (private).

The score of a finite value is ``Phi^-1(r / (n + 1))``, RMC.Numerics ``Normal.StandardZ`` at the Weibull plotting
position of its rank ``r`` among the ``n`` finite values of its series; ``NaN`` entries are not ranked and stay ``NaN``.
Two tie rules are in use, and each caller names its own:

- ``"average"``: tied values share their average rank (RMC.Numerics ``Statistics.RanksInPlace`` through
  ``pynumerics.statistics.ranks``), so the scores are invariant to any strictly increasing transform of the values
  (``recipe.seasonal_window.normal_scores``).
- ``"ordinal"``: ranks ``1 .. n`` in a stable sort of the values, ties broken by position
  (``domain.grow.homogeneity.latent_correlation``).

Every position is mapped through one ``standard_z`` call, so the scores of a table are the scores of its rows taken
one at a time, bit for bit. .NET starts on first use.
"""

from __future__ import annotations

import numpy as np

__all__ = ["TIE_RULES", "normal_scores"]

TIE_RULES = ("average", "ordinal")
"""The tie rules ``normal_scores`` accepts."""


def normal_scores(values: object, *, ties: str) -> np.ndarray:
    """Return the normal scores of a series, or of each row of a two-dimensional table, NaN where a value is not finite.

    Parameters
    ----------
    values : array_like of float
        A series (one-dimensional) or a table whose rows are ranked independently (two-dimensional).
    ties : {"average", "ordinal"}
        The tie rule: average ranks (RMC.Numerics ``ranks``) or stable ordinal ranks.

    Returns
    -------
    numpy.ndarray
        ``float64`` scores of the shape of ``values``.

    Raises
    ------
    ValueError
        When ``ties`` is not one of ``TIE_RULES`` or ``values`` is neither one- nor two-dimensional.
    """
    if ties not in TIE_RULES:
        raise ValueError(f"ties must be one of {TIE_RULES}; got {ties!r}.")
    x = np.asarray(values, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"values must be one- or two-dimensional; got {x.ndim} dimensions.")
    from pynumerics.distributions import standard_z  # noqa: PLC0415  (starts .NET on first use)
    from pynumerics.errors import net_errors  # noqa: PLC0415

    rows = x.reshape(1, -1) if x.ndim == 1 else x
    finite = np.isfinite(rows)
    positions = np.full(rows.shape, np.nan)
    for row in range(rows.shape[0]):
        found = np.flatnonzero(finite[row])
        if found.size == 0:
            continue
        positions[row, found] = _ranks(rows[row, found], ties) / (found.size + 1.0)
    out = np.full(rows.shape, np.nan)
    if finite.any():
        with net_errors():
            out[finite] = np.asarray(standard_z(positions[finite]), dtype=np.float64)
    return out.reshape(x.shape)


def _ranks(sample: np.ndarray, ties: str) -> np.ndarray:
    """Return the ranks ``1 .. n`` of a finite sample under the tie rule."""
    if ties == "average":
        from pynumerics.statistics import ranks  # noqa: PLC0415

        return np.asarray(ranks(sample), dtype=np.float64)
    ordinal = np.empty(sample.size)
    ordinal[np.argsort(sample, kind="stable")] = np.arange(1.0, sample.size + 1.0)
    return ordinal
