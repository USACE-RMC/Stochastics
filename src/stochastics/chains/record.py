"""The record a date-index chain indexes: its calendar, validity mask and optional kNN features.

A ``ChainRecord`` carries only what a chain decision needs: the calendar of every record step on the model step, which steps are valid, and, for the
k-nearest-neighbour chain, the state variables. The values a chain later gathers (hyetographs at
every sub-basin, temperatures, inflows) never enter the record; they stay with their holder and
are gathered by the chain's indices (``stochastics.chains.gather``).

The record is on a regular grid: the holder regrids an irregular or coarser series onto the model
step first. No regridding helper lives here: the AORC basin products,
gauge readers and model-held series each own their regridding rule, and the chain only needs the
resulting calendar.
"""

from __future__ import annotations

import hashlib
from functools import cached_property

import numpy as np

from stochastics._dotnet import MAX_TICKS, TICKS_PER_HOUR

__all__ = ["ChainRecord"]

_CANONICAL_NAN = np.frombuffer(np.uint64(0x7FF8000000000000).tobytes(), dtype=np.float64)[0]


def _frozen(array: np.ndarray) -> np.ndarray:
    """Return a read-only copy."""
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


class ChainRecord:
    """A record's calendar, validity and optional kNN features on a regular model step.

    Parameters
    ----------
    calendar_ticks : array_like of int
        Naive-UTC .NET ticks (100-nanosecond units since 0001-01-01) of every record step, strictly
        increasing at exactly ``step_hours``. At least two steps.
    step_hours : float
        The model step in hours (positive, a whole number of ticks).
    valid : array_like of bool, optional
        False at gaps; invalid steps are excluded from every pool, never continued into and never
        emitted. Defaults to every step valid. At least one step must be valid.
    features : array_like of float, optional
        The kNN state variables, shape ``(N,)`` or ``(N, d)``: one site's value, several sites or a
        basin average and a temperature. Finite at every valid step; values at invalid steps are
        ignored (and fingerprinted as NaN).
    feature_weights : array_like of float, optional
        The weights ``omega_m`` of the standardized distance, one per feature, positive and finite.
        Defaults to ones. Requires ``features``.
    record_id : str, default ""
        The holder's series identity, carried for provenance.

    Raises
    ------
    ValueError
        If an argument violates the rules above; the message names it.
    TypeError
        If ``record_id`` is not a string.

    Notes
    -----
    The fingerprint is the SHA-256 of the little-endian ``int64`` calendar bytes, then one byte per
    step for validity (1 valid, 0 gap), then, when features are present, the little-endian
    ``float64`` features in row-major order with every invalid step's row written as the canonical
    quiet NaN ``0x7FF8000000000000``. The step and the weights are not fingerprinted: the step is
    implied by the calendar, and the weights are a sampler setting, not record content.

    Examples
    --------
    >>> import numpy as np
    >>> ticks = 630822816000000000 + np.arange(4) * 864000000000  # 2000-01-01, daily
    >>> record = ChainRecord(ticks, 24.0, features=[0.0, 1.5, 0.2, 0.0])
    >>> record.length, record.feature_count
    (4, 1)
    """

    def __init__(self, calendar_ticks: object, step_hours: float, valid: object = None, features: object = None,
                 feature_weights: object = None, record_id: str = "") -> None:
        if not isinstance(record_id, str):
            raise TypeError("record_id must be a str.")
        ticks = np.asarray(calendar_ticks)
        if ticks.ndim != 1 or not np.issubdtype(ticks.dtype, np.integer):
            raise ValueError("calendar_ticks must be a one-dimensional integer array.")
        ticks = ticks.astype(np.int64)
        if ticks.size < 2:
            raise ValueError("calendar_ticks must hold at least two steps.")
        if ticks.size > np.iinfo(np.int32).max:
            raise ValueError("calendar_ticks must hold fewer than 2**31 - 1 steps (chain indices are int32).")
        if int(ticks[0]) < 0 or int(ticks[-1]) > MAX_TICKS:
            raise ValueError("calendar_ticks must lie in the .NET DateTime range.")
        step = float(step_hours)
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError("step_hours must be a positive finite number.")
        step_ticks = int(round(step * TICKS_PER_HOUR))
        if step_ticks <= 0 or step_ticks / TICKS_PER_HOUR != step:
            raise ValueError("step_hours must be a whole number of ticks.")
        if not np.all(np.diff(ticks) == step_ticks):
            raise ValueError("calendar_ticks must advance by exactly step_hours at every step (regrid the record "
                             "onto the model step first).")
        n = ticks.size
        if valid is None:
            mask = np.ones(n, dtype=bool)
        else:
            mask = np.asarray(valid)
            if mask.shape != (n,) or mask.dtype != np.bool_:
                raise ValueError("valid must be a boolean array with one entry per calendar step.")
        if not mask.any():
            raise ValueError("valid must mark at least one step valid.")
        matrix = None
        if features is not None:
            matrix = np.asarray(features, dtype=np.float64)
            if matrix.ndim == 1:
                matrix = matrix[:, None]
            if matrix.ndim != 2 or matrix.shape[0] != n or matrix.shape[1] < 1:
                raise ValueError("features must have shape (N,) or (N, d) with N the calendar length and d >= 1.")
            if not np.all(np.isfinite(matrix[mask])):
                raise ValueError("features must be finite at every valid step.")
            matrix = np.ascontiguousarray(matrix)
        weights = None
        if feature_weights is not None:
            if matrix is None:
                raise ValueError("feature_weights requires features.")
            weights = np.asarray(feature_weights, dtype=np.float64).ravel()
            if weights.size != matrix.shape[1] or not np.all(np.isfinite(weights)) or not np.all(weights > 0.0):
                raise ValueError("feature_weights must hold one positive finite weight per feature.")
        elif matrix is not None:
            weights = np.ones(matrix.shape[1], dtype=np.float64)
        self._ticks = _frozen(ticks)
        self._step_hours = step
        self._step_ticks = step_ticks
        self._valid = _frozen(mask)
        self._features = None if matrix is None else _frozen(matrix)
        self._weights = None if weights is None else _frozen(weights)
        self._record_id = record_id

    @property
    def calendar_ticks(self) -> np.ndarray:
        """The read-only ``int64`` calendar ticks."""
        return self._ticks

    @property
    def step_hours(self) -> float:
        """The model step in hours."""
        return self._step_hours

    @property
    def step_ticks(self) -> int:
        """The model step in ticks."""
        return self._step_ticks

    @property
    def valid(self) -> np.ndarray:
        """The read-only validity mask."""
        return self._valid

    @property
    def features(self) -> np.ndarray | None:
        """The read-only ``(N, d)`` features, or None."""
        return self._features

    @property
    def feature_weights(self) -> np.ndarray | None:
        """The read-only feature weights, or None without features."""
        return self._weights

    @property
    def record_id(self) -> str:
        """The holder's series identity."""
        return self._record_id

    @property
    def length(self) -> int:
        """The number of record steps ``N``."""
        return int(self._ticks.size)

    @property
    def feature_count(self) -> int:
        """The number of features ``d`` (0 without features)."""
        return 0 if self._features is None else int(self._features.shape[1])

    @cached_property
    def fingerprint(self) -> str:
        """The lower-case hexadecimal SHA-256 of the calendar, validity and features bytes."""
        digest = hashlib.sha256()
        digest.update(self._ticks.astype("<i8").tobytes())
        digest.update(self._valid.astype(np.uint8).tobytes())
        if self._features is not None:
            rows = np.array(self._features, dtype="<f8", copy=True)
            rows[~self._valid] = _CANONICAL_NAN
            digest.update(rows.tobytes())
        return digest.hexdigest()

    def variant(self, index_map: object) -> ChainRecord:
        """Return the record of a variant: the same calendar, with validity and features read through ``index_map``.

        A record variant (record knowledge uncertainty) keeps the original date axis, so a chain on
        the variant indexes positions and its source indices are ``index_map[indices]``.

        Parameters
        ----------
        index_map : array_like of int
            One source index per record position, as ``DateIndexChainSampler.variant_map`` returns.

        Returns
        -------
        ChainRecord
            The variant's record; its validity is ``valid[index_map]`` and its features
            ``features[index_map]``.

        Raises
        ------
        ValueError
            If the map is not one in-range index per position, or points at an invalid step.
        """
        mapping = np.asarray(index_map)
        if mapping.shape != (self.length,) or not np.issubdtype(mapping.dtype, np.integer):
            raise ValueError("index_map must hold one integer source index per record position.")
        if mapping.size and (int(mapping.min()) < 0 or int(mapping.max()) >= self.length):
            raise ValueError("index_map entries must lie in [0, N).")
        mapping = mapping.astype(np.int64)
        valid = self._valid[mapping]
        if not valid.all():
            raise ValueError("index_map must point at valid record steps only.")
        features = None if self._features is None else self._features[mapping]
        return ChainRecord(self._ticks, self._step_hours, valid=valid, features=features,
                           feature_weights=self._weights, record_id=self._record_id)

    def __repr__(self) -> str:
        return (f"ChainRecord(record_id={self._record_id!r}, length={self.length}, step_hours={self._step_hours}, "
                f"features={self.feature_count}, valid={int(self._valid.sum())})")
