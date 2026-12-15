"""Immutable storm catalogs for stochastic storm transposition.

An implementation of ``StormCatalog``: the grid every storm
footprint lives on, the storms, the Poisson arrival-rate and exposure model, the optional
nominal-occurrence and climatology-adjustment grids, and two SHA-256 identities.

- ``StormCatalog`` is the catalog. Construction caches the exposure aggregates (the exposure
  rates ``1 / exposure_years`` summed in catalog order, the uniformity flag, the
  rate-coherence diagnostic ``|rate - sum| / rate`` and the resident-size estimate) and the
  content fingerprint; the rainfall fingerprint is computed on first use.
- ``StormCatalog.truncate_to_top`` keeps the deepest storms with the declared rate rescaled by
  the retained exposure mass, and ``StormCatalog.with_arrival_rate`` replaces the rate and its
  provenance.
- ``make_grid``, ``make_storm``, ``make_catalog`` and ``truncate_to_top`` are the NumPy-facing
  builders.

The content fingerprint is the ``StormCatalog.ContentFingerprint``, bit for bit: the
SHA-256 of a canonical little-endian stream of the version magic, the grid (origin, cell
sizes, rows, columns, CRS token), the record length, the arrival rate and its provenance, the
duration and separation, the optional grids (a presence byte, then a length and the raw
float64 bits), the storm count, and per storm the date ticks, step hours, exposure years,
source depth, source placement, footprint origin and dimensions and the raw float32 block
bits. The rainfall fingerprint (a separate version magic) omits the record length, the rate
and its provenance, the nominal-occurrence grid and the exposure years, so it identifies the
rainfall a catalog carries independently of its probability model. Section 9.3, "Content
fingerprint", of the forcing contracts specifies the stream. Validation thresholds are
settings, never content, and stay out of both identities.

Grid-shaped arrays follow the grid convention: index ``[row, column]`` with row 0 the bottom
(southernmost) row, and dense grids flat in row-major order. The fingerprint is provenance,
never a seed input.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from stochastics._salts import CATALOG_CONTENT_SALT
from stochastics._salts import CATALOG_RAINFALL_SALT
from stochastics._dotnet import DOTNET_NAN
from stochastics.gridded._files import is_sha256
from stochastics.catalog._messages import dotnet_date, dotnet_fixed, dotnet_number
from stochastics.catalog.storm import CatalogStorm, _freeze, _real
from stochastics.geometry.grid import Grid
from stochastics.identity import CanonicalStream, dotnet_ticks

__all__ = [
    "ARRIVAL_RATE_SOURCES",
    "CONTENT_FINGERPRINT_MAGIC",
    "DEFAULT_RATE_COHERENCE_WARNING_TOLERANCE",
    "DEFAULT_RESIDENT_MEMORY_WARNING_BYTES",
    "RAINFALL_FINGERPRINT_MAGIC",
    "SELECTION_WEIGHTS_TAG",
    "SELECTION_WEIGHT_NORMALIZATION_TOLERANCE",
    "StormCatalog",
    "make_catalog",
    "make_grid",
    "make_storm",
    "truncate_to_top",
]

ARRIVAL_RATE_SOURCES: tuple[str, ...] = ("record_count", "calibrated", "user_specified")
"""Arrival-rate provenance tokens; a token's index is the ``ArrivalRateSource`` value."""

DEFAULT_RATE_COHERENCE_WARNING_TOLERANCE: float = 0.05
"""The default warning tolerance on the rate-coherence diagnostic ``|rate - sum| / rate``: 5 %."""

DEFAULT_RESIDENT_MEMORY_WARNING_BYTES: int = 16 * 1024 * 1024 * 1024
"""The default resident-memory warning threshold: 16 GiB."""

CONTENT_FINGERPRINT_MAGIC: str = CATALOG_CONTENT_SALT
"""The version magic that opens the content-fingerprint stream."""

RAINFALL_FINGERPRINT_MAGIC: str = CATALOG_RAINFALL_SALT
"""The version magic that opens the rainfall-fingerprint stream."""

_GIB = 1024.0 * 1024.0 * 1024.0

"""The bits of .NET ``double.NaN`` (sign bit set), assigned to an undefined diagnostic."""


# ---------------------------------------------------------------------------
# The canonical fingerprint stream, shared with the catalog blob module
# ---------------------------------------------------------------------------

def _stream_start(grid_fields: tuple[float, float, float, float, int, int, str], record_years: float,
                  arrival_rate: float, source_index: int, duration_hours: float, time_separation_hours: float,
                  rainfall_only: bool = False) -> CanonicalStream:
    """Open a fingerprint stream with every field that precedes the optional grids.

    ``grid_fields`` is ``(origin_x, origin_y, cell_width, cell_height, rows, columns, crs)``;
    the rainfall stream skips the record length and the rate model.
    """
    origin_x, origin_y, cell_width, cell_height, rows, columns, crs = grid_fields
    stream = CanonicalStream()
    stream.text(RAINFALL_FINGERPRINT_MAGIC if rainfall_only else CONTENT_FINGERPRINT_MAGIC)
    for value in (origin_x, origin_y, cell_width, cell_height):
        stream.float64(value)
    stream.int32(rows)
    stream.int32(columns)
    stream.text(crs)
    if not rainfall_only:
        stream.float64(record_years)
        stream.float64(arrival_rate)
        stream.int32(source_index)
    stream.float64(duration_hours)
    stream.float64(time_separation_hours)
    return stream


def _stream_grid_presence(stream: CanonicalStream, count: int | None) -> None:
    """Append an optional grid's presence byte and, when present, its int32 value count (the bits come next)."""
    if count is None:
        stream.byte(0)
    else:
        stream.byte(1)
        stream.int32(count)


def _stream_storm(stream: CanonicalStream, ticks: int, step_hours: float, exposure_years: float,
                  source_basin_average_depth: float, source_row: int, source_column: int, footprint_row: int,
                  footprint_column: int, steps: int, rows: int, columns: int, rainfall_only: bool = False) -> None:
    """Append one storm's fields and its block's int32 value count; the block's float32 bytes come next."""
    stream.int64(ticks)
    stream.float64(step_hours)
    if not rainfall_only:
        stream.float64(exposure_years)
    stream.float64(source_basin_average_depth)
    for value in (source_row, source_column, footprint_row, footprint_column, steps, rows, columns,
                  steps * rows * columns):
        stream.int32(value)


# ---------------------------------------------------------------------------
# Arithmetic shared with the catalog blob module
# ---------------------------------------------------------------------------

def _stream_temperature(stream: CanonicalStream, storms: Sequence[CatalogStorm]) -> None:
    """Append the co-transposed temperature part of the content stream (the ``Temperature.v1`` tail)."""
    stream.text("Temperature.v1")
    for storm in storms:
        block = storm.temperature_block
        stream.int64(dotnet_ticks(storm.temperature_start))
        stream.int32(storm.temperature_days)
        stream.int32(int(block.size))
        stream.raw(block.view(np.uint8))


def _divide(numerator: float, denominator: float) -> float:
    """Divide two binary64 values with IEEE-754 semantics: a zero divisor gives an infinity or NaN, never an error.

    The zero-divisor case is the hardware division, so a 0/0 NaN carries the bits the reference
    own division produces on the same machine.
    """
    if denominator == 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.float64(numerator) / np.float64(denominator))
    return numerator / denominator


def _exposure_sum(exposure_years: Iterable[float]) -> float:
    """Sum the exposure rates ``1 / exposure_years`` sequentially in catalog order (the reference reduction order)."""
    total = 0.0
    for years in exposure_years:
        total += _divide(1.0, years)
    return total


def _is_uniform(exposure_years: Sequence[float]) -> bool:
    """Return True when every storm carries the first storm's exposure years (NaN is never uniform)."""
    return not any(years != exposure_years[0] for years in exposure_years)


def _top_indices(depths: Sequence[float], count: int) -> list[int]:
    """Return the catalog indices of the ``count`` deepest storms, in catalog order.

    The order is the .NET comparison: source depth descending under ``double.CompareTo`` (NaN
    below every number, negative zero equal to zero), ties broken by the smaller index.
    """
    def key(index: int) -> tuple[int, float, int]:
        depth = depths[index]
        return (1, 0.0, index) if math.isnan(depth) else (0, -depth, index)

    return sorted(sorted(range(len(depths)), key=key)[:count])


def _retained_share(exposure_years: Sequence[float], kept: Sequence[int],
                    selection_weights: np.ndarray | None = None) -> float:
    """Return the share of a declared rate that the kept storms carry.

    The count ratio ``len(kept) / m`` for uniform exposure or a full-width truncation, and
    otherwise the kept exposure rates summed in catalog order over the exposure sum. With
    selection weights ``s`` a partial truncation keeps the weighted share
    ``sum_kept a s / sum a s`` (each kept storm keeps its occurrence intensity ``lambda q_j``).
    """
    share = len(kept) / len(exposure_years)
    if len(kept) == len(exposure_years):
        return share
    if selection_weights is not None:
        retained = 0.0
        for index in kept:
            retained += _divide(1.0, exposure_years[index]) * float(selection_weights[index])
        return _divide(retained, _selection_sum(exposure_years, selection_weights))
    if not _is_uniform(exposure_years):
        retained = _exposure_sum(exposure_years[index] for index in kept)
        share = _divide(retained, _exposure_sum(exposure_years))
    return share


SELECTION_WEIGHTS_TAG: str = "SelectionWeights.v1"
"""The tag that opens the selection-weight part of the content stream (written only for a weighted catalog)."""

SELECTION_WEIGHT_NORMALIZATION_TOLERANCE: float = 1e-12
"""The relative tolerance within which weights already satisfy ``sum a s = sum a`` and are kept bit for bit."""


def _selection_sum(exposure_years: Iterable[float], selection_weights: Sequence[float] | None = None) -> float:
    """Sum the selection rates ``(1 / exposure_years) * s`` sequentially in catalog order (the exposure sum when unweighted)."""
    if selection_weights is None:
        return _exposure_sum(exposure_years)
    total = 0.0
    for years, weight in zip(exposure_years, selection_weights, strict=True):
        total += _divide(1.0, years) * float(weight)
    return total


def _normalized_selection_weights(values: object, exposure_years: Sequence[float]) -> np.ndarray | None:
    """Validate per-storm selection weights and normalize them so that ``sum a s = sum a`` (None when every ``s`` is 1).

    The rule, shared bit for bit with the ``StormCatalog``: the weights must be finite and positive, one per
    storm; with ``raw = sum_j (1 / Y_j) * s_j`` and ``factor = sum a / raw`` (both sums sequential in catalog order),
    weights whose ``|factor - 1|`` is at most ``SELECTION_WEIGHT_NORMALIZATION_TOLERANCE`` are kept as given (so the
    rule is idempotent) and otherwise every ``s_j`` becomes ``s_j * factor``. Weights that are all equal (bitwise,
    after validation) are the unweighted law and give the unweighted catalog before any normalization, whatever the
    exposures (a constant ``c * factor`` need not round to exactly 1); weights that are all exactly 1 after the
    normalization are the unweighted catalog too. A weight that normalizes to zero or a subnormal is refused.
    """
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise TypeError("selection_weights must be a one-dimensional sequence of real numbers.")
    try:
        weights = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError):
        raise TypeError("selection_weights must be a one-dimensional sequence of real numbers.") from None
    if weights.ndim != 1 or weights.size != len(exposure_years):
        raise ValueError(f"selection_weights must hold one weight per storm ({len(exposure_years)}); got shape "
                         f"{weights.shape}.")
    bad = np.flatnonzero(~(np.isfinite(weights) & (weights > 0.0)))
    if bad.size:
        index = int(bad[0])
        raise ValueError(f"Selection weights must be finite and positive; storm {index} has "
                         f"{dotnet_number(float(weights[index]))}.")
    if weights.size == 0 or bool(np.all(weights == weights[0])):
        return None
    raw = _selection_sum(exposure_years, weights)
    factor = _divide(_exposure_sum(exposure_years), raw)
    if not (math.isfinite(factor) and factor > 0.0):
        raise ValueError("The selection-weighted exposure sum is not a positive finite value.")
    if abs(factor - 1.0) > SELECTION_WEIGHT_NORMALIZATION_TOLERANCE:
        weights = weights * factor
    tiny = np.flatnonzero(weights < np.finfo(np.float64).tiny)
    if tiny.size:
        index = int(tiny[0])
        raise ValueError(f"Selection weight {index} normalizes to {dotnet_number(float(weights[index]))}, zero or "
                         "subnormal: the weights' ratio is too extreme to select that storm.")
    if bool(np.all(weights == 1.0)):
        return None
    return _freeze(weights.astype("<f8", copy=False)).view()


# ---------------------------------------------------------------------------
# The catalog
# ---------------------------------------------------------------------------

def _dense_grid(values: object, grid: Grid, name: str) -> np.ndarray | None:
    """Return an optional dense grid as a read-only flat little-endian float64 copy.

    A ``(rows, columns)`` array is flattened row-major; a flat array of any length is kept
    (``validate`` reports a length that differs from the cell count). The grid is always copied,
    so a later change to the caller's array cannot reach the catalog or its fingerprint.
    """
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 2:
        if array.shape != (grid.rows, grid.columns):
            raise ValueError(f"The {name} grid shape {array.shape} must be (rows, cols) = ({grid.rows}, "
                             f"{grid.columns}).")
        array = array.reshape(-1)
    elif array.ndim != 1:
        raise ValueError(f"The {name} grid must be 1-D flat or 2-D (rows, cols); got {array.ndim}-D.")
    return _freeze(np.array(array, dtype="<f8", order="C", copy=True)).view()


_CONCURRENT_FINGERPRINT_BYTES = 64 * 1024 * 1024
"""The resident size from which the constructor hashes the content and rainfall streams concurrently."""


class _LazyFingerprint:
    """A rainfall fingerprint computed once on first use and shared by derived catalogs."""

    __slots__ = ("_catalog", "_value")

    def __init__(self, catalog: StormCatalog) -> None:
        """Remember the catalog whose rainfall stream is hashed; nothing is hashed yet."""
        self._catalog: StormCatalog | None = catalog
        self._value: str | None = None

    @classmethod
    def known(cls, value: str) -> _LazyFingerprint:
        """Return a fingerprint that is already known (a verified one), so nothing is ever hashed."""
        result = cls.__new__(cls)
        result._catalog, result._value = None, value
        return result

    def value(self) -> str:
        """Return the fingerprint, computing it on the first call."""
        if self._value is None:
            self._value = self._catalog._fingerprint(rainfall_only=True)  # type: ignore[union-attr]
            self._catalog = None
        return self._value


class StormCatalog:
    """An immutable storm catalog: grid, storms, arrival-rate and exposure model, and identities.

    The catalog is read-only after construction and shares its storms, their blocks, the grid
    and the optional grids by reference with the catalogs derived from it. With
    ``arrival_rate=None`` the rate is the storm count divided by ``record_years`` with
    ``"record_count"`` provenance; an explicit rate declares ``"calibrated"`` or
    ``"user_specified"`` provenance. The exposure sum is the sum of ``1 / exposure_years`` in
    catalog order, and the rate-coherence diagnostic ``|rate - sum| / rate`` is exactly zero
    when exposure is uniform and the rate is the record-count default.

    Parameters
    ----------
    grid : stochastics.geometry.Grid
        Grid every storm footprint and mask lives on.
    storms : iterable of CatalogStorm
        Storms in catalog order, by convention ascending storm date; the instances are shared.
    record_years : float
        Observation window the catalog was mined from, in years.
    duration_hours : float
        Identification storm duration, in hours (documentation and validation metadata).
    time_separation_hours : float
        Identification separation between storms, in hours (documentation and validation
        metadata).
    nominal_occurrence : array_like, optional
        Nonuniform transposition likelihood on the grid, as a ``(rows, columns)`` array with
        row 0 at the bottom or a flat row-major array. None, the default, is uniform. The
        current samplers support only a constant grid; ``validate`` rejects any other.
    climatology_adjustment : array_like, optional
        Per-cell multiplicative rescaling of transposed depths, in the layouts of
        ``nominal_occurrence``. None, the default, applies no adjustment.
    arrival_rate : float, optional
        Poisson arrival rate in storms per year. None, the default, takes the storm count
        divided by ``record_years``.
    arrival_rate_source : {"record_count", "calibrated", "user_specified"}, default "record_count"
        Provenance of the rate: ``"record_count"`` exactly when ``arrival_rate`` is None.
    rate_coherence_warning_tolerance : float, default 0.05
        Warning tolerance on the rate-coherence diagnostic (a validation setting, outside the
        fingerprints).
    resident_memory_warning_bytes : int, default 17179869184
        Resident-memory warning threshold in bytes (a validation setting, outside the
        fingerprints).
    selection_weights : array_like, optional
        Per-storm selection weights ``s_j > 0``, one per storm: storm ``j`` is selected with
        probability ``q_j = a_j s_j / sum(a s)``. None, the default, is ``s = 1`` (the unweighted
        catalog, bit for bit). The weights are normalized so that ``sum a s = sum a`` (see
        ``with_selection_weights``), so the record-count rate, the exposure sum and the
        rate-coherence diagnostic keep their unweighted values.
    selection_weight_source : str, optional
        Provenance of the weights (for example the fit file's fingerprint and its
        coefficients); required with non-unit weights and outside the fingerprints.

    Raises
    ------
    TypeError
        If ``grid`` is not a ``Grid``, ``storms`` is not iterable or holds an object that is not
        a ``CatalogStorm``, or a scalar is not a real number.
    ValueError
        If ``arrival_rate_source`` is not an allowed token, the rate and its provenance are
        inconsistent, a dense grid is two-dimensional with a shape other than
        ``(rows, columns)`` or neither one- nor two-dimensional, or the selection weights are
        not one finite positive value per storm or lack their source.

    See Also
    --------
    make_catalog : Build a catalog from the NumPy-facing builders.
    stochastics.catalog.blob.load_blob : Load a catalog from a catalog blob.

    Notes
    -----
    Construction hashes every storm block into the content fingerprint (one SHA-256 pass), so
    build a large catalog once and share it. Value validity is the concern of ``validate``.
    Every division follows IEEE-754: a zero record length gives an infinite or NaN default
    rate and a zero exposure an infinite exposure rate, which ``validate`` then reports. The
    dense grids are copied; the storms share their blocks (see ``CatalogStorm``). A catalog
    pickles as its content and recomputes its fingerprint when it is unpickled.

    Examples
    --------
    >>> from datetime import datetime
    >>> import numpy as np
    >>> from stochastics.geometry import Grid
    >>> grid = Grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs="EPSG:5070")
    >>> storms = [CatalogStorm((0.25 * np.arange(12, dtype=np.float32)).reshape(2, 2, 3), 0, 1, 1.0,
    ...                        datetime(2015, 12, 7), 2, 3, 15.91, 45.915),
    ...           CatalogStorm(np.array([[[1.5, 2.5]]], dtype=np.float32), 1, 0, 1.0,
    ...                        datetime(2016, 1, 2), 0, 0, 3.5, 45.915)]
    >>> catalog = StormCatalog(grid, storms, 45.915, 72.0, 24.0)
    >>> catalog.content_fingerprint[:16]
    '844467cb293bf1c3'
    >>> catalog.arrival_rate == catalog.exposure_sum == 2 / 45.915
    True
    """

    __slots__ = ("_grid", "_storms", "_record_years", "_duration_hours", "_time_separation_hours", "_nominal",
                 "_climatology", "_arrival_rate", "_arrival_rate_source", "_rate_tolerance", "_memory_threshold",
                 "_exposure_sum", "_uniform", "_resident_bytes", "_coherence", "_content_fingerprint", "_rainfall",
                 "_precipitation_state", "_lineage", "_selection_weights", "_selection_weight_source",
                 "_selection_sum")

    def __init__(self, grid: Grid, storms: Iterable[CatalogStorm], record_years: float, duration_hours: float,
                 time_separation_hours: float, nominal_occurrence: object = None,
                 climatology_adjustment: object = None, arrival_rate: float | None = None,
                 arrival_rate_source: str = "record_count",
                 rate_coherence_warning_tolerance: float = DEFAULT_RATE_COHERENCE_WARNING_TOLERANCE,
                 resident_memory_warning_bytes: int = DEFAULT_RESIDENT_MEMORY_WARNING_BYTES,
                 selection_weights: object = None, selection_weight_source: str | None = None) -> None:
        """Validate the arguments, cache the exposure aggregates and compute the content fingerprint."""
        self._configure(grid, storms, record_years, duration_hours, time_separation_hours, nominal_occurrence,
                        climatology_adjustment, arrival_rate, arrival_rate_source, rate_coherence_warning_tolerance,
                        resident_memory_warning_bytes, selection_weights, selection_weight_source)
        self._hash_content()

    @classmethod
    def _deferred(cls, *arguments: object) -> StormCatalog:
        """Build a catalog from the constructor's arguments without hashing: its fingerprints are computed on first use.

        The fingerprints a deferred catalog computes equal those the constructor computes. It backs the trusted load
        of a verified blob (``load_blob(verified_fingerprint=...)``) and the catalogs derived from one, whose
        identities a verification receipt then supplies (``with_verified_fingerprints``).
        """
        result = object.__new__(cls)
        result._configure(*arguments)
        return result

    def _configure(self, grid: Grid, storms: Iterable[CatalogStorm], record_years: float, duration_hours: float,
                   time_separation_hours: float, nominal_occurrence: object = None,
                   climatology_adjustment: object = None, arrival_rate: float | None = None,
                   arrival_rate_source: str = "record_count",
                   rate_coherence_warning_tolerance: float = DEFAULT_RATE_COHERENCE_WARNING_TOLERANCE,
                   resident_memory_warning_bytes: int = DEFAULT_RESIDENT_MEMORY_WARNING_BYTES,
                   selection_weights: object = None, selection_weight_source: str | None = None) -> None:
        """Validate the arguments and cache the exposure aggregates; the fingerprints are left unhashed."""
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a stochastics.geometry.Grid; got {type(grid).__name__}.")
        if storms is None or isinstance(storms, (str, bytes)):
            raise TypeError("The storm list cannot be None.")
        try:
            items = tuple(storms)
        except TypeError:
            raise TypeError(f"storms must be an iterable of CatalogStorm; got {type(storms).__name__}.") from None
        for index, storm in enumerate(items):
            if not isinstance(storm, CatalogStorm):
                raise TypeError(f"The storm at index {index} is not a CatalogStorm; got {type(storm).__name__}.")
        if arrival_rate_source not in ARRIVAL_RATE_SOURCES:
            raise ValueError(f"arrival_rate_source must be one of {ARRIVAL_RATE_SOURCES}; got {arrival_rate_source!r}.")
        if arrival_rate is None and arrival_rate_source != "record_count":
            raise ValueError("A null arrival rate takes the m/n default, whose source must be 'record_count'.")
        if arrival_rate is not None and arrival_rate_source == "record_count":
            raise ValueError("An explicit arrival rate must declare 'calibrated' or 'user_specified' provenance; the "
                             "'record_count' source is reserved for the m/n default.")
        self._grid = grid
        self._storms = items
        self._record_years = _real(record_years, "record_years")
        self._duration_hours = _real(duration_hours, "duration_hours")
        self._time_separation_hours = _real(time_separation_hours, "time_separation_hours")
        self._nominal = _dense_grid(nominal_occurrence, grid, "nominal-occurrence")
        self._climatology = _dense_grid(climatology_adjustment, grid, "climatology-adjustment")
        self._arrival_rate = (_divide(float(len(items)), self._record_years) if arrival_rate is None
                              else _real(arrival_rate, "arrival_rate"))
        self._arrival_rate_source = arrival_rate_source
        self._rate_tolerance = _real(rate_coherence_warning_tolerance, "rate_coherence_warning_tolerance")
        if isinstance(resident_memory_warning_bytes, bool):
            raise TypeError(f"resident_memory_warning_bytes must be an integer; got {resident_memory_warning_bytes!r}.")
        try:
            self._memory_threshold = operator.index(resident_memory_warning_bytes)
        except TypeError:
            raise TypeError("resident_memory_warning_bytes must be an integer; got "
                            f"{resident_memory_warning_bytes!r}.") from None

        exposures = [storm.exposure_years for storm in items]
        self._exposure_sum = _exposure_sum(exposures)
        self._selection_weights = _normalized_selection_weights(selection_weights, exposures)
        if self._selection_weights is None:
            self._selection_weight_source = None
            self._selection_sum = self._exposure_sum
        else:
            if not isinstance(selection_weight_source, str) or not selection_weight_source.strip():
                raise ValueError("Non-unit selection weights must declare their provenance (selection_weight_source).")
            self._selection_weight_source = selection_weight_source
            self._selection_sum = _selection_sum(exposures, self._selection_weights)
        self._uniform = _is_uniform(exposures) if exposures else True
        self._resident_bytes = (sum(storm.block_bytes for storm in items)
                                + 8 * (0 if self._nominal is None else self._nominal.size)
                                + 8 * (0 if self._climatology is None else self._climatology.size))
        rate = self._arrival_rate
        self._coherence = (abs(rate - self._exposure_sum) / rate if math.isfinite(rate) and rate > 0.0
                           else DOTNET_NAN)
        self._rainfall = _LazyFingerprint(self)
        # The precipitation digest and the content stream's state at the end of the storms; a digest known from a
        # verification receipt carries no stream (None).
        self._precipitation_state: tuple[str, CanonicalStream | None] | None = None
        # The derivations that changed neither storm nor block, oldest first: each the precipitation fingerprint of
        # the catalog it started from and what it changed ("arrival-rate" or "selection-weights").
        self._lineage: tuple[tuple[str, str], ...] = ()
        self._content_fingerprint: str | None = None

    def _hash_content(self) -> None:
        """Compute the content fingerprint (and, for a large catalog, the rainfall fingerprint concurrently)."""
        if self._resident_bytes >= _CONCURRENT_FINGERPRINT_BYTES:
            # A large catalog hashes both streams at once: SHA-256 is sequential within a stream, but
            # the two streams are independent and hashlib releases the GIL on large updates, so the
            # rainfall fingerprint costs no extra wall time here instead of a full second pass later.
            with ThreadPoolExecutor(max_workers=1) as executor:
                rainfall = executor.submit(self._fingerprint, True)
                self._content_fingerprint = self._fingerprint(rainfall_only=False)
                self._rainfall._value = rainfall.result()
                self._rainfall._catalog = None
        else:
            self._content_fingerprint = self._fingerprint(rainfall_only=False)

    # -- properties -------------------------------------------------------------------------

    @property
    def grid(self) -> Grid:
        """The grid every storm footprint and mask lives on."""
        return self._grid

    @property
    def storms(self) -> tuple[CatalogStorm, ...]:
        """The storms in catalog order (count m)."""
        return self._storms

    @property
    def record_years(self) -> float:
        """The observation window the catalog was mined from, in years."""
        return self._record_years

    @property
    def arrival_rate(self) -> float:
        """The declared Poisson arrival rate in storms per year (default m/n)."""
        return self._arrival_rate

    @property
    def operative_arrival_rate(self) -> float:
        """The operative Poisson rate: the exposure sum for record-count catalogs, else the declared rate."""
        return self._exposure_sum if self._arrival_rate_source == "record_count" else self._arrival_rate

    @property
    def arrival_rate_source(self) -> str:
        """The rate's provenance: ``"record_count"``, ``"calibrated"`` or ``"user_specified"``."""
        return self._arrival_rate_source

    @property
    def duration_hours(self) -> float:
        """The identification storm duration, in hours."""
        return self._duration_hours

    @property
    def time_separation_hours(self) -> float:
        """The identification separation between storms, in hours."""
        return self._time_separation_hours

    @property
    def nominal_occurrence(self) -> np.ndarray | None:
        """The read-only flat row-major nominal-occurrence grid, or None for uniform placement."""
        return self._nominal

    @property
    def climatology_adjustment(self) -> np.ndarray | None:
        """The read-only flat row-major climatology-adjustment grid, or None for no adjustment."""
        return self._climatology

    @property
    def exposure_sum(self) -> float:
        """The exposure-rate aggregate: ``1 / exposure_years`` summed in catalog order, in storms per year."""
        return self._exposure_sum

    @property
    def has_selection_weights(self) -> bool:
        """True when some storm carries a selection weight other than 1 (the catalog is selection-weighted)."""
        return self._selection_weights is not None

    @property
    def selection_weights(self) -> np.ndarray:
        """The normalized per-storm selection weights ``s_j`` (read-only float64; all ones for an unweighted catalog)."""
        if self._selection_weights is None:
            return _freeze(np.ones(len(self._storms), dtype=np.float64)).view()
        return self._selection_weights

    @property
    def selection_weight_source(self) -> str | None:
        """The provenance of the selection weights, or None for an unweighted catalog."""
        return self._selection_weight_source

    @property
    def selection_sum(self) -> float:
        """The selection-rate aggregate ``sum (1 / Y_j) * s_j`` in catalog order (``exposure_sum`` bit for bit unweighted)."""
        return self._selection_sum

    @property
    def selection_probabilities(self) -> np.ndarray:
        """The storm-selection law ``q_j = a_j s_j / sum(a s)`` (read-only float64; ``a_j / sum(a)`` unweighted)."""
        values = np.array([_divide(self.selection_rate(j), self._selection_sum) for j in range(len(self._storms))],
                          dtype=np.float64)
        return _freeze(values).view()

    def selection_rate(self, index: int) -> float:
        """Return storm ``index``'s selection rate ``(1 / Y_j) * s_j`` (its exposure rate bit for bit when unweighted).

        Parameters
        ----------
        index : int
            The catalog storm index.

        Returns
        -------
        float
            The selection rate in storms per year.
        """
        rate = _divide(1.0, self._storms[index].exposure_years)
        return rate if self._selection_weights is None else rate * float(self._selection_weights[index])

    def selection_weight(self, index: int) -> float:
        """Return storm ``index``'s normalized selection weight (1.0 for an unweighted catalog).

        Parameters
        ----------
        index : int
            The catalog storm index.

        Returns
        -------
        float
            The weight ``s_j``.
        """
        return 1.0 if self._selection_weights is None else float(self._selection_weights[index])

    @property
    def has_uniform_exposure(self) -> bool:
        """True when every storm carries the same exposure years (uniform selection is then exact)."""
        return self._uniform

    @property
    def rate_coherence_delta(self) -> float:
        """The rate-coherence diagnostic ``|rate - exposure_sum| / rate`` (NaN unless the rate is positive finite)."""
        return self._coherence

    @property
    def resident_memory_estimate_bytes(self) -> int:
        """The resident-size estimate: float32 block storage plus the optional float64 grids, in bytes."""
        return self._resident_bytes

    @property
    def rate_coherence_warning_tolerance(self) -> float:
        """The warning tolerance on the rate-coherence diagnostic (a validation setting)."""
        return self._rate_tolerance

    @property
    def resident_memory_warning_bytes(self) -> int:
        """The resident-memory warning threshold in bytes (a validation setting)."""
        return self._memory_threshold

    @property
    def content_fingerprint(self) -> str:
        """The SHA-256 content fingerprint (64 lower-case hexadecimal characters): provenance, never a seed."""
        if self._content_fingerprint is None:  # a deferred catalog hashes on first use
            self._content_fingerprint = self._fingerprint(rainfall_only=False)
        return self._content_fingerprint

    @property
    def rainfall_fingerprint(self) -> str:
        """The rainfall identity: grid, durations, climatology, storm metadata and blocks, without the rate model."""
        return self._rainfall.value()

    # -- identities -------------------------------------------------------------------------

    @property
    def precipitation_fingerprint(self) -> str:
        """The content fingerprint of the catalog without its co-transposed temperature.

        Equal to ``content_fingerprint`` for a catalog that carries no temperature: the identity of its
        precipitation catalog (the one a version 2.0 blob records), whatever temperature was attached.
        """
        if self._precipitation_state is not None:
            return self._precipitation_state[0]
        return self._fingerprint(rainfall_only=False, temperature=False) if self.has_temperature \
            else self.content_fingerprint

    def _fingerprint(self, rainfall_only: bool, temperature: bool = True) -> str:
        """Hash the canonical stream of the content or rainfall fingerprint.

        The content stream keeps its state at the end of the storms (``_precipitation_state``): its digest is the
        precipitation fingerprint, and ``_with_temperature_attached`` continues a copy of it with the temperature,
        so attaching temperature never hashes the precipitation again.
        """
        stream = self._precipitation_stream(rainfall_only)
        if not rainfall_only and temperature:
            self._precipitation_state = (stream.hexdigest(), stream.copy())
        if not rainfall_only and temperature and self.has_temperature:
            _stream_temperature(stream, self._storms)
        return stream.hexdigest()

    def _precipitation_stream(self, rainfall_only: bool, arrival_rate: float | None = None,
                              arrival_rate_source: str | None = None) -> CanonicalStream:
        """Return the canonical stream through the storms' blocks (no temperature), optionally at another rate."""
        grid = self._grid
        rate = self._arrival_rate if arrival_rate is None else arrival_rate
        source = self._arrival_rate_source if arrival_rate_source is None else arrival_rate_source
        stream = _stream_start((grid.origin_x, grid.origin_y, grid.cell_width, grid.cell_height, grid.rows,
                                grid.columns, grid.crs), self._record_years, rate,
                               ARRIVAL_RATE_SOURCES.index(source), self._duration_hours,
                               self._time_separation_hours, rainfall_only)
        grids = (self._climatology,) if rainfall_only else (self._nominal, self._climatology)
        for values in grids:
            _stream_grid_presence(stream, None if values is None else int(values.size))
            if values is not None:
                stream.raw(values.reshape(-1).view(np.uint8))
        stream.int32(len(self._storms))
        for storm in self._storms:
            steps, rows, columns = storm.shape
            _stream_storm(stream, storm.storm_date_ticks, storm.step_hours, storm.exposure_years,
                          storm.source_basin_average_depth, storm.source_row, storm.source_column,
                          storm.footprint_row, storm.footprint_column, steps, rows, columns, rainfall_only)
            stream.raw(storm._byte_view())
        if not rainfall_only and self._selection_weights is not None:
            # The selection weights are probability-model content: they close the precipitation stream, only when
            # some weight differs from 1, so an unweighted catalog keeps its fingerprint bit for bit.
            stream.text(SELECTION_WEIGHTS_TAG)
            stream.int32(int(self._selection_weights.size))
            stream.raw(self._selection_weights.view(np.uint8))
        return stream

    def _precipitation_fingerprint_at(self, arrival_rate: float | None, arrival_rate_source: str) -> str:
        """Return the precipitation fingerprint this catalog would have at another rate (one pass over the blocks).

        The rate-independent check of a temperature binding: equal to the fingerprint of the catalog the temperature
        was attached for exactly when the two differ at most in their arrival rate.
        """
        rate = (_divide(float(len(self._storms)), self._record_years) if arrival_rate is None
                else float(arrival_rate))
        return self._precipitation_stream(False, rate, arrival_rate_source).hexdigest()

    def _with_temperature_attached(self, storms: Sequence[CatalogStorm]) -> StormCatalog:
        """Return this catalog with temperature-carrying copies of its storms, hashing only the temperature.

        ``storms`` are this catalog's storms with temperature attached (the same blocks); the result shares every
        setting, the rainfall fingerprint and the lineage, and its content fingerprint continues the kept
        precipitation stream with the temperature, the stream the constructor would hash. A deferred catalog (one
        built without hashing, ``_deferred``) gives a deferred result: nothing is hashed until a fingerprint is used.
        """
        result = self.clone()
        result._storms = tuple(storms)
        if self._is_deferred():
            result._content_fingerprint = None
            if self._precipitation_state is None and self._content_fingerprint is not None and not self.has_temperature:
                result._precipitation_state = (self._content_fingerprint, None)
            return result
        if self._precipitation_state is None:
            self._fingerprint(rainfall_only=False)
        digest, prefix = self._precipitation_state  # type: ignore[misc]
        stream = prefix.copy()
        if result.has_temperature:
            _stream_temperature(stream, result._storms)
        result._content_fingerprint = stream.hexdigest()
        result._precipitation_state = (digest, prefix)
        return result

    def _is_deferred(self) -> bool:
        """Whether this catalog holds no hashed content stream: built by ``_deferred`` or derived from one."""
        return self._precipitation_state is None or self._precipitation_state[1] is None

    def with_verified_fingerprints(self, content_fingerprint: str, precipitation_fingerprint: str | None = None,
                                   rainfall_fingerprint: str | None = None) -> StormCatalog:
        """Return this catalog carrying the fingerprints a verification of exactly this content recorded.

        The trusted-load seam: a catalog loaded from a blob whose fingerprints an earlier full verification recorded
        (``load_blob(..., verified_fingerprint=...)``), and a catalog derived from it (``with_arrival_rate``,
        ``with_selection_weights``, ``CatalogTemperature.attach``), are deferred: they hash nothing until a fingerprint
        is used. A further derivation reads its parent's precipitation fingerprint, so bind that parent's identities
        first or it hashes every block once. This method binds the identities the verification receipt records
        instead, so the blocks are never hashed. Nothing is copied but the catalog shell; the storms and blocks are
        shared.

        Parameters
        ----------
        content_fingerprint : str
            The content fingerprint of this exact catalog (its rate and attached temperature included), as the
            verified catalog reported it.
        precipitation_fingerprint : str, optional
            Its precipitation fingerprint (``precipitation_fingerprint``), needed only when the catalog carries
            temperature; without temperature it is the content fingerprint. None, the default, leaves it to be
            computed on first use.
        rainfall_fingerprint : str, optional
            Its rainfall fingerprint (``rainfall_fingerprint``) as an earlier pass over this content computed it.
            None, the default, leaves it to be computed on first use (one pass over every block).

        Returns
        -------
        StormCatalog
            The catalog with the given identities.

        Raises
        ------
        ValueError
            If a fingerprint is not 64 lower-case hexadecimal characters, differs from one this catalog already
            computed, or the catalog carries no temperature and the precipitation fingerprint differs from the
            content fingerprint.

        Notes
        -----
        A receipt is only as good as the evidence that the file is unchanged since it was verified; the caller
        decides that (for example by the file's size and modification time) and verifies again otherwise. Without
        ``rainfall_fingerprint`` the rainfall fingerprint stays lazy (one pass over the blocks on first use).
        """
        for name, value in (("content_fingerprint", content_fingerprint),
                            ("precipitation_fingerprint", precipitation_fingerprint),
                            ("rainfall_fingerprint", rainfall_fingerprint)):
            if value is not None and not is_sha256(value):
                raise ValueError(f"{name} must be 64 lower-case hexadecimal characters; got {value!r}.")
        if self._content_fingerprint is not None and self._content_fingerprint != content_fingerprint:
            raise ValueError(f"The catalog's content fingerprint {self._content_fingerprint} differs from the verified "
                             f"{content_fingerprint}.")
        if precipitation_fingerprint is not None:
            if not self.has_temperature and precipitation_fingerprint != content_fingerprint:
                raise ValueError("A catalog without temperature has its content fingerprint as its precipitation "
                                 f"fingerprint; got {precipitation_fingerprint} beside {content_fingerprint}.")
            if self._precipitation_state is not None and self._precipitation_state[0] != precipitation_fingerprint:
                raise ValueError(f"The catalog's precipitation fingerprint {self._precipitation_state[0]} differs "
                                 f"from the verified {precipitation_fingerprint}.")
        if rainfall_fingerprint is not None and self._rainfall._value not in (None, rainfall_fingerprint):
            raise ValueError(f"The catalog's rainfall fingerprint {self._rainfall._value} differs from the verified "
                             f"{rainfall_fingerprint}.")
        result = self.clone()
        result._content_fingerprint = content_fingerprint
        if result._precipitation_state is None and precipitation_fingerprint is not None:
            result._precipitation_state = (precipitation_fingerprint, None)
        if rainfall_fingerprint is not None and self._rainfall._value is None:
            # Shared by the catalogs derived from the result, as a computed one is.
            result._rainfall = _LazyFingerprint.known(rainfall_fingerprint)
        return result

    @property
    def has_temperature(self) -> bool:
        """Whether every storm carries a co-transposed temperature field (``CatalogStorm.with_temperature``)."""
        return bool(self._storms) and all(storm.has_temperature for storm in self._storms)

    # -- validation -------------------------------------------------------------------------

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the catalog against the reference catalog validation matrix.

        Errors: an invalid grid; an empty catalog; storm footprints outside the grid; the storm
        errors of ``CatalogStorm.validate`` (prefixed with the storm's index and date);
        non-positive or non-finite record years, arrival rate or duration; a negative or
        non-finite separation; dense grids of the wrong length or with negative or non-finite
        entries; a nominal-occurrence grid with no positive mass or with unequal entries (the
        current samplers place storms uniformly). Warnings: fewer than ten storms per record
        year; storm dates out of ascending order; a rate-coherence diagnostic above the
        tolerance when exposure is non-uniform and the rate is not calibrated; a resident-size
        estimate above the threshold. Storms whose footprints never admit a valid placement
        are a response-kernel concern. The block scans make this a bind-time call; each storm keeps its
        scan's result (``CatalogStorm.validate``), so later calls, and catalogs sharing the storms (a clone or
        a re-rated catalog), do not read the blocks again.

        Returns
        -------
        tuple
            ``(is_valid, messages)``; errors start with ``"Error: "`` (or a ``"Storm i (date): "``
            prefix) and warnings with ``"Warning: "``. Warnings leave ``is_valid`` True.
        """
        messages: list[str] = []
        with_temperature = sum(storm.has_temperature for storm in self._storms)
        mixed = with_temperature not in (0, len(self._storms))
        if mixed:
            messages.append(f"Error: {with_temperature} of {len(self._storms)} storms carry a temperature field; a "
                            "catalog carries temperature for every storm or for none.")
        grid_valid, grid_messages = self._grid.validate()
        is_valid = grid_valid and not mixed
        messages.extend(grid_messages)
        grid = self._grid
        storms = self._storms
        if not storms:
            is_valid = False
            messages.append("Error: The catalog is empty; at least one storm is required.")
        for index, storm in enumerate(storms):
            date = dotnet_date(storm.storm_date)
            if (storm.footprint_row < 0 or storm.footprint_column < 0
                    or storm.footprint_row + storm.footprint_rows > grid.rows
                    or storm.footprint_column + storm.footprint_columns > grid.columns):
                is_valid = False
                messages.append(f"Error: Storm {index} ({date}) has a footprint outside the grid (origin "
                                f"({storm.footprint_row}, {storm.footprint_column}), extent "
                                f"{storm.footprint_rows}×{storm.footprint_columns} on a "
                                f"{grid.rows}×{grid.columns} grid).")
            storm_valid, storm_messages = storm.validate()
            if not storm_valid:
                is_valid = False
            messages.extend(f"Storm {index} ({date}): {message}" for message in storm_messages)
        if not (math.isfinite(self._record_years) and self._record_years > 0.0):
            is_valid = False
            messages.append("Error: The record years must be a positive finite value.")
        if not (math.isfinite(self._arrival_rate) and self._arrival_rate > 0.0):
            is_valid = False
            messages.append("Error: The arrival rate must be a positive finite value.")
        if not (math.isfinite(self._duration_hours) and self._duration_hours > 0.0):
            is_valid = False
            messages.append("Error: The duration hours must be a positive finite value.")
        if not (math.isfinite(self._time_separation_hours) and self._time_separation_hours >= 0.0):
            is_valid = False
            messages.append("Error: The time separation hours must be a non-negative finite value.")
        is_valid &= self._validate_optional_grid(self._nominal, "nominal-occurrence", True, messages)
        if self._nominal is not None and self._nominal.size > 0:
            first = self._nominal[0]
            if np.any(self._nominal[1:] != first):
                is_valid = False
                messages.append("Error: A nonuniform nominal-occurrence grid is not supported by the current "
                                "transposition samplers.")
        is_valid &= self._validate_optional_grid(self._climatology, "climatology-adjustment", False, messages)

        years = self._record_years
        if storms and math.isfinite(years) and years > 0.0 and len(storms) < 10.0 * years:
            messages.append(f"Warning: The catalog holds {len(storms)} storms over {dotnet_fixed(years, 3)} record "
                            "years, below the m ≥ 10·n sizing guidance; the low-AEP end of the frequency "
                            "curve will be catalog-limited.")
        for index in range(1, len(storms)):
            if storms[index].storm_date_ticks < storms[index - 1].storm_date_ticks:
                messages.append(f"Warning: Storm dates are not monotone non-decreasing (storm {index}, "
                                f"{dotnet_date(storms[index].storm_date)}, precedes storm {index - 1}, "
                                f"{dotnet_date(storms[index - 1].storm_date)}); the catalog convention is "
                                "date-ascending order.")
                break
        if (not self._uniform and self._arrival_rate_source != "calibrated" and math.isfinite(self._coherence)
                and self._coherence > self._rate_tolerance):
            messages.append("Warning: The rate-coherence diagnostic |λ − Σa|/λ = "
                            f"{dotnet_fixed(self._coherence, 3)} exceeds the "
                            f"{dotnet_fixed(self._rate_tolerance, 3)} tolerance with non-uniform exposure years "
                            f"and an uncalibrated rate (λ = {dotnet_fixed(self._arrival_rate, 3)}, "
                            f"Σa = {dotnet_fixed(self._exposure_sum, 3)} per year); the coherent annualizing "
                            "rate is λ_basin = p_hit·Σa.")
        if self._resident_bytes > self._memory_threshold:
            messages.append("Warning: The catalog resident-size estimate "
                            f"({dotnet_fixed(self._resident_bytes / _GIB, 2)} GiB) exceeds the "
                            f"{dotnet_fixed(self._memory_threshold / _GIB, 2)} GiB threshold; blocks are shared "
                            "read-only across workers (one copy per process), but confirm the host has headroom.")
        return (bool(is_valid), messages)

    def _validate_optional_grid(self, values: np.ndarray | None, name: str, require_positive_mass: bool,
                                messages: list[str]) -> bool:
        """Validate one optional dense grid; append messages and return False on an error."""
        if values is None:
            return True
        cells = self._grid.cell_count
        if values.size != cells:
            messages.append(f"Error: The {name} grid length ({values.size}) must equal the grid cell count ({cells}).")
            return False
        bad = np.flatnonzero(~(np.isfinite(values) & (values >= 0.0)))
        if bad.size:
            index = int(bad[0])
            messages.append(f"Error: The {name} grid contains an invalid value ({dotnet_number(float(values[index]))}) "
                            f"at flat index {index}; entries must be finite and non-negative.")
            return False
        total = 0.0
        for value in values.tolist():
            total += value
        if require_positive_mass and total <= 0.0:
            messages.append(f"Error: The {name} grid has no positive mass.")
            return False
        return True

    # -- derived catalogs -------------------------------------------------------------------

    def _derive(self, storms: Sequence[CatalogStorm], arrival_rate: float | None,
                arrival_rate_source: str, selection_weights: object = None,
                selection_weight_source: str | None = None) -> StormCatalog:
        """Build a catalog sharing this catalog's grid, optional grids and settings (deferred when this one is)."""
        build = StormCatalog._deferred if self._is_deferred() else StormCatalog
        return build(self._grid, storms, self._record_years, self._duration_hours, self._time_separation_hours,
                     self._nominal, self._climatology, arrival_rate, arrival_rate_source, self._rate_tolerance,
                     self._memory_threshold, selection_weights, selection_weight_source)

    def truncate_to_top(self, storm_count: int) -> StormCatalog:
        """Derive the sub-catalog of the deepest storms with the declared rate rescaled by retained exposure.

        Selection orders the storms by ``source_basin_average_depth`` descending with ties
        broken by the smaller catalog index, and the kept storms keep their catalog order. A
        ``"record_count"`` catalog re-derives the default ``m_kept / n`` (its operative rate
        stays the kept exposure sum); a declared rate is multiplied by the kept share of the
        exposure sum, which is the count ratio ``m_kept / m`` for uniform exposure. The
        rescale preserves each kept storm's occurrence intensity; it preserves a transposed
        exceedance rate only where the discarded storms contribute no exceedances, which source
        rank alone cannot establish. A full-width truncation reproduces this catalog bit for
        bit, fingerprint included.

        A selection-weighted catalog keeps the kept storms' weights (renormalized over them, which
        leaves their relative weights unchanged) and rescales a declared rate by the weighted share
        ``sum_kept a s / sum a s``, so each kept storm keeps its occurrence intensity
        ``lambda q_j``. A partial truncation of a weighted ``"record_count"`` catalog is refused:
        its re-derived rate ``sum_kept a`` would differ from the kept intensity ``sum_kept a s``.

        Parameters
        ----------
        storm_count : int
            The number of storms to keep, from 1 to the storm count.

        Returns
        -------
        StormCatalog
            A new catalog sharing the kept storms, their blocks, the grid and the optional grids,
            with recomputed exposure aggregates and a fresh content fingerprint.

        Raises
        ------
        TypeError
            If ``storm_count`` is not an integer.
        ValueError
            If ``storm_count`` lies outside ``[1, m]``, or the catalog is a selection-weighted
            ``"record_count"`` catalog and ``storm_count < m``.
        """
        if isinstance(storm_count, (bool, np.bool_)):
            raise TypeError(f"storm_count must be an integer; got {storm_count!r}.")
        try:
            count = operator.index(storm_count)
        except TypeError:
            raise TypeError(f"storm_count must be an integer; got {storm_count!r}.") from None
        total = len(self._storms)
        if not 1 <= count <= total:
            raise ValueError(f"The storm count must lie in [1, {total}]; got {count}.")
        weights = self._selection_weights
        if weights is not None and self._arrival_rate_source == "record_count" and count != total:
            raise ValueError("A selection-weighted record-count catalog cannot be truncated: the re-derived rate "
                             "sum_kept a differs from the kept storms' intensity sum_kept a s. Declare the rate first "
                             "(with_arrival_rate, for example the calibrated rate).")
        kept = _top_indices([storm.source_basin_average_depth for storm in self._storms], count)
        rate = (None if self._arrival_rate_source == "record_count"
                else self._arrival_rate * _retained_share([storm.exposure_years for storm in self._storms], kept,
                                                          weights))
        return self._derive([self._storms[index] for index in kept], rate, self._arrival_rate_source,
                            None if weights is None else weights[kept], self._selection_weight_source)

    def with_arrival_rate(self, arrival_rate: float, arrival_rate_source: str) -> StormCatalog:
        """Derive a catalog with a replacement arrival rate and its provenance (the calibration seam).

        Parameters
        ----------
        arrival_rate : float
            The replacement rate in storms per year.
        arrival_rate_source : {"calibrated", "user_specified"}
            The rate's provenance: ``"calibrated"`` for a frozen calibration artifact.

        Returns
        -------
        StormCatalog
            A new catalog with the identical storms and grids, a fresh content fingerprint (the
            rate is content) and the shared rainfall fingerprint.

        Raises
        ------
        ValueError
            If ``arrival_rate_source`` is ``"record_count"`` (the m/n default is not a
            replacement rate) or not an allowed token.
        TypeError
            If ``arrival_rate`` is not a real number.
        """
        if arrival_rate_source == "record_count":
            raise ValueError("A replacement rate must declare 'calibrated' or 'user_specified' provenance.")
        if arrival_rate is None:
            raise TypeError("arrival_rate must be a real number; got None.")
        result = self._derive(self._storms, arrival_rate, arrival_rate_source, self._selection_weights,
                              self._selection_weight_source)
        result._rainfall = self._rainfall
        result._lineage = self._lineage + ((self.precipitation_fingerprint, "arrival-rate"),)
        return result

    def with_selection_weights(self, selection_weights: object, source: str | None = None) -> StormCatalog:
        """Derive a catalog whose storms are selected with probability ``q_j = a_j s_j / sum(a s)`` (the seasonal seam).

        The selection weight is a tilt of the storm-mark law, kept apart from the exposure years
        (the observation window): every storm keeps its date, its fields and its exposure, and every
        design, table, enumeration, calibration and diagnostic that reads ``a_j`` reads ``a_j s_j``
        instead. The weights are normalized so that ``sum a s = sum a``: with
        ``factor = sum a / sum a s`` (sums sequential in catalog order) each ``s_j`` becomes
        ``s_j * factor`` unless ``|factor - 1| <= 1e-12``, when the weights are kept bit for bit (the
        rule is idempotent). The record-count rate, the exposure sum and
        the rate-coherence diagnostic therefore keep their unweighted values; ``q``, and every curve,
        is invariant to a constant rescaling of ``s``. A catalog blob has no place for the weights, so
        ``write_catalog_blob`` refuses a weighted catalog: the weights are applied to a loaded catalog.

        Parameters
        ----------
        selection_weights : array_like or None
            One finite positive weight per storm, in catalog order. None, or weights that are all
            equal (any constant: the unweighted law), give the unweighted catalog (fingerprint
            included, bit for bit).
        source : str, optional
            The weights' provenance (for example the fit file's fingerprint, the threshold ``z0`` and
            the harmonic coefficients); required with non-unit weights. It is carried by derived
            catalogs and stays outside the fingerprints, which hash the weights themselves.

        Returns
        -------
        StormCatalog
            A new catalog sharing the storms, blocks and grids, with the same rate and provenance, a
            fresh content and precipitation fingerprint (the weights are content) and the shared
            rainfall fingerprint.

        Raises
        ------
        TypeError
            If the weights are not a sequence of real numbers.
        ValueError
            If the weights are not one finite positive value per storm, a weight normalizes to zero
            or a subnormal, non-unit weights come without a source, or the weights change the
            selection law of a catalog whose rate is ``calibrated`` (the rate was solved under the
            old law: weight first, then calibrate; weights that leave the law unchanged are allowed).

        Examples
        --------
        >>> from datetime import datetime
        >>> import numpy as np
        >>> from stochastics.geometry import Grid
        >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
        >>> storms = [CatalogStorm(np.ones((1, 1, 1), np.float32), 0, 0, 1.0, datetime(2000, 1, 1 + j), 0, 0, 1.0,
        ...                        10.0) for j in range(4)]
        >>> catalog = StormCatalog(grid, storms, 10.0, 24.0, 24.0)
        >>> weighted = catalog.with_selection_weights([1.0, 1.0, 4.0, 4.0], source="toy")
        >>> weighted.selection_weights.tolist(), weighted.selection_probabilities.tolist()
        ([0.4, 0.4, 1.6, 1.6], [0.1, 0.1, 0.4, 0.4])
        >>> weighted.operative_arrival_rate == catalog.operative_arrival_rate
        True
        """
        result = self._derive(self._storms, None if self._arrival_rate_source == "record_count"
                              else self._arrival_rate, self._arrival_rate_source, selection_weights, source)
        if self._arrival_rate_source == "calibrated":
            before, after = self._selection_weights, result._selection_weights
            same = (before is None and after is None) or (
                before is not None and after is not None and before.tobytes() == after.tobytes())
            if not same:
                raise ValueError("A calibrated arrival rate was solved under the catalog's current selection law; "
                                 "weighting it would mis-anchor the curve. Weight the catalog first, then calibrate.")
        result._rainfall = self._rainfall
        if self.has_selection_weights or result.has_selection_weights:
            # A temperature written for this catalog still binds the weighted one: the weights change no storm.
            result._lineage = self._lineage + ((self.precipitation_fingerprint, "selection-weights"),)
        else:
            result._lineage = self._lineage
        return result

    def _changes_since(self, precipitation_fingerprint: str) -> tuple[str, ...] | None:
        """Return what changed since an ancestor of this catalog, or None when it is no ancestor.

        Parameters
        ----------
        precipitation_fingerprint : str
            The ancestor's precipitation fingerprint.

        Returns
        -------
        tuple of str or None
            The changes (``"arrival-rate"``, ``"selection-weights"``), oldest first.
        """
        for position, (fingerprint, _) in enumerate(self._lineage):
            if fingerprint == precipitation_fingerprint:
                return tuple(change for _, change in self._lineage[position:])
        return None

    def clone(self) -> StormCatalog:
        """Create a copy of this catalog that shares every member, fingerprints included.

        Returns
        -------
        StormCatalog
            A new catalog with the identical storms, blocks, grids and fingerprint strings;
            nothing is copied or rehashed.
        """
        copy = object.__new__(StormCatalog)
        for name in StormCatalog.__slots__:
            object.__setattr__(copy, name, getattr(self, name))
        return copy

    def __reduce__(self) -> tuple:
        """Pickle the catalog as its content; unpickling rebuilds it, recomputes the identical fingerprint and keeps
        the lineage (``__setstate__``)."""
        rate = None if self._arrival_rate_source == "record_count" else self._arrival_rate
        weights = None if self._selection_weights is None else np.array(self._selection_weights)
        arguments = (self._grid, self._storms, self._record_years, self._duration_hours, self._time_separation_hours,
                     self._nominal, self._climatology, rate, self._arrival_rate_source, self._rate_tolerance,
                     self._memory_threshold, weights, self._selection_weight_source)
        return (StormCatalog, arguments, self._lineage) if self._lineage else (StormCatalog, arguments)

    def __setstate__(self, state: tuple[tuple[str, str], ...]) -> None:
        """Restore the lineage of an unpickled catalog."""
        self._lineage = state

    def __repr__(self) -> str:
        """Return a short description: storm count, rate and fingerprint prefix."""
        return (f"StormCatalog({len(self._storms)} storms, arrival_rate={self._arrival_rate!r} "
                f"({self._arrival_rate_source}), fingerprint={(self._content_fingerprint or 'deferred')[:12]})")


# ---------------------------------------------------------------------------
# The NumPy-facing builders
# ---------------------------------------------------------------------------

def make_grid(origin_x: float, origin_y: float, cell_width: float, cell_height: float, rows: int, columns: int,
              crs_token: str) -> Grid:
    """Build the catalog grid from its lower-left origin and cell size.

    The grid is the raster frame every storm footprint, mask and placement shares: row 0 is
    the bottom row, cells are indexed row-major, and coordinates are planar in the coordinate
    reference system that ``crs_token`` names. Coordinates are never transformed, so every
    polygon and grid used together must carry the identical token.

    Parameters
    ----------
    origin_x : float
        X coordinate of the lower-left corner of the lower-left cell, in CRS units.
    origin_y : float
        Y coordinate of the lower-left corner of the lower-left cell, in CRS units.
    cell_width : float
        Cell size along x, in CRS units.
    cell_height : float
        Cell size along y, in CRS units.
    rows : int
        Number of rows.
    columns : int
        Number of columns.
    crs_token : str
        Label of the coordinate reference system, for example ``"EPSG:5070"``.

    Returns
    -------
    stochastics.geometry.Grid
        The immutable grid, its ``crs`` the given token.

    Raises
    ------
    TypeError
        If a coordinate or size is not a number, a count is not an integer, or ``crs_token``
        is not a string.

    Notes
    -----
    The grid stores its arguments without checking their values. ``Grid.validate`` reports a
    non-finite origin, a non-positive or non-finite cell size, fewer than one row or column
    and a blank token, and catalog validation includes these checks. Tokens compare as exact
    strings, so ``"EPSG:5070"`` and ``"epsg:5070"`` name different systems.

    Examples
    --------
    A 4-km grid in NAD83 / Conus Albers (EPSG:5070):

    >>> grid = make_grid(-2248000.0, 2464000.0, 4000.0, 4000.0, rows=120, columns=187, crs_token="EPSG:5070")
    >>> grid.rows, grid.columns, grid.crs
    (120, 187, 'EPSG:5070')
    """
    return Grid(origin_x, origin_y, cell_width, cell_height, rows, columns, crs_token)


def make_storm(block: np.ndarray, footprint_row: int, footprint_column: int, step_hours: float,
               storm_date: datetime, source_row: int, source_column: int, source_basin_average_depth: float,
               exposure_years: float) -> CatalogStorm:
    """Build a catalog storm from one space-time block of depths.

    ``block[t, r, c]`` is the incremental depth during step ``t`` at footprint row ``r`` and
    footprint column ``c``; footprint cell ``(r, c)`` is grid cell
    ``(footprint_row + r, footprint_column + c)``. Depths are in the caller's depth unit, which
    is never converted, so use one unit for every storm of a catalog.

    Parameters
    ----------
    block : array_like
        Incremental depths with shape ``(steps, rows, columns)``. The values are copied into a
        read-only C-contiguous little-endian float32 array, so later changes to ``block`` do not
        reach the storm (``CatalogStorm`` itself shares a float32 input instead).
    footprint_row : int
        Grid row of the footprint's bottom row.
    footprint_column : int
        Grid column of the footprint's left column.
    step_hours : float
        Duration of one time step, in hours.
    storm_date : datetime.datetime
        Start of the first time step. Fields down to the second are used; microseconds and
        time-zone information are ignored.
    source_row : int
        Grid row of the storm's source placement (provenance; it does not affect sampling).
    source_column : int
        Grid column of the storm's source placement (provenance).
    source_basin_average_depth : float
        Basin-average depth at the source placement, in the depth unit; storms are ranked by
        it for truncation, depth strata and diagnostics.
    exposure_years : float
        Record length, in years, that the storm's evidence represents: the catalog's
        ``record_years`` for ordinary storms, a longer window for an archival storm.

    Returns
    -------
    CatalogStorm
        The immutable storm.

    Raises
    ------
    TypeError
        If ``block`` is None, an index is not an integer, a scalar is not a real number, or
        ``storm_date`` is not a ``datetime.datetime``.
    ValueError
        If ``block`` is not three-dimensional with every dimension at least 1.

    See Also
    --------
    make_catalog : Assemble storms into a catalog.

    Notes
    -----
    Construction checks only the shape and types. ``CatalogStorm.validate`` reports negative,
    NaN or infinite depths, a non-positive or non-finite ``step_hours`` or ``exposure_years``
    and a negative or non-finite ``source_basin_average_depth``.

    Examples
    --------
    Seventy-two hourly steps on a 2 by 3 footprint whose lower-left cell is grid cell (10, 20):

    >>> from datetime import datetime
    >>> import numpy as np
    >>> block = np.zeros((72, 2, 3), dtype=np.float32)
    >>> block[24:30, 1, 2] = 0.4
    >>> storm = make_storm(block, footprint_row=10, footprint_column=20, step_hours=1.0,
    ...                    storm_date=datetime(2015, 12, 7), source_row=10, source_column=20,
    ...                    source_basin_average_depth=1.1, exposure_years=45.0)
    >>> storm.steps, storm.footprint_rows, storm.footprint_columns
    (72, 2, 3)
    """
    if not isinstance(storm_date, datetime):
        raise TypeError(f"storm_date must be a datetime.datetime; got {storm_date!r}.")
    date = datetime(storm_date.year, storm_date.month, storm_date.day, storm_date.hour, storm_date.minute,
                    storm_date.second)
    if block is None:
        raise TypeError("The depth block cannot be None.")
    values = _freeze(np.array(block, dtype="<f4", order="C", copy=True))
    return CatalogStorm(values, footprint_row, footprint_column, step_hours, date, source_row, source_column,
                        source_basin_average_depth, exposure_years)


def make_catalog(grid: Grid, storms: Sequence[CatalogStorm], record_years: float, duration_hours: float,
                 time_separation_hours: float, nominal_occurrence: np.ndarray | None = None,
                 climatology_adjustment: np.ndarray | None = None, arrival_rate: float | None = None,
                 arrival_rate_source: str = "record_count") -> StormCatalog:
    """Assemble storms into an immutable storm catalog.

    The catalog binds the shared grid, the storms and the Poisson arrival model that
    annualizes transposed storms. With ``arrival_rate=None`` the rate is the storm count
    divided by ``record_years`` with ``"record_count"`` provenance; an explicit rate declares
    ``"calibrated"`` or ``"user_specified"`` provenance. The content fingerprint covers the
    grid, the rate model, the optional grids and every storm's metadata and depths, so the same
    content yields the same fingerprint on every platform.

    Parameters
    ----------
    grid : stochastics.geometry.Grid
        Grid shared by every storm footprint and mask, from ``make_grid``.
    storms : sequence of CatalogStorm
        Storms from ``make_storm``, by convention in ascending date order; shared, not copied.
    record_years : float
        Length of the record the storms were identified in, in years.
    duration_hours : float
        Storm duration used to identify the storms, in hours (metadata).
    time_separation_hours : float
        Separation used to keep identified storms distinct, in hours (metadata).
    nominal_occurrence : array_like, optional
        Relative likelihood of transposing a storm to each cell, as a ``(rows, columns)`` array
        with row 0 at the bottom or a flat row-major array. The current samplers support only a
        constant grid, which ``validate`` enforces. None, the default, stores no grid.
    climatology_adjustment : array_like, optional
        Per-cell multiplier of transposed depths, in the layouts of ``nominal_occurrence``.
        None, the default, applies no adjustment.
    arrival_rate : float, optional
        Poisson arrival rate in storms per year. None, the default, uses the storm count
        divided by ``record_years``.
    arrival_rate_source : {"record_count", "calibrated", "user_specified"}, default "record_count"
        Provenance of the rate: ``"record_count"`` exactly when ``arrival_rate`` is None.

    Returns
    -------
    StormCatalog
        The immutable catalog.

    Raises
    ------
    TypeError
        If ``grid`` is not a ``Grid`` or ``storms`` holds an object that is not a
        ``CatalogStorm``.
    ValueError
        If ``arrival_rate_source`` is not an allowed token, the rate and its provenance are
        inconsistent, or a dense grid has a shape other than ``(rows, columns)`` or flat.

    See Also
    --------
    make_storm : Build the storms.
    StormCatalog.truncate_to_top : Keep the deepest storms with a rescaled arrival rate.

    Notes
    -----
    Construction checks only types, shapes and the rate provenance; ``StormCatalog.validate``
    reports everything else. ``operative_arrival_rate`` resolves the exposure sum for
    record-count catalogs and the declared rate otherwise.

    Examples
    --------
    Two 24-hour storms on a 3 by 4 grid of 4-km cells, observed over 40 years:

    >>> from datetime import datetime
    >>> import numpy as np
    >>> grid = make_grid(0.0, 0.0, 4000.0, 4000.0, rows=3, columns=4, crs_token="EPSG:5070")
    >>> storms = [make_storm(np.full((24, 2, 2), depth, dtype=np.float32), footprint_row=1, footprint_column=1,
    ...                      step_hours=1.0, storm_date=datetime(year, 6, 1), source_row=1, source_column=1,
    ...                      source_basin_average_depth=24 * depth, exposure_years=40.0)
    ...           for year, depth in [(1990, 0.05), (2001, 0.08)]]
    >>> catalog = make_catalog(grid, storms, record_years=40.0, duration_hours=24.0, time_separation_hours=24.0)
    >>> len(catalog.storms), catalog.arrival_rate, catalog.arrival_rate_source
    (2, 0.05, 'record_count')
    """
    return StormCatalog(grid, storms, record_years, duration_hours, time_separation_hours, nominal_occurrence,
                        climatology_adjustment, arrival_rate, arrival_rate_source)


def truncate_to_top(catalog: StormCatalog, storm_count: int) -> StormCatalog:
    """Keep the deepest storms of a catalog and rescale its declared arrival rate to match.

    The function form of ``StormCatalog.truncate_to_top``: the ``storm_count`` storms with the
    largest source basin-average depths (ties keep the earlier catalog position), in catalog
    order, with a declared rate multiplied by the kept share of the exposure sum.

    Parameters
    ----------
    catalog : StormCatalog
        Catalog to truncate.
    storm_count : int
        Number of storms to keep, from 1 to the catalog's storm count.

    Returns
    -------
    StormCatalog
        The truncated catalog, with the original catalog's rate provenance.

    Raises
    ------
    TypeError
        If ``catalog`` is not a ``StormCatalog`` or ``storm_count`` is not an integer.
    ValueError
        If ``storm_count`` lies outside ``[1, m]``.
    """
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    return catalog.truncate_to_top(storm_count)
