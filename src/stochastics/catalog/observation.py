"""Observation histories of a catalog: the explicit observed years behind its storms.

The classes ``CatalogObservationYear`` and ``CatalogObservationHistory``. A history binds explicit original observation years
(complete, partial or unobserved, with their source, spatial support and validity evidence) to a
``StormCatalog``, checks that every storm window lies in declared observed support, and fingerprints the
declarations; the rainfall-uncertainty products record it as provenance and the complete-year resamplers
draw its complete years. It never alters the catalog's serialization, record years, rates or exposures, and
completeness is a caller's evidence-backed declaration: retained storms cannot establish it.

- ``CatalogObservationYear`` declares one year; ``YEAR_COVERAGES`` are its coverage tokens. A year starts on the first day of
  its ``start_month``: 1 (the default of the classes, the reference calendar year, bit for bit) or any other month, a water
  year named by the year it ends in (``start_month=10``: October ``y - 1`` to September ``y``, the North American water year).
  ``make_observation_history`` defaults to the October water year.
- ``CatalogObservationHistory`` binds the years to a catalog; ``fingerprint`` is the reference SHA-256 byte for byte.
- ``make_observation_history``, ``observation_history_metadata`` and ``restore_observation_history`` are the
  dictionary surface (the JSON record ``sst-observation-history-v1``) the products carry.

Dates keep their source clock: a naive ``datetime`` is a ``DateTimeKind.Unspecified`` value, and the
serialized form ``{"ticks", "kind"}`` keeps .NET ticks and the kind exactly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from numbers import Integral, Real
from typing import Any

from stochastics._dotnet import (
    MAX_TICKS,
    BinaryHash,
    add_hours,
    argument_error,
    format_round_trip,
    out_of_range,
    require_not_none,
    require_text,
    year_of,
    year_start,
)
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.identity import dotnet_ticks

__all__ = [
    "HISTORY_SCHEMA",
    "YEAR_COVERAGES",
    "CatalogObservationHistory",
    "CatalogObservationYear",
    "make_observation_history",
    "observation_history_metadata",
    "period_start_ticks",
    "restore_observation_history",
    "year_label_of_ticks",
]

YEAR_COVERAGES = ("complete", "partial", "unobserved")
"""The coverage tokens; the index is the ``CatalogYearCoverage`` value."""

_COVERAGE_NAMES = ("Complete", "Partial", "Unobserved")

HISTORY_SCHEMA = "sst-observation-history-v1"
"""The schema of the history record and the first string of its fingerprint stream."""

_DATE_KINDS = (0, 1, 2)
"""``DateTimeKind`` values: Unspecified, Utc, Local."""


def _instant(value: object, name: str) -> tuple[int, int] | None:
    """Return ``(ticks, kind)`` of a naive datetime or a serialized ``{"ticks", "kind"}`` record."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        try:
            ticks, kind = value["ticks"], value["kind"]
        except KeyError as error:
            raise ValueError(f"{name} records need ticks and kind; missing {error.args[0]!r}.") from None
        if (isinstance(ticks, bool) or not isinstance(ticks, Integral) or isinstance(kind, bool)
                or not isinstance(kind, Integral) or int(kind) not in _DATE_KINDS):
            raise ValueError(f"{name} must hold integer ticks and a DateTimeKind of 0, 1 or 2.")
        if not 0 <= int(ticks) <= MAX_TICKS:
            raise ValueError("ticks: Ticks must be between DateTime.MinValue.Ticks and DateTime.MaxValue.Ticks.")
        return int(ticks), int(kind)
    if not isinstance(value, datetime) or value.tzinfo is not None:
        raise ValueError("Observation dates must be naive source-clock datetimes or serialized ticks.")
    return dotnet_ticks(value), 0


def _as_datetime(instant: tuple[int, int] | None) -> datetime | None:
    """Return the naive datetime of an instant (floored to the microsecond)."""
    if instant is None:
        return None
    from datetime import timedelta
    return datetime(1, 1, 1) + timedelta(microseconds=instant[0] // 10)


class CatalogObservationYear:
    """An immutable declaration of archive support for one original year (a calendar year, or a water year).

    Completeness is a caller-supplied, evidence-backed assertion about the required times and cells;
    retained storms and an observed-ever spatial mask cannot establish it. Partial support is not eligible
    for complete-year resampling. Dates keep their source clock (no time-zone conversion).

    Parameters
    ----------
    year : int
        The year's label, 1 to 9998: the calendar year, or the year a water year ends in.
    coverage : {"complete", "partial", "unobserved"}
        The declared support (``YEAR_COVERAGES``; the reference member names are accepted too).
    source_identity : str
        Identity of the original archive and version.
    spatial_support_fingerprint : str
        Fingerprint of the required observation footprint and grid.
    validity_evidence : str
        Identity or description of the time-cell validity audit.
    observed_start, observed_end_exclusive : datetime.datetime or dict, optional
        The first observed instant and the exclusive end: naive datetimes (``DateTimeKind.Unspecified``)
        or serialized ``{"ticks", "kind"}`` records. A complete year defaults to its whole year and must
        equal it; a partial year needs a nonempty window inside its year; an unobserved year declares none.
    selection_threshold : float, optional
        Nonnegative selection threshold in catalog depth units.
    start_month : int, default 1
        The year's first month: 1 the calendar year (the reference class, bit for bit), 10 the October water year.

    Raises
    ------
    TypeError
        For a missing text (``ArgumentNullException``).
    ValueError
        For a year, coverage or threshold out of range, a blank text, or a window the coverage refuses.
    """

    __slots__ = ("_year", "_coverage", "_source", "_spatial", "_validity", "_start", "_end", "_threshold", "_month")

    def __init__(self, year: int, coverage: str, source_identity: str, spatial_support_fingerprint: str,
                 validity_evidence: str, observed_start: object = None, observed_end_exclusive: object = None,
                 selection_threshold: float | None = None, *, start_month: int = 1) -> None:
        if isinstance(year, bool) or not isinstance(year, Integral) or not 1 <= int(year) <= 9998:
            raise out_of_range("year")
        code = _coverage_index(coverage)
        if code is None:
            raise out_of_range("coverage")
        require_text(source_identity, "source_identity")
        require_text(spatial_support_fingerprint, "spatial_support_fingerprint")
        require_text(validity_evidence, "validity_evidence")
        if selection_threshold is not None:
            if (isinstance(selection_threshold, bool) or not isinstance(selection_threshold, Real)
                    or not math.isfinite(float(selection_threshold)) or float(selection_threshold) < 0):
                raise out_of_range("selection_threshold")
            selection_threshold = float(selection_threshold)
        start_instant = _instant(observed_start, "observed_start")
        end_instant = _instant(observed_end_exclusive, "observed_end_exclusive")
        year = int(year)
        month = _start_month(start_month)
        if month > 1 and year < 2:
            raise out_of_range("year", "a year starting after January needs year 2 or later (it starts in the year before).")
        kind = "calendar" if month == 1 else "water"
        start, end = period_start_ticks(year, month), period_start_ticks(year + 1, month)
        if code == 0:
            start_instant = start_instant or (start, 0)
            end_instant = end_instant or (end, 0)
            if start_instant[0] != start or end_instant[0] != end:
                raise argument_error(f"Complete coverage requires the entire {kind} year.")
        elif code == 2:
            if start_instant is not None or end_instant is not None:
                raise argument_error("Unobserved years cannot declare an observed window.")
        elif (start_instant is None or end_instant is None or start_instant[0] < start or end_instant[0] > end
              or start_instant[0] >= end_instant[0]):
            raise argument_error(f"Partial coverage requires a nonempty observed window within its {kind} year.")
        self._month = month
        self._year = year
        self._coverage = code
        self._source = source_identity
        self._spatial = spatial_support_fingerprint
        self._validity = validity_evidence
        self._start = start_instant
        self._end = end_instant
        self._threshold = selection_threshold

    @property
    def year(self) -> int:
        """Return the year's label: the calendar year, or the year a water year ends in."""
        return self._year

    @property
    def start_month(self) -> int:
        """Return the year's first month (1 for a calendar year)."""
        return self._month

    @property
    def period_start(self) -> datetime:
        """Return the year's first instant: 1 January, or the first of its start month of the year before."""
        return _as_datetime((period_start_ticks(self._year, self._month), 0))

    @property
    def period_end_exclusive(self) -> datetime:
        """Return the next year's first instant."""
        return _as_datetime((period_start_ticks(self._year + 1, self._month), 0))

    @property
    def observed_fraction(self) -> float:
        """Return the observed share of the year: 1 for a complete year, the window's share for a partial one, 0 unobserved."""
        if self._start is None:
            return 0.0
        if self._coverage == 0:
            return 1.0
        length = period_start_ticks(self._year + 1, self._month) - period_start_ticks(self._year, self._month)
        return (self._end[0] - self._start[0]) / length

    @property
    def coverage(self) -> str:
        """Return the coverage token (``YEAR_COVERAGES``)."""
        return YEAR_COVERAGES[self._coverage]

    @property
    def coverage_name(self) -> str:
        """Return the ``CatalogYearCoverage`` member name."""
        return _COVERAGE_NAMES[self._coverage]

    @property
    def coverage_code(self) -> int:
        """Return the ``CatalogYearCoverage`` value."""
        return self._coverage

    @property
    def source_identity(self) -> str:
        """Return the original archive and version identity."""
        return self._source

    @property
    def spatial_support_fingerprint(self) -> str:
        """Return the fingerprint of the required observation footprint and grid."""
        return self._spatial

    @property
    def validity_evidence(self) -> str:
        """Return the evidence supporting the declared time-cell validity."""
        return self._validity

    @property
    def observed_start(self) -> datetime | None:
        """Return the first observed instant as a naive datetime, or ``None`` for an unobserved year."""
        return _as_datetime(self._start)

    @property
    def observed_end_exclusive(self) -> datetime | None:
        """Return the exclusive observed end as a naive datetime, or ``None`` for an unobserved year."""
        return _as_datetime(self._end)

    @property
    def observed_start_ticks(self) -> int | None:
        """Return the .NET ticks of the first observed instant, or ``None``."""
        return None if self._start is None else self._start[0]

    @property
    def observed_end_exclusive_ticks(self) -> int | None:
        """Return the .NET ticks of the exclusive observed end, or ``None``."""
        return None if self._end is None else self._end[0]

    @property
    def observed_start_kind(self) -> int | None:
        """Return the ``DateTimeKind`` value of the first observed instant, or ``None``."""
        return None if self._start is None else self._start[1]

    @property
    def observed_end_exclusive_kind(self) -> int | None:
        """Return the ``DateTimeKind`` value of the exclusive observed end, or ``None``."""
        return None if self._end is None else self._end[1]

    @property
    def selection_threshold(self) -> float | None:
        """Return the selection threshold in catalog depth units, or ``None``."""
        return self._threshold

    def __repr__(self) -> str:
        """Return a short description."""
        return f"CatalogObservationYear({self._year}, {self.coverage!r})"


def _start_month(value: object) -> int:
    """Return a validated start month, 1 to 12."""
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= int(value) <= 12:
        raise out_of_range("start_month")
    return int(value)


def period_start_ticks(year: int, start_month: int = 1) -> int:
    """Return the .NET ticks of the first instant of a year that starts on the first of ``start_month``.

    Parameters
    ----------
    year : int
        The year's label: the calendar year, or the year a water year ends in.
    start_month : int, default 1
        The first month of the year (1 the calendar year, 10 the October water year).

    Returns
    -------
    int
        The ticks of the first of ``start_month`` of ``year`` (``year - 1`` when the year starts after January).

    Examples
    --------
    >>> period_start_ticks(2001, 10) == period_start_ticks(2000, 1) + 274 * 864000000000
    True
    """
    month = _start_month(start_month)
    if month == 1:
        return year_start(int(year))
    return dotnet_ticks(datetime(int(year) - 1, month, 1))


def year_label_of_ticks(ticks: int, start_month: int = 1) -> int:
    """Return the label of the year holding an instant: its calendar year, or the water year it falls in.

    Parameters
    ----------
    ticks : int
        The instant's .NET ticks.
    start_month : int, default 1
        The first month of the year.

    Returns
    -------
    int
        The year label.

    Examples
    --------
    >>> from datetime import datetime
    >>> year_label_of_ticks(dotnet_ticks(datetime(2000, 11, 5)), 10)
    2001
    """
    year = year_of(ticks)
    if _start_month(start_month) == 1:
        return year
    return year + 1 if ticks >= period_start_ticks(year + 1, start_month) else year


def _coverage_index(coverage: object) -> int | None:
    """Return the ``CatalogYearCoverage`` value of a token or member name, or ``None``."""
    if isinstance(coverage, bool):
        return None
    if isinstance(coverage, Integral):
        return int(coverage) if 0 <= int(coverage) < len(YEAR_COVERAGES) else None
    if isinstance(coverage, str):
        if coverage in YEAR_COVERAGES:
            return YEAR_COVERAGES.index(coverage)
        if coverage in _COVERAGE_NAMES:
            return _COVERAGE_NAMES.index(coverage)
    return None


class CatalogObservationHistory:
    """An immutable, explicit observation history bound to a catalog's original rainfall and chronology.

    Every intervening year must be declared, gaps included, and observed zero-storm years are kept. The
    candidate-archive fingerprint records provenance only: it supplies no data for threshold reselection.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog carrying the original storm dates, durations and footprints.
    years : sequence of CatalogObservationYear
        Nonempty year declarations, in any order (sorted by year, stably); gaps must be explicit.
    candidate_archive_fingerprint : str, optional
        Identity of the preselection candidate archive.

    Raises
    ------
    TypeError
        For a missing or mistyped catalog, years or fingerprint.
    ValueError
        For an empty or gapped chronology, a duplicated year, years of different start months, a blank fingerprint,
        or a storm window outside declared observed support.
    """

    __slots__ = ("_years", "_complete", "_rainfall", "_candidate", "_fingerprint", "_month")

    def __init__(self, catalog: StormCatalog, years: Sequence[CatalogObservationYear],
                 candidate_archive_fingerprint: str | None = None) -> None:
        require_not_none(catalog, "catalog")
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        require_not_none(years, "years")
        declared = list(years)
        if not declared or any(y is None for y in declared):
            raise argument_error("Provide nonempty observation-year declarations.", "years")
        for y in declared:
            if not isinstance(y, CatalogObservationYear):
                raise TypeError(f"years must hold CatalogObservationYear; got {type(y).__name__}.")
        if candidate_archive_fingerprint is not None:
            require_text(candidate_archive_fingerprint, "candidate_archive_fingerprint")
        months = {y.start_month for y in declared}
        if len(months) != 1:
            raise argument_error(f"Every year of a history shares one start month; got {sorted(months)}.", "years")
        self._month = months.pop()
        ordered = sorted(declared, key=lambda y: y.year)
        for i in range(1, len(ordered)):
            if ordered[i].year != ordered[i - 1].year + 1:
                raise argument_error("Declare every year once, including unobserved gaps.", "years")
        by_year = {y.year: y for y in ordered}
        for storm in catalog.storms:
            _validate_storm_window(storm, by_year, self._month)
        self._years = tuple(ordered)
        self._complete = tuple(y.year for y in ordered if y.coverage_code == 0)
        self._rainfall = catalog.rainfall_fingerprint
        self._candidate = candidate_archive_fingerprint
        self._fingerprint = self._compute_fingerprint()

    @property
    def years(self) -> tuple[CatalogObservationYear, ...]:
        """Return every year in chronological order, partial and unobserved years included."""
        return self._years

    @property
    def complete_years(self) -> tuple[int, ...]:
        """Return the complete observed years, those without retained storms included."""
        return self._complete

    @property
    def start_month(self) -> int:
        """Return the first month of the history's years (1 calendar years, 10 October water years)."""
        return self._month

    def year_of_ticks(self, ticks: int) -> int:
        """Return the label of the history's year holding an instant (its calendar or water year).

        Parameters
        ----------
        ticks : int
            The instant's .NET ticks (a storm's ``storm_date_ticks``).

        Returns
        -------
        int
            The year label, declared or not.
        """
        return year_label_of_ticks(ticks, self._month)

    @property
    def catalog_rainfall_fingerprint(self) -> str:
        """Return the physical catalog identity; rate and exposure-only changes stay compatible."""
        return self._rainfall

    @property
    def candidate_archive_fingerprint(self) -> str | None:
        """Return the optional original preselection archive identity."""
        return self._candidate

    @property
    def fingerprint(self) -> str:
        """Return the versioned SHA-256 of the source, chronology, support, validity and selection declarations."""
        return self._fingerprint

    def require_compatible(self, catalog: StormCatalog) -> None:
        """Refuse a history bound to another physical catalog; probability-only edits stay valid.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The catalog to compare.

        Raises
        ------
        TypeError
            For a missing catalog.
        ValueError
            When the catalog's rainfall fingerprint differs.
        """
        require_not_none(catalog, "catalog")
        if catalog.rainfall_fingerprint != self._rainfall:
            raise argument_error("Observation history belongs to a different physical catalog.", "catalog")

    def _compute_fingerprint(self) -> str:
        """Hash the length-delimited UTF-8 strings and canonical numeric fields (``ComputeFingerprint``)."""
        w = BinaryHash().string(HISTORY_SCHEMA).string(self._rainfall).boolean(self._candidate is not None)
        if self._candidate is not None:
            w.string(self._candidate)
        w.int32(len(self._years))
        for y in self._years:
            w.int32(y.year).int32(y.coverage_code).string(y.source_identity).string(y.spatial_support_fingerprint)
            w.string(y.validity_evidence).boolean(y.observed_start_ticks is not None)
            if y.observed_start_ticks is not None:
                w.int64(y.observed_start_ticks).int32(y.observed_start_kind)
                w.int64(y.observed_end_exclusive_ticks).int32(y.observed_end_exclusive_kind)
            w.boolean(y.selection_threshold is not None)
            if y.selection_threshold is not None:
                w.double(0.0 if y.selection_threshold == 0 else y.selection_threshold)
        if self._month != 1:
            # Only a year that does not start in January extends the identity (calendar histories keep theirs).
            w.string("start-month").int32(self._month)
        return w.hexdigest()

    def __repr__(self) -> str:
        """Return a short description."""
        return f"CatalogObservationHistory(years={len(self._years)}, complete={len(self._complete)})"


def _validate_storm_window(storm: CatalogStorm, years: Mapping[int, CatalogObservationYear], start_month: int = 1) -> None:
    """Check a storm's complete original block, storms crossing year boundaries included."""
    cursor = storm.storm_date_ticks
    hours = storm.steps * storm.step_hours
    if not hours > 0 or not math.isfinite(hours):
        raise argument_error("Storm duration must be finite and positive.")
    end = add_hours(cursor, hours)
    while cursor < end:
        year = years.get(year_label_of_ticks(cursor, start_month))
        if year is None or year.coverage_code == 2:
            raise argument_error(f"Storm window at {format_round_trip(cursor)} has no declared observed year.")
        boundary = period_start_ticks(year.year + 1, start_month)
        part_end = end if end < boundary else boundary
        if cursor < year.observed_start_ticks or part_end > year.observed_end_exclusive_ticks:
            raise argument_error(f"Storm window at {format_round_trip(cursor)} falls outside the declared observed interval.")
        cursor = part_end


# -- the dictionary surface ------------------------------------------------------------------------

def make_observation_history(catalog: StormCatalog, years: Sequence[Mapping[str, Any]], *,
                             candidate_archive_fingerprint: str | None = None,
                             start_month: int = 10) -> CatalogObservationHistory:
    """Bind explicit original observation years to a catalog.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog retaining the original storm dates and footprints.
    years : sequence of dict
        Each row requires year, coverage (complete, partial or unobserved), source_identity,
        spatial_support_fingerprint and validity_evidence. Optional observed_start and
        observed_end_exclusive are naive source-clock datetimes or ``{"ticks", "kind"}`` records;
        partial years require them. Optional selection_threshold is in catalog units. Declare every
        intervening year, gaps included. A complete declaration asserts that all required times and
        cells were observed.
    candidate_archive_fingerprint : str, optional
        Identity of the preselection data; retained storms alone cannot support reselection.
    start_month : int, default 10
        The years' first month: 10 the October water year (the default), 1 the calendar year, or any other month. A
        year's label is the year it ends in.

    Returns
    -------
    CatalogObservationHistory
        The immutable history, observed years with no retained storms included.

    Raises
    ------
    ValueError
        For a non-integer year, an unknown coverage, a malformed date, or what the history refuses.
    """
    rows = []
    for row in years:
        year = row["year"]
        if isinstance(year, bool) or not isinstance(year, Integral):
            raise ValueError("Observation year must be an integer.")
        if row["coverage"] not in YEAR_COVERAGES:
            raise ValueError("coverage must be complete, partial or unobserved.")
        rows.append(CatalogObservationYear(int(year), row["coverage"], row["source_identity"],
                                           row["spatial_support_fingerprint"], row["validity_evidence"],
                                           row.get("observed_start"), row.get("observed_end_exclusive"),
                                           row.get("selection_threshold"), start_month=start_month))
    return CatalogObservationHistory(catalog, rows, candidate_archive_fingerprint)


def observation_history_metadata(history: CatalogObservationHistory) -> dict[str, Any]:
    """Copy an observation history into a JSON-compatible, fingerprinted record.

    Parameters
    ----------
    history : CatalogObservationHistory
        The history.

    Returns
    -------
    dict
        The versioned source, support and validity declarations with the original date ticks, and the years' start
        month when it is not January. This is provenance, not the preselection archive or a completeness audit.
    """
    def date_record(ticks: int | None, kind: int | None) -> dict[str, int] | None:
        return None if ticks is None else {"ticks": int(ticks), "kind": int(kind)}
    return {
        "schema": HISTORY_SCHEMA,
        "fingerprint": history.fingerprint,
        "catalog_rainfall_fingerprint": history.catalog_rainfall_fingerprint,
        "candidate_archive_fingerprint": history.candidate_archive_fingerprint,
        "years": [
            {"year": y.year, "coverage": y.coverage, "source_identity": y.source_identity,
             "spatial_support_fingerprint": y.spatial_support_fingerprint,
             "validity_evidence": y.validity_evidence,
             "observed_start": date_record(y.observed_start_ticks, y.observed_start_kind),
             "observed_end_exclusive": date_record(y.observed_end_exclusive_ticks, y.observed_end_exclusive_kind),
             "selection_threshold": y.selection_threshold}
            for y in history.years],
    } | ({"start_month": history.start_month} if history.start_month != 1 else {})


def restore_observation_history(catalog: StormCatalog, metadata: Mapping[str, Any]) -> CatalogObservationHistory:
    """Rebind a portable observation record and verify its complete fingerprint.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog; rainfall, original chronology and footprints must match.
    metadata : dict
        A record returned by ``observation_history_metadata``, possibly through JSON.

    Returns
    -------
    CatalogObservationHistory
        The verified immutable history.

    Raises
    ------
    ValueError
        For another schema, another catalog, or altered declarations.
    """
    if metadata.get("schema") != HISTORY_SCHEMA:
        raise ValueError("Unsupported observation history schema.")
    if metadata.get("catalog_rainfall_fingerprint") != catalog.rainfall_fingerprint:
        raise ValueError("Observation history catalog fingerprint mismatch.")
    # A record without a start month was written for calendar years.
    result = make_observation_history(catalog, metadata["years"],
                                      candidate_archive_fingerprint=metadata.get("candidate_archive_fingerprint"),
                                      start_month=int(metadata.get("start_month", 1)))
    if result.fingerprint != metadata.get("fingerprint"):
        raise ValueError("Observation history fingerprint mismatch.")
    return result
