"""``CatalogObservationYear`` and ``CatalogObservationHistory``: declared coverage, chronology, binding, identity.

Covers the module's behaviour (complete years span
their calendar year, partial and unobserved support stay distinct, incomplete windows and missing evidence are
refused) and ``CatalogObservationHistory`` (observed empty years are not missing years, gaps must be
declared, storm windows must lie in declared observed support, the history binds to the physical catalog) on the
pure objects, on a two-storm fixture. The dictionary surface
(``make_observation_history``, ``observation_history_metadata``, ``restore_observation_history``) is checked by
a JSON round trip, tamper rejection by
fingerprint, partial dates with microseconds and the serialized ``{"ticks", "kind"}`` records.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from transposition.test_depth_table import make_kernels

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import (
    HISTORY_SCHEMA,
    YEAR_COVERAGES,
    CatalogObservationHistory,
    CatalogObservationYear,
    make_observation_history,
    observation_history_metadata,
    restore_observation_history,
)
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import Grid


def year(value: int, coverage: str = "complete", evidence: str = "audited") -> CatalogObservationYear:
    """One explicit calendar-year declaration (``CatalogObservationHistoryTests.Year``)."""
    return CatalogObservationYear(value, coverage, "archive-v1", "mask-v1", evidence)


def ticks(value: datetime) -> int:
    """The .NET ticks of a naive datetime, computed independently of the package."""
    return ((value - datetime(1, 1, 1)) // timedelta(microseconds=1)) * 10


def history_records() -> list[dict]:
    """Declare archive validity explicitly, including a missing year (the parity tests' records)."""
    return [dict(year=y, coverage="unobserved" if y == 2002 else "complete", source_identity="archive-v1",
                 spatial_support_fingerprint="mask-v1", validity_evidence="hour-cell audit", selection_threshold=1.0)
            for y in range(2000, 2004)]


# -- CatalogObservationYearTests ----------------------------------------------------------------------

def test_explicit_coverage_preserves_calendar_support() -> None:
    complete = CatalogObservationYear(2000, "complete", "AORC", "mask", "hourly audit")
    assert complete.observed_start == datetime(2000, 1, 1)
    assert complete.observed_end_exclusive == datetime(2001, 1, 1)
    partial = CatalogObservationYear(2001, "partial", "AORC", "mask", "late start", datetime(2001, 4, 1),
                                     datetime(2002, 1, 1), 3)
    assert partial.observed_start == datetime(2001, 4, 1)
    assert partial.selection_threshold == 3.0
    missing = CatalogObservationYear(2002, "unobserved", "AORC", "mask", "archive gap")
    assert missing.observed_start is None
    assert missing.observed_end_exclusive is None
    # The token and code surface.
    assert YEAR_COVERAGES == ("complete", "partial", "unobserved")
    assert (complete.coverage, complete.coverage_name, complete.coverage_code) == ("complete", "Complete", 0)
    assert (missing.coverage, missing.coverage_name, missing.coverage_code) == ("unobserved", "Unobserved", 2)
    assert complete.observed_start_ticks == ticks(datetime(2000, 1, 1)) and complete.observed_start_kind == 0
    assert missing.observed_start_ticks is None and missing.observed_end_exclusive_kind is None
    assert CatalogObservationYear(2000, "Partial", "A", "M", "V", datetime(2000, 1, 1),
                                  datetime(2000, 2, 1)).coverage == "partial"


def test_invalid_coverage_is_refused() -> None:
    with pytest.raises(ValueError, match="Complete coverage requires the entire calendar year"):
        CatalogObservationYear(2000, "complete", "A", "M", "V", datetime(2000, 2, 1), datetime(2001, 1, 1))
    with pytest.raises(ValueError, match="Partial coverage requires a nonempty observed window"):
        CatalogObservationYear(2000, "partial", "A", "M", "V")
    with pytest.raises(ValueError, match="Unobserved years cannot declare an observed window"):
        CatalogObservationYear(2000, "unobserved", "A", "M", "V", datetime(2000, 1, 1))
    with pytest.raises(ValueError, match="spatial_support_fingerprint"):
        CatalogObservationYear(2000, "complete", "A", "", "V")
    # (CatalogYearCoverage)99: an unknown token, and an out-of-range code.
    with pytest.raises(ValueError, match=r"^coverage\b"):
        CatalogObservationYear(2000, "sideways", "A", "M", "V")
    with pytest.raises(ValueError, match=r"^coverage\b"):
        CatalogObservationYear(2000, 99, "A", "M", "V")
    with pytest.raises(ValueError, match=r"^selection_threshold\b"):
        CatalogObservationYear(2000, "complete", "A", "M", "V", selection_threshold=float("nan"))
    # The remaining guards of the constructor.
    with pytest.raises(TypeError):
        CatalogObservationYear(2000, "complete", None, "M", "V")
    with pytest.raises(ValueError, match=r"^year\b"):
        CatalogObservationYear(0, "complete", "A", "M", "V")
    with pytest.raises(ValueError, match=r"^selection_threshold\b"):
        CatalogObservationYear(2000, "complete", "A", "M", "V", selection_threshold=-1.0)
    with pytest.raises(ValueError, match="Partial coverage"):
        CatalogObservationYear(2000, "partial", "A", "M", "V", datetime(2000, 3, 1), datetime(2000, 3, 1))
    with pytest.raises(ValueError, match="Partial coverage"):
        CatalogObservationYear(2000, "partial", "A", "M", "V", datetime(2000, 3, 1), datetime(2001, 1, 2))
    with pytest.raises(ValueError, match="naive"):
        CatalogObservationYear(2000, "partial", "A", "M", "V", datetime(2000, 3, 1, tzinfo=timezone.utc),
                               datetime(2000, 4, 1))


# -- CatalogObservationHistoryTests -------------------------------------------------------------------

def test_zero_storm_years_are_not_missing_years() -> None:
    catalog = make_kernels().catalog
    inputs = [year(2003), year(2000), year(2001), year(2002, "unobserved")]
    history = CatalogObservationHistory(catalog, inputs, "candidates-v1")
    inputs[0] = year(2004)
    assert history.complete_years == (2000, 2001, 2003)
    assert [y.year for y in history.years] == [2000, 2001, 2002, 2003]
    assert history.candidate_archive_fingerprint == "candidates-v1"
    assert history.fingerprint == CatalogObservationHistory(catalog, history.years, "candidates-v1").fingerprint
    assert history.fingerprint != CatalogObservationHistory(catalog, history.years, "candidates-v2").fingerprint
    altered = [year(y.year, y.coverage, "different validity") for y in history.years]
    assert history.fingerprint != CatalogObservationHistory(catalog, altered, "candidates-v1").fingerprint
    # The identity surface: a lower-case SHA-256, the rainfall identity of the catalog.
    assert len(history.fingerprint) == 64 and history.fingerprint == history.fingerprint.lower()
    assert history.catalog_rainfall_fingerprint == catalog.rainfall_fingerprint
    assert history.fingerprint != CatalogObservationHistory(catalog, history.years).fingerprint


def test_binding_rejects_missing_duplicate_and_unobserved_storm_years() -> None:
    catalog = make_kernels().catalog
    with pytest.raises(ValueError, match=r"Storm window at 2001-01-01T00:00:00\.0000000 has no declared observed year"):
        CatalogObservationHistory(catalog, [year(2000)])
    with pytest.raises(ValueError, match="Declare every year once"):
        CatalogObservationHistory(catalog, [year(2000), year(2001), year(2001)])
    with pytest.raises(ValueError, match="has no declared observed year"):
        CatalogObservationHistory(catalog, [year(2000), year(2001, "unobserved")])
    with pytest.raises(ValueError, match="Declare every year once"):
        CatalogObservationHistory(catalog, [year(2000), year(2001), year(2003)])
    late = CatalogObservationYear(2001, "partial", "A", "M", "late start", datetime(2001, 2, 1), datetime(2002, 1, 1))
    with pytest.raises(ValueError, match="falls outside the declared observed interval"):
        CatalogObservationHistory(catalog, [year(2000), late])
    # The remaining guards of the constructor.
    with pytest.raises(ValueError, match="nonempty"):
        CatalogObservationHistory(catalog, [])
    with pytest.raises(ValueError, match="nonempty"):
        CatalogObservationHistory(catalog, [year(2000), None])
    with pytest.raises(TypeError):
        CatalogObservationHistory(None, [year(2000)])
    with pytest.raises(TypeError):
        CatalogObservationHistory(catalog, [year(2000), 2001])
    with pytest.raises(ValueError, match="candidate_archive_fingerprint"):
        CatalogObservationHistory(catalog, [year(2000), year(2001)], " ")


def test_history_binds_to_physical_catalog() -> None:
    catalog = make_kernels().catalog
    history = CatalogObservationHistory(catalog, [year(2000), year(2001)])
    history.require_compatible(catalog.with_arrival_rate(5.0, "calibrated"))
    with pytest.raises(ValueError, match="different physical catalog"):
        history.require_compatible(catalog.truncate_to_top(1))
    with pytest.raises(TypeError):
        history.require_compatible(None)


def _crossing_catalog(start: datetime, steps: int = 2, step_hours: float = 1.0) -> StormCatalog:
    """One storm of ``steps`` one-hour steps starting at ``start``."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    block = np.ones((steps, 1, 1), dtype=np.float32)
    storm = CatalogStorm(block, 0, 0, step_hours, start, 0, 0, float(steps), 2.0)
    return StormCatalog(grid, [storm], 2.0, 1.0, 1.0)


def test_storm_windows_crossing_calendar_boundaries_need_every_year() -> None:
    # A two-hour storm from 2000-12-31 23:00 ends at 2001-01-01 01:00: both calendar years are needed.
    catalog = _crossing_catalog(datetime(2000, 12, 31, 23))
    with pytest.raises(ValueError, match=r"^Storm window at 2001-01-01T00:00:00\.0000000 has no declared observed "
                                         r"year\.$"):
        CatalogObservationHistory(catalog, [year(2000)])
    with pytest.raises(ValueError, match=r"^Storm window at 2000-12-31T23:00:00\.0000000 has no declared observed "
                                         r"year\.$"):
        CatalogObservationHistory(catalog, [year(2001)])
    with pytest.raises(ValueError, match=r"^Storm window at 2001-01-01T00:00:00\.0000000 has no declared observed "
                                         r"year\.$"):
        CatalogObservationHistory(catalog, [year(2000), year(2001, "unobserved")])
    # A partial 2001 must cover the crossing hour.
    short = CatalogObservationYear(2001, "partial", "A", "M", "first half hour",
                                   datetime(2001, 1, 1), datetime(2001, 1, 1, 0, 30))
    with pytest.raises(ValueError, match=r"^Storm window at 2001-01-01T00:00:00\.0000000 falls outside the declared "
                                         r"observed interval\.$"):
        CatalogObservationHistory(catalog, [year(2000), short])
    covering = CatalogObservationYear(2001, "partial", "A", "M", "first hour", datetime(2001, 1, 1),
                                      datetime(2001, 1, 1, 1))
    history = CatalogObservationHistory(catalog, [year(2000), covering])
    assert history.complete_years == (2000,)
    assert CatalogObservationHistory(catalog, [year(2000), year(2001)]).complete_years == (2000, 2001)
    # The window ends exactly at a boundary: 2000-12-31 22:00 plus two hours needs only 2000.
    assert CatalogObservationHistory(_crossing_catalog(datetime(2000, 12, 31, 22)), [year(2000)]).complete_years == (2000,)
    # A late partial start refuses a storm before it, at the storm's own start.
    late = CatalogObservationYear(2000, "partial", "A", "M", "late", datetime(2000, 12, 31, 23, 30), datetime(2001, 1, 1))
    with pytest.raises(ValueError, match=r"^Storm window at 2000-12-31T23:00:00\.0000000 falls outside"):
        CatalogObservationHistory(catalog, [late, year(2001)])


# -- the dictionary surface ---------------------------------------------------------------------------

def test_history_portable_roundtrip_and_tamper_rejection() -> None:
    catalog = make_kernels().catalog
    history = make_observation_history(catalog, history_records(), start_month=1)
    record = observation_history_metadata(history)
    assert record["schema"] == HISTORY_SCHEMA == "sst-observation-history-v1"
    assert record["fingerprint"] == history.fingerprint
    assert record["catalog_rainfall_fingerprint"] == catalog.rainfall_fingerprint
    assert record["candidate_archive_fingerprint"] is None
    assert [row["year"] for row in record["years"]] == [2000, 2001, 2002, 2003]
    assert record["years"][0]["observed_start"] == {"ticks": ticks(datetime(2000, 1, 1)), "kind": 0}
    assert record["years"][0]["observed_end_exclusive"] == {"ticks": ticks(datetime(2001, 1, 1)), "kind": 0}
    assert record["years"][2]["observed_start"] is None and record["years"][2]["observed_end_exclusive"] is None
    assert record["years"][2]["coverage"] == "unobserved" and record["years"][0]["selection_threshold"] == 1.0
    payload = json.loads(json.dumps(record))
    restored = restore_observation_history(catalog, payload)
    assert restored.fingerprint == history.fingerprint
    assert list(restored.complete_years) == [2000, 2001, 2003]
    # Probability-only catalog edits keep the rainfall identity, so the record still binds.
    assert restore_observation_history(catalog.with_arrival_rate(3.0, "calibrated"), payload).fingerprint == \
        history.fingerprint
    tampered = json.loads(json.dumps(record))
    tampered["years"][3]["validity_evidence"] = "not audited"
    with pytest.raises(ValueError, match="fingerprint"):
        restore_observation_history(catalog, tampered)
    tampered = json.loads(json.dumps(record))
    tampered["years"][1]["selection_threshold"] = 2.0
    with pytest.raises(ValueError, match="Observation history fingerprint mismatch"):
        restore_observation_history(catalog, tampered)
    tampered = json.loads(json.dumps(record))
    tampered["schema"] = "sst-observation-history-v0"
    with pytest.raises(ValueError, match="schema"):
        restore_observation_history(catalog, tampered)
    with pytest.raises(ValueError, match="catalog fingerprint mismatch"):
        restore_observation_history(catalog.truncate_to_top(1), payload)
    # The candidate archive identity is part of the record and of the fingerprint.
    candidates = make_observation_history(catalog, history_records(), candidate_archive_fingerprint="candidates-v1", start_month=1)
    record = json.loads(json.dumps(observation_history_metadata(candidates)))
    assert record["candidate_archive_fingerprint"] == "candidates-v1"
    assert restore_observation_history(catalog, record).fingerprint == candidates.fingerprint != history.fingerprint
    record["candidate_archive_fingerprint"] = "candidates-v2"
    with pytest.raises(ValueError, match="fingerprint"):
        restore_observation_history(catalog, record)


def test_partial_dates_keep_microseconds_and_serialized_ticks() -> None:
    catalog = make_kernels().catalog
    records = history_records()
    end = datetime(2001, 6, 1, 0, 0, 0, 123456)
    records[1].update(coverage="partial", observed_start=datetime(2001, 1, 1), observed_end_exclusive=end)
    history = make_observation_history(catalog, records, start_month=1)
    partial = history.years[1]
    assert partial.coverage == "partial" and partial.observed_end_exclusive == end
    assert partial.observed_end_exclusive_ticks == ticks(datetime(2001, 6, 1)) + 1_234_560
    assert history.complete_years == (2000, 2003)
    payload = observation_history_metadata(history)
    assert payload["years"][1]["observed_end_exclusive"] == {"ticks": ticks(end), "kind": 0}
    assert restore_observation_history(catalog, payload).fingerprint == history.fingerprint
    assert restore_observation_history(catalog, json.loads(json.dumps(payload))).fingerprint == history.fingerprint
    # A serialized record is the same instant; a tick of difference is another declaration.
    records[1]["observed_end_exclusive"] = {"ticks": ticks(end), "kind": 0}
    assert make_observation_history(catalog, records, start_month=1).fingerprint == history.fingerprint
    records[1]["observed_end_exclusive"] = {"ticks": ticks(end) + 1, "kind": 0}
    nudged = make_observation_history(catalog, records, start_month=1)
    assert nudged.fingerprint != history.fingerprint
    assert nudged.years[1].observed_end_exclusive == end  # the datetime view floors to the microsecond
    # The DateTimeKind is kept and hashed: a Utc-kind complete year is accepted and distinct.
    records = history_records()
    records[0].update(observed_start={"ticks": ticks(datetime(2000, 1, 1)), "kind": 1},
                      observed_end_exclusive={"ticks": ticks(datetime(2001, 1, 1)), "kind": 1})
    utc = make_observation_history(catalog, records, start_month=1)
    assert utc.years[0].observed_start_kind == 1
    assert observation_history_metadata(utc)["years"][0]["observed_start"]["kind"] == 1
    assert utc.fingerprint != make_observation_history(catalog, history_records(), start_month=1).fingerprint
    assert restore_observation_history(catalog, json.loads(json.dumps(observation_history_metadata(utc)))) \
        .fingerprint == utc.fingerprint


def test_dictionary_surface_guards() -> None:
    catalog = make_kernels().catalog
    records = history_records()
    records[0]["year"] = 2000.0
    with pytest.raises(ValueError, match="integer"):
        make_observation_history(catalog, records, start_month=1)
    records = history_records()
    records[0]["coverage"] = "Complete"
    with pytest.raises(ValueError, match="coverage must be complete, partial or unobserved"):
        make_observation_history(catalog, records, start_month=1)
    records = history_records()
    records[1].update(coverage="partial", observed_start={"ticks": ticks(datetime(2001, 1, 1))},
                      observed_end_exclusive=datetime(2002, 1, 1))
    with pytest.raises(ValueError, match="ticks and kind"):
        make_observation_history(catalog, records, start_month=1)
    records[1]["observed_start"] = {"ticks": ticks(datetime(2001, 1, 1)), "kind": 3}
    with pytest.raises(ValueError, match="DateTimeKind"):
        make_observation_history(catalog, records, start_month=1)
    records[1]["observed_start"] = {"ticks": float(ticks(datetime(2001, 1, 1))), "kind": 0}
    with pytest.raises(ValueError, match="integer ticks"):
        make_observation_history(catalog, records, start_month=1)
    records = history_records()
    records[2]["coverage"] = "complete"
    del records[3]
    assert make_observation_history(catalog, records, start_month=1).complete_years == (2000, 2001, 2002)
    del records[1]
    with pytest.raises(ValueError, match="Declare every year once"):
        make_observation_history(catalog, records, start_month=1)
