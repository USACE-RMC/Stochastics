"""The machine-readable stream registry (the identity-and-seeding section 8.1)."""

from __future__ import annotations

import pytest

from stochastics.knowledge.epistemic import ordinal_sorted
from stochastics.streams import (
    PROPOSED_STREAMS,
    REGISTRY,
    StreamSpec,
    pool_percentile_slot,
    pool_row_slot,
    pool_row_stream,
    resolve,
)

TOKEN = "0f" * 32 + "#10"


@pytest.mark.parametrize(("name", "pattern", "table"), [
    ("Storms", "Storms", "forcing"),
    ("StartingPools", "StartingPools", "model"),
    ("StartingPool:" + TOKEN, "StartingPool:{token}", "model"),
    ("StartingPool:" + TOKEN + ".Uncertainty", "StartingPool:{token}.Uncertainty", "knowledge"),
    ("StartingPool:" + TOKEN + ".Percentile", "StartingPool:{token}.Percentile", "reserved"),
    ("StartingPool:" + TOKEN + ".Row", "StartingPool:{token}.Row", "reserved"),

    ("Epistemic:FrequencyCurve", "Epistemic:{consumer}", "knowledge"),
    ("Chain:precipitation.Variant", "Chain:<role>.Variant", "forcing"),
    ("Magnitude#7", "{name}#{high}", "reserved"),
    ("IndependentEvents:SeverityBands", "IndependentEvents:SeverityBands", "forcing"),
    ("AnnualMaxima:Probabilities#3", "{name}#{high}", "reserved"),
    (TOKEN, "{item}", "model"),
    ("ForwardUncertainty.Noise", "ForwardUncertainty.Noise", "diagnostic"),
])
def test_concrete_names_resolve_to_their_rows(name: str, pattern: str, table: str) -> None:
    spec = resolve(name)
    assert (spec.pattern, spec.table) == (pattern, table)


def test_the_pool_row_stream_and_the_percentile_slot_are_distinct_names() -> None:
    # Arrange
    stream, slot = pool_row_stream(TOKEN), pool_percentile_slot(TOKEN)

    # Act
    stream_row, slot_row = resolve(stream), resolve(slot)

    # Assert: one meaning per name; the slot is a reserved slot name, never a derived stream.
    assert stream == "StartingPool:" + TOKEN + ".Uncertainty" and slot == "StartingPool:" + TOKEN + ".Percentile"
    assert (stream_row.table, slot_row.table) == ("knowledge", "reserved")
    assert "kind percentile" in slot_row.consumer and "not drawn" in slot_row.drawn_when
    assert len({spec.pattern for spec in REGISTRY}) == len(REGISTRY)
    # The slot name sorts like its model consumer: '.' (0x2E) is below every digit.
    tokens = ["0f" * 32 + f"#{k}" for k in (2, 10, 1)]
    slots = ordinal_sorted(pool_percentile_slot(t) for t in tokens)
    consumers = ordinal_sorted("StartingPool:" + t for t in tokens)
    assert [name.removesuffix(".Percentile") for name in slots] == consumers


def test_the_pool_row_slot_is_a_reserved_slot_name_distinct_from_its_stream() -> None:
    # Arrange
    stream, row_slot = pool_row_stream(TOKEN), pool_row_slot(TOKEN)

    # Act
    stream_row, slot_row = resolve(stream), resolve(row_slot)

    # Assert: the curve-ensemble row slot draws from the row-pick stream but never shares its name.
    assert row_slot == "StartingPool:" + TOKEN + ".Row" and row_slot != stream
    assert (stream_row.table, slot_row.table) == ("knowledge", "reserved")
    assert "kind row" in slot_row.consumer and stream_row.pattern in slot_row.drawn_when


RATIFIED = ("PoissonYears.Assign", "EventDate.Year", "ArrivalYears.Activity", "ArrivalYears.Slots")


@pytest.mark.parametrize("name", RATIFIED)
def test_ratified_streams_resolve_without_proposed(name: str) -> None:
    # Act: the four ratified streams are normative; no include_proposed is needed.
    spec = resolve(name)

    # Assert
    assert (spec.pattern, spec.table, spec.owner, spec.status) == (name, "forcing", "forcing", "normative")
    assert spec.layout.startswith("SP table") and "package-only" in spec.drawn_when


def test_the_parametric_years_and_regional_z_streams_are_normative_forcing_rows() -> None:
    from stochastics.recipe.sst import BELOW_THRESHOLD_COUNT_STREAM, BELOW_THRESHOLD_PAIR_STREAM
    from stochastics.recipe.study import REGIONAL_Z_STREAM

    # Arrange: the three streams §8.1 added last.
    added = (BELOW_THRESHOLD_COUNT_STREAM, BELOW_THRESHOLD_PAIR_STREAM, REGIONAL_Z_STREAM)

    # Act
    rows = [resolve(name) for name in added]

    # Assert: normative forcing rows, matched without include_proposed; nothing is proposed any more.
    assert PROPOSED_STREAMS == ()
    assert all((spec.status, spec.table, spec.owner) == ("normative", "forcing", "forcing") for spec in rows)
    assert all("package-only" in spec.drawn_when for spec in rows)
    patterns = [spec.pattern for spec in REGISTRY]
    # The ratified rows follow EventDate.Window, then the block-year layout and the fragility rows; the three added
    # rows close the forcing section before the knowledge rows, in §8.1 order.
    forcing = [spec.pattern for spec in REGISTRY if spec.table == "forcing"]
    end = forcing.index("SeasonalWholeYears.Counts")
    assert forcing[end - 12:end] == ["EventDate.Window", *RATIFIED, "BlockYears.Layout", *FRAGILITY_ROWS, *added]
    assert patterns.index(REGIONAL_Z_STREAM) + 1 == patterns.index("SeasonalWholeYears.Counts")


def test_the_seasonal_whole_year_stream_closes_the_forcing_rows() -> None:
    from stochastics.recipe.sst import SEASONAL_WHOLE_YEARS_STREAM

    # Act
    spec = resolve(SEASONAL_WHOLE_YEARS_STREAM)
    forcing = [s.pattern for s in REGISTRY if s.table == "forcing"]

    # Assert: after the regional-Z row; only the appended rows follow it before the knowledge rows
    assert (spec.status, spec.table, spec.owner) == ("normative", "forcing", "forcing")
    assert "package-only" in spec.drawn_when
    assert forcing[forcing.index(SEASONAL_WHOLE_YEARS_STREAM) + 1:] == list(APPENDED_FORCING_ROWS)


FRAGILITY_ROWS = ("Fragility.Capacity:{token}", "Fragility.Capacity:{token}.{mode}", "Fragility.Location:{segment}")
APPENDED_FORCING_ROWS = ("ParameterSet.Event", "EventDate.Day", "WaterYearCells.Layout")
"""Forcing rows appended after SeasonalWholeYears.Counts, in order (rows are appended, never reordered)."""


@pytest.mark.parametrize(("name", "pattern"), [
    ("Fragility.Capacity:" + TOKEN, FRAGILITY_ROWS[0]),
    ("Fragility.Capacity:" + TOKEN + ".PFM-1", FRAGILITY_ROWS[1]),
    ("Fragility.Location:upper reach", FRAGILITY_ROWS[2]),
])
def test_the_fragility_streams_are_normative_forcing_rows(name: str, pattern: str) -> None:
    # Act: the per-year capacity, failure-mode and breach-site streams that add_fragility draws.
    from stochastics.recipe.fragility import capacity_stream, location_stream

    spec = resolve(name)

    # Assert
    assert (spec.pattern, spec.table, spec.owner, spec.status) == (pattern, "forcing", "forcing", "normative")
    assert name in (capacity_stream(TOKEN), capacity_stream(TOKEN, "PFM-1"), location_stream("upper reach"))


def test_event_date_window_is_normative() -> None:
    spec = resolve("EventDate.Window")
    assert spec.status == "normative" and (spec.table, spec.owner) == ("forcing", "forcing")
    assert "min(floor(u n), n - 1)" in spec.consumer and "seasonal-kernel" in spec.consumer


def test_the_event_sampler_streams_are_normative_and_the_old_proposals_are_gone() -> None:
    # Arrange: the registry names the IID, annual-maximum and parent-strata streams.
    from stochastics.recipe.sst import ANNUAL_MAXIMA_STREAMS, INDEPENDENT_EVENT_STREAMS, PARENT_EVENT_STREAMS

    # Act
    names = INDEPENDENT_EVENT_STREAMS + ANNUAL_MAXIMA_STREAMS + PARENT_EVENT_STREAMS
    rows = [resolve(name) for name in names]

    # Assert
    assert [spec.pattern for spec in rows] == list(names)
    assert {spec.status for spec in rows} == {"normative"} and {spec.table for spec in rows} == {"forcing"}
    assert PARENT_EVENT_STREAMS == ("ParentEvents:Strata", "ParentEvents:Magnitudes", "ParentEvents:Patterns")
    for old in ("IidBands", "IidStorms", "IidPlacements", "IidMagnitudes", "ParentEvents:Bins"):
        with pytest.raises(KeyError):
            resolve(old, include_proposed=True)


def test_rows_are_unique_and_checked() -> None:
    patterns = [spec.pattern for spec in REGISTRY]
    assert len(patterns) == len(set(patterns))
    with pytest.raises(ValueError):
        StreamSpec("X", "elsewhere", "", "", "", "")
    with pytest.raises(KeyError):
        resolve("NotAStream")


def test_the_transposition_domain_bootstrap_stream_is_a_normative_forcing_row() -> None:
    # Arrange: the stream name the domain bootstrap draws its years from.
    from stochastics.domain.similarity import BOOTSTRAP_STREAM

    # Act
    spec = resolve(BOOTSTRAP_STREAM)

    # Assert
    assert (spec.pattern, spec.table, spec.status) == ("TranspositionDomain:Bootstrap", "forcing", "normative")
    assert "bootstrap_l_moments" in spec.consumer and "PCG64" in spec.layout
    assert resolve(BOOTSTRAP_STREAM + "#3").pattern == "{name}#{high}"


@pytest.mark.parametrize(("name", "pattern"), [
    ("grow/subsample/0", "grow/subsample/{index}"),
    ("grow/subsample/17", "grow/subsample/{index}"),
    ("synthetic-env/storms", "synthetic-env/storms"),
    ("synthetic-env/season", "synthetic-env/season"),
    ("region.homogeneity/growth/7", "region.homogeneity/growth/{index}"),
    ("region.homogeneity/search/3", "region.homogeneity/search/{index}"),
    ("region.homogeneity", "region.homogeneity"),
    ("region.homogeneity/99", "region.homogeneity/{index}"),
    ("ICDependence.Null", "ICDependence.Null"),
    ("UQPreview:YearBlocks", "UQPreview:YearBlocks"),
    ("ArrivalFit:Bootstrap", "ArrivalFit:Bootstrap"),
    ("ArrivalFit:IidMarkTest", "ArrivalFit:IidMarkTest"),
])
def test_the_region_and_initial_condition_diagnostic_streams_resolve(name: str, pattern: str) -> None:
    spec = resolve(name)
    assert (spec.pattern, spec.table, spec.status) == (pattern, "diagnostic", "normative")
    assert "package-only" in spec.drawn_when


def test_the_region_and_initial_condition_streams_are_the_ones_the_modules_draw() -> None:
    from stochastics.recipe.ic_diagnostics import DEPENDENCE_STREAM
    from stochastics.domain.grow import homogeneity

    assert resolve(DEPENDENCE_STREAM).pattern == "ICDependence.Null"
    assert resolve(homogeneity._STREAM).pattern == "region.homogeneity"


def test_the_parameter_set_stream_is_a_normative_forcing_row() -> None:
    from stochastics.recipe.parameter_sets import PARAMETER_SET_STREAM

    spec = resolve(PARAMETER_SET_STREAM)
    assert (spec.pattern, spec.status, spec.table, spec.owner) == (PARAMETER_SET_STREAM, "normative", "forcing",
                                                                   "forcing")
    assert "package-only" in spec.drawn_when
