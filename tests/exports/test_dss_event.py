"""One DSS file per storm-transposition event: the storm's precipitation and the event's own temperature.

hms-runner 6ebfd39 copies one DSS file per storm name and keeps the grids whose name contains that name, so a v2
event whose temperature is lapse-adjusted at its own placement needs a storm name, a DSS file and a grid entry of
its own (``event_storm_name``, ``export_event``, ``stochastics.exports.hms_grid.storm_grid_records``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stochastics.exports.dss import event_storm_name


def test_event_storm_names_are_hms_runner_names() -> None:
    from datetime import date, datetime

    assert event_storm_name(42, date(2015, 12, 7)) == "e000042_20151207"
    assert event_storm_name(7, datetime(2015, 12, 7, 6), width=3) == "e007_20151207"
    assert event_storm_name(1, np.datetime64("2015-12-07T06")) == "e000001_20151207"


def test_hms_runner_names_hold_no_st_and_none_contains_another() -> None:
    from datetime import date

    # hms-runner selects by StormPath.contains(stormName) and upper-cases "st" in its DSS copy only.
    names = [event_storm_name(number, date(2015, 12, 7)) for number in (1, 10, 100, 1000, 10000)]
    assert not any("st" in name for name in names)
    for one in names:
        for other in names:
            assert one == other or one not in other


@pytest.mark.parametrize(("number", "width"), [(0, 6), (-1, 6), (1_000_000, 6), (5, 0)])
def test_event_storm_name_refusals(number: int, width: int) -> None:
    from datetime import date

    with pytest.raises(ValueError):
        event_storm_name(number, date(2015, 12, 7), width=width)


def test_event_storm_name_refuses_a_non_date() -> None:
    with pytest.raises(TypeError):
        event_storm_name(1, "2015-12-07")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NaT"):
        event_storm_name(1, np.datetime64("NaT", "D"))


def test_export_event_writes_precipitation_then_the_events_temperature(tmp_path: Path) -> None:
    pytest.importorskip("hecdss")
    pytest.importorskip("pyproj")
    from hecdss import HecDss

    from apply.test_temperature_lapse import MONTHLY, ROWS, COLUMNS, Basin, _recipe
    from stochastics.apply.temperature import transposed_temperature_grid
    from stochastics.exports.dss import ShgGrids, export_event, grid_pathname, storm_stamps
    from stochastics.recipe.temperature import with_temperature

    # Arrange: the lapse test basin, and the storm's precipitation on its SHG cells.
    rng = np.random.default_rng(11)
    basin = Basin(rng.uniform(255.0, 295.0, (3, ROWS, COLUMNS)).astype(np.float32),
                  rng.uniform(100.0, 2500.0, (ROWS, COLUMNS)), wide=True)
    recipe = with_temperature(_recipe(basin), basin.catalog, basin.temperature, elevation=basin.elevation,
                              lapse_rate=MONTHLY)
    events = recipe.events()
    event = int(events["event_index"][0])
    storm_date = basin.catalog.storms[0].storm_date
    rain = ShgGrids("precipitation", storm_date, rng.uniform(0.0, 5.0, (3, ROWS, COLUMNS)), 0, 0)
    path = tmp_path / "event.dss"

    # Act
    written = export_event(path, recipe, basin.kernels, basin.temperature, event_id=event, precipitation=rain,
                           area_name="Basin", elevation=basin.elevation, lapse_rate=MONTHLY)

    # Assert: the storm's three precipitation records, then the event's three daily temperature records.
    stamps = storm_stamps(storm_date, 3)
    assert written.precipitation == tuple(grid_pathname("precipitation", stamp, "Basin") for stamp in stamps)
    assert written.temperature == (f"/SHG4K/BASIN/TEMPERATURE/31JAN2016:0000/31JAN2016:2400/EVENT{event}/",
                                   f"/SHG4K/BASIN/TEMPERATURE/01FEB2016:0000/01FEB2016:2400/EVENT{event}/",
                                   f"/SHG4K/BASIN/TEMPERATURE/02FEB2016:0000/02FEB2016:2400/EVENT{event}/")
    expected = transposed_temperature_grid(basin.kernels, basin.temperature, int(events["storm_index"][0]),
                                           int(events["placement_index"][0]), elevation=basin.elevation,
                                           lapse_rate=MONTHLY)
    HecDss.set_global_debug_level(1)
    dss = HecDss(str(path))
    try:
        first = dss.get(written.precipitation[0])
        assert first.dataUnits == "MM"
        for day, pathname in enumerate(written.temperature):
            cells = np.asarray(dss.get(pathname).data, dtype=np.float32).reshape(2, 3)
            assert np.array_equal(cells, (expected[day] - 273.15).astype(np.float32))
    finally:
        dss.close()


def test_export_event_refuses_another_storms_precipitation_and_an_existing_file(tmp_path: Path) -> None:
    pytest.importorskip("hecdss")
    pytest.importorskip("pyproj")
    from datetime import timedelta

    from apply.test_temperature_lapse import ROWS, COLUMNS, Basin, _recipe
    from stochastics.exports.dss import ShgGrids, export_event
    from stochastics.recipe.temperature import with_temperature

    basin = Basin()
    recipe = with_temperature(_recipe(basin), basin.catalog, basin.temperature)
    event = int(recipe.events()["event_index"][0])
    storm_date = basin.catalog.storms[0].storm_date
    elsewhere = ShgGrids("precipitation", storm_date + timedelta(hours=1), np.ones((3, ROWS, COLUMNS)), 0, 0)
    with pytest.raises(ValueError, match="window start"):
        export_event(tmp_path / "a.dss", recipe, basin.kernels, basin.temperature, event_id=event,
                     precipitation=elsewhere, area_name="Basin")
    rain = ShgGrids("precipitation", storm_date, np.ones((3, ROWS, COLUMNS)), 0, 0)
    export_event(tmp_path / "b.dss", recipe, basin.kernels, basin.temperature, event_id=event, precipitation=rain,
                 area_name="Basin")
    with pytest.raises(FileExistsError):
        export_event(tmp_path / "b.dss", recipe, basin.kernels, basin.temperature, event_id=event,
                     precipitation=rain, area_name="Basin")
    with pytest.raises(ValueError, match="routed"):
        export_event(tmp_path / "c.dss", recipe, basin.kernels, basin.temperature, event_id=10_000,
                     precipitation=rain, area_name="Basin")
    from stochastics.geometry.elevation import LapseRate

    with pytest.raises(ValueError):  # an adjustment the recipe does not declare: nothing is left behind
        export_event(tmp_path / "e.dss", recipe, basin.kernels, basin.temperature, event_id=event,
                     precipitation=rain, area_name="Basin", elevation=basin.elevation,
                     lapse_rate=LapseRate.constant(0.0065))
    assert not (tmp_path / "e.dss").exists()
    temperature_grids = ShgGrids("temperature", storm_date, np.full((3, ROWS, COLUMNS), 280.0), 0, 0)
    with pytest.raises(ValueError, match="precipitation"):
        export_event(tmp_path / "d.dss", recipe, basin.kernels, basin.temperature, event_id=event,
                     precipitation=temperature_grids, area_name="Basin")
