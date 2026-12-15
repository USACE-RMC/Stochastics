"""A small synthetic study for the meteorology step's ``write_variant``: a grid, two sub-basins and a region, placements, six storms.

The catalog reader, the masks and the scale table are stood in for (``install``), so the step's own arithmetic runs on arrays built
here: temperature blocks of 28 days on the whole grid, one with a missing hour, a measure of two laws and a basin record of storms.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from stochastics.study.sst_steps import met

SHAPE = (30, 36)
VARIANT = "source-qc"
DAYS = 28
STORM_DATES = (datetime(2001, 1, 20), datetime(2003, 4, 18), datetime(2005, 6, 2), datetime(2008, 7, 30),
               datetime(2011, 10, 12), datetime(2015, 12, 21))
"""Storm dates; the blocks start a day before, so the April, July and December blocks cross a month boundary."""


def masks() -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    """Return the sub-basin names and the masks: two sub-basins, then the watershed."""
    columns = SHAPE[1]
    first = np.array([r * columns + c for r in range(10, 14) for c in range(12, 15)], dtype=np.int64)
    second = np.array([r * columns + c for r in range(10, 14) for c in range(15, 18)], dtype=np.int64)
    rng = np.random.default_rng(5)
    w1, w2 = rng.uniform(0.2, 1.0, first.size), rng.uniform(0.2, 1.0, second.size)
    return ["Sub_A", "Sub_B"], [(first, w1), (second, w2), (np.concatenate([first, second]), np.concatenate([w1, w2]))]


def placements() -> tuple[np.ndarray, np.ndarray]:
    """Return the placement shifts: inside the grid for every mask cell."""
    rng = np.random.default_rng(11)
    return rng.integers(-8, 13, 160), rng.integers(-10, 15, 160)


def blocks() -> list[np.ndarray]:
    """Return each storm's daily-mean kelvin on the whole grid; the third storm misses an hour on day 9 of a strip of cells."""
    rng = np.random.default_rng(17)
    out = []
    for j in range(len(STORM_DATES)):
        base = 268.0 + 4.0 * j + rng.normal(0.0, 3.0, (DAYS, 1, 1))
        block = (base + rng.normal(0.0, 1.5, (DAYS, *SHAPE))).astype(np.float32)
        if j == 2:
            block[9, 18:21, 20:24] = np.nan
        out.append(block)
    return out


def header() -> SimpleNamespace:
    """Return the catalog header the step reads: the storms' exposure and dates, and each block's start and days."""
    storms = [SimpleNamespace(exposure_years=40.0 + 2.0 * j, storm_date=date) for j, date in enumerate(STORM_DATES)]
    starts = [SimpleNamespace(start=datetime(d.year, d.month, d.day) - timedelta(days=1), days=DAYS) for d in STORM_DATES]
    return SimpleNamespace(storms=storms, temperature=SimpleNamespace(storms=starts))


def study(root: Path, *, pet: str = "hamon") -> SimpleNamespace:
    """Write the study's work files under ``root`` and return the study the step reads."""
    tables, work = root / "tables", root / "work"
    tables.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23)
    count = len(STORM_DATES)
    np.save(root / "totals_qc.npy", rng.uniform(0.0, 3.5, (count, *SHAPE)))
    counts = rng.uniform(0.0, 1.0, (2, 3, 2, 1200)) / 4000.0
    np.savez(work / f"{VARIANT}.npz", weights=rng.uniform(0.5, 1.5, count), laws=np.array(["exposure", "seasonal"]),
             rates=np.array([5.0, 5.4]), labels=np.array(["BA", "Sub_A"]), counts=counts)
    rows = ["# generator: test", "scale,depth_in,first_step_end_utc,month"]
    rows += [f"BA,{1.0 + 0.4 * k:g},2004-0{1 + k % 9}-1{k % 9}T00:00:00,{1 + k % 9}" for k in range(12)]
    (tables / "por_storms.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    recipe = SimpleNamespace(temperature=SimpleNamespace(pet=pet))
    return SimpleNamespace(tables=tables, work=work, data_dir=root, totals_qc=root / "totals_qc.npy", record_series=None, years=(1980, 2024),
                           hamon_coefficient=0.0065, recipe=recipe, latitude=38.5, setup=SimpleNamespace(regions={"West": "R1"}),
                           temperature=root / "t.catalog", catalog=root / "t.catalog")


def install(monkeypatch, the_blocks: list[np.ndarray] | None = None) -> None:
    """Stand in for the catalog reader, the masks and the scale table."""
    import stochastics.catalog.blob as blob

    the_blocks = blocks() if the_blocks is None else the_blocks
    grid = SimpleNamespace(rows=SHAPE[0], columns=SHAPE[1])
    names, subs = masks()
    rows, columns = placements()
    monkeypatch.setattr(met, "load_grid", lambda s: (header(), grid))
    monkeypatch.setattr(met, "geometry", lambda s, g: (names, subs, rows, columns))
    monkeypatch.setattr(met, "scale_table", lambda s: (["BA", *names], {"R1": ["Sub_A"]}))
    monkeypatch.setattr(blob, "read_blob_header", lambda path: header())
    monkeypatch.setattr(blob, "temperature_blocks", lambda path: iter(the_blocks))


OUTPUTS = (f"met_monthly_{VARIANT}.csv", f"met_quantiles_{VARIANT}.csv", f"met_density_{VARIANT}.csv", f"rain_volume_{VARIANT}.csv")
"""The tables ``write_variant`` writes."""
