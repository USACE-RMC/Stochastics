"""A small study bundle written to disk: what the study runner leaves for ``compose_study_recipe``, at fixture scale.

Sixteen storms over four years on a 10 x 10 grid of 1 km cells, each a 12-hour block over the whole grid with four days
of temperature; a 2 x 2 watershed of two sub-basins in a whole-grid domain; seasonal weights, a monthly lapse rate and an
elevation grid for SOP v2. The SOP v2+ arm is SOP v2 under the parametric design: its ``parametric.json`` is the study
step's own (``stochastics.study.sst_steps.parametric``), the pooled-GPD parent above ``PARAMETRIC_THRESHOLD``.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from stochastics.gridded.assemble import StormBlock
from stochastics.catalog.blob import BlobProvenance, TemperatureLayout, add_blob_temperature, recode_blob, write_blob
from stochastics.geometry import Grid
from stochastics.geometry.elevation import LapseRate, elevation_from_array
from stochastics.identity import dotnet_ticks
from stochastics.normalization.isopercentile import IsopercentileNormalization, NormalGrid
from stochastics.recipe import GridDeclaration
from stochastics.records.states import StateColumn, StateRecord

ROWS = COLUMNS = 10
STEPS = 12
DAYS = 4
STORMS = 16
GRID_DECLARATION = GridDeclaration(1.0, 48, 6.0, antecedent_offset_steps=6, unit_system="USCustomary")
LAPSE_K_PER_KM = (8.1, 7.9, 7.0, 6.5, 6.0, 5.1, 4.0, 4.2, 5.5, 6.8, 7.6, 8.0)

SOP_V1_RECORD = {"arrival": "poisson", "arrival_rate": 10.0, "critical_duration_hours": 6.0, "erl": "computed",
                 "initial_conditions": "per-year", "normal_grid": "atlas14-100",
                 "options": {"sampling": {"design": "monte-carlo"}, "temperature": {"pet": "none"}},
                 "state_pool": "all-days", "storm_law": "exposure", "temperature": "none", "uncertainty": "storm-rate"}
SOP_V2_RECORD = {"arrival": "poisson", "arrival_rate": None, "critical_duration_hours": 6.0, "erl": "computed",
                 "initial_conditions": "per-year", "normal_grid": "atlas14-100",
                 "options": {"arrivals": {"rate": "counted"}, "sampling": {"design": "importance"}},
                 "state_pool": "all-days", "storm_law": "seasonal", "temperature": "co-transposed",
                 "uncertainty": "storm-rate"}

PARAMETRIC_THRESHOLD = 0.3
"""The SOP v2+ fixture's pooled-GPD threshold, inches."""

PARAMETRIC_SAMPLING = {"design": "parametric", "scope": "poisson", "count": 30, "seed": 11, "pattern_neighbours": 5}
"""The SOP v2+ fixture's sampling: Poisson years, kNN pattern pairing among five donors."""

SOP_V2PLUS_RECORD = SOP_V2_RECORD | {"options": {"arrivals": {"rate": "counted"}, "sampling": PARAMETRIC_SAMPLING,
                                                 "parent": {"kind": "catalog-pooled-gpd",
                                                            "threshold": PARAMETRIC_THRESHOLD}}}

STATE_GUID = "6f1c2a5e-0000-4000-8000-000000000009"
STATE_COLUMN = StateColumn("ic__" + "d" * 64 + "#0.InitialDeficit", "initial-condition", STATE_GUID, "d" * 64 + "#0",
                           "InitialDeficit", "in", "SB1")


def grid() -> Grid:
    """The fixture's catalog grid."""
    return Grid(0.0, 0.0, 1000.0, 1000.0, rows=ROWS, columns=COLUMNS, crs="EPSG:5070")


def storm_dates() -> list[datetime]:
    """Sixteen storm starts over the water years 1990 to 1993, four a year, in date order."""
    first = datetime(1989, 10, 20, 6)
    return [first + timedelta(days=int(d)) for d in np.linspace(0, 1400, STORMS).round()]


def _storms(seed: int, footprint_rows: int = ROWS) -> list[StormBlock]:
    """Each storm a block over the grid's first ``footprint_rows`` rows, heavier toward its own random centre."""
    rng = np.random.default_rng(seed)
    rows, columns = np.mgrid[0:footprint_rows, 0:COLUMNS]
    out = []
    for j, start in enumerate(storm_dates()):
        r, c = rng.uniform(0, footprint_rows), rng.uniform(0, COLUMNS)
        shape = np.exp(-((rows - r) ** 2 + (columns - c) ** 2) / 8.0)
        hours = rng.gamma(2.0, 0.05 * (1 + j % 5), size=(STEPS, 1, 1))
        block = (hours * shape[None, :, :]).astype(np.float32)
        out.append(StormBlock(start, block, footprint_row=0, footprint_column=0, source_row=int(r), source_column=int(c),
                              source_basin_average_depth=float(block.sum(axis=0).mean())))
    return out


def _masks(whole_basin: bool = False, fractions: bool = False,
           stray: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """The geometry members: cells, weights and area of each mask (two sub-basins, a row each, or the basin whole).

    ``fractions`` writes each cell's weight as the fraction of the cell inside, as a study's geometry step does (1 for a
    whole cell); otherwise the cell's area (the earlier fixtures', which only the uniform and site-mixture designs read).
    ``stray`` extends the second sub-basin by one cell outside the watershed, as a sub-basin layer that is not clipped
    to the watershed's boundary does (the Duwamish study's): the sub-basins then do not partition the watershed.
    """
    def cells(pairs):
        return np.array([r * COLUMNS + c for r, c in pairs], dtype=np.int32)

    whole = [(r, c) for r in range(ROWS) for c in range(COLUMNS)]
    watershed = [(4, 4), (4, 5), (5, 4), (5, 5)]
    out = {"watershed": watershed, "domain": whole, "region_watershed": watershed}
    out |= {"sub0": watershed} if whole_basin else {"sub0": [(5, 4), (5, 5)],
                                                     "sub1": ([(3, 4)] if stray else []) + [(4, 4), (4, 5)]}
    return {k: (cells(v), np.full(len(v), 1.0 if fractions else 1e6), 1e6 * len(v)) for k, v in out.items()}


def write_bundle(root: Path, *, arm: str = "sop-v2", seed: int = 3, lapse: bool = True, codec: str = "float32",
                 name: str | None = None, footprint_rows: int = ROWS, whole_basin: bool = False,
                 sampling: dict | None = None, stray: bool = False) -> Path:
    """Write a study bundle under ``root`` (in ``root / name``, by default ``root / arm``); return its folder.

    ``footprint_rows`` limits every storm to the grid's first rows; ``whole_basin`` writes the study geometry of a
    basin without sub-basins (one ``Whole basin`` member, the watershed itself). ``sampling`` replaces the SOP v2+
    arm's ``PARAMETRIC_SAMPLING``; ``stray`` writes sub-basins that do not partition the watershed (``_masks``).
    """
    folder = root / (name or arm)
    tables = folder / "out" / "rainfall"
    tables.mkdir(parents=True)
    (folder / "catalog").mkdir()
    storms = _storms(seed, footprint_rows)
    provenance = BlobProvenance(selection="the study-recipe fixture")
    plain = root / f"{name or arm}-plain.catalog"
    write_blob(plain, grid(), storms, 4.0, provenance=provenance, duration_hours=12.0, time_separation_hours=24.0)
    rng = np.random.default_rng(seed + 1)
    blocks = [270.0 + 10.0 * rng.random((DAYS, footprint_rows, COLUMNS)) for _ in storms]
    blob_name = f"fixture-{arm}.normalized.catalog"
    warm = folder / "catalog" / blob_name if codec == "float32" else root / f"{name or arm}-warm.catalog"
    header = add_blob_temperature(plain, warm, TemperatureLayout(6, DAYS, (DAYS,) * STORMS), blocks)
    if codec != "float32":  # the study step's compressed blob: temperature added to the float32 form, then recoded
        header = recode_blob(warm, folder / "catalog" / blob_name, codec=codec)
    v2 = arm in ("sop-v2", "sop-v2plus")
    record = {"sop-v2": SOP_V2_RECORD, "sop-v2plus": SOP_V2PLUS_RECORD}.get(arm, SOP_V1_RECORD)
    if arm == "sop-v2plus" and sampling is not None:
        record = record | {"options": record["options"] | {"sampling": sampling}}
    rate = 3.25 if v2 else 10.0
    weights_name = "storm_weights_atlas14-100.csv" if v2 else ""
    resolved = {"arrival_rate": rate, "catalog": f"fixture-{arm}-isopercentile.catalog", "normal_grid": "atlas14-100",
                "normalization_record": "normalization.json", "per_year": True, "recipe": record,
                "storm_weights": weights_name}
    (tables / "recipe.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (folder / "normal-grid").mkdir()
    rows, columns = np.mgrid[0:ROWS, 0:COLUMNS]
    depths = 10.0 + 0.2 * rows + 0.1 * columns
    np.savez(folder / "normal-grid" / "atlas14-100.npz", values=depths, gaps=np.zeros((ROWS, COLUMNS), dtype=bool))
    normal = NormalGrid(grid(), depths, 72.0, 0.01, "in", source="fixture Atlas 14")
    record = IsopercentileNormalization("stochastics", "destination_over_source", normal.fingerprint, "fixture Atlas 14",
                                        "", 72.0, 0.01, "in", "a" * 64, "b" * 64, header.content_fingerprint, "c" * 64)
    normalized = {"catalog": blob_name, "normal_grid": "atlas14-100", "normalization": record.to_dict()}
    (tables / "normalized_catalog.json").write_text(json.dumps(normalized, indent=1) + "\n", encoding="utf-8")
    if v2:
        lines = ["# generator: fixture", "# theta: 0", "storm_index,storm_date,day_of_year,weight"]
        for j, start in enumerate(storm_dates()):
            day = start.timetuple().tm_yday
            weight = 0.4 + 0.6 * (1.0 + np.cos(2.0 * np.pi * (day - 120) / 365.0)) / 2.0
            lines.append(f"{j},{start:%Y-%m-%d},{day},{float(weight)!r}")
        (tables / weights_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if v2 and lapse:
        rows = ["# lapse rate: fixture", "month,rate_K_per_km,standard_K_per_km,source"]
        rows += [f"{m},{r:.4f},6.5,estimated" for m, r in enumerate(LAPSE_K_PER_KM, start=1)]
        (tables / "met_lapse_rate.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (folder / "elevation").mkdir()
        terrain = 100.0 + 40.0 * np.add.outer(np.arange(ROWS), np.arange(COLUMNS)).astype(np.float64)
        elevation_from_array(terrain, grid(), units="m", source="fixture terrain").save(
            folder / "elevation" / "elevation-0123456789abcdef01234567.npz")
        exact = LapseRate.monthly([r / 1000.0 for r in LAPSE_K_PER_KM], units="K/m")
        (folder / "elevation" / "lapse-0123456789abcdef01234567.json").write_text(json.dumps(exact.to_dict()),
                                                                                   encoding="utf-8")
    arrays = {"names": np.array(["Whole basin"] if whole_basin else ["South", "North"])}
    for key, (cells, weights, area) in _masks(whole_basin, fractions=arm == "sop-v2plus", stray=stray).items():
        arrays[f"{key}_cells"], arrays[f"{key}_weights"], arrays[f"{key}_area"] = cells, weights, np.array([area])
    np.savez(folder / "geometry.npz", **arrays)
    if arm == "sop-v2plus":
        write_parametric(folder)
    return folder


def write_parametric(folder: Path) -> None:
    """Write the SOP v2+ bundle's ``parametric.json`` and ``parametric_curves.csv`` as the study's step does: its
    curves of the normalized catalog at the study's rate and storm law, on the bundle's geometry."""
    from types import SimpleNamespace

    from stochastics.catalog.blob import load_blob
    from stochastics.recipe.options import SstOptions
    from stochastics.recipe.study import _storm_weights, read_bundle_geometry
    from stochastics.study.sst_steps import parametric

    tables = folder / "out" / "rainfall"
    resolved = json.loads((tables / "recipe.json").read_text("utf-8"))
    options = SstOptions.from_record(resolved["recipe"])
    blob = folder / "catalog" / json.loads((tables / "normalized_catalog.json").read_text("utf-8"))["catalog"]
    catalog = load_blob(blob, mapped=True)[0]
    catalog = catalog.with_selection_weights(_storm_weights(tables / resolved["storm_weights"], catalog),
                                             "study storm_weights: the seasonal storm law")
    catalog = catalog.with_arrival_rate(float(resolved["arrival_rate"]), "calibrated")
    result = parametric.parametric_curves(options, catalog, read_bundle_geometry(folder / "geometry.npz", catalog.grid),
                                          aeps=(0.5, 0.1, 0.02))
    study = SimpleNamespace(tables=tables, recipe=SimpleNamespace(sampling=SimpleNamespace(
        count=options.sampling.count, seed=options.sampling.seed)))
    parametric.write(study, result)


def state_record() -> StateRecord:
    """A daily record over the water years 1985 to 2000 whose value names its day."""
    first = datetime(1984, 10, 1)
    days = (datetime(2000, 10, 1) - first).days
    ticks = np.array([dotnet_ticks(first + timedelta(days=d)) for d in range(days)], dtype=np.int64)
    return StateRecord("USCustomary", (STATE_COLUMN,), ticks, {STATE_COLUMN.name: np.arange(days, dtype=np.float64)})
