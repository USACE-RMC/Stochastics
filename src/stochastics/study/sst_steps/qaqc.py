"""Quality control of the storm catalog and the AORC sub-basin record: errors identified, errors corrected, an audit trail.

``stochastics.gridded.quality`` flags hourly values at a threshold and never changes them, so a blob keeps its bytes and
fingerprints. This tool adds the decision and the repair, driven by the properties of ``QaqcSettings``, and likewise leaves
the blob alone: corrections live in a sparse patch beside it and in corrected storm totals, which
``measure.py`` reads.

**Severity.** An *error* is corrected and logged, value by value. A *warning* is listed for a reviewer and left as it is.

Catalog rules, per storm hour and cell:

- ``hard_limit`` (error): an hourly depth at or above ``hourly_hard_limit_in``, which no storm produces.
- ``isolated`` (error): an hourly depth at or above ``isolation_floor_in`` and above ``isolation_ratio`` times the median of
  the surrounding ``window_cells`` square, the cell itself left out: a value its neighbours do not support. The floor sits
  above ordinary convective cores, and an hour is screened ``passes`` times because spikes can support each other.
- ``high_supported`` (warning): an hourly depth at or above ``hourly_review_in`` that its neighbours do support.

Storm rules: ``non_finite`` and ``negative`` values (errors, refused, because a replacement could hide a decode fault),
``speckled_storm`` (``speckled_storm_cell_hours`` errors in one storm), ``dry_storm`` (a storm whose largest cell total is under ``dry_storm_in``), ``close_storms`` (two storms starting within
``separation_hours``), and ``source_outside`` (a storm whose recorded source cell lies off the grid). The last four are
warnings. After the hourly repair the storm's total field is checked again: a remaining total at or above
``total_floor_in`` and above ``total_ratio`` times its ``total_window_cells`` median is a ``total_isolated`` warning.

**Correction.** A flagged cell-hour takes the median of its neighbours in that hour. The patch keeps storm, step, cell, rule,
the value found and the value written, so the repair can be undone or applied to the blob.

Record rules, per sub-basin hour: ``record_spike`` (error) is an hourly depth at or above ``record_floor_in`` and above
``record_ratio`` times the median of the ``record_neighbours`` nearest sub-basins in that hour; it takes that median, as does
any other sub-basin of that hour at or above ``record_companion_floor_in`` passing the same ratio. The floor sits above what a
small sub-basin's convection reaches: the record is a mean over its 1-km cells, so a real hour of 1-2 in over a few square
miles is ordinary, and only a large spike survives the mean.

Writes the patch, the flags and ``storm_totals_qc.npy`` in the study's work folder, and among its tables: ``qaqc_settings.json``, ``qaqc_checks.csv``, ``qaqc_rules.csv``, ``qaqc_storms.csv``, ``qaqc_record.csv`` and the
corrected ``record_patch.csv`` that the ``record`` step, which follows, applies. A study with one basin has no neighbours to compare, so it screens the catalog alone.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS, Table, catalog_blocks, num, omit, stamp
from stochastics.study.sst_steps.measure import STORM_WINDOWS, critical_steps, load_grid, window_totals
from stochastics.study.sst_steps.record import screened_record
from stochastics.study.sst_study import SstStudy

__all__ = ["QaqcSettings", "neighbour_median", "record_spikes", "run", "screen_block", "screen_hour", "storm_checks"]

SCRIPT = "stochastics.study.sst_steps.qaqc"


@dataclass(frozen=True)
class QaqcSettings:
    """The properties of a quality-control run; a JSON file overrides any of them.

    Parameters
    ----------
    hourly_hard_limit_in : float
        An hourly cell depth at or above this is an error whatever its neighbours say.
    hourly_review_in : float
        An hourly cell depth at or above this, with support, is a warning.
    isolation_floor_in : float
        The smallest hourly depth the isolation rule looks at.
    isolation_ratio : float
        The multiple of the neighbours' median that marks an unsupported value.
    window_cells : int
        The odd side of the neighbourhood square of the hourly rules.
    passes : int
        How many times an hour is screened: spikes can support each other until the worst are repaired.
    speckled_storm_cell_hours : int
        A storm with this many errors is a warning for a reviewer: the field itself is suspect.
    total_floor_in : float
        The smallest storm-total depth the check of the repaired total field looks at.
    total_ratio : float
        The multiple of the neighbours' median that marks an unsupported total.
    total_window_cells : int
        The odd side of the neighbourhood square of the total check.
    dry_storm_in : float
        A storm whose largest cell total is under this is a warning.
    separation_hours : float
        Two storms starting closer than this are a warning.
    record_floor_in : float
        The hourly sub-basin depth that, above ``record_ratio`` times its neighbours' median, marks a record spike.
    record_companion_floor_in : float
        In a spike's hour, other sub-basins at or above this that pass the same ratio are corrected too.
    record_ratio : float
        The multiple of the neighbours' median that marks a record spike.
    record_neighbours : int
        How many nearest sub-basins a record hour is compared with.
    correct : bool
        False identifies errors and changes nothing.
    """

    hourly_hard_limit_in: float = 15.0
    hourly_review_in: float = 8.0
    isolation_floor_in: float = 6.0
    isolation_ratio: float = 5.0
    window_cells: int = 5
    passes: int = 4
    speckled_storm_cell_hours: int = 100
    total_floor_in: float = 20.0
    total_ratio: float = 2.5
    total_window_cells: int = 7
    dry_storm_in: float = 1.0
    separation_hours: float = 72.0
    record_floor_in: float = 5.0
    record_companion_floor_in: float = 1.0
    record_ratio: float = 5.0
    record_neighbours: int = 6
    correct: bool = True

    @classmethod
    def from_file(cls, path: str | Path | None) -> QaqcSettings:
        """Return the defaults overridden by a JSON file; an unknown property is refused.

        Parameters
        ----------
        path : str or pathlib.Path or None
            The JSON file of property names and values; None gives the defaults.

        Returns
        -------
        QaqcSettings
            The properties.

        Raises
        ------
        ValueError
            If the file does not hold a JSON object or names an unknown property.
        """
        if path is None:
            return cls()
        return cls.from_dict(json.loads(Path(path).read_text("utf-8")))

    @classmethod
    def from_dict(cls, document: dict) -> QaqcSettings:
        """Return the defaults overridden by a mapping, a study file's ``qaqc`` block; an unknown property is refused.

        Parameters
        ----------
        document : dict
            Property names and values.

        Returns
        -------
        QaqcSettings
            The properties.

        Raises
        ------
        ValueError
            If the document is not a mapping or names an unknown property.
        """
        if not isinstance(document, dict):
            raise ValueError(f"The quality-control properties must be a JSON object; got {document!r}.")  # noqa: TRY004 - a study file's error is a ValueError
        unknown = set(document) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown quality-control properties: {sorted(unknown)}.")
        return cls(**document)


def neighbour_median(values: np.ndarray, rows: np.ndarray, columns: np.ndarray, window: int) -> np.ndarray:
    """Return the median of the ``window`` square around each listed cell of a field, the cell itself left out.

    The square is cut at the field's edges.

    Parameters
    ----------
    values : numpy.ndarray
        The field, rows by columns.
    rows, columns : numpy.ndarray
        The listed cells.
    window : int
        The odd side of the square, cells.

    Returns
    -------
    numpy.ndarray
        Each listed cell's neighbour median, NaN ignored.
    """
    half = window // 2
    medians = np.zeros(rows.size)
    for k, (r, c) in enumerate(zip(rows.tolist(), columns.tolist(), strict=True)):
        patch = values[max(0, r - half):r + half + 1, max(0, c - half):c + half + 1].astype(float).copy()
        patch[min(r, half), min(c, half)] = np.nan
        medians[k] = np.nanmedian(patch)
    return medians


def screen_hour(field: np.ndarray, settings: QaqcSettings) -> list[tuple[int, int, str, float, float]]:
    """Return the flags of one hour's field as (row, column, rule, value, neighbour median).

    Parameters
    ----------
    field : numpy.ndarray
        One hour's depths, rows by columns, in.
    settings : QaqcSettings
        The thresholds.

    Returns
    -------
    list of tuple
        One flag per cell at or above the smallest threshold that breaks a rule: ``hard_limit``, else ``isolated``, else
        ``high_supported``.
    """
    floor = min(settings.isolation_floor_in, settings.hourly_review_in, settings.hourly_hard_limit_in)
    rows, columns = np.nonzero(field >= floor)
    if rows.size == 0:
        return []
    medians = neighbour_median(field, rows, columns, settings.window_cells)
    out = []
    for r, c, median in zip(rows.tolist(), columns.tolist(), medians.tolist(), strict=True):
        value = float(field[r, c])
        if value >= settings.hourly_hard_limit_in:
            out.append((r, c, "hard_limit", value, median))
        elif value >= settings.isolation_floor_in and value > settings.isolation_ratio * median:
            out.append((r, c, "isolated", value, median))
        elif value >= settings.hourly_review_in:
            out.append((r, c, "high_supported", value, median))
    return out


def screen_block(block: np.ndarray, settings: QaqcSettings) -> tuple[list[tuple], np.ndarray]:
    """Return a storm block's flags as (step, row, column, rule, value, replacement) and the corrected block.

    Errors take their neighbours' median when ``settings.correct`` holds; warnings keep their value.

    Parameters
    ----------
    block : numpy.ndarray
        A storm's hourly depths, steps by rows by columns, in.
    settings : QaqcSettings
        The thresholds, the passes and whether to correct.

    Returns
    -------
    tuple
        The flags, one per flagged cell-hour with its first rule, the value found and the value written; and the corrected
        block, ``block`` itself when nothing changed.
    """
    flags = []
    corrected = block
    for step in range(block.shape[0]):
        found: dict[tuple[int, int], list] = {}
        hour = block[step].copy()
        repaired = False
        for _ in range(settings.passes if settings.correct else 1):
            changed = False
            for r, c, rule, value, median in screen_hour(hour, settings):
                entry = found.setdefault((r, c), [rule, value, value])
                if rule == "high_supported":
                    continue
                entry[0] = "isolated" if entry[0] == "high_supported" else entry[0]
                if settings.correct:
                    hour[r, c] = median
                    entry[2] = median
                    changed = repaired = True
            if not changed:
                break
        if repaired:
            if corrected is block:
                corrected = block.copy()
            corrected[step] = hour
        flags.extend((step, r, c, *entry) for (r, c), entry in found.items())
    return flags, corrected


def storm_checks(storms, settings: QaqcSettings, grid_shape: tuple[int, int], largest_total: np.ndarray) -> list[tuple[int, str, str]]:
    """Return the storm-level warnings as (storm, rule, detail).

    Parameters
    ----------
    storms : list
        The catalog's storms, each with ``storm_date``, ``source_row`` and ``source_column``.
    settings : QaqcSettings
        The thresholds.
    grid_shape : tuple of int
        The catalog grid's rows and columns.
    largest_total : numpy.ndarray
        Each storm's largest cell total, in.

    Returns
    -------
    list of tuple
        The ``close_storms``, ``dry_storm`` and ``source_outside`` warnings.
    """
    out = []
    starts = np.array([s.storm_date.timestamp() for s in storms])
    order = np.argsort(starts, kind="stable")
    gaps = np.diff(starts[order]) / 3600.0
    for k in np.flatnonzero(gaps < settings.separation_hours).tolist():
        out.append((int(order[k + 1]), "close_storms", f"starts {gaps[k]:g} h after storm {int(order[k])}"))
    for j, storm in enumerate(storms):
        if largest_total[j] < settings.dry_storm_in:
            out.append((j, "dry_storm", f"largest cell total {largest_total[j]:.2f} in"))
        if not (0 <= storm.source_row < grid_shape[0] and 0 <= storm.source_column < grid_shape[1]):
            out.append((j, "source_outside", f"source cell {storm.source_row}, {storm.source_column}"))
    return out


def record_spikes(rain: np.ndarray, centres: np.ndarray, settings: QaqcSettings) -> list[tuple[int, int, float, float]]:
    """Return the record's spikes as (hour, sub-basin, value, neighbours' median).

    Only the hours holding a value at or above ``record_floor_in`` that passes the ratio are read; in them every sub-basin at or
    above ``record_companion_floor_in`` that passes the ratio is a spike.

    Parameters
    ----------
    rain : numpy.ndarray
        Hours by sub-basins, in.
    centres : numpy.ndarray
        Each sub-basin's centre, ``(sub-basins, 2)``, km.
    settings : QaqcSettings
        The thresholds and the count of neighbours.

    Returns
    -------
    list of tuple
        The spikes.
    """
    distance = np.hypot(*(centres[:, None] - centres[None, :]).transpose(2, 0, 1))
    nearest = np.argsort(distance, axis=1)[:, 1:settings.record_neighbours + 1]

    def passing(floor: float, chosen: np.ndarray) -> list[tuple[int, int, float, float]]:
        hours, subs = np.nonzero(rain[chosen] >= floor)
        hours = chosen[hours]
        medians = np.median(rain[hours[:, None], nearest[subs]], axis=1)
        keep = rain[hours, subs] > settings.record_ratio * medians
        return [(int(h), int(s), float(rain[h, s]), float(m)) for h, s, m in zip(hours[keep], subs[keep], medians[keep], strict=True)]

    spikes = passing(settings.record_floor_in, np.arange(rain.shape[0]))
    if not spikes:
        return []
    return passing(settings.record_companion_floor_in, np.unique([s[0] for s in spikes]))


def run(study: SstStudy, progress=NO_PROGRESS, settings: QaqcSettings | None = None) -> None:
    """Screen the catalog and the record, write the patch, the corrected totals and the tables; ``settings`` default the study's ``qaqc``.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the storms.
    settings : QaqcSettings, optional
        The properties; default the study's ``qaqc``, else the defaults.

    Raises
    ------
    RuntimeError
        If the catalog holds a non-finite or negative value.
    """
    settings = settings or study.qaqc or QaqcSettings()
    out = study.tables
    out.mkdir(parents=True, exist_ok=True)
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    storms = header.storms
    stack = np.zeros((len(storms), *shape))
    flags = []
    non_finite = negative = 0
    largest = np.zeros(len(storms))
    steps = critical_steps(storms, study.recipe.critical_duration_hours)
    windows = np.load(study.work / STORM_WINDOWS) if steps is not None else None
    for j, _storm, block in catalog_blocks(study.catalog):
        non_finite += int((~np.isfinite(block)).sum())
        negative += int((block < 0).sum())
        found, corrected = screen_block(block, settings)
        flags.extend((j, *row) for row in found)
        total = corrected.sum(axis=0, dtype=np.float64) if windows is None else window_totals(corrected, steps)[windows[j]]
        stack[j] = total
        largest[j] = total.max()
        progress.count(j + 1, len(storms))
    if non_finite or negative:
        raise RuntimeError(f"The catalog holds {non_finite} non-finite and {negative} negative values.")
    warnings = storm_checks(storms, settings, shape, largest)
    half = settings.total_window_cells
    total_flags = []
    for j in range(len(storms)):
        field = stack[j]
        rows, columns = np.nonzero(field >= settings.total_floor_in)
        if rows.size:
            medians = neighbour_median(field, rows, columns, half)
            for r, c, m in zip(rows.tolist(), columns.tolist(), medians.tolist(), strict=True):
                if field[r, c] > settings.total_ratio * m:
                    total_flags.append((j, r, c, float(field[r, c]), m))
    study.work.mkdir(parents=True, exist_ok=True)
    np.save(study.work / "storm_totals_qc.tmp.npy", stack)
    (study.work / "storm_totals_qc.tmp.npy").replace(study.totals_qc)
    np.savez_compressed(study.work / "qaqc_patch.npz", storm=np.array([f[0] for f in flags], np.int32),
                        step=np.array([f[1] for f in flags], np.int16), row=np.array([f[2] for f in flags], np.int16),
                        column=np.array([f[3] for f in flags], np.int16), rule=np.array([f[4] for f in flags]),
                        found_in=np.array([f[5] for f in flags], np.float32), written_in=np.array([f[6] for f in flags], np.float32))

    record = screened_record(study)
    spikes = []
    if record is not None:
        geometry = np.load(study.geometry)
        names = [str(n) for n in geometry["names"]]
        centres = []
        cell_km = grid.cell_width / 1000.0
        for i in range(len(names)):
            rows, columns = np.divmod(geometry[f"sub{i}_cells"].astype(np.int64), grid.columns)
            centres.append((rows.mean() * cell_km, columns.mean() * cell_km))
        order = [record.subbasins.index(n) for n in names]
        spikes = record_spikes(record.precipitation[:, order], np.array(centres), settings)
        stamps = record.stamps()

    (out / "qaqc_settings.json").write_bytes((json.dumps({"generator": SCRIPT, "settings": asdict(settings)}, indent=1,
                                                         sort_keys=True) + "\n").encode("utf-8"))
    head = [f"generator: {SCRIPT}", f"catalog: {study.catalog.name}, content {header.content_fingerprint}; settings qaqc_settings.json"]
    errors = Counter(f[4] for f in flags)
    corrected_values = sum(1 for f in flags if f[5] != f[6])
    rules = Table("qaqc_rules.csv", ["rule", "severity", "identified", "corrected", "storms", "largest_in"], head)
    for rule, severity in (("hard_limit", "error"), ("isolated", "error"), ("high_supported", "warning")):
        chosen = [f for f in flags if f[4] == rule]
        rules.add(rule=rule, severity=severity, identified=errors.get(rule, 0), corrected=sum(1 for f in chosen if f[5] != f[6]),
                  storms=len({f[0] for f in chosen}), largest_in=num(round(max((f[5] for f in chosen), default=0.0), 2)))
    for j, count in Counter(f[0] for f in flags if f[4] != "high_supported").items():
        if count >= settings.speckled_storm_cell_hours:
            warnings.append((j, "speckled_storm", f"{count} errors"))
    for rule in ("speckled_storm", "close_storms", "dry_storm", "source_outside"):
        chosen = [w for w in warnings if w[1] == rule]
        rules.add(rule=rule, severity="warning", identified=len(chosen), corrected=0, storms=len({w[0] for w in chosen}), largest_in="")
    rules.add(rule="total_isolated", severity="warning", identified=len(total_flags), corrected=0,
              storms=len({f[0] for f in total_flags}), largest_in=num(round(max((f[3] for f in total_flags), default=0.0), 2)))
    rules.add(rule="record_spike", severity="error", identified=len(spikes), corrected=len(spikes) if settings.correct else 0,
              storms=len({s[1] for s in spikes}), largest_in=num(round(max((s[2] for s in spikes), default=0.0), 2)))
    rules.write(out)
    by_storm: dict[int, list] = {}
    for f in flags:
        by_storm.setdefault(f[0], []).append(f)
    table = Table("qaqc_storms.csv", ["storm", "storm_date", "errors", "warnings", "largest_found_in", "largest_after_in"], head + [
        "per storm with an error or warning, deepest first; largest_after: the deepest hourly value left"])
    ranked = sorted(by_storm, key=lambda j: -max(f[5] for f in by_storm[j]))
    for j in ranked:
        items = by_storm[j]
        wrong = [f for f in items if f[4] != "high_supported"]
        table.add(storm=j, storm_date=storms[j].storm_date.strftime("%Y-%m-%d"), errors=len(wrong), warnings=len(items) - len(wrong),
                  largest_found_in=num(round(max(f[5] for f in items), 2)), largest_after_in=num(round(max(f[6] for f in items), 2)))
    table.write(out)
    checks = Table("qaqc_checks.csv", ["check", "result", "detail"], head)
    checks.add(check="Non-finite values", result="pass", detail="none in any storm block")
    checks.add(check="Negative values", result="pass", detail="none in any storm block")
    checks.add(check="Hourly screen", result="corrected" if corrected_values else "pass",
               detail=f"{corrected_values} cell-hours corrected in {len({f[0] for f in flags if f[5] != f[6]})} storms")
    checks.add(check="Source cell", result="warning", detail="source_row and source_column do not locate a storm's rain: "
               f"{Counter((s.source_row, s.source_column) for s in storms).most_common(1)[0][1]} storms share one cell; the report uses "
               "each storm's deepest basin placement")
    checks.add(check="Storm separation", result="warning" if any(w[1] == "close_storms" for w in warnings) else "pass",
               detail=f"{sum(w[1] == 'close_storms' for w in warnings)} pairs within {settings.separation_hours:g} h")
    if record is None:
        checks.write(out)
        omit(out, "record_patch.csv")
        return
    checks.add(check="Sub-basin record", result="corrected" if spikes else "pass", detail=f"{len(spikes)} sub-basin hours corrected")
    checks.write(out)
    source = study.record_series.stem if study.record_series is not None else study.stack.name
    applied = "rainfall_por.py" if study.record_supplied else "the record step"
    patch = Table("record_patch.csv", ["stamp", "subbasin", "found_in", "written_in"], [f"generator: {SCRIPT}", f"record: {source} fingerprint {record.fingerprint}; applied by {applied}"])
    for hour, sub, value, median in sorted(spikes, key=lambda s: (s[0], s[1])):
        patch.add(stamp=stamp(stamps[hour]), subbasin=names[sub], found_in=num(round(value, 5)),
                  written_in=num(round(median if settings.correct else value, 5)))
    patch.write(out)
    print(f"[catalog] {dict(errors)}; {corrected_values} corrected; {len(total_flags)} total flags; [record] {len(spikes)} spikes", flush=True)
