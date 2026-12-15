"""The files the cloud-compute FFRD plugins read, written from a recipe: blocks, seeds and failure elevations.

Stochastics replaces the seed generator and the fragility sampler but not their readers, so it writes their files
in their layouts (read from the plugins' sources; contracts Section 46):

- ``blocks.json`` (seed-generator-plugin bedc5f7, ``internal/compute/block-generator-model.go``): a compact JSON
  array of ``{"realization_index","block_index","block_event_count","block_event_start","block_event_end"}``, one
  per synthetic year of each realization, 1-based, ``block_index`` restarting in each realization, the event
  numbers global, contiguous and inclusive (an empty block has ``block_event_end = block_event_start - 1``).
  consequences-runner reads it (``actions/summarize-outputs.go``).
- ``seeds.json`` (``block-all-seed-generation``): a compact JSON array, one element per event in number order,
  ``{"seeds": {"<plugin>": {"event_seed", "block_seed", "realization_seed"}}}``, the plugins in sorted order as Go
  writes a map, every seed a non-negative 63-bit integer: one event seed per event, one block seed per block and
  one realization seed per realization for each plugin. The values derive from the recipe's one master seed
  through the PCG64 streams ``CloudCompute:{plugin}/Event``, ``/Block`` and ``/Realization``
  (``stochastics.random.generator``); they are not the Go generator's values. Of the plugins Stochastics does not
  replace, none reads this file; it is written for any that does.
- ``failure_elevations`` (fragility-curve-plugin, ``internal/actions/all-samples.go``): the table
  ``system-response/failure_elevations.csv`` (``event_number,<location>,...``, Go ``%v`` numbers, every line ending
  in LF) and, per event, ``event-data/<n>/system-response/failure_elevations.json``
  (``{"results":[{"location":...,"failure_elevation":...}]}``, Go ``encoding/json``), which ras-runner reads into a
  breach's trigger elevation and ressim-runner hands to the reservoir model. The values are
  ``stochastics.apply.fragility.failure_elevations``.

**One event numbering** serves these files and ``storms.csv`` (``ffrd_event_numbers``); every writer here takes it
explicitly (``numbering``, no default), so a caller states the numbering it gave ``storms.csv``: ``"exported"`` numbers the
routed events 1, 2, ... across realizations in event order, so every number names an event a runner computes;
``"event-index"`` is ``event_index + 1``, the numbering ``storms.csv`` used before, whose unrouted rows leave
numbers no runner produces.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.exports.hms_grid import _shortest_decimal
from stochastics.exports.storms_csv import go_float_text
from stochastics.random import generator
from stochastics.recipe.model import Recipe

__all__ = [
    "BLOCK_FIELDS",
    "FAILURE_ELEVATIONS_CSV",
    "FAILURE_ELEVATIONS_JSON",
    "FAILURE_ELEVATIONS_NO_FAILURE",
    "NUMBERINGS",
    "SEED_FIELDS",
    "FailureElevationFiles",
    "FfrdBlock",
    "FfrdEventNumbers",
    "blocks_json_text",
    "ffrd_blocks",
    "ffrd_event_numbers",
    "ffrd_seeds",
    "go_json_float_text",
    "read_blocks_json",
    "seed_stream_name",
    "seeds_json_text",
    "write_blocks_json",
    "write_failure_elevations",
    "write_seeds_json",
]

NUMBERINGS = ("exported", "event-index")
"""Event numberings: the routed events numbered 1, 2, ... (``"exported"``), or ``event_index + 1``."""

BLOCK_FIELDS = ("realization_index", "block_index", "block_event_count", "block_event_start", "block_event_end")
"""The fields of a ``blocks.json`` element, in the seed generator's order."""

SEED_FIELDS = ("event_seed", "block_seed", "realization_seed")
"""The fields of a plugin's seeds in ``seeds.json``, in the seed generator's order."""

FAILURE_ELEVATIONS_CSV = "system-response/failure_elevations.csv"
"""The failure-elevation table's path, as the FFRD fragility payload names it (relative to the output root)."""

FAILURE_ELEVATIONS_JSON = "event-data/{eventnumber}/system-response/failure_elevations.json"
"""The per-event failure-elevation file's path template (``{eventnumber}``, the event number)."""

FAILURE_ELEVATIONS_NO_FAILURE = "system-response/failure_elevations.no-failure.json"
"""The sidecar naming the events and locations whose structure could not fail and hold the no-failure value."""

_INT63 = 2 ** 63 - 1
_PLUGIN_NAME = re.compile(r"[A-Za-z0-9_.\-]+\Z")


@dataclass(frozen=True)
class FfrdEventNumbers:
    """The event number of each numbered recipe row.

    Parameters
    ----------
    numbering : str
        One of ``NUMBERINGS``.
    event_index : numpy.ndarray
        ``int64``, the ``event_index`` of each numbered row, in event order (the routed rows for ``"exported"``,
        every row for ``"event-index"``).
    numbers : numpy.ndarray
        ``int64``, the event number of each.
    """

    numbering: str
    event_index: np.ndarray
    numbers: np.ndarray


def ffrd_event_numbers(recipe: Recipe, *, numbering: str, event_number_offset: int = 1
                       ) -> FfrdEventNumbers:
    """Return the event numbers ``storms.csv`` and the FFRD files share.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized recipe.
    numbering : {"exported", "event-index"}
        ``"exported"`` numbers the routed events ``1, 2, ...`` across realizations in event order;
        ``"event-index"`` numbers every row ``event_index + event_number_offset``.
    event_number_offset : int, default 1
        The offset of ``"event-index"`` (1 for the FFRD files); ``"exported"`` takes only 1.

    Returns
    -------
    FfrdEventNumbers
        The numbers.

    Raises
    ------
    ValueError
        If the numbering is unknown, or ``"exported"`` is given another offset.
    """
    if numbering not in NUMBERINGS:
        raise ValueError(f"numbering must be one of {NUMBERINGS}; got {numbering!r}.")
    events = recipe.events()
    index = np.asarray(events["event_index"], dtype=np.int64)
    if numbering == "exported":
        if int(event_number_offset) != 1:
            raise ValueError("the exported numbering starts at 1; event_number_offset applies to 'event-index'.")
        chosen = index[np.asarray(events["status"]) == 0]
        return FfrdEventNumbers(numbering, chosen, np.arange(1, chosen.size + 1, dtype=np.int64))
    return FfrdEventNumbers(numbering, index, index + int(event_number_offset))


@dataclass(frozen=True)
class FfrdBlock:
    """One element of ``blocks.json``: one synthetic year of one realization and the event numbers it holds.

    Parameters
    ----------
    realization_index : int
        The realization, from 1.
    block_index : int
        The block (synthetic year) within the realization, from 1.
    block_event_count : int
        The events of the block, not negative.
    block_event_start : int
        The first event number, from 1 (the next block's start when the block is empty).
    block_event_end : int
        The last event number, ``block_event_start + block_event_count - 1``.

    Raises
    ------
    ValueError
        If a field is out of range or the end disagrees with the start and count.
    """

    realization_index: int
    block_index: int
    block_event_count: int
    block_event_start: int
    block_event_end: int

    def __post_init__(self) -> None:
        """Check the fields."""
        for name in BLOCK_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{name} must be an integer; got {value!r}.")
            object.__setattr__(self, name, int(value))
        if self.realization_index < 1 or self.block_index < 1 or self.block_event_start < 1:
            raise ValueError("realization_index, block_index and block_event_start count from 1.")
        if self.block_event_count < 0:
            raise ValueError("block_event_count must not be negative.")
        if self.block_event_end != self.block_event_start + self.block_event_count - 1:
            raise ValueError(f"block_event_end must be block_event_start + block_event_count - 1; got {self}.")


def ffrd_blocks(recipe: Recipe, *, numbering: str) -> tuple[FfrdBlock, ...]:
    """Return the ``blocks.json`` blocks of a recipe laid over synthetic years: one per year of each realization.

    Realization ``r`` (``realization_id``, from 0) is ``realization_index = r + 1`` and its synthetic year ``y``
    (``year_id``) is ``block_index = y + 1``; every year of ``counts.synthetic_years`` is a block, an empty year an
    empty block. The numbered rows (``ffrd_event_numbers``) must run through the years in order, so each block's
    numbers are contiguous.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized recipe with synthetic years.
    numbering : {"exported", "event-index"}
        The event numbering, required: the one ``storms.csv`` was written with.

    Returns
    -------
    tuple of FfrdBlock
        The blocks, realization by realization and year by year.

    Raises
    ------
    ValueError
        If the recipe has no synthetic years, a numbered row has no year, or the numbered rows do not run through
        the realizations and years in order with consecutive numbers.
    """
    years = recipe.manifest.counts.synthetic_years
    if not years:
        raise ValueError("blocks.json needs a recipe laid over synthetic years (counts.synthetic_years).")
    numbers = ffrd_event_numbers(recipe, numbering=numbering)
    events = recipe.events()
    rows = np.searchsorted(np.asarray(events["event_index"], dtype=np.int64), numbers.event_index)
    realization = np.asarray(events["realization_id"], dtype=np.int64)[rows]
    year = np.asarray(events["year_id"], dtype=np.int64)[rows]
    realizations = int(recipe.manifest.counts.realizations)
    if realization.size and (realization.min() < 0 or realization.max() >= realizations):
        raise ValueError(f"every numbered row needs a realization_id in [0, {realizations}).")
    if (year < 0).any() or (year >= years).any():
        raise ValueError(f"every numbered row needs a year_id in [0, {years}).")
    key = realization * int(years) + year
    if (np.diff(key) < 0).any():
        raise ValueError("the numbered rows are not in realization and year order, so blocks cannot hold "
                         "contiguous event numbers.")
    if numbers.numbers.size and (np.diff(numbers.numbers) != 1).any():
        raise ValueError("the event numbers are not consecutive, so blocks cannot hold contiguous ranges.")
    counts = np.bincount(key, minlength=realizations * int(years)) if key.size else np.zeros(
        realizations * int(years), dtype=np.int64)
    start = int(numbers.numbers[0]) if numbers.numbers.size else 1
    blocks = []
    for flat, count in enumerate(counts.tolist()):
        r, y = divmod(flat, int(years))
        blocks.append(FfrdBlock(r + 1, y + 1, count, start, start + count - 1))
        start += count
    return tuple(blocks)


def blocks_json_text(blocks: Sequence[FfrdBlock]) -> str:
    """Return ``blocks.json`` as the seed generator writes it: compact, the fields in ``BLOCK_FIELDS`` order.

    Parameters
    ----------
    blocks : sequence of FfrdBlock
        The blocks.

    Returns
    -------
    str
        The JSON text.
    """
    return "[" + ",".join("{" + ",".join(f'"{name}":{getattr(block, name)}' for name in BLOCK_FIELDS) + "}"
                          for block in blocks) + "]"


def read_blocks_json(text: str) -> tuple[FfrdBlock, ...]:
    """Read a ``blocks.json`` text.

    Parameters
    ----------
    text : str
        The JSON text.

    Returns
    -------
    tuple of FfrdBlock
        The blocks, in file order.

    Raises
    ------
    ValueError
        If the text is not an array of blocks with exactly ``BLOCK_FIELDS``.
    """
    document = json.loads(text)
    if not isinstance(document, list):
        raise ValueError("blocks.json must hold a JSON array.")
    blocks = []
    for entry in document:
        if not isinstance(entry, dict) or set(entry) != set(BLOCK_FIELDS):
            raise ValueError(f"a block must hold exactly {BLOCK_FIELDS}; got {entry!r}.")
        blocks.append(FfrdBlock(*(entry[name] for name in BLOCK_FIELDS)))
    return tuple(blocks)


def write_blocks_json(recipe: Recipe, path: str | os.PathLike[str], *, numbering: str) -> Path:
    """Write a recipe's ``blocks.json`` (``ffrd_blocks``, ``blocks_json_text``).

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A recipe with synthetic years.
    path : str or os.PathLike
        The file; its parent directories are created.
    numbering : {"exported", "event-index"}
        The event numbering, required: the one ``storms.csv`` was written with.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(blocks_json_text(ffrd_blocks(recipe, numbering=numbering)).encode("utf-8"))
    return output


def seed_stream_name(plugin: str, cadence: str) -> str:
    """Return the stream a plugin's seeds of one cadence are drawn from: ``CloudCompute:<plugin>/<Cadence>``.

    Parameters
    ----------
    plugin : str
        The plugin's key in ``seeds.json``.
    cadence : {"event", "block", "realization"}
        The cadence.

    Returns
    -------
    str
        The stream name.

    Raises
    ------
    ValueError
        If the plugin name or the cadence is invalid.
    """
    if not isinstance(plugin, str) or not _PLUGIN_NAME.match(plugin):
        raise ValueError(f"plugin names hold letters, digits, '_', '.' and '-' only; got {plugin!r}.")
    if cadence not in ("event", "block", "realization"):
        raise ValueError(f"cadence must be event, block or realization; got {cadence!r}.")
    return f"CloudCompute:{plugin}/{cadence.capitalize()}"


def ffrd_seeds(recipe: Recipe, plugins: Sequence[str], *, master_seed: int, numbering: str
               ) -> list[dict[str, dict[str, int]]]:
    """Return the ``seeds.json`` entries of a recipe: per numbered event, each plugin's three seeds.

    For each plugin, ``generator(master_seed, CloudCompute:<plugin>/Event)`` draws one seed per event in number
    order, ``/Block`` one per block of ``ffrd_blocks`` (empty blocks included) and ``/Realization`` one per
    realization, each uniform on ``[0, 2**63 - 1]``; an event carries its own event seed and the seeds of its
    block and realization, as the seed generator's layout does.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A recipe with synthetic years.
    plugins : sequence of str
        The plugin keys (``hms-runner``, ``ressim-runner``, ``consequences_<name>``, ...).
    master_seed : int
        The master seed, not negative (the recipe's own, for one seed authority).
    numbering : {"exported", "event-index"}
        The event numbering, required: the one ``storms.csv`` was written with.

    Returns
    -------
    list of dict
        One mapping of plugin to ``{"event_seed", "block_seed", "realization_seed"}`` per event, in number order.

    Raises
    ------
    ValueError
        If no plugin is given, one is given twice or is malformed, or the master seed is negative.
    """
    names = list(plugins)
    if not names:
        raise ValueError("plugins must name at least one plugin.")
    if len(set(names)) != len(names):
        raise ValueError("a plugin is named twice.")
    if isinstance(master_seed, bool) or int(master_seed) != master_seed or master_seed < 0:
        raise ValueError(f"master_seed must be a non-negative integer; got {master_seed!r}.")
    blocks = ffrd_blocks(recipe, numbering=numbering)
    block_of = np.repeat(np.arange(len(blocks)), [block.block_event_count for block in blocks])
    realization_of = np.repeat(np.array([block.realization_index - 1 for block in blocks], dtype=np.int64),
                               [block.block_event_count for block in blocks])
    events = int(block_of.size)
    realizations = int(recipe.manifest.counts.realizations)
    drawn = {}
    for name in names:
        draws = [generator(int(master_seed), seed_stream_name(name, cadence)).integers(
                     0, _INT63, size=size, dtype=np.int64, endpoint=True)
                 for cadence, size in (("event", events), ("block", len(blocks)), ("realization", realizations))]
        drawn[name] = draws
    entries = []
    for position in range(events):
        entry = {}
        for name in names:
            event_seeds, block_seeds, realization_seeds = drawn[name]
            entry[name] = {"event_seed": int(event_seeds[position]),
                           "block_seed": int(block_seeds[block_of[position]]),
                           "realization_seed": int(realization_seeds[realization_of[position]])}
        entries.append(entry)
    return entries


def seeds_json_text(seeds: Sequence[Mapping[str, Mapping[str, int]]]) -> str:
    """Return ``seeds.json`` as the seed generator writes it: compact, plugins sorted, seeds in ``SEED_FIELDS`` order.

    Parameters
    ----------
    seeds : sequence of collections.abc.Mapping
        Per event, plugin to its seeds (``ffrd_seeds``).

    Returns
    -------
    str
        The JSON text.

    Raises
    ------
    ValueError
        If a plugin's seeds lack a field or hold a value outside ``[0, 2**63 - 1]``.
    """
    parts = []
    for entry in seeds:
        plugins = []
        for name in sorted(entry):
            values = entry[name]
            fields = []
            for field_name in SEED_FIELDS:
                value = values.get(field_name)
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) <= _INT63:
                    raise ValueError(f"{name}.{field_name} must be an integer in [0, 2**63 - 1]; got {value!r}.")
                fields.append(f'"{field_name}":{int(value)}')
            plugins.append(f"{_go_json_string(name)}:{{{','.join(fields)}}}")
        parts.append('{"seeds":{' + ",".join(plugins) + "}}")
    return "[" + ",".join(parts) + "]"


def write_seeds_json(recipe: Recipe, plugins: Sequence[str], path: str | os.PathLike[str], *, master_seed: int,
                     numbering: str) -> Path:
    """Write a recipe's ``seeds.json`` (``ffrd_seeds``, ``seeds_json_text``).

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A recipe with synthetic years.
    plugins : sequence of str
        The plugin keys.
    path : str or os.PathLike
        The file; its parent directories are created.
    master_seed : int
        The master seed.
    numbering : {"exported", "event-index"}
        The event numbering, required: the one ``storms.csv`` was written with.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = seeds_json_text(ffrd_seeds(recipe, plugins, master_seed=master_seed, numbering=numbering))
    output.write_bytes(text.encode("utf-8"))
    return output


def _go_json_string(text: str) -> str:
    """Quote a string as Go's ``encoding/json`` does: UTF-8 kept, ``<``, ``>``, ``&``, U+2028 and U+2029 escaped."""
    quoted = json.dumps(text, ensure_ascii=False)
    for code in (0x3C, 0x3E, 0x26, 0x2028, 0x2029):  # <, >, &, line and paragraph separators
        quoted = quoted.replace(chr(code), f"\\u{code:04x}")
    return quoted


def go_json_float_text(value: float) -> str:
    """Format a double as Go's ``encoding/json`` does (``json.Marshal`` of a ``float64``).

    Go writes the shortest round-trip digits in plain decimal (``100``, ``0.000001``), or in exponent form when the
    magnitude is below ``1e-6`` or at least ``1e21``, with a negative two-digit exponent's leading zero removed
    (``1e-7``, ``1e+21``).

    Parameters
    ----------
    value : float
        A finite double.

    Returns
    -------
    str
        The text.

    Raises
    ------
    ValueError
        If the value is not finite (Go's encoder refuses it).
    """
    number = float(value)
    if number != number or abs(number) == float("inf"):
        raise ValueError(f"JSON holds finite numbers only; got {number!r}.")
    magnitude = abs(number)
    if magnitude == 0.0 or 1e-6 <= magnitude < 1e21:
        return format(Decimal(repr(number)).normalize(), "f")
    negative, digits, exponent = _shortest_decimal(number)
    mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    text = f"{'-' if negative else ''}{mantissa}e{'-' if exponent < 0 else '+'}{abs(exponent):02d}"
    if exponent < 0 and -10 < exponent:
        text = text.replace("e-0", "e-", 1)
    return text


@dataclass(frozen=True)
class FailureElevationFiles:
    """The files ``write_failure_elevations`` wrote.

    Parameters
    ----------
    table : pathlib.Path
        The CSV table.
    event_files : tuple of pathlib.Path
        The per-event JSON files, in number order.
    sidecar : pathlib.Path
        The no-failure sidecar.
    """

    table: Path
    event_files: tuple[Path, ...]
    sidecar: Path


def write_failure_elevations(directory: str | os.PathLike[str], recipe: Recipe, table: Any, *,
                             numbering: str, table_path: str = FAILURE_ELEVATIONS_CSV,
                             event_path: str = FAILURE_ELEVATIONS_JSON,
                             sidecar_path: str = FAILURE_ELEVATIONS_NO_FAILURE) -> FailureElevationFiles:
    """Write the failure-elevation table and one JSON per event, in the fragility plugin's layout.

    The table holds ``event_number,<location>,...`` and one row per event, every line ending in LF, numbers as Go's
    ``%v``; each event's ``failure_elevations.json`` holds ``{"results":[{"location":...,
    "failure_elevation":...}, ...]}`` in location order, compact, numbers as Go's ``encoding/json``. The sidecar
    names, per location, the events whose structure could not fail and hold the no-failure value.

    Parameters
    ----------
    directory : str or os.PathLike
        The output root.
    recipe : stochastics.recipe.model.Recipe
        The recipe the table was read from (for the event numbers).
    table : stochastics.apply.fragility.FailureElevations
        The elevations (``stochastics.apply.fragility.failure_elevations``).
    numbering : {"exported", "event-index"}
        The event numbering, the one ``storms.csv`` and ``blocks.json`` use.
    table_path : str, default ``FAILURE_ELEVATIONS_CSV``
        The table's path under the root.
    event_path : str, default ``FAILURE_ELEVATIONS_JSON``
        The per-event path template under the root (``{eventnumber}``).
    sidecar_path : str, default ``FAILURE_ELEVATIONS_NO_FAILURE``
        The sidecar's path under the root.

    Returns
    -------
    FailureElevationFiles
        The files written.

    Raises
    ------
    ValueError
        If the table's events are not the recipe's routed events, or the path template has no ``{eventnumber}``.
    """
    if "{eventnumber}" not in event_path:
        raise ValueError("event_path must hold '{eventnumber}'.")
    numbers = ffrd_event_numbers(recipe, numbering=numbering)
    events = recipe.events()
    routed_index = np.asarray(events["event_index"], dtype=np.int64)[np.asarray(events["status"]) == 0]
    if not np.array_equal(np.asarray(table.event_index), routed_index):
        raise ValueError("the failure-elevation table's events are not this recipe's routed events.")
    number_of = dict(zip(numbers.event_index.tolist(), numbers.numbers.tolist(), strict=True))
    root = Path(directory)
    lines = ["event_number" + "".join("," + name for name in table.locations)]
    files = []
    for row, index in enumerate(routed_index.tolist()):
        number = int(number_of[index])
        values = [float(value) for value in table.values[row]]
        lines.append(str(number) + "".join("," + go_float_text(value) for value in values))
        document = '{"results":[' + ",".join(
            '{"location":' + _go_json_string(name) + ',"failure_elevation":' + go_json_float_text(value) + "}"
            for name, value in zip(table.locations, values, strict=True)) + "]}"
        path = root / event_path.replace("{eventnumber}", str(number))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(document.encode("utf-8"))
        files.append(path)
    output = root / table_path
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes("".join(line + "\n" for line in lines).encode("utf-8"))
    never = np.asarray(table.no_failure, dtype=bool)
    numbered = np.array([number_of[index] for index in routed_index.tolist()], dtype=np.int64)
    sidecar = {"numbering": numbering, "no_failure_events": {
        name: numbered[never[:, column]].tolist() for column, name in enumerate(table.locations)}}
    side = root / sidecar_path
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_bytes((json.dumps(sidecar, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return FailureElevationFiles(output, tuple(files), side)
