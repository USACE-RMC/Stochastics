"""Recipe slices: one whole-run recipe cut into per-block files for the event jobs of a cloud-compute run.

A cloud-compute run decides once and fans out. One planner job generates the whole recipe at one master seed,
exactly the recipe layout, and writes it with ``stochastics.recipe.parquet.write_recipe``; ``write_slices`` then
cuts its event rows into blocks of ``events_per_slice`` rows, ``slice-<s>.parquet`` (five-digit slice numbers),
and writes the slice index ``index.json`` (contract ``stochastics.recipe.slice-index`` 1.0, contracts Section 30.10)
last. Each event job reads the index, one slice and the recipe's side tables (``read_recipe(..., events=False)``)
and takes its rows; it never draws. The fan-in joins every job's responses with the whole recipe, so every weight
is the planner's.

The slices are a derived view: their rows concatenated are bit for bit the recipe's event rows, and the recipe
fingerprint is unchanged. A job is a contiguous run of ``rows_per_job`` rows (one row by default; one chain, a
``stochastics.apply.chains.chain_groups`` group, for the chain designs, whose groups never split), and a slice holds
whole jobs, so one job reads one slice. Each slice file carries the recipe's key-value metadata (``contract``,
``version``, ``recipe_fingerprint``, ``member`` ``slice`` and ``chunk`` the slice number) and the index records its
byte SHA-256 and canonical content SHA-256, which ``read_slice`` checks with the rows and the event range.

Job ``j`` holds rows ``[j * rows_per_job, min((j + 1) * rows_per_job, N))``. ``first_job_number`` is the number the
cloud-compute run gives job 0 (its first event number), so the job of event number ``n`` is
``n - first_job_number`` and no consumer computes a position of its own.
"""

from __future__ import annotations

import json
import operator
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from stochastics.gridded._files import sha256_file, write_atomically
from stochastics.identity import canonical_json_bytes, sha256_hex
from stochastics.recipe._columns import TableError
from stochastics.recipe.model import Recipe, RecipeChunk, RecipeRows, RecipeValidationError, chunk_events
from stochastics.recipe.parquet import _file_metadata, arrow_table, columns_from_arrow, write_parquet
from stochastics.recipe.schema import RECIPE_CONTRACT, RECIPE_VERSION, EventStatus

__all__ = [
    "DEFAULT_EVENTS_PER_SLICE",
    "PLANNER_ROW_LIMIT",
    "SLICE_INDEX_CONTRACT",
    "SLICE_INDEX_FILE",
    "SLICE_INDEX_VERSION",
    "SliceIndex",
    "SliceRecord",
    "check_plan_size",
    "job_rows_of",
    "join_slices",
    "read_job",
    "read_slice",
    "read_slice_index",
    "slice_file_name",
    "write_slices",
]

SLICE_INDEX_CONTRACT = "stochastics.recipe.slice-index"
"""Contract identifier of the slice index (contracts Section 30.10)."""

SLICE_INDEX_VERSION = "1.0"
"""The version written; readers accept major version 1 and ignore unknown fields."""

SLICE_INDEX_FILE = "index.json"
"""The slice index's file name inside a slices directory."""

DEFAULT_EVENTS_PER_SLICE = 1000
"""The default rows per slice (about 35 KB per slice for a frequency recipe), rounded up to whole jobs."""

PLANNER_ROW_LIMIT = 20_000_000
"""The largest single-pass plan held as one chunk; a larger single-pass plan is cut into whole-strata chunks."""

_MEMBER = "slice"
"""The ``member`` key-value metadata of a slice file."""

_INDEX_FIELDS = ("recipe_fingerprint", "events", "rows_per_job", "jobs", "first_job_number", "events_per_slice",
                 "routed", "slices")
"""The fields of the index document besides the contract, the version and the index fingerprint."""


def _fail(code: str, message: str) -> None:
    """Raise the recipe error of one refused slice operation."""
    raise RecipeValidationError(code, message)


def _count(value: Any, name: str, minimum: int) -> int:
    """Return an integer argument of at least ``minimum``, refusing booleans (code ``slices``)."""
    if isinstance(value, (bool, np.bool_)):
        _fail("slices", f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        _fail("slices", f"{name} must be an integer; got {value!r}.")
    if number < minimum:
        _fail("slices", f"{name} must be at least {minimum}; got {number}.")
    return number


def slice_file_name(number: int) -> str:
    """Return the file name of a slice.

    Parameters
    ----------
    number : int
        The slice number, from 0.

    Returns
    -------
    str
        ``slice-<number>.parquet`` with a five-digit zero-padded number.
    """
    return f"slice-{number:05d}.parquet"


def check_plan_size(rows: int, mode: str, *, chunked: bool) -> None:
    """Refuse a single-pass plan of more than ``PLANNER_ROW_LIMIT`` rows held as one chunk.

    A single-pass recipe is one chunk by default and its generation holds every row in memory at once; above the
    limit the plan is cut into whole-strata chunks (``Recipe.rechunk(strata_per_chunk=...)``), so it is written,
    read and sliced a chunk at a time. A ``FullUncertainty`` plan is always cut into whole realizations.

    Parameters
    ----------
    rows : int
        The plan's event rows.
    mode : str
        The plan's mode.
    chunked : bool
        Whether the plan is cut into more than one chunk.

    Raises
    ------
    RecipeValidationError
        Code ``plan-size`` for an unchunked single-pass plan above the limit.

    Examples
    --------
    >>> check_plan_size(1_000_000, "PointEstimate", chunked=False)
    """
    rows = _count(rows, "rows", 0)
    if mode != "FullUncertainty" and not chunked and rows > PLANNER_ROW_LIMIT:
        _fail("plan-size", f"A single-pass plan of {rows} rows exceeds {PLANNER_ROW_LIMIT} rows in one chunk; cut it "
                           f"into whole-strata chunks (strata_per_chunk).")


def _group_size(recipe: Recipe) -> int:
    """Return the rows of one job's unit: 1, or the rows of one chain group (code ``slice-groups``)."""
    if not recipe.manifest.design.startswith("chain-"):
        return 1
    from stochastics.apply.chains import chain_groups

    groups = chain_groups(recipe)
    size = len(groups[0].event_indices)
    for number, group in enumerate(groups):
        expected = np.arange(number * size, (number + 1) * size, dtype=np.int64)
        if not np.array_equal(np.sort(group.event_indices), expected):
            _fail("slice-groups", f"Chain group {number} does not hold the contiguous rows {number * size} to "
                                  f"{(number + 1) * size - 1}; a job of a chain recipe is whole chains.")
    return size


def job_rows_of(recipe: Recipe, rows_per_job: int | None = None) -> int:
    """Return the rows of one job of a recipe: ``rows_per_job``, checked, or the default.

    The default is one row, or one chain for the chain designs (``chain_groups``: a horizon's rows, or the one row
    of an event window). A chain recipe's ``rows_per_job`` must be a whole number of chains, so no chain is split.

    Parameters
    ----------
    recipe : Recipe
        The whole, materialized recipe.
    rows_per_job : int, optional
        The rows of one job, positive.

    Returns
    -------
    int
        The rows of one job.

    Raises
    ------
    RecipeValidationError
        Code ``slices`` for a count out of its domain, ``slice-groups`` for a chain recipe whose chains are not
        contiguous rows of one size or whose ``rows_per_job`` splits a chain.
    """
    unit = _group_size(recipe)
    if rows_per_job is None:
        return unit
    rows = _count(rows_per_job, "rows_per_job", 1)
    if rows % unit:
        _fail("slice-groups", f"rows_per_job ({rows}) must be a whole number of chains of {unit} rows.")
    return rows


@dataclass(frozen=True)
class SliceRecord:
    """One slice file: its rows, event range, jobs, realizations, routed rows and digests.

    Parameters
    ----------
    file : str
        The file name (``slice_file_name``).
    rows : int
        The event rows it holds.
    first_event : int
        Its first ``event_index``.
    last_event : int
        Its last ``event_index``.
    first_job : int
        Its first job.
    last_job : int
        Its last job.
    realization_first : int
        The first realization its rows belong to.
    realization_last : int
        The last realization its rows belong to.
    routed : int
        Its rows of status 0.
    content_sha256 : str
        The canonical content SHA-256 of its rows.
    sha256 : str
        The SHA-256 of the file's bytes.
    """

    file: str
    rows: int
    first_event: int
    last_event: int
    first_job: int
    last_job: int
    realization_first: int
    realization_last: int
    routed: int
    content_sha256: str
    sha256: str

    def to_document(self) -> dict[str, Any]:
        """Return the JSON document of the record.

        Returns
        -------
        dict
            Every field.
        """
        return {"file": self.file, "rows": self.rows, "first_event": self.first_event,
                "last_event": self.last_event, "first_job": self.first_job, "last_job": self.last_job,
                "realization_first": self.realization_first, "realization_last": self.realization_last,
                "routed": self.routed, "content_sha256": self.content_sha256, "sha256": self.sha256}


@dataclass(frozen=True)
class SliceIndex:
    """The slice index of one recipe: its jobs and its slices (``index.json``).

    Parameters
    ----------
    recipe_fingerprint : str
        The fingerprint of the recipe the slices cut.
    events : int
        The recipe's event rows N.
    rows_per_job : int
        The rows of one job.
    jobs : int
        The jobs, ``ceil(N / rows_per_job)``.
    first_job_number : int
        The number the cloud-compute run gives job 0.
    events_per_slice : int
        The rows of every slice but the last, a whole number of jobs.
    routed : int
        The recipe's rows of status 0.
    slices : tuple of SliceRecord
        The slices in event order.
    """

    recipe_fingerprint: str
    events: int
    rows_per_job: int
    jobs: int
    first_job_number: int
    events_per_slice: int
    routed: int
    slices: tuple[SliceRecord, ...]

    def _document(self) -> dict[str, Any]:
        """Return the document without its own fingerprint."""
        return {"contract": SLICE_INDEX_CONTRACT, "version": SLICE_INDEX_VERSION,
                "recipe_fingerprint": self.recipe_fingerprint, "events": self.events,
                "rows_per_job": self.rows_per_job, "jobs": self.jobs, "first_job_number": self.first_job_number,
                "events_per_slice": self.events_per_slice, "routed": self.routed,
                "slices": [record.to_document() for record in self.slices]}

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of the canonical JSON of the index without this field (``index_fingerprint``)."""
        return sha256_hex(canonical_json_bytes(self._document()))

    def to_document(self) -> dict[str, Any]:
        """Return the JSON document of the index, with its fingerprint.

        Returns
        -------
        dict
            The contract, the version, every field and ``index_fingerprint``.
        """
        return self._document() | {"index_fingerprint": self.fingerprint}

    def to_json_bytes(self) -> bytes:
        """Return ``index.json``: the canonical JSON of ``to_document``.

        Returns
        -------
        bytes
            The UTF-8 canonical JSON text.
        """
        return canonical_json_bytes(self.to_document())

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> SliceIndex:
        """Rebuild an index from its JSON document, checking the contract, the version and the fingerprint.

        Parameters
        ----------
        document : collections.abc.Mapping
            A parsed ``index.json``.

        Returns
        -------
        SliceIndex
            The index.

        Raises
        ------
        RecipeValidationError
            Code ``contract`` for another contract or major version, ``slice-index`` for a missing or malformed
            field or an inconsistent layout, ``fingerprint`` when the recorded index fingerprint does not match.
        """
        if not isinstance(document, Mapping):
            _fail("slice-index", "The slice index must be a JSON object.")
        if document.get("contract") != SLICE_INDEX_CONTRACT:
            _fail("contract", f"The index names contract {document.get('contract')!r}; expected "
                              f"{SLICE_INDEX_CONTRACT!r}.")
        if str(document.get("version", "")).split(".")[0] != SLICE_INDEX_VERSION.split(".")[0]:
            _fail("contract", f"The index names version {document.get('version')!r}; this reader accepts major "
                              f"version {SLICE_INDEX_VERSION.split('.')[0]}.")
        try:
            slices = tuple(SliceRecord(**{k: s[k] for k in (
                "file", "rows", "first_event", "last_event", "first_job", "last_job", "realization_first",
                "realization_last", "routed", "content_sha256", "sha256")}) for s in document["slices"])
            index = cls(**{name: document[name] for name in _INDEX_FIELDS if name != "slices"}, slices=slices)
        except (KeyError, TypeError) as error:
            raise RecipeValidationError("slice-index", f"The slice index is malformed: {error!r}.") from error
        if document.get("index_fingerprint") != index.fingerprint:
            _fail("fingerprint", "The recorded index_fingerprint does not match the slice index.")
        index.check()
        return index

    def check(self) -> None:
        """Check the layout: the jobs, the slices' event ranges and their whole jobs.

        Raises
        ------
        RecipeValidationError
            Code ``slice-index`` for an inconsistent layout.
        """
        ok = (self.events >= 1 and self.rows_per_job >= 1 and self.events_per_slice >= 1
              and self.events_per_slice % self.rows_per_job == 0
              and self.jobs == -(-self.events // self.rows_per_job) and 0 <= self.routed <= self.events
              and len(self.slices) == -(-self.events // self.events_per_slice))
        start = 0
        for number, record in enumerate(self.slices if ok else ()):
            stop = min(start + self.events_per_slice, self.events)
            ok = ok and (record.file == slice_file_name(number) and record.rows == stop - start
                         and record.first_event == start and record.last_event == stop - 1
                         and record.first_job == start // self.rows_per_job
                         and record.last_job == (stop - 1) // self.rows_per_job)
            start = stop
        ok = ok and sum(record.routed for record in self.slices) == self.routed
        if not ok:
            _fail("slice-index", "The slice index does not describe whole jobs in consecutive slices of the recipe.")

    def job_of(self, number: int) -> int:
        """Return the job of a cloud-compute event number: ``number - first_job_number``.

        Parameters
        ----------
        number : int
            The event number the run gave the job.

        Returns
        -------
        int
            The job.

        Raises
        ------
        RecipeValidationError
            Code ``slice-job`` for a number outside the run.
        """
        job = _count(number, "number", 0) - self.first_job_number
        if not 0 <= job < self.jobs:
            _fail("slice-job", f"Event number {number} is not a job of this run (numbers {self.first_job_number} to "
                               f"{self.first_job_number + self.jobs - 1}).")
        return job

    def job_rows(self, job: int) -> tuple[int, int]:
        """Return the rows ``[start, stop)`` of a job.

        Parameters
        ----------
        job : int
            The job, in ``[0, jobs)``.

        Returns
        -------
        tuple of int
            ``(start, stop)``.

        Raises
        ------
        RecipeValidationError
            Code ``slice-job`` for a job outside the run.
        """
        job = _count(job, "job", 0)
        if job >= self.jobs:
            _fail("slice-job", f"Job {job} is not a job of this run ({self.jobs} jobs).")
        start = job * self.rows_per_job
        return start, min(start + self.rows_per_job, self.events)

    def slice_of_job(self, job: int) -> int:
        """Return the slice holding a job.

        Parameters
        ----------
        job : int
            The job.

        Returns
        -------
        int
            The slice number.

        Raises
        ------
        RecipeValidationError
            Code ``slice-job`` for a job outside the run.
        """
        start, _ = self.job_rows(job)
        return start // self.events_per_slice


def write_slices(recipe: Recipe, directory: str | os.PathLike[str], *, events_per_slice: int | None = None,
                 rows_per_job: int | None = None, first_job_number: int = 0) -> SliceIndex:
    """Cut a whole recipe's event rows into slice files and write the slice index last.

    Parameters
    ----------
    recipe : Recipe
        The whole, materialized recipe (never a rows view); a single-pass plan above ``PLANNER_ROW_LIMIT`` rows is
        cut into whole-strata chunks first (``check_plan_size``).
    directory : str or os.PathLike
        A new or empty directory.
    events_per_slice : int, optional
        The rows per slice, a whole number of jobs; ``DEFAULT_EVENTS_PER_SLICE`` rounded up to whole jobs by
        default.
    rows_per_job : int, optional
        The rows of one job (``job_rows_of``).
    first_job_number : int, default 0
        The number the cloud-compute run gives job 0 (its first event number), non-negative.

    Returns
    -------
    SliceIndex
        The index as written.

    Raises
    ------
    TypeError
        If ``recipe`` is not a Recipe.
    FileExistsError
        If the directory exists and is not empty.
    RecipeValidationError
        Code ``rows-view`` for a rows view, ``declared`` for a recipe without rows, ``plan-size`` for an oversized
        single chunk, ``slices`` or ``slice-groups`` for counts that do not lay out whole jobs.

    Examples
    --------
    See the user guide *Recipes in cloud compute* for a planned run sliced, exported and fanned in.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    if isinstance(recipe, RecipeRows):
        _fail("rows-view", "Slice the whole recipe, not a rows view of it.")
    events = recipe.events()
    total = events.rows
    check_plan_size(total, recipe.manifest.mode, chunked=len(recipe.chunks) > 1)
    job = job_rows_of(recipe, rows_per_job)
    if events_per_slice is None:
        block = -(-DEFAULT_EVENTS_PER_SLICE // job) * job
    else:
        block = _count(events_per_slice, "events_per_slice", 1)
        if block % job:
            _fail("slices", f"events_per_slice ({block}) must be a whole number of jobs of {job} rows.")
    first = _count(first_job_number, "first_job_number", 0)
    folder = Path(directory)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Slices directory is not empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = recipe.fingerprint
    status = events["status"]
    records = []
    for number, start in enumerate(range(0, total, block)):
        stop = min(start + block, total)
        part = events.take(slice(start, stop))  # type: ignore[arg-type]
        name = slice_file_name(number)
        digest = write_parquet(folder / name, arrow_table(part, _file_metadata(fingerprint, _MEMBER, number)))
        first_realization, last_realization = part.realization_range
        records.append(SliceRecord(
            file=name, rows=part.rows, first_event=start, last_event=stop - 1, first_job=start // job,
            last_job=(stop - 1) // job, realization_first=first_realization, realization_last=last_realization,
            routed=int(np.count_nonzero(status[start:stop] == EventStatus.ROUTE)),
            content_sha256=part.content_sha256, sha256=digest))
    index = SliceIndex(recipe_fingerprint=fingerprint, events=total, rows_per_job=job, jobs=-(-total // job),
                       first_job_number=first, events_per_slice=block,
                       routed=int(np.count_nonzero(status == EventStatus.ROUTE)), slices=tuple(records))
    index.check()
    write_atomically(folder / SLICE_INDEX_FILE, index.to_json_bytes())
    return index


def read_slice_index(directory: str | os.PathLike[str]) -> SliceIndex:
    """Read and check a slices directory's ``index.json``.

    Parameters
    ----------
    directory : str or os.PathLike
        A directory written by ``write_slices``.

    Returns
    -------
    SliceIndex
        The index.

    Raises
    ------
    RecipeValidationError
        Code ``member-missing`` without ``index.json``, ``slice-index`` for a file that is not JSON, or the codes of
        ``SliceIndex.from_document``.
    """
    path = Path(directory) / SLICE_INDEX_FILE
    if not path.is_file():
        raise TableError("member-missing", f"{Path(directory)} holds no {SLICE_INDEX_FILE}.")
    try:
        document = json.loads(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TableError("slice-index", f"{path} is not JSON: {error}") from error
    return SliceIndex.from_document(document)


def _checked_recipe(recipe: Any, index: SliceIndex) -> Recipe:
    """Return the recipe a slice is read against, refusing another recipe (code ``slice-recipe``)."""
    if not isinstance(recipe, Recipe) or isinstance(recipe, RecipeRows):
        raise TypeError("recipe must be the whole Recipe the slices cut (read_recipe, events=False is enough).")
    counts = recipe.manifest.counts
    if recipe.fingerprint != index.recipe_fingerprint \
            or counts.realizations * counts.events_per_realization != index.events:
        _fail("slice-recipe", "The slices cut another recipe: the index's recipe_fingerprint or event count differs "
                              "from this recipe's.")
    return recipe


def read_slice(directory: str | os.PathLike[str], number: int, *, recipe: Recipe,
               index: SliceIndex | None = None) -> RecipeRows:
    """Read one slice, checking its digests, its metadata and its rows, as a rows view of the recipe.

    Parameters
    ----------
    directory : str or os.PathLike
        The slices directory.
    number : int
        The slice number.
    recipe : Recipe
        The recipe the slices cut, with or without its event rows (``read_recipe(..., events=False)`` reads only
        the manifest and the side tables).
    index : SliceIndex, optional
        The directory's index, if already read.

    Returns
    -------
    RecipeRows
        The slice's rows ``[first_event, last_event + 1)`` with the recipe's manifest and side tables.

    Raises
    ------
    RecipeValidationError
        Code ``slice-number`` for a slice outside the index, ``slice-recipe`` for another recipe,
        ``member-missing`` for a missing file, ``member-digest`` for a file or content that does not match its
        recorded SHA-256, ``member-metadata`` for a file naming another recipe, member or slice, ``contract`` for
        another contract, or a row rule of ``RecipeRows``.
    """
    folder = Path(directory)
    index = read_slice_index(folder) if index is None else index
    whole = _checked_recipe(recipe, index)
    number = _count(number, "number", 0)
    if number >= len(index.slices):
        _fail("slice-number", f"Slice {number} is not a slice of this run ({len(index.slices)} slices).")
    record = index.slices[number]
    path = folder / record.file
    if not path.is_file():
        raise TableError("member-missing", f"The slice {record.file} is missing.")
    if sha256_file(path) != record.sha256:
        raise TableError("member-digest", f"{record.file} does not match the SHA-256 the slice index records.")
    table = pq.read_table(str(path))
    raw = table.schema.metadata or {}
    metadata = {k.decode(): v.decode() for k, v in raw.items() if not k.startswith(b"ARROW:")}
    if metadata.get("contract") != RECIPE_CONTRACT or metadata.get("version", "").split(".")[0] != \
            RECIPE_VERSION.split(".")[0]:
        raise TableError("contract", f"{record.file} does not carry contract {RECIPE_CONTRACT} major version "
                                     f"{RECIPE_VERSION.split('.')[0]}.")
    if metadata.get("recipe_fingerprint") != index.recipe_fingerprint or metadata.get("member") != _MEMBER \
            or metadata.get("chunk") != str(number):
        raise TableError("member-metadata", f"{record.file} names another recipe, member or slice.")
    chunk = RecipeChunk(columns_from_arrow(table, RecipeChunk.FIXED + RecipeChunk.OPTIONAL, RecipeChunk.PREFIXES,
                                           "events"))
    if chunk.content_sha256 != record.content_sha256:
        raise TableError("member-digest", f"{record.file} does not match the content SHA-256 the slice index "
                                          f"records.")
    if chunk.rows != record.rows:
        _fail("slice-index", f"{record.file} holds {chunk.rows} rows; the index records {record.rows}.")
    return RecipeRows(manifest=whole.manifest, chunks=(chunk,), realizations=whole.realizations,
                      strata=whole.strata, chains=whole.chains, patterns=whole.patterns, units=whole.units,
                      slots=whole.slots, secondary_patterns=whole.secondary_patterns, start=record.first_event,
                      stop=record.last_event + 1)


def read_job(directory: str | os.PathLike[str], job: int, *, recipe: Recipe,
             index: SliceIndex | None = None) -> RecipeRows:
    """Read the rows of one job: its slice, narrowed to the job's rows.

    Parameters
    ----------
    directory : str or os.PathLike
        The slices directory.
    job : int
        The job, ``SliceIndex.job_of(event_number)``.
    recipe : Recipe
        The recipe the slices cut (see ``read_slice``).
    index : SliceIndex, optional
        The directory's index, if already read.

    Returns
    -------
    RecipeRows
        The job's rows.

    Raises
    ------
    RecipeValidationError
        Code ``slice-job`` for a job outside the run, or a refusal of ``read_slice``.
    """
    index = read_slice_index(directory) if index is None else index
    start, stop = index.job_rows(job)
    return read_slice(directory, index.slice_of_job(job), recipe=recipe, index=index).rows(start, stop)


def join_slices(directory: str | os.PathLike[str], *, recipe: Recipe, index: SliceIndex | None = None) -> Recipe:
    """Rebuild the whole recipe from its slices: every slice read and checked, the rows cut into the recipe's chunks.

    With a recipe read from its directory (``read_recipe(..., events=False)`` is enough), the rows are cut into the
    chunks the manifest records and each chunk's canonical content SHA-256 is checked against its record, so the
    result is bit for bit the recipe the planner wrote; an in-memory recipe without chunk records is cut by the
    default chunking of its mode.

    Parameters
    ----------
    directory : str or os.PathLike
        The slices directory.
    recipe : Recipe
        The recipe the slices cut, with or without its event rows.
    index : SliceIndex, optional
        The directory's index, if already read.

    Returns
    -------
    Recipe
        The whole recipe, validated by every whole-run rule.

    Raises
    ------
    RecipeValidationError
        A refusal of ``read_slice``, or code ``member-digest`` when a rebuilt chunk does not match the content
        SHA-256 the manifest records.
    """
    index = read_slice_index(directory) if index is None else index
    parts = [read_slice(directory, number, recipe=recipe, index=index).events()
             for number in range(len(index.slices))]
    events = RecipeChunk.concatenate(parts)
    records = recipe.manifest.chunks
    if records:
        stops = np.cumsum([record.rows for record in records])
        if int(stops[-1]) != events.rows:
            _fail("slice-recipe", "The slices hold another number of rows than the recipe's chunks.")
        starts = np.concatenate([[0], stops[:-1]])
        chunks = tuple(events.take(slice(int(a), int(b))) for a, b in zip(starts, stops))  # type: ignore[arg-type]
        for number, (chunk, record) in enumerate(zip(chunks, records)):
            if chunk.content_sha256 != record.content_sha256:
                raise TableError("member-digest", f"The rebuilt chunk {number} does not match the content SHA-256 "
                                                  f"the recipe records.")
    else:
        chunks = chunk_events(events, recipe.manifest.mode)
    return Recipe(manifest=recipe.manifest, chunks=chunks, realizations=recipe.realizations, strata=recipe.strata,
                  chains=recipe.chains, patterns=recipe.patterns, units=recipe.units, slots=recipe.slots,
                  secondary_patterns=recipe.secondary_patterns)
