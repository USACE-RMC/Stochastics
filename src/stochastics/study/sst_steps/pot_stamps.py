"""Input digests of the POT record stages' products, so a rerun computes only what changed.

The study steps stamp a digest of their inputs (``sst_run``); the POT stages run outside them, so their products carry their own, in
``study.pot_dir / "stamps"``. A product is current when its files exist and its stamp holds the digest of its inputs now; a stage skips
a current product and rebuilds a stale one, whose new digest then makes everything downstream stale. The inputs are read by content, not
by file times, because a basin's POT folder is shared by its studies:

``record``                   the store metadata digests of the years it reads, the SHA-256 of every cached chunk it reads, the
                             sampling map, the study's screening rules (``SstStudy.qaqc``) and the span.
``cube_<grid>``              the record, the grid's normal values, the basin mask and the placements.
``hourly_<grids>``           the record, the grids' normal values, the mask, the placements and the cubes the T00 gate reads;
                             ``stream_<grid>`` names the run whose digest wrote that grid's files, which the grids share.
``report``                   the record, the normal values, the hourly gates and each grid's stream, the cubes, the committed
                             anchors, the old catalog's storms, the sub-basins.

A product's stamp is removed before it is rebuilt and written, whole, after its files, so a rebuild that stops part way is stale.

Every digest also holds the code that builds the product (``code_digest``): the stochastics version and the source
of the stage modules it runs, read without docstrings and comments, so a change to a kernel, a screening rule or the decoder makes the
product stale while an edit of the text around them does not. ``VERSION`` is raised when a stage's method changes in a way the code
does not show, which makes every product stale.

The stages that write a basin's POT folder hold its cross-process lock (``holding_lock``) while they check and write, since the folder
is shared by the basin's studies.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.util
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from stochastics.study.sst_study import SstStudy

__all__ = ["CODE", "VERSION", "arrays_digest", "clear", "code_digest", "current", "digest", "file_digest", "holding_lock", "locked", "qaqc_settings",
           "modules_digest", "record_chunk_entries", "record_inputs", "stamp", "stamped"]

VERSION = 1
"""The method version of every POT product."""

_STAGES = "stochastics.study.sst_steps"

CODE = {
    "record": (f"{_STAGES}.archive_pass", f"{_STAGES}.day_cube", f"{_STAGES}.hour_pass", f"{_STAGES}.qaqc", f"{_STAGES}.kernels",
               "stochastics.gridded.mirror.extract", "stochastics.gridded.aorc", "stochastics.gridded.cache"),
    "cube": (f"{_STAGES}.day_cube", f"{_STAGES}.kernels", f"{_STAGES}.measure"),
    "hourly": (f"{_STAGES}.hour_pass", f"{_STAGES}.kernels", f"{_STAGES}.site_pot"),
    "report": (f"{_STAGES}.pot_score", f"{_STAGES}.pot_series", f"{_STAGES}.pot_fit", f"{_STAGES}.pot_ladder", f"{_STAGES}.site_pot", f"{_STAGES}.kernels"),
}
"""The modules whose code each product's digest holds; a product not named here holds all of them."""


@functools.cache
def code_digest(product: str | None = None) -> str:
    """Return the SHA-256 of the code that builds a product.

    Parameters
    ----------
    product : str, optional
        A key of ``CODE``. Default None, every module of ``CODE``.

    Returns
    -------
    str
        The SHA-256 of the stochastics version and of each module's source, parsed and written back without its
        docstrings, so comments and docstrings do not enter it.
    """
    return modules_digest(CODE.get(product) or tuple(dict.fromkeys(name for group in CODE.values() for name in group)))


def modules_digest(names: tuple[str, ...]) -> str:
    """Return the SHA-256 of the stochastics version and of the named modules' code.

    Parameters
    ----------
    names : tuple of str
        Importable module names, in the order they are hashed.

    Returns
    -------
    str
        The SHA-256; each module's source is parsed and written back without its docstrings, so comments and docstrings do not
        enter it.

    Raises
    ------
    ImportError
        If a module is not importable.
    """
    import stochastics

    hasher = hashlib.sha256(stochastics.__version__.encode())
    for name in names:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ImportError(f"The stage module {name} is not importable.")
        tree = ast.parse(Path(spec.origin).read_text("utf-8"))
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
        hasher.update(f"{name}\n{ast.unparse(tree)}\n".encode())
    return hasher.hexdigest()


def digest(inputs: dict) -> str:
    """Return the SHA-256 of a product's inputs and of the code that builds it (``code_digest`` of ``inputs["product"]``).

    Parameters
    ----------
    inputs : dict
        The product's inputs, JSON-ready, with ``product`` naming it.

    Returns
    -------
    str
        The digest.
    """
    text = json.dumps({"version": VERSION, "code": code_digest(inputs.get("product")), **inputs}, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_HELD = threading.local()


@contextmanager
def locked(study: SstStudy) -> Iterator[None]:
    """Hold the cross-process lock of a basin's POT folder; a thread that already holds it passes through.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``pot_dir`` is locked through ``pot_dir / ".lock"``.

    Yields
    ------
    None
        While the lock is held.
    """
    from stochastics._platform import process_lock

    path = Path(study.pot_dir).resolve() / ".lock"
    held = getattr(_HELD, "paths", None)
    if held is None:
        held = _HELD.paths = set()
    if path in held:
        yield
        return
    with process_lock(path):
        held.add(path)
        try:
            yield
        finally:
            held.discard(path)


def holding_lock(stage: Callable) -> Callable:
    """Return a stage that runs under its study's POT lock (``locked``) when the study has a chunk cache and a sampling map.

    Parameters
    ----------
    stage : callable
        A stage whose first argument is the study.

    Returns
    -------
    callable
        The stage, locked.
    """
    @functools.wraps(stage)
    def run(study, *args, **kwargs):
        if getattr(study, "aorc_cache", None) is None or getattr(study, "sampling_map", None) is None:
            return stage(study, *args, **kwargs)
        with locked(study):
            return stage(study, *args, **kwargs)

    return run


def qaqc_settings(study: SstStudy):
    """Return the QA/QC rules that screen a study's POT record: the study's ``qaqc`` block, or the defaults without one.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    QaqcSettings
        The rules.
    """
    from stochastics.study.sst_steps.qaqc import QaqcSettings

    return QaqcSettings() if getattr(study, "qaqc", None) is None else study.qaqc


def arrays_digest(*arrays) -> str | None:
    """Return the SHA-256 of arrays' types, shapes and bytes; None for no array (a grid with no normal).

    Parameters
    ----------
    *arrays : array_like or None
        The arrays, hashed in order.

    Returns
    -------
    str or None
        The hex digest; None when every argument is None.
    """
    if all(a is None for a in arrays):
        return None
    hasher = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(array)
        hasher.update(f"{values.dtype.str}{values.shape}".encode("ascii"))
        hasher.update(values.tobytes())
    return hasher.hexdigest()


def file_digest(path: Path | None) -> str | None:
    """Return a file's SHA-256, or None where there is no file.

    Parameters
    ----------
    path : pathlib.Path or None
        The file.

    Returns
    -------
    str or None
        The hex digest of the file's bytes; None when ``path`` is None or does not exist.
    """
    if path is None or not Path(path).exists():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _path(study: SstStudy, name: str) -> Path:
    """Return a product's stamp file."""
    return study.pot_dir / "stamps" / f"{name}.json"


def current(study: SstStudy, name: str, value: str, outputs) -> bool:
    """Return whether a product's stamp holds ``value`` and every one of its files exists.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``pot_dir`` holds the stamps.
    name : str
        The product, such as ``record`` or ``cube_source``.
    value : str
        The digest of the product's inputs now.
    outputs : iterable of pathlib.Path
        The product's files.

    Returns
    -------
    bool
        True when the product is current.
    """
    return stamped(study, name) == value and all(Path(output).exists() for output in outputs)


def stamped(study: SstStudy, name: str) -> str | None:
    """Return a product's stamped digest; None when it has no stamp or the stamp cannot be read.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``pot_dir`` holds the stamps.
    name : str
        The product.

    Returns
    -------
    str or None
        The digest the stamp holds.
    """
    path = _path(study, name)
    try:
        return json.loads(path.read_text("utf-8")).get("digest")
    except (OSError, ValueError, AttributeError):
        return None


def clear(study: SstStudy, *names: str) -> None:
    """Remove products' stamps before they are rebuilt, so a rebuild that stops part way leaves them stale.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``pot_dir`` holds the stamps.
    *names : str
        The products; a product with no stamp is passed over.
    """
    for name in names:
        _path(study, name).unlink(missing_ok=True)


def stamp(study: SstStudy, name: str, value: str, inputs: dict) -> None:
    """Record a built product's digest beside its inputs, once its files are complete; the stamp is written whole or not at all.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``pot_dir`` holds the stamps.
    name : str
        The product.
    value : str
        The digest of the product's inputs.
    inputs : dict
        The inputs, JSON-ready, written beside the digest.
    """
    path = _path(study, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"digest": value, "inputs": inputs}, indent=1, sort_keys=True, default=str) + "\n", "utf-8", newline="\n")
    temporary.replace(path)


def record_chunk_entries(cache, extractor) -> list[tuple[int, str, str]] | None:
    """Return every chunk object the POT record reads, as ``(year, key, sha256)`` or ``(year, key, "absent")``; None when one is neither.

    Parameters
    ----------
    cache : stochastics.gridded.cache.ChunkCache
        The study's chunk cache.
    extractor : stochastics.gridded.mirror.extract.StormExtractor
        The record's extractor over that cache and the study's sampling map.

    Returns
    -------
    list of tuple or None
        The entries, from the cache's manifests (no object is read); None when a chunk the record reads is not cached and not
        recorded absent, so the record cannot be built from the cache.
    """
    from stochastics.study.sst_steps.archive_pass import record_plan

    plan = record_plan(extractor)
    entries = []
    for store in extractor.stores:
        if store.year not in plan:
            continue
        tiles = [(row, column) for row, column, _, _ in extractor.sampled_tiles(store.spec)]
        for t in sorted(plan[store.year]):
            for row, column in tiles:
                key = store.spec.chunk_key((t, row, column))
                try:
                    entries.append((store.year, key, cache.object_record(store.year, key).sha256))
                except KeyError:
                    if not cache.is_absent(store.year, key):
                        return None
                    entries.append((store.year, key, "absent"))
    return entries


def record_inputs(study: SstStudy) -> dict:
    """Return the POT record's inputs, so its digest changes when anything the record reads changes.

    They are the metadata digests of the stores it reads, the fingerprint of the chunks it reads, the sampling map, the study's
    screening rules and the span.

    Parameters
    ----------
    study : SstStudy
        The study, with ``aorc_cache`` and ``sampling_map``.

    Returns
    -------
    dict
        The inputs; ``chunks`` is None while a chunk the record reads is not cached.
    """
    from dataclasses import asdict

    from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
    from stochastics.gridded.mirror.extract import StormExtractor, read_sampling_map

    from stochastics.study.sst_steps.day_cube import CHUNK_DAYS, FIRST_DAY, LAST_DAY
    from stochastics.study.sst_steps.hour_pass import RECORD_DAYS

    first = np.datetime64(FIRST_DAY, "D")
    last = first + np.timedelta64(RECORD_DAYS, "D")
    cache = ChunkCache(study.aorc_cache)
    snapshot = cache.read_snapshot()
    sampling = read_sampling_map(study.sampling_map)
    try:
        entries = record_chunk_entries(cache, StormExtractor(cache, sampling, duration_hours=sampling.band_count))
    except (LookupError, OSError, ValueError):
        entries = None
    years = range(int(str(first)[:4]), int(str(last)[:4]) + 1)
    return {"product": "record", "sampling_map": sampling.fingerprint,
            "stores": {str(year): (snapshot.get(year) or {}).get("zmetadata_sha256") for year in years},
            "chunks": None if entries is None else inputs_fingerprint(entries),
            "qaqc": asdict(qaqc_settings(study)), "first_day": FIRST_DAY, "last_day": LAST_DAY, "record_days": RECORD_DAYS, "chunk_days": CHUNK_DAYS}
