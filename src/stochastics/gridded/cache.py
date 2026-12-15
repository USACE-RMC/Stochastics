"""Keep a verbatim local cache of AORC store objects, with manifests and a store snapshot.

The cache keeps every object a scan reads (store metadata, coordinate chunks, and
compressed precipitation chunks) byte for byte as the source served it, in a directory
tree that is itself a valid partial Zarr version 2 store. A manifest per store records
which objects are complete and which chunks the source reported absent, and a store
availability snapshot fixes which yearly stores exist, so a store published later
cannot change a rerun. Generic Zarr readers treat an unfetched chunk as fill, so read
cached data through this module, which consults the manifest.

The module implements Section 3, "Chunk cache", of the forcing contracts: the root
(3.1), the layout (3.2), the object manifest (3.3), the store availability snapshot
(3.4), and the inputs fingerprint (3.5).
"""

from __future__ import annotations

import hashlib
import json
import operator
import os
import shutil
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stochastics._platform import IS_WINDOWS, process_lock
from stochastics.gridded._files import PARTIAL_SUFFIX, is_sha256, sha256_file, write_atomically
from stochastics.gridded.aorc import AORC_BUCKET_URL, _check_object_key, _year

__all__ = [
    "CACHE_CONTRACT",
    "CACHE_CONTRACT_VERSION",
    "CACHE_DIR_ENVIRONMENT_VARIABLE",
    "ChunkCache",
    "ObjectRecord",
    "default_cache_root",
    "input_entry_lines",
    "inputs_fingerprint",
]

CACHE_DIR_ENVIRONMENT_VARIABLE = "STOCHASTICS_CACHE_DIR"
"""Environment variable that overrides the default cache root."""

# Stable file-format identifier (contracts Section 0.1).
CACHE_CONTRACT = "stochastics.forcing.chunk-cache"
"""Contract identifier embedded in every manifest and snapshot."""

CACHE_CONTRACT_VERSION = "1.0"
"""Contract version this module writes; its readers accept major version 1."""

_DATASET_DIRECTORY = "aorc-v1.1-1km"
_MANIFEST_NAME = ".stochastics-manifest.json"
_SNAPSHOT_NAME = "stores.json"
_SNAPSHOT_FIELDS = ("zmetadata_sha256", "etag", "last_modified")


def _cache_root_for(environ: Mapping[str, str], windows: bool, home: Callable[[], Path]) -> Path:
    """Return the cache root for an environment mapping and platform flag."""
    override = environ.get(CACHE_DIR_ENVIRONMENT_VARIABLE, "")
    if override:
        return Path(override)
    if windows:
        local = environ.get("LOCALAPPDATA", "")
        if not local:
            raise RuntimeError(f"LOCALAPPDATA is not set; set {CACHE_DIR_ENVIRONMENT_VARIABLE} to choose a cache directory.")
        return _existing_root(Path(local), ("cache",))
    xdg = environ.get("XDG_CACHE_HOME", "")
    if xdg:
        return _existing_root(Path(xdg), ())
    return _existing_root(home() / ".cache", ())


def _existing_root(parent: Path, tail: tuple[str, ...]) -> Path:
    """Return the default cache root under ``parent``."""
    return parent.joinpath("stochastics", *tail)


def default_cache_root() -> Path:
    """Return the cache root selected by the environment and the platform.

    The root is ``STOCHASTICS_CACHE_DIR`` when that variable is set and not empty.
    Otherwise it is ``%LOCALAPPDATA%\\stochastics\\cache`` on Windows, and
    ``$XDG_CACHE_HOME/stochastics`` (``~/.cache/stochastics`` when
    ``XDG_CACHE_HOME`` is unset or empty) elsewhere. The directory is not created.

    Returns
    -------
    pathlib.Path
        The cache root.

    Raises
    ------
    RuntimeError
        On Windows, if neither ``STOCHASTICS_CACHE_DIR`` nor ``LOCALAPPDATA`` is set.
    """
    return _cache_root_for(os.environ, IS_WINDOWS, Path.home)


@dataclass(frozen=True)
class ObjectRecord:
    """Manifest record of one cached object.

    Parameters
    ----------
    size : int
        Object length in bytes.
    etag : str
        Entity tag the source reported, verbatim including its quotes, or an empty
        string.
    last_modified : str
        Source modification time as ``YYYY-MM-DDTHH:MM:SSZ``, or an empty string.
    sha256 : str
        Lower-case hexadecimal SHA-256 of the object bytes.
    """

    size: int
    etag: str
    last_modified: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate the record."""
        if isinstance(self.size, bool) or operator.index(self.size) < 0:
            raise ValueError(f"The object size must be a non-negative integer; got {self.size!r}.")
        if not is_sha256(self.sha256):
            raise ValueError(f"The SHA-256 must be 64 lower-case hexadecimal characters; got {self.sha256!r}.")


@dataclass
class _Manifest:
    """In-memory state of one store's manifest."""

    objects: dict[str, ObjectRecord] = field(default_factory=dict)
    absent: set[str] = field(default_factory=set)
    dirty: bool = False
    base_objects: dict[str, ObjectRecord] = field(default_factory=dict)
    base_absent: set[str] = field(default_factory=set)


def _read_json(path: Path) -> Any:
    """Parse a UTF-8 JSON file, reporting malformed content as ValueError."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error


def _check_contract(document: Any, path: Path) -> dict[str, Any]:
    """Return a cache document after checking its contract identifier and major version."""
    if not isinstance(document, dict):
        raise ValueError(f"{path} is not a JSON object.")
    if document.get("contract") != CACHE_CONTRACT:
        raise ValueError(f"{path} has contract {document.get('contract')!r}; expected {CACHE_CONTRACT!r}.")
    version = document.get("version")
    if not isinstance(version, str) or version.split(".")[0] != CACHE_CONTRACT_VERSION.split(".")[0]:
        raise ValueError(f"{path} has version {version!r}; this reader implements major version 1.")
    return document


def _read_manifest(path: Path) -> _Manifest:
    """Load one manifest file."""
    document = _check_contract(_read_json(path), path)
    try:
        objects = {
            str(key): ObjectRecord(size=int(entry["size"]), etag=str(entry["etag"]),
                                   last_modified=str(entry["last_modified"]), sha256=str(entry["sha256"]))
            for key, entry in document.get("objects", {}).items()
        }
        absent = {str(key) for key in document.get("absent", [])}
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"The manifest {path} is malformed: {error}") from error
    return _Manifest(objects=objects, absent=absent, base_objects=objects.copy(), base_absent=absent.copy())


def _key_state(objects: Mapping[str, ObjectRecord], absent: set[str], key: str) -> ObjectRecord | str | None:
    """Return the recorded object, an absent marker, or None for an unknown key."""
    return objects.get(key, "absent" if key in absent else None)


def _pending_path(path: Path) -> Path:
    """Return the durable pin used while a key has unflushed object bytes."""
    return path.with_name(path.name + ".pending")


def _pending_digest(path: Path) -> str | None:
    """Read a pending pin, or None when the key has no in-progress publication."""
    try:
        digest = path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    if not is_sha256(digest):
        raise ValueError(f"The pending cache pin {path} is malformed; evict this store before reading it.")
    return digest


def _check_pending(path: Path, record: ObjectRecord | None) -> None:
    """Refuse bytes whose pending pin disagrees with the caller's manifest record."""
    digest = _pending_digest(_pending_path(path))
    if digest is not None and (record is None or digest != record.sha256):
        raise ValueError(f"The cache object {path} has pending bytes that conflict with its manifest; "
                         "wait for the writer to flush or retry the interrupted fetch.")


class ChunkCache:
    """Local cache of verbatim AORC store objects.

    Each yearly store lives in ``<root>/aorc-v1.1-1km/<year>.zarr/`` beside its object
    manifest, and the store availability snapshot is
    ``<root>/aorc-v1.1-1km/stores.json``. An object enters the in-memory manifest only
    after a durable per-key pending pin is written and the bytes are written to a
    writer-unique ``<key>.<token>.partial``, flushed, and renamed into place. ``flush``
    writes the manifest atomically and removes the pin. A later process does not trust
    an unflushed object, but can resume an interrupted fetch with identical bytes.

    Manifests load lazily, one per store year, and every method may be called from
    several threads. Distinct keys can be written by separate instances and processes; conflicting writes fail.

    A cache may name further **read roots**, in order: caches it reads from but never writes to,
    so objects can be split across volumes (for example a precipitation mirror on one drive and
    a temperature mirror on another). An object's lookup (``is_cached``, ``is_absent``,
    ``read_object``, ``object_record``, ``cached_keys``) takes the first root, this cache's own
    first, that holds it as an object, and otherwise the first that records it absent; the store
    availability snapshot merges the roots' snapshots, and a store year whose metadata digest
    differs between two roots is refused. Writes, flushes, snapshots written and evictions touch
    only this cache's own root.

    Parameters
    ----------
    root : str or os.PathLike or None, optional
        Cache root directory. None, the default, uses ``default_cache_root()``.
    read_roots : sequence of str or os.PathLike, optional
        Further cache roots to read from, in lookup order after ``root``; never written.
    """

    def __init__(self, root: str | os.PathLike[str] | None = None, *,
                 read_roots: Sequence[str | os.PathLike[str]] = ()) -> None:
        self._root = Path(root) if root is not None else default_cache_root()
        if isinstance(read_roots, (str, os.PathLike)):
            raise ValueError("read_roots must be a sequence of cache roots, not one path.")
        self._fallbacks = tuple(ChunkCache(path) for path in read_roots)
        self._lock = threading.RLock()
        self._manifests: dict[int, _Manifest] = {}
        self._disk_manifests: dict[int, tuple[tuple[int, int, int, int], _Manifest]] = {}
        self._pending_keys: dict[int, set[str]] = {}

    @property
    def read_roots(self) -> tuple[Path, ...]:
        """The further roots read after ``root``, in lookup order."""
        return tuple(cache.root for cache in self._fallbacks)

    def _holder(self, year: int, key: str) -> ChunkCache:
        """Return the cache (this one or a read root) whose lookup answers for an object."""
        if not self._fallbacks:
            return self
        chain = (self, *self._fallbacks)
        for cache in chain:
            if cache._own_record(year, key) is not None:
                return cache
        for cache in chain:
            if cache._own_absent(year, key):
                return cache
        return self

    def _own_record(self, year: int, key: str) -> ObjectRecord | None:
        """Return this root's own manifest record of an object, or None."""
        self.object_path(year, key)
        with self._lock:
            return self._manifest(year).objects.get(key)

    def _own_absent(self, year: int, key: str) -> bool:
        """Return whether this root's own manifest records a chunk absent."""
        self.object_path(year, key)
        with self._lock:
            return key in self._manifest(year).absent

    @property
    def root(self) -> Path:
        """Cache root directory."""
        return self._root

    @property
    def dataset_dir(self) -> Path:
        """Directory of the AORC v1.1 1-km dataset, ``<root>/aorc-v1.1-1km``."""
        return self._root / _DATASET_DIRECTORY

    def store_dir(self, year: int) -> Path:
        """Return the directory of one yearly store.

        Parameters
        ----------
        year : int
            Store year.

        Returns
        -------
        pathlib.Path
            ``<root>/aorc-v1.1-1km/<year>.zarr``.

        Raises
        ------
        ValueError
            If ``year`` does not have four digits.
        """
        return self.dataset_dir / f"{_year(year):04d}.zarr"

    def object_path(self, year: int, key: str) -> Path:
        """Return the file path of one store object.

        Parameters
        ----------
        year : int
            Store year.
        key : str
            Store-relative object key with ``/`` separators.

        Returns
        -------
        pathlib.Path
            The object's path inside the store directory.

        Raises
        ------
        ValueError
            If ``year`` does not have four digits, or ``key`` is empty, holds a
            backslash or an empty, ``.``, ``..``, or drive-like segment, names the
            manifest file, or ends with ``.partial`` or ``.pending``.
        """
        segments = _check_object_key(key)
        if segments[-1] == _MANIFEST_NAME or segments[-1].endswith((PARTIAL_SUFFIX, ".pending")):
            raise ValueError(f"The object key {key!r} collides with a cache bookkeeping file name.")
        return self.store_dir(year).joinpath(*segments)

    def _manifest_path(self, year: int) -> Path:
        """Return the manifest file of a store."""
        return self.store_dir(year) / _MANIFEST_NAME

    def _manifest(self, year: int) -> _Manifest:
        """Return the in-memory manifest of a store, loading it on first use."""
        with self._lock:
            manifest = self._manifests.get(year)
            if manifest is None:
                path = self._manifest_path(year)
                manifest = _read_manifest(path) if path.is_file() else _Manifest()
                self._manifests[year] = manifest
            return manifest

    def _disk_manifest(self, year: int) -> _Manifest:
        """Return the on-disk manifest, parsing only when its stat signature changes.

        Call while holding both ``self._lock`` and the store's process lock.
        """
        path = self._manifest_path(year)
        try:
            status = path.stat()
        except FileNotFoundError:
            return _Manifest()
        signature = (status.st_mtime_ns, status.st_ctime_ns, status.st_size, status.st_ino)
        cached = self._disk_manifests.get(year)
        if cached is not None and cached[0] == signature:
            return cached[1]
        manifest = _read_manifest(path)
        self._disk_manifests[year] = (signature, manifest)
        return manifest

    def put_object(self, year: int, key: str, data: bytes, etag: str, last_modified: str, *,
                   replace_existing: bool = False) -> ObjectRecord:
        """Store one object verbatim and record it in the store's manifest.

        The bytes go to a writer-unique ``<key>.<token>.partial``, are flushed, and are renamed into
        place before the in-memory manifest changes. A durable pending pin blocks a
        conflicting writer and prevents stale readers from mislabeling the bytes until
        ``flush`` publishes the manifest. Storing a key recorded absent clears it.

        Parameters
        ----------
        year : int
            Store year.
        key : str
            Store-relative object key, for example ``"APCP_surface/28.0.0"``.
        data : bytes
            The object bytes exactly as the source served them.
        etag : str
            Entity tag the source reported, verbatim, or an empty string.
        last_modified : str
            Source modification time as ``YYYY-MM-DDTHH:MM:SSZ``, or an empty string.
        replace_existing : bool, default False
            Explicitly allow replacing a previously flushed object's bytes. Source
            acquisition normally leaves this False to preserve the pinned snapshot.

        Returns
        -------
        ObjectRecord
            The manifest record of the stored object.

        Raises
        ------
        ValueError
            If ``year`` or ``key`` is invalid, or another writer has conflicting
            pending bytes.
        OSError
            If the file cannot be written.
        """
        path = self.object_path(year, key)
        content = bytes(data)
        record = ObjectRecord(size=len(content), etag=etag, last_modified=last_modified,
                              sha256=hashlib.sha256(content).hexdigest())
        with self._lock, process_lock(self.dataset_dir / f".{year}.lock"):
            manifest = self._manifest(year)
            disk = self._disk_manifest(year)
            base = _key_state(manifest.base_objects, manifest.base_absent, key)
            current = _key_state(disk.objects, disk.absent, key)
            if current != base and current != record:
                raise ValueError(f"Cache conflict for {year:04d}.zarr/{key}: another writer changed this key.")
            if isinstance(current, ObjectRecord) and current.sha256 != record.sha256 and not replace_existing:
                raise ValueError(f"The cached source object {year:04d}.zarr/{key} is pinned; "
                                 "evict the store or request explicit replacement.")
            pin = _pending_path(path)
            pending = _pending_digest(pin)
            if pending is not None and pending != record.sha256:
                raise ValueError(f"Cache conflict for {year:04d}.zarr/{key}: another writer has pending bytes.")
            if pending is None:
                write_atomically(pin, (record.sha256 + "\n").encode("ascii"))
            write_atomically(path, content)
            manifest.objects[key] = record
            manifest.absent.discard(key)
            manifest.dirty = True
            self._pending_keys.setdefault(year, set()).add(key)
        return record

    def record_absent(self, year: int, key: str) -> None:
        """Record that the source answered a chunk request with HTTP 404.

        By Zarr version 2 semantics an absent chunk holds only the fill value. Call
        ``flush`` to make the record durable.

        Parameters
        ----------
        year : int
            Store year.
        key : str
            Store-relative chunk key.

        Raises
        ------
        ValueError
            If ``year`` or ``key`` is invalid, or the object is already cached.
        """
        self.object_path(year, key)
        with self._lock, process_lock(self.dataset_dir / f".{year}.lock"):
            manifest = self._manifest(year)
            if key in manifest.objects:
                raise ValueError(f"{year:04d}.zarr/{key} is cached; evict the store before recording it as absent.")
            disk = self._disk_manifest(year)
            base = _key_state(manifest.base_objects, manifest.base_absent, key)
            current = _key_state(disk.objects, disk.absent, key)
            if _pending_digest(_pending_path(self.object_path(year, key))) is not None:
                raise ValueError(f"Cache conflict for {year:04d}.zarr/{key}: object bytes are pending.")
            if current != base and current != "absent":
                raise ValueError(f"Cache conflict for {year:04d}.zarr/{key}: another writer changed this key.")
            if key not in manifest.absent:
                manifest.absent.add(key)
                manifest.dirty = True

    def _clear_pending(self, year: int, manifest: _Manifest) -> None:
        """Remove this instance's committed pins, retaining failed cleanup for retry."""
        pending = self._pending_keys.get(year)
        if not pending:
            return
        for key in tuple(pending):
            record = manifest.objects.get(key)
            if record is not None:
                pin = _pending_path(self.object_path(year, key))
                if _pending_digest(pin) == record.sha256:
                    pin.unlink(missing_ok=True)
            pending.remove(key)
        self._pending_keys.pop(year, None)

    def flush(self, year: int) -> None:
        """Write one store's manifest atomically if it changed since the last flush.

        Object keys and absent keys are written in sorted order, so equal manifest
        contents always produce identical bytes. The manifest is written for people to
        read and is not a hash input, so it is pretty-printed rather than canonical JSON.
        The manifest's ``source`` names the AORC store that the cache mirrors, whichever
        base URL supplied the objects.

        Parameters
        ----------
        year : int
            Store year.

        Raises
        ------
        ValueError
            If ``year`` does not have four digits.
        OSError
            If the manifest cannot be written.
        """
        year = _year(year)
        with self._lock, process_lock(self.dataset_dir / f".{year}.lock"):
            manifest = self._manifests.get(year)
            if manifest is None:
                return
            if not manifest.dirty:
                self._clear_pending(year, manifest)
                return
            path = self.store_dir(year) / _MANIFEST_NAME
            observed = self._disk_manifest(year)
            disk = _Manifest(objects=observed.objects.copy(), absent=observed.absent.copy())
            keys = set(manifest.objects) | manifest.absent | set(manifest.base_objects) | manifest.base_absent
            for key in keys:
                before = _key_state(manifest.base_objects, manifest.base_absent, key)
                after = _key_state(manifest.objects, manifest.absent, key)
                if after == before:
                    continue
                current = _key_state(disk.objects, disk.absent, key)
                if current != before and current != after:
                    raise ValueError(f"Cache conflict for {year:04d}.zarr/{key}: another writer changed this key.")
                if isinstance(after, ObjectRecord):
                    object_path = self.object_path(year, key)
                    _check_pending(object_path, after)
                    if not object_path.is_file() or sha256_file(object_path) != after.sha256:
                        raise ValueError(f"Cache conflict for {year:04d}.zarr/{key}: object bytes changed before flush.")
                    disk.objects[key] = after
                    disk.absent.discard(key)
                elif after == "absent":
                    if _pending_digest(_pending_path(self.object_path(year, key))) is not None:
                        raise ValueError(f"Cache conflict for {year:04d}.zarr/{key}: object bytes are pending.")
                    disk.objects.pop(key, None)
                    disk.absent.add(key)
                else:
                    disk.objects.pop(key, None)
                    disk.absent.discard(key)
            document = {
                "contract": CACHE_CONTRACT,
                "version": CACHE_CONTRACT_VERSION,
                "source": f"{AORC_BUCKET_URL}/{year:04d}.zarr",
                "objects": {
                    key: {"size": record.size, "etag": record.etag, "last_modified": record.last_modified,
                          "sha256": record.sha256}
                    for key, record in sorted(disk.objects.items())
                },
                "absent": sorted(disk.absent),
            }
            text = json.dumps(document, indent=2) + "\n"
            write_atomically(path, text.encode("utf-8"))
            status = path.stat()
            self._disk_manifests[year] = ((status.st_mtime_ns, status.st_ctime_ns, status.st_size, status.st_ino), disk)
            manifest.objects = disk.objects
            manifest.absent = disk.absent
            manifest.base_objects = disk.objects.copy()
            manifest.base_absent = disk.absent.copy()
            manifest.dirty = False
            self._clear_pending(year, manifest)

    def is_cached(self, year: int, key: str, verify: bool = False) -> bool:
        """Return True when an object is in the manifest and its file is intact.

        Parameters
        ----------
        year : int
            Store year.
        key : str
            Store-relative object key.
        verify : bool, default False
            If True, also compare the file's SHA-256 with the manifest.

        Returns
        -------
        bool
            True when the manifest lists the object and its file has the recorded size
            (and, with ``verify``, the recorded SHA-256).

        Raises
        ------
        ValueError
            If ``year`` or ``key`` is invalid.
        """
        holder = self._holder(year, key)
        if holder is not self:
            return holder.is_cached(year, key, verify)
        path = self.object_path(year, key)
        with self._lock:
            record = self._manifest(year).objects.get(key)
        if record is None or _pending_digest(_pending_path(path)) not in (None, record.sha256):
            return False
        try:
            if path.stat().st_size != record.size:
                return False
        except FileNotFoundError:
            return False
        if _pending_digest(_pending_path(path)) not in (None, record.sha256):
            return False
        return sha256_file(path) == record.sha256 if verify else True

    def is_absent(self, year: int, key: str) -> bool:
        """Return True when a chunk is recorded as absent at the source.

        Parameters
        ----------
        year : int
            Store year.
        key : str
            Store-relative chunk key.

        Returns
        -------
        bool
            True when the manifest lists the key as absent.

        Raises
        ------
        ValueError
            If ``year`` or ``key`` is invalid.
        """
        holder = self._holder(year, key)
        if holder is not self:
            return holder.is_absent(year, key)
        path = self.object_path(year, key)
        with self._lock:
            absent = key in self._manifest(year).absent
        if absent:
            _check_pending(path, None)
        return absent

    def read_object(self, year: int, key: str, verify: bool = False) -> bytes | None:
        """Return the cached bytes of one object, or None for an absent chunk.

        Parameters
        ----------
        year : int
            Store year.
        key : str
            Store-relative object key.
        verify : bool, default False
            If True, also compare the bytes' SHA-256 with the manifest.

        Returns
        -------
        bytes or None
            The object bytes, or None when the key is recorded as absent.

        Raises
        ------
        KeyError
            If the object is neither cached nor recorded as absent.
        ValueError
            If ``year`` or ``key`` is invalid, the file size differs from the manifest,
            or, with ``verify``, the SHA-256 differs.
        FileNotFoundError
            If the manifest lists the object but its file is missing.
        """
        holder = self._holder(year, key)
        if holder is not self:
            return holder.read_object(year, key, verify)
        path = self.object_path(year, key)
        with self._lock:
            manifest = self._manifest(year)
            record = manifest.objects.get(key)
            absent = key in manifest.absent
        if record is None and not absent:
            raise KeyError(f"{year:04d}.zarr/{key} is neither cached nor recorded as absent.")
        _check_pending(path, record)
        if record is None:
            return None
        data = path.read_bytes()
        _check_pending(path, record)
        if len(data) != record.size:
            raise ValueError(f"The cached object {path} holds {len(data)} bytes but its manifest records "
                             f"{record.size}; fetch it again.")
        if verify and hashlib.sha256(data).hexdigest() != record.sha256:
            raise ValueError(f"The cached object {path} does not match the SHA-256 in its manifest; "
                             "evict the store and fetch it again.")
        return data

    def object_record(self, year: int, key: str) -> ObjectRecord:
        """Return the manifest record of one cached object.

        Parameters
        ----------
        year : int
            Store year.
        key : str
            Store-relative object key.

        Returns
        -------
        ObjectRecord
            The record, including the SHA-256 used by inputs fingerprints.

        Raises
        ------
        KeyError
            If the object is not cached.
        ValueError
            If ``year`` or ``key`` is invalid.
        """
        holder = self._holder(year, key)
        if holder is not self:
            return holder.object_record(year, key)
        path = self.object_path(year, key)
        with self._lock:
            record = self._manifest(year).objects.get(key)
        _check_pending(path, record)
        if record is None:
            raise KeyError(f"{year:04d}.zarr/{key} is not cached.")
        return record

    def cached_keys(self, year: int) -> frozenset[str]:
        """Return the keys of every cached object of one store.

        Parameters
        ----------
        year : int
            Store year.

        Returns
        -------
        frozenset of str
            Keys listed in the store's manifest.

        Raises
        ------
        ValueError
            If ``year`` does not have four digits.
        """
        year = _year(year)
        with self._lock:
            own = frozenset(self._manifest(year).objects)
        return own.union(*(cache.cached_keys(year) for cache in self._fallbacks))

    def read_snapshot(self) -> dict[int, dict[str, str] | None]:
        """Return the store availability snapshot.

        Returns
        -------
        dict
            Store year to ``{"zmetadata_sha256", "etag", "last_modified"}`` for a store
            that existed when probed, or to None for a probed store that did not; empty
            when the cache was never probed. Years are in ascending order.

        Raises
        ------
        ValueError
            If the snapshot is malformed, names another contract, or has a major
            version other than 1.
        """
        if self._fallbacks:
            merged = dict(self._own_snapshot())
            for cache in self._fallbacks:
                for year, entry in cache.read_snapshot().items():
                    if year not in merged or merged[year] is None:
                        merged[year] = entry
                    elif entry is not None and entry["zmetadata_sha256"] != merged[year]["zmetadata_sha256"]:
                        raise ValueError(f"The {year} store has different metadata in {self.root} and {cache.root}; "
                                         "a layered cache reads one version of every store.")
            return dict(sorted(merged.items()))
        return self._own_snapshot()

    def _own_snapshot(self) -> dict[int, dict[str, str] | None]:
        """Return this root's own store availability snapshot."""
        path = self.dataset_dir / _SNAPSHOT_NAME
        if not path.is_file():
            return {}
        document = _check_contract(_read_json(path), path)
        stores = document.get("stores")
        if not isinstance(stores, dict):
            raise ValueError(f"{path} has no 'stores' object.")
        result: dict[int, dict[str, str] | None] = {}
        for year_text, entry in stores.items():
            if entry is None:
                result[_year(int(year_text))] = None
                continue
            if not isinstance(entry, dict) or not all(isinstance(entry.get(name), str) for name in _SNAPSHOT_FIELDS):
                raise ValueError(f"{path}: the entry for {year_text} needs string fields {list(_SNAPSHOT_FIELDS)}.")
            result[_year(int(year_text))] = {name: entry[name] for name in _SNAPSHOT_FIELDS}
        return dict(sorted(result.items()))

    def write_snapshot(self, stores: Mapping[int, Mapping[str, str] | None]) -> None:
        """Merge supplied years into the store availability snapshot atomically.

        The snapshot is written for people to read and is not a hash input, so it is
        pretty-printed rather than canonical JSON.

        Parameters
        ----------
        stores : collections.abc.Mapping
            Store year to ``{"zmetadata_sha256", "etag", "last_modified"}`` for a store
            that exists, or to None for a probed store that does not. Other fields are
            not written.

        Raises
        ------
        ValueError
            If a year does not have four digits, or a present store lacks one of the
            three fields or has a malformed SHA-256.
        OSError
            If the snapshot cannot be written.
        """
        entries: dict[str, dict[str, str] | None] = {}
        for year in sorted(_year(year) for year in stores):
            entry = stores[year]
            if entry is None:
                entries[f"{year:04d}"] = None
                continue
            for name in _SNAPSHOT_FIELDS:
                if not isinstance(entry.get(name), str):
                    raise ValueError(f"The snapshot entry for {year} lacks the string field {name!r}.")
            if not is_sha256(entry["zmetadata_sha256"]):
                raise ValueError(f"The snapshot entry for {year} has a malformed zmetadata_sha256.")
            entries[f"{year:04d}"] = {name: entry[name] for name in _SNAPSHOT_FIELDS}
        with self._lock, process_lock(self.dataset_dir / ".stores.lock"):
            # Merge under the process lock: independent probes of different years must
            # not erase one another. A supplied year deliberately replaces its prior
            # entry, which is how an explicit refresh updates a source pin.
            current = {f"{year:04d}": entry for year, entry in self.read_snapshot().items()}
            current.update(entries)
            document = {"contract": CACHE_CONTRACT, "version": CACHE_CONTRACT_VERSION,
                        "stores": dict(sorted(current.items()))}
            write_atomically(self.dataset_dir / _SNAPSHOT_NAME, (json.dumps(document, indent=2) + "\n").encode("utf-8"))

    def evict(self, year: int) -> None:
        """Remove one store's cached objects and manifest.

        The store keeps its entry in the availability snapshot, so a later fetch
        refills the same store version.

        Parameters
        ----------
        year : int
            Store year.

        Raises
        ------
        ValueError
            If ``year`` does not have four digits.
        OSError
            If a file cannot be removed.
        """
        year = _year(year)
        directory = self.store_dir(year)
        with self._lock:
            self._manifests.pop(year, None)
            self._disk_manifests.pop(year, None)
            self._pending_keys.pop(year, None)
            if directory.exists():
                shutil.rmtree(directory)

    def disk_usage(self) -> int:
        """Return the total size of every file under the cache root.

        Sizes come from ``os.scandir`` directory entries. On Windows an entry that is not
        a link carries its size from the directory listing, without a separate call per
        file, so a file deleted after its directory was listed is still counted; elsewhere
        each size is a fresh call, and a file that disappears before it is skipped. Links
        to files count the size of their targets, and a link whose target is gone is
        skipped. Links to directories are not followed, and a directory that cannot be
        listed, for example because it disappeared, is skipped. The total is therefore a
        snapshot of a tree that other processes may be changing, not an exact count.

        Returns
        -------
        int
            Size in bytes; 0 when the root does not exist.
        """
        total = 0
        pending = [os.fspath(self._root)]
        while pending:
            try:
                entries = os.scandir(pending.pop())
            except OSError:
                continue
            with entries:
                while True:
                    try:
                        entry = next(entries)
                    except StopIteration:
                        break
                    except OSError:
                        break
                    try:
                        is_directory = entry.is_dir()
                    except OSError:
                        is_directory = False
                    if is_directory:
                        try:
                            descend = not entry.is_symlink()
                        except OSError:
                            descend = False
                        if descend:
                            pending.append(entry.path)
                        continue
                    try:
                        total += entry.stat().st_size
                    except FileNotFoundError:
                        continue
        return total


def input_entry_lines(entries: Iterable[tuple[int, str, str]]) -> list[str]:
    """Return the distinct input entry lines of a set of cache reads, sorted ascending.

    Each entry names an object a producer read, as ``(year, key, sha256)`` with the
    manifest SHA-256, or ``(year, key, "absent")`` for a chunk read as fill because the
    source reported it absent. Each entry becomes the line ``<year> <key> <digest>`` with a
    four-digit year, and equal lines count once. Scan checkpoints record these lines, and
    ``inputs_fingerprint`` hashes them.

    Parameters
    ----------
    entries : iterable of tuple of (int, str, str)
        The objects read, for example from ``StampReader.input_entries``.

    Returns
    -------
    list of str
        The distinct lines in ascending order; empty when there are no entries.

    Raises
    ------
    ValueError
        If a year does not have four digits, a key is not a safe object key, or a
        digest is neither a lower-case SHA-256 nor ``"absent"``.
    """
    lines: set[str] = set()
    for year, key, digest in entries:
        _check_object_key(key)
        if digest != "absent" and not is_sha256(digest):
            raise ValueError(f"The digest for {key!r} must be a lower-case SHA-256 or 'absent'; got {digest!r}.")
        lines.add(f"{_year(year):04d} {key} {digest}")
    return sorted(lines)


def _input_entry_mismatch(cache: ChunkCache, entries: Iterable[tuple[int, str, str]]) -> str | None:
    """Describe the first input entry that the cache's manifests no longer hold as it was read, or return None.

    An entry ``(year, key, sha256)`` needs the object cached with that SHA-256 in its store's
    manifest, and ``(year, key, "absent")`` needs the chunk recorded absent. Only manifests
    are consulted; no object is read.
    """
    for year, key, digest in sorted(entries):
        if digest == "absent":
            if not cache.is_absent(year, key):
                return f"{year:04d} {key} was read as an absent chunk, but the cache no longer records it absent"
            continue
        try:
            recorded = cache.object_record(year, key).sha256
        except KeyError:
            return f"{year:04d} {key} was read with SHA-256 {digest}, but the cache no longer holds it"
        if recorded != digest:
            return f"{year:04d} {key} was read with SHA-256 {digest}, but the cache now holds SHA-256 {recorded}"
    return None


def _store_metadata_mismatch(entries: Iterable[tuple[int, str, str]], present: Mapping[int, str]) -> str | None:
    """Describe how the stores whose ``.zmetadata`` the entries read differ from ``present``, or return None.

    ``present`` maps each store year that a reader holds to its ``zmetadata_sha256``. A reader
    reads the consolidated metadata of every store it holds, so the entries must name exactly
    those stores with those digests.
    """
    read = {year: digest for year, key, digest in entries if key == ".zmetadata"}
    for year in sorted(set(read) | set(present)):
        if year not in present:
            return (f"the {year:04d} store was read as a present store, but the store availability snapshot no longer "
                    "records it present")
        if year not in read:
            return (f"the {year:04d} store was not present when the year was computed, but the store availability "
                    "snapshot now records it present")
        if read[year] != present[year]:
            return (f"the {year:04d} store was read with .zmetadata SHA-256 {read[year]}, but the store availability "
                    f"snapshot now records {present[year]}")
    return None


def inputs_fingerprint(entries: Iterable[tuple[int, str, str]]) -> str:
    """Return the inputs fingerprint of a set of cache reads.

    Each entry names an object a producer read, as ``(year, key, sha256)`` with the
    manifest SHA-256, or ``(year, key, "absent")`` for a chunk read as fill because the
    source reported it absent. The fingerprint is the lower-case hexadecimal SHA-256 of
    the UTF-8 lines ``<year> <key> <digest>`` that ``input_entry_lines`` returns,
    de-duplicated and sorted ascending, joined with LF, with no trailing LF.

    Parameters
    ----------
    entries : iterable of tuple of (int, str, str)
        The objects read.

    Returns
    -------
    str
        The fingerprint.

    Raises
    ------
    ValueError
        If a year does not have four digits, a key is not a safe object key, or a
        digest is neither a lower-case SHA-256 nor ``"absent"``.
    """
    return hashlib.sha256("\n".join(input_entry_lines(entries)).encode("utf-8")).hexdigest()
