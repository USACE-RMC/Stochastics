"""Atomic file writes, SHA-256 digests, and canonical JSON shared by the forcing modules.

The shared ``write_atomically`` helper writes bytes to a unique
``<name>.<token>.partial`` beside the destination, flushes and syncs them to disk, and
renames the temporary file over the destination with ``replace_with_retry``. Readers see either the previous file
or the complete new one, never a partly written file. ``canonical_json_bytes`` is the single
definition of the canonical JSON of Section 0, "Scope, versioning, and encoding rules", of
the forcing contracts, which scan geometry fingerprints and scan identifiers hash.

``process_lock`` and ``replace_with_retry`` are those of ``stochastics._platform``, the
only module that branches on the operating system, and ``sha256_file`` is
``pynumerics.identity.file_sha256`` (the streamed file SHA-256), re-exported here for the modules
that import them from this one.

This module is private to ``stochastics``; its names may change without notice.
"""

from __future__ import annotations

import json
import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pynumerics.identity import file_sha256 as sha256_file

from stochastics._platform import IS_WINDOWS, process_lock, replace_with_retry

__all__ = [
    "PARTIAL_SUFFIX",
    "PROBE_SUFFIX",
    "canonical_json_bytes",
    "check_writable",
    "existing_ancestor",
    "is_sha256",
    "process_lock",
    "replace_with_retry",
    "reserved_partial",
    "same_path",
    "sha256_file",
    "write_atomically",
]

PARTIAL_SUFFIX = ".partial"
"""Suffix of the temporary file that an atomic write renames into place."""

PROBE_SUFFIX = ".probe"
"""Suffix of the probes that ``check_writable`` creates. With 8 random hexadecimal digits before it, a probe's name
has 14 characters, keeping the writable-directory check independent of longer output names."""

_HEX_DIGITS = frozenset("0123456789abcdef")
_PARTIAL_RESERVATION_ATTEMPTS = 16


def is_sha256(text: object) -> bool:
    """Return True for a 64-character lower-case hexadecimal string.

    Parameters
    ----------
    text : object
        The value to check; a value that is not a string gives False.

    Returns
    -------
    bool
        True when ``text`` is a string of exactly 64 characters from ``0-9`` and ``a-f``.
    """
    return isinstance(text, str) and len(text) == 64 and set(text) <= _HEX_DIGITS


@contextmanager
def reserved_partial(path: Path) -> Iterator[Path]:
    """Reserve a unique sibling partial for an external file writer.

    The filename is created exclusively in the destination directory with mode
    0666 masked by the process umask, like a normal output file. A bounded retry
    skips occupied random names without touching them. An exception while the
    caller writes or syncs removes only its partial. A completed partial survives
    this context so the caller can publish it with replace_with_retry; a failed
    final rename therefore retains the complete file for recovery.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(_PARTIAL_RESERVATION_ATTEMPTS):
        temporary = path.with_name(f"{path.name}.{secrets.token_hex(8)}{PARTIAL_SUFFIX}")
        try:
            descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except FileExistsError:
            continue
        try:
            os.close(descriptor)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        break
    else:
        raise FileExistsError(f"Could not reserve a unique partial for {path} after "
                              f"{_PARTIAL_RESERVATION_ATTEMPTS} occupied names.")
    try:
        yield temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_atomically(path: Path, data: bytes, *, budget_seconds: float = 0.75) -> None:
    """Write a file through a flushed ``.partial`` file and an atomic rename.

    The parent directories are created, the bytes are written to a unique ``<name>.<token>.partial`` in the
    destination's directory, flushed, and synced with ``os.fsync``, and the partial file is
    renamed over ``path`` with ``replace_with_retry`` and ``budget_seconds``. With the default
    a refused rename costs at most 0.75 seconds of waiting before its ``PermissionError``
    propagates; with 5 seconds, seven attempts across 3.15 seconds of waiting.

    Parameters
    ----------
    path : pathlib.Path
        The destination file.
    data : bytes
        The complete file content.
    budget_seconds : float, default 0.75
        Longest total waiting time between rename attempts, as ``replace_with_retry`` reads it.

    Raises
    ------
    OSError
        If a directory cannot be created, or the file cannot be written or renamed.
    ValueError
        If ``budget_seconds`` is negative or not finite.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{secrets.token_hex(8)}{PARTIAL_SUFFIX}")
    with open(temporary, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    replace_with_retry(temporary, path, budget_seconds=budget_seconds)


def existing_ancestor(path: Path) -> Path:
    """Return a path made absolute, or its nearest existing ancestor.

    Parameters
    ----------
    path : pathlib.Path
        The path.

    Returns
    -------
    pathlib.Path
        ``path.absolute()`` when it exists, otherwise its nearest existing ancestor, or the
        root of the path when nothing along it exists.
    """
    candidate = path.absolute()
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    return candidate


def same_path(first: str | os.PathLike[str], second: str | os.PathLike[str]) -> bool:
    """Return True when two paths name the same file, whether or not it exists yet.

    The paths are compared after ``os.path.abspath`` and ``os.path.normcase``, so on Windows
    two spellings that differ only in letter case or separators are the same file even when
    it does not exist, which ``pathlib.Path.resolve`` does not detect. Paths whose resolved
    forms are equal, such as a link and its target, are the same file too.

    Parameters
    ----------
    first : str or os.PathLike
        One path.
    second : str or os.PathLike
        The other path.

    Returns
    -------
    bool
        True when the paths name the same file.
    """
    if os.path.normcase(os.path.abspath(first)) == os.path.normcase(os.path.abspath(second)):
        return True
    return os.path.normcase(str(Path(first).resolve())) == os.path.normcase(str(Path(second).resolve()))


def _probe_file(target: Path, probe: Path, place: str) -> None:
    """Create and remove the empty file ``probe``, refusing ``target`` when it cannot be created in ``place``."""
    try:
        descriptor = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except OSError as error:
        raise OSError(f"{target} cannot be written: a new file cannot be created in {place} "
                      f"({error.strerror or error}).") from None
    try:
        os.close(descriptor)
    finally:
        probe.unlink()


def check_writable(target: Path, kind: str = "file") -> None:
    """Refuse a path whose directory cannot be created or does not accept a new file, or whose file is held.

    When the path's directory exists, an empty probe file is created in it, where an atomic
    writer creates its partial file. Otherwise the probe does what the writer does first: it
    creates a directory in the nearest existing directory of the path and an empty file inside
    that new directory. The probe file and directory are removed whether or not the check
    passes, and their names are 8 random hexadecimal digits and ``PROBE_SUFFIX``. An existing
    file at the path is then opened for writing and closed at once, without changing it, so a
    file that another program holds open against writing, as a spreadsheet program holds an
    open CSV file, is refused; on Windows an existing read-only file is refused too, because a
    rename cannot replace it. The check cannot foresee a program that opens the file later,
    or one that permits writing but not the rename that replaces the file.

    Parameters
    ----------
    target : pathlib.Path
        The file that a writer will create or replace.
    kind : str, default "file"
        What the file is, as the refusal names it, for example ``"blob"`` or ``"flag report"``.

    Raises
    ------
    OSError
        If the directory cannot be created or does not accept a new file, the existing file is
        read-only on Windows, or it cannot be opened for writing.
    """
    name = f"{secrets.token_hex(4)}{PROBE_SUFFIX}"
    if target.parent.is_dir():
        _probe_file(target, target.parent / name, str(target.parent))
    else:
        anchor = existing_ancestor(target.parent)
        directory = anchor / name
        try:
            os.mkdir(directory)
        except OSError as error:
            raise OSError(f"{target} cannot be written: a new directory cannot be created in {anchor} "
                          f"({error.strerror or error}).") from None
        try:
            _probe_file(target, directory / name, f"a new directory in {anchor}")
        finally:
            directory.rmdir()
    if not target.is_file():
        return
    if IS_WINDOWS and not os.access(target, os.W_OK):
        raise OSError(f"{target} is read-only, so a new {kind} cannot replace it.")
    try:
        descriptor = os.open(target, os.O_WRONLY)
    except OSError as error:
        raise OSError(f"{target} cannot be replaced: another program may hold it open ({error.strerror or error}). "
                      f"Close it before writing the {kind}.") from None
    os.close(descriptor)


def canonical_json_bytes(value: object) -> bytes:
    """Return the canonical JSON encoding of a value.

    The encoding is the UTF-8 encoding of
    ``json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)``:
    object keys sorted by Unicode code point, no whitespace between tokens, non-ASCII
    characters unescaped, integers as JSON integers, floats as the shortest decimal text that
    parses back to the same binary64 value, no NaN or infinity, and no trailing newline.

    Parameters
    ----------
    value : object
        A JSON-compatible value built from dicts with string keys, lists, tuples, strings,
        integers, finite floats, booleans, and None.

    Returns
    -------
    bytes
        The canonical JSON text in UTF-8.

    Raises
    ------
    ValueError
        If the value holds a NaN or an infinite float, a circular reference, or a string
        that UTF-8 cannot encode, such as a lone surrogate.
    TypeError
        If the value holds an object that JSON cannot represent, or a dict whose keys
        cannot be sorted.
    """
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return text.encode("utf-8")
