"""The frequency data plane's implementation identity (private): versions and digests of the computing code.

The record keys were defined for the reference and Numerics assemblies' versions and SHA-256
digests. The cache keys record this package's version and a digest of the ``stochastics.frequency``
files (in place of the reference assembly), so a record names the code that produced it: a
development version string does not change between commits, the digest does. The Numerics keys record
what they were defined for: the RMC.Numerics release and the SHA-256 of the ``Numerics.dll`` the
process loaded through ``pynumerics``.
"""
from __future__ import annotations

import hashlib
import importlib
from functools import lru_cache
from pathlib import Path

from pynumerics import NUMERICS_VERSION, numerics_identity

from stochastics._version import __version__

__all__ = ["implementation_provenance", "implementation_section", "source_digest"]

_SOURCE_SUFFIXES = (".py", ".json", ".geojson")
"""The file types a kernel package's digest covers: its modules and its bundled data."""


@lru_cache(maxsize=None)
def source_digest(package: str) -> str:
    """Return the SHA-256 of a package's source and data files.

    For each file with a ``.py``, ``.json`` or ``.geojson`` suffix under the package directory
    (``__pycache__`` excluded), in order of its POSIX path relative to that directory, the digest
    reads the UTF-8 relative path, a NUL byte, the file's bytes and a NUL byte. The repository
    stores those files with LF line ends on every platform, so the digest is the same on Windows
    and Linux for the same commit.

    Parameters
    ----------
    package : str
        The dotted package name, for example ``"stochastics.frequency"``.

    Returns
    -------
    str
        The lowercase hexadecimal digest.
    """
    root = Path(importlib.import_module(package).__file__).resolve().parent
    files = [path for path in root.rglob("*")
             if path.is_file() and path.suffix in _SOURCE_SUFFIXES
             and "__pycache__" not in path.relative_to(root).parts]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def implementation_provenance() -> dict[str, str]:
    """Return the identity a dictionary adapter attaches: ``package_version`` and ``package_sha256``.

    Returns
    -------
    dict
        The package version and the ``stochastics.frequency`` source digest.
    """
    return {"package_version": __version__, "package_sha256": source_digest("stochastics.frequency")}


def implementation_section() -> dict[str, str]:
    """Return the Atlas 14 record's ``engine`` section (contracts Section 19.2).

    Returns
    -------
    dict
        ``package_version`` and ``package_sha256`` (the package version and the
        ``stochastics.frequency`` source digest), ``numerics_version`` and ``numerics_sha256``
        (the RMC.Numerics release and the SHA-256 of the loaded ``Numerics.dll``).
    """
    identity = numerics_identity()
    return {**implementation_provenance(), "numerics_version": NUMERICS_VERSION, "numerics_sha256": identity.sha256}
