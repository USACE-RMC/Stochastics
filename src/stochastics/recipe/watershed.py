"""The optional watershed block of a recipe's configuration (contracts Section 30.14): which watershed the recipe is for.

``configuration.watershed`` records three things:

- ``name``: the watershed's name, with no path separator. The study composer writes the study's watershed file name.
- ``sha256``: the SHA-256 of the watershed geometry file's bytes, as the study read it (for a shapefile, the ``.shp``),
  the identity ``stochastics.gridded.scan_geometry.SourceFile`` gives a scan's watershed.
- ``crs``: the coordinate reference system the study read the file's coordinates in: ``EPSG:4326`` for GeoJSON
  (RFC 7946), ``EPSG:<srs_id>`` for a GeoPackage layer, and the file's declared CRS (an authority code, or WKT when it
  has none) for another vector format.

A reader can check that the recipe was drawn for the watershed it holds by hashing its own copy of the file. The hash
covers the file's bytes, so rewriting the file (another layer or metadata in a GeoPackage, for example) changes it. The block
is optional: a recipe without it reads as before, and the block changes no sampling decision. A malformed block is
refused when the manifest is built (``RecipeValidationError`` with code ``watershed``), so a recipe read from disk is
checked too.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.recipe._columns import TableError

__all__ = ["WATERSHED", "WATERSHED_KEYS", "WatershedRecord", "check_watershed_block", "watershed_crs",
           "watershed_record", "with_watershed"]

WATERSHED = "watershed"
"""The configuration key of the block."""

WATERSHED_KEYS = ("name", "sha256", "crs")
"""The block's keys, all required, no others."""

_SHA256 = re.compile(r"[0-9a-f]{64}")
_ARRAY_PREFIX = "watershed_"


def check_watershed_block(block: Any) -> None:
    """Refuse a malformed ``configuration.watershed`` block.

    Parameters
    ----------
    block : object
        The block as the configuration holds it.

    Raises
    ------
    stochastics.recipe.RecipeValidationError
        With code ``watershed``, unless the block is a mapping of exactly ``name`` (a non-empty string with no path
        separator), ``sha256`` (64 lower-case hexadecimal digits) and ``crs`` (a non-empty string).
    """
    if not isinstance(block, Mapping):
        raise TableError("watershed", f"configuration.watershed must be a mapping of {list(WATERSHED_KEYS)}; got "
                                      f"{type(block).__name__}.")
    if set(block) != set(WATERSHED_KEYS):
        raise TableError("watershed", f"configuration.watershed holds exactly {list(WATERSHED_KEYS)}; got "
                                      f"{sorted(block)}.")
    for key in ("name", "crs"):
        if not isinstance(block[key], str) or not block[key].strip():
            raise TableError("watershed", f"configuration.watershed.{key} must be a non-empty string; got "
                                          f"{block[key]!r}.")
    if "/" in block["name"] or "\\" in block["name"]:
        raise TableError("watershed", f"configuration.watershed.name is a name, not a path; got {block['name']!r}.")
    digest = block["sha256"]
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise TableError("watershed", "configuration.watershed.sha256 must be 64 lower-case hexadecimal digits; got "
                                      f"{digest!r}.")


@dataclass(frozen=True)
class WatershedRecord:
    """The watershed a recipe is for: the value of ``configuration.watershed``.

    Parameters
    ----------
    name : str
        The watershed's name, with no path separator.
    sha256 : str
        The SHA-256 of the watershed geometry file's bytes.
    crs : str
        The coordinate reference system the file's coordinates were read in.

    Raises
    ------
    stochastics.recipe.RecipeValidationError
        With code ``watershed`` for a malformed value.
    """

    name: str
    sha256: str
    crs: str

    def __post_init__(self) -> None:
        check_watershed_block(self.to_document())

    def to_document(self) -> dict[str, str]:
        """Return the block.

        Returns
        -------
        dict
            ``{"name", "sha256", "crs"}``.
        """
        return {"name": self.name, "sha256": self.sha256, "crs": self.crs}

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Return the record as the arrays the study geometry step writes into ``geometry.npz``.

        Returns
        -------
        dict of str to numpy.ndarray
            ``watershed_name``, ``watershed_sha256`` and ``watershed_crs``, each a string scalar.
        """
        return {f"{_ARRAY_PREFIX}{key}": np.array(value) for key, value in self.to_document().items()}

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, Any]) -> WatershedRecord | None:
        """Read the record from a ``geometry.npz``'s arrays, or None when it holds none.

        Parameters
        ----------
        arrays : Mapping
            The arrays by name (an open ``numpy.lib.npyio.NpzFile`` or a dict).

        Returns
        -------
        WatershedRecord or None
            The record, or None for a geometry written without one.

        Raises
        ------
        ValueError
            If the geometry holds some of the record's arrays but not all.
        """
        names = [f"{_ARRAY_PREFIX}{key}" for key in WATERSHED_KEYS]
        present = [name for name in names if name in arrays]
        if not present:
            return None
        missing = [name for name in names if name not in arrays]
        if missing:
            raise ValueError(f"The geometry holds {present} of the watershed record but lacks {missing}.")
        return cls(*(str(np.asarray(arrays[name]).item()) for name in names))

    @classmethod
    def of(cls, recipe: Any) -> WatershedRecord | None:
        """Return a recipe's watershed record, or None when its configuration has none.

        Parameters
        ----------
        recipe : stochastics.recipe.Recipe or stochastics.recipe.RecipeManifest
            The recipe, or its manifest.

        Returns
        -------
        WatershedRecord or None
            The record.
        """
        manifest = getattr(recipe, "manifest", recipe)
        block = manifest.configuration.get(WATERSHED)
        return None if block is None else cls(**dict(block))


def watershed_crs(path: str | Path) -> str:
    """Return the CRS the study's polygon readers read a watershed file's coordinates in.

    The rule is that of ``stochastics.study.sst_steps.geometry.read_polygon``: GeoJSON is longitude and latitude
    (``EPSG:4326``, RFC 7946; a legacy ``crs`` member is not read), a GeoPackage layer is ``EPSG:<srs_id>`` of its one
    feature layer, and another vector format is the CRS it declares, read with pyogrio.

    Parameters
    ----------
    path : str or pathlib.Path
        The watershed file.

    Returns
    -------
    str
        The CRS.

    Raises
    ------
    ValueError
        If a GeoPackage holds other than one feature layer, or another format declares no CRS.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".geojson", ".json"):
        return "EPSG:4326"
    if suffix == ".gpkg":
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
            rows = connection.execute("select table_name, srs_id from gpkg_geometry_columns").fetchall()
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one feature layer in {path.name}; got {[row[0] for row in rows]}.")
        return f"EPSG:{int(rows[0][1])}"
    from pyogrio import read_info

    crs = read_info(path).get("crs")
    if not crs:
        raise ValueError(f"{path.name} declares no coordinate reference system; give it a .prj or a CRS.")
    return str(crs)


def watershed_record(path: str | Path, *, name: str | None = None) -> WatershedRecord:
    """Return the record of a watershed geometry file: its name, the SHA-256 of its bytes and the CRS it is read in.

    Parameters
    ----------
    path : str or pathlib.Path
        A GeoJSON file, GeoPackage, shapefile or other vector file the study reads its watershed from.
    name : str, optional
        The watershed's name; by default the file's name.

    Returns
    -------
    WatershedRecord
        The record (``crs`` from ``watershed_crs``).

    Raises
    ------
    ValueError
        If the CRS cannot be determined (``watershed_crs``).
    """
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return WatershedRecord(path.name if name is None else name, digest, watershed_crs(path))


def with_watershed(recipe: Any, record: WatershedRecord) -> Any:
    """Return the recipe with ``configuration.watershed`` set to the record; its events are unchanged.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        The recipe.
    record : WatershedRecord
        The watershed it is for.

    Returns
    -------
    stochastics.recipe.Recipe
        The recipe, its manifest's configuration holding the block.
    """
    from stochastics.recipe.model import Recipe

    manifest = recipe.manifest
    configuration = {**dict(manifest.configuration), WATERSHED: record.to_document()}
    return Recipe(manifest=replace(manifest, configuration=configuration, chunks=(), members={}), chunks=recipe.chunks,
                  realizations=recipe.realizations, strata=recipe.strata, chains=recipe.chains, patterns=recipe.patterns,
                  units=recipe.units, slots=recipe.slots, secondary_patterns=recipe.secondary_patterns)
