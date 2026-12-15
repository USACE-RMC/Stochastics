"""Immutable forcing arrays bound to existing recipe and forcing-unit identities.

Version 1.0 stores one variable for one routed event (or one chain group) in a
ZIP of manifest.json, values.npy and time_bounds.npy. Content identity uses
canonical JSON and little-endian array streams, independently of ZIP/NPY
writers. File checksums separately detect damaged members. No sampling,
resampling, calendar conversion, missing-value filling or unit conversion occurs.
"""

from __future__ import annotations

import io
import json
import operator
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from stochastics.contracts import _document as _doc
from stochastics.contracts.patterns import _unit_rows, _unit_table
from stochastics.identity import CanonicalStream, canonical_json_bytes, sha256_hex
from stochastics.recipe import Recipe, RecipeChunk

__all__ = ["MaterializedForcing", "bind_forcing"]

_CONTRACT = "stochastics.forcing.materialized"
_VERSION = "1.0"
_MEMBERS = {"manifest.json", "values.npy", "time_bounds.npy"}
_UNITS = {"precipitation": {"mm", "in", "mm h-1"}, "flow": {"m3/s", "ft3/s", "cfs"},
          "temperature": {"K", "degC", "degF"}, "pet": {"mm/day", "in/day"}}
_MAX_TICKS = 3155378975999999999


def _array_hash(name, array):
    """Hash typed C-order bytes with the package's canonical stream primitives."""
    stream = CanonicalStream()
    stream.text(_CONTRACT + ".array.v1")
    stream.text(name)
    stream.text(array.dtype.str)
    stream.int32(array.ndim)
    for size in array.shape:
        stream.int64(size)
    stream.raw(array.tobytes(order="C"))
    return stream.hexdigest()


def _owned(array, dtype):
    """Use immutable bytes as backing storage, preventing write-flag reactivation."""
    data = np.asarray(array, dtype=dtype, order="C")
    return np.frombuffer(data.tobytes(), dtype=dtype).reshape(data.shape)


def _publish_new(temporary, path):
    """Atomically publish a completed sibling file without replacing any winner."""
    os.link(temporary, path)


def _load_array(payload, name, max_bytes):
    """Validate NPY shape/byte budget before NumPy can allocate from its header."""
    buffer = io.BytesIO(payload)
    version = np.lib.format.read_magic(buffer)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(buffer)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(buffer)
    else:
        raise ValueError("unsupported NPY header version.")
    expected = "<f8" if name == "values" else "<i8"
    size = int(np.prod(shape, dtype=object)) * dtype.itemsize
    if dtype.str != expected or size > max_bytes or size != len(payload) - buffer.tell():
        raise ValueError("NPY dtype/shape/byte budget differs from payload.")
    return np.load(io.BytesIO(payload), allow_pickle=False)


def _row(recipe, event_index):
    """Locate a routed row without concatenating the whole recipe."""
    if not isinstance(recipe, Recipe) or not recipe.materialized:
        raise TypeError("recipe must be a materialized Recipe.")
    if isinstance(event_index, (bool, np.bool_)):
        raise TypeError("event_index must be an integer.")
    index = operator.index(event_index)
    for chunk in recipe.chunks:
        pos = np.searchsorted(chunk["event_index"], index)
        if pos < chunk.rows and chunk["event_index"][pos] == index:
            if chunk["status"][pos] != 0:
                raise ValueError("event_index must identify a routed event.")
            return chunk, int(pos)
    raise ValueError("event_index is outside the recipe.")


def _binding(recipe, event_index):
    """Keep the existing manifest, row and table content hashes unchanged."""
    chunk, pos = _row(recipe, event_index)
    if recipe.slots.rows:
        raise ValueError("unsupported slots: materialized forcing does not apply model-held randomness.")
    members = {name: getattr(recipe, name).content_sha256 for name in
               ("realizations", "strata", "chains", "patterns", "units", "slots")}
    members.update({"secondary_patterns/" + token: table.content_sha256
                    for token, table in recipe.secondary_patterns.items()})
    group_hash = None
    if recipe.manifest.design in {"chain-continuous", "chain-inflow-events"}:
        chain_column = "chain__" + recipe.manifest.configuration["role"]
        rows = []
        for part in recipe.chunks:
            selected = ((part["realization_id"] == chunk["realization_id"][pos])
                        & (part[chain_column] == chunk[chain_column][pos]))
            if np.any(selected):
                rows.append(part.take(selected))
        group_hash = RecipeChunk.concatenate(rows).content_sha256
    return {"recipe_fingerprint": recipe.fingerprint,
            "recipe_member_sha256": members, "recipe_group_content_sha256": group_hash,
            "event_index": int(event_index), "event_content_sha256": chunk.take(slice(pos, pos + 1)).content_sha256,
            "event_start": int(chunk["event_start"][pos]),
            "recipe_unit_table_fingerprint": recipe.units.content_sha256,
            "grid": recipe.manifest.grid.to_document()}


def _unit_metadata(units):
    """Encode a field's forcing units without losing nullable areas or WKB."""
    rows = _unit_rows(units)
    # Canonical JSON encodes NaN as a string; use explicit null for absent areas.
    for row in rows:
        for key in ("area", "area_fraction"):
            if np.isnan(row[key]):
                row[key] = None
    return {"unit_table_fingerprint": units.content_sha256, "forcing_units": rows}


def bind_forcing(recipe, event_index, values, time_bounds, *, variable, units, unit_ids,
                 source_fingerprints, coordinates=None, crs=None, timezone="unspecified", provenance=None,
                 forcing_units=None):
    """Bind an already computed variable to a routed recipe event without transformation.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        The original decided recipe; model-held slots are unsupported.
    event_index : int
        The routed event ordinal (first event of a gathered chain group).
    values : numpy.ndarray
        Finite float64 values, (unit, time), or (time, latitude, longitude).
    time_bounds : numpy.ndarray
        Int64 .NET ticks, (time, 2), ordered nonoverlapping positive intervals.
    variable : str
        Precipitation, flow, temperature or pet (lower-case identifiers).
    units : str
        Explicit supported physical unit, without implicit conversion.
    unit_ids : sequence of str
        The covered units in recipe table order.
    source_fingerprints : dict
        Named original content hashes; at least one is required.
    coordinates : dict, optional
        Latitude and longitude axes for a geographic grid; otherwise omitted.
    crs : str, optional
        EPSG:4326 for geographic grids. Unit geometry/CRS stays in forcing_units.
    timezone : str, default 'unspecified'
        UTC only when the caller knows the source clock is UTC.
    provenance : dict, optional
        JSON source and application descriptions, included in content identity.
    forcing_units : stochastics.recipe.ForcingUnitTable, optional
        Field holder's explicit unit table; defaults to recipe.units. Its identity
        is distinct from the recipe's embedded table, e.g. for secondary sources.

    Returns
    -------
    MaterializedForcing
        An immutable snapshot, independent of caller buffers.

    Raises
    ------
    ValueError
        For unsupported slots, identity, units, coordinates or missing data.
    """
    metadata = {"contract": _CONTRACT, "version": _VERSION, **_binding(recipe, event_index),
                **_unit_metadata(recipe.units if forcing_units is None else forcing_units),
                "variable": variable, "units": units, "unit_ids": list(unit_ids),
                "source_fingerprints": dict(source_fingerprints), "calendar": "proleptic_gregorian",
                "timezone": timezone, "time_encoding": "dotnet_ticks", "support": "interval",
                "layout": "geographic-grid" if coordinates is not None else "unit-time",
                "coordinates": coordinates, "crs": crs, "provenance": provenance or {}}
    return MaterializedForcing(metadata, values, time_bounds)


class MaterializedForcing:
    """A checked immutable forcing snapshot with writer-independent content identity.

    Parameters
    ----------
    metadata : dict
        Complete version 1.0 decision metadata, normally made by bind_forcing.
    values : numpy.ndarray
        Finite float64 payload in the metadata's declared axis order.
    time_bounds : numpy.ndarray
        Int64 interval bounds in .NET ticks, shape (time, 2).

    Raises
    ------
    ValueError
        If metadata, shape, coordinates, units, time or identities are invalid.
    TypeError
        If arrays have a different physical dtype.
    """

    __slots__ = ("_metadata_bytes", "_values", "_time_bounds")

    def __init__(self, metadata, values, time_bounds):
        document = _doc.json_value(metadata, "metadata")
        if document.get("contract") != _CONTRACT or document.get("version") != _VERSION:
            raise ValueError("unsupported materialized contract or version (requires 1.0).")
        required = ("recipe_fingerprint", "event_content_sha256", "unit_table_fingerprint", "recipe_unit_table_fingerprint",
                    "forcing_units", "grid", "event_index", "event_start", "variable", "units",
                    "unit_ids", "source_fingerprints", "calendar", "timezone", "time_encoding",
                    "support", "layout", "coordinates", "crs", "provenance",
                    "recipe_member_sha256", "recipe_group_content_sha256")
        _doc.require(document, *required)
        if set(document) != set(required) | {"contract", "version"}:
            raise ValueError("unsupported materialized metadata fields.")
        for key in ("recipe_fingerprint", "event_content_sha256", "unit_table_fingerprint", "recipe_unit_table_fingerprint"):
            _doc.check_sha256(document[key], key)
        members = document["recipe_member_sha256"]
        if (not isinstance(members, dict) or not {"realizations", "strata", "chains", "patterns", "units", "slots"} <= set(members)
                or any(key not in {"realizations", "strata", "chains", "patterns", "units", "slots"}
                       and not key.startswith("secondary_patterns/") for key in members)):
            raise ValueError("recipe_member_sha256 must bind the original side tables.")
        for key, value in members.items():
            _doc.check_sha256(value, key)
        if document["recipe_group_content_sha256"] is not None:
            _doc.check_sha256(document["recipe_group_content_sha256"], "recipe_group_content_sha256")
        if not isinstance(document["source_fingerprints"], dict) or not document["source_fingerprints"]:
            raise ValueError("source_fingerprints must name original content hashes.")
        for key, value in document["source_fingerprints"].items():
            if not key:
                raise ValueError("source_fingerprints names must not be empty.")
            _doc.check_sha256(value, key)
        for key in ("event_index", "event_start"):
            if type(document[key]) is not int or document[key] < 0:
                raise ValueError(f"{key} must be a nonnegative integer.")
        from stochastics.recipe import GridDeclaration
        GridDeclaration.from_document(document["grid"])
        rows = _doc.json_value(document["forcing_units"], "forcing_units")
        for row in rows:
            for key in ("area", "area_fraction"):
                if row.get(key) is None:
                    row[key] = float("nan")
        table = _unit_table(rows)
        if table.content_sha256 != document["unit_table_fingerprint"]:
            raise ValueError("forcing-unit table content hash differs.")
        ids = document["unit_ids"]
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError("unit_ids must be nonempty and unique.")
        if [x for x in table["unit_id"] if x in ids] != ids:
            raise ValueError("unit_ids must select forcing units in declared order.")
        if document["units"] not in _UNITS.get(document["variable"], set()):
            raise ValueError("unsupported variable or units.")
        if (document["calendar"] != "proleptic_gregorian" or document["time_encoding"] != "dotnet_ticks"
                or document["support"] != "interval" or document["timezone"] not in {"UTC", "unspecified"}):
            raise ValueError("unsupported calendar, time support or timezone.")
        values, bounds = np.asarray(values), np.asarray(time_bounds)
        if values.dtype.kind != "f" or values.dtype.itemsize != 8:
            raise TypeError("values must be float64.")
        if bounds.dtype.kind != "i" or bounds.dtype.itemsize != 8:
            raise TypeError("time_bounds must be int64.")
        if bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds):
            raise ValueError("time_bounds must have shape (time, 2), with at least one interval.")
        if (np.any(bounds < 0) or np.any(bounds > _MAX_TICKS) or np.any(bounds[:, 1] <= bounds[:, 0])
                or np.any(bounds[1:, 0] < bounds[:-1, 1])):
            raise ValueError("time_bounds must be ordered nonoverlapping positive intervals.")
        if not np.all(np.isfinite(values)):
            raise ValueError("missing or nonfinite values are unsupported.")
        if document["variable"] in {"precipitation", "pet"} and np.any(values < 0):
            raise ValueError("precipitation and pet values must be nonnegative.")
        if document["layout"] == "unit-time":
            if values.shape != (len(ids), len(bounds)) or document["coordinates"] is not None or document["crs"] is not None:
                raise ValueError("unit-time values must follow unit_ids and time_bounds; geometry/CRS lives in units.")
        elif document["layout"] == "geographic-grid":
            axes = document["coordinates"]
            if not isinstance(axes, dict) or set(axes) != {"latitude", "longitude"} or document["crs"] != "EPSG:4326":
                raise ValueError("geographic-grid requires latitude/longitude and EPSG:4326.")
            for key, limit in (("latitude", 90), ("longitude", 180)):
                axis = np.asarray(axes[key], dtype=float)
                if (axis.ndim != 1 or not axis.size or not np.all(np.isfinite(axis)) or np.any(abs(axis) > limit)
                        or (axis.size > 1 and not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0)))):
                    raise ValueError(f"{key} coordinates must be finite, in range and strictly ordered.")
            if values.shape != (len(bounds), len(axes["latitude"]), len(axes["longitude"])):
                raise ValueError("geographic-grid shape differs from coordinate/time order.")
        else:
            raise ValueError("unsupported layout.")
        self._metadata_bytes = canonical_json_bytes(document)
        self._values = _owned(values, "<f8")
        self._time_bounds = _owned(bounds, "<i8")

    @property
    def metadata(self):
        """Return an independent copy of the decision metadata."""
        return json.loads(self._metadata_bytes)

    @property
    def values(self):
        """The immutable float64 values in declared axis order."""
        return self._values

    @property
    def time_bounds(self):
        """The immutable int64 interval bounds in .NET ticks."""
        return self._time_bounds

    @property
    def fingerprint(self):
        """The canonical metadata and array content SHA-256, independent of writers."""
        return sha256_hex(canonical_json_bytes({"metadata": self.metadata,
            "arrays": {name: _array_hash(name, array) for name, array in self._arrays().items()}}))

    def _arrays(self):
        """Return the two payloads in the fixed writer order."""
        return {"values": self.values, "time_bounds": self.time_bounds}

    def validate_recipe(self, recipe):
        """Refuse a recipe whose event, grid or forcing-unit identity differs.

        Parameters
        ----------
        recipe : stochastics.recipe.Recipe
            The original recipe to check against this artifact.

        Raises
        ------
        ValueError
            If any bound recipe decision differs.
        """
        expected = _binding(recipe, self.metadata["event_index"])
        if any(self.metadata[key] != value for key, value in expected.items()):
            raise ValueError("materialized forcing is bound to a different recipe/event/unit identity.")

    def write(self, path):
        """Write a new deterministic archive without replacing an existing artifact.

        Parameters
        ----------
        path : str or pathlib.Path
            A new destination file.

        Returns
        -------
        pathlib.Path
            The written path.

        Raises
        ------
        FileExistsError
            If the destination already exists.
        """
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        payloads, records = {}, {}
        for name, array in self._arrays().items():
            buffer = io.BytesIO()
            np.save(buffer, array, allow_pickle=False)
            payloads[name + ".npy"] = buffer.getvalue()
            records[name] = {"dtype": array.dtype.str, "shape": list(array.shape),
                             "sha256": sha256_hex(buffer.getvalue()), "content_sha256": _array_hash(name, array)}
        payloads["manifest.json"] = canonical_json_bytes({**self.metadata, "arrays": records,
                                                          "fingerprint": self.fingerprint})
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, data in payloads.items():
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.create_system, info.external_attr = 3, 0o644 << 16
                archive.writestr(info, data)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(buffer.getvalue())
                output.flush()
                os.fsync(output.fileno())
            _publish_new(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return path

    @classmethod
    def read(cls, path, *, recipe=None, max_bytes=268435456):
        """Read, bound memory and verify every member and canonical identity.

        Parameters
        ----------
        path : str or pathlib.Path
            A version 1.0 archive.
        recipe : stochastics.recipe.Recipe, optional
            Also validate the original recipe/event/unit binding.
        max_bytes : int, default 268435456
            Maximum total uncompressed archive bytes; checked before extraction.

        Returns
        -------
        MaterializedForcing
            The validated immutable artifact.

        Raises
        ------
        ValueError
            For missing/altered/extra members, unsupported versions or budget excess.
        """
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if set(names) != _MEMBERS or len(names) != len(_MEMBERS):
                raise ValueError("materialized archive member set differs (missing/extra/duplicate).")
            if sum(x.file_size for x in archive.infolist()) > max_bytes:
                raise ValueError("materialized archive exceeds memory budget.")
            document = json.loads(archive.read("manifest.json"))
            if document.get("version") != _VERSION or document.get("contract") != _CONTRACT:
                raise ValueError("unsupported materialized contract or version.")
            records, fingerprint = document.pop("arrays"), document.pop("fingerprint")
            if set(records) != {"values", "time_bounds"}:
                raise ValueError("array member declarations differ.")
            arrays = {}
            for name, record in records.items():
                payload = archive.read(name + ".npy")
                if sha256_hex(payload) != record["sha256"]:
                    raise ValueError(f"{name} byte SHA-256 differs.")
                array = _load_array(payload, name, max_bytes)
                if (array.dtype.str != record["dtype"] or list(array.shape) != record["shape"]
                        or _array_hash(name, array) != record["content_sha256"]):
                    raise ValueError(f"{name} shape/dtype/content hash differs.")
                arrays[name] = array
        result = cls(document, arrays["values"], arrays["time_bounds"])
        if result.fingerprint != fingerprint:
            raise ValueError("materialized manifest content fingerprint differs.")
        if recipe is not None:
            result.validate_recipe(recipe)
        return result
