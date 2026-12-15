"""The standalone prepared storm patterns (contract ``stochastics.patterns`` 1.0).

A patterns archive holds the prepared storm grids a summary is computed from and a forcing is materialized
from: every pattern's incremental depth in every forcing unit at every step of the declared event window, with the
grid, the units, the summary rows and the source series the grids were prepared from. It extends the layout of
the storm pattern templates (contracts Section 24): one uncompressed ZIP archive of NumPy ``.npy`` members
(``manifest``, ``values``, ``offsets``, and ``prepared`` of shape (patterns, units, window steps)), each dated
1980-01-01, so identical content writes identical bytes.

The archive is checked through ``stochastics.patterns.PreparedStormPatterns``: the reader rebuilds the prepared
patterns from ``prepared.npy`` and the recorded units and grid, and refuses the archive unless their summary
reproduces every recorded ``stochastics.pattern.v1`` content hash, peak value and peak start bit for bit. The
source series are either the prepared grids themselves (``source.kind`` ``prepared``) or the raw Section 24
templates they were prepared from (``source.kind`` ``templates``); this version records the templates beside the
grids and does not re-derive the grids from them.
"""

from __future__ import annotations

import io
import os
import zipfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.gridded._files import write_atomically
from stochastics.contracts import _document as _doc
from stochastics.contracts.forcing_units import ForcingUnitsDocument
from stochastics.contracts.pattern_summary import PatternSummaryDocument
from stochastics.identity import CanonicalStream, canonical_json_bytes, sha256_hex
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration, PatternSummaryTable, RecipeValidationError
from stochastics.transposition.templates import PatternTemplate, PatternTemplates

__all__ = [
    "ARRAY_STREAM_CONTEXT",
    "PATTERNS_CONTRACT",
    "PATTERNS_MEMBERS",
    "PATTERNS_VERSION",
    "PatternsArchive",
    "array_content_sha256",
]

PATTERNS_CONTRACT = "stochastics.patterns"
"""The contract identifier of the standalone prepared-patterns archive."""

PATTERNS_VERSION = _doc.CONTRACT_VERSION
"""The version written; readers accept major version 1 and ignore unknown manifest fields."""

PATTERNS_MEMBERS = ("manifest", "values", "offsets", "prepared")
"""The archive members, in stored order; each is stored as ``<name>.npy``."""

ARRAY_STREAM_CONTEXT = "stochastics.patterns.array.v1"
"""The context string opening an array member's canonical content stream."""

_ARRAYS = PATTERNS_MEMBERS[1:]
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_ZIP_CREATE_SYSTEM = 3
_ZIP_EXTERNAL_ATTR = 0o644 << 16
_STAMP = "%Y-%m-%dT%H:%M:%S"
_DTYPES = {"values": "<f8", "offsets": "<i8", "prepared": "<f8"}


def array_content_sha256(member: str, array: np.ndarray) -> str:
    """Return the canonical content SHA-256 of an array member, independent of the ``.npy`` and ZIP writers.

    The stream is ``String`` ``stochastics.patterns.array.v1``, ``String`` the member name, ``String`` the
    little-endian dtype (``<f8`` or ``<i8``), int32 the number of dimensions, int64 each dimension, then the
    elements' little-endian bytes in C order. ``String`` is an int32 UTF-8 byte length followed by the bytes.

    Parameters
    ----------
    member : str
        The member name (``values``, ``offsets`` or ``prepared``).
    array : numpy.ndarray
        The array; it is converted to the member's dtype first.

    Returns
    -------
    str
        The lower-hex SHA-256.

    Raises
    ------
    KeyError
        If ``member`` is not an array member.
    """
    data = np.ascontiguousarray(array, dtype=_DTYPES[member])
    stream = CanonicalStream()
    stream.text(ARRAY_STREAM_CONTEXT)
    stream.text(member)
    stream.text(_DTYPES[member])
    stream.int32(data.ndim)
    for size in data.shape:
        stream.int64(int(size))
    stream.raw(data.tobytes(order="C"))
    return stream.hexdigest()


def _npy_bytes(array: np.ndarray) -> bytes:
    """Return the ``.npy`` serialization of an array (format 1.0, C order, no pickles)."""
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.ascontiguousarray(array), version=(1, 0), allow_pickle=False)
    return buffer.getvalue()


def _load_npy(payload: bytes, name: str) -> np.ndarray:
    """Read one ``.npy`` member without allowing pickled objects."""
    try:
        return np.lib.format.read_array(io.BytesIO(payload), allow_pickle=False)
    except (ValueError, OSError) as error:
        raise RecipeValidationError("archive", f"The {name} member is not a readable .npy array: {error}") from error


def _unit_rows(units: ForcingUnitTable) -> list[dict[str, Any]]:
    """Return the forcing units as JSON rows (the geometry as lower-case hexadecimal WKB)."""
    c = units.columns
    rows = []
    for i in range(units.rows):
        geometry = c["geometry"][i]
        rows.append({"unit_id": c["unit_id"][i], "name": c["name"][i], "kind": c["kind"][i],
                     "area": float(c["area"][i]), "area_fraction": float(c["area_fraction"][i]),
                     "geometry": None if geometry is None else geometry.hex(), "crs": c["crs"][i],
                     "declared_order": int(c["declared_order"][i])})
    return rows


def _unit_table(rows: Any) -> ForcingUnitTable:
    """Rebuild the forcing-unit table from its JSON rows."""
    if not isinstance(rows, list) or not rows or not all(isinstance(row, Mapping) for row in rows):
        _doc.fail("manifest", "units must be a non-empty list of JSON objects.")
    names = ("unit_id", "name", "kind", "area", "area_fraction", "geometry", "crs", "declared_order")
    for row in rows:
        _doc.require(row, *names)
    try:
        geometry = [None if row["geometry"] is None else bytes.fromhex(row["geometry"]) for row in rows]
    except (TypeError, ValueError) as error:
        raise RecipeValidationError("manifest", f"A unit geometry is not hexadecimal WKB: {error}") from error
    columns: dict[str, Any] = {name: [row[name] for row in rows] for name in names}
    columns["geometry"] = geometry
    columns["area"] = np.array(columns["area"], dtype=np.float64)
    columns["area_fraction"] = np.array(columns["area_fraction"], dtype=np.float64)
    return ForcingUnitTable(columns)


def _summary_rows(summary: PatternSummaryTable) -> list[dict[str, Any]]:
    """Return the pattern summary as JSON rows."""
    c = summary.columns
    return [{"pattern_id": int(c["pattern_id"][i]), "pattern_key": c["pattern_key"][i], "kind": c["kind"][i],
             "weight": float(c["weight"][i]), "eligible_months": [bool(m) for m in c["eligible_months"][i]],
             "peak_value": float(c["peak_value"][i]), "peak_start_step": int(c["peak_start_step"][i]),
             "value_unit": c["value_unit"][i], "content_hash": c["content_hash"][i]} for i in range(summary.rows)]


def _summary_table(rows: Any) -> PatternSummaryTable:
    """Rebuild the pattern summary from its JSON rows."""
    if not isinstance(rows, list) or not rows or not all(isinstance(row, Mapping) for row in rows):
        _doc.fail("manifest", "patterns must be a non-empty list of JSON objects.")
    names = ("pattern_id", "pattern_key", "kind", "weight", "eligible_months", "peak_value", "peak_start_step",
             "value_unit", "content_hash")
    for row in rows:
        _doc.require(row, *names)
    columns: dict[str, Any] = {name: [row[name] for row in rows] for name in names}
    for name in ("weight", "peak_value"):
        columns[name] = np.array(columns[name], dtype=np.float64)
    columns["eligible_months"] = np.array(columns["eligible_months"], dtype=bool)
    return PatternSummaryTable(columns)


def _prepared_source(prepared: PreparedStormPatterns) -> dict[str, np.ndarray]:
    """Return the source arrays of grids recorded as their own source: one window per pattern, unit rows."""
    patterns, units, steps = prepared.values.shape
    values = np.ascontiguousarray(prepared.values.transpose(1, 0, 2).reshape(units, patterns * steps))
    offsets = np.arange(patterns + 1, dtype=np.int64) * steps
    return {"values": values, "offsets": offsets}


def _check_templates(prepared: PreparedStormPatterns, templates: PatternTemplates) -> None:
    """Refuse source templates that do not describe the prepared patterns entry for entry."""
    summary, units = prepared.summary, prepared.units
    if templates.depth_units != prepared.grid.depth_unit:
        _doc.fail("source", f"The source templates are in {templates.depth_units!r}; the grid's depth unit is "
                            f"{prepared.grid.depth_unit!r}.")
    if list(templates.sub_basin_names) != units["name"].tolist():
        _doc.fail("source", "The source templates' sub-basins are not the units' names in declared order.")
    if len(templates.templates) != summary.rows:
        _doc.fail("source", f"There are {len(templates.templates)} source templates for {summary.rows} patterns.")
    for index, template in enumerate(templates.templates):
        if (template.name != summary["pattern_key"][index] or template.weight != summary["weight"][index]
                or list(template.eligible_months) != summary["eligible_months"][index].tolist()):
            _doc.fail("source", f"Source template {index} does not carry pattern {index}'s key, weight and months.")


def _source_document(templates: PatternTemplates | None) -> dict[str, Any]:
    """Return the manifest's ``source`` object."""
    if templates is None:
        return {"kind": "prepared"}
    manifest = templates.to_manifest()
    return {"kind": "templates", "depth_units": manifest["depth_units"], "scaling_mode": manifest["scaling_mode"],
            "sub_basins": manifest["sub_basins"],
            "templates": [{key: record[key] for key in ("name", "start", "step_hours", "interval", "steps", "offset")}
                          for record in manifest["templates"]],
            "provenance": manifest["provenance"]}


def _templates(source: Mapping[str, Any], summary: PatternSummaryTable, values: np.ndarray,
               offsets: np.ndarray) -> PatternTemplates:
    """Rebuild the Section 24 templates a ``templates`` source records."""
    _doc.require(source, "depth_units", "scaling_mode", "sub_basins", "templates", "provenance")
    sub_basins, records = source["sub_basins"], source["templates"]
    if not isinstance(sub_basins, list) or not isinstance(records, list) or len(records) != summary.rows:
        _doc.fail("source", "The source must list its sub-basins and one template per pattern.")
    if (values.ndim != 2 or values.shape[0] != len(sub_basins) or offsets.shape != (len(records) + 1,)
            or offsets[0] != 0 or offsets[-1] != values.shape[1] or np.any(np.diff(offsets) <= 0)):
        _doc.fail("source", "The values and offsets do not describe the recorded source templates.")
    try:
        names = [s["name"] for s in sub_basins]
        entries = []
        for i, record in enumerate(records):
            if record["offset"] != int(offsets[i]) or record["steps"] != int(offsets[i + 1] - offsets[i]):
                _doc.fail("source", f"The offsets of source template {i} disagree with the manifest.")
            series = {name: values[s, offsets[i]:offsets[i + 1]] for s, name in enumerate(names)}
            entries.append(PatternTemplate(record["name"], datetime.strptime(record["start"], _STAMP),
                                           record["step_hours"], series, float(summary["weight"][i]),
                                           tuple(bool(m) for m in summary["eligible_months"][i])))
            if entries[-1].interval != record["interval"]:
                _doc.fail("source", f"Source template {i}'s interval does not match its step.")
        areas = [s["area_m2"] for s in sub_basins]
        return PatternTemplates(tuple(entries), tuple(names), source["depth_units"], source["scaling_mode"],
                                None if any(a is None for a in areas) else dict(zip(names, areas, strict=True)),
                                source["provenance"])
    except RecipeValidationError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise RecipeValidationError("source", f"The source templates are malformed: {error}") from error


class PatternsArchive:
    """Prepared storm patterns with their summary, units, grid and source series, as one archive.

    Parameters
    ----------
    prepared : stochastics.patterns.PreparedStormPatterns
        The prepared grids, their grid, their units and their summary.
    producer : collections.abc.Mapping
        A JSON object naming the producer in ``name``, the only producer field the fingerprint covers.
    sources : stochastics.transposition.templates.PatternTemplates, optional
        The raw templates the grids were prepared from, one per pattern in pattern order, carrying each
        pattern's key, weight and eligible months, over the units' names in declared order, in the grid's depth
        unit. Without it the grids are recorded as their own source.

    Raises
    ------
    TypeError
        If ``prepared`` or ``sources`` has the wrong type.
    RecipeValidationError
        If the sources do not describe the patterns (code ``source``) or the producer is malformed (code
        ``manifest``).

    Examples
    --------
    >>> from stochastics.patterns import PreparedStormPatterns
    >>> from stochastics.recipe import ForcingUnitTable, GridDeclaration
    >>> grid = GridDeclaration(1.0, 4, 2.0)
    >>> units = ForcingUnitTable({"unit_id": ["a"], "name": ["A"], "kind": ["subbasin"], "area": [2.0],
    ...                           "area_fraction": [1.0], "geometry": [None], "crs": [None],
    ...                           "declared_order": [0]})
    >>> prepared = PreparedStormPatterns(grid, units, [[[0.0, 1.0, 2.0, 0.0]]], pattern_keys=["storm"],
    ...                                  weights=[1.0], eligible_months=[[True] * 12])
    >>> archive = PatternsArchive(prepared, {"name": "example"})
    >>> archive.summary_document().pattern_table_sha256 == prepared.summary.content_sha256
    True
    """

    def __init__(self, prepared: PreparedStormPatterns, producer: Mapping[str, Any], *,
                 sources: PatternTemplates | None = None) -> None:
        if not isinstance(prepared, PreparedStormPatterns):
            raise TypeError("prepared must be a PreparedStormPatterns.")
        if sources is not None and not isinstance(sources, PatternTemplates):
            raise TypeError("sources must be PatternTemplates or None.")
        if sources is not None:
            _check_templates(prepared, sources)
        self._prepared = prepared
        self._sources = sources
        self._producer = _doc.producer_document(producer)
        arrays = _prepared_source(prepared) if sources is None else sources.arrays()
        arrays["prepared"] = np.asarray(prepared.values)
        for array in arrays.values():
            array.setflags(write=False)
        self._arrays = arrays

    @property
    def prepared(self) -> PreparedStormPatterns:
        """The prepared patterns."""
        return self._prepared

    @property
    def sources(self) -> PatternTemplates | None:
        """The source templates, or None when the grids are recorded as their own source."""
        return self._sources

    @property
    def producer(self) -> Mapping[str, Any]:
        """The producer object."""
        return dict(self._producer)

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        """The read-only array members: ``values``, ``offsets`` and ``prepared``."""
        return dict(self._arrays)

    def _decision_document(self) -> dict[str, Any]:
        """Return the manifest fields the document fingerprint covers."""
        prepared = self._prepared
        return {
            "contract": PATTERNS_CONTRACT, "version": PATTERNS_VERSION, "producer": dict(self._producer),
            "grid": prepared.grid.to_document(), "units": _unit_rows(prepared.units),
            "unit_table_fingerprint": prepared.units.content_sha256, "patterns": _summary_rows(prepared.summary),
            "pattern_table_sha256": prepared.summary.content_sha256, "source": _source_document(self._sources),
            "arrays": {name: {"dtype": _DTYPES[name], "shape": list(self._arrays[name].shape),
                              "content_sha256": array_content_sha256(name, self._arrays[name])} for name in _ARRAYS},
        }

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of the canonical JSON of the manifest's decision fields (``document_fingerprint``).

        The producer enters reduced to its ``name``; its other fields are provenance.
        """
        return _doc.fingerprint(self._decision_document())

    def to_bytes(self) -> bytes:
        """Return the archive's bytes.

        Returns
        -------
        bytes
            The uncompressed ZIP archive; identical content gives identical bytes.
        """
        payloads = {name: _npy_bytes(self._arrays[name]) for name in _ARRAYS}
        manifest = self._decision_document()
        manifest["members"] = {name: {"file": f"{name}.npy", "sha256": sha256_hex(payloads[name])}
                               for name in _ARRAYS}
        manifest["document_fingerprint"] = _doc.fingerprint(self._decision_document())
        members = {"manifest": _npy_bytes(np.frombuffer(canonical_json_bytes(manifest), dtype=np.uint8)),
                   **payloads}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            for name in PATTERNS_MEMBERS:
                info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE_TIME)
                info.create_system = _ZIP_CREATE_SYSTEM
                info.external_attr = _ZIP_EXTERNAL_ATTR
                with archive.open(info, "w", force_zip64=True) as member:
                    member.write(members[name])
        return buffer.getvalue()

    def write(self, path: str | os.PathLike[str]) -> Path:
        """Write the archive atomically.

        Parameters
        ----------
        path : str or os.PathLike
            The file to write (replaced if present).

        Returns
        -------
        pathlib.Path
            The written file.
        """
        destination = Path(path)
        write_atomically(destination, self.to_bytes())
        return destination

    @classmethod
    def read(cls, path: str | os.PathLike[str], *, units: ForcingUnitsDocument | None = None,
             summary: PatternSummaryDocument | None = None) -> PatternsArchive:
        """Read and check an archive, recomputing its summary from the prepared grids.

        Parameters
        ----------
        path : str or os.PathLike
            A file ``write`` produced.
        units : ForcingUnitsDocument, optional
            The forcing units the patterns must be prepared over, on the same grid.
        summary : PatternSummaryDocument, optional
            A standalone summary that must equal the archive's.

        Returns
        -------
        PatternsArchive
            The archive.

        Raises
        ------
        RecipeValidationError
            If the file is not a readable archive of exactly the four members (``archive``), the manifest is
            malformed (``manifest``), of another contract or major version (``contract``), a member does not
            match its recorded digest, dtype or shape (``member-digest``, ``member-shape``), the recorded units or
            summary do not match their fingerprints (``unit-table``, ``pattern-table``), a pattern is not a storm
            pattern (``pattern-kind``), the recomputed summary differs from the recorded one (``pattern-hash``,
            ``pattern-peak``), the source series disagree with the grids or the manifest (``source``), the
            fingerprint does not match (``fingerprint``), or a given document does not bind (``binding``).
        """
        payloads = _read_members(Path(path))
        document = _doc.json_value(_manifest_json(payloads["manifest"]), "manifest")
        if not isinstance(document, dict):
            _doc.fail("manifest", "The manifest member does not hold a JSON object.")
        _doc.check_contract(document, PATTERNS_CONTRACT)
        _doc.require(document, "producer", "grid", "units", "unit_table_fingerprint", "patterns",
                     "pattern_table_sha256", "source", "arrays", "members", "document_fingerprint")
        arrays = _checked_arrays(document, payloads)
        if not isinstance(document["grid"], Mapping):
            _doc.fail("manifest", "grid must be a JSON object.")
        grid = GridDeclaration.from_document(document["grid"])
        unit_table = _unit_table(document["units"])
        if unit_table.content_sha256 != document["unit_table_fingerprint"]:
            _doc.fail("unit-table", "unit_table_fingerprint is not the content SHA-256 of the recorded units.")
        recorded = _summary_table(document["patterns"])
        if recorded.content_sha256 != document["pattern_table_sha256"]:
            _doc.fail("pattern-table", "pattern_table_sha256 is not the content SHA-256 of the recorded patterns.")
        kinds = recorded["kind"].tolist()
        if any(kind != "storm" for kind in kinds):
            _doc.fail("pattern-kind", "A stochastics.patterns 1.0 archive holds storm patterns only.")
        try:
            prepared = PreparedStormPatterns(grid, unit_table, arrays["prepared"],
                                             pattern_keys=recorded["pattern_key"].tolist(),
                                             weights=recorded["weight"], eligible_months=recorded["eligible_months"])
        except (TypeError, ValueError) as error:
            if isinstance(error, RecipeValidationError):
                raise
            raise RecipeValidationError("source", f"The prepared member does not hold valid prepared grids: "
                                                  f"{error}") from error
        computed = prepared.summary
        if computed["content_hash"].tolist() != recorded["content_hash"].tolist():
            _doc.fail("pattern-hash", "The prepared grids do not reproduce the recorded stochastics.pattern.v1 "
                                      "content hashes.")
        if not (_doc.bits_equal(computed["peak_value"], recorded["peak_value"])
                and np.array_equal(computed["peak_start_step"], recorded["peak_start_step"])):
            _doc.fail("pattern-peak", "The prepared grids do not reproduce the recorded peak values and starts "
                                      "bit for bit.")
        if not computed.equals(recorded):
            _doc.fail("pattern-table", "The recomputed summary differs from the recorded patterns.")
        source = document["source"]
        if not isinstance(source, Mapping) or source.get("kind") not in ("prepared", "templates"):
            _doc.fail("source", "source.kind must be 'prepared' or 'templates'.")
        templates = None
        if source["kind"] == "prepared":
            expected = _prepared_source(prepared)
            if not (_doc.bits_equal(arrays["values"], expected["values"])
                    and np.array_equal(arrays["offsets"], expected["offsets"])):
                _doc.fail("source", "The values and offsets are not the prepared grids recorded as their own source.")
        else:
            templates = _templates(source, recorded, arrays["values"], arrays["offsets"])
        archive = cls(prepared, document["producer"], sources=templates)
        if archive.fingerprint != document["document_fingerprint"]:
            _doc.fail("fingerprint", "The recorded document_fingerprint does not match the manifest's decision "
                                     "fields.")
        if units is not None:
            archive.summary_document().check_units(units)
            if not units.units.equals(unit_table):
                _doc.fail("binding", "The archive's units differ from the forcing-units document's units.")
        if summary is not None:
            summary.check_prepared(prepared)
        return archive

    def summary_document(self, producer: Mapping[str, Any] | None = None) -> PatternSummaryDocument:
        """Return the standalone summary of the archive's patterns.

        Parameters
        ----------
        producer : collections.abc.Mapping, optional
            The summary's producer; the archive's by default.

        Returns
        -------
        PatternSummaryDocument
            The summary, on the archive's grid and units.
        """
        return PatternSummaryDocument.from_prepared(self._prepared, self._producer if producer is None else producer)

    def units_document(self, producer: Mapping[str, Any] | None = None) -> ForcingUnitsDocument:
        """Return the standalone forcing units of the archive.

        Parameters
        ----------
        producer : collections.abc.Mapping, optional
            The document's producer; the archive's by default.

        Returns
        -------
        ForcingUnitsDocument
            The units, on the archive's grid.
        """
        return ForcingUnitsDocument(self._prepared.grid, self._prepared.units,
                                    self._producer if producer is None else producer)

    def equals(self, other: object) -> bool:
        """Return whether another archive holds identical content.

        Parameters
        ----------
        other : object
            The archive to compare.

        Returns
        -------
        bool
            True when both are archives with equal fingerprints.
        """
        return isinstance(other, PatternsArchive) and other.fingerprint == self.fingerprint


def _read_members(path: Path) -> dict[str, bytes]:
    """Return the raw bytes of the four archive members, refusing any other member list."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = sorted(info.filename for info in archive.infolist())
            if names != sorted(f"{m}.npy" for m in PATTERNS_MEMBERS):
                _doc.fail("archive", f"A {PATTERNS_CONTRACT} archive holds exactly the members {PATTERNS_MEMBERS}; "
                                     f"got {names}.")
            return {m: archive.read(f"{m}.npy") for m in PATTERNS_MEMBERS}
    except FileNotFoundError:
        _doc.fail("member-missing", f"{path} does not exist.")
    except (zipfile.BadZipFile, OSError) as error:
        raise RecipeValidationError("archive", f"{path} is not a readable {PATTERNS_CONTRACT} archive: "
                                               f"{error}") from error
    raise AssertionError("unreachable")  # pragma: no cover


def _manifest_json(payload: bytes) -> Any:
    """Return the parsed canonical JSON of the manifest member."""
    import json

    array = _load_npy(payload, "manifest")
    if array.dtype != np.uint8 or array.ndim != 1:
        _doc.fail("archive", "The manifest member must be a one-dimensional uint8 array.")
    try:
        return json.loads(array.tobytes().decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise RecipeValidationError("manifest", f"The manifest member is not JSON: {error}") from error


def _checked_arrays(document: Mapping[str, Any], payloads: Mapping[str, bytes]) -> dict[str, np.ndarray]:
    """Return the array members after checking their file digests, dtypes, shapes and content digests."""
    records, files = document["arrays"], document["members"]
    if not isinstance(records, Mapping) or not isinstance(files, Mapping):
        _doc.fail("manifest", "arrays and members must be JSON objects.")
    arrays = {}
    for name in _ARRAYS:
        record, member = records.get(name), files.get(name)
        if not isinstance(record, Mapping) or not isinstance(member, Mapping):
            _doc.fail("manifest", f"The manifest does not describe the {name} member.")
        _doc.require(record, "dtype", "shape", "content_sha256")
        _doc.require(member, "file", "sha256")
        if member["file"] != f"{name}.npy":
            _doc.fail("manifest", f"The {name} member's file must be {name}.npy.")
        if sha256_hex(payloads[name]) != member["sha256"]:
            _doc.fail("member-digest", f"The {name} member does not match the SHA-256 the manifest records.")
        array = _load_npy(payloads[name], name)
        if array.dtype.str != _DTYPES[name] or record["dtype"] != _DTYPES[name] or \
                list(array.shape) != record["shape"]:
            _doc.fail("member-shape", f"The {name} member does not match its recorded dtype and shape.")
        if array_content_sha256(name, array) != record["content_sha256"]:
            _doc.fail("member-digest", f"The {name} member does not match its recorded content SHA-256.")
        array.setflags(write=False)
        arrays[name] = array
    prepared = arrays["prepared"]
    if prepared.ndim != 3:
        _doc.fail("member-shape", "The prepared member must have shape (patterns, units, window steps).")
    return arrays
