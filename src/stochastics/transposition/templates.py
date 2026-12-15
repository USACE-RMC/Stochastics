"""Portable storm pattern templates: specified sub-basin hyetographs for a rainfall-frequency driver.

``PatternTemplates`` is the portable form of the ``StormPatternSet``: an ordered list of
direct pattern entries, each a named storm with a start, a regular step, a selection weight, its
eligible months and one incremental-depth series per sub-basin, in declared depth
units, with the sub-basins' physical areas when known. Two producers build one:
``PatternTemplates.from_storm_templates`` (the fixed-basin AORC templates of
``stochastics.gridded.storms``) and ``PatternTemplates.from_historic_patterns`` (the transposed
catalog storms of ``stochastics.transposition.patterns``). ``write`` stores it as one deterministic
``.npz`` file (contract ``stochastics.transposition.pattern-templates`` 1.0, ``docs/contracts.md``
Section 24: the canonical-JSON manifest as a ``uint8`` member beside the ``values`` and ``offsets``
arrays, uncompressed, every member dated 1980-01-01, so identical templates write identical bytes) and
``read`` restores it after checking the contract, the members and their digests.

An adapter that binds the templates to a basin model's ``StormPatternSet`` (validating the
sub-basin names and areas and converting millimetres and inches to the model's unit system) lives in
the model's own code, outside this package.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from stochastics.identity import canonical_json_bytes
from stochastics.transposition.patterns import SUPPORTED_INTERVALS, HistoricStormPattern

__all__ = [
    "CONTRACT",
    "VERSION",
    "PatternTemplate",
    "PatternTemplates",
]

CONTRACT: str = "stochastics.transposition.pattern-templates"
"""The contract identifier of the pattern-templates file."""

VERSION: str = "1.0"
"""The contract version the writer records (a reader accepts major version 1)."""

_SCALING_MODES = ("entire_pattern", "peak_duration_window")
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_ZIP_CREATE_SYSTEM = 3
_ZIP_EXTERNAL_ATTR = 0o644 << 16
_MEMBERS = ("manifest", "values", "offsets")
_STAMP = "%Y-%m-%dT%H:%M:%S"


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return the array marked read-only."""
    array.flags.writeable = False
    return array


def _interval(step_hours: float) -> str:
    """Return the interval token of a step, or raise."""
    for hours, token in SUPPORTED_INTERVALS:
        if step_hours == hours:
            return token
    raise ValueError(f"step_hours {step_hours!r} is not a supported regular interval "
                     f"({', '.join(token for _, token in SUPPORTED_INTERVALS)}).")


@dataclass(frozen=True, eq=False)
class PatternTemplate:
    """One direct pattern entry: a named storm's per-sub-basin incremental depths from a start, at one step.

    Parameters
    ----------
    name : str
        The entry name.
    start : datetime.datetime
        The first interval's start, a naive UTC datetime with whole seconds.
    step_hours : float
        The regular step in hours (one of ``stochastics.transposition.patterns.SUPPORTED_INTERVALS``).
    series : mapping of str to array_like
        One incremental-depth series per sub-basin name, all of one length, finite and nonnegative.
    weight : float, default 1
        The positive finite selection weight.
    eligible_months : sequence of bool, default every month
        Twelve flags, January first: the months the entry may be drawn for.

    Raises
    ------
    TypeError
        If the start is not a naive datetime.
    ValueError
        If a field is invalid.
    """

    name: str
    start: datetime
    step_hours: float
    series: Mapping[str, np.ndarray]
    weight: float = 1.0
    eligible_months: tuple[bool, ...] = (True,) * 12

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("A pattern template needs a nonblank name.")
        if not isinstance(self.start, datetime) or self.start.tzinfo is not None or self.start.microsecond:
            raise TypeError("start must be a naive datetime with whole seconds.")
        step = float(self.step_hours)
        _interval(step)
        weight = float(self.weight)
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"The weight of {self.name!r} must be positive and finite.")
        months = tuple(bool(m) for m in self.eligible_months)
        if len(months) != 12 or not any(months):
            raise ValueError(f"{self.name!r} needs twelve eligible-month flags, at least one set.")
        series: dict[str, np.ndarray] = {}
        lengths = set()
        for key, values in self.series.items():
            array = np.array(values, dtype=np.float64).ravel()
            if array.size == 0 or not np.all(np.isfinite(array) & (array >= 0.0)):
                raise ValueError(f"The {key!r} series of {self.name!r} must be a nonempty finite nonnegative series.")
            lengths.add(array.size)
            series[str(key)] = _read_only(array)
        if not series or len(lengths) != 1:
            raise ValueError(f"The series of {self.name!r} must be nonempty and of one length.")
        object.__setattr__(self, "step_hours", step)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "eligible_months", months)
        object.__setattr__(self, "series", MappingProxyType(series))

    @property
    def steps(self) -> int:
        """The number of steps of every series."""
        return next(iter(self.series.values())).size

    @property
    def interval(self) -> str:
        """The regular interval token of the step."""
        return _interval(self.step_hours)


@dataclass(frozen=True, eq=False)
class PatternTemplates:
    """An ordered set of direct pattern templates over named sub-basins, in declared depth units.

    Parameters
    ----------
    templates : sequence of PatternTemplate
        The entries, each with a series for exactly ``sub_basin_names``.
    sub_basin_names : sequence of str
        The distinct sub-basin names, in the order the arrays store them.
    depth_units : str
        The declared depth units of every series (``"mm"`` or ``"in"`` bind to a basin model).
    scaling_mode : str, default "entire_pattern"
        Where a sampled magnitude's common factor applies (``"entire_pattern"`` or
        ``"peak_duration_window"``).
    sub_basin_areas_m2 : mapping of str to float, optional
        The sub-basins' physical areas in square metres (the model binding checks its areas against them).
    provenance : mapping, optional
        JSON-compatible producer provenance.

    Raises
    ------
    ValueError
        If the set is empty, a name repeats, a template's sub-basins differ from the names, or a field
        is invalid.

    Examples
    --------
    >>> from datetime import datetime
    >>> templates = PatternTemplates([PatternTemplate("storm", datetime(2000, 5, 1), 1.0, {"A": [1.0, 2.0]})],
    ...                              ["A"], "mm")
    >>> templates.templates[0].steps, templates.templates[0].interval
    (2, 'one_hour')
    """

    templates: tuple[PatternTemplate, ...]
    sub_basin_names: tuple[str, ...]
    depth_units: str
    scaling_mode: str = "entire_pattern"
    sub_basin_areas_m2: Mapping[str, float] | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        templates = tuple(self.templates)
        names = tuple(str(n) for n in self.sub_basin_names)
        if not templates or not names or len(set(names)) != len(names) or any(not n.strip() for n in names):
            raise ValueError("Pattern templates need at least one template and distinct nonblank sub-basin names.")
        if any(not isinstance(t, PatternTemplate) for t in templates):
            raise ValueError("Every template must be a PatternTemplate.")
        if len({t.name for t in templates}) != len(templates):
            raise ValueError("Template names must be distinct.")
        for template in templates:
            if set(template.series) != set(names):
                raise ValueError(f"The sub-basins of {template.name!r} differ from the declared sub-basin names.")
        if not isinstance(self.depth_units, str) or not self.depth_units.strip():
            raise ValueError("depth_units must be a nonblank string.")
        if self.scaling_mode not in _SCALING_MODES:
            raise ValueError(f"scaling_mode must be one of {_SCALING_MODES}; got {self.scaling_mode!r}.")
        areas = None
        if self.sub_basin_areas_m2 is not None:
            areas = {str(k): float(v) for k, v in self.sub_basin_areas_m2.items()}
            if set(areas) != set(names) or any(not math.isfinite(a) or a <= 0.0 for a in areas.values()):
                raise ValueError("sub_basin_areas_m2 must give a positive finite area for every sub-basin name.")
            areas = MappingProxyType(areas)
        provenance = json.loads(json.dumps(dict(self.provenance), allow_nan=False))
        object.__setattr__(self, "templates", templates)
        object.__setattr__(self, "sub_basin_names", names)
        object.__setattr__(self, "sub_basin_areas_m2", areas)
        object.__setattr__(self, "provenance", MappingProxyType(provenance))

    @classmethod
    def from_storm_templates(cls, templates: Any) -> PatternTemplates:
        """Build templates from fixed-basin AORC storm templates (``stochastics.gridded.storms.StormTemplates``).

        Each selected window becomes an equal-weight entry eligible in every month, named
        ``"AORC <window start> (<duration> h)"``; the series are the native millimetre increments and the
        start is the first hour's start (the end stamp less one hour). The basin's sub-basin areas come along.

        Parameters
        ----------
        templates : stochastics.gridded.storms.StormTemplates
            Extracted templates with named sub-basin series.

        Returns
        -------
        PatternTemplates
            The portable templates, in millimetres.

        Raises
        ------
        ValueError
            If the templates carry no sub-basin series.
        """
        names = tuple(templates.subbasin_mm)
        if not names:
            raise ValueError("Storm templates without sub-basin series cannot bind to a basin model.")
        entries = []
        for i, start in enumerate(templates.selection.starts):
            first = (templates.end_stamps[i, 0] - np.timedelta64(1, "h")).astype("datetime64[s]").astype(datetime)
            entries.append(PatternTemplate(f"AORC {start} ({templates.selection.duration_h} h)", first, 1.0,
                                           {name: templates.subbasin_mm[name][i] for name in names}))
        areas = getattr(templates.basin, "subbasin_areas_m2", None)
        provenance = {"producer": "stochastics.gridded.storms", "duration_h": int(templates.selection.duration_h),
                      "core_offset_h": int(templates.core_offset_h)}
        return cls(tuple(entries), names, "mm", sub_basin_areas_m2=None if areas is None else dict(areas),
                   provenance=provenance)

    @classmethod
    def from_historic_patterns(cls, patterns: Sequence[HistoricStormPattern], depth_units: str,
                               sub_basin_areas_m2: Mapping[str, float] | None = None) -> PatternTemplates:
        """Build templates from extracted historic catalog storms (``extract_historic_patterns``).

        Parameters
        ----------
        patterns : sequence of stochastics.transposition.patterns.HistoricStormPattern
            The extracted storms, all over the same sub-basin names.
        depth_units : str
            The catalog's depth units.
        sub_basin_areas_m2 : mapping of str to float, optional
            The sub-basins' physical areas.

        Returns
        -------
        PatternTemplates
            Equal-weight entries eligible in every month, in the patterns' order.

        Raises
        ------
        ValueError
            If there is no pattern or the patterns' sub-basins differ.
        """
        patterns = list(patterns)
        if not patterns:
            raise ValueError("At least one historic pattern is required.")
        names = tuple(patterns[0].series)
        entries = tuple(PatternTemplate(p.name, p.start, p.step_hours, p.series) for p in patterns)
        return cls(entries, names, depth_units, sub_basin_areas_m2=sub_basin_areas_m2,
                   provenance={"producer": "stochastics.transposition.patterns"})

    def to_manifest(self) -> dict[str, Any]:
        """Return the manifest the file records, without the array digests.

        Returns
        -------
        dict
            ``contract``, ``version``, ``depth_units``, ``scaling_mode``, ``sub_basins`` (name and area or
            None), ``templates`` (name, start, step hours, interval, steps, offset, weight, eligible months)
            and ``provenance``.
        """
        offset = 0
        records = []
        for template in self.templates:
            records.append({"name": template.name, "start": template.start.strftime(_STAMP),
                            "step_hours": template.step_hours, "interval": template.interval,
                            "steps": template.steps, "offset": offset, "weight": template.weight,
                            "eligible_months": list(template.eligible_months)})
            offset += template.steps
        areas = self.sub_basin_areas_m2
        return {"contract": CONTRACT, "version": VERSION, "depth_units": self.depth_units,
                "scaling_mode": self.scaling_mode,
                "sub_basins": [{"name": name, "area_m2": None if areas is None else areas[name]}
                               for name in self.sub_basin_names],
                "templates": records, "provenance": dict(self.provenance)}

    def arrays(self) -> dict[str, np.ndarray]:
        """Return the stored arrays: ``values`` (sub-basins by total steps) and ``offsets`` (templates + 1).

        Returns
        -------
        dict of str to numpy.ndarray
            The float64 values (row s holds sub-basin s's series, the templates concatenated) and the int64
            offsets of each template's first step.
        """
        offsets = np.zeros(len(self.templates) + 1, dtype=np.int64)
        for i, template in enumerate(self.templates):
            offsets[i + 1] = offsets[i] + template.steps
        values = np.empty((len(self.sub_basin_names), int(offsets[-1])), dtype=np.float64)
        for i, template in enumerate(self.templates):
            for s, name in enumerate(self.sub_basin_names):
                values[s, offsets[i]:offsets[i + 1]] = template.series[name]
        return {"values": values, "offsets": offsets}

    def write(self, path: str | Path) -> Path:
        """Write the templates as one deterministic ``.npz`` file (Section 24).

        Parameters
        ----------
        path : path-like
            The file to write (replaced if present).

        Returns
        -------
        pathlib.Path
            The written file.
        """
        arrays = self.arrays()
        manifest = self.to_manifest()
        members: dict[str, bytes] = {}
        manifest["arrays"] = {}
        for name, array in arrays.items():
            payload = _npy_bytes(array)
            members[name] = payload
            manifest["arrays"][name] = {"dtype": array.dtype.str, "shape": list(array.shape),
                                        "sha256": hashlib.sha256(payload).hexdigest()}
        members = {"manifest": _npy_bytes(np.frombuffer(canonical_json_bytes(manifest), dtype=np.uint8)), **members}
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            for name, payload in members.items():
                info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE_TIME)
                info.create_system = _ZIP_CREATE_SYSTEM
                info.external_attr = _ZIP_EXTERNAL_ATTR
                with archive.open(info, "w", force_zip64=True) as member:
                    member.write(payload)
        destination.write_bytes(buffer.getvalue())
        return destination

    @classmethod
    def read(cls, path: str | Path) -> PatternTemplates:
        """Read and check a pattern-templates file.

        Parameters
        ----------
        path : path-like
            A file ``write`` produced.

        Returns
        -------
        PatternTemplates
            The templates.

        Raises
        ------
        ValueError
            If the archive is unreadable or corrupt, or the contract, the major version, the member list, a
            member's dtype, shape or digest, or the offsets disagree with the manifest.
        """
        try:
            with zipfile.ZipFile(Path(path)) as archive:
                names = sorted(info.filename for info in archive.infolist())
                if names != sorted(f"{m}.npy" for m in _MEMBERS):
                    raise ValueError(f"A pattern-templates file holds exactly the members {_MEMBERS}; got {names}.")
                payloads = {m: archive.read(f"{m}.npy") for m in _MEMBERS}
        except zipfile.BadZipFile as error:
            raise ValueError(f"{path} is not a readable pattern-templates archive: {error}") from error
        manifest = json.loads(_load_npy(payloads["manifest"]).tobytes().decode("utf-8"))
        if manifest.get("contract") != CONTRACT or str(manifest.get("version", "")).split(".")[0] != "1":
            raise ValueError(f"Not a {CONTRACT} 1.x file: {manifest.get('contract')!r} {manifest.get('version')!r}.")
        missing = [key for key in ("depth_units", "scaling_mode", "sub_basins", "templates", "arrays")
                   if key not in manifest]
        missing += [f"arrays.{name}" for name in ("values", "offsets") if name not in manifest.get("arrays", {})]
        if missing:
            raise ValueError(f"The pattern-templates manifest lacks {', '.join(missing)}.")
        arrays = {}
        for name in ("values", "offsets"):
            record = manifest["arrays"][name]
            if hashlib.sha256(payloads[name]).hexdigest() != record["sha256"]:
                raise ValueError(f"The {name} member does not match its recorded digest.")
            array = _load_npy(payloads[name])
            if array.dtype.str != record["dtype"] or list(array.shape) != record["shape"]:
                raise ValueError(f"The {name} member does not match its recorded dtype and shape.")
            arrays[name] = array
        sub_basins = manifest["sub_basins"]
        values, offsets = arrays["values"], arrays["offsets"]
        records = manifest["templates"]
        if (values.ndim != 2 or values.shape[0] != len(sub_basins) or offsets.shape != (len(records) + 1,)
                or offsets[0] != 0 or offsets[-1] != values.shape[1] or np.any(np.diff(offsets) <= 0)):
            raise ValueError("The values and offsets do not describe the recorded templates.")
        names = [s["name"] for s in sub_basins]
        templates = []
        for i, record in enumerate(records):
            if record["offset"] != int(offsets[i]) or record["steps"] != int(offsets[i + 1] - offsets[i]):
                raise ValueError(f"The offsets of {record['name']!r} disagree with the manifest.")
            start = datetime.strptime(record["start"], _STAMP)
            series = {name: values[s, offsets[i]:offsets[i + 1]].copy() for s, name in enumerate(names)}
            templates.append(PatternTemplate(record["name"], start, record["step_hours"], series, record["weight"],
                                             tuple(record["eligible_months"])))
        areas = [s["area_m2"] for s in sub_basins]
        return cls(tuple(templates), tuple(names), manifest["depth_units"], manifest["scaling_mode"],
                   None if any(a is None for a in areas) else dict(zip(names, areas, strict=True)),
                   manifest.get("provenance", {}))

def _npy_bytes(array: np.ndarray) -> bytes:
    """Return the ``.npy`` serialization of an array (format 1.0, C order, no pickles)."""
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.ascontiguousarray(array), allow_pickle=False)
    return buffer.getvalue()


def _load_npy(payload: bytes) -> np.ndarray:
    """Read one ``.npy`` member without allowing pickled objects."""
    return np.lib.format.read_array(io.BytesIO(payload), allow_pickle=False)
