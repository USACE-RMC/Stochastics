"""Readers of response curves from the cloud-compute fragility plugin, System-Response and XML response functions.

- ``read_plugin_curves`` reads the cloud-compute fragility-curve plugin's model JSON (``locations[]`` with a
  ``probability-stage`` table of ``xvalues`` and ``ydistributions``) or one location's CSV (key-value header lines,
  then ``Stage,Probability`` rows). The stage is the load and the probability the ordinate; a file whose axes are
  swapped (probabilities in ``xvalues`` or a ``Probability,Stage`` header) is refused, never re-read.
- ``read_system_response`` reads a System-Response analysis response JSON: every curve of points ``load``,
  ``probabilityOfFailure``, ``lowerBound`` and ``upperBound`` becomes a ``ResponseBand`` of the mean and the 5th and
  95th percentile curves, keyed by the curve's name.
- ``read_response_function_xml`` reads a ``SystemResponseFunction`` XML element (pool elevation against the
  probability of breach initiation).

The plugin and XML files carry no load units, so the caller names them.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.fragility.curves import ELEVATION_UNITS, LOAD_UNITS, ResponseCurve

__all__ = [
    "ResponseBand",
    "read_response_function_xml",
    "read_plugin_curves",
    "read_system_response",
]

_PLUGIN_HEADER_LINES = 12
"""The plugin's own CSV layout: twelve positional header lines, then the column header."""

_PLUGIN_POSITIONS = {"structure": 1, "mode": 8, "top": 10, "toe": 11}
"""The positional header lines of that layout (location name, failure mode, top and toe elevations)."""

_PLUGIN_KEYS = {
    "structure": ("location", "name", "2d connection name"),
    "mode": ("failure mode", "failure_mode"),
    "top": ("top elev", "top_elev", "top elevation"),
    "toe": ("toe elev", "toe_elev", "toe elevation"),
}
"""The header keys read from any other layout (case and surrounding spaces ignored)."""

_SYSTEM_RESPONSE_UNITS = {"uscustomary": "ft", "si": "m"}
"""System-Response ``unitSystem`` values and their load units."""


def _units(load_units: Any) -> str:
    if load_units not in LOAD_UNITS:
        raise ValueError(f"load_units must be one of {LOAD_UNITS}; got {load_units!r}.")
    return load_units


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_number(value: Any, name: str) -> float | None:
    text = _optional_text(value)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{name} must be a number; got {value!r}.") from None


@dataclass(frozen=True)
class ResponseBand:
    """A system response curve with its knowledge-uncertainty bounds.

    Parameters
    ----------
    mean : ResponseCurve
        The mean curve.
    lower, upper : ResponseCurve
        The lower and upper percentile curves, at the mean's loads.
    lower_percentile, upper_percentile : float, optional
        The percentiles of the bounds (default 0.05 and 0.95, System-Response's).

    Raises
    ------
    ValueError
        If the bounds are not at the mean's loads or the percentiles are not ordered within (0, 1).
    """

    mean: ResponseCurve
    lower: ResponseCurve
    upper: ResponseCurve
    lower_percentile: float = 0.05
    upper_percentile: float = 0.95

    def __post_init__(self) -> None:
        for curve in (self.lower, self.upper):
            if curve.loads.tobytes() != self.mean.loads.tobytes():
                raise ValueError("the lower and upper curves must be at the mean curve's loads.")
        if not 0.0 < self.lower_percentile < self.upper_percentile < 1.0:
            raise ValueError("lower_percentile and upper_percentile must be ordered within (0, 1).")


def read_plugin_curves(path: str | Path, *, load_units: str) -> tuple[ResponseCurve, ...]:
    """Read the curves of a cloud-compute fragility-curve plugin model JSON or location CSV.

    Parameters
    ----------
    path : str or pathlib.Path
        A ``.json`` model (every location) or a ``.csv`` location file.
    load_units : str
        The stage units, one of ``LOAD_UNITS`` (the plugin's files do not record them).

    Returns
    -------
    tuple of ResponseCurve
        One ``fragility`` curve per location, in file order: ``structure`` the location name, ``mode`` the
        failure mode (None when blank), ``toe`` and ``top`` from the toe and top elevations (None when blank).

    Raises
    ------
    ValueError
        If the suffix is neither ``.json`` nor ``.csv``, the axes are swapped, an ordinate is an uncertain
        distribution, a field is missing or unreadable, or a curve is invalid.

    Notes
    -----
    A JSON ordinate must be a ``DeterministicDistribution`` with ``parameters.value``; the knowledge-uncertainty
    ordinates of the plugin (any other distribution) are refused. The CSV is either the plugin's own layout
    (twelve positional header lines: unit, location, breach id, system id and name, segment id, dam id and name,
    failure mode, source, top and toe elevations) or any key-value header (``Location``, ``2D Connection Name``,
    ``Failure Mode``, ``Top Elev``, ``Toe Elev``), followed by the ``Stage,Probability`` column header.
    """
    load_units = _units(load_units)
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _plugin_json(json.loads(path.read_text(encoding="utf-8")), load_units, path)
    if suffix == ".csv":
        return (_plugin_csv(path.read_text(encoding="utf-8-sig"), load_units, path),)
    raise ValueError(f"path must name a .json or .csv plugin file; got {path.name!r}.")


def _plugin_json(payload: Any, load_units: str, path: Path) -> tuple[ResponseCurve, ...]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("locations"), list):
        raise ValueError(f"{path.name}: the plugin model must hold a 'locations' list.")
    curves = []
    for number, location in enumerate(payload["locations"]):
        where = f"{path.name} location {number}"
        try:
            table = location["probability-stage"]
            stages = [float(value) for value in table["xvalues"]]
            ordinates = [_ordinate(item, where) for item in table["ydistributions"]]
            name = location["location"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"{where}: the location lacks {error.args[0]!r}.") from None
        centres = [value for _, value in ordinates]
        if (stages and all(0.0 <= value <= 1.0 for value in stages)
                and any(not 0.0 <= value <= 1.0 for value in centres)):
            raise ValueError(f"{where}: the axes are swapped (probabilities in xvalues, stages in ydistributions); "
                             "the plugin's stage axis is xvalues.")
        uncertain = sorted({kind for kind, _ in ordinates if kind != "DeterministicDistribution"})
        if uncertain:
            raise ValueError(f"{where}: uncertain ordinates ({', '.join(uncertain)}) are not read; supply "
                             "DeterministicDistribution ordinates.")
        curves.append(ResponseCurve(stages, centres, load_units=load_units, structure=str(name),
                                    mode=_optional_text(location.get("failure_mode")),
                                    toe=_optional_number(location.get("toe_elev"), f"{where} toe_elev"),
                                    top=_optional_number(location.get("top_elev"), f"{where} top_elev")))
    return tuple(curves)


def _ordinate(item: Any, where: str) -> tuple[str, float]:
    """Return an ordinate's distribution type and its value (a triangular ordinate's mode, for the axis check)."""
    if not isinstance(item, Mapping) or not isinstance(item.get("parameters"), Mapping):
        raise ValueError(f"{where}: an ordinate must be a mapping with 'type' and 'parameters'.")
    kind = str(item.get("type"))
    parameters = item["parameters"]
    for key in ("value", "mostlikely", "mean"):
        if key in parameters:
            return kind, float(parameters[key])
    raise ValueError(f"{where}: a {kind} ordinate has no readable value.")


def _plugin_csv(text: str, load_units: str, path: Path) -> ResponseCurve:
    lines = [line for line in text.replace("\r", "").split("\n") if line.strip()]
    columns = [[field.strip() for field in line.split(",")] for line in lines]
    header = next((index for index, row in enumerate(columns)
                   if len(row) >= 2 and row[0].lower() in ("stage", "probability")
                   and row[1].lower() in ("stage", "probability")), None)
    if header is None:
        raise ValueError(f"{path.name}: no 'Stage,Probability' column header.")
    if [columns[header][0].lower(), columns[header][1].lower()] != ["stage", "probability"]:
        raise ValueError(f"{path.name}: the axes are swapped ({lines[header].strip()!r}); the plugin's columns are "
                         "Stage,Probability.")
    meta = [(row[0], ",".join(row[1:]).strip()) for row in columns[:header]]
    if header == _PLUGIN_HEADER_LINES:
        fields = {name: meta[index][1] for name, index in _PLUGIN_POSITIONS.items()}
    else:
        keyed = {key.lower(): value for key, value in meta}
        fields = {name: next((keyed[key] for key in keys if key in keyed), None) for name, keys in _PLUGIN_KEYS.items()}
    structure = _optional_text(fields["structure"])
    if structure is None:
        raise ValueError(f"{path.name}: the header names no location.")
    stages, probabilities = [], []
    for number, row in enumerate(columns[header + 1:], start=header + 2):
        try:
            stages.append(float(row[0]))
            probabilities.append(float(row[1]))
        except (IndexError, ValueError):
            raise ValueError(f"{path.name} line {number}: a row must be two numbers; got {lines[number - 1]!r}.") from None
    return ResponseCurve(stages, probabilities, load_units=load_units, structure=structure,
                         mode=_optional_text(fields["mode"]),
                         toe=_optional_number(fields["toe"], f"{path.name} toe elevation"),
                         top=_optional_number(fields["top"], f"{path.name} top elevation"))


def read_system_response(path: str | Path, *, structure: str, load_units: str | None = None) -> dict[str, ResponseBand]:
    """Read the curves of a System-Response analysis response JSON.

    Parameters
    ----------
    path : str or pathlib.Path
        The response JSON.
    structure : str
        The structure the curves belong to.
    load_units : str, optional
        The load units; by default from ``unitSystem`` (``uscustomary`` feet, ``si`` metres). When both are
        present they must agree.

    Returns
    -------
    dict of str to ResponseBand
        One band per curve (every top-level list of points with ``load`` and ``probabilityOfFailure``), keyed and
        ``mode``-labelled by the curve's name (for an overtopping analysis ``systemResponseCurve``,
        ``grassRemovalCurve`` and ``conditionalBreachCurve``), in file order: the ``system-response`` mean curve
        and the 5th (``lowerBound``) and 95th (``upperBound``) percentile curves.

    Raises
    ------
    ValueError
        If the response reports a failed analysis, holds no curve, the units are missing, unknown or conflicting,
        a point lacks a field, or a curve is invalid.
    """
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path.name}: the response must be a JSON object.")
    if payload.get("success") is False:
        raise ValueError(f"{path.name}: the analysis failed ({payload.get('errorMessage')!r}).")
    system = payload.get("unitSystem")
    declared = None if system is None else _SYSTEM_RESPONSE_UNITS.get(str(system).lower())
    if system is not None and declared is None:
        raise ValueError(f"{path.name}: unknown unitSystem {system!r}; expected one of {sorted(_SYSTEM_RESPONSE_UNITS)}.")
    if load_units is None:
        if declared is None:
            raise ValueError(f"{path.name}: the response has no unitSystem; name load_units.")
        load_units = declared
    load_units = _units(load_units)
    if declared is not None and load_units != declared:
        raise ValueError(f"load_units {load_units!r} conflicts with the response's unitSystem {system!r}.")
    bands: dict[str, ResponseBand] = {}
    for name, points in payload.items():
        if not (isinstance(points, list) and points and all(isinstance(point, Mapping) for point in points)
                and all("load" in point and "probabilityOfFailure" in point for point in points)):
            continue
        try:
            loads = [float(point["load"]) for point in points]
            columns = [[float(point[key]) for point in points]
                       for key in ("probabilityOfFailure", "lowerBound", "upperBound")]
        except KeyError as error:
            raise ValueError(f"{path.name} {name}: a point lacks {error.args[0]!r}.") from None
        mean, lower, upper = (ResponseCurve(loads, column, kind="system-response", load_units=load_units,
                                            structure=structure, mode=name) for column in columns)
        bands[name] = ResponseBand(mean, lower, upper)
    if not bands:
        raise ValueError(f"{path.name}: the response holds no response curve.")
    return bands


def read_response_function_xml(element: ET.Element, *, structure: str, load_units: str) -> ResponseCurve:
    """Read a ``SystemResponseFunction`` XML element (or a reservoir element holding one).

    Parameters
    ----------
    element : xml.etree.ElementTree.Element
        The ``SystemResponseFunction`` element, or its parent (the reservoir's element).
    structure : str
        The structure (the reservoir).
    load_units : str
        The pool-elevation units, ``"ft"`` or ``"m"`` (the model's unit system).

    Returns
    -------
    ResponseCurve
        The ``system-response`` curve of the element's ``Curve`` (pool elevation against the probability of breach
        initiation), its values read from the shortest round-trip text exactly.

    Raises
    ------
    TypeError
        If ``element`` is not an XML element.
    ValueError
        If no ``SystemResponseFunction`` is found, it carries an ``Uncertainty`` envelope (not read here), its
        curve is missing or has an unreadable ordinate, ``load_units`` is not an elevation unit, or the curve is
        invalid.
    """
    if not isinstance(element, ET.Element):
        raise TypeError(f"element must be an xml.etree.ElementTree.Element; got {type(element).__name__}.")
    if load_units not in ELEVATION_UNITS:
        raise ValueError(f"load_units must be one of {ELEVATION_UNITS}; got {load_units!r}.")
    srf = element if element.tag == "SystemResponseFunction" else element.find("SystemResponseFunction")
    if srf is None:
        raise ValueError(f"no SystemResponseFunction element under {element.tag!r}.")
    if srf.find("Uncertainty") is not None:
        raise ValueError("the SystemResponseFunction carries an Uncertainty envelope, which is not read; supply "
                         "its point-estimate Curve.")
    ordinates = srf.findall("Curve/OrderedPairedData/Ordinates/Ordinate")
    if not ordinates:
        raise ValueError("the SystemResponseFunction has no Curve ordinates.")
    try:
        loads = [float(ordinate.attrib["X"]) for ordinate in ordinates]
        probabilities = [float(ordinate.attrib["Y"]) for ordinate in ordinates]
    except (KeyError, ValueError) as error:
        raise ValueError(f"a Curve ordinate is unreadable ({error}).") from None
    if not all(math.isfinite(value) for value in loads):
        raise ValueError("the Curve elevations must be finite.")
    return ResponseCurve(np.array(loads), np.array(probabilities), kind="system-response", load_units=load_units,
                         structure=structure)
