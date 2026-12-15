"""Small inputs for the standalone contract tests: prepared patterns, units, and generator cases."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from pynumerics.distributions import Gumbel

from stochastics.frequency.arf_table import ArealReductionFactor
from stochastics.frequency.curve import FrequencyCurve
from stochastics.identity import canonical_json_bytes, sha256_hex
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RandomSlotTable
from stochastics.sampling.stratify import MagnitudeStratification

RULES = {"UniformInVariate": "uniform_in_variate", "UniformInProbability": "uniform_in_probability",
         "Midpoint": "midpoint", "ImportanceWeighted": "importance_weighted"}
"""The magnitude-stratification rules, by case-name prefix."""

MODES = {"EntirePattern": "entire_pattern", "PeakDurationWindow": "peak_duration_window"}
"""The scaling modes, by case-name suffix."""

CAPTURES = {f"{rule}_{mode}": {"rule": rule, "scaling_mode": mode} for rule in RULES for mode in MODES}
"""Rainfall-frequency generator cases: every stratification rule under both scaling modes."""

_POOLS = ("StartingPool:" + "a" * 64 + "#0", "StartingPool:" + "b" * 64 + "#0")
SLOT_CAPTURES = {
    name: {"seed": 20261020, "configuration_hash": sha256_hex(name.encode("utf-8")),
           "slots": [{"slot": slot, "kind": "uniform", "cadence": "event", "group": group} for slot in _POOLS]}
    for name, group in (("Independent", None), ("Comonotonic", "StartingPools"))}
"""Two model-held slot declarations: two starting pools drawn independently, and the same pools drawn together."""
PRODUCER = {"name": "tests.contracts", "detail": "fixture"}


def grid(**changes: Any) -> GridDeclaration:
    """A one-hour, eight-step grid with a two-hour critical duration."""
    fields: dict[str, Any] = dict(time_step_hours=1.0, window_steps=8, critical_duration_hours=2.0)
    fields.update(changes)
    return GridDeclaration(**fields)


def units(*, with_source: bool = False, geometry: bool = True) -> ForcingUnitTable:
    """Two sub-basins in declared order (fractions from the declared-order sum), optionally a source."""
    columns: dict[str, list[Any]] = {
        "unit_id": ["9f1c-upper", "9f1c-lower"], "name": ["Upper", "Lower"], "kind": ["subbasin", "subbasin"],
        "area": [30.0, 10.0], "area_fraction": [30.0 / 40.0, 10.0 / 40.0],
        "geometry": [b"\x01\x03\x00\x00\x00" if geometry else None, None],
        "crs": ["EPSG:5070" if geometry else None, None], "declared_order": [0, 1]}
    if with_source:
        for key, value in (("unit_id", "inflow-1"), ("name", "Inflow"), ("kind", "source"), ("area", np.nan),
                           ("area_fraction", np.nan), ("geometry", None), ("crs", None), ("declared_order", 2)):
            columns[key].append(value)
    return ForcingUnitTable(columns)


def depths() -> np.ndarray:
    """Three storm patterns over the two sub-basins, eight steps each."""
    return np.array([
        [[0.0, 0.1, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0], [0.0, 0.2, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0]],
        [[0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0], [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0, 0.0, 0.05, 0.7, 0.6, 0.1], [0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.2, 0.0]],
    ])


def prepared(**grid_changes: Any) -> PreparedStormPatterns:
    """Prepared patterns of ``depths`` on ``grid``."""
    months = np.ones((3, 12), dtype=bool)
    months[1, 6:] = False
    return PreparedStormPatterns(grid(**grid_changes), units(), depths(),
                                 pattern_keys=["Storm A", "Storm B", "Storm C"], weights=[1.0, 2.5, 0.5],
                                 eligible_months=months)


def from_bits(values: Any) -> np.ndarray:
    """Decode little-endian IEEE-754 hexadecimal bit patterns."""
    array = np.asarray(values)
    return np.array([int(v, 16) for v in array.flat], dtype="<u8").view("<f8").reshape(array.shape)


def captured(case: dict[str, Any]) -> tuple[PreparedStormPatterns, dict[str, Any]]:
    """Return a generator case's prepared patterns (two storms over the two sub-basins, 24 hourly steps) and the
    rainfall-frequency generator's arguments."""
    g = GridDeclaration(time_step_hours=1.0, window_steps=24, critical_duration_hours=6.0, anchor_year=2001,
                        anchor_day_of_month=15, unit_system="USCustomary")
    u = units(geometry=False)
    steps = np.arange(24, dtype=np.float64)
    first = np.exp(-0.5 * ((steps - 8.0) / 2.5) ** 2)
    second = np.exp(-0.5 * ((steps - 15.0) / 4.0) ** 2)
    patterns = [np.stack([first, 0.6 * first]), np.stack([0.8 * second, second])]
    months = np.ones((2, 12), dtype=bool)
    months[1, :3] = False
    p = PreparedStormPatterns(g, u, patterns, pattern_keys=["Storm A", "Storm B"], weights=[1.0, 1.5],
                              eligible_months=months)
    curve = FrequencyCurve.from_distribution(Gumbel(2.2, 0.5), "PrecipitationDepth", g.unit_system,
                                             g.critical_duration_hours, "Point")
    kwargs = dict(curve=curve, grid=g, patterns=p.summary, units=u, events_per_bin=4,
                  magnitude=MagnitudeStratification(1e-4, 0.9, 3, "normal", RULES[case["rule"]], 0.2),
                  master_seed=20261020,
                  seasonality=[0.02, 0.05, 0.12, 0.18, 0.16, 0.1, 0.06, 0.05, 0.06, 0.08, 0.07, 0.05],
                  areal_reduction=ArealReductionFactor(durations_hours=[1.0, 6.0, 24.0], factors=[0.65, 0.88, 0.96]),
                  scaling_mode=MODES[case["scaling_mode"]])
    return p, kwargs


def captured_slots(case: dict[str, Any]) -> RandomSlotTable:
    """The slot table a slot case declares, names verbatim."""
    columns: dict[str, Any] = {key: [entry[key] for entry in case["slots"]]
                               for key in ("slot", "kind", "cadence", "group")}
    columns.update(row_count=[-1] * len(case["slots"]), row_weights=[[] for _ in case["slots"]])
    return RandomSlotTable(columns)


def files(folder: Path) -> dict[str, bytes]:
    """Return every file of a directory by name."""
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir())}


def document_fingerprint(manifest: dict[str, Any]) -> str:
    """Recompute a manifest's fingerprint with hashlib alone: every field but the file records and the fingerprint,
    the producer reduced to its name."""
    decision = {k: v for k, v in manifest.items() if k not in ("members", "document_fingerprint")}
    decision["producer"] = {"name": decision["producer"]["name"]}
    return sha256_hex(canonical_json_bytes(decision))


def rewrite_manifest(path: Path, edit: Any, *, refingerprint: bool = True) -> None:
    """Edit a document's JSON manifest in place, recomputing its fingerprint unless told not to."""
    document = json.loads(path.read_bytes())
    edit(document)
    if refingerprint:
        document["document_fingerprint"] = document_fingerprint(document)
    path.write_bytes(canonical_json_bytes(document))


def _npy(array: np.ndarray) -> bytes:
    """Return the ``.npy`` bytes of an array."""
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.ascontiguousarray(array), version=(1, 0), allow_pickle=False)
    return buffer.getvalue()


def archive_members(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Return an archive's manifest and arrays."""
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(np.load(io.BytesIO(archive.read("manifest.npy"))).tobytes())
        arrays = {name: np.load(io.BytesIO(archive.read(f"{name}.npy"))) for name in ("values", "offsets", "prepared")}
    return manifest, arrays


def repack(path: Path, manifest: dict[str, Any], arrays: dict[str, np.ndarray], *, digests: bool = True,
           refingerprint: bool = True, members: tuple[str, ...] = ("manifest", "values", "offsets", "prepared")) -> None:
    """Rewrite an archive from a manifest and arrays, keeping its digests consistent unless told not to."""
    from stochastics.contracts.patterns import array_content_sha256

    payloads = {name: _npy(array) for name, array in arrays.items()}
    if digests:
        for name, array in arrays.items():
            manifest["members"][name]["sha256"] = sha256_hex(payloads[name])
            manifest["arrays"][name].update(shape=list(array.shape), content_sha256=array_content_sha256(name, array))
    if refingerprint:
        manifest["document_fingerprint"] = document_fingerprint(manifest)
    payloads["manifest"] = _npy(np.frombuffer(canonical_json_bytes(manifest), dtype=np.uint8))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name in members:
            archive.writestr(f"{name}.npy", payloads[name])
