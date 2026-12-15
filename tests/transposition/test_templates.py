"""Portable pattern templates: the ``stochastics.transposition.pattern-templates`` 1.0 file and its producers."""

from __future__ import annotations

import hashlib
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from stochastics.transposition.patterns import extract_historic_patterns
from stochastics.transposition.templates import CONTRACT, VERSION, PatternTemplate, PatternTemplates
from transposition.test_scaling import make_kernels


def _templates() -> PatternTemplates:
    """Two entries over two sub-basins, with areas, a month mask and a weight."""
    return PatternTemplates(
        (PatternTemplate("first", datetime(2000, 5, 1, 3), 1.0, {"A": [0.2, 0.4, 0.0], "B": [1.0, 0.0, 0.5]}),
         PatternTemplate("second", datetime(2001, 7, 2), 0.25, {"A": [0.1, 0.1], "B": [0.3, 0.2]}, weight=2.5,
                         eligible_months=(False,) * 5 + (True,) * 3 + (False,) * 4)),
        ("A", "B"), "mm", sub_basin_areas_m2={"A": 1e6, "B": 2.5e6}, provenance={"producer": "test"})


def test_round_trip_preserves_every_field(tmp_path: Path) -> None:
    templates = _templates()
    path = templates.write(tmp_path / "templates.npz")
    restored = PatternTemplates.read(path)
    assert restored.sub_basin_names == ("A", "B") and restored.depth_units == "mm"
    assert dict(restored.sub_basin_areas_m2) == {"A": 1e6, "B": 2.5e6}
    assert restored.scaling_mode == "entire_pattern" and dict(restored.provenance) == {"producer": "test"}
    for original, copy in zip(templates.templates, restored.templates, strict=True):
        assert (copy.name, copy.start, copy.step_hours, copy.weight, copy.eligible_months) == (
            original.name, original.start, original.step_hours, original.weight, original.eligible_months)
        for name in ("A", "B"):
            assert np.array_equal(copy.series[name], original.series[name])
    assert restored.templates[1].interval == "fifteen_minute"


def test_files_are_deterministic_and_carry_no_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = _templates().write(tmp_path / "a.npz").read_bytes()
    import time
    monkeypatch.setattr(time, "time", lambda: 2_000_000_000.0)
    second = _templates().write(tmp_path / "b.npz").read_bytes()
    assert first == second
    with zipfile.ZipFile(tmp_path / "a.npz") as archive:
        assert sorted(i.filename for i in archive.infolist()) == ["manifest.npy", "offsets.npy", "values.npy"]
        assert {i.date_time for i in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
        assert {i.compress_type for i in archive.infolist()} == {zipfile.ZIP_STORED}


def test_manifest_and_arrays_follow_the_contract() -> None:
    templates = _templates()
    manifest = templates.to_manifest()
    assert (manifest["contract"], manifest["version"]) == (CONTRACT, VERSION)
    assert manifest["templates"][1] == {"name": "second", "start": "2001-07-02T00:00:00", "step_hours": 0.25,
                                        "interval": "fifteen_minute", "steps": 2, "offset": 3, "weight": 2.5,
                                        "eligible_months": [False] * 5 + [True] * 3 + [False] * 4}
    arrays = templates.arrays()
    assert arrays["offsets"].tolist() == [0, 3, 5]
    assert arrays["values"].tolist() == [[0.2, 0.4, 0.0, 0.1, 0.1], [1.0, 0.0, 0.5, 0.3, 0.2]]


def test_reader_refuses_tampering(tmp_path: Path) -> None:
    path = _templates().write(tmp_path / "templates.npz")
    payload = bytearray(path.read_bytes())
    marker = np.array([0.2, 0.4], dtype="<f8").tobytes()
    position = bytes(payload).index(marker)
    payload[position] ^= 1
    (tmp_path / "tampered.npz").write_bytes(bytes(payload))
    with pytest.raises(ValueError, match="readable|digest"):
        PatternTemplates.read(tmp_path / "tampered.npz")
    with zipfile.ZipFile(tmp_path / "extra.npz", "w") as archive:
        with zipfile.ZipFile(path) as source:
            for info in source.infolist():
                archive.writestr(info, source.read(info.filename))
        archive.writestr("other.npy", b"")
    with pytest.raises(ValueError, match="members"):
        PatternTemplates.read(tmp_path / "extra.npz")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashlib.sha256(
        _templates().write(tmp_path / "again.npz").read_bytes()).hexdigest()


def test_validation_refuses_inconsistent_templates() -> None:
    start = datetime(2000, 1, 1)
    with pytest.raises(ValueError, match="one length"):
        PatternTemplate("x", start, 1.0, {"A": [1.0], "B": [1.0, 2.0]})
    with pytest.raises(ValueError, match="nonnegative"):
        PatternTemplate("x", start, 1.0, {"A": [-1.0]})
    with pytest.raises(ValueError, match="interval"):
        PatternTemplate("x", start, 2.0, {"A": [1.0]})
    with pytest.raises(ValueError, match="weight"):
        PatternTemplate("x", start, 1.0, {"A": [1.0]}, weight=0.0)
    with pytest.raises(ValueError, match="twelve"):
        PatternTemplate("x", start, 1.0, {"A": [1.0]}, eligible_months=(True,) * 11)
    with pytest.raises(TypeError, match="naive"):
        PatternTemplate("x", datetime(2000, 1, 1, 0, 0, 0, 5), 1.0, {"A": [1.0]})
    one = PatternTemplate("x", start, 1.0, {"A": [1.0]})
    with pytest.raises(ValueError, match="differ"):
        PatternTemplates((one,), ("B",), "mm")
    with pytest.raises(ValueError, match="distinct"):
        PatternTemplates((one, one), ("A",), "mm")
    with pytest.raises(ValueError, match="scaling_mode"):
        PatternTemplates((one,), ("A",), "mm", "window")
    with pytest.raises(ValueError, match="area"):
        PatternTemplates((one,), ("A",), "mm", sub_basin_areas_m2={"A": 0.0})


def test_historic_patterns_become_templates(tmp_path: Path) -> None:
    kernels = make_kernels()
    patterns = extract_historic_patterns(kernels, ["west", "east"], 1)
    templates = PatternTemplates.from_historic_patterns(patterns, "mm", {"west": 1.0, "east": 1.0})
    assert templates.sub_basin_names == ("west", "east")
    entry = templates.templates[0]
    assert entry.name == patterns[0].name and entry.start == patterns[0].start
    for name in ("west", "east"):
        assert np.array_equal(entry.series[name], patterns[0].series[name])
    restored = PatternTemplates.read(templates.write(tmp_path / "historic.npz"))
    assert restored.templates[0].series["west"].tolist() == entry.series["west"].tolist()
    with pytest.raises(ValueError, match="At least one"):
        PatternTemplates.from_historic_patterns([], "mm")


def test_storm_templates_become_portable_templates() -> None:
    pytest.importorskip("zstandard")
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.scan_geometry import GeometryGrid
    from stochastics.gridded.storms import StormSelection, StormTemplates
    basin = BasinDefinition(GeometryGrid(0, 0, 1, 2, .5, .5, 1, 1), [[1, 1]], [[1e6, 1e6]],
                            {"A": [[1, 0]], "B": [[0, 1]]})
    start = np.array(["2000-05-01T00"], dtype="datetime64[s]")
    selection = StormSelection(start, np.array([14.4]), 48, 48, 1, "complete", None)
    stamps = start[:, None] + np.arange(1, 49) * np.timedelta64(1, "h")
    storms = StormTemplates(selection, basin, stamps, np.full((1, 48), .3),
                            {"A": np.full((1, 48), .2), "B": np.full((1, 48), .4)}, 0, (), (0,))
    templates = storms.to_pattern_templates()
    entry = templates.templates[0]
    assert entry.name == "AORC 2000-05-01T00:00:00 (48 h)"
    assert entry.start == datetime(2000, 5, 1) and entry.step_hours == 1.0 and entry.weight == 1.0
    assert templates.depth_units == "mm" and templates.sub_basin_names == ("A", "B")
    assert dict(templates.sub_basin_areas_m2) == dict(basin.subbasin_areas_m2)
    assert entry.series["A"].sum() == pytest.approx(9.6)


def test_blank_names_and_incomplete_manifests_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nonblank"):
        PatternTemplates((PatternTemplate("x", datetime(2000, 1, 1), 1.0, {" ": [1.0]}),), (" ",), "mm")
    path = _templates().write(tmp_path / "templates.npz")
    import io
    import json as _json
    with zipfile.ZipFile(path) as source:
        manifest = _json.loads(np.lib.format.read_array(io.BytesIO(source.read("manifest.npy"))).tobytes())
        members = {i.filename: source.read(i.filename) for i in source.infolist()}
    del manifest["sub_basins"]
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.frombuffer(_json.dumps(manifest).encode("utf-8"), dtype=np.uint8))
    members["manifest.npy"] = buffer.getvalue()
    with zipfile.ZipFile(tmp_path / "incomplete.npz", "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    with pytest.raises(ValueError, match="lacks sub_basins"):
        PatternTemplates.read(tmp_path / "incomplete.npz")
