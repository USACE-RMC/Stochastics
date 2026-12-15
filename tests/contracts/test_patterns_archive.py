"""The standalone prepared-patterns archive: deterministic bytes, recomputed summaries, sources and refusals."""

from __future__ import annotations

import hashlib
import struct
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from contracts import _fixtures as fx
from stochastics.contracts import ForcingUnitsDocument, PatternsArchive, PatternSummaryDocument
from stochastics.contracts.patterns import PATTERNS_MEMBERS, array_content_sha256
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import RecipeValidationError
from stochastics.transposition.templates import PatternTemplate, PatternTemplates


def _templates(prepared: PreparedStormPatterns, **changes) -> PatternTemplates:
    """Hourly raw templates, one per pattern, carrying each pattern's key, weight and months."""
    summary = prepared.summary
    entries = []
    for i, key in enumerate(summary["pattern_key"].tolist()):
        entries.append(PatternTemplate(key, datetime(2015, 5, 1 + i, 6), 1.0,
                                       {name: np.arange(5.0) * (s + 1) for s, name in
                                        enumerate(prepared.units["name"].tolist())},
                                       float(summary["weight"][i]), tuple(summary["eligible_months"][i].tolist())))
    fields = dict(templates=tuple(entries), sub_basin_names=tuple(prepared.units["name"].tolist()),
                  depth_units="in", scaling_mode="peak_duration_window",
                  sub_basin_areas_m2={"Upper": 7.7e7, "Lower": 2.6e7}, provenance={"producer": "tests"})
    fields.update(changes)
    return PatternTemplates(**fields)


def test_array_content_hash_is_the_documented_byte_stream() -> None:
    # Arrange
    array = np.arange(6, dtype=np.int64).reshape(2, 3)

    def text(value: str) -> bytes:
        return struct.pack("<i", len(value)) + value.encode()

    stream = text("stochastics.patterns.array.v1") + text("offsets") + text("<i8") + struct.pack("<i", 2) + \
        struct.pack("<qq", 2, 3) + array.astype("<i8").tobytes()

    # Act / Assert
    assert array_content_sha256("offsets", array) == hashlib.sha256(stream).hexdigest()


def test_writing_twice_gives_identical_bytes_and_a_round_trip_reproduces_them(tmp_path: Path) -> None:
    # Arrange
    archive = PatternsArchive(fx.prepared(), fx.PRODUCER)

    # Act
    archive.write(tmp_path / "a.npz")
    archive.write(tmp_path / "b.npz")
    restored = PatternsArchive.read(tmp_path / "a.npz")
    restored.write(tmp_path / "c.npz")

    # Assert
    data = (tmp_path / "a.npz").read_bytes()
    assert data == (tmp_path / "b.npz").read_bytes() == (tmp_path / "c.npz").read_bytes()
    assert restored.equals(archive)
    assert restored.prepared.summary.equals(archive.prepared.summary)
    with zipfile.ZipFile(tmp_path / "a.npz") as file:
        infos = file.infolist()
    assert [i.filename for i in infos] == [f"{m}.npy" for m in PATTERNS_MEMBERS]
    assert all(i.date_time == (1980, 1, 1, 0, 0, 0) and i.compress_type == zipfile.ZIP_STORED for i in infos)
    manifest, arrays = fx.archive_members(tmp_path / "a.npz")
    assert manifest["source"] == {"kind": "prepared"}
    assert arrays["prepared"].shape == (3, 2, 8)
    np.testing.assert_array_equal(arrays["values"][:, 8:16], fx.depths()[1])


@pytest.mark.parametrize("name", list(fx.CAPTURES))
def test_generator_cases_keep_their_peaks_and_hashes_through_the_archive(tmp_path: Path, name: str) -> None:
    # Arrange
    case = fx.CAPTURES[name]
    prepared, _ = fx.captured(case)

    # Act
    PatternsArchive(prepared, fx.PRODUCER).write(tmp_path / "captured.npz")
    restored = PatternsArchive.read(tmp_path / "captured.npz")

    # Assert
    summary = restored.prepared.summary
    np.testing.assert_array_equal(summary["peak_value"].view("<u8"), prepared.summary["peak_value"].view("<u8"))
    assert summary["peak_start_step"].tolist() == prepared.summary["peak_start_step"].tolist()
    assert summary["content_hash"].tolist() == prepared.summary["content_hash"].tolist()
    np.testing.assert_array_equal(restored.prepared.values.view("<u8"), prepared.values.view("<u8"))


def test_derived_documents_bind_to_each_other_and_to_the_archive(tmp_path: Path) -> None:
    # Arrange
    archive = PatternsArchive(fx.prepared(), fx.PRODUCER)
    archive.write(tmp_path / "p.npz")

    # Act
    units = archive.units_document()
    summary = archive.summary_document({"name": "summary-producer"})
    restored = PatternsArchive.read(tmp_path / "p.npz", units=units, summary=summary)

    # Assert
    summary.check_units(units)
    assert restored.summary_document().summary.equals(summary.summary)
    assert dict(summary.producer) == {"name": "summary-producer"}
    assert units.unit_table_fingerprint == archive.prepared.units.content_sha256


def test_reader_refuses_units_or_summary_documents_that_do_not_bind(tmp_path: Path) -> None:
    # Arrange
    PatternsArchive(fx.prepared(), fx.PRODUCER).write(tmp_path / "p.npz")
    other_units = ForcingUnitsDocument(fx.grid(), fx.units(geometry=False), fx.PRODUCER)
    other_summary = PatternSummaryDocument.from_prepared(fx.prepared(critical_duration_hours=3.0), fx.PRODUCER)

    # Act / Assert
    for kwargs in ({"units": other_units}, {"summary": other_summary}):
        with pytest.raises(RecipeValidationError) as error:
            PatternsArchive.read(tmp_path / "p.npz", **kwargs)
        assert error.value.code == "binding"


def test_source_templates_round_trip_with_their_section_24_content(tmp_path: Path) -> None:
    # Arrange
    prepared = fx.prepared()
    templates = _templates(prepared)
    archive = PatternsArchive(prepared, fx.PRODUCER, sources=templates)

    # Act
    archive.write(tmp_path / "t.npz")
    restored = PatternsArchive.read(tmp_path / "t.npz")
    templates.write(tmp_path / "original-24.npz")
    restored.sources.write(tmp_path / "restored-24.npz")

    # Assert
    assert restored.equals(archive)
    assert (tmp_path / "original-24.npz").read_bytes() == (tmp_path / "restored-24.npz").read_bytes()
    assert restored.to_bytes() == archive.to_bytes()
    assert not archive.equals(PatternsArchive(prepared, fx.PRODUCER))


@pytest.mark.parametrize("changes", [
    {"depth_units": "mm"},
    {"sub_basin_names": ("Lower", "Upper")},
], ids=["depth-unit", "unit-order"])
def test_source_templates_that_do_not_describe_the_patterns_are_refused(changes) -> None:
    # Arrange
    prepared = fx.prepared()

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        PatternsArchive(prepared, fx.PRODUCER, sources=_templates(prepared, **changes))
    assert error.value.code == "source"


def test_a_template_with_another_weight_is_refused() -> None:
    # Arrange
    prepared = fx.prepared()
    good = _templates(prepared)
    entries = list(good.templates)
    first = entries[0]
    entries[0] = PatternTemplate(first.name, first.start, first.step_hours, first.series, 9.0, first.eligible_months)

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        PatternsArchive(prepared, fx.PRODUCER, sources=_templates(prepared, templates=tuple(entries)))
    assert error.value.code == "source"


def _damage_prepared(manifest, arrays):
    arrays["prepared"] = arrays["prepared"].copy()
    arrays["prepared"][0, 0, 0] = 0.5
    arrays["values"] = arrays["values"].copy()
    arrays["values"][0, 0] = 0.5


def _damage_peak(manifest, arrays):
    from stochastics.recipe import PatternSummaryTable

    manifest["patterns"][0]["peak_value"] = 0.25
    rows = manifest["patterns"]
    manifest["pattern_table_sha256"] = PatternSummaryTable({
        key: (np.array([r[key] for r in rows], dtype=bool) if key == "eligible_months" else [r[key] for r in rows])
        for key in rows[0]}).content_sha256


def _damage_kind(manifest, arrays):
    from stochastics.recipe import PatternSummaryTable

    manifest["patterns"][0].update(kind="hydrograph", value_unit="cfs")
    rows = manifest["patterns"]
    manifest["pattern_table_sha256"] = PatternSummaryTable({
        key: (np.array([r[key] for r in rows], dtype=bool) if key == "eligible_months" else [r[key] for r in rows])
        for key in rows[0]}).content_sha256


def _damage_source(manifest, arrays):
    arrays["values"] = arrays["values"].copy()
    arrays["values"][1, 3] += 1.0


@pytest.mark.parametrize(("damage", "options", "code"), [
    (lambda m, a: m.update(contract="stochastics.pattern-summary"), {}, "contract"),
    (lambda m, a: m.update(version="2.0"), {}, "contract"),
    (_damage_prepared, {}, "pattern-hash"),
    (_damage_peak, {}, "pattern-peak"),
    (_damage_kind, {}, "pattern-kind"),
    (_damage_source, {}, "source"),
    (lambda m, a: m.update(pattern_table_sha256="0" * 64), {}, "pattern-table"),
    (lambda m, a: m.update(unit_table_fingerprint="0" * 64), {}, "unit-table"),
    (lambda m, a: m["units"][0].update(area_fraction=0.5), {}, "unit-table"),
    (lambda m, a: m["producer"].update(name="changed"), {"refingerprint": False}, "fingerprint"),
    (_damage_source, {"digests": False}, "member-digest"),
    (lambda m, a: m["arrays"]["prepared"].update(shape=[1, 2, 3]), {"digests": False}, "member-shape"),
    (lambda m, a: None, {"members": ("manifest", "values", "prepared")}, "archive"),
    (lambda m, a: m.pop("source"), {}, "manifest"),
    (lambda m, a: m["grid"].update(critical_duration_hours=3.0), {}, "grid"),
], ids=["contract", "major-version", "prepared-values", "peak", "kind", "source-values", "pattern-table",
        "unit-fingerprint", "unit-rows", "tampered-field", "member-bytes", "member-shape", "member-list",
        "missing-field", "grid"])
def test_reader_refuses_damaged_archives(tmp_path: Path, damage, options, code: str) -> None:
    # Arrange
    path = tmp_path / "p.npz"
    PatternsArchive(fx.prepared(), fx.PRODUCER).write(path)
    manifest, arrays = fx.archive_members(path)
    damage(manifest, arrays)
    fx.repack(path, manifest, arrays, **options)

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        PatternsArchive.read(path)
    assert error.value.code == code


def test_reader_refuses_a_file_that_is_not_an_archive(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / "bad.npz").write_bytes(b"not a zip")

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        PatternsArchive.read(tmp_path / "bad.npz")
    assert error.value.code == "archive"
    with pytest.raises(RecipeValidationError) as missing:
        PatternsArchive.read(tmp_path / "absent.npz")
    assert missing.value.code == "member-missing"
