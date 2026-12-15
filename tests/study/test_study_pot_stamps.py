"""The POT products' stamps: a product is current while its files exist and its inputs' digest is the stamped one."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from stochastics.study.sst_steps import pot_stamps


def test_a_product_is_current_until_an_input_or_a_file_changes(tmp_path):
    pytest.importorskip("stochastics")
    # Arrange
    study = SimpleNamespace(pot_dir=tmp_path)
    output = tmp_path / "cube_aorc-mean.npy"
    output.write_bytes(b"cube")
    normal = np.linspace(0.5, 2.0, 12).reshape(3, 4)
    inputs = {"product": "cube", "normal": pot_stamps.arrays_digest(normal), "none": pot_stamps.arrays_digest(None)}
    value = pot_stamps.digest(inputs)

    # Act
    before = pot_stamps.current(study, "cube_aorc-mean", value, [output])
    pot_stamps.stamp(study, "cube_aorc-mean", value, inputs)
    after = pot_stamps.current(study, "cube_aorc-mean", value, [output])
    changed = pot_stamps.digest(inputs | {"normal": pot_stamps.arrays_digest(normal.astype(np.float32))})
    output.unlink()

    # Assert
    assert not before and after and pot_stamps.stamped(study, "cube_aorc-mean") == value
    assert changed != value and not pot_stamps.current(study, "cube_aorc-mean", changed, [])
    assert not pot_stamps.current(study, "cube_aorc-mean", value, [output])
    assert inputs["none"] is None and pot_stamps.file_digest(tmp_path / "missing.csv") is None


def test_the_record_screens_with_the_studys_qaqc_block(tmp_path):
    pytest.importorskip("stochastics")
    # Arrange
    from dataclasses import fields, replace

    from stochastics.study.sst_steps import archive_pass
    from stochastics.study.sst_steps.qaqc import QaqcSettings

    first = next(f for f in fields(QaqcSettings) if f.type in ("float", float))
    own = replace(QaqcSettings(), **{first.name: getattr(QaqcSettings(), first.name) * 2.0})
    sampling = SimpleNamespace(shape=(2, 2), source_index=np.zeros(4, dtype=np.int64), fingerprint="f" * 64)

    # Act
    builder = archive_pass.RecordBuilder(SimpleNamespace(pot_dir=tmp_path / "own", qaqc=own), sampling)
    plain = archive_pass.RecordBuilder(SimpleNamespace(pot_dir=tmp_path / "plain", qaqc=None), sampling)
    builder.abort()
    plain.abort()

    # Assert
    assert builder.settings == own and plain.settings == QaqcSettings()
    assert pot_stamps.qaqc_settings(SimpleNamespace(qaqc=own)) == own


def test_the_code_digest_follows_the_code_and_not_its_docstrings(tmp_path, monkeypatch):
    pytest.importorskip("stochastics")
    # Arrange
    module = tmp_path / "pot_stage_fixture.py"
    module.write_text('"""A stage."""\n\nLIMIT = 1\n', "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(pot_stamps.CODE, "fixture", ("pot_stage_fixture",))

    def measured() -> str:
        pot_stamps.code_digest.cache_clear()
        return pot_stamps.code_digest("fixture")

    # Act
    before = measured()
    module.write_text('"""Another text."""\n\n# a comment\nLIMIT = 1\n', "utf-8")
    reworded = measured()
    module.write_text('"""A stage."""\n\nLIMIT = 2\n', "utf-8")
    changed = measured()
    pot_stamps.code_digest.cache_clear()

    # Assert
    assert reworded == before and changed != before
    assert pot_stamps.digest({"product": "fixture"}) != pot_stamps.digest({"product": "record"})


def test_the_record_chunks_read_from_the_manifests_and_a_missing_chunk_gives_none(monkeypatch):
    # Arrange
    from stochastics.study.sst_steps import archive_pass

    spec = SimpleNamespace(chunk_key=lambda index: ".".join(map(str, index)))
    extractor = SimpleNamespace(stores=[SimpleNamespace(year=1980, spec=spec)], sampled_tiles=lambda spec: [(0, 1, None, None)])
    monkeypatch.setattr(archive_pass, "record_plan", lambda extractor: {1980: {0, 2}})
    held = {"0.0.1": "a" * 64}

    class Cache:
        def __init__(self, absent):
            self.absent = absent

        def object_record(self, year, key):
            if key not in held:
                raise KeyError(key)
            return SimpleNamespace(sha256=held[key])

        def is_absent(self, year, key):
            return key in self.absent

    # Act
    entries = pot_stamps.record_chunk_entries(Cache({"2.0.1"}), extractor)
    missing = pot_stamps.record_chunk_entries(Cache(set()), extractor)

    # Assert
    assert entries == [(1980, "0.0.1", "a" * 64), (1980, "2.0.1", "absent")]
    assert missing is None


def test_the_pot_lock_holds_other_processes_out_and_lets_its_own_thread_back_in(tmp_path):
    # Arrange
    import subprocess
    import sys

    study = SimpleNamespace(pot_dir=tmp_path, aorc_cache=tmp_path, sampling_map=tmp_path)
    probe = ("import sys\nfrom pathlib import Path\nfrom stochastics._platform import process_lock\n"
             "try:\n    with process_lock(Path(sys.argv[1]), timeout_s=0.3):\n        sys.exit(0)\nexcept TimeoutError:\n    sys.exit(7)\n")
    seen = []

    @pot_stamps.holding_lock
    def stage(study):
        with pot_stamps.locked(study):
            seen.append(subprocess.run([sys.executable, "-c", probe, str(tmp_path.resolve() / ".lock")], check=False).returncode)

    # Act
    stage(study)
    after = subprocess.run([sys.executable, "-c", probe, str(tmp_path.resolve() / ".lock")], check=False).returncode

    # Assert
    assert seen == [7] and after == 0
